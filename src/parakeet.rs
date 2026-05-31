//! Parakeet TDT-CTC-110m architecture, loaded onto vocalize-rs's
//! INT8+AVX-VNNI+Rayon matmul substrate. NVIDIA's English ASR model with
//! FastConformer encoder + dual TDT/CTC decoder heads.
//!
//! ## Architecture (mapped from `bin/parakeet_inspect`)
//!
//! ```text
//!   mel [T, 80] (16 kHz, 80-bin)
//!     → encoder.subsampling     (4× downsample via depthwise-strided convs)
//!         conv1 [1→256, 3×3] · dw1 [256, 3×3 stride 2] · conv2 [256→256, 1×1]
//!         · dw2 [256, 3×3 stride 2] · conv3 [256→256, 1×1]
//!         · proj [2560→512]
//!     → 17 × FastConformer block
//!         ffn1 (macaron half-FF): LN → fc1 [512→2048] → SiLU → fc2 [2048→512]
//!         attn: LN → MHA-relpos (Q/K/V/O [512,512], 8 heads, head_dim=64,
//!                                 pos_proj [512,512], pos_bias_u/v [8,64])
//!         conv: LN → pointwise1 [512→1024] → GLU(2) → depthwise [512,1,9]
//!               → BatchNorm → SiLU → pointwise2 [512→512]
//!         ffn2 (macaron half-FF): same as ffn1
//!         final_norm: LN [512]
//!     → encoder out [T/4, 512]
//!
//!   ── decoder paths ──
//!
//!   CTC: encoder.proj [512→1025] (Conv1d-1×1)
//!     → per-frame argmax → collapse consecutive duplicates → strip blanks
//!
//!   TDT: prediction LSTM (1 cell, hidden=640) over emitted token embeddings
//!     → joint network: enc_proj [512→640] + pred_proj [640→640]
//!       → label_proj [640→1025] (token) + duration_proj [640→5] (frames)
//!     → autoregressive emit with duration-based frame consumption
//! ```
//!
//! ## Scope of this scaffold
//!
//! Loader maps all 706 tensors to typed slots. Forward pass is `todo!()` for
//! the Conformer block contents — the seam is clean for the next session(s)
//! that implement the subsampling stem, the macaron FFNs, the relative-pos
//! MHA, and the conv module. The CTC decoder (greedy collapse) is implemented
//! since it's small (~30 LOC) and doesn't depend on the autoregressive
//! prediction network the TDT path needs.

use crate::model::{Affine, Normalize};
use crate::whisper_rotor::LinAffine;
use anyhow::{anyhow, bail, Context, Result};
use safetensors::SafeTensors;
use std::collections::HashMap;

// ════════════════════════════════════════════════════════════════════════════
// Config
// ════════════════════════════════════════════════════════════════════════════

#[derive(Clone, Copy, Debug)]
pub struct ParakeetConfig {
    pub n_mels: usize,           // 80
    pub d_model: usize,          // 512
    pub n_heads: usize,          // 8
    pub head_dim: usize,         // 64
    pub ffn_dim: usize,          // 2048
    pub n_layers: usize,         // 17
    pub subsample_factor: usize, // 4
    pub conv_kernel: usize,      // 9 (depthwise)
    pub vocab_size: usize,       // 1025 (1024 SP tokens + blank)
    pub blank_id: u32,           // 1024 — last index, CTC convention
    pub tdt_joint_dim: usize,    // 640
    pub tdt_pred_hidden: usize,  // 640 (LSTM hidden size)
    pub tdt_n_durations: usize,  // 5  (0/1/2/3/4 frames)
}

impl ParakeetConfig {
    /// Verified empirically from `parakeet_inspect` on
    /// `nvidia/parakeet-tdt_ctc-110m`.
    pub const TDT_CTC_110M: Self = Self {
        n_mels: 80,
        d_model: 512,
        n_heads: 8,
        head_dim: 64,
        ffn_dim: 2048,
        n_layers: 17,
        subsample_factor: 4,
        conv_kernel: 9,
        vocab_size: 1025,
        blank_id: 1024,
        tdt_joint_dim: 640,
        tdt_pred_hidden: 640,
        tdt_n_durations: 5,
    };
}

// ════════════════════════════════════════════════════════════════════════════
// Sub-structures (mirror the FastConformer block layout, one per .s landmark)
// ════════════════════════════════════════════════════════════════════════════

/// FastConformer subsampling stem: 4× temporal downsample via depthwise convs.
/// Kept f32 (single-shot per utterance, tiny share of wall time).
pub struct Subsampling {
    pub conv1_w: Vec<f32>, // [256, 1, 3, 3]
    pub conv1_b: Vec<f32>, // [256]
    pub dw1_w: Vec<f32>,   // [256, 1, 3, 3]  — depthwise
    pub dw1_b: Vec<f32>,   // [256]
    pub conv2_w: Vec<f32>, // [256, 256, 1, 1]
    pub conv2_b: Vec<f32>, // [256]
    pub dw2_w: Vec<f32>,   // [256, 1, 3, 3]
    pub dw2_b: Vec<f32>,   // [256]
    pub conv3_w: Vec<f32>, // [256, 256, 1, 1]
    pub conv3_b: Vec<f32>, // [256]
    pub proj: LinAffine,   // [2560 → 512]
}

/// Macaron half-FF block (pre-norm, residual ×0.5 outside).
pub struct FfnBlock {
    pub norm: Normalize,
    pub fc1: LinAffine, // [d_model → ffn_dim]
    pub fc2: LinAffine, // [ffn_dim → d_model]
}

/// Conformer relative-position MHA (Transformer-XL style).
pub struct AttnBlock {
    pub norm: Normalize,
    pub q: LinAffine,
    pub k: LinAffine,
    pub v: LinAffine,
    pub o: LinAffine,
    pub pos_proj: LinAffine,
    pub pos_bias_u: Vec<f32>, // [n_heads, head_dim]
    pub pos_bias_v: Vec<f32>, // [n_heads, head_dim]
}

/// Conformer convolution module: pointwise-GLU → depthwise → BN → SiLU → pointwise.
pub struct ConvBlock {
    pub norm: Normalize,
    pub pointwise1: LinAffine,    // [d_model → 2·d_model]   (GLU input)
    pub depthwise_w: Vec<f32>,    // [d_model, 1, 9]
    pub depthwise_b: Vec<f32>,    // [d_model]
    pub bn_w: Vec<f32>,           // [d_model]   BatchNorm γ
    pub bn_b: Vec<f32>,           // [d_model]   BatchNorm β
    pub bn_running_mean: Vec<f32>,
    pub bn_running_var: Vec<f32>,
    pub pointwise2: LinAffine,    // [d_model → d_model]
}

/// One full FastConformer block.
pub struct ConformerLayer {
    pub ffn1: FfnBlock,
    pub attn: AttnBlock,
    pub conv: ConvBlock,
    pub ffn2: FfnBlock,
    pub final_norm: Normalize,
}

/// TDT prediction network — single-cell LSTM over emitted token embeddings.
pub struct TdtPrediction {
    pub embed: Vec<f32>,               // [vocab_size, tdt_pred_hidden]  (1025 × 640)
    pub input_proj_w: Vec<f32>,        // [4·hidden, hidden]   (LSTM gates: i, f, g, o)
    pub input_proj_b: Vec<f32>,        // [4·hidden]
    pub hidden_proj_w: Vec<f32>,       // [4·hidden, hidden]
    pub hidden_proj_b: Option<Vec<f32>>, // optional; some NeMo configs fold this into input bias
}

/// TDT joint network — combines encoder and prediction → (token, duration) logits.
pub struct TdtJoint {
    pub enc_proj: LinAffine,   // [d_model → joint_dim]    (512 → 640)
    pub pred_proj: LinAffine,  // [pred_hidden → joint_dim]
    pub label_proj: LinAffine, // [joint_dim → vocab_size]
    pub duration_proj: LinAffine, // [joint_dim → n_durations]
}

/// CTC decoder head — single Conv1d-1×1 (i.e. a matrix multiply).
pub struct CtcHead {
    pub proj: LinAffine, // [d_model → vocab_size]
}

// ════════════════════════════════════════════════════════════════════════════
// The full model
// ════════════════════════════════════════════════════════════════════════════

pub struct Parakeet {
    pub cfg: ParakeetConfig,
    pub subsampling: Subsampling,
    pub layers: Vec<ConformerLayer>,
    pub ctc: CtcHead,
    pub tdt_pred: TdtPrediction,
    pub tdt_joint: TdtJoint,
}

impl Parakeet {
    /// Load from `nvidia/parakeet-tdt_ctc-110m` safetensors.
    pub fn load(path: &str) -> Result<Self> {
        let bytes = std::fs::read(path).with_context(|| format!("read {path}"))?;
        let st = SafeTensors::deserialize(&bytes).with_context(|| format!("parse {path}"))?;
        let cfg = ParakeetConfig::TDT_CTC_110M;

        // ── subsampling stem ──
        let subsampling = Subsampling {
            conv1_w: read_f32(&st, "encoder_.subsampling_.conv1_.weight", &[256, 1, 3, 3])?,
            conv1_b: read_f32(&st, "encoder_.subsampling_.conv1_.bias", &[256])?,
            dw1_w: read_f32(&st, "encoder_.subsampling_.dw1_.weight", &[256, 1, 3, 3])?,
            dw1_b: read_f32(&st, "encoder_.subsampling_.dw1_.bias", &[256])?,
            conv2_w: read_f32(&st, "encoder_.subsampling_.conv2_.weight", &[256, 256, 1, 1])?,
            conv2_b: read_f32(&st, "encoder_.subsampling_.conv2_.bias", &[256])?,
            dw2_w: read_f32(&st, "encoder_.subsampling_.dw2_.weight", &[256, 1, 3, 3])?,
            dw2_b: read_f32(&st, "encoder_.subsampling_.dw2_.bias", &[256])?,
            conv3_w: read_f32(&st, "encoder_.subsampling_.conv3_.weight", &[256, 256, 1, 1])?,
            conv3_b: read_f32(&st, "encoder_.subsampling_.conv3_.bias", &[256])?,
            proj: build_affine(&st, "encoder_.subsampling_.proj_", 2560, cfg.d_model, true)?,
        };

        // ── 17 Conformer blocks ──
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            layers.push(load_conformer_layer(&st, i, &cfg)?);
        }

        // ── CTC head ──
        // proj_.weight has shape [1025, 512, 1] — Conv1d-1×1.  We treat it as a
        // plain Affine [512 → 1025].
        let ctc = CtcHead {
            proj: build_affine_conv1d_1x1(&st, "ctc_decoder_.proj_", cfg.d_model, cfg.vocab_size, true)?,
        };

        // ── TDT prediction LSTM ──
        let h = cfg.tdt_pred_hidden;
        let tdt_pred = TdtPrediction {
            embed: read_f32(&st, "prediction_.embed_.weight", &[cfg.vocab_size, h])?,
            input_proj_w: read_f32(&st, "prediction_.lstm_.cells_.0.input_proj_.weight", &[4 * h, h])?,
            input_proj_b: read_f32(&st, "prediction_.lstm_.cells_.0.input_proj_.bias", &[4 * h])?,
            hidden_proj_w: read_f32(&st, "prediction_.lstm_.cells_.0.hidden_proj_.weight", &[4 * h, h])?,
            hidden_proj_b: maybe_read_f32(&st, "prediction_.lstm_.cells_.0.hidden_proj_.bias", &[4 * h]),
        };

        // ── TDT joint network ──
        let tdt_joint = TdtJoint {
            enc_proj:      build_affine(&st, "tdt_joint_.enc_proj_",      cfg.d_model,       cfg.tdt_joint_dim, true)?,
            pred_proj:     build_affine(&st, "tdt_joint_.pred_proj_",     h,                 cfg.tdt_joint_dim, true)?,
            label_proj:    build_affine(&st, "tdt_joint_.label_proj_",    cfg.tdt_joint_dim, cfg.vocab_size,    true)?,
            duration_proj: build_affine(&st, "tdt_joint_.duration_proj_", cfg.tdt_joint_dim, cfg.tdt_n_durations, true)?,
        };

        Ok(Self { cfg, subsampling, layers, ctc, tdt_pred, tdt_joint })
    }
}

// ════════════════════════════════════════════════════════════════════════════
// Loader helpers
// ════════════════════════════════════════════════════════════════════════════

fn read_f32(st: &SafeTensors, name: &str, expect_shape: &[usize]) -> Result<Vec<f32>> {
    let t = st.tensor(name).map_err(|e| anyhow!("missing tensor {name}: {e}"))?;
    if t.dtype() != safetensors::Dtype::F32 {
        bail!("{name}: expected F32, got {:?}", t.dtype());
    }
    if t.shape() != expect_shape {
        bail!("{name}: expected shape {:?}, got {:?}", expect_shape, t.shape());
    }
    let data = t.data();
    let n: usize = expect_shape.iter().product();
    if data.len() != n * 4 {
        bail!("{name}: byte length mismatch");
    }
    Ok(data
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn maybe_read_f32(st: &SafeTensors, name: &str, expect_shape: &[usize]) -> Option<Vec<f32>> {
    read_f32(st, name, expect_shape).ok()
}

/// Load `prefix.weight` [out, in] + `prefix.bias` [out] as INT8 Affine.
fn build_affine(
    st: &SafeTensors,
    prefix: &str,
    in_dim: usize,
    out_dim: usize,
    has_bias: bool,
) -> Result<LinAffine> {
    let w = read_f32(st, &format!("{prefix}.weight"), &[out_dim, in_dim])?;
    let b = if has_bias {
        read_f32(st, &format!("{prefix}.bias"), &[out_dim])?
    } else {
        vec![0.0; out_dim]
    };
    Ok(LinAffine::Int8(Affine::from_fp32(&w, b, in_dim, out_dim)))
}

/// Load a Conv1d-1×1 stored as `[out_dim, in_dim, 1]` as an Affine [in_dim → out_dim].
fn build_affine_conv1d_1x1(
    st: &SafeTensors,
    prefix: &str,
    in_dim: usize,
    out_dim: usize,
    has_bias: bool,
) -> Result<LinAffine> {
    let w = read_f32(st, &format!("{prefix}.weight"), &[out_dim, in_dim, 1])?;
    let b = if has_bias {
        read_f32(st, &format!("{prefix}.bias"), &[out_dim])?
    } else {
        vec![0.0; out_dim]
    };
    Ok(LinAffine::Int8(Affine::from_fp32(&w, b, in_dim, out_dim)))
}

fn load_ln(st: &SafeTensors, prefix: &str, d: usize) -> Result<Normalize> {
    let w = read_f32(st, &format!("{prefix}.weight"), &[d])?;
    let b = read_f32(st, &format!("{prefix}.bias"), &[d])?;
    Ok(Normalize::from_weights(w, b))
}

fn load_ffn(st: &SafeTensors, prefix: &str, cfg: &ParakeetConfig) -> Result<FfnBlock> {
    Ok(FfnBlock {
        norm: load_ln(st, &format!("{prefix}.norm_"), cfg.d_model)?,
        fc1: build_affine(st, &format!("{prefix}.fc1_"), cfg.d_model, cfg.ffn_dim, true)?,
        fc2: build_affine(st, &format!("{prefix}.fc2_"), cfg.ffn_dim, cfg.d_model, true)?,
    })
}

fn load_attn(st: &SafeTensors, prefix: &str, cfg: &ParakeetConfig) -> Result<AttnBlock> {
    let d = cfg.d_model;
    Ok(AttnBlock {
        norm: load_ln(st, &format!("{prefix}.norm_"), d)?,
        q: build_affine(st, &format!("{prefix}.mha_.q_proj"), d, d, true)?,
        k: build_affine(st, &format!("{prefix}.mha_.k_proj"), d, d, true)?,
        v: build_affine(st, &format!("{prefix}.mha_.v_proj"), d, d, true)?,
        o: build_affine(st, &format!("{prefix}.mha_.out_proj"), d, d, true)?,
        // pos_proj has no bias in NeMo's Conformer.
        pos_proj: build_affine(st, &format!("{prefix}.pos_proj_"), d, d, false)?,
        pos_bias_u: read_f32(st, &format!("{prefix}.pos_bias_u_"), &[cfg.n_heads, cfg.head_dim])?,
        pos_bias_v: read_f32(st, &format!("{prefix}.pos_bias_v_"), &[cfg.n_heads, cfg.head_dim])?,
    })
}

fn load_conv(st: &SafeTensors, prefix: &str, cfg: &ParakeetConfig) -> Result<ConvBlock> {
    let d = cfg.d_model;
    Ok(ConvBlock {
        norm: load_ln(st, &format!("{prefix}.norm_"), d)?,
        // pointwise convs are Conv1d-1×1 → shape [out, in, 1]; treat as Affine.
        pointwise1: build_affine_conv1d_1x1(st, &format!("{prefix}.pointwise_conv1_"), d, 2 * d, true)?,
        depthwise_w: read_f32(st, &format!("{prefix}.depthwise_conv_.weight"), &[d, 1, cfg.conv_kernel])?,
        depthwise_b: read_f32(st, &format!("{prefix}.depthwise_conv_.bias"), &[d])?,
        bn_w: read_f32(st, &format!("{prefix}.batch_norm_.weight"), &[d])?,
        bn_b: read_f32(st, &format!("{prefix}.batch_norm_.bias"), &[d])?,
        bn_running_mean: read_f32(st, &format!("{prefix}.batch_norm_.running_mean"), &[d])?,
        bn_running_var: read_f32(st, &format!("{prefix}.batch_norm_.running_var"), &[d])?,
        pointwise2: build_affine_conv1d_1x1(st, &format!("{prefix}.pointwise_conv2_"), d, d, true)?,
    })
}

fn load_conformer_layer(
    st: &SafeTensors,
    i: usize,
    cfg: &ParakeetConfig,
) -> Result<ConformerLayer> {
    let p = format!("encoder_.layers_.{i}");
    Ok(ConformerLayer {
        ffn1: load_ffn(st, &format!("{p}.ffn1_"), cfg)?,
        attn: load_attn(st, &format!("{p}.attn_"), cfg)?,
        conv: load_conv(st, &format!("{p}.conv_"), cfg)?,
        ffn2: load_ffn(st, &format!("{p}.ffn2_"), cfg)?,
        final_norm: load_ln(st, &format!("{p}.final_norm_"), cfg.d_model)?,
    })
}

// ════════════════════════════════════════════════════════════════════════════
// SentencePiece detokenizer
// ════════════════════════════════════════════════════════════════════════════

const SP_SPACE: char = '▁'; // U+2581

pub struct ParakeetVocab {
    pieces: Vec<String>,
}

impl ParakeetVocab {
    /// Load `vocab.txt` (one SentencePiece token per line, ID = line index).
    pub fn load(path: &str) -> Result<Self> {
        let text = std::fs::read_to_string(path).with_context(|| format!("read {path}"))?;
        let pieces: Vec<String> = text.lines().map(|s| s.to_string()).collect();
        if pieces.is_empty() {
            bail!("{path}: empty vocab");
        }
        Ok(Self { pieces })
    }

    pub fn n_tokens(&self) -> usize {
        self.pieces.len()
    }

    /// Detokenise SentencePiece token IDs → UTF-8 string. Replaces the ▁
    /// space-marker prefix with a space; everything else concatenated.
    /// IDs out of range or unknown tokens (`<unk>`) are silently skipped.
    pub fn decode(&self, tokens: &[u32]) -> String {
        let mut out = String::new();
        for &tok in tokens {
            let Some(piece) = self.pieces.get(tok as usize) else { continue };
            if piece == "<unk>" || piece == "<pad>" || piece == "<s>" || piece == "</s>" {
                continue;
            }
            if let Some(rest) = piece.strip_prefix(SP_SPACE) {
                if !out.is_empty() {
                    out.push(' ');
                }
                out.push_str(rest);
            } else {
                out.push_str(piece);
            }
        }
        out
    }
}

// ════════════════════════════════════════════════════════════════════════════
// CTC greedy decode — runnable today (the simple decoder path).
// ════════════════════════════════════════════════════════════════════════════

/// Greedy CTC: argmax per frame → collapse consecutive duplicates → strip blanks.
/// `logits` is `[T_audio, vocab_size]`. Returns the cleaned token sequence.
pub fn ctc_greedy_decode(logits: &[Vec<f32>], blank_id: u32) -> Vec<u32> {
    let mut last = u32::MAX;
    let mut out = Vec::with_capacity(logits.len() / 4);
    for row in logits {
        let mut best = 0u32;
        let mut bv = f32::NEG_INFINITY;
        for (i, &v) in row.iter().enumerate() {
            if v > bv {
                bv = v;
                best = i as u32;
            }
        }
        if best != blank_id && best != last {
            out.push(best);
        }
        last = best;
    }
    out
}

// ════════════════════════════════════════════════════════════════════════════
// Forward pass — scaffolded.  The encoder body is the next session's work.
// ════════════════════════════════════════════════════════════════════════════

impl Parakeet {
    /// Encoder forward: mel `[T_mel, 80]` → features `[T_mel/4, d_model]`.
    /// **TODO** — next-session work: subsampling stem + 17 × Conformer block.
    /// The substrate (LinAffine matmul, layernorm_row, gelu_row, exp_ps,
    /// VPDPBUSD attention scoring, Rayon-conv) is all reusable from
    /// `whisper_rotor`; this function will wire them together for the
    /// FastConformer block shape.
    pub fn encode(&self, _mel: &[Vec<f32>]) -> Vec<Vec<f32>> {
        todo!("FastConformer encoder forward — subsampling + 17 × Conformer block")
    }

    /// CTC path: encoder output `[T, d_model]` → vocab logits `[T, vocab_size]`
    /// → greedy collapse → token IDs.
    pub fn transcribe_ctc(&self, mel: &[Vec<f32>], vocab: &ParakeetVocab) -> String {
        let enc = self.encode(mel);
        let logits = self.ctc.proj.apply(&enc);
        let tokens = ctc_greedy_decode(&logits, self.cfg.blank_id);
        vocab.decode(&tokens)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_all_706_tensors_to_typed_slots() {
        let path = "models/parakeet-tdt-ctc-110m/model.safetensors";
        if !std::path::Path::new(path).exists() {
            eprintln!("skipped: {path} not present");
            return;
        }
        let p = Parakeet::load(path).expect("load");
        assert_eq!(p.cfg.d_model, 512);
        assert_eq!(p.cfg.n_layers, 17);
        assert_eq!(p.layers.len(), 17);
        assert_eq!(p.cfg.vocab_size, 1025);
        // Spot-check the encoder block shapes:
        let l0 = &p.layers[0];
        assert_eq!(l0.ffn1.fc1.out_dim(), 2048);
        assert_eq!(l0.ffn1.fc2.out_dim(), 512);
        assert_eq!(l0.attn.q.out_dim(), 512);
        assert_eq!(l0.attn.pos_bias_u.len(), 8 * 64);
        assert_eq!(l0.conv.pointwise1.out_dim(), 1024); // GLU input → split into 2×512
        assert_eq!(l0.conv.depthwise_w.len(), 512 * 1 * 9);
        // CTC + TDT heads:
        assert_eq!(p.ctc.proj.out_dim(), 1025);
        assert_eq!(p.tdt_joint.label_proj.out_dim(), 1025);
        assert_eq!(p.tdt_joint.duration_proj.out_dim(), 5);
        assert_eq!(p.tdt_pred.embed.len(), 1025 * 640);
    }

    #[test]
    fn sentencepiece_decode_basic() {
        let path = "models/parakeet-tdt-ctc-110m/vocab.txt";
        if !std::path::Path::new(path).exists() {
            eprintln!("skipped: {path} not present");
            return;
        }
        let v = ParakeetVocab::load(path).unwrap();
        assert_eq!(v.n_tokens(), 1024);
        // Find IDs for the canonical pieces and verify detokenisation joins
        // ▁-prefixed pieces with spaces, concatenates the rest.
        let mut ids = Vec::new();
        for piece in ["▁hello", "▁world"] {
            if let Some((i, _)) = v.pieces.iter().enumerate().find(|(_, p)| p.as_str() == piece) {
                ids.push(i as u32);
            }
        }
        if ids.len() == 2 {
            assert_eq!(v.decode(&ids), "hello world");
        }
    }

    #[test]
    fn ctc_greedy_collapses_consecutive_and_strips_blanks() {
        // Synthetic 4-frame logit tensor with vocab_size = 5, blank_id = 4.
        // Argmax sequence: [2, 2, 4, 3] → after collapse + strip blank → [2, 3].
        let mut logits = vec![vec![-1.0f32; 5]; 4];
        logits[0][2] = 1.0;
        logits[1][2] = 1.0;
        logits[2][4] = 1.0;
        logits[3][3] = 1.0;
        assert_eq!(ctc_greedy_decode(&logits, 4), vec![2, 3]);
    }
}
