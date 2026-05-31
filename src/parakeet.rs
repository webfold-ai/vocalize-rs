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
//! ## Scope
//!
//! Loader maps all 706 tensors to typed slots. The full encoder forward
//! (subsampling stem + 17 Conformer blocks: macaron FFNs, Transformer-XL
//! relative-position MHA, GLU/depthwise/BatchNorm conv module) and the CTC
//! decoder (greedy collapse) are implemented and exercised by
//! `bin/parakeet_test` and the `--parakeet` CLI flag in `vocalize`. The TDT
//! decoder (prediction LSTM + joint network + autoregressive duration emit)
//! is the next addition; CTC ships today.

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
    pub subsample_factor: usize, // 8 (3 × stride-2 in both dims)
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
        subsample_factor: 8,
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
// NeMo-compatible mel preprocessing.
// ════════════════════════════════════════════════════════════════════════════

/// NeMo's `log_guard` epsilon (`2^-24`) — the log floor that replaces our
/// frontend's `1e-10`.
pub const PARAKEET_LOG_GUARD: f32 = 5.960_464_5e-8;

/// 80-bin log-mel + per-feature (mean/std) normalisation across the utterance,
/// matching NeMo's `AudioToMelSpectrogramPreprocessor` defaults.
///
/// Pipeline: reuse our existing 80-mel front-end (n_fft=512, hop=160, win=400,
/// same as parakeet) → unwind the natural-log step → re-log with NeMo's
/// `log_guard = 2^-24` → subtract per-bin mean → divide by per-bin std.
///
/// The two-step log undo/redo is cheap (~1 ms on JFK) and avoids the
/// `1e-10` floor our whisper front-end uses, which slightly perturbs the
/// silence frames the encoder sees and matters for short utterances.
pub fn parakeet_logmel(signal: &[f32]) -> Vec<Vec<f32>> {
    let fe = crate::dsp::MelFrontend::new_16k_mels(80);
    let mut x = fe.logmel(signal);
    let t = x.len();
    if t == 0 {
        return x;
    }
    let n = x[0].len();
    // Reverse whisper's `ln(power + 1e-10)` and apply NeMo's `ln(power + 2^-24)`.
    for row in x.iter_mut() {
        for v in row.iter_mut() {
            let power = v.exp();
            *v = (power + PARAKEET_LOG_GUARD).ln();
        }
    }
    // Per-feature mean/std normalisation (subtract mean, divide by std per mel bin).
    for mi in 0..n {
        let mut sum = 0.0f32;
        for ti in 0..t {
            sum += x[ti][mi];
        }
        let mean = sum / t as f32;
        let mut var = 0.0f32;
        for ti in 0..t {
            let d = x[ti][mi] - mean;
            var += d * d;
        }
        let std = (var / t as f32 + 1e-5).sqrt();
        for ti in 0..t {
            x[ti][mi] = (x[ti][mi] - mean) / std;
        }
    }
    x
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
    /// Encoder forward: mel `[T_mel, 80]` → features `[T_mel/8, d_model]`.
    /// Subsampling stem (3× stride-2 conv) + 17 × Conformer block.
    pub fn encode(&self, mel: &[Vec<f32>]) -> Vec<Vec<f32>> {
        // ── 1. Subsampling: [T, 80] → [T/8, d_model] ──
        let seq = self.forward_subsampling(mel);
        let mut x = seq;

        // ── 2. Sinusoidal positional embeddings (Transformer-XL: 2L-1 positions) ──
        let t_seq = x.len();
        let d_model = self.cfg.d_model;
        let pos_emb = sinusoidal_pos_emb_xl(t_seq, d_model);

        // ── 3. 17 × Conformer block ──
        for layer in &self.layers {
            x = self.forward_conformer_block(x, layer, &pos_emb);
        }
        x
    }

    fn forward_subsampling(&self, mel: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let s = &self.subsampling;
        let t_mel = mel.len();
        let f_mel = self.cfg.n_mels; // 80
        // Layout: flat [C, T, F] row-major.
        let mut x = vec![0.0f32; 1 * t_mel * f_mel];
        for ti in 0..t_mel {
            for fi in 0..f_mel {
                x[ti * f_mel + fi] = mel[ti][fi];
            }
        }
        // conv1: 1→256, k=3×3, stride=(2,2), pad=(1,1) → [256, T/2, 40]
        let (mut y, mut t, mut f) =
            conv2d_full(&x, 1, t_mel, f_mel, &s.conv1_w, &s.conv1_b, 256, 3, 3, 2, 2, 1, 1);
        relu_inplace(&mut y);
        // dw1: depthwise 256, k=3×3, stride=(2,2), pad=(1,1) → [256, T/4, 20]
        let (mut y, t1, f1) =
            conv2d_depthwise(&y, 256, t, f, &s.dw1_w, &s.dw1_b, 3, 3, 2, 2, 1, 1);
        t = t1; f = f1;
        // conv2: 256→256, 1×1
        let (mut y, t2, f2) =
            conv2d_pointwise(&y, 256, t, f, &s.conv2_w, &s.conv2_b, 256);
        t = t2; f = f2;
        relu_inplace(&mut y);
        // dw2: depthwise 256, stride=(2,2), pad=(1,1)
        let (mut y, t3, f3) =
            conv2d_depthwise(&y, 256, t, f, &s.dw2_w, &s.dw2_b, 3, 3, 2, 2, 1, 1);
        t = t3; f = f3;
        // conv3: 256→256, 1×1
        let (mut y, t4, f4) =
            conv2d_pointwise(&y, 256, t, f, &s.conv3_w, &s.conv3_b, 256);
        t = t4; f = f4;
        relu_inplace(&mut y);
        // Permute [256, T/8, F/8] → [T/8, 256·F/8] = [T/8, 2560].
        let c = 256;
        let mut perm: Vec<Vec<f32>> = vec![vec![0.0f32; c * f]; t];
        for ci in 0..c {
            for ti in 0..t {
                for fi in 0..f {
                    perm[ti][ci * f + fi] = y[ci * t * f + ti * f + fi];
                }
            }
        }
        // proj: 2560 → d_model
        s.proj.apply(&perm)
    }

    fn forward_conformer_block(
        &self,
        mut x: Vec<Vec<f32>>,
        layer: &ConformerLayer,
        pos_emb: &[Vec<f32>],
    ) -> Vec<Vec<f32>> {
        // ffn1: x = x + 0.5 · ffn(norm(x))
        x = add_scaled_residual(&x, &ffn_forward(&layer.ffn1, &x), 0.5);
        // attn: x = x + relpos_attn(norm(x))
        let attn_out = relpos_mha(&layer.attn, &x, pos_emb, self.cfg.n_heads, self.cfg.head_dim);
        x = add_residual(&x, &attn_out);
        // conv: x = x + conv_module(x)
        let conv_out = conv_module_forward(&layer.conv, &x, self.cfg.conv_kernel);
        x = add_residual(&x, &conv_out);
        // ffn2: x = x + 0.5 · ffn(norm(x))
        x = add_scaled_residual(&x, &ffn_forward(&layer.ffn2, &x), 0.5);
        // final_norm
        layer.final_norm.apply(&x)
    }

    /// CTC path: encoder output `[T, d_model]` → vocab logits `[T, vocab_size]`
    /// → greedy collapse → token IDs.
    pub fn transcribe_ctc(&self, mel: &[Vec<f32>], vocab: &ParakeetVocab) -> String {
        let enc = self.encode(mel);
        let logits = self.ctc.proj.apply(&enc);
        let tokens = ctc_greedy_decode(&logits, self.cfg.blank_id);
        vocab.decode(&tokens)
    }

    /// TDT path: encoder output → prediction-LSTM-augmented joint → greedy
    /// (token, duration) emit. Same encoder as the CTC path; the difference
    /// is the decoder. Significantly better punctuation/casing than CTC
    /// because the prediction LSTM models token-to-token dependence.
    pub fn transcribe_tdt(&self, mel: &[Vec<f32>], vocab: &ParakeetVocab) -> String {
        let enc = self.encode(mel);
        let tokens = tdt_greedy_decode(self, &enc);
        vocab.decode(&tokens)
    }
}

// ════════════════════════════════════════════════════════════════════════════
// TDT greedy decode — token-and-duration transducer with prediction LSTM.
// ════════════════════════════════════════════════════════════════════════════

/// Per-frame symbol-emit cap. Matches NeMo's default; tight enough that a
/// degenerate prediction network can't lock the decoder in an infinite loop,
/// loose enough that one frame can emit multiple sub-word pieces.
const TDT_MAX_SYMBOLS_PER_STEP: usize = 10;

/// TDT greedy decoder.
///
/// Algorithm (1:1 with parakeet.cpp's `tdt_greedy_decode`):
///
/// 1. Pre-project the whole encoder output: `enc_proj_all = enc_proj(enc)`
///    once — the rest of the joint reuses these rows.
/// 2. Walk encoder frames `t = 0..T`.
/// 3. At each frame, up to `TDT_MAX_SYMBOLS_PER_STEP` emit attempts:
///    - LSTM step on the last emitted token (or `blank_id` at start)
///    - Joint: `relu(enc_proj_t + pred_proj(h))` → label_proj + duration_proj
///    - argmax over labels + argmax over durations (duration index ∈ 0..4,
///      mapping directly to frames-to-skip).
///    - If label is blank: roll back LSTM state, advance `t` by `max(skip,1)`.
///    - Else: emit, advance `t` by `skip` (which can be 0 → stay on this
///      frame and emit again, bounded by the per-step cap).
/// 4. If a frame produced no emits and no skip, force `t += 1` to make
///    progress.
///
/// `durations[i] = i` for the standard parakeet-tdt config (n_durations=5).
pub fn tdt_greedy_decode(model: &Parakeet, enc: &[Vec<f32>]) -> Vec<u32> {
    let cfg = &model.cfg;
    let blank = cfg.blank_id;
    let hidden = cfg.tdt_pred_hidden;
    let joint_dim = cfg.tdt_joint_dim;
    let vocab = cfg.vocab_size;
    let n_dur = cfg.tdt_n_durations;
    let total_frames = enc.len();
    let mut out: Vec<u32> = Vec::with_capacity(total_frames / 2);

    // Pre-project every encoder frame; the joint reuses these rows per emit.
    let enc_proj_all = model.tdt_joint.enc_proj.apply(enc);

    // LSTM state — single-cell, zero-initialised per utterance.
    let mut h = vec![0.0f32; hidden];
    let mut c = vec![0.0f32; hidden];
    let mut h_save = vec![0.0f32; hidden];
    let mut c_save = vec![0.0f32; hidden];
    let mut last_token: u32 = blank;

    // Scratch buffers (re-used across every emit attempt — saves ~30·N
    // small-Vec allocations on a JFK-length utterance).
    let mut pred_t = vec![0.0f32; joint_dim];
    let mut joint = vec![0.0f32; joint_dim];
    let mut label_logits = vec![0.0f32; vocab];
    let mut dur_logits = vec![0.0f32; n_dur];

    let mut t = 0usize;
    while t < total_frames {
        let enc_t = &enc_proj_all[t];

        let mut frame_advanced = false;
        for _sym in 0..TDT_MAX_SYMBOLS_PER_STEP {
            // Snapshot LSTM state so we can roll back if this turn was a blank.
            h_save.copy_from_slice(&h);
            c_save.copy_from_slice(&c);

            // Embedding lookup + LSTM step on the last emitted (or seed) token.
            let embed_row = &model.tdt_pred.embed
                [(last_token as usize) * hidden..((last_token as usize) + 1) * hidden];
            lstm_step(&model.tdt_pred, embed_row, &mut h, &mut c);

            // Joint: relu(enc_proj_t + pred_proj(h)) → (label_logits, dur_logits)
            model.tdt_joint.pred_proj.frame(&h, &mut pred_t);
            for k in 0..joint_dim {
                let v = enc_t[k] + pred_t[k];
                joint[k] = if v > 0.0 { v } else { 0.0 };
            }
            model.tdt_joint.label_proj.frame(&joint, &mut label_logits);
            model.tdt_joint.duration_proj.frame(&joint, &mut dur_logits);

            let token_id = argmax(&label_logits) as u32;
            let dur_idx = argmax(&dur_logits);
            // For parakeet-tdt-ctc-110m, durations[i] = i (n_durations = 5).
            let skip = dur_idx;

            if token_id == blank {
                // Blank: roll back the LSTM step, advance time.
                h.copy_from_slice(&h_save);
                c.copy_from_slice(&c_save);
                t += skip.max(1);
                frame_advanced = true;
                break;
            }

            // Emit and update last_token (LSTM state stays applied).
            out.push(token_id);
            last_token = token_id;

            if skip > 0 {
                t += skip;
                frame_advanced = true;
                break;
            }
            // skip == 0 with non-blank emit → stay on this frame, emit again
            // (sub-word piece chain), bounded by TDT_MAX_SYMBOLS_PER_STEP.
        }

        if !frame_advanced {
            t += 1;
        }
    }
    out
}

/// Single-cell LSTM forward step. Mirrors PyTorch `nn.LSTMCell` gate order:
/// chunks `[i, f, g, o]` from a `4·H` pre-activation, then
/// `c' = σ(f)·c + σ(i)·tanh(g)`, `h' = σ(o)·tanh(c')`.
///
/// `x` is the embedded last-token row (length H); `h`, `c` are mutated in
/// place. The two `[4·H, H]` matmuls run row-parallel via Rayon with an
/// AVX2+FMA inner dot product — at H=640 each matmul is ~1.6 M MACs and
/// the row-independent work fits Rayon's `par_chunks_mut` pattern.
fn lstm_step(pred: &TdtPrediction, x: &[f32], h: &mut [f32], c: &mut [f32]) {
    use rayon::prelude::*;
    let hh = h.len();
    debug_assert_eq!(x.len(), hh);
    debug_assert_eq!(c.len(), hh);
    let four_h = 4 * hh;

    let mut gates = vec![0.0f32; four_h];
    // Snapshot h before mutating; the closures capture it as a borrow.
    // We then read x and pre.input_proj_w / pre.hidden_proj_w inside each row.
    let in_w = &pred.input_proj_w;
    let in_b = &pred.input_proj_b;
    let hd_w = &pred.hidden_proj_w;
    let hd_b = pred.hidden_proj_b.as_deref();
    let h_ro: &[f32] = h;
    let x_ro: &[f32] = x;

    // gates[r] = (input_proj_w[r,:] · x + input_proj_b[r])
    //          + (hidden_proj_w[r,:] · h + hidden_proj_b[r])
    // Row-parallel: each row is an independent (4H+H) f32 dot + bias add.
    gates
        .par_iter_mut()
        .enumerate()
        .for_each(|(r, gate)| {
            let row_in = &in_w[r * hh..(r + 1) * hh];
            let row_hd = &hd_w[r * hh..(r + 1) * hh];
            let mut acc = in_b[r];
            if let Some(b) = hd_b {
                acc += b[r];
            }
            acc += crate::whisper_rotor::dot_f32_pub(row_in, x_ro, hh);
            acc += crate::whisper_rotor::dot_f32_pub(row_hd, h_ro, hh);
            *gate = acc;
        });

    // Split into [i | f | g | o] and apply.
    for k in 0..hh {
        let i = sigmoid_scalar(gates[k]);
        let f = sigmoid_scalar(gates[hh + k]);
        let g = gates[2 * hh + k].tanh();
        let o = sigmoid_scalar(gates[3 * hh + k]);
        let cn = f * c[k] + i * g;
        c[k] = cn;
        h[k] = o * cn.tanh();
    }
}

#[inline]
fn sigmoid_scalar(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn argmax(v: &[f32]) -> usize {
    let mut bi = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > bv {
            bv = x;
            bi = i;
        }
    }
    bi
}

// ════════════════════════════════════════════════════════════════════════════
// Encoder forward helpers
// ════════════════════════════════════════════════════════════════════════════

#[inline]
fn silu_scalar(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn relu_inplace(x: &mut [f32]) {
    for v in x.iter_mut() {
        if *v < 0.0 {
            *v = 0.0;
        }
    }
}

fn add_residual(a: &[Vec<f32>], b: &[Vec<f32>]) -> Vec<Vec<f32>> {
    a.iter()
        .zip(b)
        .map(|(ar, br)| ar.iter().zip(br).map(|(x, y)| x + y).collect())
        .collect()
}

fn add_scaled_residual(a: &[Vec<f32>], b: &[Vec<f32>], scale: f32) -> Vec<Vec<f32>> {
    a.iter()
        .zip(b)
        .map(|(ar, br)| ar.iter().zip(br).map(|(x, y)| x + scale * y).collect())
        .collect()
}

/// Macaron half-FF: norm → fc1 → SiLU → fc2.  Returns the residual contribution
/// (caller adds 0.5 · result to the input).
fn ffn_forward(b: &FfnBlock, x: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let h = b.norm.apply(x);
    let mut h = b.fc1.apply(&h);
    for row in h.iter_mut() {
        for v in row.iter_mut() {
            *v = silu_scalar(*v);
        }
    }
    b.fc2.apply(&h)
}

/// Conformer convolution module: norm → pointwise1 (GLU) → depthwise → BN
/// → SiLU → pointwise2.  Returns the residual contribution.
fn conv_module_forward(c: &ConvBlock, x: &[Vec<f32>], kernel: usize) -> Vec<Vec<f32>> {
    let t = x.len();
    let d = c.bn_w.len();
    let h = c.norm.apply(x);
    // pointwise1: d → 2d, then GLU split: out = a * sigmoid(b)
    let h = c.pointwise1.apply(&h); // [t, 2d]
    let mut g = vec![vec![0.0f32; d]; t];
    for ti in 0..t {
        for di in 0..d {
            let a = h[ti][di];
            let bv = h[ti][d + di];
            g[ti][di] = a / (1.0 + (-bv).exp()) * 1.0; // a * sigmoid(b)
            g[ti][di] = a * (1.0 / (1.0 + (-bv).exp()));
        }
    }
    // depthwise conv 1D over time with kernel=9 pad=4 stride=1
    // Layout: g[t][d] → conv each channel independently along t.
    let pad = kernel / 2; // 4
    let mut conv_out = vec![vec![0.0f32; d]; t];
    for to in 0..t {
        for di in 0..d {
            let mut acc = c.depthwise_b[di];
            for k in 0..kernel {
                let ti = to as isize + k as isize - pad as isize;
                if ti < 0 || ti as usize >= t {
                    continue;
                }
                acc += c.depthwise_w[di * kernel + k] * g[ti as usize][di];
            }
            conv_out[to][di] = acc;
        }
    }
    // BatchNorm (inference) + SiLU per element.  BN: (x - mean) / sqrt(var + eps) * γ + β
    let bn_eps = 1e-5f32;
    for ti in 0..t {
        for di in 0..d {
            let mean = c.bn_running_mean[di];
            let var = c.bn_running_var[di];
            let normed = (conv_out[ti][di] - mean) / (var + bn_eps).sqrt();
            let scaled = normed * c.bn_w[di] + c.bn_b[di];
            conv_out[ti][di] = silu_scalar(scaled);
        }
    }
    // pointwise2: d → d
    c.pointwise2.apply(&conv_out)
}

/// Transformer-XL relative-position MHA forward.
/// Produces `Q + pos_bias_u` content-attention `Q·K^T` plus `Q + pos_bias_v`
/// positional-attention `Q·P^T` (with relative-shift to align), softmax over
/// the sum, weighted V, output projection.
fn relpos_mha(
    attn: &AttnBlock,
    x: &[Vec<f32>],
    pos_emb: &[Vec<f32>],
    n_heads: usize,
    head_dim: usize,
) -> Vec<Vec<f32>> {
    let t = x.len();
    let d = n_heads * head_dim;
    let scale = (head_dim as f32).sqrt().recip();

    let xn = attn.norm.apply(x);
    let q_all = attn.q.apply(&xn);
    let k_all = attn.k.apply(&xn);
    let v_all = attn.v.apply(&xn);
    // pos_proj: pos_emb [2L-1, d] → [2L-1, d]
    let p_all = attn.pos_proj.apply(pos_emb);
    let pos_len = p_all.len();

    let mut out = vec![vec![0.0f32; d]; t];
    let mut scores = vec![0.0f32; t];
    let mut pos_scores = vec![0.0f32; pos_len];
    for h in 0..n_heads {
        let off = h * head_dim;
        let u = &attn.pos_bias_u[h * head_dim..(h + 1) * head_dim];
        let v_bias = &attn.pos_bias_v[h * head_dim..(h + 1) * head_dim];
        for ti in 0..t {
            let qi = &q_all[ti][off..off + head_dim];
            // q + u, q + v
            let mut q_u = [0.0f32; 64];
            let mut q_v = [0.0f32; 64];
            for j in 0..head_dim {
                q_u[j] = qi[j] + u[j];
                q_v[j] = qi[j] + v_bias[j];
            }
            // AC: (q + u) · k_s for all s
            let mut max_s = f32::NEG_INFINITY;
            for ks in 0..t {
                let kv = &k_all[ks][off..off + head_dim];
                let mut s = 0.0f32;
                for j in 0..head_dim {
                    s += q_u[j] * kv[j];
                }
                scores[ks] = s * scale;
            }
            // BD: (q + v) · p_r for all r
            for r in 0..pos_len {
                let pr = &p_all[r][off..off + head_dim];
                let mut s = 0.0f32;
                for j in 0..head_dim {
                    s += q_v[j] * pr[j];
                }
                pos_scores[r] = s * scale;
            }
            // Add BD to AC with relative shift:
            //   pos_emb is laid out for relative offsets [-(T-1), …, +(T-1)],
            //   length pos_len = 2T-1. For query position ti, the relative
            //   offset to key position ks is (ks - ti), index = ks - ti + (T - 1).
            let offset = (t as isize - 1) - ti as isize;
            for ks in 0..t {
                let r = (ks as isize + offset) as usize;
                let r = r.min(pos_len - 1);
                scores[ks] += pos_scores[r];
                if scores[ks] > max_s {
                    max_s = scores[ks];
                }
            }
            // Stable softmax
            let mut sum = 0.0f32;
            for sk in scores.iter_mut() {
                *sk = (*sk - max_s).exp();
                sum += *sk;
            }
            let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
            let o_ti = &mut out[ti][off..off + head_dim];
            for ks in 0..t {
                let w = scores[ks] * inv;
                let vv = &v_all[ks][off..off + head_dim];
                for j in 0..head_dim {
                    o_ti[j] += w * vv[j];
                }
            }
        }
    }
    // Output projection.
    attn.o.apply(&out)
}

/// Sinusoidal positional embeddings for Transformer-XL: length 2T-1, d_model.
/// Index r corresponds to relative offset (T - 1 - r) — i.e. r=0 is +(T-1),
/// r=T-1 is 0, r=2T-2 is -(T-1). Matches NeMo's `RelPositionalEncoding`.
fn sinusoidal_pos_emb_xl(t_seq: usize, d_model: usize) -> Vec<Vec<f32>> {
    let pos_len = 2 * t_seq - 1;
    let mut out = vec![vec![0.0f32; d_model]; pos_len];
    for r in 0..pos_len {
        let rel_pos = (t_seq as isize - 1 - r as isize) as f32;
        for di in 0..(d_model / 2) {
            let denom = 10000f32.powf(2.0 * di as f32 / d_model as f32);
            let angle = rel_pos / denom;
            out[r][2 * di] = angle.sin();
            out[r][2 * di + 1] = angle.cos();
        }
    }
    out
}

// ────────────────────────── 2D convolution helpers ──────────────────────────

/// Full 2D conv with channels-first row-major: x[c_in*T*F + t*F + f].
/// Weight: w[c_out * c_in * k_t * k_f]. Bias: b[c_out].
fn conv2d_full(
    x: &[f32], c_in: usize, t: usize, f: usize,
    w: &[f32], b: &[f32],
    c_out: usize, k_t: usize, k_f: usize,
    s_t: usize, s_f: usize, p_t: usize, p_f: usize,
) -> (Vec<f32>, usize, usize) {
    use rayon::prelude::*;
    let t_out = (t + 2 * p_t).saturating_sub(k_t) / s_t + 1;
    let f_out = (f + 2 * p_f).saturating_sub(k_f) / s_f + 1;
    let mut y = vec![0.0f32; c_out * t_out * f_out];
    y.par_chunks_mut(t_out * f_out).enumerate().for_each(|(co, plane)| {
        for to in 0..t_out {
            for fo in 0..f_out {
                let mut acc = b[co];
                for ci in 0..c_in {
                    let w_off = ((co * c_in + ci) * k_t) * k_f;
                    for kt in 0..k_t {
                        let ti = to * s_t + kt;
                        if ti < p_t { continue; }
                        let ti = ti - p_t;
                        if ti >= t { continue; }
                        for kf in 0..k_f {
                            let fi = fo * s_f + kf;
                            if fi < p_f { continue; }
                            let fi = fi - p_f;
                            if fi >= f { continue; }
                            acc += w[w_off + kt * k_f + kf] * x[ci * t * f + ti * f + fi];
                        }
                    }
                }
                plane[to * f_out + fo] = acc;
            }
        }
    });
    (y, t_out, f_out)
}

/// Depthwise 2D conv: one filter per channel. Weight shape [C, 1, k_t, k_f].
fn conv2d_depthwise(
    x: &[f32], c: usize, t: usize, f: usize,
    w: &[f32], b: &[f32],
    k_t: usize, k_f: usize,
    s_t: usize, s_f: usize, p_t: usize, p_f: usize,
) -> (Vec<f32>, usize, usize) {
    use rayon::prelude::*;
    let t_out = (t + 2 * p_t).saturating_sub(k_t) / s_t + 1;
    let f_out = (f + 2 * p_f).saturating_sub(k_f) / s_f + 1;
    let mut y = vec![0.0f32; c * t_out * f_out];
    y.par_chunks_mut(t_out * f_out).enumerate().for_each(|(ci, plane)| {
        let w_off = ci * k_t * k_f;
        for to in 0..t_out {
            for fo in 0..f_out {
                let mut acc = b[ci];
                for kt in 0..k_t {
                    let ti = to * s_t + kt;
                    if ti < p_t { continue; }
                    let ti = ti - p_t;
                    if ti >= t { continue; }
                    for kf in 0..k_f {
                        let fi = fo * s_f + kf;
                        if fi < p_f { continue; }
                        let fi = fi - p_f;
                        if fi >= f { continue; }
                        acc += w[w_off + kt * k_f + kf] * x[ci * t * f + ti * f + fi];
                    }
                }
                plane[to * f_out + fo] = acc;
            }
        }
    });
    (y, t_out, f_out)
}

/// Pointwise 1×1 2D conv: weight shape [C_out, C_in, 1, 1].
fn conv2d_pointwise(
    x: &[f32], c_in: usize, t: usize, f: usize,
    w: &[f32], b: &[f32],
    c_out: usize,
) -> (Vec<f32>, usize, usize) {
    use rayon::prelude::*;
    let mut y = vec![0.0f32; c_out * t * f];
    y.par_chunks_mut(t * f).enumerate().for_each(|(co, plane)| {
        for to in 0..t {
            for fo in 0..f {
                let mut acc = b[co];
                for ci in 0..c_in {
                    acc += w[co * c_in + ci] * x[ci * t * f + to * f + fo];
                }
                plane[to * f + fo] = acc;
            }
        }
    });
    (y, t, f)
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
