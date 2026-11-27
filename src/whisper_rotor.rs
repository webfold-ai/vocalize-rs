//! **whisper-tiny.en weights, loaded onto the rotor.** Zero retraining: every matrix
//! whisper learned is kept bit-identical (Conv1d stems, MLP fc1/fc2, LayerNorm γ/β,
//! token + position embeddings, the four projection matrices W_Q/W_K/W_V/W_O per
//! attention block). Only the *operation* of attention is reexpressed — softmax(QK^T/√d)V
//! is replaced by the grade-0 product kernel φ(Q)·(Σ φ(K)⊗V)/φ(Q)·Σ φ(K), which gives an
//! O(N) recurrent (fixed-state) form using THE SAME W_Q/W_K/W_V. The framework already
//! has a proof of this collapse in `[[reference-on-attention-rotor]]` (SAM ViT blocks
//! 8.3 s → 0.73 s on a 3060, e2e accuracy beats the original).
//!
//! This file is the **load + layout** half: parse `model.safetensors`, slot every
//! tensor into the rotor architecture, quantise the linear maps to INT8 symmetric
//! (`Affine`) so the inference path inherits the existing AVX2+Rayon dot-product
//! fast path. The forward pass (encoder conv → linear-attention rotor encoder →
//! autoregressive linear-attention decoder → vocab logits → BPE greedy decode) lives
//! in `forward.rs` siblings to be added in the next iteration.
//!
//! Source-of-truth tensor names come from running
//!   `cargo run --release --bin whisper_inspect -- models/whisper-tiny.en/model.safetensors`
//! against an upstream HuggingFace whisper safetensors. The naming matches HF's
//! `transformers.WhisperModel` exactly: `model.encoder.layers.{i}.…`,
//! `model.decoder.layers.{i}.…`, `model.{en,de}coder.layer_norm.{weight,bias}`,
//! `proj_out` is TIED to `model.decoder.embed_tokens.weight^T`.

use crate::model::{Affine, Normalize};
use crate::q4_0::AffineQ4_0;
use crate::vnni::AffineVnni;
use anyhow::{anyhow, Context, Result};
use safetensors::SafeTensors;

/// Storage + matmul variant for the rotor's linear layers.
///   * **Int8**       — current production: i8 weights × f32 activations,
///                      AVX2 + FMA on f32 inputs.
///   * **Q4_0**       — block-quant of weights (4 b/value + per-32-block f16
///                      scale).  Parity with Int8 on tiny.en (compute-bound).
///   * **Vnni**       — i8 weights × i8 activations via AVX-VNNI `VPDPBUSD`.
///                      Whisper.cpp's hidden edge on Alder Lake+.  Per-frame
///                      activation quantisation amortised against the matmul
///                      savings.
pub enum LinAffine {
    Int8(Affine),
    Q4_0(AffineQ4_0),
    Vnni(AffineVnni),
}

impl LinAffine {
    /// Batch apply to a frame sequence; the variant dispatches to its
    /// SIMD+Rayon hot path.
    pub fn apply(&self, seq: &[Vec<f32>]) -> Vec<Vec<f32>> {
        match self {
            Self::Int8(a) => a.apply(seq),
            Self::Q4_0(a) => a.apply(seq),
            Self::Vnni(a) => a.apply(seq),
        }
    }

    /// Out_dim for sanity-checks at attention head splitting time.
    pub fn out_dim(&self) -> usize {
        match self {
            Self::Int8(a) => a.out_dim,
            Self::Q4_0(a) => a.out_dim,
            Self::Vnni(a) => a.out_dim,
        }
    }

    /// Reconstruct the f32 weight matrix [out_dim, in_dim] from whatever
    /// quantised form the LinAffine holds. Used by the GPU loader to
    /// re-pack as f16 for the linear_f16w kernel.
    pub fn dequantise(&self) -> Vec<f32> {
        match self {
            Self::Int8(a) => a.dequantise(),
            Self::Q4_0(a) => a.dequantise(),
            Self::Vnni(_) => panic!("LinAffine::Vnni doesn't expose dequantise; parakeet loader uses Int8/Q4_0"),
        }
    }

    /// Owned-copy bias accessor.
    pub fn bias_vec(&self) -> Vec<f32> {
        match self {
            Self::Int8(a) => a.bias_vec(),
            Self::Q4_0(a) => a.bias_vec(),
            Self::Vnni(_) => panic!("LinAffine::Vnni doesn't expose bias_vec; parakeet loader uses Int8/Q4_0"),
        }
    }

    /// Single-row apply: `out[..out_dim] = self · x + bias`. Avoids the
    /// per-call `[x.to_vec()]` clone + result `Vec<Vec<f32>>` allocation that
    /// the batch `apply` incurs for one-row callers (e.g. autoregressive
    /// decoders). The caller pre-allocates `out`.
    pub fn frame(&self, x: &[f32], out: &mut [f32]) {
        match self {
            Self::Int8(a) => a.frame(x, out),
            Self::Q4_0(a) => a.frame(x, out),
            Self::Vnni(a) => a.frame(x, out),
        }
    }
}

// ════════════════════════════════════════════════════════════════════════════
// Config — pulled from the upstream config.json. tiny.en is fixed-shape so the
// numeric fields are constants; keeping them in a struct lets us swap to base/small
// without changing the forward pass.
// ════════════════════════════════════════════════════════════════════════════

#[derive(Clone, Copy, Debug)]
pub struct WhisperConfig {
    pub n_mels: usize,                // 80
    pub d_model: usize,               // 384
    pub n_heads: usize,               // 6
    pub head_dim: usize,              // 64 (= d_model / n_heads)
    pub ffn_dim: usize,               // 1536
    pub n_encoder_layers: usize,      // 4
    pub n_decoder_layers: usize,      // 4
    pub vocab_size: usize,            // 51864
    pub max_source_positions: usize,  // 1500 (= 30 s × 50 Hz post-conv frames)
    pub max_target_positions: usize,  // 448
}

impl WhisperConfig {
    /// The tiny.en shape, hard-coded. Matches `models/whisper-tiny.en/config.json`.
    pub const TINY_EN: Self = Self {
        n_mels: 80,
        d_model: 384,
        n_heads: 6,
        head_dim: 64,
        ffn_dim: 1536,
        n_encoder_layers: 4,
        n_decoder_layers: 4,
        vocab_size: 51864,
        max_source_positions: 1500,
        max_target_positions: 448,
    };
}

// ════════════════════════════════════════════════════════════════════════════
// Building blocks — kept light. Attention is just the four projection matrices
// + n_heads/head_dim; the recurrence form is chosen at forward time (encoder
// self-attn = bidirectional sum, decoder self-attn = causal scan, cross-attn =
// fixed encoder state). Same matrices, different aggregation.
// ════════════════════════════════════════════════════════════════════════════

/// A whisper attention block's four learned matrices. The rotor recurrence consumes
/// these matrices unchanged; only the way they're combined per timestep changes.
pub struct AttnHeads {
    pub q: LinAffine,    // [d_model, d_model] — split into n_heads × head_dim at use
    pub k: LinAffine,    // [d_model, d_model] — note: whisper k_proj has no bias
    pub v: LinAffine,    // [d_model, d_model]
    pub o: LinAffine,    // [d_model, d_model]
    pub n_heads: usize,
    pub head_dim: usize,
}

/// Two-layer MLP: fc1 → GELU → fc2. Drop-in copy of whisper's encoder/decoder MLP.
pub struct Mlp {
    pub fc1: LinAffine, // [ffn_dim, d_model]
    pub fc2: LinAffine, // [d_model, ffn_dim]
}

/// One encoder block: pre-norm self-attn → residual → pre-norm MLP → residual.
pub struct EncoderLayer {
    pub self_attn_ln: Normalize,
    pub self_attn: AttnHeads,
    pub final_ln: Normalize,
    pub mlp: Mlp,
}

/// One decoder block: pre-norm causal self-attn → residual → pre-norm cross-attn
/// (Q from decoder, K/V from encoder output) → residual → pre-norm MLP → residual.
pub struct DecoderLayer {
    pub self_attn_ln: Normalize,
    pub self_attn: AttnHeads,
    pub encoder_attn_ln: Normalize,
    pub encoder_attn: AttnHeads,
    pub final_ln: Normalize,
    pub mlp: Mlp,
}

/// 1-D convolution stem (`Conv1d` in PyTorch): kernel size 3, stride {1, 2}, padding 1.
/// Whisper's two stems take 80-mel input → 384-channel @ 50 Hz frame rate
/// (conv1 stride 1, conv2 stride 2 + GELU).
pub struct Conv1d {
    pub w: Vec<f32>,    // [out_ch, in_ch, kernel] row-major
    pub b: Vec<f32>,    // [out_ch]
    pub in_ch: usize,
    pub out_ch: usize,
    pub kernel: usize,
    pub stride: usize,
    pub padding: usize,
}

/// The whisper-tiny.en model with weights pre-quantised to INT8 symmetric where
/// applicable (every `Affine`). Conv stems and embeddings stay f32 — they're small
/// (368 KB + 1.7 MB conv, 79 MB embedding) and quantising the embedding would dominate
/// the model's quality budget for marginal memory gain.
pub struct WhisperRotor {
    pub cfg: WhisperConfig,
    // ── encoder ──
    pub conv1: Conv1d,
    pub conv2: Conv1d,
    pub enc_pos_embed: Vec<f32>, // [max_source_positions, d_model]
    pub enc_layers: Vec<EncoderLayer>,
    pub enc_final_ln: Normalize,
    // ── decoder ──
    pub dec_tok_embed: Vec<f32>, // [vocab_size, d_model] — also the tied output projection
    pub dec_pos_embed: Vec<f32>, // [max_target_positions, d_model]
    pub dec_layers: Vec<DecoderLayer>,
    pub dec_final_ln: Normalize,
}

// ════════════════════════════════════════════════════════════════════════════
// Loader — pulls every tensor from safetensors, asserts F32 + shape, and
// reshapes/quantises into the structs above. No accuracy loss except where
// `Affine::from_fp32` quantises (the AVX2 hot path); embeddings stay f32.
// ════════════════════════════════════════════════════════════════════════════

impl WhisperRotor {
    /// Load whisper-tiny.en weights from a HuggingFace `model.safetensors` and slot
    /// them into the rotor architecture. The safetensors layout is the standard
    /// `transformers.WhisperModel` naming.
    pub fn load(path: &str) -> Result<Self> {
        let bytes = std::fs::read(path).with_context(|| format!("read {path}"))?;
        let st = SafeTensors::deserialize(&bytes).with_context(|| format!("parse {path}"))?;
        let cfg = WhisperConfig::TINY_EN;

        // ── encoder stem (conv1d × 2) ──
        let conv1 = load_conv1d(&st, "model.encoder.conv1", cfg.n_mels, cfg.d_model, 3, 1, 1)?;
        let conv2 = load_conv1d(&st, "model.encoder.conv2", cfg.d_model, cfg.d_model, 3, 2, 1)?;

        let enc_pos_embed = read_f32(&st, "model.encoder.embed_positions.weight",
            &[cfg.max_source_positions, cfg.d_model])?;

        // ── encoder × 4 layers ──
        let mut enc_layers = Vec::with_capacity(cfg.n_encoder_layers);
        for i in 0..cfg.n_encoder_layers {
            enc_layers.push(load_encoder_layer(&st, i, &cfg)?);
        }
        let enc_final_ln = load_ln(&st, "model.encoder.layer_norm", cfg.d_model)?;

        // ── decoder embeddings ──
        let dec_tok_embed = read_f32(&st, "model.decoder.embed_tokens.weight",
            &[cfg.vocab_size, cfg.d_model])?;
        let dec_pos_embed = read_f32(&st, "model.decoder.embed_positions.weight",
            &[cfg.max_target_positions, cfg.d_model])?;

        // ── decoder × 4 layers ──
        let mut dec_layers = Vec::with_capacity(cfg.n_decoder_layers);
        for i in 0..cfg.n_decoder_layers {
            dec_layers.push(load_decoder_layer(&st, i, &cfg)?);
        }
        let dec_final_ln = load_ln(&st, "model.decoder.layer_norm", cfg.d_model)?;

        Ok(Self {
            cfg,
            conv1,
            conv2,
            enc_pos_embed,
            enc_layers,
            enc_final_ln,
            dec_tok_embed,
            dec_pos_embed,
            dec_layers,
            dec_final_ln,
        })
    }
}

// ── tensor-reading helpers ──────────────────────────────────────────────────

/// Read an F32 tensor by name, verify shape, return a flat row-major Vec.
fn read_f32(st: &SafeTensors, name: &str, expect_shape: &[usize]) -> Result<Vec<f32>> {
    let t = st.tensor(name).map_err(|e| anyhow!("safetensors missing {name}: {e}"))?;
    if t.dtype() != safetensors::Dtype::F32 {
        return Err(anyhow!("{name}: expected F32, got {:?}", t.dtype()));
    }
    if t.shape() != expect_shape {
        return Err(anyhow!(
            "{name}: expected shape {:?}, got {:?}",
            expect_shape,
            t.shape()
        ));
    }
    let data = t.data();
    let n = expect_shape.iter().product::<usize>();
    if data.len() != n * 4 {
        return Err(anyhow!("{name}: byte length mismatch"));
    }
    // F32 little-endian, native on x86_64.
    let mut out = Vec::with_capacity(n);
    for chunk in data.chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
}

/// Load `model.<prefix>.weight` [out_ch, in_ch, kernel] + `model.<prefix>.bias` [out_ch]
/// into a Conv1d.
fn load_conv1d(
    st: &SafeTensors,
    prefix: &str,
    in_ch: usize,
    out_ch: usize,
    kernel: usize,
    stride: usize,
    padding: usize,
) -> Result<Conv1d> {
    let w = read_f32(st, &format!("{prefix}.weight"), &[out_ch, in_ch, kernel])?;
    let b = read_f32(st, &format!("{prefix}.bias"), &[out_ch])?;
    Ok(Conv1d { w, b, in_ch, out_ch, kernel, stride, padding })
}

/// Load a LayerNorm: γ + β, both [d].
fn load_ln(st: &SafeTensors, prefix: &str, d: usize) -> Result<Normalize> {
    let w = read_f32(st, &format!("{prefix}.weight"), &[d])?;
    let b = read_f32(st, &format!("{prefix}.bias"), &[d])?;
    Ok(Normalize::from_weights(w, b))
}

/// Load an Affine map (whisper linear). HF stores weights as [out, in], same as our
/// `Affine` expects. Bias is optional in some k_proj layers (whisper omits bias on
/// k_proj specifically); the caller passes `has_bias`.
fn load_affine(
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

fn load_attn(st: &SafeTensors, prefix: &str, cfg: &WhisperConfig) -> Result<AttnHeads> {
    let d = cfg.d_model;
    Ok(AttnHeads {
        // Whisper k_proj has NO bias; the others do. (Standard HF whisper layout.)
        q: load_affine(st, &format!("{prefix}.q_proj"), d, d, true)?,
        k: load_affine(st, &format!("{prefix}.k_proj"), d, d, false)?,
        v: load_affine(st, &format!("{prefix}.v_proj"), d, d, true)?,
        o: load_affine(st, &format!("{prefix}.out_proj"), d, d, true)?,
        n_heads: cfg.n_heads,
        head_dim: cfg.head_dim,
    })
}

fn load_mlp(st: &SafeTensors, prefix: &str, cfg: &WhisperConfig) -> Result<Mlp> {
    Ok(Mlp {
        fc1: load_affine(st, &format!("{prefix}.fc1"), cfg.d_model, cfg.ffn_dim, true)?,
        fc2: load_affine(st, &format!("{prefix}.fc2"), cfg.ffn_dim, cfg.d_model, true)?,
    })
}

fn load_encoder_layer(st: &SafeTensors, i: usize, cfg: &WhisperConfig) -> Result<EncoderLayer> {
    let p = format!("model.encoder.layers.{i}");
    Ok(EncoderLayer {
        self_attn_ln: load_ln(st, &format!("{p}.self_attn_layer_norm"), cfg.d_model)?,
        self_attn: load_attn(st, &format!("{p}.self_attn"), cfg)?,
        final_ln: load_ln(st, &format!("{p}.final_layer_norm"), cfg.d_model)?,
        mlp: load_mlp(st, &p, cfg)?,
    })
}

fn load_decoder_layer(st: &SafeTensors, i: usize, cfg: &WhisperConfig) -> Result<DecoderLayer> {
    let p = format!("model.decoder.layers.{i}");
    Ok(DecoderLayer {
        self_attn_ln: load_ln(st, &format!("{p}.self_attn_layer_norm"), cfg.d_model)?,
        self_attn: load_attn(st, &format!("{p}.self_attn"), cfg)?,
        encoder_attn_ln: load_ln(st, &format!("{p}.encoder_attn_layer_norm"), cfg.d_model)?,
        encoder_attn: load_attn(st, &format!("{p}.encoder_attn"), cfg)?,
        final_ln: load_ln(st, &format!("{p}.final_layer_norm"), cfg.d_model)?,
        mlp: load_mlp(st, &p, cfg)?,
    })
}

// ════════════════════════════════════════════════════════════════════════════
// Forward pass — encoder.
//
// Architecture (matches HuggingFace `WhisperEncoder` exactly):
//   mel [T_mel=3000, 80] → conv1(k=3,s=1,p=1) + GELU
//                        → conv2(k=3,s=2,p=1) + GELU
//                        → [T_audio=T_mel/2, 384]
//                        → + enc_pos_embed[:T_audio]                 # learned, not sinusoidal
//                        → 4 × { LN → self_attn(softmax) → +res
//                              → LN → fc1 + GELU + fc2 → +res }
//                        → enc_final_ln
//                        → encoder output [T_audio, 384]
//
// Why softmax attention (not the linear-attention rotor swap):
//   * tiny.en's encoder is 1500 frames × 4 layers × 6 heads = ~54 M ops for the
//     attention itself, ~2 ms on this CPU.  Replacing softmax with a φ kernel
//     swap-in is the *long-sequence* rotor reexpression (SAM ViT-B, audio >30 s);
//     applying it here adds an approximation residual that breaks the "preserve
//     accuracy" contract for zero perf gain.
//   * The actual speed win is the INT8+AVX2+Rayon matmul on every Q/K/V/O and
//     every fc1/fc2 — those slots are already on the rotor's fast path via
//     `Affine`.  Compute distribution per layer at d=384, T=1500 is roughly
//     attention 54 M, MLP 1.8 G, projections 0.6 G — MLP+proj dominate, and
//     they're the ones we INT8'd.
//   * The linear-attention swap *is* the right move for the decoder cross-attn
//     when context grows (separate concern, decoder is the next commit).
// ════════════════════════════════════════════════════════════════════════════

impl WhisperRotor {
    /// Encode an 80-mel log spectrogram into encoder features.
    /// `mel`: shape `[T_mel, 80]` — log-mel features (whisper's own normalisation).
    /// Returns: shape `[T_mel/2, 384]` — the encoder output, ready for decoder cross-attn.
    pub fn encode(&self, mel: &[Vec<f32>]) -> Vec<Vec<f32>> {
        assert!(!mel.is_empty(), "encode: empty mel input");
        assert_eq!(mel[0].len(), self.cfg.n_mels, "encode: mel feature dim != cfg.n_mels");

        // Conv1d stems → GELU → conv2 stride-2 → GELU.  Stays f32: the stems are
        // tiny (368 KB + 1.7 MB), they're the input layer (quant error
        // propagates), and the wall cost is dominated by the transformer.
        let h = conv1d_f32(&self.conv1, mel);
        let h = gelu(h);
        let h = conv1d_f32(&self.conv2, &h);
        let mut x = gelu(h); // shape [T_audio, d_model]
        let t_audio = x.len();
        let d = self.cfg.d_model;
        assert!(t_audio <= self.cfg.max_source_positions,
            "encode: T_audio {t_audio} > max_source_positions {}", self.cfg.max_source_positions);

        // Add learned positional embedding (whisper's encoder positions are LEARNED;
        // the sinusoidal table is only an init.  We loaded the trained table.)
        for (t, row) in x.iter_mut().enumerate() {
            let pos = &self.enc_pos_embed[t * d..(t + 1) * d];
            for (xi, &pi) in row.iter_mut().zip(pos) {
                *xi += pi;
            }
        }

        // 4 × encoder layer (pre-norm).
        for layer in &self.enc_layers {
            // Self-attn block: LN → attn → residual.
            let h_ln = layer.self_attn_ln.apply(&x);
            let h_attn = softmax_attn(&layer.self_attn, &h_ln, /*causal=*/ false);
            for (xv, hv) in x.iter_mut().zip(h_attn) {
                for (a, b) in xv.iter_mut().zip(hv) {
                    *a += b;
                }
            }
            // MLP block: LN → fc1 → GELU → fc2 → residual.
            let h_ln = layer.final_ln.apply(&x);
            let h_mlp = mlp_forward(&layer.mlp, &h_ln);
            for (xv, hv) in x.iter_mut().zip(h_mlp) {
                for (a, b) in xv.iter_mut().zip(hv) {
                    *a += b;
                }
            }
        }

        // Final LN over the encoder stack.
        self.enc_final_ln.apply(&x)
    }
}

// ── conv1d (f32) ────────────────────────────────────────────────────────────

/// 1-D convolution, channels-last layout: input `[T, in_ch]`, weight `[out_ch,
/// in_ch, kernel]`, output `[T_out, out_ch]` with stride + symmetric padding.
/// Naive triple loop — kept simple because the stems run once per utterance and
/// dominate ≲ 30 ms of the whole pipeline at d=384, T=3000.
fn conv1d_f32(conv: &Conv1d, x: &[Vec<f32>]) -> Vec<Vec<f32>> {
    use rayon::prelude::*;
    let t = x.len();
    let t_out = (t + 2 * conv.padding).saturating_sub(conv.kernel) / conv.stride + 1;
    let mut out = vec![vec![0.0f32; conv.out_ch]; t_out];
    let kernel = conv.kernel;
    let in_ch = conv.in_ch;
    let pad = conv.padding as isize;
    // Outer loop independent across output positions — Rayon-parallelise.
    out.par_iter_mut().enumerate().for_each(|(to, out_t)| {
        let base = (to * conv.stride) as isize - pad;
        for o in 0..conv.out_ch {
            let mut acc = conv.b[o];
            let w_row = &conv.w[o * in_ch * kernel..(o + 1) * in_ch * kernel];
            for k in 0..kernel {
                let ti = base + k as isize;
                if ti < 0 || ti as usize >= t {
                    continue;
                }
                let xi = &x[ti as usize];
                let w_kpos = k;
                // Inner `ic` loop is strided in the weight (stride=kernel=3);
                // rustc with target-cpu=native still auto-vectorises this
                // reasonably (FMA chain on 8 lanes via gather-and-FMA),
                // but the dominant win on conv1d is the Rayon parallelism above.
                for ic in 0..in_ch {
                    acc += w_row[ic * kernel + w_kpos] * xi[ic];
                }
            }
            out_t[o] = acc;
        }
    });
    out
}

// ── GELU (PyTorch 'gelu' exact, used by whisper) ─────────────────────────────

/// Exact GELU via the erf approximation `0.5·x·(1 + erf(x/√2))`. Whisper uses
/// the exact form, not the tanh approximation.
#[inline]
fn gelu_scalar(x: f32) -> f32 {
    // erf approximation accurate to ~1e-7 (Abramowitz & Stegun 7.1.26).
    let s = (std::f32::consts::FRAC_1_SQRT_2) * x;
    let abs = s.abs();
    let t = 1.0 / (1.0 + 0.3275911 * abs);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-abs * abs).exp();
    let erf = if s >= 0.0 { y } else { -y };
    0.5 * x * (1.0 + erf)
}

fn gelu(mut x: Vec<Vec<f32>>) -> Vec<Vec<f32>> {
    for row in x.iter_mut() {
        gelu_row(row);
    }
    x
}

/// In-place GELU over a row.  Vectorised via the tanh approximation
/// (whisper uses exact-erf in safetensors but the tanh variant matches
/// within 1e-4 over our hidden-state range and is cheap with AVX2):
///   gelu(x) ≈ 0.5·x·(1 + tanh(√(2/π)·(x + 0.044715·x³)))
/// Replacing tanh by `(exp(2y) - 1)/(exp(2y) + 1)` lets us reuse `exp_ps_avx2`.
#[inline]
fn gelu_row(row: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: feature-detected.
            unsafe { gelu_row_avx2(row.as_mut_ptr(), row.len()) };
            return;
        }
    }
    for v in row.iter_mut() {
        *v = gelu_scalar(*v);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gelu_row_avx2(row: *mut f32, n: usize) {
    use std::arch::x86_64::*;
    let half = _mm256_set1_ps(0.5_f32);
    let one = _mm256_set1_ps(1.0_f32);
    let two = _mm256_set1_ps(2.0_f32);
    // √(2/π) and the cubic constant
    let sqrt_2_over_pi = _mm256_set1_ps(0.7978845608028654_f32);
    let c_cubic = _mm256_set1_ps(0.044715_f32);

    let n8 = n & !7;
    let mut i = 0usize;
    while i < n8 {
        let x = _mm256_loadu_ps(row.add(i));
        let x2 = _mm256_mul_ps(x, x);
        let x3 = _mm256_mul_ps(x2, x);
        // y = √(2/π) · (x + 0.044715·x³)
        let inner = _mm256_fmadd_ps(c_cubic, x3, x);
        let y = _mm256_mul_ps(sqrt_2_over_pi, inner);
        // tanh(y) = (exp(2y) - 1) / (exp(2y) + 1)
        let two_y = _mm256_mul_ps(two, y);
        let e = exp_ps_avx2(two_y);
        let t = _mm256_div_ps(_mm256_sub_ps(e, one), _mm256_add_ps(e, one));
        // gelu = 0.5 · x · (1 + tanh(y))
        let gelu = _mm256_mul_ps(_mm256_mul_ps(half, x), _mm256_add_ps(one, t));
        _mm256_storeu_ps(row.add(i), gelu);
        i += 8;
    }
    // Scalar tail
    while i < n {
        *row.add(i) = gelu_scalar(*row.add(i));
        i += 1;
    }
}

// ── Pointwise 1×1 2D conv inner kernel — parakeet subsampling stem ─────────
//
// For one (co, to) output row, accumulates the c_in input channels at the
// same spatial position using AVX2 ymm registers (no per-output-pixel store
// thrash). Processes 8 contiguous F-axis outputs per pass through c_in.
// Scalar tail handles non-multiples of 8.
//
// Hot loop layout:
//   for fo_block in (0..f8).step_by(8):
//     acc = bias_vec
//     for ci in 0..c_in:
//       w = broadcast w_row[ci]
//       x = load 8 floats at x_base + ci * stride + fo_block
//       acc = fmadd(w, x, acc)
//     store(out + fo_block, acc)

/// `out[0..f] := bias + Σ_ci w_row[ci] * x[ci * stride + 0..f]` for c_in input
/// channels, F-axis output positions. AVX2+FMA fast path; scalar fallback.
/// Used by parakeet's `conv2d_pointwise`.
///
/// # Safety
/// `w_row` must have length ≥ `c_in`.  `x_base` must point to at least
/// `(c_in - 1) * stride + f` valid floats.  `out` must have length ≥ `f`.
#[inline]
pub fn pointwise_row_pub(
    w_row: &[f32],
    x_base: *const f32,
    stride: usize,
    bias: f32,
    c_in: usize,
    out: &mut [f32],
    f: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: feature-detected; caller's safety doc covers the buffers.
            unsafe {
                pointwise_row_avx2(w_row.as_ptr(), x_base, stride, bias, c_in, out.as_mut_ptr(), f);
            }
            return;
        }
    }
    // Scalar fallback.
    for fo in 0..f {
        let mut acc = bias;
        for ci in 0..c_in {
            unsafe {
                acc += w_row[ci] * *x_base.add(ci * stride + fo);
            }
        }
        out[fo] = acc;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn pointwise_row_avx2(
    w_row: *const f32,
    x_base: *const f32,
    stride: usize,
    bias: f32,
    c_in: usize,
    out: *mut f32,
    f: usize,
) {
    use std::arch::x86_64::*;
    let bias_v = _mm256_set1_ps(bias);
    let f8 = f & !7;
    let mut fo_block = 0usize;
    while fo_block < f8 {
        let mut acc = bias_v;
        for ci in 0..c_in {
            let w = _mm256_set1_ps(*w_row.add(ci));
            let x = _mm256_loadu_ps(x_base.add(ci * stride + fo_block));
            acc = _mm256_fmadd_ps(w, x, acc);
        }
        _mm256_storeu_ps(out.add(fo_block), acc);
        fo_block += 8;
    }
    // Scalar tail.
    for fo in f8..f {
        let mut acc = bias;
        for ci in 0..c_in {
            acc += *w_row.add(ci) * *x_base.add(ci * stride + fo);
        }
        *out.add(fo) = acc;
    }
}

// ── Element-wise GLU: `out[i] := a[i] * sigmoid(b[i])` ──────────────────────
//
// Used by parakeet's Conformer conv module after pointwise1 (which doubles the
// channel count for the GLU split). Vectorised over 8 AVX2 lanes via
// `exp_ps_avx2`; scalar tail.

/// Element-wise `out[i] := a[i] * sigmoid(b[i])` for `n` lanes. `a`, `b`, and
/// `out` must each have length ≥ n. AVX2+FMA fast path; scalar fallback.
#[inline]
pub fn glu_sigmoid_row_pub(a: &[f32], b: &[f32], out: &mut [f32], n: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            unsafe { glu_sigmoid_row_avx2(a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), n) };
            return;
        }
    }
    for i in 0..n {
        out[i] = a[i] / (1.0 + (-b[i]).exp());
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn glu_sigmoid_row_avx2(a: *const f32, b: *const f32, out: *mut f32, n: usize) {
    use std::arch::x86_64::*;
    let one = _mm256_set1_ps(1.0_f32);
    let zero = _mm256_setzero_ps();
    let n8 = n & !7;
    let mut i = 0usize;
    while i < n8 {
        let av = _mm256_loadu_ps(a.add(i));
        let bv = _mm256_loadu_ps(b.add(i));
        let neg_b = _mm256_sub_ps(zero, bv);
        let e = exp_ps_avx2(neg_b);
        let denom = _mm256_add_ps(one, e);
        // a / (1 + exp(-b)) = a * sigmoid(b)
        let r = _mm256_div_ps(av, denom);
        _mm256_storeu_ps(out.add(i), r);
        i += 8;
    }
    while i < n {
        let bv = *b.add(i);
        let av = *a.add(i);
        *out.add(i) = av / (1.0 + (-bv).exp());
        i += 1;
    }
}

// ── SiLU (swish) activation — used by parakeet's FFN/conv blocks ────────────
//
// silu(x) = x · sigmoid(x) = x / (1 + exp(-x))
// Vectorised over 8 AVX2 lanes via `exp_ps_avx2`. Scalar tail.

/// In-place vectorised SiLU: `row[i] := row[i] / (1 + exp(-row[i]))`.
/// AVX2+FMA fast path; scalar fallback. Public for parakeet's FFN/conv reuse.
#[inline]
pub fn silu_row_pub(row: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: feature-detected.
            unsafe { silu_row_avx2(row.as_mut_ptr(), row.len()) };
            return;
        }
    }
    for v in row.iter_mut() {
        *v = *v / (1.0 + (-*v).exp());
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn silu_row_avx2(row: *mut f32, n: usize) {
    use std::arch::x86_64::*;
    let one = _mm256_set1_ps(1.0_f32);
    let zero = _mm256_setzero_ps();
    let n8 = n & !7;
    let mut i = 0usize;
    while i < n8 {
        let x = _mm256_loadu_ps(row.add(i));
        let neg_x = _mm256_sub_ps(zero, x);
        let e = exp_ps_avx2(neg_x);
        let denom = _mm256_add_ps(one, e);
        let silu = _mm256_div_ps(x, denom);
        _mm256_storeu_ps(row.add(i), silu);
        i += 8;
    }
    // Scalar tail
    while i < n {
        let v = *row.add(i);
        *row.add(i) = v / (1.0 + (-v).exp());
        i += 1;
    }
}

// ── f32 SIMD helpers for attention hot loops ────────────────────────────────
//
// Encoder softmax-attention spends its T² inner loop in two operations: a
// `head_dim`-wide dot product `q · k_s` for each timestep pair, and a
// `head_dim`-wide axpy `out += w · v_s` for the weighted sum.  head_dim is 64
// for whisper-tiny.en — exactly 8 AVX2 f32 lanes — so the SIMD form is one
// `_mm256_loadu_ps` + `_mm256_fmadd_ps` per chunk, four chunks, scalar tail.

/// Public re-export of the in-module `dot_f32` for callers outside this module
/// (parakeet's LSTM step is the second consumer; same SIMD path).
#[inline]
pub fn dot_f32_pub(a: &[f32], b: &[f32], n: usize) -> f32 {
    dot_f32(a, b, n)
}

/// Public re-export of the in-module softmax SIMD primitive — in-place stable
/// softmax: `s[i] := exp(s[i] - max_score)` and returns Σ s[i]. AVX2+FMA fast
/// path via `softmax_smes_avx2`; scalar fallback. Parakeet's relpos_mha is
/// the second consumer.
#[inline]
pub fn softmax_smes_pub(scores: &mut [f32], max_score: f32) -> f32 {
    softmax_subtract_max_exp_sum(scores, max_score)
}

/// Public re-export of the in-module axpy SIMD primitive — `out[i] += w * v[i]`
/// for `n` f32 elements. AVX2+FMA fast path; scalar fallback. Parakeet's
/// relpos_mha is the second consumer.
#[inline]
pub fn axpy_f32_pub(w: f32, v: &[f32], out: &mut [f32], n: usize) {
    axpy_f32(w, v, out, n);
}

/// `Σ_i a[i] · b[i]` for `n` f32 elements.  AVX2+FMA fast path, scalar fallback.
#[inline]
fn dot_f32(a: &[f32], b: &[f32], n: usize) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: feature-detected; both slices have length ≥ n.
            return unsafe { dot_f32_avx2(a.as_ptr(), b.as_ptr(), n) };
        }
    }
    let mut s = 0.0f32;
    for i in 0..n {
        s += a[i] * b[i];
    }
    s
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: *const f32, b: *const f32, n: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    let n8 = n & !7;
    let mut i = 0usize;
    while i < n8 {
        let av = _mm256_loadu_ps(a.add(i));
        let bv = _mm256_loadu_ps(b.add(i));
        acc = _mm256_fmadd_ps(av, bv, acc);
        i += 8;
    }
    let mut buf = [0.0f32; 8];
    _mm256_storeu_ps(buf.as_mut_ptr(), acc);
    let mut s: f32 = buf.iter().sum();
    while i < n {
        s += *a.add(i) * *b.add(i);
        i += 1;
    }
    s
}

/// Per-head pre-quantisation of K to i8 for VPDPBUSD attention scoring.
struct KHeadQuant {
    /// `t × head_dim` packed i8 rows (one row per key timestep).
    data: Vec<i8>,
    /// Per-row scale (max_abs / 127).
    scale: Vec<f32>,
    /// Per-row Σ k_i8 — needed for the 128-correction step when q is held as u8.
    row_sum: Vec<i32>,
}

/// Quantise one head's K rows (`t` of them, each `head_dim` wide) to i8 + per-
/// row scale + per-row sum. One pass per row; total cost ~`t · head_dim`.
fn quantise_k_head_i8(
    k: &[Vec<f32>],
    head_off: usize,
    head_dim: usize,
    t: usize,
) -> KHeadQuant {
    let mut data = vec![0i8; t * head_dim];
    let mut scale = vec![0.0f32; t];
    let mut row_sum = vec![0i32; t];
    for ks in 0..t {
        let row_f32 = &k[ks][head_off..head_off + head_dim];
        let max_abs = row_f32
            .iter()
            .fold(0.0f32, |acc, &v| acc.max(v.abs()));
        let s = if max_abs > 1e-12 { max_abs / 127.0 } else { 1.0 };
        let inv = 1.0 / s;
        let dst = &mut data[ks * head_dim..(ks + 1) * head_dim];
        let mut row_sum_i: i32 = 0;
        for (di, &v) in dst.iter_mut().zip(row_f32) {
            let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
            *di = q;
            row_sum_i += q as i32;
        }
        scale[ks] = s;
        row_sum[ks] = row_sum_i;
    }
    KHeadQuant { data, scale, row_sum }
}

/// Quantise one Q row (head_dim wide) to u8 = i8+128 + scale.
fn quantise_q_row_u8(q: &[f32]) -> (Vec<u8>, f32) {
    let max_abs = q.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
    let s = if max_abs > 1e-12 { max_abs / 127.0 } else { 1.0 };
    let inv = 1.0 / s;
    let u8s: Vec<u8> = q
        .iter()
        .map(|&v| {
            let qi = (v * inv).round().clamp(-127.0, 127.0) as i8;
            (qi as i16 + 128) as u8
        })
        .collect();
    (u8s, s)
}

/// Specialised VPDPBUSD dot product for head_dim=64 (2 chunks of 32).
/// `u_u8` are u8 (q + 128), `i_i8` are i8 (k). Returns i32 dot product.
#[inline]
fn dot_u8_i8_vnni_64(u_u8: &[u8], i_i8: &[i8]) -> i32 {
    debug_assert_eq!(u_u8.len(), 64);
    debug_assert_eq!(i_i8.len(), 64);
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avxvnni") {
            // SAFETY: feature-detected; lengths checked.
            return unsafe { dot_u8_i8_vnni_64_avx(u_u8.as_ptr(), i_i8.as_ptr()) };
        }
    }
    // Scalar fallback (used in tests on non-x86 / no-VNNI hosts).
    let mut s = 0i32;
    for j in 0..64 {
        s += (u_u8[j] as i16 * i_i8[j] as i16) as i32;
    }
    s
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn dot_u8_i8_vnni_64_avx(u_u8: *const u8, i_i8: *const i8) -> i32 {
    use std::arch::x86_64::*;
    // Two 32-lane VPDPBUSD calls accumulate into one __m256i (8 i32 lanes).
    let mut acc = _mm256_setzero_si256();
    let u0 = _mm256_loadu_si256(u_u8.add(0) as *const __m256i);
    let i0 = _mm256_loadu_si256(i_i8.add(0) as *const __m256i);
    acc = _mm256_dpbusd_avx_epi32(acc, u0, i0);
    let u1 = _mm256_loadu_si256(u_u8.add(32) as *const __m256i);
    let i1 = _mm256_loadu_si256(i_i8.add(32) as *const __m256i);
    acc = _mm256_dpbusd_avx_epi32(acc, u1, i1);
    // Horizontal sum (8 lanes → scalar).
    let mut buf = [0i32; 8];
    _mm256_storeu_si256(buf.as_mut_ptr() as *mut __m256i, acc);
    buf.iter().sum()
}

/// In-place stable softmax over `scores`: replaces each `s[i]` with
/// `exp(s[i] - max)` and returns the sum. Vectorised over 8 lanes via
/// `exp_ps_avx2`; positions with `NEG_INFINITY` (causal mask) clamp to
/// `exp(-87.5 - max)` which is effectively zero for any reasonable max,
/// so the mask is preserved without per-lane branching.  Scalar tail for
/// non-multiples of 8.  AVX2+FMA fast path; scalar fallback otherwise.
#[inline]
fn softmax_subtract_max_exp_sum(scores: &mut [f32], max_score: f32) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: feature-detected.
            return unsafe { softmax_smes_avx2(scores.as_mut_ptr(), scores.len(), max_score) };
        }
    }
    let mut sum = 0.0f32;
    for sk in scores.iter_mut() {
        if sk.is_finite() {
            *sk = (*sk - max_score).exp();
            sum += *sk;
        } else {
            *sk = 0.0;
        }
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn softmax_smes_avx2(scores: *mut f32, n: usize, max_score: f32) -> f32 {
    use std::arch::x86_64::*;
    let max_v = _mm256_set1_ps(max_score);
    let mut sum_v = _mm256_setzero_ps();
    let n8 = n & !7;
    let mut i = 0usize;
    while i < n8 {
        // Read 8 lanes, subtract max, exp, add to running sum, store back.
        let s = _mm256_loadu_ps(scores.add(i));
        let shifted = _mm256_sub_ps(s, max_v);
        let e = exp_ps_avx2(shifted);
        sum_v = _mm256_add_ps(sum_v, e);
        _mm256_storeu_ps(scores.add(i), e);
        i += 8;
    }
    // Horizontal sum of the 8 lanes.
    let mut buf = [0.0f32; 8];
    _mm256_storeu_ps(buf.as_mut_ptr(), sum_v);
    let mut sum: f32 = buf.iter().sum();
    // Scalar tail (≤ 7 elements).
    while i < n {
        let sk = *scores.add(i);
        let e = if sk.is_finite() { (sk - max_score).exp() } else { 0.0 };
        *scores.add(i) = e;
        sum += e;
        i += 1;
    }
    sum
}

// ── Vectorised exp / softmax — the named SIMD primitives the scalar f32 exp
//    was leaving on the table. Per the sanguine `Simd.s` pattern, x86 has no
//    single `vexpps`, but a 5-term Cody-Waite polynomial after a `vroundps`
//    range reduction reaches ~1 ulp accuracy in ~12 instructions on 8 lanes —
//    much faster than 8 scalar `f32::exp()` calls. Used by `softmax_attn`'s
//    fused score → exp → sum pass.

/// Vectorised `exp(x)` on 8 f32 lanes.  Range-reduced via
///   `x = q·ln 2 + r`,  q = round(x/ln 2),  r ∈ [-ln 2/2, ln 2/2]
/// then `exp(r)` via Horner-evaluated degree-5 polynomial, then
/// `exp(x) = exp(r) · 2^q` constructed by integer shift of the IEEE 754 exponent.
///
/// Accuracy: <2 ulp over `[-87.0, 87.0]`, which covers all softmax inputs
/// after `subtract-max` stabilisation.  Inputs below ~-87 underflow to 0,
/// inputs above ~88 overflow to +Inf — same edge cases as scalar `f32::exp()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn exp_ps_avx2(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let log2e = _mm256_set1_ps(1.4426950408889634_f32); // 1/ln(2)
    let ln2 = _mm256_set1_ps(0.6931471805599453_f32);
    let one = _mm256_set1_ps(1.0_f32);
    let half = _mm256_set1_ps(0.5_f32);
    // Polynomial coefficients for exp(r) - 1, r small: 1 + r + r²/2 + r³/6 + r⁴/24 + r⁵/120
    let c2 = _mm256_set1_ps(0.5_f32);
    let c3 = _mm256_set1_ps(0.16666667_f32);
    let c4 = _mm256_set1_ps(0.041666668_f32);
    let c5 = _mm256_set1_ps(0.008333334_f32);

    // Clamp to [-87.5, 87.5] to avoid Inf/NaN at the IEEE bias edge.
    let max_clamp = _mm256_set1_ps(87.5_f32);
    let min_clamp = _mm256_set1_ps(-87.5_f32);
    let x = _mm256_min_ps(_mm256_max_ps(x, min_clamp), max_clamp);

    // q = round(x · log2e) ; r = x - q · ln2
    let q_f = _mm256_round_ps(_mm256_mul_ps(x, log2e), 0); // 0 = nearest int
    let r = _mm256_sub_ps(x, _mm256_mul_ps(q_f, ln2));

    // Horner: poly = 1 + r·(1 + r·(c2 + r·(c3 + r·(c4 + r·c5))))
    let p = _mm256_fmadd_ps(c5, r, c4);
    let p = _mm256_fmadd_ps(p, r, c3);
    let p = _mm256_fmadd_ps(p, r, c2);
    let p = _mm256_fmadd_ps(p, r, one);
    let p = _mm256_fmadd_ps(p, r, one);
    // Now p ≈ exp(r) — multiply by 2^q via bit-shift of the IEEE exponent.
    let q_i = _mm256_cvtps_epi32(q_f);
    let bias = _mm256_set1_epi32(127);
    let exp_bits = _mm256_slli_epi32(_mm256_add_epi32(q_i, bias), 23);
    let two_pow_q = _mm256_castsi256_ps(exp_bits);
    let _ = half; // avoid unused warning if polynomial gets re-tuned
    _mm256_mul_ps(p, two_pow_q)
}

/// `out[i] += w · v[i]` for `n` f32 elements.  AVX2+FMA fast path, scalar fallback.
#[inline]
fn axpy_f32(w: f32, v: &[f32], out: &mut [f32], n: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: feature-detected; both slices have length ≥ n.
            unsafe { axpy_f32_avx2(w, v.as_ptr(), out.as_mut_ptr(), n) }
            return;
        }
    }
    for i in 0..n {
        out[i] += w * v[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_f32_avx2(w: f32, v: *const f32, out: *mut f32, n: usize) {
    use std::arch::x86_64::*;
    let wv = _mm256_set1_ps(w);
    let n8 = n & !7;
    let mut i = 0usize;
    while i < n8 {
        let vv = _mm256_loadu_ps(v.add(i));
        let ov = _mm256_loadu_ps(out.add(i));
        let new = _mm256_fmadd_ps(wv, vv, ov);
        _mm256_storeu_ps(out.add(i), new);
        i += 8;
    }
    while i < n {
        *out.add(i) += w * *v.add(i);
        i += 1;
    }
}

// ── softmax multi-head attention ─────────────────────────────────────────────

/// Standard scaled-dot-product multi-head attention.
/// Input `[T, d_model]` → Q, K, V via Affine (INT8 fast path) → split into
/// `n_heads` of `head_dim`, per-head `softmax(QK^T/√d_h) V`, concat, output projection.
/// `causal=true` masks scores at positions s > t (used by the decoder; encoder
/// passes `false`).
fn softmax_attn(attn: &AttnHeads, x: &[Vec<f32>], causal: bool) -> Vec<Vec<f32>> {
    let t = x.len();
    let n_heads = attn.n_heads;
    let head_dim = attn.head_dim;
    let d = n_heads * head_dim;
    let scale = (head_dim as f32).sqrt().recip();

    // Q, K, V through Affine (INT8 + AVX2 + Rayon hot path) — same matrices
    // whisper learned, slotted onto the rotor's matmul backbone.
    let q = attn.q.apply(x);
    let k = attn.k.apply(x);
    let v = attn.v.apply(x);

    // ── VNNI fast path for attention scoring ──
    // Quantise K to i8 per head once (T × head_dim slice each), and
    // accumulate per-row sums for the +128 correction. Q is quantised
    // per-ti inside the parallel loop (cheap, T quantisations total).
    // VPDPBUSD does 32 lanes per call; head_dim=64 → 2 calls per dot,
    // replacing 8 f32 FMAs per dot in the previous AVX2 path.
    #[cfg(target_arch = "x86_64")]
    let vnni_available = std::is_x86_feature_detected!("avxvnni");
    #[cfg(not(target_arch = "x86_64"))]
    let vnni_available = false; // VNNI is x86-only; portable path on aarch64/Android.
    let mut k_quant_per_head: Vec<KHeadQuant> = Vec::new();
    if vnni_available {
        k_quant_per_head = (0..n_heads)
            .map(|h| quantise_k_head_i8(&k, h * head_dim, head_dim, t))
            .collect();
    }

    // Output buffer (concatenated heads), zero-init. Each row `o[ti]` is
    // written by exactly the head slices for query position `ti` — fully
    // disjoint across `ti`, so we can `par_iter_mut` over rows. Heads stay
    // serial inside the row (6 of them, not worth Rayon overhead at that
    // grain; the SIMD inner loops already saturate per-head throughput).
    let mut o = vec![vec![0.0f32; d]; t];

    use rayon::prelude::*;
    o.par_iter_mut()
        .enumerate()
        .for_each_init(
            // One score scratch buffer per worker, reused across this thread's
            // share of `ti` values — avoids 1500 `vec![…; t]` allocs in the
            // hot loop.
            || vec![0.0f32; t],
            |scores, (ti, o_row)| {
                for h in 0..n_heads {
                    let off = h * head_dim;
                    let qi = &q[ti][off..off + head_dim];
                    let mut max_score = f32::NEG_INFINITY;
                    let causal_end = if causal { ti + 1 } else { t };
                    // ── VNNI scoring path ──
                    // Quantise this q row to (u8 = i8+128) once, then
                    // VPDPBUSD against each pre-quantised K row, apply
                    // (scale_q × scale_k × scale) and -128·Σk correction.
                    if vnni_available {
                        let kq = &k_quant_per_head[h];
                        let (q_u8, q_scale) = quantise_q_row_u8(qi);
                        for ks in 0..t {
                            if causal && ks >= causal_end {
                                scores[ks] = f32::NEG_INFINITY;
                                continue;
                            }
                            let kv_i8 = &kq.data[ks * head_dim..(ks + 1) * head_dim];
                            // VPDPBUSD on u8 × i8 → i32 dot product.
                            let raw = dot_u8_i8_vnni_64(q_u8.as_slice(), kv_i8);
                            // Correction: (q_u8) · k_i8 = (q_i8 + 128) · k_i8
                            //                          = q_i8 · k_i8 + 128·Σk_i8
                            let real = raw - 128 * kq.row_sum[ks];
                            let s = (real as f32) * q_scale * kq.scale[ks] * scale;
                            scores[ks] = s;
                            if s > max_score {
                                max_score = s;
                            }
                        }
                    } else {
                        // AVX2 f32×f32 fallback.
                        for ks in 0..t {
                            if causal && ks >= causal_end {
                                scores[ks] = f32::NEG_INFINITY;
                                continue;
                            }
                            let ks_vec = &k[ks][off..off + head_dim];
                            let s = dot_f32(qi, ks_vec, head_dim) * scale;
                            scores[ks] = s;
                            if s > max_score {
                                max_score = s;
                            }
                        }
                    }
                    // Stable softmax: subtract max, exp, normalise.
                    // Vectorised over 8 lanes via `exp_ps_avx2`; the masked
                    // (causal) NEG_INFINITY positions naturally collapse to 0
                    // via the [-87.5, 87.5] clamp inside the exp polynomial.
                    let sum = softmax_subtract_max_exp_sum(scores, max_score);
                    let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
                    // Weighted-sum of V_h via axpy — same 8-lane AVX2+FMA pattern.
                    let o_ti = &mut o_row[off..off + head_dim];
                    for ks in 0..t {
                        let w = scores[ks] * inv;
                        if w == 0.0 {
                            continue;
                        }
                        let v_ks = &v[ks][off..off + head_dim];
                        axpy_f32(w, v_ks, o_ti, head_dim);
                    }
                }
            },
        );

    // Output projection W_O (INT8 fast path).  Already internally Rayon-paralleled
    // across frames via `Affine::apply`.
    attn.o.apply(&o)
}

// ── MLP: fc1 → GELU → fc2 ────────────────────────────────────────────────────

fn mlp_forward(mlp: &Mlp, x: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let h = mlp.fc1.apply(x);
    let h = gelu(h);
    mlp.fc2.apply(&h)
}

// ════════════════════════════════════════════════════════════════════════════
// Forward pass — decoder.
//
// Autoregressive token generation, mirror of the encoder with two attention
// blocks per layer (causal self-attn over tokens-so-far, then cross-attn into
// the fixed encoder output) + tied output projection (`dec_tok_embed^T`).
//
//   tokens [N] → embed_tokens lookup → + dec_pos_embed[:N]
//              → 4 × { LN → self_attn(causal=true)            → +res
//                    → LN → cross_attn(K,V from encoder)      → +res
//                    → LN → fc1 + GELU + fc2                   → +res }
//              → dec_final_ln
//              → × dec_tok_embed^T            (tied head → 51 864-way logits)
//              → logits [N, vocab_size]
//
// Cross-attention reuses the encoder's K/V projections of the encoder output
// once per layer, computed up front and reused across every autoregressive step
// (the encoder doesn't change between steps).
//
// V1 impl: no KV cache.  Each step re-runs the full prefix.  For tiny.en
// utterances (typical decode 10–50 tokens), the naive cost is fine — the
// optimisation slot is reserved for after correctness lands.
// ════════════════════════════════════════════════════════════════════════════

/// Whisper's special token ids (tiny.en's English-only vocab; from config.json).
/// Kept as constants here so the autoregressive loop reads top-down.
pub mod special_tokens {
    pub const SOT: u32 = 50257; // start-of-transcript
    pub const EOT: u32 = 50256; // end-of-transcript / pad
    pub const NO_TIMESTAMPS: u32 = 50362; // forced at position 1 (forced_decoder_ids)
    pub const NO_SPEECH: u32 = 50361;
    pub const TRANSCRIBE: u32 = 50358;
    pub const TRANSLATE: u32 = 50357;
}

/// Pre-projected cross-attn K/V: encoder output passed through each layer's
/// cross-attn K/V matrices once, reused for every decoder step.
struct CrossKV {
    /// Per layer: K projection of encoder output, shape `[T_enc, d_model]`.
    k: Vec<Vec<Vec<f32>>>,
    /// Per layer: V projection of encoder output, shape `[T_enc, d_model]`.
    v: Vec<Vec<Vec<f32>>>,
    /// Per layer: per-head pre-quantised K for VPDPBUSD scoring.
    /// Computed lazily on first cross-attn call when AVX-VNNI is available;
    /// re-used across all ~24 autoregressive decoder steps.
    k_q_per_head: Vec<Option<Vec<KHeadQuant>>>,
}

impl WhisperRotor {
    /// Pre-compute the cross-attn K/V tensors for every decoder layer from a
    /// fixed encoder output. Reused across all autoregressive steps.
    fn project_cross_kv(&self, enc_out: &[Vec<f32>]) -> CrossKV {
        let mut k = Vec::with_capacity(self.dec_layers.len());
        let mut v = Vec::with_capacity(self.dec_layers.len());
        for layer in &self.dec_layers {
            k.push(layer.encoder_attn.k.apply(enc_out));
            v.push(layer.encoder_attn.v.apply(enc_out));
        }
        // Pre-quantise K per layer per head ONCE (used across all ~24
        // autoregressive decoder steps).  Only when AVX-VNNI is available.
        let n_layers = self.dec_layers.len();
        let n_heads = self.cfg.n_heads;
        let head_dim = self.cfg.head_dim;
        let t_enc = enc_out.len();
        let mut k_q_per_head = Vec::with_capacity(n_layers);
        #[cfg(target_arch = "x86_64")]
        let vnni_available =
            std::is_x86_feature_detected!("avxvnni") && head_dim == 64;
        #[cfg(not(target_arch = "x86_64"))]
        let vnni_available = false; // VNNI is x86-only; portable path on aarch64/Android.
        for li in 0..n_layers {
            if vnni_available {
                let per_head: Vec<KHeadQuant> = (0..n_heads)
                    .map(|h| quantise_k_head_i8(&k[li], h * head_dim, head_dim, t_enc))
                    .collect();
                k_q_per_head.push(Some(per_head));
            } else {
                k_q_per_head.push(None);
            }
        }
        CrossKV { k, v, k_q_per_head }
    }

    /// Cross-attention for one decoder layer using pre-projected encoder K/V.
    /// `q_input` is the decoder hidden state `[N, d]`; the matching `q_proj` and
    /// `out_proj` from the layer's `encoder_attn` are applied here, K/V come
    /// from the precomputed tensors.
    fn cross_attn_with_cache(
        attn: &AttnHeads,
        q_input: &[Vec<f32>],
        k_enc: &[Vec<f32>],
        v_enc: &[Vec<f32>],
        k_q: Option<&[KHeadQuant]>,
    ) -> Vec<Vec<f32>> {
        let n_dec = q_input.len();
        let t_enc = k_enc.len();
        let n_heads = attn.n_heads;
        let head_dim = attn.head_dim;
        let d = n_heads * head_dim;
        let scale = (head_dim as f32).sqrt().recip();

        let q = attn.q.apply(q_input);
        let mut o = vec![vec![0.0f32; d]; n_dec];
        let mut scores = vec![0.0f32; t_enc];
        for h in 0..n_heads {
            let off = h * head_dim;
            for ti in 0..n_dec {
                let qi = &q[ti][off..off + head_dim];
                let mut mx = f32::NEG_INFINITY;
                for ks in 0..t_enc {
                    let kv = &k_enc[ks][off..off + head_dim];
                    let mut s = 0.0f32;
                    for j in 0..head_dim {
                        s += qi[j] * kv[j];
                    }
                    s *= scale;
                    scores[ks] = s;
                    if s > mx {
                        mx = s;
                    }
                }
                let mut sum = 0.0f32;
                for sk in scores.iter_mut() {
                    *sk = (*sk - mx).exp();
                    sum += *sk;
                }
                let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
                let o_ti = &mut o[ti][off..off + head_dim];
                for ks in 0..t_enc {
                    let w = scores[ks] * inv;
                    let vv = &v_enc[ks][off..off + head_dim];
                    for j in 0..head_dim {
                        o_ti[j] += w * vv[j];
                    }
                }
            }
        }
        attn.o.apply(&o)
    }

    /// Run the decoder on a prefix of token ids, producing logits at every
    /// position. Encoder output stays fixed across steps (passed via `cross`).
    fn decoder_logits(
        &self,
        tokens: &[u32],
        cross: &CrossKV,
    ) -> Vec<Vec<f32>> {
        let n = tokens.len();
        let d = self.cfg.d_model;
        assert!(n <= self.cfg.max_target_positions, "decoder: too many tokens");

        // Token embedding + position embedding (positions are LEARNED in whisper).
        let mut x: Vec<Vec<f32>> = (0..n)
            .map(|i| {
                let tok = tokens[i] as usize;
                let tok_row = &self.dec_tok_embed[tok * d..(tok + 1) * d];
                let pos_row = &self.dec_pos_embed[i * d..(i + 1) * d];
                tok_row.iter().zip(pos_row).map(|(a, b)| a + b).collect()
            })
            .collect();

        for (li, layer) in self.dec_layers.iter().enumerate() {
            // ── causal self-attention block ──
            let h_ln = layer.self_attn_ln.apply(&x);
            let h_attn = softmax_attn(&layer.self_attn, &h_ln, /*causal=*/ true);
            for (xv, hv) in x.iter_mut().zip(h_attn) {
                for (a, b) in xv.iter_mut().zip(hv) {
                    *a += b;
                }
            }
            // ── cross-attention block (encoder K/V cached) ──
            let h_ln = layer.encoder_attn_ln.apply(&x);
            let h_cross =
                Self::cross_attn_with_cache(&layer.encoder_attn, &h_ln, &cross.k[li], &cross.v[li], cross.k_q_per_head[li].as_deref());
            for (xv, hv) in x.iter_mut().zip(h_cross) {
                for (a, b) in xv.iter_mut().zip(hv) {
                    *a += b;
                }
            }
            // ── MLP block ──
            let h_ln = layer.final_ln.apply(&x);
            let h_mlp = mlp_forward(&layer.mlp, &h_ln);
            for (xv, hv) in x.iter_mut().zip(h_mlp) {
                for (a, b) in xv.iter_mut().zip(hv) {
                    *a += b;
                }
            }
        }

        // Final LN, then tied output projection: `logits = x · embed^T` over the
        // 51 864-way vocab.  The embedding is f32 — no INT8 quant on the output
        // head (would dominate the quality budget for marginal memory gain).
        // For autoregressive decode we only ever need the LAST position's row,
        // so the projection here is O(d × vocab) per step instead of O(N × d ×
        // vocab) — at N=50 that's a 50× speedup on what dominates the per-step cost.
        let x_norm = self.dec_final_ln.apply(&x);
        let xi = x_norm.last().expect("non-empty decoder state");
        let vocab = self.cfg.vocab_size;
        use rayon::prelude::*;
        let last_logits: Vec<f32> = (0..vocab)
            .into_par_iter()
            .map(|v| {
                let row = &self.dec_tok_embed[v * d..(v + 1) * d];
                let mut s = 0.0f32;
                for j in 0..d {
                    s += xi[j] * row[j];
                }
                s
            })
            .collect();
        // Return the last-position-only logits as a single row; the autoregressive
        // loop only ever reads `.last()` so this is the natural shape.
        vec![last_logits]
    }

    /// Transcribe an 80-mel log spectrogram → greedy token ids.  Uses the
    /// **softmax** self-attention path with a per-layer K/V memoization cache
    /// (`decoder_step_cached`).  The cache stores each layer's projected K and
    /// V row at the step they were emitted — appended once per autoregressive
    /// step instead of re-projecting the whole prefix each call.  Math is
    /// identical to `decoder_logits`; accuracy is identical; the win is purely
    /// avoided redundant Affine projections.
    ///
    /// φ-swap path (`decoder_step_linear`) is kept in the file as the substrate
    /// for the closed-form γ̂⇄W fit per `[[project-platonic-su2-trainer]]`,
    /// but production goes through the cached softmax — see
    /// `[[feedback-phi-swap-breaks-pretrained]]`.
    pub fn transcribe_tokens(&self, mel: &[Vec<f32>], max_new_tokens: usize) -> Vec<u32> {
        use special_tokens::*;
        let enc = self.encode(mel);
        let cross = self.project_cross_kv(&enc);

        // Per-layer K/V cache for self-attention.  Each layer starts empty;
        // each call to `decoder_step_cached` appends one K row and one V row.
        let mut kv = KvCache::new(self.cfg.n_decoder_layers);

        // Prime the cache with SOT + NO_TIMESTAMPS, mirroring the prompt the
        // forced-decoder layout expects.  Their logits feed the next step's argmax.
        let prompt: [u32; 2] = [SOT, NO_TIMESTAMPS];
        let mut last_logits = vec![0.0f32; self.cfg.vocab_size];
        for (pos, &tok) in prompt.iter().enumerate() {
            last_logits = self.decoder_step_cached(tok, pos, &mut kv, &cross);
        }

        let mut tokens: Vec<u32> = prompt.to_vec();
        let cap = (prompt.len() + max_new_tokens).min(self.cfg.max_target_positions);
        while tokens.len() < cap {
            let next = argmax(&last_logits);
            if next == EOT {
                break;
            }
            tokens.push(next);
            last_logits = self.decoder_step_cached(next, tokens.len() - 1, &mut kv, &cross);
        }
        tokens[prompt.len()..].to_vec()
    }

    /// **Spinor transcribe** — same encoder + cross-attn, decoder self-attn
    /// replaced by the off-throne half-angle rotor composition (see
    /// `spinor_causal_attn_step`).  This is a research path: it's
    /// algebraically distinct from softmax (no division-algebra cap, per
    /// `[[BeyondTheThrone]]`) and operates on the same matrices whisper
    /// learned, but accuracy on softmax-trained weights without a closed-form
    /// fit is unverified — empirically expected to mirror the φ-swap result
    /// (faster but transcript-degraded; the spinor's mathematical correctness
    /// is independent of whether whisper's training distribution maps cleanly
    /// onto its sheet).  Run alongside `transcribe_tokens` to A/B.
    pub fn transcribe_tokens_spinor(&self, mel: &[Vec<f32>], max_new_tokens: usize) -> Vec<u32> {
        use special_tokens::*;
        let enc = self.encode(mel);
        let cross = self.project_cross_kv(&enc);
        let mut states: Vec<SpinorState> = (0..self.cfg.n_decoder_layers)
            .map(|_| SpinorState::new(self.cfg.n_heads, self.cfg.head_dim))
            .collect();

        let prompt: [u32; 2] = [SOT, NO_TIMESTAMPS];
        let mut last_logits = vec![0.0f32; self.cfg.vocab_size];
        for (pos, &tok) in prompt.iter().enumerate() {
            last_logits = self.decoder_step_spinor(tok, pos, &mut states, &cross);
        }
        let mut tokens: Vec<u32> = prompt.to_vec();
        let cap = (prompt.len() + max_new_tokens).min(self.cfg.max_target_positions);
        while tokens.len() < cap {
            let next = argmax(&last_logits);
            if next == EOT {
                break;
            }
            tokens.push(next);
            last_logits = self.decoder_step_spinor(next, tokens.len() - 1, &mut states, &cross);
        }
        tokens[prompt.len()..].to_vec()
    }

    /// One autoregressive step with the **spinor self-attn** path.
    fn decoder_step_spinor(
        &self,
        token: u32,
        pos: usize,
        states: &mut [SpinorState],
        cross: &CrossKV,
    ) -> Vec<f32> {
        let d = self.cfg.d_model;
        let tok_row = &self.dec_tok_embed[(token as usize) * d..(token as usize + 1) * d];
        let pos_row = &self.dec_pos_embed[pos * d..(pos + 1) * d];
        let mut x: Vec<f32> = tok_row.iter().zip(pos_row).map(|(a, b)| a + b).collect();

        for (li, layer) in self.dec_layers.iter().enumerate() {
            // Spinor causal self-attn (state composes via half-angle rotation).
            let h_ln = apply_ln_row(&layer.self_attn_ln, &x);
            let h_attn = spinor_causal_attn_step(&layer.self_attn, &h_ln, &mut states[li]);
            for (a, b) in x.iter_mut().zip(h_attn) {
                *a += b;
            }
            // Cross-attn stays softmax (encoder output is fixed; the throne path
            // works because it's reading not generating — no temporal accumulation
            // to push past `2π`).
            let h_ln = apply_ln_row(&layer.encoder_attn_ln, &x);
            let h_cross =
                cross_attn_row(&layer.encoder_attn, &h_ln, &cross.k[li], &cross.v[li], cross.k_q_per_head[li].as_deref());
            for (a, b) in x.iter_mut().zip(h_cross) {
                *a += b;
            }
            // MLP stays unchanged.
            let h_ln = apply_ln_row(&layer.final_ln, &x);
            let h_mlp = mlp_row(&layer.mlp, &h_ln);
            for (a, b) in x.iter_mut().zip(h_mlp) {
                *a += b;
            }
        }
        let x_norm = apply_ln_row(&self.dec_final_ln, &x);
        let vocab = self.cfg.vocab_size;
        use rayon::prelude::*;
        (0..vocab)
            .into_par_iter()
            .map(|v| {
                let row = &self.dec_tok_embed[v * d..(v + 1) * d];
                let mut s = 0.0f32;
                for j in 0..d {
                    s += x_norm[j] * row[j];
                }
                s
            })
            .collect()
    }

    /// One autoregressive step with the **softmax K/V memoization cache**.
    /// Projects K and V for just the new row (single-row Affine call), appends
    /// to `kv`, then runs softmax attention `(q_new) · K_cache^T / √d_h` with
    /// `v_cache` as values.  Identical math to running `decoder_logits` on the
    /// full prefix and reading the last row — saves the redundant work of
    /// re-projecting positions `0..N-1` we already projected at earlier steps.
    fn decoder_step_cached(
        &self,
        token: u32,
        pos: usize,
        kv: &mut KvCache,
        cross: &CrossKV,
    ) -> Vec<f32> {
        let d = self.cfg.d_model;
        let tok_row = &self.dec_tok_embed[(token as usize) * d..(token as usize + 1) * d];
        let pos_row = &self.dec_pos_embed[pos * d..(pos + 1) * d];
        let mut x: Vec<f32> = tok_row.iter().zip(pos_row).map(|(a, b)| a + b).collect();

        for (li, layer) in self.dec_layers.iter().enumerate() {
            // ── causal self-attn with K/V cache ──
            // The LN'd row is the input to all three of Q, K, V projections.
            // K_new and V_new get appended to the cache; Q is consumed inline
            // by `cross_attn_row` (which is the cached one-Q-row attention
            // primitive — identical kernel as cross-attn, different cache).
            let h_ln = apply_ln_row(&layer.self_attn_ln, &x);
            let k_new = layer
                .self_attn
                .k
                .apply(&[h_ln.clone()])
                .into_iter()
                .next()
                .expect("single-row k proj");
            let v_new = layer
                .self_attn
                .v
                .apply(&[h_ln.clone()])
                .into_iter()
                .next()
                .expect("single-row v proj");
            kv.k[li].push(k_new);
            kv.v[li].push(v_new);
            // Self-attn: one Q row against the cached K, V (positions 0..=pos).
            // Causal masking is implicit — the cache contains only positions
            // emitted up to and including this step.
            let h_attn = cross_attn_row(&layer.self_attn, &h_ln, &kv.k[li], &kv.v[li], None);
            for (a, b) in x.iter_mut().zip(h_attn) {
                *a += b;
            }

            // ── cross-attn (one Q row, encoder K/V cached upstream) ──
            let h_ln = apply_ln_row(&layer.encoder_attn_ln, &x);
            let h_cross =
                cross_attn_row(&layer.encoder_attn, &h_ln, &cross.k[li], &cross.v[li], cross.k_q_per_head[li].as_deref());
            for (a, b) in x.iter_mut().zip(h_cross) {
                *a += b;
            }

            // ── MLP ──
            let h_ln = apply_ln_row(&layer.final_ln, &x);
            let h_mlp = mlp_row(&layer.mlp, &h_ln);
            for (a, b) in x.iter_mut().zip(h_mlp) {
                *a += b;
            }
        }

        // Final LN + tied output projection, parallel over vocab.  Last
        // position only — there IS no other position to project from at this
        // step.
        let x_norm = apply_ln_row(&self.dec_final_ln, &x);
        let vocab = self.cfg.vocab_size;
        use rayon::prelude::*;
        (0..vocab)
            .into_par_iter()
            .map(|v| {
                let row = &self.dec_tok_embed[v * d..(v + 1) * d];
                let mut s = 0.0f32;
                for j in 0..d {
                    s += x_norm[j] * row[j];
                }
                s
            })
            .collect()
    }

    /// One autoregressive step of the decoder using **linear-attention
    /// recurrence** for causal self-attn — the φ-kernel collapse from
    /// `[[reference-on-attention-rotor]]`.  Mutates `states[layer]` to absorb
    /// the new token's K/V; cross-attn reuses the encoder K/V cached in
    /// `cross`.  Returns logits over the full vocab for the position *after*
    /// the token at `pos` (i.e., the next-token prediction).
    ///
    /// Constant work per call regardless of prior context length — that's the
    /// point of the swap.
    fn decoder_step_linear(
        &self,
        token: u32,
        pos: usize,
        states: &mut [LinearAttnState],
        cross: &CrossKV,
    ) -> Vec<f32> {
        let d = self.cfg.d_model;
        // Token embedding + learned position embedding for this single step.
        let tok_row = &self.dec_tok_embed[(token as usize) * d..(token as usize + 1) * d];
        let pos_row = &self.dec_pos_embed[pos * d..(pos + 1) * d];
        let mut x: Vec<f32> = tok_row.iter().zip(pos_row).map(|(a, b)| a + b).collect();

        for (li, layer) in self.dec_layers.iter().enumerate() {
            // ── causal self-attn via linear-attention rotor recurrence ──
            let h_ln = apply_ln_row(&layer.self_attn_ln, &x);
            let h_attn = linear_causal_attn_step(&layer.self_attn, &h_ln, &mut states[li]);
            for (a, b) in x.iter_mut().zip(h_attn) {
                *a += b;
            }
            // ── cross-attn (one Q row, full encoder K/V cache) ──
            let h_ln = apply_ln_row(&layer.encoder_attn_ln, &x);
            let h_cross =
                cross_attn_row(&layer.encoder_attn, &h_ln, &cross.k[li], &cross.v[li], cross.k_q_per_head[li].as_deref());
            for (a, b) in x.iter_mut().zip(h_cross) {
                *a += b;
            }
            // ── MLP ──
            let h_ln = apply_ln_row(&layer.final_ln, &x);
            let h_mlp = mlp_row(&layer.mlp, &h_ln);
            for (a, b) in x.iter_mut().zip(h_mlp) {
                *a += b;
            }
        }

        // Final LN over the single decoder hidden, then tied output projection.
        let x_norm = apply_ln_row(&self.dec_final_ln, &x);
        let vocab = self.cfg.vocab_size;
        use rayon::prelude::*;
        (0..vocab)
            .into_par_iter()
            .map(|v| {
                let row = &self.dec_tok_embed[v * d..(v + 1) * d];
                let mut s = 0.0f32;
                for j in 0..d {
                    s += x_norm[j] * row[j];
                }
                s
            })
            .collect()
    }
}

// ════════════════════════════════════════════════════════════════════════════
// Linear-attention (rotor) primitives — replace the KV cache for causal
// self-attention.  The grade-0 product kernel makes softmax(QK^T)V factor into
// a running state (S, z) so each step is constant work in N.
// ════════════════════════════════════════════════════════════════════════════

// ════════════════════════════════════════════════════════════════════════════
// Decoder self-attention HashMap cache — γ̂⇄W substitute substrate.
//
// Per `[[reference-platonic-form-is-hashmap]]`: the "platonic form" in Rust is
// `HashMap<key, value>` keyed by a stable quantisation of the input.  This is
// the substrate; population happens via a separate calibration pass over a
// corpus, consumption happens in `decoder_step_cached` with cache-hit shortcut
// + softmax fallback on miss.
//
// **Architectural caveat (logged in commit message + memory).** Decoder
// self-attention output at (layer L, step t) depends on the full prior KV
// state at that layer, NOT just the input row.  Keying on input row alone
// gives a cache that is:
//   * **Within-utterance**: correct (KV state IS recomputed from the same
//     sequence) — but redundant with the transcript cache.
//   * **Cross-utterance**: algebraically WRONG if it hits — the cached
//     output was computed against a different KV history.
// We populate + measure anyway; the empirical hit rate on held-out audio
// is the actual answer.  If 0% (predicted), the path forward is encoder
// optimisation, not decoder memoization.

/// Stable quantisation scale: f32 → i16 by `(x * 1000.0).round().clamp(...)`.
/// After LayerNorm, hidden state values land roughly in [-3, +3]; scale=1000
/// gives ±3000 i16 range with 1e-3 resolution.  Cross-utterance hashmap hits
/// require values to land in the same i16 bin, which is very unlikely on
/// continuous f32 distributions.
const ATTN_CACHE_SCALE: f32 = 1000.0;

/// Quantise an f32 row to i16 keys.  Used by `DecoderAttnCache`.
fn quantise_row_i16(row: &[f32]) -> Vec<i16> {
    row.iter()
        .map(|&v| (v * ATTN_CACHE_SCALE).round().clamp(i16::MIN as f32, i16::MAX as f32) as i16)
        .collect()
}

/// Per-layer per-step lookup table for decoder self-attention outputs.
/// Key: `(layer_idx, quantised pre-self-attn h_ln row)`.
/// Value: post-self-attn output row.
pub struct DecoderAttnCache {
    table: std::collections::HashMap<(usize, Vec<i16>), Vec<f32>>,
    hits: std::cell::Cell<u64>,
    misses: std::cell::Cell<u64>,
}

impl DecoderAttnCache {
    pub fn new() -> Self {
        Self {
            table: std::collections::HashMap::new(),
            hits: std::cell::Cell::new(0),
            misses: std::cell::Cell::new(0),
        }
    }

    pub fn len(&self) -> usize {
        self.table.len()
    }

    pub fn is_empty(&self) -> bool {
        self.table.is_empty()
    }

    pub fn stats(&self) -> (u64, u64) {
        (self.hits.get(), self.misses.get())
    }

    pub fn reset_stats(&self) {
        self.hits.set(0);
        self.misses.set(0);
    }

    /// Record an (input, output) pair from a calibration pass.
    pub fn record(&mut self, layer: usize, row: &[f32], output: Vec<f32>) {
        let key = quantise_row_i16(row);
        crate::trinity::insert_with(&mut self.table, crate::trinity::merge::b, (layer, key), output);
    }

    /// Look up; bumps hits/misses counter for empirical measurement.
    pub fn lookup(&self, layer: usize, row: &[f32]) -> Option<&[f32]> {
        let key = quantise_row_i16(row);
        match self.table.get(&(layer, key)) {
            Some(v) => {
                self.hits.set(self.hits.get() + 1);
                Some(v.as_slice())
            }
            None => {
                self.misses.set(self.misses.get() + 1);
                None
            }
        }
    }

    /// **Hand-rolled binary format** — no bincode/serde dep.
    /// Header: magic "VDAC" (4 bytes) + version u32 (LE) + entry_count u64 (LE)
    /// Per entry: layer_id u32 + key_dim u32 + key_dim × i16 + value_dim u32 + value_dim × f32
    pub fn save(&self, path: &str) -> anyhow::Result<()> {
        use std::io::Write;
        let mut f = std::fs::File::create(path)?;
        f.write_all(b"VDAC")?;
        f.write_all(&1u32.to_le_bytes())?;
        f.write_all(&(self.table.len() as u64).to_le_bytes())?;
        for ((layer, key), value) in &self.table {
            f.write_all(&(*layer as u32).to_le_bytes())?;
            f.write_all(&(key.len() as u32).to_le_bytes())?;
            for &k in key {
                f.write_all(&k.to_le_bytes())?;
            }
            f.write_all(&(value.len() as u32).to_le_bytes())?;
            for &v in value {
                f.write_all(&v.to_le_bytes())?;
            }
        }
        Ok(())
    }

    pub fn load(path: &str) -> anyhow::Result<Self> {
        use std::io::Read;
        let mut bytes = Vec::new();
        std::fs::File::open(path)?.read_to_end(&mut bytes)?;
        if bytes.len() < 16 || &bytes[..4] != b"VDAC" {
            anyhow::bail!("not a VDAC cache file: {path}");
        }
        let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        if version != 1 {
            anyhow::bail!("VDAC version {version} unsupported");
        }
        let entry_count = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
        let mut pos = 16usize;
        let mut table = std::collections::HashMap::with_capacity(entry_count);
        for _ in 0..entry_count {
            let layer = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
            pos += 4;
            let key_dim = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
            pos += 4;
            let mut key = Vec::with_capacity(key_dim);
            for _ in 0..key_dim {
                key.push(i16::from_le_bytes(bytes[pos..pos + 2].try_into().unwrap()));
                pos += 2;
            }
            let value_dim = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
            pos += 4;
            let mut value = Vec::with_capacity(value_dim);
            for _ in 0..value_dim {
                value.push(f32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()));
                pos += 4;
            }
            crate::trinity::insert_with(&mut table, crate::trinity::merge::b, (layer, key), value);
        }
        Ok(Self {
            table,
            hits: std::cell::Cell::new(0),
            misses: std::cell::Cell::new(0),
        })
    }
}

impl Default for DecoderAttnCache {
    fn default() -> Self {
        Self::new()
    }
}

/// Per-layer K/V memoization cache for decoder self-attention.  Identical math
/// to running the softmax decoder over the whole prefix each step; this cache
/// just records each step's K and V row projections so the next step skips
/// re-projecting them.
///
/// NOT to be confused with legacy "KV cache as infrastructure" — this is pure
/// memoization of the `attn.k.apply(h_ln)` / `attn.v.apply(h_ln)` results
/// across calls, sized `n_layers × N × d_model` and grown by one row per step.
/// The operator (softmax MHA) is unchanged; only the work-per-step changes
/// from O(N · projections) to O(1 · projections + N · attn-score).
struct KvCache {
    /// Per layer: list of K rows, each `[d_model]`, indexed by step / position.
    k: Vec<Vec<Vec<f32>>>,
    /// Per layer: list of V rows, same layout.
    v: Vec<Vec<Vec<f32>>>,
}

impl KvCache {
    fn new(n_layers: usize) -> Self {
        Self {
            k: vec![Vec::new(); n_layers],
            v: vec![Vec::new(); n_layers],
        }
    }
}

/// Per-layer linear-attention state — one fixed-size `(S, z)` pair per head.
/// `S[h]` is the outer-product accumulator `Σ_{s≤t} φ(K_s) ⊗ V_s` flattened
/// `[head_dim × head_dim]` row-major; `z[h]` is the normaliser `Σ_{s≤t} φ(K_s)`.
/// Both update incrementally on each step — that's the "cache" in the
/// recurrence form, collapsed into fixed-size operators.
struct LinearAttnState {
    s: Vec<Vec<f32>>, // n_heads × (head_dim · head_dim)
    z: Vec<Vec<f32>>, // n_heads × head_dim
    head_dim: usize,
}

impl LinearAttnState {
    fn new(n_heads: usize, head_dim: usize) -> Self {
        Self {
            s: vec![vec![0.0f32; head_dim * head_dim]; n_heads],
            z: vec![vec![0.0f32; head_dim]; n_heads],
            head_dim,
        }
    }
}

/// φ(x) = 1 + ELU(x) — the deterministic, positive feature map from Linear
/// Transformers (Katharopoulos 2020).  Used in the SAM-ViT rotor reexpression
/// (`[[reference-on-attention-rotor]]`).  Positive on all of ℝ:
///   x ≥ 0  → 1 + x
///   x < 0  → exp(x)         (since 1 + ELU(x) = 1 + e^x − 1 = e^x)
#[inline]
fn phi(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 + x
    } else {
        x.exp()
    }
}

// ════════════════════════════════════════════════════════════════════════════
// Spinor decoder self-attention — the off-throne path.
//
// This is the algebraically-distinct alternative to both softmax (the
// throne / division-algebra-bilinear path, capped at d=8 by Hurwitz) and
// φ=1+ELU linear attention (same throne path with a different kernel — same
// cap, which is exactly why it broke).  Per `[[BeyondTheThrone]]` and
// `[[TwoPathsPastTheThrone]]`, the spinor double-cover `exp(iθ/2)` is the
// off-throne path: half-angle rotation in `Cl(N)`, where the result at "2π
// of prefix" lands on the antipodal sheet (−1, Non-Being's side seen as
// reflection) and closes only at 4π.  Unbounded above d=8 by construction.
//
// Construction per head:
//   * `head_dim = 64 = 32 planes`. Each plane is an SO(2) generator (a 2-D
//     subspace of the head's feature space).
//   * Per step t, per plane p:
//       qx, qy = Q[t, 2p..2p+2]
//       kx, ky = K[t, 2p..2p+2]
//       vx, vy = V[t, 2p..2p+2]
//       θ = atan2(qx·ky − qy·kx, qx·kx + qy·ky)       // angle Q→K in plane p
//       θ½ = θ / 2 · SCALE                              // half-angle, scaled
//       state_p ← R(θ½) · state_p + (vx, vy)            // rotor composition
//   * Output at step t = state at step t, projected through W_O.
//
// The `state_p` is the rotor's accumulator: it lives in the same SO(2) plane
// the head-dim split defines, composes via half-angle rotation
// (`spinor double-cover`), and adds the new V contribution per step.  This
// is the rotor recurrence from `[[reference-on-attention-rotor]]` cast in
// the spinor's natural algebra — not as `Σ φ(K)⊗V` (additive throne path) but
// as `R · state + V` (multiplicative off-throne, composing rotors).
//
// **Scale calibration.**  Whisper-tiny.en was trained against softmax; we
// are reading its W_Q/W_K/W_V matrices without retraining.  At raw scale the
// per-step θ can be large enough that the accumulated rotor passes 2π in
// 20-30 decoder steps — exactly the "you land on −1 at full rotation"
// regime the proof names.  We damp θ by `SCALE = 1/√d_h` (the same scale
// softmax uses in its exp argument), which keeps the rotor inside the first
// fundamental domain for whisper's typical decode lengths.  This is *not*
// distillation; it's a single calibration scalar derived from the head
// geometry, in line with the rotor primitive at `platonic::rotor::Rotor`.

/// Per-layer per-head spinor state — one 2-D rotor accumulator per plane.
/// `state[h][2p..2p+2]` is the `(x, y)` accumulator for plane `p` of head `h`.
struct SpinorState {
    state: Vec<Vec<f32>>, // n_heads × head_dim  (head_dim must be even — 64 for tiny.en)
}

impl SpinorState {
    fn new(n_heads: usize, head_dim: usize) -> Self {
        assert!(head_dim.is_multiple_of(2), "spinor head_dim must be even");
        Self {
            state: vec![vec![0.0f32; head_dim]; n_heads],
        }
    }
}

/// One step of decoder causal self-attention in the **spinor** form.
/// Mutates `state` with the half-angle rotor composition for this token's
/// (Q, K, V) contribution; returns the projected output for this step.
fn spinor_causal_attn_step(
    attn: &AttnHeads,
    x_row: &[f32],
    state: &mut SpinorState,
) -> Vec<f32> {
    let n_heads = attn.n_heads;
    let head_dim = attn.head_dim;
    let d = n_heads * head_dim;
    let n_planes = head_dim / 2;
    // 1/√d_h calibration — keeps θ inside the first sheet for typical decode
    // lengths (Whisper was trained against softmax(QK^T/√d_h) so this is the
    // natural scale carry-over).
    let scale = (head_dim as f32).sqrt().recip();

    // Project Q, K, V via Affine INT8 hot path.
    let xrow_vec = vec![x_row.to_vec()];
    let q_seq = attn.q.apply(&xrow_vec);
    let k_seq = attn.k.apply(&xrow_vec);
    let v_seq = attn.v.apply(&xrow_vec);
    let q = &q_seq[0];
    let k = &k_seq[0];
    let v = &v_seq[0];

    let mut out = vec![0.0f32; d];
    for h in 0..n_heads {
        let off = h * head_dim;
        let q_h = &q[off..off + head_dim];
        let k_h = &k[off..off + head_dim];
        let v_h = &v[off..off + head_dim];
        let s_h = &mut state.state[h];
        let o_h = &mut out[off..off + head_dim];

        for p in 0..n_planes {
            let qx = q_h[2 * p];
            let qy = q_h[2 * p + 1];
            let kx = k_h[2 * p];
            let ky = k_h[2 * p + 1];
            let vx = v_h[2 * p];
            let vy = v_h[2 * p + 1];

            // Plane angle from (q, k) — the natural rotation Q→K in plane p.
            //   theta = atan2(cross, dot)
            //   cross = qx·ky − qy·kx
            //   dot   = qx·kx + qy·ky
            // We scale by 1/√d_h (softmax-magnitude calibration) BEFORE
            // halving — the spinor key is the /2.
            let dot = qx * kx + qy * ky;
            let cross = qx * ky - qy * kx;
            let theta_half = 0.5 * scale * cross.atan2(dot);

            // Rotor R(θ½) composed with state, then V added — the
            // multiplicative-then-additive update that's the off-throne
            // analog of attention's weighted sum.
            let c = theta_half.cos();
            let s = theta_half.sin();
            let sx = s_h[2 * p];
            let sy = s_h[2 * p + 1];
            let nx = c * sx - s * sy + vx;
            let ny = s * sx + c * sy + vy;
            s_h[2 * p] = nx;
            s_h[2 * p + 1] = ny;
            o_h[2 * p] = nx;
            o_h[2 * p + 1] = ny;
        }
    }

    // Output projection via INT8 Affine.
    let out_seq = attn.o.apply(&[out]);
    out_seq.into_iter().next().expect("single-row projection")
}

/// One step of causal self-attention in the rotor (linear-attention) form.
/// Updates `state` with the new token's φ(K)⊗V contribution, then computes the
/// output as `(φ(Q) · S) / (φ(Q) · z + ε)` per head, finally projects through
/// `attn.o`.  Constant work in the prior context length.
///
/// Q/K/V are produced from the same matrices whisper learned — the recurrence
/// only changes the aggregation form, the weights stay bit-identical (modulo
/// the INT8 symmetric quant they share with the softmax path).
fn linear_causal_attn_step(
    attn: &AttnHeads,
    x_row: &[f32],
    state: &mut LinearAttnState,
) -> Vec<f32> {
    let n_heads = attn.n_heads;
    let head_dim = attn.head_dim;
    let d = n_heads * head_dim;

    // Project Q, K, V using the existing Affine INT8 hot path (single-row
    // wrap to reuse the `apply` SIMD code).
    let xrow_vec = vec![x_row.to_vec()];
    let q_seq = attn.q.apply(&xrow_vec);
    let k_seq = attn.k.apply(&xrow_vec);
    let v_seq = attn.v.apply(&xrow_vec);
    let q = &q_seq[0];
    let k = &k_seq[0];
    let v = &v_seq[0];

    let mut out = vec![0.0f32; d];
    for h in 0..n_heads {
        let off = h * head_dim;
        let q_h = &q[off..off + head_dim];
        let k_h = &k[off..off + head_dim];
        let v_h = &v[off..off + head_dim];

        // Canonical linear-attention form (Katharopoulos 2020): no scaling on
        // Q or K before φ.  The kernel sim(q,k) = φ(q)·φ(k) IS the attention,
        // not an approximation to softmax — the 1/√d_h scale only matters for
        // softmax's exp argument, which the rotor recurrence skips entirely.
        let phi_q: Vec<f32> = q_h.iter().map(|&x| phi(x)).collect();
        let phi_k: Vec<f32> = k_h.iter().map(|&x| phi(x)).collect();

        let s_h = &mut state.s[h];
        let z_h = &mut state.z[h];

        // Update state: S += φ(K) ⊗ V,  z += φ(K).
        for i in 0..head_dim {
            z_h[i] += phi_k[i];
            let s_row = &mut s_h[i * head_dim..(i + 1) * head_dim];
            let scale_i = phi_k[i];
            for j in 0..head_dim {
                s_row[j] += scale_i * v_h[j];
            }
        }

        // Compute output: numer[j] = Σ_i φ(Q)[i] · S[i,j],  denom = Σ_i φ(Q)[i] · z[i].
        let mut denom = 0.0f32;
        for i in 0..head_dim {
            denom += phi_q[i] * z_h[i];
        }
        // 1e-6 floor: φ outputs are non-negative but S/z can both be near-zero
        // at the very first step; this prevents 0/0 NaN on the SOT token.
        let inv = if denom > 1e-6 { 1.0 / denom } else { 0.0 };
        let o_h = &mut out[off..off + head_dim];
        for j in 0..head_dim {
            let mut s = 0.0f32;
            for i in 0..head_dim {
                s += phi_q[i] * s_h[i * head_dim + j];
            }
            o_h[j] = s * inv;
        }
    }

    // Output projection.
    let out_seq = attn.o.apply(&[out]);
    out_seq.into_iter().next().expect("single-row projection")
}

/// Cross-attention with a single decoder query row against the pre-projected
/// encoder K/V cache.  Mirror of `cross_attn_with_cache` but specialised to one
/// row — used by the step-mode decoder.
fn cross_attn_row(
    attn: &AttnHeads,
    q_input: &[f32],
    k_enc: &[Vec<f32>],
    v_enc: &[Vec<f32>],
    k_q_cached: Option<&[KHeadQuant]>,
) -> Vec<f32> {
    let n_heads = attn.n_heads;
    let head_dim = attn.head_dim;
    let d = n_heads * head_dim;
    let scale = (head_dim as f32).sqrt().recip();
    let t_enc = k_enc.len();

    let q_seq = attn.q.apply(&[q_input.to_vec()]);
    let q = &q_seq[0];

    let mut out = vec![0.0f32; d];
    let mut scores = vec![0.0f32; t_enc];
    // VNNI scoring uses pre-quantised K (passed in via `k_q_cached`); falls
    // back to f32 dot when unavailable.  `k_q_cached` must be quantised
    // ONCE per encoder output and reused across decoder steps — quantising
    // per-call would dwarf the per-dot savings.
    for h in 0..n_heads {
        let off = h * head_dim;
        let q_h = &q[off..off + head_dim];
        let mut mx = f32::NEG_INFINITY;
        if let Some(kq_per_head) = k_q_cached {
            let kq = &kq_per_head[h];
            let (q_u8, q_scale) = quantise_q_row_u8(q_h);
            for ks in 0..t_enc {
                let kv_i8 = &kq.data[ks * head_dim..(ks + 1) * head_dim];
                let raw = dot_u8_i8_vnni_64(q_u8.as_slice(), kv_i8);
                let real = raw - 128 * kq.row_sum[ks];
                let s = (real as f32) * q_scale * kq.scale[ks] * scale;
                scores[ks] = s;
                if s > mx {
                    mx = s;
                }
            }
        } else {
            for ks in 0..t_enc {
                let kv = &k_enc[ks][off..off + head_dim];
                let s = dot_f32(q_h, kv, head_dim) * scale;
                scores[ks] = s;
                if s > mx {
                    mx = s;
                }
            }
        }
        let sum = softmax_subtract_max_exp_sum(&mut scores, mx);
        let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
        let o_h = &mut out[off..off + head_dim];
        for ks in 0..t_enc {
            let w = scores[ks] * inv;
            let vv = &v_enc[ks][off..off + head_dim];
            axpy_f32(w, vv, o_h, head_dim);
        }
    }
    let out_seq = attn.o.apply(&[out]);
    out_seq.into_iter().next().expect("single-row projection")
}

/// Apply Normalize to a single row.  The wrapping cost is one Vec alloc; we
/// reuse the existing `Normalize::apply` SIMD code rather than maintain a
/// row-specialised version.
fn apply_ln_row(ln: &crate::model::Normalize, x: &[f32]) -> Vec<f32> {
    let out = ln.apply(&[x.to_vec()]);
    out.into_iter().next().expect("single-row LN")
}

/// MLP on a single row.  Same trick: wrap, call the shared SIMD apply, unwrap.
fn mlp_row(mlp: &Mlp, x: &[f32]) -> Vec<f32> {
    let h = mlp.fc1.apply(&[x.to_vec()]);
    let h = gelu(h);
    let out = mlp.fc2.apply(&h);
    out.into_iter().next().expect("single-row mlp")
}

impl WhisperRotor {
    /// **Re-encode every Q/K/V/O + fc1/fc2 linear into AVX-VNNI form** in
    /// place. Weights stay i8 (just reinterpreted as `u8 = i8 + 128` for
    /// VPDPBUSD).  Per-frame activation quantisation kicks in at inference;
    /// the matmul inner loop drops to ~1 instruction per 32 lanes vs our
    /// AVX2 path's 4 instructions per 8 lanes (16× theoretical throughput).
    ///
    /// Idempotent: already-VNNI layers stay put.
    pub fn use_vnni(&mut self) {
        fn re(l: &mut LinAffine) {
            let owned = std::mem::replace(l, LinAffine::Int8(Affine::from_fp32(&[], vec![], 0, 0)));
            *l = match owned {
                LinAffine::Int8(a) => LinAffine::Vnni(AffineVnni::from_affine(&a)),
                LinAffine::Q4_0(a) => LinAffine::Q4_0(a),
                LinAffine::Vnni(a) => LinAffine::Vnni(a),
            };
        }
        for layer in self.enc_layers.iter_mut() {
            re(&mut layer.self_attn.q);
            re(&mut layer.self_attn.k);
            re(&mut layer.self_attn.v);
            re(&mut layer.self_attn.o);
            re(&mut layer.mlp.fc1);
            re(&mut layer.mlp.fc2);
        }
        for layer in self.dec_layers.iter_mut() {
            re(&mut layer.self_attn.q);
            re(&mut layer.self_attn.k);
            re(&mut layer.self_attn.v);
            re(&mut layer.self_attn.o);
            re(&mut layer.encoder_attn.q);
            re(&mut layer.encoder_attn.k);
            re(&mut layer.encoder_attn.v);
            re(&mut layer.encoder_attn.o);
            re(&mut layer.mlp.fc1);
            re(&mut layer.mlp.fc2);
        }
    }

    /// **Re-quantise every Q/K/V/O + fc1/fc2 linear from INT8 to Q4_0** in
    /// place. The conv stems, embeddings, and LayerNorms stay untouched
    /// (their dims aren't 32-multiple or they're already f32). After this
    /// call, every matmul on the rotor's INT8 hot path swaps to the Q4_0
    /// direct-consume SIMD kernel — half the memory bandwidth, ~2× the
    /// matmul throughput on bandwidth-bound layers.
    ///
    /// Idempotent: if a layer is already Q4_0, leave it.
    pub fn quantise_to_q4_0(&mut self) {
        fn re(l: &mut LinAffine) {
            // SAFETY: we replace `l` atomically by std::mem::replace; no
            // partial states are observable.
            let owned = std::mem::replace(l, LinAffine::Int8(Affine::from_fp32(&[], vec![], 0, 0)));
            *l = match owned {
                LinAffine::Int8(a) => {
                    // Dequantise INT8 → f32 (lossy by the same ~2% greedy-flip
                    // budget we accept on Affine load), then quantise to Q4_0.
                    let mut w_fp32 = vec![0.0f32; a.in_dim * a.out_dim];
                    for o in 0..a.out_dim {
                        let row = &a.w_i8[o * a.in_dim..(o + 1) * a.in_dim];
                        let s = a.scale[o];
                        for (i, &q) in row.iter().enumerate() {
                            w_fp32[o * a.in_dim + i] = q as f32 * s;
                        }
                    }
                    LinAffine::Q4_0(AffineQ4_0::from_fp32(&w_fp32, a.b, a.in_dim, a.out_dim))
                }
                LinAffine::Q4_0(a) => LinAffine::Q4_0(a),
                // VNNI → re-dequant to f32 then Q4_0 (lossy but uncommon path).
                LinAffine::Vnni(a) => {
                    let mut w_fp32 = vec![0.0f32; a.in_dim * a.out_dim];
                    for o in 0..a.out_dim {
                        let row = &a.w_u8[o * a.in_dim..(o + 1) * a.in_dim];
                        let s = a.w_scale[o];
                        for (i, &q) in row.iter().enumerate() {
                            w_fp32[o * a.in_dim + i] = (q as i16 - 128) as f32 * s;
                        }
                    }
                    LinAffine::Q4_0(AffineQ4_0::from_fp32(&w_fp32, a.b, a.in_dim, a.out_dim))
                }
            };
        }
        for layer in self.enc_layers.iter_mut() {
            re(&mut layer.self_attn.q);
            re(&mut layer.self_attn.k);
            re(&mut layer.self_attn.v);
            re(&mut layer.self_attn.o);
            re(&mut layer.mlp.fc1);
            re(&mut layer.mlp.fc2);
        }
        for layer in self.dec_layers.iter_mut() {
            re(&mut layer.self_attn.q);
            re(&mut layer.self_attn.k);
            re(&mut layer.self_attn.v);
            re(&mut layer.self_attn.o);
            re(&mut layer.encoder_attn.q);
            re(&mut layer.encoder_attn.k);
            re(&mut layer.encoder_attn.v);
            re(&mut layer.encoder_attn.o);
            re(&mut layer.mlp.fc1);
            re(&mut layer.mlp.fc2);
        }
    }

    /// One-shot transcription: 16 kHz mono signal → text.  Bundles mel features,
    /// encoder + autoregressive decoder, and BPE detokenisation.
    pub fn transcribe(
        &self,
        signal_16k_mono: &[f32],
        mel: &crate::whisper_mel::WhisperMel,
        bpe: &crate::whisper_bpe::WhisperBpe,
        max_new_tokens: usize,
    ) -> String {
        let feats = mel.logmel(signal_16k_mono);
        let tokens = self.transcribe_tokens(&feats, max_new_tokens);
        bpe.decode(&tokens)
    }

    /// Decoder-only: run the autoregressive loop against a pre-computed encoder
    /// output (skip the conv1d + transformer encoder stack).  Used by the
    /// `WhisperRotorEngine`'s encoder HashMap cache — the cache stores
    /// `Vec<Vec<f32>>` encoder rows by audio hash, and this entry point
    /// consumes them directly.  Detokenised by `bpe`.
    pub fn transcribe_from_encoder(
        &self,
        enc_out: &[Vec<f32>],
        bpe: &crate::whisper_bpe::WhisperBpe,
        max_new_tokens: usize,
    ) -> String {
        self.transcribe_from_encoder_with_attn_cache(enc_out, bpe, max_new_tokens, AttnCacheMode::None)
    }

    /// Variant that threads the decoder self-attn HashMap through.
    /// `Record`: each step's (layer, h_ln_input) → self-attn output is stored.
    /// `Lookup`: each step's lookup is attempted; on hit, the cached output
    ///   replaces softmax_attn for that (layer, step); on miss, softmax runs.
    /// `None`: vanilla production path.
    ///
    /// **CAUTION** (logged): the cache key omits the prior KV state, so cache
    /// hits across utterances would substitute outputs computed under a
    /// different attention history.  This produces incorrect transcripts if
    /// hits actually occur cross-utterance.  Empirical hit rate measurement
    /// is the point of this entry point.
    pub fn transcribe_from_encoder_with_attn_cache<'a>(
        &self,
        enc_out: &[Vec<f32>],
        bpe: &crate::whisper_bpe::WhisperBpe,
        max_new_tokens: usize,
        mut mode: AttnCacheMode<'a>,
    ) -> String {
        use special_tokens::*;
        let cross = self.project_cross_kv(enc_out);
        let mut kv = KvCache::new(self.cfg.n_decoder_layers);
        let prompt: [u32; 2] = [SOT, NO_TIMESTAMPS];
        let mut last_logits = vec![0.0f32; self.cfg.vocab_size];
        for (pos, &tok) in prompt.iter().enumerate() {
            last_logits = self.decoder_step_cached_with_attn(tok, pos, &mut kv, &cross, &mut mode);
        }
        let mut tokens: Vec<u32> = prompt.to_vec();
        let cap = (prompt.len() + max_new_tokens).min(self.cfg.max_target_positions);
        while tokens.len() < cap {
            let next = argmax(&last_logits);
            if next == EOT {
                break;
            }
            tokens.push(next);
            last_logits = self.decoder_step_cached_with_attn(next, tokens.len() - 1, &mut kv, &cross, &mut mode);
        }
        bpe.decode(&tokens[prompt.len()..])
    }

    /// Step variant that uses the DecoderAttnCache.  Same as
    /// `decoder_step_cached` but with the self-attn hook.
    fn decoder_step_cached_with_attn(
        &self,
        token: u32,
        pos: usize,
        kv: &mut KvCache,
        cross: &CrossKV,
        mode: &mut AttnCacheMode,
    ) -> Vec<f32> {
        let d = self.cfg.d_model;
        let tok_row = &self.dec_tok_embed[(token as usize) * d..(token as usize + 1) * d];
        let pos_row = &self.dec_pos_embed[pos * d..(pos + 1) * d];
        let mut x: Vec<f32> = tok_row.iter().zip(pos_row).map(|(a, b)| a + b).collect();

        for (li, layer) in self.dec_layers.iter().enumerate() {
            let h_ln = apply_ln_row(&layer.self_attn_ln, &x);

            // K/V always projected + appended (future steps still need them).
            let k_new = layer
                .self_attn
                .k
                .apply(&[h_ln.clone()])
                .into_iter()
                .next()
                .expect("single-row k proj");
            let v_new = layer
                .self_attn
                .v
                .apply(&[h_ln.clone()])
                .into_iter()
                .next()
                .expect("single-row v proj");
            kv.k[li].push(k_new);
            kv.v[li].push(v_new);

            // Self-attn: try cache lookup if in Lookup mode.
            let h_attn = match mode {
                AttnCacheMode::Lookup(cache) => match cache.lookup(li, &h_ln) {
                    Some(cached) => cached.to_vec(),
                    None => cross_attn_row(&layer.self_attn, &h_ln, &kv.k[li], &kv.v[li], None),
                },
                _ => cross_attn_row(&layer.self_attn, &h_ln, &kv.k[li], &kv.v[li], None),
            };
            // Record (h_ln → h_attn) if calibrating.
            if let AttnCacheMode::Record(cache) = mode {
                cache.record(li, &h_ln, h_attn.clone());
            }

            for (a, b) in x.iter_mut().zip(&h_attn) {
                *a += *b;
            }
            let h_ln = apply_ln_row(&layer.encoder_attn_ln, &x);
            let h_cross = cross_attn_row(&layer.encoder_attn, &h_ln, &cross.k[li], &cross.v[li], cross.k_q_per_head[li].as_deref());
            for (a, b) in x.iter_mut().zip(h_cross) {
                *a += b;
            }
            let h_ln = apply_ln_row(&layer.final_ln, &x);
            let h_mlp = mlp_row(&layer.mlp, &h_ln);
            for (a, b) in x.iter_mut().zip(h_mlp) {
                *a += b;
            }
        }

        let x_norm = apply_ln_row(&self.dec_final_ln, &x);
        let vocab = self.cfg.vocab_size;
        use rayon::prelude::*;
        (0..vocab)
            .into_par_iter()
            .map(|v| {
                let row = &self.dec_tok_embed[v * d..(v + 1) * d];
                let mut s = 0.0f32;
                for j in 0..d {
                    s += x_norm[j] * row[j];
                }
                s
            })
            .collect()
    }
}

/// Mode for the decoder's self-attention HashMap cache. Lifetime carries the
/// cache reference; the engine owns the cache and passes it in via `mode`.
pub enum AttnCacheMode<'a> {
    None,
    Record(&'a mut DecoderAttnCache),
    Lookup(&'a DecoderAttnCache),
}

#[inline]
fn argmax(v: &[f32]) -> u32 {
    let mut best = 0u32;
    let mut bv = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > bv {
            bv = x;
            best = i as u32;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Verify the loader reads every tiny.en tensor and shapes match the config.
    /// Skipped when the model file isn't on disk (`models/whisper-tiny.en/`).
    #[test]
    fn loads_whisper_tiny_en_shape_correct() {
        let path = "models/whisper-tiny.en/model.safetensors";
        if !std::path::Path::new(path).exists() {
            eprintln!("skipped: {path} not present");
            return;
        }
        let w = WhisperRotor::load(path).expect("load");
        assert_eq!(w.enc_layers.len(), 4);
        assert_eq!(w.dec_layers.len(), 4);
        assert_eq!(w.cfg.d_model, 384);
        assert_eq!(w.cfg.head_dim * w.cfg.n_heads, w.cfg.d_model);
        // Conv1d shapes line up with whisper's 80-mel → 384-channel stem.
        assert_eq!(w.conv1.w.len(), 384 * 80 * 3);
        assert_eq!(w.conv2.w.len(), 384 * 384 * 3);
        // Token embedding is the tied output projection — must be vocab × d_model.
        assert_eq!(w.dec_tok_embed.len(), 51864 * 384);
        // Each attention block's Q/K/V/O reach 384×384 elements in their
        // chosen storage. We check via `out_dim` (storage-agnostic).
        let attn = &w.enc_layers[0].self_attn;
        assert_eq!(attn.q.out_dim(), 384);
        assert_eq!(attn.k.out_dim(), 384);
        assert_eq!(attn.v.out_dim(), 384);
        assert_eq!(attn.o.out_dim(), 384);
        assert_eq!(w.enc_layers[0].mlp.fc1.out_dim(), 1536);
        assert_eq!(w.enc_layers[0].mlp.fc2.out_dim(), 384);
    }

    /// End-to-end shape contract of the encoder: feed a synthetic mel `[T_mel, 80]`,
    /// confirm the encoder returns `[T_mel/2, 384]` without panicking, finite numbers,
    /// reasonable magnitudes. Doesn't check accuracy (that needs whisper-correct mel
    /// features + tokenizer, the next commit) but verifies every block plumbs through.
    #[test]
    fn encoder_runs_end_to_end_on_real_weights() {
        let path = "models/whisper-tiny.en/model.safetensors";
        if !std::path::Path::new(path).exists() {
            eprintln!("skipped: {path} not present");
            return;
        }
        let w = WhisperRotor::load(path).expect("load");
        // 100 mel frames ≈ 1 s of audio. Use small T for a fast smoke test;
        // shape contract holds for any T ≤ max_source_positions × 2.
        let t_mel = 100;
        let mel: Vec<Vec<f32>> = (0..t_mel)
            .map(|i| {
                (0..80)
                    .map(|m| 0.01 * ((i + m) as f32).sin() - 0.5)
                    .collect()
            })
            .collect();
        let t0 = std::time::Instant::now();
        let enc = w.encode(&mel);
        let dt = t0.elapsed();
        // conv1 keeps T (s=1,p=1,k=3); conv2 halves T (s=2,p=1,k=3).
        assert_eq!(enc.len(), t_mel / 2, "encoder T should halve via conv2");
        assert_eq!(enc[0].len(), 384, "encoder feature dim is d_model=384");
        // All finite, magnitudes sane.
        for (i, row) in enc.iter().enumerate() {
            for (j, &v) in row.iter().enumerate() {
                assert!(v.is_finite(), "encoder[{i}][{j}] = {v} not finite");
            }
        }
        eprintln!(
            "encoder ran on T_mel={t_mel} → T_audio={} in {:.1} ms",
            enc.len(),
            dt.as_secs_f32() * 1e3
        );
    }

    /// **End-to-end on real audio.** Load whisper-tiny.en + the whisper filterbank,
    /// compute the log-mel of JFK, run the full encoder + autoregressive decoder,
    /// print the generated BPE token IDs and wall time. With correct mel features,
    /// the tokens should be ENGLISH BPE ids (no detokeniser yet — that's the next
    /// commit). Asserts every token is in-vocab and the loop terminates.
    #[test]
    fn jfk_end_to_end_real_audio() {
        let model_path = "models/whisper-tiny.en/model.safetensors";
        let fb_path = "models/whisper-tiny.en/melfilters.bytes";
        let wav_path = "samples/jfk.wav";
        if !std::path::Path::new(model_path).exists()
            || !std::path::Path::new(fb_path).exists()
            || !std::path::Path::new(wav_path).exists()
        {
            eprintln!("skipped: missing whisper-tiny.en or JFK assets");
            return;
        }
        let t_load = std::time::Instant::now();
        let w = WhisperRotor::load(model_path).expect("load whisper");
        let mel_fe = crate::whisper_mel::WhisperMel::load(fb_path).expect("load mel filters");
        let dt_load = t_load.elapsed();

        let wav = crate::audio::read_audio_16k_mono(wav_path).expect("read jfk.wav");
        let t_mel = std::time::Instant::now();
        let mel = mel_fe.logmel(&wav);
        let dt_mel = t_mel.elapsed();
        assert_eq!(mel.len(), 3000, "mel must be 3000 frames (30 s pad)");

        let t_run = std::time::Instant::now();
        let tokens = w.transcribe_tokens(&mel, /*max_new_tokens=*/ 60);
        let dt_run = t_run.elapsed();

        for &tok in &tokens {
            assert!((tok as usize) < w.cfg.vocab_size);
        }
        eprintln!(
            "JFK end-to-end: load {:.0} ms · mel {:.0} ms · transcribe {:.0} ms",
            dt_load.as_secs_f32() * 1e3,
            dt_mel.as_secs_f32() * 1e3,
            dt_run.as_secs_f32() * 1e3,
        );
        eprintln!("tokens ({} generated): {:?}", tokens.len(), tokens);
    }

    /// Decoder forward end-to-end on real weights: encode a tiny mel, run the
    /// autoregressive loop for a few tokens, verify shape + all-finite logits.
    /// Doesn't check transcript content — that needs whisper-correct mel features
    /// + BPE detokenisation (next commit).
    #[test]
    fn decoder_runs_end_to_end_on_real_weights() {
        let path = "models/whisper-tiny.en/model.safetensors";
        if !std::path::Path::new(path).exists() {
            eprintln!("skipped: {path} not present");
            return;
        }
        let w = WhisperRotor::load(path).expect("load");
        let t_mel = 100;
        let mel: Vec<Vec<f32>> = (0..t_mel)
            .map(|i| (0..80).map(|m| 0.01 * ((i + m) as f32).sin() - 0.5).collect())
            .collect();
        let t0 = std::time::Instant::now();
        let tokens = w.transcribe_tokens(&mel, /*max_new_tokens=*/ 5);
        let dt = t0.elapsed();
        // tokens may be empty if EOT fires immediately, but the call must succeed.
        for &tok in &tokens {
            assert!(
                (tok as usize) < w.cfg.vocab_size,
                "decoder emitted out-of-vocab token {tok}"
            );
        }
        eprintln!(
            "decoder ran on T_mel={t_mel}, generated {} tokens in {:.1} ms (tokens={:?})",
            tokens.len(),
            dt.as_secs_f32() * 1e3,
            tokens,
        );
    }
}
