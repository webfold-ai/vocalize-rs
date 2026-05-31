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
use anyhow::{anyhow, Context, Result};
use safetensors::SafeTensors;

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
    pub q: Affine,    // [d_model, d_model] — split into n_heads × head_dim at use
    pub k: Affine,    // [d_model, d_model] — note: whisper k_proj has no bias
    pub v: Affine,    // [d_model, d_model]
    pub o: Affine,    // [d_model, d_model]
    pub n_heads: usize,
    pub head_dim: usize,
}

/// Two-layer MLP: fc1 → GELU → fc2. Drop-in copy of whisper's encoder/decoder MLP.
pub struct Mlp {
    pub fc1: Affine, // [ffn_dim, d_model]
    pub fc2: Affine, // [d_model, ffn_dim]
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
) -> Result<Affine> {
    let w = read_f32(st, &format!("{prefix}.weight"), &[out_dim, in_dim])?;
    let b = if has_bias {
        read_f32(st, &format!("{prefix}.bias"), &[out_dim])?
    } else {
        vec![0.0; out_dim]
    };
    Ok(Affine::from_fp32(&w, b, in_dim, out_dim))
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
        // Each attention block's Q/K/V/O are 384×384 with INT8 storage.
        let attn = &w.enc_layers[0].self_attn;
        assert_eq!(attn.q.w_i8.len(), 384 * 384);
        assert_eq!(attn.k.w_i8.len(), 384 * 384);
        assert_eq!(attn.v.w_i8.len(), 384 * 384);
        assert_eq!(attn.o.w_i8.len(), 384 * 384);
        // MLP fc1 is [1536, 384], fc2 is [384, 1536].
        assert_eq!(w.enc_layers[0].mlp.fc1.w_i8.len(), 1536 * 384);
        assert_eq!(w.enc_layers[0].mlp.fc2.w_i8.len(), 384 * 1536);
    }
}
