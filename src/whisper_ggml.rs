//! whisper.cpp GGML file format loader → our `WhisperRotor` slots.
//!
//! "Translate their weights onto the model" per the framework — instead of
//! quantising the safetensors f32 weights ourselves, load whisper.cpp's
//! pre-quantised weights directly and slot them into the rotor architecture
//! we already have.
//!
//! ## File layout (whisper.cpp's GGML v2 format)
//!
//! All little-endian.
//!
//! ```text
//!   offset  size   meaning
//!   0       4      magic = 0x67676d6c ("ggml")
//!   4       44     hyperparams (11 × i32):
//!                     n_vocab, n_audio_ctx, n_audio_state, n_audio_head,
//!                     n_audio_layer, n_text_ctx, n_text_state, n_text_head,
//!                     n_text_layer, n_mels, ftype
//!                  ftype encoding: 1000·v + base_ftype, where base_ftype is:
//!                     0 = F32, 1 = F16, 2 = Q4_0, 3 = Q4_1,
//!                     6 = Q5_0, 7 = Q8_0, 8 = Q5_1, ...
//!                  Q8_0 v2 model file → ftype = 2007.
//!   48      8      mel filter shape: i32 n_mel, i32 n_fft
//!   56      var    mel filter: n_mel × n_fft × f32
//!   then    4      n_vocab (again) — i32
//!   then    var    n_vocab × (i32 len + len bytes UTF-8)
//!   then    var    tensors, packed.
//! ```
//!
//! Each tensor:
//! ```text
//!   i32  n_dims
//!   i32  name_len
//!   i32  ttype       — same encoding as ftype's base (0=F32, 1=F16, 7=Q8_0, …)
//!   n_dims × i32  dims  (REVERSED — dims[i] in file is shape[n_dims - 1 - i])
//!   name_len bytes  name
//!   raw data        (32-byte aligned start, length depends on ttype + n_elements)
//! ```
//!
//! ## Q8_0 block format (32-element blocks)
//!
//! ```text
//!   2 bytes   f16 delta (scale)
//!   32 bytes  i8 values
//!   total     34 bytes per 32 values  →  8.5 bits/value
//! ```
//!
//! Dequant: `value[i] = delta * (q[i] as f32)`. We dequantise to f32 at load
//! time (this version), then re-quantise to our per-row INT8 via the existing
//! `Affine::from_fp32`. **No speed win in this commit** — it validates the
//! translation path. The bandwidth win comes from a follow-up that consumes
//! Q5_1 / Q4_0 directly in the SIMD matmul kernel; the substrate this commit
//! provides (the GGML parser + name map) is reused there.

use crate::whisper_rotor::{
    AttnHeads, Conv1d, DecoderLayer, EncoderLayer, LinAffine, Mlp, WhisperConfig, WhisperRotor,
};
use crate::model::{Affine, Normalize};
use anyhow::{anyhow, bail, Context, Result};
use std::collections::HashMap;

const GGML_MAGIC: u32 = 0x67676d6c; // "ggml" LE
const HEADER_HPARAMS: usize = 11; // i32 fields after magic
const Q8_0_BLOCK_BYTES: usize = 34; // 2 (f16 scale) + 32 (i8 values)
const Q8_0_BLOCK_VALUES: usize = 32;

// GGML per-tensor ttype values (DIFFERENT from header ftype).
// Reference: ggml.h's `enum ggml_type`:
//   F32=0, F16=1, Q4_0=2, Q4_1=3, Q5_0=6, Q5_1=7, Q8_0=8, Q8_1=9, Q2_K=10, …
// Header ftype uses a different enum (F16=1, Q8_0=7) — the file header's
// ftype % 1000 gives the *family*, while per-tensor ttype is the storage code.
const GGML_TTYPE_F32: u32 = 0;
const GGML_TTYPE_F16: u32 = 1;
const GGML_TTYPE_Q8_0: u32 = 8;

/// One raw tensor extracted from the GGML file: name, shape (in OUR convention —
/// already de-reversed from file order), ttype, and the bytes of the data.
struct RawTensor<'a> {
    name: String,
    /// Shape in our usual convention (matches HF safetensors / PyTorch).
    shape: Vec<usize>,
    ttype: u32,
    data: &'a [u8],
}

/// Cursor over the GGML file bytes.
struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }
    fn read_i32(&mut self) -> Result<i32> {
        if self.pos + 4 > self.bytes.len() {
            bail!("EOF reading i32 at offset {}", self.pos);
        }
        let v = i32::from_le_bytes(self.bytes[self.pos..self.pos + 4].try_into().unwrap());
        self.pos += 4;
        Ok(v)
    }
    fn read_u32(&mut self) -> Result<u32> {
        Ok(self.read_i32()? as u32)
    }
    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.pos + n > self.bytes.len() {
            bail!("EOF reading {n} bytes at offset {}", self.pos);
        }
        let s = &self.bytes[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
}

/// Parse the GGML hyperparams header. Returns the inferred `WhisperConfig` and
/// the post-header cursor position.
fn parse_header(c: &mut Cursor) -> Result<(WhisperConfig, u32)> {
    let magic = c.read_u32()?;
    if magic != GGML_MAGIC {
        bail!("not a ggml file: magic = 0x{magic:08x}");
    }
    let mut hp = [0i32; HEADER_HPARAMS];
    for v in hp.iter_mut() {
        *v = c.read_i32()?;
    }
    let cfg = WhisperConfig {
        n_mels: hp[9] as usize,
        d_model: hp[2] as usize,
        n_heads: hp[3] as usize,
        head_dim: (hp[2] as usize) / (hp[3] as usize),
        // ffn_dim not stored in GGML header — derive from canonical whisper
        // shape (= 4 × d_model). Verified on tiny.en: 1536 = 4·384.
        ffn_dim: 4 * (hp[2] as usize),
        n_encoder_layers: hp[4] as usize,
        n_decoder_layers: hp[8] as usize,
        vocab_size: hp[0] as usize,
        max_source_positions: hp[1] as usize,
        max_target_positions: hp[5] as usize,
    };
    let ftype = hp[10] as u32;
    Ok((cfg, ftype))
}

/// Skip the mel filterbank + vocab sections. We carry our own filterbank
/// (whisper_mel) and BPE (whisper_bpe) loaded from the upstream
/// `melfilters.bytes` and `tokenizer.json` files, so the GGML copies are
/// redundant. Just walk past them.
fn skip_mel_and_vocab(c: &mut Cursor) -> Result<()> {
    // Mel filterbank.
    let n_mel = c.read_i32()? as usize;
    let n_fft = c.read_i32()? as usize;
    c.read_bytes(n_mel * n_fft * 4)?; // f32 each
    // Vocab.
    let n_vocab = c.read_i32()? as usize;
    for _ in 0..n_vocab {
        let len = c.read_i32()? as usize;
        c.read_bytes(len)?;
    }
    Ok(())
}

/// Parse all tensor records.  GGML stores dims in REVERSED order — undo here.
fn parse_tensors<'a>(c: &mut Cursor<'a>) -> Result<Vec<RawTensor<'a>>> {
    let mut out = Vec::new();
    while c.pos < c.bytes.len() {
        let n_dims = c.read_i32()? as usize;
        let name_len = c.read_i32()? as usize;
        let ttype = c.read_u32()?;
        let mut dims_rev: Vec<usize> = (0..n_dims).map(|_| c.read_i32().map(|v| v as usize)).collect::<Result<_>>()?;
        let name_bytes = c.read_bytes(name_len)?;
        let name = std::str::from_utf8(name_bytes)
            .map_err(|e| anyhow!("non-UTF8 tensor name: {e}"))?
            .to_string();
        // Un-reverse: shape[i] = dims_rev[n - 1 - i]
        dims_rev.reverse();
        let shape = dims_rev;
        let n_elems: usize = shape.iter().product();
        let data_bytes = tensor_data_size(ttype, n_elems)?;
        let data = c.read_bytes(data_bytes)?;
        out.push(RawTensor {
            name,
            shape,
            ttype,
            data,
        });
    }
    Ok(out)
}

fn tensor_data_size(ttype: u32, n_elems: usize) -> Result<usize> {
    match ttype {
        GGML_TTYPE_F32 => Ok(n_elems * 4),
        GGML_TTYPE_F16 => Ok(n_elems * 2),
        GGML_TTYPE_Q8_0 => {
            if n_elems.is_multiple_of(Q8_0_BLOCK_VALUES) {
                Ok((n_elems / Q8_0_BLOCK_VALUES) * Q8_0_BLOCK_BYTES)
            } else {
                bail!("Q8_0 tensor n_elems={n_elems} not multiple of {Q8_0_BLOCK_VALUES}")
            }
        }
        _ => bail!("ttype {ttype} unsupported (this loader handles F32, F16, Q8_0)"),
    }
}

/// Dequantise any supported ttype to a flat `Vec<f32>` row-major following the
/// tensor's shape. Q8_0 path: per 32-value block, read f16 scale + 32 i8s.
fn dequant_to_f32(tensor: &RawTensor) -> Result<Vec<f32>> {
    let n_elems: usize = tensor.shape.iter().product();
    let mut out = Vec::with_capacity(n_elems);
    match tensor.ttype {
        GGML_TTYPE_F32 => {
            if tensor.data.len() != n_elems * 4 {
                bail!("{}: F32 size mismatch", tensor.name);
            }
            for chunk in tensor.data.chunks_exact(4) {
                out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
        }
        GGML_TTYPE_F16 => {
            if tensor.data.len() != n_elems * 2 {
                bail!("{}: F16 size mismatch", tensor.name);
            }
            for chunk in tensor.data.chunks_exact(2) {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                out.push(f16_to_f32(bits));
            }
        }
        GGML_TTYPE_Q8_0 => {
            let n_blocks = n_elems / Q8_0_BLOCK_VALUES;
            if tensor.data.len() != n_blocks * Q8_0_BLOCK_BYTES {
                bail!("{}: Q8_0 size mismatch", tensor.name);
            }
            for block in tensor.data.chunks_exact(Q8_0_BLOCK_BYTES) {
                let scale_bits = u16::from_le_bytes([block[0], block[1]]);
                let scale = f16_to_f32(scale_bits);
                for &q in &block[2..2 + Q8_0_BLOCK_VALUES] {
                    out.push((q as i8) as f32 * scale);
                }
            }
        }
        _ => bail!("ttype {} unsupported", tensor.ttype),
    }
    Ok(out)
}

/// IEEE 754 binary16 → f32. Branchless variant; handles subnormals + Inf/NaN.
fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) >> 15) & 0x1;
    let exp = ((bits as u32) >> 10) & 0x1f;
    let mant = (bits as u32) & 0x3ff;
    let bits32 = if exp == 0 {
        if mant == 0 {
            sign << 31
        } else {
            // Subnormal: normalize.
            let mut m = mant;
            let mut e = 1i32;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3ff;
            let new_exp = ((127 - 15 + e) as u32) & 0xff;
            (sign << 31) | (new_exp << 23) | (m << 13)
        }
    } else if exp == 0x1f {
        // Inf / NaN
        (sign << 31) | (0xff << 23) | (mant << 13)
    } else {
        let new_exp = exp + (127 - 15);
        (sign << 31) | (new_exp << 23) | (mant << 13)
    };
    f32::from_bits(bits32)
}

// ════════════════════════════════════════════════════════════════════════════
// WhisperRotor::load_ggml — public entry point.
//
// 1. Parse header + verify it's the tiny.en config we expect.
// 2. Skip mel + vocab.
// 3. Read every tensor → dequantise to f32 → store by name in a HashMap.
// 4. For each rotor slot, pull the tensor by whisper.cpp name and wire it.
//
// Names follow OpenAI's PT state_dict convention (verified against
// `whisper.cpp/models/convert-pt-to-ggml.py:295-340`):
//   encoder.conv1.weight / bias                            (conv stems)
//   encoder.conv2.weight / bias
//   encoder.positional_embedding
//   encoder.blocks.{i}.attn_ln.{weight,bias}               (pre-attn LN)
//   encoder.blocks.{i}.attn.{query,key,value,out}.weight   (Q/K/V/O)
//   encoder.blocks.{i}.attn.{query,value,out}.bias         (no K bias!)
//   encoder.blocks.{i}.mlp_ln.{weight,bias}                (pre-mlp LN)
//   encoder.blocks.{i}.mlp.0.weight / bias                 (fc1)
//   encoder.blocks.{i}.mlp.2.weight / bias                 (fc2)
//   encoder.ln_post.{weight,bias}                          (final LN)
//
// Decoder: same scheme + cross_attn / cross_attn_ln blocks.
// ════════════════════════════════════════════════════════════════════════════

impl WhisperRotor {
    /// Load a whisper-tiny.en GGML model (F16 / Q8_0 / F32 supported).
    /// Dequantises all weights to f32, then quantises to our per-row INT8 via
    /// `Affine::from_fp32`. Same accuracy path as the safetensors loader; the
    /// purpose is to validate the GGML translation route end-to-end.
    pub fn load_ggml(path: &str) -> Result<Self> {
        let bytes = std::fs::read(path).with_context(|| format!("read {path}"))?;
        let mut c = Cursor::new(&bytes);
        let (cfg, _ftype) = parse_header(&mut c)?;
        if cfg.d_model != WhisperConfig::TINY_EN.d_model
            || cfg.n_encoder_layers != WhisperConfig::TINY_EN.n_encoder_layers
            || cfg.vocab_size != WhisperConfig::TINY_EN.vocab_size
        {
            bail!(
                "ggml model shape {cfg:?} does not match tiny.en. Other variants are loadable; \
                 just need a different Config than TINY_EN."
            );
        }
        skip_mel_and_vocab(&mut c)?;
        let tensors = parse_tensors(&mut c)?;

        // Map name → dequantised f32 row-major. Total dequant memory for
        // tiny.en is ~144 MB (f32) — temporary; freed after Affine quant.
        let mut store: HashMap<String, Vec<f32>> = HashMap::with_capacity(tensors.len());
        let mut shapes: HashMap<String, Vec<usize>> = HashMap::with_capacity(tensors.len());
        for t in tensors {
            let f = dequant_to_f32(&t)?;
            shapes.insert(t.name.clone(), t.shape.clone());
            store.insert(t.name, f);
        }

        // ── encoder ──
        let conv1 = build_conv1d(&store, &shapes, "encoder.conv1", cfg.n_mels, cfg.d_model, 3, 1, 1)?;
        let conv2 = build_conv1d(&store, &shapes, "encoder.conv2", cfg.d_model, cfg.d_model, 3, 2, 1)?;
        let enc_pos_embed = pull_flat(
            &store,
            &shapes,
            "encoder.positional_embedding",
            &[cfg.max_source_positions, cfg.d_model],
        )?;

        let mut enc_layers = Vec::with_capacity(cfg.n_encoder_layers);
        for i in 0..cfg.n_encoder_layers {
            let p = format!("encoder.blocks.{i}");
            enc_layers.push(EncoderLayer {
                self_attn_ln: build_ln(&store, &shapes, &format!("{p}.attn_ln"), cfg.d_model)?,
                self_attn: build_attn(&store, &shapes, &format!("{p}.attn"), &cfg)?,
                final_ln: build_ln(&store, &shapes, &format!("{p}.mlp_ln"), cfg.d_model)?,
                mlp: build_mlp(&store, &shapes, &p, &cfg)?,
            });
        }
        let enc_final_ln = build_ln(&store, &shapes, "encoder.ln_post", cfg.d_model)?;

        // ── decoder ──
        let dec_tok_embed = pull_flat(
            &store,
            &shapes,
            "decoder.token_embedding.weight",
            &[cfg.vocab_size, cfg.d_model],
        )?;
        let dec_pos_embed = pull_flat(
            &store,
            &shapes,
            "decoder.positional_embedding",
            &[cfg.max_target_positions, cfg.d_model],
        )?;
        let mut dec_layers = Vec::with_capacity(cfg.n_decoder_layers);
        for i in 0..cfg.n_decoder_layers {
            let p = format!("decoder.blocks.{i}");
            dec_layers.push(DecoderLayer {
                self_attn_ln: build_ln(&store, &shapes, &format!("{p}.attn_ln"), cfg.d_model)?,
                self_attn: build_attn(&store, &shapes, &format!("{p}.attn"), &cfg)?,
                encoder_attn_ln: build_ln(&store, &shapes, &format!("{p}.cross_attn_ln"), cfg.d_model)?,
                encoder_attn: build_attn(&store, &shapes, &format!("{p}.cross_attn"), &cfg)?,
                final_ln: build_ln(&store, &shapes, &format!("{p}.mlp_ln"), cfg.d_model)?,
                mlp: build_mlp(&store, &shapes, &p, &cfg)?,
            });
        }
        let dec_final_ln = build_ln(&store, &shapes, "decoder.ln", cfg.d_model)?;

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

/// Pull a tensor by exact name and verify its shape; return the flat f32 vec.
fn pull_flat(
    store: &HashMap<String, Vec<f32>>,
    shapes: &HashMap<String, Vec<usize>>,
    name: &str,
    expect_shape: &[usize],
) -> Result<Vec<f32>> {
    let s = shapes
        .get(name)
        .ok_or_else(|| anyhow!("ggml: missing tensor {name}"))?;
    if s != expect_shape {
        bail!("ggml: {name} expected shape {expect_shape:?}, got {s:?}");
    }
    store
        .get(name)
        .cloned()
        .ok_or_else(|| anyhow!("ggml: tensor data missing for {name}"))
}

/// Pull a tensor, allowing an optional alternative shape (e.g., the conv biases
/// that whisper.cpp's converter reshapes to `[n, 1]`).
fn pull_flat_lax(
    store: &HashMap<String, Vec<f32>>,
    shapes: &HashMap<String, Vec<usize>>,
    name: &str,
    expect_n_elems: usize,
) -> Result<Vec<f32>> {
    let s = shapes
        .get(name)
        .ok_or_else(|| anyhow!("ggml: missing tensor {name}"))?;
    let n: usize = s.iter().product();
    if n != expect_n_elems {
        bail!("ggml: {name} expected {expect_n_elems} elements, got {n}");
    }
    store
        .get(name)
        .cloned()
        .ok_or_else(|| anyhow!("ggml: tensor data missing for {name}"))
}

fn build_conv1d(
    store: &HashMap<String, Vec<f32>>,
    shapes: &HashMap<String, Vec<usize>>,
    prefix: &str,
    in_ch: usize,
    out_ch: usize,
    kernel: usize,
    stride: usize,
    padding: usize,
) -> Result<Conv1d> {
    let w = pull_flat(
        store,
        shapes,
        &format!("{prefix}.weight"),
        &[out_ch, in_ch, kernel],
    )?;
    // Bias is stored as either [out_ch] or [out_ch, 1] per the converter.
    let b = pull_flat_lax(store, shapes, &format!("{prefix}.bias"), out_ch)?;
    Ok(Conv1d {
        w,
        b,
        in_ch,
        out_ch,
        kernel,
        stride,
        padding,
    })
}

fn build_ln(
    store: &HashMap<String, Vec<f32>>,
    shapes: &HashMap<String, Vec<usize>>,
    prefix: &str,
    d: usize,
) -> Result<Normalize> {
    let w = pull_flat(store, shapes, &format!("{prefix}.weight"), &[d])?;
    let b = pull_flat(store, shapes, &format!("{prefix}.bias"), &[d])?;
    Ok(Normalize::from_weights(w, b))
}

fn build_affine(
    store: &HashMap<String, Vec<f32>>,
    shapes: &HashMap<String, Vec<usize>>,
    prefix: &str,
    in_dim: usize,
    out_dim: usize,
    has_bias: bool,
) -> Result<LinAffine> {
    let w = pull_flat(store, shapes, &format!("{prefix}.weight"), &[out_dim, in_dim])?;
    let b = if has_bias {
        pull_flat(store, shapes, &format!("{prefix}.bias"), &[out_dim])?
    } else {
        vec![0.0; out_dim]
    };
    Ok(LinAffine::Int8(Affine::from_fp32(&w, b, in_dim, out_dim)))
}

fn build_attn(
    store: &HashMap<String, Vec<f32>>,
    shapes: &HashMap<String, Vec<usize>>,
    prefix: &str,
    cfg: &WhisperConfig,
) -> Result<AttnHeads> {
    let d = cfg.d_model;
    // whisper.cpp / openai-whisper: q/v/out have bias; k has no bias. Same as HF.
    Ok(AttnHeads {
        q: build_affine(store, shapes, &format!("{prefix}.query"), d, d, true)?,
        k: build_affine(store, shapes, &format!("{prefix}.key"), d, d, false)?,
        v: build_affine(store, shapes, &format!("{prefix}.value"), d, d, true)?,
        o: build_affine(store, shapes, &format!("{prefix}.out"), d, d, true)?,
        n_heads: cfg.n_heads,
        head_dim: cfg.head_dim,
    })
}

fn build_mlp(
    store: &HashMap<String, Vec<f32>>,
    shapes: &HashMap<String, Vec<usize>>,
    prefix: &str,
    cfg: &WhisperConfig,
) -> Result<Mlp> {
    Ok(Mlp {
        fc1: build_affine(store, shapes, &format!("{prefix}.mlp.0"), cfg.d_model, cfg.ffn_dim, true)?,
        fc2: build_affine(store, shapes, &format!("{prefix}.mlp.2"), cfg.ffn_dim, cfg.d_model, true)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_round_trip_sanity() {
        // f16(1.0) bit pattern = 0x3c00
        assert!((f16_to_f32(0x3c00) - 1.0).abs() < 1e-6);
        // f16(2.0) bit pattern = 0x4000
        assert!((f16_to_f32(0x4000) - 2.0).abs() < 1e-6);
        // f16(-1.0) bit pattern = 0xbc00
        assert!((f16_to_f32(0xbc00) + 1.0).abs() < 1e-6);
        // f16(0.5) bit pattern = 0x3800
        assert!((f16_to_f32(0x3800) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn loads_q8_0_ggml_end_to_end() {
        let path = "models/whisper-tiny.en/ggml-tiny.en-q8_0.bin";
        if !std::path::Path::new(path).exists() {
            eprintln!("skipped: {path} not present");
            return;
        }
        let w = WhisperRotor::load_ggml(path).expect("load_ggml");
        assert_eq!(w.cfg.d_model, 384);
        assert_eq!(w.cfg.vocab_size, 51864);
        assert_eq!(w.enc_layers.len(), 4);
        assert_eq!(w.dec_layers.len(), 4);
        // Sanity: the dequantised token embedding should be the same SHAPE as
        // the safetensors path. (Magnitudes will differ by Q8_0 quant noise.)
        assert_eq!(w.dec_tok_embed.len(), 51864 * 384);
        assert!(w.enc_pos_embed.iter().all(|v| v.is_finite()));
        assert!(w.dec_tok_embed.iter().all(|v| v.is_finite()));
    }
}
