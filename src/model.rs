//! Streaming acoustic model — **inference** side, pure Rust, candle-free.
//!
//! Mirrors the config-S architecture the candle trainer (`bin/train`) optimizes, so a
//! trained safetensors checkpoint drops straight in via [`AcousticModel::load_weights`]:
//!   logmel → in_proj → N×[ LN → diagonal-SSM → SiLU → out_proj (+res)
//!                          LN → MLP(4×, GELU) (+res) ] → CTC head
//! The diagonal SSM keeps O(1) state per step (`h_t = a⊙h_{t-1} + (1−a)⊙u_t`,
//! `a = σ(decay)`), so the same forward streams frame-synchronously.
//!
//! Math is matched to candle exactly (Linear `[out,in]`, biased LayerNorm with eps=1e-5,
//! tanh-approx GELU, SiLU) and verified by `bin/train --logit-match`.

use anyhow::{bail, Context, Result};
use safetensors::{Dtype, SafeTensors};

/// CTC vocabulary: 0 = blank, 1 = space, 2..=27 = a..z, 28 = apostrophe.
pub const VOCAB: usize = 29;

fn idx_to_char(i: usize) -> Option<char> {
    match i {
        0 => None, // CTC blank
        1 => Some(' '),
        2..=27 => Some((b'a' + (i as u8 - 2)) as char),
        28 => Some('\''),
        _ => None,
    }
}

// --- activations (matched to candle) ---
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}
/// tanh-approximation GELU — candle's `Tensor::gelu()`.
fn gelu(x: f32) -> f32 {
    const C: f32 = 0.797_884_56; // sqrt(2/pi)
    0.5 * x * (1.0 + (C * (x + 0.044715 * x * x * x)).tanh())
}

/// Deterministic small PRNG for reproducible random init.
struct Lcg(u64);
impl Lcg {
    fn new(seed: u64) -> Self {
        Lcg(seed)
    }
    fn next_f32(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 40) as f32 / (1u32 << 24) as f32 - 0.5
    }
    fn fill(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.next_f32() * scale).collect()
    }
}

/// `y = x·Wᵀ + b`, with `w` stored row-major `[out_dim][in_dim]` — candle's layout.
struct Linear {
    w: Vec<f32>,
    b: Vec<f32>,
    in_dim: usize,
    out_dim: usize,
}
impl Linear {
    fn random(in_dim: usize, out_dim: usize, rng: &mut Lcg) -> Self {
        let scale = (2.0 / in_dim as f32).sqrt(); // He-ish
        Self {
            w: rng.fill(in_dim * out_dim, scale),
            b: vec![0.0; out_dim],
            in_dim,
            out_dim,
        }
    }
    fn forward(&self, x: &[f32], out: &mut [f32]) {
        for o in 0..self.out_dim {
            let row = &self.w[o * self.in_dim..(o + 1) * self.in_dim];
            let mut acc = self.b[o];
            for i in 0..self.in_dim {
                acc = x[i].mul_add(row[i], acc); // FMA
            }
            out[o] = acc;
        }
    }
}

/// LayerNorm over the feature dim: `(x−μ)/√(σ²+eps)·w + b`, biased variance (÷d).
struct LayerNorm {
    w: Vec<f32>,
    b: Vec<f32>,
    eps: f32,
}
impl LayerNorm {
    fn forward(&self, x: &[f32], out: &mut [f32]) {
        let d = x.len();
        let mean = x.iter().sum::<f32>() / d as f32;
        let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
        let inv = 1.0 / (var + self.eps).sqrt();
        for j in 0..d {
            out[j] = (x[j] - mean) * inv * self.w[j] + self.b[j];
        }
    }
}

/// Model size. Config-S: d=192, 6 layers, MLP 4×, ≈2.24 M params.
#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub n_mels: usize,
    pub d: usize,
    pub layers: usize,
    pub mlp_mult: usize,
    pub vocab: usize,
}
impl Config {
    pub fn small(n_mels: usize) -> Self {
        Config {
            n_mels,
            d: 192,
            layers: 6,
            mlp_mult: 4,
            vocab: VOCAB,
        }
    }
}

/// One Conformer-flavored block: causal diagonal-SSM sub-layer + MLP, each pre-normed
/// with a residual. Identical structure to the candle trainer's `Block`.
struct Block {
    ln1: LayerNorm,
    ssm_in: Linear,
    decay: Vec<f32>, // [d] decay logits; a = sigmoid(decay)
    ssm_out: Linear,
    ln2: LayerNorm,
    mlp1: Linear,
    mlp2: Linear,
    d: usize,
}

impl Block {
    fn random(cfg: &Config, rng: &mut Lcg) -> Self {
        let d = cfg.d;
        Self {
            ln1: LayerNorm {
                w: vec![1.0; d],
                b: vec![0.0; d],
                eps: 1e-5,
            },
            ssm_in: Linear::random(d, d, rng),
            decay: rng.fill(d, 1.0),
            ssm_out: Linear::random(d, d, rng),
            ln2: LayerNorm {
                w: vec![1.0; d],
                b: vec![0.0; d],
                eps: 1e-5,
            },
            mlp1: Linear::random(d, cfg.mlp_mult * d, rng),
            mlp2: Linear::random(cfg.mlp_mult * d, d, rng),
            d,
        }
    }

    /// Streaming block step: `x [T][d] → [T][d]`, threading the SSM state `h [d]` across
    /// calls. Batch use is just this with a fresh zero state (see `AcousticModel::forward`).
    fn forward_seq(&self, x: &[Vec<f32>], h: &mut [f32]) -> Vec<Vec<f32>> {
        let t = x.len();
        let d = self.d;
        let a: Vec<f32> = self.decay.iter().map(|&v| sigmoid(v)).collect();

        // SSM sub-layer: LN → ssm_in → scan → SiLU → ssm_out → residual.
        let mut normed = vec![0.0f32; d];
        let mut u = vec![0.0f32; d];
        let mut gated = vec![0.0f32; d];
        let mut so = vec![0.0f32; d];
        let mut mid: Vec<Vec<f32>> = Vec::with_capacity(t);
        for frame in x {
            self.ln1.forward(frame, &mut normed);
            self.ssm_in.forward(&normed, &mut u);
            for j in 0..d {
                h[j] = a[j] * h[j] + (1.0 - a[j]) * u[j]; // O(1) state
                gated[j] = silu(h[j]);
            }
            self.ssm_out.forward(&gated, &mut so);
            mid.push((0..d).map(|j| frame[j] + so[j]).collect());
        }

        // MLP sub-layer: LN → mlp1 → GELU → mlp2 → residual.
        let mut n2 = vec![0.0f32; d];
        let mut m1 = vec![0.0f32; self.mlp1.out_dim];
        let mut m2 = vec![0.0f32; d];
        let mut out = Vec::with_capacity(t);
        for row in &mid {
            self.ln2.forward(row, &mut n2);
            self.mlp1.forward(&n2, &mut m1);
            for v in m1.iter_mut() {
                *v = gelu(*v);
            }
            self.mlp2.forward(&m1, &mut m2);
            out.push((0..d).map(|j| row[j] + m2[j]).collect());
        }
        out
    }
}

/// Carried streaming state: per-block diagonal-SSM hidden state (`layers × d`).
/// Threading this across [`AcousticModel::step`] calls is what makes inference O(1)
/// per frame regardless of utterance length.
pub struct StreamState {
    h: Vec<Vec<f32>>,
}

/// logmel → in_proj → N blocks → CTC head. Pure Rust; candle-free at inference.
pub struct AcousticModel {
    in_proj: Linear,
    blocks: Vec<Block>,
    head: Linear,
    cfg: Config,
}

impl AcousticModel {
    /// Random-initialised model of the given config (gibberish output until trained).
    pub fn random(cfg: Config, seed: u64) -> Self {
        let mut rng = Lcg::new(seed);
        let in_proj = Linear::random(cfg.n_mels, cfg.d, &mut rng);
        let blocks = (0..cfg.layers)
            .map(|_| Block::random(&cfg, &mut rng))
            .collect();
        let head = Linear::random(cfg.d, cfg.vocab, &mut rng);
        Self {
            in_proj,
            blocks,
            head,
            cfg,
        }
    }

    pub fn config(&self) -> Config {
        self.cfg
    }

    /// Load a trained checkpoint (the `bin/train --save` safetensors). The config is
    /// inferred from tensor shapes, so any config-S/M/L checkpoint loads.
    pub fn load_weights(path: &str) -> Result<Self> {
        let buf = std::fs::read(path).with_context(|| format!("reading checkpoint {path}"))?;
        let st = SafeTensors::deserialize(&buf).with_context(|| format!("parsing {path}"))?;

        let get = |name: &str| -> Result<(Vec<usize>, Vec<f32>)> {
            let t = st
                .tensor(name)
                .map_err(|e| anyhow::anyhow!("missing tensor `{name}`: {e}"))?;
            if t.dtype() != Dtype::F32 {
                bail!("`{name}`: expected f32, got {:?}", t.dtype());
            }
            let data = t
                .data()
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            Ok((t.shape().to_vec(), data))
        };
        let lin = |p: &str| -> Result<Linear> {
            let (ws, w) = get(&format!("{p}.weight"))?;
            let (_, b) = get(&format!("{p}.bias"))?;
            Ok(Linear {
                out_dim: ws[0],
                in_dim: ws[1],
                w,
                b,
            })
        };
        let ln = |p: &str| -> Result<LayerNorm> {
            let (_, w) = get(&format!("{p}.weight"))?;
            let (_, b) = get(&format!("{p}.bias"))?;
            Ok(LayerNorm { w, b, eps: 1e-5 })
        };

        // Infer config from shapes: in_proj.weight [d, n_mels], head.weight [vocab, d],
        // block0.mlp1.weight [mlp_mult·d, d]; #blocks from block{i}.decay presence.
        let (ipw, _) = get("in_proj.weight")?;
        let (d, n_mels) = (ipw[0], ipw[1]);
        let (hw, _) = get("head.weight")?;
        let vocab = hw[0];
        let (m1w, _) = get("block0.mlp1.weight")?;
        let mlp_mult = m1w[0] / d;
        let mut layers = 0usize;
        while st.tensor(&format!("block{layers}.decay")).is_ok() {
            layers += 1;
        }
        if layers == 0 {
            bail!("{path}: no blocks found (block0.decay missing)");
        }
        let cfg = Config {
            n_mels,
            d,
            layers,
            mlp_mult,
            vocab,
        };

        let in_proj = lin("in_proj")?;
        let mut blocks = Vec::with_capacity(layers);
        for i in 0..layers {
            let p = format!("block{i}");
            let (_, decay) = get(&format!("{p}.decay"))?;
            blocks.push(Block {
                ln1: ln(&format!("{p}.ln1"))?,
                ssm_in: lin(&format!("{p}.ssm_in"))?,
                decay,
                ssm_out: lin(&format!("{p}.ssm_out"))?,
                ln2: ln(&format!("{p}.ln2"))?,
                mlp1: lin(&format!("{p}.mlp1"))?,
                mlp2: lin(&format!("{p}.mlp2"))?,
                d,
            });
        }
        let head = lin("head")?;
        Ok(Self {
            in_proj,
            blocks,
            head,
            cfg,
        })
    }

    /// A fresh (zeroed) streaming state for this model.
    pub fn new_state(&self) -> StreamState {
        StreamState {
            h: vec![vec![0.0f32; self.cfg.d]; self.cfg.layers],
        }
    }

    /// Streaming step: process `frames` (`T × n_mels`) → logits (`T × VOCAB`), threading
    /// the per-block SSM state in `state`. Carrying `state` across calls is **identical**
    /// to one `forward` over the concatenation — the model is fully causal (no lookahead).
    pub fn step(&self, frames: &[Vec<f32>], state: &mut StreamState) -> Vec<Vec<f32>> {
        let mut x: Vec<Vec<f32>> = frames
            .iter()
            .map(|f| {
                let mut o = vec![0.0f32; self.cfg.d];
                self.in_proj.forward(f, &mut o);
                o
            })
            .collect();
        for (bi, block) in self.blocks.iter().enumerate() {
            x = block.forward_seq(&x, &mut state.h[bi]);
        }
        x.iter()
            .map(|h| {
                let mut o = vec![0.0f32; self.cfg.vocab];
                self.head.forward(h, &mut o);
                o
            })
            .collect()
    }

    /// Batch forward over the whole sequence (fresh state). `frames T×n_mels → T×VOCAB`.
    pub fn forward(&self, frames: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let mut state = self.new_state();
        self.step(frames, &mut state)
    }
}

/// Greedy CTC decode: argmax per frame, collapse consecutive repeats, drop blanks.
pub fn ctc_greedy_decode(logits: &[Vec<f32>]) -> String {
    let mut s = String::new();
    let mut prev = usize::MAX;
    for row in logits {
        let mut best = 0usize;
        let mut bv = f32::NEG_INFINITY;
        for (i, &v) in row.iter().enumerate() {
            if v > bv {
                bv = v;
                best = i;
            }
        }
        if best != prev {
            if let Some(c) = idx_to_char(best) {
                s.push(c);
            }
        }
        prev = best;
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forward_shape_and_finite() {
        let cfg = Config::small(40);
        let m = AcousticModel::random(cfg, 0xABCD);
        let frames: Vec<Vec<f32>> = (0..12).map(|_| vec![0.1f32; 40]).collect();
        let logits = m.forward(&frames);
        assert_eq!(logits.len(), 12);
        assert_eq!(logits[0].len(), VOCAB);
        assert!(logits.iter().flatten().all(|v| v.is_finite()));
    }

    #[test]
    fn streaming_step_matches_batch_forward() {
        // The O(1) state carry must be exact: decoding in chunks (threading StreamState)
        // equals one batch forward over the whole sequence.
        let m = AcousticModel::random(Config::small(40), 7);
        let frames: Vec<Vec<f32>> = (0..53)
            .map(|i| {
                (0..40)
                    .map(|j| ((i * 3 + j) as f32 * 0.07).sin() * 0.4)
                    .collect()
            })
            .collect();
        let batch = m.forward(&frames);

        let mut state = m.new_state();
        let mut streamed: Vec<Vec<f32>> = Vec::new();
        for chunk in frames.chunks(7) {
            streamed.extend(m.step(chunk, &mut state));
        }
        assert_eq!(batch.len(), streamed.len());
        let mut max = 0f32;
        for (a, b) in batch.iter().zip(&streamed) {
            for (x, y) in a.iter().zip(b) {
                max = max.max((x - y).abs());
            }
        }
        assert!(
            max < 1e-6,
            "chunked decode diverged from batch: max |Δ| = {max}"
        );
    }

    #[test]
    fn gelu_silu_reference_points() {
        assert!((gelu(0.0)).abs() < 1e-6);
        assert!((gelu(1.0) - 0.8411).abs() < 1e-3); // tanh-approx GELU(1) ≈ 0.8412
        assert!((silu(0.0)).abs() < 1e-6);
        assert!((silu(1.0) - 0.7311).abs() < 1e-3);
    }
}
