//! Streaming acoustic model — **inference** side, pure Rust, candle-free.
//!
//! The model is one composition of a small primitive set — every layer is one of these,
//! and nothing else:
//!   • `Affine`     `y = xWᵀ + b`                       (Linear)
//!   • `Normalize`  `y = (x−μ)/σ · w + b`               (LayerNorm — a B/U ratio)
//!   • `Scan`       `h_t = a⊙h_{t-1} + (1−a)⊙u_t`       (diagonal SSM, O(1) state, a=σ(decay))
//!   • `Activation` pointwise SiLU / GELU
//!   • `Residual`   `x + f(x)`
//!
//! A block is just their composition, twice (pre-norm + residual each):
//!   ssm:  x + Affine(SiLU(Scan(Affine(Normalize x))))
//!   mlp:  x + Affine(GELU(Affine(Normalize x)))
//! and the whole net is  logmel → Affine → N×block → Affine(head).
//!
//! This mirrors the config-S architecture the candle trainer (`bin/train`) optimizes, so a
//! trained safetensors checkpoint drops straight in via [`AcousticModel::load_weights`].
//! Math is matched to candle exactly (Linear `[out,in]`, biased LayerNorm eps=1e-5,
//! tanh-approx GELU, SiLU) and verified by `bin/train --logit-match`.

use crate::arch::{self, Backend, Lin, Norm};
use crate::rotor::rotor_forward_init;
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

// --- pointwise scalar kernels (matched to candle) ---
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

// ═══════════════════════════════════════════════════════════════════════════
// PRIMITIVES — the model is a composition of exactly these.
// Each is a sequence map `[T][·] → [T][·]` (the `Scan` also threads its state).
// ═══════════════════════════════════════════════════════════════════════════

/// **Affine** `y = x·Wᵀ + b` with **symmetric per-row INT8 quantised weights**.
/// `w_i8` is row-major `[out_dim][in_dim]` int8; per row `o` the f32 weight is
/// `W[o,i] = w_i8[o,i] * scale[o]`, where `scale[o] = max_abs(W_fp32[o,:]) / 127`
/// (symmetric, no zero-point — `project_quant_flawstore_tax`: 2.1%-greedy-flip mode
/// vs affine offset's 18.8%). Weights quantise once at load via [`Affine::from_fp32`].
///
/// Memory win: 4× smaller weight tensor → fits in L1/L2 for d=192 6-layer rotor.
/// Inner loop uses x86_64 AVX2+FMA intrinsics directly (`_mm256_cvtepi8_epi32` +
/// `_mm256_cvtepi32_ps` + `_mm256_fmadd_ps`) — 4 SIMD instructions per 8-lane chunk
/// — falling back to scalar on non-AVX2 hardware. The previous `wide::f32x8` path
/// regressed (16+ scalar `as f32` per chunk) because `wide` lacked a SIMD i8→f32
/// conversion; the intrinsics version restores the cache-fit + bandwidth advantage.
pub(crate) struct Affine {
    pub(crate) w_i8: Vec<i8>,
    pub(crate) scale: Vec<f32>,
    pub(crate) b: Vec<f32>,
    pub(crate) in_dim: usize,
    pub(crate) out_dim: usize,
}

/// Mixed-precision dot product `Σ_i x[i] * (w_i8[i] as f32)`. AVX2+FMA fast path
/// (`_mm_loadl_epi64` → `_mm256_cvtepi8_epi32` → `_mm256_cvtepi32_ps` → FMA), scalar
/// fallback for non-x86 / pre-Haswell CPUs.
#[inline]
fn dot_i8_f32(x: &[f32], w_i8: &[i8], n: usize) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: feature-detected; both slices have length ≥ n.
            return unsafe { dot_i8_f32_avx2(x.as_ptr(), w_i8.as_ptr(), n) };
        }
    }
    let mut acc = 0.0f32;
    for i in 0..n {
        acc += x[i] * (w_i8[i] as f32);
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_i8_f32_avx2(x: *const f32, w_i8: *const i8, n: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    let n8 = n & !7;
    let mut i = 0usize;
    while i < n8 {
        // Load 8 i8 (low 64 bits of a 128-bit reg), sign-extend to 8 i32, convert to f32.
        let wi8 = _mm_loadl_epi64(w_i8.add(i) as *const __m128i);
        let wi32 = _mm256_cvtepi8_epi32(wi8);
        let wf32 = _mm256_cvtepi32_ps(wi32);
        // Load 8 f32 input lanes, FMA into accumulator.
        let xf32 = _mm256_loadu_ps(x.add(i));
        acc = _mm256_fmadd_ps(xf32, wf32, acc);
        i += 8;
    }
    // Horizontal sum of the 8 lanes.
    let mut buf = [0.0f32; 8];
    _mm256_storeu_ps(buf.as_mut_ptr(), acc);
    let mut s: f32 = buf.iter().sum();
    // Scalar tail.
    while i < n {
        s += *x.add(i) * (*w_i8.add(i) as f32);
        i += 1;
    }
    s
}

impl Affine {
    fn random(in_dim: usize, out_dim: usize, rng: &mut Lcg) -> Self {
        let scale = (2.0 / in_dim as f32).sqrt(); // He-ish
        let w_fp32 = rng.fill(in_dim * out_dim, scale);
        Self::from_fp32(&w_fp32, vec![0.0; out_dim], in_dim, out_dim)
    }

    /// Reconstruct the original f32 weight matrix from INT8 + per-row scale.
    /// Used by the GPU loader to upload as f16.
    pub fn dequantise(&self) -> Vec<f32> {
        let n = self.in_dim;
        let mut out = Vec::with_capacity(self.out_dim * n);
        for o in 0..self.out_dim {
            let s = self.scale[o];
            for i in 0..n {
                out.push(self.w_i8[o * n + i] as f32 * s);
            }
        }
        out
    }
    /// Owned-copy accessor for the bias vector.
    pub fn bias_vec(&self) -> Vec<f32> {
        self.b.clone()
    }
    /// Dims (in_dim, out_dim).
    pub fn dims(&self) -> (usize, usize) {
        (self.in_dim, self.out_dim)
    }

    /// Quantise an fp32 weight tensor to symmetric per-row int8 at load time.
    pub(crate) fn from_fp32(w_fp32: &[f32], b: Vec<f32>, in_dim: usize, out_dim: usize) -> Self {
        assert_eq!(w_fp32.len(), in_dim * out_dim);
        let mut w_i8 = Vec::with_capacity(in_dim * out_dim);
        let mut scale = Vec::with_capacity(out_dim);
        for o in 0..out_dim {
            let row = &w_fp32[o * in_dim..(o + 1) * in_dim];
            let max_abs = row.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
            let s = if max_abs > 1e-12 { max_abs / 127.0 } else { 1.0 };
            scale.push(s);
            for &v in row {
                let q = (v / s).round().clamp(-127.0, 127.0) as i8;
                w_i8.push(q);
            }
        }
        Self { w_i8, scale, b, in_dim, out_dim }
    }

    /// One frame: `out[o] = b[o] + scale[o] * Σ_i x[i] * w_i8[o,i]`. Dequant scale
    /// applied once per row, outside the inner dot product so the i8 weights stay
    /// packed through the whole SIMD reduction.
    pub(crate) fn frame(&self, x: &[f32], out: &mut [f32]) {
        let n = self.in_dim;
        // aarch64 dotprod GET: quantise the activation to i8 once, then `sdot`
        // (i8×i8) per row — the ARM metal's bulk multiply-accumulate, twin of x86
        // VNNI. Real dot, no +128 correction. ~4-16× the scalar walk; `dotprod`
        // is on every ARMv8.2+ core (incl. the phone).
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("dotprod") {
                let (x_i8, x_scale, _sum) = crate::vnni::quantise_row_i8(x);
                for o in 0..self.out_dim {
                    let row = &self.w_i8[o * n..(o + 1) * n];
                    let acc = unsafe { crate::vnni::dot_i8_i8_sdot(row.as_ptr(), x_i8.as_ptr(), n) };
                    out[o] = (acc as f32) * self.scale[o] * x_scale + self.b[o];
                }
                return;
            }
        }
        for o in 0..self.out_dim {
            let row = &self.w_i8[o * n..(o + 1) * n];
            let s = self.scale[o];
            let acc = dot_i8_f32(x, row, n);
            out[o] = acc * s + self.b[o];
        }
    }
    /// Per-frame matmul, batch-parallel across the T input frames via Rayon.
    /// Frames are independent here (the only frame-coupled op in the network is
    /// the mixer's scan, which lives outside `Affine`); the SIMD'd inner loop
    /// is small enough that Rayon's adaptive splitting will batch frames into
    /// thread-local chunks rather than spawn-per-frame.
    pub(crate) fn apply(&self, seq: &[Vec<f32>]) -> Vec<Vec<f32>> {
        use rayon::prelude::*;
        seq.par_iter()
            .map(|x| {
                let mut o = vec![0.0f32; self.out_dim];
                self.frame(x, &mut o);
                o
            })
            .collect()
    }
}

/// **Normalize** (LayerNorm over the feature dim): `(x−μ)/√(σ²+eps)·w + b`, biased var (÷d).
pub(crate) struct Normalize {
    pub(crate) w: Vec<f32>,
    pub(crate) b: Vec<f32>,
    pub(crate) eps: f32,
}
impl Normalize {
    pub(crate) fn unit(d: usize) -> Self {
        Normalize {
            w: vec![1.0; d],
            b: vec![0.0; d],
            eps: 1e-5,
        }
    }
    /// Construct from explicit γ/β weights (the LayerNorm parameters as stored in a
    /// checkpoint). `eps` defaults to 1e-5; whisper uses 1e-5 throughout.
    pub(crate) fn from_weights(w: Vec<f32>, b: Vec<f32>) -> Self {
        debug_assert_eq!(w.len(), b.len());
        Normalize { w, b, eps: 1e-5 }
    }
    /// Owned-copy accessor: (weight, bias). Used by the GPU loader.
    pub fn weights_vec(&self) -> (Vec<f32>, Vec<f32>) {
        (self.w.clone(), self.b.clone())
    }
    /// Layernorm epsilon (matches CPU path; pass to layernorm_batched).
    pub fn eps(&self) -> f32 { self.eps }
    pub(crate) fn apply(&self, seq: &[Vec<f32>]) -> Vec<Vec<f32>> {
        use rayon::prelude::*;
        seq.par_iter()
            .map(|x| {
                let mut out = vec![0.0f32; x.len()];
                layernorm_row(x, &self.w, &self.b, self.eps, &mut out);
                out
            })
            .collect()
    }
}

/// Single-row LayerNorm: `out = ((x - mean(x)) / √(var + eps)) * w + b`.
/// AVX2+FMA fast path: SIMD'd mean, SIMD'd variance, broadcast inv-stddev,
/// FMA chain for the per-element scale+bias.  Scalar fallback for non-x86.
#[inline]
pub(crate) fn layernorm_row(x: &[f32], w: &[f32], b: &[f32], eps: f32, out: &mut [f32]) {
    let d = x.len();
    debug_assert_eq!(w.len(), d);
    debug_assert_eq!(b.len(), d);
    debug_assert_eq!(out.len(), d);
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: feature-detected; lengths checked above.
            unsafe { layernorm_row_avx2(x.as_ptr(), w.as_ptr(), b.as_ptr(), eps, out.as_mut_ptr(), d) };
            return;
        }
    }
    let mean = x.iter().sum::<f32>() / d as f32;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
    let inv = 1.0 / (var + eps).sqrt();
    for j in 0..d {
        out[j] = (x[j] - mean) * inv * w[j] + b[j];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn layernorm_row_avx2(
    x: *const f32,
    w: *const f32,
    b: *const f32,
    eps: f32,
    out: *mut f32,
    d: usize,
) {
    use std::arch::x86_64::*;
    // ── Pass 1: mean ──
    let mut acc = _mm256_setzero_ps();
    let n8 = d & !7;
    let mut i = 0usize;
    while i < n8 {
        acc = _mm256_add_ps(acc, _mm256_loadu_ps(x.add(i)));
        i += 8;
    }
    let mut buf = [0.0f32; 8];
    _mm256_storeu_ps(buf.as_mut_ptr(), acc);
    let mut sum: f32 = buf.iter().sum();
    while i < d {
        sum += *x.add(i);
        i += 1;
    }
    let mean = sum / d as f32;
    // ── Pass 2: variance (SIMD (x - mean)^2 sum) ──
    let mean_v = _mm256_set1_ps(mean);
    let mut var_acc = _mm256_setzero_ps();
    i = 0;
    while i < n8 {
        let xv = _mm256_loadu_ps(x.add(i));
        let diff = _mm256_sub_ps(xv, mean_v);
        var_acc = _mm256_fmadd_ps(diff, diff, var_acc);
        i += 8;
    }
    _mm256_storeu_ps(buf.as_mut_ptr(), var_acc);
    let mut var: f32 = buf.iter().sum();
    while i < d {
        let diff = *x.add(i) - mean;
        var += diff * diff;
        i += 1;
    }
    var /= d as f32;
    let inv_std = 1.0 / (var + eps).sqrt();
    // ── Pass 3: normalise + affine via FMA ──
    let inv_v = _mm256_set1_ps(inv_std);
    let neg_mean_inv = _mm256_set1_ps(-mean * inv_std);
    i = 0;
    while i < n8 {
        let xv = _mm256_loadu_ps(x.add(i));
        // (x - mean) * inv_std  =  x * inv_std + (-mean * inv_std)
        let normed = _mm256_fmadd_ps(xv, inv_v, neg_mean_inv);
        let wv = _mm256_loadu_ps(w.add(i));
        let bv = _mm256_loadu_ps(b.add(i));
        let result = _mm256_fmadd_ps(normed, wv, bv);
        _mm256_storeu_ps(out.add(i), result);
        i += 8;
    }
    while i < d {
        let xv = *x.add(i);
        *out.add(i) = (xv - mean) * inv_std * *w.add(i) + *b.add(i);
        i += 1;
    }
}

/// **Scan** — diagonal SSM recurrence `h_t = a⊙h_{t-1} + (1−a)⊙u_t`, `a = σ(decay)`.
/// O(1) state per step; `h` is threaded across calls so streaming == one batch forward.
struct Scan {
    decay: Vec<f32>,
}
impl Scan {
    fn apply(&self, u: &[Vec<f32>], h: &mut [f32]) -> Vec<Vec<f32>> {
        let d = self.decay.len();
        let a: Vec<f32> = self.decay.iter().map(|&v| sigmoid(v)).collect();
        u.iter()
            .map(|u_t| {
                for j in 0..d {
                    h[j] = a[j] * h[j] + (1.0 - a[j]) * u_t[j];
                }
                h.to_vec()
            })
            .collect()
    }
}

/// **Rotor mixer** — the input-selective unitary recurrence `ψ_t = R(θ_t)ψ_{t-1} + u_t`,
/// `θ_t = theta_gen·u_t` (capacity in the angle generator). Drop-in alternative to [`Scan`]
/// at the temporal-mixer seam; see [`crate::rotor`]. `theta_gen` maps `d → d/2` (one angle
/// per SO(2) plane). The carried state `h` (d-dim) is `ψ_{t-1}`, threaded like the SSM's.
struct Rotor {
    theta_gen: Affine, // d -> d/2 (angle generator)
    rho: Vec<f32>,     // d/2 per-plane damping a=σ(decay); recency + bounded state
}
impl Rotor {
    fn apply(&self, u: &[Vec<f32>], h: &mut [f32]) -> Vec<Vec<f32>> {
        let d = h.len();
        let t = u.len();
        let theta: Vec<f32> = self.theta_gen.apply(u).into_iter().flatten().collect();
        let uflat: Vec<f32> = u.iter().flatten().copied().collect();
        let psi = rotor_forward_init(&theta, &uflat, &self.rho, t, d, h);
        psi.chunks_exact(d).map(|r| r.to_vec()).collect()
    }
}

/// The block's temporal mixer: the two **cell species** of the trinity past the throne
/// (Sanguine `ThreeChordCube.two_cell_species`, `NullCell`). One sign in the recurrence decides
/// which:
/// - **`Diag`** (the diagonal SSM, [`Scan`]): decay `a ∈ (0,1)`; its inverse divides by `a` and
///   blows up — `/` is **singular**, lossy, not reversible. This is the **Null cell** (`NB`).
/// - **`Rotor`** ([`Rotor`], SO(2)): norm-preserving and exactly invertible (`R(θ)⁻¹ = R(−θ)`) —
///   `/` is **total**, reversible. This is the **Being cell** (`B/U`).
///
/// The damped rotor (`ρ⊙R(θ) + (1−ρ)u`, `crate::rotor`) is the two composed — the Being
/// rotation over the Null decay — and the throne `B = 1` is the shared identity (no mixing).
/// Selected at load time by whether the checkpoint carries `theta_gen` (rotor) or `decay`
/// (diagonal).
enum Mixer {
    Diag(Scan),
    Rotor(Rotor),
}
impl Mixer {
    fn apply(&self, u: &[Vec<f32>], h: &mut [f32]) -> Vec<Vec<f32>> {
        match self {
            Mixer::Diag(s) => s.apply(u, h),
            Mixer::Rotor(r) => r.apply(u, h),
        }
    }
}

/// **Activation** — pointwise nonlinearity.
#[derive(Clone, Copy)]
enum Activation {
    Silu,
    Gelu,
}
impl Activation {
    fn apply(self, seq: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let f = match self {
            Activation::Silu => silu,
            Activation::Gelu => gelu,
        };
        seq.iter().map(|row| row.iter().map(|&v| f(v)).collect()).collect()
    }
}

/// **Residual** — `a + b` elementwise over the sequence.
fn residual(a: &[Vec<f32>], b: &[Vec<f32>]) -> Vec<Vec<f32>> {
    a.iter()
        .zip(b)
        .map(|(x, y)| x.iter().zip(y).map(|(p, q)| p + q).collect())
        .collect()
}

/// Model size. Config-S: d=192, 6 layers, MLP 4×.
#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub n_mels: usize,
    pub d: usize,
    pub layers: usize,
    pub mlp_mult: usize,
    pub vocab: usize,
    pub subsample: usize, // frame-stacking factor (1 = none); blocks run at T/subsample
}
impl Config {
    pub fn small(n_mels: usize) -> Self {
        Config {
            n_mels,
            d: 192,
            layers: 6,
            mlp_mult: 4,
            vocab: VOCAB,
            subsample: 1,
        }
    }
}

/// Frame-stacking subsampler (f32 mirror of `bin/train::stack_frames`): group `s` consecutive
/// frames into one `s·M` vector → `T/s` rows. Deterministic, so train ≡ infer. `s = 1` is identity.
fn stack_frames(x: &[Vec<f32>], s: usize) -> Vec<Vec<f32>> {
    if s <= 1 || x.is_empty() {
        return x.to_vec();
    }
    let m = x[0].len();
    let t2 = (x.len() / s) * s;
    (0..t2)
        .step_by(s)
        .map(|i| {
            let mut row = Vec::with_capacity(s * m);
            for j in 0..s {
                row.extend_from_slice(&x[i + j]);
            }
            row
        })
        .collect()
}

/// One Conformer-flavored block: a diagonal-SSM sub-layer and an MLP sub-layer, each
/// pre-normed with a residual — i.e. two `Residual ∘ (primitive composition)` stages.
/// Identical structure to the candle trainer's `Block`.
struct Block {
    ln1: Normalize,
    ssm_in: Affine,
    mixer: Mixer,
    ssm_out: Affine,
    ln2: Normalize,
    mlp1: Affine,
    mlp2: Affine,
}

impl Block {
    fn random(cfg: &Config, rng: &mut Lcg) -> Self {
        let d = cfg.d;
        Self {
            ln1: Normalize::unit(d),
            ssm_in: Affine::random(d, d, rng),
            mixer: Mixer::Diag(Scan { decay: rng.fill(d, 1.0) }),
            ssm_out: Affine::random(d, d, rng),
            ln2: Normalize::unit(d),
            mlp1: Affine::random(d, cfg.mlp_mult * d, rng),
            mlp2: Affine::random(cfg.mlp_mult * d, d, rng),
        }
    }
}

/// Pure-Rust interpreter of [`arch::net_forward`]: borrows a model's weights and a mutable
/// streaming state, supplies each primitive over `Vec<Vec<f32>>`. The `scan` threads the
/// per-block SSM state, so carrying it across `step` calls == one batch forward.
struct F32Backend<'a> {
    m: &'a AcousticModel,
    state: &'a mut StreamState,
}

impl Backend for F32Backend<'_> {
    type T = Vec<Vec<f32>>;
    fn layers(&self) -> usize {
        self.m.blocks.len()
    }
    fn in_proj(&mut self, x: &Self::T) -> Result<Self::T> {
        let xs = stack_frames(x, self.m.cfg.subsample);
        Ok(self.m.in_proj.apply(&xs))
    }
    fn head(&mut self, x: &Self::T) -> Result<Self::T> {
        Ok(self.m.head.apply(x))
    }
    fn norm(&mut self, b: usize, which: Norm, x: &Self::T) -> Result<Self::T> {
        let n = match which {
            Norm::Ln1 => &self.m.blocks[b].ln1,
            Norm::Ln2 => &self.m.blocks[b].ln2,
        };
        Ok(n.apply(x))
    }
    fn affine(&mut self, b: usize, which: Lin, x: &Self::T) -> Result<Self::T> {
        let bl = &self.m.blocks[b];
        let a = match which {
            Lin::SsmIn => &bl.ssm_in,
            Lin::SsmOut => &bl.ssm_out,
            Lin::Mlp1 => &bl.mlp1,
            Lin::Mlp2 => &bl.mlp2,
        };
        Ok(a.apply(x))
    }
    fn scan(&mut self, b: usize, u: &Self::T) -> Result<Self::T> {
        Ok(self.m.blocks[b].mixer.apply(u, &mut self.state.h[b]))
    }
    fn silu(&mut self, x: &Self::T) -> Result<Self::T> {
        Ok(Activation::Silu.apply(x))
    }
    fn gelu(&mut self, x: &Self::T) -> Result<Self::T> {
        Ok(Activation::Gelu.apply(x))
    }
    fn add(&mut self, a: &Self::T, b: &Self::T) -> Result<Self::T> {
        Ok(residual(a, b))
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
    in_proj: Affine,
    blocks: Vec<Block>,
    head: Affine,
    cfg: Config,
}

impl AcousticModel {
    /// Random-initialised model of the given config (gibberish output until trained).
    pub fn random(cfg: Config, seed: u64) -> Self {
        let mut rng = Lcg::new(seed);
        let in_proj = Affine::random(cfg.subsample.max(1) * cfg.n_mels, cfg.d, &mut rng);
        let blocks = (0..cfg.layers)
            .map(|_| Block::random(&cfg, &mut rng))
            .collect();
        let head = Affine::random(cfg.d, cfg.vocab, &mut rng);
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
        let affine = |p: &str| -> Result<Affine> {
            let (ws, w) = get(&format!("{p}.weight"))?;
            let (_, b) = get(&format!("{p}.bias"))?;
            // INT8 symmetric per-row quantise at load (memory `project_quant_flawstore_tax`:
            // symmetric → 2.1% greedy flip vs affine offset's 18.8%; use symmetric).
            Ok(Affine::from_fp32(&w, b, ws[1], ws[0]))
        };
        let norm = |p: &str| -> Result<Normalize> {
            let (_, w) = get(&format!("{p}.weight"))?;
            let (_, b) = get(&format!("{p}.bias"))?;
            Ok(Normalize { w, b, eps: 1e-5 })
        };

        // Infer config from shapes: in_proj.weight [d, subsample·n_mels], head.weight [vocab, d],
        // block0.mlp1.weight [mlp_mult·d, d]; #blocks from block{i}.ln1 presence. The temporal
        // mixer is the rotor when block0.theta_gen is present, else the diagonal SSM (decay).
        // The frame-stacking factor is stored as the constant tensor `meta_subsample` (1 if absent).
        let (ipw, _) = get("in_proj.weight")?;
        let subsample = get("meta_subsample")
            .ok()
            .and_then(|(_, v)| v.first().map(|&f| (f.round() as usize).max(1)))
            .unwrap_or(1);
        let (d, n_mels) = (ipw[0], ipw[1] / subsample);
        let (hw, _) = get("head.weight")?;
        let vocab = hw[0];
        let (m1w, _) = get("block0.mlp1.weight")?;
        let mlp_mult = m1w[0] / d;
        let rotor = st.tensor("block0.theta_gen.weight").is_ok();
        let mut layers = 0usize;
        while st.tensor(&format!("block{layers}.ln1.weight")).is_ok() {
            layers += 1;
        }
        if layers == 0 {
            bail!("{path}: no blocks found (block0.ln1.weight missing)");
        }
        let cfg = Config {
            n_mels,
            d,
            layers,
            mlp_mult,
            vocab,
            subsample,
        };

        let in_proj = affine("in_proj")?;
        let mut blocks = Vec::with_capacity(layers);
        for i in 0..layers {
            let p = format!("block{i}");
            let mixer = if rotor {
                // theta_gen.weight is [d/2, d]; bias is implicit zero (linear_no_bias).
                // decay is per-plane [d/2]; ρ = σ(decay) (damped rotor, recency + bounded state).
                let (ws, w) = get(&format!("{p}.theta_gen.weight"))?;
                let theta_gen = Affine::from_fp32(&w, vec![0.0; ws[0]], ws[1], ws[0]);
                let (_, decay) = get(&format!("{p}.decay"))?;
                let rho: Vec<f32> = decay.iter().map(|&v| sigmoid(v)).collect();
                Mixer::Rotor(Rotor { theta_gen, rho })
            } else {
                let (_, decay) = get(&format!("{p}.decay"))?;
                Mixer::Diag(Scan { decay })
            };
            blocks.push(Block {
                ln1: norm(&format!("{p}.ln1"))?,
                ssm_in: affine(&format!("{p}.ssm_in"))?,
                mixer,
                ssm_out: affine(&format!("{p}.ssm_out"))?,
                ln2: norm(&format!("{p}.ln2"))?,
                mlp1: affine(&format!("{p}.mlp1"))?,
                mlp2: affine(&format!("{p}.mlp2"))?,
            });
        }
        let head = affine("head")?;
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
    /// Runs the single shared architecture ([`arch::net_forward`]) via the f32 backend.
    pub fn step(&self, frames: &[Vec<f32>], state: &mut StreamState) -> Vec<Vec<f32>> {
        let mut b = F32Backend { m: self, state };
        arch::net_forward(&mut b, frames.to_vec()).expect("f32 backend is infallible")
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
