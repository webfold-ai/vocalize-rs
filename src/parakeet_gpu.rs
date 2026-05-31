//! Parakeet on GPU — cudarc + NVRTC-compiled CUDA kernels.
//!
//! Architecture mirror of `parakeet.rs` (CPU) but every per-frame op lives on
//! the device. Weights are uploaded to f16 at load time (~2× compression vs
//! f32, lets the 110m fit in <500 MB GPU RAM). Activations stay f32 for now
//! since the encoder is small enough not to need them quantised on a 3060.
//!
//! Kernel strategy:
//!   * Reuse what peregrine's `gguf-compare/src/gpu.rs` already provides
//!     (layernorm_batched, gelu_batched, conv2d_chw, gemm_naive, etc.) by
//!     embedding the same kernel sources here. Vocalize stays
//!     self-contained — no `gguf-compare` crate dep.
//!   * Add parakeet-specific kernels for: Transformer-XL relpos MHA, 1D
//!     depthwise conv (kernel=9 for the Conformer conv module), GLU, BN
//!     (inference), pure SiLU, xscaling, sinusoidal pos-emb, and an LSTM
//!     cell step (for the TDT prediction net).
//!
//! Compiled at startup via NVRTC. Requires libcuda.so.1 + libnvrtc.so at
//! runtime (the toolkit's headers are NOT needed — we use software f16
//! conversion like peregrine does).

#![cfg(feature = "gpu")]

use anyhow::{anyhow, Context, Result};
use cudarc::driver::{CudaDevice, CudaFunction, CudaSlice, DeviceRepr, LaunchAsync, LaunchConfig};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use std::sync::Arc;

use crate::parakeet::ParakeetConfig;

// ════════════════════════════════════════════════════════════════════════════
// CUDA kernels — peregrine's reusable set + parakeet-specific additions.
// ════════════════════════════════════════════════════════════════════════════

/// All parakeet CUDA kernels in one NVRTC compilation unit. Includes
/// software f16↔f32 conversion (no cuda_fp16.h dep) and reused kernels
/// matching peregrine's gpu.rs API.
const KERNELS: &str = r#"
// ── f16 ↔ f32 software conversion (matches peregrine/h2f & f2h) ──────────
__device__ __forceinline__ float h2f(unsigned short h) {
    unsigned int sign = ((unsigned int)(h & 0x8000)) << 16;
    unsigned int exp = (h >> 10) & 0x1f;
    unsigned int mant = h & 0x3ff;
    unsigned int bits;
    if (exp == 0) {
        if (mant == 0) { bits = sign; }
        else {
            int e = -1; unsigned int m = mant;
            do { e++; m <<= 1; } while (!(m & 0x400));
            m &= 0x3ff;
            bits = sign | ((unsigned int)(127 - 15 - e) << 23) | (m << 13);
        }
    } else if (exp == 0x1f) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    return __int_as_float(bits);
}

__device__ __forceinline__ unsigned short f2h(float f) {
    unsigned int x = __float_as_int(f);
    unsigned int sign = (x >> 16) & 0x8000;
    int exp = (x >> 23) & 0xff;
    unsigned int mant = x & 0x7fffff;
    if (exp == 0xff) return (unsigned short)(sign | 0x7c00 | (mant ? 0x200 : 0));
    int e = exp - 127 + 15;
    if (e >= 0x1f) return (unsigned short)(sign | 0x7c00);
    if (e <= 0) {
        if (e < -10) return (unsigned short)sign;
        unsigned int m = (mant | 0x800000) >> (1 - e);
        return (unsigned short)(sign | ((m + 0x1000) >> 13));
    }
    unsigned int h = sign | ((unsigned int)e << 10) | (mant >> 13);
    if ((mant & 0x1000) && ((mant & 0x2000) || (mant & 0xfff))) h += 1;
    return (unsigned short)h;
}

extern "C" __global__ void cast_f32_to_f16(unsigned short* out, const float* in, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = f2h(in[i]);
}

// ── LayerNorm over last dim n, for `rows` rows ───────────────────────────
extern "C" __global__ void layernorm_batched(float* Y, const float* X,
                                             const float* w, const float* b,
                                             int rows, int n, float eps) {
    int row = blockIdx.x;
    if (row >= rows) return;
    const float* x = X + (size_t)row * n;
    float* y = Y + (size_t)row * n;
    __shared__ float sh[256];
    int t = threadIdx.x;
    float s = 0.f;
    for (int i = t; i < n; i += blockDim.x) s += x[i];
    sh[t] = s; __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) { if (t < o) sh[t] += sh[t + o]; __syncthreads(); }
    float mean = sh[0] / n; __syncthreads();
    float v = 0.f;
    for (int i = t; i < n; i += blockDim.x) { float d = x[i] - mean; v += d * d; }
    sh[t] = v; __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) { if (t < o) sh[t] += sh[t + o]; __syncthreads(); }
    float inv = rsqrtf(sh[0] / n + eps);
    for (int i = t; i < n; i += blockDim.x) y[i] = (x[i] - mean) * inv * w[i] + b[i];
}

// ── Linear: C[M,N] = bias[N] + A[M,K](f32) · W[N,K](f16)ᵀ ─────────────────
extern "C" __global__ void linear_f16w(float* C, const float* A,
                                       const unsigned short* W, const float* bias,
                                       int M, int N, int K) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)M * N) return;
    int m = idx / N, nn = idx % N;
    const float* a = A + (size_t)m * K;
    const unsigned short* w = W + (size_t)nn * K;
    float acc = bias ? bias[nn] : 0.f;
    for (int k = 0; k < K; k++) acc += a[k] * h2f(w[k]);
    C[idx] = acc;
}

// ── Element-wise activations ─────────────────────────────────────────────
extern "C" __global__ void silu_inplace(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float v = x[i]; x[i] = v / (1.f + expf(-v)); }
}

extern "C" __global__ void gelu_inplace(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float v = x[i]; x[i] = 0.5f * v * (1.f + erff(v * 0.70710678f)); }
}

extern "C" __global__ void relu_inplace(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float v = x[i]; x[i] = v > 0.f ? v : 0.f; }
}

extern "C" __global__ void add_inplace(float* a, const float* b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] += b[i];
}

extern "C" __global__ void add_scaled_inplace(float* a, const float* b, float s, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] += s * b[i];
}

extern "C" __global__ void scale_inplace(float* a, float s, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] *= s;
}

// ── GLU: out[i] = a[i] * sigmoid(b[i]).  Input h[t,2d] split halves. ──────
extern "C" __global__ void glu_split(float* out, const float* h, int t, int d) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)t * d) return;
    int ti = idx / d, di = idx % d;
    float a = h[(size_t)ti * 2 * d + di];
    float b = h[(size_t)ti * 2 * d + d + di];
    out[idx] = a / (1.f + expf(-b));
}

// ── BatchNorm 1D (inference): out[t,c] = (x - mean[c]) / sqrt(var[c]+eps) * γ[c] + β[c]
// Composed with subsequent SiLU.  Input layout: x[T*d] row-major.
extern "C" __global__ void bn_silu_inplace(float* x, const float* mean,
                                           const float* var,
                                           const float* gamma, const float* beta,
                                           int t, int d, float eps) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)t * d) return;
    int di = idx % d;
    float inv = rsqrtf(var[di] + eps);
    float n = (x[idx] - mean[di]) * inv * gamma[di] + beta[di];
    x[idx] = n / (1.f + expf(-n));   // SiLU fused
}

// ── 1D depthwise conv along T axis, kernel=K, stride=1, pad=K/2 ──────────
// Input/Output layout: [T, D] row-major. weight: [D, K] (one filter per channel).
// bias: [D]. K is template-parameterised at launch time.
extern "C" __global__ void depthwise1d_conv(float* out, const float* x,
                                            const float* w, const float* b,
                                            int t, int d, int k) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)t * d) return;
    int ti = idx / d, di = idx % d;
    int pad = k / 2;
    float acc = b[di];
    for (int ki = 0; ki < k; ki++) {
        int s = ti + ki - pad;
        if (s < 0 || s >= t) continue;
        acc += w[di * k + ki] * x[(size_t)s * d + di];
    }
    out[idx] = acc;
}

// ── 2D conv (channels-first) — peregrine's conv2d_chw, used for subsampling ──
extern "C" __global__ void conv2d_chw(float* out, const float* in,
                                      const unsigned short* w, const float* bias,
                                      int cin, int h, int W, int cout,
                                      int k, int s, int pad, int ho, int wo) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)cout * ho * wo) return;
    int oc = idx / ((size_t)ho * wo);
    int rem = idx % ((size_t)ho * wo);
    int oy = rem / wo, ox = rem % wo;
    float acc = bias ? bias[oc] : 0.f;
    for (int ic = 0; ic < cin; ic++)
        for (int ky = 0; ky < k; ky++) {
            int iy = oy * s + ky - pad; if (iy < 0 || iy >= h) continue;
            for (int kx = 0; kx < k; kx++) {
                int ix = ox * s + kx - pad; if (ix < 0 || ix >= W) continue;
                acc += in[((size_t)ic * h + iy) * W + ix] *
                       h2f(w[(((size_t)oc * cin + ic) * k + ky) * k + kx]);
            }
        }
    out[idx] = acc;
}

// ── 2D depthwise conv (groups=cin=cout), used for subsampling dw1/dw2 ──
extern "C" __global__ void conv2d_dw(float* out, const float* in,
                                     const unsigned short* w, const float* bias,
                                     int c, int h, int W,
                                     int k, int s, int pad, int ho, int wo) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)c * ho * wo) return;
    int ci = idx / ((size_t)ho * wo);
    int rem = idx % ((size_t)ho * wo);
    int oy = rem / wo, ox = rem % wo;
    float acc = bias ? bias[ci] : 0.f;
    for (int ky = 0; ky < k; ky++) {
        int iy = oy * s + ky - pad; if (iy < 0 || iy >= h) continue;
        for (int kx = 0; kx < k; kx++) {
            int ix = ox * s + kx - pad; if (ix < 0 || ix >= W) continue;
            acc += in[((size_t)ci * h + iy) * W + ix] *
                   h2f(w[((size_t)ci * k + ky) * k + kx]);
        }
    }
    out[idx] = acc;
}

// ── Subsampling permute+reshape: [C, T, F] -> [T, C*F] ──────────────────
extern "C" __global__ void permute_chw_to_tcf(float* out, const float* in,
                                              int c, int t, int f) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)t * c * f;
    if (idx >= total) return;
    int fi = idx % f; size_t r = idx / f;
    int ci = r % c; int ti = r / c;
    out[idx] = in[((size_t)ci * t + ti) * f + fi];
}

// ── Sinusoidal pos emb (Transformer-XL): length 2T-1, d_model ───────────
// pos[r][2di] = sin(rel/10000^(2di/d)), pos[r][2di+1] = cos(...)
extern "C" __global__ void sinusoidal_pos_emb_xl(float* out, int t_seq, int d) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    int pos_len = 2 * t_seq - 1;
    if (idx >= (size_t)pos_len * d) return;
    int r = idx / d, di = idx % d;
    float rel = (float)((int)t_seq - 1 - r);
    int j = di / 2;
    float denom = powf(10000.f, 2.f * (float)j / (float)d);
    float ang = rel / denom;
    out[idx] = (di & 1) ? cosf(ang) : sinf(ang);
}

// ── Transformer-XL relpos MHA ───────────────────────────────────────────
// Inputs (all f32):
//   q   [t, d_model], k [t, d_model], v [t, d_model]
//   p   [pos_len, d_model] (post pos_proj)
//   bu  [n_heads, head_dim] (pos_bias_u)
//   bv  [n_heads, head_dim] (pos_bias_v)
// Output: out [t, d_model] (pre o_proj).
// Grid:  (n_heads, t)   Block: 1 (single thread per output position).  Each
// thread computes one (head, ti) output row across all kv. T is ~138 for
// 110m JFK so launching t*n_heads=1104 threads, each looping ~138 ks, is
// fine on a 3060 (3584 CUDA cores). For larger T this would want a tiled
// kernel, but this baseline gets us running.
extern "C" __global__ void relpos_mha_kernel(float* out,
                                             const float* q, const float* k, const float* v,
                                             const float* p, const float* bu, const float* bv,
                                             int t, int pos_len, int n_heads, int head_dim,
                                             float scale) {
    int h = blockIdx.x;
    int ti = blockIdx.y;
    if (h >= n_heads || ti >= t) return;
    int off = h * head_dim;
    int d_model = n_heads * head_dim;
    // Compute (q+u), (q+v) for this (h, ti).
    extern __shared__ float sh[];
    float* q_u = sh;                       // [head_dim]
    float* q_v = sh + head_dim;            // [head_dim]
    int tid = threadIdx.x;
    for (int j = tid; j < head_dim; j += blockDim.x) {
        float qj = q[(size_t)ti * d_model + off + j];
        q_u[j] = qj + bu[h * head_dim + j];
        q_v[j] = qj + bv[h * head_dim + j];
    }
    __syncthreads();
    // Phase 1: compute scores[t] = (q+u)·k_s and (q+v)·p_r for each s.
    // Then add BD with relshift, find max, softmax, weighted V.
    // For simplicity: each block does all of this in thread 0.
    if (tid != 0) return;
    // Score arrays in registers; we cap at t<=512 (110m has t=138).
    float scores[512];
    float max_s = -1e30f;
    // AC scoring
    for (int ks = 0; ks < t; ks++) {
        float s = 0.f;
        for (int j = 0; j < head_dim; j++) {
            s += q_u[j] * k[(size_t)ks * d_model + off + j];
        }
        scores[ks] = s * scale;
    }
    // BD: walk pos_emb with rel-shift index (pos_len = 2t-1, index r = ks + t-1 - ti)
    int offs = t - 1 - ti;
    for (int ks = 0; ks < t; ks++) {
        int r = ks + offs;
        if (r < 0) r = 0;
        if (r >= pos_len) r = pos_len - 1;
        float s = 0.f;
        for (int j = 0; j < head_dim; j++) {
            s += q_v[j] * p[(size_t)r * d_model + off + j];
        }
        scores[ks] += s * scale;
        if (scores[ks] > max_s) max_s = scores[ks];
    }
    // Softmax
    float sum = 0.f;
    for (int ks = 0; ks < t; ks++) {
        scores[ks] = expf(scores[ks] - max_s);
        sum += scores[ks];
    }
    float inv = (sum > 0.f) ? (1.f / sum) : 0.f;
    // Weighted V
    for (int j = 0; j < head_dim; j++) {
        float o = 0.f;
        for (int ks = 0; ks < t; ks++) {
            o += scores[ks] * inv * v[(size_t)ks * d_model + off + j];
        }
        out[(size_t)ti * d_model + off + j] = o;
    }
}

// ── LSTM cell step (single cell, batch 1).  Uses input x[H] + h_prev[H], c_prev[H].
// gates_w shape [4H, H] (input_proj), gates_b [4H] (input bias, merged), hidden_w [4H, H].
// Writes h_new[H], c_new[H] in place.
extern "C" __global__ void lstm_cell_step(
    float* h_new, float* c_new,
    const float* x, const float* h_prev, const float* c_prev,
    const float* iw, const float* ib, const float* hw,
    int H) {
    // Each thread computes one of the H output elements; block does the 4*H gates pre-act in
    // shared first.
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= H) return;
    // gates_pre[0..H]=i_pre, [H..2H]=f_pre, [2H..3H]=g_pre, [3H..4H]=o_pre.
    // gate_r = sum_k iw[r*H+k]*x[k] + ib[r] + sum_k hw[r*H+k]*h_prev[k].
    auto gate = [&](int r) -> float {
        float a = ib[r];
        for (int k = 0; k < H; k++) a += iw[r * H + k] * x[k];
        for (int k = 0; k < H; k++) a += hw[r * H + k] * h_prev[k];
        return a;
    };
    float i_pre = gate(idx);
    float f_pre = gate(H + idx);
    float g_pre = gate(2 * H + idx);
    float o_pre = gate(3 * H + idx);
    float i_g = 1.f / (1.f + expf(-i_pre));
    float f_g = 1.f / (1.f + expf(-f_pre));
    float g_g = tanhf(g_pre);
    float o_g = 1.f / (1.f + expf(-o_pre));
    float cn = f_g * c_prev[idx] + i_g * g_g;
    c_new[idx] = cn;
    h_new[idx] = o_g * tanhf(cn);
}

// ── ArgMax over row (returns int).  block per row, thread reduction. ─────
extern "C" __global__ void argmax_row(int* out, const float* x, int rows, int cols) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int t = threadIdx.x;
    __shared__ float vmax[256];
    __shared__ int   imax[256];
    float vm = -1e30f; int im = 0;
    for (int j = t; j < cols; j += blockDim.x) {
        float v = x[(size_t)row * cols + j];
        if (v > vm) { vm = v; im = j; }
    }
    vmax[t] = vm; imax[t] = im; __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
        if (t < o && vmax[t + o] > vmax[t]) { vmax[t] = vmax[t + o]; imax[t] = imax[t + o]; }
        __syncthreads();
    }
    if (t == 0) out[row] = imax[0];
}
"#;

// ════════════════════════════════════════════════════════════════════════════
// ParakeetGpu — public entry point.
// ════════════════════════════════════════════════════════════════════════════

/// Parakeet 110m / 600m on GPU. Forward path mirrors `Parakeet::encode` but
/// every per-frame op runs on the device. Weights loaded f32 → f16 (saves
/// half the GPU RAM; the encoder is small enough we don't lose meaningful
/// accuracy).
pub struct ParakeetGpu {
    cfg: ParakeetConfig,
    dev: Arc<CudaDevice>,
    // Kernels — compiled once at startup.
    // (We carry direct CudaFunction handles to avoid get_func() overhead
    // every launch.)
    f_layernorm: CudaFunction,
    f_linear_f16: CudaFunction,
    f_silu: CudaFunction,
    f_gelu: CudaFunction,
    f_relu: CudaFunction,
    f_add: CudaFunction,
    f_add_scaled: CudaFunction,
    f_scale: CudaFunction,
    f_glu: CudaFunction,
    f_bn_silu: CudaFunction,
    f_depthwise1d: CudaFunction,
    f_conv2d_chw: CudaFunction,
    f_conv2d_dw: CudaFunction,
    f_permute: CudaFunction,
    f_pos_emb_xl: CudaFunction,
    f_relpos_mha: CudaFunction,
    f_lstm_step: CudaFunction,
    f_argmax_row: CudaFunction,
    // Weights — see below; built by ParakeetGpu::load.
    // (Stubbed for the scaffolding commit; populated by the loader once
    // the kernel set is verified compiling on the GPU server.)
}

impl ParakeetGpu {
    /// Initialise CUDA, compile the kernel set, return an empty model
    /// handle. Use [`load`] to upload weights afterwards.
    pub fn init() -> Result<(Arc<CudaDevice>, Kernels)> {
        let dev = CudaDevice::new(0).context("CudaDevice::new(0)")?;
        let opts = CompileOptions { arch: Some("sm_86"), ..Default::default() };
        let ptx = compile_ptx_with_opts(KERNELS, opts)
            .context("NVRTC compile of parakeet KERNELS")?;
        dev.load_ptx(
            ptx,
            "pk",
            &[
                "cast_f32_to_f16", "layernorm_batched", "linear_f16w",
                "silu_inplace", "gelu_inplace", "relu_inplace",
                "add_inplace", "add_scaled_inplace", "scale_inplace",
                "glu_split", "bn_silu_inplace",
                "depthwise1d_conv", "conv2d_chw", "conv2d_dw",
                "permute_chw_to_tcf", "sinusoidal_pos_emb_xl",
                "relpos_mha_kernel", "lstm_cell_step", "argmax_row",
            ],
        )
        .context("load_ptx parakeet kernels")?;
        let k = Kernels {
            f_layernorm: dev.get_func("pk", "layernorm_batched")
                .ok_or_else(|| anyhow!("kernel layernorm_batched not found"))?,
            f_linear_f16: dev.get_func("pk", "linear_f16w")
                .ok_or_else(|| anyhow!("kernel linear_f16w not found"))?,
            f_silu: dev.get_func("pk", "silu_inplace")
                .ok_or_else(|| anyhow!("kernel silu_inplace not found"))?,
            f_gelu: dev.get_func("pk", "gelu_inplace")
                .ok_or_else(|| anyhow!("kernel gelu_inplace not found"))?,
            f_relu: dev.get_func("pk", "relu_inplace")
                .ok_or_else(|| anyhow!("kernel relu_inplace not found"))?,
            f_add: dev.get_func("pk", "add_inplace")
                .ok_or_else(|| anyhow!("kernel add_inplace not found"))?,
            f_add_scaled: dev.get_func("pk", "add_scaled_inplace")
                .ok_or_else(|| anyhow!("kernel add_scaled_inplace not found"))?,
            f_scale: dev.get_func("pk", "scale_inplace")
                .ok_or_else(|| anyhow!("kernel scale_inplace not found"))?,
            f_glu: dev.get_func("pk", "glu_split")
                .ok_or_else(|| anyhow!("kernel glu_split not found"))?,
            f_bn_silu: dev.get_func("pk", "bn_silu_inplace")
                .ok_or_else(|| anyhow!("kernel bn_silu_inplace not found"))?,
            f_depthwise1d: dev.get_func("pk", "depthwise1d_conv")
                .ok_or_else(|| anyhow!("kernel depthwise1d_conv not found"))?,
            f_conv2d_chw: dev.get_func("pk", "conv2d_chw")
                .ok_or_else(|| anyhow!("kernel conv2d_chw not found"))?,
            f_conv2d_dw: dev.get_func("pk", "conv2d_dw")
                .ok_or_else(|| anyhow!("kernel conv2d_dw not found"))?,
            f_permute: dev.get_func("pk", "permute_chw_to_tcf")
                .ok_or_else(|| anyhow!("kernel permute_chw_to_tcf not found"))?,
            f_pos_emb_xl: dev.get_func("pk", "sinusoidal_pos_emb_xl")
                .ok_or_else(|| anyhow!("kernel sinusoidal_pos_emb_xl not found"))?,
            f_relpos_mha: dev.get_func("pk", "relpos_mha_kernel")
                .ok_or_else(|| anyhow!("kernel relpos_mha_kernel not found"))?,
            f_lstm_step: dev.get_func("pk", "lstm_cell_step")
                .ok_or_else(|| anyhow!("kernel lstm_cell_step not found"))?,
            f_argmax_row: dev.get_func("pk", "argmax_row")
                .ok_or_else(|| anyhow!("kernel argmax_row not found"))?,
        };
        Ok((dev, k))
    }
}

/// Compiled CUDA function handles for the parakeet kernel set.
pub struct Kernels {
    pub f_layernorm: CudaFunction,
    pub f_linear_f16: CudaFunction,
    pub f_silu: CudaFunction,
    pub f_gelu: CudaFunction,
    pub f_relu: CudaFunction,
    pub f_add: CudaFunction,
    pub f_add_scaled: CudaFunction,
    pub f_scale: CudaFunction,
    pub f_glu: CudaFunction,
    pub f_bn_silu: CudaFunction,
    pub f_depthwise1d: CudaFunction,
    pub f_conv2d_chw: CudaFunction,
    pub f_conv2d_dw: CudaFunction,
    pub f_permute: CudaFunction,
    pub f_pos_emb_xl: CudaFunction,
    pub f_relpos_mha: CudaFunction,
    pub f_lstm_step: CudaFunction,
    pub f_argmax_row: CudaFunction,
}

// Helpers — match peregrine's launch-config idioms.
#[inline]
pub fn cfg1d(n: usize) -> LaunchConfig {
    LaunchConfig::for_num_elems(n as u32)
}
