//! AVX-VNNI INT8×INT8 matmul (`VPDPBUSD`) — whisper.cpp's hidden edge.
//!
//! Our existing `dot_i8_f32_avx2` does INT8 weights × **f32** activations via
//! `sign-extend → cvtepi32_ps → fmadd_ps`, 4 instructions per 8 lanes.
//! AVX-VNNI's `VPDPBUSD` does **u8×i8 → i32 multiply-add in ONE instruction
//! over 32 lanes**, accumulating 4 products per 32-bit dword.  That's 16×
//! theoretical throughput on the inner loop, paid back via per-frame
//! activation quantisation (`f32 → i8 + scale + sum`).
//!
//! Per the sanguine `src/numerics/Simd.s` substrate's pattern (named
//! Comb leaves for each x86 instruction), the projector mapping is just
//! "add the name."  VPDPBUSD isn't in Simd.s yet — that's the gap, but the
//! shape `vdot_u8_i8 = "vpdpbusd"` is one line away.  We're authoring the
//! Rust equivalent: a kernel that names the instruction directly.
//!
//! ## The unsigned×signed math
//!
//! VPDPBUSD takes `u8 src1` × `i8 src2`.  Our weights are i8 (range -128..127),
//! activations are i8 after quantisation.  Trick: keep weights stored as
//! `u8 = i8 + 128` (range 0..255).  Then for one row:
//!
//!     dot_VPDPBUSD = Σ (w_i + 128) · a_i = (Σ w_i · a_i) + 128 · (Σ a_i)
//!
//! The real dot product is the VPDPBUSD result minus `128 · sum(activations)`,
//! computed once per frame.  Scales apply outside the integer path.
//!
//! ## Why activation quantisation is cheap
//!
//! Per frame at d=384: one pass finds `max_abs`, second pass divides by
//! `max_abs/127` and rounds.  ~10 µs vs ~600 ms encoder time — negligible.
//! The matmul savings dominate.

use crate::model::Affine;
use rayon::prelude::*;

/// AVX-VNNI variant of `Affine`: weights stored as `u8 = i8 + 128`,
/// matmul through `VPDPBUSD`.  Same per-row f16-equivalent f32 scale + bias
/// as `Affine`; the only added overhead is the per-frame activation quant.
pub struct AffineVnni {
    /// Per-row weights, `u8 = i8 + 128` (range 0..255).  Layout: `[out_dim, in_dim]`.
    pub w_u8: Vec<u8>,
    /// Per-row weight scale (same as `Affine::scale`).
    pub w_scale: Vec<f32>,
    pub b: Vec<f32>,
    pub in_dim: usize,
    pub out_dim: usize,
}

impl AffineVnni {
    /// Convert an existing INT8 `Affine` to the VNNI form.
    pub fn from_affine(a: &Affine) -> Self {
        let w_u8: Vec<u8> = a
            .w_i8
            .iter()
            .map(|&q| (q as i16 + 128) as u8)
            .collect();
        Self {
            w_u8,
            w_scale: a.scale.clone(),
            b: a.b.clone(),
            in_dim: a.in_dim,
            out_dim: a.out_dim,
        }
    }

    /// One frame: per-frame activation quantise → per-row VPDPBUSD dot →
    /// scale + bias.  Rayon-parallel over output rows.
    pub fn frame(&self, x: &[f32], out: &mut [f32]) {
        // Quantise the frame to i8 + scale + sum (once per frame).
        let (x_i8, x_scale, x_sum_i32) = quantise_row_i8(x);
        let corr = 128i32 * x_sum_i32; // correction to subtract from each row
        let n = self.in_dim;
        let inv_scale_x = x_scale;
        for o in 0..self.out_dim {
            let w_row = &self.w_u8[o * n..(o + 1) * n];
            let dp = dot_u8_i8(w_row, &x_i8, n);
            let real_dp = dp - corr; // real INT8 dot product
            // f32 result = scale_w[o] * scale_x * real_dp + bias[o]
            out[o] = self.b[o] + (real_dp as f32) * self.w_scale[o] * inv_scale_x;
        }
    }

    /// Batch apply, Rayon-parallel across frames (each frame self-contained
    /// after its own quantisation).
    pub fn apply(&self, seq: &[Vec<f32>]) -> Vec<Vec<f32>> {
        seq.par_iter()
            .map(|x| {
                let mut o = vec![0.0f32; self.out_dim];
                self.frame(x, &mut o);
                o
            })
            .collect()
    }
}

/// Per-frame INT8 quantisation: `q[i] = round(x[i] / scale)`, scale = max_abs/127.
/// Returns the quantised i8 row, the f32 scale, and the i32 sum of the quantised
/// values (for the VPDPBUSD correction step).
#[inline]
pub fn quantise_row_i8(x: &[f32]) -> (Vec<i8>, f32, i32) {
    let max_abs = x.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
    let scale = if max_abs > 1e-12 { max_abs / 127.0 } else { 1.0 };
    let inv = 1.0 / scale;
    let mut q = Vec::with_capacity(x.len());
    let mut sum: i32 = 0;
    for &v in x {
        let qi = (v * inv).round().clamp(-127.0, 127.0) as i8;
        q.push(qi);
        sum += qi as i32;
    }
    (q, scale, sum)
}

/// `Σ_i (w_u8[i] as u8) · (a_i8[i] as i8)` over `n` elements as i32.
/// AVX-VNNI fast path via VPDPBUSD; AVX2 fallback via cvt+fmadd; scalar fallback.
#[inline]
fn dot_u8_i8(w_u8: &[u8], a_i8: &[i8], n: usize) -> i32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avxvnni") {
            // SAFETY: feature detected; slices have length >= n.
            return unsafe { dot_u8_i8_vnni(w_u8.as_ptr(), a_i8.as_ptr(), n) };
        }
        if std::is_x86_feature_detected!("avx2") {
            return unsafe { dot_u8_i8_avx2(w_u8.as_ptr(), a_i8.as_ptr(), n) };
        }
    }
    let mut s = 0i32;
    for i in 0..n {
        s += (w_u8[i] as i16 * a_i8[i] as i16) as i32;
    }
    s
}

/// AVX-VNNI hot path: VPDPBUSD on 32-byte chunks.
/// One instruction = 32 u8×i8 multiplies + accumulate into 8 i32 dword lanes
/// (4 products per dword).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn dot_u8_i8_vnni(w_u8: *const u8, a_i8: *const i8, n: usize) -> i32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_si256();
    let n32 = n & !31;
    let mut i = 0usize;
    while i < n32 {
        let w_v = _mm256_loadu_si256(w_u8.add(i) as *const __m256i);
        let a_v = _mm256_loadu_si256(a_i8.add(i) as *const __m256i);
        acc = _mm256_dpbusd_avx_epi32(acc, w_v, a_v);
        i += 32;
    }
    // Horizontal sum of 8 i32 lanes.
    let mut buf = [0i32; 8];
    _mm256_storeu_si256(buf.as_mut_ptr() as *mut __m256i, acc);
    let mut s: i32 = buf.iter().sum();
    while i < n {
        s += (*w_u8.add(i) as i16 * *a_i8.add(i) as i16) as i32;
        i += 1;
    }
    s
}

/// AVX2 fallback (no VPDPBUSD): manual sign-extend + multiply-add.
/// Used when the CPU has AVX2 but not AVX-VNNI.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_u8_i8_avx2(w_u8: *const u8, a_i8: *const i8, n: usize) -> i32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_si256();
    let n16 = n & !15;
    let mut i = 0usize;
    while i < n16 {
        let w_lo = _mm256_cvtepu8_epi16(_mm_loadu_si128(w_u8.add(i) as *const __m128i));
        let a_lo = _mm256_cvtepi8_epi16(_mm_loadu_si128(a_i8.add(i) as *const __m128i));
        // Multiply 16 i16 lanes; sum adjacent pairs into 8 i32 lanes.
        let prod = _mm256_madd_epi16(w_lo, a_lo);
        acc = _mm256_add_epi32(acc, prod);
        i += 16;
    }
    let mut buf = [0i32; 8];
    _mm256_storeu_si256(buf.as_mut_ptr() as *mut __m256i, acc);
    let mut s: i32 = buf.iter().sum();
    while i < n {
        s += (*w_u8.add(i) as i16 * *a_i8.add(i) as i16) as i32;
        i += 1;
    }
    s
}

/// **The ARM metal's GET response.** aarch64 `sdot` twin of x86 `VPDPBUSD`:
/// `Σ_i (w_i8[i]) · (a_i8[i])` as i32 via `vdotq_s32` (4 i8×i8 products per i32
/// lane, ×4 lanes = 16 per instruction). Signed×signed, so — unlike VNNI's
/// u8×i8 — there is **no +128 correction**: this is the real dot directly. The
/// `dotprod` feature is on every ARMv8.2+ core, including the Snapdragon 7s Gen 3.
/// Same role the hashmap GET plays in Rust: the O(1) realization of the multiply.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
pub(crate) unsafe fn dot_i8_i8_sdot(w_i8: *const i8, a_i8: *const i8, n: usize) -> i32 {
    use std::arch::aarch64::*;
    use std::arch::asm;
    let mut acc = vdupq_n_s32(0);
    let n16 = n & !15;
    let mut i = 0usize;
    while i < n16 {
        let w_v = vld1q_s8(w_i8.add(i));
        let a_v = vld1q_s8(a_i8.add(i));
        // The `sdot` intrinsic is nightly-gated; the *instruction* is stable via
        // asm. `acc.4s += dot(w.16b, a.16b)` — 16 i8×i8 products per instruction.
        asm!(
            "sdot {acc:v}.4s, {w:v}.16b, {a:v}.16b",
            acc = inout(vreg) acc,
            w = in(vreg) w_v,
            a = in(vreg) a_v,
            options(pure, nomem, nostack),
        );
        i += 16;
    }
    let mut s = vaddvq_s32(acc);
    while i < n {
        s += (*w_i8.add(i) as i16 * *a_i8.add(i) as i16) as i32;
        i += 1;
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg_f32(state: &mut u64) -> f32 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        (*state >> 40) as f32 / (1u32 << 24) as f32 - 0.5
    }

    #[test]
    fn quantise_round_trips_signed_range() {
        let x = vec![-1.0f32, -0.5, 0.0, 0.5, 1.0];
        let (q, s, sum) = quantise_row_i8(&x);
        assert_eq!(q.len(), 5);
        // max_abs = 1.0; scale = 1.0/127; q[0] = -127, q[4] = +127
        assert_eq!(q[0], -127);
        assert_eq!(q[4], 127);
        assert!((s - 1.0 / 127.0).abs() < 1e-6);
        // sum: -127 + ~-64 + 0 + ~64 + 127 ≈ 0
        assert!(sum.abs() < 5, "sum drift: {sum}");
    }

    #[test]
    fn affine_vnni_matmul_matches_int8_reference() {
        // VNNI matmul output (after scale + correction) should match the
        // existing f32-based INT8 path within quantisation noise.
        let in_dim = 64;
        let out_dim = 8;
        let mut rng = 0xC0FFEEu64;
        let w_fp32: Vec<f32> = (0..in_dim * out_dim).map(|_| lcg_f32(&mut rng)).collect();
        let bias: Vec<f32> = (0..out_dim).map(|_| lcg_f32(&mut rng) * 0.1).collect();
        let x: Vec<f32> = (0..in_dim).map(|_| lcg_f32(&mut rng)).collect();

        let a_int8 = Affine::from_fp32(&w_fp32, bias.clone(), in_dim, out_dim);
        let mut ref_out = vec![0.0f32; out_dim];
        a_int8.frame(&x, &mut ref_out);

        let a_vnni = AffineVnni::from_affine(&a_int8);
        let mut got = vec![0.0f32; out_dim];
        a_vnni.frame(&x, &mut got);

        // Tolerance: VNNI does (i8×i8) integer arithmetic vs INT8 path's
        // (i8 × f32) — both quantise weights identically but VNNI also
        // quantises activations.  Accept ~5% relative error (1 LSB of activation scale).
        for (g, r) in got.iter().zip(ref_out.iter()) {
            let err = (g - r).abs() / r.abs().max(1.0);
            assert!(err < 0.05, "vnni mismatch: got {g}, ref {r} (err {err})");
        }
    }
}
