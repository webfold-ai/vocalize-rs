//! Q4_0 block-wise quantisation — 4 bits per value with per-32-block f16 scale.
//!
//! This is whisper.cpp's reference Q4_0 quant, implemented from f32 weights in
//! pure Rust so we don't need a pre-quantised GGML file. Same algorithm as
//! `quantize_row_q4_0_reference` in `ggml-quants.c`:
//!
//! Per block of 32 values:
//!   1. Find the value `max` with the largest absolute magnitude.
//!   2. `delta = max / -8`   (signed; preserves the sign of the most extreme value)
//!   3. `id = 1 / delta`     (or 0 if delta is 0 — silent block)
//!   4. For each pair `(x0, x1)` at indices `(j, j+16)`:
//!         `q0 = min(15, (i8)(x0 * id + 8.5))`
//!         `q1 = min(15, (i8)(x1 * id + 8.5))`
//!         pack `(q1 << 4) | q0` into byte `j`
//!   5. Store f16(delta) + 16 packed nibble-bytes.  Block size = 18 bytes.
//!
//! **Layout note**: the low nibble of byte `j` is the weight at position `j`
//! (in 0..16); the high nibble is the weight at position `j+16` (in 16..32).
//! This is the ggml convention — different from the obvious "byte holds two
//! consecutive values" layout. The SIMD kernel reads it correctly.
//!
//! Storage: 18 bytes per 32 values = 4.5 bits/value, vs our INT8 path's 8 bits +
//! per-row scale = ~8 bits/value. Bandwidth ~1.78× lower for matmul.

pub const QK4_0: usize = 32;
pub const Q4_0_BLOCK_BYTES: usize = 18;
const Q4_0_NIBBLE_BYTES: usize = 16;

/// Encode an f32 array (length must be multiple of 32) into Q4_0 blocks.
/// Returns the packed bytes, one 18-byte block per 32 values.
pub fn quantise_q4_0(x: &[f32]) -> Vec<u8> {
    assert!(x.len().is_multiple_of(QK4_0), "Q4_0 input length must be multiple of 32");
    let n_blocks = x.len() / QK4_0;
    let mut out = Vec::with_capacity(n_blocks * Q4_0_BLOCK_BYTES);
    for block in x.chunks_exact(QK4_0) {
        // Find the value with the largest |.|.
        let mut max_abs = 0.0f32;
        let mut max_signed = 0.0f32;
        for &v in block {
            let va = v.abs();
            if va > max_abs {
                max_abs = va;
                max_signed = v;
            }
        }
        let delta = max_signed / -8.0;
        let id = if delta != 0.0 { 1.0 / delta } else { 0.0 };

        out.extend_from_slice(&f32_to_f16(delta).to_le_bytes());
        // Pack pairs (j, j+16) into byte j's low/high nibble.
        for j in 0..(QK4_0 / 2) {
            let x0 = block[j];
            let x1 = block[j + QK4_0 / 2];
            let q0 = ((x0 * id + 8.5) as i8).min(15).max(0) as u8;
            let q1 = ((x1 * id + 8.5) as i8).min(15).max(0) as u8;
            out.push(q0 | (q1 << 4));
        }
    }
    out
}

/// Decode Q4_0 blocks back to f32, for round-trip testing.
pub fn dequantise_q4_0(packed: &[u8], n_values: usize) -> Vec<f32> {
    assert_eq!(packed.len(), (n_values / QK4_0) * Q4_0_BLOCK_BYTES);
    let mut out = Vec::with_capacity(n_values);
    for block in packed.chunks_exact(Q4_0_BLOCK_BYTES) {
        let delta_bits = u16::from_le_bytes([block[0], block[1]]);
        let delta = f16_to_f32(delta_bits);
        let nibbles = &block[2..2 + Q4_0_NIBBLE_BYTES];
        // First half (positions 0..16) come from the low nibbles.
        let mut lo_vals = [0.0f32; 16];
        let mut hi_vals = [0.0f32; 16];
        for (j, &b) in nibbles.iter().enumerate() {
            let lo = ((b & 0x0F) as i8) - 8;
            let hi = (((b >> 4) & 0x0F) as i8) - 8;
            lo_vals[j] = lo as f32 * delta;
            hi_vals[j] = hi as f32 * delta;
        }
        out.extend_from_slice(&lo_vals);
        out.extend_from_slice(&hi_vals);
    }
    out
}

/// f32 → f16 (round-to-nearest-even).  Branchless; handles subnormals + Inf/NaN.
fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let mant = bits & 0x007F_FFFF;
    let exp = ((bits >> 23) & 0xFF) as i32;
    if exp == 0xFF {
        // Inf / NaN
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 0x1F {
        // Overflow → Inf
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        // Subnormal / underflow
        if new_exp < -10 {
            return sign;
        }
        let mant = mant | 0x0080_0000;
        let shift = 14 - new_exp;
        let rounded = (mant + ((1u32 << (shift - 1)).wrapping_sub(1)) + ((mant >> shift) & 1)) >> shift;
        return sign | rounded as u16;
    }
    // Normal: round mantissa
    let mant_h = (mant >> 13) as u16;
    // Round-to-nearest-even on the trailing 13 bits.
    let round_bit = (mant >> 12) & 1;
    let sticky = mant & 0x0FFF;
    let halfway_up = round_bit == 1 && (sticky != 0 || (mant_h & 1) != 0);
    let mant_rounded = if halfway_up { mant_h + 1 } else { mant_h };
    if mant_rounded > 0x3FF {
        // Mantissa overflow → bump exponent.
        sign | ((new_exp as u16 + 1) << 10)
    } else {
        sign | ((new_exp as u16) << 10) | mant_rounded
    }
}

/// IEEE binary16 → f32.  Reused from `whisper_ggml.rs` — keep both copies in
/// sync (intent is to consolidate when we get a second consumer).
fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) >> 15) & 0x1;
    let exp = ((bits as u32) >> 10) & 0x1f;
    let mant = (bits as u32) & 0x3ff;
    let bits32 = if exp == 0 {
        if mant == 0 {
            sign << 31
        } else {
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
        (sign << 31) | (0xff << 23) | (mant << 13)
    } else {
        let new_exp = exp + (127 - 15);
        (sign << 31) | (new_exp << 23) | (mant << 13)
    };
    f32::from_bits(bits32)
}

// ════════════════════════════════════════════════════════════════════════════
// AffineQ4_0 — Q4_0-storage equivalent of `model::Affine`.
//
// Per output row, weights are packed as (in_dim / 32) consecutive 18-byte
// blocks. The matmul applies the per-block f16 scale once + 32 FMAs against
// the input chunk. SIMD kernel below unpacks 16 nibble-bytes inline.
// ════════════════════════════════════════════════════════════════════════════

pub struct AffineQ4_0 {
    /// Packed nibbles + scales, row-major. Layout per row:
    ///   blocks_per_row × 18 bytes  (each block = 2 byte f16 scale + 16 byte nibbles)
    data: Vec<u8>,
    /// Per-output-row bias.
    pub b: Vec<f32>,
    pub in_dim: usize,
    pub out_dim: usize,
}

impl AffineQ4_0 {
    /// Quantise an f32 weight matrix [out_dim, in_dim] row-major into Q4_0.
    pub fn from_fp32(w_fp32: &[f32], b: Vec<f32>, in_dim: usize, out_dim: usize) -> Self {
        assert_eq!(w_fp32.len(), in_dim * out_dim);
        assert!(in_dim.is_multiple_of(QK4_0), "in_dim must be multiple of 32 for Q4_0");
        let blocks_per_row = in_dim / QK4_0;
        let mut data = Vec::with_capacity(out_dim * blocks_per_row * Q4_0_BLOCK_BYTES);
        for o in 0..out_dim {
            let row = &w_fp32[o * in_dim..(o + 1) * in_dim];
            data.extend_from_slice(&quantise_q4_0(row));
        }
        Self { data, b, in_dim, out_dim }
    }

    /// Total packed byte count (sanity).
    pub fn packed_bytes(&self) -> usize {
        self.data.len()
    }

    /// Owned-copy bias accessor (for the GPU loader).
    pub fn bias_vec(&self) -> Vec<f32> {
        self.b.clone()
    }

    /// Reconstruct the original f32 weight matrix from Q4_0 packed nibbles
    /// + per-block fp16 scales. Used by the GPU loader to upload as f16.
    pub fn dequantise(&self) -> Vec<f32> {
        let blocks_per_row = self.in_dim / QK4_0;
        let row_bytes = blocks_per_row * Q4_0_BLOCK_BYTES;
        let mut out = Vec::with_capacity(self.out_dim * self.in_dim);
        for o in 0..self.out_dim {
            let row = &self.data[o * row_bytes..(o + 1) * row_bytes];
            out.extend(dequantise_q4_0(row, self.in_dim));
        }
        out
    }

    /// One frame: `out[o] = bias[o] + Σ_block scale_b * Σ_lane (nibble_signed[b,lane] * x[b·32 + lane])`.
    /// Vector-accumulates across blocks (one row → one horizontal sum) so the
    /// per-block scale multiply rides a single FMA into the row accumulator.
    pub fn frame(&self, x: &[f32], out: &mut [f32]) {
        let blocks_per_row = self.in_dim / QK4_0;
        let row_bytes = blocks_per_row * Q4_0_BLOCK_BYTES;
        for o in 0..self.out_dim {
            let row = &self.data[o * row_bytes..(o + 1) * row_bytes];
            let dp = dot_q4_0_row(x, row, blocks_per_row);
            out[o] = self.b[o] + dp;
        }
    }

    /// Per-frame matmul, batch-parallel via Rayon.
    pub fn apply(&self, seq: &[Vec<f32>]) -> Vec<Vec<f32>> {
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

/// Q4_0 ROW dot product: Σ_block scale_b · Σ_lane(nibble_signed * x).
/// Vector-accumulates across blocks; ONE horizontal sum per row.
#[inline]
fn dot_q4_0_row(x: &[f32], row_bytes: &[u8], n_blocks: usize) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: feature-detected; slices have the right lengths.
            return unsafe { dot_q4_0_row_avx2(x.as_ptr(), row_bytes.as_ptr(), n_blocks) };
        }
    }
    let mut acc = 0.0f32;
    for b in 0..n_blocks {
        let block = &row_bytes[b * Q4_0_BLOCK_BYTES..(b + 1) * Q4_0_BLOCK_BYTES];
        let scale_bits = u16::from_le_bytes([block[0], block[1]]);
        let scale = f16_to_f32(scale_bits);
        let nibbles = &block[2..2 + Q4_0_NIBBLE_BYTES];
        let x_chunk = &x[b * QK4_0..b * QK4_0 + QK4_0];
        acc += scale * dot_q4_0_block(x_chunk, nibbles);
    }
    acc
}

/// Vector-accumulating Q4_0 row kernel.
///
/// One `__m256` accumulator across the whole row. Per block:
///   1. Load 16 packed bytes, extract lo/hi nibbles, subtract 8 for sign.
///   2. Convert + FMA each of the 4 chunks (lo-low / lo-high / hi-low / hi-high)
///      into a per-block accumulator vector.
///   3. Apply block scale via one `_mm256_fmadd_ps(block_acc, scale_v, row_acc)`.
/// Final: one horizontal sum.  Per row at d=384 (12 blocks): 48 FMAs into
/// block accumulators + 12 FMAs for scale = 60 FMAs + 1 horizontal sum.
/// (INT8 path: 48 FMAs + 1 horizontal sum.) The extra 12 FMAs are amortised
/// against the halved memory bandwidth.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q4_0_row_avx2(x: *const f32, row: *const u8, n_blocks: usize) -> f32 {
    use std::arch::x86_64::*;
    let lo_mask = _mm_set1_epi8(0x0F);
    let bias8 = _mm_set1_epi8(8);
    let mut row_acc = _mm256_setzero_ps();

    for b in 0..n_blocks {
        let block = row.add(b * Q4_0_BLOCK_BYTES);
        let scale_bits = (*block as u16) | ((*block.add(1) as u16) << 8);
        let scale = f16_to_f32(scale_bits);
        let scale_v = _mm256_set1_ps(scale);
        let nibbles_ptr = block.add(2);
        let x_block = x.add(b * QK4_0);

        // Load 16 bytes (= 32 packed nibbles).
        let packed = _mm_loadu_si128(nibbles_ptr as *const __m128i);
        let lo_nibs = _mm_and_si128(packed, lo_mask);
        let hi_nibs = _mm_and_si128(_mm_srli_epi16(packed, 4), lo_mask);
        let lo_signed = _mm_sub_epi8(lo_nibs, bias8);
        let hi_signed = _mm_sub_epi8(hi_nibs, bias8);

        // Per-block accumulator (one __m256 register).  Four chunks each
        // contribute 8 lanes via `q_chunk × x_chunk`.
        let mut block_acc = _mm256_setzero_ps();

        // Chunk 0: lo low 8 nibbles × x[0..8].
        let q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_signed));
        let x0 = _mm256_loadu_ps(x_block.add(0));
        block_acc = _mm256_fmadd_ps(q0, x0, block_acc);

        // Chunk 1: lo high 8 nibbles × x[8..16].
        let lo_hi = _mm_unpackhi_epi64(lo_signed, lo_signed);
        let q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_hi));
        let x1 = _mm256_loadu_ps(x_block.add(8));
        block_acc = _mm256_fmadd_ps(q1, x1, block_acc);

        // Chunk 2: hi low 8 nibbles × x[16..24].
        let q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_signed));
        let x2 = _mm256_loadu_ps(x_block.add(16));
        block_acc = _mm256_fmadd_ps(q2, x2, block_acc);

        // Chunk 3: hi high 8 nibbles × x[24..32].
        let hi_hi = _mm_unpackhi_epi64(hi_signed, hi_signed);
        let q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_hi));
        let x3 = _mm256_loadu_ps(x_block.add(24));
        block_acc = _mm256_fmadd_ps(q3, x3, block_acc);

        // Bake the per-block scale into the row accumulator via one FMA.
        row_acc = _mm256_fmadd_ps(block_acc, scale_v, row_acc);
    }

    // Final horizontal sum: one per row.
    let mut buf = [0.0f32; 8];
    _mm256_storeu_ps(buf.as_mut_ptr(), row_acc);
    buf.iter().sum()
}

/// Q4_0 BLOCK dot product (32 lanes) — kept for the scalar fallback that the
/// row kernel falls through to on non-AVX2 targets, and used by tests.
#[inline]
fn dot_q4_0_block(x: &[f32], nibbles: &[u8]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: feature-detected; slices have length 32 / 16.
            return unsafe { dot_q4_0_block_avx2(x.as_ptr(), nibbles.as_ptr()) };
        }
    }
    let mut s = 0.0f32;
    for j in 0..16 {
        let b = nibbles[j];
        let lo = ((b & 0x0F) as i8) - 8;
        let hi = (((b >> 4) & 0x0F) as i8) - 8;
        s += lo as f32 * x[j];
        s += hi as f32 * x[j + 16];
    }
    s
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q4_0_block_avx2(x: *const f32, nibbles: *const u8) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();

    // Load 16 bytes of packed nibbles into a 128-bit register.
    let packed = _mm_loadu_si128(nibbles as *const __m128i);

    // Low nibbles: AND with 0x0F.
    let lo_mask = _mm_set1_epi8(0x0F);
    let lo_nibs = _mm_and_si128(packed, lo_mask);
    // High nibbles: shift right by 4, then AND with 0x0F.
    let hi_nibs = _mm_and_si128(_mm_srli_epi16(packed, 4), lo_mask);

    // Subtract 8 for sign convention.
    let bias8 = _mm_set1_epi8(8);
    let lo_signed = _mm_sub_epi8(lo_nibs, bias8);
    let hi_signed = _mm_sub_epi8(hi_nibs, bias8);

    // Chunk 0: x[0..8] × low 8 i8 of lo_signed.
    let q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_signed));
    let x0 = _mm256_loadu_ps(x.add(0));
    acc = _mm256_fmadd_ps(q0, x0, acc);

    // Chunk 1: x[8..16] × high 8 i8 of lo_signed.
    let lo_hi = _mm_unpackhi_epi64(lo_signed, lo_signed);
    let q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_hi));
    let x1 = _mm256_loadu_ps(x.add(8));
    acc = _mm256_fmadd_ps(q1, x1, acc);

    // Chunk 2: x[16..24] × low 8 i8 of hi_signed.
    let q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_signed));
    let x2 = _mm256_loadu_ps(x.add(16));
    acc = _mm256_fmadd_ps(q2, x2, acc);

    // Chunk 3: x[24..32] × high 8 i8 of hi_signed.
    let hi_hi = _mm_unpackhi_epi64(hi_signed, hi_signed);
    let q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_hi));
    let x3 = _mm256_loadu_ps(x.add(24));
    acc = _mm256_fmadd_ps(q3, x3, acc);

    // Horizontal sum of 8 lanes.
    let mut buf = [0.0f32; 8];
    _mm256_storeu_ps(buf.as_mut_ptr(), acc);
    buf.iter().sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_round_trips() {
        // Tight sample: 0, ±1, ±0.5, ±2, ±max-finite.
        for v in [0.0f32, 1.0, -1.0, 0.5, -0.5, 2.0, -2.0, 65504.0, -65504.0] {
            let bits = f32_to_f16(v);
            let back = f16_to_f32(bits);
            assert!((back - v).abs() / v.abs().max(1.0) < 1e-3, "{v} → {back}");
        }
    }

    #[test]
    fn q4_0_round_trip_within_lsb() {
        // 32-value block round-trip: quantise → dequantise, max error <= delta.
        let x: Vec<f32> = (0..32).map(|i| ((i as f32) - 16.0) * 0.1).collect();
        let packed = quantise_q4_0(&x);
        assert_eq!(packed.len(), Q4_0_BLOCK_BYTES);
        let recovered = dequantise_q4_0(&packed, 32);
        let max_abs = x.iter().fold(0.0f32, |a, b| a.max(b.abs()));
        let delta = max_abs / 8.0;
        for (a, b) in x.iter().zip(recovered.iter()) {
            assert!((a - b).abs() <= delta + 1e-6, "{a} vs {b}, delta={delta}");
        }
    }

    /// Tiny inline RNG for unit tests — same LCG shape as `model::Lcg`.
    fn lcg_f32(state: &mut u64) -> f32 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        (*state >> 40) as f32 / (1u32 << 24) as f32 - 0.5
    }

    #[test]
    fn affine_q4_0_matmul_matches_dequant() {
        // The packed matmul must agree with a manual f32 dequant + dot product.
        let in_dim = 64;  // 2 blocks
        let out_dim = 8;
        let mut rng = 0x1234_5678u64;
        let w: Vec<f32> = (0..in_dim * out_dim).map(|_| lcg_f32(&mut rng)).collect();
        let b: Vec<f32> = (0..out_dim).map(|_| lcg_f32(&mut rng) * 0.1).collect();
        let x: Vec<f32> = (0..in_dim).map(|_| lcg_f32(&mut rng)).collect();
        let aff = AffineQ4_0::from_fp32(&w, b.clone(), in_dim, out_dim);
        let mut got = vec![0.0f32; out_dim];
        aff.frame(&x, &mut got);
        // Reference: dequantise the row and dot manually.
        let recovered = dequantise_q4_0(&aff.data, in_dim * out_dim);
        let mut ref_out = vec![0.0f32; out_dim];
        for o in 0..out_dim {
            let row = &recovered[o * in_dim..(o + 1) * in_dim];
            let dp: f32 = row.iter().zip(x.iter()).map(|(w, x)| w * x).sum();
            ref_out[o] = b[o] + dp;
        }
        for (g, r) in got.iter().zip(ref_out.iter()) {
            assert!((g - r).abs() < 1e-3, "matmul mismatch {g} vs {r}");
        }
    }
}
