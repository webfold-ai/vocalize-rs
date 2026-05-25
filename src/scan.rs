//! Diagonal-SSM scan kernel + analytical gradient, pure Rust.
//!
//! The streaming core is the per-channel linear recurrence
//!   `h_t = a ⊙ h_{t-1} + (1 − a) ⊙ u_t`,   `h_{-1} = 0`,
//! with a per-channel decay `a ∈ (0,1)^d`. Run as T tiny tensor ops under an autograd
//! graph it is ~10× slower than it needs to be (op-dispatch + graph nodes dominate, not
//! the arithmetic — measured: 4.7 ms vs 0.48 ms fwd+bwd at T=200,d=192). This module
//! computes the whole scan — and its gradient — in two tight Rust loops, so the trainer
//! can wrap it in a single fused custom op (the same trick `ctc.rs` uses for the loss).
//! NB: the scan is only ~12 % of a config-S training step (the `[T,d]×[d,Kd]` matmuls
//! dominate), so this is a real but modest end-to-end win (~1.1×), not the whole story.
//! Inference (`model.rs`) already scans in plain Rust; this is the *training*-side
//! equivalent that candle's autograd can't make cheap.
//!
//! The batched loops stay *serial* on purpose. The B sequences are independent, so rayon
//! over the batch is tempting — but measured (`--bench-scan`, 16 cores) it's ~20 % slower
//! at T=200 and only ~4 % faster at T=800: the scan is memory-bandwidth-bound (a few flops
//! per streamed element), so cores contend for the bus and parallelism buys nothing. The
//! cores are better spent on the compute-bound matmuls, which `gemm` already threads. On
//! CUDA the parallel form that *does* pay off is the chunked matmul scan (see `bin/train`).
//!
//! Layouts are row-major flat: `u`, `h`, `grad_*` are `T·d` (row = timestep), `a` is `d`.

/// Forward scan. `u`: `T·d`, `a`: `d` → `h`: `T·d`.
pub fn scan_forward(a: &[f32], u: &[f32], t: usize, d: usize) -> Vec<f32> {
    debug_assert_eq!(a.len(), d);
    debug_assert_eq!(u.len(), t * d);
    let mut h = vec![0.0f32; t * d];
    let mut prev = vec![0.0f32; d];
    for ti in 0..t {
        let base = ti * d;
        for j in 0..d {
            let v = a[j] * prev[j] + (1.0 - a[j]) * u[base + j];
            h[base + j] = v;
            prev[j] = v;
        }
    }
    h
}

/// Backward scan. Given the forward output `h` and upstream `grad_h` (= dL/dh, both
/// `T·d`), returns `(grad_a [d], grad_u [T·d])` for `h_t = a·h_{t-1} + (1−a)·u_t`.
/// `h` is passed in (the caller already has it — candle hands `res` to `bwd`) so we
/// don't recompute the forward scan.
///
/// Adjoint recurrence: `s_t = grad_h_t + a·s_{t+1}` (s_T = 0); then
/// `grad_u_t = (1−a)·s_t` and `grad_a = Σ_t s_t·(h_{t-1} − u_t)` (h_{-1}=0).
pub fn scan_backward(
    a: &[f32],
    u: &[f32],
    h: &[f32],
    grad_h: &[f32],
    t: usize,
    d: usize,
) -> (Vec<f32>, Vec<f32>) {
    debug_assert_eq!(grad_h.len(), t * d);
    debug_assert_eq!(h.len(), t * d);
    let mut grad_a = vec![0.0f32; d];
    let mut grad_u = vec![0.0f32; t * d];
    let mut s = vec![0.0f32; d]; // s_{t+1}, starts at 0
    for ti in (0..t).rev() {
        let base = ti * d;
        for j in 0..d {
            let s_t = grad_h[base + j] + a[j] * s[j];
            grad_u[base + j] = (1.0 - a[j]) * s_t;
            let h_prev = if ti == 0 { 0.0 } else { h[base - d + j] };
            grad_a[j] += s_t * (h_prev - u[base + j]);
            s[j] = s_t;
        }
    }
    (grad_a, grad_u)
}

/// Batched forward over `b` independent sequences (`u`/out: `b·t·d`, `a` shared `d`).
pub fn scan_forward_batch(a: &[f32], u: &[f32], b: usize, t: usize, d: usize) -> Vec<f32> {
    let mut h = vec![0.0f32; b * t * d];
    for bi in 0..b {
        let off = bi * t * d;
        h[off..off + t * d].copy_from_slice(&scan_forward(a, &u[off..off + t * d], t, d));
    }
    h
}

/// Batched backward; `grad_a` is summed over the batch (a is shared), `grad_u` per element.
pub fn scan_backward_batch(
    a: &[f32],
    u: &[f32],
    h: &[f32],
    grad_h: &[f32],
    b: usize,
    t: usize,
    d: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut grad_a = vec![0.0f32; d];
    let mut grad_u = vec![0.0f32; b * t * d];
    for bi in 0..b {
        let o = bi * t * d;
        let (ga, gu) = scan_backward(
            a,
            &u[o..o + t * d],
            &h[o..o + t * d],
            &grad_h[o..o + t * d],
            t,
            d,
        );
        for j in 0..d {
            grad_a[j] += ga[j];
        }
        grad_u[o..o + t * d].copy_from_slice(&gu);
    }
    (grad_a, grad_u)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg(u64);
    impl Lcg {
        fn f(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 40) as f32 / (1u32 << 24) as f32 // [0,1)
        }
    }

    #[test]
    fn forward_matches_reference_recurrence() {
        let (t, d) = (4, 2);
        let a = [0.5f32, 0.9];
        let u = [1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0];
        let h = scan_forward(&a, &u, t, d);
        // channel 0, a=0.5, u=1 every step: 0.5, 0.75, 0.875, 0.9375
        assert!((h[0] - 0.5).abs() < 1e-6);
        assert!((h[2] - 0.75).abs() < 1e-6);
        assert!((h[4] - 0.875).abs() < 1e-6);
        assert!((h[6] - 0.9375).abs() < 1e-6);
    }

    #[test]
    fn gradient_matches_finite_differences() {
        let (t, d) = (6, 3);
        let mut rng = Lcg(0x1234);
        let a: Vec<f32> = (0..d).map(|_| 0.2 + 0.6 * rng.f()).collect(); // decay in (0.2,0.8)
        let u: Vec<f32> = (0..t * d).map(|_| rng.f() - 0.5).collect();
        let w: Vec<f32> = (0..t * d).map(|_| rng.f() - 0.5).collect(); // grad_h = w
        let h = scan_forward(&a, &u, t, d);
        let (ga, gu) = scan_backward(&a, &u, &h, &w, t, d);

        // L(a,u) = Σ_i w_i · h_i
        let loss = |a: &[f32], u: &[f32]| -> f32 {
            scan_forward(a, u, t, d)
                .iter()
                .zip(&w)
                .map(|(h, w)| h * w)
                .sum()
        };
        let eps = 1e-3f32;
        let mut max_err = 0.0f32;

        for j in 0..d {
            let (mut ap, mut am) = (a.clone(), a.clone());
            ap[j] += eps;
            am[j] -= eps;
            let num = (loss(&ap, &u) - loss(&am, &u)) / (2.0 * eps);
            max_err = max_err.max((num - ga[j]).abs());
        }
        for i in 0..t * d {
            let (mut up, mut um) = (u.clone(), u.clone());
            up[i] += eps;
            um[i] -= eps;
            let num = (loss(&a, &up) - loss(&a, &um)) / (2.0 * eps);
            max_err = max_err.max((num - gu[i]).abs());
        }
        assert!(max_err < 1e-2, "max grad error {max_err} too large");
    }

    #[test]
    fn batched_equals_per_sequence() {
        let (b, t, d) = (3, 5, 2);
        let mut rng = Lcg(0x77);
        let a: Vec<f32> = (0..d).map(|_| 0.3 + 0.5 * rng.f()).collect();
        let u: Vec<f32> = (0..b * t * d).map(|_| rng.f() - 0.5).collect();
        let hb = scan_forward_batch(&a, &u, b, t, d);
        for bi in 0..b {
            let o = bi * t * d;
            let single = scan_forward(&a, &u[o..o + t * d], t, d);
            for i in 0..t * d {
                assert!((hb[o + i] - single[i]).abs() < 1e-7, "batch {bi} mismatch");
            }
        }
        // grad_a accumulates over the batch
        let w = vec![1.0f32; b * t * d];
        let (ga, _) = scan_backward_batch(&a, &u, &hb, &w, b, t, d);
        assert_eq!(ga.len(), d);
    }
}
