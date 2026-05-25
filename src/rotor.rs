//! Rotor (unitary) recurrence kernel — the reversible spinor core.
//!
//!   ψ_t = R(θ_t)·ψ_{t-1} + b_t
//!
//! `R(θ)` is a block-diagonal product of SO(2) plane rotations: the `d`-dim state is paired
//! into `d/2` planes, each rotated by one angle (the angles `θ_t` are produced per frame by
//! a learned map of the input — that's where capacity lives; the state stays 4–6 dim).
//!
//! Because every plane rotation is orthogonal, `R(θ)⁻¹ = R(θ)ᵀ = R(−θ)`, so the recurrence
//! is **exactly and stably invertible**:
//!
//!   ψ_{t-1} = R(−θ_t)·(ψ_t − b_t)
//!
//! The backward pass therefore reconstructs the whole state trajectory from the *endpoint*
//! using only `θ` and `b` — **O(1) extra memory, no stored activations**. This is the
//! "keep the backward pass, but it's cheap" property. Contrast the diagonal SSM
//! (`vocalize::scan`): its inverse divides by `a ∈ (0,1)`, so reconstruction error blows up
//! as `∏(1/a)` — not reversibly usable. The rotor preserves norm, so reconstruction error
//! stays bounded. Layouts: `ψ`,`b` are `T·d` (row = step); `θ` is `T·(d/2)`.

/// Apply `R(sign·θ)` to one `d`-dim state (`d/2` SO(2) planes). `sign = +1` rotates forward,
/// `sign = -1` is the exact inverse rotation.
fn rotate(psi: &[f32], theta: &[f32], d: usize, sign: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; d];
    for p in 0..d / 2 {
        let a = sign * theta[p];
        let (c, s) = (a.cos(), a.sin());
        let (x, y) = (psi[2 * p], psi[2 * p + 1]);
        out[2 * p] = c * x - s * y;
        out[2 * p + 1] = s * x + c * y;
    }
    out
}

/// Forward rotor scan. `theta`: `T·(d/2)`, `b`: `T·d` → `ψ`: `T·d`, with `ψ_{-1} = 0`.
pub fn rotor_forward(theta: &[f32], b: &[f32], t: usize, d: usize) -> Vec<f32> {
    let mut prev = vec![0.0f32; d];
    rotor_forward_init(theta, b, t, d, &mut prev)
}

/// Streaming forward: like [`rotor_forward`] but starts from `prev` (the carried `ψ_{-1}`)
/// and leaves `prev = ψ_{T-1}`. Threading `prev` across calls is identical to one forward
/// over the concatenation (the rotor is causal) — this is what the f32 inference path uses,
/// the same way [`crate::scan`]'s diagonal SSM threads its hidden state.
pub fn rotor_forward_init(theta: &[f32], b: &[f32], t: usize, d: usize, prev: &mut [f32]) -> Vec<f32> {
    debug_assert_eq!(d % 2, 0, "rotor state dim must be even (SO(2) planes)");
    debug_assert_eq!(theta.len(), t * (d / 2));
    debug_assert_eq!(b.len(), t * d);
    debug_assert_eq!(prev.len(), d);
    let mut psi = vec![0.0f32; t * d];
    for ti in 0..t {
        let rot = rotate(prev, &theta[ti * (d / 2)..(ti + 1) * (d / 2)], d, 1.0);
        for j in 0..d {
            let v = rot[j] + b[ti * d + j];
            psi[ti * d + j] = v;
            prev[j] = v;
        }
    }
    psi
}

/// Closed-form **parallel** rotor (reference): SO(2) rotations commute, so unrolling the
/// recurrence gives `ψ_t = R(Φ_t)·Σ_{j≤t} R(−Φ_j) b_j` with `Φ_t = cumsum(θ)`. Two prefix
/// sums (over `Φ` and over `R(−Φ)b`) plus pointwise rotations — no sequential dependence.
/// Equals [`rotor_forward`] up to float error; this is the math the candle/GPU training
/// path (`bin/train::parallel_rotor`) implements so it parallelizes instead of looping `T`.
pub fn rotor_forward_parallel(theta: &[f32], b: &[f32], t: usize, d: usize) -> Vec<f32> {
    debug_assert_eq!(d % 2, 0);
    let p = d / 2;
    let mut phi = vec![0.0f32; t * p]; // Φ_t = prefix sum of θ, per plane
    for k in 0..p {
        let mut acc = 0.0f32;
        for ti in 0..t {
            acc += theta[ti * p + k];
            phi[ti * p + k] = acc;
        }
    }
    let (mut sx, mut sy) = (vec![0.0f32; p], vec![0.0f32; p]); // running Σ R(−Φ_j) b_j
    let mut psi = vec![0.0f32; t * d];
    for ti in 0..t {
        for k in 0..p {
            let (c, s) = (phi[ti * p + k].cos(), phi[ti * p + k].sin());
            let (bx, by) = (b[ti * d + 2 * k], b[ti * d + 2 * k + 1]);
            // c_j = R(−Φ_j) b_j = ( c·bx + s·by, −s·bx + c·by ); accumulate
            sx[k] += c * bx + s * by;
            sy[k] += -s * bx + c * by;
            // ψ_t = R(Φ_t)·S_t
            psi[ti * d + 2 * k] = c * sx[k] - s * sy[k];
            psi[ti * d + 2 * k + 1] = s * sx[k] + c * sy[k];
        }
    }
    psi
}

/// Reconstruct the full trajectory backward from the final state `ψ_{T-1}`, using only
/// `θ` and `b` — O(1) extra state, no stored activations. Returns the reconstructed `ψ`
/// (`T·d`), which equals [`rotor_forward`]'s output up to float error.
pub fn rotor_reverse(psi_final: &[f32], theta: &[f32], b: &[f32], t: usize, d: usize) -> Vec<f32> {
    debug_assert_eq!(psi_final.len(), d);
    let mut psi = vec![0.0f32; t * d];
    psi[(t - 1) * d..t * d].copy_from_slice(psi_final);
    for ti in (1..t).rev() {
        // ψ_{ti-1} = R(−θ_ti)·(ψ_ti − b_ti)
        let mut diff = vec![0.0f32; d];
        for j in 0..d {
            diff[j] = psi[ti * d + j] - b[ti * d + j];
        }
        let prev = rotate(&diff, &theta[ti * (d / 2)..(ti + 1) * (d / 2)], d, -1.0);
        psi[(ti - 1) * d..ti * d].copy_from_slice(&prev);
    }
    psi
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
            (self.0 >> 40) as f32 / (1u32 << 24) as f32 - 0.5
        }
    }

    #[test]
    fn rotor_is_norm_preserving_without_input() {
        // With b = 0, ψ_t = R(θ_t)ψ_{t-1} is a pure rotation chain → ‖ψ_t‖ = ‖ψ_0‖.
        let (t, d) = (50, 6);
        let mut rng = Lcg(0x1);
        let theta: Vec<f32> = (0..t * (d / 2)).map(|_| rng.f() * 6.28).collect();
        // ψ_0 = R(θ_0)·e (e = first canonical-ish vector via b at t=0 only)
        let mut b = vec![0.0f32; t * d];
        for j in 0..d {
            b[j] = (j as f32 + 1.0) * 0.3; // inject only at t=0
        }
        let psi = rotor_forward(&theta, &b, t, d);
        let norm0: f32 = (0..d).map(|j| psi[j] * psi[j]).sum::<f32>().sqrt();
        let norm_last: f32 = (0..d).map(|j| psi[(t - 1) * d + j].powi(2)).sum::<f32>().sqrt();
        assert!(
            (norm0 - norm_last).abs() < 1e-3,
            "rotor must preserve norm: {norm0} vs {norm_last}"
        );
    }

    #[test]
    fn reverse_reconstructs_trajectory_stably() {
        // The whole point: reconstruct the trajectory from the endpoint in O(1) memory,
        // and the error stays bounded (orthogonal → no 1/a blow-up like the diagonal SSM).
        let (t, d) = (200, 6);
        let mut rng = Lcg(0x2bad);
        let theta: Vec<f32> = (0..t * (d / 2)).map(|_| rng.f() * 4.0).collect();
        let b: Vec<f32> = (0..t * d).map(|_| rng.f()).collect();
        let psi = rotor_forward(&theta, &b, t, d);
        let psi_final = psi[(t - 1) * d..t * d].to_vec();
        let recon = rotor_reverse(&psi_final, &theta, &b, t, d);
        let max_err = psi
            .iter()
            .zip(&recon)
            .map(|(a, r)| (a - r).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 1e-3,
            "reversible reconstruction error must stay bounded over T={t}: {max_err}"
        );
    }

    #[test]
    fn parallel_form_equals_sequential() {
        // The closed-form ψ_t = R(Φ_t)Σ R(−Φ_j)b_j must equal the sequential recurrence —
        // this is what lets the candle/GPU path parallelize. Check over a non-trivial T.
        let (t, d) = (300, 8);
        let mut rng = Lcg(0xf00d);
        let theta: Vec<f32> = (0..t * (d / 2)).map(|_| rng.f() * 0.7).collect();
        let b: Vec<f32> = (0..t * d).map(|_| rng.f()).collect();
        let seq = rotor_forward(&theta, &b, t, d);
        let par = rotor_forward_parallel(&theta, &b, t, d);
        let max_err = seq
            .iter()
            .zip(&par)
            .map(|(a, r)| (a - r).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-3, "parallel ≠ sequential rotor: {max_err}");
    }
}
