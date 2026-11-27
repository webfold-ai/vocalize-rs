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

/// Damped-rotor forward with `ψ_{-1} = 0`. See [`rotor_forward_init`].
pub fn rotor_forward(theta: &[f32], u: &[f32], rho: &[f32], t: usize, d: usize) -> Vec<f32> {
    let mut prev = vec![0.0f32; d];
    rotor_forward_init(theta, u, rho, t, d, &mut prev)
}

/// Streaming **damped-rotor** forward: `ψ_t = ρ⊙R(θ_t)·ψ_{t-1} + (1−ρ)⊙u_t`. `ρ` is per-plane
/// (`d/2`, shared by a plane's two channels). The decay is what the pure unitary rotor (ρ=1)
/// lacked: it gives recency and bounds the state (`‖ψ‖ ≤ max‖u‖`), instead of random-walking
/// to ~√T and diverging. It's the diagonal SSM's decay (`crate::scan`) plus an input-selective
/// rotation. Starts from `prev` (carried ψ_{-1}), leaves `prev = ψ_{T-1}`; threading it across
/// calls == one forward over the concatenation (causal), as the f32 inference path needs.
pub fn rotor_forward_init(theta: &[f32], u: &[f32], rho: &[f32], t: usize, d: usize, prev: &mut [f32]) -> Vec<f32> {
    let p = d / 2;
    debug_assert_eq!(d % 2, 0, "rotor state dim must be even (SO(2) planes)");
    debug_assert_eq!(theta.len(), t * p);
    debug_assert_eq!(u.len(), t * d);
    debug_assert_eq!(rho.len(), p);
    debug_assert_eq!(prev.len(), d);
    let mut psi = vec![0.0f32; t * d];
    for ti in 0..t {
        let rot = rotate(prev, &theta[ti * p..(ti + 1) * p], d, 1.0);
        for k in 0..p {
            let (r, om) = (rho[k], 1.0 - rho[k]);
            for c in [2 * k, 2 * k + 1] {
                let v = r * rot[c] + om * u[ti * d + c];
                psi[ti * d + c] = v;
                prev[c] = v;
            }
        }
    }
    psi
}

/// Closed-form **parallel** damped rotor (reference): factor the rotation out —
/// `ψ_t = R(Φ_t)·S_t` where `S_t = ρ·S_{t-1} + (1−ρ)·R(−Φ_t)u_t` is a plain decay-scan on the
/// de-rotated input and `Φ = cumsum(θ)`. So the recurrence parallelizes as cumsum + (the proven
/// diagonal) decay-scan + pointwise rotations — exactly what `bin/train::parallel_rotor` runs on
/// the GPU, reusing `chunked_scan` for `S`. Equal to [`rotor_forward`] up to float error.
pub fn rotor_forward_parallel(theta: &[f32], u: &[f32], rho: &[f32], t: usize, d: usize) -> Vec<f32> {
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
    let (mut sx, mut sy) = (vec![0.0f32; p], vec![0.0f32; p]); // S_t: decay-scan of de-rotated u
    let mut psi = vec![0.0f32; t * d];
    for ti in 0..t {
        for k in 0..p {
            let (c, s) = (phi[ti * p + k].cos(), phi[ti * p + k].sin());
            let (ux, uy) = (u[ti * d + 2 * k], u[ti * d + 2 * k + 1]);
            let (wx, wy) = (c * ux + s * uy, -s * ux + c * uy); // w_t = R(−Φ_t)u_t
            let (r, om) = (rho[k], 1.0 - rho[k]);
            sx[k] = r * sx[k] + om * wx;
            sy[k] = r * sy[k] + om * wy;
            // ψ_t = R(Φ_t)·S_t
            psi[ti * d + 2 * k] = c * sx[k] - s * sy[k];
            psi[ti * d + 2 * k + 1] = s * sx[k] + c * sy[k];
        }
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
    fn damped_state_stays_bounded() {
        // The fix's whole point: with ρ<1 the state is a convex-ish combination, so ‖ψ_t‖
        // stays bounded by max‖u_t‖ — unlike the pure unitary rotor (ρ=1), whose state
        // random-walks to ~√T and diverged. Drive it with unit-ish input over a long T.
        let (t, d) = (2000, 8);
        let p = d / 2;
        let mut rng = Lcg(0x1);
        let theta: Vec<f32> = (0..t * p).map(|_| rng.f() * 0.7).collect();
        let u: Vec<f32> = (0..t * d).map(|_| rng.f()).collect(); // ‖u_t‖ ≈ 0.5
        let rho = vec![0.9f32; p]; // bound ≈ max‖u‖ / (1−ρ)
        let psi = rotor_forward(&theta, &u, &rho, t, d);
        let max_norm = (0..t)
            .map(|ti| (0..d).map(|j| psi[ti * d + j].powi(2)).sum::<f32>().sqrt())
            .fold(0.0f32, f32::max);
        assert!(max_norm < 12.0, "damped rotor state should stay bounded, got ‖ψ‖={max_norm}");
    }

    #[test]
    fn parallel_form_equals_sequential() {
        // The factored closed form ψ_t = R(Φ_t)·decay_scan(R(−Φ)u) must equal the sequential
        // recurrence — that equivalence is what lets the candle/GPU path reuse chunked_scan.
        let (t, d) = (300, 8);
        let p = d / 2;
        let mut rng = Lcg(0xf00d);
        let theta: Vec<f32> = (0..t * p).map(|_| rng.f() * 0.7).collect();
        let u: Vec<f32> = (0..t * d).map(|_| rng.f()).collect();
        let rho: Vec<f32> = (0..p).map(|_| 0.5 + rng.f() * 0.4).collect(); // ρ ∈ (0.3, 0.9)
        let seq = rotor_forward(&theta, &u, &rho, t, d);
        let par = rotor_forward_parallel(&theta, &u, &rho, t, d);
        let max_err = seq
            .iter()
            .zip(&par)
            .map(|(a, r)| (a - r).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-3, "parallel ≠ sequential damped rotor: {max_err}");
    }
}
