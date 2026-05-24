//! CTC loss + analytical gradient (forward–backward), pure Rust, log-space.
//!
//! This is the long pole of pure-Rust training: there's no mature CTC loss in the Rust
//! DL ecosystem, so we implement it here and verify the gradient numerically (see tests).
//! It's framework-agnostic — it takes per-frame **logits** and returns the loss plus
//! `d(loss)/d(logits)`, which the trainer injects as the gradient of the model's output
//! node (the model's own params are differentiated by candle/burn autograd).
//!
//! Convention: blank = index 0; `target` holds label ids in `1..V` (no blanks).

/// CTC blank symbol index.
pub const BLANK: usize = 0;

/// Loss and gradient for one (logits, target) pair.
pub struct CtcOutput {
    /// `-log p(target | input)`.
    pub loss: f32,
    /// `d(loss)/d(logit)`, shape `T x V`.
    pub grad_logits: Vec<Vec<f32>>,
}

/// Numerically stable log(exp(a) + exp(b)).
fn logaddexp(a: f32, b: f32) -> f32 {
    if a == f32::NEG_INFINITY {
        return b;
    }
    if b == f32::NEG_INFINITY {
        return a;
    }
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}

/// Row-wise log-softmax of `T x V` logits.
fn log_softmax_rows(logits: &[Vec<f32>]) -> Vec<Vec<f32>> {
    logits
        .iter()
        .map(|row| {
            let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let lse = m + row.iter().map(|&x| (x - m).exp()).sum::<f32>().ln();
            row.iter().map(|&x| x - lse).collect()
        })
        .collect()
}

/// CTC loss `-log p(target | input)` and gradient w.r.t. the logits.
///
/// `logits`: `T x V` (un-normalized; log-softmax is applied internally).
/// `target`: label ids in `1..V`. Panics on empty input/target or a blank in `target`.
pub fn ctc_loss(logits: &[Vec<f32>], target: &[usize]) -> CtcOutput {
    let t_len = logits.len();
    assert!(t_len > 0, "empty logits");
    let v = logits[0].len();
    let u = target.len();
    assert!(u > 0, "empty target");
    assert!(target.iter().all(|&l| l != BLANK && l < v), "bad target label");

    let lp = log_softmax_rows(logits);
    let s_len = 2 * u + 1; // extended sequence: blank between every label, and at the ends
    let lab = |s: usize| -> usize {
        if s % 2 == 0 {
            BLANK
        } else {
            target[s / 2]
        }
    };
    let neg = f32::NEG_INFINITY;

    // Forward variable alpha (log). alpha[t][s] includes lp[t][lab(s)].
    let mut alpha = vec![vec![neg; s_len]; t_len];
    alpha[0][0] = lp[0][BLANK];
    if s_len > 1 {
        alpha[0][1] = lp[0][lab(1)];
    }
    for t in 1..t_len {
        for s in 0..s_len {
            let mut a = alpha[t - 1][s];
            if s >= 1 {
                a = logaddexp(a, alpha[t - 1][s - 1]);
            }
            // skip-blank transition: only if current label != the one two back
            if s >= 2 && lab(s) != BLANK && lab(s) != lab(s - 2) {
                a = logaddexp(a, alpha[t - 1][s - 2]);
            }
            alpha[t][s] = a + lp[t][lab(s)];
        }
    }
    let log_p = logaddexp(
        alpha[t_len - 1][s_len - 1],
        if s_len >= 2 { alpha[t_len - 1][s_len - 2] } else { neg },
    );

    // Backward variable beta (log). beta[t][s] includes lp[t][lab(s)].
    let mut beta = vec![vec![neg; s_len]; t_len];
    beta[t_len - 1][s_len - 1] = lp[t_len - 1][BLANK];
    if s_len >= 2 {
        beta[t_len - 1][s_len - 2] = lp[t_len - 1][lab(s_len - 2)];
    }
    for t in (0..t_len - 1).rev() {
        for s in 0..s_len {
            let mut b = beta[t + 1][s];
            if s + 1 < s_len {
                b = logaddexp(b, beta[t + 1][s + 1]);
            }
            if s + 2 < s_len && lab(s) != BLANK && lab(s) != lab(s + 2) {
                b = logaddexp(b, beta[t + 1][s + 2]);
            }
            beta[t][s] = b + lp[t][lab(s)];
        }
    }

    // Gradient w.r.t. logits: softmax_k - occupancy_k, where
    // occupancy_t(k) = (1/P) * sum_{s: lab(s)=k} exp(alpha+beta - lp[t][k]).
    // (alpha+beta double-counts the emission at s, so we subtract one lp.)
    let mut grad = vec![vec![0.0f32; v]; t_len];
    for t in 0..t_len {
        let mut occ = vec![neg; v]; // log-space accumulation per symbol
        for s in 0..s_len {
            let k = lab(s);
            occ[k] = logaddexp(occ[k], alpha[t][s] + beta[t][s] - lp[t][k]);
        }
        for k in 0..v {
            let softmax_k = lp[t][k].exp();
            let occ_k = if occ[k] == neg { 0.0 } else { (occ[k] - log_p).exp() };
            grad[t][k] = softmax_k - occ_k;
        }
    }

    CtcOutput { loss: -log_p, grad_logits: grad }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn loss_only(logits: &[Vec<f32>], target: &[usize]) -> f32 {
        ctc_loss(logits, target).loss
    }

    #[test]
    fn loss_is_finite_and_reasonable() {
        // T=4 frames, V=3 (blank,a,b), target "ab"
        let logits = vec![
            vec![0.1, 0.5, 0.2],
            vec![0.3, 0.2, 0.6],
            vec![0.2, 0.7, 0.1],
            vec![0.4, 0.1, 0.5],
        ];
        let out = ctc_loss(&logits, &[1, 2]);
        assert!(out.loss.is_finite() && out.loss > 0.0, "loss={}", out.loss);
    }

    #[test]
    fn grad_rows_sum_to_zero() {
        // CTC identity: sum_k d(loss)/d(logit_k) == 0 per frame (softmax & occupancy
        // each sum to 1). A strong internal consistency check.
        let logits = vec![
            vec![0.1, 0.5, 0.2],
            vec![0.3, 0.2, 0.6],
            vec![0.2, 0.7, 0.1],
            vec![0.4, 0.1, 0.5],
        ];
        let out = ctc_loss(&logits, &[1, 2]);
        for (t, row) in out.grad_logits.iter().enumerate() {
            let s: f32 = row.iter().sum();
            assert!(s.abs() < 1e-4, "frame {t} grad sum {s} != 0");
        }
    }

    #[test]
    fn gradient_matches_finite_differences() {
        // Central-difference check of d(loss)/d(logit) against the analytical gradient.
        let logits = vec![
            vec![0.10, 0.50, 0.20, -0.3],
            vec![0.30, 0.20, 0.60, 0.1],
            vec![0.20, 0.70, 0.10, 0.0],
            vec![0.40, 0.10, 0.50, 0.2],
            vec![-0.1, 0.30, 0.20, 0.4],
        ];
        let target = [1usize, 3, 2];
        let out = ctc_loss(&logits, &target);
        let eps = 1e-3f32;
        let mut max_err = 0.0f32;
        for t in 0..logits.len() {
            for k in 0..logits[0].len() {
                let mut lp = logits.clone();
                let mut lm = logits.clone();
                lp[t][k] += eps;
                lm[t][k] -= eps;
                let num = (loss_only(&lp, &target) - loss_only(&lm, &target)) / (2.0 * eps);
                let err = (num - out.grad_logits[t][k]).abs();
                max_err = max_err.max(err);
            }
        }
        assert!(max_err < 1e-2, "max grad error {max_err} too large");
    }

    #[test]
    fn perfect_alignment_has_low_loss() {
        // Confidently emitting a,blank,b should give a small loss for target "ab".
        let big = 6.0;
        let logits = vec![
            vec![0.0, big, 0.0], // a
            vec![big, 0.0, 0.0], // blank
            vec![0.0, 0.0, big], // b
        ];
        let out = ctc_loss(&logits, &[1, 2]);
        assert!(out.loss < 0.2, "loss={}", out.loss);
    }
}
