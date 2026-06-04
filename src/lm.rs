//! Character n-gram language model for CTC **shallow fusion**.
//!
//! Greedy/beam CTC decoding scores each frame independently — the acoustic model has no
//! notion of what English *looks like*, so it emits locally-plausible nonsense
//! (`"onahnodoono"`). An LM fixes exactly that: it scores a character given its history, so
//! the beam search prefers hypotheses that spell real words. This is the standard, highest-
//! leverage CER win that needs **no retraining** — it rescores the existing model's logits.
//!
//! Operates over the `model`/`decode` label vocab (`0=blank, 1=space, 2..=27 a–z, 28='`).
//! Blank (0) is never an LM symbol. Scoring is **stupid backoff** (Brants et al. 2007):
//! `S(c|h) = count(h·c)/count(h)` if seen, else `λ·S(c|shorter h)`, `λ=0.4`. It's not a
//! normalized probability, but for shallow fusion (a weighted additive score) that's fine —
//! the fusion weight `α` absorbs the scale, and it's trivial and robust to estimate.

use crate::model::VOCAB;
use crate::trinity::{insert_with, merge};
use std::collections::HashMap;

const BACKOFF: f32 = 0.4; // stupid-backoff λ

/// A trained character n-gram model. `order` is the max n-gram length (e.g. 6).
pub struct CharLm {
    order: usize,
    /// Count of each n-gram (label-id sequence) of length `1..=order`.
    grams: HashMap<Vec<usize>, u32>,
    /// For each context (length `0..order`), the total of its continuations — the
    /// denominator `count(h)` in stupid backoff. The empty context holds the token total.
    ctx_total: HashMap<Vec<usize>, u32>,
    vocab: usize,
}

impl CharLm {
    /// The max n-gram order this LM was trained at.
    pub fn order(&self) -> usize {
        self.order
    }

    /// Train from texts (already normalized to the model's character set). Each text is
    /// converted to label ids; we count every n-gram of order `1..=order` and the context
    /// totals. A `space` is prepended to each text as a soft sentence boundary so the model
    /// learns word-initial statistics.
    pub fn train<S: AsRef<str>>(texts: &[S], order: usize) -> Self {
        let order = order.max(1);
        let mut grams: HashMap<Vec<usize>, u32> = HashMap::new();
        let mut ctx_total: HashMap<Vec<usize>, u32> = HashMap::new();
        for text in texts {
            // Leading space = boundary; gives word-initial context without a special token.
            let mut ids = vec![1usize]; // space
            ids.extend(crate::decode::string_to_labels(text.as_ref()));
            for i in 0..ids.len() {
                // n-grams ending at position i, orders 1..=order
                let lo = i + 1 - (i + 1).min(order);
                for start in lo..=i {
                    let gram = &ids[start..=i];
                    // The n-gram counts are the B/U Accumulator face of the hashmap trinity:
                    // `insert_with(merge::bu)` is `HashTrinity.count_two` (combine = `+`). The
                    // lookups in `log_score` (`self.grams.get`) are the B (Map) face.
                    insert_with(&mut grams, merge::bu, gram.to_vec(), 1);
                    insert_with(&mut ctx_total, merge::bu, ids[start..i].to_vec(), 1);
                }
            }
        }
        CharLm {
            order,
            grams,
            ctx_total,
            vocab: VOCAB,
        }
    }

    /// Stupid-backoff log score of emitting label `c` after history `hist` (most recent label
    /// last). Falls back to shorter contexts with a `log λ` penalty per backoff level, and to
    /// a uniform floor if even the unigram is unseen. Blank is never scored here.
    pub fn log_score(&self, hist: &[usize], c: usize) -> f32 {
        let lam = BACKOFF.ln();
        let maxk = hist.len().min(self.order - 1); // longest usable context length
        for k in (0..=maxk).rev() {
            let ctx = &hist[hist.len() - k..];
            let mut gram = ctx.to_vec();
            gram.push(c);
            if let Some(&num) = self.grams.get(&gram) {
                let den = self.ctx_total.get(ctx).copied().unwrap_or(0);
                if den > 0 {
                    let backoffs = (maxk - k) as f32;
                    return (num as f32 / den as f32).ln() + backoffs * lam;
                }
            }
        }
        // Unseen down to the unigram: uniform floor over the non-blank vocab, fully backed off.
        (1.0 / (self.vocab - 1) as f32).ln() + (maxk + 1) as f32 * lam
    }

    /// Number of distinct n-grams stored (a rough size/coverage indicator).
    pub fn len(&self) -> usize {
        self.grams.len()
    }
    pub fn is_empty(&self) -> bool {
        self.grams.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::char_to_idx;

    fn ids(s: &str) -> Vec<usize> {
        crate::decode::string_to_labels(s)
    }

    #[test]
    fn prefers_seen_continuations() {
        // Train on text where 'q' is always followed by 'u'. The LM should score 'u' after
        // 'q' far higher than 'z' after 'q'.
        let corpus = ["the quick queen quietly questioned the quorum"; 1];
        let lm = CharLm::train(&corpus, 5);
        let hist = ids("q");
        let u = lm.log_score(&hist, char_to_idx('u').unwrap());
        let z = lm.log_score(&hist, char_to_idx('z').unwrap());
        assert!(u > z, "P(u|q)={u} should exceed P(z|q)={z}");
    }

    #[test]
    fn backoff_handles_unseen_context() {
        let corpus = ["hello world"; 1];
        let lm = CharLm::train(&corpus, 4);
        // 'xyz' context never seen → must back off without panicking and return a finite score.
        let s = lm.log_score(&ids("xyz"), char_to_idx('q').unwrap());
        assert!(s.is_finite(), "backoff score must be finite, got {s}");
    }

    #[test]
    fn higher_order_is_more_specific() {
        // With enough data, a longer matching context gives a sharper (>=) estimate than a
        // shorter one for a deterministic continuation.
        let corpus = ["thethethethethethe the the the the the"; 1];
        let lm = CharLm::train(&corpus, 5);
        // After "th", 'e' is essentially certain.
        let p = lm.log_score(&ids("th"), char_to_idx('e').unwrap());
        assert!(p > (0.5f32).ln(), "P(e|th)={p} should be high");
    }
}
