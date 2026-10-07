//! CTC decoders: greedy (in `model`), standard prefix beam search, and a
//! **action-amplitude pruned** beam search.
//!
//! The pruned variant is a faithful implementation of Sanguine's "Universal
//! Algorithm" operational pattern (`theory`/`book` — *prune-then-verify*): each
//! beam carries a running action `sₙ` (accumulated `-log p`), and we prune
//! candidates whose **stationary-phase amplitude**
//!   `a(n) = 1 / √|sₙ − 2·sₙ₋₁ + sₙ₋₂|`   (the 1-D `|det ∇²S|^(-1/2)` factor)
//! falls below a calibrated cutoff, *then* keep the top-`beam_width` survivors by
//! score. It is exactly the framework's mechanism applied where it fits — the
//! search over the decode lattice — riding on top of a (learned) acoustic scorer,
//! never replacing it.
//!
//! ## Prefix representation
//!
//! Prefixes are interned as integer node-ids in a [`Trie`] (`node = (parent,
//! label)`), not stored as `Vec<usize>`. Extending a prefix is an
//! `(u32,u32)`-keyed lookup and the beam maps use `u32` keys — so the hot loop
//! does **zero heap allocations and O(1) key hashing**, versus the naive
//! `HashMap<Vec<usize>, _>` which cloned + hashed an O(L) vector per symbol per
//! beam per frame. [`ctc_beam_decode_naive`] keeps that old representation for the
//! `decode_eval` A/B benchmark; it returns identical text, just slower.
//!
//! Everything here is model-agnostic: it consumes `T x V` logits, so trained
//! weights for `AcousticModel` slot in unchanged.

use crate::lm::CharLm;
use crate::model::VOCAB;
use crate::trinity::insert_with;
use std::collections::HashMap;

/// CTC blank index (must match `ctc::BLANK` and the `model` vocab).
const BLANK: usize = 0;

/// Language-model shallow-fusion settings for beam search. The beam's CTC probabilities stay
/// pure; the LM contributes an additive per-prefix score `α·Σ log P_lm(c|h) + β·(#chars)` used
/// only for pruning and final ranking. `α` weights the LM; `β` is a per-character bonus that
/// offsets the LM's bias against longer hypotheses (the usual insertion-bonus knob).
#[derive(Clone, Copy)]
pub struct LmFusion<'a> {
    pub lm: &'a CharLm,
    pub alpha: f32,
    pub beta: f32,
}

/// `0 = blank, 1 = space, 2..=27 = a..z, 28 = apostrophe` — the `model` vocab.
pub fn idx_to_char(i: usize) -> Option<char> {
    match i {
        0 => None,
        1 => Some(' '),
        2..=27 => Some((b'a' + (i as u8 - 2)) as char),
        28 => Some('\''),
        _ => None,
    }
}

/// Inverse of [`idx_to_char`]; unknown chars map to `None`.
pub fn char_to_idx(c: char) -> Option<usize> {
    match c {
        ' ' => Some(1),
        'a'..='z' => Some(2 + (c as usize - 'a' as usize)),
        '\'' => Some(28),
        _ => None,
    }
}

/// Render a label-id prefix (no blanks) to text.
pub fn prefix_to_string(prefix: &[usize]) -> String {
    prefix.iter().filter_map(|&i| idx_to_char(i)).collect()
}

/// Encode text to label ids (skips unrepresentable chars).
pub fn string_to_labels(s: &str) -> Vec<usize> {
    s.chars().filter_map(char_to_idx).collect()
}

/// Stats from a beam decode, so callers can measure the pruner's effect.
#[derive(Default, Clone, Copy, Debug)]
pub struct BeamStats {
    /// Total prefix-candidates generated across all frames (the search work).
    pub expanded: usize,
    /// How many of those were dropped by the action-amplitude filter.
    pub amp_pruned: usize,
}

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

fn log_softmax(row: &[f32]) -> Vec<f32> {
    let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let lse = m + row.iter().map(|&x| (x - m).exp()).sum::<f32>().ln();
    row.iter().map(|&x| x - lse).collect()
}

/// Per-prefix CTC probabilities, in log space.
#[derive(Clone, Copy)]
struct Pp {
    /// log P(prefix, last emission was blank)
    b: f32,
    /// log P(prefix, last emission was a non-blank label)
    nb: f32,
}
impl Pp {
    fn zero() -> Self {
        Pp {
            b: f32::NEG_INFINITY,
            nb: f32::NEG_INFINITY,
        }
    }
    fn total(&self) -> f32 {
        logaddexp(self.b, self.nb)
    }
    /// The **B/U Accumulator** merge — combine two prefix-probabilities by log-sum-exp per
    /// field (`HashTrinity.merge_BU`, the monoid is `logaddexp`; identity = `Pp::zero`, so
    /// "absent = default" holds). The beam's `next` map is `insert_with(Pp::combine)`.
    fn combine(new: Pp, old: Pp) -> Pp {
        Pp {
            b: logaddexp(new.b, old.b),
            nb: logaddexp(new.nb, old.nb),
        }
    }
}
impl Default for Pp {
    fn default() -> Self {
        Pp::zero()
    }
}

/// Prefix trie: every prefix is a node; the empty prefix is [`Trie::ROOT`].
/// Interning makes "extend prefix `p` by label `c`" an O(1) id lookup, so the
/// decode loop never clones or hashes a variable-length prefix.
struct Trie {
    parent: Vec<u32>,
    label: Vec<u32>, // edge label into this node; unused for ROOT
    /// The **Graph** face (the 4th): `(parent, label) → child id` — the adjacency, interned so
    /// "extend prefix by label" is one keyed GET (`HashTrinity.graph_edge`).
    children: HashMap<(u32, u32), u32>,
}
impl Trie {
    const ROOT: u32 = 0;

    fn new() -> Self {
        // Pre-size for a typical utterance to avoid early reallocations.
        Trie {
            parent: vec![Self::ROOT],
            label: vec![0],
            children: HashMap::with_capacity(4096),
        }
    }

    #[inline]
    fn label_of(&self, id: u32) -> u32 {
        self.label[id as usize]
    }

    /// Intern (and return) the child of `parent` along `label`.
    #[inline]
    fn child(&mut self, parent: u32, label: u32) -> u32 {
        if let Some(&c) = self.children.get(&(parent, label)) {
            return c;
        }
        let id = self.parent.len() as u32;
        self.parent.push(parent);
        self.label.push(label);
        self.children.insert((parent, label), id);
        id
    }

    /// Reconstruct the label sequence (no blanks) for a node.
    fn collect(&self, mut id: u32) -> Vec<usize> {
        let mut out = Vec::new();
        while id != Self::ROOT {
            out.push(self.label[id as usize] as usize);
            id = self.parent[id as usize];
        }
        out.reverse();
        out
    }

    /// The last `k` labels of a node's prefix (LM history), most recent last. O(k), not O(L).
    fn tail(&self, mut id: u32, k: usize) -> Vec<usize> {
        let mut out = Vec::with_capacity(k);
        while id != Self::ROOT && out.len() < k {
            out.push(self.label[id as usize] as usize);
            id = self.parent[id as usize];
        }
        out.reverse();
        out
    }
}

/// Standard CTC **prefix beam search** (no LM), log-space, trie-backed, extending
/// to every non-blank symbol each frame. This is the exact reference decoder.
pub fn ctc_beam_decode(logits: &[Vec<f32>], beam_width: usize) -> String {
    decode_inner(logits, beam_width, None, VOCAB, None).0
}

/// CTC prefix beam search with **language-model shallow fusion** — the same beam search,
/// re-ranked each frame by `α·log P_lm(prefix) + β·len`. This is the no-retraining CER lever:
/// it fixes CTC's per-frame independence by preferring hypotheses that spell real words.
/// `top_n` caps per-frame symbol extensions (`VOCAB-1` = no cutoff).
pub fn ctc_beam_decode_lm(
    logits: &[Vec<f32>],
    beam_width: usize,
    lm: LmFusion,
    top_n: usize,
) -> String {
    decode_inner(logits, beam_width, None, top_n, Some(lm)).0
}

/// Like [`ctc_beam_decode`] but each frame only extends prefixes by the `top_n`
/// highest-probability non-blank symbols (a per-frame **symbol-set cutoff**, the
/// standard `cutoff_top_n` trick). The skipped symbols have negligible emission
/// probability, so this is near-lossless but cuts the inner loop from `VOCAB` to
/// `top_n`. `top_n ≥ VOCAB-1` is identical to [`ctc_beam_decode`]. `decode_eval`
/// A/Bs the speed/accuracy trade.
pub fn ctc_beam_decode_topn(logits: &[Vec<f32>], beam_width: usize, top_n: usize) -> String {
    decode_inner(logits, beam_width, None, top_n, None).0
}

/// CTC prefix beam search with the **action-amplitude prune** (Sanguine's
/// stationary-phase filter) applied before the top-`beam_width` cut each frame.
///
/// `amp_threshold` is the calibrated cutoff: a prefix survives if its amplitude
/// `a(n) ≥ amp_threshold · max_amplitude` for the frame. `0.0` disables pruning
/// (identical to [`ctc_beam_decode`]); larger is more aggressive. Returns the
/// text plus [`BeamStats`].
pub fn ctc_beam_decode_pruned(
    logits: &[Vec<f32>],
    beam_width: usize,
    amp_threshold: f32,
) -> (String, BeamStats) {
    decode_inner(logits, beam_width, Some(amp_threshold), VOCAB, None)
}

fn decode_inner(
    logits: &[Vec<f32>],
    beam_width: usize,
    amp_threshold: Option<f32>,
    top_n: usize,
    lm: Option<LmFusion>,
) -> (String, BeamStats) {
    let mut stats = BeamStats::default();
    if logits.is_empty() {
        return (String::new(), stats);
    }

    let mut trie = Trie::new();
    // Active beams: (node id, probs). Start with the empty prefix (ROOT) having
    // emitted a blank with probability 1 (log 0).
    let mut beams: Vec<(u32, Pp)> = vec![(
        Trie::ROOT,
        Pp {
            b: 0.0,
            nb: f32::NEG_INFINITY,
        },
    )];

    // Accumulated LM score per node: α·Σ log P_lm(c|h) + β·len, computed once per node when
    // its edge is first taken. Used as an additive re-ranking score (the CTC probs stay pure).
    // ROOT = 0 (via the unwrap_or below). Empty unless LM fusion is enabled.
    let mut lm_acc: HashMap<u32, f32> = HashMap::new();
    let lm_of = |acc: &HashMap<u32, f32>, node: u32| acc.get(&node).copied().unwrap_or(0.0);

    // Running-action history per node: (sₙ₋₁, sₙ₋₂), sₖ = −log total. Pruned-only;
    // nodes with <2 steps of history are exempt (the 2nd difference is undefined).
    let mut action_hist: HashMap<u32, (f32, f32)> = HashMap::new();

    // Per-frame active non-blank symbol set (filled each frame); stack-allocated.
    let n_labels = VOCAB - 1; // labels are 1..VOCAB; blank (0) is always handled.
    let mut order = [0usize; VOCAB];

    for row in logits {
        let lp = log_softmax(row);
        // Iterate beams in node-id order so child interning — and thus all node
        // ids and tie-breaks — are deterministic regardless of map ordering.
        beams.sort_unstable_by_key(|&(id, _)| id);

        // Choose which non-blank symbols to extend by this frame. Without a cutoff
        // we keep all of them in ascending order (so node ids match the reference
        // decoder); with a cutoff we keep the `top_n` most probable.
        for (i, slot) in order[..n_labels].iter_mut().enumerate() {
            *slot = i + 1;
        }
        let active: &[usize] = if top_n >= n_labels {
            &order[..n_labels]
        } else {
            order[..n_labels].sort_unstable_by(|&i, &j| lp[j].total_cmp(&lp[i]));
            &order[..top_n]
        };

        let mut next: HashMap<u32, Pp> = HashMap::with_capacity(beams.len() * (active.len() + 1));

        for &(node, pp) in &beams {
            let total = pp.total();
            let last = if node == Trie::ROOT {
                None
            } else {
                Some(trie.label_of(node) as usize)
            };

            // (1) emit blank → ends in blank; (2) repeat the last label → ends non-blank.
            // Both stay at `node`: one B/U merge of the staying mass into the same key.
            let stay = Pp {
                b: total + lp[BLANK],
                nb: match last {
                    Some(last) => pp.nb + lp[last],
                    None => f32::NEG_INFINITY,
                },
            };
            insert_with(&mut next, Pp::combine, node, stay);

            // (3) extend by each active non-blank label c → child node (non-blank mass only).
            for &c in active {
                let child = trie.child(node, c as u32);
                // First time this edge is taken, score the new char under the LM and fold it
                // into the child's accumulated LM score (parent's + α·log P_lm(c|history) + β).
                // `lm_acc` is the B (Map) face — memoize-if-absent per node.
                if let Some(f) = lm {
                    if !lm_acc.contains_key(&child) {
                        let hist = trie.tail(node, f.lm.order().saturating_sub(1));
                        let parent_acc = lm_of(&lm_acc, node);
                        lm_acc.insert(child, parent_acc + f.alpha * f.lm.log_score(&hist, c) + f.beta);
                    }
                }
                // Repeating the last label needs a separating blank, so it draws
                // only from the blank-ending mass `pp.b`.
                let add = if last == Some(c) {
                    pp.b + lp[c]
                } else {
                    total + lp[c]
                };
                insert_with(&mut next, Pp::combine, child, Pp { b: f32::NEG_INFINITY, nb: add });
            }
        }

        stats.expanded += next.len();

        // Action-amplitude prune (Sanguine's stationary-phase filter), optional.
        let mut survivors: Vec<(u32, Pp)> = if let Some(thr) = amp_threshold {
            let eps = 1e-8f32;
            let mut max_amp = 0.0f32;
            let mut scored: Vec<(u32, Pp, Option<f32>)> = Vec::with_capacity(next.len());
            for (&node, &pp) in &next {
                let s_n = -pp.total();
                let amp = action_hist.get(&node).map(|&(s1, s2)| {
                    let h = s_n - 2.0 * s1 + s2; // discrete ∇²S of the running action
                    1.0 / (h.abs() + eps).sqrt() // |det ∇²S|^(-1/2) in 1-D
                });
                if let Some(a) = amp {
                    max_amp = max_amp.max(a);
                }
                scored.push((node, pp, amp));
            }
            let cutoff = thr * max_amp;
            let mut kept = Vec::with_capacity(scored.len());
            for (node, pp, amp) in scored {
                match amp {
                    Some(a) if a < cutoff => stats.amp_pruned += 1, // far from stationary → drop
                    _ => kept.push((node, pp)),
                }
            }
            kept
        } else {
            next.iter().map(|(&n, &p)| (n, p)).collect()
        };

        // Keep the top `beam_width` by the LM-augmented score (pure CTC total when no LM);
        // tie-break on node id for a deterministic result.
        survivors.sort_unstable_by(|a, b| {
            let (sa, sb) = (a.1.total() + lm_of(&lm_acc, a.0), b.1.total() + lm_of(&lm_acc, b.0));
            sb.total_cmp(&sa).then(a.0.cmp(&b.0))
        });
        survivors.truncate(beam_width.max(1));

        if amp_threshold.is_some() {
            // Roll the action history forward for the survivors.
            let mut new_hist: HashMap<u32, (f32, f32)> = HashMap::with_capacity(survivors.len());
            for &(node, pp) in &survivors {
                let s_n = -pp.total();
                let s_prev1 = action_hist.get(&node).map(|&(s1, _)| s1).unwrap_or(s_n);
                new_hist.insert(node, (s_n, s_prev1));
            }
            action_hist = new_hist;
        }

        beams = survivors;
    }

    // `beams` is sorted best-first from the final frame.
    let best = beams
        .first()
        .map(|&(id, _)| prefix_to_string(&trie.collect(id)))
        .unwrap_or_default();
    (best, stats)
}

/// Reference implementation kept **only** for the `decode_eval` speed A/B:
/// the original `HashMap<Vec<usize>, _>` prefix beam search that clones and hashes
/// a variable-length prefix per symbol. Returns the same text as
/// [`ctc_beam_decode`], just slower. Prefer [`ctc_beam_decode`] in real code.
pub fn ctc_beam_decode_naive(logits: &[Vec<f32>], beam_width: usize) -> String {
    if logits.is_empty() {
        return String::new();
    }
    let mut beams: HashMap<Vec<usize>, Pp> = HashMap::new();
    beams.insert(
        Vec::new(),
        Pp {
            b: 0.0,
            nb: f32::NEG_INFINITY,
        },
    );

    for row in logits {
        let lp = log_softmax(row);
        let mut next: HashMap<Vec<usize>, Pp> = HashMap::new();
        for (prefix, pp) in &beams {
            let total = pp.total();
            // Blank-extend: accumulate into the `b` face (B/U merge = logaddexp).
            insert_with(
                &mut next,
                Pp::combine,
                prefix.clone(),
                Pp { b: total + lp[BLANK], nb: f32::NEG_INFINITY },
            );
            if let Some(&last) = prefix.last() {
                // Repeat last label: accumulate into `nb`.
                insert_with(
                    &mut next,
                    Pp::combine,
                    prefix.clone(),
                    Pp { b: f32::NEG_INFINITY, nb: pp.nb + lp[last] },
                );
            }
            for c in 1..VOCAB {
                let mut np = prefix.clone();
                np.push(c);
                let add = if prefix.last() == Some(&c) {
                    pp.b + lp[c]
                } else {
                    total + lp[c]
                };
                // Emit new label `c`: accumulate into the extended prefix's `nb`.
                insert_with(
                    &mut next,
                    Pp::combine,
                    np,
                    Pp { b: f32::NEG_INFINITY, nb: add },
                );
            }
        }
        let mut survivors: Vec<(Vec<usize>, Pp)> = next.into_iter().collect();
        survivors.sort_by(|a, b| {
            b.1.total()
                .total_cmp(&a.1.total())
                .then_with(|| a.0.cmp(&b.0))
        });
        survivors.truncate(beam_width.max(1));
        beams = survivors.into_iter().collect();
    }

    beams
        .into_iter()
        .max_by(|a, b| a.1.total().total_cmp(&b.1.total()))
        .map(|(p, _)| prefix_to_string(&p))
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::ctc_greedy_decode;

    /// Build confident CTC logits that spell `target` with a blank between chars.
    fn confident_logits(target: &str) -> Vec<Vec<f32>> {
        let big = 8.0f32;
        let mut rows = Vec::new();
        for c in target.chars() {
            let k = char_to_idx(c).unwrap();
            let mut blank = vec![0.0; VOCAB];
            blank[BLANK] = big;
            rows.push(blank);
            let mut row = vec![0.0; VOCAB];
            row[k] = big;
            rows.push(row);
        }
        rows
    }

    #[test]
    fn beam_matches_greedy_on_confident_logits() {
        let logits = confident_logits("cat");
        assert_eq!(ctc_beam_decode(&logits, 8), "cat");
        assert_eq!(ctc_greedy_decode(&logits), "cat");
    }

    #[test]
    fn disabled_prune_is_identical_to_beam() {
        // The true invariant: amp_threshold = 0 prunes nothing and equals plain beam.
        let logits = confident_logits("hello world");
        let plain = ctc_beam_decode(&logits, 16);
        let (pruned, stats) = ctc_beam_decode_pruned(&logits, 16, 0.0);
        assert_eq!(plain, "hello world");
        assert_eq!(pruned, plain);
        assert_eq!(stats.amp_pruned, 0);
    }

    #[test]
    fn amplitude_filter_is_active_with_positive_threshold() {
        // A positive threshold actually drops candidates (the filter runs). Whether
        // that helps or hurts accuracy is the empirical question `decode_eval` answers;
        // on clean logits it has been observed to prune the *correct* hypothesis
        // (a false negative), which is why it is opt-in and measured, not on by default.
        let logits = confident_logits("hello world");
        let (_pruned, stats) = ctc_beam_decode_pruned(&logits, 16, 0.05);
        assert!(stats.amp_pruned > 0, "expected the filter to be active");
    }

    #[test]
    fn handles_repeated_letters() {
        // "ll" requires a blank between the repeats — the beam search must keep both.
        let logits = confident_logits("llama");
        assert_eq!(ctc_beam_decode(&logits, 8), "llama");
    }

    #[test]
    fn trie_decode_matches_naive() {
        // The optimization is behavior-preserving: the trie-backed decoder returns
        // the same text as the reference Vec-keyed one on unambiguous inputs.
        for s in [
            "cat",
            "hello world",
            "llama",
            "the quick brown fox",
            "open the door",
        ] {
            let logits = confident_logits(s);
            assert_eq!(
                ctc_beam_decode(&logits, 24),
                ctc_beam_decode_naive(&logits, 24),
                "{s}"
            );
        }
    }

    #[test]
    fn topn_matches_full_on_confident_logits() {
        // The symbol-set cutoff is lossless when the kept symbols include the
        // intended one — which confident logits guarantee.
        for s in ["cat", "hello world", "llama", "the quick brown fox"] {
            let logits = confident_logits(s);
            let full = ctc_beam_decode(&logits, 24);
            for top_n in [4usize, 6, 8] {
                assert_eq!(
                    ctc_beam_decode_topn(&logits, 24, top_n),
                    full,
                    "{s} @ top_n={top_n}"
                );
            }
        }
    }

    #[test]
    fn lm_breaks_acoustic_tie_toward_real_word() {
        use crate::lm::CharLm;
        // Acoustics slightly favor 'k' over 'c' for the first sound. "kat" is gibberish; "cat"
        // is a word the LM has seen — with fusion the beam should flip "kat" → "cat".
        let big = 8.0f32;
        let mut blank = vec![0.0f32; VOCAB];
        blank[BLANK] = big;
        let mut rows = vec![blank.clone()];
        let mut amb = vec![0.0f32; VOCAB];
        amb[char_to_idx('k').unwrap()] = big; // k favored
        amb[char_to_idx('c').unwrap()] = big - 0.5;
        rows.push(amb);
        for c in ['a', 't'] {
            rows.push(blank.clone());
            let mut r = vec![0.0f32; VOCAB];
            r[char_to_idx(c).unwrap()] = big;
            rows.push(r);
        }
        rows.push(blank);

        assert_eq!(ctc_beam_decode(&rows, 16), "kat", "no LM → acoustics win");
        let corpus = ["the cat sat the cat ran a cat and a cat"];
        let lm = CharLm::train(&corpus, 4);
        let fused = ctc_beam_decode_lm(&rows, 16, LmFusion { lm: &lm, alpha: 2.0, beta: 0.0 }, VOCAB);
        assert_eq!(fused, "cat", "LM should flip kat → cat");
    }

    #[test]
    fn char_roundtrip() {
        for i in 1..VOCAB {
            let c = idx_to_char(i).unwrap();
            assert_eq!(char_to_idx(c), Some(i));
        }
    }
}
