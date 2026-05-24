//! Honest, model-free evaluation of the CTC decoders.
//!
//! The action-amplitude pruner is a *decoder* technique, so we test the decoder in
//! isolation: synthesize CTC logit lattices from known target text (blank-separated
//! emissions + Gaussian noise + occasional confusable competitors), then decode with
//!   (1) greedy        — argmax per frame
//!   (2) beam          — standard CTC prefix beam search
//!   (3) pruned beam    — beam + Sanguine action-amplitude stationary-phase filter
//! and report CER, decode latency, and how much of the search the pruner skipped.
//!
//! Ground truth is known (we generated it), so every number here is real. What this
//! does NOT measure is real-audio WER — that needs a trained `AcousticModel`, which is
//! the separate data+training milestone. The decoder built here is model-agnostic, so
//! trained weights drop straight in.
//!
//!   cargo run --release --bin decode_eval

use std::time::Instant;
use vocalize::decode::{
    ctc_beam_decode, ctc_beam_decode_naive, ctc_beam_decode_pruned, ctc_beam_decode_topn,
    string_to_labels, BeamStats,
};
use vocalize::model::{ctc_greedy_decode, VOCAB};

/// Reproducible Gaussian via Box–Muller over a small LCG.
struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(1))
    }
    fn next_u(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u32 << 24) as f32).clamp(1e-7, 1.0 - 1e-7)
    }
    fn gauss(&mut self) -> f32 {
        let (u1, u2) = (self.next_u(), self.next_u());
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
}

const BLANK: usize = 0;
const PEAK: f32 = 6.0; // logit boost for the intended symbol
const FRAMES_PER_CHAR: usize = 3;

/// Synthesize a `T x VOCAB` CTC lattice that encodes `labels`, with Gaussian noise
/// `sigma` and, with probability `confuse_p` per emission frame, a competing wrong
/// symbol boosted to `0.6·PEAK` (the kind of ambiguity that trips greedy but that
/// integrating over alignments can recover).
fn synth_lattice(labels: &[usize], sigma: f32, confuse_p: f32, rng: &mut Rng) -> Vec<Vec<f32>> {
    let mut rows = Vec::new();
    let push_noisy =
        |k: usize, rng: &mut Rng, rows: &mut Vec<Vec<f32>>, competitor: Option<usize>| {
            let mut row = vec![0.0f32; VOCAB];
            for v in row.iter_mut() {
                *v = sigma * rng.gauss();
            }
            row[k] += PEAK;
            if let Some(c) = competitor {
                row[c] += 0.6 * PEAK;
            }
            rows.push(row);
        };
    for &lab in labels {
        // a blank frame, then FRAMES_PER_CHAR frames favoring the label
        push_noisy(BLANK, rng, &mut rows, None);
        for _ in 0..FRAMES_PER_CHAR {
            let competitor = if rng.next_u() < confuse_p {
                // pick a different non-blank symbol as the distractor
                let mut c = 1 + (rng.next_u() * (VOCAB as f32 - 1.0)) as usize;
                if c == lab {
                    c = 1 + (c % (VOCAB - 1));
                }
                Some(c.min(VOCAB - 1))
            } else {
                None
            };
            push_noisy(lab, rng, &mut rows, competitor);
        }
    }
    push_noisy(BLANK, rng, &mut rows, None);
    rows
}

/// Character-level Levenshtein distance.
fn edit_distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0usize; b.len() + 1];
    for (i, &ca) in a.iter().enumerate() {
        cur[0] = i + 1;
        for (j, &cb) in b.iter().enumerate() {
            let cost = if ca == cb { 0 } else { 1 };
            cur[j + 1] = (prev[j] + cost).min(prev[j + 1] + 1).min(cur[j] + 1);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}

fn cer(reference: &str, hyp: &str) -> f32 {
    if reference.is_empty() {
        return if hyp.is_empty() { 0.0 } else { 1.0 };
    }
    edit_distance(reference, hyp) as f32 / reference.chars().count() as f32
}

fn main() {
    let corpus = [
        "the quick brown fox",
        "and so my fellow americans",
        "ask not what your country can do",
        "send the report by friday",
        "scratch that new line",
        "meeting at eleven tomorrow",
        "hello world this is a test",
        "open the pod bay doors please",
    ];
    let beam_width = 24;
    let amp_threshold = 0.10; // survive if amplitude >= 0.10 * max amplitude this frame
    let confuse_p = 0.25;
    let trials = 6; // noise re-draws per (sentence, sigma)
    let sigmas = [0.0f32, 1.0, 2.0, 3.0, 4.0];

    println!(
        "CTC decoder eval — corpus={} sentences, {} trials each, beam_width={}, amp_threshold={}",
        corpus.len(),
        trials,
        beam_width,
        amp_threshold
    );
    println!("(synthetic lattices, known ground truth → real CER; no trained model involved)\n");
    println!(
        "{:>7} | {:>10} | {:>10} | {:>11} | {:>9} | {:>10} | {:>8}",
        "noise σ", "greedy CER", "beam CER", "pruned CER", "beam ms", "pruned ms", "prune %"
    );
    println!("{}", "-".repeat(82));

    for &sigma in &sigmas {
        let (mut g_cer, mut b_cer, mut p_cer) = (0.0f32, 0.0f32, 0.0f32);
        let (mut beam_ns, mut pruned_ns) = (0u128, 0u128);
        let mut agg = BeamStats::default();
        let mut n = 0u32;

        for (si, sentence) in corpus.iter().enumerate() {
            let labels = string_to_labels(sentence);
            for tr in 0..trials {
                let mut rng =
                    Rng::new(0xD1CE ^ (si as u64) << 8 ^ (tr as u64) ^ (sigma.to_bits() as u64));
                let logits = synth_lattice(&labels, sigma, confuse_p, &mut rng);

                let g = ctc_greedy_decode(&logits);

                let t0 = Instant::now();
                let b = ctc_beam_decode(&logits, beam_width);
                beam_ns += t0.elapsed().as_nanos();

                let t1 = Instant::now();
                let (p, stats) = ctc_beam_decode_pruned(&logits, beam_width, amp_threshold);
                pruned_ns += t1.elapsed().as_nanos();

                g_cer += cer(sentence, &g);
                b_cer += cer(sentence, &b);
                p_cer += cer(sentence, &p);
                agg.expanded += stats.expanded;
                agg.amp_pruned += stats.amp_pruned;
                n += 1;
            }
        }

        let nf = n as f32;
        let prune_pct = if agg.expanded > 0 {
            100.0 * agg.amp_pruned as f32 / agg.expanded as f32
        } else {
            0.0
        };
        println!(
            "{:>7.1} | {:>10.4} | {:>10.4} | {:>11.4} | {:>9.3} | {:>10.3} | {:>7.1}%",
            sigma,
            g_cer / nf,
            b_cer / nf,
            p_cer / nf,
            beam_ns as f64 / n as f64 / 1e6,
            pruned_ns as f64 / n as f64 / 1e6,
            prune_pct
        );
    }

    // Threshold sweep at fixed noise: give the filter its fairest shot. If some
    // calibration prunes a lot while keeping CER ≈ beam-CER, that's a (modest) win.
    let sweep_sigma = 1.0f32;
    let beam_baseline = {
        let (mut c, mut n) = (0.0f32, 0u32);
        for (si, sentence) in corpus.iter().enumerate() {
            let labels = string_to_labels(sentence);
            for tr in 0..trials {
                let mut rng = Rng::new(0x5EED ^ (si as u64) << 8 ^ tr as u64);
                let logits = synth_lattice(&labels, sweep_sigma, confuse_p, &mut rng);
                c += cer(sentence, &ctc_beam_decode(&logits, beam_width));
                n += 1;
            }
        }
        c / n as f32
    };
    println!("\nThreshold sweep at σ={sweep_sigma} (beam-CER baseline = {beam_baseline:.4}):");
    println!(
        "{:>9} | {:>11} | {:>8}",
        "threshold", "pruned CER", "prune %"
    );
    println!("{}", "-".repeat(34));
    for thr in [0.1f32, 0.3, 0.5, 0.7, 0.9, 1.0] {
        let (mut c, mut n) = (0.0f32, 0u32);
        let mut agg = BeamStats::default();
        for (si, sentence) in corpus.iter().enumerate() {
            let labels = string_to_labels(sentence);
            for tr in 0..trials {
                let mut rng = Rng::new(0x5EED ^ (si as u64) << 8 ^ tr as u64);
                let logits = synth_lattice(&labels, sweep_sigma, confuse_p, &mut rng);
                let (p, stats) = ctc_beam_decode_pruned(&logits, beam_width, thr);
                c += cer(sentence, &p);
                agg.expanded += stats.expanded;
                agg.amp_pruned += stats.amp_pruned;
                n += 1;
            }
        }
        let prune_pct = 100.0 * agg.amp_pruned as f32 / agg.expanded.max(1) as f32;
        println!(
            "{:>9.2} | {:>11.4} | {:>7.1}%",
            thr,
            c / n as f32,
            prune_pct
        );
    }

    // Speed A/B: naive Vec-keyed beam vs trie-backed beam, same lattices, identical
    // output (asserted in unit tests). Measures the allocation/hashing win.
    let bench_sigma = 1.0f32;
    let reps = 5;
    let mut lattices = Vec::new();
    for (si, sentence) in corpus.iter().enumerate() {
        let labels = string_to_labels(sentence);
        let mut rng = Rng::new(0xBEE5 ^ (si as u64) << 8);
        lattices.push((
            sentence,
            synth_lattice(&labels, bench_sigma, confuse_p, &mut rng),
        ));
    }
    let (mut naive_ns, mut trie_ns) = (0u128, 0u128);
    let mut mismatch = 0;
    for _ in 0..reps {
        for (_s, logits) in &lattices {
            let t0 = Instant::now();
            let a = ctc_beam_decode_naive(logits, beam_width);
            naive_ns += t0.elapsed().as_nanos();
            let t1 = Instant::now();
            let b = ctc_beam_decode(logits, beam_width);
            trie_ns += t1.elapsed().as_nanos();
            if a != b {
                mismatch += 1;
            }
        }
    }
    let calls = (reps * lattices.len()) as f64;
    let naive_ms = naive_ns as f64 / calls / 1e6;
    let trie_ms = trie_ns as f64 / calls / 1e6;
    println!("\nDecoder speed A/B (beam_width={beam_width}, σ={bench_sigma}, {reps} reps):");
    println!("  naive (Vec-keyed HashMap) : {naive_ms:.3} ms/utterance");
    println!("  trie  (interned node ids) : {trie_ms:.3} ms/utterance");
    println!(
        "  speedup                   : {:.2}x   (output mismatches: {mismatch})",
        naive_ms / trie_ms
    );

    // Symbol-set cutoff sweep: extend only to the top_n most-probable symbols each
    // frame. Measures speed vs the full-symbol beam and how lossless it is (CER and
    // mismatch rate against full). Uses the same lattices as the A/B above.
    let full_reps = 5;
    println!(
        "\nSymbol-set cutoff (top_n) at σ={bench_sigma}, vs full {n_labels}-symbol beam:",
        n_labels = VOCAB - 1
    );
    println!(
        "{:>6} | {:>9} | {:>8} | {:>11}",
        "top_n", "CER", "ms/utt", "≠ full /40"
    );
    println!("{}", "-".repeat(44));
    // full-beam reference (CER + per-utterance text)
    let mut full_texts = Vec::new();
    let (mut full_cer, mut full_ns) = (0.0f32, 0u128);
    for _ in 0..full_reps {
        for (s, logits) in &lattices {
            let t = Instant::now();
            let txt = ctc_beam_decode(logits, beam_width);
            full_ns += t.elapsed().as_nanos();
            if full_texts.len() < lattices.len() {
                full_cer += cer(s, &txt);
                full_texts.push(txt);
            }
        }
    }
    let nlat = lattices.len() as f64;
    println!(
        "{:>6} | {:>9.4} | {:>8.3} | {:>11}",
        "full",
        full_cer / lattices.len() as f32,
        full_ns as f64 / (full_reps as f64 * nlat) / 1e6,
        0
    );
    for top_n in [4usize, 6, 8, 12] {
        let (mut c, mut ns) = (0.0f32, 0u128);
        let mut mismatch = 0;
        for _ in 0..full_reps {
            for (i, (s, logits)) in lattices.iter().enumerate() {
                let t = Instant::now();
                let txt = ctc_beam_decode_topn(logits, beam_width, top_n);
                ns += t.elapsed().as_nanos();
                c += cer(s, &txt);
                if txt != full_texts[i] {
                    mismatch += 1;
                }
            }
        }
        println!(
            "{:>6} | {:>9.4} | {:>8.3} | {:>11}",
            top_n,
            c / (full_reps as f32 * nlat as f32),
            ns as f64 / (full_reps as f64 * nlat) / 1e6,
            mismatch
        );
    }

    println!(
        "\nRead: lower CER is better. 'prune %' is the share of beam candidates the\n\
         action-amplitude filter skipped. The honest question is whether pruned-CER stays\n\
         at beam-CER while pruned-ms drops below beam-ms — i.e. the framework's filter buys\n\
         search speed without costing accuracy. Real-audio WER awaits a trained model."
    );
}
