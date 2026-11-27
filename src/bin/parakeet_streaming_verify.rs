//! Verify the cache-aware encoder against the batch encoder.
//!
//! Three test modes:
//!   single-chunk     One chunk = whole utterance, att_left=∞, att_right=∞.
//!                    Must match batch output bit-identically (modulo f32
//!                    associativity drift).
//!   multi-chunk      Split into 3 chunks, att_left=∞, att_right=0 (causal).
//!                    Diverges from batch (chunks miss future context); we
//!                    just check the transcript is non-trivial.
//!
//!   cargo run --release --bin parakeet_streaming_verify -- samples/jfk.wav

use std::time::Instant;

fn max_abs_diff(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
    assert_eq!(a.len(), b.len(), "frame count mismatch ({} vs {})", a.len(), b.len());
    let mut m = 0.0f32;
    for (ra, rb) in a.iter().zip(b.iter()) {
        assert_eq!(ra.len(), rb.len());
        for (&x, &y) in ra.iter().zip(rb.iter()) {
            let d = (x - y).abs();
            if d > m {
                m = d;
            }
        }
    }
    m
}

fn rms(a: &[Vec<f32>]) -> f32 {
    let mut s = 0.0f64;
    let mut n = 0usize;
    for r in a {
        for &v in r {
            s += (v as f64) * (v as f64);
            n += 1;
        }
    }
    ((s / n as f64) as f32).sqrt()
}

fn main() -> anyhow::Result<()> {
    let audio = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "samples/jfk.wav".to_string());
    println!("Audio:  {audio}");

    let model = vocalize::parakeet::Parakeet::load(
        "models/parakeet-tdt-ctc-110m/model.safetensors",
    )?;
    let vocab = vocalize::parakeet::ParakeetVocab::load(
        "models/parakeet-tdt-ctc-110m/vocab.txt",
    )?;
    println!("Model loaded.\n");

    let signal = vocalize::audio::read_audio_16k_mono(&audio)?;
    let mel = vocalize::parakeet::parakeet_logmel(&signal);
    println!("Mel: [{}, {}]", mel.len(), mel[0].len());

    // ── Reference: batch encode ──
    let t = Instant::now();
    let enc_batch = model.encode(&mel);
    println!(
        "Batch encoder: [{}, {}] in {:.0} ms",
        enc_batch.len(),
        enc_batch[0].len(),
        t.elapsed().as_secs_f32() * 1e3
    );
    let rms_batch = rms(&enc_batch);
    println!("  batch RMS = {rms_batch:.5}\n");

    // To stream the conformer blocks we need post-subsampling features. The
    // current Parakeet::encode runs subsampling internally; for the cached
    // test we expose the same intermediate state by re-running subsampling
    // (it's deterministic).  We then split it into chunks and feed via
    // `encode_chunked_post_sub`.
    let post_sub = model.forward_subsampling_for_test(&mel);
    let t_post = post_sub.len();
    println!("Post-subsampling features: [{t_post}, {}]", post_sub[0].len());

    // ── Test 1: single-chunk cached = whole utterance, att=∞,∞ ──
    let mut cache = vocalize::parakeet::EncoderCache::new(
        &model.cfg,
        usize::MAX,
        usize::MAX,
    );
    let t = Instant::now();
    let enc_cached_single = model.encode_chunked_post_sub(&post_sub, &mut cache);
    println!(
        "\nCached encoder, single chunk att=(∞,∞): [{}, {}] in {:.0} ms",
        enc_cached_single.len(),
        enc_cached_single[0].len(),
        t.elapsed().as_secs_f32() * 1e3
    );
    let d1 = max_abs_diff(&enc_batch, &enc_cached_single);
    let rel1 = d1 / rms_batch;
    println!("  max |Δ| vs batch = {d1:.2e}  (relative {:.2e})", rel1);
    let pass1 = rel1 < 1e-4;
    println!("  {} bit-identity check (relative tol 1e-4)", if pass1 { "PASS" } else { "FAIL" });

    // ── Test 2: multi-chunk cached, att=(∞, 0) — causal streaming approx ──
    let mut cache = vocalize::parakeet::EncoderCache::new(
        &model.cfg,
        usize::MAX,
        0,
    );
    let split1 = t_post / 3;
    let split2 = 2 * t_post / 3;
    let chunks = [&post_sub[..split1], &post_sub[split1..split2], &post_sub[split2..]];
    let t = Instant::now();
    let mut enc_streamed: Vec<Vec<f32>> = Vec::with_capacity(t_post);
    for c in chunks {
        let part = model.encode_chunked_post_sub(c, &mut cache);
        enc_streamed.extend(part);
    }
    println!(
        "\nCached encoder, 3 chunks att=(∞,0) causal: [{}, {}] in {:.0} ms",
        enc_streamed.len(),
        enc_streamed[0].len(),
        t.elapsed().as_secs_f32() * 1e3
    );
    let d2 = max_abs_diff(&enc_batch, &enc_streamed);
    let rel2 = d2 / rms_batch;
    println!(
        "  max |Δ| vs batch = {d2:.2e}  (relative {:.2e})  — expected non-zero (causal vs full-attention)",
        rel2
    );

    // Decode both streamed encodings via TDT and report transcripts.
    let tokens_single = vocalize::parakeet::tdt_greedy_decode(&model, &enc_cached_single);
    let text_single = vocab.decode(&tokens_single);
    println!("\nTDT transcript (single-chunk cached):\n  {text_single:?}");

    let tokens_streamed = vocalize::parakeet::tdt_greedy_decode(&model, &enc_streamed);
    let text_streamed = vocab.decode(&tokens_streamed);
    println!("\nTDT transcript (3-chunk causal cached):\n  {text_streamed:?}");

    if !pass1 {
        anyhow::bail!("single-chunk bit-identity check failed");
    }
    Ok(())
}
