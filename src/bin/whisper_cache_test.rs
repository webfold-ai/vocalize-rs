//! Demonstrates the encoder HashMap cache: transcribe the same audio twice
//! in one process; the second run should be much faster (decoder only, no
//! encoder pass).
//!
//!   cargo run --release --bin whisper_cache_test -- samples/jfk.wav

use std::time::Instant;
use vocalize::engine::{SttEngine, WhisperRotorEngine};

fn main() -> anyhow::Result<()> {
    let audio = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "samples/jfk.wav".to_string());
    let signal = vocalize::audio::read_audio_16k_mono(&audio)?;
    println!("Audio:  {audio}  ({:.2}s)", signal.len() as f32 / 16_000.0);

    let mut eng = WhisperRotorEngine::load_from_dir("models/whisper-tiny.en")?;

    // Run 1 — cache miss.
    eng.push_audio(&signal);
    let t = Instant::now();
    let text1 = eng.finalize();
    let dt1 = t.elapsed();
    println!("Run 1 (miss):  {:.0} ms", dt1.as_secs_f32() * 1e3);
    println!("  → {text1:?}");

    // Run 2 — cache hit, encoder skipped.
    eng.push_audio(&signal);
    let t = Instant::now();
    let text2 = eng.finalize();
    let dt2 = t.elapsed();
    println!("Run 2 (hit) :  {:.0} ms", dt2.as_secs_f32() * 1e3);
    println!("  → {text2:?}");

    let speedup = dt1.as_secs_f32() / dt2.as_secs_f32();
    println!("\nCache speedup: {speedup:.1}× (encoder savings)");
    assert_eq!(text1, text2, "cache must return identical transcript");
    Ok(())
}
