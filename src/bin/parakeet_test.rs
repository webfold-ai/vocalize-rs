//! End-to-end parakeet TDT-CTC-110M CTC inference on JFK.
//!
//!   cargo run --release --bin parakeet_test -- samples/jfk.wav
//!
//! Mirrors what `--parakeet` does inside `vocalize`, with per-stage timings.

use std::time::Instant;

fn main() -> anyhow::Result<()> {
    let audio = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "samples/jfk.wav".to_string());
    println!("Audio:  {audio}");

    // ── Load model + vocab ──
    let t = Instant::now();
    let model = vocalize::parakeet::Parakeet::load(
        "models/parakeet-tdt-ctc-110m/model.safetensors",
    )?;
    let vocab = vocalize::parakeet::ParakeetVocab::load(
        "models/parakeet-tdt-ctc-110m/vocab.txt",
    )?;
    println!("Loaded model + vocab in {:.0} ms.", t.elapsed().as_secs_f32() * 1e3);

    // ── Audio → 80-bin log-mel with NeMo per-feature normalisation ──
    let signal = vocalize::audio::read_audio_16k_mono(&audio)?;
    let t = Instant::now();
    let mel = vocalize::parakeet::parakeet_logmel(&signal);
    println!("Mel: [{}, {}] in {:.0} ms.", mel.len(), mel[0].len(), t.elapsed().as_secs_f32() * 1e3);

    // ── Encoder forward ──
    let t = Instant::now();
    let enc = model.encode(&mel);
    println!("Encoder: [{}, {}] in {:.0} ms.", enc.len(), enc[0].len(), t.elapsed().as_secs_f32() * 1e3);

    // ── CTC greedy decode ──
    let t = Instant::now();
    let ctc = model.ctc.as_ref().expect("TDT_CTC_110M has a CTC head");
    let logits = ctc.proj.apply(&enc);
    let tokens = vocalize::parakeet::ctc_greedy_decode(&logits, model.cfg.blank_id);
    let text = vocab.decode(&tokens);
    println!("CTC decode: {} tokens in {:.0} ms.", tokens.len(), t.elapsed().as_secs_f32() * 1e3);

    println!("\nTranscript:\n  {text:?}");
    Ok(())
}
