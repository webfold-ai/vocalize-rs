//! End-to-end parakeet TDT-CTC-110M *TDT* path on JFK. Mirrors
//! `parakeet_test` for the CTC path; the difference is the decoder.
//!
//!   cargo run --release --bin parakeet_tdt_test -- samples/jfk.wav

use std::time::Instant;

fn main() -> anyhow::Result<()> {
    let audio = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "samples/jfk.wav".to_string());
    println!("Audio:  {audio}");

    let t = Instant::now();
    let model = vocalize::parakeet::Parakeet::load(
        "models/parakeet-tdt-ctc-110m/model.safetensors",
    )?;
    let vocab = vocalize::parakeet::ParakeetVocab::load(
        "models/parakeet-tdt-ctc-110m/vocab.txt",
    )?;
    println!("Loaded model + vocab in {:.0} ms.", t.elapsed().as_secs_f32() * 1e3);

    let signal = vocalize::audio::read_audio_16k_mono(&audio)?;
    let t = Instant::now();
    let mel = vocalize::parakeet::parakeet_logmel(&signal);
    println!("Mel: [{}, {}] in {:.0} ms.", mel.len(), mel[0].len(), t.elapsed().as_secs_f32() * 1e3);

    let t = Instant::now();
    let enc = model.encode(&mel);
    println!("Encoder: [{}, {}] in {:.0} ms.", enc.len(), enc[0].len(), t.elapsed().as_secs_f32() * 1e3);

    let t = Instant::now();
    let tokens = vocalize::parakeet::tdt_greedy_decode(&model, &enc);
    let text = vocab.decode(&tokens);
    println!("TDT decode: {} tokens in {:.0} ms.", tokens.len(), t.elapsed().as_secs_f32() * 1e3);

    println!("\nTranscript:\n  {text:?}");
    Ok(())
}
