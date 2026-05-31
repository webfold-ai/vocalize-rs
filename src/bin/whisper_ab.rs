//! A/B the softmax+cache decoder vs the spinor (off-throne) decoder on a single
//! audio file. Prints both transcripts + wall times; no judgement, just data.
//!
//!   cargo run --release --bin whisper_ab -- samples/jfk.wav
//!
//! Use this to measure the spinor path's accuracy delta against the working
//! softmax baseline. If accuracy degrades (expected without a closed-form fit),
//! that's the empirical input for `[[project-platonic-su2-trainer]]`-style
//! γ̂⇄W recovery on the spinor weights — same path as the φ-swap branch.

use std::time::Instant;

fn main() -> anyhow::Result<()> {
    let audio = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "samples/jfk.wav".to_string());
    println!("Audio:  {audio}");

    let t = Instant::now();
    let w = vocalize::whisper_rotor::WhisperRotor::load("models/whisper-tiny.en/model.safetensors")?;
    let mel = vocalize::whisper_mel::WhisperMel::load("models/whisper-tiny.en/melfilters.bytes")?;
    let bpe = vocalize::whisper_bpe::WhisperBpe::load("models/whisper-tiny.en/tokenizer.json")?;
    let dt_load = t.elapsed();
    println!("Loaded model + mel + BPE in {:.0} ms.\n", dt_load.as_secs_f32() * 1e3);

    let signal = vocalize::audio::read_audio_16k_mono(&audio)?;
    let feats = mel.logmel(&signal);

    // ── Path A: softmax + memoization KV cache (production) ──
    let t = Instant::now();
    let tokens_a = w.transcribe_tokens(&feats, 224);
    let dt_a = t.elapsed();
    let text_a = bpe.decode(&tokens_a);

    // ── Path B: spinor (off-throne) self-attention ──
    let t = Instant::now();
    let tokens_b = w.transcribe_tokens_spinor(&feats, 224);
    let dt_b = t.elapsed();
    let text_b = bpe.decode(&tokens_b);

    println!("── softmax  ({:.0} ms · {} tokens) ──", dt_a.as_secs_f32() * 1e3, tokens_a.len());
    println!("    {text_a:?}\n");
    println!("── spinor   ({:.0} ms · {} tokens) ──", dt_b.as_secs_f32() * 1e3, tokens_b.len());
    println!("    {text_b:?}\n");

    // Quick token-overlap summary so we can see whether spinor diverges
    // immediately or tracks softmax for a while before going off.
    let mut shared = 0usize;
    for (a, b) in tokens_a.iter().zip(tokens_b.iter()) {
        if a == b {
            shared += 1;
        } else {
            break;
        }
    }
    println!(
        "prefix agreement: {shared}/{} tokens identical before divergence",
        tokens_a.len().min(tokens_b.len())
    );
    Ok(())
}
