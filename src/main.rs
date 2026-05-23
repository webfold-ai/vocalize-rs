//! vocalize CLI — real transcription via Whisper (tiny.en, pure-Rust Candle, CPU),
//! plus a benchmark (latency + realtime factor) and the voice-command editing demo.
//!
//!   cargo run --release                 # transcribes samples/jfk.wav
//!   cargo run --release -- speech.wav    # any WAV (any rate/channels → 16 kHz mono)
//!
//! Model dir defaults to ./models/whisper-tiny.en, override with $VOCALIZE_MODEL.

use std::time::Instant;
use vocalize::audio;
use vocalize::commands::{Command, TextBuffer};
use vocalize::engine::{SttEngine, WhisperEngine};

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let wav = args.get(1).cloned().unwrap_or_else(|| "samples/jfk.wav".to_string());
    let model_dir =
        std::env::var("VOCALIZE_MODEL").unwrap_or_else(|_| "models/whisper-tiny.en".to_string());

    println!("Model:  {model_dir}");
    println!("Audio:  {wav}");

    let signal = audio::read_wav_16k_mono(&wav)?;
    let secs = signal.len() as f32 / 16_000.0;
    println!("Loaded: {} samples ({:.2}s @ 16 kHz mono)\n", signal.len(), secs);

    // Load the model (weights → tensors); time it separately from inference.
    let t_load = Instant::now();
    let mut eng = WhisperEngine::load(&model_dir)?;
    println!("Loaded model in {:.0} ms.", t_load.elapsed().as_secs_f32() * 1e3);

    // Stream the audio in 1 s chunks (mirrors live capture), then finalize.
    let t0 = Instant::now();
    for chunk in signal.chunks(16_000) {
        let _ = eng.push_audio(chunk);
    }
    let transcript = eng.finalize();
    let dt = t0.elapsed();

    println!(
        "Transcribed {:.2}s of audio in {:.0} ms  →  {:.1}x realtime (RTF {:.3}).",
        secs,
        dt.as_secs_f32() * 1e3,
        secs / dt.as_secs_f32(),
        dt.as_secs_f32() / secs,
    );
    println!("\nTranscript:\n  {transcript:?}");

    // Voice-command editing demo (text layer; independent of the model).
    println!("\nVoice-command editing demo:");
    let mut buf = TextBuffer::new();
    for w in ["send", "it", "to", "john"] {
        buf.push_word(w);
    }
    println!("  dictated:                 {:?}", buf.text);
    buf.apply(&Command::ScratchThat);
    buf.push_word("jane");
    println!("  'scratch that' + 'jane':  {:?}", buf.text);
    buf.apply(&Command::CapLastWord);
    println!("  'cap that':               {:?}", buf.text);

    Ok(())
}
