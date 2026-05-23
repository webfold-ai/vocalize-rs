//! vocalize CLI — runs the full pipeline (DSP → streaming SSM acoustic model →
//! CTC decode) on a WAV or a synthetic test signal, and demonstrates the
//! voice-command editing layer.
//!
//!   cargo run                # synthetic 1s signal
//!   cargo run -- speech.wav  # a 16 kHz mono WAV

use std::time::Instant;
use vocalize::audio;
use vocalize::commands::{Command, TextBuffer};
use vocalize::dsp::MelFrontend;
use vocalize::engine::{AcousticEngine, SttEngine};

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();

    let signal = if args.len() > 1 {
        println!("Reading WAV: {}", args[1]);
        audio::read_wav(&args[1])?
    } else {
        println!("No WAV given — generating 1s test signal (440 + 880 Hz).");
        audio::test_signal(1.0)
    };
    println!(
        "Samples: {} ({:.2}s @ 16 kHz)",
        signal.len(),
        signal.len() as f32 / 16_000.0
    );

    let fe = MelFrontend::new_16k();
    println!("Log-mel: {} frames x {} mels", fe.logmel(&signal).len(), fe.n_mels);

    // Full streaming path: feed 100 ms chunks, then finalize.
    let mut eng = AcousticEngine::new();
    let t0 = Instant::now();
    for chunk in signal.chunks(1600) {
        let _partial = eng.push_audio(chunk);
    }
    let transcript = eng.finalize();
    let dt = t0.elapsed();
    println!(
        "\nAcoustic pipeline: {:.1} ms ({:.0}x realtime).",
        dt.as_secs_f32() * 1e3,
        (signal.len() as f32 / 16_000.0) / dt.as_secs_f32()
    );
    println!("Transcript (RANDOM-INIT weights → gibberish until trained): {:?}", transcript);

    // Voice-command editing demo (operates on text → works regardless of model training).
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
