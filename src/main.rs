//! vocalize CLI — real transcription via Whisper (tiny.en, pure-Rust Candle, CPU).
//!
//!   cargo run --release                 # transcribes samples/jfk.wav
//!   cargo run --release -- speech.wav    # any WAV (any rate/channels → 16 kHz mono)
//!   cargo run --release --features mic -- --mic   # live microphone dictation
//!
//! Model dir defaults to ./models/whisper-tiny.en, override with $VOCALIZE_MODEL.

use std::time::Instant;
use vocalize::audio;
use vocalize::engine::{SttEngine, WhisperEngine};

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let model_dir =
        std::env::var("VOCALIZE_MODEL").unwrap_or_else(|_| "models/whisper-tiny.en".to_string());
    println!("Model:  {model_dir}");

    let t_load = Instant::now();
    let mut eng = WhisperEngine::load(&model_dir)?;
    println!("Loaded model in {:.0} ms.", t_load.elapsed().as_secs_f32() * 1e3);

    if args.iter().any(|a| a == "--mic") {
        #[cfg(feature = "mic")]
        {
            return run_mic(&mut eng);
        }
        #[cfg(not(feature = "mic"))]
        {
            eprintln!(
                "--mic needs the `mic` feature: rebuild with `--features mic` \
                 (requires libasound2-dev on Linux)."
            );
            std::process::exit(2);
        }
    }
    run_file(&mut eng, args.get(1).map(String::as_str).unwrap_or("samples/jfk.wav"))
}

/// Transcribe a WAV file and report latency / realtime factor.
fn run_file(eng: &mut WhisperEngine, wav: &str) -> anyhow::Result<()> {
    println!("Audio:  {wav}");
    let signal = audio::read_wav_16k_mono(wav)?;
    let secs = signal.len() as f32 / 16_000.0;
    println!("Loaded: {} samples ({:.2}s @ 16 kHz mono)\n", signal.len(), secs);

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
    Ok(())
}

/// Live microphone dictation loop: record an utterance (Enter to stop), transcribe,
/// and either append the words or apply a voice command ("scratch that", "cap that").
#[cfg(feature = "mic")]
fn run_mic(eng: &mut WhisperEngine) -> anyhow::Result<()> {
    use vocalize::commands::{parse_command, TextBuffer};
    use vocalize::mic;

    println!("Input:  {}", mic::default_input_info()?);
    println!("\nLive dictation. Speak, then press [Enter] to transcribe. Ctrl-C to quit.");
    println!("Voice commands: \"scratch that\", \"new line\", \"cap that\", …\n");

    let mut doc = TextBuffer::new();
    loop {
        mic::prompt("🎙  recording — [Enter] to stop… ");
        let pcm = mic::record_until_enter()?;
        let secs = pcm.len() as f32 / 16_000.0;
        if secs < 0.2 {
            println!("(too short, skipped)");
            continue;
        }

        let t0 = Instant::now();
        for chunk in pcm.chunks(16_000) {
            let _ = eng.push_audio(chunk);
        }
        let utterance = eng.finalize();
        let rt = secs / t0.elapsed().as_secs_f32();
        let utter = utterance.trim();
        println!("   heard ({secs:.1}s, {rt:.0}x rt): {utter:?}");

        // A whole-utterance voice command edits the document; otherwise append words.
        if let Some(cmd) = parse_command(utter) {
            doc.apply(&cmd);
            println!("   · command: {cmd:?}");
        } else {
            for w in utter.split_whitespace() {
                doc.push_word(w);
            }
        }
        println!("   📝 {:?}\n", doc.text);
    }
}
