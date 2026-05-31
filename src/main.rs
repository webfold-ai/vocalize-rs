//! vocalize CLI.
//!
//!   cargo run --release -- speech.flac                        # any audio (flac/mp3/ogg/wav → 16 kHz)
//!   cargo run --release -- --mic                              # live dictation (streaming)
//!   cargo run --release -- --model m.safetensors speech.wav   # explicit checkpoint (file, batch)
//!   cargo run --release -- --model m.safetensors --mic        # explicit checkpoint, streaming
//!
//! Runs the sovereign rotor SSM (candle/whisper removed). The checkpoint comes from `--model`,
//! else $VOCALIZE_MODEL, defaulting to models/rotor.safetensors. Streaming for `--mic`, batch for files.

use std::time::Instant;
use vocalize::audio;
use vocalize::engine::{AcousticEngine, SsmStreamingEngine, SttEngine};

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let arg_val = |k: &str| args.windows(2).find(|w| w[0] == k).map(|w| w[1].clone());
    let model_ckpt = arg_val("--model"); // trained custom-SSM safetensors checkpoint
    let mic = args.iter().any(|a| a == "--mic");

    // Positional audio path = first arg that isn't a flag or a flag's value.
    let mut wav = None;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => i += 2,
            a if a.starts_with("--") => i += 1,
            a => {
                wav = Some(a.to_string());
                break;
            }
        }
    }

    let t_load = Instant::now();
    // Sovereign rotor SSM is the only ASR (candle/whisper removed). `--model` picks the checkpoint;
    // else $VOCALIZE_MODEL, defaulting to models/rotor.safetensors. Streaming for --mic, batch for files.
    let ckpt = model_ckpt
        .unwrap_or_else(|| std::env::var("VOCALIZE_MODEL").unwrap_or_else(|_| "models/rotor.safetensors".to_string()));
    println!("Model:  rotor SSM {ckpt}");
    let mut eng: Box<dyn SttEngine> = if mic {
        Box::new(SsmStreamingEngine::load(&ckpt)?)
    } else {
        Box::new(AcousticEngine::load(&ckpt)?)
    };
    println!(
        "Loaded model in {:.0} ms.",
        t_load.elapsed().as_secs_f32() * 1e3
    );

    if mic {
        run_mic(eng.as_mut())
    } else {
        run_file(eng.as_mut(), wav.as_deref().unwrap_or("samples/jfk.wav"))
    }
}

/// Transcribe an audio file and report latency / realtime factor. With
/// `VOCALIZE_PROFILE=1` set, also reports the per-stage breakdown (decode,
/// push, finalize) so optimisation effort lands on the actual hot path.
fn run_file(eng: &mut dyn SttEngine, path: &str) -> anyhow::Result<()> {
    let profile = std::env::var("VOCALIZE_PROFILE").as_deref() == Ok("1");
    println!("Audio:  {path}");

    let t_decode = Instant::now();
    let signal = audio::read_audio_16k_mono(path)?;
    let dt_decode = t_decode.elapsed();

    let secs = signal.len() as f32 / 16_000.0;
    println!(
        "Loaded: {} samples ({:.2}s @ 16 kHz mono)\n",
        signal.len(),
        secs
    );

    let t0 = Instant::now();
    let t_push = Instant::now();
    for chunk in signal.chunks(16_000) {
        let _ = eng.push_audio(chunk);
    }
    let dt_push = t_push.elapsed();

    let t_final = Instant::now();
    let transcript = eng.finalize();
    let dt_final = t_final.elapsed();

    let dt = t0.elapsed();
    println!(
        "Transcribed {:.2}s of audio in {:.0} ms  →  {:.1}x realtime (RTF {:.3}).",
        secs,
        dt.as_secs_f32() * 1e3,
        secs / dt.as_secs_f32(),
        dt.as_secs_f32() / secs,
    );
    if profile {
        let pct = |x: std::time::Duration| 100.0 * x.as_secs_f32() / dt.as_secs_f32();
        println!(
            "  ┌ decode (transcode/hound):  {:>6.1} ms",
            dt_decode.as_secs_f32() * 1e3
        );
        println!(
            "  ├ push_audio (no-op buffer): {:>6.1} ms  ({:>4.1}% of inference)",
            dt_push.as_secs_f32() * 1e3,
            pct(dt_push)
        );
        println!(
            "  └ finalize (mel→rotor→ctc):  {:>6.1} ms  ({:>4.1}% of inference)",
            dt_final.as_secs_f32() * 1e3,
            pct(dt_final)
        );
    }
    println!("\nTranscript:\n  {transcript:?}");
    Ok(())
}

/// Live microphone dictation: record an utterance (Enter to stop), transcribe, and
/// either append the words or apply a voice command ("scratch that", "cap that").
/// Audio is fed in small chunks so a streaming engine shows partials as they commit.
fn run_mic(eng: &mut dyn SttEngine) -> anyhow::Result<()> {
    use vocalize::commands::{parse_command, TextBuffer};
    use vocalize::mic;

    println!("Input:  via {} (no audio lib linked)", mic::backend_name()?);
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
        let mut partial = String::new();
        for chunk in pcm.chunks(3200) {
            // ~200 ms
            let p = eng.push_audio(chunk);
            if !p.is_empty() && p != partial {
                partial = p;
                mic::prompt(&format!("\r   … {partial}                    "));
            }
        }
        let utterance = eng.finalize();
        let rt = secs / t0.elapsed().as_secs_f32();
        let utter = utterance.trim();
        println!("\r   heard ({secs:.1}s, {rt:.0}x rt): {utter:?}                    ");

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
