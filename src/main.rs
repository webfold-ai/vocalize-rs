//! vocalize CLI.
//!
//!   cargo run --release -- speech.flac                        # any audio (flac/mp3/ogg/wav → 16 kHz)
//!   cargo run --release -- --mic                              # live dictation (streaming)
//!   cargo run --release -- --model m.safetensors speech.wav   # explicit checkpoint (file, batch)
//!   cargo run --release -- --model m.safetensors --mic        # explicit checkpoint, streaming
//!
//! Runs the sovereign rotor SSM (candle/whisper removed). The checkpoint comes from `--model`,
//! else $VOCALIZE_MODEL, defaulting to models/rotor.safetensors. Streaming for `--mic`, batch for files.

use std::io::Write;
use std::time::Instant;
use vocalize::audio;
use vocalize::engine::{AcousticEngine, SsmStreamingEngine, SttEngine};

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let arg_val = |k: &str| args.windows(2).find(|w| w[0] == k).map(|w| w[1].clone());
    let model_ckpt = arg_val("--model"); // trained custom-SSM safetensors checkpoint
    let mic = args.iter().any(|a| a == "--mic");
    // `--whisper-rotor` swaps the engine to the whisper-tiny.en reexpression: HF
    // weights loaded onto our INT8+AVX2 matmul backbone, pure Rust, no whisper.cpp.
    // Model directory defaults to models/whisper-tiny.en (must contain
    // model.safetensors, melfilters.bytes, tokenizer.json).
    let use_whisper_rotor = args.iter().any(|a| a == "--whisper-rotor");
    let whisper_dir = arg_val("--whisper-dir")
        .unwrap_or_else(|| "models/whisper-tiny.en".to_string());
    // `--parakeet` swaps to NVIDIA's parakeet on the INT8+AVX-VNNI substrate.
    // Default decoder is TDT (better casing/punct, no double-emit artifacts);
    // `--parakeet-ctc` opts into the cheaper CTC head. Either way, ~3× the
    // encoder cost of whisper-tiny.en at the 110m size.
    //
    // `--parakeet-variant {110m | 600m-en | 600m-v3}` picks the architecture:
    //   110m       = parakeet-tdt_ctc-110m   (English, 80 mel, default)
    //   600m-en    = parakeet-rnnt-0.6b      (English, 80 mel, 24-layer, RNNT)
    //   600m-v2-en = parakeet-tdt-0.6b-v2    (English, 80 mel, 24-layer, TDT)
    //   600m-v3    = parakeet-tdt-0.6b-v3    (multilingual, 128 mel, 24-layer, TDT)
    // --parakeet-streaming uses the frame-incremental ParakeetStreamingEngine
    // (cache-aware encoder + streaming TDT). Quality is somewhat degraded on
    // the 110m / 600m offline-trained weights vs --parakeet (batch) but
    // partial transcripts surface as audio arrives. See docs/streaming-parakeet.md.
    let use_parakeet_streaming = args.iter().any(|a| a == "--parakeet-streaming");
    let use_parakeet = use_parakeet_streaming
        || args.iter().any(|a| a == "--parakeet" || a == "--parakeet-ctc");
    let parakeet_use_ctc = args.iter().any(|a| a == "--parakeet-ctc");
    let parakeet_variant = arg_val("--parakeet-variant")
        .unwrap_or_else(|| "110m".to_string());
    // Bound left attention context (post-subsampling frames; 12.5 Hz).
    // Default unbounded — only meaningful for `--parakeet-streaming`. NeMo's
    // streaming models use 70 (5.6 s). 0 = causal-1-step.
    let parakeet_att_left: usize = arg_val("--parakeet-att-left")
        .and_then(|s| s.parse().ok())
        .unwrap_or(usize::MAX);
    let parakeet_att_right: usize = arg_val("--parakeet-att-right")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    // `--parakeet-quant {int8|q4_0}` swaps the quantisation. Sets the
    // PARAKEET_QUANT env var that the loader reads on construction.
    if let Some(q) = arg_val("--parakeet-quant") {
        std::env::set_var("PARAKEET_QUANT", q);
    }
    let parakeet_dir = arg_val("--parakeet-dir").unwrap_or_else(|| {
        match parakeet_variant.as_str() {
            "600m-en" => "models/parakeet-rnnt-0.6b".to_string(),
            "600m-v2-en" => "models/parakeet-tdt-0.6b-v2".to_string(),
            "600m-v3" => "models/parakeet-tdt-0.6b-v3".to_string(),
            _ => "models/parakeet-tdt-ctc-110m".to_string(),
        }
    });
    let stream_bench_ms: Option<usize> = arg_val("--stream-bench").and_then(|s| s.parse().ok());
    // Default mic chunk = 50 ms (≈ 51 ms dictation latency at INT8+AVX2+Rayon; processing is <1 ms).
    // The legacy 200 ms default landed when the rotor SSM forward was ~5000 ms/frame; the streaming
    // engine now processes 100 ms in <3 ms, so the chunk size is essentially the user-perceived
    // latency floor.
    let mic_chunk_ms: usize = arg_val("--mic-chunk-ms").and_then(|s| s.parse().ok()).unwrap_or(50);

    // Positional audio path = first arg that isn't a flag or a flag's value.
    let mut wav = None;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model" | "--stream-bench" | "--mic-chunk-ms" | "--whisper-dir"
            | "--parakeet-dir" | "--parakeet-variant"
            | "--parakeet-att-left" | "--parakeet-att-right"
            | "--parakeet-quant" => i += 2,
            a if a.starts_with("--") => i += 1,
            a => {
                wav = Some(a.to_string());
                break;
            }
        }
    }

    // ── Engine dispatch: HashMap as the platonic form ─────────────────────
    //
    // Mirrors the `dispatch_hp(kind, a, b, env: &HashMap<…>)` pattern from
    // `sanguine-build/interop/src/iota.rs`: an enum/key selects which factory
    // builds an SttEngine, the named bindings live in the env HashMap, and
    // there is exactly one dispatch site. Adding a new engine variant is a
    // single line in the table — no if/else chain to grow, no new dispatch
    // code to write.  This is the platonic form for engine selection;
    // operation dispatch (attention etc.) follows the same shape one layer
    // down.
    use std::collections::HashMap;
    type EngineKey = &'static str;
    struct EngineCtx<'a> {
        model_ckpt: Option<String>,
        whisper_dir: String,
        parakeet_dir: String,
        parakeet_use_ctc: bool,
        parakeet_streaming: bool,
        parakeet_variant: String,
        parakeet_att_left: usize,
        parakeet_att_right: usize,
        streaming: bool, // mic or stream-bench → streaming engine variant
        _phantom: std::marker::PhantomData<&'a ()>,
    }
    type EngineFactory = fn(&EngineCtx<'_>) -> anyhow::Result<Box<dyn SttEngine>>;
    let mut engines: HashMap<EngineKey, EngineFactory> = HashMap::new();
    engines.insert("whisper-rotor", |ctx| {
        // whisper-tiny.en's weights on our rotor INT8+AVX2 matmul backbone.
        // No whisper.cpp / no candle — pure Rust reexpression.
        println!("Model:  whisper-tiny.en (rotor reexpression) {}", ctx.whisper_dir);
        Ok(Box::new(vocalize::engine::WhisperRotorEngine::load_from_dir(&ctx.whisper_dir)?)
            as Box<dyn SttEngine>)
    });
    engines.insert("parakeet", |ctx| {
        // NVIDIA's parakeet on the same substrate (INT8+VNNI+Rayon).
        // Default decoder is TDT (LSTM + duration-aware emit); `--parakeet-ctc`
        // swaps to the cheaper but lower-quality CTC head.
        use vocalize::engine::ParakeetDecoder;
        use vocalize::parakeet::ParakeetConfig;
        let (cfg, label) = match ctx.parakeet_variant.as_str() {
            "600m-en" => (ParakeetConfig::RNNT_600M, "parakeet-rnnt-0.6b"),
            "600m-v2-en" => (ParakeetConfig::TDT_600M_V2_EN, "parakeet-tdt-0.6b-v2"),
            "600m-v3" => (ParakeetConfig::TDT_600M_V3, "parakeet-tdt-0.6b-v3"),
            "110m" | _ => (ParakeetConfig::TDT_CTC_110M, "parakeet-tdt-ctc-110m"),
        };
        // Streaming mode short-circuits to ParakeetStreamingEngine. CTC is
        // not yet wired in the streaming path; tell the user clearly.
        if ctx.parakeet_streaming {
            if ctx.parakeet_use_ctc {
                anyhow::bail!("--parakeet-ctc + --parakeet-streaming is not supported (TDT only)");
            }
            println!(
                "Model:  {label} (TDT, frame-incremental streaming, att_left={}, att_right={}) {}",
                if ctx.parakeet_att_left == usize::MAX {
                    "∞".to_string()
                } else {
                    ctx.parakeet_att_left.to_string()
                },
                ctx.parakeet_att_right,
                ctx.parakeet_dir
            );
            return Ok(Box::new(
                vocalize::engine::ParakeetStreamingEngine::load_from_dir_with_context(
                    &ctx.parakeet_dir,
                    cfg,
                    ctx.parakeet_att_left,
                    ctx.parakeet_att_right,
                )?,
            ) as Box<dyn SttEngine>);
        }
        // Only the hybrid TDT-CTC 110m has a CTC head; pure TDT (600m-v3) and
        // pure RNNT (600m-en) configs do not. Catch the mismatch at engine
        // construction with a clear message.
        if ctx.parakeet_use_ctc && !cfg.has_ctc {
            anyhow::bail!(
                "--parakeet-ctc is not supported by variant `{}` (no CTC head)",
                ctx.parakeet_variant
            );
        }
        let decoder = if ctx.parakeet_use_ctc {
            ParakeetDecoder::Ctc
        } else {
            ParakeetDecoder::Tdt
        };
        println!(
            "Model:  {label} ({} path) {}",
            if ctx.parakeet_use_ctc { "CTC" } else { "TDT" },
            ctx.parakeet_dir
        );
        Ok(Box::new(
            vocalize::engine::ParakeetEngine::load_from_dir_with_config(&ctx.parakeet_dir, cfg)?
                .with_decoder(decoder),
        ) as Box<dyn SttEngine>)
    });
    engines.insert("rotor-ssm-streaming", |ctx| {
        let ckpt = ctx
            .model_ckpt
            .clone()
            .unwrap_or_else(|| std::env::var("VOCALIZE_MODEL").unwrap_or_else(|_| "models/rotor.safetensors".to_string()));
        println!("Model:  rotor SSM {ckpt}");
        Ok(Box::new(SsmStreamingEngine::load(&ckpt)?) as Box<dyn SttEngine>)
    });
    engines.insert("rotor-ssm-batch", |ctx| {
        let ckpt = ctx
            .model_ckpt
            .clone()
            .unwrap_or_else(|| std::env::var("VOCALIZE_MODEL").unwrap_or_else(|_| "models/rotor.safetensors".to_string()));
        println!("Model:  rotor SSM {ckpt}");
        Ok(Box::new(AcousticEngine::load(&ckpt)?) as Box<dyn SttEngine>)
    });

    let key: EngineKey = if use_parakeet {
        "parakeet"
    } else if use_whisper_rotor {
        "whisper-rotor"
    } else if mic || stream_bench_ms.is_some() {
        "rotor-ssm-streaming"
    } else {
        "rotor-ssm-batch"
    };
    let ctx = EngineCtx {
        model_ckpt: model_ckpt.clone(),
        whisper_dir: whisper_dir.clone(),
        parakeet_dir: parakeet_dir.clone(),
        parakeet_use_ctc,
        parakeet_streaming: use_parakeet_streaming,
        parakeet_variant: parakeet_variant.clone(),
        parakeet_att_left,
        parakeet_att_right,
        streaming: mic || stream_bench_ms.is_some(),
        _phantom: std::marker::PhantomData,
    };
    let t_load = Instant::now();
    let mut eng: Box<dyn SttEngine> = (engines
        .get(key)
        .ok_or_else(|| anyhow::anyhow!("no engine factory for key {key}"))?)(&ctx)?;
    let _ = ctx.streaming; // kept in the ctx for future entries that branch on it
    println!(
        "Loaded model in {:.0} ms.",
        t_load.elapsed().as_secs_f32() * 1e3
    );

    if let Some(chunk_ms) = stream_bench_ms {
        run_stream_bench(eng.as_mut(), wav.as_deref().unwrap_or("samples/jfk.wav"), chunk_ms)
    } else if mic {
        run_mic(eng.as_mut(), mic_chunk_ms)
    } else {
        run_file(eng.as_mut(), wav.as_deref().unwrap_or("samples/jfk.wav"))
    }
}

/// Stream the file through `SsmStreamingEngine` in fixed-size chunks and report
/// the per-chunk latency distribution — the actual dictation latency metric.
/// p50 / p95 / p99 over all chunks; "warm-up" excludes the first 5 chunks where
/// the network state and CPU caches are settling.
fn run_stream_bench(eng: &mut dyn SttEngine, path: &str, chunk_ms: usize) -> anyhow::Result<()> {
    println!("Audio:  {path}");
    let signal = audio::read_audio_16k_mono(path)?;
    let secs = signal.len() as f32 / 16_000.0;
    let chunk_samples = (chunk_ms * 16_000) / 1_000;
    let n_chunks = signal.len().div_ceil(chunk_samples);
    println!(
        "Stream: {:.2}s of audio, chunk = {chunk_ms} ms ({chunk_samples} samples), {n_chunks} chunks @ 16 kHz mono\n",
        secs
    );

    let mut per_chunk_us: Vec<u128> = Vec::with_capacity(n_chunks);
    let t_total = Instant::now();
    for chunk in signal.chunks(chunk_samples) {
        let t = Instant::now();
        let _ = eng.push_audio(chunk);
        per_chunk_us.push(t.elapsed().as_micros());
    }
    let transcript = eng.finalize();
    let dt = t_total.elapsed();

    // Drop the first 5 chunks as warm-up (caches + JIT).
    let warm = per_chunk_us.iter().skip(5).copied().collect::<Vec<_>>();
    let mut sorted = warm.clone();
    sorted.sort_unstable();
    let p = |q: f32| sorted.get((sorted.len() as f32 * q) as usize).copied().unwrap_or(0);
    let avg = if !warm.is_empty() { warm.iter().sum::<u128>() / warm.len() as u128 } else { 0 };

    println!(
        "Per-chunk latency  (excluding 5-chunk warm-up):  avg {:.1} ms · p50 {:.1} · p95 {:.1} · p99 {:.1} · max {:.1} (over {} chunks)",
        avg as f64 / 1000.0,
        p(0.50) as f64 / 1000.0,
        p(0.95) as f64 / 1000.0,
        p(0.99) as f64 / 1000.0,
        *sorted.last().unwrap_or(&0) as f64 / 1000.0,
        warm.len(),
    );
    println!(
        "User-perceived dictation latency  =  chunk ({chunk_ms} ms) + processing (p95) ≈ {} ms",
        chunk_ms + (p(0.95) as f64 / 1000.0) as usize
    );
    println!(
        "Throughput equivalent  =  {:.1}× realtime ({:.0} ms wall for {:.2}s audio)",
        secs / dt.as_secs_f32(),
        dt.as_secs_f32() * 1e3,
        secs
    );
    println!("\nTranscript:\n  {transcript:?}");
    Ok(())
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

/// Live microphone dictation: speak and the partial transcript updates in place
/// every `chunk_ms` of wall time. Press Enter to commit the current utterance —
/// then either append the words to the document or apply a voice command. Chunk
/// size directly controls user-perceived dictation latency (default 50 ms ⇒
/// ≈ 51 ms latency on the INT8 + AVX2 + Rayon path).
fn run_mic(eng: &mut dyn SttEngine, chunk_ms: usize) -> anyhow::Result<()> {
    use vocalize::commands::{parse_command, TextBuffer};
    use vocalize::mic;

    println!("Input:  via {} (no audio lib linked)", mic::backend_name()?);
    println!("Chunk:  {chunk_ms} ms (≈ {chunk_ms} ms dictation latency on this hardware)");
    println!("\nLive dictation. Speak — partial transcript appears as you talk.");
    println!("[Enter] to commit the utterance · Ctrl-C to quit");
    println!("Voice commands: \"scratch that\", \"new line\", \"cap that\", …\n");

    let chunk_samples = (chunk_ms * 16_000) / 1_000;
    let mut doc = TextBuffer::new();
    loop {
        mic::prompt("🎙  ");
        let t0 = Instant::now();
        let mut partial = String::new();
        let mut sample_count = 0usize;
        // Closure borrows `eng` mutably for the whole streaming call; after the
        // recorder stops, `eng` is free again for `finalize()`. Each chunk arrives
        // every `chunk_ms` of wall time, processed in <3 ms, partial reprinted in
        // place over the same line via `\r`.
        mic::record_streaming(chunk_samples, |samples| {
            sample_count += samples.len();
            let p = eng.push_audio(samples);
            if !p.is_empty() && p != partial {
                partial = p.clone();
                print!("\r🎙  {p}                              ");
                let _ = std::io::stdout().flush();
            }
        })?;
        let secs = sample_count as f32 / 16_000.0;
        if secs < 0.2 {
            println!("\r(too short, skipped)            ");
            continue;
        }
        let utterance = eng.finalize();
        let rt = secs / t0.elapsed().as_secs_f32();
        let utter = utterance.trim();
        println!("\r   heard ({secs:.1}s, {rt:.0}× rt): {utter:?}                    ");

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
