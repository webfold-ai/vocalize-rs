//! serve_batch — the serving skeleton: one loaded model (the seed `B`), N requests (the
//! addresses `U`), measured sequential vs concurrent.
//!
//! This is the first vLLM/SGLang serving benefit (continuous batching / throughput) probed
//! on the rotor substrate. The forward is `&self` (read-only weights), so N threads share
//! ONE model behind a scope — load once, GET N times: `x = B[U]`.
//!
//! Known boundary going in: the single-request forward is already rayon-parallel inside
//! (Q/K/V join, par layer applies), so outer request-threads contend with the inner pool.
//! If concurrent ≪ N× sequential, that is the located frontier: batching belongs INSIDE the
//! rotor as a bigger term (stack N mels into one batched forward), not outside as threads.
//!
//! Usage: serve_batch [wav] [N] [model_dir]

use std::time::Instant;

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let wav = args
        .get(1)
        .cloned()
        .unwrap_or_else(|| "benches/tools/whisper.cpp/bindings/go/samples/jfk.wav".to_string());
    let n: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(8);
    let model_dir = args
        .get(3)
        .cloned()
        .unwrap_or_else(|| "models/parakeet-tdt-ctc-110m".to_string());

    // ── load once: the seed B ──
    let t0 = Instant::now();
    let model = vocalize::parakeet::Parakeet::load_with_config(
        &format!("{model_dir}/model.safetensors"),
        vocalize::parakeet::ParakeetConfig::TDT_CTC_110M,
    )?;
    let vocab = vocalize::parakeet::ParakeetVocab::load(&format!("{model_dir}/vocab.txt"))?;
    let load_ms = t0.elapsed().as_millis();

    // one request body, sent N times (N clients with the same utterance)
    let samples = vocalize::audio::read_audio_16k_mono(&wav)?;
    let audio_s = samples.len() as f64 / 16_000.0;
    let mel = vocalize::parakeet::parakeet_logmel_n(&samples, model.cfg.n_mels);

    println!("── serve_batch · one model, {n} requests · {audio_s:.2}s audio each ──");
    println!("model: {model_dir} (loaded once, {load_ms} ms)");

    // ── sequential: N requests one after another ──
    let t1 = Instant::now();
    let mut last = String::new();
    for _ in 0..n {
        last = model.transcribe_tdt(&mel, &vocab);
    }
    let seq = t1.elapsed().as_secs_f64();

    // ── concurrent: N threads share the ONE model (forward is &self) ──
    let t2 = Instant::now();
    let transcripts: Vec<String> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..n)
            .map(|_| s.spawn(|| model.transcribe_tdt(&mel, &vocab)))
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let conc = t2.elapsed().as_secs_f64();

    let total_audio = audio_s * n as f64;
    let all_agree = transcripts.iter().all(|t| *t == last);
    println!("sequential: {seq:.2}s wall  → aggregate {:.1}x realtime", total_audio / seq);
    println!("concurrent: {conc:.2}s wall  → aggregate {:.1}x realtime", total_audio / conc);
    println!("concurrency speedup: {:.2}x over sequential (N={n}, {} cores)",
        seq / conc, std::thread::available_parallelism().map(|p| p.get()).unwrap_or(0));
    println!("all {n} transcripts identical & correct: {all_agree}");
    println!("transcript: \"{last}\"");
    Ok(())
}
