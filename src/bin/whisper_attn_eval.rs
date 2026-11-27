//! Empirical hit-rate measurement: load a calibration cache, run a held-out
//! audio through the decoder in Lookup mode, report (hits, misses, hit rate).
//! Cross-validates the "input-row-quantised HashMap doesn't transfer across
//! utterances" architectural prediction.
//!
//!   cargo run --release --bin whisper_attn_eval -- <cache.vdac> <held-out.wav>

use std::time::Instant;
use vocalize::whisper_bpe::WhisperBpe;
use vocalize::whisper_mel::WhisperMel;
use vocalize::whisper_rotor::{AttnCacheMode, DecoderAttnCache, WhisperRotor};

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let cache_path = args
        .next()
        .ok_or_else(|| anyhow::anyhow!("usage: whisper_attn_eval <cache.vdac> <held-out.wav>"))?;
    let audio = args.next().ok_or_else(|| anyhow::anyhow!("missing audio"))?;

    let model_dir = "models/whisper-tiny.en";
    let model = WhisperRotor::load(&format!("{model_dir}/model.safetensors"))?;
    let mel_fe = WhisperMel::load(&format!("{model_dir}/melfilters.bytes"))?;
    let bpe = WhisperBpe::load(&format!("{model_dir}/tokenizer.json"))?;
    let cache = DecoderAttnCache::load(&cache_path)?;
    println!("Loaded cache: {} entries", cache.len());

    let signal = vocalize::audio::read_audio_16k_mono(&audio)?;
    let feats = mel_fe.logmel(&signal);

    // ── Baseline (no cache) ──
    let t = Instant::now();
    let baseline = model.transcribe_from_encoder(&model.encode(&feats), &bpe, 224);
    let dt_base = t.elapsed();
    println!("\n── baseline softmax ({:.0} ms) ──", dt_base.as_secs_f32() * 1e3);
    println!("  {baseline:?}");

    // ── Cache-Lookup mode ──
    cache.reset_stats();
    let t = Instant::now();
    let lookup = model.transcribe_from_encoder_with_attn_cache(
        &model.encode(&feats),
        &bpe,
        224,
        AttnCacheMode::Lookup(&cache),
    );
    let dt_lookup = t.elapsed();
    let (hits, misses) = cache.stats();
    let total = hits + misses;
    let hit_rate = if total == 0 {
        0.0
    } else {
        100.0 * hits as f64 / total as f64
    };
    println!(
        "\n── lookup-mode ({:.0} ms) ──",
        dt_lookup.as_secs_f32() * 1e3
    );
    println!("  hits {hits} · misses {misses} · hit rate {hit_rate:.2}%");
    println!("  {lookup:?}");
    println!(
        "\nTranscript matches baseline: {}",
        baseline == lookup
    );

    Ok(())
}
