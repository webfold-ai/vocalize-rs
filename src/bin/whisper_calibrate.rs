//! Calibration pass: run softmax decoder on N audio files in Record mode,
//! collect per-(layer, quantised h_ln) → self-attn output pairs into a
//! `DecoderAttnCache`, save to disk.
//!
//!   cargo run --release --bin whisper_calibrate -- <out.vdac> <audio1> [audio2 …]
//!
//! Designed for empirical hit-rate measurement: build the cache on a small
//! corpus, then test consumption against held-out audio with
//! `whisper_attn_eval`. If hit rates are near 0% on held-out, the predicted
//! architectural-wall result is confirmed.

use std::time::Instant;
use vocalize::whisper_bpe::WhisperBpe;
use vocalize::whisper_mel::WhisperMel;
use vocalize::whisper_rotor::{AttnCacheMode, DecoderAttnCache, WhisperRotor};

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let out = args.next().ok_or_else(|| {
        anyhow::anyhow!("usage: whisper_calibrate <out.vdac> <audio1> [audio2 …]")
    })?;
    let audios: Vec<String> = args.collect();
    if audios.is_empty() {
        anyhow::bail!("at least one audio file required");
    }

    let model_dir = "models/whisper-tiny.en";
    let model = WhisperRotor::load(&format!("{model_dir}/model.safetensors"))?;
    let mel_fe = WhisperMel::load(&format!("{model_dir}/melfilters.bytes"))?;
    let bpe = WhisperBpe::load(&format!("{model_dir}/tokenizer.json"))?;

    let mut cache = DecoderAttnCache::new();
    let t_total = Instant::now();
    for (i, path) in audios.iter().enumerate() {
        let t = Instant::now();
        let signal = vocalize::audio::read_audio_16k_mono(path)?;
        let feats = mel_fe.logmel(&signal);
        let enc = model.encode(&feats);
        let text = model.transcribe_from_encoder_with_attn_cache(
            &enc,
            &bpe,
            224,
            AttnCacheMode::Record(&mut cache),
        );
        println!(
            "[{:>2}/{}] {} → {:.1} s · cache entries now: {}",
            i + 1,
            audios.len(),
            path,
            t.elapsed().as_secs_f32(),
            cache.len()
        );
        println!("        text: {text:?}");
    }
    cache.save(&out)?;
    println!(
        "\nSaved cache to {out}: {} entries, {} audios in {:.1} s.",
        cache.len(),
        audios.len(),
        t_total.elapsed().as_secs_f32()
    );
    Ok(())
}
