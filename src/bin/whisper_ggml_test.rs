//! GGML loader vs safetensors loader — A/B JFK transcript.
//!
//! Loads whisper-tiny.en from both sources, runs the same audio through both,
//! prints side-by-side. The two transcripts should be very close (Q8_0
//! quantisation introduces ~1 % bit noise per weight, then our INT8 quant
//! adds another ~2 %; cumulative effect on greedy argmax decisions is usually
//! invisible on clean audio).
//!
//!   cargo run --release --bin whisper_ggml_test -- samples/jfk.wav

use std::time::Instant;

fn main() -> anyhow::Result<()> {
    let audio = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "samples/jfk.wav".to_string());
    println!("Audio:  {audio}");

    let mel = vocalize::whisper_mel::WhisperMel::load(
        "models/whisper-tiny.en/melfilters.bytes",
    )?;
    let bpe = vocalize::whisper_bpe::WhisperBpe::load(
        "models/whisper-tiny.en/tokenizer.json",
    )?;
    let signal = vocalize::audio::read_audio_16k_mono(&audio)?;
    let feats = mel.logmel(&signal);

    // ── Path A: safetensors (HF format, our existing loader) ──
    let t_load = Instant::now();
    let w_st = vocalize::whisper_rotor::WhisperRotor::load(
        "models/whisper-tiny.en/model.safetensors",
    )?;
    let dt_load_st = t_load.elapsed();
    let t = Instant::now();
    let text_st = w_st.transcribe_from_encoder(&w_st.encode(&feats), &bpe, 224);
    let dt_st = t.elapsed();
    println!(
        "\n── safetensors (HF f32 → our INT8)  load {:.0} ms · transcribe {:.0} ms ──",
        dt_load_st.as_secs_f32() * 1e3,
        dt_st.as_secs_f32() * 1e3
    );
    println!("    {text_st:?}");

    // ── Path B: GGML Q8_0 (whisper.cpp format, dequant → our INT8) ──
    let t_load = Instant::now();
    let w_gg = vocalize::whisper_rotor::WhisperRotor::load_ggml(
        "models/whisper-tiny.en/ggml-tiny.en-q8_0.bin",
    )?;
    let dt_load_gg = t_load.elapsed();
    let t = Instant::now();
    let text_gg = w_gg.transcribe_from_encoder(&w_gg.encode(&feats), &bpe, 224);
    let dt_gg = t.elapsed();
    println!(
        "\n── ggml Q8_0 (whisper.cpp → dequant → our INT8)  load {:.0} ms · transcribe {:.0} ms ──",
        dt_load_gg.as_secs_f32() * 1e3,
        dt_gg.as_secs_f32() * 1e3
    );
    println!("    {text_gg:?}");

    println!(
        "\nTranscripts identical: {}",
        text_st.trim() == text_gg.trim()
    );
    Ok(())
}
