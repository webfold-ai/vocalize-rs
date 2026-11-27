//! A/B: INT8 vs Q4_0 quantisation of whisper-tiny.en on JFK.
//!
//! Loads the model, runs JFK through the INT8 path (current production),
//! re-quantises in place to Q4_0, runs JFK again. Prints both transcripts +
//! wall times. Expected: ~2× encoder speedup from Q4_0's half-bandwidth
//! matmul, ~1 token of acceptable accuracy noise vs INT8.
//!
//!   cargo run --release --bin whisper_q4_test -- samples/jfk.wav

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

    // ── Path A: INT8 (current production) ──
    let t_load = Instant::now();
    let mut w = vocalize::whisper_rotor::WhisperRotor::load(
        "models/whisper-tiny.en/model.safetensors",
    )?;
    let dt_load = t_load.elapsed();
    let t = Instant::now();
    let enc_int8 = w.encode(&feats);
    let dt_enc_int8 = t.elapsed();
    let t = Instant::now();
    let text_int8 = w.transcribe_from_encoder(&enc_int8, &bpe, 224);
    let dt_total_int8 = dt_enc_int8 + t.elapsed();
    println!(
        "\n── INT8 (per-row symmetric)  load {:.0} ms · encode {:.0} ms · total {:.0} ms ──",
        dt_load.as_secs_f32() * 1e3,
        dt_enc_int8.as_secs_f32() * 1e3,
        dt_total_int8.as_secs_f32() * 1e3
    );
    println!("    {text_int8:?}");

    // ── Path B: re-quantise to Q4_0, re-run ──
    let t_q = Instant::now();
    w.quantise_to_q4_0();
    let dt_q = t_q.elapsed();
    let t = Instant::now();
    let enc_q4 = w.encode(&feats);
    let dt_enc_q4 = t.elapsed();
    let t = Instant::now();
    let text_q4 = w.transcribe_from_encoder(&enc_q4, &bpe, 224);
    let dt_total_q4 = dt_enc_q4 + t.elapsed();
    println!(
        "\n── Q4_0 (block of 32 + f16 scale)  quantise {:.0} ms · encode {:.0} ms · total {:.0} ms ──",
        dt_q.as_secs_f32() * 1e3,
        dt_enc_q4.as_secs_f32() * 1e3,
        dt_total_q4.as_secs_f32() * 1e3
    );
    println!("    {text_q4:?}");

    println!(
        "\nEncoder speedup (Q4_0 vs INT8): {:.2}×",
        dt_enc_int8.as_secs_f32() / dt_enc_q4.as_secs_f32()
    );
    println!(
        "Total inference speedup:        {:.2}×",
        dt_total_int8.as_secs_f32() / dt_total_q4.as_secs_f32()
    );
    println!(
        "Transcripts identical:          {}",
        text_int8.trim() == text_q4.trim()
    );
    Ok(())
}
