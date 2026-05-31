//! A/B: INT8 (AVX2 i8×f32 cvt-fmadd) vs AVX-VNNI (i8×i8 VPDPBUSD) on JFK.
//!
//! This is the lever whisper.cpp uses to beat us on Alder Lake+ CPUs.
//! Our INT8 path was using `cvtepi8_epi32 + cvtepi32_ps + fmadd_ps`
//! (4 instructions per 8 lanes).  VNNI does `VPDPBUSD` — 1 instruction
//! per 32 lanes — at the cost of per-frame activation quantisation.
//!
//!   cargo run --release --bin whisper_vnni_test -- samples/jfk.wav

use std::time::Instant;

fn main() -> anyhow::Result<()> {
    let audio = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "samples/jfk.wav".to_string());
    println!("Audio:  {audio}");
    println!(
        "CPU AVX-VNNI: {}",
        std::is_x86_feature_detected!("avxvnni")
    );

    let mel = vocalize::whisper_mel::WhisperMel::load(
        "models/whisper-tiny.en/melfilters.bytes",
    )?;
    let bpe = vocalize::whisper_bpe::WhisperBpe::load(
        "models/whisper-tiny.en/tokenizer.json",
    )?;
    let signal = vocalize::audio::read_audio_16k_mono(&audio)?;
    let feats = mel.logmel(&signal);

    // ── Path A: INT8 (production) ──
    let mut w = vocalize::whisper_rotor::WhisperRotor::load(
        "models/whisper-tiny.en/model.safetensors",
    )?;
    let t = Instant::now();
    let enc_int8 = w.encode(&feats);
    let dt_enc_int8 = t.elapsed();
    let t = Instant::now();
    let text_int8 = w.transcribe_from_encoder(&enc_int8, &bpe, 224);
    let dt_total_int8 = dt_enc_int8 + t.elapsed();
    println!(
        "\n── INT8 (cvtepi8 + cvtepi32_ps + fmadd_ps)  encode {:.0} ms · total {:.0} ms ──",
        dt_enc_int8.as_secs_f32() * 1e3,
        dt_total_int8.as_secs_f32() * 1e3
    );
    println!("    {text_int8:?}");

    // ── Path B: re-encode to VNNI form, re-run ──
    let t_q = Instant::now();
    w.use_vnni();
    let dt_q = t_q.elapsed();
    let t = Instant::now();
    let enc_vnni = w.encode(&feats);
    let dt_enc_vnni = t.elapsed();
    let t = Instant::now();
    let text_vnni = w.transcribe_from_encoder(&enc_vnni, &bpe, 224);
    let dt_total_vnni = dt_enc_vnni + t.elapsed();
    println!(
        "\n── VNNI (VPDPBUSD i8×i8 → i32)  re-encode {:.0} ms · encode {:.0} ms · total {:.0} ms ──",
        dt_q.as_secs_f32() * 1e3,
        dt_enc_vnni.as_secs_f32() * 1e3,
        dt_total_vnni.as_secs_f32() * 1e3
    );
    println!("    {text_vnni:?}");

    println!(
        "\nEncoder speedup (VNNI vs INT8): {:.2}×",
        dt_enc_int8.as_secs_f32() / dt_enc_vnni.as_secs_f32()
    );
    println!(
        "Total inference speedup:        {:.2}×",
        dt_total_int8.as_secs_f32() / dt_total_vnni.as_secs_f32()
    );
    println!(
        "Transcripts identical:          {}",
        text_int8.trim() == text_vnni.trim()
    );
    Ok(())
}
