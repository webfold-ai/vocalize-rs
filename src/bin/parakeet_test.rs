//! End-to-end parakeet TDT-CTC-110M CTC inference on JFK.
//!
//!   cargo run --release --bin parakeet_test -- samples/jfk.wav

use std::time::Instant;

const LOG_GUARD: f32 = 5.960_464_5e-8; // 2^-24, NeMo convention

fn main() -> anyhow::Result<()> {
    let audio = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "samples/jfk.wav".to_string());
    println!("Audio:  {audio}");

    // ── Load model + vocab ──
    let t = Instant::now();
    let model = vocalize::parakeet::Parakeet::load(
        "models/parakeet-tdt-ctc-110m/model.safetensors",
    )?;
    let vocab = vocalize::parakeet::ParakeetVocab::load(
        "models/parakeet-tdt-ctc-110m/vocab.txt",
    )?;
    println!("Loaded model + vocab in {:.0} ms.", t.elapsed().as_secs_f32() * 1e3);

    // ── Audio → 80-bin log-mel with NeMo per-feature normalisation ──
    let signal = vocalize::audio::read_audio_16k_mono(&audio)?;
    let t = Instant::now();
    let mel = compute_parakeet_mel(&signal);
    println!("Mel: [{}, {}] in {:.0} ms.", mel.len(), mel[0].len(), t.elapsed().as_secs_f32() * 1e3);

    // ── Encoder forward ──
    let t = Instant::now();
    let enc = model.encode(&mel);
    println!("Encoder: [{}, {}] in {:.0} ms.", enc.len(), enc[0].len(), t.elapsed().as_secs_f32() * 1e3);

    // ── CTC greedy decode ──
    let t = Instant::now();
    let logits = model.ctc.proj.apply(&enc);
    let tokens = vocalize::parakeet::ctc_greedy_decode(&logits, model.cfg.blank_id);
    let text = vocab.decode(&tokens);
    println!("CTC decode: {} tokens in {:.0} ms.", tokens.len(), t.elapsed().as_secs_f32() * 1e3);

    println!("\nTranscript:\n  {text:?}");
    Ok(())
}

/// 80-bin log-mel + NeMo per-feature (mean/std) normalisation across the
/// utterance. Whisper's MelFrontend already produces log-mel — we re-do the
/// log step with NeMo's `log_guard = 2^-24` and the per-feature normalisation.
fn compute_parakeet_mel(signal: &[f32]) -> Vec<Vec<f32>> {
    // Reuse the existing 80-mel front-end (n_fft=512, hop=160, win=400 — same
    // as parakeet).  We do NOT use whisper's pad-to-30s here.
    let fe = vocalize::dsp::MelFrontend::new_16k_mels(80);
    let logmel = fe.logmel(signal); // natural log; ours uses (e + 1e-10).ln()
    // Re-do the log conversion with NeMo's log_guard. logmel here is already
    // log-power; converting back to power and re-logging avoids the 1e-10 floor.
    let t = logmel.len();
    let n = logmel[0].len();
    let mut out = vec![vec![0.0f32; n]; t];
    for ti in 0..t {
        for mi in 0..n {
            let power = logmel[ti][mi].exp(); // back to power (frontend used ln + 1e-10)
            out[ti][mi] = (power + LOG_GUARD).ln();
        }
    }
    // Per-feature normalisation: subtract mean + divide by std per mel bin.
    for mi in 0..n {
        let mut sum = 0.0f32;
        for ti in 0..t {
            sum += out[ti][mi];
        }
        let mean = sum / t as f32;
        let mut var = 0.0f32;
        for ti in 0..t {
            let d = out[ti][mi] - mean;
            var += d * d;
        }
        var /= t as f32;
        let std = (var + 1e-5).sqrt();
        for ti in 0..t {
            out[ti][mi] = (out[ti][mi] - mean) / std;
        }
    }
    out
}
