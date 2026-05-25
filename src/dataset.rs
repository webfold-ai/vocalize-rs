//! Training-data ingestion for the **custom** acoustic model: real `(audio, text)`
//! pairs → log-mel frames + CTC label ids, through the project's own `dsp` frontend.
//! No Whisper, no external runtime — this is what feeds `bin/train`.
//!
//! Manifest format: UTF-8 lines of `relative/or/abs/clip.wav <TAB> transcript`.
//! Blank lines and `#` comments are skipped. Relative paths resolve against the
//! manifest's directory. Transcripts are normalized to the CTC vocab (lowercase
//! `a–z`, space, apostrophe — casing/punctuation are an application-layer concern,
//! restored later by `commands`).

use crate::audio::read_audio_16k_mono;
use crate::decode::char_to_idx;
use crate::dsp::MelFrontend;
use anyhow::{Context, Result};
use std::path::Path;

/// One training example: log-mel frames `T x n_mels` and CTC labels (ids in `1..VOCAB`).
pub struct Example {
    pub frames: Vec<Vec<f32>>,
    pub labels: Vec<usize>,
    pub text: String,
    pub source: String,
}

/// Normalize transcript text to the model's vocab: lowercase, keep only `a–z`,
/// apostrophe, and single spaces between words.
pub fn normalize_text(s: &str) -> String {
    s.to_lowercase()
        .split_whitespace()
        .map(|w| {
            w.chars()
                .filter(|c| c.is_ascii_lowercase() || *c == '\'')
                .collect::<String>()
        })
        .filter(|w| !w.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

/// Normalized text → CTC label ids (blank-free, `1..VOCAB`).
pub fn text_to_labels(s: &str) -> Vec<usize> {
    normalize_text(s).chars().filter_map(char_to_idx).collect()
}

/// Parse a manifest into `(resolved_wav_path, raw_text)` pairs.
pub fn load_manifest(path: &str) -> Result<Vec<(String, String)>> {
    let content =
        std::fs::read_to_string(path).with_context(|| format!("reading manifest {path}"))?;
    let base = Path::new(path).parent();
    let mut out = Vec::new();
    for (n, line) in content.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (p, text) = line
            .split_once('\t')
            .with_context(|| format!("{path}:{}: expected `<path>\\t<text>`", n + 1))?;
        let wav = match (base, Path::new(p).is_absolute()) {
            (Some(dir), false) => dir.join(p).to_string_lossy().into_owned(),
            _ => p.to_string(),
        };
        out.push((wav, text.to_string()));
    }
    Ok(out)
}

/// Load every clip in a manifest into log-mel frames + labels through `fe`.
/// Skips (with a warning) clips that fail to load, are empty, or are too short to
/// emit their label sequence under CTC (need `T ≥ labels + repeats`).
/// Load + featurize a manifest into examples. Decode + log-mel is per-clip independent, so
/// it runs **in parallel across cores** (rayon): the load is CPU-bound FLAC-decode + FFT
/// regardless of CUDA (there is no GPU FLAC decoder, and decode dominates the FFT), so this
/// is the right speedup in both GPU and CPU-only environments. `logmel` builds its own FFT
/// planner per call, so the shared `&MelFrontend` is used safely across threads, and
/// `par_iter().collect()` preserves manifest order (deterministic result).
pub fn load_examples(manifest: &str, fe: &MelFrontend) -> Result<Vec<Example>> {
    use rayon::prelude::*;
    let entries = load_manifest(manifest)?;
    let examples: Vec<Example> = entries
        .par_iter()
        .filter_map(|(wav, raw)| {
            let signal = match read_audio_16k_mono(wav) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("  skip {wav}: {e}");
                    return None;
                }
            };
            let frames = fe.logmel(&signal);
            let labels = text_to_labels(raw);
            // CTC needs ≥ one frame per label, plus a blank between adjacent repeats.
            let repeats = labels.windows(2).filter(|w| w[0] == w[1]).count();
            let min_frames = labels.len() + repeats;
            if frames.is_empty() || labels.is_empty() || frames.len() < min_frames {
                return None;
            }
            Some(Example {
                frames,
                labels,
                text: normalize_text(raw),
                source: wav.clone(),
            })
        })
        .collect();
    Ok(examples)
}

/// Global per-channel CMVN stats over every frame in `examples`: `(mean, inv_std)`.
pub fn compute_cmvn(examples: &[Example], n_mels: usize) -> (Vec<f32>, Vec<f32>) {
    let (mut sum, mut sq) = (vec![0f64; n_mels], vec![0f64; n_mels]);
    let mut count = 0u64;
    for e in examples {
        for f in &e.frames {
            for m in 0..n_mels {
                sum[m] += f[m] as f64;
                sq[m] += (f[m] as f64) * (f[m] as f64);
            }
            count += 1;
        }
    }
    let n = count.max(1) as f64;
    let mut mean = vec![0f32; n_mels];
    let mut inv_std = vec![1f32; n_mels];
    for m in 0..n_mels {
        let mu = sum[m] / n;
        let var = (sq[m] / n - mu * mu).max(1e-8);
        mean[m] = mu as f32;
        inv_std[m] = (1.0 / var.sqrt()) as f32;
    }
    (mean, inv_std)
}

/// Normalize every frame in place: `(x - mean) * inv_std` per channel.
pub fn apply_cmvn(examples: &mut [Example], mean: &[f32], inv_std: &[f32]) {
    for e in examples.iter_mut() {
        for f in e.frames.iter_mut() {
            for m in 0..f.len() {
                f[m] = (f[m] - mean[m]) * inv_std[m];
            }
        }
    }
}

/// Persist CMVN stats next to a checkpoint (JSON sidecar, e.g. `model.safetensors.norm`).
pub fn save_cmvn(path: &str, mean: &[f32], inv_std: &[f32]) -> Result<()> {
    let v = serde_json::json!({ "mean": mean, "inv_std": inv_std });
    std::fs::write(path, serde_json::to_vec_pretty(&v)?)
        .with_context(|| format!("writing {path}"))?;
    Ok(())
}

/// Load CMVN stats written by [`save_cmvn`]; `None` if the file is absent/invalid.
pub fn load_cmvn(path: &str) -> Option<(Vec<f32>, Vec<f32>)> {
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(path).ok()?).ok()?;
    let col = |k: &str| -> Option<Vec<f32>> {
        Some(
            v.get(k)?
                .as_array()?
                .iter()
                .filter_map(|x| x.as_f64().map(|f| f as f32))
                .collect(),
        )
    };
    Some((col("mean")?, col("inv_std")?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_strips_to_vocab() {
        assert_eq!(normalize_text("Hello, World!"), "hello world");
        assert_eq!(normalize_text("  it's   GREAT  "), "it's great");
        assert_eq!(normalize_text("Plan B (2026)"), "plan b");
    }

    #[test]
    fn labels_are_blank_free_and_in_range() {
        let ids = text_to_labels("a cat's hat");
        assert!(ids.iter().all(|&i| (1..crate::model::VOCAB).contains(&i)));
        // round-trips through the decoder's char map
        let back: String = ids
            .iter()
            .filter_map(|&i| crate::decode::idx_to_char(i))
            .collect();
        assert_eq!(back, "a cat's hat");
    }
}
