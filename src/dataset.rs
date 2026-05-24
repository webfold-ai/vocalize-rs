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
pub fn load_examples(manifest: &str, fe: &MelFrontend) -> Result<Vec<Example>> {
    let mut examples = Vec::new();
    for (wav, raw) in load_manifest(manifest)? {
        let signal = match read_audio_16k_mono(&wav) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("  skip {wav}: {e}");
                continue;
            }
        };
        let frames = fe.logmel(&signal);
        let text = normalize_text(&raw);
        let labels = text_to_labels(&raw);
        // CTC alignment needs at least one frame per label, plus a blank between any
        // adjacent repeated labels.
        let repeats = labels.windows(2).filter(|w| w[0] == w[1]).count();
        let min_frames = labels.len() + repeats;
        if frames.is_empty() || labels.is_empty() {
            eprintln!("  skip {wav}: empty frames or labels");
            continue;
        }
        if frames.len() < min_frames {
            eprintln!(
                "  skip {wav}: {} frames < {min_frames} needed for {} labels",
                frames.len(),
                labels.len()
            );
            continue;
        }
        examples.push(Example {
            frames,
            labels,
            text,
            source: wav,
        });
    }
    Ok(examples)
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
