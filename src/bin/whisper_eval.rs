//! Reference baseline: Whisper tiny.en CER on a manifest — the comparison point for the
//! custom from-scratch model. Loads Whisper once, transcribes each clip, and reports mean
//! character error rate against the (normalized) reference, on the same held-out set the
//! trainer evaluates. CPU, pure Rust (candle).
//!
//!   cargo run --release --bin whisper_eval -- data/res_eval.tsv
//!   WHISPER_DIR=models/whisper-tiny.en cargo run --release --bin whisper_eval -- <manifest>

use anyhow::Result;
use vocalize::audio::read_audio_16k_mono;
use vocalize::dataset::{load_manifest, normalize_text};
use vocalize::whisper::Whisper;

/// Char-level edit distance / reference length (same metric as the trainer's `cer`).
fn cer(reference: &str, hyp: &str) -> f32 {
    let r: Vec<char> = reference.chars().collect();
    let h: Vec<char> = hyp.chars().collect();
    if r.is_empty() {
        return if h.is_empty() { 0.0 } else { 1.0 };
    }
    let mut prev: Vec<usize> = (0..=h.len()).collect();
    let mut cur = vec![0usize; h.len() + 1];
    for (i, rc) in r.iter().enumerate() {
        cur[0] = i + 1;
        for (j, hc) in h.iter().enumerate() {
            let sub = prev[j] + usize::from(rc != hc);
            cur[j + 1] = sub.min(prev[j + 1] + 1).min(cur[j] + 1);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[h.len()] as f32 / r.len() as f32
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let manifest = args
        .iter()
        .skip(1)
        .find(|a| !a.starts_with("--"))
        .cloned()
        .unwrap_or_else(|| "data/res_eval.tsv".to_string());
    let dir = std::env::var("WHISPER_DIR").unwrap_or_else(|_| "models/whisper-tiny.en".to_string());

    let mut w = Whisper::load(&dir)?;
    let clips = load_manifest(&manifest)?;
    println!("Whisper tiny.en baseline on {manifest}: {} clips", clips.len());

    let (mut total, mut n) = (0f32, 0usize);
    for (i, (path, text)) in clips.iter().enumerate() {
        let pcm = match read_audio_16k_mono(path) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("  skip {path}: {e}");
                continue;
            }
        };
        let hyp = w.transcribe(&pcm)?;
        let (r, h) = (normalize_text(text), normalize_text(&hyp));
        let c = cer(&r, &h);
        total += c;
        n += 1;
        if i < 3 {
            println!("  ref: {r:?}\n  hyp: {h:?}  (CER {:.0}%)", c * 100.0);
        }
    }
    println!(
        "\nWhisper tiny.en: mean CER {:.1}% over {n} clips",
        100.0 * total / n.max(1) as f32
    );
    Ok(())
}
