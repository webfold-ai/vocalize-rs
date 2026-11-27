//! LibriSpeech → vocalize manifest converter.
//!
//! A LibriSpeech subset (e.g. `dev-clean`, `train-clean-100`) extracts to
//! `LibriSpeech/<subset>/<speaker>/<chapter>/` containing `<id>.flac` files and one
//! `<speaker>-<chapter>.trans.txt` per chapter, whose lines are `<id> TRANSCRIPT`
//! (uppercase, apostrophes, no other punctuation). This walks the tree and emits our
//! 2-column `manifest.tsv` (`<flac path>\t<transcript>`); `bin/train --manifest` reads
//! it directly (flac decodes via transcode; transcripts normalize to the CTC vocab).
//!
//!   cargo run --release --bin librispeech_manifest -- \
//!       --root data/LibriSpeech/dev-clean \
//!       --out  data/dev-clean.manifest.tsv [--limit 2000]

use anyhow::{Context, Result};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

fn arg(args: &[String], key: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == key).map(|w| w[1].clone())
}

/// Recursively collect files whose name ends with `suffix`.
fn collect(dir: &Path, suffix: &str, out: &mut Vec<PathBuf>) -> Result<()> {
    for entry in std::fs::read_dir(dir).with_context(|| format!("reading {}", dir.display()))? {
        let path = entry?.path();
        if path.is_dir() {
            collect(&path, suffix, out)?;
        } else if path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.ends_with(suffix))
        {
            out.push(path);
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let root = arg(&args, "--root").context("need --root <LibriSpeech subset dir>")?;
    let out = arg(&args, "--out").context("need --out <manifest.tsv>")?;
    let limit: usize = arg(&args, "--limit")
        .and_then(|s| s.parse().ok())
        .unwrap_or(usize::MAX);

    let mut trans_files = Vec::new();
    collect(Path::new(&root), ".trans.txt", &mut trans_files)?;
    trans_files.sort();

    let mut w = std::io::BufWriter::new(
        std::fs::File::create(&out).with_context(|| format!("creating {out}"))?,
    );
    let (mut kept, mut missing) = (0usize, 0usize);
    'outer: for tf in &trans_files {
        let dir = tf.parent().unwrap();
        for line in BufReader::new(std::fs::File::open(tf)?).lines() {
            if kept >= limit {
                break 'outer;
            }
            let line = line?;
            let Some((id, text)) = line.split_once(' ') else {
                continue;
            };
            let flac = dir.join(format!("{id}.flac"));
            if !flac.is_file() {
                missing += 1;
                continue;
            }
            writeln!(w, "{}\t{}", flac.to_string_lossy(), text.trim())?;
            kept += 1;
        }
    }
    w.flush()?;
    println!(
        "wrote {out}: {kept} clips from {} chapters ({missing} flac missing)",
        trans_files.len()
    );
    Ok(())
}
