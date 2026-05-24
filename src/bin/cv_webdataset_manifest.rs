//! Common Voice (webdataset shards) → vocalize manifest.
//!
//! Ungated CV English mirrors ship as webdataset `.tar` shards of `<key>.flac` +
//! `<key>.json` pairs (the json has a `sentence`/`text` transcript). Extract a shard
//! (or a range-truncated prefix) with `tar xf`, then point this at the directory: it
//! pairs each json's transcript with its flac and writes our `manifest.tsv`, which
//! `bin/train --manifest` ingests directly (flac → symphonia → 16 kHz; transcripts
//! normalize to the CTC vocab).
//!
//!   cargo run --release --bin cv_webdataset_manifest -- \
//!       --dir data/cv_extract --out data/cv-en.tsv [--limit 500]

use anyhow::{Context, Result};
use std::io::Write;
use std::path::{Path, PathBuf};

fn arg(args: &[String], key: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == key).map(|w| w[1].clone())
}

fn collect(dir: &Path, ext: &str, out: &mut Vec<PathBuf>) -> Result<()> {
    for entry in std::fs::read_dir(dir).with_context(|| format!("reading {}", dir.display()))? {
        let p = entry?.path();
        if p.is_dir() {
            collect(&p, ext, out)?;
        } else if p.extension().and_then(|e| e.to_str()) == Some(ext) {
            out.push(p);
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let dir = arg(&args, "--dir").context("need --dir <extracted webdataset dir>")?;
    let out = arg(&args, "--out").context("need --out <manifest.tsv>")?;
    let limit: usize = arg(&args, "--limit")
        .and_then(|s| s.parse().ok())
        .unwrap_or(usize::MAX);

    let mut jsons = Vec::new();
    collect(Path::new(&dir), "json", &mut jsons)?;
    jsons.sort();

    let mut w = std::io::BufWriter::new(
        std::fs::File::create(&out).with_context(|| format!("creating {out}"))?,
    );
    let (mut kept, mut skipped) = (0usize, 0usize);
    for j in &jsons {
        if kept >= limit {
            break;
        }
        let flac = j.with_extension("flac");
        if !flac.is_file() {
            skipped += 1;
            continue;
        }
        let meta: serde_json::Value = match std::fs::read(j)
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
        {
            Some(v) => v,
            None => {
                skipped += 1;
                continue;
            }
        };
        let sentence = meta
            .get("sentence")
            .or_else(|| meta.get("text"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        if sentence.is_empty() {
            skipped += 1;
            continue;
        }
        writeln!(w, "{}\t{}", flac.to_string_lossy(), sentence)?;
        kept += 1;
    }
    w.flush()?;
    println!("wrote {out}: {kept} clips ({skipped} skipped) from {}", dir);
    Ok(())
}
