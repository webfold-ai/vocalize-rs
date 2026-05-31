//! Common Voice → vocalize manifest converter.
//!
//! Mozilla Common Voice ships `clips/*.mp3` plus split TSVs (`train.tsv`, `dev.tsv`,
//! `test.tsv`, `validated.tsv`) with a header row including `path` and `sentence`
//! columns. This emits our 2-column `manifest.tsv` (`<clip path>\t<transcript>`), which
//! `bin/train --manifest` ingests directly (mp3 decodes via transcode; transcripts are
//! normalized to the CTC vocab at load).
//!
//!   cargo run --release --bin cv_manifest -- \
//!       --tsv  cv/en/train.tsv \
//!       --clips cv/en/clips \
//!       --out  cv/train.manifest.tsv [--limit 5000]

use anyhow::{bail, Context, Result};
use std::io::{BufRead, BufReader, Write};
use std::path::Path;

fn arg(args: &[String], key: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == key).map(|w| w[1].clone())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let tsv = arg(&args, "--tsv").context("need --tsv <common-voice split .tsv>")?;
    let clips = arg(&args, "--clips").context("need --clips <clips dir>")?;
    let out = arg(&args, "--out").context("need --out <manifest.tsv>")?;
    let limit: usize = arg(&args, "--limit")
        .and_then(|s| s.parse().ok())
        .unwrap_or(usize::MAX);

    let f = std::fs::File::open(&tsv).with_context(|| format!("opening {tsv}"))?;
    let mut lines = BufReader::new(f).lines();

    // Header → locate the `path` and `sentence` columns by name.
    let header = lines.next().context("empty tsv")??;
    let cols: Vec<&str> = header.split('\t').collect();
    let path_i = cols
        .iter()
        .position(|c| *c == "path")
        .context("no `path` column")?;
    let sent_i = cols
        .iter()
        .position(|c| *c == "sentence")
        .context("no `sentence` column")?;

    let clips_dir = Path::new(&clips);
    if !clips_dir.is_dir() {
        bail!("clips dir {clips} is not a directory");
    }

    let mut w = std::io::BufWriter::new(
        std::fs::File::create(&out).with_context(|| format!("creating {out}"))?,
    );
    let (mut kept, mut skipped) = (0usize, 0usize);
    for line in lines {
        if kept >= limit {
            break;
        }
        let line = line?;
        let f: Vec<&str> = line.split('\t').collect();
        let (Some(p), Some(s)) = (f.get(path_i), f.get(sent_i)) else {
            skipped += 1;
            continue;
        };
        let sentence = s.trim();
        if p.is_empty() || sentence.is_empty() {
            skipped += 1;
            continue;
        }
        let clip = clips_dir.join(p);
        writeln!(w, "{}\t{}", clip.to_string_lossy(), sentence)?;
        kept += 1;
    }
    w.flush()?;
    println!("wrote {out}: {kept} clips ({skipped} rows skipped) from {tsv}");
    Ok(())
}
