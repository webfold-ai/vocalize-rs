//! minutes-style memory — the voicefold floor's recall layer.
//!
//! A small, dependency-free record store persisted as JSONL (one `Record`
//! per line) plus an in-memory inverted index (token → record indices) for
//! `search`. Every `put` writes a minutes-style markdown note to
//! `dir/notes/<id>.md` (frontmatter title/type with the transcript body), so
//! the same memory the conversational surface reads is also ground-truth
//! plain files an editor can diff. This is the V1 face of the platform's
//! memory; the sangdb/Lorelake content-addressed lake is the next swap-in
//! point (wired for versions + seal-to-dir when the waterfall lands its
//! egress).

use crate::json;
use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct Record {
    pub id: String,
    pub ts: String,
    pub title: String,
    pub kind: String,
    pub body: String,
    pub tags: Vec<String>,
}

impl Record {
    /// minutes-style markdown note (the file face of a memory).
    pub fn to_frontmatter(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!("# {}\n\n", self.title));
        out.push_str(&format!("type: {}\n", self.kind));
        out.push_str(&format!("timestamp: {}\n", self.ts));
        out.push_str(&format!("tags: {}\n", self.tags.join(", ")));
        out.push_str(&format!("id: {}\n\n", self.id));
        out.push_str(&self.body);
        out.push('\n');
        out
    }

    /// JSONL line (the storage face).
    fn to_line(&self) -> String {
        let tags = self
            .tags
            .iter()
            .map(|t| format!("\"{}\"", json::esc(t)))
            .collect::<Vec<_>>()
            .join(",");
        format!(
            "{{\"v\":1,\"id\":\"{}\",\"ts\":\"{}\",\"title\":\"{}\",\"kind\":\"{}\",\"tags\":[{}],\"body\":\"{}\"}}",
            json::esc(&self.id),
            json::esc(&self.ts),
            json::esc(&self.title),
            json::esc(&self.kind),
            tags,
            json::esc(&self.body)
        )
    }

    fn from_line(line: &str) -> Option<Record> {
        Some(Record {
            id: json::get_str(line, "id")?,
            ts: json::get_str(line, "ts")?,
            title: json::get_str(line, "title")?,
            kind: json::get_str(line, "kind")?,
            body: json::get_str(line, "body")?,
            tags: json::get_str_array(line, "tags"),
        })
    }
}

pub struct Memory {
    dir: PathBuf,
    records: Vec<Record>,
    /// lowercase token → record indices
    index: HashMap<String, Vec<usize>>,
    next: u64,
}

fn tokenize(s: &str) -> Vec<String> {
    s.split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(|w| w.to_ascii_lowercase())
        .collect()
}

impl Memory {
    pub fn open(dir: &Path) -> Result<Memory, std::io::Error> {
        fs::create_dir_all(dir)?;
        fs::create_dir_all(dir.join("notes"))?;
        let store = dir.join("memory.jsonl");
        let mut m = Memory {
            dir: dir.to_path_buf(),
            records: Vec::new(),
            index: HashMap::new(),
            next: 1,
        };
        if store.exists() {
            let data = fs::read(&store)?;
            for line in String::from_utf8_lossy(&data).lines() {
                if line.trim().is_empty() {
                    continue;
                }
                if let Some(r) = Record::from_line(line) {
                    m.next = m.next.max(r.id.parse::<u64>().unwrap_or(0) + 1);
                    let idx = m.records.len();
                    m.records.push(r.clone());
                    for tok in index_tokens(&r) {
                        m.index.entry(tok).or_default().push(idx);
                    }
                }
            }
        }
        Ok(m)
    }

    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    pub fn put(
        &mut self,
        title: &str,
        kind: &str,
        body: &str,
        tags: &[&str],
    ) -> std::io::Result<Record> {
        let rec = Record {
            id: self.next.to_string(),
            ts: iso_now(),
            title: title.to_string(),
            kind: kind.to_string(),
            body: body.to_string(),
            tags: tags.iter().map(|t| t.to_string()).collect(),
        };
        self.next += 1;
        let idx = self.records.len();
        let rec_clone = rec.clone();
        self.records.push(rec);
        for tok in index_tokens(&rec_clone) {
            self.index.entry(tok).or_default().push(idx);
        }
        // append
        let store = self.dir.join("memory.jsonl");
        let mut f = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&store)?;
        writeln!(f, "{}", rec_clone.to_line())?;
        f.flush()?;
        // note file (ground truth for an editor to see)
        let note = self.dir.join("notes").join(format!("{}.md", rec_clone.id));
        fs::write(&note, rec_clone.to_frontmatter())?;
        Ok(rec_clone)
    }

    /// All records whose every token appears in the query, ranked by total
    /// token hits. Whole-body search — title, kind, tags and body.
    pub fn search(&self, query: &str) -> Vec<Record> {
        let q = tokenize(query);
        if q.is_empty() {
            return Vec::new();
        }
        let mut scores: HashMap<usize, usize> = HashMap::new();
        for tok in &q {
            if let Some(hits) = self.index.get(tok) {
                for &idx in hits {
                    *scores.entry(idx).or_default() += 1;
                }
            }
        }
        let nq = q.len();
        let mut out: Vec<(usize, usize)> = scores
            .into_iter()
            .filter(|(_, n)| *n >= nq)
            .collect();
        out.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        out.into_iter().map(|(idx, _)| self.records[idx].clone()).collect()
    }

    /// Most recent `k` records, newest first.
    pub fn recent(&self, k: usize) -> Vec<Record> {
        self.records
            .iter()
            .rev()
            .take(k)
            .cloned()
            .collect()
    }

    pub fn get(&self, id: &str) -> Option<&Record> {
        self.records.iter().find(|r| r.id == id)
    }
}

fn index_tokens(r: &Record) -> Vec<String> {
    let mut toks = tokenize(&r.title);
    toks.extend(tokenize(&r.kind));
    toks.extend(tokenize(&r.body));
    toks.extend(r.tags.iter().flat_map(|t| tokenize(t)));
    toks
}

fn iso_now() -> String {
    // Reuse the same civil-date routine as the Bedrock client for a single
    // time source in the floor. Need it public there — it already is private;
    // this self-contained copy stays zero-dep and identical.
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let days = secs.div_euclid(86_400);
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    let tod = secs - days * 86_400;
    format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}Z",
        y,
        m,
        d,
        tod / 3600,
        (tod % 3600) / 60,
        tod % 60
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmpdir(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "vocalize-memory-{tag}-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&p);
        p
    }

    #[test]
    fn put_search_recent_round_trip() {
        let dir = tmpdir("roundtrip");
        let mut m = Memory::open(&dir).unwrap();
        m.put("daily standup", "meeting", "spoke about the arrakis deploy and the Sable agent", &["work", "ops"]).unwrap();
        m.put("recipe idea", "note", "arrakis chicken with lemon", &["food"]).unwrap();
        m.put("voice memos", "note", "remember to charge the fold watch", &["personal"]).unwrap();

        assert_eq!(m.len(), 3);
        assert_eq!(m.search("arrakis").len(), 2);
        let r = m.search("chicken lemon");
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].title, "recipe idea");
        assert_eq!(m.search("absent unicorn").len(), 0);
        let recent = m.recent(2);
        assert_eq!(recent.len(), 2);
        assert_eq!(recent[0].kind, "note");
        assert_eq!(recent[0].body, "remember to charge the fold watch");

        // reopen from disk
        let m2 = Memory::open(&dir).unwrap();
        assert_eq!(m2.len(), 3);
        assert_eq!(m2.search("charge fold").len(), 1);
        assert!(dir.join("notes").join("1.md").exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn frontmatter_shape() {
        let rec = Record {
            id: "7".into(),
            ts: "2026-08-15T10:00:00Z".into(),
            title: "t".into(),
            kind: "note".into(),
            body: "body text".into(),
            tags: vec!["a".into(), "b".into()],
        };
        let md = rec.to_frontmatter();
        assert!(md.contains("# t\n"));
        assert!(md.starts_with("# t\n\ntype: note\n"));
        assert!(md.contains("tags: a, b\n"));
        assert!(md.ends_with("body text\n"));
    }

    #[test]
    fn line_round_trip() {
        let rec = Record {
            id: "1".into(),
            ts: "2026-08-15T10:00:00Z".into(),
            title: "say \"hi\" & done".into(),
            kind: "note".into(),
            body: "multi\nline\ttab".into(),
            tags: vec!["x".into(), "two words".into()],
        };
        let line = rec.to_line();
        let back = Record::from_line(&line).unwrap();
        assert_eq!(back.id, rec.id);
        assert_eq!(back.ts, rec.ts);
        assert_eq!(back.title, rec.title);
        assert_eq!(back.body, rec.body);
        assert_eq!(back.tags, rec.tags);
    }
}