//! Whisper's byte-level BPE — **decoder only**.
//!
//! Whisper uses GPT-2's byte-level BPE tokenizer.  Each token's string form lives in
//! a `printable Unicode` space where bytes that aren't already printable ASCII get
//! mapped to U+0100..U+0143 (and ' ' is mapped to 'Ġ' = U+0120).  To detokenise we
//! reverse that mapping per character, gather the raw bytes, and UTF-8 decode the
//! buffer.
//!
//! We don't need the `merges` table or any encoder logic — model inference produces
//! token ids; we just need to render them as text.  Loading the 2.4 MB
//! `tokenizer.json` once at startup costs ~30 ms; per-token decode is O(token-len)
//! lookup + a small per-char map.

use anyhow::{anyhow, Context, Result};
use serde_json::Value;

/// Whisper BPE detokenizer.
pub struct WhisperBpe {
    /// `vocab[id] = token_string` in the byte-level Unicode space (with 'Ġ' etc).
    /// Sized to cover both the base 50 257 vocab and the 1 608 special/added
    /// tokens that follow.  Holes (unused ids, if any) hold the empty string.
    vocab: Vec<String>,
    /// Mapping `byte-level Unicode codepoint → raw byte`.  Inverse of GPT-2's
    /// `bytes_to_unicode()`.  Indexed by char (u32) over the relevant range.
    byte_decoder: std::collections::HashMap<char, u8>,
    /// Token ids that should not appear in the decoded text (start-of-transcript,
    /// language tags, end-of-text, no-timestamps, etc.).  We strip them before
    /// detokenising — most callers already drop them, but defence-in-depth.
    special_ids: std::collections::HashSet<u32>,
}

impl WhisperBpe {
    /// Load whisper's `tokenizer.json`.  Builds the id → string table from `model.vocab`
    /// plus `added_tokens`, and constructs the byte-level escape inversion map.
    pub fn load(path: &str) -> Result<Self> {
        let raw = std::fs::read_to_string(path).with_context(|| format!("read {path}"))?;
        let v: Value = serde_json::from_str(&raw).with_context(|| format!("parse {path}"))?;

        // ── id → token string ──
        // `model.vocab` is `{ token_string: id }` for the base 50 257 entries.
        // `added_tokens` is an array of `{ "id": …, "content": "<|special|>" , … }`
        // for the 1 608 specials (whisper-tiny.en's full ID range is 0..51 865).
        let base = v
            .get("model")
            .and_then(|m| m.get("vocab"))
            .and_then(|x| x.as_object())
            .ok_or_else(|| anyhow!("tokenizer.json: missing model.vocab"))?;
        let added = v
            .get("added_tokens")
            .and_then(|x| x.as_array())
            .ok_or_else(|| anyhow!("tokenizer.json: missing added_tokens"))?;

        // Pre-size the vocab table.  Whisper's largest id is the last added token.
        let mut max_id: usize = 0;
        for (_, id) in base.iter() {
            let id = id.as_u64().unwrap_or(0) as usize;
            if id > max_id {
                max_id = id;
            }
        }
        for item in added.iter() {
            if let Some(id) = item.get("id").and_then(|x| x.as_u64()) {
                if id as usize > max_id {
                    max_id = id as usize;
                }
            }
        }
        let mut vocab = vec![String::new(); max_id + 1];

        for (tok, id) in base.iter() {
            let id = id.as_u64().unwrap() as usize;
            vocab[id] = tok.clone();
        }
        let mut special_ids = std::collections::HashSet::new();
        for item in added.iter() {
            let id = item.get("id").and_then(|x| x.as_u64()).unwrap() as u32;
            let content = item
                .get("content")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_string();
            let is_special = item
                .get("special")
                .and_then(|x| x.as_bool())
                .unwrap_or(false);
            vocab[id as usize] = content;
            if is_special {
                special_ids.insert(id);
            }
        }

        Ok(Self {
            vocab,
            byte_decoder: build_byte_decoder(),
            special_ids,
        })
    }

    /// Detokenise a token-id stream to UTF-8 text.  Special tokens (SOT, EOT,
    /// language tags, NO_TIMESTAMPS, …) are skipped — they're metadata, not
    /// transcript.
    pub fn decode(&self, tokens: &[u32]) -> String {
        // Gather raw bytes from each token's byte-level Unicode form.
        let mut bytes = Vec::with_capacity(tokens.len() * 4);
        for &tok in tokens {
            if self.special_ids.contains(&tok) {
                continue;
            }
            let Some(s) = self.vocab.get(tok as usize) else { continue };
            if s.is_empty() {
                continue;
            }
            for c in s.chars() {
                match self.byte_decoder.get(&c) {
                    Some(&b) => bytes.push(b),
                    // Char not in the byte-level table — fall back to direct UTF-8
                    // (shouldn't happen for HF-formatted vocab, but it's a soft
                    // failure: produce something rather than panic).
                    None => {
                        let mut buf = [0u8; 4];
                        bytes.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
                    }
                }
            }
        }
        // Whisper-decoded transcripts are valid UTF-8 (English BPE); lossy is a
        // safety net for any boundary-spanning oddity.
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

/// Build GPT-2's `bytes_to_unicode()` then invert it: `char → byte`.
///
/// The forward direction: bytes that ARE printable in Latin-1
/// (`'!'..='~'`, `'¡'..='¬'`, `'®'..='ÿ'`) map to themselves.  The remaining
/// bytes (`0x00..0x20`, `0x7F..0xA0`, `0xAD`) get pushed past U+00FF, one per
/// byte, into U+0100..U+0143 — that's how the byte-level vocab embeds raw
/// bytes (newline, tab, the leading space marker 'Ġ', etc.) into printable
/// Unicode the BPE merger can operate on as text.
fn build_byte_decoder() -> std::collections::HashMap<char, u8> {
    let printable: Vec<u8> = (b'!'..=b'~').collect::<Vec<_>>()
        .into_iter()
        .chain(0xA1u8..=0xACu8)
        .chain(0xAEu8..=0xFFu8)
        .collect();
    let mut bs: Vec<u8> = printable.clone();
    let mut cs: Vec<u32> = printable.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut decoder = std::collections::HashMap::with_capacity(256);
    for (b, c) in bs.iter().zip(cs.iter()) {
        decoder.insert(char::from_u32(*c).expect("valid codepoint"), *b);
    }
    decoder
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Round-trip a known whisper transcript through detokenisation.  The token
    /// stream is the one the decoder generated on JFK end-to-end
    /// (commit `adc3cf2`); detokenising it should yield JFK's speech in plain
    /// English text.
    #[test]
    fn jfk_tokens_detokenise_to_speech() {
        let path = "models/whisper-tiny.en/tokenizer.json";
        if !std::path::Path::new(path).exists() {
            eprintln!("skipped: {path} not present");
            return;
        }
        let bpe = WhisperBpe::load(path).expect("load tokenizer");
        let jfk_tokens: Vec<u32> = vec![
            843, 523, 616, 5891, 3399, 1265, 407, 644, 534, 1499, 460, 466, 329, 345,
            11, 1265, 644, 345, 460, 466, 329, 534, 1499, 13,
        ];
        let text = bpe.decode(&jfk_tokens);
        eprintln!("decoded: {text:?}");
        // The classic JFK line.  Tiny.en's known quirk drops the second "not",
        // so we check for the stem that's stable across whisper variants.
        let lower = text.to_lowercase();
        assert!(lower.contains("fellow americans"), "missing 'fellow americans' in {text:?}");
        assert!(lower.contains("country can do for you"), "missing JFK fragment in {text:?}");
    }

    /// Defence-in-depth: special tokens dropped from output.
    #[test]
    fn special_tokens_are_dropped() {
        let path = "models/whisper-tiny.en/tokenizer.json";
        if !std::path::Path::new(path).exists() {
            eprintln!("skipped: {path} not present");
            return;
        }
        let bpe = WhisperBpe::load(path).expect("load tokenizer");
        let with_special: Vec<u32> = vec![
            50257,                                  // <|startoftranscript|>
            50362,                                  // <|notimestamps|>
            843, 523, 616, 5891, 3399,              // " And so my fellow Americans"
            50256,                                  // <|endoftext|>
        ];
        let text = bpe.decode(&with_special);
        assert!(!text.contains("<|"), "special tag leaked: {text:?}");
        assert!(text.to_lowercase().contains("fellow americans"), "{text:?}");
    }
}
