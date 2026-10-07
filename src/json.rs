//! Minimal serde-free JSON helpers for the voicefold floor.
//!
//! The fold stack avoids serde; these are the two dozen lines the HTTP +
//! MCP + LLM surfaces actually need: string-field extraction from a JSON
//! body and string-only object building. Enough for OpenAI wire shapes and
//! provider responses. Numbers in the response are read where they matter
//! by the caller, never here.

/// Escape a string into a JSON string literal (without the quotes).
pub fn esc(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

/// Capture the string value of the first `"key": "value"` occurrence in
/// `body`. Returns the decoded value, or None if the first occurrence is not
/// followed by a string value.
///
/// This is deliberately naive — it scans for the literal `"key"` followed by
/// optional whitespace, `:`, optional whitespace, then a `"` string. The
/// string is captured with basic `\"` / `\\` / `\uXXXX` unescaping. Good
/// enough for the provider responses the floor parses
/// (`choices[].message.content`, streaming `delta`s); not a general parser.
pub fn get_str(body: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\"");
    let mut rest = body;
    while let Some(pos) = rest.find(&needle) {
        let after_key = &rest[pos + needle.len()..];
        rest = after_key;
        let t = skip_ws_colon(after_key);
        if !t.starts_with('"') {
            continue;
        }
        let mut val = String::new();
        let mut it = t[1..].chars();
        while let Some(c) = it.next() {
            match c {
                '"' => return Some(val),
                '\\' => match it.next() {
                    Some('n') => val.push('\n'),
                    Some('r') => val.push('\r'),
                    Some('t') => val.push('\t'),
                    Some('"') => val.push('"'),
                    Some('\\') => val.push('\\'),
                    Some('u') => {
                        let mut hex = String::new();
                        for _ in 0..4 {
                            match it.next() {
                                Some(h) => hex.push(h),
                                None => break,
                            }
                        }
                        if let Ok(u) = u32::from_str_radix(&hex, 16) {
                            if let Some(ch) = char::from_u32(u) {
                                val.push(ch);
                            }
                        }
                    }
                    _ => {}
                },
                c => val.push(c),
            }
        }
        return None;
    }
    None
}

/// Skip leading spaces/tabs, then a single `:`. Returns the remaining text
/// after the colon with its leading whitespace stripped. The stripped prefix
/// is impossible to reconstruct from a `&str` return, so callers rely on the
/// shape `"..."`; any non-string value is rejected by the caller.
fn skip_ws_colon(s: &str) -> &str {
    let t = s.trim_start_matches([' ', '\t']);
    if let Some(rest) = t.strip_prefix(':') {
        rest.trim_start_matches([' ', '\t'])
    } else {
        s
    }
}

/// Return the balanced `{…}` object value that follows the first
/// `"key":` occurrence — borrowed from `body`, no allocation. For tool-call
/// `arguments` objects and any non-string value that is an object.
pub fn obj_value<'a>(body: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("\"{key}\"");
    let pos = body.find(&needle)?;
    let after_key = &body[pos + needle.len()..];
    let t = skip_ws_colon(after_key);
    if !t.starts_with('{') {
        return None;
    }
    let mut depth = 0i32;
    let mut in_str = false;
    let mut esc = false;
    for (i, c) in t.char_indices() {
        if esc {
            esc = false;
            continue;
        }
        match c {
            '\\' if in_str => esc = true,
            '"' => in_str = !in_str,
            '{' if !in_str => depth += 1,
            '}' if !in_str => {
                depth -= 1;
                if depth == 0 {
                    return Some(&t[..=i]);
                }
            }
            _ => {}
        }
    }
    None
}

/// The string array under the first `"key":["a","b"]` occurrence. Unlike
/// `get_all_strs`, the value following the key is an array, not a string.
pub fn get_str_array(body: &str, key: &str) -> Vec<String> {
    let pat = format!("\"{key}\":[\"");
    let Some(start_g) = body.find(&pat) else {
        return Vec::new();
    };
    let start = start_g + pat.len() - 1; // at the opening `[`
    let Some(rel_end) = body[start..].find(']') else {
        return Vec::new();
    };
    let inner = &body[start..start + rel_end];
    let bytes = inner.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i] != b'"' {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        i += 1; // opening quote
        let mut val = String::new();
        let mut closed = false;
        while i < bytes.len() {
            let c = bytes[i];
            match c {
                b'"' => {
                    closed = true;
                    i += 1;
                    break;
                }
                b'\\' if i + 1 < bytes.len() => {
                    let e = bytes[i + 1];
                    match e {
                        b'n' => val.push('\n'),
                        b'r' => val.push('\r'),
                        b't' => val.push('\t'),
                        b'"' => val.push('"'),
                        b'\\' => val.push('\\'),
                        _ => {}
                    }
                    i += 2;
                }
                b if b < 0x80 => {
                    val.push(c as char);
                    i += 1;
                }
                _ => {
                    let chunk = &inner[i..];
                    if let Some(ch) = chunk.chars().next() {
                        val.push(ch);
                        i += ch.len_utf8();
                    } else {
                        i += 1;
                    }
                }
            }
        }
        out.push(val);
        if !closed {
            break;
        }
    }
    out
}

/// All `"key": "string"` values across the whole body (e.g. every `text`
/// delta in a ConverseStream envelope). Order preserved.
pub fn get_all_strs(body: &str, key: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = body;
    let mut needle_owned: Option<String> = None;
    loop {
        let needle = match &needle_owned {
            Some(n) => n.as_str(),
            None => {
                needle_owned = Some(format!("\"{key}\""));
                needle_owned.as_deref().unwrap()
            }
        };
        let Some(pos) = rest.find(needle) else { break };
        let after_key = &rest[pos + needle.len()..];
        let t = skip_ws_colon(after_key);
        if !t.starts_with('"') {
            rest = after_key;
            continue;
        }
        let bytes = t[1..].as_bytes();
        let mut val = String::new();
        let mut i = 0;
        let mut closed = false;
        while i < bytes.len() {
            let c = bytes[i];
            match c {
                b'"' => {
                    closed = true;
                    break;
                }
                b'\\' if i + 1 < bytes.len() => {
                    let e = bytes[i + 1];
                    match e {
                        b'n' => val.push('\n'),
                        b'r' => val.push('\r'),
                        b't' => val.push('\t'),
                        b'"' => val.push('"'),
                        b'\\' => val.push('\\'),
                        b'u' if i + 5 < bytes.len() => {
                            let hex = &t[i + 3..i + 7];
                            if let Ok(u) = u32::from_str_radix(hex, 16) {
                                if let Some(ch) = char::from_u32(u) {
                                    val.push(ch);
                                }
                            }
                            i += 5;
                        }
                        _ => {}
                    }
                    i += 2;
                }
                b if b < 0x80 => {
                    val.push(b as char);
                    i += 1;
                }
                _ => {
                    // multi-byte UTF-8: copy the full char
                    let s = &t[1 + i..];
                    if let Some(c) = s.chars().next() {
                        val.push(c);
                        i += c.len_utf8();
                    } else {
                        i += 1;
                    }
                }
            }
        }
        if !closed {
            break;
        }
        out.push(val);
        rest = &t[i + 1..];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_strings_and_skips_objects() {
        let body = r#"{"a":"top","b":{"a":"nested","c":"x"}}"#;
        assert_eq!(get_str(body, "a").as_deref(), Some("top"));
        // `get_str` reads string values only — object/array values are skipped.
        assert_eq!(get_str(body, "b"), None);
        assert_eq!(get_str(body, "missing"), None);
    }

    #[test]
    fn decodes_escapes() {
        let body = r#"{"t":"say \"hi\"\n\u2713"}"#;
        assert_eq!(get_str(body, "t").as_deref(), Some("say \"hi\"\n\u{2713}"));
    }

    #[test]
    fn esc_round_trip() {
        let s = "a\"b\\c\nd\te";
        let encoded = format!("{{\"k\":\"{}\"}}", esc(s));
        assert_eq!(get_str(&encoded, "k").as_deref(), Some(s));
    }

    #[test]
    fn all_strs_scans_repeats() {
        let body = r#"{"d":[{"t":"x"},{"t":"yy"},{"t":"zzz"}]}"#;
        assert_eq!(get_all_strs(body, "t"), vec!["x", "yy", "zzz"]);
    }

    #[test]
    fn str_array_scans_array_value() {
        let body = r#"{"tags":["work","two words"],"rest":"x"}"#;
        assert_eq!(get_str_array(body, "tags"), vec!["work", "two words"]);
        assert_eq!(get_str_array(body, "nope"), Vec::<String>::new());
    }
}