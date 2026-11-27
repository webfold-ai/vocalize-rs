//! Provider-agnostic LLM client — the voicefold conversation face.
//!
//! The chat-first leg of the voice loop, on the same `hashtrinity::sync`
//! HTTP/TLS transport as the fold's S3 sync path — no SDK, no `reqwest`,
//! no secret material kept beyond the process env.
//!
//! One `Provider` per deployment, chosen from env; the client itself speaks
//! only the OpenAI `chat/completions` wire shape, so every preset is a
//! different `base_url` + `api_key` + `model`, nothing else:
//!
//! | `VOCALIZE_LLM_PROVIDER` | Endpoint | Key |
//! |---|---|---|
//! | `local` (default) | `VOCALIZE_LLM_BASE_URL` (default `http://127.0.0.1:8080` — the fold's own OpenAI-compatible `servefold`) | — |
//! | `kimi` | `https://api.moonshot.ai` (Kimi K3) | `VOCALIZE_LLM_API_KEY` / `MOONSHOT_API_KEY` |
//! | `zai` | `https://api.z.ai` (Z AI) | `VOCALIZE_LLM_API_KEY` |
//! | `minimax` | `https://api.minimax.io` (MiniMax) | `VOCALIZE_LLM_API_KEY` / `MINIMAX_API_KEY` |
//! | anything else | `VOCALIZE_LLM_BASE_URL` (required) + `VOCALIZE_LLM_CHAT_PATH` | `VOCALIZE_LLM_API_KEY` |
//!
//! `VOCALIZE_LLM_MODEL` fills the request model. The fold does not invent a
//! model id for the three hosted presets (their catalogues change); if you
//! set `VOCALIZE_LLM_PROVIDER` to one of them without `VOCALIZE_LLM_MODEL`,
//! construction refuses loudly rather than ship a guessed id.
//!
//! Surfaces:
//!
//! - `chat` — one non-streaming turn, returns the assistant text.
//! - `chat_stream` — SSE deltas (`data:` frames), re-emitted by `serve.rs`
//!   unchanged to the browser/phone.
//! - `speech` — TTS passthrough to `<base>/v1/audio/speech`. Intentionally
//!   same-shape so a self-hosted fold TTS or any OpenAI-compatible TTS
//!   endpoint drops in (`VOCALIZE_TTS_BASE_URL` / `VOCALIZE_TTS_MODEL`).

use anyhow::{anyhow, Context, Result};
use hashtrinity::sync::http;

/// One conversation message (role + plain text).
#[derive(Debug, Clone)]
pub struct Msg {
    pub role: String,
    pub content: String,
}

/// One provider configuration, resolved from env at boot.
#[derive(Debug, Clone)]
pub struct Provider {
    pub name: String,
    pub base_url: String,
    pub chat_path: String,
    pub model: String,
    pub api_key: Option<String>,
}

/// Preset table: (canonical base, chat path, fallback key env). `local`'s
/// base is the env default and filled at resolution time.
fn preset(name: &str) -> (&'static str, &'static str, Option<&'static str>) {
    match name {
        "kimi" => ("https://api.moonshot.ai", "v1/chat/completions", Some("MOONSHOT_API_KEY")),
        "minimax" => ("https://api.minimax.io", "v1/chat/completions", Some("MINIMAX_API_KEY")),
        "zai" => ("https://api.z.ai", "v1/chat/completions", None),
        // local + anything else: base/path from env, defaults for local.
        _ => ("", "v1/chat/completions", None),
    }
}

fn chat_wants_env() -> bool {
    [
        "VOCALIZE_LLM_PROVIDER",
        "VOCALIZE_LLM_BASE_URL",
        "VOCALIZE_LLM_API_KEY",
        "VOCALIZE_LLM_MODEL",
    ]
    .iter()
    .any(|k| std::env::var(k).is_ok())
}

/// Provider from env. `name == "custom"` (or any unknown name) requires
/// `VOCALIZE_LLM_BASE_URL`.
pub fn provider_from_env() -> Result<Provider> {
    let name = std::env::var("VOCALIZE_LLM_PROVIDER").unwrap_or_else(|_| "local".to_string());
    let (preset_base, preset_path, alt_key_env) = preset(&name);
    let api_key = std::env::var("VOCALIZE_LLM_API_KEY")
        .ok()
        .or_else(|| std::env::var(alt_key_env.unwrap_or("")).ok())
        .or_else(|| std::env::var("MINIMAX_API_KEY").ok());
    let base_url = match preset_base {
        "" => std::env::var("VOCALIZE_LLM_BASE_URL")
            .unwrap_or_else(|_| "http://127.0.0.1:8080".to_string()),
        base => base.to_string(),
    };
    if preset_base.is_empty() && std::env::var("VOCALIZE_LLM_BASE_URL").is_err() && name != "local" {
        return Err(anyhow!(
            "VOCALIZE_LLM_BASE_URL is required for VOCALIZE_LLM_PROVIDER={name}"
        ));
    }
    let model = match &name[..] {
        "kimi" | "minimax" | "zai" => std::env::var("VOCALIZE_LLM_MODEL").map_err(|_| {
            anyhow!(
                "VOCALIZE_LLM_MODEL is required for VOCALIZE_LLM_PROVIDER={name} \
                 (the fold refuses to guess a hosted model id)"
            )
        })?,
        _ => std::env::var("VOCALIZE_LLM_MODEL").unwrap_or_else(|_| "modelfold".to_string()),
    };
    let chat_path = std::env::var("VOCALIZE_LLM_CHAT_PATH")
        .unwrap_or_else(|_| preset_path.to_string());
    Ok(Provider {
        name,
        base_url,
        chat_path,
        model,
        api_key,
    })
}

/// The OpenAI-compatible client. `dest` is derived once from `base_url`.
#[derive(Debug, Clone)]
pub struct LlmClient {
    pub provider: Provider,
    dest: (String, u16, String, bool), // (host, port, path-prefix, tls)
}

impl LlmClient {
    pub fn new(provider: Provider) -> Result<LlmClient> {
        let dest = base_parts(&provider.base_url)?;
        Ok(LlmClient { provider, dest })
    }

    /// Chat client from env — `None` when no chat env is set at all (the
    /// clean 503 path for an unconfigured boot).
    pub fn chat_from_env() -> Option<LlmClient> {
        if !chat_wants_env() {
            return None;
        }
        Self::new(provider_from_env().ok()?).ok()
    }

    /// TTS passthrough client: endpoint is `VOCALIZE_TTS_BASE_URL`, falling
    /// back to the chat base when chat is configured. `VOCALIZE_TTS_MODEL`
    /// is the model default; `VOCALIZE_TTS_API_KEY` over the chat key.
    pub fn tts_from_env() -> Option<LlmClient> {
        if !chat_wants_env() && std::env::var("VOCALIZE_TTS_BASE_URL").is_err() {
            return None;
        }
        let base_url = std::env::var("VOCALIZE_TTS_BASE_URL")
            .ok()
            .or_else(|| provider_from_env().ok().map(|p| p.base_url))?;
        let api_key = std::env::var("VOCALIZE_TTS_API_KEY")
            .or_else(|_| std::env::var("VOCALIZE_LLM_API_KEY"))
            .ok();
        let provider = Provider {
            name: "tts".to_string(),
            base_url,
            chat_path: "v1/chat/completions".to_string(),
            model: std::env::var("VOCALIZE_TTS_MODEL").unwrap_or_default(),
            api_key,
        };
        Self::new(provider).ok()
    }

    pub fn host(&self) -> &str {
        &self.dest.0
    }

    fn post_json(&self, path: &str, body: &str, stream: bool) -> Result<(u16, Vec<u8>)> {
        let (host, port, prefix, tls) = &self.dest;
        let p = match prefix.as_str() {
            "" => path.to_string(),
            pre => format!("{}/{}", pre.trim_end_matches('/'), path),
        };
        let headers = request_headers(host, self.provider.api_key.as_deref(), stream);
        let resp = http::request(host, *port, "POST", &p, &headers, body.as_bytes(), *tls)
            .with_context(|| format!("llm connect {} {p}", self.dest.0))?;
        Ok((resp.status, resp.body))
    }

    /// The request body — plain OpenAI `chat/completions`.
    fn chat_body(model: &str, system: &[Msg], messages: &[Msg], stream: bool) -> String {
        let mut out = String::with_capacity(256);
        out.push('{');
        out.push_str(&format!("{{\"model\":\"{}\",", crate::json::esc(model)));
        out.push_str("\"messages\":[");
        for (i, m) in system.iter().chain(messages).enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&format!(
                "{{\"role\":\"{}\",\"content\":\"{}\"}}",
                crate::json::esc(&m.role),
                crate::json::esc(&m.content)
            ));
        }
        out.push_str("]");
        if stream {
            out.push_str(",\"stream\":true");
        }
        out.push('}');
        out
    }

    /// One non-streaming turn. Returns the assistant text.
    pub fn chat(&self, model: &str, system: &[Msg], messages: &[Msg]) -> Result<String> {
        let body = Self::chat_body(model, system, messages, false);
        let (status, resp) = self.post_json(&self.provider.chat_path, &body, false)?;
        ensure_ok(&self.provider.name, status, &resp)?;
        let text = String::from_utf8(resp).context("chat response not UTF-8")?;
        assistant_text(&text)
    }

    /// Streaming turn: every text delta, in order (buffered today; the SSE
    /// frames are re-emitted by `serve.rs` unchanged).
    pub fn chat_stream(&self, model: &str, system: &[Msg], messages: &[Msg]) -> Result<Vec<String>> {
        let body = Self::chat_body(model, system, messages, true);
        let (status, resp) = self.post_json(&self.provider.chat_path, &body, true)?;
        if status != 200 {
            let snippet = String::from_utf8_lossy(&resp).to_string();
            return Err(anyhow!("chat_stream HTTP {status}: {snippet}"));
        }
        let text = String::from_utf8(resp).context("chat_stream response not UTF-8")?;
        let deltas = sse_deltas(&text);
        if deltas.is_empty() {
            return Err(anyhow!(
                "chat_stream returned no deltas (is {} a streaming endpoint?)",
                self.provider.name
            ));
        }
        Ok(deltas)
    }

    /// TTS passthrough: `<base>/v1/audio/speech`, OpenAI request shape. The
    /// `text` alias rides along for local fold TTS endpoints that expect it.
    pub fn speech(&self, model: &str, voice: &str, text: &str) -> Result<Vec<u8>> {
        if model.is_empty() {
            return Err(anyhow!(
                "no TTS model (set VOCALIZE_TTS_MODEL or send `model`)"
            ));
        }
        let body = format!(
            "{{\"model\":\"{}\",\"input\":\"{}\",\"text\":\"{}\",\"voice\":\"{}\",\"response_format\":\"mp3\"}}",
            crate::json::esc(model),
            crate::json::esc(text),
            crate::json::esc(text),
            crate::json::esc(voice)
        );
        let (status, resp) = self.post_json("v1/audio/speech", &body, false)?;
        if status != 200 {
            let snippet = String::from_utf8_lossy(&resp).to_string();
            return Err(anyhow!("TTS HTTP {status}: {snippet}"));
        }
        Ok(resp)
    }
}

/// Pull the assistant text from a `chat.completion` response. Tries `content`,
/// then `text`, then `reply` — the field names the fold has seen across
/// OpenAI-compatible endpoints. Inline reasoning output (`<think>…` /
/// Nemotron-style `…</think>`) is stripped to the visible answer.
fn assistant_text(body: &str) -> Result<String> {
    for key in ["content", "text", "reply"] {
        if let Some(t) = crate::json::get_str(body, key) {
            return Ok(strip_thinking(&t).1);
        }
    }
    let snippet: String = body.chars().take(300).collect();
    Err(anyhow!("chat response without a text field: {snippet}"))
}

/// Split a reply into (thinking, cleaned). Inline <think / <thinking
/// blocks closed by ` response`, and a stray ` response` close tag without
/// an opener (the Nemotron shape FluidVoice's dictation path tolerates) all
/// become thinking; the visible answer, trimmed, is everything else.
/// Deliberately borrows the shapes FluidVoice's dictation path targets - the
/// reasoning fields (reasoning_content / reasoning / thought) are handled at
/// the SSE layer (they never reach strip_thinking as content).
/// the reasoning fields (`reasoning_content` / `reasoning` / `thought`) are
/// handled at the SSE layer (they never reach `strip_thinking` as content).
pub fn strip_thinking(text: &str) -> (String, String) {
    let mut st = ThinkStripper::default();
    let mut emit = Vec::new();
    st.push(text, &mut emit);
    st.finish(&mut emit);
    (st.thinking, emit.concat().trim().to_string())
}

/// Every visible-content delta across `data:` frames, with inline reasoning
/// stripped chunk-safely. `[DONE]` stops the scan; `reasoning_content`-only
/// frames contribute nothing.
fn sse_deltas(body: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut st = ThinkStripper::default();
    for line in body.lines() {
        let data = match line.trim().strip_prefix("data:") {
            Some(d) => d.trim(),
            None => continue,
        };
        if data == "[DONE]" {
            break;
        }
        if data.is_empty() {
            continue;
        }
        let delta = crate::json::get_str(data, "content")
            .or_else(|| crate::json::get_str(data, "text"))
            .unwrap_or_default();
        if !delta.is_empty() {
            st.push(&delta, &mut out);
        }
    }
    st.finish(&mut out);
    out
}

/// A streaming think-tag stripper. Holds back partial `<think…` / `</think…`
/// fragments so a tag spanning two SSE deltas does not leak into the answer.
struct ThinkStripper {
    /// Unconsumed tail — at most a partially-opened tag.
    pending: String,
    /// Inside a think block.
    in_think: bool,
    /// Accumulated visible text since the last emit.
    out: String,
    /// Everything absorbed by think blocks, in order.
    thinking: String,
}

impl Default for ThinkStripper {
    fn default() -> Self {
        ThinkStripper {
            pending: String::new(),
            in_think: false,
            out: String::new(),
            thinking: String::new(),
        }
    }
}

impl ThinkStripper {
    /// Feed one stream chunk; any complete visible text is appended to `emit`.
    fn push(&mut self, s: &str, emit: &mut Vec<String>) {
        let mut combined = std::mem::take(&mut self.pending);
        combined.push_str(s);
        let n = combined.len();
        let bytes = combined.as_bytes();
        let mut plain_from = 0usize;
        let mut i = 0usize;
        while i < n {
            if bytes[i] != b'<' {
                i += 1;
                continue;
            }
            match probe_tag(&combined[i..]) {
                Probe::NotATag => i += 1,
                Probe::Partial => {
                    // Tag may still close in a later chunk — hold the tail.
                    self.pending = combined[i..].to_string();
                    plain_from = i;
                    i = n;
                }
                Probe::Open { end } => {
                    self.flush_plain(&combined[plain_from..i]);
                    self.in_think = true;
                    plain_from = i + end;
                    i = i + end;
                }
                Probe::Close { end } => {
                    self.flush_plain(&combined[plain_from..i]);
                    if !self.in_think {
                        // Orphan close (Nemotron): the answer reconstructed
                        // before it was reasoning, not content.
                        if !self.out.is_empty() {
                            if self.thinking.is_empty() {
                                self.thinking = std::mem::take(&mut self.out);
                            } else {
                                self.thinking.push_str(&self.out);
                                self.out.clear();
                            }
                        }
                    }
                    self.in_think = false;
                    plain_from = i + end;
                    i = i + end;
                }
            }
        }
        if self.pending.is_empty() {
            self.flush_plain(&combined[plain_from..]);
        }
        if !self.out.is_empty() {
            emit.push(std::mem::take(&mut self.out));
        }
    }

    /// Last chunk seen — flush a trailing partial tag to whichever side it
    /// belongs to, then emit any remaining visible text.
    fn finish(&mut self, emit: &mut Vec<String>) {
        if !self.pending.is_empty() {
            self.flush_plain(&std::mem::take(&mut self.pending));
        }
        if !self.out.is_empty() {
            emit.push(std::mem::take(&mut self.out));
        }
    }

    fn flush_plain(&mut self, plain: &str) {
        if plain.is_empty() {
            return;
        }
        if self.in_think {
            self.thinking.push_str(plain);
        } else {
            self.out.push_str(plain);
        }
    }
}

/// What `s` (which starts at a `<`) contains. `end` is one past the closing
/// `>`; `Partial` means the tag may complete once more bytes arrive.
enum Probe {
    NotATag,
    Open { end: usize },
    Close { end: usize },
    Partial,
}

fn probe_tag(s: &str) -> Probe {
    let (word_at, open) = if s.starts_with("</") {
        (2usize, false)
    } else if s.starts_with('<') {
        (1usize, true)
    } else {
        return Probe::NotATag;
    };
    let rest = &s[word_at..];
    let word_len = if rest.starts_with("thinking") {
        8
    } else if rest.starts_with("think") {
        5
    } else {
        return Probe::NotATag;
    };
    match rest[word_len..].find('>') {
        Some(k) => {
            let end = word_at + word_len + k + 1;
            if open {
                Probe::Open { end }
            } else {
                Probe::Close { end }
            }
        }
        None => Probe::Partial,
    }
}

fn ensure_ok(name: &str, status: u16, resp: &[u8]) -> Result<()> {
    if status == 200 {
        return Ok(());
    }
    let snippet = String::from_utf8_lossy(resp).to_string();
    Err(anyhow!("{name} HTTP {status}: {snippet}"))
}

/// Request headers: host + content-type always, accept varies with
/// streaming. `Authorization: Bearer` goes only to non-local hosts — the
/// self-hosted fold never wants the key on the wire.
fn request_headers(host: &str, api_key: Option<&str>, stream: bool) -> Vec<(String, String)> {
    let mut headers = vec![
        ("host".to_string(), host.to_string()),
        ("content-type".to_string(), "application/json".to_string()),
        (
            "accept".to_string(),
            if stream {
                "text/event-stream".to_string()
            } else {
                "application/json".to_string()
            },
        ),
    ];
    if let Some(key) = api_key {
        if !is_local_host(host) {
            headers.push(("authorization".to_string(), format!("Bearer {key}")));
        }
    }
    headers
}

/// Loopback + private-range hosts (localhost, 127.*, 10.*, 192.168.*,
/// 172.16–31.*) — send no Authorization even when a key is configured.
fn is_local_host(host: &str) -> bool {
    let h = host.to_ascii_lowercase();
    if h == "localhost" || h == "127.0.0.1" {
        return true;
    }
    if h.starts_with("127.") || h.starts_with("10.") || h.starts_with("192.168.") {
        return true;
    }
    if h.starts_with("172.") {
        if let Some(second) = h.split('.').nth(1).and_then(|o| o.parse::<u16>().ok()) {
            return (16..=31).contains(&second);
        }
    }
    false
}

/// `<scheme>://host[:port][/path]` → `(host, port, path-prefix, tls)`.
fn base_parts(base_url: &str) -> Result<(String, u16, String, bool)> {
    let (rest, tls) = if let Some(r) = base_url.strip_prefix("https://") {
        (r, true)
    } else if let Some(r) = base_url.strip_prefix("http://") {
        (r, false)
    } else {
        return Err(anyhow!(
            "LLM base_url must begin http:// or https://: {base_url}"
        ));
    };
    let (hostport, path) = match rest.find('/') {
        Some(i) => (&rest[..i], rest[i..].trim_end_matches('/').to_string()),
        None => (rest, String::new()),
    };
    let (host, port) = match hostport.rsplit_once(':') {
        Some((h, p)) if !p.is_empty() && p.chars().all(|c| c.is_ascii_digit()) => {
            (h.to_string(), p.parse::<u16>().map_err(|_| anyhow!("bad port {p}"))?)
        }
        _ => (
            hostport.to_string(),
            if tls { 443 } else { 80 },
        ),
    };
    Ok((host, port, path, tls))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base_parts_parses_tls_and_default_ports() {
        let (h, p, pre, tls) = base_parts("https://api.moonshot.ai").unwrap();
        assert_eq!(h, "api.moonshot.ai");
        assert_eq!(p, 443);
        assert_eq!(pre, "");
        assert!(tls);
        let (h, p, _, tls) = base_parts("http://127.0.0.1:8080").unwrap();
        assert_eq!(h, "127.0.0.1");
        assert_eq!(p, 8080);
        assert!(!tls);
        let (_, _, pre, _) = base_parts("https://example.com/v1").unwrap();
        assert_eq!(pre, "/v1");
    }

    #[test]
    fn base_parts_rejects_bad_scheme() {
        assert!(base_parts("ftp://example.com").is_err());
    }

    #[test]
    fn preset_table_is_stable() {
        let (base, path, key_env) = preset("kimi");
        assert_eq!(base, "https://api.moonshot.ai");
        assert_eq!(path, "v1/chat/completions");
        assert_eq!(key_env, Some("MOONSHOT_API_KEY"));
        let (base, _, _) = preset("minimax");
        assert_eq!(base, "https://api.minimax.io");
    }

    #[test]
    fn chat_body_shape() {
        let c = LlmClient::new(Provider {
            name: "test".into(),
            base_url: "http://127.0.0.1:9".into(),
            chat_path: "v1/chat/completions".into(),
            model: "m".into(),
            api_key: None,
        })
        .unwrap();
        let body = LlmClient::chat_body(
            "mm",
            &[Msg { role: "system".into(), content: "be nice".into() }],
            &[Msg { role: "user".into(), content: "hello".into() }],
            true,
        );
        assert!(body.contains("\"model\":\"mm\""));
        assert!(body.contains("\"role\":\"system\""));
        assert!(body.contains("\"role\":\"user\""));
        assert!(body.contains("\"stream\":true"));
        let _ = c.provider.name;
    }

    #[test]
    fn auth_header_present_with_key_only() {
        let with_key = request_headers("api.moonshot.ai", Some("sk-abc"), false);
        assert!(with_key.contains(&("authorization".to_string(), "Bearer sk-abc".to_string())));
        let without = request_headers("127.0.0.1", None, false);
        assert!(!without.iter().any(|(k, _)| k == "authorization"));
        let stream = request_headers("127.0.0.1", None, true);
        assert!(stream.contains(&("accept".to_string(), "text/event-stream".to_string())));
    }

    #[test]
    fn auth_header_withheld_for_local_endpoints() {
        for host in ["localhost", "127.0.0.1", "10.1.2.3", "192.168.1.5", "172.16.0.9", "172.31.255.1"] {
            let hv = request_headers(host, Some("sk-abc"), false);
            assert!(
                !hv.iter().any(|(k, _)| k == "authorization"),
                "auth sent to local host {host}"
            );
        }
        let public = request_headers("172.32.0.9", Some("sk-abc"), false);
        assert!(public.iter().any(|(k, _)| k == "authorization"));
        assert!(is_local_host("127.0.0.1"));
        assert!(is_local_host("localhost"));
        assert!(!is_local_host("api.moonshot.ai"));
    }

    #[test]
    fn assistant_text_routes() {
        let resp = r#"{"id":"x","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"hi there"},"finish_reason":"stop"}]}"#;
        assert_eq!(assistant_text(resp).unwrap(), "hi there");
        // null content → move on to the next string `content` (none) → error
        let deepseek = r#"{"choices":[{"message":{"content":null,"reasoning_content":"think"}}]}"#;
        assert!(assistant_text(deepseek).is_err());
        // inline think block is stripped from the visible answer
        let tagged = r#"{"choices":[{"message":{"content":"<thinking>deep</thinking>answer"}}]}"#;
        assert_eq!(assistant_text(tagged).unwrap(), "answer");
    }

#[test]
    fn strip_thinking_basic_and_orphan() {
        let (t, c) = strip_thinking("<think> let me check </think> answer");
        assert_eq!(c, "answer");
        assert!(t.contains("let me check"));
        // orphan: stray closing tag with no opener, everything before
        // it is reclaimed as thinking
        let (t, c) = strip_thinking("We have a request... </think> answer!");
        assert_eq!(c, "answer!");
        assert!(t.contains("We have a request"));
        // <thinking>...</thinking> long form
        let (_, c) = strip_thinking("<thinking>deep</thinking>done");
        assert_eq!(c, "done");
    }

    #[test]
    fn sse_deltas_parses_frames() {
        let body = "data: {\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}\n\n\
                    data: {\"choices\":[{\"delta\":{\"content\":\"lo\"}}]}\n\n\
                    data: [DONE]\n\n";
        assert_eq!(sse_deltas(body), vec!["Hel", "lo"]);
        // empty deltas are dropped; whole-empty stream stays empty
        let empty = "data: {\"choices\":[{\"delta\":{\"content\":\"\"}}]}\n\n";
        assert_eq!(sse_deltas(empty), Vec::<String>::new());
    }

    #[test]
    fn sse_deltas_strips_thinking_across_chunks() {
        let body = "data: {\"choices\":[{\"delta\":{\"content\":\"<think\"}}]}\n\n\
                    data: {\"choices\":[{\"delta\":{\"content\":\"ing>hidden\"}}]}\n\n\
                    data: {\"choices\":[{\"delta\":{\"content\":\"</think\"}}]}\n\n\
                    data: {\"choices\":[{\"delta\":{\"content\":\"ing>done\"}}]}\n\n";
        assert_eq!(sse_deltas(body), vec!["done"]);
    }

    #[test]
    fn sse_deltas_skips_reasoning_fields() {
        let body = "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"sifting\"}}]}\n\n\
                    data: {\"choices\":[{\"delta\":{\"content\":\"real\"}}]}\n\n\
                    data: {\"choices\":[{\"delta\":{\"content\":null,\"reasoning\":\"more\"}}]}\n\n\
                    data: {\"choices\":[{\"delta\":{\"content\":\"answer\"}}]}\n\n";
        assert_eq!(sse_deltas(body), vec!["real", "answer"]);
    }
}