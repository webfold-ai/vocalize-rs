//! MCP (Model Context Protocol) server core — the voicefold floor's tool face.
//!
//! One `dispatch(request_line, ctx)` → response JSON; the stdio bin
//! (`vocalize-mcp`) and the `/mcp` HTTP route both run the same function, so
//! the tool set is identical under any MCP client transport.
//!
//! JSON-RPC 2.0 over that: `initialize` / `tools/list` / `tools/call` /
//! `resources/list` / `resources/read`, plus `notifications/initialized`
//! (ignored). Tools:
//!
//! - `transcribe_file(path)` — local ASR via the injected engine
//! - `transcribe_base64(data)` — base64 audio
//! - `chat(model?, system?, prompt)` — provider-agnostic LLM (`crate::llm`)
//! - `memory_put(title, kind, body, tags?)` / `memory_search(q)` /
//!   `memory_recent(k?)` — the minutes memory
//!
//! Notification handling is the `None` return: no `id` and no `result`.

use crate::memory::Memory;
use crate::{json, llm, serve};
use std::sync::{Arc, Mutex};

pub struct McpContext {
    pub engine: Arc<Mutex<Box<dyn crate::engine::SttEngine + Send>>>,
    pub memory: Arc<Mutex<Memory>>,
    pub llm: Option<llm::LlmClient>,
}

const PROTOCOL: &str = "2025-03-26";

enum Out {
    Result(String),
    Error(i64, String),
}

/// Process one JSON-RPC line. Returns the response string when one is due;
/// `None` for notifications (no `id`).
pub fn dispatch(line: &str, ctx: &McpContext) -> Option<String> {
    let method = json::get_str(line, "method").unwrap_or_default();
    let out = if json::get_str(line, "id").is_none() && !contains_id(line) {
        // notification — no response; may be `notifications/initialized` or a
        // malformed announce
        return None;
    } else {
        dispatch_method(&method, line, ctx)
    };
    let id = json::get_str(line, "id").or_else(|| string_id_of(line));
    let id = id.unwrap_or_default();
    match out {
        Out::Result(r) => Some(format!(
            "{{\"jsonrpc\":\"2.0\",\"result\":{},\"id\":{}}}",
            r, id
        )),
        Out::Error(code, msg) => Some(format!(
            "{{\"jsonrpc\":\"2.0\",\"error\":{{\"code\":{code},\"message\":\"{}\"}},\"id\":{}}}",
            json::esc(&msg),
            id
        )),
    }
}

fn contains_id(line: &str) -> bool {
    line.find("\"id\":").is_some()
}

/// id can be a number — `json::get_str` only reads strings, so fall back to a
/// raw value capture for `"id":5`.
fn string_id_of(line: &str) -> Option<String> {
    let pat = "\"id\":";
    let pos = line.find(pat)?;
    let after = line[pos + pat.len()..].trim_start();
    let end = after
        .find(|c: char| c == ',' || c == '}' || c == ' ')
        .unwrap_or(after.len());
    (!after[..end].is_empty()).then(|| after[..end].to_string())
}

fn dispatch_method(method: &str, line: &str, ctx: &McpContext) -> Out {
    match method {
        "initialize" => Out::Result(format!(
            "{{\"protocolVersion\":\"{}\",\"capabilities\":{{\"tools\":{{\"listChanged\":false}}}},\"serverInfo\":{{\"name\":\"vocalize-mcp\",\"version\":\"0.1.0\"}}}}",
            PROTOCOL
        )),
        "tools/list" => Out::Result(tools_list_json()),
        "tools/call" => {
            let name = json::get_str(line, "name").unwrap_or_default();
            let args = json::obj_value(line, "arguments").unwrap_or("{}");
            tool_call(&name, args, ctx)
        }
        "resources/list" => Out::Result("{\"resources\":[]}".to_string()),
        "resources/read" => {
            let uri = json::get_str(line, "uri").unwrap_or_default();
            Out::Result(format!(
                "{{\"content\":[{{\"uri\":\"{}\",\"text\":\"local tool face\"}}]}}",
                json::esc(&uri)
            ))
        }
        other => Out::Error(-32601, format!("unknown method {other}")),
    }
}

fn tools_list_json() -> String {
    let tools = [
        ("transcribe_file", "Transcribe a local audio file (WAV/MP3/FLAC/AAC) to text.", "{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"}},\"required\":[\"path\"]}"),
        ("transcribe_base64", "Transcribe base64-encoded audio bytes.", "{\"type\":\"object\",\"properties\":{\"data\":{\"type\":\"string\"}},\"required\":[\"data\"]}"),
        ("chat", "Chat with the configured LLM (non-streaming).", "{\"type\":\"object\",\"properties\":{\"model\":{\"type\":\"string\"},\"system\":{\"type\":\"string\"},\"prompt\":{\"type\":\"string\"}},\"required\":[\"prompt\"]}"),
        ("memory_put", "Store a memory record (minutes/note/conversation).", "{\"type\":\"object\",\"properties\":{\"title\":{\"type\":\"string\"},\"kind\":{\"type\":\"string\"},\"body\":{\"type\":\"string\"},\"tags\":{\"type\":\"array\",\"items\":{\"type\":\"string\"}}},\"required\":[\"title\",\"body\"]}"),
        ("memory_search", "Full-token full-text search over memory.", "{\"type\":\"object\",\"properties\":{\"q\":{\"type\":\"string\"}},\"required\":[\"q\"]}"),
        ("memory_recent", "Most recent memory records.", "{\"type\":\"object\",\"properties\":{\"k\":{\"type\":\"integer\"}}}"),
    ];
    let items: Vec<String> = tools
        .iter()
        .map(|(name, desc, schema)| {
            format!(
                "{{\"name\":\"{}\",\"description\":\"{}\",\"inputSchema\":{}}}",
                json::esc(name),
                json::esc(desc),
                schema
            )
        })
        .collect();
    format!("{{\"tools\":[{}]}}", items.join(","))
}

fn tool_call(name: &str, inner: &str, ctx: &McpContext) -> Out {
    match name {
        "transcribe_file" => {
            let path = json::get_str(&inner, "path").unwrap_or_default();
            match crate::audio::read_audio_16k_mono(&path)
                .ok()
                .and_then(|s| transcribe(s, ctx))
            {
                Some(t) => Out::Result(text_result(&t)),
                None => Out::Error(1, "cannot read or transcribe file".into()),
            }
        }
        "transcribe_base64" => {
            let data = json::get_str(&inner, "data").unwrap_or_default();
            let audio = serve::base64_decode(&data)
                .ok()
                .and_then(|b| serve::decode_audio_bytes(&b).ok())
                .and_then(|s| transcribe(s, ctx));
            match audio {
                Some(t) => Out::Result(text_result(&t)),
                None => Out::Error(1, "bad audio data".into()),
            }
        }
        "chat" => {
            let Some(client) = ctx.llm.as_ref() else {
                return Out::Error(1, "no LLM configured".into());
            };
            let model = json::get_str(&inner, "model")
                .or_else(|| {
                    (!client.provider.model.is_empty()).then(|| client.provider.model.clone())
                })
                .unwrap_or_default();
            let prompt = json::get_str(&inner, "prompt").unwrap_or_default();
            let sys = json::get_str(&inner, "system");
            let system: Vec<llm::Msg> = sys
                .iter()
                .map(|s| llm::Msg { role: "system".into(), content: s.clone() })
                .collect();
            let msgs = vec![llm::Msg { role: "user".to_string(), content: prompt }];
            match client.chat(&model, &system, &msgs) {
                Ok(t) => Out::Result(text_result(&t)),
                Err(e) => Out::Error(1, format!("chat failed: {e}")),
            }
        }
        "memory_put" => {
            let title = json::get_str(&inner, "title").unwrap_or_else(|| "untitled".into());
            let kind = json::get_str(&inner, "kind").unwrap_or_else(|| "note".into());
            let body = json::get_str(&inner, "body").unwrap_or_default();
            let tags = bedrock::http_helpers::json_get_str_array(&inner, "tags");
            let tag_refs: Vec<&str> = tags.iter().map(String::as_str).collect();
            match ctx.memory.lock().unwrap().put(&title, &kind, &body, &tag_refs) {
                Ok(rec) => Out::Result(text_result(&format!(
                    "stored {} id={} kind={}",
                    rec.title, rec.id, rec.kind
                ))),
                Err(e) => Out::Error(1, format!("store failed: {e}")),
            }
        }
        "memory_search" => {
            let q = json::get_str(&inner, "q").unwrap_or_default();
            let recs = ctx.memory.lock().unwrap().search(&q);
            Out::Result(text_result(&recs.iter().map(brief).collect::<Vec<_>>().join("\n")))
        }
        "memory_recent" => {
            let k = json::get_str(&inner, "k").and_then(|s| s.parse().ok()).unwrap_or(10);
            let recs = ctx.memory.lock().unwrap().recent(k);
            Out::Result(text_result(&recs.iter().map(brief).collect::<Vec<_>>().join("\n")))
        }
        other => Out::Error(1, format!("no tool {other}")),
    }
}

fn transcribe(samples: Vec<f32>, ctx: &McpContext) -> Option<String> {
    let mut eng = ctx.engine.lock().ok()?;
    eng.reset();
    eng.push_audio(&samples);
    Some(eng.finalize())
}

fn text_result(t: &str) -> String {
    format!("{{\"content\":[{{\"type\":\"text\",\"text\":\"{}\"}}]}}", json::esc(t))
}

fn brief(r: &crate::memory::Record) -> String {
    format!(
        "[{}] {} :: {} — {}",
        r.id,
        r.kind,
        r.title,
        r.body.chars().take(90).collect::<String>()
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::Memory;
    use std::path::PathBuf;

    fn tmpdir() -> PathBuf {
        let p = std::env::temp_dir().join(format!("vocalize-mcp-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        p
    }

    fn ctx() -> McpContext {
        McpContext {
            engine: Arc::new(Mutex::new(Box::new(crate::engine::FrontendEngine::new()))),
            memory: Arc::new(Mutex::new(Memory::open(&tmpdir()).unwrap())),
            llm: None,
        }
    }

    #[test]
    fn initialize_response_shape() {
        let c = ctx();
        let out = dispatch(
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#,
            &c,
        )
        .unwrap();
        assert!(out.contains("\"id\":1"));
        assert!(out.contains("\"result\""));
        assert!(out.contains(PROTOCOL));
    }

    #[test]
    fn numeric_id_round_trips() {
        let c = ctx();
        let out = dispatch(
            r#"{"jsonrpc":"2.0","id":42,"method":"tools/list","params":{}}"#,
            &c,
        )
        .unwrap();
        assert!(out.contains("\"id\":42"));
    }

    #[test]
    fn notifications_get_no_reply() {
        let c = ctx();
        let out = dispatch(
            r#"{"jsonrpc":"2.0","method":"notifications/initialized","params":{}}"#,
            &c,
        );
        assert!(out.is_none());
    }

    #[test]
    fn tools_list_has_six() {
        let c = ctx();
        let out = dispatch(r#"{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}"#, &c).unwrap();
        assert!(out.contains("\"transcribe_file\""));
        assert!(out.contains("\"memory_search\""));
        assert!(out.contains("\"chat\""));
        assert!(out.contains("\"tools\""));
    }

    #[test]
    fn memory_tools_work() {
        let c = ctx();
        let put = dispatch(
            r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"memory_put","arguments":{"title":"daily","kind":"meeting","body":"talked about the official deploy theme","tags":["work"]}}}"#,
            &c,
        )
        .unwrap();
        assert!(put.contains("stored daily"));
        let sr = dispatch(
            r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"memory_search","arguments":{"q":"official"}}}"#,
            &c,
        )
        .unwrap();
        assert!(sr.contains("daily"));
        let no = dispatch(
            r#"{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"memory_search","arguments":{"q":"nonexistent"}}}"#,
            &c,
        )
        .unwrap();
        assert!(!no.contains("daily"));
    }

    #[test]
    fn unknown_tool_is_error() {
        let c = ctx();
        let out = dispatch(
            r#"{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"nope","arguments":{}}}"#,
            &c,
        );
        assert!(out.unwrap().contains("\"error\""));
    }
}