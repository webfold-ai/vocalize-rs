//! The voicefold HTTP floor — OpenAI-compatible `/v1/*` + `/mcp` + memory over
//! `bedrock::Router`.
//!
//! Routes:
//! - `GET /health` — liveness (+ registered faces)
//! - `GET /v1/models` — the ASR engine + configured LLM/TTS model ids
//! - `POST /v1/transcriptions` — ASR: multipart `file` (WAV/MP3/FLAC/AAC) or
//!   `{"audio_base64": "…"}` → `{"text": …}`. The engine is whatever the bin
//!   injected (Parakeet when `VOCALIZE_MODEL_DIR` is set, a Frontend stub
//!   otherwise).
//! - `POST /v1/chat/completions` — provider-agnostic LLM (`crate::llm`),
//!   OpenAI-shaped response; `"stream":true`: SSE deltas. Local first —
//!   `VOCALIZE_LLM_PROVIDER=local` (default) chats against the fold's own
//!   `servefold`; `kimi` / `zai` / `minimax` / any base_url need a key.
//! - `POST /v1/audio/speech` — TTS passthrough via `crate::llm::speech`
//!   (`VOCALIZE_TTS_BASE_URL` / `VOCALIZE_TTS_MODEL`; `model` in the request
//!   wins). Returns audio bytes.
//! - `POST /v1/memory`, `GET /v1/memory/search`, `GET /v1/memory/recent` — the
//!   minutes-style memory.
//! - `POST /mcp` — the same JSON-RPC dispatch as the stdio MCP server, over HTTP.
//!
//! The floor is the walking skeleton, not the product: real bidirectional S2S
//! (the streaming pipeline — local ASR → provider LLM → TTS — is the CPU-tier
//! cascade), incremental stream reads, and sangdb content-addressing are the
//! next milestones.

use crate::llm::{LlmClient, Msg};
use crate::memory::{Memory, Record};
use crate::{json, mcp};
use bedrock::http_helpers::{json_get_bool, json_get_str, json_response};
use bedrock::{Request, Response, Router, StatusCode};
use std::sync::{Arc, Mutex};

pub struct ServeState {
    pub engine: Arc<Mutex<Box<dyn crate::engine::SttEngine + Send>>>,
    pub llm: Option<LlmClient>,
    pub tts: Option<LlmClient>,
    pub memory: Arc<Mutex<Memory>>,
    pub asr_model: String,
}

pub type SharedState = Arc<ServeState>;

/// Engine from env: `VOCALIZE_MODEL_DIR` → Parakeet, else a Frontend stub
/// (server still boots; real ASR needs the model dir). Shared by the serve
/// and mcp bins.
pub fn engine_from_env() -> Box<dyn crate::engine::SttEngine + Send> {
    match std::env::var("VOCALIZE_MODEL_DIR") {
        Ok(dir) => match crate::engine::ParakeetStreamingEngine::load_from_dir(&dir) {
            Ok(e) => Box::new(e),
            Err(err) => {
                eprintln!("engine_from_env: no parakeet at {dir}: {err}; using frontend stub");
                Box::new(crate::engine::FrontendEngine::new())
            }
        },
        Err(_) => Box::new(crate::engine::FrontendEngine::new()),
    }
}

/// Standard `ServeState` from env. `memory_dir` defaults to `voicefold-memory`.
pub fn state_from_env() -> SharedState {
    let engine = engine_from_env();
    let memory_dir = std::env::var("VOCALIZE_MEMORY_DIR")
        .unwrap_or_else(|_| "voicefold-memory".to_string());
    let memory = Memory::open(std::path::Path::new(&memory_dir)).unwrap_or_else(|e| {
        eprintln!("state_from_env: cannot open memory dir {memory_dir}: {e}");
        Memory::open(std::path::Path::new("/tmp/vocalize-memory-fallback")).expect("tmp memory")
    });
    let llm = LlmClient::chat_from_env();
    let tts = LlmClient::tts_from_env();
    if llm.is_none() {
        eprintln!("no LLM configured in env — chat route will 503 (set VOCALIZE_LLM_PROVIDER / VOCALIZE_LLM_BASE_URL / VOCALIZE_LLM_API_KEY)");
    }
    if tts.is_none() {
        eprintln!("no TTS endpoint configured — /v1/audio/speech will 503 (set VOCALIZE_TTS_BASE_URL / VOCALIZE_TTS_MODEL)");
    }
    Arc::new(ServeState {
        engine: Arc::new(Mutex::new(engine)),
        llm,
        tts,
        memory: Arc::new(Mutex::new(memory)),
        asr_model: std::env::var("VOCALIZE_ASR_MODEL").unwrap_or_else(|_| {
            if std::env::var("VOCALIZE_MODEL_DIR").is_ok() {
                "parakeet-tdt-ctc-110m".into()
            } else {
                "frontend-stub".into()
            }
        }),
    })
}

fn err(status: StatusCode, msg: impl Into<String>) -> Response {
    json_response(format!(
        "{{\"error\":{{\"type\":\"{}\",\"message\":\"{}\"}}}}",
        status.as_u16(),
        json::esc(&msg.into())
    ))
}

fn ok_json(body: String) -> Response {
    json_response(body)
}

/// Build the route table. Handlers capture a clone of `Arc<ServeState>`
/// (same pattern as `bedrock::crud`) — the Async Mutex the fold's crud handers
/// use is tokio's; the floor keeps `std::sync::Mutex` for its short, sync
/// critical sections.
pub fn router(state: SharedState) -> Router {
    Router::new()
        .get("/health", {
            let st = state.clone();
            move |_req: Request| {
                let st = st.clone();
                async move {
                    let engines = 1;
                    ok_json(format!(
                        "{{\"ok\":true,\"asr\":\"{}\",\"llm\":{},\"tts\":{},\"engines\":{},\"memory\":{}}}",
                        st.asr_model,
                        if st.llm.is_some() { "true" } else { "false" },
                        if st.tts.is_some() { "true" } else { "false" },
                        engines,
                        st.memory.lock().unwrap().len()
                    ))
                }
            }
        })
        .get("/v1/models", {
            let st = state.clone();
            move |_req: Request| {
                let st = st.clone();
                async move {
                    let mut ids = vec![format!("{{\"id\":\"{}\",\"object\":\"model\"}}", json::esc(&st.asr_model))];
                    if let Some(llm) = st.llm.as_ref() {
                        ids.push(format!(
                            "{{\"id\":\"{}\",\"object\":\"model\",\"provider\":\"{}\"}}",
                            json::esc(&llm.provider.model),
                            json::esc(&llm.provider.name)
                        ));
                    }
                    if let Some(tts) = st.tts.as_ref() {
                        if !tts.provider.model.is_empty() {
                            ids.push(format!(
                                "{{\"id\":\"{}\",\"object\":\"model\",\"provider\":\"tts\"}}",
                                json::esc(&tts.provider.model)
                            ));
                        }
                    }
                    if let Some(list) = std::env::var("VOCALIZE_CONVERSE_MODELS").ok() {
                        for m in list.split(',').filter(|s| !s.is_empty()) {
                            ids.push(format!("{{\"id\":\"{}\",\"object\":\"model\"}}", json::esc(m)));
                        }
                    }
                    ok_json(format!("{{\"object\":\"list\",\"data\":[{}]}}", ids.join(",")))
                }
            }
        })
        .post("/v1/transcriptions", {
            let st = state.clone();
            move |req: Request| {
                let st = st.clone();
                async move {
                    let body = req.body().to_vec();
                    let ct = content_type(&req);
                    let audio = match extract_audio(ct, &body) {
                        Ok(a) => a,
                        Err(e) => return err(StatusCode::BAD_REQUEST, e),
                    };
                    if audio.is_empty() {
                        return err(StatusCode::BAD_REQUEST, "no audio");
                    }
                    let mut eng = st.engine.lock().unwrap();
                    eng.reset();
                    eng.push_audio(&audio);
                    let text = eng.finalize();
                    ok_json(format!(
                        "{{\"text\":\"{}\",\"segments\":[]}}",
                        json::esc(&text)
                    ))
                }
            }
        })
        .post("/v1/chat/completions", {
            let st = state.clone();
            move |req: Request| {
                let st = st.clone();
                async move {
                    let Some(llm) = st.llm.as_ref() else {
                        return err(
                            StatusCode::SERVICE_UNAVAILABLE,
                            "no LLM configured — set VOCALIZE_LLM_PROVIDER / VOCALIZE_LLM_BASE_URL / VOCALIZE_LLM_API_KEY",
                        );
                    };
                    let body = String::from_utf8_lossy(req.body()).to_string();
                    let model = json_get_str(&body, "model")
                        .unwrap_or_else(|| llm.provider.model.clone());
                    let prompt = messages_to_prompt(&body);
                    let sys = json_get_str(&body, "system").map(|s| vec![s]).unwrap_or_default();
                    let system: Vec<Msg> = sys.iter().map(|s| Msg { role: "system".into(), content: s.clone() }).collect();
                    let msgs: Vec<Msg> = prompt
                        .into_iter()
                        .map(|(role, text)| Msg { role, content: text })
                        .collect();
                    if json_get_bool(&body, "stream").unwrap_or(false) {
                        let deltas = match llm.chat_stream(&model, &system, &msgs) {
                            Ok(d) => d,
                            Err(e) => return err(StatusCode::BAD_GATEWAY, e.to_string()),
                        };
                        let mut sse = String::new();
                        for d in deltas {
                            sse.push_str(&sse_chunk(&d));
                        }
                        sse.push_str("data: [DONE]\n\n");
                        Response::ok(sse)
                            .with_header("content-type", "text/event-stream")
                            .with_header("cache-control", "no-cache")
                    } else {
                        match llm.chat(&model, &system, &msgs) {
                            Ok(text) => ok_json(format!(
                                "{{\"id\":\"chatcmpl\",\"object\":\"chat.completion\",\"model\":\"{}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"}},\"finish_reason\":\"stop\"}}]}}",
                                json::esc(&model),
                                json::esc(&text)
                            )),
                            Err(e) => err(StatusCode::BAD_GATEWAY, e.to_string()),
                        }
                    }
                }
            }
        })
        .post("/v1/audio/speech", {
            let st = state.clone();
            move |req: Request| {
                let st = st.clone();
                async move {
                    let Some(tts) = st.tts.as_ref() else {
                        return err(
                            StatusCode::SERVICE_UNAVAILABLE,
                            "no TTS endpoint configured — set VOCALIZE_TTS_BASE_URL / VOCALIZE_TTS_MODEL",
                        );
                    };
                    let body = String::from_utf8_lossy(req.body()).to_string();
                    let model = json_get_str(&body, "model")
                        .or_else(|| {
                            (!tts.provider.model.is_empty()).then(|| tts.provider.model.clone())
                        })
                        .ok_or_else(|| {
                            err(
                                StatusCode::BAD_REQUEST,
                                "no TTS model (set VOCALIZE_TTS_MODEL or send `model`)",
                            )
                        })
                        .unwrap();
                    let text = json_get_str(&body, "text").unwrap_or_default();
                    let voice = json_get_str(&body, "voice").unwrap_or_else(|| "default".into());
                    match tts.speech(&model, &voice, &text) {
                        Ok(bytes) => {
                            let n = bytes.len();
                            Response::ok(bytes)
                                .with_header("content-type", "audio/mpeg")
                                .with_header("content-length", n.to_string())
                        }
                        Err(e) => err(StatusCode::BAD_GATEWAY, e.to_string()),
                    }
                }
            }
        })
        .post("/v1/memory", {
            let st = state.clone();
            move |req: Request| {
                let st = st.clone();
                async move {
                    let body = String::from_utf8_lossy(req.body()).to_string();
                    let title = json_get_str(&body, "title").unwrap_or_else(|| "untitled".into());
                    let kind = json_get_str(&body, "kind").unwrap_or_else(|| "note".into());
                    let text = json_get_str(&body, "body").unwrap_or_default();
                    let tags = bedrock::http_helpers::json_get_str_array(&body, "tags");
                    let tag_refs: Vec<&str> = tags.iter().map(String::as_str).collect();
                    match st.memory.lock().unwrap().put(&title, &kind, &text, &tag_refs) {
                        Ok(rec) => ok_json(record_json(&rec)),
                        Err(e) => err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
                    }
                }
            }
        })
        .get("/v1/memory/search", {
            let st = state.clone();
            move |req: Request| {
                let st = st.clone();
                async move {
                    let q = param(&req, "q").unwrap_or_default();
                    let recs = st.memory.lock().unwrap().search(&q);
                    ok_json(format!(
                        "{{\"query\":\"{}\",\"hits\":[{}]}}",
                        json::esc(&q),
                        recs.iter().map(record_json).collect::<Vec<_>>().join(",")
                    ))
                }
            }
        })
        .get("/v1/memory/recent", {
            let st = state.clone();
            move |req: Request| {
                let st = st.clone();
                async move {
                    let k = param(&req, "k").and_then(|s| s.parse().ok()).unwrap_or(10);
                    let recs = st.memory.lock().unwrap().recent(k);
                    ok_json(format!("[{}]", recs.iter().map(record_json).collect::<Vec<_>>().join(",")))
                }
            }
        })
        .post("/mcp", {
            let st = state.clone();
            move |req: Request| {
                let st = st.clone();
                async move {
                    let body = String::from_utf8_lossy(req.body()).to_string();
                    let ctx = mcp::McpContext {
                        engine: st.engine.clone(),
                        memory: st.memory.clone(),
                        llm: st.llm.clone(),
                    };
                    match mcp::dispatch(&body, &ctx) {
                        Some(resp) => ok_json(resp),
                        None => Response::new(StatusCode::NO_CONTENT, ""),
                    }
                }
            }
        })
        .fallback(|_req: Request| {
            async move { err(StatusCode::NOT_FOUND, "no route") }
        })
}

fn sse_chunk(delta: &str) -> String {
    format!(
        "data: {{\"id\":\"chatcmpl\",\"object\":\"chat.completion.chunk\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
        json::esc(delta)
    )
}

/// Pull `messages` (OpenAI shape: `[{role,content},…]`) out of the body into
/// `(role, text)` pairs. Non-text content parts are skipped.
fn messages_to_prompt(body: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut rest = body;
    let needle = "\"role\":";
    while let Some(pos) = rest.find(needle) {
        let after = &rest[pos + needle.len()..];
        let t = after.trim_start_matches([' ', '\t']);
        if t.starts_with('"') {
            let role = read_quoted(t);
            // find the content for this message: nearest `"text"` or top-level
            // `"content"` string after this role, until the next `"role":`.
            let from = &t[..];
            let next_role = from[1..].find(needle).map(|p| p + 1).unwrap_or(from.len());
            let seg = &from[..next_role];
            if let Some(text) = json_get_str(seg, "text")
                .or_else(|| json_get_str(seg, "content"))
            {
                out.push((role, text));
            }
        }
        rest = &after[1..];
    }
    out
}

/// Read the leading double-quoted string; returns its decoded value.
fn read_quoted(s: &str) -> String {
    if !s.starts_with('"') {
        return String::new();
    }
    let mut out = String::new();
    let mut it = s[1..].chars();
    while let Some(c) = it.next() {
        match c {
            '"' => break,
            '\\' => match it.next() {
                Some(e) => out.push(e),
                None => break,
            },
            c => out.push(c),
        }
    }
    out
}

fn content_type(req: &Request) -> Option<String> {
    req.headers()
        .get(bedrock::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string())
}

fn param(req: &Request, name: &str) -> Option<String> {
    let pqs = req.uri().path_and_query();
    let query = pqs.split_once('?').map(|(_, q)| q)?;
    query.split('&').find_map(|kv| {
        let (k, v) = kv.split_once('=')?;
        (k == name).then(|| percent_decode(v))
    })
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 3 <= bytes.len() {
            let hi = (bytes[i + 1] as char).to_digit(16);
            let lo = (bytes[i + 2] as char).to_digit(16);
            if let (Some(h), Some(l)) = (hi, lo) {
                out.push((h * 16 + l) as u8);
                i += 3;
                continue;
            }
        }
        out.push(if bytes[i] == b'+' { b' ' } else { bytes[i] });
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn record_json(r: &Record) -> String {
    format!(
        "{{\"id\":\"{}\",\"ts\":\"{}\",\"title\":\"{}\",\"kind\":\"{}\",\"tags\":{},\"body\":\"{}\"}}",
        json::esc(&r.id),
        json::esc(&r.ts),
        json::esc(&r.title),
        json::esc(&r.kind),
        bedrock::http_helpers::json_str_array(&r.tags),
        json::esc(&r.body)
    )
}

/// Extract 16 kHz mono f32 audio from the request: multipart `file`, base64,
/// or (fallback) the raw body. Returns the samples.
pub(crate) fn extract_audio(
    content_type: Option<String>,
    body: &[u8],
) -> Result<Vec<f32>, String> {
    if let Some(ct) = content_type.as_deref() {
        if ct.contains("multipart/form-data") {
            if let Some(field) = multipart_file(ct, body) {
                return decode_audio_bytes(&field);
            }
            return Err("no `file` part".to_string());
        }
    }
    // JSON: {"audio_base64":"…"} 
    let s = String::from_utf8_lossy(body);
    if let Some(b64) = json_get_str(&s, "audio_base64") {
        let raw = base64_decode(&b64)?;
        return decode_audio_bytes(&raw);
    }
    // Otherwise treat the raw body as audio bytes (curl --data-binary).
    decode_audio_bytes(body)
}

/// Strip `name="file"` part content out of a multipart body.
fn multipart_file(content_type: &str, body: &[u8]) -> Option<Vec<u8>> {
    let boundary = content_type.split("boundary=").nth(1)?.trim().trim_matches('"');
    let marker = format!("--{boundary}");
    let marker_b = marker.as_bytes();
    // cursor over the bytes; find each part
    let mut i = 0usize;
    let mut file_part: Option<Vec<u8>> = None;
    while i + marker_b.len() <= body.len() {
        if &body[i..i + marker_b.len()] != marker_b {
            i += 1;
            continue;
        }
        // header section until \r\n\r\n
        let mut h = i + marker_b.len();
        while h + 4 <= body.len() && &body[h..h + 2] != b"\r\n" {
            h += 1;
        }
        if h + 4 > body.len() {
            break;
        }
        h += 2;
        let hdr_end = body[h..].windows(4).position(|w| w == b"\r\n\r\n");
        let header_begin = h;
        let header_end = header_begin + hdr_end?;
        let headers = String::from_utf8_lossy(&body[header_begin..header_end]).to_string();
        let payload_start = header_end + 4;
        // payload ends at next delimiter
        let next = body[payload_start..]
            .windows(marker_b.len())
            .position(|w| w == marker_b)
            .map(|p| payload_start + p)
            .unwrap_or(body.len());
        if headers.contains("name=\"file\"") || headers.contains("name=file") {
            let mut end = next;
            // the CRLF right before a delimiter belongs to the delimiter, not the part
            if next >= 2 && &body[next - 2..next] == b"\r\n" {
                end = next - 2;
            }
            file_part = Some(body[payload_start..end].to_vec());
        }
        i = next;
    }
    file_part
}

pub(crate) fn decode_audio_bytes(raw: &[u8]) -> Result<Vec<f32>, String> {
    if raw.len() >= 4 && &raw[0..4] == b"RIFF" {
        return wav_to_f32(raw);
    }
    if raw.len() >= 4 && &raw[0..4] == b"fLaC" {
        let (samples, rate, ch, _bytes) = transcode::flac::decode(raw).map_err(|e| e.to_string())?;
        return Ok(to_f32_16k(&samples, rate, ch.max(1) as usize));
    }
    // MP3 / ADTS-AAC path
    let (samples, rate, ch, _bits) = transcode::codec::decode(raw).map_err(|e| e.to_string())?;
    Ok(to_f32_16k(&samples, rate, ch.max(1) as usize))
}

/// Very small WAV (PCM 8/16/24-bit) reader — RIFF/fmt/data, search chunks
/// rather than assume offsets.
fn wav_to_f32(raw: &[u8]) -> Result<Vec<f32>, String> {
    if raw.len() < 12 || &raw[0..4] != b"RIFF" || &raw[8..12] != b"WAVE" {
        return Err("not a WAV".to_string());
    }
    let mut rate = 16000u32;
    let mut ch = 1usize;
    let mut bits = 16u32;
    let mut data: &[u8] = &[];
    let mut i = 12usize;
    while i + 8 <= raw.len() {
        let fourcc = &raw[i..i + 4];
        let sz = u32::from_le_bytes([raw[i + 4], raw[i + 5], raw[i + 6], raw[i + 7]]) as usize;
        let start = i + 8;
        let end = start + sz;
        if end > raw.len() {
            break;
        }
        match fourcc {
            b"fmt " if sz >= 16 => {
                bits = u16::from_le_bytes([raw[start + 14], raw[start + 15]]) as u32;
                ch = u16::from_le_bytes([raw[start + 2], raw[start + 3]]) as usize;
                rate = u32::from_le_bytes([raw[start + 4], raw[start + 5], raw[start + 6], raw[start + 7]]);
            }
            b"data" => data = &raw[start..end],
            _ => {}
        }
        i = end;
    }
    if data.is_empty() {
        return Err("WAV has no data chunk".to_string());
    }
    let mut out = Vec::with_capacity(data.len());
    let bps = (bits / 8).max(1) as usize;
    let samples = data.len() / (bps * ch.max(1));
    for s in 0..samples {
        let off = s * bps * ch.max(1);
        let mut acc = 0i64;
        let mut val: i64 = 0;
        match bits {
            8 => val = (data[off] as i64) - 128,
            16 => val = i16::from_le_bytes([data[off], data[off + 1]]) as i64,
            24 => {
                val = (data[off] as i64)
                    | ((data[off + 1] as i64) << 8)
                    | ((data[off + 2] as i64) << 16);
                if val & 0x80_0000 != 0 {
                    val -= 0x100_0000;
                }
            }
            32 => val = i32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]]) as i64,
            _ => return Err(format!("unsupported WAV bit depth {bits}")),
        }
        acc += val;
        out.push((acc as f32) / (1u32 << (bits.saturating_sub(1))).min(1 << 24) as f32);
    }
    Ok(resample(&out, rate, 16_000, ch.max(1)))
}

/// Normalize i32 samples from transcode + mono-mix + resample to 16 kHz.
fn to_f32_16k(samples: &[i32], rate: u32, channels: usize) -> Vec<f32> {
    let mono: Vec<f32> = samples
        .chunks(channels)
        .map(|f| {
            let sum: i64 = f.iter().map(|&x| x as i64).sum();
            (sum as f32) / (channels as f32) / 32768.0
        })
        .collect();
    resample(&mono, rate.max(1), 16_000, 1)
}

/// Sample-hold resize — V1. The codebase's audio path is 16k-dominant; a
/// proper polyphase resampler is a later milestone.
fn resample(src: &[f32], src_rate: u32, dst_rate: u32, _channels: usize) -> Vec<f32> {
    if src_rate == dst_rate {
        return src.to_vec();
    }
    let n = (src.len() as u64 * dst_rate as u64 / src_rate as u64) as usize;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let src_i = (i as u64 * src_rate as u64 / dst_rate as u64) as usize;
        out.push(src[src_i.min(src.len().saturating_sub(1))]);
    }
    out
}

/// RFC 4648 base64 decode (standard alphabet, padding optional).
pub(crate) fn base64_decode(s: &str) -> Result<Vec<u8>, String> {
    fn val(c: u8) -> Option<u8> {
        match c {
            b'A'..=b'Z' => Some(c - b'A'),
            b'a'..=b'z' => Some(c - b'a' + 26),
            b'0'..=b'9' => Some(c - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }
    let mut out = Vec::new();
    let mut acc: u32 = 0;
    let mut nbits = 0;
    for c in s.bytes() {
        if c == b'\n' || c == b'\r' || c == b' ' || c == b'=' {
            continue;
        }
        let v = val(c).ok_or_else(|| "bad base64 char".to_string())?;
        acc = (acc << 6) | v as u32;
        nbits += 6;
        if nbits >= 8 {
            nbits -= 8;
            out.push((acc >> nbits) as u8);
            acc &= (1u32 << nbits) - 1;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_round_trip() {
        let data = b"hello world \x00\x01\xff";
        let enc = base64_encode(data);
        assert_eq!(base64_decode(&enc).unwrap(), data);
    }

    fn base64_encode(data: &[u8]) -> String {
        const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for chunk in data.chunks(3) {
            let b = [
                chunk.get(0).copied().unwrap_or(0),
                chunk.get(1).copied().unwrap_or(0),
                chunk.get(2).copied().unwrap_or(0),
            ];
            let n = (b[0] as u32) << 16 | (b[1] as u32) << 8 | b[2] as u32;
            out.push(TABLE[((n >> 18) & 63) as usize] as char);
            out.push(TABLE[((n >> 12) & 63) as usize] as char);
            if chunk.len() > 1 {
                out.push(TABLE[((n >> 6) & 63) as usize] as char);
            } else {
                out.push('=');
            }
            if chunk.len() > 2 {
                out.push(TABLE[(n & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
        out
    }

    #[test]
    fn wav_parse_16k() {
        // 16 kHz mono 16-bit, 100-sample sine
        let rate = 16000u32;
        let n = 100;
        let mut pcm = Vec::with_capacity(n * 2);
        for i in 0..n {
            let v = (i as f32 * 440.0 * std::f32::consts::TAU / rate as f32).sin() * 0.5;
            pcm.extend_from_slice(&((v * 32767.0) as i16).to_le_bytes());
        }
        let mut wav = Vec::new();
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&((36 + pcm.len()) as u32).to_le_bytes());
        wav.extend_from_slice(b"WAVE");
        wav.extend_from_slice(b"fmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&rate.to_le_bytes());
        wav.extend_from_slice(&(rate * 2).to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&(pcm.len() as u32).to_le_bytes());
        wav.extend_from_slice(&pcm);
        let f = wav_to_f32(&wav).unwrap();
        assert_eq!(f.len(), n);
        assert!(f.iter().all(|v| v.abs() <= 1.0));
        assert!((f[0..10].iter().map(|v| v.abs()).sum::<f32>()) > 0.0);
    }

    #[test]
    fn multipart_picks_file_part() {
        let boundary = "BOUND";
        let file = b"\xff\xfbdummydata";
        let mut body = Vec::new();
        body.extend_from_slice(&format!("--{boundary}\r\ncontent-disposition: form-data; name=\"model\"\r\n\r\nparakeet\r\n").into_bytes());
        body.extend_from_slice(&format!("--{boundary}\r\ncontent-disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\ncontent-type: audio/wav\r\n\r\n").into_bytes());
        body.extend_from_slice(file);
        body.extend_from_slice(&format!("\r\n--{boundary}--\r\n").into_bytes());
        let got = multipart_file(&format!("multipart/form-data; boundary={boundary}"), &body).unwrap();
        assert_eq!(got, file);
    }

    #[test]
    fn extract_audio_json_base64() {
        // A real minimal 16 kHz mono 16-bit WAV (matches `wav_parse_16k`'s shape).
        let rate = 16000u32;
        let pcm: Vec<u8> = (0..100i16).flat_map(|i| (i * 8i16).to_le_bytes()).collect();
        let mut wav = Vec::new();
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&((36 + pcm.len()) as u32).to_le_bytes());
        wav.extend_from_slice(b"WAVE");
        wav.extend_from_slice(b"fmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&rate.to_le_bytes());
        wav.extend_from_slice(&(rate * 2).to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&(pcm.len() as u32).to_le_bytes());
        wav.extend_from_slice(&pcm);
        let b64 = base64_encode(&wav);
        let body = format!("{{\"audio_base64\":\"{b64}\"}}");
        let f = extract_audio(None, body.as_bytes()).unwrap();
        assert_eq!(f.len(), 100);
        assert!(f.iter().all(|v| v.abs() <= 1.0));
    }

    #[test]
    fn resample_preserves_len_at_16k() {
        let a = vec![1.0f32; 16000];
        let b = resample(&a, 8000, 16000, 1);
        assert_eq!(b.len(), 32000);
        assert!(b.iter().all(|&x| (x - 1.0).abs() < 1e-6));
    }
}