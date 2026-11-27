//! vocalize-serve — the voicefold floor server (feature `cloud`).
//!
//! Boots the ASR engine + memory + optional LLM/TTS clients, then serves the
//! floor routes on `bedrock::Router`:
//!
//!   /health, /v1/models, /v1/transcriptions, /v1/chat/completions,
//!   /v1/audio/speech, /v1/memory{,/search,/recent}, /mcp
//!
//! Env: `VOCALIZE_ADDR` (default `127.0.0.1:8080`), `VOCALIZE_MODEL_DIR`
//! (parakeet model dir; absent → frontend stub), the LLM provider set
//! (`VOCALIZE_LLM_PROVIDER` = local/kimi/zai/minimax/any-base_url,
//! `VOCALIZE_LLM_BASE_URL`, `VOCALIZE_LLM_API_KEY`, `VOCALIZE_LLM_MODEL`),
//! `VOCALIZE_TTS_BASE_URL` / `VOCALIZE_TTS_MODEL`, `VOCALIZE_ASR_MODEL`,
//! `VOCALIZE_MEMORY_DIR`.

use vocalize::serve;
use vocalize::serve::SharedState;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let addr = std::env::var("VOCALIZE_ADDR").unwrap_or_else(|_| "127.0.0.1:8080".into());
    let state: SharedState = serve::state_from_env();
    let router = serve::router(state.clone());
    eprintln!(
        "vocalize-serve listening on http://{addr} (asr={}, llm={}, tts={})",
        state.asr_model,
        state.llm.as_ref().map(|c| c.provider.name.as_str()).unwrap_or("none"),
        if state.tts.is_some() { "on" } else { "off" }
    );
    bedrock::serve(addr, router).await?;
    Ok(())
}