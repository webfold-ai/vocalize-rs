//! vocalize-mcp — MCP server over stdio (feature `cloud`).
//!
//! JSON-RPC 2.0, one message per line, same `dispatch` the `/mcp` HTTP route
//! uses. Tools: transcribe_file / transcribe_base64 / chat / memory_put /
//! memory_search / memory_recent.
//!
//! Env: `VOCALIZE_MODEL_DIR`, `VOCALIZE_LLM_*` (provider set),
//! `VOCALIZE_MEMORY_DIR`.

use vocalize::mcp::{self, McpContext};
use vocalize::serve;
use std::io::{BufRead, Write};

fn main() {
    let st = serve::state_from_env();
    let ctx = McpContext {
        engine: st.engine.clone(),
        memory: st.memory.clone(),
        llm: st.llm.clone(),
    };
    let stdin = std::io::stdin();
    let mut out = std::io::stdout();
    for line in stdin.lock().lines() {
        let line = match line {
            Ok(l) => l,
            Err(_) => break,
        };
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(resp) = mcp::dispatch(line, &ctx) {
            let _ = writeln!(out, "{resp}");
            let _ = out.flush();
        }
    }
}