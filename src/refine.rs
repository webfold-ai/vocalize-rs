//! LLM refinement seam — intent corrections + summaries via a persistent sidecar.
//!
//! vocalize stays lean and model-agnostic: it does **not** link an LLM. Instead — exactly
//! like [`crate::mic`] spawns a system recorder and reads its stdout — [`SidecarRefiner`]
//! spawns a persistent inference process (e.g. peregrine's `gguf-compare serve <model>`)
//! and talks to it over a one-JSON-object-per-line protocol on stdin/stdout. The model
//! loads once; each request is a round-trip. If no sidecar is configured, or it fails or
//! stalls, the refiner is simply *unavailable* and callers keep the raw rule-based
//! transcript — dictation never breaks because the LLM is absent.
//!
//! Protocol (one JSON object per line, UTF-8; the sidecar must flush after each line):
//! ```text
//!   ← sidecar, once on startup after the model is loaded:  {"ready":true}
//!   → request:   {"task":"correct"|"summarize","text":"…","context":"…"}
//!   ← response:  {"ok":true,"text":"…"}   or   {"ok":false,"error":"…"}
//! ```
//! Requests are strictly serialized (one outstanding at a time), so the single reader
//! thread's next line is always this request's response. Non-JSON lines (model banners,
//! logs) are tolerated and skipped while waiting.

use anyhow::Context;
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::thread;
use std::time::{Duration, Instant};

/// What kind of refinement to ask the sidecar for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Task {
    /// Apply spoken corrections ("actually, I meant…", "wait no") and clean disfluencies,
    /// preserving meaning. The sidecar returns the corrected text.
    Correct,
    /// Produce a short higher-level summary / outline of the text so far.
    Summarize,
}

impl Task {
    fn as_str(self) -> &'static str {
        match self {
            Task::Correct => "correct",
            Task::Summarize => "summarize",
        }
    }
}

/// A text-refinement backend. Methods return `None` whenever the backend is unavailable or
/// errors, so callers fall back to the raw transcript without special-casing.
pub trait Refiner {
    /// Send `text` (with optional prior `context`) for `task`; `None` on any failure.
    fn refine(&mut self, task: Task, text: &str, context: &str) -> Option<String>;
    /// Is the backend currently usable? (Spawned, handshook, not degraded.)
    fn available(&self) -> bool;

    fn correct(&mut self, text: &str, context: &str) -> Option<String> {
        self.refine(Task::Correct, text, context)
    }
    fn summarize(&mut self, text: &str) -> Option<String> {
        self.refine(Task::Summarize, text, "")
    }
}

/// A refiner that is never available — the default when no sidecar is configured.
pub struct NullRefiner;
impl Refiner for NullRefiner {
    fn refine(&mut self, _t: Task, _text: &str, _ctx: &str) -> Option<String> {
        None
    }
    fn available(&self) -> bool {
        false
    }
}

/// How long to wait for the sidecar to load its model and announce `{"ready":true}`.
const READY_TIMEOUT: Duration = Duration::from_secs(180);
/// Per-request response timeout (generation only — load is covered by the ready handshake).
/// A slower-than-this sidecar degrades to "unavailable" rather than freezing dictation.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);

/// Spawns a persistent inference process and speaks the line protocol to it.
pub struct SidecarRefiner {
    child: Child,
    stdin: ChildStdin,
    rx: Receiver<String>,
    available: bool,
    ready_timeout: Duration,
    request_timeout: Duration,
}

impl SidecarRefiner {
    /// Spawn `cmdline` via `sh -c` (so arguments/quoting work naturally), wire up a reader
    /// thread, and wait for the ready handshake. Errors if the process can't start or never
    /// announces readiness within [`READY_TIMEOUT`].
    pub fn spawn(cmdline: &str) -> anyhow::Result<Self> {
        Self::spawn_with(cmdline, READY_TIMEOUT, REQUEST_TIMEOUT)
    }

    /// Like [`Self::spawn`] but with explicit timeouts (used by tests to fail fast).
    pub fn spawn_with(
        cmdline: &str,
        ready_timeout: Duration,
        request_timeout: Duration,
    ) -> anyhow::Result<Self> {
        let mut child = Command::new("sh")
            .arg("-c")
            .arg(cmdline)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .with_context(|| format!("spawn refiner sidecar: `{cmdline}`"))?;
        let stdin = child.stdin.take().expect("child stdin was piped");
        let stdout = child.stdout.take().expect("child stdout was piped");

        // One reader thread turns the child's stdout lines into channel messages. When the
        // child exits, stdout EOFs, the thread ends, `tx` drops, and `recv_timeout` reports
        // `Disconnected` — so a dead sidecar surfaces immediately, not after a timeout.
        let (tx, rx) = mpsc::channel::<String>();
        thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                let Ok(l) = line else { break };
                if tx.send(l).is_err() {
                    break;
                }
            }
        });

        let mut me = Self {
            child,
            stdin,
            rx,
            available: true,
            ready_timeout,
            request_timeout,
        };
        me.await_ready()?;
        Ok(me)
    }

    /// Block until a `{"ready":true}` line arrives (skipping any banner/log lines) or the
    /// ready deadline passes.
    fn await_ready(&mut self) -> anyhow::Result<()> {
        let deadline = Instant::now() + self.ready_timeout;
        loop {
            let remaining = deadline
                .checked_duration_since(Instant::now())
                .ok_or_else(|| anyhow::anyhow!("sidecar never became ready"))?;
            let line = self
                .rx
                .recv_timeout(remaining)
                .map_err(|e| anyhow::anyhow!("sidecar ready handshake failed: {e}"))?;
            if json_bool(&line, "ready") == Some(true) {
                return Ok(());
            }
            // else: a banner/log line — keep waiting for the ready signal.
        }
    }

    /// Mark the sidecar unusable (once), log why, and kill the child. All later calls no-op.
    fn degrade(&mut self, why: &str) {
        if self.available {
            eprintln!("⚠ refiner sidecar degraded ({why}); continuing without LLM.");
            self.available = false;
            let _ = self.child.kill();
        }
    }
}

impl Refiner for SidecarRefiner {
    fn available(&self) -> bool {
        self.available
    }

    fn refine(&mut self, task: Task, text: &str, context: &str) -> Option<String> {
        if !self.available {
            return None;
        }
        let req = serde_json::json!({
            "task": task.as_str(),
            "text": text,
            "context": context,
        });
        if writeln!(self.stdin, "{req}")
            .and_then(|_| self.stdin.flush())
            .is_err()
        {
            self.degrade("write to sidecar failed");
            return None;
        }

        let deadline = Instant::now() + self.request_timeout;
        loop {
            let remaining = match deadline.checked_duration_since(Instant::now()) {
                Some(r) => r,
                None => {
                    self.degrade("response timeout");
                    return None;
                }
            };
            match self.rx.recv_timeout(remaining) {
                Ok(line) => match serde_json::from_str::<serde_json::Value>(&line) {
                    Ok(v) => match v.get("ok").and_then(|b| b.as_bool()) {
                        Some(true) => {
                            return v
                                .get("text")
                                .and_then(|t| t.as_str())
                                .map(str::to_string)
                        }
                        Some(false) => {
                            let err = v.get("error").and_then(|e| e.as_str()).unwrap_or("unknown");
                            eprintln!("⚠ refiner error: {err}");
                            return None;
                        }
                        // JSON without an `ok` field (e.g. a stray banner) — keep waiting.
                        None => {}
                    },
                    // Non-JSON line (model log) — skip and keep waiting.
                    Err(_) => {}
                },
                Err(RecvTimeoutError::Timeout) => {
                    self.degrade("response timeout");
                    return None;
                }
                Err(RecvTimeoutError::Disconnected) => {
                    self.degrade("sidecar exited");
                    return None;
                }
            }
        }
    }
}

impl Drop for SidecarRefiner {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Parse `line` as a JSON object and read a boolean field. `None` if not JSON / absent.
fn json_bool(line: &str, key: &str) -> Option<bool> {
    serde_json::from_str::<serde_json::Value>(line)
        .ok()
        .and_then(|v| v.get(key).and_then(|b| b.as_bool()))
}

/// Build a refiner from an optional command line: `Some(cmd)` → try to spawn a sidecar
/// (falling back to `NullRefiner` on failure); `None` → `NullRefiner`. Always returns a
/// usable boxed `Refiner`, so callers never have to handle the absent case specially.
pub fn from_command(cmdline: Option<&str>) -> Box<dyn Refiner> {
    match cmdline {
        Some(cmd) if !cmd.trim().is_empty() => match SidecarRefiner::spawn(cmd) {
            Ok(r) => {
                eprintln!("✓ refiner sidecar ready: `{cmd}`");
                Box::new(r)
            }
            Err(e) => {
                eprintln!("⚠ refiner sidecar unavailable ({e}); continuing without LLM.");
                Box::new(NullRefiner)
            }
        },
        _ => Box::new(NullRefiner),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn have(cmd: &str) -> bool {
        Command::new(cmd)
            .arg("--version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    }

    /// A flushing mock sidecar: announces readiness, then echoes a canned reply per request.
    /// `python3 -u` guarantees unbuffered stdout (a piped shell `printf` may withhold lines).
    fn mock_cmd() -> Option<String> {
        if !have("python3") {
            return None;
        }
        let dir = std::env::temp_dir();
        let path = dir.join(format!("vocalize_refine_mock_{}.py", std::process::id()));
        let script = "import sys, json\n\
             print('{\"ready\":true}', flush=True)\n\
             for line in sys.stdin:\n\
             \x20   req = json.loads(line)\n\
             \x20   out = req['task'].upper() + ':' + req['text']\n\
             \x20   print(json.dumps({'ok': True, 'text': out}), flush=True)\n";
        std::fs::write(&path, script).ok()?;
        Some(format!("python3 -u {}", path.display()))
    }

    #[test]
    fn null_refiner_is_unavailable() {
        let mut r = NullRefiner;
        assert!(!r.available());
        assert_eq!(r.correct("hi", ""), None);
        assert_eq!(r.summarize("hi"), None);
    }

    #[test]
    fn from_command_none_is_null() {
        let mut r = from_command(None);
        assert!(!r.available());
        assert_eq!(r.correct("hi", ""), None);
    }

    #[test]
    fn sidecar_roundtrip() {
        let Some(cmd) = mock_cmd() else {
            eprintln!("skipping sidecar_roundtrip: no python3");
            return;
        };
        let mut r = SidecarRefiner::spawn_with(
            &cmd,
            Duration::from_secs(10),
            Duration::from_secs(10),
        )
        .expect("spawn mock sidecar");
        assert!(r.available());
        assert_eq!(r.correct("hello", ""), Some("CORRECT:hello".to_string()));
        assert_eq!(r.summarize("a b c"), Some("SUMMARIZE:a b c".to_string()));
    }

    #[test]
    fn sidecar_failure_falls_back_fast() {
        // A command that exits without ever announcing readiness must error promptly
        // (channel disconnect), not hang until the ready timeout.
        let start = Instant::now();
        let r = SidecarRefiner::spawn_with("exit 1", Duration::from_secs(10), Duration::from_secs(10));
        assert!(r.is_err());
        assert!(start.elapsed() < Duration::from_secs(5), "should fail fast on dead sidecar");
    }
}
