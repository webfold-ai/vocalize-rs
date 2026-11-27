//! Live microphone capture with **no audio-library linkage**.
//!
//! Linking ALSA/PulseAudio (what cpal does) chains the build to system C libraries
//! and their packaging — exactly the kind of breakage we want to be immune to. So we
//! don't link anything: we spawn whatever recorder is already on the system and read
//! raw 16 kHz mono S16LE PCM from its stdout. The binary stays pure Rust and just
//! reads bytes from a pipe.
//!
//! Backend is auto-detected (pw-record → arecord → parecord → sox); override with
//! `$VOCALIZE_RECORDER`. Each is asked to emit 16 kHz mono S16LE, so resampling and
//! downmixing happen in the (battle-tested) system tool, not here.

use anyhow::{anyhow, Context, Result};
use std::io::{BufRead, Read, Write};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread;

struct Backend {
    prog: &'static str,
    args: &'static [&'static str],
}

/// Recorders that emit raw S16LE @ 16 kHz mono to stdout, most-reliable first.
const BACKENDS: &[Backend] = &[
    Backend { prog: "pw-record", args: &["--rate=16000", "--channels=1", "--format=s16", "-"] },
    Backend { prog: "arecord", args: &["-q", "-f", "S16_LE", "-c", "1", "-r", "16000", "-t", "raw"] },
    Backend { prog: "parecord", args: &["--rate=16000", "--channels=1", "--format=s16le", "--raw"] },
    Backend {
        prog: "sox",
        args: &["-q", "-d", "-t", "raw", "-r", "16000", "-c", "1", "-b", "16", "-e", "signed-integer", "-"],
    },
];

fn on_path(prog: &str) -> bool {
    std::env::var_os("PATH").is_some_and(|paths| {
        std::env::split_paths(&paths).any(|d| d.join(prog).is_file())
    })
}

/// Pick the recorder: `$VOCALIZE_RECORDER` if set, else the first one found on PATH.
fn pick_backend() -> Result<&'static Backend> {
    if let Ok(name) = std::env::var("VOCALIZE_RECORDER") {
        return BACKENDS
            .iter()
            .find(|b| b.prog == name)
            .ok_or_else(|| anyhow!("VOCALIZE_RECORDER={name} is not one of: pw-record, arecord, parecord, sox"));
    }
    BACKENDS
        .iter()
        .find(|b| on_path(b.prog))
        .ok_or_else(|| anyhow!("no recorder found on PATH (need one of: pw-record, arecord, parecord, sox)"))
}

/// Name of the recorder backend that will be used, for a banner.
pub fn backend_name() -> Result<String> {
    Ok(pick_backend()?.prog.to_string())
}

/// Record from the default input until the user presses Enter; return 16 kHz mono f32.
pub fn record_until_enter() -> Result<Vec<f32>> {
    record_until(|| {
        let mut line = String::new();
        let _ = std::io::stdin().lock().read_line(&mut line);
    })
}

/// Record until `stop` returns, then return the captured audio as 16 kHz mono f32 in
/// [-1, 1]. The recorder runs as a child process; `stop` runs on the calling thread
/// while a reader thread drains the child's stdout. When `stop` returns, the child is
/// killed and the bytes decoded.
pub fn record_until(stop: impl FnOnce()) -> Result<Vec<f32>> {
    let backend = pick_backend()?;
    let mut child = Command::new(backend.prog)
        .args(backend.args)
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .with_context(|| format!("spawn recorder `{}`", backend.prog))?;
    let mut stdout = child.stdout.take().expect("child stdout was piped");

    let buf = Arc::new(Mutex::new(Vec::<u8>::new()));
    let reader = {
        let buf = Arc::clone(&buf);
        thread::spawn(move || {
            let mut chunk = [0u8; 8192];
            loop {
                match stdout.read(&mut chunk) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => buf.lock().unwrap().extend_from_slice(&chunk[..n]),
                }
            }
        })
    };

    stop(); // blocks (e.g. on Enter) while audio accumulates
    let _ = child.kill();
    let _ = child.wait();
    let _ = reader.join();

    let bytes = buf.lock().map_err(|_| anyhow!("capture buffer poisoned"))?;
    // S16LE → f32 in [-1, 1].
    let samples = bytes
        .chunks_exact(2)
        .map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0)
        .collect();
    Ok(samples)
}

/// Print a prompt without a trailing newline and flush, so it appears immediately.
pub fn prompt(msg: &str) {
    print!("{msg}");
    let _ = std::io::stdout().flush();
}

/// **Live streaming capture**: spawn the recorder and deliver `chunk_samples`-sized
/// 16 kHz mono f32 chunks via `on_chunk` *as they arrive* (i.e. every `chunk_ms` of
/// wall time, give or take a syscall). Returns when the user presses Enter — what the
/// caller then sees from the engine's accumulated state is the committed transcript.
pub fn record_streaming<F: FnMut(&[f32])>(chunk_samples: usize, mut on_chunk: F) -> Result<()> {
    use std::sync::atomic::{AtomicBool, Ordering};
    let backend = pick_backend()?;
    let mut child = Command::new(backend.prog)
        .args(backend.args)
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .with_context(|| format!("spawn recorder `{}`", backend.prog))?;
    let mut stdout = child.stdout.take().expect("child stdout was piped");

    // Stdin watcher: parks on read_line, flips the stop flag when the user hits Enter.
    // The thread exits naturally once the newline arrives, so the lock is released and
    // the next call here gets a fresh stdin grab — no leak across loop iterations.
    let stop = Arc::new(AtomicBool::new(false));
    let stop_set = Arc::clone(&stop);
    thread::spawn(move || {
        let mut line = String::new();
        let _ = std::io::stdin().lock().read_line(&mut line);
        stop_set.store(true, Ordering::SeqCst);
    });

    let bytes_per_chunk = chunk_samples * 2; // S16LE
    let mut buf = vec![0u8; bytes_per_chunk];
    let mut pos = 0usize;
    while !stop.load(Ordering::SeqCst) {
        match stdout.read(&mut buf[pos..]) {
            Ok(0) => break, // EOF
            Ok(n) => {
                pos += n;
                if pos == bytes_per_chunk {
                    let chunk: Vec<f32> = buf
                        .chunks_exact(2)
                        .map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0)
                        .collect();
                    on_chunk(&chunk);
                    pos = 0;
                }
            }
            Err(_) => break,
        }
    }
    let _ = child.kill();
    let _ = child.wait();
    Ok(())
}
