//! C ABI over the [`SttEngine`](crate::engine::SttEngine) trait, for embedding
//! vocalize in non-Rust hosts — primarily the Android keyboard's JNI layer.
//!
//! # Ownership / lifetime contract (the host must honour these)
//!
//! * A `*mut VocalizeEngine` is created by exactly one of the `vocalize_new_*`
//!   constructors and destroyed by exactly one [`vocalize_free`]. After
//!   `vocalize_free` the pointer is dangling — do not touch it again.
//! * Every `*mut c_char` returned by [`vocalize_push_audio`] / [`vocalize_finalize`]
//!   is a heap UTF-8 C string owned by the caller. Free each with
//!   [`vocalize_string_free`]. A NULL return means "no text / error" and must NOT
//!   be freed.
//! * The engine is NOT thread-safe. Drive one handle from one thread (or
//!   serialise externally). Distinct handles on distinct threads are fine.
//!
//! Every entry point is panic-safe: an inner panic is caught and surfaced as a
//! NULL / no-op result plus a message retrievable via [`vocalize_last_error`],
//! never an unwind across the `extern "C"` boundary.

use crate::engine::{
    ParakeetStreamingEngine, SsmStreamingEngine, SttEngine, WhisperRotorEngine,
};
use std::cell::RefCell;
use std::ffi::{c_char, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;

/// Opaque handle: a boxed streaming engine. The concrete model (whisper-rotor,
/// parakeet, ssm) is erased behind `dyn SttEngine`, so the host code path is
/// identical regardless of which `vocalize_new_*` built it.
pub struct VocalizeEngine {
    inner: Box<dyn SttEngine>,
}

thread_local! {
    /// Last error message for the calling thread. Set on any failed constructor
    /// or caught panic; read (and cleared) via `vocalize_last_error`.
    static LAST_ERROR: RefCell<Option<CString>> = const { RefCell::new(None) };
}

fn set_last_error(msg: impl Into<String>) {
    let c = CString::new(msg.into()).unwrap_or_else(|_| CString::new("error").unwrap());
    LAST_ERROR.with(|e| *e.borrow_mut() = Some(c));
}

/// Run `f`, catching panics. On panic, record `ctx` as the last error and
/// return `fallback`.
fn guard<T>(ctx: &str, fallback: T, f: impl FnOnce() -> T) -> T {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(v) => v,
        Err(_) => {
            set_last_error(format!("panic in {ctx}"));
            fallback
        }
    }
}

fn into_handle(inner: Box<dyn SttEngine>) -> *mut VocalizeEngine {
    Box::into_raw(Box::new(VocalizeEngine { inner }))
}

/// Move an owned `String` into a heap C string the caller must free with
/// `vocalize_string_free`. Transcripts never contain interior NULs, but if one
/// somehow appears we truncate at it rather than fail.
fn to_c_string(s: String) -> *mut c_char {
    let bytes = s.into_bytes();
    let cut = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    match CString::new(&bytes[..cut]) {
        Ok(c) => c.into_raw(),
        Err(_) => ptr::null_mut(),
    }
}

/// # Safety
/// `p` must be NULL or a valid NUL-terminated C string that stays valid for the
/// duration of the call.
unsafe fn cstr_to_str<'a>(p: *const c_char) -> Option<&'a str> {
    if p.is_null() {
        return None;
    }
    CStr::from_ptr(p).to_str().ok()
}

// ───────────────────────────── constructors ─────────────────────────────
//
// Each returns a non-NULL handle on success, or NULL on failure (bad path,
// model load error, panic). On NULL, call `vocalize_last_error` for details.

/// Whisper-tiny.en on the rotor backbone. `model_dir` must contain
/// `model.safetensors`, `melfilters.bytes`, and `tokenizer.json`.
///
/// # Safety
/// `model_dir` must be NULL or a valid NUL-terminated UTF-8 path.
#[no_mangle]
pub unsafe extern "C" fn vocalize_new_whisper(model_dir: *const c_char) -> *mut VocalizeEngine {
    guard("vocalize_new_whisper", ptr::null_mut(), || {
        let Some(dir) = cstr_to_str(model_dir) else {
            set_last_error("model_dir is NULL or not valid UTF-8");
            return ptr::null_mut();
        };
        match WhisperRotorEngine::load_from_dir(dir) {
            Ok(e) => into_handle(Box::new(e)),
            Err(err) => {
                set_last_error(format!("whisper load_from_dir({dir}): {err}"));
                ptr::null_mut()
            }
        }
    })
}

/// Parakeet FastConformer (streaming). `model_dir` is the Parakeet model
/// directory (weights + vocab).
///
/// # Safety
/// `model_dir` must be NULL or a valid NUL-terminated UTF-8 path.
#[no_mangle]
pub unsafe extern "C" fn vocalize_new_parakeet(model_dir: *const c_char) -> *mut VocalizeEngine {
    guard("vocalize_new_parakeet", ptr::null_mut(), || {
        let Some(dir) = cstr_to_str(model_dir) else {
            set_last_error("model_dir is NULL or not valid UTF-8");
            return ptr::null_mut();
        };
        match ParakeetStreamingEngine::load_from_dir(dir) {
            Ok(e) => into_handle(Box::new(e)),
            Err(err) => {
                set_last_error(format!("parakeet load_from_dir({dir}): {err}"));
                ptr::null_mut()
            }
        }
    })
}

/// Sovereign streaming SSM/rotor acoustic model + char-CTC. `model_path` points
/// at the safetensors checkpoint (its `.norm` CMVN sidecar is loaded alongside).
///
/// # Safety
/// `model_path` must be NULL or a valid NUL-terminated UTF-8 path.
#[no_mangle]
pub unsafe extern "C" fn vocalize_new_ssm(model_dir: *const c_char) -> *mut VocalizeEngine {
    guard("vocalize_new_ssm", ptr::null_mut(), || {
        let Some(dir) = cstr_to_str(model_dir) else {
            set_last_error("model_dir is NULL or not valid UTF-8");
            return ptr::null_mut();
        };
        // Dir-based like whisper/parakeet: the SSM/rotor checkpoint is
        // `{dir}/model.safetensors` (+ its `.norm` CMVN sidecar alongside).
        let st = format!("{dir}/model.safetensors");
        match SsmStreamingEngine::load(&st) {
            Ok(e) => into_handle(Box::new(e)),
            Err(err) => {
                set_last_error(format!("ssm load({st}): {err}"));
                ptr::null_mut()
            }
        }
    })
}

// ───────────────────────────── operations ─────────────────────────────

/// Feed 16 kHz mono f32 samples; returns the current provisional transcript as a
/// heap C string (free with `vocalize_string_free`). Returns NULL on
/// NULL/invalid engine or panic.
///
/// # Safety
/// `engine` must be a live handle from a `vocalize_new_*` constructor. `samples`
/// must point to `len` readable `f32`s (or be NULL when `len == 0`).
#[no_mangle]
pub unsafe extern "C" fn vocalize_push_audio(
    engine: *mut VocalizeEngine,
    samples: *const f32,
    len: usize,
) -> *mut c_char {
    if engine.is_null() {
        set_last_error("vocalize_push_audio: NULL engine");
        return ptr::null_mut();
    }
    let eng = &mut *engine;
    let slice: &[f32] = if samples.is_null() || len == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(samples, len)
    };
    guard("vocalize_push_audio", ptr::null_mut(), || {
        to_c_string(eng.inner.push_audio(slice))
    })
}

/// Non-destructive live partial of the audio buffered so far (utterance-at-a-time
/// engines re-decode the growing buffer; frame-incremental engines return "").
/// Free the result with `vocalize_string_free`.
///
/// # Safety
/// `engine` must be a live handle from a `vocalize_new_*` constructor.
#[no_mangle]
pub unsafe extern "C" fn vocalize_partial(engine: *mut VocalizeEngine) -> *mut c_char {
    if engine.is_null() {
        set_last_error("vocalize_partial: NULL engine");
        return ptr::null_mut();
    }
    let eng = &mut *engine;
    guard("vocalize_partial", ptr::null_mut(), || {
        to_c_string(eng.inner.partial())
    })
}

/// End of utterance → stabilized final transcript as a heap C string (free with
/// `vocalize_string_free`). Returns NULL on NULL/invalid engine or panic.
///
/// # Safety
/// `engine` must be a live handle from a `vocalize_new_*` constructor.
#[no_mangle]
pub unsafe extern "C" fn vocalize_finalize(engine: *mut VocalizeEngine) -> *mut c_char {
    if engine.is_null() {
        set_last_error("vocalize_finalize: NULL engine");
        return ptr::null_mut();
    }
    let eng = &mut *engine;
    guard("vocalize_finalize", ptr::null_mut(), || {
        to_c_string(eng.inner.finalize())
    })
}

/// Reset engine state to begin a fresh utterance (keeps the loaded model).
///
/// # Safety
/// `engine` must be a live handle from a `vocalize_new_*` constructor.
#[no_mangle]
pub unsafe extern "C" fn vocalize_reset(engine: *mut VocalizeEngine) {
    if engine.is_null() {
        return;
    }
    let eng = &mut *engine;
    guard("vocalize_reset", (), || eng.inner.reset());
}

/// Destroy an engine handle and free its model. After this the pointer is
/// dangling. NULL is ignored.
///
/// # Safety
/// `engine` must be NULL or a handle from a `vocalize_new_*` constructor that has
/// not already been freed.
#[no_mangle]
pub unsafe extern "C" fn vocalize_free(engine: *mut VocalizeEngine) {
    if engine.is_null() {
        return;
    }
    drop(Box::from_raw(engine));
}

/// Free a C string previously returned by `vocalize_push_audio` / `_partial` /
/// `_finalize`. NULL is ignored.
///
/// # Safety
/// `s` must be NULL or a pointer returned by one of those functions, freed once.
#[no_mangle]
pub unsafe extern "C" fn vocalize_string_free(s: *mut c_char) {
    if s.is_null() {
        return;
    }
    drop(CString::from_raw(s));
}

/// Borrow this thread's last error message (NULL if none). The pointer is valid
/// only until the next vocalize call on this thread — copy it out immediately.
/// Does not transfer ownership; do NOT free it.
#[no_mangle]
pub extern "C" fn vocalize_last_error() -> *const c_char {
    LAST_ERROR.with(|e| {
        e.borrow()
            .as_ref()
            .map_or(ptr::null(), |c| c.as_ptr())
    })
}

/// Crate version string (static, NUL-terminated). Handy for the host to confirm
/// it linked the library it expects. Do NOT free.
#[no_mangle]
pub extern "C" fn vocalize_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr() as *const c_char
}
