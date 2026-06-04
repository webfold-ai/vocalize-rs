//! vocalize — local, real-time, pure-Rust speech-to-text dictation.
//!
//! Pipeline (all on CPU, all Rust → rustc → LLVM):
//!   audio → [dsp] log-mel frontend (FFT, no matmul)
//!         → [model] streaming SSM acoustic model + CTC head
//!         → [streaming] LocalAgreement self-revision
//!         → [commands] voice-command editing ("scratch that", …) → text
//!
//! The acoustic model is a fixed-size recurrent (diagonal SSM) network — O(1) state
//! per step, the right shape for streaming. Random-initialised today; weights slot in.

pub mod arch;
pub mod audio;
pub mod commands;
pub mod ctc;
pub mod dataset;
pub mod decode;
pub mod dsp;
pub mod engine;
/// C ABI over the `SttEngine` trait, for embedding vocalize in non-Rust hosts
/// (the Android keyboard's JNI layer). Built into the `cdylib` artifact.
pub mod ffi;
pub mod lm;
pub mod mic;
pub mod model;
/// LLM refinement seam: intent corrections + summaries via a persistent sidecar process
/// (no LLM linked into vocalize — it spawns one and speaks a JSON line protocol).
pub mod refine;
pub mod rotor;
pub mod scan;
pub mod streaming;

/// The hashmap trinity — one structure, the merge is the only freedom (Sanguine's
/// `HashTrinity.lean` / `THE_HASHMAP_PATH.md`). The four faces (Set/Map/Accumulator/Graph)
/// are `insert_with` at one of four merges; the codebase uses it to NAME the merge it's
/// already doing (an n-gram count is the B/U Accumulator face).
pub mod trinity;

/// whisper-tiny.en weights, loaded onto the rotor architecture (reexpression: same
/// matrices, attention recurrence form). See module docs for the design.
pub mod whisper_rotor;

/// Whisper-correct log-mel feature extractor (their filterbank, log10 norm,
/// 30-s pad). Required for accuracy from the whisper-tiny.en weights.
pub mod whisper_mel;

/// Whisper byte-level BPE detokenizer (id stream → UTF-8 text).
pub mod whisper_bpe;

/// whisper.cpp's GGML model-file loader. Translates pre-quantised weights
/// (F16 / Q8_0) into our `WhisperRotor` slots.
pub mod whisper_ggml;

/// Q4_0 block quantisation (4 bits per value, per-32-block f16 scale) + the
/// AVX2 direct-consume matmul kernel. The beat-whisper.cpp lever.
pub mod q4_0;

/// AVX-VNNI INT8×INT8 matmul (`VPDPBUSD`) with per-frame activation quant.
/// Whisper.cpp's hidden edge on Alder Lake+.
pub mod vnni;

/// Parakeet TDT-CTC-110M FastConformer model on our INT8+VNNI substrate.
/// Loader + Config + SentencePiece detokeniser + full encoder forward
/// (subsampling + 17 Conformer blocks with relpos MHA + conv module) + CTC
/// greedy decode. TDT decoder pending.
pub mod parakeet;

/// Parakeet on GPU — cudarc + NVRTC-compiled CUDA kernels. Behind the
/// `gpu` feature; default build stays pure-CPU.
#[cfg(feature = "gpu")]
pub mod parakeet_gpu;
