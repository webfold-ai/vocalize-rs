# vocalize — Architecture

Local, real-time, **pure-Rust** speech-to-text and on-device intent refinement. No cloud, no
Python, no PyTorch/ONNX/BLAS, **no linked audio library**. One Rust core runs on the desktop (CPU,
INT8+AVX2) and on mobile (NPU, via a C-ABI into a FUTO-keyboard fork — `../vocalize-keyboard`).

> The one-line thesis: **speech becomes the answer by *collapse*, not by autoregressive generation.**
> A non-autoregressive acoustic engine reads the whole utterance out in one parallel pass, and a
> microsecond local operator resolves spoken corrections — both are "read the answer," never "loop to
> it." See [DESIGN-VS-LEGACY.md](DESIGN-VS-LEGACY.md) for the point-by-point contrast with legacy ASR.

---

## 1. System overview

```mermaid
flowchart TD
    SRC["audio source<br/>file (flac/mp3/wav) · live mic"] --> DEC
    DEC["decode → 16 kHz mono f32<br/>(transcode / hound · or pw-record stdout)"] --> MEL
    MEL["DSP frontend<br/>log-mel (real FFT, no matmul)"] --> ENG
    ENG["STT engine (SttEngine trait)<br/>encoder → NON-autoregressive decode"] --> RAW
    RAW["raw transcript"] --> REF
    REF["collapse refiner<br/>voice commands + spoken corrections<br/>(~2 µs, one pass, no LLM)"] --> DOC
    DOC["text / running document"]

    classDef hot fill:#0b3,stroke:#070,color:#fff;
    class ENG,REF hot;
```

Every stage is CPU, pure Rust, offline. The two green stages are the architectural bets: a
**non-autoregressive engine** and a **collapse refiner**.

---

## 2. The audio path — no linked audio library

vocalize links **zero** audio libraries. Binding ALSA/PulseAudio (what `cpal` does) would chain the
build to system C libraries and their packaging. Instead:

- **Live mic** (`src/mic.rs`): spawn a recorder already on the system and read raw 16 kHz mono S16LE
  PCM from its stdout. Backend auto-detected `pw-record → arecord → parecord → sox`; override with
  `$VOCALIZE_RECORDER`. The binary just reads bytes from a pipe.
- **Files** (`src/audio.rs` + the sovereign `../transcode` crate): FLAC/MP3 via `transcode` (zero C,
  no symphonia/ffmpeg), WAV via `hound`. Any rate/channels → 16 kHz mono (downmix + resample).

```mermaid
flowchart LR
    MIC["microphone"] --> REC["pw-record / arecord / …<br/>(system process)"]
    REC -- "S16LE PCM via stdout pipe" --> VOC["vocalize<br/>(reads bytes, no audio lib linked)"]
    FILE["file.flac / .mp3 / .wav"] --> TC["transcode / hound"] --> VOC
    VOC --> R16["16 kHz mono f32"]
```

Then `src/dsp.rs` computes the **log-mel spectrogram** with a real FFT (`realfft`) — no matmul, no GPU.

---

## 3. The engine layer — one trait, a map of engines

All engines implement one trait (`src/engine.rs`):

```rust
pub trait SttEngine {
    fn push_audio(&mut self, samples: &[f32]) -> String; // feed 16 kHz mono; returns running text
    fn finalize(&mut self) -> String;                    // end of utterance → final text
    fn partial(&mut self) -> String { String::new() }    // non-destructive live re-decode (mic)
    fn reset(&mut self);
}
```

Selection is a **HashMap of factories** (`src/main.rs`) — the "platonic" dispatch: one table, one
dispatch site, add an engine = add a line. (This mirrors the `x = B/U` idea — a value is a store read
at a key — see [DESIGN-VS-LEGACY.md §8](DESIGN-VS-LEGACY.md).)

```mermaid
flowchart TD
    CLI["CLI flags"] --> K{"key"}
    K -->|"default"| P["parakeet<br/>(non-autoregressive)"]
    K -->|"--whisper-rotor"| W["whisper-rotor<br/>(autoregressive, fallback)"]
    K -->|"--ssm / --model"| S["rotor-SSM<br/>(custom, research)"]
    P --> SUB
    W --> SUB
    S --> SUB
    SUB["shared substrate:<br/>INT8 + AVX2/AVX-VNNI matmul · rayon · pure Rust"]
```

| key | engine | model | decode | status |
|---|---|---|---|---|
| **`parakeet`** (default) | `ParakeetEngine` / `ParakeetStreamingEngine` | NVIDIA Parakeet TDT-CTC 110m / 0.6b | **non-autoregressive** (TDT / CTC) | ✅ production, also on mobile |
| `whisper-rotor` | `WhisperRotorEngine` | whisper-tiny.en (OpenAI weights) | autoregressive decoder | ✅ fallback (`--whisper-rotor`) |
| `rotor-ssm-*` | `AcousticEngine` / `SsmStreamingEngine` | custom diagonal-SSM + CTC | streaming O(1)/step | ⚙️ research (trainable; our own arch) |

All three load from `safetensors` (or GGML), re-encode weights to **INT8** at load, and run on the
shared AVX2/AVX-VNNI matmul substrate (`src/vnni.rs`, `src/q4_0.rs`) with `rayon`. No candle, no
PyTorch, no ONNX, no BLAS.

---

## 4. The core choice — non-autoregressive decode (the collapse)

This is the heart of it. **Parakeet is non-autoregressive**: the FastConformer encoder turns the whole
utterance into per-frame embeddings in one parallel pass, and the head reads tokens off the frames
without a generation loop.

### Parakeet FastConformer (`src/parakeet.rs`)

```mermaid
flowchart TD
    MEL["log-mel · 80 ch"] --> SUB["subsampling stem<br/>3× depthwise stride-2 conv → 8× downsample<br/>256 channels"]
    SUB --> B["17 × FastConformer block"]
    subgraph B1["one block (macaron)"]
      F1["½ FFN"] --> A["MHA — Transformer-XL relative-position<br/>8 heads · head_dim 64"]
      A --> C["conv module<br/>GLU → depthwise → BatchNorm"]
      C --> F2["½ FFN"]
    end
    B --> ENC["encoder frames · 12.5 Hz"]
    ENC --> TDT["TDT head<br/>token + duration, LSTM joint"]
    ENC --> CTC["CTC head<br/>per-frame argmax"]
    TDT --> COL["collapse duplicates · strip blanks"]
    CTC --> COL
    COL --> TOK["tokens → text"]
```

### Collapse vs staircase

```
NON-AUTOREGRESSIVE (parakeet)            AUTOREGRESSIVE (whisper / legacy)
─────────────────────────────           ─────────────────────────────────
encode whole utterance  ──┐             encode ──► decode tok1
                          │                          │ (needs tok1)
 all frames at once       │                          ▼
                          ▼                        decode tok2
 head reads every frame   │                          │ (needs tok2)
 in parallel  ────────────┘                          ▼
                                                   decode tok3  …  (a loop)
 ONE pass → the answer                     T sequential steps + KV cache
 "speed to the answer"                     "the staircase"
```

The encoder is the same cost either way; the win is the **decode**. The autoregressive decoder emits
token *t* only after token *t−1* (a sequential loop, growing KV cache); the non-autoregressive head
emits every token from the frames at once. That is *literally* "the answer is read out, not generated
one step at a time" — and it's why parakeet runs in real-time on a phone NPU and ~14–22× real-time on
a laptop CPU.

For true low-latency live, `ParakeetStreamingEngine` (`--parakeet-streaming`) is **frame-incremental**
(cache-aware encoder + streaming TDT): O(1)/step, no 30-second window, partials surface as audio
arrives. (The default batch engine instead re-decodes the buffer ~every 0.7 s for the live view — see
`ParakeetEngine::partial`.)

---

## 5. The collapse refiner — corrections without an LLM

Spoken corrections are **not** done by prompting a language model. They're a one-pass *collapse* over
the transcript (`src/commands.rs::apply_transcript`), ~**2.35 µs** per utterance, fully local,
deterministic.

A correction marker is a **flaw injection**: the words after it destructively cancel the matching
recent span, and the resolved intent collapses out.

```
"let's meet on Wednesday wait no I meant Tuesday."
                         └──────flaw──────┘ └span┘
   push:  let's meet on Wednesday
   flaw "wait no I meant" → cancel span.len() recent words ("Wednesday")
   strike replacement:    let's meet on Tuesday.        ← read out in one pass
```

```mermaid
flowchart LR
    T["transcript tokens"] --> W{"per token"}
    W -->|"correction lead<br/>(wait no I meant · make that · actually,)"| FLAW["cancel matching span<br/>+ strike replacement"]
    W -->|"command<br/>(scratch that · scratch everything · new line · cap that)"| CMD["apply edit"]
    W -->|"word"| PUSH["append"]
    FLAW --> DOC["resolved document"]
    CMD --> DOC
    PUSH --> DOC
```

- Markers: `scratch that` / `scratch everything` / `new line` / `cap that` (commands), and
  `wait no I meant X` / `make that Y` / `I mean Z` / `actually, W` (corrections).
- Filler-safe: bare "actually" (e.g. "I actually agree") is *not* a correction; only the comma form
  triggers. (Next depth: frequency/chord-matched cancellation so bare "actually" resolves by *type*.)
- There is **no LLM** in this path. An earlier prototype prompted a local language model to "fix the
  transcript" — seconds per commit, nondeterministic — and was removed: a correction is a *resolution*
  (a collapse), not a generation. Higher-level structuring (summaries) is a Path-native collapse to be
  built, not a 70-B-parameter oracle prompt.

See [DESIGN-VS-LEGACY.md §4](DESIGN-VS-LEGACY.md) for why this beats the cloud "ramble→structured" LLM.

---

## 6. The substrate & deployment

- **Compute**: weights INT8; the matmul is one hand-written dot kernel with a per-target fast path —
  x86 **AVX-VNNI `VPDPBUSD`** (→ AVX2 → scalar), aarch64 **NEON `sdot`** (`dot_i8_i8_neon`) — over
  `rayon` rows (`src/vnni.rs`, `src/q4_0.rs`). Pure Rust → rustc → LLVM. No BLAS, no native ML deps.
- **Weights**: read directly from `safetensors` (or GGML), re-encoded to INT8 at load. No framework
  runtime in the inference path.
- **Mobile**: the same Rust core is exposed via a C ABI (`src/ffi.rs`, built into a `cdylib`) and
  driven over JNI by a FUTO-keyboard fork (`../vocalize-keyboard`), cross-compiled for aarch64 — same
  parakeet engine, the NEON `sdot` substrate, long-form structured notes + diarization, on-device.

### 6.1 The INT8 matmul substrate (`vnni.rs`)

Every linear is `y = x·Wᵀ + b` with **INT8 weights loaded once** and **activations quantized
per-frame**. One output row is an int8×int8 dot, accumulated in int32, then dequantized:

```mermaid
flowchart LR
    X["activations f32"] --> Q["quantize per frame<br/>f32 → i8 + scale + Σ"]
    W["weights i8 (loaded once)<br/>stored u8 = i8+128"] --> DOT
    Q --> DOT["int8 × int8 → int32 dot<br/>x86: VPDPBUSD · arm: sdot · AVX2 · scalar"]
    DOT --> FIX["− 128·Σ activations<br/>(u8 bias correction)"]
    FIX --> DQ["× scale + bias → f32"]
    DQ --> Y["output row f32"]
    RAY["rayon — parallel over output rows"] -.-> DOT
```

`VPDPBUSD` (x86) and `sdot` (NEON) each do a 4-wide `u8×i8 → i32` multiply-add in **one** instruction
— the "hidden edge" of fast CPU INT8. Weights are stored `u8 = i8+128` so the `u8×i8` op applies; the
real dot is that result minus `128·Σactivations`.

### 6.2 Deployment — one core, two targets

```mermaid
flowchart TD
    subgraph MOB["mobile · vocalize-keyboard (FUTO fork)"]
      IME["IME / UI / mic (Kotlin)"] -->|"JNI"| BIND["C ABI · src/ffi.rs (cdylib)"]
      BIND -->|"text / partials"| IME
    end
    subgraph DESK["desktop · vocalize binary"]
      CLI2["CLI / mic loop (Rust)"]
    end
    BIND --> CORE["vocalize core (Rust)<br/>parakeet · DSP · collapse refiner"]
    CLI2 --> CORE
    CORE --> SUB["INT8 substrate<br/>x86 AVX-VNNI · aarch64 NEON sdot"]
```

---

## 7. Performance (measured on this laptop, no GPU)

| metric | value |
|---|---|
| parakeet 110m TDT — JFK 11 s | ~0.5–0.8 s → **14–22× real-time, RTF 0.05–0.075** |
| whisper-tiny.en (fallback) — JFK 11 s | 0.55 s → 19.9× real-time, RTF 0.05 |
| collapse refiner (corrections/commands) | **~2.35 µs / utterance**, one pass, no model |
| LLM sidecar correction (legacy path, removed) | ~1–2 **s** / utterance |
| RAM (resident) | ~150–250 MB (the INT8 model) |
| external ML/audio deps | **0** |

---

## 8. Module map (real files)

| file | lines | role |
|---|---|---|
| `parakeet.rs` | 2383 | FastConformer encoder + TDT/CTC heads (the default engine) |
| `whisper_rotor.rs` | 2645 | whisper-tiny.en reexpression on the INT8 substrate (fallback) |
| `engine.rs` | 841 | `SttEngine` trait + all engine impls |
| `model.rs` / `rotor.rs` / `scan.rs` / `ctc.rs` | 800/155/199/210 | custom diagonal-SSM + CTC acoustic model (research) |
| `commands.rs` | 375 | **the collapse refiner** (commands + spoken corrections) |
| `trinity.rs` | 131 | the hashmap trinity primitive (`HashTrinity` mirror) — names the merge faces |
| `dsp.rs` / `whisper_mel.rs` | 261/257 | log-mel frontends |
| `audio.rs` / `mic.rs` | 183/165 | audio decode (16 kHz mono) / mic capture (spawn recorder) |
| `vnni.rs` / `q4_0.rs` | 274/456 | AVX-VNNI INT8 matmul / Q4_0 quant kernels (the substrate) |
| `ffi.rs` | 280 | C ABI for the mobile (Android keyboard) build |
| `main.rs` | 499 | CLI + the engine-dispatch HashMap |

---

## 9. Deep dives

Component-level docs — the layers above, in depth:

| doc | what it covers |
|---|---|
| [parakeet-gpu.md](parakeet-gpu.md) | the parakeet **GPU** forward (cudarc + NVRTC-compiled kernels) — status + roadmap |
| [parakeet-gpu-bench.md](parakeet-gpu-bench.md) | parakeet GPU benchmark — head-to-head vs whisper.cpp CUDA on RTX 3060 + i5-1340P |
| [parakeet-0.6b-verify.md](parakeet-0.6b-verify.md) | verifying the 0.6b parakeet loaders end-to-end |
| [streaming-parakeet.md](streaming-parakeet.md) | frame-incremental streaming parakeet — state + roadmap |
| [streaming-ssm-spec.md](streaming-ssm-spec.md) | the custom diagonal-SSM + CTC acoustic model — design & training spec |
| [DESIGN-VS-LEGACY.md](DESIGN-VS-LEGACY.md) | the choices vs legacy ASR/ML, point by point |

---

## 10. Lineage

vocalize is the STT/product link of a larger framework (sanguine / peregrine). The architectural
commitments here — *collapse not generate*, *speed to the answer*, *coordinate-addressed `x = B/U`*,
*non-autoregressive*, *offline/sovereign* — are that framework applied to speech. The on-device,
non-autoregressive, no-cloud design is exactly the moat the industry is chasing (cf. Nothing's
cloud-bound "Essential Voice"); here it's the default. See [DESIGN-VS-LEGACY.md](DESIGN-VS-LEGACY.md).
