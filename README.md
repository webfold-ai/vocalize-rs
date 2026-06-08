# vocalize

Local, real-time, **pure-Rust** speech-to-text dictation for Linux. CPU-only, no cloud
dependencies. Alternative to Wispr Flow / OpenWhispr, aimed at small + fast + private.

## Status — production STT, on-device

The whole inference stack is **pure Rust** — no Python, no PyTorch/ONNX, no candle, no GPU, **no
linked audio library**. The default engine is **parakeet** (NVIDIA Parakeet TDT-CTC-110m on an
INT8+AVX2 backbone): *non-autoregressive* — the audio collapses to tokens in one parallel pass, no
decoder loop, no 30-second window. The same Rust core ships on **mobile** (`../vocalize-keyboard`, a
FUTO-keyboard fork — long-form structured notes + diarization, offline). whisper-tiny.en is an opt-in
fallback (`--whisper-rotor`).

```
$ cargo run --release -- samples/jfk.wav
Model:  parakeet-tdt-ctc-110m (TDT path)
Transcribed 11.00s of audio in 506 ms  →  21.8x realtime (RTF 0.046).
Transcript:
  "And so my fellow Americans, ask not what your country can do for you. Ask what you can do for your country."
```

> **Architecture & design:** [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — what it is and how it
> works, with system diagrams · [docs/DESIGN-VS-LEGACY.md](docs/DESIGN-VS-LEGACY.md) — the choices vs
> legacy ASR/ML, point by point.

| Engine | Model | Decode | State |
|---|---|---|---|
| `parakeet` (default) | NVIDIA Parakeet TDT-CTC 110m / 0.6b | **non-autoregressive** (TDT / CTC) | ✅ production (desktop + mobile) |
| `--whisper-rotor` | whisper-tiny.en (OpenAI weights) | autoregressive | ✅ fallback |
| `--ssm` / `--model` | custom diagonal-SSM + CTC, O(1)/step | frame-incremental streaming | ⚙️ research (trainable, our own arch) |

| Module | What it does | State |
|---|---|---|
| `parakeet` | FastConformer encoder + TDT/CTC heads (the default engine) | ✅ |
| `commands` | the **collapse refiner** — voice commands + spoken corrections, ~2 µs, no LLM | ✅ tested |
| `dsp` / `audio` | log-mel frontend (real FFT, no matmul) · decode any audio → 16 kHz mono | ✅ |
| `mic` | live capture by spawning a system recorder (pw-record/arecord/…) — **no audio lib linked** | ✅ |
| `engine` | `SttEngine` trait + all engines, selected via a HashMap dispatch | ✅ |

## Get the model (one-time, ~154 MB, not committed)

Weights live in `models/whisper-tiny.en/` and are git-ignored. Fetch them:

```sh
D=models/whisper-tiny.en; mkdir -p "$D"
base=https://huggingface.co/openai/whisper-tiny.en/resolve/main
curl -L -o "$D/config.json"       "$base/config.json"
curl -L -o "$D/tokenizer.json"    "$base/tokenizer.json"
curl -L -o "$D/model.safetensors" "$base/model.safetensors"
curl -L -o "$D/melfilters.bytes"  https://raw.githubusercontent.com/huggingface/candle/main/candle-examples/examples/whisper/melfilters.bytes
```

Override the location with `$VOCALIZE_MODEL`.

## Run

```sh
cargo run --release                 # transcribes samples/jfk.wav
cargo run --release -- speech.wav    # any WAV (any rate/channels → 16 kHz mono)
cargo test --release                 # command-grammar + streaming unit tests
```

### Live microphone

```sh
cargo run --release -- --mic
```

Records each utterance until you press Enter, transcribes it, and applies voice
commands ("scratch that", "cap that", …) to a running document.

**No audio library is linked.** Instead of binding ALSA/PulseAudio (which would chain
the build to `libasound2-dev` and the system's audio packaging), capture spawns a
recorder that's already present and reads raw 16 kHz mono PCM from its stdout. The
backend is auto-detected in this order — **pw-record → arecord → parecord → sox** —
and can be forced with `$VOCALIZE_RECORDER`. So the whole project builds with zero
system dependencies, and live mic works on any of ALSA/PipeWire/PulseAudio without a
single C library on the link line.

## Two model paths

- **`whisper` (now):** a proven, already-trained model run in pure Rust. This is what
  makes it usable today.
- **`model` (our own, future):** a custom causal diagonal-SSM + CTC architecture sized
  for streaming dictation — frame-synchronous, O(1) state/step, ~50 ms emission latency
  on CPU (no Whisper-style per-inference floor). The shapes and decode path are real but
  the weights are random; it needs *training* (no pretrained model has this shape to
  convert from). Full design & training plan: **[docs/streaming-ssm-spec.md](docs/streaming-ssm-spec.md)**.

## Next

- Streaming partials for Whisper (sliding-window re-decode + LocalAgreement).
- Pin/select a specific input device (currently uses the system default).
- Wider command grammar + punctuation polish.
- Train the custom SSM model so the whole stack — including the model — is ours.

## License

MIT
