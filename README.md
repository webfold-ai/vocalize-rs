# vocalize

Local, real-time, **pure-Rust** speech-to-text dictation for Linux. CPU-only, no cloud
dependencies. Alternative to Wispr Flow / OpenWhispr, aimed at small + fast + private.

## Status — transcribes for real

The whole inference stack is Rust (no Python, no PyTorch/ONNX). Real transcription runs
today via Whisper tiny.en loaded into [Candle](https://github.com/huggingface/candle) on
CPU. On an i5-1340P the JFK clip (11 s) decodes in ~1.3 s — **~8.5× realtime, RTF 0.12**.

```
$ cargo run --release -- samples/jfk.wav
Transcribed 11.00s of audio in 1287 ms  →  8.5x realtime (RTF 0.117).
Transcript:
  "And so my fellow Americans ask not what your country can do for you
   ask what you can do for your country"
```

| Module | What it does | State |
|---|---|---|
| `whisper` | Whisper tiny.en inference in Candle (encoder→decoder, greedy, no-timestamps), pure Rust, CPU | ✅ **transcribes** |
| `dsp` | log-mel / MFCC frontend (real FFT, no matmul) | ✅ real |
| `audio` | WAV loader → 16 kHz mono (downmix + resample), synthetic signal | ✅ real |
| `mic` | live capture via cpal → 16 kHz mono (feature `mic`; Linux needs `libasound2-dev`) | ✅ real |
| `streaming` | LocalAgreement self-revision (commit stable prefix, revise the tail) | ✅ real |
| `commands` | voice-command editing — "scratch that", "new line", "cap that", … | ✅ real (tested) |
| `engine` | `SttEngine` trait; `WhisperEngine` (real) + `AcousticEngine` (custom SSM, below) | ✅ real |
| `model` | a custom diagonal-**SSM** + CTC acoustic model (O(1) state/step) — *our own* arch | ⚠️ random-init |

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

### Live microphone (feature `mic`)

Live dictation is behind the `mic` feature so the default build needs no audio
system. On Linux it links ALSA, so building it requires `libasound2-dev`:

```sh
sudo apt install libasound2-dev          # one-time (Debian/Ubuntu)
cargo run --release --features mic -- --mic
```

Records each utterance until you press Enter, transcribes it, and applies voice
commands ("scratch that", "cap that", …) to a running document. The device's native
rate/format/channels are negotiated automatically (e.g. 44.1 kHz stereo F32) and
downmixed + resampled to 16 kHz mono.

## Two model paths

- **`whisper` (now):** a proven, already-trained model run in pure Rust. This is what
  makes it usable today.
- **`model` (our own, future):** a custom diagonal-SSM + CTC architecture sized for
  streaming dictation. The shapes and decode path are real but the weights are random —
  it needs *training* (no pretrained model has this shape to convert from). That's a GPU
  job on real speech data, tracked separately.

## Next

- Streaming partials for Whisper (sliding-window re-decode + LocalAgreement).
- Pin/select a specific input device (currently uses the system default).
- Wider command grammar + punctuation polish.
- Train the custom SSM model so the whole stack — including the model — is ours.

## License

MIT
