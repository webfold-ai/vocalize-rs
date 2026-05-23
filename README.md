# vocalize

Local, real-time, **pure-Rust** speech-to-text dictation for Linux. CPU-only, no cloud
dependencies. Alternative to Wispr Flow / OpenWhispr, aimed at small + fast + private.

## Status — early scaffold (works end-to-end on `rustc` → LLVM)

| Module | What it does | State |
|---|---|---|
| `dsp` | log-mel / MFCC frontend (real FFT, no matmul) | ✅ real |
| `model` | streaming acoustic model: input proj → diagonal **SSM** (O(1) state/step) → MLP → CTC head, FMA matmuls | ⚠️ random-init |
| `streaming` | LocalAgreement self-revision (commit stable prefix, revise the tail) | ✅ real |
| `commands` | voice-command editing — "scratch that", "new line", "cap that", … | ✅ real (tested) |
| `engine` | `SttEngine` trait tying it together | ✅ real |

The acoustic model is a fixed-size recurrent (diagonal SSM) network — the right shape
for streaming dictation. It is **randomly initialised**, so transcripts are gibberish
until trained weights are loaded (`AcousticModel::load_weights`, TODO). The shapes and
the decode path are real: drop weights in and it transcribes.

```sh
cargo run            # synthetic test signal
cargo run -- a.wav   # a 16 kHz mono WAV
cargo test           # command-grammar + streaming unit tests
```

The pipeline runs comfortably faster than realtime on CPU.

## Next

- Trained weights (distill/convert a small open model into these shapes).
- Live mic capture (`cpal`; needs `libasound2-dev`).
- Wider command grammar + punctuation.

## License

MIT
