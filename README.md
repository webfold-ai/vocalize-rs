# vocalize

![vocalize-rs](assets/social-card.png)

Vocalize is a Rust program that turns speech into text on your own computer, using only the CPU.

## Status

Preview. It is not published on crates.io. It runs a Parakeet speech model on Linux. The command-line tool, a small HTTP server (`vocalize-serve`) and an MCP server (`vocalize-mcp`) are in this repository. Model weights are not in the repository; you download them yourself. The commands below were not run when this README was written (not verified).

## What it does

Vocalize reads an audio file or a live microphone and prints a transcript. It runs the whole model in Rust. It needs no Python, no ONNX runtime and no GPU, and it links no audio library. For the microphone it starts a recorder that is already installed (`pw-record`, `arecord`, `parecord` or `sox`) and reads the audio from it.

The default engine is NVIDIA Parakeet TDT-CTC 110m. It turns the whole audio into tokens in one parallel pass. Other Parakeet sizes are chosen with `--parakeet-variant`. Whisper tiny.en (`--whisper-rotor`) is an optional fallback. A small custom model (`--ssm`) is research code with untrained weights.

A command layer applies spoken edits such as "scratch that" to the running text. It does not call a language model.

The `ffi` module exposes the engine through a C interface. An Android keyboard app uses it. That app is a separate project with a different licence and is not part of this repository.

## Quick start

You need a Rust toolchain. Put the Parakeet 110m files in `models/parakeet-tdt-ctc-110m/`. The loader reads `model.safetensors` and `vocab.txt` there. Use `--parakeet-dir` to point somewhere else.

```sh
cargo run --release -- speech.wav     # transcribe a file
cargo run --release -- --mic          # live dictation, one utterance per Enter
cargo test --release                  # unit tests
```

`--whisper-rotor` needs the files from `openai/whisper-tiny.en` in `models/whisper-tiny.en/` (`model.safetensors`, `tokenizer.json`, `config.json`, `melfilters.bytes`).

Set `VOCALIZE_RECORDER` to force one microphone backend.

This README gives no speed numbers. [docs/parakeet-gpu-bench.md](docs/parakeet-gpu-bench.md) and [docs/parakeet-0.6b-verify.md](docs/parakeet-0.6b-verify.md) hold the measurements that exist.

## Scope and non-goals

- In scope: offline, on-device transcription and dictation on the CPU.
- Not in scope: cloud transcription, a graphical app, Windows or macOS support.
- The GPU path (`--features gpu`) is experimental.
- The training code and the custom model are research and not ready for use.

More detail: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/DESIGN-VS-LEGACY.md](docs/DESIGN-VS-LEGACY.md), [docs/MOBILE-BOUNDARY.md](docs/MOBILE-BOUNDARY.md).

## Licence

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). Model weights keep their own licences.

## Attribution

The Parakeet models are from NVIDIA. The Whisper weights are from OpenAI. There is no ATTRIBUTION.md in this repository. [NOTICE](NOTICE) records third-party terms.

## Security contact

Report vulnerabilities privately with GitHub private vulnerability reporting (the Security tab of this repository). Do not open a public issue.
