# vocalize-rs — local, real-time, pure-Rust speech-to-text

Binding standards are **caretaker's**, not this file's:

| Working on | Read | Enforced by |
|---|---|---|
| any Rust here | `caretaker/docs/rust-implementation-spec.md` (profiles L1–L4) | `caretakerctl verify --profile standard` |
| the acoustic engine, any training or distillation path | `caretaker/docs/ml-architecture-standard.md` (46 controls, M1–M3) | the same run, plus the profile's research gate |
| dependency sourcing | the same spec, **DEP-1** | `cargo metadata` resolution + review |
| a pinned core rev | the same spec, the pin-freshness rule | `caretakerctl verify` records the pins it saw |

## The gates (there are no other gates)

```sh
caretakerctl verify --workdir . --profile standard        # fmt, clippy -D warnings, test, doc, deny
caretakerctl verify --workdir . --profile library-release # adds the release gates
caretakerctl verify --workdir . --profile research        # a research claim must carry its numbers
caretakerctl ossf report --repo webfold-ai/vocalize-rs    # OpenSSF posture, read-only
```

GitHub Actions is **not** a gate. It is billing-blocked org-wide and every job dies in a second;
that says nothing about the code. The gates above run on the build box, where this crate is built.

## Build discipline

- Build on the box, never on the owner's laptop: this crate's release build has crashed a desktop
  before. `~/.claude/bin/box-run <dir> -- '<cmd>'`.
- `models/`, `data/` and `benches/` are checked in as data, not code; they are not built.

## Licensing boundary (read before moving any mobile code in)

This repository is **Apache-2.0** (`LICENSE`, `NOTICE`). The Android input method is a **fork of
FUTO Keyboard** with its own licence, and it lives in a **separate repository**,
`webfold-ai/vocalize-keyboard`. It consumes this crate only through the C ABI in `src/ffi.rs`.

**Never copy FUTO-licensed source into this repository**, and never add a dependency that drags a
copyleft licence into the Apache tree: `cargo deny check licenses` fails the gate, and `deny.toml` is
where an exception has to be argued. See `docs/MOBILE-BOUNDARY.md`.

## What this crate must never grow

- A Python or TypeScript step in the inference path (`SERVE-2`). The engine is Rust, the models are
  safetensors, the CLI is Rust; anything else is glue that must not be needed to run it.
- A linked audio library. `transcode` is the decoder, `realfft` the transform, `hound` the WAV
  writer; nothing binds C audio code into the process.
- A gradient in the shipped path (`SEED-2`): the lift is fixed, the fold accumulates, the read is a
  solve. A trained component is allowed only as a named second lift with its measurements attached.
