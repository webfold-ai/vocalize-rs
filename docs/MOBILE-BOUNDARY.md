# The mobile boundary: this repo is Apache-2.0, the FUTO fork is not

vocalize-rs is a pure-Rust desktop/CPU speech engine, **Apache-2.0** (`../LICENSE`). The mobile
product is an **Android input method** built as a fork of **FUTO Keyboard**, and FUTO Keyboard's
licence is not Apache-2.0. Mixing the two in one repository would put a licence question in front of
every user of the Apache part, so they are separated:

| | where it lives | licence | how it reaches the engine |
|---|---|---|---|
| engine (this repo) | `webfold-ai/vocalize-rs` | Apache-2.0 | — |
| Android IME | `webfold-ai/vocalize-keyboard` (private) | **FUTO Source First License 1.1-kb** | **C ABI only**: `src/ffi.rs` → `cdylib` → JNI |

## The one seam

`src/ffi.rs` is Apache-2.0 code that happens to be *consumed* by the fork. It is built as a
`cdylib`, exposes a plain C surface (session create, feed PCM, pull partial/final text), and knows
nothing about Android, JNI, Kotlin or FUTO. That is the whole interface; there is no shared build
system, no shared source tree, and no path dependency in either direction.

## Rules that keep it that way

1. **No FUTO source here.** Not a vendored header, not a copied Kotlin file, not a patch. If the IME
   needs a change in the engine, the change lands here as an Apache-2.0 change to the C ABI.
2. **No dependency that changes this repo's licence.** `cargo deny check licenses` is a gate;
   `deny.toml` lists what is allowed and an exception has to be argued in a PR, not added silently.
3. **Cross-compilation stays in one place.** The aarch64 build of this crate is a property of this
   crate (`cargo build --target aarch64-linux-android --features ...`); the fork consumes the
   artefact. The fork does not build this crate from a checkout.
4. **A licence header travels with a copied file.** There are no copied files; if one appears, this
   rule is the one that was broken.

## The licence consequence, stated once

FUTO's licence allows use for any purpose but **modification and distribution only non-commercially**
and free of charge. So: internal use and personal builds are fine; **an IME built on that fork cannot
be shipped as a commercial product without FUTO's permission**. The Apache-2.0 engine has no such
restriction — the constraint attaches to the fork, not to `src/ffi.rs`, and that is precisely why the
two live in different repositories.

## Why a fork at all

FUTO Keyboard's dictation path is whisper.cpp. This engine is non-autoregressive (parakeet TDT-CTC),
INT8 + NEON `sdot`, with long-form structured notes and diarization; that is not a configuration of
whisper.cpp, so the IME had to be forked to drive a different engine over the C ABI. The fork is
therefore where FUTO's licence governs, and it is deliberately the only place it does.
