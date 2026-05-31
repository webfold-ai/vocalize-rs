#!/usr/bin/env bash
# Runner: vocalize-rs --parakeet-ctc on the given audio file. Same model as
# vocalize-rs-parakeet but using the CTC head (cheaper; lower quality —
# emits the "askk" double-k artifact on JFK that TDT fixes).
# Stdout = transcript only.
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
AUDIO="${1:-$ROOT/samples/jfk.wav}"
cd "$ROOT"
[ -f models/parakeet-tdt-ctc-110m/model.safetensors ] && [ -f models/parakeet-tdt-ctc-110m/vocab.txt ] \
    || { echo "[skip: parakeet model not present in models/parakeet-tdt-ctc-110m]"; exit 1; }
./target/release/vocalize --parakeet-ctc "$AUDIO" 2>/dev/null \
    | awk '/^Transcript:/{flag=1; next} flag{sub(/^  /,""); print; exit}'
