#!/usr/bin/env bash
# Runner: vocalize-rs --parakeet on the given audio file. NVIDIA's
# parakeet-tdt_ctc-110m on our INT8+AVX-VNNI substrate via the TDT decoder
# (default; prediction-LSTM + duration-aware emit; fixes CTC's "askk" artifact).
# Stdout = transcript only.
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
AUDIO="${1:-$ROOT/samples/jfk.wav}"
cd "$ROOT"
[ -f models/parakeet-tdt-ctc-110m/model.safetensors ] && [ -f models/parakeet-tdt-ctc-110m/vocab.txt ] \
    || { echo "[skip: parakeet model not present in models/parakeet-tdt-ctc-110m]"; exit 1; }
./target/release/vocalize --parakeet "$AUDIO" 2>/dev/null \
    | awk '/^Transcript:/{flag=1; next} flag{sub(/^  /,""); print; exit}'
