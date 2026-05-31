#!/usr/bin/env bash
# Runner: parakeet.cpp tdt-ctc-110m on the given audio file. Stdout = transcript only.
#
# Parakeet's CLI prints model/audio metadata + per-stage timings, then a
# section header `--- Transcription (N tokens) ---` followed by the transcript
# line. We slice out the transcript line via awk.
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BENCHES="$ROOT/benches"
AUDIO="${1:-$ROOT/samples/jfk.wav}"
BIN="$BENCHES/tools/parakeet.cpp/build_noinstall/parakeet"
MODEL="$ROOT/models/parakeet-tdt-ctc-110m/model.safetensors"
VOCAB="$ROOT/models/parakeet-tdt-ctc-110m/vocab.txt"
[ -x "$BIN" ] && [ -f "$MODEL" ] && [ -f "$VOCAB" ] \
    || { echo "[skip: parakeet.cpp not installed]"; exit 1; }
"$BIN" "$MODEL" "$AUDIO" --vocab "$VOCAB" 2>/dev/null \
    | awk '/^--- Transcription/{flag=1; next} flag && NF { print; exit }'
