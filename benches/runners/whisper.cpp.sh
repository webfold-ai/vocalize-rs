#!/usr/bin/env bash
# Runner: whisper.cpp's whisper-cli on the given audio. Stdout = transcript only.
#
# whisper.cpp's whisper-cli prints colorized text with timestamps by default;
# `-nt` disables timestamps, `-np` suppresses non-transcript chatter, then we
# strip surrounding whitespace.
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BENCHES="$ROOT/benches"
AUDIO="${1:-$ROOT/samples/jfk.wav}"
BIN="$BENCHES/tools/whisper.cpp/build/bin/whisper-cli"
MODEL="$BENCHES/tools/whisper.cpp/models/ggml-tiny.en.bin"
[ -x "$BIN" ] && [ -f "$MODEL" ] || { echo "[skip: whisper.cpp not installed]"; exit 1; }
"$BIN" -m "$MODEL" -f "$AUDIO" -nt -np 2>/dev/null \
    | awk 'NF { sub(/^[[:space:]]+/, ""); sub(/[[:space:]]+$/, ""); print; exit }'
