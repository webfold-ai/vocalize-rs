#!/usr/bin/env bash
# Runner: candle's whisper example on the given audio. Stdout = transcript only.
#
# candle's binary downloads the model from HF cache on first run; subsequent
# runs use the cache. `--cpu` forces CPU path (matches our laptop). The example
# prints token timings and chunks; we keep only the actual transcript lines
# (those that don't start with a square-bracket frame marker).
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BENCHES="$ROOT/benches"
AUDIO="${1:-$ROOT/samples/jfk.wav}"
BIN="$BENCHES/tools/candle/target/release/examples/whisper"
[ -x "$BIN" ] || { echo "[skip: candle whisper not built]"; exit 1; }
"$BIN" --cpu --model tiny.en --input "$AUDIO" 2>/dev/null \
    | awk '/^[[:space:]]*[0-9.]+s-[0-9.]+s:/ {
        sub(/^[[:space:]]*[0-9.]+s-[0-9.]+s:[[:space:]]*/, "");
        sub(/^[[:space:]]+/, ""); sub(/[[:space:]]+$/, "");
        if (length($0) == 0) next;
        printf "%s%s", (first++ ? " " : ""), $0
      } END { print "" }'
