#!/usr/bin/env bash
# Runner: vocalize-rs --whisper-rotor on the given audio file. Stdout = transcript only.
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
AUDIO="${1:-$ROOT/samples/jfk.wav}"
cd "$ROOT"
./target/release/vocalize --whisper-rotor "$AUDIO" 2>/dev/null \
    | awk '/^Transcript:/{flag=1; next} flag{sub(/^  /,""); print; exit}'
