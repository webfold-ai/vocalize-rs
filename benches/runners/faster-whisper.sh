#!/usr/bin/env bash
# Runner: faster-whisper (CTranslate2 backend). This is the engine
# RealtimeSTT, WhisperX, and several other Python tools use under the hood;
# benchmarking it directly is the cleanest representation of that family.
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BENCHES="$ROOT/benches"
AUDIO="${1:-$ROOT/samples/jfk.wav}"
PY="$BENCHES/tools/venv/bin/python"
[ -x "$PY" ] || { echo "[skip: bench venv not found]"; exit 1; }
exec "$PY" - "$AUDIO" << 'EOF'
import sys
from faster_whisper import WhisperModel

audio_path = sys.argv[1]
# CTranslate2 INT8 on CPU — matches whisper.cpp's INT8 mode and our INT8 backbone.
model = WhisperModel("tiny.en", device="cpu", compute_type="int8")
segments, _ = model.transcribe(audio_path, language="en", beam_size=1)
print(" ".join(s.text.strip() for s in segments).strip())
EOF
