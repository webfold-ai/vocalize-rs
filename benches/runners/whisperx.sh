#!/usr/bin/env bash
# Runner: WhisperX. Wraps faster-whisper for transcription + adds forced
# alignment (the second feature isn't on this CPU bench path — alignment
# downloads a pyannote model; we skip it). Pure batch transcription.
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BENCHES="$ROOT/benches"
AUDIO="${1:-$ROOT/samples/jfk.wav}"
PY="$BENCHES/tools/venv/bin/python"
[ -x "$PY" ] || { echo "[skip: bench venv not found]"; exit 1; }
exec "$PY" - "$AUDIO" 2>/dev/null << 'EOF'
import os, sys, warnings, logging
warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)
import whisperx

audio_path = sys.argv[1]
model = whisperx.load_model("tiny.en", device="cpu", compute_type="int8")
audio = whisperx.load_audio(audio_path)
result = model.transcribe(audio, batch_size=1, language="en")
print(" ".join(seg["text"].strip() for seg in result["segments"]).strip())
EOF
