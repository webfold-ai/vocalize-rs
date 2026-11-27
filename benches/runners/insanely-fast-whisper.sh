#!/usr/bin/env bash
# Runner: insanely-fast-whisper. Built around HF Transformers + Optimum;
# headline numbers in their README are GPU+flash-attn. On CPU it falls back to
# vanilla transformers — slower than faster-whisper here, but still a fair
# representation of the toolkit on the same hardware.
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BENCHES="$ROOT/benches"
AUDIO="${1:-$ROOT/samples/jfk.wav}"
PY="$BENCHES/tools/venv/bin/python"
[ -x "$PY" ] || { echo "[skip: bench venv not found]"; exit 1; }
exec "$PY" - "$AUDIO" 2>/dev/null << 'EOF'
import os, sys, warnings, logging
warnings.filterwarnings("ignore")
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
logging.disable(logging.WARNING)
import torch
from transformers import pipeline

audio_path = sys.argv[1]
# IFW's CLI defaults: distil-whisper or whisper-large; we use tiny.en for
# parity with the other tools. device="cpu", no flash-attn (it requires CUDA).
pipe = pipeline(
    "automatic-speech-recognition",
    model="openai/whisper-tiny.en",
    device="cpu",
    torch_dtype=torch.float32,
)
result = pipe(audio_path, chunk_length_s=30, batch_size=1, return_timestamps=False)
text = result["text"] if isinstance(result, dict) else str(result)
print(text.strip())
EOF
