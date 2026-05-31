#!/usr/bin/env bash
# Runner: vocalize-rs --parakeet-streaming on the given audio file. Frame-
# incremental encoder + streaming TDT decode (cache-aware Conformer blocks
# from commit b29c5e6 + SubsamplingCache + TdtStreamingState from 3574c2b).
#
# Uses 1s chunks + att_left=20 (NeMo EOU preset) — the best quality/latency
# trade-off on the 110m's full-attention weights for the benchmark utterance.
# A streaming-trained NeMo model would close the quality gap with batch.
#
# Stdout = transcript only.
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
AUDIO="${1:-$ROOT/samples/jfk.wav}"
cd "$ROOT"
[ -f models/parakeet-tdt-ctc-110m/model.safetensors ] && [ -f models/parakeet-tdt-ctc-110m/vocab.txt ] \
    || { echo "[skip: parakeet model not present in models/parakeet-tdt-ctc-110m]"; exit 1; }
./target/release/vocalize \
    --parakeet-streaming \
    --parakeet-att-left 20 \
    --stream-bench 1000 \
    "$AUDIO" 2>/dev/null \
    | awk '/^Transcript:/{flag=1; next} flag{sub(/^  /,""); print; exit}'
