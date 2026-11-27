#!/usr/bin/env bash
# Launch a real config-S training run on the GPU (the 3060). One command:
#
#   scripts/prepare_librispeech.sh && scripts/train_gpu.sh
#
# Needs the CUDA toolkit (nvcc) on this box; builds with --features cuda. CMVN and
# SpecAugment are on by default. Override any knob via env vars:
#   EPOCHS=30 BATCH=16 LR=3e-4 OUT=data/model.safetensors scripts/train_gpu.sh
# If you hit CUDA OOM, lower BATCH (the sequential scan retains per-frame activations).
set -euo pipefail

SCRIPT_DIR="$(dirname "$(readlink -f "$0")")"
ROOT="$(dirname "$SCRIPT_DIR")"
DATA="$ROOT/data"

TRAIN="${TRAIN_MANIFEST:-$DATA/train-clean-100.tsv}"
EVAL="${EVAL_MANIFEST:-$DATA/dev-clean.tsv}"
OUT="${OUT:-$DATA/model.safetensors}"
EPOCHS="${EPOCHS:-20}"
BATCH="${BATCH:-8}"
LR="${LR:-3e-4}"

[ -f "$TRAIN" ] || { echo "missing $TRAIN — run scripts/prepare_librispeech.sh first" >&2; exit 1; }

echo "config-S GPU run: $(wc -l < "$TRAIN") train clips, eval=$EVAL"
echo "  epochs=$EPOCHS batch=$BATCH lr=$LR → $OUT (+ ${OUT}.norm)"
cargo run --release --features cuda --manifest-path "$ROOT/Cargo.toml" --bin train -- \
  --manifest "$TRAIN" --eval "$EVAL" --epochs "$EPOCHS" --batch "$BATCH" --lr "$LR" --save "$OUT"

echo "done. run it:  cargo run --release --bin vocalize -- --model $OUT <audio>"
