#!/usr/bin/env bash
# Fetch + extract LibriSpeech and build vocalize manifests.
#
#   scripts/prepare_librispeech.sh                 # train-clean-100 (train) + dev-clean (eval)
#   scripts/prepare_librispeech.sh train-clean-360 # bigger train set
#
# Idempotent: skips a download/extract that's already present. Data lands in ./data
# (gitignored). Standard protocol: train on train-clean-100, validate on dev-clean.
set -euo pipefail

SCRIPT_DIR="$(dirname "$(readlink -f "$0")")"
ROOT="$(dirname "$SCRIPT_DIR")"
DATA="$ROOT/data"
BASE="https://www.openslr.org/resources/12"
TRAIN="${1:-train-clean-100}"
mkdir -p "$DATA"

fetch() { # $1 = subset name (e.g. dev-clean, train-clean-100)
  local name="$1"
  if [ -d "$DATA/LibriSpeech/$name" ]; then
    echo "✓ $name already extracted"
    return
  fi
  if [ ! -f "$DATA/$name.tar.gz" ]; then
    echo "↓ downloading $name.tar.gz …"
    curl -L --fail --progress-bar -o "$DATA/$name.tar.gz" "$BASE/$name.tar.gz"
  fi
  echo "⤢ extracting $name …"
  tar xzf "$DATA/$name.tar.gz" -C "$DATA"
}

build() { # $1 = subset name → data/<name>.tsv
  local name="$1"
  cargo run --release --quiet --manifest-path "$ROOT/Cargo.toml" --bin librispeech_manifest -- \
    --root "$DATA/LibriSpeech/$name" --out "$DATA/$name.tsv"
}

fetch "$TRAIN"
fetch dev-clean
build "$TRAIN"
build dev-clean

echo
echo "ready:"
echo "  train manifest: $DATA/$TRAIN.tsv"
echo "  eval  manifest: $DATA/dev-clean.tsv"
echo "next: TRAIN_MANIFEST=$DATA/$TRAIN.tsv scripts/train_gpu.sh   (on the 3060)"
