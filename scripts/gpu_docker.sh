#!/usr/bin/env bash
# Build/run the CUDA `train` binary inside the NVIDIA CUDA devel container on a box that
# has the GPU + driver but NO host Rust/nvcc (e.g. the 3060 box). The host's persistent
# ~/.cargo and ~/.rustup are mounted in, so deps stay cached and rebuilds are incremental.
#
#   scripts/gpu_docker.sh --check-chunked         # validate chunked scan on the actual GPU
#   scripts/gpu_docker.sh --bench-scan            # scan A/B
#   scripts/gpu_docker.sh --manifest data/foo.tsv --epochs 1 --batch 8   # train
#
# NVIDIA_DRIVER_CAPABILITIES=compute,utility deliberately skips the graphics libs — the
# CUDA image ships a stale libEGL that mismatches the host driver and breaks `--gpus all`.
set -euo pipefail

ROOT="$(dirname "$(dirname "$(readlink -f "$0")")")"
IMAGE="${CUDA_IMAGE:-nvidia/cuda:12.6.2-devel-ubuntu24.04}"
CARGO_DIR="${CARGO_DIR:-$HOME/.cargo}"
RUSTUP_DIR="${RUSTUP_DIR:-$HOME/.rustup}"

exec docker run --rm --runtime=nvidia \
  -e NVIDIA_VISIBLE_DEVICES=all \
  -e NVIDIA_DRIVER_CAPABILITIES=compute,utility \
  -e VOCALIZE_FEAT_CACHE_DIR=/work/.feat_cache \
  -e CARGO_HOME=/root/.cargo -e RUSTUP_HOME=/root/.rustup \
  -e PATH=/root/.cargo/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  -v "$ROOT":/work -w /work \
  -v "$CARGO_DIR":/root/.cargo -v "$RUSTUP_DIR":/root/.rustup \
  "$IMAGE" \
  bash -lc 'cargo build --release --features cuda --bin train && exec ./target/release/train "$@"' _ "$@"
