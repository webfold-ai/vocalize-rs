#!/usr/bin/env bash
# Reproducible benchmark suite for the vocalize-rs STT stack — the gates and per-stage
# measurements behind the top-to-bottom optimization pass. Each line is either a CORRECTNESS
# gate (must pass) or a PERF number (compare across changes).
#
#   scripts/bench.sh                       # local, CPU
#   CUDA=1 scripts/bench.sh                # build/run --features cuda (the 3060 box)
#   MANIFEST=data/res_train.tsv EVAL=data/res_eval.tsv scripts/bench.sh
#
# On the GPU box this is normally invoked through scripts/gpu_docker.sh's container env.
set -euo pipefail

ROOT="$(dirname "$(dirname "$(readlink -f "$0")")")"
FEAT=""; [ "${CUDA:-0}" = "1" ] && FEAT="--features cuda"
RUN="cargo run --release ${FEAT} --manifest-path ${ROOT}/Cargo.toml"
TRAIN="${RUN} --bin train --"
MANIFEST="${MANIFEST:-data/res_train.tsv}"
EVAL="${EVAL:-data/res_eval.tsv}"
DIM="${DIM:-192}"; LAYERS="${LAYERS:-6}"; MLP="${MLP:-2}"; BATCH="${BATCH:-8}"

echo "════════ vocalize-rs benchmark suite (CUDA=${CUDA:-0}) ════════"

echo; echo "── correctness gates ──"
${TRAIN} --logit-match    2>/dev/null | grep -E "Δlogit|train ≡"
${TRAIN} --check-chunked  2>/dev/null | grep -E "chunked scan"

echo; echo "── scan kernels (isolated fwd+bwd) ──"
if [ "${CUDA:-0}" = "1" ]; then
  # The fused scan is a CPU-only custom op; on GPU the scan is the chunked form
  # (correctness gated by --check-chunked above, throughput by the profile below).
  echo "  (skipped on CUDA — GPU uses the chunked scan; see --check-chunked + profile)"
else
  ${TRAIN} --bench-scan 2>/dev/null | grep -E "naive|fused|chunked"
fi

echo; echo "── training per-stage profile (3 epochs, d=${DIM} L=${LAYERS} mlp×${MLP} B=${BATCH}) ──"
${TRAIN} --manifest "${MANIFEST}" --dim "${DIM}" --layers "${LAYERS}" --mlp-mult "${MLP}" \
         --batch "${BATCH}" --epochs 3 --max-frames 1400 --profile 2>/dev/null \
  | grep -E "params|ms/step|share|epoch"

echo; echo "── Whisper tiny.en baseline CER (reference ceiling) ──"
if [ -d "${ROOT}/models/whisper-tiny.en" ]; then
  ${RUN} --bin whisper_eval -- "${EVAL}" 2>/dev/null | tail -1
else
  echo "  (models/whisper-tiny.en not present — skipping baseline)"
fi

echo; echo "════════ done ════════"
