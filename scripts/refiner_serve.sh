#!/usr/bin/env sh
# Persistent local CPU LLM refinement sidecar for vocalize (corrections + summaries).
# Runs SmolLM2-135M-Instruct via peregrine's `gguf-compare serve` (see src/refine.rs for
# the JSON line protocol). Paths resolve relative to this script, so it works from any cwd.
#
#   vocalize --mic --llm "scripts/refiner_serve.sh"
#   # or:  VOCALIZE_LLM_CMD="scripts/refiner_serve.sh" vocalize --mic
#
# Override the model or generation cap:
#   VOCALIZE_LLM_MODEL=models/smollm2-360m-instruct VOCALIZE_LLM_MAXNEW=96 scripts/refiner_serve.sh
set -eu
HERE="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
BIN="${VOCALIZE_LLM_BIN:-$HERE/../../peregrine-unsloth/gguf-compare/target/release/gguf-compare}"
MODEL="${VOCALIZE_LLM_MODEL:-$HERE/../models/smollm2-135m-instruct}"
MAXNEW="${VOCALIZE_LLM_MAXNEW:-64}"
exec "$BIN" serve "$MODEL" "$MAXNEW"
