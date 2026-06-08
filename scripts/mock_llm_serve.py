#!/usr/bin/env python3
"""Mock LLM refinement sidecar for vocalize — speaks the same JSON line protocol as the
real peregrine `gguf-compare serve` will (see src/refine.rs), so the corrections/summaries
UX is exercisable before the real CPU model is wired (Phase 2).

  vocalize --mic --llm "python3 -u scripts/mock_llm_serve.py"
  # or:  VOCALIZE_LLM_CMD="python3 -u scripts/mock_llm_serve.py" vocalize --mic

Protocol (one JSON object per line; flush after each):
  -> {"ready":true}                                  (once, after "load")
  <- {"task":"correct"|"summarize","text":..,"context":..}
  -> {"ok":true,"text":..}  |  {"ok":false,"error":..}

This mock does NOT understand language — `correct` echoes the text and `summarize` returns
a trivial first-words stub. It only proves the wiring + UX; swap in the real model later.
Run with `python3 -u` so stdout is unbuffered (the protocol requires per-line flushing).
"""
import sys
import json


def main() -> None:
    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as e:
            print(json.dumps({"ok": False, "error": f"bad request: {e}"}), flush=True)
            continue
        task = req.get("task", "")
        text = req.get("text", "")
        if task == "correct":
            out = text  # a real model would apply "actually / wait no I meant" edits
        elif task == "summarize":
            words = text.split()
            out = "summary: " + " ".join(words[:8]) + ("…" if len(words) > 8 else "")
        else:
            out = text
        print(json.dumps({"ok": True, "text": out}), flush=True)


if __name__ == "__main__":
    main()
