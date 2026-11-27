#!/usr/bin/env python3
"""
Tiny WER calculator: word-level Levenshtein distance / reference length.

Used by run_bench.sh — no external deps (jiwer adds numpy + others). Matches
the standard definition: WER = (substitutions + deletions + insertions) /
reference_word_count * 100.

Both inputs are normalised (lowercased, punctuation stripped, whitespace
collapsed) before comparison so that minor formatting differences don't show
up as errors. The "second-not drop" tiny.en quirk we've documented will show
up as 1 deletion, ~5 % WER on the JFK reference.

Usage:
    wer.py "<reference>" "<hypothesis>"
"""

from __future__ import annotations

import re
import sys


def normalise(s: str) -> list[str]:
    s = s.lower()
    s = re.sub(r"[^a-z0-9' ]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s.split()


def edit_distance(a: list[str], b: list[str]) -> int:
    """Word-level Levenshtein distance (rows-only DP, O(min(|a|,|b|)) space)."""
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ai in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, bj in enumerate(b, 1):
            curr[j] = min(
                prev[j] + 1,           # deletion
                curr[j - 1] + 1,       # insertion
                prev[j - 1] + (ai != bj),  # substitution
            )
        prev = curr
    return prev[-1]


def wer(reference: str, hypothesis: str) -> float:
    ref = normalise(reference)
    hyp = normalise(hypothesis)
    if not ref:
        return 0.0 if not hyp else 100.0
    return 100.0 * edit_distance(ref, hyp) / len(ref)


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: wer.py <reference> <hypothesis>", file=sys.stderr)
        return 2
    print(f"{wer(sys.argv[1], sys.argv[2]):.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
