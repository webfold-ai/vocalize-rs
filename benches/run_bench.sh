#!/usr/bin/env bash
# Batch-mode STT benchmark harness.
#
# For each tool (script in benches/runners/<tool>.sh that prints the transcript
# to stdout), run it against samples/jfk.wav under /usr/bin/time -v.  Capture:
#   * wall clock time (s)   from time's "Elapsed" line
#   * peak RSS (MB)         from "Maximum resident set size"
#   * CPU%                  from "Percent of CPU this job got"
#   * transcript text       from stdout
#   * WER vs reference      computed by ./wer.py
# Write one CSV row per tool to benches/results.csv.
#
# Each runner is expected to:
#   * Take audio path as $1 (default samples/jfk.wav)
#   * Print ONLY the transcript line to stdout
#   * Exit 0 on success; print "[skip: …]" + exit non-zero if the tool isn't
#     installed (harness silently records nothing)
#
# Usage:
#   ./benches/run_bench.sh                  # bench every installed tool
#   ./benches/run_bench.sh vocalize-rs      # just one tool by name

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BENCHES="$ROOT/benches"
RESULTS="$BENCHES/results.csv"
AUDIO="$ROOT/samples/jfk.wav"
REFERENCE='And so my fellow Americans ask not what your country can do for you, ask what you can do for your country.'
# Audio duration in seconds (for RTF). Hardcoded for jfk.wav (11.00 s).
AUDIO_SECS=11.0

if [ ! -f "$RESULTS" ]; then
    echo "tool,wall_s,rtf,peak_rss_mb,cpu_pct,wer_pct,transcript" > "$RESULTS"
fi

bench_one() {
    local tool="$1"
    local runner="$BENCHES/runners/${tool}.sh"
    if [ ! -x "$runner" ]; then
        echo "── $tool ── [skip: runner $runner not found]" >&2
        return
    fi
    echo "── $tool ──" >&2

    local tmpout tmpstats rc
    tmpout="$(mktemp)"; tmpstats="$(mktemp)"

    /usr/bin/time -v -o "$tmpstats" "$runner" "$AUDIO" > "$tmpout" 2>/dev/null
    rc=$?

    local transcript
    transcript="$(< "$tmpout")"
    if [ $rc -ne 0 ] || [ -z "$transcript" ] || [[ "$transcript" == \[skip:* ]]; then
        echo "  [tool not installed or failed; rc=$rc, output=${transcript:-empty}]" >&2
        rm -f "$tmpout" "$tmpstats"
        return
    fi

    # Parse /usr/bin/time -v output.  Elapsed appears as "m:ss.ff" or "h:mm:ss".
    local wall_str wall rss cpu rtf wer
    wall_str="$(awk -F': ' '/Elapsed \(wall clock\)/ {print $NF}' "$tmpstats")"
    wall="$(echo "$wall_str" | awk -F: '{
        if (NF == 3) print $1*3600 + $2*60 + $3;
        else if (NF == 2) print $1*60 + $2;
        else print $1
    }')"
    rss="$(awk -F': ' '/Maximum resident set size/ {printf "%.1f", $NF/1024}' "$tmpstats")"
    cpu="$(awk -F': ' '/Percent of CPU/ {sub(/%/, "", $NF); print $NF}' "$tmpstats")"
    rtf="$(awk -v w="$wall" -v a="$AUDIO_SECS" 'BEGIN { printf "%.3f", w / a }')"
    wer="$("$BENCHES/wer.py" "$REFERENCE" "$transcript")"

    echo "  wall=${wall}s  rtf=${rtf}  rss=${rss}MB  cpu=${cpu}%  wer=${wer}%" >&2
    echo "  $transcript" >&2

    # CSV (quote transcript, escape internal quotes by doubling).
    printf '%s,%s,%s,%s,%s,%s,"%s"\n' \
        "$tool" "$wall" "$rtf" "$rss" "$cpu" "$wer" "${transcript//\"/\"\"}" \
        >> "$RESULTS"
    rm -f "$tmpout" "$tmpstats"
}

# Tools we expect (each has a runner in benches/runners/<name>.sh).
#
# Naming:
#   vocalize-rs              vocalize-rs --whisper-rotor (whisper-tiny.en on our rotor)
#   vocalize-rs-parakeet     vocalize-rs --parakeet     (parakeet-tdt-ctc-110m, TDT head)
#   vocalize-rs-parakeet-ctc vocalize-rs --parakeet-ctc (parakeet-tdt-ctc-110m, CTC head)
#   parakeet                 parakeet.cpp (Frikallo's parakeet.cpp + axiom, reference)
TOOLS=(
    vocalize-rs
    vocalize-rs-parakeet
    vocalize-rs-parakeet-ctc
    vocalize-rs-parakeet-streaming
    whisper.cpp
    candle
    faster-whisper
    whisperx
    insanely-fast-whisper
    parakeet
    super-stt
    openwhispr
)

if [ "${1-all}" = "all" ]; then
    for t in "${TOOLS[@]}"; do
        bench_one "$t"
    done
else
    bench_one "$1"
fi

echo "Results appended to: $RESULTS" >&2
