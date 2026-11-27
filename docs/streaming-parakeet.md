# Streaming parakeet — state and roadmap

## Status today

`ParakeetEngine` implements the `SttEngine` streaming trait via
**buffer-and-finalize**: `push_audio` appends samples to an internal
buffer, `finalize` runs the full FastConformer encoder + TDT (or CTC)
decoder on the accumulated buffer.

The **cache-aware encoder substrate** lives behind
`Parakeet::encode_chunked_post_sub` (commit `b29c5e6`) and is
mechanically verified — single-chunk cached output is bit-identical to
batch (`bin/parakeet_streaming_verify`). Frame-incremental streaming
through a streaming-trained NeMo model would slot in via this substrate;
on the 110m / 600m offline-trained weights, causal chunked attention
produces a quality regression (as expected for chunked attention on a
full-attention-trained model).

This satisfies the streaming interface — `vocalize --mic --parakeet` and
`vocalize --stream-bench --parakeet` both work — but it is
**utterance-at-a-time, not frame-incremental**. Partial transcripts do
not appear as audio arrives; the transcript materialises at finalize.

For an 11 s JFK clip at 200 ms chunks (55 chunks), the actual latency
profile is:

| Stage          | Wall    |
|----------------|---------|
| Per-chunk push | < 1 ms  |
| Finalize       | ~1.5 s  |
| **Total**      | **~12.5 s** (utterance length + finalize) |

For a 1 s utterance, the user-perceived latency is ~150 ms (finalize on
1 s of audio takes ~150 ms on this CPU). For dictation in short bursts
this is fine; for long-form transcription the finalize cost grows
linearly with utterance length.

## Why not chunked attention on the 110m today

The 110m, 600m-v3, and 600m-en parakeet models were trained with
**full FastConformer attention** — each block attends across the
whole sequence. Applying chunked attention masking (q[i] attends only
to k[max(0, i-L)..min(T, i+R)]) at inference time, without retraining,
would degrade transcription quality on these weights.

NeMo distinguishes "offline" from "cache-aware streaming" models —
the streaming variants train with bounded-context masking from the
start, and require a different encoder forward path.

## True frame-incremental streaming — what would change

For streaming-trained parakeet variants (NeMo EOU, Nemotron), the
encoder forward needs three pieces of per-block state:

1. **KV cache** per attention block — last `att_context_left` frames
   of K and V (typical: 70 post-subsampling frames = 5.6 s at 12.5 Hz
   post-8×-downsample frame rate).
2. **Conv-module cache** — last `kernel_size - 1 = 8` frames of the
   pointwise2 input (so depthwise conv has left context).
3. **Subsampling cache** — leftover mel frames at the chunk boundary
   that don't fit a stride-2 × stride-2 × stride-2 boundary.

Per-chunk forward:

```
chunk_mel = [T_chunk, n_mels]
                                                          # subsampling
mel_in  = cat([sub_cache, chunk_mel])
post    = subsampling(mel_in)                             # [T_chunk/8, d]
sub_cache = leftover boundary frames
                                                          # N conformer blocks
for block in blocks:
    x = ffn1(x)
    x = attn_cached(x, K_cache, V_cache, left_ctx, right_ctx)  # updates cache
    x = conv_cached(x, conv_cache)                              # updates cache
    x = ffn2(x)
    x = final_norm(x)
return x, updated_caches
```

The reference C++ implementation is
`benches/tools/parakeet.cpp/src/models/streaming_encoder.cpp`. The
Conformer-block portion of this is now ported (commit `b29c5e6`,
~500 LOC); the streaming-subsampling portion (mel carryover for chunk
boundaries) and the engine-level wiring (`ParakeetStreamingEngine` with
state-carrying TDT decode) remain.

Mechanical correctness of the Conformer-block port is verified by
`bin/parakeet_streaming_verify` — feeding the whole utterance through
`encode_chunked_post_sub` with `att_context_left = usize::MAX` and
`att_context_right = usize::MAX` produces output bit-identical
(`max |Δ| = 0.00e0`) to the batch `Parakeet::encode` path.

Once cached encoder lands:
- `ParakeetEngine::push_audio` runs `encode_cached(chunk, &mut cache)`
  on every chunk and feeds the partial encoder output through a
  streaming TDT decoder (TDT is already incremental — emit-per-frame,
  state carried via `(h, c, last_token)`).
- Partial transcripts surface every ~200 ms with ~250 ms total latency
  (200 ms chunk + ~50 ms cached encoder + ~5 ms TDT step).

## What ships today

- `ParakeetEngine` implements `SttEngine` (buffer-and-finalize).
- `vocalize --mic --parakeet` works for short utterances.
- `vocalize --stream-bench --parakeet` works for measuring the
  buffer-and-finalize latency profile.
- Bench harness has `vocalize-rs-parakeet` and `vocalize-rs-parakeet-ctc`
  rows alongside `parakeet` (parakeet.cpp reference).

The path to frame-incremental streaming is documented above; the
infrastructure work and a streaming-trained NeMo model download are
both prerequisites.
