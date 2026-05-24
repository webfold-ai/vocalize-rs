# Streaming SSM acoustic model — design & training spec

Goal: replace Whisper in the mic path with a **frame-synchronous, causal** acoustic
model that emits tokens *as you speak*, with **~50 ms emission latency** on CPU, pure
Rust inference, English, single-speaker (Clay). This is the architecture Whisper's
472 ms per-inference floor can't reach (see `../README.md` and the latency analysis).

The existing `src/model.rs` skeleton (logmel → in_proj → diagonal SSM → MLP → CTC head
→ greedy decode) is the right shape. This spec scales it up, makes the latency budget a
first-class constraint, and defines how to train and ship it.

---

## 1. Latency budget (the thing we design to)

Local, so **zero transport latency** (this is the 0 ms where a LiveKit + cloud-STT
pipeline spends ~50 ms transport + ~150–300 ms STT). Our latency is purely:

| component | budget | set by |
|---|---:|---|
| transport | **0 ms** | local |
| mel frame cadence | 10 ms | hop = 160 @ 16 kHz (existing) |
| chunk size `C` | `C × 10 ms` | how many frames we process per step |
| model lookahead `L` | `L × 10 ms` | future frames the model may see — **the accuracy knob** |
| per-frame compute | < 5 ms | model size (see §4) |
| CTC collapse + commit | ~0 ms | frame-synchronous greedy |
| **emission latency** | **≈ (C + L) × 10 ms + compute** | |

Operating point target: **C = 4, L = 1** → ~50 ms + compute. Fully causal (`L = 0`)
gets ~40 ms but costs WER. We will sweep `L ∈ {0,2,4,8}` and pick from the WER/latency
curve. Compute is *not* the limiter for the model in §4 — lookahead is.

---

## 2. Frontend (reuse `dsp.rs`, one change)

- 16 kHz mono, 25 ms frame (400), **10 ms hop (160)**, n_fft 512 — unchanged.
- **n_mels: 40 → 80.** Cheap, gives the model headroom; changes `in_proj` input dim only.
- Per-frame **online normalization**: subtract a running/cached global mean & inverse-std
  (stored alongside weights), so streaming and batch see identical features.
- No MFCC/DCT for the model path (log-mel is the input); MFCC stays for diagnostics.

The frontend already runs frame-synchronously, so it streams as-is.

---

## 3. Streaming contract

- Audio arrives in chunks of `C` frames (e.g. 40 ms). The model keeps **O(1) SSM state**
  across chunks — no re-encode, no growing window, cost ∝ audio length.
- Each chunk emits CTC logits for its frames; greedy-collapse with carried `prev` token,
  then **LocalAgreement-2** (reuse `streaming.rs`) commits the stable prefix and keeps a
  short provisional tail that may be revised by the next chunk.
- On end-of-utterance: flush remaining state (≤ one chunk), commit the tail.

```mermaid
flowchart LR
    A["chunk of C frames"] --> N["online mel-norm"]
    N --> S["SSM stack (state carried)"]
    S --> H["CTC head → logits"]
    H --> G["greedy collapse (carry prev)"]
    G --> LA["LocalAgreement-2"]
    LA --> C1["commit stable prefix (emit now)"]
    LA --> C2["provisional tail (revisable)"]
    S -. O(1) state .-> S
```

---

## 4. Model architecture

Stack of causal SSM blocks (Conformer-flavored, but recurrent core so it's truly
frame-synchronous, not attention over a window):

```
logmel[80] → in_proj(80→d) →  N × Block  → CTC head(d→V)
Block(x):
  x = x + DWConv_causal(LN(x), k)        # local context; right pad = L for lookahead
  u = Linear(LN(x) → d)
  h = a ⊙ h_prev + (1−a) ⊙ u             # diagonal SSM, O(1) state  (a = σ(decay))
  x = x + Linear(SiLU(h) → d)            # SSM output projection + residual
  x = x + MLP(LN(x))                     # Linear(d→4d) GELU Linear(4d→d)
```

- **Causality:** SSM is causal by construction; the only future context is the depthwise
  conv's right padding, sized to `L` frames. So **lookahead is exactly `L`** and tunable.
- **CTC head**, char-level. Extend vocab from 29 → **~32**: blank, space, a–z, apostrophe,
  period, comma, question mark. (Casing & richer punctuation stay in `commands.rs`.)

### Size configs

| config | d_model | layers | MLP | ≈ params | ≈ MACs/frame | use |
|---|--:|--:|--:|--:|--:|---|
| **S** | 192 | 6 | 4× | ~2 M | ~2 M | fastest, first bring-up |
| **M (default)** | 256 | 8 | 4× | ~5.3 M | ~5 M | target accuracy/speed |
| **L** | 384 | 12 | 4× | ~17 M | ~16 M | if WER needs it |

At config M, ~5 M MACs/frame ≈ ~10 MFLOP → ~1 ms/frame single-thread on the i5-1340P, so
a 40 ms chunk decodes in ~4 ms. **Compute is ~10× under the latency budget** — confirming
latency is gated by `C + L`, not the math. (Far smaller than the original 35–40 M
FastConformer idea, because single-speaker lets us trade capacity for speed.)

---

## 5. Decoding head: CTC (v1) vs RNN-T (later)

- **CTC (chosen for v1):** frame-synchronous, greedy + LocalAgreement, no autoregression
  → lowest latency, trivial pure-Rust inference, matches the existing skeleton. Weakness:
  conditional independence (no built-in LM) → occasional spelling slips. Mitigations:
  char-level + single-speaker + (optional) a tiny 5-gram char LM for shallow rescoring.
- **RNN-T (revisit if WER insufficient):** predictor + joiner gives an implicit LM and
  usually lower WER, still streaming — but adds a predictor net, beam search, and more
  Rust inference complexity + a little latency. Not v1.

---

## 6. Data & labels — bootstrap with the Whisper we already have

We don't need a hand-labeled corpus: **use Whisper as the teacher.**

1. **Collect Clay's audio:** read prompts (e.g. LibriSpeech/Harvard sentences) + real
   dictation sessions. Target ~10–20 h; mics/rooms varied for robustness.
2. **Auto-label** every clip with `whisper small.en` (better labels than tiny.en) → noisy
   `(audio, text)` pairs. This is sequence-level distillation / self-training.
3. **Small gold eval set:** hand-correct ~30–60 min of Clay audio for honest WER (so we
   don't measure ourselves against Whisper's own mistakes).
4. **General-English bootstrap:** pre-train on LibriSpeech (or a subset, real labels) so
   the acoustic model isn't learning English from scratch, then **fine-tune hard on Clay**
   (single-speaker adaptation — overfitting to one voice is the goal here).
5. **Augmentation:** SpecAugment (time/freq masks), speed perturb (0.9–1.1×), and
   noise/reverb so it survives different rooms and the laptop mic.

```mermaid
flowchart TD
    R["Clay recordings (~10-20h)"] --> T["whisper small.en auto-label"]
    L["LibriSpeech (real labels)"] --> P1["pre-train CTC"]
    T --> FT["fine-tune on Clay"]
    P1 --> FT
    G["hand-corrected gold set (~45min)"] --> EV["WER eval (honest)"]
    FT --> EV
    FT --> EX["export safetensors"]
```

---

## 7. Training recipe — **pure Rust** (decided)

Entire stack in Rust, training included. The framework provides autograd + GPU for the
**model**; the **CTC loss** is our own (the Rust ecosystem has none).

- **CTC loss + gradient:** implemented and numerically verified in `src/ctc.rs`
  (log-space forward–backward; gradient matches finite differences; CTC row-sum identity
  holds). It returns `d(loss)/d(logits)`, injected as the gradient of the model's logit
  output node so the framework's autograd differentiates the model params.
- **Framework: candle on CPU (the i5-1340P).** No NVIDIA anywhere. candle's CPU backend
  (multi-threaded `gemm`, AVX2/FMA) trains this small model fine; autograd + `candle-nn`
  AdamW + `CustomOp` for the CTC gradient all work on CPU (already demonstrated by
  `src/bin/train.rs`). Inference is CPU too, so train and deploy on the same machine.
  > **No GPU required.** A `cuda` feature exists purely as an *optional* accelerator if we
  > ever want the full-LibriSpeech bootstrap on the separate 3060 box — not part of the
  > default path. CPU feasibility (i5-1340P): Clay fine-tune = minutes–hours; LibriSpeech
  > *subset* (10–50 h) bootstrap = ~minutes/epoch; full 960 h LibriSpeech = impractical on
  > CPU, so we use a subset and lean on single-speaker fine-tuning.
- **Model definition:** built in the chosen framework for training (autograd). Inference
  uses the hand-rolled `model.rs` forward on CPU; we **logit-match** it against the
  framework reference on held-out frames (same technique as the existing GGUF-compare
  harness) to guarantee train≡infer. Native **safetensors** export → `load_weights`.
- **Streaming-consistent training:** apply the same `C`/`L` right-context mask in training
  as at inference, so we train the actual operating point, not a non-causal proxy.
- **Optimizer:** AdamW, LR 3e-4, warmup 2k steps, cosine decay; weight decay 0.01.
- **Precision:** f32 on CPU (candle CPU path). Model stays config S/M (~2–5 M) to keep
  CPU training tractable.
- **Schedule:** LibriSpeech *subset* (10–50 h) pre-train → Clay fine-tune (lower LR, many
  epochs; single-speaker overfit is the goal). Hours on the i5, not a GPU job.
- **Augmentation:** SpecAugment (time/freq masks) + speed perturb + noise/reverb,
  implemented as cheap tensor ops in the training pipeline.
- **Checkpoint selection:** lowest WER on the gold eval set.

**Status:**
- CTC loss ✅ done & verified (`src/ctc.rs`, finite-difference checked).
- Training loop ✅ closes end-to-end in pure Rust **on the i5-1340P CPU**
  (`src/bin/train.rs`): candle autograd through a diagonal-SSM model + CTC via
  `CustomOp1` + AdamW overfits a synthetic example (loss 47.3 → 0.002, decodes the
  target). No GPU involved.
- Hardware: **train + infer on the i5-1340P, CPU, no NVIDIA.** The 3060 box + `cuda`
  feature stay available as an optional accelerator for a full-LibriSpeech bootstrap, but
  are not on the default path.

Next: scale `train.rs` to config S/M (§4) with streaming masking → data pipeline (§6:
record Clay + Whisper auto-label) → LibriSpeech-subset bootstrap → fine-tune → export →
wire `SsmStreamingEngine` into `--mic`.

---

## 8. Export & Rust inference

- Export named tensors to **safetensors**; store global mel mean/std with them.
- Implement `AcousticModel::load_weights(path)` in `src/model.rs` (the TODO): read with
  the pure-Rust `safetensors` crate, fill `in_proj`/per-block params/`head`. Keep the
  hand-written FMA forward — extend it from 1 block to the `N`-block stack above.
- New `SsmStreamingEngine` implementing `SttEngine`: carries SSM state across
  `push_audio` chunks, runs greedy + LocalAgreement, emits committed text per chunk.
  Swap it in for `WhisperEngine` in the `--mic` loop.

---

## 9. Acceptance criteria

- **Latency:** measured emission latency ≤ ~60 ms at the chosen `(C,L)`; finalization
  (after you stop) ≤ one chunk. Reuse the bench harness, add an emission-latency probe.
- **Accuracy:** WER on the gold Clay set — usable ≤ 10 %, good ≤ 5 %. Report the WER/
  latency curve over `L ∈ {0,2,4,8}` and pick the operating point.
- **Footprint:** model < 25 MB on disk; RSS < a few hundred MB; real-time factor ≪ 1 on
  one core.

---

## 10. Milestones

1. **Data pipeline** — record/collect Clay audio, Whisper auto-label, gold eval set, augmentation.
2. **PyTorch model + CTC training** — streaming-masked; LibriSpeech pre-train → Clay fine-tune.
3. **Export + Rust** — safetensors export; `load_weights` + `SsmStreamingEngine` + state-carrying greedy/LocalAgreement.
4. **Eval & tune** — WER/latency sweep over `L`; pick operating point.
5. **Ship** — replace Whisper in `--mic`; keep Whisper as the offline/file fallback.

---

## 11. Risks (honest)

- **Accuracy at small size + low lookahead** — the real risk; latency is the easy axis.
  Single-speaker + LibriSpeech bootstrap is the main mitigation.
- **Pseudo-label noise** — Whisper errors propagate into training. Mitigate with a
  hand-corrected gold eval set and a stronger teacher (`small.en`/`base.en`).
- **Train/infer mismatch** — avoided by streaming-consistent masking in training.
- **Char-CTC spelling** — optional tiny char-LM rescoring if needed.
- **SSM expressiveness** — static-decay diagonal SSM may underfit; fallback is an
  input-dependent (selective/Mamba-style) decay or adding RNN-T, both at higher cost.
