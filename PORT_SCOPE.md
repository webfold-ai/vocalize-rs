# PORT_SCOPE — sovereign STT training (drop `candle`)

> Scoped 2026-05-27. **Do not start coding until the live training run lands** (currently
> `train_384long` on the 3060, CER 0.441 dropping — don't re-platform mid-flight). This doc is the
> execution map; the actual work begins after the run proves the rotor architecture.

## Why

Inference is **already sovereign** — `model.rs::F32Backend` (+ `rotor.rs`, `scan.rs`, `ctc.rs`,
`streaming.rs`) runs candle-free; the deployed real-time dictation never links candle's runtime path.
**Only training** uses candle, and only in 3 places: `bin/train.rs` (the trainer), `model.rs`'s
`CandleBackend` thunk, and `whisper.rs` (a baseline). candle is the *training scaffold* — autograd +
`AdamW` + `VarMap`.

Going sovereign for training too:
- **kills a real drift risk** — the rotor forward is written twice today (candle in `bin/train.rs`,
  sovereign in `rotor.rs`/`model.rs`); they must compute identically or trained weights misbehave at
  inference. One definition removes that hazard.
- **is the thesis** — candle is the legacy-autograd framework we exist to replace; sovereign unlocks
  forward-only / rotor-reversible learning + native fp8/int8 flaw-store in the loop.
- **is ~80% wiring** — most backward pieces already exist (below).

## Shape of the port

`arch.rs` defines the net **once** over the `Backend` trait
(`in_proj → N×block → head`; block = pre-norm SSM sub-layer + pre-norm MLP sub-layer). Two backends
interpret it today: `F32Backend` (sovereign inference) and `CandleBackend` (candle training).
**The port = add a third path: a sovereign training backend that supplies per-op gradients + an
optimizer.** `bin/train --logit-match` already cross-checks the forward against candle — that's the
built-in correctness oracle; add a grad-check beside it.

Kernel sources referenced below:
- **GC** = `../peregrine-unsloth/gguf-compare/src/gpu.rs` (hand-rolled cudarc kernels) and `scan.rs`.
- **V** = this crate (`vocalize-rs/src`).

## Per-op map (candle now → sovereign)

| Piece (`arch.rs` primitive) | candle now | sovereign replacement | status |
|---|---|---|---|
| CTC loss → `d(loss)/d(logits)` | `CtcOp` wraps `ctc.rs` | **V `ctc.rs::ctc_loss`** (log-space fwd-bwd, num-verified) | ✅ already sovereign |
| Diagonal-SSM scan fwd+bwd | candle custom op | **V `scan.rs::{scan_forward_batch, scan_backward_batch}`** | ✅ already sovereign |
| Affine `y=xWᵀ+b` bwd | candle matmul | GC `gemm_nn` (dx) · `gemm_tn` (dW) · `col_sum` (db) | exists |
| GELU bwd | candle `.gelu()` | GC `gelu_bwd` | exists |
| AdamW + grad-clip + LR sched | candle `AdamW` / `clip_grad_norm` (`bin/train.rs`) | GC `adam` + `sumsq` + global-norm clip + warmup/cosine | exists (general) |
| SiLU bwd | candle | **new** pointwise `silu'(x)=σ(x)(1+x(1−σ(x)))` | trivial new |
| LayerNorm bwd (biased, mean-centered) | candle `LayerNorm` | **extend** GC `prenorm_bwd` (it's RMSNorm) with centering term + bias grad | small new |
| Residual add bwd | candle `+` | grad copy/add | trivial |
| **Rotor mixer bwd** | `bin/train.rs::parallel_rotor` (autograd) | **new chunked adjoint** (decomposes — below) | the real work |
| Param storage | candle `VarMap`/`VarBuilder` | device buffers + safetensors (V already saves these) | small |

LM-specific GC kernels to **skip**: `embed`/`embed_b`, `unembed_dy`/`unembed_dWu`, `ce_grad_seq`.

## The one substantive piece — rotor mixer backward

Forward (`rotor.rs::rotor_forward_init`): `ψ_t = ρ⊙R(θ_t)ψ_{t-1} + (1−ρ)⊙u_t`, with `θ = theta_gen·u`
(input-selective angle via a `Linear`), per-plane damping `ρ = σ(decay)`.

It **decomposes** via the factored form already in `rotor.rs::rotor_forward_parallel`
(`ψ = R(Φ)·decayscan(R(−Φ)u)`, `Φ = cumsum θ`) — the same factoring `bin/train::parallel_rotor` runs
forward. So the adjoint is assembled from parts that mostly exist:

1. **rotation adjoint** `R(±Φ)` — orthogonal, so the backward is just the transposed rotation; easy.
2. **decay-scan backward for `S`** → **reuse V `scan.rs::scan_backward_batch`** (already sovereign).
3. **`Φ` adjoint** = reverse-cumsum of `dΦ` — easy.
4. **`θ = theta_gen·u`** → matmul backward: GC `gemm_tn` (dWθ), `gemm_nn` (du) — exists.
5. **dρ** (per-plane damping) — accumulate over `t`.

- **Reference adjoint shape:** GC `recur_scan_bwd_s` + `theta_grad_s` (the SO(2) reverse-scan
  `A_t = r_t + ρ⊙Rᵀ·A_{t+1}` with chunk-boundary carry). Adapt, don't drop in — the GC version fuses
  the LM readout/gelu and uses a learned (not input-generated) θ.
- **Chunked**, checkpointing chunk-boundary `ψ`, because damping `ρ<1` breaks exact reversal (inverse
  divides by `ρ`, blows up as `∏1/ρ`). The pure-unitary `ρ=1` rotor *is* exactly reversible (O(1)
  memory, no stored activations) — the forward-only ideal; the damped trainer uses chunk checkpoints.

## Execution order

1. **Diagonal-SSM config candle-free FIRST.** Needs only the easy tier — Affine/LayerNorm/SiLU/GELU
   backward + the optimizer wiring; scan-bwd and CTC are already sovereign. Grad-check the assembled
   backward against candle (extend the `--logit-match` harness with a `--grad-match`). This proves the
   sovereign trainer end-to-end on the simpler mixer.
2. **Add the rotor backward** (the chunked adjoint above) → parity with the current candle rotor run.
3. **Drop the candle dep entirely** — remove `candle-*` from `Cargo.toml`, delete `CandleBackend` and
   `whisper.rs`; one rotor definition shared by train + infer.

## Status snapshot (what's done vs. to-build)

- ✅ Sovereign already: inference forward, CTC loss+grad, diagonal-scan fwd+bwd.
- ♻️ Reuse from GC: gemm (nn/tn), col_sum, gelu_bwd, adam, sumsq, grad-clip, warmup/cosine.
- 🔨 New: SiLU bwd (trivial), LayerNorm bwd (small extension of `prenorm_bwd`), **rotor chunked adjoint
  (the bulk)**, optimizer/param glue (Vec<f32>/CudaSlice + safetensors instead of VarMap).
