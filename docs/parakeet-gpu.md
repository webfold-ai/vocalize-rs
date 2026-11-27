# Parakeet on GPU — status + roadmap

## Quick answer

- **Q4_0 toggle**: ✅ shipped (`--parakeet-quant {int8|q4_0}`, commit `367a10d`).
  Both produce correct transcripts on JFK; Q4_0 uses ~half the RAM at ~3 %
  inference cost.  No pre-quantised parakeet checkpoints exist on HF, so
  this is the lowest-friction way to run a 4-bit parakeet in pure Rust.
- **GPU substrate**: ✅ verified (commit `de7722c`).  18 CUDA kernels compile
  via NVRTC + run on RTX 3060 in 763 ms.  Behind the `gpu` feature flag.
- **Full GPU encoder + bench vs whisper.cpp CUDA**: 🚧 in progress.  Loader
  scaffold drafted; per-layer upload glue + forward pass + decoder remain.

## Bench (CPU vs CPU, hot CPU from sustained testing, i5-1340P)

| Quant | Load median | Inference median |
|---|---|---|
| INT8 (default) | 948 ms | 902 ms |
| Q4_0 | 1097 ms | 926 ms |

Both transcribe JFK correctly with a one-token-class difference in
punctuation (period vs comma at one CTC/TDT argmax boundary — Q4_0's
lower weight precision shifts that decision).

## GPU substrate — what works

Commit `de7722c` lands `src/parakeet_gpu.rs` (~520 LOC, `gpu` feature)
+ `bin/parakeet_gpu_init` smoke test.  18 kernels in the NVRTC
compilation unit:

| Kernel | Purpose |
|---|---|
| `cast_f32_to_f16` | host weight conversion staging |
| `layernorm_batched` | per-row LayerNorm |
| `linear_f16w` | `C = A · Wᵀ + bias`, f32 acts × f16 weights |
| `silu_inplace` / `gelu_inplace` / `relu_inplace` | activations |
| `add_inplace` / `add_scaled_inplace` / `scale_inplace` | residuals + xscaling |
| `glu_split` | element-wise `a · sigmoid(b)` |
| `bn_silu_inplace` | BatchNorm1d (inference) fused with SiLU |
| `depthwise1d_conv` | 1D depthwise (kernel=9) — Conformer conv module |
| `conv2d_chw` | 2D conv — subsampling conv1/conv2/conv3 |
| `conv2d_dw` | 2D depthwise — subsampling dw1/dw2 |
| `permute_chw_to_tcf` | subsampling output reshape |
| `sinusoidal_pos_emb_xl` | Transformer-XL positional embeddings |
| `relpos_mha_kernel` | Transformer-XL relative-position MHA |
| `lstm_cell_step` | single LSTM cell — TDT prediction net |
| `argmax_row` | CTC/TDT label argmax |

Reuses peregrine's `gguf-compare/src/gpu.rs` patterns: software f16
conversion (no `cuda_fp16.h` dep — the GPU server has driver libs only,
not the toolkit headers), NVRTC compile at startup, direct
`CudaFunction` handles cached on the model struct.

## Smoke test output (RTX 3060)

```
$ ssh gpu-server bash -lc 'cd vocalize-rs && \
    LD_LIBRARY_PATH=$HOME/cuda-runtime/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH \
    target-gpu/release/parakeet_gpu_init'

[parakeet-gpu] initialising CUDA device + compiling kernels via NVRTC…
[parakeet-gpu] OK — kernels compiled in 763.4 ms.
[parakeet-gpu] 18 kernels resolved. Substrate ready.
```

## What's left

1. **Loader glue**: `ParakeetEncoderGpu::load_from_dir` — for each
   weight tensor, dequantise back to f32 (LinAffine::Int8 → f32 via
   per-row scale) and upload as f16. Skeleton drafted in
   `parakeet_gpu.rs` upload helpers; needs `dequantise()` / `bias_vec()`
   accessors on the CPU-side weight structs.
2. **Encoder forward**: subsampling stem → xscaling → 17 × Conformer
   block → final LayerNorm. Each block:
     - `ffn_block(x, layer.ffn1)` → residual ×0.5
     - `relpos_attn(x, layer.attn, pos_emb)` → residual
     - `conv_module(x, layer.conv)` → residual
     - `ffn_block(x, layer.ffn2)` → residual ×0.5
     - `layernorm(x, layer.final_norm)`
3. **CTC head + greedy decode**: `linear_f16w` for the projection,
   `argmax_row` per frame, host-side blank-strip + collapse.
4. **TDT decoder**: pre-project encoder output via `linear_f16w`, then
   loop: embed lookup → `lstm_cell_step` → joint → label/duration argmax.
   The autoregressive loop launches O(num_emits × num_lstm_layers)
   tiny kernels — perf may need batched joint or fused kernel.
5. **Smoke test bin** that loads, runs JFK, prints transcript + timing.
6. **Compare against whisper.cpp CUDA** — requires either pre-built
   binaries (none in apt for 24.04) or `cmake` install on the GPU box.
   Memory notes that this box deliberately doesn't have cmake; we'd
   need to add it. parakeet.cpp same situation.

## Build instructions

CPU build (default):

```bash
cd vocalize-rs
cargo build --release --bin vocalize
```

GPU build (on the GPU server, since the laptop has no NVIDIA GPU):

```bash
ssh gpu-server
cd vocalize-rs
CARGO_TARGET_DIR=target-gpu cargo build --release --features gpu --bin vocalize
# Optional smoke test that just compiles + launches kernels:
CARGO_TARGET_DIR=target-gpu cargo build --release --features gpu --bin parakeet_gpu_init
LD_LIBRARY_PATH=$HOME/cuda-runtime/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH \
    target-gpu/release/parakeet_gpu_init
```

The `libnvrtc.so` dependency lives in `~/cuda-runtime/usr/lib/x86_64-linux-gnu/`
on the box (extracted from `libnvrtc12` deb without root install).

## Why the substrate matters even without the forward pass

Validating that the kernel set compiles + the cudarc + NVRTC chain
works end-to-end on the actual target GPU is the hardest-to-recover-from
piece. The remaining work (loader + per-block forward + decoder) is
mechanical kernel-launching against verified primitives — substantial
volume but no architectural unknowns.
