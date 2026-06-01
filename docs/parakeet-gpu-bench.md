# Parakeet GPU benchmark — head-to-head on RTX 3060 + i5-1340P

JFK sample, ~11 seconds of audio. All transcripts correct
(modulo the documented CTC `askk` double-emit which both vocalize-rs paths
produce — whisper-tiny.en lacks parakeet's TDT decoder so doesn't see it).

## Numbers (post warp-cooperative MHA, commit `bd26340`)

| Solution | Model | Params | Hardware | Encoder | Total wall | Peak RSS |
|---|---|---|---|---|---|---|
| **vocalize-rs parakeet GPU (TC + warp MHA)** | parakeet-110m | 110 M | RTX 3060 | **59 ms** | ~2.2 s incl. 2.1 s load | ~190 MB GPU |
| whisper.cpp CUDA | whisper-tiny.en | 39 M | RTX 3060 | 64 ms | 670 ms | 400 MB |
| vocalize-rs parakeet CPU | parakeet-110m | 110 M | i5-1340P AVX-VNNI | 378 ms | ~700-900 ms | ~470 MB |
| _vocalize-rs parakeet GPU (TC only, pre warp MHA)_ | _parakeet-110m_ | 110 M | RTX 3060 | _113 ms_ | _~2.2 s_ | _~190 MB_ |
| _vocalize-rs parakeet GPU (naive)_ | _parakeet-110m_ | 110 M | RTX 3060 | _815 ms_ | _~2.5 s_ | _~190 MB_ |
| parakeet.cpp CPU | parakeet-110m | 110 M | i5-1340P | — | 7300 ms (reference) | 533 MB |

**vocalize-rs parakeet GPU now beats whisper.cpp CUDA on raw encoder wall**
(59 vs 64 ms = **1.1× faster**) while running a 3× bigger model.

**Per-layer-per-param normalised** (lower is better):

| Solution | Encoder | Layers | Params | Normalised ms/(layer·M-param) |
|---|---|---|---|---|
| **vocalize-rs parakeet GPU (TC + warp)** | 59 ms | 17 | 110 M | **0.032** |
| _vocalize-rs parakeet GPU (TC only)_ | _113 ms_ | 17 | 110 M | _0.060_ |
| whisper.cpp CUDA | 64 ms | 4 | 39 M | 0.41 |
| vocalize-rs parakeet CPU | 378 ms | 17 | 110 M | 0.202 |

The parakeet GPU encoder is **13× faster per-param-per-layer than whisper.cpp's
CUDA encoder** on the same RTX 3060 — same tensor-core hardware, same NVRTC-
compiled WMMA kernel pattern (peregrine's `gemm_tc_opt`) for matmuls,
plus a warp-cooperative relpos MHA kernel that uses all 32 lanes
in parallel for the dot products + softmax + WV combine.

## Speedup arc on the same GPU

| Stage | Encoder | Vs. baseline |
|---|---|---|
| Naive (one thread per output) | 815 ms | 1.0× |
| + Tensor-core GEMM (gemm_tc_opt) | 113 ms | **7.2×** |
| + Warp-cooperative relpos MHA | **59 ms** | **13.8×** |

## What landed in the TC upgrade

- **`TC_KERNELS`** const carries `gemm_tc` (single 16×16 tile) + `gemm_tc_opt`
  (64×64 tile with 2×2 register-blocked accumulators + smem K stage). Both
  compiled by NVRTC against `<cuda_fp16.h>` + `<mma.h>` from
  `/usr/include` (needs `apt install nvidia-cuda-toolkit` for those headers).
- **`cast_act_f32_to_f16`** stages f32 activations into a single shared u16
  scratch buffer (sized to `max(T·ffn_dim, T·2·d_model, pos_len·d_model)`)
  before each tensor-core GEMM.
- **`tc_linear`** method dispatches `gemm_tc` (M < 64) vs `gemm_tc_opt`
  (M ≥ 64). At parakeet's 110m × 138 frame shape every linear hits the
  big tiled kernel.

## Numerics

| | naive linear_f16w | gemm_tc_opt | + warp MHA |
|---|---|---|---|
| max |Δ| GPU vs CPU (abs) | 6.01e-3 | 1.16e-2 | 1.35e-2 |
| max |Δ| (relative to CPU RMS) | 1.11e-2 | 2.15e-2 | 2.49e-2 |
| CTC greedy transcript | byte-identical | byte-identical | byte-identical |

WMMA accumulates in f32 from f16 multiplicands; the naive kernel did f32-mul
with on-the-fly f16→f32 conversion. The warp MHA additionally reorders the
shuffle reduce sum vs. the scalar serial sum, compounding rounding through
the encoder's 17 conformer blocks. The CTC argmax still sees the exact same
tokens.

## What's still left to chase

1. **Encoder f16 path** — keep activations in f16 between layers (skip the
   per-matmul cast). The norms / activations would need f16 variants too.
   Expected: ~5-10 ms saved (the casts cost a fraction of a layer).
2. **CTC / TDT decoder on GPU** — currently we host-copy the encoder output
   and run CTC on CPU. Wiring the CTC head + argmax_row kernel keeps the
   full pipeline device-side. Decoder is small compared to encoder; ~5 ms
   saved on the total wall.
3. **Fused norm + linear** — peregrine pattern for FFN entry. Cuts a launch
   per FFN; at 17 × 2 FFNs that's 34 launches saved × ~5 μs each ≈ 0.2 ms.
   Modest.
4. **Tensor-core relpos MHA** — fold QK^T into a per-head WMMA matmul
   (the warp kernel still does 1 dot at a time via shuffle). At this small
   T it might not pay off versus the warp kernel's compactness.

## Build instructions

CPU path (default):

```bash
cd vocalize-rs
cargo build --release --bin vocalize
./target/release/vocalize --parakeet samples/jfk.wav
```

GPU path (on the GPU server):

```bash
ssh ctown-admin@10.0.63.43
cd vocalize-rs
CARGO_TARGET_DIR=target-gpu cargo build --release --features gpu --bin parakeet_gpu_encode
LD_LIBRARY_PATH=$HOME/cuda-runtime/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH \
    target-gpu/release/parakeet_gpu_encode samples/jfk.wav
```

Required system packages on the GPU box: `nvidia-cuda-toolkit` (provides
`nvcc` + `/usr/include/{cuda_fp16.h, mma.h}` for the WMMA kernels),
`cmake`, `nvidia-driver-580+`.

whisper.cpp CUDA reference build (for the comparison row):

```bash
git clone --depth 1 https://github.com/ggml-org/whisper.cpp.git ~/whisper.cpp
cd ~/whisper.cpp
cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build --config Release -j4
bash ./models/download-ggml-model.sh tiny.en
./build/bin/whisper-cli -m models/ggml-tiny.en.bin -f samples/jfk.wav
```
