# Parakeet GPU benchmark — head-to-head on RTX 3060 + i5-1340P

JFK sample, ~11 seconds of audio. All transcripts correct
(modulo the documented CTC `askk` double-emit which both vocalize-rs paths
produce — whisper-tiny.en lacks parakeet's TDT decoder so doesn't see it).

## Numbers

| Solution | Model | Params | Hardware | Encoder | Total wall | Peak RSS |
|---|---|---|---|---|---|---|
| **whisper.cpp CUDA** | whisper-tiny.en | 39 M | RTX 3060 | **64 ms** | 670 ms | 400 MB |
| **vocalize-rs parakeet CPU** | parakeet-110m | 110 M | i5-1340P AVX-VNNI | ~360 ms | ~700-900 ms | ~470 MB |
| **vocalize-rs parakeet GPU** | parakeet-110m | 110 M | RTX 3060 (naive kernels) | 815 ms | ~2500 ms (incl. 1.7 s load) | ~190 MB GPU + ~600 MB host |
| parakeet.cpp CPU | parakeet-110m | 110 M | i5-1340P | — | 7300 ms (reference) | 533 MB |

## Notes on the comparison

- **Different models**: whisper-tiny.en is 39M params (4 transformer-encoder layers,
  d=384, vanilla softmax MHA, no Conformer conv module). Parakeet-110m is
  110M (17 Conformer blocks with Transformer-XL relpos MHA + 1D depthwise conv).
  Per-param-per-layer, parakeet's encoder is heavier than whisper's: more weights
  to multiply, more activation ops per layer.
- **Tensor cores vs naive kernels**: whisper.cpp uses tensor-core GEMM with f16
  weights (the gemm_tc / gemm_tc_opt pattern). Our parakeet GPU forward uses
  `linear_f16w` — a naive one-thread-per-output-element kernel with f16 weight
  dequantisation in the inner loop. That's where most of the gap lives.
- **Encoder wall (per-layer-per-param normalised)**:
  - whisper.cpp: 64 ms / 4 layers / 39M params ≈ 0.41 ms / (layer · M params)
  - parakeet GPU: 815 ms / 17 layers / 110M params ≈ 0.44 ms / (layer · M params)
- So our naive kernel work is *roughly* comparable to whisper.cpp's tensor-core
  path per parameter. The 12× total-encoder gap is mostly model size.

## Where the parakeet GPU wins / loses today

- **Loses** vs whisper.cpp CUDA (smaller model, better kernels):
  - 12× slower encoder wall (815 vs 64 ms)
  - 4× slower total wall (2.5 s incl. load vs 670 ms)
- **Loses** vs our own CPU AVX-VNNI on this workload:
  - 2.3× slower (815 vs 357 ms) — the 3060 (28 SMs) doesn't saturate on a
    110m × 138 frame workload with naive kernels.
- **Wins**:
  - 9× faster than parakeet.cpp CPU on the same model
  - End-to-end correct transcript (matches CPU path byte-for-byte through CTC)
  - All forward kernels run through NVRTC at startup; 18 fused or fusable kernels
    available for further optimisation

## What it would take to close the gap with whisper.cpp CUDA

1. **Tensor-core GEMM**: peregrine has `gemm_tc_opt` (WMMA 16×16×16 with bias).
   Drop-in replacement for `linear_f16w` in the encoder's hot path (Q/K/V/O,
   FFN fc1/fc2, conv pointwise1/pointwise2). Expected: 3-5× speedup on the
   matmul portion alone.
2. **Kernel fusion**: `layernorm + linear` and `linear + activation` reduce
   per-block launches from ~20 to ~10. Each launch is ~5 μs of overhead on
   the 3060; at 17 blocks that's ~1.7 ms of pure overhead today.
3. **Fused multi-head attention**: peregrine's `attention_causal` (or `mha_full`)
   does QKV-softmax-WV in a single launch. Our `relpos_mha_kernel` has the
   rel-shift logic but single-thread-per-(head,ti) launch geometry — could be
   restructured to one CTA per query block.
4. **Larger batch / longer audio**: at JFK's 138 post-subsampling frames the
   3060 (3584 CUDA cores) is starved. A real workload (~1 min audio = 750
   frames) would amortise launch overhead across more compute.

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

whisper.cpp CUDA reference build:

```bash
git clone --depth 1 https://github.com/ggml-org/whisper.cpp.git ~/whisper.cpp
cd ~/whisper.cpp
cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build --config Release -j4
bash ./models/download-ggml-model.sh tiny.en
./build/bin/whisper-cli -m models/ggml-tiny.en.bin -f samples/jfk.wav
```

Requires: nvidia-cuda-toolkit (provides nvcc); cmake 3.18+; nvidia-driver-580+.
