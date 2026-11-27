# Verifying the 0.6b parakeet loaders end-to-end

## Status (2026-06-01, this session)

### Verified

- `nvidia/parakeet-rnnt-0.6b` downloaded + converted to safetensors via
  `convert_nemo.py --model rnnt-600m`. Vocab extracted from the `.nemo`
  archive (WordPiece, 1023 entries + blank).
- `nvidia/parakeet-tdt-0.6b-v2` downloaded + converted via the new
  `--model 600m-tdt-v2-en` preset (added to `convert_nemo.py` in
  `benches/tools/parakeet.cpp/scripts/`; 1025-vocab English TDT).
- WordPiece auto-detection added to `ParakeetVocab` — vocab.txt with
  `##`-prefixed continuation tokens decodes correctly without leaking
  `##` markers. `▁`-prefixed SentencePiece vocab still works (110m).
- RNNT decode skip semantics fixed (`skip = 0` for pure-RNNT configs
  → "stay on frame after non-blank emit until blank" pattern, matching
  parakeet.cpp's RNNT greedy decode).
- ParakeetConfig gains `TDT_600M_V2_EN` preset (24-layer, **128-mel**,
  1025-vocab English TDT) — distinct from the multilingual `TDT_600M_V3`
  (128-mel + 8193 vocab) and English `RNNT_600M` (80-mel + 1025 vocab).
- 110m TDT transcript still byte-identical to pre-refactor output:
  > "And so my fellow Americans, ask not what your country can do for
  > you. Ask what you can do for your country."

### Partial — RNNT 0.6b loads but produces garbage transcript

- The RNNT 0.6b model loads cleanly (all 987 tensors map, no shape
  errors, all dims match the safetensors).  Encoder forward, LSTM
  prediction step, and joint network all run mechanically — the model
  emits ~25 valid token IDs in 2.5 s (4.5× realtime).
- **But the transcript is gibberish** (`"dldntper interest information
  sp examth there v um himill have st that exam there thatill have st
  v um him"`).  Token IDs decode through the (correct) WordPiece vocab
  but spell out unrelated English subwords — the model isn't hearing
  JFK at all.
- This is the SAME mel preprocessing + encoder code that the 110m uses
  perfectly, so the root cause is RNNT-0.6b-specific. Likely culprits:
  - NeMo's RNNT prediction network may use LSTM**P** (LSTM with output
    projection) instead of plain LSTM — extra `weight_hr` projection
    that the converter doesn't currently map.
  - The pred_proj **bias** is present in our safetensors (verified via
    inspect) but parakeet.cpp's `RNNTJoint` constructor uses
    `pred_proj_(false)` (no bias). One of these is wrong; quality
    difference plausibly explainable by a missing transform.
  - Subsampling-stem activation: NeMo's 0.6b may use SiLU where 110m
    uses ReLU. parakeet.cpp's StreamingEncoderConfig has a
    `subsampling_activation` field for this.
- Debugging needs the actual `model_config.yaml` from the `.nemo` to
  see what NeMo's `PreEncoder`, `Decoder`, and `Joint` configs say
  about the 0.6b architecture.

### Blocked — TDT 0.6b-v2 needs `encoder_no_bias` support

- `parakeet-tdt-0.6b-v2`'s encoder has **no biases** on the attention
  q/k/v/out_proj or the FFN fc1/fc2 layers (per `parakeet_inspect`:
  shape lines for `*.weight` exist, `*.bias` lines do not).
- Loading fails on the first missing bias:
  ```
  Error: missing tensor encoder_.layers_.0.ffn1_.fc1_.bias:
         TensorNotFound("encoder_.layers_.0.ffn1_.fc1_.bias")
  ```
- This is parakeet.cpp's `encoder_no_bias = true` config flag (used by
  the streaming Nemotron/EOU variants and apparently also by the v2
  English TDT release).  Fix: add `encoder_no_bias: bool` to
  `ParakeetConfig`, thread it through `load_attn`, `load_ffn`, and
  `load_conv` so they pass `has_bias = !cfg.encoder_no_bias` for the
  linear layers that respect it.  Mechanical change, ~30 LOC.

## Reproducing what works today

```bash
# 1. Download. Both repos host the .nemo archive directly.
hf download nvidia/parakeet-rnnt-0.6b parakeet-rnnt-0.6b.nemo \
    --local-dir models/parakeet-rnnt-0.6b

hf download nvidia/parakeet-tdt-0.6b-v2 parakeet-tdt-0.6b-v2.nemo \
    --local-dir models/parakeet-tdt-0.6b-v2

# 2. Install converter deps. Debian python3 has torch; safetensors is
# pip-only.
pip3 install --user --break-system-packages safetensors

# 3. Convert. Use the new 600m-tdt-v2-en preset for the 1025-vocab
# English TDT (the upstream 600m-tdt preset is for 8193-vocab v3
# multilingual).
python3 benches/tools/parakeet.cpp/scripts/convert_nemo.py \
    models/parakeet-rnnt-0.6b/parakeet-rnnt-0.6b.nemo \
    -o models/parakeet-rnnt-0.6b/model.safetensors \
    --model rnnt-600m

python3 benches/tools/parakeet.cpp/scripts/convert_nemo.py \
    models/parakeet-tdt-0.6b-v2/parakeet-tdt-0.6b-v2.nemo \
    -o models/parakeet-tdt-0.6b-v2/model.safetensors \
    --model 600m-tdt-v2-en

# 4. Extract the model-specific vocab.txt from the .nemo (selective
# tar; the .nemo also has tokenizer.model + model_weights.ckpt which
# we don't need on disk).
mkdir -p tmp-extract
tar -xf models/parakeet-rnnt-0.6b/parakeet-rnnt-0.6b.nemo \
    -C tmp-extract --wildcards '*vocab.txt'
mv tmp-extract/*vocab.txt models/parakeet-rnnt-0.6b/vocab.txt

# 5. Drop the .nemo (~2.4 GB each) — safetensors + vocab.txt are the
# stable interface.
rm models/parakeet-rnnt-0.6b/parakeet-rnnt-0.6b.nemo

# 6. Run.
./target/release/vocalize \
    --parakeet --parakeet-variant 600m-en \
    samples/jfk.wav
```

Same workflow for `parakeet-tdt-0.6b-v2` once the `encoder_no_bias`
loader change lands; vocab is mechanically identical to RNNT (same
training era + tokenizer).

## Reference: parakeet.cpp `convert_nemo.py` preset table

| Preset                | Layers | Vocab  | LSTM cells | CTC? | TDT? | Joint prefix | Mel bins |
|-----------------------|--------|--------|------------|------|------|--------------|----------|
| `110m-tdt-ctc`        | 17     | 1025   | 1          | yes  | yes  | `tdt_joint_` | 80       |
| `600m-tdt`            | 24     | 8193   | 2          | no   | yes  | `joint_`     | 128      |
| `600m-tdt-v2-en` ★    | 24     | 1025   | 2          | no   | yes  | `joint_`     | 128      |
| `rnnt-600m`           | 24     | 1025   | 2          | no   | no   | `joint_`     | 80       |
| `eou-120m`            | 17     | 1027   | 1          | yes  | no   | `joint_`     | 128      |
| `nemotron-600m`       | 24     | 1025   | 2          | no   | no   | `joint_`     | 128      |
| `sortformer`          | 17 + 18 transformer | (decoder-only) |||||

★ Preset added this session in `benches/tools/parakeet.cpp/scripts/convert_nemo.py`.

## Why this is split across human + Rust

Conversion is one-shot per model and lives in a Python ecosystem
(NeMo's archive format is yaml + PyTorch state_dict tarball; the
loader walks it). Once converted, the safetensors is the stable
interface — the Rust loader doesn't depend on NeMo or PyTorch.
