//! Parakeet TDT-CTC-110m architecture, loaded onto vocalize-rs's
//! INT8+AVX-VNNI+Rayon matmul substrate. NVIDIA's English ASR model with
//! FastConformer encoder + dual TDT/CTC decoder heads.
//!
//! ## Architecture (mapped from `bin/parakeet_inspect`)
//!
//! ```text
//!   mel [T, 80] (16 kHz, 80-bin)
//!     → encoder.subsampling     (4× downsample via depthwise-strided convs)
//!         conv1 [1→256, 3×3] · dw1 [256, 3×3 stride 2] · conv2 [256→256, 1×1]
//!         · dw2 [256, 3×3 stride 2] · conv3 [256→256, 1×1]
//!         · proj [2560→512]
//!     → 17 × FastConformer block
//!         ffn1 (macaron half-FF): LN → fc1 [512→2048] → SiLU → fc2 [2048→512]
//!         attn: LN → MHA-relpos (Q/K/V/O [512,512], 8 heads, head_dim=64,
//!                                 pos_proj [512,512], pos_bias_u/v [8,64])
//!         conv: LN → pointwise1 [512→1024] → GLU(2) → depthwise [512,1,9]
//!               → BatchNorm → SiLU → pointwise2 [512→512]
//!         ffn2 (macaron half-FF): same as ffn1
//!         final_norm: LN [512]
//!     → encoder out [T/4, 512]
//!
//!   ── decoder paths ──
//!
//!   CTC: encoder.proj [512→1025] (Conv1d-1×1)
//!     → per-frame argmax → collapse consecutive duplicates → strip blanks
//!
//!   TDT: prediction LSTM (1 cell, hidden=640) over emitted token embeddings
//!     → joint network: enc_proj [512→640] + pred_proj [640→640]
//!       → label_proj [640→1025] (token) + duration_proj [640→5] (frames)
//!     → autoregressive emit with duration-based frame consumption
//! ```
//!
//! ## Scope
//!
//! Loader maps all 706 tensors to typed slots. The full encoder forward
//! (subsampling stem + 17 Conformer blocks: macaron FFNs, Transformer-XL
//! relative-position MHA, GLU/depthwise/BatchNorm conv module) and the CTC
//! decoder (greedy collapse) are implemented and exercised by
//! `bin/parakeet_test` and the `--parakeet` CLI flag in `vocalize`. The TDT
//! decoder (prediction LSTM + joint network + autoregressive duration emit)
//! is the next addition; CTC ships today.

use crate::model::{Affine, Normalize};
use crate::whisper_rotor::LinAffine;
use anyhow::{anyhow, bail, Context, Result};
use safetensors::SafeTensors;
use std::collections::HashMap;

// ════════════════════════════════════════════════════════════════════════════
// Config
// ════════════════════════════════════════════════════════════════════════════

#[derive(Clone, Copy, Debug)]
pub struct ParakeetConfig {
    pub n_mels: usize,              // 80 (110m), 128 (0.6b-v3 multilingual)
    pub d_model: usize,             // 512 (110m), 1024 (0.6b)
    pub n_heads: usize,             // 8 across all sizes
    pub head_dim: usize,            // d_model / n_heads
    pub ffn_dim: usize,             // 2048 (110m), 4096 (0.6b)
    pub n_layers: usize,            // 17 (110m), 24 (0.6b)
    pub subsample_factor: usize,    // 8 (3 × stride-2 in both dims), all sizes
    pub subsampling_channels: usize,// 256 across all sizes
    pub conv_kernel: usize,         // 9 (depthwise), all sizes
    pub vocab_size: usize,          // 1025 (110m / RNNT-0.6b-en), 8193 (TDT-0.6b-v3 multilingual)
    pub blank_id: u32,              // vocab_size - 1, CTC convention
    pub tdt_joint_dim: usize,       // 640 across all sizes
    pub tdt_pred_hidden: usize,     // 640 (LSTM hidden size), all sizes
    pub tdt_n_durations: usize,     // 5  (0/1/2/3/4 frames) for TDT; 0 for pure RNNT
    pub num_lstm_layers: usize,     // 1 (110m), 2 (0.6b)
    pub has_tdt: bool,              // false for pure RNNT (no duration head)
    pub has_ctc: bool,              // true for the hybrid 110m TDT-CTC; false for pure TDT/RNNT
    /// Tensor-name prefix for the joint network.  110m uses `tdt_joint_`
    /// (separate label_proj + duration_proj heads); 0.6b uses `joint_`.
    pub joint_prefix: &'static str,
    /// **xscaling** — multiply subsampling output by `sqrt(d_model)` before
    /// the Conformer blocks. NeMo FastConformer default is `true`; without
    /// it, the post-subsampling magnitudes are off by ~22-32× which collapses
    /// the attention softmax to near-uniform. 0.6b models need this; 110m
    /// also was trained with it (true in the base config) but apparently
    /// tolerates the mismatch better empirically.
    pub xscaling: bool,
    /// **encoder_no_bias** — newer parakeet streaming/v2 models (Nemotron,
    /// parakeet-tdt-0.6b-v2) train with `bias=False` on the encoder's
    /// attention q/k/v/out_proj and FFN fc1/fc2 layers. When true, the
    /// loader skips reading the corresponding `.bias` tensors and synthesises
    /// zero biases (no inference-time difference vs reading a stored zero).
    pub encoder_no_bias: bool,
}

impl ParakeetConfig {
    /// `nvidia/parakeet-tdt_ctc-110m` — English, 80-mel, 110 M params.
    /// Verified empirically from `bin/parakeet_inspect`.
    pub const TDT_CTC_110M: Self = Self {
        n_mels: 80,
        d_model: 512,
        n_heads: 8,
        head_dim: 64,
        ffn_dim: 2048,
        n_layers: 17,
        subsample_factor: 8,
        subsampling_channels: 256,
        conv_kernel: 9,
        vocab_size: 1025,
        blank_id: 1024,
        tdt_joint_dim: 640,
        tdt_pred_hidden: 640,
        tdt_n_durations: 5,
        num_lstm_layers: 1,
        has_tdt: true,
        has_ctc: true,
        joint_prefix: "tdt_joint_",
        xscaling: true,
        encoder_no_bias: false,
    };

    /// `nvidia/parakeet-tdt-0.6b-v2` — English TDT, **128-mel**, 600 M params.
    /// (The "v2" label is a NeMo training revision — v1 was 80-mel, v2 is
    /// the 128-mel English release, v3 is multilingual.)  Stacked LSTM
    /// (2 cells); TDT joint with separate label_proj + duration_proj heads
    /// under the `joint_` prefix.
    pub const TDT_600M_V2_EN: Self = Self {
        n_mels: 128,
        d_model: 1024,
        n_heads: 8,
        head_dim: 128,
        ffn_dim: 4096,
        n_layers: 24,
        subsample_factor: 8,
        subsampling_channels: 256,
        conv_kernel: 9,
        vocab_size: 1025,
        blank_id: 1024,
        tdt_joint_dim: 640,
        tdt_pred_hidden: 640,
        tdt_n_durations: 5,
        num_lstm_layers: 2,
        has_tdt: true,
        has_ctc: false,
        joint_prefix: "joint_",
        // parakeet.cpp's reference 600m-tdt leaves xscaling at its default
        // (false): the subsampling output is NOT multiplied by sqrt(d_model).
        // With it true we inject a 32× DC scale that drowns the per-frame
        // signal — the encoder collapses to a near-flat "silence" (std ~0.04)
        // and the TDT joint sees no usable acoustic deviation.
        xscaling: false,
        // v2 English TDT has no biases on encoder linear layers.
        encoder_no_bias: true,
    };

    /// `nvidia/parakeet-tdt-0.6b-v3` — multilingual, 128-mel, 600 M params.
    /// Architecture pulled from parakeet.cpp's `make_tdt_600m_config()`.
    /// Stacked LSTM (2 cells) for the prediction network; bigger vocab.
    pub const TDT_600M_V3: Self = Self {
        n_mels: 128,
        d_model: 1024,
        n_heads: 8,
        head_dim: 128,
        ffn_dim: 4096,
        n_layers: 24,
        subsample_factor: 8,
        subsampling_channels: 256,
        conv_kernel: 9,
        vocab_size: 8193,
        blank_id: 8192,
        tdt_joint_dim: 640,
        tdt_pred_hidden: 640,
        tdt_n_durations: 5,
        num_lstm_layers: 2,
        has_tdt: true,
        has_ctc: false,
        joint_prefix: "joint_",
        xscaling: true,
        encoder_no_bias: false,
    };

    /// `nvidia/parakeet-rnnt-0.6b` — English RNNT, 80-mel, 600 M params.
    /// Same encoder as `TDT_600M_V3` minus the duration head + English vocab.
    pub const RNNT_600M: Self = Self {
        n_mels: 80,
        d_model: 1024,
        n_heads: 8,
        head_dim: 128,
        ffn_dim: 4096,
        n_layers: 24,
        subsample_factor: 8,
        subsampling_channels: 256,
        conv_kernel: 9,
        vocab_size: 1025,
        blank_id: 1024,
        tdt_joint_dim: 640,
        tdt_pred_hidden: 640,
        tdt_n_durations: 0,   // pure RNNT — no duration head
        num_lstm_layers: 2,
        has_tdt: false,
        has_ctc: false,
        joint_prefix: "joint_",
        xscaling: true,
        encoder_no_bias: false,
    };

    /// Subsampling stem projection's input dimension:
    /// `subsampling_channels × (n_mels / subsample_factor)`.
    /// 110m: 256 × (80 / 8) = 2560.  600m: 256 × (128 / 8) = 4096.
    pub const fn subsampling_proj_in(&self) -> usize {
        self.subsampling_channels * (self.n_mels / self.subsample_factor)
    }

    /// Pick the matching known config by inspecting a few discriminating
    /// tensors — the checkpoint self-describes, so the host (FFI/JNI) needs no
    /// `--variant` menu (axiom XXI). Discriminators, in order:
    ///   * `ctc_decoder_.proj_` present → the hybrid TDT-CTC **110m** (the only
    ///     size with a CTC tower).
    ///   * else the `joint_` prefix (all 0.6b). A `joint_.duration_proj_` head
    ///     means TDT; its `joint_.label_proj_` row count is the vocab size —
    ///     8193 ⇒ multilingual **v3**, else English **v2**.
    ///   * a `joint_.out_proj_` with no duration head ⇒ pure **RNNT-0.6b**.
    pub fn detect(st: &SafeTensors) -> Result<Self> {
        let has = |name: &str| st.tensor(name).is_ok();
        if has("ctc_decoder_.proj_.weight") {
            return Ok(Self::TDT_CTC_110M);
        }
        if has("joint_.duration_proj_.weight") {
            let vocab = st
                .tensor("joint_.label_proj_.weight")
                .map_err(|e| anyhow!("detect: missing joint_.label_proj_.weight: {e}"))?
                .shape()[0];
            return Ok(if vocab >= 8193 {
                Self::TDT_600M_V3
            } else {
                Self::TDT_600M_V2_EN
            });
        }
        if has("joint_.out_proj_.weight") {
            return Ok(Self::RNNT_600M);
        }
        bail!(
            "detect: unrecognised parakeet checkpoint \
             (no ctc_decoder_, joint_.duration_proj_, or joint_.out_proj_ tensor)"
        )
    }
}

// ════════════════════════════════════════════════════════════════════════════
// Sub-structures (mirror the FastConformer block layout, one per .s landmark)
// ════════════════════════════════════════════════════════════════════════════

/// FastConformer subsampling stem: 4× temporal downsample via depthwise convs.
/// Kept f32 (single-shot per utterance, tiny share of wall time).
pub struct Subsampling {
    pub conv1_w: Vec<f32>, // [256, 1, 3, 3]
    pub conv1_b: Vec<f32>, // [256]
    pub dw1_w: Vec<f32>,   // [256, 1, 3, 3]  — depthwise
    pub dw1_b: Vec<f32>,   // [256]
    pub conv2_w: Vec<f32>, // [256, 256, 1, 1]
    pub conv2_b: Vec<f32>, // [256]
    pub dw2_w: Vec<f32>,   // [256, 1, 3, 3]
    pub dw2_b: Vec<f32>,   // [256]
    pub conv3_w: Vec<f32>, // [256, 256, 1, 1]
    pub conv3_b: Vec<f32>, // [256]
    pub proj: LinAffine,   // [2560 → 512]
}

/// Macaron half-FF block (pre-norm, residual ×0.5 outside).
pub struct FfnBlock {
    pub norm: Normalize,
    pub fc1: LinAffine, // [d_model → ffn_dim]
    pub fc2: LinAffine, // [ffn_dim → d_model]
}

/// Conformer relative-position MHA (Transformer-XL style).
pub struct AttnBlock {
    pub norm: Normalize,
    pub q: LinAffine,
    pub k: LinAffine,
    pub v: LinAffine,
    pub o: LinAffine,
    pub pos_proj: LinAffine,
    pub pos_bias_u: Vec<f32>, // [n_heads, head_dim]
    pub pos_bias_v: Vec<f32>, // [n_heads, head_dim]
}

/// Conformer convolution module: pointwise-GLU → depthwise → BN → SiLU → pointwise.
pub struct ConvBlock {
    pub norm: Normalize,
    pub pointwise1: LinAffine,    // [d_model → 2·d_model]   (GLU input)
    pub depthwise_w: Vec<f32>,    // [d_model, 1, 9]
    pub depthwise_b: Vec<f32>,    // [d_model]
    pub bn_w: Vec<f32>,           // [d_model]   BatchNorm γ
    pub bn_b: Vec<f32>,           // [d_model]   BatchNorm β
    pub bn_running_mean: Vec<f32>,
    pub bn_running_var: Vec<f32>,
    pub pointwise2: LinAffine,    // [d_model → d_model]
}

/// One full FastConformer block.
pub struct ConformerLayer {
    pub ffn1: FfnBlock,
    pub attn: AttnBlock,
    pub conv: ConvBlock,
    pub ffn2: FfnBlock,
    pub final_norm: Normalize,
}

/// One LSTM cell's projection matrices. Stacked into a `Vec<LstmCell>` for
/// multi-layer prediction networks (110m: 1 cell, 0.6b: 2 cells).
pub struct LstmCell {
    pub input_proj_w: Vec<f32>,        // [4·hidden, hidden]   (gates: i, f, g, o)
    pub input_proj_b: Vec<f32>,        // [4·hidden]
    pub hidden_proj_w: Vec<f32>,       // [4·hidden, hidden]
    pub hidden_proj_b: Option<Vec<f32>>, // optional; some NeMo configs fold this into input bias
}

/// TDT/RNNT prediction network — N-cell LSTM over emitted token embeddings.
/// `cells.len() == cfg.num_lstm_layers`.
pub struct TdtPrediction {
    pub embed: Vec<f32>,               // [vocab_size, tdt_pred_hidden]
    pub cells: Vec<LstmCell>,
}

/// TDT joint network — combines encoder and prediction → (token, duration) logits.
/// `duration_proj` is `None` for pure-RNNT configs (no duration head).
pub struct TdtJoint {
    pub enc_proj: LinAffine,   // [d_model → joint_dim]    (512 → 640 for 110m)
    pub pred_proj: LinAffine,  // [pred_hidden → joint_dim]
    pub label_proj: LinAffine, // [joint_dim → vocab_size]
    pub duration_proj: Option<LinAffine>, // [joint_dim → n_durations]; None for RNNT
}

/// CTC decoder head — single Conv1d-1×1 (i.e. a matrix multiply).
pub struct CtcHead {
    pub proj: LinAffine, // [d_model → vocab_size]
}

// ════════════════════════════════════════════════════════════════════════════
// Streaming encoder state — per-block KV cache + conv-module cache.
// ════════════════════════════════════════════════════════════════════════════

/// Per-Conformer-block state needed for incremental encoding:
/// - `k_cache` / `v_cache`: post-projection K, V from prior chunks, kept up
///   to `att_context_left` frames after each block call. Shape `[N, d_model]`.
/// - `conv_cache`: last `conv_kernel - 1 = 8` frames of the input to the
///   depthwise conv (after the GLU split). Shape `[8, d_model]`. Lets the
///   depthwise convolution see the left edge of the chunk.
#[derive(Clone)]
pub struct BlockCache {
    pub k_cache: Vec<Vec<f32>>,
    pub v_cache: Vec<Vec<f32>>,
    pub conv_cache: Vec<Vec<f32>>,
}

impl BlockCache {
    pub fn empty() -> Self {
        Self {
            k_cache: Vec::new(),
            v_cache: Vec::new(),
            conv_cache: Vec::new(),
        }
    }
}

/// Full encoder cache — one `BlockCache` per Conformer layer.
///
/// `att_context_left` bounds how many post-subsampling K/V frames are kept
/// per block (typical NeMo streaming model: 70 frames = 5.6 s at the 12.5 Hz
/// post-8× frame rate). Use `usize::MAX` to keep all history — this is the
/// mode that verifies bit-identity against batch `Parakeet::encode`.
///
/// `att_context_right` is the right-context look-ahead (typically 0 for
/// causal / lowest-latency, 1-13 for non-causal streaming with latency
/// trade-offs). Applied as a mask at attention scoring time.
#[derive(Clone)]
pub struct EncoderCache {
    pub blocks: Vec<BlockCache>,
    pub att_context_left: usize,
    pub att_context_right: usize,
}

impl EncoderCache {
    /// Build a fresh, empty cache sized to `cfg.n_layers`. `att_context_left`
    /// = `usize::MAX` reproduces the batch encoder output bit-identically;
    /// finite values bound the K/V history per NeMo's streaming config.
    pub fn new(cfg: &ParakeetConfig, att_context_left: usize, att_context_right: usize) -> Self {
        Self {
            blocks: (0..cfg.n_layers).map(|_| BlockCache::empty()).collect(),
            att_context_left,
            att_context_right,
        }
    }

    /// Total K/V frames currently cached in block 0 — the same across all
    /// blocks after each chunked forward, useful for reporting progress.
    pub fn cached_frames(&self) -> usize {
        self.blocks.first().map(|b| b.k_cache.len()).unwrap_or(0)
    }
}

/// Streaming subsampling state.
///
/// Holds every mel frame seen since session start; each call to
/// `subsample_new` re-runs the subsampling stem on the full buffer and emits
/// only the post-subsampling frames the caller hasn't seen yet. The 3 ×
/// stride-2 stem with `pad=1` produces output length `floor((T - 1)/2) + 1`
/// per stage. Right-boundary frames in the previous call are now seen with
/// real (not zero-padded) right context — so the count of emittable frames
/// per call accounts for that.
///
/// Cheap because the subsampling stem is cheap (~30 ms on the 110m) compared
/// to the 17-block Conformer encoder. For very long sessions we'd want to
/// trim the front of the mel buffer (keeping just enough left context for
/// the leftmost still-emitting subsampled frame); for normal dictation it's
/// fine to keep everything.
pub struct SubsamplingCache {
    /// Every mel frame the engine has ingested since reset.
    pub mel_buffer: Vec<Vec<f32>>,
    /// Number of post-subsampling frames already emitted to the encoder.
    pub prev_emitted: usize,
}

impl SubsamplingCache {
    pub fn new() -> Self {
        Self {
            mel_buffer: Vec::new(),
            prev_emitted: 0,
        }
    }

    /// Append `new_mel`, re-run subsampling on the full buffer, and return
    /// the newly-produced post-subsampling frames. The subsampler is
    /// deterministic, so frames in `out[..prev_emitted]` are stable across
    /// calls — they just shift right as more audio arrives.
    pub fn subsample_new(
        &mut self,
        model: &Parakeet,
        new_mel: &[Vec<f32>],
    ) -> Vec<Vec<f32>> {
        self.mel_buffer.extend_from_slice(new_mel);
        let post_sub = model.forward_subsampling_for_test(&self.mel_buffer);
        // Right-boundary subsampled frames in the previous call were seen
        // with zero right-pad; with new mel they would shift slightly. To
        // keep the encoder cache consistent we re-emit only frames whose
        // left context is fully resolved — i.e., not the last ~few frames
        // unless this is the final chunk. We model that by re-emitting from
        // prev_emitted but truncating new emissions by a margin (the kernel
        // pad at each of 3 stride-2 stages = 1*4 + 2 + 1 = 7 mel-frames ≈ 1
        // post-sub frame). For simplicity, the engine flushes that tail at
        // finalize; mid-stream we hold back the last `boundary_margin` post-
        // sub frames.
        let total = post_sub.len();
        let new_start = self.prev_emitted.min(total);
        // Hold back the trailing post-sub frame so its right pad becomes real
        // once the next chunk arrives.
        let hold_back = 1usize;
        let new_end = total.saturating_sub(hold_back);
        if new_end <= new_start {
            return Vec::new();
        }
        let emitted = post_sub[new_start..new_end].to_vec();
        self.prev_emitted = new_end;
        emitted
    }

    /// Final-flush: emit any held-back trailing frames (called at the end of
    /// an utterance so the last few post-sub frames make it through).
    pub fn flush(&mut self, model: &Parakeet) -> Vec<Vec<f32>> {
        let post_sub = model.forward_subsampling_for_test(&self.mel_buffer);
        let total = post_sub.len();
        if total <= self.prev_emitted {
            return Vec::new();
        }
        let out = post_sub[self.prev_emitted..].to_vec();
        self.prev_emitted = total;
        out
    }

    pub fn reset(&mut self) {
        self.mel_buffer.clear();
        self.prev_emitted = 0;
    }
}

impl Default for SubsamplingCache {
    fn default() -> Self {
        Self::new()
    }
}

/// Streaming TDT decoder state.
///
/// Carries the prediction-LSTM state `(h_stack, c_stack)` and the last
/// emitted token across chunks. New encoder frames are processed
/// frame-by-frame via `tdt_step_streaming`, which emits any tokens produced
/// while consuming those frames.
pub struct TdtStreamingState {
    pub h_stack: Vec<Vec<f32>>,
    pub c_stack: Vec<Vec<f32>>,
    pub last_token: u32,
    /// Frames the decoder has already consumed (i.e., t cursor across chunks).
    pub frames_consumed: usize,
    /// Remaining `skip` budget from the previous chunk's tail (we processed
    /// fewer frames than the model wanted because the chunk ended).
    pub pending_skip: usize,
    // Scratch buffers (re-used across emit attempts; allocated once).
    pred_t: Vec<f32>,
    joint: Vec<f32>,
    label_logits: Vec<f32>,
    dur_logits: Vec<f32>,
}

impl TdtStreamingState {
    pub fn new(cfg: &ParakeetConfig) -> Self {
        let hidden = cfg.tdt_pred_hidden;
        let n_cells = cfg.num_lstm_layers;
        Self {
            h_stack: (0..n_cells).map(|_| vec![0.0f32; hidden]).collect(),
            c_stack: (0..n_cells).map(|_| vec![0.0f32; hidden]).collect(),
            last_token: cfg.blank_id,
            frames_consumed: 0,
            pending_skip: 0,
            pred_t: vec![0.0f32; cfg.tdt_joint_dim],
            joint: vec![0.0f32; cfg.tdt_joint_dim],
            label_logits: vec![0.0f32; cfg.vocab_size],
            dur_logits: vec![0.0f32; cfg.tdt_n_durations.max(1)],
        }
    }
}

// ════════════════════════════════════════════════════════════════════════════
// The full model
// ════════════════════════════════════════════════════════════════════════════

pub struct Parakeet {
    pub cfg: ParakeetConfig,
    pub subsampling: Subsampling,
    pub layers: Vec<ConformerLayer>,
    /// CTC head — present only on the hybrid TDT-CTC 110m. Pure TDT/RNNT
    /// configs (600m-v3, 600m-en) have no CTC tower.
    pub ctc: Option<CtcHead>,
    pub tdt_pred: TdtPrediction,
    pub tdt_joint: TdtJoint,
}

impl Parakeet {
    /// Load with the default 110M config (`ParakeetConfig::TDT_CTC_110M`).
    /// Same as `load_with_config(path, ParakeetConfig::TDT_CTC_110M)`.
    pub fn load(path: &str) -> Result<Self> {
        Self::load_with_config(path, ParakeetConfig::TDT_CTC_110M)
    }

    /// Load and auto-detect the architecture from the checkpoint itself
    /// (`ParakeetConfig::detect`) — the entry point hosts use when they don't
    /// know which size they were handed (the JNI/FFI parakeet constructor).
    pub fn load_auto(path: &str) -> Result<Self> {
        let mmap = map_ro(path)?;
        let st = SafeTensors::deserialize(&mmap).with_context(|| format!("parse {path}"))?;
        let cfg = ParakeetConfig::detect(&st)
            .with_context(|| format!("detect parakeet config from {path}"))?;
        Self::load_from_st(st, cfg)
    }

    /// Load with an explicit config — choose `TDT_CTC_110M`, `TDT_600M_V3`,
    /// or `RNNT_600M` from `ParakeetConfig`'s associated consts, or build a
    /// custom one.  Validates every tensor shape against the config; a shape
    /// mismatch surfaces as a typed error from `read_f32`.
    pub fn load_with_config(path: &str, cfg: ParakeetConfig) -> Result<Self> {
        let mmap = map_ro(path)?;
        let st = SafeTensors::deserialize(&mmap).with_context(|| format!("parse {path}"))?;
        Self::load_from_st(st, cfg)
    }

    /// Build the model from an already-deserialised `SafeTensors` view. Shared
    /// by `load_with_config` (explicit) and `load_auto` (detected) so the file
    /// is mmap'd and parsed exactly once.
    fn load_from_st(st: SafeTensors, cfg: ParakeetConfig) -> Result<Self> {
        let c = cfg.subsampling_channels;

        // ── subsampling stem ──
        let subsampling = Subsampling {
            conv1_w: read_f32(&st, "encoder_.subsampling_.conv1_.weight", &[c, 1, 3, 3])?,
            conv1_b: read_f32(&st, "encoder_.subsampling_.conv1_.bias", &[c])?,
            dw1_w: read_f32(&st, "encoder_.subsampling_.dw1_.weight", &[c, 1, 3, 3])?,
            dw1_b: read_f32(&st, "encoder_.subsampling_.dw1_.bias", &[c])?,
            conv2_w: read_f32(&st, "encoder_.subsampling_.conv2_.weight", &[c, c, 1, 1])?,
            conv2_b: read_f32(&st, "encoder_.subsampling_.conv2_.bias", &[c])?,
            dw2_w: read_f32(&st, "encoder_.subsampling_.dw2_.weight", &[c, 1, 3, 3])?,
            dw2_b: read_f32(&st, "encoder_.subsampling_.dw2_.bias", &[c])?,
            conv3_w: read_f32(&st, "encoder_.subsampling_.conv3_.weight", &[c, c, 1, 1])?,
            conv3_b: read_f32(&st, "encoder_.subsampling_.conv3_.bias", &[c])?,
            proj: build_affine(&st, "encoder_.subsampling_.proj_", cfg.subsampling_proj_in(), cfg.d_model, true)?,
        };

        // ── N Conformer blocks ──
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            layers.push(load_conformer_layer(&st, i, &cfg)?);
        }

        // ── CTC head (only for the hybrid TDT-CTC 110m) ──
        // proj_.weight has shape [vocab, d_model, 1] — Conv1d-1×1; treat as a
        // plain Affine [d_model → vocab_size].
        let ctc = if cfg.has_ctc {
            Some(CtcHead {
                proj: build_affine_conv1d_1x1(
                    &st,
                    "ctc_decoder_.proj_",
                    cfg.d_model,
                    cfg.vocab_size,
                    true,
                )?,
            })
        } else {
            None
        };

        // ── TDT prediction LSTM (1 or 2 stacked cells) ──
        let h = cfg.tdt_pred_hidden;
        let embed = read_f32(&st, "prediction_.embed_.weight", &[cfg.vocab_size, h])?;
        let mut cells = Vec::with_capacity(cfg.num_lstm_layers);
        for l in 0..cfg.num_lstm_layers {
            cells.push(LstmCell {
                input_proj_w: read_f32(
                    &st,
                    &format!("prediction_.lstm_.cells_.{l}.input_proj_.weight"),
                    &[4 * h, h],
                )?,
                input_proj_b: read_f32(
                    &st,
                    &format!("prediction_.lstm_.cells_.{l}.input_proj_.bias"),
                    &[4 * h],
                )?,
                hidden_proj_w: read_f32(
                    &st,
                    &format!("prediction_.lstm_.cells_.{l}.hidden_proj_.weight"),
                    &[4 * h, h],
                )?,
                hidden_proj_b: maybe_read_f32(
                    &st,
                    &format!("prediction_.lstm_.cells_.{l}.hidden_proj_.bias"),
                    &[4 * h],
                ),
            });
        }
        let tdt_pred = TdtPrediction { embed, cells };

        // ── Joint network ──
        // 110m has separate `label_proj_` + `duration_proj_` heads under the
        // `tdt_joint_` prefix.  TDT-0.6b uses the same split under `joint_`.
        // Pure RNNT (rnnt-0.6b) collapses them into a single `out_proj_`
        // (full vocab; no duration head). For RNNT we load out_proj_ into
        // the label_proj slot and leave duration_proj = None.
        let jp = cfg.joint_prefix;
        let label_proj_name = if cfg.has_tdt {
            format!("{jp}.label_proj_")
        } else {
            format!("{jp}.out_proj_")
        };
        let duration_proj = if cfg.has_tdt {
            Some(build_affine(
                &st,
                &format!("{jp}.duration_proj_"),
                cfg.tdt_joint_dim,
                cfg.tdt_n_durations,
                true,
            )?)
        } else {
            None
        };
        let tdt_joint = TdtJoint {
            enc_proj:      build_affine(&st, &format!("{jp}.enc_proj_"),  cfg.d_model,       cfg.tdt_joint_dim, true)?,
            pred_proj:     build_affine(&st, &format!("{jp}.pred_proj_"), h,                 cfg.tdt_joint_dim, true)?,
            label_proj:    build_affine(&st, &label_proj_name,            cfg.tdt_joint_dim, cfg.vocab_size,    true)?,
            duration_proj,
        };

        Ok(Self { cfg, subsampling, layers, ctc, tdt_pred, tdt_joint })
    }
}

// ════════════════════════════════════════════════════════════════════════════
// Loader helpers
// ════════════════════════════════════════════════════════════════════════════

/// Map a checkpoint read-only. The returned `Mmap` derefs to `&[u8]` for
/// `SafeTensors::deserialize`; tensor reads then fault pages in from the page
/// cache on demand (the hash.rs ① coordinate GET — the file *is* the store, no
/// 2.5 GB heap copy), and the pages stay reclaimable instead of pinned in RSS.
fn map_ro(path: &str) -> Result<memmap2::Mmap> {
    let file = std::fs::File::open(path).with_context(|| format!("open {path}"))?;
    // SAFETY: the file is opened read-only and not mutated for the borrow's
    // lifetime; `SafeTensors` only reads the mapping. Standard safetensors mmap.
    unsafe { memmap2::Mmap::map(&file) }.with_context(|| format!("mmap {path}"))
}

fn read_f32(st: &SafeTensors, name: &str, expect_shape: &[usize]) -> Result<Vec<f32>> {
    let t = st.tensor(name).map_err(|e| anyhow!("missing tensor {name}: {e}"))?;
    if t.dtype() != safetensors::Dtype::F32 {
        bail!("{name}: expected F32, got {:?}", t.dtype());
    }
    if t.shape() != expect_shape {
        bail!("{name}: expected shape {:?}, got {:?}", expect_shape, t.shape());
    }
    let data = t.data();
    let n: usize = expect_shape.iter().product();
    if data.len() != n * 4 {
        bail!("{name}: byte length mismatch");
    }
    Ok(data
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn maybe_read_f32(st: &SafeTensors, name: &str, expect_shape: &[usize]) -> Option<Vec<f32>> {
    read_f32(st, name, expect_shape).ok()
}

/// Which quantisation scheme to use for parakeet's encoder/decoder linear
/// weights at load time. Symmetric per-row INT8 (default; AVX-VNNI fast
/// path) or GGML-style Q4_0 4-bit block quant (~½ the RAM, slower compute
/// because no VNNI integration on Q4 yet — the kernel dequantises a block
/// at a time then does f32 dot).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParakeetQuant {
    Int8,
    Q4_0,
}

impl ParakeetQuant {
    /// Thread-local quant choice the loader reads. Set via
    /// `ParakeetQuant::set_global(Q4_0)` before `Parakeet::load*`.
    pub fn current() -> Self {
        match std::env::var("PARAKEET_QUANT").as_deref() {
            Ok("q4") | Ok("q4_0") | Ok("Q4_0") => Self::Q4_0,
            _ => Self::Int8,
        }
    }
}

/// Load `prefix.weight` [out, in] + `prefix.bias` [out] as a LinAffine,
/// quantising per `ParakeetQuant::current()`.
fn build_affine(
    st: &SafeTensors,
    prefix: &str,
    in_dim: usize,
    out_dim: usize,
    has_bias: bool,
) -> Result<LinAffine> {
    let w = read_f32(st, &format!("{prefix}.weight"), &[out_dim, in_dim])?;
    let b = if has_bias {
        read_f32(st, &format!("{prefix}.bias"), &[out_dim])?
    } else {
        vec![0.0; out_dim]
    };
    Ok(match ParakeetQuant::current() {
        ParakeetQuant::Int8 => LinAffine::Int8(Affine::from_fp32(&w, b, in_dim, out_dim)),
        ParakeetQuant::Q4_0 => LinAffine::Q4_0(crate::q4_0::AffineQ4_0::from_fp32(&w, b, in_dim, out_dim)),
    })
}

/// Load a Conv1d-1×1 stored as `[out_dim, in_dim, 1]` per `ParakeetQuant`.
fn build_affine_conv1d_1x1(
    st: &SafeTensors,
    prefix: &str,
    in_dim: usize,
    out_dim: usize,
    has_bias: bool,
) -> Result<LinAffine> {
    let w = read_f32(st, &format!("{prefix}.weight"), &[out_dim, in_dim, 1])?;
    let b = if has_bias {
        read_f32(st, &format!("{prefix}.bias"), &[out_dim])?
    } else {
        vec![0.0; out_dim]
    };
    Ok(match ParakeetQuant::current() {
        ParakeetQuant::Int8 => LinAffine::Int8(Affine::from_fp32(&w, b, in_dim, out_dim)),
        ParakeetQuant::Q4_0 => LinAffine::Q4_0(crate::q4_0::AffineQ4_0::from_fp32(&w, b, in_dim, out_dim)),
    })
}

fn load_ln(st: &SafeTensors, prefix: &str, d: usize) -> Result<Normalize> {
    let w = read_f32(st, &format!("{prefix}.weight"), &[d])?;
    let b = read_f32(st, &format!("{prefix}.bias"), &[d])?;
    Ok(Normalize::from_weights(w, b))
}

fn load_ffn(st: &SafeTensors, prefix: &str, cfg: &ParakeetConfig) -> Result<FfnBlock> {
    let bias = !cfg.encoder_no_bias;
    Ok(FfnBlock {
        norm: load_ln(st, &format!("{prefix}.norm_"), cfg.d_model)?,
        fc1: build_affine(st, &format!("{prefix}.fc1_"), cfg.d_model, cfg.ffn_dim, bias)?,
        fc2: build_affine(st, &format!("{prefix}.fc2_"), cfg.ffn_dim, cfg.d_model, bias)?,
    })
}

fn load_attn(st: &SafeTensors, prefix: &str, cfg: &ParakeetConfig) -> Result<AttnBlock> {
    let d = cfg.d_model;
    let bias = !cfg.encoder_no_bias;
    Ok(AttnBlock {
        norm: load_ln(st, &format!("{prefix}.norm_"), d)?,
        q: build_affine(st, &format!("{prefix}.mha_.q_proj"), d, d, bias)?,
        k: build_affine(st, &format!("{prefix}.mha_.k_proj"), d, d, bias)?,
        v: build_affine(st, &format!("{prefix}.mha_.v_proj"), d, d, bias)?,
        o: build_affine(st, &format!("{prefix}.mha_.out_proj"), d, d, bias)?,
        // pos_proj has no bias in NeMo's Conformer.
        pos_proj: build_affine(st, &format!("{prefix}.pos_proj_"), d, d, false)?,
        pos_bias_u: read_f32(st, &format!("{prefix}.pos_bias_u_"), &[cfg.n_heads, cfg.head_dim])?,
        pos_bias_v: read_f32(st, &format!("{prefix}.pos_bias_v_"), &[cfg.n_heads, cfg.head_dim])?,
    })
}

fn load_conv(st: &SafeTensors, prefix: &str, cfg: &ParakeetConfig) -> Result<ConvBlock> {
    let d = cfg.d_model;
    let bias = !cfg.encoder_no_bias;
    let depthwise_b = if bias {
        read_f32(st, &format!("{prefix}.depthwise_conv_.bias"), &[d])?
    } else {
        vec![0.0f32; d]
    };
    Ok(ConvBlock {
        norm: load_ln(st, &format!("{prefix}.norm_"), d)?,
        // pointwise convs are Conv1d-1×1 → shape [out, in, 1]; treat as Affine.
        pointwise1: build_affine_conv1d_1x1(st, &format!("{prefix}.pointwise_conv1_"), d, 2 * d, bias)?,
        depthwise_w: read_f32(st, &format!("{prefix}.depthwise_conv_.weight"), &[d, 1, cfg.conv_kernel])?,
        depthwise_b,
        bn_w: read_f32(st, &format!("{prefix}.batch_norm_.weight"), &[d])?,
        bn_b: read_f32(st, &format!("{prefix}.batch_norm_.bias"), &[d])?,
        bn_running_mean: read_f32(st, &format!("{prefix}.batch_norm_.running_mean"), &[d])?,
        bn_running_var: read_f32(st, &format!("{prefix}.batch_norm_.running_var"), &[d])?,
        pointwise2: build_affine_conv1d_1x1(st, &format!("{prefix}.pointwise_conv2_"), d, d, bias)?,
    })
}

fn load_conformer_layer(
    st: &SafeTensors,
    i: usize,
    cfg: &ParakeetConfig,
) -> Result<ConformerLayer> {
    let p = format!("encoder_.layers_.{i}");
    Ok(ConformerLayer {
        ffn1: load_ffn(st, &format!("{p}.ffn1_"), cfg)?,
        attn: load_attn(st, &format!("{p}.attn_"), cfg)?,
        conv: load_conv(st, &format!("{p}.conv_"), cfg)?,
        ffn2: load_ffn(st, &format!("{p}.ffn2_"), cfg)?,
        final_norm: load_ln(st, &format!("{p}.final_norm_"), cfg.d_model)?,
    })
}

// ════════════════════════════════════════════════════════════════════════════
// SentencePiece / WordPiece detokenizer
// ════════════════════════════════════════════════════════════════════════════

const SP_SPACE: char = '▁'; // U+2581

/// Which detokenization convention the vocab.txt uses.
///
/// - **SentencePiece** (110m): standalone tokens are prefixed with `▁` to
///   indicate "starts a new word"; suffix tokens have no marker.
/// - **WordPiece** (BERT-style; 0.6b): standalone tokens have no marker;
///   suffix tokens (continuations) are prefixed with `##`.
///
/// Auto-detected at load time by scanning the first ~20 tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VocabKind {
    SentencePiece,
    WordPiece,
}

pub struct ParakeetVocab {
    pieces: Vec<String>,
    kind: VocabKind,
}

impl ParakeetVocab {
    /// Load `vocab.txt` (one token per line, ID = line index).
    /// Auto-detects SentencePiece vs WordPiece from the token contents.
    pub fn load(path: &str) -> Result<Self> {
        let text = std::fs::read_to_string(path).with_context(|| format!("read {path}"))?;
        let pieces: Vec<String> = text.lines().map(|s| s.to_string()).collect();
        if pieces.is_empty() {
            bail!("{path}: empty vocab");
        }
        // Look at the first 256 tokens — SentencePiece has `▁`-prefixed
        // tokens early (it's the space marker); WordPiece has `##`-prefixed
        // continuation tokens early.
        let sample = pieces.iter().take(256);
        let mut sp_hits = 0;
        let mut wp_hits = 0;
        for p in sample {
            if p.starts_with(SP_SPACE) {
                sp_hits += 1;
            }
            if p.starts_with("##") {
                wp_hits += 1;
            }
        }
        let kind = if sp_hits > wp_hits {
            VocabKind::SentencePiece
        } else {
            VocabKind::WordPiece
        };
        Ok(Self { pieces, kind })
    }

    pub fn n_tokens(&self) -> usize {
        self.pieces.len()
    }

    pub fn kind(&self) -> VocabKind {
        self.kind
    }

    /// Detokenise token IDs → UTF-8 string, dispatching on the vocab kind.
    /// IDs out of range or special tokens (`<unk>`, `<pad>`, `<s>`, `</s>`,
    /// `[CLS]`, `[SEP]`, `[MASK]`, `[PAD]`, `[UNK]`) are silently skipped.
    pub fn decode(&self, tokens: &[u32]) -> String {
        match self.kind {
            VocabKind::SentencePiece => self.decode_sentencepiece(tokens),
            VocabKind::WordPiece => self.decode_wordpiece(tokens),
        }
    }

    fn decode_sentencepiece(&self, tokens: &[u32]) -> String {
        let mut out = String::new();
        for &tok in tokens {
            let Some(piece) = self.pieces.get(tok as usize) else { continue };
            if is_special_token(piece) {
                continue;
            }
            if let Some(rest) = piece.strip_prefix(SP_SPACE) {
                if !out.is_empty() {
                    out.push(' ');
                }
                out.push_str(rest);
            } else {
                out.push_str(piece);
            }
        }
        out
    }

    fn decode_wordpiece(&self, tokens: &[u32]) -> String {
        let mut out = String::new();
        for &tok in tokens {
            let Some(piece) = self.pieces.get(tok as usize) else { continue };
            if is_special_token(piece) {
                continue;
            }
            if let Some(rest) = piece.strip_prefix("##") {
                // Continuation — no space, drop the `##` marker.
                out.push_str(rest);
            } else {
                // Word-initial — emit a space first (unless string is empty).
                if !out.is_empty() {
                    out.push(' ');
                }
                out.push_str(piece);
            }
        }
        out
    }
}

/// Heuristic — drops common NeMo / BERT special markers regardless of
/// vocab format.
fn is_special_token(piece: &str) -> bool {
    matches!(
        piece,
        "<unk>" | "<pad>" | "<s>" | "</s>"
        | "[CLS]" | "[SEP]" | "[MASK]" | "[PAD]" | "[UNK]"
    )
}

// ════════════════════════════════════════════════════════════════════════════
// NeMo-compatible mel preprocessing.
// ════════════════════════════════════════════════════════════════════════════

/// NeMo's `log_guard` epsilon (`2^-24`) — the log floor that replaces our
/// frontend's `1e-10`.
pub const PARAKEET_LOG_GUARD: f32 = 5.960_464_5e-8;

/// 80-bin log-mel + per-feature (mean/std) normalisation across the utterance,
/// matching NeMo's `AudioToMelSpectrogramPreprocessor` defaults.
///
/// Pipeline: reuse our existing 80-mel front-end (n_fft=512, hop=160, win=400,
/// same as parakeet) → unwind the natural-log step → re-log with NeMo's
/// `log_guard = 2^-24` → subtract per-bin mean → divide by per-bin std.
///
/// The two-step log undo/redo is cheap (~1 ms on JFK) and avoids the
/// `1e-10` floor our whisper front-end uses, which slightly perturbs the
/// silence frames the encoder sees and matters for short utterances.
pub fn parakeet_logmel(signal: &[f32]) -> Vec<Vec<f32>> {
    parakeet_logmel_n(signal, 80)
}

/// Same as [`parakeet_logmel`] but with an explicit mel-bin count — needed
/// for the 600m-v3 multilingual variant (128 bins instead of 80).
pub fn parakeet_logmel_n(signal: &[f32], n_mels: usize) -> Vec<Vec<f32>> {
    let fe = crate::dsp::MelFrontend::new_16k_mels_nemo(n_mels);
    let mut x = fe.logmel(signal);
    let t = x.len();
    if t == 0 {
        return x;
    }
    let n = x[0].len();
    // Reverse whisper's `ln(power + 1e-10)` and apply NeMo's `ln(power + 2^-24)`.
    for row in x.iter_mut() {
        for v in row.iter_mut() {
            let power = v.exp();
            *v = (power + PARAKEET_LOG_GUARD).ln();
        }
    }
    // Per-feature mean/std normalisation (subtract mean, divide by std per mel bin).
    for mi in 0..n {
        let mut sum = 0.0f32;
        for ti in 0..t {
            sum += x[ti][mi];
        }
        let mean = sum / t as f32;
        let mut var = 0.0f32;
        for ti in 0..t {
            let d = x[ti][mi] - mean;
            var += d * d;
        }
        let std = (var / t as f32 + 1e-5).sqrt();
        for ti in 0..t {
            x[ti][mi] = (x[ti][mi] - mean) / std;
        }
    }
    x
}

// ════════════════════════════════════════════════════════════════════════════
// CTC greedy decode — runnable today (the simple decoder path).
// ════════════════════════════════════════════════════════════════════════════

/// Greedy CTC: argmax per frame → collapse consecutive duplicates → strip blanks.
/// `logits` is `[T_audio, vocab_size]`. Returns the cleaned token sequence.
pub fn ctc_greedy_decode(logits: &[Vec<f32>], blank_id: u32) -> Vec<u32> {
    let mut last = u32::MAX;
    let mut out = Vec::with_capacity(logits.len() / 4);
    for row in logits {
        let mut best = 0u32;
        let mut bv = f32::NEG_INFINITY;
        for (i, &v) in row.iter().enumerate() {
            if v > bv {
                bv = v;
                best = i as u32;
            }
        }
        if best != blank_id && best != last {
            out.push(best);
        }
        last = best;
    }
    out
}

// ════════════════════════════════════════════════════════════════════════════
// Forward pass — scaffolded.  The encoder body is the next session's work.
// ════════════════════════════════════════════════════════════════════════════

impl Parakeet {
    /// Encoder forward: mel `[T_mel, 80]` → features `[T_mel/8, d_model]`.
    /// Subsampling stem (3× stride-2 conv) + 17 × Conformer block.
    pub fn encode(&self, mel: &[Vec<f32>]) -> Vec<Vec<f32>> {
        // ── 1. Subsampling: [T, 80] → [T/8, d_model] ──
        let mut x = self.forward_subsampling(mel);

        // ── 1b. xscaling: multiply by sqrt(d_model) — matches NeMo
        // FastConformer's encoder.xscaling=true setting. Without this, the
        // post-subsampling magnitudes are off vs training by ~22-32×.
        if self.cfg.xscaling {
            let scale = (self.cfg.d_model as f32).sqrt();
            for row in x.iter_mut() {
                for v in row.iter_mut() {
                    *v *= scale;
                }
            }
        }

        // ── 2. Sinusoidal positional embeddings (Transformer-XL: 2L-1 positions) ──
        let t_seq = x.len();
        let d_model = self.cfg.d_model;
        let pos_emb = sinusoidal_pos_emb_xl(t_seq, d_model);

        // ── 3. N × Conformer block ──
        let diag = std::env::var("PARAKEET_DIAG").as_deref() == Ok("1");
        if diag {
            let mam = |v: &[f32]| v.iter().map(|x| x.abs()).sum::<f32>() / v.len().max(1) as f32;
            for (li, layer) in self.layers.iter().enumerate() {
                let n = &layer.final_norm;
                eprintln!(
                    "    [norm] layer {li:2}  final_norm γ |mean| {:.4}  β |mean| {:.4}",
                    mam(&n.w), mam(&n.b)
                );
            }
            eprintln!(
                "    [enc] post-subsample+xscale  std {:.4}  cross-frame(sound) {:.4}",
                diag_std(&x), diag_cross_frame_std(&x)
            );
        }
        for (li, layer) in self.layers.iter().enumerate() {
            x = self.forward_conformer_block(x, layer, &pos_emb);
            if diag {
                eprintln!(
                    "    [enc] after layer {li:2}  std {:.4}  cross-frame(sound) {:.4}",
                    diag_std(&x), diag_cross_frame_std(&x)
                );
            }
        }
        x
    }

    /// Public re-export of the subsampling stem (for the streaming test
    /// harness — `bin/parakeet_streaming_verify` runs subsampling once and
    /// feeds chunks through `encode_chunked_post_sub` to check cached-encoder
    /// correctness).
    pub fn forward_subsampling_for_test(&self, mel: &[Vec<f32>]) -> Vec<Vec<f32>> {
        self.forward_subsampling(mel)
    }

    fn forward_subsampling(&self, mel: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let s = &self.subsampling;
        let t_mel = mel.len();
        let f_mel = self.cfg.n_mels; // 80
        // Layout: flat [C, T, F] row-major.
        let mut x = vec![0.0f32; 1 * t_mel * f_mel];
        for ti in 0..t_mel {
            for fi in 0..f_mel {
                x[ti * f_mel + fi] = mel[ti][fi];
            }
        }
        // conv1: 1→256, k=3×3, stride=(2,2), pad=(1,1) → [256, T/2, 40]
        let (mut y, mut t, mut f) =
            conv2d_full(&x, 1, t_mel, f_mel, &s.conv1_w, &s.conv1_b, 256, 3, 3, 2, 2, 1, 1);
        relu_inplace(&mut y);
        // dw1: depthwise 256, k=3×3, stride=(2,2), pad=(1,1) → [256, T/4, 20]
        let (mut y, t1, f1) =
            conv2d_depthwise(&y, 256, t, f, &s.dw1_w, &s.dw1_b, 3, 3, 2, 2, 1, 1);
        t = t1; f = f1;
        // conv2: 256→256, 1×1
        let (mut y, t2, f2) =
            conv2d_pointwise(&y, 256, t, f, &s.conv2_w, &s.conv2_b, 256);
        t = t2; f = f2;
        relu_inplace(&mut y);
        // dw2: depthwise 256, stride=(2,2), pad=(1,1)
        let (mut y, t3, f3) =
            conv2d_depthwise(&y, 256, t, f, &s.dw2_w, &s.dw2_b, 3, 3, 2, 2, 1, 1);
        t = t3; f = f3;
        // conv3: 256→256, 1×1
        let (mut y, t4, f4) =
            conv2d_pointwise(&y, 256, t, f, &s.conv3_w, &s.conv3_b, 256);
        t = t4; f = f4;
        relu_inplace(&mut y);
        // Permute [256, T/8, F/8] → [T/8, 256·F/8] = [T/8, 2560].
        let c = 256;
        let mut perm: Vec<Vec<f32>> = vec![vec![0.0f32; c * f]; t];
        for ci in 0..c {
            for ti in 0..t {
                for fi in 0..f {
                    perm[ti][ci * f + fi] = y[ci * t * f + ti * f + fi];
                }
            }
        }
        // proj: 2560 → d_model
        s.proj.apply(&perm)
    }

    fn forward_conformer_block(
        &self,
        mut x: Vec<Vec<f32>>,
        layer: &ConformerLayer,
        pos_emb: &[Vec<f32>],
    ) -> Vec<Vec<f32>> {
        let profile = std::env::var("VOCALIZE_PARAKEET_PROFILE").as_deref() == Ok("1");
        let t0 = std::time::Instant::now();
        // ffn1: x = x + 0.5 · ffn(norm(x))
        x = add_scaled_residual(&x, &ffn_forward(&layer.ffn1, &x), 0.5);
        let t1 = std::time::Instant::now();
        // attn: x = x + relpos_attn(norm(x))
        let attn_out = relpos_mha(&layer.attn, &x, pos_emb, self.cfg.n_heads, self.cfg.head_dim);
        x = add_residual(&x, &attn_out);
        let t2 = std::time::Instant::now();
        // conv: x = x + conv_module(x)
        let conv_out = conv_module_forward(&layer.conv, &x, self.cfg.conv_kernel);
        x = add_residual(&x, &conv_out);
        let t3 = std::time::Instant::now();
        // ffn2: x = x + 0.5 · ffn(norm(x))
        x = add_scaled_residual(&x, &ffn_forward(&layer.ffn2, &x), 0.5);
        let t4 = std::time::Instant::now();
        // final_norm
        let out = layer.final_norm.apply(&x);
        let t5 = std::time::Instant::now();
        if profile {
            eprintln!(
                "  block: ffn1 {:>4.0}μs · attn {:>5.0}μs · conv {:>5.0}μs · ffn2 {:>4.0}μs · ln {:>3.0}μs",
                t1.duration_since(t0).as_secs_f32() * 1e6,
                t2.duration_since(t1).as_secs_f32() * 1e6,
                t3.duration_since(t2).as_secs_f32() * 1e6,
                t4.duration_since(t3).as_secs_f32() * 1e6,
                t5.duration_since(t4).as_secs_f32() * 1e6,
            );
        }
        out
    }

    /// Cache-aware Conformer forward over a **post-subsampling** chunk.
    /// Takes already-subsampled features `[T_chunk, d_model]` (the output
    /// shape of `forward_subsampling`) and runs all `n_layers` Conformer
    /// blocks against the provided `EncoderCache`, mutating it.
    ///
    /// With `att_context_left = usize::MAX` and `att_context_right = 0` the
    /// output of feeding the whole utterance in one chunk is bit-identical
    /// to `Parakeet::encode` (modulo the subsampling, which the caller runs
    /// on the full mel for now). Feeding the same utterance in multiple
    /// chunks reproduces the same output frame-by-frame — that's the
    /// streaming-correctness invariant.
    ///
    /// Finite `att_context_left` shrinks the K/V history bound and produces
    /// a streaming approximation; on the 110m's full-attention weights this
    /// is a quality regression, but on a NeMo streaming-trained model it
    /// matches the model's training distribution.
    pub fn encode_chunked_post_sub(
        &self,
        chunk: &[Vec<f32>],
        cache: &mut EncoderCache,
    ) -> Vec<Vec<f32>> {
        assert_eq!(cache.blocks.len(), self.layers.len(), "cache layer count mismatch");
        let mut x: Vec<Vec<f32>> = chunk.to_vec();
        // xscaling: same multiplicative scale as `encode()`. Caller passes
        // raw post-subsampling features; we apply the scale here so the
        // streaming path doesn't have to remember.
        if self.cfg.xscaling {
            let scale = (self.cfg.d_model as f32).sqrt();
            for row in x.iter_mut() {
                for v in row.iter_mut() {
                    *v *= scale;
                }
            }
        }
        for (layer, block_cache) in self.layers.iter().zip(cache.blocks.iter_mut()) {
            x = self.forward_conformer_block_cached(
                x,
                layer,
                block_cache,
                cache.att_context_left,
                cache.att_context_right,
            );
        }
        x
    }

    fn forward_conformer_block_cached(
        &self,
        mut x: Vec<Vec<f32>>,
        layer: &ConformerLayer,
        block_cache: &mut BlockCache,
        att_left: usize,
        att_right: usize,
    ) -> Vec<Vec<f32>> {
        // ffn1: x = x + 0.5 · ffn(norm(x))   (no cache — pointwise)
        x = add_scaled_residual(&x, &ffn_forward(&layer.ffn1, &x), 0.5);

        // attn: x = x + relpos_attn_cached(norm(x), K_cache, V_cache, mask)
        let attn_out = relpos_mha_cached(
            &layer.attn,
            &x,
            &mut block_cache.k_cache,
            &mut block_cache.v_cache,
            att_left,
            att_right,
            self.cfg.n_heads,
            self.cfg.head_dim,
        );
        x = add_residual(&x, &attn_out);

        // conv: x = x + conv_module_cached(x, conv_cache)
        let conv_out = conv_module_forward_cached(
            &layer.conv,
            &x,
            &mut block_cache.conv_cache,
            self.cfg.conv_kernel,
        );
        x = add_residual(&x, &conv_out);

        // ffn2: x = x + 0.5 · ffn(norm(x))
        x = add_scaled_residual(&x, &ffn_forward(&layer.ffn2, &x), 0.5);
        // final_norm
        layer.final_norm.apply(&x)
    }

    /// CTC path: encoder output `[T, d_model]` → vocab logits `[T, vocab_size]`
    /// → greedy collapse → token IDs. Panics on configs without a CTC head
    /// (600m-v3, 600m-en); callers should check `cfg.has_ctc` first or use
    /// `transcribe_tdt` instead.
    pub fn transcribe_ctc(&self, mel: &[Vec<f32>], vocab: &ParakeetVocab) -> String {
        let enc = self.encode(mel);
        let ctc = self
            .ctc
            .as_ref()
            .expect("transcribe_ctc requires a CTC head; this config has none");
        let logits = ctc.proj.apply(&enc);
        let tokens = ctc_greedy_decode(&logits, self.cfg.blank_id);
        vocab.decode(&tokens)
    }

    /// TDT path: encoder output → prediction-LSTM-augmented joint → greedy
    /// (token, duration) emit. Same encoder as the CTC path; the difference
    /// is the decoder. Significantly better punctuation/casing than CTC
    /// because the prediction LSTM models token-to-token dependence.
    pub fn transcribe_tdt(&self, mel: &[Vec<f32>], vocab: &ParakeetVocab) -> String {
        let enc = self.encode(mel);
        let tokens = tdt_greedy_decode(self, &enc);
        vocab.decode(&tokens)
    }
}

// ════════════════════════════════════════════════════════════════════════════
// TDT greedy decode — token-and-duration transducer with prediction LSTM.
// ════════════════════════════════════════════════════════════════════════════

/// Per-frame symbol-emit cap. Matches NeMo's default; tight enough that a
/// degenerate prediction network can't lock the decoder in an infinite loop,
/// loose enough that one frame can emit multiple sub-word pieces.
const TDT_MAX_SYMBOLS_PER_STEP: usize = 10;

/// TDT greedy decoder.
///
/// Algorithm (1:1 with parakeet.cpp's `tdt_greedy_decode`):
///
/// 1. Pre-project the whole encoder output: `enc_proj_all = enc_proj(enc)`
///    once — the rest of the joint reuses these rows.
/// 2. Walk encoder frames `t = 0..T`.
/// 3. At each frame, up to `TDT_MAX_SYMBOLS_PER_STEP` emit attempts:
///    - LSTM step on the last emitted token (or `blank_id` at start)
///    - Joint: `relu(enc_proj_t + pred_proj(h))` → label_proj + duration_proj
///    - argmax over labels + argmax over durations (duration index ∈ 0..4,
///      mapping directly to frames-to-skip).
///    - If label is blank: roll back LSTM state, advance `t` by `max(skip,1)`.
///    - Else: emit, advance `t` by `skip` (which can be 0 → stay on this
///      frame and emit again, bounded by the per-step cap).
/// 4. If a frame produced no emits and no skip, force `t += 1` to make
///    progress.
///
/// `durations[i] = i` for the standard parakeet-tdt config (n_durations=5).
pub fn tdt_greedy_decode(model: &Parakeet, enc: &[Vec<f32>]) -> Vec<u32> {
    let cfg = &model.cfg;
    let blank = cfg.blank_id;
    let hidden = cfg.tdt_pred_hidden;
    let joint_dim = cfg.tdt_joint_dim;
    let vocab = cfg.vocab_size;
    let n_dur = cfg.tdt_n_durations.max(1); // duration scratch is unused for RNNT
    let n_cells = cfg.num_lstm_layers;
    let total_frames = enc.len();
    let mut out: Vec<u32> = Vec::with_capacity(total_frames / 2);

    // Pre-project every encoder frame; the joint reuses these rows per emit.
    let enc_proj_all = model.tdt_joint.enc_proj.apply(enc);

    // LSTM state — one (h, c) pair per cell, zero-initialised per utterance.
    let mut h_stack: Vec<Vec<f32>> = (0..n_cells).map(|_| vec![0.0f32; hidden]).collect();
    let mut c_stack: Vec<Vec<f32>> = (0..n_cells).map(|_| vec![0.0f32; hidden]).collect();
    let mut h_save: Vec<Vec<f32>> = (0..n_cells).map(|_| vec![0.0f32; hidden]).collect();
    let mut c_save: Vec<Vec<f32>> = (0..n_cells).map(|_| vec![0.0f32; hidden]).collect();
    let mut last_token: u32 = blank;

    // Scratch buffers (re-used across every emit attempt — saves ~30·N
    // small-Vec allocations on a JFK-length utterance).
    let mut pred_t = vec![0.0f32; joint_dim];
    let mut joint = vec![0.0f32; joint_dim];
    let mut label_logits = vec![0.0f32; vocab];
    let mut dur_logits = vec![0.0f32; n_dur];

    let mut t = 0usize;
    while t < total_frames {
        let enc_t = &enc_proj_all[t];

        let mut frame_advanced = false;
        for _sym in 0..TDT_MAX_SYMBOLS_PER_STEP {
            // Snapshot LSTM state so we can roll back if this turn was a blank.
            for l in 0..n_cells {
                h_save[l].copy_from_slice(&h_stack[l]);
                c_save[l].copy_from_slice(&c_stack[l]);
            }

            // Embedding lookup + N-cell LSTM step on the last emitted (or seed) token.
            let embed_row = &model.tdt_pred.embed
                [(last_token as usize) * hidden..((last_token as usize) + 1) * hidden];
            // Cell 0 takes the embedding; each subsequent cell takes the prior
            // cell's output h.  Standard stacked-LSTM walk.
            let mut input_owned: Option<Vec<f32>> = None;
            for l in 0..n_cells {
                let (h_l, rest) = h_stack.split_at_mut(l + 1);
                let _ = rest;
                let h_curr = &mut h_l[l];
                let c_curr = &mut c_stack[l];
                let x_l: &[f32] = if l == 0 {
                    embed_row
                } else {
                    input_owned.as_deref().unwrap()
                };
                lstm_cell_step(&model.tdt_pred.cells[l], x_l, h_curr, c_curr);
                if l + 1 < n_cells {
                    input_owned = Some(h_curr.clone());
                }
            }
            // Top-of-stack h drives the joint network.
            let h_top = h_stack.last().unwrap();

            // Joint: relu(enc_proj_t + pred_proj(h_top)) → (label_logits, dur_logits)
            model.tdt_joint.pred_proj.frame(h_top, &mut pred_t);
            for k in 0..joint_dim {
                let v = enc_t[k] + pred_t[k];
                joint[k] = if v > 0.0 { v } else { 0.0 };
            }
            if std::env::var("PARAKEET_DIAG").as_deref() == Ok("1") && t < 3 && _sym == 0 {
                let mam = |v: &[f32]| v.iter().map(|x| x.abs()).sum::<f32>() / v.len().max(1) as f32;
                let nz = joint.iter().filter(|&&v| v > 0.0).count();
                eprintln!(
                    "    [joint] t={t} |enc_t| {:.4}  |pred_t| {:.4}  |h_top| {:.4}  survive-relu {}/{}",
                    mam(enc_t), mam(&pred_t), mam(h_top), nz, joint_dim
                );
            }
            model.tdt_joint.label_proj.frame(&joint, &mut label_logits);
            // Duration head only exists in TDT configs; pure RNNT stays on
            // the current frame after a non-blank emit (the inner symbol
            // loop keeps firing until blank), then `skip.max(1)` in the
            // blank handler advances 1 frame on blank.
            let skip = if let Some(dp) = &model.tdt_joint.duration_proj {
                dp.frame(&joint, &mut dur_logits);
                argmax(&dur_logits)
            } else {
                0
            };

            let token_id = argmax(&label_logits) as u32;

            if token_id == blank {
                // Blank: roll back the LSTM step, advance time.
                for l in 0..n_cells {
                    h_stack[l].copy_from_slice(&h_save[l]);
                    c_stack[l].copy_from_slice(&c_save[l]);
                }
                t += skip.max(1);
                frame_advanced = true;
                break;
            }

            // Emit and update last_token (LSTM state stays applied).
            out.push(token_id);
            last_token = token_id;

            if skip > 0 {
                t += skip;
                frame_advanced = true;
                break;
            }
            // skip == 0 with non-blank emit → stay on this frame, emit again
            // (sub-word piece chain), bounded by TDT_MAX_SYMBOLS_PER_STEP.
        }

        if !frame_advanced {
            t += 1;
        }
    }
    out
}

/// Cache-aware streaming TDT decode step. Consumes `new_enc_chunk`
/// (post-`tdt_joint.enc_proj` rows; the caller projects to save the work
/// across calls) and emits any tokens the decoder produces while walking
/// through them.
///
/// `state` carries the LSTM `(h_stack, c_stack)` + `last_token` + the
/// cross-chunk `frames_consumed` cursor + any leftover `pending_skip` from
/// the previous chunk's tail. The `is_final` flag tells the decoder it can
/// emit blanks past the last frame (so the final `<eos>`-like emit lands).
///
/// Returns the newly-emitted token ids; callers concatenate them and
/// detokenise.
pub fn tdt_step_streaming(
    model: &Parakeet,
    enc_proj_new: &[Vec<f32>],
    state: &mut TdtStreamingState,
    is_final: bool,
) -> Vec<u32> {
    let cfg = &model.cfg;
    let blank = cfg.blank_id;
    let hidden = cfg.tdt_pred_hidden;
    let joint_dim = cfg.tdt_joint_dim;
    let n_cells = cfg.num_lstm_layers;
    let mut emitted: Vec<u32> = Vec::new();

    // We advance through enc_proj_new frame-by-frame, but the `t` cursor is
    // global (state.frames_consumed). The new chunk's encoder-projected
    // frame at index `i` corresponds to global frame `state.frames_consumed
    // + i` (if no pending skip).  When skip > 0, we may need to advance
    // past the boundary of the new chunk; we record any overshoot in
    // state.pending_skip and pick it up on the next call.
    let chunk_start = state.frames_consumed;
    let chunk_len = enc_proj_new.len();

    // Burn through any pending skip from the previous chunk first.
    if state.pending_skip > 0 {
        let burn = state.pending_skip.min(chunk_len);
        state.pending_skip -= burn;
        state.frames_consumed += burn;
        if state.pending_skip > 0 {
            // Still need more frames than we have; bail.
            return emitted;
        }
    }

    let mut t_local = state.frames_consumed - chunk_start;
    while t_local < chunk_len {
        let enc_t = &enc_proj_new[t_local];
        let mut frame_advanced = false;
        for _sym in 0..TDT_MAX_SYMBOLS_PER_STEP {
            // Snapshot LSTM state for rollback on blank emit.
            let h_save: Vec<Vec<f32>> = state.h_stack.iter().cloned().collect();
            let c_save: Vec<Vec<f32>> = state.c_stack.iter().cloned().collect();

            let embed_row = &model.tdt_pred.embed[(state.last_token as usize) * hidden
                ..((state.last_token as usize) + 1) * hidden];
            let mut input_owned: Option<Vec<f32>> = None;
            for l in 0..n_cells {
                let (h_l, _rest) = state.h_stack.split_at_mut(l + 1);
                let h_curr = &mut h_l[l];
                let c_curr = &mut state.c_stack[l];
                let x_l: &[f32] = if l == 0 {
                    embed_row
                } else {
                    input_owned.as_deref().unwrap()
                };
                lstm_cell_step(&model.tdt_pred.cells[l], x_l, h_curr, c_curr);
                if l + 1 < n_cells {
                    input_owned = Some(h_curr.clone());
                }
            }
            let h_top = state.h_stack.last().unwrap();

            model.tdt_joint.pred_proj.frame(h_top, &mut state.pred_t);
            for k in 0..joint_dim {
                let v = enc_t[k] + state.pred_t[k];
                state.joint[k] = if v > 0.0 { v } else { 0.0 };
            }
            model.tdt_joint.label_proj.frame(&state.joint, &mut state.label_logits);
            let skip = if let Some(dp) = &model.tdt_joint.duration_proj {
                dp.frame(&state.joint, &mut state.dur_logits);
                argmax(&state.dur_logits)
            } else {
                // RNNT: stay on the current frame after a non-blank emit.
                0
            };

            let token_id = argmax(&state.label_logits) as u32;

            if token_id == blank {
                // Roll back LSTM state.
                for l in 0..n_cells {
                    state.h_stack[l].copy_from_slice(&h_save[l]);
                    state.c_stack[l].copy_from_slice(&c_save[l]);
                }
                let advance = skip.max(1);
                let new_t = t_local + advance;
                if new_t >= chunk_len && !is_final {
                    // Bank the overshoot for the next chunk.
                    state.pending_skip = new_t - chunk_len;
                    state.frames_consumed = chunk_start + chunk_len;
                    return emitted;
                }
                t_local = new_t;
                state.frames_consumed = chunk_start + t_local.min(chunk_len);
                frame_advanced = true;
                break;
            }

            emitted.push(token_id);
            state.last_token = token_id;

            if skip > 0 {
                let new_t = t_local + skip;
                if new_t >= chunk_len && !is_final {
                    state.pending_skip = new_t - chunk_len;
                    state.frames_consumed = chunk_start + chunk_len;
                    return emitted;
                }
                t_local = new_t;
                state.frames_consumed = chunk_start + t_local.min(chunk_len);
                frame_advanced = true;
                break;
            }
        }

        if !frame_advanced {
            t_local += 1;
            state.frames_consumed = chunk_start + t_local.min(chunk_len);
        }
    }
    state.frames_consumed = chunk_start + chunk_len;
    emitted
}

/// Single-cell LSTM forward step. Mirrors PyTorch `nn.LSTMCell` gate order:
/// chunks `[i, f, g, o]` from a `4·H` pre-activation, then
/// `c' = σ(f)·c + σ(i)·tanh(g)`, `h' = σ(o)·tanh(c')`.
///
/// `x` is the cell's input (token embedding for cell 0, previous cell's h for
/// stacked cells); `h`, `c` are mutated in place. The two `[4·H, H]` matmuls
/// run row-parallel via Rayon with an AVX2+FMA inner dot product — at H=640
/// each matmul is ~1.6 M MACs and the row-independent work fits Rayon's
/// `par_chunks_mut` pattern.
fn lstm_cell_step(cell: &LstmCell, x: &[f32], h: &mut [f32], c: &mut [f32]) {
    use rayon::prelude::*;
    let hh = h.len();
    debug_assert_eq!(x.len(), hh);
    debug_assert_eq!(c.len(), hh);
    let four_h = 4 * hh;

    let mut gates = vec![0.0f32; four_h];
    let in_w = &cell.input_proj_w;
    let in_b = &cell.input_proj_b;
    let hd_w = &cell.hidden_proj_w;
    let hd_b = cell.hidden_proj_b.as_deref();
    let h_ro: &[f32] = h;
    let x_ro: &[f32] = x;

    // gates[r] = (input_proj_w[r,:] · x + input_proj_b[r])
    //          + (hidden_proj_w[r,:] · h + hidden_proj_b[r])
    // Row-parallel: each row is an independent (4H+H) f32 dot + bias add.
    gates
        .par_iter_mut()
        .enumerate()
        .for_each(|(r, gate)| {
            let row_in = &in_w[r * hh..(r + 1) * hh];
            let row_hd = &hd_w[r * hh..(r + 1) * hh];
            let mut acc = in_b[r];
            if let Some(b) = hd_b {
                acc += b[r];
            }
            acc += crate::whisper_rotor::dot_f32_pub(row_in, x_ro, hh);
            acc += crate::whisper_rotor::dot_f32_pub(row_hd, h_ro, hh);
            *gate = acc;
        });

    // Split into [i | f | g | o] and apply.
    for k in 0..hh {
        let i = sigmoid_scalar(gates[k]);
        let f = sigmoid_scalar(gates[hh + k]);
        let g = gates[2 * hh + k].tanh();
        let o = sigmoid_scalar(gates[3 * hh + k]);
        let cn = f * c[k] + i * g;
        c[k] = cn;
        h[k] = o * cn.tanh();
    }
}

#[inline]
fn sigmoid_scalar(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn argmax(v: &[f32]) -> usize {
    let mut bi = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > bv {
            bv = x;
            bi = i;
        }
    }
    bi
}

// ════════════════════════════════════════════════════════════════════════════
// Encoder forward helpers
// ════════════════════════════════════════════════════════════════════════════

#[inline]
fn silu_scalar(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn relu_inplace(x: &mut [f32]) {
    for v in x.iter_mut() {
        if *v < 0.0 {
            *v = 0.0;
        }
    }
}

fn add_residual(a: &[Vec<f32>], b: &[Vec<f32>]) -> Vec<Vec<f32>> {
    a.iter()
        .zip(b)
        .map(|(ar, br)| ar.iter().zip(br).map(|(x, y)| x + y).collect())
        .collect()
}

fn diag_std(x: &[Vec<f32>]) -> f32 {
    let n: usize = x.iter().map(|r| r.len()).sum();
    if n == 0 {
        return 0.0;
    }
    let mut s = 0.0f64;
    let mut ss = 0.0f64;
    for r in x {
        for &v in r {
            s += v as f64;
            ss += (v as f64) * (v as f64);
        }
    }
    let mean = s / n as f64;
    ((ss / n as f64 - mean * mean).max(0.0)).sqrt() as f32
}

/// The "sound": per-feature std ACROSS FRAMES, averaged over features. This is
/// the strum — how much one frame differs from the next. If it collapses toward
/// 0 the chord has gone silent (every frame identical → the drag's U over-damped
/// the per-frame deviation), even if the within-frame `diag_std` looks healthy.
fn diag_cross_frame_std(x: &[Vec<f32>]) -> f32 {
    if x.is_empty() || x[0].is_empty() {
        return 0.0;
    }
    let t = x.len();
    let d = x[0].len();
    let mut acc = 0.0f64;
    for j in 0..d {
        let mut s = 0.0f64;
        let mut ss = 0.0f64;
        for row in x {
            let v = row[j] as f64;
            s += v;
            ss += v * v;
        }
        let mean = s / t as f64;
        acc += (ss / t as f64 - mean * mean).max(0.0).sqrt();
    }
    (acc / d as f64) as f32
}

fn add_scaled_residual(a: &[Vec<f32>], b: &[Vec<f32>], scale: f32) -> Vec<Vec<f32>> {
    a.iter()
        .zip(b)
        .map(|(ar, br)| ar.iter().zip(br).map(|(x, y)| x + scale * y).collect())
        .collect()
}

/// Macaron half-FF: norm → fc1 → SiLU → fc2.  Returns the residual contribution
/// (caller adds 0.5 · result to the input).
fn ffn_forward(b: &FfnBlock, x: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let h = b.norm.apply(x);
    let mut h = b.fc1.apply(&h);
    // AVX2+FMA vectorised SiLU — 9.6M scalar exp() calls in the 110m's 17×2
    // FFN blocks were the biggest non-matmul cost. Drop-in replacement for
    // the scalar loop; numerics match to f32 ULP.
    for row in h.iter_mut() {
        crate::whisper_rotor::silu_row_pub(row);
    }
    b.fc2.apply(&h)
}

/// Cache-aware Conformer conv module. Mirrors `conv_module_forward` but the
/// depthwise convolution at the chunk's left edge reads from `conv_cache`
/// (last `kernel - 1` post-GLU frames from the prior chunk) instead of
/// zero-padding.
///
/// The cache is updated in place to the last `kernel - 1` post-GLU frames of
/// the current chunk's input — i.e., the inputs to the depthwise conv that
/// the *next* chunk's first frames will need as left context.
fn conv_module_forward_cached(
    c: &ConvBlock,
    x: &[Vec<f32>],
    conv_cache: &mut Vec<Vec<f32>>,
    kernel: usize,
) -> Vec<Vec<f32>> {
    let t = x.len();
    let d = c.bn_w.len();
    let pad = kernel / 2; // depthwise pad = 4 for kernel=9
    let h = c.norm.apply(x);
    let h = c.pointwise1.apply(&h); // [t, 2d]
    let mut g = vec![vec![0.0f32; d]; t];
    for ti in 0..t {
        let (a, b) = h[ti].split_at(d);
        crate::whisper_rotor::glu_sigmoid_row_pub(a, b, &mut g[ti], d);
    }
    // Depthwise conv with explicit left history (conv_cache) and zero-pad on
    // the right edge of the chunk (the right pad still matches batch because
    // batch also right-pads with zeros at the utterance boundary).
    //
    // For chunk position `to`, the depthwise window is `[to - pad, to + pad]`.
    // Convert to absolute chunk-relative indices by treating `g` as a sliding
    // window over `cat(conv_cache, g)`: absolute index = cache_len + to. We
    // emit one output per chunk position.
    let cache_len = conv_cache.len();
    let mut conv_out = vec![vec![0.0f32; d]; t];
    for to in 0..t {
        for di in 0..d {
            let mut acc = c.depthwise_b[di];
            for k in 0..kernel {
                let abs_idx = (cache_len + to) as isize + k as isize - pad as isize;
                if abs_idx < 0 {
                    continue; // zero-pad before history start (matches batch)
                }
                let absu = abs_idx as usize;
                let val = if absu < cache_len {
                    conv_cache[absu][di]
                } else {
                    let local = absu - cache_len;
                    if local >= t {
                        continue; // zero-pad after chunk end
                    }
                    g[local][di]
                };
                acc += c.depthwise_w[di * kernel + k] * val;
            }
            conv_out[to][di] = acc;
        }
    }
    // BN + SiLU — same affine-precompute + vectorised SiLU as
    // `conv_module_forward`.
    let bn_eps = 1e-5f32;
    let mut bn_scale = vec![0.0f32; d];
    let mut bn_bias = vec![0.0f32; d];
    for di in 0..d {
        let s = c.bn_w[di] / (c.bn_running_var[di] + bn_eps).sqrt();
        bn_scale[di] = s;
        bn_bias[di] = c.bn_b[di] - c.bn_running_mean[di] * s;
    }
    for row in conv_out.iter_mut() {
        for di in 0..d {
            row[di] = row[di] * bn_scale[di] + bn_bias[di];
        }
        crate::whisper_rotor::silu_row_pub(row);
    }
    let out = c.pointwise2.apply(&conv_out);
    // Update cache: keep the last `kernel - 1` post-GLU frames. If the chunk
    // is shorter than `kernel - 1`, prepend cached frames so cache + new spans
    // the right length.
    let keep = kernel - 1;
    let mut combined: Vec<Vec<f32>> = Vec::with_capacity(cache_len + t);
    combined.append(conv_cache); // moves the prior cache
    combined.extend_from_slice(&g);
    let start = combined.len().saturating_sub(keep);
    *conv_cache = combined[start..].to_vec();
    out
}

/// Conformer convolution module: norm → pointwise1 (GLU) → depthwise → BN
/// → SiLU → pointwise2.  Returns the residual contribution.
fn conv_module_forward(c: &ConvBlock, x: &[Vec<f32>], kernel: usize) -> Vec<Vec<f32>> {
    let t = x.len();
    let d = c.bn_w.len();
    let h = c.norm.apply(x);
    // pointwise1: d → 2d, then GLU split: out = a * sigmoid(b)
    let h = c.pointwise1.apply(&h); // [t, 2d]
    let mut g = vec![vec![0.0f32; d]; t];
    for ti in 0..t {
        let (a, b) = h[ti].split_at(d);
        crate::whisper_rotor::glu_sigmoid_row_pub(a, b, &mut g[ti], d);
    }
    // depthwise conv 1D over time with kernel=9 pad=4 stride=1
    // Layout: g[t][d] → conv each channel independently along t.
    let pad = kernel / 2; // 4
    let mut conv_out = vec![vec![0.0f32; d]; t];
    for to in 0..t {
        for di in 0..d {
            let mut acc = c.depthwise_b[di];
            for k in 0..kernel {
                let ti = to as isize + k as isize - pad as isize;
                if ti < 0 || ti as usize >= t {
                    continue;
                }
                acc += c.depthwise_w[di * kernel + k] * g[ti as usize][di];
            }
            conv_out[to][di] = acc;
        }
    }
    // BatchNorm (inference) + SiLU. BN: (x - mean) / sqrt(var + eps) * γ + β.
    // Precompute the per-channel affine: y = x * scale[di] + bias[di], then
    // vectorised SiLU row-by-row.
    let bn_eps = 1e-5f32;
    let mut bn_scale = vec![0.0f32; d];
    let mut bn_bias = vec![0.0f32; d];
    for di in 0..d {
        let s = c.bn_w[di] / (c.bn_running_var[di] + bn_eps).sqrt();
        bn_scale[di] = s;
        bn_bias[di] = c.bn_b[di] - c.bn_running_mean[di] * s;
    }
    for row in conv_out.iter_mut() {
        for di in 0..d {
            row[di] = row[di] * bn_scale[di] + bn_bias[di];
        }
        crate::whisper_rotor::silu_row_pub(row);
    }
    // pointwise2: d → d
    c.pointwise2.apply(&conv_out)
}

/// Transformer-XL relative-position MHA forward.
/// Produces `Q + pos_bias_u` content-attention `Q·K^T` plus `Q + pos_bias_v`
/// positional-attention `Q·P^T` (with relative-shift to align), softmax over
/// the sum, weighted V, output projection.
static ATTN_DIAG_CALL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn relpos_mha(
    attn: &AttnBlock,
    x: &[Vec<f32>],
    pos_emb: &[Vec<f32>],
    n_heads: usize,
    head_dim: usize,
) -> Vec<Vec<f32>> {
    use rayon::prelude::*;
    let t = x.len();
    let d = n_heads * head_dim;
    let scale = (head_dim as f32).sqrt().recip();
    let diag_attn = std::env::var("PARAKEET_DIAG").as_deref() == Ok("1");
    let call_idx = if diag_attn {
        ATTN_DIAG_CALL.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    } else {
        usize::MAX
    };

    let xn = attn.norm.apply(x);
    // Q/K/V/pos_proj are independent matmuls over the same input.  Run them
    // in parallel — each one is already Rayon-parallel over frames inside
    // `LinAffine::apply`, so this is nested parallelism, but the work per
    // matmul (T × d_model × d_model ≈ 36 M ops at 110m shape) is large
    // enough that Rayon's work-stealing balances the load cleanly.
    let ((q_all, k_all), (v_all, p_all)) = rayon::join(
        || rayon::join(|| attn.q.apply(&xn), || attn.k.apply(&xn)),
        || rayon::join(|| attn.v.apply(&xn), || attn.pos_proj.apply(pos_emb)),
    );
    let pos_len = p_all.len();

    // Per-head contributions of shape [t, head_dim], stitched at the end.
    // Heads are embarrassingly parallel — Rayon over heads gives near-linear
    // scaling on multi-core.
    let head_outputs: Vec<Vec<Vec<f32>>> = (0..n_heads)
        .into_par_iter()
        .map(|h| {
            let off = h * head_dim;
            let u = &attn.pos_bias_u[h * head_dim..(h + 1) * head_dim];
            let v_bias = &attn.pos_bias_v[h * head_dim..(h + 1) * head_dim];
            let mut q_u = vec![0.0f32; head_dim];
            let mut q_v = vec![0.0f32; head_dim];
            let mut scores = vec![0.0f32; t];
            let mut pos_scores = vec![0.0f32; pos_len];
            let mut head_out = vec![vec![0.0f32; head_dim]; t];
            let mut maxw_sum = 0.0f64;
            for ti in 0..t {
                let qi = &q_all[ti][off..off + head_dim];
                for j in 0..head_dim {
                    q_u[j] = qi[j] + u[j];
                    q_v[j] = qi[j] + v_bias[j];
                }
                // AC: scaled (q+u) · k_s — `dot_f32_pub` is AVX2+FMA.
                for ks in 0..t {
                    let kv = &k_all[ks][off..off + head_dim];
                    scores[ks] =
                        crate::whisper_rotor::dot_f32_pub(&q_u, kv, head_dim) * scale;
                }
                // BD: scaled (q+v) · p_r.
                for r in 0..pos_len {
                    let pr = &p_all[r][off..off + head_dim];
                    pos_scores[r] =
                        crate::whisper_rotor::dot_f32_pub(&q_v, pr, head_dim) * scale;
                }
                // Add BD to AC with the rel-shift index; track max for stable softmax.
                let offset = (t as isize - 1) - ti as isize;
                let mut max_s = f32::NEG_INFINITY;
                for ks in 0..t {
                    let r = ((ks as isize + offset) as usize).min(pos_len - 1);
                    scores[ks] += pos_scores[r];
                    if scores[ks] > max_s {
                        max_s = scores[ks];
                    }
                }
                // Vectorised stable softmax: in-place exp(s - max), returns sum.
                let sum = crate::whisper_rotor::softmax_smes_pub(&mut scores, max_s);
                let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
                if diag_attn && call_idx < 2 && h == 0 {
                    let mw = scores.iter().copied().fold(f32::MIN, f32::max) * inv;
                    maxw_sum += mw as f64;
                }
                // WV: head_out[ti] = Σ_ks (scores[ks] * inv) * v_all[ks][head_slice].
                let o_ti = &mut head_out[ti];
                for ks in 0..t {
                    let w = scores[ks] * inv;
                    let vv = &v_all[ks][off..off + head_dim];
                    crate::whisper_rotor::axpy_f32_pub(w, vv, o_ti, head_dim);
                }
            }
            if diag_attn && call_idx < 2 && h == 0 {
                eprintln!(
                    "    [attn] call {call_idx} head0 mean max-weight {:.4}  (uniform={:.4}, t={t})",
                    maxw_sum / t as f64, 1.0 / t as f64
                );
            }
            head_out
        })
        .collect();

    // Stitch per-head outputs into [t, d_model].
    let mut out = vec![vec![0.0f32; d]; t];
    for (h, head_out) in head_outputs.into_iter().enumerate() {
        let off = h * head_dim;
        for ti in 0..t {
            out[ti][off..off + head_dim].copy_from_slice(&head_out[ti]);
        }
    }
    attn.o.apply(&out)
}

/// Cache-aware Transformer-XL relative-position MHA. Same math as
/// `relpos_mha`, but Q is computed from the current chunk only, while K and V
/// are concatenated from `k_cache`/`v_cache` (prior chunks' K/V output, post
/// projection) plus the chunk's own K/V. After scoring + softmax + WV, the
/// cache is trimmed to the last `att_left` frames.
///
/// **Invariant.** For a single chunk = whole utterance with empty cache,
/// `att_left = usize::MAX`, `att_right = usize::MAX`, the output is
/// bit-identical to `relpos_mha` on the same input. Multi-chunk feeding
/// produces causal-streaming output, which differs from batch full-attention
/// — that's a known property of cache-aware streaming, not a bug.
#[allow(clippy::too_many_arguments)]
fn relpos_mha_cached(
    attn: &AttnBlock,
    x: &[Vec<f32>],
    k_cache: &mut Vec<Vec<f32>>,
    v_cache: &mut Vec<Vec<f32>>,
    att_left: usize,
    att_right: usize,
    n_heads: usize,
    head_dim: usize,
) -> Vec<Vec<f32>> {
    let t_chunk = x.len();
    let d = n_heads * head_dim;
    let scale = (head_dim as f32).sqrt().recip();
    let cache_len = k_cache.len();

    let xn = attn.norm.apply(x);
    let q_chunk = attn.q.apply(&xn);
    let k_new = attn.k.apply(&xn);
    let v_new = attn.v.apply(&xn);

    // Concat cache + new. We move the cache out (it'll be reassigned to the
    // trimmed tail at the end), avoiding a clone of potentially-long history.
    let mut k_full: Vec<Vec<f32>> = std::mem::take(k_cache);
    let mut v_full: Vec<Vec<f32>> = std::mem::take(v_cache);
    k_full.extend(k_new);
    v_full.extend(v_new);
    let kv_len = k_full.len();

    // Position embeddings sized to the *current* kv_len (2·kv_len-1 entries).
    let pos_emb = sinusoidal_pos_emb_xl(kv_len, d);
    let p_all = attn.pos_proj.apply(&pos_emb);
    let pos_len = p_all.len();

    let mut out = vec![vec![0.0f32; d]; t_chunk];
    let mut q_u = vec![0.0f32; head_dim];
    let mut q_v = vec![0.0f32; head_dim];
    let mut scores = vec![0.0f32; kv_len];
    let mut pos_scores = vec![0.0f32; pos_len];

    for h in 0..n_heads {
        let off = h * head_dim;
        let u = &attn.pos_bias_u[h * head_dim..(h + 1) * head_dim];
        let v_bias = &attn.pos_bias_v[h * head_dim..(h + 1) * head_dim];
        for ti in 0..t_chunk {
            let qi = &q_chunk[ti][off..off + head_dim];
            for j in 0..head_dim {
                q_u[j] = qi[j] + u[j];
                q_v[j] = qi[j] + v_bias[j];
            }

            // AC: (q+u) · k_full[j]
            for j in 0..kv_len {
                let kv = &k_full[j][off..off + head_dim];
                let mut s = 0.0f32;
                for k in 0..head_dim {
                    s += q_u[k] * kv[k];
                }
                scores[j] = s * scale;
            }
            // BD: (q+v) · p_all[r]
            for r in 0..pos_len {
                let pr = &p_all[r][off..off + head_dim];
                let mut s = 0.0f32;
                for k in 0..head_dim {
                    s += q_v[k] * pr[k];
                }
                pos_scores[r] = s * scale;
            }

            // Add BD to AC with the relative-shift index aligned to the
            // absolute query position (`abs_q = cache_len + ti`):
            //
            //   pos[r] embeds offset (kv_len - 1 - r); we want it to represent
            //   `abs_q - j`, so `r = kv_len - 1 - (abs_q - j) = j + kv_len - 1 - abs_q`.
            //
            // Apply context mask: q[ti] attends to k[j] iff
            //   abs_q - att_left <= j <= abs_q + att_right.
            let abs_q = cache_len + ti;
            let mut max_s = f32::NEG_INFINITY;
            for j in 0..kv_len {
                let dist_back = abs_q as isize - j as isize;
                let allowed = if dist_back >= 0 {
                    (dist_back as usize) <= att_left
                } else {
                    ((-dist_back) as usize) <= att_right
                };
                if !allowed {
                    scores[j] = f32::NEG_INFINITY;
                    continue;
                }
                let r = (j as isize + kv_len as isize - 1 - abs_q as isize)
                    .max(0)
                    .min(pos_len as isize - 1) as usize;
                scores[j] += pos_scores[r];
                if scores[j] > max_s {
                    max_s = scores[j];
                }
            }

            let mut sum = 0.0f32;
            for sk in scores.iter_mut() {
                *sk = (*sk - max_s).exp();
                sum += *sk;
            }
            let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
            let o_ti = &mut out[ti][off..off + head_dim];
            for j in 0..kv_len {
                let w = scores[j] * inv;
                let vv = &v_full[j][off..off + head_dim];
                for k in 0..head_dim {
                    o_ti[k] += w * vv[k];
                }
            }
        }
    }

    // Trim cache to last `att_left` frames (saturating: for att_left = MAX,
    // keep everything).
    let keep_start = kv_len.saturating_sub(att_left);
    *k_cache = k_full[keep_start..].to_vec();
    *v_cache = v_full[keep_start..].to_vec();

    attn.o.apply(&out)
}

/// Sinusoidal positional embeddings for Transformer-XL: length 2T-1, d_model.
/// Index r corresponds to relative offset (T - 1 - r) — i.e. r=0 is +(T-1),
/// r=T-1 is 0, r=2T-2 is -(T-1). Matches NeMo's `RelPositionalEncoding`.
fn sinusoidal_pos_emb_xl(t_seq: usize, d_model: usize) -> Vec<Vec<f32>> {
    let pos_len = 2 * t_seq - 1;
    let mut out = vec![vec![0.0f32; d_model]; pos_len];
    for r in 0..pos_len {
        let rel_pos = (t_seq as isize - 1 - r as isize) as f32;
        for di in 0..(d_model / 2) {
            let denom = 10000f32.powf(2.0 * di as f32 / d_model as f32);
            let angle = rel_pos / denom;
            out[r][2 * di] = angle.sin();
            out[r][2 * di + 1] = angle.cos();
        }
    }
    out
}

// ────────────────────────── 2D convolution helpers ──────────────────────────

/// Full 2D conv with channels-first row-major: x[c_in*T*F + t*F + f].
/// Weight: w[c_out * c_in * k_t * k_f]. Bias: b[c_out].
fn conv2d_full(
    x: &[f32], c_in: usize, t: usize, f: usize,
    w: &[f32], b: &[f32],
    c_out: usize, k_t: usize, k_f: usize,
    s_t: usize, s_f: usize, p_t: usize, p_f: usize,
) -> (Vec<f32>, usize, usize) {
    use rayon::prelude::*;
    let t_out = (t + 2 * p_t).saturating_sub(k_t) / s_t + 1;
    let f_out = (f + 2 * p_f).saturating_sub(k_f) / s_f + 1;
    let mut y = vec![0.0f32; c_out * t_out * f_out];
    y.par_chunks_mut(t_out * f_out).enumerate().for_each(|(co, plane)| {
        for to in 0..t_out {
            for fo in 0..f_out {
                let mut acc = b[co];
                for ci in 0..c_in {
                    let w_off = ((co * c_in + ci) * k_t) * k_f;
                    for kt in 0..k_t {
                        let ti = to * s_t + kt;
                        if ti < p_t { continue; }
                        let ti = ti - p_t;
                        if ti >= t { continue; }
                        for kf in 0..k_f {
                            let fi = fo * s_f + kf;
                            if fi < p_f { continue; }
                            let fi = fi - p_f;
                            if fi >= f { continue; }
                            acc += w[w_off + kt * k_f + kf] * x[ci * t * f + ti * f + fi];
                        }
                    }
                }
                plane[to * f_out + fo] = acc;
            }
        }
    });
    (y, t_out, f_out)
}

/// Depthwise 2D conv: one filter per channel. Weight shape [C, 1, k_t, k_f].
fn conv2d_depthwise(
    x: &[f32], c: usize, t: usize, f: usize,
    w: &[f32], b: &[f32],
    k_t: usize, k_f: usize,
    s_t: usize, s_f: usize, p_t: usize, p_f: usize,
) -> (Vec<f32>, usize, usize) {
    use rayon::prelude::*;
    let t_out = (t + 2 * p_t).saturating_sub(k_t) / s_t + 1;
    let f_out = (f + 2 * p_f).saturating_sub(k_f) / s_f + 1;
    let mut y = vec![0.0f32; c * t_out * f_out];
    y.par_chunks_mut(t_out * f_out).enumerate().for_each(|(ci, plane)| {
        let w_off = ci * k_t * k_f;
        for to in 0..t_out {
            for fo in 0..f_out {
                let mut acc = b[ci];
                for kt in 0..k_t {
                    let ti = to * s_t + kt;
                    if ti < p_t { continue; }
                    let ti = ti - p_t;
                    if ti >= t { continue; }
                    for kf in 0..k_f {
                        let fi = fo * s_f + kf;
                        if fi < p_f { continue; }
                        let fi = fi - p_f;
                        if fi >= f { continue; }
                        acc += w[w_off + kt * k_f + kf] * x[ci * t * f + ti * f + fi];
                    }
                }
                plane[to * f_out + fo] = acc;
            }
        }
    });
    (y, t_out, f_out)
}

/// Pointwise 1×1 2D conv: weight shape [C_out, C_in, 1, 1].
///
/// Uses `whisper_rotor::pointwise_row_pub` for the inner kernel — AVX2+FMA
/// accumulators across 8 contiguous F-axis outputs per pass through c_in,
/// no per-output-pixel store thrash. Outer Rayon over c_out keeps all
/// cores busy.
fn conv2d_pointwise(
    x: &[f32], c_in: usize, t: usize, f: usize,
    w: &[f32], b: &[f32],
    c_out: usize,
) -> (Vec<f32>, usize, usize) {
    use rayon::prelude::*;
    let mut y = vec![0.0f32; c_out * t * f];
    let stride = t * f; // distance between consecutive c_in slices in x
    y.par_chunks_mut(t * f).enumerate().for_each(|(co, plane)| {
        let w_row = &w[co * c_in..(co + 1) * c_in];
        let bias = b[co];
        for to in 0..t {
            // SAFETY: x_base points into the input tensor; we read
            // ci ∈ [0, c_in) of `stride`-sized slices and write `f` floats.
            unsafe {
                let x_base = x.as_ptr().add(to * f);
                let out = &mut plane[to * f..(to + 1) * f];
                crate::whisper_rotor::pointwise_row_pub(
                    w_row, x_base, stride, bias, c_in, out, f,
                );
            }
        }
    });
    (y, t, f)
}

#[allow(dead_code)]
fn conv2d_pointwise_scalar(
    x: &[f32], c_in: usize, t: usize, f: usize,
    w: &[f32], b: &[f32],
    c_out: usize,
) -> (Vec<f32>, usize, usize) {
    use rayon::prelude::*;
    let mut y = vec![0.0f32; c_out * t * f];
    y.par_chunks_mut(t * f).enumerate().for_each(|(co, plane)| {
        for to in 0..t {
            for fo in 0..f {
                let mut acc = b[co];
                for ci in 0..c_in {
                    acc += w[co * c_in + ci] * x[ci * t * f + to * f + fo];
                }
                plane[to * f + fo] = acc;
            }
        }
    });
    (y, t, f)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_all_706_tensors_to_typed_slots() {
        let path = "models/parakeet-tdt-ctc-110m/model.safetensors";
        if !std::path::Path::new(path).exists() {
            eprintln!("skipped: {path} not present");
            return;
        }
        let p = Parakeet::load(path).expect("load");
        assert_eq!(p.cfg.d_model, 512);
        assert_eq!(p.cfg.n_layers, 17);
        assert_eq!(p.layers.len(), 17);
        assert_eq!(p.cfg.vocab_size, 1025);
        // Spot-check the encoder block shapes:
        let l0 = &p.layers[0];
        assert_eq!(l0.ffn1.fc1.out_dim(), 2048);
        assert_eq!(l0.ffn1.fc2.out_dim(), 512);
        assert_eq!(l0.attn.q.out_dim(), 512);
        assert_eq!(l0.attn.pos_bias_u.len(), 8 * 64);
        assert_eq!(l0.conv.pointwise1.out_dim(), 1024); // GLU input → split into 2×512
        assert_eq!(l0.conv.depthwise_w.len(), 512 * 1 * 9);
        // CTC + TDT heads:
        assert_eq!(
            p.ctc
                .as_ref()
                .expect("TDT_CTC_110M has a CTC head")
                .proj
                .out_dim(),
            1025,
        );
        assert_eq!(p.tdt_joint.label_proj.out_dim(), 1025);
        assert_eq!(
            p.tdt_joint
                .duration_proj
                .as_ref()
                .expect("TDT_CTC_110M has a duration head")
                .out_dim(),
            5,
        );
        assert_eq!(p.tdt_pred.embed.len(), 1025 * 640);
        // 110m has a single LSTM cell; 600m has two — sanity-check the
        // stacked-LSTM refactor preserved the 110m shape.
        assert_eq!(p.tdt_pred.cells.len(), 1);
        assert_eq!(p.cfg.num_lstm_layers, 1);
    }

    #[test]
    fn sentencepiece_decode_basic() {
        let path = "models/parakeet-tdt-ctc-110m/vocab.txt";
        if !std::path::Path::new(path).exists() {
            eprintln!("skipped: {path} not present");
            return;
        }
        let v = ParakeetVocab::load(path).unwrap();
        assert_eq!(v.n_tokens(), 1024);
        // Find IDs for the canonical pieces and verify detokenisation joins
        // ▁-prefixed pieces with spaces, concatenates the rest.
        let mut ids = Vec::new();
        for piece in ["▁hello", "▁world"] {
            if let Some((i, _)) = v.pieces.iter().enumerate().find(|(_, p)| p.as_str() == piece) {
                ids.push(i as u32);
            }
        }
        if ids.len() == 2 {
            assert_eq!(v.decode(&ids), "hello world");
        }
    }

    #[test]
    fn ctc_greedy_collapses_consecutive_and_strips_blanks() {
        // Synthetic 4-frame logit tensor with vocab_size = 5, blank_id = 4.
        // Argmax sequence: [2, 2, 4, 3] → after collapse + strip blank → [2, 3].
        let mut logits = vec![vec![-1.0f32; 5]; 4];
        logits[0][2] = 1.0;
        logits[1][2] = 1.0;
        logits[2][4] = 1.0;
        logits[3][3] = 1.0;
        assert_eq!(ctc_greedy_decode(&logits, 4), vec![2, 3]);
    }
}
