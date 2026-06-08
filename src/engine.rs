//! Speech-to-text engine interface and implementations.

use crate::decode::idx_to_char;
use crate::dsp::MelFrontend;
use crate::model::{ctc_greedy_decode, AcousticModel, Config, StreamState};

/// A streaming STT engine: feed audio chunks, get an evolving transcript.
pub trait SttEngine {
    /// Feed 16 kHz mono f32 samples. Returns the current (provisional) transcript.
    fn push_audio(&mut self, samples: &[f32]) -> String;
    /// End of utterance → stabilized final transcript.
    fn finalize(&mut self) -> String;
    fn reset(&mut self);
    /// Non-destructive live partial of the audio buffered so far. Frame-incremental
    /// engines (the SSM) already surface partials through `push_audio`, so they keep
    /// the default no-op. Utterance-at-a-time engines (whisper) override this to
    /// re-decode the growing buffer, giving the mic loop a live-updating transcript
    /// without consuming the buffer (`finalize` still produces the authoritative text).
    fn partial(&mut self) -> String {
        String::new()
    }
}

/// Frontend-only: buffers audio, runs the DSP frontend on finalize. Useful for
/// inspecting features without the model.
pub struct FrontendEngine {
    fe: MelFrontend,
    buf: Vec<f32>,
}

impl FrontendEngine {
    pub fn new() -> Self {
        Self {
            fe: MelFrontend::new_16k(),
            buf: Vec::new(),
        }
    }
}
impl Default for FrontendEngine {
    fn default() -> Self {
        Self::new()
    }
}
impl SttEngine for FrontendEngine {
    fn push_audio(&mut self, samples: &[f32]) -> String {
        self.buf.extend_from_slice(samples);
        format!("[buffered {} frames]", self.fe.n_frames(self.buf.len()))
    }
    fn finalize(&mut self) -> String {
        let feats = self.fe.mfcc(&self.buf);
        let msg = format!("[{} MFCC frames x {} coeffs]", feats.len(), self.fe.n_mfcc);
        self.buf.clear();
        msg
    }
    fn reset(&mut self) {
        self.buf.clear();
    }
}

/// Full path: log-mel → streaming SSM acoustic model → CTC greedy decode → text.
pub struct AcousticEngine {
    fe: MelFrontend,
    model: AcousticModel,
    buf: Vec<f32>,
}

impl AcousticEngine {
    /// Random (untrained) config-S model — output is gibberish until weights load.
    pub fn new() -> Self {
        let fe = MelFrontend::new_16k();
        let model = AcousticModel::random(Config::small(fe.n_mels), 0xABCD);
        Self {
            fe,
            model,
            buf: Vec::new(),
        }
    }

    /// Load a trained checkpoint (`bin/train --save` safetensors) + its CMVN sidecar.
    pub fn load(path: &str) -> anyhow::Result<Self> {
        let mut fe = MelFrontend::new_16k();
        if let Some((mean, inv)) = crate::dataset::load_cmvn(&format!("{path}.norm")) {
            fe.set_cmvn(mean, inv);
        }
        Ok(Self {
            fe,
            model: AcousticModel::load_weights(path)?,
            buf: Vec::new(),
        })
    }
}
impl Default for AcousticEngine {
    fn default() -> Self {
        Self::new()
    }
}
impl SttEngine for AcousticEngine {
    fn push_audio(&mut self, samples: &[f32]) -> String {
        self.buf.extend_from_slice(samples);
        format!("[buffered {} frames]", self.fe.n_frames(self.buf.len()))
    }
    fn finalize(&mut self) -> String {
        let profile = std::env::var("VOCALIZE_PROFILE").as_deref() == Ok("1");
        let t = std::time::Instant::now();
        let feats = self.fe.logmel(&self.buf);
        let dt_mel = t.elapsed();
        let t = std::time::Instant::now();
        let logits = self.model.forward(&feats);
        let dt_rotor = t.elapsed();
        let t = std::time::Instant::now();
        let text = ctc_greedy_decode(&logits);
        let dt_ctc = t.elapsed();
        if profile {
            let total = dt_mel + dt_rotor + dt_ctc;
            let pct = |x: std::time::Duration| 100.0 * x.as_secs_f32() / total.as_secs_f32().max(1e-9);
            eprintln!(
                "    [finalize stages] logmel {:>6.1} ms ({:>4.1}%) · rotor.forward {:>6.1} ms ({:>4.1}%) · ctc.greedy {:>6.1} ms ({:>4.1}%)",
                dt_mel.as_secs_f32() * 1e3, pct(dt_mel),
                dt_rotor.as_secs_f32() * 1e3, pct(dt_rotor),
                dt_ctc.as_secs_f32() * 1e3, pct(dt_ctc),
            );
        }
        self.buf.clear();
        text
    }
    fn reset(&mut self) {
        self.buf.clear();
    }
}

/// **Streaming** path: carries the SSM state across chunks (O(1)/frame), so it decodes
/// *as audio arrives* instead of re-encoding the whole buffer. Each `push_audio`:
/// computes only the new mel frames, `model.step`s them through the carried state, and
/// greedy-collapses with a carried `prev` token — emitting committed chars immediately
/// (the model is causal, so greedy output is final; no provisional tail to revise).
pub struct SsmStreamingEngine {
    fe: MelFrontend,
    model: AcousticModel,
    state: StreamState,
    buf: Vec<f32>, // un-emitted audio tail (trimmed to the next frame boundary)
    prev: usize,   // last argmax index, carried across chunks for repeat-collapse
    text: String,  // committed transcript so far
}

const BLANK: usize = 0;

impl SsmStreamingEngine {
    fn from_model(model: AcousticModel, fe: MelFrontend) -> Self {
        let state = model.new_state();
        Self {
            fe,
            model,
            state,
            buf: Vec::new(),
            prev: usize::MAX,
            text: String::new(),
        }
    }

    /// Random (untrained) config-S model — gibberish until weights load.
    pub fn new() -> Self {
        let fe = MelFrontend::new_16k();
        Self::from_model(AcousticModel::random(Config::small(fe.n_mels), 0xABCD), fe)
    }

    /// Load a trained checkpoint (`bin/train --save` safetensors) + its CMVN sidecar.
    /// Global CMVN keeps streaming (per-chunk) features identical to training.
    pub fn load(path: &str) -> anyhow::Result<Self> {
        let mut fe = MelFrontend::new_16k();
        if let Some((mean, inv)) = crate::dataset::load_cmvn(&format!("{path}.norm")) {
            fe.set_cmvn(mean, inv);
        }
        Ok(Self::from_model(AcousticModel::load_weights(path)?, fe))
    }
}
impl Default for SsmStreamingEngine {
    fn default() -> Self {
        Self::new()
    }
}
impl SttEngine for SsmStreamingEngine {
    fn push_audio(&mut self, samples: &[f32]) -> String {
        self.buf.extend_from_slice(samples);
        let nf = self.fe.n_frames(self.buf.len());
        if nf == 0 {
            return self.text.clone();
        }
        // `buf` starts at the next un-decoded frame boundary, so every frame here is new.
        let feats = self.fe.logmel(&self.buf);
        let logits = self.model.step(&feats, &mut self.state);
        for row in &logits {
            let mut best = 0usize;
            let mut bv = f32::NEG_INFINITY;
            for (i, &v) in row.iter().enumerate() {
                if v > bv {
                    bv = v;
                    best = i;
                }
            }
            if best != self.prev && best != BLANK {
                if let Some(c) = idx_to_char(best) {
                    self.text.push(c);
                }
            }
            self.prev = best;
        }
        // Drop the consumed samples; the kept tail (< frame_len) seeds the next frame.
        self.buf.drain(0..nf * self.fe.hop_len);
        self.text.clone()
    }

    fn finalize(&mut self) -> String {
        let out = self.text.clone();
        // Reset for the next utterance.
        self.buf.clear();
        self.prev = usize::MAX;
        self.text.clear();
        self.state = self.model.new_state();
        out
    }

    fn reset(&mut self) {
        self.buf.clear();
        self.prev = usize::MAX;
        self.text.clear();
        self.state = self.model.new_state();
    }
}

// ── whisper-tiny.en on the rotor backbone, behind the SttEngine trait ───────

/// The whisper-tiny.en reexpression as a streaming engine.  Whisper isn't a
/// frame-incremental SSM — it's a 30 s encoder-decoder — so streaming here
/// means: `push_audio` accumulates samples (no inference), `finalize` runs the
/// full pipeline on the accumulated 16 kHz mono buffer.  For dictation use the
/// caller does utterance-at-a-time (Enter-to-commit), which is the natural
/// granularity for whisper anyway.
pub struct WhisperRotorEngine {
    model: crate::whisper_rotor::WhisperRotor,
    mel: crate::whisper_mel::WhisperMel,
    bpe: crate::whisper_bpe::WhisperBpe,
    buf: Vec<f32>,
    max_new_tokens: usize,
    /// **Encoder output HashMap cache** — the platonic-form realization of
    /// "memoize the encoder applicative" per
    /// `sanguine-build/interop/src/iota.rs::dispatch_hp(kind, a, b, env: &HashMap<…>)`.
    /// Key = stable u64 hash of the input signal bytes; value = the
    /// `Vec<Vec<f32>>` encoder output. Skips the ~600 ms encoder pass on
    /// repeated utterances (bench reruns, A/B testing). Streaming mic mode
    /// re-hashes the growing buffer each `finalize`, so partial-prefix hits
    /// would need a chunk-sliced version — that's a separate cache shape.
    encoder_cache: std::collections::HashMap<u64, Vec<Vec<f32>>>,
    /// **Full-transcript HashMap cache** — the simplest expression of
    /// "platonic form is a HashMap." On a same-audio rerun, skip every step
    /// (encoder + decoder + detokenise) and return the stored String. Keyed
    /// by signal hash, sized at most one entry per distinct utterance. The
    /// encoder cache below makes this redundant for in-process benches but
    /// the *engine* sees a different request shape (push_audio → finalize
    /// pairs) so caching at this layer also serves push-audio replays.
    transcript_cache: std::collections::HashMap<u64, String>,
    /// **Decoder per-step attention HashMap (stub, for γ̂⇄W substitute).**
    /// The framework-load-bearing version: per (layer, quantised input row)
    /// → output row of self-attention. Populated during a softmax calibration
    /// pass; consumed at inference as the lookup-table replacement for the
    /// `softmax(QK^T)V` evaluation. This is the platonic form of attention
    /// per `[[feedback-off-throne-needs-off-throne-weights]]` — the recovery
    /// substrate for the spinor decoder. NOT YET POPULATED OR CONSUMED;
    /// shape recorded here so the design seam is visible. Real population
    /// needs: a calibration audio corpus, a quantisation scheme for f32
    /// rows (i16 per dim at ~1e-3 resolution), and a fall-through to
    /// softmax compute on cache miss. Separate commit when we take it.
    #[allow(dead_code)]
    decoder_attn_cache:
        std::collections::HashMap<(usize, Vec<i16>), Vec<f32>>,
}

impl WhisperRotorEngine {
    /// Load from a standard whisper-tiny.en directory containing
    /// `model.safetensors`, `melfilters.bytes`, and `tokenizer.json`.
    ///
    /// **AVX-VNNI auto-enable**: if the CPU reports `avxvnni`, every Q/K/V/O
    /// + fc1/fc2 linear is re-encoded into the VPDPBUSD-using `AffineVnni`
    /// form at load time. INT8 weights stay the same; activations get
    /// per-frame quantised at inference. ~5-10 % wall saving on the encoder
    /// vs the default INT8+AVX2 path.
    pub fn load_from_dir(model_dir: &str) -> anyhow::Result<Self> {
        let mut model =
            crate::whisper_rotor::WhisperRotor::load(&format!("{model_dir}/model.safetensors"))?;
        // VNNI is an x86-only path; the macro itself only exists on x86. On other
        // targets (aarch64/Android) this compiles out and the portable path runs.
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avxvnni") {
            model.use_vnni();
        }
        Ok(Self {
            model,
            mel: crate::whisper_mel::WhisperMel::load(&format!("{model_dir}/melfilters.bytes"))?,
            bpe: crate::whisper_bpe::WhisperBpe::load(&format!("{model_dir}/tokenizer.json"))?,
            buf: Vec::new(),
            max_new_tokens: 224,
            encoder_cache: std::collections::HashMap::new(),
            transcript_cache: std::collections::HashMap::new(),
            decoder_attn_cache: std::collections::HashMap::new(),
        })
    }
}

/// Stable hash of an f32 PCM signal — keys the encoder HashMap cache.
/// f32 isn't `Hash`, so we feed the bit pattern of each sample to `DefaultHasher`.
/// Two identical signals hash identically; any per-sample difference produces a
/// different key. Length-prefixed so a shorter prefix doesn't collide with the
/// same content padded.
fn hash_signal(signal: &[f32]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (signal.len() as u64).hash(&mut h);
    for &s in signal {
        s.to_bits().hash(&mut h);
    }
    h.finish()
}

impl SttEngine for WhisperRotorEngine {
    fn push_audio(&mut self, samples: &[f32]) -> String {
        // Whisper needs the full utterance before encoding — no incremental
        // partials in this version. We buffer; finalize transcribes.
        self.buf.extend_from_slice(samples);
        String::new()
    }
    fn partial(&mut self) -> String {
        // Live partial: re-decode the growing buffer without consuming it, so the
        // mic loop can show an updating transcript while the user is still speaking.
        // Caches are intentionally not populated here — a partial fires on every
        // growth step, and the per-buffer encoder output is large; finalize re-decodes
        // the final buffer authoritatively. ~1 mel-frame minimum (1 600 samples).
        if self.buf.len() < 1_600 {
            return String::new();
        }
        let feats = self.mel.logmel(&self.buf);
        let enc = self.model.encode(&feats);
        self.model
            .transcribe_from_encoder(&enc, &self.bpe, self.max_new_tokens)
    }
    fn finalize(&mut self) -> String {
        if self.buf.len() < 1_600 {
            self.buf.clear();
            return String::new();
        }
        let signal = std::mem::take(&mut self.buf);
        let key = hash_signal(&signal);
        // 1) Full-transcript cache — same audio entirely → return stored String.
        if let Some(t) = self.transcript_cache.get(&key) {
            return t.clone();
        }
        // 2) Encoder cache — skip the ~600 ms encoder pass if we have the
        //    features (e.g., a sibling utterance shared a buffer somehow).
        let text = if let Some(enc) = self.encoder_cache.get(&key) {
            self.model
                .transcribe_from_encoder(enc, &self.bpe, self.max_new_tokens)
        } else {
            // Cold path: full pipeline + populate both caches.
            let feats = self.mel.logmel(&signal);
            let enc = self.model.encode(&feats);
            let t = self
                .model
                .transcribe_from_encoder(&enc, &self.bpe, self.max_new_tokens);
            self.encoder_cache.insert(key, enc);
            t
        };
        self.transcript_cache.insert(key, text.clone());
        text
    }
    fn reset(&mut self) {
        self.buf.clear();
    }
}

// ── parakeet frame-incremental streaming engine ──────────────────────────────

/// **Frame-incremental** parakeet engine. Uses the cache-aware encoder
/// substrate (`Parakeet::encode_chunked_post_sub`) + streaming TDT
/// (`tdt_step_streaming`) so partial transcripts surface as audio arrives,
/// not just at finalize.
///
/// Internal state per session:
///   - audio_buf: leftover f32 samples (< 1 mel-hop = 10 ms at 16 kHz)
///   - sub_cache: `SubsamplingCache` (mel buffer + emit cursor)
///   - enc_cache: `EncoderCache` (per-block K/V + conv caches)
///   - tdt_state: `TdtStreamingState` (h_stack, c_stack, last_token)
///   - transcript: tokens emitted so far, detokenised into a String
///
/// **Quality caveat.** The 110m / 600m parakeet models were trained with
/// full-attention encoding. Setting `att_context_left = usize::MAX` keeps
/// all history, which matches batch on the leftmost frames but the
/// rightmost frames in each chunk still see no future context — so each
/// chunk-final frame's encoder output drifts from the batch encode of the
/// same frame. The transcript is *recognisable but degraded* relative to
/// batch.  For a NeMo streaming-trained variant (EOU/Nemotron) the
/// substrate would match the model's training distribution and the
/// regression would disappear.
pub struct ParakeetStreamingEngine {
    model: std::sync::Arc<crate::parakeet::Parakeet>,
    vocab: crate::parakeet::ParakeetVocab,
    /// Raw audio buffered until we have enough for a mel hop.
    audio_buf: Vec<f32>,
    /// Streaming sub-state — mel buffer + emit cursor.
    sub_cache: crate::parakeet::SubsamplingCache,
    /// Per-block K/V + conv caches.
    enc_cache: crate::parakeet::EncoderCache,
    /// LSTM state + cross-chunk decode cursor.
    tdt_state: crate::parakeet::TdtStreamingState,
    /// Post-subsampling frames held back at the encoder input so their right
    /// context (next chunk's frames) is available. Carries `att_context_right`
    /// post-sub frames per call. At finalize they're flushed with whatever
    /// right context is available (i.e., none beyond the utterance).
    pending_post_sub: Vec<Vec<f32>>,
    /// Detokenised transcript so far.
    transcript: String,
}

impl ParakeetStreamingEngine {
    /// Auto-detecting load — the checkpoint self-describes its architecture
    /// (110m / 600m-v2 / 600m-v3 / rnnt-0.6b) via `ParakeetConfig::detect`, so
    /// the host (FFI/JNI) passes only a directory, no variant flag. Full
    /// left context, no right look-ahead — the on-device defaults.
    pub fn load_from_dir(model_dir: &str) -> anyhow::Result<Self> {
        let model = std::sync::Arc::new(crate::parakeet::Parakeet::load_auto(&format!(
            "{model_dir}/model.safetensors"
        ))?);
        let vocab = crate::parakeet::ParakeetVocab::load(&format!("{model_dir}/vocab.txt"))?;
        Ok(Self::from_model(model, vocab, usize::MAX, 0))
    }

    pub fn load_from_dir_with_config(
        model_dir: &str,
        cfg: crate::parakeet::ParakeetConfig,
    ) -> anyhow::Result<Self> {
        Self::load_from_dir_with_context(model_dir, cfg, usize::MAX, 0)
    }

    /// Load with explicit attention context bounds.
    /// - `att_left = usize::MAX` keeps all history (default; matches batch on
    ///   the leftmost chunk).
    /// - `att_right > 0` allows queries to attend `att_right` post-subsampling
    ///   frames into the future, at the cost of `att_right * 80 ms` additional
    ///   latency (post-subsampling frame rate is 12.5 Hz). NeMo's Nemotron
    ///   streaming presets use 0 (80 ms latency), 1 (160 ms), 13 (1120 ms).
    pub fn load_from_dir_with_context(
        model_dir: &str,
        cfg: crate::parakeet::ParakeetConfig,
        att_left: usize,
        att_right: usize,
    ) -> anyhow::Result<Self> {
        let model = std::sync::Arc::new(crate::parakeet::Parakeet::load_with_config(
            &format!("{model_dir}/model.safetensors"),
            cfg,
        )?);
        let vocab = crate::parakeet::ParakeetVocab::load(&format!("{model_dir}/vocab.txt"))?;
        Ok(Self::from_model(model, vocab, att_left, att_right))
    }

    /// Assemble the streaming engine around an already-loaded model + vocab.
    /// Shared by the auto-detecting and explicit-config loaders.
    fn from_model(
        model: std::sync::Arc<crate::parakeet::Parakeet>,
        vocab: crate::parakeet::ParakeetVocab,
        att_left: usize,
        att_right: usize,
    ) -> Self {
        let enc_cache = crate::parakeet::EncoderCache::new(&model.cfg, att_left, att_right);
        let tdt_state = crate::parakeet::TdtStreamingState::new(&model.cfg);
        Self {
            model,
            vocab,
            audio_buf: Vec::new(),
            sub_cache: crate::parakeet::SubsamplingCache::new(),
            enc_cache,
            tdt_state,
            pending_post_sub: Vec::new(),
            transcript: String::new(),
        }
    }

    /// Append a chunk of new post-subsampling encoder frames to the cache,
    /// re-using `tdt_joint.enc_proj` once per chunk, then run streaming TDT.
    /// Returns the newly-detokenised text suffix (delta from prior call).
    ///
    /// **Right-context look-ahead.** With `att_context_right = R > 0`, we
    /// hold back the last `R` post-sub frames per chunk so the *next* chunk
    /// can provide their right context inside the same encoder call. Trade
    /// `R × 80 ms` of additional latency for actual quality improvement —
    /// queries at the chunk boundary see real future K/V instead of zero.
    /// At `is_final = true`, the held-back frames are flushed (their right
    /// context is whatever frames are still available — zero by default).
    fn process_post_sub(&mut self, new_post_sub: &[Vec<f32>], is_final: bool) -> String {
        // Combine prior-call held-back frames with the new chunk; defer the
        // last `att_right` frames (unless this is the final flush).
        let mut combined: Vec<Vec<f32>> =
            std::mem::take(&mut self.pending_post_sub);
        combined.extend_from_slice(new_post_sub);
        let att_right = self.enc_cache.att_context_right;
        let (process_now, defer) = if is_final || att_right == 0 {
            (combined, Vec::new())
        } else if combined.len() > att_right {
            let split = combined.len() - att_right;
            let now = combined[..split].to_vec();
            let later = combined[split..].to_vec();
            (now, later)
        } else {
            // Not enough frames yet to safely process any — defer everything.
            (Vec::new(), combined)
        };
        self.pending_post_sub = defer;
        if process_now.is_empty() && !is_final {
            return String::new();
        }
        if !process_now.is_empty() {
            // Run the cache-aware Conformer encoder on the new post-sub
            // frames; updates `self.enc_cache` in place.
            let new_enc = self
                .model
                .encode_chunked_post_sub(&process_now, &mut self.enc_cache);
            // Project to the joint network's encoder dim once per chunk.
            let enc_proj = self.model.tdt_joint.enc_proj.apply(&new_enc);
            // Streaming TDT decode over the new encoder-projected frames.
            let new_tokens = crate::parakeet::tdt_step_streaming(
                &self.model,
                &enc_proj,
                &mut self.tdt_state,
                is_final,
            );
            // Detokenise the new tokens against the existing transcript so we
            // get the correct space handling at the join. `decode` re-runs
            // the whole sequence; for very long sessions we'd cache piece
            // state — for now the cost is negligible at single-utterance
            // lengths.
            if !new_tokens.is_empty() {
                let extended_text = {
                    let mut combined: Vec<u32> = Vec::with_capacity(new_tokens.len());
                    combined.extend(new_tokens.iter().copied());
                    self.vocab.decode(&combined)
                };
                // Append; the streaming TDT doesn't repeat tokens it already
                // emitted, so simple concat with a space when the prior
                // transcript doesn't end in whitespace works for SentencePiece.
                if !self.transcript.is_empty()
                    && !self.transcript.ends_with(' ')
                    && extended_text.starts_with(|c: char| !c.is_whitespace())
                {
                    self.transcript.push(' ');
                }
                self.transcript.push_str(&extended_text);
                return extended_text;
            }
        }
        String::new()
    }
}

impl SttEngine for ParakeetStreamingEngine {
    fn push_audio(&mut self, samples: &[f32]) -> String {
        self.audio_buf.extend_from_slice(samples);
        // Need at least one mel-hop (160 samples @ 16 kHz = 10 ms) plus the
        // n_fft window context (400 samples) to make any new mel frames.
        // Compute mel for the buffered audio; the mel front-end is
        // deterministic so we re-run it on the whole audio buffer to keep
        // window-boundary effects identical to the batch path.
        const MIN_AUDIO_FOR_MEL: usize = 16_000 / 4; // 250 ms
        if self.audio_buf.len() < MIN_AUDIO_FOR_MEL {
            return self.transcript.clone();
        }
        // Compute mel on the current audio buffer. We use the streaming
        // SubsamplingCache to track how many post-subsampling frames we've
        // already pushed through the encoder.
        let mel = crate::parakeet::parakeet_logmel_n(&self.audio_buf, self.model.cfg.n_mels);
        // The subsampling cache appends `mel` and emits any new post-sub
        // frames whose left context is stable.
        // To avoid double-appending mel frames, we drain the audio buffer
        // and re-feed only the new mel rows since the prior emit. The
        // simplest correct approach: each call replaces the mel_buffer in
        // the SubsamplingCache with the full mel from the latest audio,
        // then emits the delta.
        let total_mel_before = self.sub_cache.mel_buffer.len();
        let new_mel = if mel.len() > total_mel_before {
            mel[total_mel_before..].to_vec()
        } else {
            Vec::new()
        };
        let new_post_sub = self.sub_cache.subsample_new(&self.model, &new_mel);
        self.process_post_sub(&new_post_sub, false);
        self.transcript.clone()
    }

    fn finalize(&mut self) -> String {
        // Flush any remaining mel + post-sub frames + force the TDT to emit
        // its tail.
        if !self.audio_buf.is_empty() {
            let mel = crate::parakeet::parakeet_logmel_n(&self.audio_buf, self.model.cfg.n_mels);
            let total_mel_before = self.sub_cache.mel_buffer.len();
            let new_mel = if mel.len() > total_mel_before {
                mel[total_mel_before..].to_vec()
            } else {
                Vec::new()
            };
            let new_post_sub = self.sub_cache.subsample_new(&self.model, &new_mel);
            let _ = self.process_post_sub(&new_post_sub, false);
        }
        let tail = self.sub_cache.flush(&self.model);
        let _ = self.process_post_sub(&tail, true);
        let out = self.transcript.clone();
        // Reset for next utterance — preserve the configured att_left/att_right.
        let att_left = self.enc_cache.att_context_left;
        let att_right = self.enc_cache.att_context_right;
        self.audio_buf.clear();
        self.sub_cache.reset();
        self.enc_cache =
            crate::parakeet::EncoderCache::new(&self.model.cfg, att_left, att_right);
        self.tdt_state = crate::parakeet::TdtStreamingState::new(&self.model.cfg);
        self.pending_post_sub.clear();
        self.transcript.clear();
        out
    }

    fn reset(&mut self) {
        let att_left = self.enc_cache.att_context_left;
        let att_right = self.enc_cache.att_context_right;
        self.audio_buf.clear();
        self.sub_cache.reset();
        self.enc_cache =
            crate::parakeet::EncoderCache::new(&self.model.cfg, att_left, att_right);
        self.tdt_state = crate::parakeet::TdtStreamingState::new(&self.model.cfg);
        self.pending_post_sub.clear();
        self.transcript.clear();
    }
}

// ── parakeet TDT-CTC-110M (CTC path) behind the SttEngine trait ─────────────

/// Which parakeet decoder head to use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParakeetDecoder {
    /// TDT (token-and-duration transducer) — prediction LSTM + joint network.
    /// Higher quality (fixes CTC's double-emit artifacts; cleaner casing/punct);
    /// ~130 ms decode overhead on the 11 s JFK clip.
    Tdt,
    /// CTC greedy — single argmax + collapse. Cheaper but lower quality
    /// (e.g. CTC emits "askk" where TDT emits "ask" on JFK).
    Ctc,
}

/// NVIDIA's parakeet on the same INT8+AVX-VNNI+Rayon substrate as
/// `WhisperRotorEngine`. Default decoder is the TDT head (prediction LSTM +
/// joint network + duration-aware emit); the CTC head is available via
/// `with_decoder(ParakeetDecoder::Ctc)`. Default config is the 110m
/// (`ParakeetConfig::TDT_CTC_110M`); 600m variants are available via
/// `load_from_dir_with_config`.
///
/// **Streaming model.** Like `WhisperRotorEngine`, `push_audio` accumulates
/// samples; `finalize` runs the full pipeline. This satisfies the
/// `SttEngine` streaming interface (works with `--mic` and `--stream-bench`),
/// but it is **utterance-at-a-time, not frame-incremental**. The default
/// FastConformer attends across the whole sequence inside each block, and
/// the 110m / 600m TDT models were trained that way — so cache-aware
/// chunked attention would degrade quality on these weights.
///
/// For true frame-incremental streaming, NeMo provides streaming-trained
/// FastConformer variants (EOU, Nemotron) — see `docs/STREAMING.md`. The
/// substrate (per-block KV cache, conv-module cache, subsampling cache) is
/// not yet implemented here; this is the next streaming milestone.
pub struct ParakeetEngine {
    model: crate::parakeet::Parakeet,
    vocab: crate::parakeet::ParakeetVocab,
    buf: Vec<f32>,
    decoder: ParakeetDecoder,
}

impl ParakeetEngine {
    /// Load from a directory containing `model.safetensors` and `vocab.txt`.
    /// Defaults assume `models/parakeet-tdt-ctc-110m/`. AVX-VNNI re-encoding
    /// happens inside the loader for every INT8 affine; no second `use_vnni`
    /// pass needed. Default decoder is TDT, default config is `TDT_CTC_110M`.
    pub fn load_from_dir(model_dir: &str) -> anyhow::Result<Self> {
        Self::load_from_dir_with_config(
            model_dir,
            crate::parakeet::ParakeetConfig::TDT_CTC_110M,
        )
    }

    /// Load with an explicit parakeet config (110m vs 0.6b vs custom).
    /// All loaders validate every tensor shape against the config; a mismatch
    /// surfaces as a typed error rather than a silent wrong-model load.
    pub fn load_from_dir_with_config(
        model_dir: &str,
        cfg: crate::parakeet::ParakeetConfig,
    ) -> anyhow::Result<Self> {
        let model = crate::parakeet::Parakeet::load_with_config(
            &format!("{model_dir}/model.safetensors"),
            cfg,
        )?;
        let vocab = crate::parakeet::ParakeetVocab::load(&format!("{model_dir}/vocab.txt"))?;
        Ok(Self {
            model,
            vocab,
            buf: Vec::new(),
            decoder: ParakeetDecoder::Tdt,
        })
    }

    /// Swap the decoder head. Both share the same encoder.
    pub fn with_decoder(mut self, decoder: ParakeetDecoder) -> Self {
        self.decoder = decoder;
        self
    }
}

impl SttEngine for ParakeetEngine {
    fn push_audio(&mut self, samples: &[f32]) -> String {
        // Parakeet (batch) needs the full utterance before encoding — no per-chunk
        // incremental partials here. Buffer; `partial()` re-decodes for the live view,
        // `finalize` transcribes. (True frame-incremental streaming is the separate
        // `ParakeetStreamingEngine`, via `--parakeet-streaming`.)
        self.buf.extend_from_slice(samples);
        String::new()
    }
    fn partial(&mut self) -> String {
        // Live re-decode for the mic loop: encode the buffered audio non-destructively.
        // Parakeet is fast (RTF ~0.05), so re-decoding the growing buffer ~every 0.7 s feels
        // live; `finalize` still produces the authoritative text. <~0.1 s → too few frames.
        if self.buf.len() < 1_600 {
            return String::new();
        }
        let mel = crate::parakeet::parakeet_logmel_n(&self.buf, self.model.cfg.n_mels);
        let enc = self.model.encode(&mel);
        match self.decoder {
            ParakeetDecoder::Tdt => {
                let tokens = crate::parakeet::tdt_greedy_decode(&self.model, &enc);
                self.vocab.decode(&tokens)
            }
            ParakeetDecoder::Ctc => {
                let Some(ctc) = self.model.ctc.as_ref() else {
                    return String::new();
                };
                let logits = ctc.proj.apply(&enc);
                let tokens =
                    crate::parakeet::ctc_greedy_decode(&logits, self.model.cfg.blank_id);
                self.vocab.decode(&tokens)
            }
        }
    }
    fn finalize(&mut self) -> String {
        // Under ~0.1 s of audio → not enough mel frames after 8× downsample
        // (138 enc frames for 11 s JFK; below this it's all blank).
        if self.buf.len() < 1_600 {
            self.buf.clear();
            return String::new();
        }
        let profile = std::env::var("VOCALIZE_PROFILE").as_deref() == Ok("1");
        let signal = std::mem::take(&mut self.buf);

        let t = std::time::Instant::now();
        let mel = crate::parakeet::parakeet_logmel_n(&signal, self.model.cfg.n_mels);
        let dt_mel = t.elapsed();

        let t = std::time::Instant::now();
        let enc = self.model.encode(&mel);
        let dt_enc = t.elapsed();

        let t = std::time::Instant::now();
        let (text, dec_label) = match self.decoder {
            ParakeetDecoder::Tdt => {
                let tokens = crate::parakeet::tdt_greedy_decode(&self.model, &enc);
                (self.vocab.decode(&tokens), "tdt")
            }
            ParakeetDecoder::Ctc => {
                let ctc = self
                    .model
                    .ctc
                    .as_ref()
                    .expect("ParakeetDecoder::Ctc selected on a config without a CTC head");
                let logits = ctc.proj.apply(&enc);
                let tokens = crate::parakeet::ctc_greedy_decode(&logits, self.model.cfg.blank_id);
                (self.vocab.decode(&tokens), "ctc")
            }
        };
        let dt_dec = t.elapsed();

        if profile {
            let total = dt_mel + dt_enc + dt_dec;
            let pct = |x: std::time::Duration| {
                100.0 * x.as_secs_f32() / total.as_secs_f32().max(1e-9)
            };
            eprintln!(
                "    [finalize stages] mel {:>6.1} ms ({:>4.1}%) · encoder {:>6.1} ms ({:>4.1}%) · {} {:>6.1} ms ({:>4.1}%)",
                dt_mel.as_secs_f32() * 1e3, pct(dt_mel),
                dt_enc.as_secs_f32() * 1e3, pct(dt_enc),
                dec_label,
                dt_dec.as_secs_f32() * 1e3, pct(dt_dec),
            );
        }
        text
    }
    fn reset(&mut self) {
        self.buf.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio;

    #[test]
    fn streaming_equals_batch_text() {
        // Same (seeded) weights: streaming chunk-by-chunk must produce the same text as
        // the whole-buffer batch decode — the runtime's correctness contract.
        let signal = audio::test_signal(1.0);
        let mut be = AcousticEngine::new();
        be.push_audio(&signal);
        let batch = be.finalize();

        let mut se = SsmStreamingEngine::new();
        for chunk in signal.chunks(1600) {
            se.push_audio(chunk);
        }
        let streamed = se.finalize();
        assert_eq!(batch, streamed, "streaming text != batch text");
    }

    #[test]
    fn streaming_is_chunk_size_invariant() {
        let signal = audio::test_signal(0.7);
        let run = |csz: usize| {
            let mut e = SsmStreamingEngine::new();
            for c in signal.chunks(csz) {
                e.push_audio(c);
            }
            e.finalize()
        };
        assert_eq!(run(1600), run(317), "decode changed with chunk size");
    }
}
