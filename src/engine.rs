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
}

impl WhisperRotorEngine {
    /// Load from a standard whisper-tiny.en directory containing
    /// `model.safetensors`, `melfilters.bytes`, and `tokenizer.json`.
    pub fn load_from_dir(model_dir: &str) -> anyhow::Result<Self> {
        Ok(Self {
            model: crate::whisper_rotor::WhisperRotor::load(&format!("{model_dir}/model.safetensors"))?,
            mel: crate::whisper_mel::WhisperMel::load(&format!("{model_dir}/melfilters.bytes"))?,
            bpe: crate::whisper_bpe::WhisperBpe::load(&format!("{model_dir}/tokenizer.json"))?,
            buf: Vec::new(),
            max_new_tokens: 224,
        })
    }
}

impl SttEngine for WhisperRotorEngine {
    fn push_audio(&mut self, samples: &[f32]) -> String {
        // Whisper needs the full utterance before encoding — no incremental
        // partials in this version. We buffer; finalize transcribes.
        self.buf.extend_from_slice(samples);
        String::new()
    }
    fn finalize(&mut self) -> String {
        if self.buf.len() < 1_600 {
            self.buf.clear();
            return String::new();
        }
        let signal = std::mem::take(&mut self.buf);
        self.model.transcribe(&signal, &self.mel, &self.bpe, self.max_new_tokens)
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
