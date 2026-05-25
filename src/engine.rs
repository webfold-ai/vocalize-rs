//! Speech-to-text engine interface and implementations.

use crate::decode::idx_to_char;
use crate::dsp::MelFrontend;
use crate::model::{ctc_greedy_decode, AcousticModel, Config, StreamState};
use crate::whisper::Whisper;
use std::path::Path;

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
        let feats = self.fe.logmel(&self.buf);
        let logits = self.model.forward(&feats);
        let text = ctc_greedy_decode(&logits);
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

/// Real transcription: buffers audio, runs Whisper (tiny.en, pure-Rust Candle) on
/// finalize. Whisper is windowed (≤30 s), so there is no cheap per-chunk partial;
/// `push_audio` just accumulates and `finalize` decodes the whole utterance.
pub struct WhisperEngine {
    model: Whisper,
    buf: Vec<f32>,
}

impl WhisperEngine {
    pub fn load(dir: impl AsRef<Path>) -> anyhow::Result<Self> {
        Ok(Self {
            model: Whisper::load(dir)?,
            buf: Vec::new(),
        })
    }
}

impl SttEngine for WhisperEngine {
    fn push_audio(&mut self, samples: &[f32]) -> String {
        self.buf.extend_from_slice(samples);
        String::new()
    }
    fn finalize(&mut self) -> String {
        let text = match self.model.transcribe(&self.buf) {
            Ok(t) => t,
            Err(e) => format!("[transcribe error: {e}]"),
        };
        self.buf.clear();
        text
    }
    fn reset(&mut self) {
        self.buf.clear();
    }
}
