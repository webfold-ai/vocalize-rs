//! Speech-to-text engine interface and implementations.

use crate::dsp::MelFrontend;
use crate::model::{ctc_greedy_decode, AcousticModel, Config};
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

    /// Load a trained checkpoint (`bin/train --save` safetensors).
    pub fn load(path: &str) -> anyhow::Result<Self> {
        Ok(Self {
            fe: MelFrontend::new_16k(),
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
