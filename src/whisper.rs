//! Real Whisper (tiny.en) inference in **pure Rust** via Candle.
//!
//! Loads a local model directory (config.json, tokenizer.json, model.safetensors,
//! melfilters.bytes) and transcribes 16 kHz mono PCM on CPU. English-only, greedy,
//! no timestamps — the lean path to *actual* transcription. The full encoder/decoder
//! math runs in Candle's Rust kernels; nothing here touches Python or C++.
//!
//! Ported from the upstream candle whisper example, stripped to the tiny.en case
//! (no language detection, no timestamp rules, no temperature fallback).

use anyhow::{anyhow, Context, Result};
use candle_core::{Device, IndexOp, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::whisper::{self as m, audio, Config};
use std::path::Path;
use tokenizers::Tokenizer;

pub struct Whisper {
    model: m::model::Whisper,
    tokenizer: Tokenizer,
    mel_filters: Vec<f32>,
    device: Device,
    suppress: Tensor, // [vocab] additive mask: -inf on suppressed ids, 0 otherwise
    sot: u32,
    transcribe: u32,
    eot: u32,
    no_timestamps: u32,
    num_mel_bins: usize,
    max_target_positions: usize,
}

impl Whisper {
    /// Load tiny.en from `dir`. CPU, f32.
    pub fn load(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();
        let device = Device::Cpu;

        let config: Config = serde_json::from_str(
            &std::fs::read_to_string(dir.join("config.json")).context("read config.json")?,
        )
        .context("parse config.json")?;

        let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json"))
            .map_err(|e| anyhow!("load tokenizer: {e}"))?;

        // mel filterbank: flat little-endian f32, [n_mels x (n_fft/2 + 1)].
        let mel_bytes =
            std::fs::read(dir.join("melfilters.bytes")).context("read melfilters.bytes")?;
        if mel_bytes.len() % 4 != 0 {
            return Err(anyhow!("melfilters.bytes not a multiple of 4 bytes"));
        }
        let mel_filters: Vec<f32> = mel_bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();

        // Pull out the scalars we need before `config` is moved into the model.
        let num_mel_bins = config.num_mel_bins;
        let max_target_positions = config.max_target_positions;
        let vocab_size = config.vocab_size as u32;
        let suppress: Vec<f32> = (0..vocab_size)
            .map(|i| {
                if config.suppress_tokens.contains(&i) {
                    f32::NEG_INFINITY
                } else {
                    0.0
                }
            })
            .collect();
        let suppress = Tensor::new(suppress.as_slice(), &device)?;

        let tok = |t: &str| -> Result<u32> {
            tokenizer
                .token_to_id(t)
                .ok_or_else(|| anyhow!("tokenizer missing token {t}"))
        };
        let sot = tok(m::SOT_TOKEN)?;
        let transcribe = tok(m::TRANSCRIBE_TOKEN)?;
        let eot = tok(m::EOT_TOKEN)?;
        let no_timestamps = tok(m::NO_TIMESTAMPS_TOKEN)?;

        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(&[dir.join("model.safetensors")], m::DTYPE, &device)?
        };
        let model = m::model::Whisper::load(&vb, config)?;

        Ok(Self {
            model,
            tokenizer,
            mel_filters,
            device,
            suppress,
            sot,
            transcribe,
            eot,
            no_timestamps,
            num_mel_bins,
            max_target_positions,
        })
    }

    /// Transcribe 16 kHz mono PCM. Splits into ≤30 s windows and greedy-decodes each.
    pub fn transcribe(&mut self, pcm: &[f32]) -> Result<String> {
        let mel = audio::pcm_to_mel(&self.model.config, pcm, &self.mel_filters);
        let frames = mel.len() / self.num_mel_bins;
        let mel = Tensor::from_vec(mel, (1, self.num_mel_bins, frames), &self.device)?;

        let mut out = String::new();
        let mut seek = 0usize;
        while seek < frames {
            let seg_len = (frames - seek).min(m::N_FRAMES);
            let seg = mel.narrow(2, seek, seg_len)?;
            let text = self.decode_segment(&seg)?;
            let text = text.trim();
            if !text.is_empty() {
                if !out.is_empty() {
                    out.push(' ');
                }
                out.push_str(text);
            }
            seek += seg_len;
        }
        Ok(out)
    }

    /// Greedy-decode one ≤30 s mel segment into text.
    fn decode_segment(&mut self, mel: &Tensor) -> Result<String> {
        let audio_features = self.model.encoder.forward(mel, true)?;
        let sample_len = self.max_target_positions / 2;
        let mut tokens = vec![self.sot, self.transcribe, self.no_timestamps];

        for i in 0..sample_len {
            let tokens_t = Tensor::new(tokens.as_slice(), &self.device)?.unsqueeze(0)?;
            let ys = self.model.decoder.forward(&tokens_t, &audio_features, i == 0)?;
            let (_, seq_len, _) = ys.dims3()?;
            // logits for the last position only
            let logits = self
                .model
                .decoder
                .final_linear(&ys.i((..1, seq_len - 1..))?)?
                .i(0)?
                .i(0)?;
            let logits = logits.broadcast_add(&self.suppress)?;
            let v: Vec<f32> = logits.to_vec1()?;
            let next = v
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .map(|(idx, _)| idx as u32)
                .ok_or_else(|| anyhow!("empty logits"))?;
            tokens.push(next);
            if next == self.eot || tokens.len() > self.max_target_positions {
                break;
            }
        }

        // skip_special_tokens=true strips sot/transcribe/no_timestamps/eot.
        self.tokenizer
            .decode(&tokens, true)
            .map_err(|e| anyhow!("token decode: {e}"))
    }
}
