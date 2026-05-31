//! Whisper-correct log-mel feature extractor.
//!
//! Whisper's mel pipeline differs from the legacy `MelFrontend` (HTK triangular
//! filters + natural log + per-feature CMVN) in three ways that matter for
//! accuracy:
//!
//!  1. **Custom filterbank.** Whisper ships a 80×201 f32 filter matrix in
//!     `melfilters.bytes` (Slaney-scaled mel bins, not HTK).  Triangular shape
//!     and centre frequencies differ from the textbook formula.  Loading this
//!     verbatim is non-negotiable: feeding the model HTK features is feeding
//!     it the wrong input distribution → garbage logits even from a perfect
//!     decoder.
//!
//!  2. **log10 with global-max floor.** Whisper computes `log10(max(spec, 1e-10))`,
//!     then `log_spec = max(log_spec, log_spec.max() - 8.0)` (an 8-decade
//!     dynamic-range clip referenced to the utterance's loudest bin), then
//!     `(log_spec + 4) / 4` to push values roughly into `[-1, +1]`.  Our existing
//!     dsp uses natural-log + CMVN — same shape, different scale.
//!
//!  3. **Always 30 s of audio.** Whisper's encoder was trained on
//!     length-3000-frame mel spectrograms; the positional embedding goes to
//!     index 1499 even for a 2-second clip (audio is padded with zeros to
//!     480 000 samples first).  Feeding the encoder T<1500 features uses only
//!     a prefix of the learned positional embedding — usable, but not the
//!     training distribution. `pad_or_trim_30s` enforces it.
//!
//! Outputs **[T=3000, 80]** mel rows — the encoder input shape.  Mel feature
//! values land in `~[-1, +1]` after whisper's normalisation.

use anyhow::{anyhow, Context, Result};
use realfft::num_complex::Complex;
use realfft::RealFftPlanner;

const N_FFT: usize = 400;
const HOP: usize = 160;
const N_MELS: usize = 80;
const N_BINS: usize = N_FFT / 2 + 1; // 201
const N_SAMPLES_30S: usize = 480_000; // 30 s × 16 kHz

pub struct WhisperMel {
    /// 80×201 filterbank (row-major), loaded from `melfilters.bytes`.
    fb: Vec<f32>,
    /// Periodic Hann window length N_FFT (PyTorch default).
    window: Vec<f32>,
}

impl WhisperMel {
    /// Load the whisper filterbank from a `melfilters.bytes` file (raw f32 LE,
    /// `[80, 201]` row-major). Construct the window once.
    pub fn load(filters_path: &str) -> Result<Self> {
        let bytes = std::fs::read(filters_path)
            .with_context(|| format!("read {filters_path}"))?;
        let expected = N_MELS * N_BINS * 4;
        if bytes.len() != expected {
            return Err(anyhow!(
                "{filters_path}: expected {expected} bytes (80×201 f32), got {}",
                bytes.len()
            ));
        }
        let fb: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        Ok(Self {
            fb,
            window: periodic_hann(N_FFT),
        })
    }

    /// Convenience: load using the standard layout `<dir>/melfilters.bytes`.
    pub fn load_for_model_dir(model_dir: &str) -> Result<Self> {
        Self::load(&format!("{model_dir}/melfilters.bytes"))
    }

    /// Pad or trim a 16 kHz mono signal to exactly 30 s (480 000 samples).
    /// Trim by truncation; pad with zeros (whisper's reference impl).
    pub fn pad_or_trim_30s(signal: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; N_SAMPLES_30S];
        let n = signal.len().min(N_SAMPLES_30S);
        out[..n].copy_from_slice(&signal[..n]);
        out
    }

    /// Compute the whisper log-mel spectrogram for 16 kHz mono input.
    /// The signal is padded/trimmed to 30 s first, so the output is always
    /// **`[3000, 80]`** — the encoder's training shape.
    pub fn logmel(&self, signal: &[f32]) -> Vec<Vec<f32>> {
        let padded_30s = Self::pad_or_trim_30s(signal);

        // Reflective pre/post pad by N_FFT/2 (PyTorch torch.stft center=True default).
        // The reflection is symmetric: x[-i] = x[i] (whisper uses 'reflect' mode).
        let pad = N_FFT / 2; // 200
        let mut padded = Vec::with_capacity(padded_30s.len() + 2 * pad);
        for i in 0..pad {
            padded.push(padded_30s[pad - i]);
        }
        padded.extend_from_slice(&padded_30s);
        for i in 0..pad {
            // Reflect at the right edge: mirror around the last sample.
            let src = padded_30s.len().saturating_sub(2 + i);
            padded.push(padded_30s[src]);
        }

        // STFT.
        let mut planner = RealFftPlanner::<f32>::new();
        let r2c = planner.plan_fft_forward(N_FFT);
        let mut inbuf: Vec<f32> = r2c.make_input_vec();
        let mut spec: Vec<Complex<f32>> = r2c.make_output_vec();

        // Frame count: whisper drops the last frame (`stft[..., :-1]`), giving
        // exactly 3000 frames for 30 s of input.
        let total_frames = (padded.len() - N_FFT) / HOP + 1;
        let n_frames = total_frames - 1;

        let mut mel = Vec::with_capacity(n_frames);
        for f in 0..n_frames {
            let start = f * HOP;
            for i in 0..N_FFT {
                inbuf[i] = padded[start + i] * self.window[i];
            }
            r2c.process(&mut inbuf, &mut spec).expect("rfft");

            // Magnitude SQUARED — whisper applies the filterbank to |X|².
            // (`mag2[b] = re² + im²`, then `mel[m] = Σ_b fb[m][b] * mag2[b]`.)
            let mut frame = vec![0.0f32; N_MELS];
            for m in 0..N_MELS {
                let row = &self.fb[m * N_BINS..(m + 1) * N_BINS];
                let mut s = 0.0f32;
                for b in 0..N_BINS {
                    let c = spec[b];
                    s += row[b] * (c.re * c.re + c.im * c.im);
                }
                frame[m] = s;
            }
            mel.push(frame);
        }

        // log10(max(x, 1e-10)).
        for row in mel.iter_mut() {
            for v in row.iter_mut() {
                *v = v.max(1e-10).log10();
            }
        }

        // log_spec.max() across the WHOLE spectrogram, then clamp from below at
        // (max − 8) so the dynamic range is 8 decades.  This is the per-utterance
        // loudness-floor that makes the model's input scale-invariant.
        let mut gmax = f32::NEG_INFINITY;
        for row in &mel {
            for &v in row {
                if v > gmax {
                    gmax = v;
                }
            }
        }
        let floor = gmax - 8.0;

        // Apply floor, then `(log_spec + 4) / 4`.
        for row in mel.iter_mut() {
            for v in row.iter_mut() {
                let clamped = v.max(floor);
                *v = (clamped + 4.0) / 4.0;
            }
        }
        mel
    }
}

/// PyTorch's `torch.hann_window(N, periodic=True)`: `w[i] = sin²(π·i/N)` for
/// `i ∈ [0, N)`.  This is the convention whisper uses.
fn periodic_hann(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let theta = std::f32::consts::PI * i as f32 / n as f32;
            let s = theta.sin();
            s * s
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shape_always_3000_x_80_for_any_input() {
        let path = "models/whisper-tiny.en/melfilters.bytes";
        if !std::path::Path::new(path).exists() {
            eprintln!("skipped: {path} not present");
            return;
        }
        let mel = WhisperMel::load(path).unwrap();
        for &len_s in &[0.5_f32, 1.0, 5.0, 11.0, 30.0] {
            let n = (16_000.0 * len_s) as usize;
            let signal: Vec<f32> = (0..n)
                .map(|i| 0.1 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16_000.0).sin())
                .collect();
            let m = mel.logmel(&signal);
            assert_eq!(m.len(), 3000, "T should be exactly 3000 (any input length)");
            assert_eq!(m[0].len(), 80, "mel dim must be 80");
            // Values should land roughly in [-1, +1] after whisper's normalisation
            // (the (x+4)/4 transform of log10 with 8-decade dynamic range).
            for row in &m {
                for &v in row {
                    assert!(v.is_finite(), "non-finite mel value");
                    assert!(v >= -2.0 && v <= 2.0, "out-of-range mel value {v}");
                }
            }
        }
    }

    /// Sanity stats on a real audio file: load JFK, compute mel, print
    /// dynamic range, post-norm mean/std.  No assertion on text — just confirms
    /// the values look like a whisper-normalised spectrogram.
    #[test]
    fn jfk_mel_stats_reasonable() {
        let mel_path = "models/whisper-tiny.en/melfilters.bytes";
        let wav_path = "samples/jfk.wav";
        if !std::path::Path::new(mel_path).exists() || !std::path::Path::new(wav_path).exists() {
            eprintln!("skipped: missing assets");
            return;
        }
        let mel = WhisperMel::load(mel_path).unwrap();
        let wav = crate::audio::read_audio_16k_mono(wav_path).unwrap();
        let m = mel.logmel(&wav);
        assert_eq!(m.len(), 3000);
        // Average over the first 1100 frames (~11 s, the JFK clip's actual length).
        let n_real = 1100;
        let mut sum = 0.0f64;
        let mut sum2 = 0.0f64;
        let mut count = 0usize;
        let mut mn = f32::INFINITY;
        let mut mx = f32::NEG_INFINITY;
        for row in &m[..n_real] {
            for &v in row {
                sum += v as f64;
                sum2 += (v * v) as f64;
                if v < mn {
                    mn = v;
                }
                if v > mx {
                    mx = v;
                }
                count += 1;
            }
        }
        let mean = sum / count as f64;
        let var = sum2 / count as f64 - mean * mean;
        eprintln!(
            "jfk first-11s mel stats: min {:.3} · max {:.3} · mean {:.3} · std {:.3}",
            mn,
            mx,
            mean,
            var.max(0.0).sqrt()
        );
    }
}
