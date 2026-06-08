//! Matmul-free DSP frontend: framing → Hann window → real FFT → mel filterbank →
//! log → DCT-II → MFCC. Standard speech features, ~no big matmul, fast on CPU.

use realfft::num_complex::Complex;
use realfft::RealFftPlanner;

pub struct MelFrontend {
    pub sample_rate: f32,
    pub frame_len: usize, // samples per analysis frame (25 ms)
    pub hop_len: usize,   // step between frames (10 ms)
    pub n_fft: usize,
    pub n_mels: usize,
    pub n_mfcc: usize,
    window: Vec<f32>,
    mel_fb: Vec<Vec<f32>>, // n_mels x (n_fft/2 + 1)
    /// Optional global CMVN: per-channel (mean, inv_std). When set, `logmel` returns
    /// `(logmel - mean) * inv_std` so train and (streaming) inference see identically
    /// normalized features. Fixed global stats keep per-frame streaming consistent.
    cmvn: Option<(Vec<f32>, Vec<f32>)>,
}

impl MelFrontend {
    /// 16 kHz mono, 25 ms / 10 ms frames, 40 mel bins, 13 MFCCs.
    pub fn new_16k() -> Self {
        Self::new_16k_mels(40)
    }

    /// Like [`Self::new_16k`] but with a chosen mel-bin count. The conv-subsampling
    /// acoustic model uses 80 (Whisper-style spectral resolution); the legacy 40-mel
    /// checkpoints keep loading via [`Self::new_16k`]. Frame/hop/FFT are unchanged so the
    /// only thing that varies is filterbank resolution.
    pub fn new_16k_mels(n_mels: usize) -> Self {
        let sample_rate = 16_000.0;
        let frame_len = 400;
        let hop_len = 160;
        let n_fft = 512;
        let n_mfcc = 13;
        let window = hann(frame_len);
        let mel_fb = mel_filterbank(n_mels, n_fft, sample_rate, 0.0, 8_000.0);
        Self {
            sample_rate,
            frame_len,
            hop_len,
            n_fft,
            n_mels,
            n_mfcc,
            window,
            mel_fb,
            cmvn: None,
        }
    }

    /// NeMo/parakeet featurizer: identical STFT (400/160/512, Hann) but a
    /// **librosa-faithful** mel filterbank — fractional bin edges, slaney mel
    /// scale, slaney area-norm. The legacy [`mel_filterbank`] snaps every
    /// triangle edge to an integer FFT bin, which is tolerable at 80 mels but
    /// collapses adjacent triangles into degenerate/empty filters at 128 mels
    /// (more filters than the 31.25 Hz bin spacing resolves) — dead strings in
    /// the chord. The trained SSM rotor keeps the legacy bank via `new_16k*`;
    /// parakeet uses this so its input matches the NeMo distribution it learned.
    pub fn new_16k_mels_nemo(n_mels: usize) -> Self {
        let sample_rate = 16_000.0;
        let frame_len = 400;
        let hop_len = 160;
        let n_fft = 512;
        let n_mfcc = 13;
        let window = hann(frame_len);
        let mel_fb = mel_filterbank_librosa(n_mels, n_fft, sample_rate, 0.0, 8_000.0);
        Self {
            sample_rate,
            frame_len,
            hop_len,
            n_fft,
            n_mels,
            n_mfcc,
            window,
            mel_fb,
            cmvn: None,
        }
    }

    /// Install global CMVN stats (per mel channel) so `logmel` normalizes its output.
    pub fn set_cmvn(&mut self, mean: Vec<f32>, inv_std: Vec<f32>) {
        self.cmvn = Some((mean, inv_std));
    }

    pub fn n_frames(&self, n_samples: usize) -> usize {
        if n_samples < self.frame_len {
            0
        } else {
            1 + (n_samples - self.frame_len) / self.hop_len
        }
    }

    /// Log-mel spectrogram. Returns `frames x n_mels` — the acoustic model's input.
    pub fn logmel(&self, signal: &[f32]) -> Vec<Vec<f32>> {
        let mut planner = RealFftPlanner::<f32>::new();
        let r2c = planner.plan_fft_forward(self.n_fft);
        let mut inbuf: Vec<f32> = r2c.make_input_vec();
        let mut spec: Vec<Complex<f32>> = r2c.make_output_vec();
        let n_bins = self.n_fft / 2 + 1;

        let frames = self.n_frames(signal.len());
        let mut out = Vec::with_capacity(frames);
        for f in 0..frames {
            let start = f * self.hop_len;
            for i in 0..self.n_fft {
                inbuf[i] = if i < self.frame_len {
                    signal[start + i] * self.window[i]
                } else {
                    0.0
                };
            }
            r2c.process(&mut inbuf, &mut spec).expect("rfft");

            let mut frame = vec![0.0f32; self.n_mels];
            for m in 0..self.n_mels {
                let mut e = 0.0f32;
                for b in 0..n_bins {
                    e += self.mel_fb[m][b] * spec[b].norm_sqr();
                }
                frame[m] = (e + 1e-10).ln();
            }
            if let Some((mean, inv)) = &self.cmvn {
                for m in 0..self.n_mels {
                    frame[m] = (frame[m] - mean[m]) * inv[m];
                }
            }
            out.push(frame);
        }
        out
    }

    /// MFCCs (`frames x n_mfcc`): DCT-II of the log-mel features.
    pub fn mfcc(&self, signal: &[f32]) -> Vec<Vec<f32>> {
        let dct = dct_matrix(self.n_mfcc, self.n_mels);
        self.logmel(signal)
            .into_iter()
            .map(|logmel| {
                (0..self.n_mfcc)
                    .map(|k| {
                        let mut s = 0.0f32;
                        for n in 0..self.n_mels {
                            s += dct[k][n] * logmel[n];
                        }
                        s
                    })
                    .collect()
            })
            .collect()
    }
}

fn hann(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / (n as f32 - 1.0)).cos())
        .collect()
}

fn hz_to_mel(f: f32) -> f32 {
    2595.0 * (1.0 + f / 700.0).log10()
}
fn mel_to_hz(m: f32) -> f32 {
    700.0 * (10f32.powf(m / 2595.0) - 1.0)
}

fn mel_filterbank(n_mels: usize, n_fft: usize, sr: f32, fmin: f32, fmax: f32) -> Vec<Vec<f32>> {
    let n_bins = n_fft / 2 + 1;
    let (mel_min, mel_max) = (hz_to_mel(fmin), hz_to_mel(fmax));
    // n_mels + 2 equally-spaced mel points, mapped to fft bins
    let pts: Vec<usize> = (0..n_mels + 2)
        .map(|i| {
            let mel = mel_min + (mel_max - mel_min) * i as f32 / (n_mels as f32 + 1.0);
            ((mel_to_hz(mel) * n_fft as f32 / sr).floor() as usize).min(n_bins - 1)
        })
        .collect();

    let mut fb = vec![vec![0.0f32; n_bins]; n_mels];
    for m in 0..n_mels {
        let (l, c, r) = (pts[m], pts[m + 1], pts[m + 2]);
        if c > l {
            for b in l..c {
                fb[m][b] = (b - l) as f32 / (c - l) as f32;
            }
        }
        if r > c {
            for b in c..r {
                fb[m][b] = (r - b) as f32 / (r - c) as f32;
            }
        }
    }
    fb
}

// ── librosa-faithful mel scale + filterbank (NeMo/parakeet path) ──
// Slaney mel: linear below 1 kHz (66.67 Hz/mel), log-spaced above.

fn hz_to_mel_slaney(f: f32) -> f32 {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0f32;
    let min_log_mel = min_log_hz / f_sp; // 15.0
    let logstep = (6.4f32).ln() / 27.0;
    if f >= min_log_hz {
        min_log_mel + (f / min_log_hz).ln() / logstep
    } else {
        f / f_sp
    }
}

fn mel_to_hz_slaney(m: f32) -> f32 {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0f32;
    let min_log_mel = min_log_hz / f_sp; // 15.0
    let logstep = (6.4f32).ln() / 27.0;
    if m >= min_log_mel {
        min_log_hz * ((m - min_log_mel) * logstep).exp()
    } else {
        f_sp * m
    }
}

/// librosa `filters.mel(htk=False, norm='slaney')`: triangles with **fractional**
/// Hz edges (no integer-bin snapping → no degenerate filters at high mel counts)
/// and slaney area normalisation. The slaney norm is washed out by the parakeet
/// path's per-feature mean/std normalisation, but the fractional edges + slaney
/// mel scale fix the filter SHAPE, which per-feature norm cannot.
fn mel_filterbank_librosa(n_mels: usize, n_fft: usize, sr: f32, fmin: f32, fmax: f32) -> Vec<Vec<f32>> {
    let n_bins = n_fft / 2 + 1;
    let fft_freqs: Vec<f32> = (0..n_bins).map(|b| b as f32 * sr / n_fft as f32).collect();
    let (m_min, m_max) = (hz_to_mel_slaney(fmin), hz_to_mel_slaney(fmax));
    // n_mels + 2 mel points, linspace in mel, mapped back to Hz (fractional).
    let hz_pts: Vec<f32> = (0..n_mels + 2)
        .map(|i| {
            let m = m_min + (m_max - m_min) * i as f32 / (n_mels as f32 + 1.0);
            mel_to_hz_slaney(m)
        })
        .collect();
    let mut fb = vec![vec![0.0f32; n_bins]; n_mels];
    for m in 0..n_mels {
        let (lo, ce, hi) = (hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]);
        let enorm = 2.0 / (hi - lo); // slaney area norm
        for b in 0..n_bins {
            let f = fft_freqs[b];
            // librosa's vectorised triangle: min(up-ramp, down-ramp), clamped ≥0.
            let lower = (f - lo) / (ce - lo);
            let upper = (hi - f) / (hi - ce);
            fb[m][b] = lower.min(upper).max(0.0) * enorm;
        }
    }
    fb
}

fn dct_matrix(n_mfcc: usize, n_mels: usize) -> Vec<Vec<f32>> {
    let mut d = vec![vec![0.0f32; n_mels]; n_mfcc];
    for k in 0..n_mfcc {
        for n in 0..n_mels {
            d[k][n] = (std::f32::consts::PI / n_mels as f32 * (n as f32 + 0.5) * k as f32).cos();
        }
    }
    d
}
