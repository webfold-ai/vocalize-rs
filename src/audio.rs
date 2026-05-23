//! Audio sources. Live mic capture (cpal) lands behind a feature flag once ALSA
//! dev headers are confirmed; for now: a synthetic test signal and a WAV reader,
//! both dependency-light so the project builds anywhere.

/// Synthetic 16 kHz mono signal: 440 Hz + 880 Hz tones plus light noise.
pub fn test_signal(secs: f32) -> Vec<f32> {
    let sr = 16_000.0f32;
    let n = (sr * secs) as usize;
    let mut seed = 0x1234_5678u64;
    (0..n)
        .map(|i| {
            let t = i as f32 / sr;
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let noise = ((seed >> 40) as f32 / (1u32 << 24) as f32 - 0.5) * 0.05;
            0.6 * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
                + 0.3 * (2.0 * std::f32::consts::PI * 880.0 * t).sin()
                + noise
        })
        .collect()
}

/// Read a mono WAV (int or float) into f32 samples in [-1, 1].
pub fn read_wav(path: &str) -> anyhow::Result<Vec<f32>> {
    let mut reader = hound::WavReader::open(path)?;
    let spec = reader.spec();
    let samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Int => reader
            .samples::<i32>()
            .map(|s| s.unwrap_or(0) as f32 / i16::MAX as f32)
            .collect(),
        hound::SampleFormat::Float => {
            reader.samples::<f32>().map(|s| s.unwrap_or(0.0)).collect()
        }
    };
    Ok(samples)
}

/// Read any WAV and return 16 kHz **mono** f32 in [-1, 1] — the format Whisper
/// expects. Handles arbitrary channel counts (averaged), bit depths (scaled by the
/// real bit depth), and sample rates (linear resample). Linear resampling is naive
/// but fine for dictation; record at 16 kHz mono for best fidelity.
pub fn read_wav_16k_mono(path: &str) -> anyhow::Result<Vec<f32>> {
    let mut reader = hound::WavReader::open(path)?;
    let spec = reader.spec();
    let ch = spec.channels.max(1) as usize;

    // Interleaved samples → f32 in [-1, 1].
    let interleaved: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().map(|s| s.unwrap_or(0.0)).collect(),
        hound::SampleFormat::Int => {
            let scale = (1i64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.unwrap_or(0) as f32 / scale)
                .collect()
        }
    };

    // Downmix to mono by averaging channels.
    let mono: Vec<f32> = if ch <= 1 {
        interleaved
    } else {
        interleaved
            .chunks(ch)
            .map(|frame| frame.iter().sum::<f32>() / ch as f32)
            .collect()
    };

    Ok(resample_to_16k(&mono, spec.sample_rate))
}

/// Linear-interpolation resample of mono audio to 16 kHz. Used by both the WAV
/// loader and live mic capture (which records at the device's native rate).
pub fn resample_to_16k(input: &[f32], src_rate: u32) -> Vec<f32> {
    const DST: u32 = 16_000;
    if src_rate == DST || input.is_empty() {
        return input.to_vec();
    }
    let ratio = src_rate as f64 / DST as f64;
    let out_len = ((input.len() as f64) / ratio).floor() as usize;
    (0..out_len)
        .map(|i| {
            let pos = i as f64 * ratio;
            let i0 = pos.floor() as usize;
            let frac = (pos - i0 as f64) as f32;
            let a = input[i0];
            let b = *input.get(i0 + 1).unwrap_or(&a);
            a + (b - a) * frac
        })
        .collect()
}
