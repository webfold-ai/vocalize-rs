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
