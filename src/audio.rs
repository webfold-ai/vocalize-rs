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
        hound::SampleFormat::Float => reader.samples::<f32>().map(|s| s.unwrap_or(0.0)).collect(),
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

/// Decode **any** common audio file (WAV, FLAC, MP3, ADTS-AAC) to 16 kHz **mono** f32
/// in [-1, 1] — the format the STT engine expects. Format detected by magic bytes;
/// each codec routes to the sovereign sister crate `transcode` (FLAC/MP3/AAC, zero
/// external deps) or `hound` (WAV). No symphonia, no C decoder.
///
/// transcode's measured throughput vs ffmpeg on the same box: FLAC decode ~2.3× faster,
/// AAC decode within 1.7× (post FFT-MDCT). FLAC is the LibriSpeech-corpus production path.
pub fn read_audio_16k_mono(path: &str) -> anyhow::Result<Vec<f32>> {
    let bytes = std::fs::read(path)
        .map_err(|e| anyhow::anyhow!("{path}: read failed: {e}"))?;
    if bytes.len() < 12 {
        anyhow::bail!("{path}: too short to identify format ({} bytes)", bytes.len());
    }

    // ── format dispatch by magic ───────────────────────────────────────────
    let m = &bytes[..4];

    // RIFF/WAV → hound (already in tree)
    if m == b"RIFF" {
        return read_wav_16k_mono(path);
    }

    // FLAC magic = "fLaC"
    if m == b"fLaC" {
        let (samples_i32, src_rate, channels, bps) = transcode::flac::decode(&bytes)
            .map_err(|e| anyhow::anyhow!("{path}: flac decode: {e}"))?;
        let scale = (1u64 << (bps - 1)) as f32;
        let interleaved: Vec<f32> = samples_i32.iter().map(|&s| s as f32 / scale).collect();
        let mono = downmix(interleaved, channels as usize);
        return Ok(resample_to_16k(&mono, src_rate));
    }

    // MP3: bare frame sync (0xFF 0xEx/0xFx) or "ID3" tag prefix
    if &bytes[..3] == b"ID3" || (bytes[0] == 0xFF && (bytes[1] & 0xE0) == 0xE0) {
        let (samples_i16, src_rate, channels) = transcode::mp3::decode_pcm(&bytes)
            .map_err(|e| anyhow::anyhow!("{path}: mp3 decode: {e}"))?;
        let interleaved: Vec<f32> = samples_i16.iter().map(|&s| s as f32 / 32768.0).collect();
        let mono = downmix(interleaved, channels as usize);
        return Ok(resample_to_16k(&mono, src_rate));
    }

    // ADTS-AAC: sync word 0xFFF with layer/profile bits in the 2nd byte (0xF1 or 0xF9 are MPEG-4 LC)
    if bytes[0] == 0xFF && (bytes[1] & 0xF6) == 0xF0 {
        let (samples_i16, src_rate, channels) = transcode::aac::decode_pcm(&bytes)
            .map_err(|e| anyhow::anyhow!("{path}: aac decode: {e}"))?;
        let interleaved: Vec<f32> = samples_i16.iter().map(|&s| s as f32 / 32768.0).collect();
        let mono = downmix(interleaved, channels as usize);
        return Ok(resample_to_16k(&mono, src_rate));
    }

    anyhow::bail!(
        "{path}: unsupported audio format (magic {:02x} {:02x} {:02x} {:02x}). \
         Supported: WAV, FLAC, MP3, ADTS-AAC.",
        bytes[0], bytes[1], bytes[2], bytes[3]
    );
}

/// Downmix interleaved `[ch×n]` to mono `[n]` by averaging.
fn downmix(interleaved: Vec<f32>, ch: usize) -> Vec<f32> {
    if ch <= 1 {
        interleaved
    } else {
        interleaved
            .chunks(ch)
            .map(|frame| frame.iter().sum::<f32>() / ch as f32)
            .collect()
    }
}

/// Linear-interpolation resample of mono audio to 16 kHz (used by the WAV loader;
/// live mic capture asks the system recorder for 16 kHz directly).
fn resample_to_16k(input: &[f32], src_rate: u32) -> Vec<f32> {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dispatcher_decodes_wav_like_hound() {
        // The magic-byte dispatcher's WAV path must agree with hound on a real clip.
        let p = "samples/jfk.wav";
        let dispatched = read_audio_16k_mono(p).unwrap();
        let hnd = read_wav_16k_mono(p).unwrap();
        assert!(!dispatched.is_empty(), "decoded zero samples");
        assert_eq!(
            dispatched.len(),
            hnd.len(),
            "length mismatch (WAV path should hit hound either way): dispatched {} vs hound {}",
            dispatched.len(),
            hnd.len()
        );
        assert!(
            dispatched.iter().all(|s| s.abs() <= 1.001),
            "samples out of [-1,1]"
        );
    }
}
