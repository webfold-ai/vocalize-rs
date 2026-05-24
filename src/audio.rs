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

/// Decode **any** symphonia-supported file (flac, mp3, ogg/vorbis, wav, m4a/aac/alac)
/// to 16 kHz **mono** f32 in [-1, 1] — so a training corpus loads via `--manifest`
/// without converting to WAV first. Channels are averaged; the source rate is linearly
/// resampled to 16 kHz. Pure Rust, no C decoder.
pub fn read_audio_16k_mono(path: &str) -> anyhow::Result<Vec<f32>> {
    use symphonia::core::audio::SampleBuffer;
    use symphonia::core::codecs::{DecoderOptions, CODEC_TYPE_NULL};
    use symphonia::core::errors::Error as SymErr;
    use symphonia::core::formats::FormatOptions;
    use symphonia::core::io::MediaSourceStream;
    use symphonia::core::meta::MetadataOptions;
    use symphonia::core::probe::Hint;

    let file = std::fs::File::open(path)?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = std::path::Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
    {
        hint.with_extension(ext);
    }
    let probed = symphonia::default::get_probe().format(
        &hint,
        mss,
        &FormatOptions::default(),
        &MetadataOptions::default(),
    )?;
    let mut format = probed.format;
    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
        .ok_or_else(|| anyhow::anyhow!("{path}: no decodable audio track"))?;
    let track_id = track.id;
    let src_rate = track.codec_params.sample_rate.unwrap_or(16_000);
    let mut decoder =
        symphonia::default::get_codecs().make(&track.codec_params, &DecoderOptions::default())?;

    let mut mono: Vec<f32> = Vec::new();
    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(SymErr::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(_) => break, // end of stream / unrecoverable — stop with what we have
        };
        if packet.track_id() != track_id {
            continue;
        }
        match decoder.decode(&packet) {
            Ok(audio_buf) => {
                let spec = *audio_buf.spec();
                let ch = spec.channels.count().max(1);
                let mut sbuf = SampleBuffer::<f32>::new(audio_buf.capacity() as u64, spec);
                sbuf.copy_interleaved_ref(audio_buf);
                if ch == 1 {
                    mono.extend_from_slice(sbuf.samples());
                } else {
                    for frame in sbuf.samples().chunks(ch) {
                        mono.push(frame.iter().sum::<f32>() / ch as f32);
                    }
                }
            }
            Err(SymErr::DecodeError(_)) => continue, // skip a bad packet, keep going
            Err(_) => break,
        }
    }
    if mono.is_empty() {
        anyhow::bail!("{path}: decoded zero samples");
    }
    Ok(resample_to_16k(&mono, src_rate))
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
    fn symphonia_decodes_wav_like_hound() {
        // The pure-Rust decoder must agree with the hound WAV path on a real clip.
        let p = "samples/jfk.wav";
        let sym = read_audio_16k_mono(p).unwrap();
        let hnd = read_wav_16k_mono(p).unwrap();
        assert!(!sym.is_empty(), "decoded zero samples");
        assert!(
            (sym.len() as i64 - hnd.len() as i64).abs() <= 2,
            "length mismatch: symphonia {} vs hound {}",
            sym.len(),
            hnd.len()
        );
        assert!(
            sym.iter().all(|s| s.abs() <= 1.001),
            "samples out of [-1,1]"
        );
    }
}
