//! Live microphone capture via cpal → 16 kHz mono f32, the format the STT engine
//! wants. The device picks its own native rate/format/channels; we downmix to mono
//! in the audio callback and resample to 16 kHz once capture stops.
//!
//! Linux note: cpal links ALSA, so building this needs `libasound2-dev`.

use anyhow::{anyhow, Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use std::io::{BufRead, Write};
use std::sync::{Arc, Mutex};

/// Describe the default input device (name + native config), for a friendly banner.
#[allow(deprecated)] // DeviceTrait::name is deprecated in 0.17 but adequate for a banner
pub fn default_input_info() -> Result<String> {
    let host = cpal::default_host();
    let device = host.default_input_device().context("no default input device")?;
    let name = device.name().unwrap_or_else(|_| "<unknown>".into());
    let cfg = device
        .default_input_config()
        .context("no default input config")?;
    Ok(format!(
        "{name} — {} Hz, {} ch, {:?}",
        cfg.sample_rate(),
        cfg.channels(),
        cfg.sample_format()
    ))
}

/// Record from the default input device until the user presses Enter, then return
/// the captured audio as 16 kHz mono f32 in [-1, 1].
pub fn record_until_enter() -> Result<Vec<f32>> {
    record_until(|| {
        let mut line = String::new();
        let _ = std::io::stdin().lock().read_line(&mut line);
    })
}

/// Record from the default input device until `stop` returns, then return the audio
/// as 16 kHz mono f32. `stop` runs on the calling thread while capture proceeds on
/// the audio thread; when it returns, the stream is torn down.
pub fn record_until(stop: impl FnOnce()) -> Result<Vec<f32>> {
    let host = cpal::default_host();
    let device = host
        .default_input_device()
        .context("no default input device")?;
    let supported = device
        .default_input_config()
        .context("no default input config")?;
    let channels = supported.channels() as usize;
    let src_rate = supported.sample_rate();
    let sample_format = supported.sample_format();
    let config: cpal::StreamConfig = supported.into();

    // Mono samples accumulate here from the audio callback.
    let buf = Arc::new(Mutex::new(Vec::<f32>::new()));
    let err_fn = |e| eprintln!("input stream error: {e}");

    // Downmix `channels`-interleaved samples (converted to f32) into mono.
    macro_rules! mono_callback {
        ($t:ty, $to_f32:expr) => {{
            let buf = Arc::clone(&buf);
            move |data: &[$t], _: &cpal::InputCallbackInfo| {
                let mut b = buf.lock().unwrap();
                b.reserve(data.len() / channels.max(1));
                for frame in data.chunks(channels) {
                    let sum: f32 = frame.iter().copied().map($to_f32).sum();
                    b.push(sum / channels as f32);
                }
            }
        }};
    }

    let stream = match sample_format {
        cpal::SampleFormat::F32 => {
            device.build_input_stream(&config, mono_callback!(f32, |s| s), err_fn, None)?
        }
        cpal::SampleFormat::I16 => device.build_input_stream(
            &config,
            mono_callback!(i16, |s| s as f32 / 32768.0),
            err_fn,
            None,
        )?,
        cpal::SampleFormat::U16 => device.build_input_stream(
            &config,
            mono_callback!(u16, |s| (s as f32 - 32768.0) / 32768.0),
            err_fn,
            None,
        )?,
        cpal::SampleFormat::I32 => device.build_input_stream(
            &config,
            mono_callback!(i32, |s| s as f32 / 2_147_483_648.0),
            err_fn,
            None,
        )?,
        other => return Err(anyhow!("unsupported input sample format {other:?}")),
    };

    stream.play().context("start input stream")?;
    stop(); // blocks (e.g. on Enter) while audio fills `buf`
    drop(stream); // stop capture (audio thread releases its buffer handle)

    // Lock and copy the captured mono samples out — race-free regardless of how the
    // backend tears down the callback thread.
    let mono = buf.lock().map_err(|_| anyhow!("capture buffer poisoned"))?.clone();
    Ok(crate::audio::resample_to_16k(&mono, src_rate))
}

/// Print a prompt without a trailing newline and flush, so it appears immediately.
pub fn prompt(msg: &str) {
    print!("{msg}");
    let _ = std::io::stdout().flush();
}
