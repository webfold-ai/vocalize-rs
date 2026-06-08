//! TEMP diagnostic: trace the chain of GETs for any parakeet dir via the exact
//! auto-detect path the phone/FFI uses. Dumps cfg + per-stage value stats so a
//! divergence (the one GET with the wrong U) is localised. Delete after use.
//!
//!   cargo run --release --bin parakeet_diag -- <model_dir> [jfk.wav]

use vocalize::parakeet::{self, Parakeet, ParakeetVocab};

fn stats(label: &str, rows: &[Vec<f32>]) {
    let n: usize = rows.iter().map(|r| r.len()).sum();
    let mut mn = f32::INFINITY;
    let mut mx = f32::NEG_INFINITY;
    let mut sum = 0.0f64;
    let mut sumsq = 0.0f64;
    let mut nan = 0usize;
    for r in rows {
        for &v in r {
            if v.is_nan() || v.is_infinite() {
                nan += 1;
                continue;
            }
            mn = mn.min(v);
            mx = mx.max(v);
            sum += v as f64;
            sumsq += (v as f64) * (v as f64);
        }
    }
    let mean = sum / n.max(1) as f64;
    let var = (sumsq / n.max(1) as f64) - mean * mean;
    println!(
        "  {label:18} [{} x {}]  min {:+.3}  max {:+.3}  mean {:+.4}  std {:.4}  nan/inf {}",
        rows.len(),
        rows.first().map(|r| r.len()).unwrap_or(0),
        mn, mx, mean, var.max(0.0).sqrt(), nan
    );
}

fn main() -> anyhow::Result<()> {
    let dir = std::env::args().nth(1).expect("usage: parakeet_diag <dir> [wav]");
    let wav = std::env::args().nth(2).unwrap_or_else(|| {
        "benches/tools/whisper.cpp/bindings/go/samples/jfk.wav".to_string()
    });

    let model = Parakeet::load_auto(&format!("{dir}/model.safetensors"))?;
    let vocab = ParakeetVocab::load(&format!("{dir}/vocab.txt"))?;
    let c = &model.cfg;
    println!(
        "detected: d_model {} n_mels {} n_layers {} heads {} vocab {} blank {} no_bias {} joint '{}' xscale {} lstm {}",
        c.d_model, c.n_mels, c.n_layers, c.n_heads, c.vocab_size, c.blank_id,
        c.encoder_no_bias, c.joint_prefix, c.xscaling, c.num_lstm_layers
    );

    let signal = vocalize::audio::read_audio_16k_mono(&wav)?;
    let mel = parakeet::parakeet_logmel_n(&signal, c.n_mels);
    stats("mel", &mel);

    let enc = model.encode(&mel);
    stats("encoder", &enc);

    let tokens = parakeet::tdt_greedy_decode(&model, &enc);
    let nonblank: Vec<u32> = tokens.iter().copied().filter(|&t| t != c.blank_id).collect();
    println!("  tokens: {} total, {} non-blank", tokens.len(), nonblank.len());
    let head: Vec<u32> = tokens.iter().copied().take(40).collect();
    println!("  first 40 token ids: {head:?}");
    println!("  transcript: {:?}", vocab.decode(&tokens));
    Ok(())
}
