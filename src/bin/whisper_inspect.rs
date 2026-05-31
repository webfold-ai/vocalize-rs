//! Dump every tensor in a whisper safetensors file: name, dtype, shape, byte size.
//!
//! Used to wire the **reexpression** (whisper-tiny.en weights → rotor slots): we need
//! to see whisper's exact tensor naming so the loader for `WhisperRotor` can map
//! `model.encoder.layers.{i}.self_attn.{q,k,v,out}_proj.{weight,bias}` → rotor head slots
//! 1:1. No training, no conversion of the matrices themselves — just a layout map.
//!
//!   cargo run --release --bin whisper_inspect -- models/whisper-tiny.en/model.safetensors

use anyhow::{anyhow, Context, Result};
use safetensors::SafeTensors;

fn main() -> Result<()> {
    let path = std::env::args()
        .nth(1)
        .ok_or_else(|| anyhow!("usage: whisper_inspect <model.safetensors>"))?;
    let bytes = std::fs::read(&path).with_context(|| format!("read {path}"))?;
    let st = SafeTensors::deserialize(&bytes).with_context(|| format!("parse {path}"))?;

    let mut names: Vec<&str> = st.names().into_iter().map(|s| s.as_str()).collect();
    names.sort();

    let mut total_params: u64 = 0;
    let mut total_bytes: u64 = 0;
    println!("{:<70} {:<10} {:<24} {:>12}", "name", "dtype", "shape", "bytes");
    println!("{}", "-".repeat(120));
    for name in &names {
        let t = st.tensor(name)?;
        let shape = t.shape();
        let n_elems: u64 = shape.iter().map(|&d| d as u64).product();
        let byte_size = t.data().len() as u64;
        total_params += n_elems;
        total_bytes += byte_size;
        println!(
            "{:<70} {:<10} {:<24} {:>12}",
            name,
            format!("{:?}", t.dtype()),
            format!("{:?}", shape),
            byte_size,
        );
    }
    println!();
    println!(
        "{} tensors · {} params · {:.1} MiB",
        names.len(),
        total_params,
        total_bytes as f64 / (1024.0 * 1024.0),
    );
    Ok(())
}
