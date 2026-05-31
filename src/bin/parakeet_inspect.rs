//! Dump every tensor in parakeet's safetensors. Same shape as
//! `whisper_inspect.rs`; used to map NeMo's tensor naming to our typed
//! struct slots for the FastConformer encoder + TDT/CTC decoder heads.
//!
//!   cargo run --release --bin parakeet_inspect -- \
//!       models/parakeet-tdt-ctc-110m/model.safetensors

use anyhow::{anyhow, Context, Result};
use safetensors::SafeTensors;

fn main() -> Result<()> {
    let path = std::env::args()
        .nth(1)
        .ok_or_else(|| anyhow!("usage: parakeet_inspect <model.safetensors>"))?;
    let bytes = std::fs::read(&path).with_context(|| format!("read {path}"))?;
    let st = SafeTensors::deserialize(&bytes).with_context(|| format!("parse {path}"))?;

    let mut names: Vec<&str> = st.names().into_iter().map(|s| s.as_str()).collect();
    names.sort();

    let mut total_params: u64 = 0;
    let mut total_bytes: u64 = 0;
    println!("{:<80} {:<10} {:<24} {:>14}", "name", "dtype", "shape", "bytes");
    println!("{}", "-".repeat(132));
    for name in &names {
        let t = st.tensor(name)?;
        let shape = t.shape();
        let n_elems: u64 = shape.iter().map(|&d| d as u64).product();
        let byte_size = t.data().len() as u64;
        total_params += n_elems;
        total_bytes += byte_size;
        println!(
            "{:<80} {:<10} {:<24} {:>14}",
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
