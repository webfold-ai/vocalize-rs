//! Smoke-test: initialise the parakeet GPU kernel set via NVRTC.
//! Builds + loads all CUDA kernels and reports timing. If this runs to
//! completion, every kernel in `parakeet_gpu::KERNELS` is syntactically
//! valid and the GPU substrate is reachable.
//!
//!   ssh gpu-box "cd vocalize-rs && cargo run --release --features gpu \
//!       --bin parakeet_gpu_init"

#[cfg(not(feature = "gpu"))]
fn main() {
    eprintln!("This binary requires --features gpu. Build with:");
    eprintln!("  cargo build --release --features gpu --bin parakeet_gpu_init");
    std::process::exit(2);
}

#[cfg(feature = "gpu")]
fn main() -> anyhow::Result<()> {
    use std::time::Instant;

    println!("[parakeet-gpu] initialising CUDA device + compiling kernels via NVRTC…");
    let t = Instant::now();
    let (dev, kernels) = vocalize::parakeet_gpu::ParakeetGpu::init()?;
    println!(
        "[parakeet-gpu] OK — kernels compiled in {:.1} ms.",
        t.elapsed().as_secs_f32() * 1e3
    );

    // Touch each kernel handle so the linker doesn't drop them.
    let _ = (
        &kernels.f_layernorm,
        &kernels.f_linear_f16,
        &kernels.f_silu,
        &kernels.f_gelu,
        &kernels.f_relu,
        &kernels.f_add,
        &kernels.f_add_scaled,
        &kernels.f_scale,
        &kernels.f_glu,
        &kernels.f_bn_silu,
        &kernels.f_depthwise1d,
        &kernels.f_conv2d_chw,
        &kernels.f_conv2d_dw,
        &kernels.f_permute,
        &kernels.f_pos_emb_xl,
        &kernels.f_relpos_mha,
        &kernels.f_lstm_step,
        &kernels.f_argmax_row,
    );

    // Print a quick device info banner so we know what we're on.
    drop(dev);
    println!("[parakeet-gpu] 18 kernels resolved. Substrate ready.");
    Ok(())
}
