//! End-to-end smoke test: load parakeet weights on RTX 3060 + run encoder
//! on JFK + dump first few values + report timing.
//!
//!   cd vocalize-rs && \
//!   LD_LIBRARY_PATH=$HOME/cuda-runtime/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH \
//!   target-gpu/release/parakeet_gpu_encode samples/jfk.wav

#[cfg(not(feature = "gpu"))]
fn main() {
    eprintln!("Build with --features gpu (and run on a machine with a CUDA GPU).");
    std::process::exit(2);
}

#[cfg(feature = "gpu")]
fn main() -> anyhow::Result<()> {
    use std::time::Instant;
    use vocalize::parakeet::{Parakeet, ParakeetConfig, ParakeetVocab};
    use vocalize::parakeet_gpu::ParakeetEncoderGpu;

    let audio = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "samples/jfk.wav".to_string());
    println!("Audio:  {audio}");

    // ── Load CPU model for the reference encoder (Parakeet::encode) ──
    let t = Instant::now();
    let cpu_model = Parakeet::load(
        "models/parakeet-tdt-ctc-110m/model.safetensors",
    )?;
    let vocab = ParakeetVocab::load("models/parakeet-tdt-ctc-110m/vocab.txt")?;
    println!(
        "Loaded CPU model + vocab in {:.0} ms",
        t.elapsed().as_secs_f32() * 1e3
    );

    // ── Load GPU encoder ──
    let t = Instant::now();
    let gpu = ParakeetEncoderGpu::load_from_dir(
        "models/parakeet-tdt-ctc-110m",
        ParakeetConfig::TDT_CTC_110M,
    )?;
    println!(
        "Loaded GPU encoder in {:.0} ms ({:.1} MB of weights uploaded)",
        t.elapsed().as_secs_f32() * 1e3,
        gpu.layers.len() as f32 * (cpu_model.cfg.d_model as f32 * cpu_model.cfg.d_model as f32 * 5.0 + 4.0 * cpu_model.cfg.d_model as f32 * cpu_model.cfg.ffn_dim as f32) * 2.0 / 1e6,
    );

    // ── Decode audio + mel ──
    let signal = vocalize::audio::read_audio_16k_mono(&audio)?;
    let mel = vocalize::parakeet::parakeet_logmel(&signal);
    println!("Mel:    [{}, {}]", mel.len(), mel[0].len());

    // ── GPU encode (3 runs to warm up + measure) ──
    println!("\n── GPU encoder ──");
    for i in 1..=3 {
        let t = Instant::now();
        let enc_gpu = gpu.encode(&mel)?;
        let dt = t.elapsed().as_secs_f32() * 1e3;
        println!(
            "  run {i}: encoder [{}, {}] in {:.1} ms",
            enc_gpu.len(),
            enc_gpu[0].len(),
            dt
        );
        if i == 3 {
            // ── CPU encode for comparison ──
            let t = Instant::now();
            let enc_cpu = cpu_model.encode(&mel);
            let dt_cpu = t.elapsed().as_secs_f32() * 1e3;
            println!("  CPU reference: [{}, {}] in {:.1} ms",
                enc_cpu.len(), enc_cpu[0].len(), dt_cpu);

            // Diff GPU vs CPU.
            let mut max_d = 0.0f32;
            let mut sum_sq_cpu = 0.0f64;
            for (rg, rc) in enc_gpu.iter().zip(enc_cpu.iter()) {
                for (&g, &c) in rg.iter().zip(rc.iter()) {
                    let d = (g - c).abs();
                    if d > max_d { max_d = d; }
                    sum_sq_cpu += (c as f64) * (c as f64);
                }
            }
            let rms = ((sum_sq_cpu / (enc_cpu.len() * enc_cpu[0].len()) as f64).sqrt()) as f32;
            println!(
                "  max |Δ| GPU vs CPU = {:.2e}  (relative {:.2e})",
                max_d, max_d / rms
            );

            // CTC greedy decode the GPU output through the CPU CTC head
            // (cheap; ~1 ms) to print the transcript.
            if let Some(ctc) = cpu_model.ctc.as_ref() {
                let logits = ctc.proj.apply(&enc_gpu);
                let tokens = vocalize::parakeet::ctc_greedy_decode(
                    &logits, cpu_model.cfg.blank_id,
                );
                let text = vocab.decode(&tokens);
                println!("\nGPU encoder → CPU CTC greedy:\n  {text:?}");
            }
        }
    }

    Ok(())
}
