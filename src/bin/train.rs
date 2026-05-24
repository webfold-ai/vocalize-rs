//! Pure-Rust trainer (candle) for the streaming SSM acoustic model.
//!
//! Scales the spec's **config-S** stack (logmel → in_proj → N×[diagonal-SSM block +
//! MLP] → CTC head, docs/streaming-ssm-spec.md §4) and proves the whole training
//! path closes end-to-end in pure Rust on CPU: candle autograd through the multi-block
//! model + our `vocalize::ctc` loss as a custom op + AdamW, overfitting a small
//! synthetic batch. If CTC loss collapses and the model decodes each target, the deep
//! architecture trains — the remaining gate to a real model is *data* (§6), not the
//! loop. GPU is a device change (`--features cuda`).
//!
//!   cargo run --release --bin train

use candle_core::{CpuStorage, CustomOp1, CustomOp2, Device, Layout, Result, Shape, Tensor};
use candle_nn::{
    ops::sigmoid, AdamW, LayerNorm, Linear, Module, Optimizer, ParamsAdamW, VarBuilder, VarMap,
};
use vocalize::ctc::ctc_loss;
use vocalize::dataset;
use vocalize::dsp::MelFrontend;
use vocalize::model::VOCAB;
use vocalize::scan::{scan_backward, scan_forward};

/// Fused diagonal-SSM scan as a candle custom op: `(a [d], u [T,d]) → h [T,d]` with
/// `h_t = a·h_{t-1} + (1−a)·u_t`. Collapses the whole per-timestep recurrence (and its
/// autograd graph) into one node forward + one backward, using `vocalize::scan`.
struct ScanOp;

impl CustomOp2 for ScanOp {
    fn name(&self) -> &'static str {
        "ssm_scan"
    }

    fn cpu_fwd(
        &self,
        a_s: &CpuStorage,
        a_l: &Layout,
        u_s: &CpuStorage,
        u_l: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        let d = a_l.shape().dims1()?;
        let (t, d2) = u_l.shape().dims2()?;
        if d != d2 {
            candle_core::bail!("scan: a has {d} channels but u has {d2}");
        }
        let a = &a_s.as_slice::<f32>()?[a_l.start_offset()..a_l.start_offset() + d];
        let u = &u_s.as_slice::<f32>()?[u_l.start_offset()..u_l.start_offset() + t * d];
        Ok((
            CpuStorage::F32(scan_forward(a, u, t, d)),
            Shape::from((t, d)),
        ))
    }

    fn bwd(
        &self,
        a: &Tensor,
        u: &Tensor,
        res: &Tensor,
        grad_h: &Tensor,
    ) -> Result<(Option<Tensor>, Option<Tensor>)> {
        let d = a.dims1()?;
        let (t, _) = u.dims2()?;
        // Flatten to one Vec each (not Vec<Vec>); reuse the forward output `res` as h.
        let a_v = a.to_vec1::<f32>()?;
        let u_v = u.flatten_all()?.to_vec1::<f32>()?;
        let h_v = res.flatten_all()?.to_vec1::<f32>()?;
        let g_v = grad_h.flatten_all()?.to_vec1::<f32>()?;
        let (ga, gu) = scan_backward(&a_v, &u_v, &h_v, &g_v, t, d);
        let dev = a.device();
        Ok((
            Some(Tensor::from_vec(ga, (d,), dev)?),
            Some(Tensor::from_vec(gu, (t, d), dev)?),
        ))
    }
}

/// CTC loss as a candle custom op: forward returns the scalar loss, backward returns
/// `d(loss)/d(logits)` from `vocalize::ctc` (scaled by the upstream grad). This is how
/// the analytical CTC gradient plugs into candle's autograd for the model params.
struct CtcOp {
    target: Vec<usize>,
}

impl CustomOp1 for CtcOp {
    fn name(&self) -> &'static str {
        "ctc_loss"
    }

    fn cpu_fwd(&self, storage: &CpuStorage, layout: &Layout) -> Result<(CpuStorage, Shape)> {
        let (t, v) = layout.shape().dims2()?;
        let data = storage.as_slice::<f32>()?;
        let off = layout.start_offset();
        let rows: Vec<Vec<f32>> = (0..t)
            .map(|i| data[off + i * v..off + (i + 1) * v].to_vec())
            .collect();
        let out = ctc_loss(&rows, &self.target);
        Ok((CpuStorage::F32(vec![out.loss]), Shape::from(())))
    }

    fn bwd(&self, arg: &Tensor, _res: &Tensor, grad_res: &Tensor) -> Result<Option<Tensor>> {
        let (t, v) = arg.dims2()?;
        let rows = arg.to_vec2::<f32>()?;
        let out = ctc_loss(&rows, &self.target);
        let flat: Vec<f32> = out.grad_logits.into_iter().flatten().collect();
        let g = Tensor::from_vec(flat, (t, v), arg.device())?;
        Ok(Some(g.broadcast_mul(grad_res)?))
    }
}

/// Naive per-timestep diagonal-SSM scan: T tiny tensor ops, each an autograd node.
fn naive_scan(a: &Tensor, u: &Tensor) -> Result<Tensor> {
    let d = a.dims1()?;
    let (t, _) = u.dims2()?;
    let one_minus_a = a.affine(-1.0, 1.0)?;
    let mut h = Tensor::zeros(d, a.dtype(), a.device())?;
    let mut hs = Vec::with_capacity(t);
    for ti in 0..t {
        let u_t = u.narrow(0, ti, 1)?.squeeze(0)?;
        h = (a.mul(&h)? + one_minus_a.mul(&u_t)?)?;
        hs.push(h.clone());
    }
    Tensor::stack(&hs, 0)
}

/// Fused diagonal-SSM scan: one custom-op node (see [`ScanOp`]).
fn fused_scan(a: &Tensor, u: &Tensor) -> Result<Tensor> {
    a.contiguous()?.apply_op2(&u.contiguous()?, ScanOp)
}

/// Isolated, in-process scan A/B: time forward+backward of each variant on a fixed
/// `[T,d]` input, warm, many reps — so the signal isn't swamped by `cargo`/IO noise.
fn bench_scan(dev: &Device) -> anyhow::Result<()> {
    use std::time::Instant;
    let (t, d, reps) = (200usize, 192usize, 200usize);
    let vm = VarMap::new();
    let vb = VarBuilder::from_varmap(&vm, candle_core::DType::F32, dev);
    let a_logit = vb.get_with_hints(d, "a", candle_nn::Init::Const(0.0))?;
    let u = vb.get_with_hints(
        (t, d),
        "u",
        candle_nn::Init::Randn {
            mean: 0.0,
            stdev: 1.0,
        },
    )?;
    println!("scan A/B (isolated, T={t}, d={d}, {reps} reps, fwd+bwd):");
    for (name, fused) in [("naive", false), ("fused", true)] {
        let run = |_: usize| -> Result<f32> {
            let a = sigmoid(&a_logit)?;
            let h = if fused {
                fused_scan(&a, &u)?
            } else {
                naive_scan(&a, &u)?
            };
            let loss = h.sqr()?.sum_all()?;
            let grads = loss.backward()?;
            // touch a grad so nothing is optimized away
            grads.get(&u).map(|g| g.sum_all()).transpose()?;
            loss.to_scalar::<f32>()
        };
        for i in 0..5 {
            run(i)?; // warmup
        }
        let t0 = Instant::now();
        for i in 0..reps {
            run(i)?;
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3 / reps as f64;
        println!("  {name:>5}: {ms:.3} ms / fwd+bwd");
    }
    Ok(())
}

/// Model size. Config-S from the spec: d=192, 6 layers, MLP 4×, ≈2 M params.
#[derive(Clone, Copy)]
struct Config {
    n_mels: usize,
    d: usize,
    layers: usize,
    mlp_mult: usize,
    vocab: usize,
    fused_scan: bool,
}
impl Config {
    /// `n_mels` is taken from the live `dsp` frontend so train and inference agree.
    fn small(n_mels: usize, fused_scan: bool) -> Self {
        Config {
            n_mels,
            d: 192,
            layers: 6,
            mlp_mult: 4,
            vocab: VOCAB,
            fused_scan,
        }
    }
}

/// One Conformer-flavored block: a causal diagonal-SSM sub-layer (O(1) state/step)
/// and an MLP sub-layer, each pre-normed with a residual connection.
struct Block {
    ln1: LayerNorm,
    ssm_in: Linear,  // d -> d
    decay: Tensor,   // [d] trainable SSM decay logits; a = sigmoid(decay)
    ssm_out: Linear, // d -> d
    ln2: LayerNorm,
    mlp1: Linear, // d -> 4d
    mlp2: Linear, // 4d -> d
    fused: bool,
}

impl Block {
    fn new(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        let d = cfg.d;
        Ok(Self {
            ln1: candle_nn::layer_norm(d, 1e-5, vb.pp("ln1"))?,
            ssm_in: candle_nn::linear(d, d, vb.pp("ssm_in"))?,
            decay: vb.get_with_hints(d, "decay", candle_nn::Init::Const(0.0))?,
            ssm_out: candle_nn::linear(d, d, vb.pp("ssm_out"))?,
            ln2: candle_nn::layer_norm(d, 1e-5, vb.pp("ln2"))?,
            mlp1: candle_nn::linear(d, cfg.mlp_mult * d, vb.pp("mlp1"))?,
            mlp2: candle_nn::linear(cfg.mlp_mult * d, d, vb.pp("mlp2"))?,
            fused: cfg.fused_scan,
        })
    }

    /// x: [T, d] → [T, d].
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        // --- diagonal SSM sub-layer (residual) ---
        let u = self.ssm_in.forward(&self.ln1.forward(x)?)?; // [T, d]
        let a = sigmoid(&self.decay)?; // [d]
        let h_seq = if self.fused {
            fused_scan(&a, &u)?
        } else {
            naive_scan(&a, &u)?
        }; // [T, d]
        let gated = h_seq.mul(&sigmoid(&h_seq)?)?; // SiLU(h)
        let x = (x + self.ssm_out.forward(&gated)?)?;

        // --- MLP sub-layer (residual) ---
        let m = self
            .mlp2
            .forward(&self.mlp1.forward(&self.ln2.forward(&x)?)?.gelu()?)?;
        x + m
    }
}

/// logmel → in_proj → N blocks → CTC head.
struct Model {
    in_proj: Linear,
    blocks: Vec<Block>,
    head: Linear,
}

impl Model {
    fn new(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        let in_proj = candle_nn::linear(cfg.n_mels, cfg.d, vb.pp("in_proj"))?;
        let mut blocks = Vec::with_capacity(cfg.layers);
        for i in 0..cfg.layers {
            blocks.push(Block::new(cfg, vb.pp(format!("block{i}")))?);
        }
        let head = candle_nn::linear(cfg.d, cfg.vocab, vb.pp("head"))?;
        Ok(Self {
            in_proj,
            blocks,
            head,
        })
    }

    /// x: [T, n_mels] → logits [T, vocab].
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut h = self.in_proj.forward(x)?;
        for b in &self.blocks {
            h = b.forward(&h)?;
        }
        self.head.forward(&h)
    }
}

/// Flatten log-mel `frames` (`T x n_mels`) into a candle `[T, n_mels]` tensor.
fn frames_to_tensor(frames: &[Vec<f32>], dev: &Device) -> anyhow::Result<Tensor> {
    let t = frames.len();
    let d = frames[0].len();
    let flat: Vec<f32> = frames.iter().flatten().copied().collect();
    Ok(Tensor::from_vec(flat, (t, d), dev)?)
}

fn main() -> anyhow::Result<()> {
    // CPU on the laptop; CUDA on the 3060 when built with `--features cuda`.
    let dev = Device::cuda_if_available(0)?;
    let args: Vec<String> = std::env::args().collect();
    let arg_val = |k: &str| args.windows(2).find(|w| w[0] == k).map(|w| w[1].clone());
    let manifest = arg_val("--manifest");
    let steps: usize = arg_val("--steps")
        .and_then(|s| s.parse().ok())
        .unwrap_or(400);
    let lr: f64 = arg_val("--lr").and_then(|s| s.parse().ok()).unwrap_or(2e-3);
    let fused = arg_val("--scan").map(|s| s != "naive").unwrap_or(true);

    if args.iter().any(|a| a == "--bench-scan") {
        return bench_scan(&dev);
    }

    // n_mels comes from the real frontend so train ≡ inference features.
    let fe = MelFrontend::new_16k();
    let cfg = Config::small(fe.n_mels, fused);
    println!("device: {dev:?}");
    println!(
        "scan:   {}",
        if fused {
            "fused custom op"
        } else {
            "naive per-timestep"
        }
    );

    let varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, candle_core::DType::F32, &dev);
    let model = Model::new(&cfg, vb)?;
    let params: usize = varmap.all_vars().iter().map(|v| v.elem_count()).sum();
    println!(
        "config-S: d={}, layers={}, mlp×{}, n_mels={}, vocab={} → {:.2} M params",
        cfg.d,
        cfg.layers,
        cfg.mlp_mult,
        cfg.n_mels,
        cfg.vocab,
        params as f64 / 1e6
    );

    // Build the training set: real (audio,text) clips from a manifest, else a synthetic
    // smoke batch. Each entry is (logmel tensor [T,n_mels], CTC label ids).
    let train_set: Vec<(Tensor, Vec<usize>, String)> = if let Some(m) = &manifest {
        println!("\ndata: manifest {m} (frontend: {} mels)", fe.n_mels);
        let exs = dataset::load_examples(m, &fe)?;
        if exs.is_empty() {
            anyhow::bail!("no usable examples in {m}");
        }
        let frames: usize = exs.iter().map(|e| e.frames.len()).sum();
        println!(
            "  {} clips, {frames} frames ({:.1}s of audio)",
            exs.len(),
            frames as f32 * 0.01
        );
        exs.iter()
            .map(|e| {
                println!("   {} ({} frames) → {:?}", e.source, e.frames.len(), e.text);
                Ok((
                    frames_to_tensor(&e.frames, &dev)?,
                    e.labels.clone(),
                    e.text.clone(),
                ))
            })
            .collect::<anyhow::Result<_>>()?
    } else {
        println!("\nno --manifest: synthetic smoke batch (random logmel → fixed targets)");
        let targets: Vec<Vec<usize>> =
            vec![vec![1, 2, 3, 2], vec![5, 5, 1, 9], vec![2, 14, 14, 8, 1]];
        targets
            .into_iter()
            .enumerate()
            .map(|(i, t)| {
                let x = Tensor::randn(0f32, 1.0, (24, cfg.n_mels), &dev)?
                    .affine(1.0, i as f64 * 0.01)?;
                Ok((x, t, String::new()))
            })
            .collect::<anyhow::Result<_>>()?
    };

    let mut opt = AdamW::new(
        varmap.all_vars(),
        ParamsAdamW {
            lr,
            ..Default::default()
        },
    )?;
    println!(
        "\ntraining {} example(s), {steps} steps, lr={lr} (CTC loss):",
        train_set.len()
    );
    let mut first = 0f32;
    let train_t0 = std::time::Instant::now();
    for step in 0..=steps {
        let mut loss = Tensor::zeros((), candle_core::DType::F32, &dev)?;
        for (x, tgt, _) in &train_set {
            let logits = model.forward(x)?;
            loss = (loss
                + logits.apply_op1(CtcOp {
                    target: tgt.clone(),
                })?)?;
        }
        opt.backward_step(&loss)?;
        let l = loss.to_scalar::<f32>()? / train_set.len() as f32;
        if step == 0 {
            first = l;
        }
        if step % 50 == 0 {
            println!("  step {step:>3}  mean ctc_loss = {l:.4}");
        }
    }
    println!(
        "  ({:.1} ms/step, loop only)",
        train_t0.elapsed().as_secs_f64() * 1e3 / (steps + 1) as f64
    );

    // Greedy-decode each example and compare to its target.
    let mut all_ok = true;
    for (x, tgt, text) in &train_set {
        let logits = model.forward(x)?.to_vec2::<f32>()?;
        let decoded = greedy_collapse(&logits);
        let ok = &decoded == tgt;
        all_ok &= ok;
        let hyp: String = decoded
            .iter()
            .filter_map(|&i| vocalize::decode::idx_to_char(i))
            .collect();
        if text.is_empty() {
            println!(
                "  decoded {decoded:?} (target {tgt:?}) {}",
                if ok { "✓" } else { "✗" }
            );
        } else {
            println!("  {:?} → {hyp:?} {}", text, if ok { "✓" } else { "✗" });
        }
    }
    println!("\nmean loss {first:.3} → final.");
    if all_ok {
        println!("✅ config-S trains end-to-end in pure Rust on CPU — pipeline validated.");
    } else {
        println!(
            "⚠️ some examples didn't fully converge (loss should still have dropped sharply)."
        );
    }
    Ok(())
}

/// Greedy CTC collapse over raw logits → label ids (blank=0 dropped, repeats merged).
fn greedy_collapse(logits: &[Vec<f32>]) -> Vec<usize> {
    let mut out = Vec::new();
    let mut prev = usize::MAX;
    for row in logits {
        let best = row
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(i, _)| i)
            .unwrap();
        if best != prev && best != 0 {
            out.push(best);
        }
        prev = best;
    }
    out
}
