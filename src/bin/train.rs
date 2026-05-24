//! Pure-Rust trainer (candle) — proof that the training loop closes end-to-end:
//! candle autograd through a diagonal-SSM model + our `vocalize::ctc` loss injected as
//! a custom op + AdamW. This binary overfits a single synthetic example on CPU; if the
//! CTC loss drives toward ~0, the whole pure-Rust training path works. GPU is later just
//! a device change (build with the `cuda` feature on the 3060).
//!
//!   cargo run --release --bin train
//!
//! This is the smoke test for the recipe in docs/streaming-ssm-spec.md §7.

use candle_core::{CpuStorage, CustomOp1, Device, Layout, Result, Shape, Tensor};
use candle_nn::{ops::sigmoid, AdamW, Linear, Module, Optimizer, ParamsAdamW, VarBuilder, VarMap};
use vocalize::ctc::ctc_loss;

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
        let rows: Vec<Vec<f32>> = (0..t).map(|i| data[off + i * v..off + (i + 1) * v].to_vec()).collect();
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

/// Minimal streaming model: in_proj → diagonal SSM (O(1) state) → ReLU → CTC head.
/// The same shape the spec scales up; here it's tiny so the CPU smoke test is instant.
struct Model {
    in_proj: Linear,
    decay: Tensor, // trainable SSM decay logits [d]; a = sigmoid(decay)
    head: Linear,
    d: usize,
}

impl Model {
    fn new(n_mels: usize, d: usize, vocab: usize, vb: VarBuilder) -> Result<Self> {
        let in_proj = candle_nn::linear(n_mels, d, vb.pp("in_proj"))?;
        let decay = vb.get_with_hints(d, "ssm_decay", candle_nn::Init::Const(0.0))?;
        let head = candle_nn::linear(d, vocab, vb.pp("head"))?;
        Ok(Self { in_proj, decay, head, d })
    }

    /// x: [T, n_mels] → logits [T, vocab]. Sequential SSM scan (O(1) state per step).
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let t = x.dim(0)?;
        let u = self.in_proj.forward(x)?; // [T, d]
        let a = sigmoid(&self.decay)?; // [d]
        let one_minus_a = a.affine(-1.0, 1.0)?; // 1 - a
        let mut h = Tensor::zeros(self.d, x.dtype(), x.device())?;
        let mut hs = Vec::with_capacity(t);
        for ti in 0..t {
            let u_t = u.narrow(0, ti, 1)?.squeeze(0)?; // [d]
            h = (a.mul(&h)? + one_minus_a.mul(&u_t)?)?; // h = a*h + (1-a)*u
            hs.push(h.clone());
        }
        let h_seq = Tensor::stack(&hs, 0)?; // [T, d]
        self.head.forward(&h_seq.relu()?) // [T, vocab]
    }
}

fn main() -> Result<()> {
    // CPU on the laptop; CUDA on the 3060 when built with `--features cuda`.
    let dev = Device::cuda_if_available(0)?;
    println!("device: {dev:?}");
    let (n_mels, d, vocab, t) = (16usize, 32usize, 6usize, 30usize);
    let target = vec![1usize, 2, 3, 2]; // arbitrary label sequence to overfit

    // Fixed random input to memorize → target.
    let x = Tensor::randn(0f32, 1.0, (t, n_mels), &dev)?;

    let varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, candle_core::DType::F32, &dev);
    let model = Model::new(n_mels, d, vocab, vb)?;
    let mut opt = AdamW::new(varmap.all_vars(), ParamsAdamW { lr: 0.05, ..Default::default() })?;

    println!("pure-Rust candle trainer — overfitting one example (CTC loss)");
    let mut first = 0f32;
    for step in 0..=300 {
        let logits = model.forward(&x)?;
        let loss = logits.apply_op1(CtcOp { target: target.clone() })?;
        opt.backward_step(&loss)?;
        let l = loss.to_scalar::<f32>()?;
        if step == 0 {
            first = l;
        }
        if step % 50 == 0 {
            println!("  step {step:>3}  ctc_loss = {l:.4}");
        }
    }

    // Check the model now greedily decodes the target.
    let logits = model.forward(&x)?.to_vec2::<f32>()?;
    let decoded = greedy_collapse(&logits);
    println!("first loss {first:.3} → final, decoded path ids: {decoded:?} (target {target:?})");
    if decoded == target {
        println!("✅ trainer learned the alignment — pure-Rust CTC training loop works.");
    } else {
        println!("⚠️ decoded != target (loss should still have dropped sharply).");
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
