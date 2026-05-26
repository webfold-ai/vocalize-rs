//! Pure-Rust trainer (candle) for the streaming SSM acoustic model (config-S, §4).
//!
//!   cargo run --release --bin train                                  # synthetic smoke
//!   cargo run --release --bin train -- --manifest train.tsv \         # real corpus
//!       --eval dev.tsv --epochs 12 --batch 8 --save model.safetensors
//!   cargo run --release --features cuda --bin train -- …              # on the 3060
//!
//! Features: global CMVN (input normalization) + SpecAugment (both on by default;
//! `--no-cmvn` / `--no-specaug` to disable). Device is auto-selected
//! (`Device::cuda_if_available`); the scan falls back to the candle-native path on CUDA
//! (the fused scan is a CPU custom op) and CTC runs on CPU on either device. Diagnostics:
//! `--logit-match` (train≡infer), `--bench-scan` (scan A/B).

use candle_core::{CpuStorage, CustomOp1, CustomOp2, Device, Layout, Result, Shape, Tensor};
use candle_nn::{
    ops::{sigmoid, silu},
    AdamW, LayerNorm, Linear, Module, Optimizer, ParamsAdamW, VarBuilder, VarMap,
};
use vocalize::arch::{self, Backend, Lin, Norm};
use vocalize::ctc::ctc_loss;
use vocalize::dataset;
use vocalize::dsp::MelFrontend;
use vocalize::model::{AcousticModel, VOCAB};
use vocalize::scan::{scan_backward_batch, scan_forward_batch};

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
        // u is [T,d] (per-clip, b=1) or [B,T,d] (batched).
        let dims = u_l.shape().dims();
        let (b, t) = match dims.len() {
            2 => (1usize, dims[0]),
            3 => (dims[0], dims[1]),
            n => candle_core::bail!("scan: u must be rank 2 or 3, got {n}"),
        };
        let a = &a_s.as_slice::<f32>()?[a_l.start_offset()..a_l.start_offset() + d];
        let u = &u_s.as_slice::<f32>()?[u_l.start_offset()..u_l.start_offset() + b * t * d];
        Ok((
            CpuStorage::F32(scan_forward_batch(a, u, b, t, d)),
            u_l.shape().clone(),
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
        let dims = u.dims();
        let (b, t) = if dims.len() == 3 {
            (dims[0], dims[1])
        } else {
            (1, dims[0])
        };
        // Flatten to one Vec each; reuse the forward output `res` as h.
        let a_v = a.to_vec1::<f32>()?;
        let u_v = u.flatten_all()?.to_vec1::<f32>()?;
        let h_v = res.flatten_all()?.to_vec1::<f32>()?;
        let g_v = grad_h.flatten_all()?.to_vec1::<f32>()?;
        let (ga, gu) = scan_backward_batch(&a_v, &u_v, &h_v, &g_v, b, t, d);
        let dev = a.device();
        Ok((
            Some(Tensor::from_vec(ga, (d,), dev)?),
            Some(Tensor::from_vec(gu, u.shape().clone(), dev)?),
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

/// Clip gradients to a global L2 norm (in place in the GradStore), the standard stabilizer for
/// larger models — a single loss spike sent d=512 to NaN at ep2. Returns the pre-clip global
/// norm (for logging/tuning); a NaN norm signals non-finite grads so the caller skips the step.
/// `max_norm <= 0` disables clipping.
fn clip_grad_norm(
    grads: &mut candle_core::backprop::GradStore,
    vars: &[candle_core::Var],
    max_norm: f64,
) -> Result<f32> {
    let mut total = 0f64;
    for v in vars {
        if let Some(g) = grads.get(v.as_tensor()) {
            total += g.sqr()?.sum_all()?.to_scalar::<f32>()? as f64;
        }
    }
    let norm = total.sqrt();
    if max_norm > 0.0 && norm.is_finite() && norm > max_norm {
        let scale = max_norm / (norm + 1e-6);
        for v in vars {
            if let Some(g) = grads.get(v.as_tensor()).cloned() {
                grads.insert(v.as_tensor(), g.affine(scale, 0.0)?);
            }
        }
    }
    Ok(norm as f32)
}

/// Numerically-stable `log(exp(a)+exp(b))` for two equally-shaped tensors (candle ops).
fn logaddexp_t(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let m = a.maximum(b)?;
    (((a - &m)?.exp()? + (b - &m)?.exp()?)?.log()? + &m)
}

/// **Fully on-device CTC loss** (candle ops, autograd backward) — no GPU↔CPU round-trip.
/// Batched, variable-length, log-space forward α recurrence; the loss is `Σ_b −logaddexp(
/// α_b[S_b−1], α_b[S_b−2])`. The whole training step (forward, this CTC, backward, opt) then
/// stays GPU-resident, so the GPU never idles waiting on a host DP. Verified bit-for-bit
/// against the CPU `vocalize::ctc::ctc_loss` in `tests::ctc_gpu_matches_cpu`. `logits`:[B,T,V].
fn ctc_loss_gpu(logits: &Tensor, targets: &[Vec<usize>], lens: &[usize]) -> Result<Tensor> {
    let (b, tmax, _v) = logits.dims3()?;
    let dev = logits.device();
    let neg = -1e30f32; // finite −∞ surrogate (stable through exp/log)
    let umax = targets.iter().map(|t| t.len()).max().unwrap_or(0);
    let s = 2 * umax + 1; // extended-sequence width (padded to the batch max)

    // Host-side per-clip index/mask tensors for the extended label sequence l'.
    let mut labidx = vec![0i64; b * s]; // l'[b][k] vocab index (for the gather), 0-padded
    let mut init0 = vec![neg; b * s]; // α_0 (only k=0,1 are valid starts)
    let mut skip = vec![0f32; b * s]; // 1 where the s−2 (skip-blank) transition is allowed
    let mut fin = vec![0i64; b * 2]; // [S_b−1, S_b−2] per clip (final positions to read)
    for bi in 0..b {
        let u = targets[bi].len();
        let sb = 2 * u + 1;
        for k in 0..sb {
            let lab = if k % 2 == 0 { 0 } else { targets[bi][k / 2] };
            labidx[bi * s + k] = lab as i64;
            if k >= 2 {
                let lab2 = if (k - 2) % 2 == 0 { 0 } else { targets[bi][(k - 2) / 2] };
                if lab != 0 && lab != lab2 {
                    skip[bi * s + k] = 1.0;
                }
            }
        }
        fin[bi * 2] = (sb - 1) as i64;
        fin[bi * 2 + 1] = (sb - 2) as i64;
    }

    let lp = candle_nn::ops::log_softmax(logits, 2)?; // [B,T,V]
    let idx = Tensor::from_vec(labidx, (b, s), dev)?;
    let idx_bts = idx.unsqueeze(1)?.broadcast_as((b, tmax, s))?.contiguous()?;
    let y = lp.gather(&idx_bts, 2)?; // y[b,t,k] = lp[b,t, l'[b,k]]   [B,T,S]

    let skip_t = Tensor::from_vec(skip, (b, s), dev)?; // [B,S]
    let neg_col = Tensor::full(neg, (b, 1), dev)?;
    let neg2 = Tensor::full(neg, (b, 2), dev)?;

    // α_0: start mass only at k=0 (blank) and k=1 (first label); init0 sets those to y_0, rest −∞.
    for bi in 0..b {
        init0[bi * s] = 0.0; // will add y[:,0,0]
        if s > 1 {
            init0[bi * s + 1] = 0.0;
        } else {
            // s==1 (empty target unreachable here)
        }
    }
    let start_mask = Tensor::from_vec(init0, (b, s), dev)?; // 0 at valid starts, −∞ elsewhere
    let mut alpha = (y.narrow(1, 0, 1)?.squeeze(1)? + &start_mask)?; // [B,S]

    let lens_t = Tensor::from_vec(lens.iter().map(|&l| l as f32).collect::<Vec<_>>(), (b, 1), dev)?;
    for t in 1..tmax {
        // shift1[:,k] = α[:,k−1] (−∞ at k=0); shift2[:,k] = α[:,k−2] (−∞ at k<2), gated by skip.
        let shift1 = Tensor::cat(&[&neg_col, &alpha.narrow(1, 0, s - 1)?], 1)?;
        let shift2_raw = Tensor::cat(&[&neg2, &alpha.narrow(1, 0, s - 2)?], 1)?;
        // skip-gate: where skip==0, force −∞.
        let shift2 = ((&shift2_raw * &skip_t)? + (skip_t.affine(-1.0, 1.0)? * neg as f64)?)?;
        let a = logaddexp_t(&logaddexp_t(&alpha, &shift1)?, &shift2)?;
        let a = (a + y.narrow(1, t, 1)?.squeeze(1)?)?; // [B,S]
        // Length mask: only advance clips where t < len[b]; else freeze α (clip already ended).
        let active = lens_t.broadcast_as((b, s))?.ge(&Tensor::full(t as f32 + 0.5, (b, s), dev)?)?;
        alpha = active.where_cond(&a, &alpha)?;
    }

    // loss[b] = −logaddexp(α[b, S_b−1], α[b, S_b−2]); sum over the batch (matches CtcBatchOp).
    let fin_t = Tensor::from_vec(fin, (b, 2), dev)?;
    let finals = alpha.gather(&fin_t, 1)?; // [B,2]
    let logp = logaddexp_t(&finals.narrow(1, 0, 1)?, &finals.narrow(1, 1, 1)?)?; // [B,1]
    logp.sum_all()?.neg()
}

/// **Batched CTC over a padded `[B,Tmax,V]` minibatch — one custom-op node.** `cpu_fwd`
/// runs `ctc_loss` ONCE per clip (in parallel over B via rayon, on each clip's valid
/// `lens[b]` frames), sums the losses, and caches the `[B,Tmax,V]` gradient; `bwd` returns
/// the cache. Two wins over the per-clip `CtcOp`: the forward-backward DP runs **once** (the
/// old op recomputed it in `bwd`), and it runs **across all cores** — CTC was the measured
/// per-step bottleneck (the model sat at 0% GPU waiting on it). Also one GPU→CPU copy, not B.
struct CtcBatchOp {
    targets: Vec<Vec<usize>>,
    lens: Vec<usize>,
    grad: std::sync::Mutex<Option<Vec<f32>>>,
}

impl CustomOp1 for CtcBatchOp {
    fn name(&self) -> &'static str {
        "ctc_loss_batch"
    }

    fn cpu_fwd(&self, storage: &CpuStorage, layout: &Layout) -> Result<(CpuStorage, Shape)> {
        use rayon::prelude::*;
        let (b, tmax, v) = layout.shape().dims3()?;
        let data = storage.as_slice::<f32>()?;
        let off = layout.start_offset();
        // Per clip: ctc_loss on its valid [lens[bi], V] slice — parallel over the batch.
        let per_clip: Vec<(f32, Vec<f32>)> = (0..b)
            .into_par_iter()
            .map(|bi| {
                let len = self.lens[bi];
                let base = off + bi * tmax * v;
                let rows: Vec<Vec<f32>> = (0..len)
                    .map(|ti| data[base + ti * v..base + (ti + 1) * v].to_vec())
                    .collect();
                let out = ctc_loss(&rows, &self.targets[bi]);
                (out.loss, out.grad_logits.into_iter().flatten().collect())
            })
            .collect();
        // Sum losses; scatter each clip's grad into the padded [B,Tmax,V] buffer (pad = 0).
        let mut grad = vec![0f32; b * tmax * v];
        let mut total = 0f32;
        for (bi, (loss, gflat)) in per_clip.into_iter().enumerate() {
            total += loss;
            let base = bi * tmax * v;
            grad[base..base + gflat.len()].copy_from_slice(&gflat);
        }
        *self.grad.lock().unwrap() = Some(grad);
        Ok((CpuStorage::F32(vec![total]), Shape::from(())))
    }

    fn bwd(&self, arg: &Tensor, _res: &Tensor, grad_res: &Tensor) -> Result<Option<Tensor>> {
        let dims = arg.shape().clone();
        let grad = self
            .grad
            .lock()
            .unwrap()
            .take()
            .ok_or_else(|| candle_core::Error::Msg("CtcBatchOp: cpu_fwd must run before bwd".into()))?;
        let g = Tensor::from_vec(grad, dims, arg.device())?;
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

/// Frame-stacking subsampler: group every `s` consecutive frames along time into one vector,
/// so `[..,T,M] → [..,T/s, s·M]` (the trailing `T mod s` frames are dropped). Pure reshape (no
/// params, deterministic), so the f32 inference path reproduces it exactly. `s = 1` is identity.
fn stack_frames(x: &Tensor, s: usize) -> Result<Tensor> {
    if s <= 1 {
        return Ok(x.clone());
    }
    let dims = x.dims().to_vec();
    match dims.len() {
        2 => {
            let (t, m) = (dims[0], dims[1]);
            let t2 = (t / s) * s;
            x.narrow(0, 0, t2)?.reshape((t2 / s, s * m))
        }
        3 => {
            let (b, t, m) = (dims[0], dims[1], dims[2]);
            let t2 = (t / s) * s;
            x.narrow(1, 0, t2)?.reshape((b, t2 / s, s * m))
        }
        n => candle_core::bail!("stack_frames: expected rank 2 or 3, got {n}"),
    }
}

/// Memory-frugal cumulative sum over the time axis (dim 1) of a `[B,T,P]` tensor, in chunks
/// of `L`. candle's `cumsum` materializes a full `[T,T]` triangular matrix and matmuls by it —
/// for T≈1400 that OOMs an 8GB GPU (it's how the first rotor run died). Blocked scan instead:
/// an `[L,L]` within-chunk inclusive cumsum (one matmul) plus the exclusive prefix of the
/// per-chunk totals (an `[nc,nc]` matmul), `nc = ⌈T/L⌉`. Both matrices are tiny; the result is
/// the exact cumsum, autograd-tracked and device-agnostic (same trick as `chunked_scan`).
fn chunked_cumsum(x: &Tensor, l: usize) -> Result<Tensor> {
    let (b, t, p) = x.dims3()?;
    let (dev, dt) = (x.device(), x.dtype());
    let nc = t.div_ceil(l);
    let tp = nc * l;
    let xp = if tp > t { x.pad_with_zeros(1, 0, tp - t)? } else { x.clone() };
    let xc = xp.reshape((b, nc, l, p))?; // [B,nc,L,P]
    // within-chunk inclusive cumsum: tri_incl[i,j]=1 for i≥j → (tri_incl @ x)[i] = Σ_{j≤i} x[j]
    let mut incl = vec![0f32; l * l];
    for i in 0..l {
        for j in 0..=i {
            incl[i * l + j] = 1.0;
        }
    }
    let tri_incl = Tensor::from_vec(incl, (1, 1, l, l), dev)?.to_dtype(dt)?;
    let within = tri_incl.broadcast_matmul(&xc)?; // [B,nc,L,P]
    // per-chunk sum (last row of inclusive cumsum); .contiguous() — narrow/squeeze is a view
    // and cuBLAS matmul rejects non-contiguous operands (CPU matmul tolerates it, so the unit
    // test passed but the GPU run errored).
    let totals = within.narrow(2, l - 1, 1)?.squeeze(2)?.contiguous()?; // [B,nc,P]
    // exclusive prefix of chunk totals: tri_excl[c,c']=1 for c'<c
    let mut excl = vec![0f32; nc * nc];
    for c in 0..nc {
        for cp in 0..c {
            excl[c * nc + cp] = 1.0;
        }
    }
    let tri_excl = Tensor::from_vec(excl, (nc, nc), dev)?
        .to_dtype(dt)?
        .broadcast_as((b, nc, nc))?
        .contiguous()?; // [B,nc,nc], explicit so both matmul operands are contiguous
    let offsets = tri_excl.matmul(&totals)?; // [B,nc,nc]·[B,nc,P] = [B,nc,P]
    let out = within
        .broadcast_add(&offsets.unsqueeze(2)?)? // add chunk offset across L
        .reshape((b, tp, p))?;
    if tp > t {
        Ok(out.narrow(1, 0, t)?)
    } else {
        Ok(out)
    }
}

/// **Parallel damped-rotor recurrence** `ψ_t = ρ⊙R(θ_t)ψ_{t-1} + (1−ρ)⊙u_t` — input-selective
/// rotation plus per-plane decay (recency + bounded state; the pure unitary ρ=1 form diverged).
/// Factor the rotation out: `ψ_t = R(Φ_t)·S_t`, `S_t = ρS_{t-1} + (1−ρ)R(−Φ_t)u_t`, `Φ=cumsum θ`
/// — so `S` is a plain diagonal decay-scan on the de-rotated input, and the whole thing is
/// cumsum + the proven `chunked_scan` + pointwise rotations (pure candle ops, CUDA-ready,
/// autograd-tracked, no hand-written backward). Equivalence proved in `rotor::tests`. `θ`,`ρ`:
/// `[..,d/2]` (ρ per plane); `u`: `[..,d]` → `ψ`: `[..,d]`; planes pair channels `(2k, 2k+1)`.
fn parallel_rotor(theta: &Tensor, u: &Tensor, rho: &Tensor) -> Result<Tensor> {
    let r2 = u.dims().len() == 2; // accept per-clip [T,·]; work batched [B,T,·]
    let theta = if r2 { theta.unsqueeze(0)? } else { theta.clone() };
    let u = if r2 { u.unsqueeze(0)? } else { u.clone() };
    let (bs, t, d) = u.dims3()?;
    let p = d / 2;
    let l = 64; // chunk size (bounds memory; see chunked_cumsum / chunked_scan)
    let phi = chunked_cumsum(&theta, l)?; // Φ_t = cumsum_t θ      [B,T,p]
    let (cos, sin) = (phi.cos()?, phi.sin()?);
    let u3 = u.reshape((bs, t, p, 2))?; // split planes → ux,uy [B,T,p]
    let ux = u3.narrow(3, 0, 1)?.squeeze(3)?;
    let uy = u3.narrow(3, 1, 1)?.squeeze(3)?;
    // w_t = R(−Φ_t) u_t : wx = cosΦ·ux + sinΦ·uy ; wy = −sinΦ·ux + cosΦ·uy
    let wx = ((&cos * &ux)? + (&sin * &uy)?)?;
    let wy = ((&cos * &uy)? - (&sin * &ux)?)?;
    // S_t = ρS_{t-1} + (1−ρ)w_t — the diagonal decay-scan (chunked, GPU-proven)
    let sx = chunked_scan(rho, &wx, l)?;
    let sy = chunked_scan(rho, &wy, l)?;
    // ψ_t = R(Φ_t)·S_t : px = cosΦ·sx − sinΦ·sy ; py = sinΦ·sx + cosΦ·sy
    let px = ((&cos * &sx)? - (&sin * &sy)?)?;
    let py = ((&sin * &sx)? + (&cos * &sy)?)?;
    let psi = Tensor::stack(&[px, py], 3)?.reshape((bs, t, d))?; // re-interleave planes
    if r2 {
        Ok(psi.squeeze(0)?)
    } else {
        Ok(psi)
    }
}

/// Chunked/parallel diagonal-SSM scan, pure candle ops (device-agnostic → runs fast on
/// CUDA, unlike the CPU-only fused op). Splits `T` into chunks of `L`:
///   h_{s+i} = a^{i+1}·H_prev + Σ_{j≤i} a^{i-j}·b_{s+j},   b = (1−a)·u
/// The intra-chunk term is a per-channel `[L,L]` decay-matrix **matmul** (parallel over
/// i and the batch); only the `T/L` chunk-end states are carried sequentially. Turns the
/// O(T) tiny-op scan into a handful of big matmuls + an O(T/L) carry.
fn chunked_scan(a: &Tensor, u: &Tensor, l: usize) -> Result<Tensor> {
    let (bsz, t, d) = u.dims3()?;
    let (dev, dt) = (u.device(), u.dtype());
    let b = u.broadcast_mul(&a.affine(-1.0, 1.0)?)?; // (1−a)⊙u  [B,T,d]
    let nc = t.div_ceil(l);
    let tp = nc * l;
    let b = if tp > t { b.pad_with_zeros(1, 0, tp - t)? } else { b };
    let bc = b.reshape((bsz, nc, l, d))?; // [B,nc,L,d]

    let lna = a.log()?; // [d]
    // decay matrix M[c,i,j] = a_c^(i-j) for i≥j else 0
    let mut em = vec![0f32; l * l];
    let mut tri = vec![0f32; l * l];
    for i in 0..l {
        for j in 0..l {
            em[i * l + j] = i as f32 - j as f32;
            if i >= j {
                tri[i * l + j] = 1.0;
            }
        }
    }
    let em = Tensor::from_vec(em, (1, l, l), dev)?.to_dtype(dt)?;
    let tri = Tensor::from_vec(tri, (1, l, l), dev)?.to_dtype(dt)?;
    let m = lna
        .reshape((d, 1, 1))?
        .broadcast_mul(&em)?
        .exp()?
        .broadcast_mul(&tri)?
        .contiguous()?; // [d,L,L]

    // intra[b,c,i,:] = Σ_j M[:,i,j]·b[b,c,j,:]  — per-channel [L,L]@[L,N] matmul
    let x = bc.permute((3, 0, 1, 2))?.reshape((d, bsz * nc, l))?.transpose(1, 2)?.contiguous()?; // [d,L,B·nc]
    let intra = m.matmul(&x)?; // [d,L,B·nc]
    let intra = intra
        .transpose(1, 2)?
        .reshape((d, bsz, nc, l))?
        .permute((1, 2, 3, 0))?
        .contiguous()?; // [B,nc,L,d]

    // chunk-end carry: H_c = a^L·H_{c-1} + intra[:,:,L-1,:]; H_prev[c] = H_{c-1} (enters chunk c)
    let last_intra = intra.narrow(2, l - 1, 1)?.squeeze(2)?; // [B,nc,d]
    let a_l = lna.affine(l as f64, 0.0)?.exp()?; // a^L  [d]
    let mut hstate = Tensor::zeros((bsz, d), dt, dev)?;
    let mut h_prevs = Vec::with_capacity(nc);
    for c in 0..nc {
        h_prevs.push(hstate.clone());
        let li = last_intra.narrow(1, c, 1)?.squeeze(1)?; // [B,d]
        hstate = (a_l.broadcast_mul(&hstate)? + li)?;
    }
    let h_prev = Tensor::stack(&h_prevs, 1)?; // [B,nc,d]

    // pw[i,:] = a^(i+1)  → carry[b,c,i,:] = pw[i]·H_prev[b,c,:]
    let ip1: Vec<f32> = (0..l).map(|i| (i + 1) as f32).collect();
    let pw = Tensor::from_vec(ip1, (l, 1), dev)?
        .to_dtype(dt)?
        .broadcast_mul(&lna.reshape((1, d))?)?
        .exp()?; // [L,d]
    let carry = h_prev.reshape((bsz, nc, 1, d))?.broadcast_mul(&pw.reshape((1, 1, l, d))?)?; // [B,nc,L,d]

    let h = (intra + carry)?.reshape((bsz, tp, d))?;
    if tp > t {
        h.narrow(1, 0, t)
    } else {
        Ok(h)
    }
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

    // Batched A/B: fused custom-op (rayon over batch) vs chunked/parallel scan, [B,T,d].
    let (bsz, breps) = (8usize, 100usize);
    for bt in [200usize, 800usize] {
        let ub = vb.get_with_hints(
            (bsz, bt, d),
            &format!("ub{bt}"),
            candle_nn::Init::Randn {
                mean: 0.0,
                stdev: 1.0,
            },
        )?;
        println!("batched scan A/B (B={bsz}, T={bt}, d={d}, {breps} reps, fwd+bwd):");
        for (name, chunked) in [("fused", false), ("chunked", true)] {
            let run = || -> Result<f32> {
                let a = sigmoid(&a_logit)?;
                let h = if chunked {
                    chunked_scan(&a, &ub, 64)?
                } else {
                    fused_scan(&a, &ub)?
                };
                let loss = h.sqr()?.sum_all()?;
                let grads = loss.backward()?;
                grads.get(&ub).map(|g| g.sum_all()).transpose()?;
                loss.to_scalar::<f32>()
            };
            for _ in 0..5 {
                run()?;
            }
            let t0 = Instant::now();
            for _ in 0..breps {
                run()?;
            }
            let ms = t0.elapsed().as_secs_f64() * 1e3 / breps as f64;
            println!("  {name:>7}: {ms:.3} ms / fwd+bwd");
        }
    }
    Ok(())
}

/// Verify the chunked/parallel scan reproduces the exact sequential recurrence (the fused
/// op) across several chunk lengths and shapes — including `L` that doesn't divide `T`.
/// This is the GPU scan, so getting the decay-matrix / carry algebra right matters.
fn check_chunked(dev: &Device) -> anyhow::Result<()> {
    use vocalize::scan::scan_forward_batch;
    println!("check-chunked: chunked/parallel scan ({dev:?}) vs pure-Rust sequential recurrence");
    // Ground truth is the CPU pure-Rust scan; chunked runs on `dev` (CUDA when built
    // --features cuda), so this validates the actual device kernels, not just the math.
    let mut rng = 0x9e3779b97f4a7c15u64;
    let mut rand = |lo: f32, hi: f32| {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        lo + (hi - lo) * ((rng >> 40) as f32 / (1u32 << 24) as f32)
    };
    let mut worst = 0f32;
    for &(bsz, t, d, l) in &[
        (1usize, 100usize, 8usize, 16usize), // L divides T
        (3, 97, 16, 16),                     // L does NOT divide T (padding path)
        (2, 200, 192, 64),                   // config-S-ish d, realistic L
        (4, 13, 4, 64),                      // T < L (single padded chunk)
    ] {
        let a_vec: Vec<f32> = (0..d).map(|_| rand(0.05, 0.95)).collect(); // decay in (0,1)
        let u_vec: Vec<f32> = (0..bsz * t * d).map(|_| rand(-1.0, 1.0)).collect();
        let seq = scan_forward_batch(&a_vec, &u_vec, bsz, t, d); // ground truth (CPU Rust)
        let a = Tensor::from_vec(a_vec, d, dev)?;
        let u = Tensor::from_vec(u_vec, (bsz, t, d), dev)?;
        let chk = chunked_scan(&a, &u, l)?.flatten_all()?.to_vec1::<f32>()?;
        let diff = seq
            .iter()
            .zip(&chk)
            .map(|(s, c)| (s - c).abs())
            .fold(0f32, f32::max);
        println!("  B={bsz:>2} T={t:>3} d={d:>3} L={l:>2} → max |Δ| = {diff:.2e}");
        worst = worst.max(diff);
    }
    if worst < 1e-3 {
        println!("✅ chunked scan ≡ sequential (worst |Δ| = {worst:.2e})");
        Ok(())
    } else {
        anyhow::bail!("chunked scan diverges from sequential: worst |Δ| = {worst:.3e}")
    }
}

/// Verify train≡infer: save a random candle config-S model, load it into the hand-rolled
/// pure-Rust `vocalize::model::AcousticModel`, and confirm both produce the same logits
/// on the same input. If this passes, what `bin/train` optimizes is what the runtime runs.
fn logit_match(dev: &Device) -> anyhow::Result<()> {
    use vocalize::model::AcousticModel;
    let t = 16usize;

    println!("logit-match: candle (train) vs hand-rolled model.rs (infer)");
    // Gate every architectural variant: diagonal SSM, rotor, and frame-stacking subsampling.
    // Each builds a candle model, saves it, reloads via the f32 inference path, compares logits.
    // (label, rotor, subsample, n_mels)
    for (label, rotor, subsample, n_mels) in [
        ("diagonal    ", false, 1usize, 40usize),
        ("rotor       ", true, 1, 40),
        ("subsample×4 ", false, 4, 80),
    ] {
        let frames: Vec<Vec<f32>> = (0..t)
            .map(|i| (0..n_mels).map(|j| ((i * 7 + j) as f32 * 0.013).sin() * 0.5).collect())
            .collect();
        let x = frames_to_tensor(&frames, dev)?;
        let mut cfg = Config::small(n_mels, true);
        cfg.rotor = rotor;
        cfg.subsample = subsample;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, candle_core::DType::F32, dev);
        let model = Model::new(&cfg, vb)?;
        let ckpt = std::env::temp_dir().join("vocalize_logitmatch.safetensors");
        let ckpt = ckpt.to_string_lossy().into_owned();
        varmap.save(&ckpt)?;
        let hand = AcousticModel::load_weights(&ckpt)?;
        let _ = std::fs::remove_file(&ckpt);

        let candle_logits = model.forward(&x)?.to_vec2::<f32>()?;
        let hand_logits = hand.forward(&frames);
        let mut max_abs = 0f32;
        for (cr, hr) in candle_logits.iter().zip(&hand_logits) {
            for (c, h) in cr.iter().zip(hr) {
                max_abs = max_abs.max((c - h).abs());
            }
        }
        println!("  [{label}] T={t}→{}, vocab={} → max |Δlogit| = {max_abs:.2e}", candle_logits.len(), cfg.vocab);
        if max_abs >= 1e-3 {
            anyhow::bail!("[{label}] logit mismatch {max_abs:.3e} ≥ 1e-3 — inference math diverges from training");
        }
    }
    println!("✅ train ≡ infer: the runtime model reproduces the trained model's logits (all variants).");
    Ok(())
}

/// Head-to-head test of the claim "we only need the forward pass, no backward pass."
///
/// Same model, same init weights, same synthetic memorization task (overfit a few clips —
/// the yardstick that proved backprop works). Two ways to set the 1.35 M weights:
///   • backprop  — 1 forward + 1 backward per step (exact gradient).
///   • ES        — gradient-FREE: perturb weights, keep what lowers the *forward* CTC loss
///                 (antithetic evolution strategies). Zero backward passes, ever.
/// We report final CTC loss + CER for each, and the forward-pass budget ES spent. If ES
/// fits the data, forward-only training is viable; if it stalls while backprop nails it,
/// the backward pass is doing real, hard-to-replace work.
fn prove_forward_only(dev: &Device, args: &[String]) -> anyhow::Result<()> {
    use candle_core::DType;
    let av = |k: &str| {
        args.windows(2)
            .find(|w| w[0] == k)
            .and_then(|w| w[1].parse::<f64>().ok())
    };
    let bp_steps = av("--bp-steps").map(|x| x as usize).unwrap_or(400);
    let es_steps = av("--es-steps").map(|x| x as usize).unwrap_or(400);
    let es_n = av("--es-n").map(|x| x as usize).unwrap_or(20); // population (antithetic pairs)
    let sigma = av("--es-sigma").unwrap_or(0.05);
    let es_lr = av("--es-lr").unwrap_or(0.2);
    let bp_lr = av("--bp-lr").unwrap_or(3e-3);

    let fe = MelFrontend::new_16k();
    let cfg = Config::small(fe.n_mels, true);

    // Synthetic overfit task: K fixed clips with random features + random target strings.
    let (k, t) = (3usize, 60usize);
    let mut s = 0xC0FFEE_1234u64;
    let rnd = |s: &mut u64| {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        (*s >> 40) as f32 / (1u32 << 24) as f32
    };
    let mut clips: Vec<(Tensor, Vec<usize>)> = Vec::new();
    for _ in 0..k {
        let feats: Vec<f32> = (0..t * fe.n_mels).map(|_| rnd(&mut s) - 0.5).collect();
        let x = Tensor::from_vec(feats, (t, fe.n_mels), dev)?;
        let llen = 4 + (rnd(&mut s) * 4.0) as usize; // 4..7 labels
        let labels: Vec<usize> = (0..llen).map(|_| 1 + (rnd(&mut s) * 27.0) as usize).collect();
        clips.push((x, labels));
    }
    let targets: Vec<String> = clips
        .iter()
        .map(|(_, l)| {
            l.iter()
                .filter_map(|&i| vocalize::decode::idx_to_char(i))
                .collect()
        })
        .collect();

    // One model; both arms reset to the SAME init and mutate these vars in place.
    let varmap = VarMap::new();
    let model = Model::new(&cfg, VarBuilder::from_varmap(&varmap, DType::F32, dev))?;
    let vars = varmap.all_vars();
    // copy(): snapshots need independent storage — Var::set rejects a tensor that shares
    // storage with the variable ("derived from its value").
    let init: Vec<Tensor> = vars.iter().map(|v| v.as_tensor().copy()).collect::<Result<_>>()?;
    let nparams: usize = init.iter().map(|t| t.elem_count()).sum();
    let restore = |vars: &[candle_core::Var], init: &[Tensor]| -> Result<()> {
        for (v, w) in vars.iter().zip(init) {
            v.set(w)?;
        }
        Ok(())
    };

    // Forward-only loss/decode (pure: candle forward + pure-Rust CTC loss; no autograd used).
    let eval = |m: &Model| -> anyhow::Result<(f32, f32)> {
        let (mut loss, mut cer_sum) = (0f32, 0f32);
        for (i, (x, lab)) in clips.iter().enumerate() {
            let rows = m.forward(x)?.to_vec2::<f32>()?;
            loss += ctc_loss(&rows, lab).loss;
            let hyp: String = greedy_collapse(&rows)
                .iter()
                .filter_map(|&j| vocalize::decode::idx_to_char(j))
                .collect();
            cer_sum += cer(&targets[i], &hyp);
        }
        Ok((loss / k as f32, cer_sum / k as f32))
    };

    println!("prove forward-only — config-S {:.2} M params, {k} synthetic clips (T={t})", nparams as f64 / 1e6);
    let (l0, c0) = eval(&model)?;
    println!("  init (untrained, forward only): loss {l0:.3}, CER {:.0}%", c0 * 100.0);

    // ---- Arm A: backprop (forward + backward) ----
    restore(&vars, &init)?;
    let mut opt = AdamW::new(vars.clone(), ParamsAdamW { lr: bp_lr, ..Default::default() })?;
    let xb = Tensor::stack(&clips.iter().map(|(x, _)| x.clone()).collect::<Vec<_>>(), 0)?;
    for step in 0..bp_steps {
        let logits = model.forward_batch(&xb)?;
        let mut loss = Tensor::zeros((), DType::F32, &Device::Cpu)?;
        for (bp, (_, lab)) in clips.iter().enumerate() {
            let lg = logits.narrow(0, bp, 1)?.squeeze(0)?.to_device(&Device::Cpu)?;
            loss = (loss + lg.apply_op1(CtcOp { target: lab.clone() })?)?;
        }
        opt.backward_step(&loss)?;
        if step % 100 == 0 || step == bp_steps - 1 {
            let (l, c) = eval(&model)?;
            println!("  backprop step {step:>4}: loss {l:.4}, CER {:.0}%", c * 100.0);
        }
    }
    let (bp_loss, bp_cer) = eval(&model)?;

    // ---- Arm B: forward-only ES (zero backward passes) ----
    // OpenAI-ES style: antithetic pairs + standardized fitness differences (scale-free →
    // stable regardless of loss magnitude). θ ← θ − (lr/N)·Σ ẑᵢ·εᵢ, ẑ = standardize(L⁺−L⁻).
    restore(&vars, &init)?;
    let mut fwd_evals = 0usize;
    for step in 0..es_steps {
        let base: Vec<Tensor> = vars.iter().map(|v| v.as_tensor().copy()).collect::<Result<_>>()?;
        let mut noises: Vec<Vec<Tensor>> = Vec::with_capacity(es_n);
        let mut diffs: Vec<f32> = Vec::with_capacity(es_n);
        for _ in 0..es_n {
            let noise: Vec<Tensor> = base
                .iter()
                .map(|t| Tensor::randn(0f32, 1.0, t.dims(), dev))
                .collect::<Result<_>>()?;
            for ((v, b), n) in vars.iter().zip(&base).zip(&noise) {
                v.set(&(b + n.affine(sigma, 0.0)?)?)?; // θ + σ·ε
            }
            let lp = eval(&model)?.0;
            for ((v, b), n) in vars.iter().zip(&base).zip(&noise) {
                v.set(&(b - n.affine(sigma, 0.0)?)?)?; // θ − σ·ε
            }
            let lm = eval(&model)?.0;
            fwd_evals += 2 * k;
            diffs.push(lp - lm);
            noises.push(noise);
        }
        // standardize the fitness differences → bounded, scale-free update (no explosion)
        let mean = diffs.iter().sum::<f32>() / es_n as f32;
        let sd = (diffs.iter().map(|d| (d - mean).powi(2)).sum::<f32>() / es_n as f32).sqrt() + 1e-8;
        let mut grad: Vec<Tensor> = base
            .iter()
            .map(|t| Tensor::zeros(t.dims(), DType::F32, dev))
            .collect::<Result<_>>()?;
        for (d, noise) in diffs.iter().zip(&noises) {
            let coef = ((d - mean) / sd) as f64;
            for (g, n) in grad.iter_mut().zip(noise) {
                *g = (&*g + n.affine(coef, 0.0)?)?;
            }
        }
        for ((v, b), g) in vars.iter().zip(&base).zip(&grad) {
            v.set(&(b - g.affine(es_lr / es_n as f64, 0.0)?)?)?;
        }
        if step % 50 == 0 || step == es_steps - 1 {
            let (l, c) = eval(&model)?;
            println!("  ES step {step:>4}: loss {l:.4}, CER {:.0}%  ({fwd_evals} fwd evals)", c * 100.0);
        }
    }
    let (es_loss, es_cer) = eval(&model)?;

    println!("\n=== verdict (overfit {k} clips, {:.2} M params) ===", nparams as f64 / 1e6);
    println!(
        "  backprop      : loss {bp_loss:.4}, CER {:.0}%  in {bp_steps} steps ({} fwd + {} bwd)",
        bp_cer * 100.0,
        bp_steps,
        bp_steps
    );
    println!(
        "  forward-only ES: loss {es_loss:.4}, CER {:.0}%  in {es_steps} steps ({fwd_evals} fwd, 0 bwd)",
        es_cer * 100.0
    );
    Ok(())
}

/// Per-frame logits from a linear readout `W[V,d], b[V]` over reservoir features `f [T][d]`.
fn readout_logits(f: &[Vec<f32>], wq: &[f32], bq: &[f32], d: usize, v: usize) -> Vec<Vec<f32>> {
    f.iter()
        .map(|ft| {
            (0..v)
                .map(|vv| bq[vv] + (0..d).map(|dd| wq[vv * d + dd] * ft[dd]).sum::<f32>())
                .collect()
        })
        .collect()
}

/// Train a linear CTC readout on FIXED reservoir features (forward-only #2): zero backprop
/// through the net. `train`: (features `[T][d]`, labels); `eval`: (features, reference text).
/// Minibatch Adam using CTC's analytical grad-wrt-logits; reports train loss + held-out CER.
fn train_readout(
    train: &[(Vec<Vec<f32>>, Vec<usize>)],
    eval: &[(Vec<Vec<f32>>, String)],
    d: usize,
    v: usize,
    epochs: usize,
    lr: f32,
    batch: usize,
) -> anyhow::Result<()> {
    let (mut wq, mut bq) = (vec![0f32; v * d], vec![0f32; v]);
    let (mut mw, mut vw) = (vec![0f32; v * d], vec![0f32; v * d]);
    let (mut mb, mut vb_) = (vec![0f32; v], vec![0f32; v]);
    let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
    let mut t = 0i32;
    let mut seed = 0x1234_5678u64;
    let eval_cer = |wq: &[f32], bq: &[f32]| -> f32 {
        let mut s = 0f32;
        for (f, text) in eval {
            let rows = readout_logits(f, wq, bq, d, v);
            let hyp: String = greedy_collapse(&rows)
                .iter()
                .filter_map(|&j| vocalize::decode::idx_to_char(j))
                .collect();
            s += cer(text, &hyp);
        }
        100.0 * s / eval.len().max(1) as f32
    };
    for ep in 0..epochs {
        let mut idx: Vec<usize> = (0..train.len()).collect();
        for i in (1..idx.len()).rev() {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            idx.swap(i, (seed as usize) % (i + 1));
        }
        let (mut ep_loss, mut nb) = (0f32, 0usize);
        for chunk in idx.chunks(batch) {
            let (mut gw, mut gb) = (vec![0f32; v * d], vec![0f32; v]);
            let mut bloss = 0f32;
            for &ci in chunk {
                let (f, labels) = &train[ci];
                let rows = readout_logits(f, &wq, &bq, d, v);
                let out = ctc_loss(&rows, labels);
                bloss += out.loss;
                for (gl, ft) in out.grad_logits.iter().zip(f) {
                    for vv in 0..v {
                        gb[vv] += gl[vv];
                        let gr = &mut gw[vv * d..vv * d + d];
                        for dd in 0..d {
                            gr[dd] += gl[vv] * ft[dd];
                        }
                    }
                }
            }
            let inv = 1.0 / chunk.len() as f32;
            t += 1;
            let (bc1, bc2) = (1.0 - b1.powi(t), 1.0 - b2.powi(t));
            for i in 0..v * d {
                let g = gw[i] * inv;
                mw[i] = b1 * mw[i] + (1.0 - b1) * g;
                vw[i] = b2 * vw[i] + (1.0 - b2) * g * g;
                wq[i] -= lr * (mw[i] / bc1) / ((vw[i] / bc2).sqrt() + eps);
            }
            for i in 0..v {
                let g = gb[i] * inv;
                mb[i] = b1 * mb[i] + (1.0 - b1) * g;
                vb_[i] = b2 * vb_[i] + (1.0 - b2) * g * g;
                bq[i] -= lr * (mb[i] / bc1) / ((vb_[i] / bc2).sqrt() + eps);
            }
            ep_loss += bloss * inv;
            nb += 1;
        }
        if eval.is_empty() {
            println!("  epoch {:>3}/{epochs}: train ctc_loss {:.4}", ep + 1, ep_loss / nb as f32);
        } else {
            println!(
                "  epoch {:>3}/{epochs}: train ctc_loss {:.4}, held-out CER {:.1}%",
                ep + 1,
                ep_loss / nb as f32,
                eval_cer(&wq, &bq)
            );
        }
    }
    for (f, text) in eval.iter().take(3) {
        let hyp: String = greedy_collapse(&readout_logits(f, &wq, &bq, d, v))
            .iter()
            .filter_map(|&j| vocalize::decode::idx_to_char(j))
            .collect();
        println!("    ref: {text:?}\n    hyp: {hyp:?}");
    }
    Ok(())
}

/// Reservoir / echo-state test (forward-only #2): the diagonal SSM is a contractive leaky
/// integrator → a natural reservoir (echo-state property by construction). Freeze the
/// randomized blocks as a FIXED feature extractor (one forward pass, features cached) and
/// learn only the `d→V` readout via CTC's own forward-backward gradient — NOT network
/// backprop. Shrinks the learnable set 1.35M → ~5.6k, dodging the variance wall that sank
/// full-net ES. With `--manifest`/`--eval` it runs on a real corpus and reports held-out
/// CER (does a fixed random reservoir have the capacity for speech?); else a synthetic
/// 3-clip overfit sanity check.
fn reservoir(dev: &Device, args: &[String]) -> anyhow::Result<()> {
    use candle_core::DType;
    let arg_val = |k: &str| args.windows(2).find(|w| w[0] == k).map(|w| w[1].clone());
    let manifest = arg_val("--manifest");
    let eval_manifest = arg_val("--eval");
    let epochs: usize = arg_val("--epochs").and_then(|s| s.parse().ok()).unwrap_or(40);
    let lr: f32 = arg_val("--lr").and_then(|s| s.parse().ok()).unwrap_or(0.02);
    let batch: usize = arg_val("--batch").and_then(|s| s.parse().ok()).unwrap_or(16);

    let fe = MelFrontend::new_16k();
    let cfg = Config::small(fe.n_mels, true);
    let (d, v) = (cfg.d, cfg.vocab);

    // Build a RANDOM reservoir: residual projections are zero-init (blocks = identity), so
    // randomize ssm_out/mlp2 to give the frozen net real dynamics to read out from.
    let varmap = VarMap::new();
    let model = Model::new(&cfg, VarBuilder::from_varmap(&varmap, DType::F32, dev))?;
    let scale = 1.0 / (cfg.d as f64).sqrt();
    {
        let data = varmap.data().lock().unwrap();
        for (name, var) in data.iter() {
            if name.contains(".ssm_out.") || name.contains(".mlp2.") {
                var.set(&Tensor::randn(0f32, 1.0, var.dims(), dev)?.affine(scale, 0.0)?)?;
            }
        }
    }
    let np: usize = varmap.all_vars().iter().map(|x| x.elem_count()).sum();
    let feats = |x: &Tensor| -> anyhow::Result<Vec<Vec<f32>>> {
        Ok(model.forward_features(x)?.to_vec2::<f32>()?)
    };

    let (train, eval): (Vec<(Vec<Vec<f32>>, Vec<usize>)>, Vec<(Vec<Vec<f32>>, String)>) =
        if let Some(m) = &manifest {
            let mut exs = dataset::load_examples_cached(m, &fe)?;
            if exs.is_empty() {
                anyhow::bail!("no usable examples in {m}");
            }
            let (mean, inv) = dataset::compute_cmvn(&exs, fe.n_mels);
            dataset::apply_cmvn(&mut exs, &mean, &inv);
            println!("reservoir(corpus): {} train clips, frozen reservoir {:.2} M params, readout {} learnable", exs.len(), np as f64 / 1e6, v * d + v);
            let train = exs
                .iter()
                .map(|e| Ok((feats(&frames_to_tensor(&e.frames, dev)?)?, e.labels.clone())))
                .collect::<anyhow::Result<_>>()?;
            let eval = match &eval_manifest {
                Some(em) => {
                    let mut ev = dataset::load_examples_cached(em, &fe)?;
                    dataset::apply_cmvn(&mut ev, &mean, &inv);
                    println!("  {} held-out eval clips", ev.len());
                    ev.iter()
                        .map(|e| Ok((feats(&frames_to_tensor(&e.frames, dev)?)?, e.text.clone())))
                        .collect::<anyhow::Result<_>>()?
                }
                None => vec![],
            };
            (train, eval)
        } else {
            // Synthetic 3-clip overfit sanity check (no held-out set).
            let mut s = 0xC0FFEE_1234u64;
            let rnd = |s: &mut u64| {
                *s ^= *s << 13;
                *s ^= *s >> 7;
                *s ^= *s << 17;
                (*s >> 40) as f32 / (1u32 << 24) as f32
            };
            let mut train = Vec::new();
            for _ in 0..3 {
                let raw: Vec<f32> = (0..60 * fe.n_mels).map(|_| rnd(&mut s) - 0.5).collect();
                let x = Tensor::from_vec(raw, (60, fe.n_mels), dev)?;
                let llen = 4 + (rnd(&mut s) * 4.0) as usize;
                let labels: Vec<usize> = (0..llen).map(|_| 1 + (rnd(&mut s) * 27.0) as usize).collect();
                train.push((feats(&x)?, labels));
            }
            println!("reservoir(synthetic): 3 overfit clips, frozen reservoir {:.2} M params, readout {} learnable", np as f64 / 1e6, v * d + v);
            (train, vec![])
        };

    train_readout(&train, &eval, d, v, epochs, lr, batch)
}

/// Model size. Config-S: d=192, 6 layers, MLP 2×, ≈1.36 M params. The MLP was 4× (the
/// dominant matmul FLOPs) but profiling put backward gradient-compute at 78% of a CPU
/// step, so the MLP was halved to 2× — ~1.4× faster/step on CPU, ~40% fewer params.
/// `model.rs::load_weights` infers `mlp_mult` from the checkpoint shape, so inference
/// adapts automatically (train≡infer preserved).
#[derive(Clone, Copy)]
struct Config {
    n_mels: usize,
    d: usize,
    layers: usize,
    mlp_mult: usize,
    vocab: usize,
    fused_scan: bool,
    rotor: bool, // temporal mixer: rotor (input-selective) vs diagonal SSM (fixed decay)
    subsample: usize, // frame-stacking factor S: stack S mel frames → 1, so blocks see T/S
}
impl Config {
    /// `n_mels` is taken from the live `dsp` frontend so train and inference agree.
    fn small(n_mels: usize, fused_scan: bool) -> Self {
        Config {
            n_mels,
            d: 192,
            layers: 6,
            mlp_mult: 2,
            vocab: VOCAB,
            fused_scan,
            rotor: false,
            subsample: 1,
        }
    }
}

/// One Conformer-flavored block: a causal diagonal-SSM sub-layer (O(1) state/step)
/// and an MLP sub-layer, each pre-normed with a residual connection.
struct Block {
    ln1: LayerNorm,
    ssm_in: Linear,             // d -> d
    decay: Tensor,              // [d] trainable SSM decay logits; a = sigmoid(decay)
    theta_gen: Option<Linear>,  // d -> d/2 angle generator; Some(..) iff rotor mixer
    ssm_out: Linear,            // d -> d
    ln2: LayerNorm,
    mlp1: Linear, // d -> mlp_mult·d
    mlp2: Linear, // mlp_mult·d -> d
    fused: bool,
    rotor: bool,
}

/// A Linear whose weight+bias start at **zero**. Used for the residual-branch output
/// projections so each block begins as identity (x + 0) — the network starts near the
/// uniform-logit baseline instead of over-confident-wrong, which converges faster/stabler.
fn zero_linear(in_d: usize, out_d: usize, vb: VarBuilder) -> Result<Linear> {
    let w = vb.get_with_hints((out_d, in_d), "weight", candle_nn::Init::Const(0.0))?;
    let b = vb.get_with_hints(out_d, "bias", candle_nn::Init::Const(0.0))?;
    Ok(Linear::new(w, Some(b)))
}

impl Block {
    fn new(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        let d = cfg.d;
        let theta_gen = if cfg.rotor {
            Some(candle_nn::linear_no_bias(d, d / 2, vb.pp("theta_gen"))?)
        } else {
            None
        };
        // decay is per-plane (d/2) for the rotor, per-channel (d) for the diagonal SSM.
        let decay_dim = if cfg.rotor { d / 2 } else { d };
        Ok(Self {
            ln1: candle_nn::layer_norm(d, 1e-5, vb.pp("ln1"))?,
            ssm_in: candle_nn::linear(d, d, vb.pp("ssm_in"))?,
            decay: vb.get_with_hints(decay_dim, "decay", candle_nn::Init::Const(0.0))?,
            theta_gen,
            ssm_out: zero_linear(d, d, vb.pp("ssm_out"))?, // residual branch → identity at init
            ln2: candle_nn::layer_norm(d, 1e-5, vb.pp("ln2"))?,
            mlp1: candle_nn::linear(d, cfg.mlp_mult * d, vb.pp("mlp1"))?,
            mlp2: zero_linear(cfg.mlp_mult * d, d, vb.pp("mlp2"))?, // residual branch → identity
            fused: cfg.fused_scan,
            rotor: cfg.rotor,
        })
    }

}

/// logmel → [stack S frames] → in_proj → N blocks → CTC head.
struct Model {
    in_proj: Linear,
    blocks: Vec<Block>,
    head: Linear,
    subsample: usize,
}

impl Model {
    fn new(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        // Frame stacking: the in_proj sees S·n_mels (S consecutive mel frames) and the blocks
        // run at T/S — 4× fewer frames = 4× less activation memory (lets d=384 fit long clips)
        // plus local context, the conv-subsample stem's cheap cousin.
        let in_proj = candle_nn::linear(cfg.subsample * cfg.n_mels, cfg.d, vb.pp("in_proj"))?;
        let mut blocks = Vec::with_capacity(cfg.layers);
        for i in 0..cfg.layers {
            blocks.push(Block::new(cfg, vb.pp(format!("block{i}")))?);
        }
        let head = candle_nn::linear(cfg.d, cfg.vocab, vb.pp("head"))?;
        // Persist the subsample factor as a constant tensor (unused in the graph → never
        // gradient-updated) so the f32 inference path recovers it from the checkpoint.
        let _ = vb.get_with_hints(1, "meta_subsample", candle_nn::Init::Const(cfg.subsample as f64))?;
        Ok(Self {
            in_proj,
            blocks,
            head,
            subsample: cfg.subsample,
        })
    }

    /// All forms run the single shared architecture (`arch`) via the candle backend; the
    /// scan routes per-clip vs batched by tensor rank. `forward`/`forward_batch` are the
    /// same composition — batched just feeds a `[B,T,·]` input.
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        arch::net_forward(&mut CandleBackend { m: self }, x.clone()).map_err(to_candle)
    }

    /// Pre-head features (in_proj + blocks, no head) — the reservoir test reads these.
    fn forward_features(&self, x: &Tensor) -> Result<Tensor> {
        arch::net_features(&mut CandleBackend { m: self }, x.clone()).map_err(to_candle)
    }

    /// Batched `[B,T,n_mels] → [B,T,vocab]`.
    fn forward_batch(&self, x: &Tensor) -> Result<Tensor> {
        arch::net_forward(&mut CandleBackend { m: self }, x.clone()).map_err(to_candle)
    }
}

/// Map an `arch` (anyhow) error back to candle's so `Model`'s methods keep their
/// `candle_core::Result` signature and callers are unchanged.
fn to_candle(e: anyhow::Error) -> candle_core::Error {
    candle_core::Error::Msg(e.to_string())
}

/// Candle interpreter of the shared architecture: forwards each primitive through the
/// model's candle modules. Shape-agnostic (`[T,d]` and `[B,T,d]` both work); `scan` routes
/// fused (CPU) vs chunked (CUDA) and rank-2 vs rank-3 internally, autograd-tracked throughout.
struct CandleBackend<'a> {
    m: &'a Model,
}

impl Backend for CandleBackend<'_> {
    type T = Tensor;
    fn layers(&self) -> usize {
        self.m.blocks.len()
    }
    fn in_proj(&mut self, x: &Tensor) -> anyhow::Result<Tensor> {
        // Frame stacking: group S consecutive mel frames into one S·M vector, so the blocks
        // run at T/S. Deterministic reshape (no params) — the f32 path stacks identically.
        let x = stack_frames(x, self.m.subsample)?;
        Ok(self.m.in_proj.forward(&x)?)
    }
    fn head(&mut self, x: &Tensor) -> anyhow::Result<Tensor> {
        Ok(self.m.head.forward(x)?)
    }
    fn norm(&mut self, b: usize, which: Norm, x: &Tensor) -> anyhow::Result<Tensor> {
        let ln = match which {
            Norm::Ln1 => &self.m.blocks[b].ln1,
            Norm::Ln2 => &self.m.blocks[b].ln2,
        };
        Ok(ln.forward(x)?)
    }
    fn affine(&mut self, b: usize, which: Lin, x: &Tensor) -> anyhow::Result<Tensor> {
        let bl = &self.m.blocks[b];
        let a = match which {
            Lin::SsmIn => &bl.ssm_in,
            Lin::SsmOut => &bl.ssm_out,
            Lin::Mlp1 => &bl.mlp1,
            Lin::Mlp2 => &bl.mlp2,
        };
        Ok(a.forward(x)?)
    }
    fn scan(&mut self, blk: usize, u: &Tensor) -> anyhow::Result<Tensor> {
        let block = &self.m.blocks[blk];
        if block.rotor {
            // Damped rotor: θ_t = theta_gen(u_t), ρ = σ(decay) per plane, input term u_t.
            // Parallel closed form runs on CPU/CUDA alike, autograd-tracked (no custom backward).
            let theta = block.theta_gen.as_ref().unwrap().forward(u)?; // [..,d/2]
            let rho = sigmoid(&block.decay)?; // [d/2]
            return Ok(parallel_rotor(&theta, u, &rho)?);
        }
        let a = sigmoid(&block.decay)?;
        let cpu = matches!(u.device(), Device::Cpu);
        let h = if u.dims().len() == 3 {
            // batched: CPU fused custom op, CUDA chunked/parallel scan
            if cpu { fused_scan(&a, u)? } else { chunked_scan(&a, u, 64)? }
        } else {
            // per-clip: fused custom op on CPU (when enabled), else candle-native scan
            if block.fused && cpu {
                fused_scan(&a, u)?
            } else {
                naive_scan(&a, u)?
            }
        };
        Ok(h)
    }
    fn silu(&mut self, x: &Tensor) -> anyhow::Result<Tensor> {
        Ok(silu(x)?)
    }
    fn gelu(&mut self, x: &Tensor) -> anyhow::Result<Tensor> {
        Ok(x.gelu()?)
    }
    fn add(&mut self, a: &Tensor, b: &Tensor) -> anyhow::Result<Tensor> {
        Ok((a + b)?)
    }
}

/// SpecAugment (training only): zero a few frequency bands and time spans of a `[T,d]`
/// feature tensor, re-randomized each call. Implemented as broadcast masks (device-
/// agnostic), so it runs identically on CPU/CUDA. Masked → 0, which is ≈ the CMVN mean.
fn spec_augment(x: &Tensor, rng: &mut u64) -> Result<Tensor> {
    let (t, d) = x.dims2()?;
    let next = |rng: &mut u64| {
        *rng ^= *rng << 13;
        *rng ^= *rng >> 7;
        *rng ^= *rng << 17;
        *rng as usize
    };
    let mut fm = vec![1f32; d]; // 2 freq masks, width ≤ 8 of n_mels
    for _ in 0..2 {
        let w = next(rng) % 8 + 1;
        let s = next(rng) % d;
        for v in fm.iter_mut().take((s + w).min(d)).skip(s) {
            *v = 0.0;
        }
    }
    let mut tm = vec![1f32; t]; // 2 time masks, width ≤ min(20, T/10)
    let tw = (t / 10).clamp(1, 20);
    for _ in 0..2 {
        let w = next(rng) % tw + 1;
        let s = next(rng) % t;
        for v in tm.iter_mut().take((s + w).min(t)).skip(s) {
            *v = 0.0;
        }
    }
    let dev = x.device();
    let fmask = Tensor::from_vec(fm, (1, d), dev)?;
    let tmask = Tensor::from_vec(tm, (t, 1), dev)?;
    Ok(x.broadcast_mul(&fmask)?.broadcast_mul(&tmask)?)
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
    let specaug = !args.iter().any(|a| a == "--no-specaug"); // SpecAugment on by default
    let profile = args.iter().any(|a| a == "--profile"); // per-phase ms/step breakdown
                                                          // Corpus-training knobs (used with --manifest).
    let epochs: usize = arg_val("--epochs")
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    let batch: usize = arg_val("--batch").and_then(|s| s.parse().ok()).unwrap_or(8);
    // Drop clips longer than this many frames (bounds peak GPU memory: the longest-bucket
    // batch drives it, and the chunked scan's intermediates grow with T).
    let max_frames: usize = arg_val("--max-frames")
        .and_then(|s| s.parse().ok())
        .unwrap_or(usize::MAX);
    let save_path = arg_val("--save");
    let eval_manifest = arg_val("--eval");

    if args.iter().any(|a| a == "--bench-scan") {
        return bench_scan(&dev);
    }
    if args.iter().any(|a| a == "--logit-match") {
        return logit_match(&dev);
    }
    if args.iter().any(|a| a == "--decode-eval") {
        return decode_eval_real(&args);
    }
    if args.iter().any(|a| a == "--check-chunked") {
        return check_chunked(&dev);
    }
    if args.iter().any(|a| a == "--prove-forward-only") {
        return prove_forward_only(&dev, &args);
    }
    if args.iter().any(|a| a == "--reservoir") {
        return reservoir(&dev, &args);
    }

    // Frame-stacking subsampler (--subsample S) + mel resolution (--mels M): the conv-arch's
    // cheap cousin. Stacking S frames runs the blocks at T/S (4× less memory → d=384 fits long
    // clips), and 80 mels gives Whisper-style spectral resolution. Default 1/40 = legacy.
    let subsample: usize = arg_val("--subsample").and_then(|s| s.parse().ok()).unwrap_or(1);
    let n_mels: usize = arg_val("--mels").and_then(|s| s.parse().ok()).unwrap_or(40);
    // CTC stays on-device by default (no GPU↔CPU bridge crossing); --cpu-ctc forces the host op.
    let cpu_ctc = args.iter().any(|a| a == "--cpu-ctc");
    // Global-norm gradient clip (stabilizes larger models against loss-spike NaNs). 0 = off.
    let clip: f64 = arg_val("--clip").and_then(|s| s.parse().ok()).unwrap_or(10.0);
    // n_mels comes from the real frontend so train ≡ inference features.
    let fe = MelFrontend::new_16k_mels(n_mels);
    let mut cfg = Config::small(fe.n_mels, fused);
    cfg.subsample = subsample;
    // Temporal mixer: --rotor swaps the fixed-decay diagonal SSM for the input-selective
    // rotor (ψ_t = R(θ_t)ψ_{t-1} + u_t). Adds one [d/2,d] angle generator per block.
    cfg.rotor = args.iter().any(|a| a == "--rotor");
    // Size overrides for a properly-sized model (defaults = config-S). model.rs infers the
    // shape from the checkpoint, so inference adapts with no change.
    if let Some(v) = arg_val("--dim").and_then(|s| s.parse().ok()) {
        cfg.d = v;
    }
    if let Some(v) = arg_val("--layers").and_then(|s| s.parse().ok()) {
        cfg.layers = v;
    }
    if let Some(v) = arg_val("--mlp-mult").and_then(|s| s.parse().ok()) {
        cfg.mlp_mult = v;
    }
    if cfg.rotor && cfg.d % 2 != 0 {
        anyhow::bail!("--rotor needs an even --dim (got {}): SO(2) planes pair channels", cfg.d);
    }
    println!("device: {dev:?}");
    println!(
        "mixer:  {}",
        if cfg.rotor {
            "rotor (input-selective SO(2) recurrence)"
        } else if fused {
            "diagonal SSM (fixed decay, fused custom op)"
        } else {
            "diagonal SSM (fixed decay, naive per-timestep)"
        }
    );

    let mut varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, candle_core::DType::F32, &dev);
    let model = Model::new(&cfg, vb)?;
    // Warm-start (continue from a prior checkpoint) instead of cold-starting from random init.
    // Loads tensors by name into the existing vars — requires the SAME architecture/shapes.
    if let Some(p) = arg_val("--init-from") {
        varmap.load(&p)?;
        println!("warm-started from {p}");
    }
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

    // Input normalization (CMVN): on by default, --no-cmvn disables it (for A/B).
    let use_cmvn = !args.iter().any(|a| a == "--no-cmvn");
    let mut cmvn: Option<(Vec<f32>, Vec<f32>)> = None;

    // Build the training set: real (audio,text) clips from a manifest, else a synthetic
    // smoke batch. Each entry is (logmel tensor [T,n_mels], CTC label ids).
    // Manifest path: a streaming FeatStore — frames stay on disk and are read one batch at a
    // time (O(batch) RAM, and the dataset never sits resident on the GPU, which is what capped
    // batch size). Synthetic path: a tiny resident set (below).
    let mut store: Option<dataset::FeatStore> = None;
    let mut train_idx: Vec<usize> = Vec::new();
    let train_set: Vec<(Tensor, Vec<usize>, String)> = if let Some(m) = &manifest {
        println!("\ndata: manifest {m} ({} mels, cmvn={use_cmvn}, streaming)", fe.n_mels);
        let s = dataset::FeatStore::open(m, &fe, use_cmvn)?;
        if s.clips.is_empty() {
            anyhow::bail!("no usable examples in {m}");
        }
        // Keep clips ≤ max_frames, and (for subsampling) those with T/S ≥ target length —
        // else CTC alignment is impossible (inf loss). Filter indices only; no frames loaded.
        let before = s.clips.len();
        for (i, c) in s.clips.iter().enumerate() {
            if c.n_frames > max_frames {
                continue;
            }
            if cfg.subsample > 1 {
                let repeats = c.labels.windows(2).filter(|w| w[0] == w[1]).count();
                if c.n_frames / cfg.subsample < c.labels.len() + repeats {
                    continue;
                }
            }
            train_idx.push(i);
        }
        let kept_frames: usize = train_idx.iter().map(|&i| s.clips[i].n_frames).sum();
        println!(
            "  kept {}/{before} clips ({:.1}h) after max-frames/CTC filters",
            train_idx.len(),
            kept_frames as f64 / 100.0 / 3600.0
        );
        if use_cmvn {
            // Global CMVN (computed once over the corpus); saved next to the checkpoint so
            // streaming inference normalizes identically.
            if let Some(p) = &save_path {
                dataset::save_cmvn(&format!("{p}.norm"), &s.mean, &s.inv)?;
            }
            cmvn = Some((s.mean.clone(), s.inv.clone()));
        }
        store = Some(s);
        Vec::new() // the corpus loop reads from `store`, not this resident vec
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

    if manifest.is_some() {
        // ---- Corpus training: minibatched SGD over epochs, shuffled each epoch ----
        let store = store.as_ref().expect("manifest path builds the FeatStore");
        // Eval set is small (held-out dev) — load resident on CPU, normalized with the train
        // CMVN. eval_cer_f32 reloads the f32 model and pulls frames to host, so CPU is fine.
        let eval_set: Vec<(Tensor, Vec<usize>, String)> = match &eval_manifest {
            Some(m) => {
                let mut exs = dataset::load_examples_cached(m, &fe)?;
                if let Some((mean, inv)) = &cmvn {
                    dataset::apply_cmvn(&mut exs, mean, inv); // same stats as train
                }
                println!("eval:   {} clips from {m}", exs.len());
                exs.iter()
                    .map(|e| {
                        Ok((
                            frames_to_tensor(&e.frames, &Device::Cpu)?,
                            e.labels.clone(),
                            e.text.clone(),
                        ))
                    })
                    .collect::<anyhow::Result<_>>()?
            }
            None => Vec::new(),
        };
        let n = train_idx.len();
        let batch = batch.clamp(1, n);
        // Length-bucketed batches over the kept clip indices: sort by clip length so each batch
        // pads little, then shuffle batch order each epoch. Entries are store clip indices.
        let mut by_len: Vec<usize> = train_idx.clone();
        by_len.sort_by_key(|&i| store.clips[i].n_frames);
        let batches: Vec<Vec<usize>> = by_len.chunks(batch).map(|c| c.to_vec()).collect();
        println!(
            "\ntraining: {epochs} epoch(s), {} batches × ≤{batch} clips, lr={lr}",
            batches.len()
        );
        let mut rng = 0x2545_F491_4F6C_DD1Du64; // xorshift64*
        let mut shuffle = |idx: &mut [usize]| {
            for i in (1..idx.len()).rev() {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                idx.swap(i, (rng as usize) % (i + 1));
            }
        };
        // LR schedule: linear warmup (~5% of steps, ≤2000) then cosine decay to ~0.
        let total_steps = (epochs * batches.len()).max(1);
        let warmup = (total_steps / 20).clamp(1, 2000);
        println!("  specaug={specaug}, device={dev:?}, warmup={warmup}/{total_steps} steps, cosine decay, grad-clip={clip}");
        let all_vars = varmap.all_vars(); // for gradient-norm clipping
        let t0 = std::time::Instant::now();
        let mut steps_done = 0usize;
        let mut skipped = 0usize; // non-finite (NaN/Inf) steps dropped
        let mut best_cer = f32::INFINITY; // keep the best checkpoint, not just the last
        let mut aug_rng = 0x9E37_79B9_7F4A_7C15u64;
        // --profile phase accumulators (ms): collate, forward, ctc, backward, opt-step.
        let (mut ms_col, mut ms_fwd, mut ms_ctc) = (0f64, 0f64, 0f64);
        let (mut ms_bwd, mut ms_opt) = (0f64, 0f64);
        let now = std::time::Instant::now;
        for epoch in 0..epochs {
            let mut bidx: Vec<usize> = (0..batches.len()).collect();
            shuffle(&mut bidx);
            let (mut epoch_loss, mut nb) = (0f32, 0usize);
            let mut max_gnorm = 0f32; // peak grad norm this epoch (to tune --clip)
            for &bi in &bidx {
                let chunk = &batches[bi];
                let p = now();
                // Collate: (SpecAugment per clip,) right-pad to the batch's max length,
                // stack → [B, Tmax, n_mels]. Causal scan ⇒ padding never affects valid frames.
                let tmax = chunk.iter().map(|&ci| store.clips[ci].n_frames).max().unwrap_or(0);
                let mut padded = Vec::with_capacity(chunk.len());
                let mut lens = Vec::with_capacity(chunk.len());
                for &ci in chunk {
                    // Read this clip's frames from disk (CMVN applied), build the tensor on CPU,
                    // SpecAugment, pad. The batch is moved to the GPU once, below.
                    let frames = store.frames_cmvn(ci)?;
                    let x0 = frames_to_tensor(&frames, &Device::Cpu)?;
                    let x = if specaug {
                        spec_augment(&x0, &mut aug_rng)?
                    } else {
                        x0
                    };
                    let tt = x.dim(0)?;
                    // After frame stacking the logits run at T/S, so the CTC valid length is too.
                    lens.push(tt / cfg.subsample.max(1));
                    padded.push(if tt < tmax {
                        x.pad_with_zeros(0, 0, tmax - tt)?
                    } else {
                        x
                    });
                }
                let xb = Tensor::stack(&padded, 0)?.to_device(&dev)?; // [B, Tmax, n_mels] → GPU
                if profile {
                    ms_col += p.elapsed().as_secs_f64() * 1e3;
                }
                let p = now();
                let logits = model.forward_batch(&xb)?; // [B, Tmax, V]
                if profile {
                    logits.device().synchronize()?; // candle is eager on CPU; flush CUDA
                    ms_fwd += p.elapsed().as_secs_f64() * 1e3;
                }
                let p = now();
                let targets: Vec<Vec<usize>> =
                    chunk.iter().map(|&ci| store.clips[ci].labels.clone()).collect();
                // CTC loss. Default: fully on-device (candle ops, autograd backward) so the
                // step never leaves the GPU. --cpu-ctc falls back to the host forward-backward
                // (CtcBatchOp) — kept for A/B, but it round-trips logits across the bridge.
                let loss = if cpu_ctc {
                    logits.to_device(&Device::Cpu)?.apply_op1(CtcBatchOp {
                        targets,
                        lens: lens.clone(),
                        grad: std::sync::Mutex::new(None),
                    })?
                } else {
                    ctc_loss_gpu(&logits, &targets, &lens)?
                };
                if profile {
                    loss.device().synchronize()?;
                    ms_ctc += p.elapsed().as_secs_f64() * 1e3;
                }
                // LR: linear warmup then cosine decay.
                let g = steps_done as f64;
                let lr_t = if g < warmup as f64 {
                    lr * (g + 1.0) / warmup as f64
                } else {
                    let pf = (g - warmup as f64) / (total_steps - warmup).max(1) as f64;
                    lr * 0.5 * (1.0 + (std::f64::consts::PI * pf).cos())
                };
                opt.set_learning_rate(lr_t);
                // Always take explicit grads so we can clip them: global-norm gradient clipping
                // is the standard stabilizer for larger models (a single loss spike sent d=512
                // to NaN at ep2). Also skip any step whose loss/grads aren't finite (safety net).
                let p_bwd = now();
                let mut grads = loss.backward()?;
                if profile {
                    ms_bwd += p_bwd.elapsed().as_secs_f64() * 1e3;
                }
                let gnorm = clip_grad_norm(&mut grads, &all_vars, clip)?;
                let loss_val = loss.to_scalar::<f32>()?;
                let p_opt = now();
                if loss_val.is_finite() && gnorm.is_finite() {
                    opt.step(&grads)?;
                } else {
                    skipped += 1; // non-finite: drop this update rather than corrupt the weights
                }
                if profile {
                    ms_opt += p_opt.elapsed().as_secs_f64() * 1e3;
                }
                max_gnorm = max_gnorm.max(gnorm);
                epoch_loss += if loss_val.is_finite() { loss_val / chunk.len() as f32 } else { 0.0 };
                nb += 1;
                steps_done += 1;
            }
            // Checkpoint, then eval on the pure-Rust inference path (CPU, no autograd, no
            // CUDA pool) loaded from it — decouples eval from GPU training memory.
            let ckpt = save_path.clone().unwrap_or_else(|| {
                std::env::temp_dir()
                    .join("vocalize_train_eval.safetensors")
                    .to_string_lossy()
                    .into_owned()
            });
            varmap.save(&ckpt)?;
            let cer_note = if eval_set.is_empty() {
                String::new()
            } else {
                let cer = eval_cer_f32(&ckpt, &eval_set)?;
                // Keep the BEST checkpoint aside so a later divergent epoch can't overwrite it.
                if cer < best_cer {
                    best_cer = cer;
                    if let Some(p) = &save_path {
                        let _ = std::fs::copy(&ckpt, format!("{p}.best"));
                        let _ = std::fs::copy(format!("{p}.norm"), format!("{p}.best.norm"));
                    }
                }
                format!(", eval CER {cer:.3} (best {best_cer:.3})")
            };
            let skip_note = if skipped > 0 { format!(", {skipped} skipped") } else { String::new() };
            println!(
                "  epoch {:>3}/{epochs}  mean train loss {:.4}{cer_note}  (max|grad|={max_gnorm:.1}{skip_note})",
                epoch + 1,
                epoch_loss / nb.max(1) as f32
            );
        }
        println!(
            "  ({:.0} ms/step over {steps_done} steps)",
            t0.elapsed().as_secs_f64() * 1e3 / steps_done.max(1) as f64
        );
        if profile {
            let n = steps_done.max(1) as f64;
            let tot = ms_col + ms_fwd + ms_ctc + ms_bwd + ms_opt;
            println!(
                "  profile ms/step: collate {:.1} | forward {:.1} | ctc {:.1} | backward {:.1} | opt {:.1}  (sum {:.1})",
                ms_col / n, ms_fwd / n, ms_ctc / n, ms_bwd / n, ms_opt / n, tot / n
            );
            println!(
                "    share: collate {:.0}% | forward {:.0}% | ctc {:.0}% | backward {:.0}% | opt {:.0}%",
                100.0 * ms_col / tot,
                100.0 * ms_fwd / tot,
                100.0 * ms_ctc / tot,
                100.0 * ms_bwd / tot,
                100.0 * ms_opt / tot
            );
        }
        if let Some(p) = &save_path {
            println!("✅ checkpoint saved → {p} (run it: `vocalize --model {p} <audio>`)");
        }
        for &ci in train_idx.iter().take(3) {
            let frames = store.frames_cmvn(ci)?;
            let x = frames_to_tensor(&frames, &dev)?;
            let hyp: String = greedy_collapse(&model.forward(&x)?.to_vec2::<f32>()?)
                .iter()
                .filter_map(|&i| vocalize::decode::idx_to_char(i))
                .collect();
            println!("  train sample: {:?} → {hyp:?}", store.clips[ci].text);
        }
        return Ok(());
    }

    // ---- No manifest: synthetic full-batch overfit smoke test ----
    println!(
        "\noverfitting {} synthetic example(s), {steps} steps, lr={lr}:",
        train_set.len()
    );
    let mut first = 0f32;
    let train_t0 = std::time::Instant::now();
    for step in 0..=steps {
        let mut loss = Tensor::zeros((), candle_core::DType::F32, &dev)?;
        for (x, tgt, _) in &train_set {
            loss = (loss
                + model.forward(x)?.apply_op1(CtcOp {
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
    let mut all_ok = true;
    for (x, tgt, _) in &train_set {
        let decoded = greedy_collapse(&model.forward(x)?.to_vec2::<f32>()?);
        all_ok &= &decoded == tgt;
        println!(
            "  decoded {decoded:?} (target {tgt:?}) {}",
            if &decoded == tgt { "✓" } else { "✗" }
        );
    }
    println!("\nmean loss {first:.3} → final.");
    println!(
        "{}",
        if all_ok {
            "✅ config-S trains end-to-end in pure Rust on CPU — pipeline validated."
        } else {
            "⚠️ some examples didn't fully converge (loss should still have dropped sharply)."
        }
    );
    Ok(())
}

/// Character error rate (Levenshtein / reference length) of greedy-decoded eval clips.
/// Held-out CER via the pure-Rust inference path (`model::AcousticModel`, loaded from the
/// epoch checkpoint). Runs on CPU with no autograd graph and no CUDA allocator pool, so it
/// can't contend with / OOM the GPU training step — and it's the *same* path inference uses
/// (verified equal to the candle trainer by `--logit-match`), so the metric is unchanged.
/// Decode-time CER A/B on a TRAINED checkpoint: greedy vs beam vs beam+LM, over a real eval
/// manifest, with an α sweep. This is the no-retraining accuracy lever — it measures how much
/// a character LM (shallow fusion) repairs CTC's per-frame-independent gibberish. CPU/f32 only.
///   train --decode-eval --model data/model.safetensors --eval data/res_eval.tsv \
///         --lm-manifest data/train-clean-100.tsv [--beam 16 --lm-order 6 --lm-beta 0.5]
fn decode_eval_real(args: &[String]) -> anyhow::Result<()> {
    use vocalize::decode::{ctc_beam_decode, ctc_beam_decode_lm, idx_to_char, LmFusion};
    use vocalize::lm::CharLm;
    use vocalize::model::AcousticModel;
    let av = |k: &str| {
        args.iter()
            .position(|a| a == k)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let model_path = av("--model").ok_or_else(|| anyhow::anyhow!("--decode-eval needs --model <ckpt>"))?;
    let eval_manifest = av("--eval").ok_or_else(|| anyhow::anyhow!("--decode-eval needs --eval <manifest>"))?;
    let lm_manifest = av("--lm-manifest").or_else(|| av("--manifest"));
    let order: usize = av("--lm-order").and_then(|s| s.parse().ok()).unwrap_or(6);
    let beam: usize = av("--beam").and_then(|s| s.parse().ok()).unwrap_or(16);
    let beta: f32 = av("--lm-beta").and_then(|s| s.parse().ok()).unwrap_or(0.5);

    let fe = MelFrontend::new_16k();
    let model = AcousticModel::load_weights(&model_path)?;
    let cmvn = dataset::load_cmvn(&format!("{model_path}.norm"));
    println!("decode-eval: model {model_path} (cmvn={})", cmvn.is_some());

    // Eval set: features + CMVN, exactly like training's eval path.
    let mut ev = dataset::load_examples_cached(&eval_manifest, &fe)?;
    if let Some((mean, inv)) = &cmvn {
        dataset::apply_cmvn(&mut ev, mean, inv);
    }
    println!("  eval: {} clips from {eval_manifest}", ev.len());

    // LM: train a char n-gram from the manifest's transcripts (text column only — no audio
    // decode needed, so read the TSV directly). Held out from the eval set (different manifest).
    let lm = match &lm_manifest {
        Some(m) => {
            let raw = std::fs::read_to_string(m)?;
            let texts: Vec<String> = raw
                .lines()
                .filter_map(|l| l.split('\t').nth(1))
                .map(dataset::normalize_text)
                .filter(|t| !t.is_empty())
                .collect();
            let lm = CharLm::train(&texts, order);
            println!("  LM: order {order}, {} n-grams from {} texts in {m}", lm.len(), texts.len());
            Some(lm)
        }
        None => {
            println!("  (no --lm-manifest — greedy/beam only)");
            None
        }
    };

    // Forward once per clip (reuse logits across decoders).
    let logits: Vec<Vec<Vec<f32>>> = ev.iter().map(|e| model.forward(&e.frames)).collect();
    let to_text = |ids: &[usize]| -> String { ids.iter().filter_map(|&i| idx_to_char(i)).collect() };
    let n = ev.len().max(1) as f32;

    let (mut g, mut b) = (0f32, 0f32);
    for (e, lg) in ev.iter().zip(&logits) {
        g += cer(&e.text, &to_text(&greedy_collapse(lg)));
        b += cer(&e.text, &ctc_beam_decode(lg, beam));
    }
    println!("\n  greedy        CER {:.4}", g / n);
    println!("  beam (w={beam:<2})    CER {:.4}", b / n);

    if let Some(lm) = &lm {
        println!("\n  beam+LM α-sweep (beam={beam}, β={beta}, order={order}):");
        let mut best = (f32::INFINITY, 0f32);
        // Optimum lands at low α on a weak acoustic model — sweep the low end finely.
        for alpha in [0.02f32, 0.04, 0.06, 0.08, 0.1, 0.15, 0.25, 0.4] {
            let mut c = 0f32;
            for (e, lg) in ev.iter().zip(&logits) {
                let h = ctc_beam_decode_lm(lg, beam, LmFusion { lm, alpha, beta }, VOCAB);
                c += cer(&e.text, &h);
            }
            let cer_a = c / n;
            if cer_a < best.0 {
                best = (cer_a, alpha);
            }
            println!("    α={alpha:>4.1}   CER {cer_a:.4}");
        }
        println!(
            "\n  best: beam+LM CER {:.4} at α={:.1}  (greedy {:.4} → −{:.1}% relative)",
            best.0,
            best.1,
            g / n,
            100.0 * (g / n - best.0) / (g / n).max(1e-6)
        );
    }
    Ok(())
}

fn eval_cer_f32(ckpt: &str, set: &[(Tensor, Vec<usize>, String)]) -> anyhow::Result<f32> {
    let m = AcousticModel::load_weights(ckpt)?;
    let (mut tot, mut n) = (0f32, 0usize);
    for (x, _, text) in set {
        let frames = x.to_vec2::<f32>()?;
        let hyp: String = greedy_collapse(&m.forward(&frames))
            .iter()
            .filter_map(|&i| vocalize::decode::idx_to_char(i))
            .collect();
        tot += cer(text, &hyp);
        n += 1;
    }
    Ok(if n > 0 { tot / n as f32 } else { 0.0 })
}

fn cer(reference: &str, hyp: &str) -> f32 {
    let r: Vec<char> = reference.chars().collect();
    let h: Vec<char> = hyp.chars().collect();
    if r.is_empty() {
        return if h.is_empty() { 0.0 } else { 1.0 };
    }
    let mut prev: Vec<usize> = (0..=h.len()).collect();
    let mut cur = vec![0usize; h.len() + 1];
    for (i, &rc) in r.iter().enumerate() {
        cur[0] = i + 1;
        for (j, &hc) in h.iter().enumerate() {
            cur[j + 1] = (prev[j] + usize::from(rc != hc))
                .min(prev[j + 1] + 1)
                .min(cur[j] + 1);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[h.len()] as f32 / r.len() as f32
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

#[cfg(test)]
mod tests {
    use super::*;

    /// The candle `parallel_rotor` (tensor reshape/cumsum/stack — what runs on the GPU) must
    /// match the f32 sequential `rotor_forward` (what runs at inference). This directly gates
    /// the channel interleaving `(2k,2k+1)` and the prefix sums, which the zero-init
    /// `--logit-match` can't see (ssm_out=0 gates the mixer branch off). Both rank-2 and rank-3.
    #[test]
    fn ctc_gpu_matches_cpu() {
        // The on-device CTC (candle ops) must produce the same loss as the proven CPU
        // forward-backward — bit-close. Run on the CPU device (candle ops are device-agnostic).
        use vocalize::ctc::ctc_loss;
        let dev = Device::Cpu;
        let (b, tmax, v) = (3usize, 24usize, 8usize);
        let targets = vec![vec![1usize, 2, 2, 5], vec![3usize, 1, 4], vec![6usize, 6, 1, 2, 3]];
        let lens = vec![24usize, 18, 22];
        // Deterministic pseudo-random logits.
        let data: Vec<f32> = (0..b * tmax * v)
            .map(|i| ((i * 37 % 101) as f32 / 101.0 - 0.5) * 3.0)
            .collect();
        let logits = Tensor::from_vec(data.clone(), (b, tmax, v), &dev).unwrap();
        let gpu = ctc_loss_gpu(&logits, &targets, &lens).unwrap().to_scalar::<f32>().unwrap();

        // CPU reference: sum over clips of ctc_loss on each clip's valid frames.
        let mut cpu = 0f32;
        for bi in 0..b {
            let rows: Vec<Vec<f32>> = (0..lens[bi])
                .map(|t| data[(bi * tmax + t) * v..(bi * tmax + t + 1) * v].to_vec())
                .collect();
            cpu += ctc_loss(&rows, &targets[bi]).loss;
        }
        assert!((gpu - cpu).abs() < 1e-2, "GPU CTC {gpu} vs CPU {cpu}");

        // Autograd must flow through the candle CTC (gather/where_cond/maximum need backward),
        // and the grad should match the CPU analytical grad (sign/scale), confirming on-device
        // training is correct end to end.
        let var = candle_core::Var::from_tensor(&logits).unwrap();
        let loss = ctc_loss_gpu(var.as_tensor(), &targets, &lens).unwrap();
        let grads = loss.backward().unwrap();
        let g = grads.get(&var).expect("CTC loss must produce a logits gradient");
        let gv: Vec<f32> = g.flatten_all().unwrap().to_vec1().unwrap();
        assert!(gv.iter().all(|x| x.is_finite()), "CTC grad must be finite");
        assert!(gv.iter().any(|&x| x.abs() > 1e-6), "CTC grad must be non-zero");
        // Spot-check against the CPU analytical grad on clip 0's first valid frame.
        let cpu0 = ctc_loss(
            &(0..lens[0]).map(|t| data[t * v..(t + 1) * v].to_vec()).collect::<Vec<_>>(),
            &targets[0],
        );
        let max_dg = (0..v)
            .map(|k| (gv[k] - cpu0.grad_logits[0][k]).abs())
            .fold(0f32, f32::max);
        assert!(max_dg < 1e-2, "GPU vs CPU grad mismatch on frame 0: {max_dg}");
    }

    #[test]
    fn parallel_rotor_matches_f32_sequential() {
        let dev = Device::Cpu;
        let (t, d) = (150usize, 6usize); // T>2·L exercises chunked_scan/cumsum cross-chunk carry
        let p = d / 2;
        // Deterministic pseudo-random theta/u/rho (ρ ∈ (0.3,0.9)).
        let theta_v: Vec<f32> = (0..t * p).map(|i| ((i * 13 % 97) as f32 / 97.0 - 0.5) * 1.4).collect();
        let u_v: Vec<f32> = (0..t * d).map(|i| ((i * 31 % 89) as f32 / 89.0 - 0.5) * 2.0).collect();
        let rho_v: Vec<f32> = (0..p).map(|k| 0.3 + 0.6 * (k as f32 / p as f32)).collect();
        let seq = vocalize::rotor::rotor_forward(&theta_v, &u_v, &rho_v, t, d);

        // rank-2 [T,·]
        let theta = Tensor::from_vec(theta_v.clone(), (t, p), &dev).unwrap();
        let u = Tensor::from_vec(u_v.clone(), (t, d), &dev).unwrap();
        let rho = Tensor::from_vec(rho_v.clone(), (p,), &dev).unwrap();
        let par: Vec<f32> = parallel_rotor(&theta, &u, &rho).unwrap().flatten_all().unwrap().to_vec1().unwrap();
        let e2 = seq.iter().zip(&par).map(|(a, r)| (a - r).abs()).fold(0f32, f32::max);
        assert!(e2 < 1e-4, "rank-2 parallel_rotor ≠ sequential: {e2}");

        // rank-3 [B,T,·] with B=2 (second clip = same data, must reproduce per row)
        let theta3 = theta.unsqueeze(0).unwrap().broadcast_as((2, t, p)).unwrap().contiguous().unwrap();
        let u3 = u.unsqueeze(0).unwrap().broadcast_as((2, t, d)).unwrap().contiguous().unwrap();
        let par3 = parallel_rotor(&theta3, &u3, &rho).unwrap();
        let row0: Vec<f32> = par3.narrow(0, 0, 1).unwrap().flatten_all().unwrap().to_vec1().unwrap();
        let e3 = seq.iter().zip(&row0).map(|(a, r)| (a - r).abs()).fold(0f32, f32::max);
        assert!(e3 < 1e-4, "rank-3 parallel_rotor ≠ sequential: {e3}");
    }
}
