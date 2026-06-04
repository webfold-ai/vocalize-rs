//! Single source of truth for the acoustic model's architecture.
//!
//! The model is one composition of a fixed primitive set — `Affine`, `Normalize`, `Scan`,
//! `Activation` (SiLU/GELU), `Residual`. That composition is written **once**, here, generic
//! over a [`Backend`]; each backend interprets the primitives in its own value type:
//!   • `model::F32Backend`      — pure-Rust `Vec<Vec<f32>>`, streaming (threads SSM state)
//!   • `bin/train::CandleBackend` — candle `Tensor`, autograd + GPU (per-clip and batched)
//!
//! There is no second transcription of the layer order to drift out of sync;
//! `bin/train --logit-match` still cross-checks that both backends produce identical logits.
//!
//!   net:    in_proj → N×block → head
//!   block:  x + ssm_out(SiLU(scan(ssm_in(Normalize x))))      [SSM sub-layer]
//!           x + mlp2(GELU(mlp1(Normalize x)))                  [MLP sub-layer]

use anyhow::Result;

/// Which of a block's two LayerNorms.
#[derive(Clone, Copy)]
pub enum Norm {
    Ln1,
    Ln2,
}

/// Which of a block's four affine maps.
#[derive(Clone, Copy)]
pub enum Lin {
    SsmIn,
    SsmOut,
    Mlp1,
    Mlp2,
}

/// A computation backend: supplies the primitive operations over its own value type `T`.
/// The backend owns the weights (addressed by block index + slot) and, for streaming
/// backends, the per-block SSM state that [`Backend::scan`] threads.
///
/// This is THE FIRST MOVE (Sanguine `UniversalApplicativeLift`): **meaning is the
/// applicative, not the structure.** The model is written *once* — [`net_forward`], the Term —
/// and a `Backend` is a choice of *meaning* for it (the merge/`app`). The two backends
/// (`model::F32Backend` pure-Rust inference, `bin/train::CandleBackend` autograd) are the same
/// Term under two applicatives, not two transcriptions. The weight access — `affine(block,
/// which)`, `norm(block, which)`, `scan(block)` — IS the coordinate GET (addresses are
/// coordinates, not a struct zoo): the `(block, slot)` pair is the key, the backend the store.
pub trait Backend {
    type T: Clone;
    fn layers(&self) -> usize;
    fn in_proj(&mut self, x: &Self::T) -> Result<Self::T>;
    fn head(&mut self, x: &Self::T) -> Result<Self::T>;
    fn norm(&mut self, block: usize, which: Norm, x: &Self::T) -> Result<Self::T>;
    fn affine(&mut self, block: usize, which: Lin, x: &Self::T) -> Result<Self::T>;
    /// Diagonal-SSM scan over the sequence (`h_t = a⊙h_{t-1} + (1−a)⊙u_t`, `a = σ(decay)`).
    fn scan(&mut self, block: usize, u: &Self::T) -> Result<Self::T>;
    fn silu(&mut self, x: &Self::T) -> Result<Self::T>;
    fn gelu(&mut self, x: &Self::T) -> Result<Self::T>;
    fn add(&mut self, a: &Self::T, b: &Self::T) -> Result<Self::T>;
}

/// Pre-head features — `in_proj → N×block` — the single declaration both backends run.
/// (`net_forward` is this plus the CTC head; the reservoir test reads features here.)
pub fn net_features<B: Backend>(b: &mut B, input: B::T) -> Result<B::T> {
    let mut h = b.in_proj(&input)?;
    for i in 0..b.layers() {
        // SSM sub-layer (pre-norm + residual)
        let n1 = b.norm(i, Norm::Ln1, &h)?;
        let u = b.affine(i, Lin::SsmIn, &n1)?;
        let s = b.scan(i, &u)?;
        let g = b.silu(&s)?;
        let so = b.affine(i, Lin::SsmOut, &g)?;
        let mid = b.add(&h, &so)?;
        // MLP sub-layer (pre-norm + residual)
        let n2 = b.norm(i, Norm::Ln2, &mid)?;
        let m1 = b.affine(i, Lin::Mlp1, &n2)?;
        let ga = b.gelu(&m1)?;
        let m2 = b.affine(i, Lin::Mlp2, &ga)?;
        h = b.add(&mid, &m2)?;
    }
    Ok(h)
}

/// The whole acoustic model as one composition of primitives. `input → logits`.
pub fn net_forward<B: Backend>(b: &mut B, input: B::T) -> Result<B::T> {
    let features = net_features(b, input)?;
    b.head(&features)
}
