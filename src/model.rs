//! Small streaming acoustic model:
//!   log-mel → input projection → diagonal SSM (O(1) state per step) → MLP → CTC head
//! then greedy CTC decode → text.
//!
//! Pure Rust, FMA matmuls (`mul_add`). Random-initialised today, so output is
//! gibberish — `load_weights` (TODO) is where trained parameters slot in. The point
//! of this skeleton is that the *shapes and the decode path are real*: drop trained
//! weights in and it transcribes.

/// CTC vocabulary: 0 = blank, 1 = space, 2..=27 = a..z, 28 = apostrophe.
pub const VOCAB: usize = 29;

fn idx_to_char(i: usize) -> Option<char> {
    match i {
        0 => None, // CTC blank
        1 => Some(' '),
        2..=27 => Some((b'a' + (i as u8 - 2)) as char),
        28 => Some('\''),
        _ => None,
    }
}

/// Deterministic small PRNG for reproducible random init.
struct Lcg(u64);
impl Lcg {
    fn new(seed: u64) -> Self {
        Lcg(seed)
    }
    fn next_f32(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 40) as f32 / (1u32 << 24) as f32 - 0.5
    }
    fn fill(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.next_f32() * scale).collect()
    }
}

struct Linear {
    w: Vec<f32>, // out_dim * in_dim, row-major
    b: Vec<f32>,
    in_dim: usize,
    out_dim: usize,
}
impl Linear {
    fn random(in_dim: usize, out_dim: usize, rng: &mut Lcg) -> Self {
        let scale = (2.0 / in_dim as f32).sqrt(); // He-ish init
        Self { w: rng.fill(in_dim * out_dim, scale), b: vec![0.0; out_dim], in_dim, out_dim }
    }
    fn forward(&self, x: &[f32], out: &mut [f32]) {
        for o in 0..self.out_dim {
            let row = &self.w[o * self.in_dim..(o + 1) * self.in_dim];
            let mut acc = self.b[o];
            for i in 0..self.in_dim {
                acc = x[i].mul_add(row[i], acc); // FMA
            }
            out[o] = acc;
        }
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
fn relu(x: f32) -> f32 {
    if x > 0.0 {
        x
    } else {
        0.0
    }
}

/// A diagonal state-space layer — the streaming core. State is fixed-size and
/// updated in O(1) per frame regardless of sequence length:
///   h_t = decay ⊙ h_{t-1} + (1 - decay) ⊙ u_t
pub struct AcousticModel {
    in_proj: Linear, // n_mels -> hidden
    decay: Vec<f32>, // diagonal SSM decay logits (hidden)
    mlp: Linear,     // hidden -> hidden
    head: Linear,    // hidden -> VOCAB
    hidden: usize,
}

impl AcousticModel {
    pub fn random(n_mels: usize, hidden: usize, seed: u64) -> Self {
        let mut rng = Lcg::new(seed);
        let in_proj = Linear::random(n_mels, hidden, &mut rng);
        let decay = rng.fill(hidden, 1.0); // logits ~0 → decay ~0.5
        let mlp = Linear::random(hidden, hidden, &mut rng);
        let head = Linear::random(hidden, VOCAB, &mut rng);
        Self { in_proj, decay, mlp, head, hidden }
    }

    // TODO: pub fn load_weights(path: &str) -> Result<Self> — trained params go here.

    /// frames (`T x n_mels`) → logits (`T x VOCAB`). O(1) state per step → streamable.
    pub fn forward(&self, frames: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let mut h = vec![0.0f32; self.hidden];
        let mut u = vec![0.0f32; self.hidden];
        let mut y = vec![0.0f32; self.hidden];
        let mut logits = vec![0.0f32; VOCAB];
        let mut out = Vec::with_capacity(frames.len());

        for frame in frames {
            self.in_proj.forward(frame, &mut u);
            for i in 0..self.hidden {
                let d = sigmoid(self.decay[i]);
                h[i] = d * h[i] + (1.0 - d) * u[i];
            }
            self.mlp.forward(&h, &mut y);
            for v in y.iter_mut() {
                *v = relu(*v);
            }
            self.head.forward(&y, &mut logits);
            out.push(logits.clone());
        }
        out
    }
}

/// Greedy CTC decode: argmax per frame, collapse consecutive repeats, drop blanks.
pub fn ctc_greedy_decode(logits: &[Vec<f32>]) -> String {
    let mut s = String::new();
    let mut prev = usize::MAX;
    for row in logits {
        let mut best = 0usize;
        let mut bv = f32::NEG_INFINITY;
        for (i, &v) in row.iter().enumerate() {
            if v > bv {
                bv = v;
                best = i;
            }
        }
        if best != prev {
            if let Some(c) = idx_to_char(best) {
                s.push(c);
            }
        }
        prev = best;
    }
    s
}
