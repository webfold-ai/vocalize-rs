//! Streaming decode with LocalAgreement self-revision.
//!
//! As audio accumulates we re-decode the whole buffer; we *commit* the prefix that
//! agrees with the previous decode and keep the tail provisional. The committed text
//! is stable; the provisional tail may be rewritten as more audio arrives — the
//! "transcript stabilizes a beat behind your voice" behavior.

use crate::dsp::MelFrontend;
use crate::model::{ctc_greedy_decode, AcousticModel, Config};

pub struct StreamingSession {
    fe: MelFrontend,
    model: AcousticModel,
    audio: Vec<f32>,
    prev_hyp: String,
    committed: usize, // committed prefix length, in chars
}

impl StreamingSession {
    pub fn new() -> Self {
        let fe = MelFrontend::new_16k();
        let model = AcousticModel::random(Config::small(fe.n_mels), 0xABCD);
        Self {
            fe,
            model,
            audio: Vec::new(),
            prev_hyp: String::new(),
            committed: 0,
        }
    }

    /// Feed an audio chunk. Returns `(committed_text, provisional_tail)`.
    pub fn feed(&mut self, chunk: &[f32]) -> (String, String) {
        self.audio.extend_from_slice(chunk);
        let logits = self.model.forward(&self.fe.logmel(&self.audio));
        let hyp = ctc_greedy_decode(&logits);

        // LocalAgreement-2: commit up to the longest prefix shared with the last decode.
        let agreed = common_prefix_len(&hyp, &self.prev_hyp);
        self.committed = self.committed.max(agreed);

        let committed: String = hyp.chars().take(self.committed).collect();
        let provisional: String = hyp.chars().skip(self.committed).collect();
        self.prev_hyp = hyp;
        (committed, provisional)
    }

    pub fn reset(&mut self) {
        self.audio.clear();
        self.prev_hyp.clear();
        self.committed = 0;
    }
}

impl Default for StreamingSession {
    fn default() -> Self {
        Self::new()
    }
}

fn common_prefix_len(a: &str, b: &str) -> usize {
    a.chars().zip(b.chars()).take_while(|(x, y)| x == y).count()
}

#[cfg(test)]
mod tests {
    use super::common_prefix_len;

    #[test]
    fn lcp() {
        assert_eq!(common_prefix_len("hello wor", "hello world"), 9);
        assert_eq!(common_prefix_len("abc", "xyz"), 0);
        assert_eq!(common_prefix_len("", "anything"), 0);
    }
}
