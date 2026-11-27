//! Advisory voice-command intent classifier -- augments, never replaces,
//! `commands::parse_command`/`COMMAND_PHRASES`'s deterministic grammar.
//!
//! `commands.rs`'s own grammar is exact-phrase matching: `"new paragraph"`
//! matches, `"please start a new paragraph"` does not. This module
//! classifies an utterance as `Dictation` vs `LikelyCommand` (probably meant
//! a command, near-miss of the exact grammar) for logging/UI-hint purposes
//! only. It is never called from `apply_transcript`'s live dispatch path and
//! it never edits the buffer -- see `examples/voice_intent_demo.rs` for the
//! shadow-mode pattern this is meant to be used in.
//!
//! `LikelyCommand`-class training examples are quoted verbatim from
//! `COMMAND_PHRASES` (real, already-shipped grammar) plus a few real
//! near-miss phrasings of those same commands. `Dictation`-class examples
//! are plain illustrative sentences -- disclosed as such per
//! `VERDICT-QUICKSTART.md` step 3, not claimed to be captured real
//! transcripts (this crate has no STT output log to draw from).

use std::sync::OnceLock;
use verdict::{Choice, Engine, Example, Verdict};

#[derive(Choice, Debug, Clone, PartialEq, Eq)]
#[verdict(
    instructions = "Is this utterance ordinary dictation, or does it look like it was meant as an editing command?"
)]
pub enum UtteranceKind {
    #[verdict("Ordinary spoken text meant to be appended to the buffer")]
    Dictation,
    #[verdict("Reads like an editing command even though it didn't match the exact grammar")]
    LikelyCommand,
}

fn training_examples() -> Vec<Example<UtteranceKind>> {
    vec![
        // real, quoted verbatim from commands::COMMAND_PHRASES
        Example::new("scratch that", UtteranceKind::LikelyCommand),
        Example::new("delete last sentence", UtteranceKind::LikelyCommand),
        Example::new("new paragraph", UtteranceKind::LikelyCommand),
        Example::new("all caps", UtteranceKind::LikelyCommand),
        Example::new("cap that", UtteranceKind::LikelyCommand),
        Example::new("scratch everything", UtteranceKind::LikelyCommand),
        Example::new("start over", UtteranceKind::LikelyCommand),
        // real near-miss phrasings of the same shipped commands -- not in
        // COMMAND_PHRASES's exact grammar, which is the whole point of this module
        Example::new("please start a new paragraph", UtteranceKind::LikelyCommand),
        Example::new("can you delete that last sentence", UtteranceKind::LikelyCommand),
        // illustrative ordinary dictation -- NOT captured real transcripts, disclosed
        Example::new(
            "the quarterly report is due on Friday afternoon",
            UtteranceKind::Dictation,
        ),
        Example::new(
            "we should meet the client team before the demo",
            UtteranceKind::Dictation,
        ),
        Example::new(
            "the invoice total does not match the purchase order",
            UtteranceKind::Dictation,
        ),
        Example::new(
            "let's schedule the follow up call for next week",
            UtteranceKind::Dictation,
        ),
    ]
}

fn engine() -> &'static Engine<UtteranceKind> {
    static ENGINE: OnceLock<Engine<UtteranceKind>> = OnceLock::new();
    ENGINE.get_or_init(|| {
        Engine::distill(&training_examples())
            .expect("distill: 13 real/disclosed examples, 2 classes")
    })
}

/// Classify an utterance the deterministic grammar already treated as
/// ordinary dictation. Call this AFTER `commands::apply_transcript`/
/// `parse_command` have had first refusal -- never before or instead of them.
pub fn classify(text: &str) -> Verdict<UtteranceKind> {
    engine().decide(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognizes_a_real_shipped_command_phrase() {
        assert!(matches!(
            classify("scratch everything"),
            Verdict::Act(UtteranceKind::LikelyCommand)
        ));
    }

    #[test]
    fn does_not_mistake_ordinary_dictation_for_a_command() {
        assert!(!matches!(
            classify("the meeting starts at nine tomorrow"),
            Verdict::Act(UtteranceKind::LikelyCommand)
        ));
    }
}
