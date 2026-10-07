//! Live demo: `verdict`'s advisory voice-intent classifier running in
//! SHADOW MODE alongside vocalize's REAL deterministic dispatch
//! (`commands::apply_transcript`) -- it observes the same text, never gates
//! or alters what the real dispatcher does.
//!
//! Run: `cargo run --features verdict --example voice_intent_demo -- "<transcript>"`

use vocalize::commands::{apply_transcript, TextBuffer};
use vocalize::voice_intent::{self, UtteranceKind};
use verdict::Verdict;

fn main() {
    let arg = std::env::args().skip(1).collect::<Vec<_>>().join(" ");
    let text = if arg.is_empty() {
        "please start a new paragraph and then continue with the summary".to_string()
    } else {
        arg
    };

    let mut buf = TextBuffer::new();
    apply_transcript(&mut buf, &text);
    println!("real deterministic dispatch (commands::apply_transcript):");
    println!("  input  -> {text:?}");
    println!("  buffer -> {:?}\n", buf.text);

    println!("advisory verdict::voice_intent classification (shadow mode -- not wired into dispatch):");
    match voice_intent::classify(&text) {
        Verdict::Act(UtteranceKind::LikelyCommand) => println!(
            "  Act(LikelyCommand) -- reads like an unmatched command; a real UI could surface a hint here"
        ),
        Verdict::Act(UtteranceKind::Dictation) => {
            println!("  Act(Dictation) -- ordinary text, no hint needed")
        }
        Verdict::Review(guess) => println!("  Review({guess:?}) -- unsure, no hint surfaced"),
        Verdict::Escalate => println!("  Escalate -- no confident guess, no hint surfaced"),
    }
}
