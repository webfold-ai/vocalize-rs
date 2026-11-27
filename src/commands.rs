//! Voice-command editing over a text buffer ("scratch that", "new line", …).
//!
//! This is an application-layer feature, independent of acoustic-model training:
//! it operates on recognized text, so it works and is unit-tested today.

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Command {
    ScratchThat,        // delete the last word
    DeleteLastSentence, // delete back to the previous sentence boundary
    ClearAll,           // wipe the whole buffer ("scratch everything", "start over")
    NewLine,
    NewParagraph,
    CapLastWord,     // capitalize the first letter of the last word
    AllCapsLastWord, // uppercase the last word
}

/// Recognize a trailing command phrase. Returns `Some(cmd)` if it matches.
pub fn parse_command(phrase: &str) -> Option<Command> {
    match phrase.trim().to_lowercase().as_str() {
        "scratch that" | "delete that" => Some(Command::ScratchThat),
        "delete last sentence" => Some(Command::DeleteLastSentence),
        "new line" | "newline" => Some(Command::NewLine),
        "new paragraph" => Some(Command::NewParagraph),
        "cap that" | "capitalize that" => Some(Command::CapLastWord),
        "all caps" => Some(Command::AllCapsLastWord),
        _ => None,
    }
}

/// Command phrases as normalized word sequences, **longest first** so multi-word
/// phrases win over their prefixes (`delete last sentence` before `delete that`,
/// `new paragraph` before `new line`).
const COMMAND_PHRASES: &[(&[&str], Command)] = &[
    (&["delete", "last", "sentence"], Command::DeleteLastSentence),
    (&["scratch", "everything"], Command::ClearAll),
    (&["scratch", "all"], Command::ClearAll),
    (&["clear", "everything"], Command::ClearAll),
    (&["delete", "everything"], Command::ClearAll),
    (&["start", "over"], Command::ClearAll),
    (&["new", "paragraph"], Command::NewParagraph),
    (&["capitalize", "that"], Command::CapLastWord),
    (&["scratch", "that"], Command::ScratchThat),
    (&["delete", "that"], Command::ScratchThat),
    (&["new", "line"], Command::NewLine),
    (&["cap", "that"], Command::CapLastWord),
    (&["all", "caps"], Command::AllCapsLastWord),
    (&["newline"], Command::NewLine),
];

/// Trailing words swallowed after a `ClearAll` so "scratch everything **that I've said
/// so far**" wipes cleanly without re-dictating the filler. Bounded to this set (and the
/// sentence end) so it never eats genuine new speech that follows the wipe.
const CLEAR_FILLER: &[&str] = &[
    "that", "i", "i've", "ive", "have", "said", "so", "far", "all", "everything", "it", "of",
];

/// **Correction leads** — the flaw markers (Axiom V). A correction is NOT a fixed op; it's a
/// *substitution*: the words after the lead destructively cancel the matching recent span and
/// the resolved intent collapses out in one pass. Normalized, **longest-first** so "wait no I
/// meant" wins over "wait no". Bare "actually" is excluded (it's usually filler — "I actually
/// agree"); only the comma form "actually," triggers, handled separately at the call site.
const CORRECTION_LEADS: &[&[&str]] = &[
    &["wait", "no", "i", "meant"],
    &["wait", "no", "i", "mean"],
    &["no", "i", "meant"],
    &["no", "i", "mean"],
    &["i", "meant"],
    &["i", "mean"],
    &["make", "that"],
];

/// If a correction lead starts at `norm[0..]`, return its token length.
fn match_correction_at(norm: &[String]) -> Option<usize> {
    for lead in CORRECTION_LEADS {
        if norm.len() >= lead.len() && lead.iter().zip(norm).all(|(a, b)| *a == b.as_str()) {
            return Some(lead.len());
        }
    }
    None
}

/// Normalize a transcript token for command matching: lowercase, strip surrounding
/// punctuation. So whisper's "Scratch" / "that?" / "that." all match the grammar.
fn normalize_token(t: &str) -> String {
    t.trim_matches(|c: char| !c.is_alphanumeric()).to_lowercase()
}

/// If a command phrase starts at `norm[0..]`, return it and the number of tokens it spans.
fn match_command_at(norm: &[String]) -> Option<(Command, usize)> {
    for (phrase, cmd) in COMMAND_PHRASES {
        if norm.len() >= phrase.len()
            && phrase.iter().zip(norm).all(|(a, b)| *a == b.as_str())
        {
            return Some((cmd.clone(), phrase.len()));
        }
    }
    None
}

/// Apply a dictated transcript to the buffer, interpreting embedded voice commands
/// **inline**. Walks the words left to right: a recognized command phrase is consumed
/// and applied at that point in the stream (e.g. "scratch that" deletes the word just
/// dictated); every other word is appended. This is what makes commands edit a
/// continuous dictation — `parse_command` only matches a whole-utterance command, but a
/// toggle session interleaves commands with text ("…on Wednesday. Scratch that. Tuesday.").
pub fn apply_transcript(buf: &mut TextBuffer, transcript: &str) {
    let tokens: Vec<&str> = transcript.split_whitespace().collect();
    let norm: Vec<String> = tokens.iter().map(|t| normalize_token(t)).collect();
    let mut i = 0;
    while i < tokens.len() {
        // A correction lead ("wait no I meant", "make that", "actually,") is a flaw injection
        // (Axiom V): the span after it cancels the matching recent span and the resolved intent
        // collapses out — a substitution, not a fixed op. Checked before the fixed commands.
        let corr = match_correction_at(&norm[i..])
            .map(|len| (len, false))
            // "actually," (comma form only) is a discourse correction; bare "actually" is filler.
            .or_else(|| (norm[i] == "actually" && tokens[i].ends_with(',')).then_some((1, true)));
        if let Some((lead, _comma)) = corr {
            let start = i + lead;
            // the replacement span = up to the sentence end, capped (a correction is short).
            let mut end = start;
            while end < tokens.len() && end - start < 8 {
                let stop = tokens[end].ends_with(['.', '!', '?']);
                end += 1;
                if stop {
                    break;
                }
            }
            let span = &tokens[start..end];
            if span.is_empty() {
                // a bare lead with nothing after ("…make that") → treat as scratch-that.
                buf.apply(&Command::ScratchThat);
            } else {
                // destructive interference: cancel `span.len()` matching recent words, then
                // strike the replacement — symmetric substitution ("the red car" → "the blue one").
                for _ in 0..span.len() {
                    buf.apply(&Command::ScratchThat);
                }
                for w in span {
                    buf.push_word(w);
                }
            }
            i = end;
        } else if let Some((cmd, len)) = match_command_at(&norm[i..]) {
            buf.apply(&cmd);
            i += len;
            // "scratch everything" et al. are whole-sentence intents — swallow the
            // bounded trailing filler ("…that I've said so far.") through any sentence
            // end so it isn't re-dictated after the wipe.
            if cmd == Command::ClearAll {
                while i < tokens.len() && CLEAR_FILLER.contains(&norm[i].as_str()) {
                    let ends_sentence = tokens[i].ends_with(['.', '!', '?']);
                    i += 1;
                    if ends_sentence {
                        break;
                    }
                }
            }
        } else {
            buf.push_word(tokens[i]);
            i += 1;
        }
    }
}

#[derive(Default, Clone)]
pub struct TextBuffer {
    pub text: String,
}

impl TextBuffer {
    pub fn new() -> Self {
        Self::default()
    }

    /// Append a dictated word with appropriate spacing.
    pub fn push_word(&mut self, w: &str) {
        if !self.text.is_empty() && !self.text.ends_with('\n') && !self.text.ends_with(' ') {
            self.text.push(' ');
        }
        self.text.push_str(w);
    }

    pub fn apply(&mut self, cmd: &Command) {
        match cmd {
            Command::ScratchThat => self.delete_last_word(),
            Command::DeleteLastSentence => self.delete_last_sentence(),
            Command::ClearAll => self.text.clear(),
            Command::NewLine => {
                self.text = self.text.trim_end().to_string();
                self.text.push('\n');
            }
            Command::NewParagraph => {
                self.text = self.text.trim_end().to_string();
                self.text.push_str("\n\n");
            }
            Command::CapLastWord => self.transform_last_word(capitalize),
            Command::AllCapsLastWord => self.transform_last_word(|w| w.to_uppercase()),
        }
    }

    fn delete_last_word(&mut self) {
        let trimmed = self.text.trim_end();
        match trimmed.rfind(char::is_whitespace) {
            Some(i) => self.text = trimmed[..i].to_string(),
            None => self.text.clear(),
        }
    }

    fn delete_last_sentence(&mut self) {
        let t = self.text.trim_end().to_string();
        let body = t.trim_end_matches(|c| matches!(c, '.' | '!' | '?' | ' '));
        match body.rfind(|c| matches!(c, '.' | '!' | '?')) {
            Some(i) => self.text = t[..=i].to_string(),
            None => self.text.clear(),
        }
    }

    fn transform_last_word(&mut self, f: impl Fn(&str) -> String) {
        let trimmed = self.text.trim_end().to_string();
        match trimmed.rfind(char::is_whitespace) {
            Some(i) => self.text = format!("{}{}", &trimmed[..=i], f(&trimmed[i + 1..])),
            None => self.text = f(&trimmed),
        }
    }
}

fn capitalize(w: &str) -> String {
    let mut chars = w.chars();
    match chars.next() {
        Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
        None => String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dictate_and_scratch() {
        let mut b = TextBuffer::new();
        for w in ["send", "it", "to", "john"] {
            b.push_word(w);
        }
        assert_eq!(b.text, "send it to john");
        b.apply(&Command::ScratchThat);
        assert_eq!(b.text, "send it to");
        b.push_word("jane");
        assert_eq!(b.text, "send it to jane");
    }

    #[test]
    fn capitalization() {
        let mut b = TextBuffer::new();
        b.push_word("hello");
        b.apply(&Command::CapLastWord);
        assert_eq!(b.text, "Hello");
        b.push_word("there");
        b.apply(&Command::AllCapsLastWord);
        assert_eq!(b.text, "Hello THERE");
    }

    #[test]
    fn newline_and_sentence() {
        let mut b = TextBuffer::new();
        b.push_word("hello");
        b.apply(&Command::NewLine);
        assert_eq!(b.text, "hello\n");

        let mut s = TextBuffer { text: "one. two.".to_string() };
        s.apply(&Command::DeleteLastSentence);
        assert_eq!(s.text, "one.");
    }

    #[test]
    fn parse() {
        assert_eq!(parse_command("scratch that"), Some(Command::ScratchThat));
        assert_eq!(parse_command("New Line"), Some(Command::NewLine));
        assert_eq!(parse_command("hello world"), None);
    }

    #[test]
    fn inline_scratch_with_whisper_punctuation() {
        // Mid-stream command, with whisper's casing + trailing "?" — the real shape.
        let mut b = TextBuffer::new();
        apply_transcript(&mut b, "do it on Wednesday. Scratch that? Tuesday.");
        assert_eq!(b.text, "do it on Tuesday.");
    }

    #[test]
    fn inline_cap_and_newline() {
        let mut b = TextBuffer::new();
        apply_transcript(&mut b, "hello cap that new line world");
        assert_eq!(b.text, "Hello\nworld");
    }

    #[test]
    fn inline_longest_phrase_wins() {
        // "delete last sentence" must beat the "delete that"/"new line" prefixes.
        let mut b = TextBuffer { text: "one. two.".to_string() };
        apply_transcript(&mut b, "delete last sentence");
        assert_eq!(b.text, "one.");
    }

    #[test]
    fn plain_words_with_command_lookalikes() {
        // A bare "scratch" (no "that") is just a word, not a command.
        let mut b = TextBuffer::new();
        apply_transcript(&mut b, "scratch the surface");
        assert_eq!(b.text, "scratch the surface");
    }

    #[test]
    fn clear_all_wipes_and_consumes_filler() {
        let mut b = TextBuffer { text: "important meeting notes".to_string() };
        apply_transcript(&mut b, "scratch everything that I've said so far. New plan.");
        assert_eq!(b.text, "New plan.");
    }

    #[test]
    fn clear_all_bare_and_start_over() {
        let mut b = TextBuffer { text: "some stuff".to_string() };
        apply_transcript(&mut b, "start over");
        assert_eq!(b.text, "");
    }

    #[test]
    fn troll_scratch_my_is_not_a_command() {
        // The real troll transcript: "scratch my …" must stay literal — not a wipe,
        // not a delete. Only the explicit "scratch everything" intent clears.
        let mut b = TextBuffer::new();
        apply_transcript(&mut b, "can you scratch my balls really itchy");
        assert_eq!(b.text, "can you scratch my balls really itchy");
    }

    #[test]
    fn correction_wait_no_i_meant() {
        // The canonical flaw injection: the replacement collapses out, the dissonance cancels.
        let mut b = TextBuffer::new();
        apply_transcript(&mut b, "let's meet on Wednesday wait no I meant Tuesday.");
        assert_eq!(b.text, "let's meet on Tuesday.");
    }

    #[test]
    fn correction_make_that_substitutes() {
        let mut b = TextBuffer::new();
        apply_transcript(&mut b, "send it to John make that Jane");
        assert_eq!(b.text, "send it to Jane");
    }

    #[test]
    fn correction_symmetric_multiword() {
        // span length = cancel length → "the red car" becomes "the blue car".
        let mut b = TextBuffer::new();
        apply_transcript(&mut b, "I want the red car I mean the blue car");
        assert_eq!(b.text, "I want the blue car");
    }

    #[test]
    fn actually_filler_is_not_a_correction() {
        // Bare "actually" mid-clause is filler — must NOT cancel anything.
        let mut b = TextBuffer::new();
        apply_transcript(&mut b, "I actually agree with that");
        assert_eq!(b.text, "I actually agree with that");
    }

    #[test]
    fn actually_comma_is_a_correction() {
        // The comma form IS a discourse correction.
        let mut b = TextBuffer::new();
        apply_transcript(&mut b, "ship it Friday actually, Monday");
        assert_eq!(b.text, "ship it Monday");
    }
}
