//! Voice-command editing over a text buffer ("scratch that", "new line", …).
//!
//! This is an application-layer feature, independent of acoustic-model training:
//! it operates on recognized text, so it works and is unit-tested today.

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Command {
    ScratchThat,        // delete the last word
    DeleteLastSentence, // delete back to the previous sentence boundary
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

#[derive(Default)]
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
}
