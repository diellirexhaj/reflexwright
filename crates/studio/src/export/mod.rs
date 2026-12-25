//! Turns a model into source code for a chip.

mod bundle;
pub mod c;
pub mod rust;
pub mod sketch;

pub use bundle::{Kit, Target, report, write};
pub use sketch::{Checks, Sensor, Verdict};

/// A file of the export: its path inside the folder, and the text.
#[derive(Clone, Debug, PartialEq)]
pub struct File {
    pub path: String,
    pub text: String,
}

impl File {
    fn new(path: &str, text: impl Into<String>) -> Self {
        Self { path: path.into(), text: text.into() }
    }
}

/// Numbers in lines of readable length.
fn table<T>(values: &[T], write: impl Fn(&T) -> String) -> String {
    let mut out = String::new();
    let mut width = 0;
    for v in values {
        let word = write(v);
        if width + word.len() > 96 {
            out.push('\n');
            width = 0;
        }
        out.push_str(if width == 0 { "    " } else { " " });
        out.push_str(&word);
        out.push(',');
        width += word.len() + 2;
    }
    out
}

/// A class name as a piece of source code: only plain signs, everything else escaped.
fn quoted(text: &str) -> String {
    let mut out = String::from("\"");
    for c in text.chars() {
        match c {
            '"' | '\\' => out.extend(['\\', c]),
            ' '..='~' => out.push(c),
            _ => out.push('?'),
        }
    }
    out.push('"');
    out
}

/// Text that cannot end a comment early or start a new line in it.
fn comment(text: &str) -> String {
    text.chars().map(|c| if c.is_control() || c == '*' { ' ' } else { c }).collect()
}
