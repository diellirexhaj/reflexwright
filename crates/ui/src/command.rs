//! The commands. Every button runs one of them, and all of them can be typed.

/// Name, what to type, and what it does.
pub const COMMANDS: [(&str, &str, &str); 50] = [
    ("example", "example wrist|motor|room|pump", "Open a project with simulated recordings"),
    ("new", "new <name>", "Start an empty project"),
    ("open", "open [name or folder]", "Open a project"),
    ("save", "save [name]", "Save the project, or a copy under another name"),
    ("connect", "connect wrist|motor|room|pump|mouse|mic|<port> [speed]", "Connect a sensor"),
    ("disconnect", "disconnect", "Let go of the sensor"),
    ("sensor", "sensor <label>", "Tell the simulated sensor what to do"),
    ("record", "record <label> [seconds]", "Record from the sensor"),
    ("stop", "stop", "End the recording or the running job"),
    ("pause", "pause", "Freeze the live charts, or let them run"),
    ("import", "import [files or folders]", "Read WAV, CSV or Edge Impulse files, and labels of Audacity"),
    ("columns", "columns time|value|label|group|skip ...", "Say what each column of the table means"),
    ("select", "select <recording, label or group>|all|none", "Select several recordings at once"),
    ("label", "label <name>", "Label the selected part, or the whole recording"),
    ("cut", "cut [name]", "Find the loud moments and label each of them"),
    ("group", "group [name]", "Say who or what it comes from: a person, a day, a machine"),
    ("mark", "mark test|training|off|on", "Set the selected recordings aside, or switch them off"),
    ("play", "play [from s] [to s]", "Play the selected part, or stop"),
    ("quiet", "quiet <label>", "This label means that nothing happens, or not any more"),
    ("rename", "rename <label> <new name>", "Rename a label everywhere"),
    ("delete", "delete", "Delete the selected label or recording"),
    ("split", "split [percent]", "Set recordings aside for the test"),
    ("goal", "goal kinds|normal|number", "Tell things apart, notice change, or predict a number"),
    ("normal", "normal <label>", "This label is normal, or not any more"),
    ("watch", "watch suggest [count]|all|<features>", "Which features are compared with normal"),
    ("suggest", "suggest", "Settings that suit this kind of data"),
    ("window", "window <ms> [step ms]", "How much data the model sees at a time"),
    ("block", "block movement|waveform|spectrogram|sound|cepstrum", "How readings become features"),
    ("layers", "layers C16x3 P2 avg", "The layers of the network"),
    ("epochs", "epochs <n>", "How long to train at most"),
    ("train", "train", "Train a new build"),
    ("tune", "tune [count]", "Try many settings and compare them"),
    ("limits", "limits <kB memory> <kB flash> [ms] [lean]|off", "What the tuner may spend, and how much less memory counts"),
    ("use", "use <n>", "Take the settings of line n of the tuner"),
    ("build", "build <n>", "Use another build"),
    ("test", "test", "Try the build on recordings it never saw"),
    ("rehearse", "rehearse [minutes]", "Play it a long stream made of the test recordings"),
    ("threshold", "threshold <percent>|best [answers] [pause]", "How sure the model has to be, and how smooth"),
    ("alarm", "alarm <border>|best|auto [answers] [pause]", "From where on something is not normal any more"),
    ("map", "map", "Show all windows as a cloud of points"),
    ("board", "board <name>|add <name> <core> <MHz> <kB> <kB>|remove <name>", "Choose the board, or describe your own"),
    ("verify", "verify", "Compile the export and compare it with the app, bit by bit"),
    ("export", "export c|arduino|espidf|rust [folder or zip]", "Write the code for the chip"),
    ("sketch", "sketch [bmi270|lsm9ds1|mpu6050|adxl345|lis3dh|pdm|i2s|analog] [rate] [folder]", "Write a sketch that sends readings from a board"),
    ("report", "report [folder]", "Write a page about the build"),
    ("view", "view live|recording|features|training|map|tuner|test|deploy", "Go to a view"),
    ("undo", "undo", "Take back the last change of the data"),
    ("redo", "redo", "Bring it back"),
    ("clear", "clear", "Empty the journal"),
    ("help", "help", "List all commands"),
];

/// Splits a line into words. Quotes keep spaces together.
pub fn words(line: &str) -> Vec<String> {
    let (mut out, mut word, mut any) = (Vec::new(), String::new(), false);
    let mut quote = None;
    for c in line.chars() {
        match c {
            c if quote == Some(c) => quote = None,
            '"' | '\'' if quote.is_none() && word.is_empty() => (quote, any) = (Some(c), true),
            c if c.is_whitespace() && quote.is_none() => {
                if any || !word.is_empty() {
                    out.push(std::mem::take(&mut word));
                }
                any = false;
            }
            c => word.push(c),
        }
    }
    if any || !word.is_empty() {
        out.push(word);
    }
    out
}

/// Puts a name into quotes if it needs them.
pub fn quote(name: &str) -> String {
    let mark = if name.contains('"') { '\'' } else { '"' };
    if name.is_empty() || name.contains([' ', '\t', '"', '\'']) { format!("{mark}{name}{mark}") } else { name.into() }
}

/// Commands that begin like this, best first.
pub fn matching(start: &str) -> impl Iterator<Item = &'static (&'static str, &'static str, &'static str)> {
    let first = start.split_whitespace().next().unwrap_or("").to_lowercase();
    let whole = start.contains(char::is_whitespace);
    COMMANDS.iter().filter(move |c| if whole { c.0 == first } else { c.0.starts_with(&first) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quotes_keep_names_together() {
        assert_eq!(words("record \"bearing worn\" 5"), ["record", "bearing worn", "5"]);
        assert_eq!(words("sensor 'bearing worn'"), ["sensor", "bearing worn"]);
        assert_eq!(words("label don't"), ["label", "don't"]);
        assert_eq!(words(&format!("label {}", quote("5\" pipe")))[1], "5\" pipe");
        assert_eq!(words("  a   b "), ["a", "b"]);
        assert_eq!(words(&format!("label {}", quote("up and down")))[1], "up and down");
    }

    #[test]
    fn commands_are_found_by_their_beginning() {
        assert_eq!(matching("tr").next().unwrap().0, "train");
        assert_eq!(matching("record wave").count(), 1);
        assert_eq!(matching("").count(), COMMANDS.len());
    }
}
