//! Reads recordings from files: tables, sound, the formats of Edge Impulse, and whole folders.

use crate::data::{Recording, Span, resample};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// Sound is brought to this rate. Speech and most sounds of machines fit in, and small chips can keep up.
pub const SOUND_RATE: f32 = 16_000.0;
/// More than this is not read from one folder, because everything is kept in memory.
const FOLDER_BYTES: u64 = 700 << 20;
const KINDS: [&str; 6] = ["wav", "csv", "tsv", "txt", "json", "cbor"];
/// Folders with these names say what a file is for, not what it shows.
const PLAIN: [&str; 18] = [
    "recording", "recordings", "sample", "samples", "data", "dataset", "file", "files", "audio", "untitled", "new", "test", "testing", "train",
    "training", "validation", "log", "export",
];

/// What a column of a table means.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Role {
    Time,
    Value,
    /// What happens in this line. Equal lines in a row become one labelled part.
    Label,
    /// Who or what it comes from. Every change starts a new recording.
    Group,
    Skip,
}

impl Role {
    pub const ALL: [Role; 5] = [Role::Time, Role::Value, Role::Label, Role::Group, Role::Skip];

    pub fn word(self) -> &'static str {
        match self {
            Role::Time => "time",
            Role::Value => "value",
            Role::Label => "label",
            Role::Group => "group",
            Role::Skip => "skip",
        }
    }
}

/// The beginning of a table, to choose what its columns mean.
#[derive(Clone, Debug, PartialEq)]
pub struct Look {
    pub names: Vec<String>,
    pub rows: Vec<Vec<String>>,
    pub roles: Vec<Role>,
}

#[derive(Clone, Debug, Default)]
pub struct Options {
    /// For tables without a column for the time.
    pub rate: f32,
    /// Everything is brought to this rate, so that it fits what is already there.
    pub target: Option<f32>,
    /// What the columns mean, for each kind of table. The key comes from [`key`].
    pub roles: HashMap<String, Vec<Role>>,
}

/// A file with what is known about it from the outside.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Item {
    pub path: PathBuf,
    pub name: Option<String>,
    pub label: Option<String>,
    /// Labelled parts, in readings.
    pub spans: Vec<Span>,
    pub test: Option<bool>,
    pub group: String,
}

/// Recordings of one file, and something worth knowing about them.
#[derive(Debug)]
pub struct Read {
    pub recordings: Vec<Recording>,
    pub note: Option<String>,
}

/// Tables with the same columns share what these mean.
pub fn key(names: &[String]) -> String {
    names.join("\t")
}

fn could_not(path: &Path, e: impl std::fmt::Display) -> String {
    format!("{} could not be read: {e}", path.display())
}

fn extension(path: &Path) -> String {
    path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default()
}

fn stem(path: &Path) -> String {
    path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()
}

/// Files and folders become a list of files. The second value says what was left out.
pub fn find(paths: &[PathBuf]) -> (Vec<Item>, Vec<String>) {
    let (mut out, mut notes) = (Vec::new(), Vec::new());
    for path in paths {
        if path.is_dir() {
            folder(path, &mut out, &mut notes);
        } else if path.file_name().is_some_and(|n| n == "info.labels") {
            listed(path, &mut out, &mut notes);
        } else {
            out.push(Item { path: path.clone(), ..Item::default() });
        }
    }
    // Labels of Audacity lie next to the sound and are read together with it.
    let sounds: Vec<PathBuf> = out.iter().filter(|i| extension(&i.path) == "wav").map(|i| i.path.with_extension("")).collect();
    out.retain(|i| extension(&i.path) != "txt" || !sounds.contains(&i.path.with_extension("")));
    (out, notes)
}

fn folder(path: &Path, out: &mut Vec<Item>, notes: &mut Vec<String>) {
    let list = path.join("info.labels");
    if list.exists() {
        return listed(&list, out, notes);
    }
    let (mut files, mut open) = (Vec::new(), vec![path.to_path_buf()]);
    while let Some(next) = open.pop() {
        let Ok(entries) = std::fs::read_dir(&next) else { continue };
        for e in entries.flatten() {
            let path = e.path();
            if e.file_name().to_string_lossy().starts_with(['.', '_']) {
                continue;
            }
            if path.is_dir() {
                open.push(path);
            } else if KINDS.contains(&extension(&path).as_str()) {
                files.push((path, e.metadata().map_or(0, |m| m.len())));
            }
        }
    }
    files.sort();
    // With several folders, each of them is a label.
    let mut folders = BTreeMap::<String, Vec<(PathBuf, u64)>>::new();
    for (file, size) in files {
        let name = file.parent().and_then(|p| p.file_name()).map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        folders.entry(name).or_default().push((file, size));
    }
    let labels = folders.keys().filter(|k| !PLAIN.contains(&k.to_lowercase().as_str())).count() > 1;
    let all: u64 = folders.values().flatten().map(|f| f.1).sum();
    let share = (FOLDER_BYTES as f64 / all.max(1) as f64).min(1.0);
    let (mut had, mut taken) = (0, 0);
    for (name, files) in folders {
        let keep = ((files.len() as f64 * share).ceil() as usize).min(files.len());
        (had, taken) = (had + files.len(), taken + keep);
        for k in 0..keep {
            // Spread over the whole folder, so that not only the first speaker is in it.
            let path = files[k * files.len() / keep].0.clone();
            let test = path.strip_prefix(path.ancestors().nth(4).unwrap_or(&path)).ok().and_then(purpose);
            // The Speech Commands files begin with a number for the person who speaks.
            let group = stem(&path).split_once("_nohash_").map(|(g, _)| g.to_string()).unwrap_or_default();
            let label = (labels && !PLAIN.contains(&name.to_lowercase().as_str())).then(|| name.clone());
            out.push(Item { path, label, test, group, ..Item::default() });
        }
    }
    if taken < had {
        notes.push(format!("Took {taken} of {had} files, evenly from every folder, so that they fit into the memory"));
    }
}

/// Whether a file lies in a folder for the training or for the test.
fn purpose(path: &Path) -> Option<bool> {
    path.parent()?.components().rev().find_map(|c| match c.as_os_str().to_string_lossy().to_lowercase().as_str() {
        "test" | "testing" => Some(true),
        "train" | "training" => Some(false),
        _ => None,
    })
}

/// The list that Edge Impulse writes next to exported files.
fn listed(path: &Path, out: &mut Vec<Item>, notes: &mut Vec<String>) {
    let json: serde_json::Value = match std::fs::read_to_string(path).map_err(|e| e.to_string()).and_then(|t| serde_json::from_str(&t).map_err(|e| e.to_string())) {
        Ok(json) => json,
        Err(e) => return notes.push(could_not(path, e)),
    };
    let base = path.parent().unwrap_or(Path::new("."));
    let mut missing = 0;
    for f in json["files"].as_array().into_iter().flatten() {
        let Some(file) = f["path"].as_str() else { continue };
        let at = base.join(file);
        // A list must not reach out of its own folder.
        if Path::new(file).components().any(|c| !matches!(c, std::path::Component::Normal(_) | std::path::Component::CurDir)) || !at.exists() {
            missing += 1;
            continue;
        }
        let label = &f["label"];
        let text = |v: &serde_json::Value| v.as_str().map(String::from).filter(|t| !t.is_empty());
        out.push(Item {
            path: at,
            name: text(&f["name"]),
            label: text(label).or_else(|| text(&label["label"])),
            spans: parts(&label["labels"]),
            test: f["category"].as_str().map(|c| c.starts_with("test")),
            group: String::new(),
        });
    }
    if missing > 0 {
        notes.push(format!("{missing} files of the list {} are not there", path.display()));
    }
}

fn parts(list: &serde_json::Value) -> Vec<Span> {
    let one = |p: &serde_json::Value| {
        let (from, to) = (p["startIndex"].as_u64()? as usize, p["endIndex"].as_u64()? as usize);
        Some(Span { from, to: to + 1, label: p["label"].as_str()?.into() })
    };
    list.as_array().into_iter().flatten().filter_map(one).filter(|s| s.from < s.to).collect()
}

/// Shows the beginning of a table, with a guess of what the columns mean.
pub fn look(path: &Path) -> Result<Look, String> {
    use std::io::Read as _;
    // The beginning is enough, however long the file is.
    let mut bytes = Vec::new();
    std::fs::File::open(path).and_then(|f| f.take(1 << 18).read_to_end(&mut bytes)).map_err(|e| could_not(path, e))?;
    let text = String::from_utf8_lossy(&bytes);
    let whole = if bytes.len() == 1 << 18 { text.rsplit_once('\n').map_or(&*text, |t| t.0) } else { &text };
    let sheet = Sheet::new(whole)?;
    let rows = sheet.body().take(8).map(|(_, l)| sheet.cells(l).iter().map(|c| c.to_string()).collect()).collect();
    Ok(Look { roles: sheet.guess(), names: sheet.names, rows })
}

/// Whether the file is a table with columns to choose from.
pub fn is_table(path: &Path) -> bool {
    matches!(extension(path).as_str(), "csv" | "tsv" | "txt")
}

struct Raw {
    rate: f32,
    axes: Vec<String>,
    samples: Vec<f32>,
    spans: Vec<Span>,
    group: String,
}

/// Reads a file.
pub fn read(item: &Item, options: &Options) -> Result<Read, String> {
    let path = &item.path;
    let stem = item.name.clone().unwrap_or_else(|| stem(path));
    let load = || std::fs::read(path).map_err(|e| could_not(path, e));
    let single = |(rate, axes, samples): Table| vec![Raw { rate, axes, samples, spans: Vec::new(), group: String::new() }];
    let mut raws = match extension(path).as_str() {
        "wav" => {
            let mut raws = single(wav(path)?);
            if let Some(marks) = std::fs::read_to_string(path.with_extension("txt")).ok().and_then(|t| marks(&t)) {
                let (rate, len) = (raws[0].rate as f64, raws[0].samples.len() / raws[0].axes.len());
                let at = |t: f64| ((t * rate).round().max(0.0) as usize).min(len);
                raws[0].spans = marks.into_iter().map(|(a, b, label)| Span { from: at(a), to: at(b), label }).filter(|s| s.from < s.to).collect();
            }
            raws
        }
        "csv" | "tsv" | "txt" => {
            let bytes = load()?;
            let text = String::from_utf8_lossy(&bytes);
            if marks(&text).is_some() {
                return Err(format!("{stem} contains labels of Audacity, but the sound file with the same name is not next to it."));
            }
            let sheet = Sheet::new(&text)?;
            let roles = options.roles.get(&key(&sheet.names)).filter(|r| r.len() == sheet.names.len()).cloned();
            sheet.read(&roles.unwrap_or_else(|| sheet.guess()), options.rate)?
        }
        "json" => single(edge_impulse(&serde_json::from_slice(&load()?).map_err(|e| format!("{stem} is no valid JSON: {e}"))?)?),
        "cbor" => single(edge_impulse(&cbor(&load()?).ok_or_else(|| format!("{stem} is no valid CBOR file."))?)?),
        other => return Err(format!("{stem}.{other} is no WAV, CSV, TSV, TXT, JSON or CBOR file.")),
    };
    raws.retain(|r| r.samples.len() / r.axes.len().max(1) >= 2);
    if raws.is_empty() {
        return Err(format!("{stem} contains no readings."));
    }
    let mut note = None;
    let many = raws.len() > 1;
    let guessed = item.label.clone().or_else(|| guess_label(path));
    let mut recordings = Vec::new();
    for (i, mut raw) in raws.into_iter().enumerate() {
        let n = raw.axes.len();
        if let Some(bad) = raw.samples.iter().position(|v| !v.is_finite()) {
            return Err(format!("{stem} contains something that is no number, in reading {}.", bad / n + 1));
        }
        let own = !raw.spans.is_empty();
        if !own {
            raw.spans = item.spans.clone();
        }
        if let Some(target) = options.target.filter(|t| (raw.rate / t - 1.0).abs() > 0.02) {
            note = Some(format!("{stem} has {} readings per second and was brought to {target}", raw.rate));
            raw.samples = resample(&raw.samples, n, raw.rate, target);
            for s in &mut raw.spans {
                let at = |k: usize| (k as f64 * target as f64 / raw.rate as f64).round() as usize;
                (s.from, s.to) = (at(s.from), at(s.to));
            }
            raw.rate = target;
        }
        let len = raw.samples.len() / n;
        raw.spans.iter_mut().for_each(|s| s.to = s.to.min(len));
        raw.spans.retain(|s| s.from < s.to);
        raw.spans.sort_by_key(|s| s.from);
        let group = if raw.group.is_empty() { item.group.clone() } else { raw.group };
        let mut r = Recording {
            id: 0,
            name: if many { format!("{stem} {:02}", i + 1) } else { stem.clone() },
            rate: raw.rate,
            axes: raw.axes,
            samples: Arc::new(raw.samples),
            spans: raw.spans,
            test: item.test.unwrap_or(false),
            off: false,
            group,
            source: "file".into(),
            made: 0,
        };
        if let Some(label) = guessed.as_ref().filter(|_| r.spans.is_empty() && !own) {
            r.label_all(label);
        }
        recordings.push(r);
    }
    Ok(Read { recordings, note })
}

/// Reads many files side by side.
pub fn read_all(items: &[Item], options: &Options, stop: &AtomicBool) -> Vec<Result<Read, String>> {
    let one = |i: &Item| if stop.load(Ordering::Relaxed) { Err("Stopped.".into()) } else { read(i, options) };
    items.par_iter().map(one).collect()
}

/// `wave.3k2.csv` and `wave_03.csv` are both labelled `wave`. In a folder that is called `wave` next
/// to others, so is everything else.
pub fn guess_label(path: &Path) -> Option<String> {
    let stem = path.file_stem()?.to_string_lossy().into_owned();
    let first = stem.split('.').next().unwrap_or(&stem);
    let name = first.trim_end_matches(|c: char| c.is_ascii_digit() || matches!(c, '_' | '-' | ' ' | '(' | ')'));
    if name.chars().any(char::is_alphabetic) && !PLAIN.contains(&name.to_lowercase().as_str()) {
        return Some(name.to_string());
    }
    let folder = path.parent()?.file_name()?.to_string_lossy().into_owned();
    (folder.chars().any(char::is_alphabetic) && !PLAIN.contains(&folder.to_lowercase().as_str())).then_some(folder)
}

type Table = (f32, Vec<String>, Vec<f32>);

fn wav(path: &Path) -> Result<Table, String> {
    let bad = |e: hound::Error| could_not(path, e);
    let reader = hound::WavReader::open(path).map_err(bad)?;
    let spec = reader.spec();
    let samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader.into_samples::<f32>().collect::<Result<_, _>>().map_err(bad)?,
        hound::SampleFormat::Int => {
            let full = (1i64 << (spec.bits_per_sample - 1)) as f32;
            reader.into_samples::<i32>().map(|s| s.map(|s| s as f32 / full)).collect::<Result<_, _>>().map_err(bad)?
        }
    };
    let (rate, channels) = (spec.sample_rate as f32, spec.channels as usize);
    if rate < 4000.0 {
        return Ok((rate, (1..=channels).map(|c| format!("axis {c}")).collect(), samples));
    }
    let mono: Vec<f32> = samples.chunks_exact(channels).map(|c| c.iter().sum::<f32>() / channels as f32).collect();
    if rate > SOUND_RATE {
        return Ok((SOUND_RATE, vec!["sound".into()], resample(&mono, 1, rate, SOUND_RATE)));
    }
    Ok((rate, vec!["sound".into()], mono))
}

/// Labels as Audacity exports them: from, to and a name, with tabs in between.
fn marks(text: &str) -> Option<Vec<(f64, f64, String)>> {
    let mut out = Vec::new();
    for line in text.lines().filter(|l| !l.trim().is_empty() && !l.starts_with('\\')) {
        let mut cells = line.splitn(3, '\t');
        let mut time = || cells.next()?.trim().replace(',', ".").parse::<f64>().ok();
        let (from, to) = (time()?, time()?);
        let label = cells.next()?.trim();
        if to < from || label.is_empty() || label.contains('\t') || label.parse::<f64>().is_ok() {
            return None;
        }
        // A label without a length marks a moment. Half a second is a useful part around it.
        out.push(if to == from { (from - 0.1, from + 0.4, label.into()) } else { (from, to, label.into()) });
    }
    (!out.is_empty()).then_some(out)
}

/// A table with one reading per line. Finds out by itself what separates the columns, and whether
/// there is a head line.
struct Sheet<'a> {
    lines: Vec<(usize, &'a str)>,
    separator: char,
    decimal_comma: bool,
    has_head: bool,
    names: Vec<String>,
}

fn named(name: &str, words: &[&str]) -> bool {
    let name = name.to_lowercase();
    name.split(|c: char| !c.is_alphanumeric()).any(|part| words.contains(&part))
}

fn missing(cell: &str) -> bool {
    matches!(cell.to_lowercase().as_str(), "" | "nan" | "na" | "n/a" | "null" | "none" | "?" | "-")
}

/// Seconds of a date like `2024-05-01T12:30:00.25`, or of a time alone.
fn clock(cell: &str) -> Option<f64> {
    let (date, time) = match cell.split_once(['T', ' ']) {
        Some((d, t)) => (Some(d), t),
        None => (None, cell),
    };
    let time = time.trim_end_matches('Z').split('+').next()?;
    let mut parts = time.split(':');
    let mut next = || parts.next()?.replace(',', ".").parse::<f64>().ok();
    let seconds = next()? * 3600.0 + next()? * 60.0 + next().unwrap_or(0.0);
    let Some(date) = date else { return Some(seconds) };
    let mut parts = date.split(['-', '/', '.']).map(|p| p.parse::<i64>().ok());
    let (a, m, b) = (parts.next()??, parts.next()??, parts.next()??);
    let (y, d) = if a > 31 { (a, b) } else { (b, a) };
    // Days since a fixed day, with years that begin in March.
    let (y, m) = if m > 2 { (y, m - 3) } else { (y - 1, m + 9) };
    let days = 365 * y + y.div_euclid(4) - y.div_euclid(100) + y.div_euclid(400) + (153 * m + 2) / 5 + d;
    Some(days as f64 * 86_400.0 + seconds)
}

impl<'a> Sheet<'a> {
    fn new(text: &'a str) -> Result<Self, String> {
        let text = text.trim_start_matches('\u{feff}');
        let lines: Vec<(usize, &str)> = text
            .lines()
            .enumerate()
            .map(|(i, l)| (i + 1, l.trim_matches([' ', '\r'])))
            .filter(|(_, l)| !l.is_empty() && !l.starts_with('#'))
            .collect();
        let sample = lines.get(lines.len() / 2).ok_or("The file is empty.")?.1;
        // A semicolon at the very end of the lines does not separate anything.
        let some: Vec<&str> = lines.iter().step_by(lines.len().div_ceil(20)).map(|l| l.1.trim_end_matches([';', ' '])).collect();
        let usual = |s: &char| some.iter().filter(|l| l.contains(*s)).count() * 2 > some.len();
        let separator = ['\t', ';', ',', ' '].into_iter().find(usual).unwrap_or(',');
        // With semicolons between the columns, a comma is the decimal point of the number.
        let decimal_comma = matches!(separator, ';' | '\t') && sample.contains(',') && !sample.contains('.');
        let mut out = Self { lines, separator, decimal_comma, has_head: false, names: Vec::new() };
        let first: Vec<String> = out.cells(out.lines[0].1).iter().map(|c| c.to_string()).collect();
        // Words stand in the first line of many tables without a head too, in a column for labels.
        let numbers = |i: usize| out.lines.get(i).map_or(0, |l| out.cells(l.1).iter().filter(|c| out.number(c).is_some()).count());
        out.has_head = first.iter().all(|c| out.number(c).is_none()) || numbers(0) < numbers(out.lines.len() / 2);
        out.names = if out.has_head { first } else { (1..=first.len()).map(|c| format!("axis {c}")).collect() };
        Ok(out)
    }

    fn body(&self) -> impl Iterator<Item = (usize, &'a str)> + '_ {
        self.lines.iter().skip(self.has_head as usize).copied()
    }

    fn cells(&self, line: &'a str) -> Vec<Cow<'a, str>> {
        let clean = |c: &'a str| Cow::Borrowed(c.trim().trim_end_matches(if self.separator == ',' { ';' } else { '\0' }));
        let mut out: Vec<Cow<str>> = if line.contains('"') {
            let (mut out, mut cell, mut inside) = (Vec::new(), String::new(), false);
            let mut signs = line.chars().peekable();
            while let Some(c) = signs.next() {
                match c {
                    '"' if inside && signs.peek() == Some(&'"') => {
                        cell.push('"');
                        signs.next();
                    }
                    '"' => inside = !inside,
                    c if c == self.separator && !inside => out.push(Cow::Owned(std::mem::take(&mut cell).trim().to_string())),
                    c => cell.push(c),
                }
            }
            out.push(Cow::Owned(cell.trim().to_string()));
            out
        } else {
            line.split(self.separator).map(clean).collect()
        };
        if self.separator == ' ' {
            out.retain(|c| !c.is_empty());
        }
        // One sign too many at the end of each line.
        if !self.names.is_empty() && out.len() == self.names.len() + 1 && out.last().is_some_and(|c| c.is_empty()) {
            out.pop();
        }
        out
    }

    fn number(&self, cell: &str) -> Option<f64> {
        let v: f64 = if self.decimal_comma { cell.replace(',', ".").parse().ok()? } else { cell.parse().ok()? };
        v.is_finite().then_some(v)
    }

    fn time(&self, cell: &str) -> Option<f64> {
        self.number(cell).or_else(|| clock(cell))
    }

    /// The time is a first column that only goes up, or one that says so. Words are labels, and
    /// names like "user" stand for groups.
    fn guess(&self) -> Vec<Role> {
        let rows: Vec<Vec<Cow<str>>> = self.body().take(400).map(|(_, l)| self.cells(l)).filter(|r| r.len() == self.names.len()).collect();
        let mut out = Vec::new();
        for (c, name) in self.names.iter().enumerate() {
            let cells = || rows.iter().map(|r| &*r[c]);
            let numbers: Vec<f64> = cells().filter_map(|v| self.number(v)).collect();
            let is_number = !numbers.is_empty() && numbers.len() + cells().filter(|v| missing(v)).count() == rows.len();
            let times: Vec<f64> = cells().filter_map(|v| self.time(v)).collect();
            let steps: Vec<f64> = times.windows(2).map(|w| w[1] - w[0]).collect();
            let rising = times.len() == rows.len() && steps.iter().all(|s| *s > 0.0) && !steps.is_empty();
            let even = rising && steps.len() >= 20 && steps.iter().all(|s| (s / steps[0] - 1.0).abs() < 0.05);
            let lower = name.to_lowercase();
            let says = ["t", "ms", "seconds", "millis", "micros", "date", "datetime"].contains(&lower.as_str()) || lower.starts_with("time") || lower.starts_with("zeit");
            let has = |role: Role| out.contains(&role);
            let role = if !has(Role::Time) && (rising && c == 0 && (says || !self.has_head || even) || says && times.len() == rows.len()) {
                Role::Time
            } else if named(name, &["label", "class", "activity", "gesture", "state", "event", "target", "category"]) && !has(Role::Label) {
                Role::Label
            } else if named(name, &["user", "subject", "person", "participant", "session", "group", "machine", "device", "run", "trial", "speaker"]) && !has(Role::Group) {
                Role::Group
            } else if named(name, &["id", "index", "row", "battery", "nr", "no"]) {
                Role::Skip
            } else if is_number {
                Role::Value
            } else if !self.has_head && !has(Role::Label) {
                Role::Label
            } else {
                Role::Skip
            };
            out.push(role);
        }
        // A table with a single column has nothing but values.
        if out.len() == 1 {
            out[0] = Role::Value;
        }
        out
    }

    fn read(&self, roles: &[Role], rate: f32) -> Result<Vec<Raw>, String> {
        let find = |role: Role| roles.iter().position(|r| *r == role);
        let values: Vec<usize> = (0..roles.len()).filter(|c| roles[*c] == Role::Value).collect();
        if values.is_empty() {
            return Err("No column of the table is chosen as a value.".into());
        }
        let (time, label, group) = (find(Role::Time), find(Role::Label), find(Role::Group));
        let axes: Vec<String> = values.iter().map(|&c| self.names[c].clone()).collect();
        let mut times: Vec<f64> = Vec::new();
        let mut samples: Vec<f32> = Vec::new();
        // What changes from line to line, as numbers of these names.
        let (mut names, mut words): (Vec<String>, Vec<(u32, u32)>) = (vec![String::new()], Vec::new());
        let mut word = |cell: Option<&Cow<str>>| -> u32 {
            let cell = cell.map_or("", |c| if missing(c) { "" } else { c });
            // Mostly it is the same as before, so look from the end.
            names.iter().rposition(|n| n == cell).unwrap_or_else(|| {
                names.push(cell.into());
                names.len() - 1
            }) as u32
        };
        let last = self.lines.last().map_or(0, |l| l.0);
        let (mut gaps, mut dated) = (0usize, false);
        for (number, line) in self.body() {
            let cells = self.cells(line);
            let from = samples.len();
            let mut good = cells.len() == self.names.len();
            if good {
                for (k, &c) in values.iter().enumerate() {
                    match self.number(&cells[c]) {
                        Some(v) => samples.push(v as f32),
                        // A missing number is taken from the line before.
                        None if missing(&cells[c]) && from > 0 => {
                            samples.push(samples[from - axes.len() + k]);
                            gaps += 1;
                        }
                        None => good = false,
                    }
                }
            }
            if let (true, Some(t)) = (good, time) {
                dated |= self.number(&cells[t]).is_none();
                match self.time(&cells[t]) {
                    Some(t) => times.push(t),
                    None => good = false,
                }
            }
            if !good {
                samples.truncate(from);
                // The last line of a log is often cut off.
                if number == last {
                    break;
                }
                return Err(format!("Line {number} of the table does not fit the {} columns before it: {:?}", self.names.len(), line.chars().take(80).collect::<String>()));
            }
            words.push((word(label.map(|c| &cells[c])), word(group.map(|c| &cells[c]))));
        }
        let n = words.len();
        if n < 2 {
            return Err("The table has fewer than two lines of numbers.".into());
        }
        if gaps > samples.len() / 5 {
            return Err(format!("{:.0} % of the numbers are missing.", gaps as f32 / samples.len() as f32 * 100.0));
        }
        let (mut rate, mut widest) = (rate, f64::MAX);
        if let Some(t) = time {
            let mut steps: Vec<f64> = times.windows(2).map(|w| w[1] - w[0]).filter(|s| *s > 0.0).collect();
            if steps.is_empty() {
                return Err(format!("The time in \"{}\" never goes on.", self.names[t]));
            }
            steps.sort_by(f64::total_cmp);
            let middle = steps[steps.len() / 2];
            let name = self.names[t].to_lowercase();
            let per_second = match () {
                _ if dated => 1.0,
                _ if name.contains("ns") || name.contains("nano") => 1e9,
                _ if name.contains("us") || name.contains("micro") => 1e6,
                _ if name.contains("ms") || name.contains("milli") => 1e3,
                _ if name.contains("(s)") || name.contains("sec") => 1.0,
                _ if middle >= 2e6 => 1e9,
                _ if middle >= 500.0 => 1e6,
                _ if middle >= 0.9 => 1e3,
                _ => 1.0,
            };
            // A pause of a second is no slow reading, but a new recording.
            widest = (middle * 20.0).max(per_second);
            let usual = &steps[..steps.partition_point(|s| *s <= widest)];
            let mean = usual.iter().sum::<f64>() / usual.len() as f64;
            // The mean is more exact, unless there are many small gaps.
            let step = if (mean / middle - 1.0).abs() < 0.05 { mean } else { middle };
            rate = (per_second / step) as f32;
        }
        if rate <= 0.0 {
            return Err("The table has no column for the time. Say how many readings there are per second.".into());
        }
        let mut out: Vec<Raw> = Vec::new();
        let mut from = 0;
        for i in 1..=n {
            let jump = i < n && time.is_some() && !(0.0..=widest).contains(&(times[i] - times[i - 1]));
            if i < n && words[i].1 == words[from].1 && !jump {
                continue;
            }
            let mut spans: Vec<Span> = Vec::new();
            for (k, (label, _)) in words[from..i].iter().enumerate() {
                let label = &names[*label as usize];
                match spans.last_mut() {
                    Some(s) if s.to == k && s.label == *label => s.to = k + 1,
                    _ => spans.push(Span { from: k, to: k + 1, label: label.clone() }),
                }
            }
            spans.retain(|s| !s.label.is_empty() && s.to - s.from > 1);
            out.push(Raw { rate, axes: axes.clone(), samples: samples[from * axes.len()..i * axes.len()].to_vec(), spans, group: names[words[from].1 as usize].clone() });
            from = i;
        }
        Ok(out)
    }
}

fn edge_impulse(json: &serde_json::Value) -> Result<Table, String> {
    let payload = json.get("payload").unwrap_or(json);
    let wrong = "The file is not in the data format of Edge Impulse.";
    let interval = payload["interval_ms"].as_f64().filter(|i| *i > 0.0).ok_or(wrong)?;
    let axes: Vec<String> = payload["sensors"]
        .as_array()
        .ok_or(wrong)?
        .iter()
        .map(|s| s["name"].as_str().unwrap_or("axis").to_string())
        .collect();
    let mut samples = Vec::new();
    for row in payload["values"].as_array().ok_or(wrong)? {
        match row {
            serde_json::Value::Array(row) if row.len() == axes.len() => {
                samples.extend(row.iter().map(|v| v.as_f64().unwrap_or(f64::NAN) as f32));
            }
            v if axes.len() == 1 => samples.push(v.as_f64().unwrap_or(f64::NAN) as f32),
            _ => return Err(wrong.into()),
        }
    }
    let rate = (1000.0 / interval) as f32;
    // Sound comes in whole numbers of 16 bits.
    if axes.len() == 1 && rate >= 4000.0 && samples.iter().any(|v| v.abs() > 1.5) {
        for v in &mut samples {
            *v /= 32768.0;
        }
    }
    Ok((rate, axes, samples))
}

/// CBOR says the same as JSON in fewer bytes.
fn cbor(bytes: &[u8]) -> Option<serde_json::Value> {
    use serde_json::{Map, Value};
    fn item(b: &mut &[u8], depth: usize) -> Option<Option<Value>> {
        let (&head, rest) = b.split_first()?;
        *b = rest;
        let (kind, small) = (head >> 5, head & 31);
        let mut take = |n: usize| -> Option<u64> {
            let (now, rest) = b.split_at_checked(n)?;
            *b = rest;
            Some(now.iter().fold(0, |a, v| a << 8 | *v as u64))
        };
        let open = small == 31;
        let count = match small {
            0..24 => small as u64,
            24 => take(1)?,
            25 => take(2)?,
            26 => take(4)?,
            27 => take(8)?,
            31 => u64::MAX,
            _ => return None,
        };
        if depth > 40 {
            return None;
        }
        let number = |v: f64| Value::from(v);
        Some(Some(match kind {
            0 => Value::from(count),
            1 => number(-1.0 - count as f64),
            2 | 3 if !open => {
                let (now, rest) = b.split_at_checked(usize::try_from(count).ok()?)?;
                *b = rest;
                Value::from(String::from_utf8_lossy(now))
            }
            2 | 3 => {
                let mut all = String::new();
                while let Some(part) = item(b, depth + 1)? {
                    all.push_str(part.as_str()?);
                }
                Value::from(all)
            }
            4 => {
                let mut all = Vec::new();
                while (all.len() as u64) < count {
                    match item(b, depth + 1)? {
                        Some(v) => all.push(v),
                        None if open => break,
                        None => return None,
                    }
                }
                Value::from(all)
            }
            5 => {
                let (mut all, mut n) = (Map::new(), 0);
                while n < count {
                    let Some(name) = item(b, depth + 1)? else { break };
                    let name = name.as_str().map_or_else(|| name.to_string(), String::from);
                    all.insert(name, item(b, depth + 1)??);
                    n += 1;
                }
                Value::from(all)
            }
            6 => item(b, depth + 1)??,
            _ => match small {
                20 | 21 => Value::from(small == 21),
                25 => {
                    let (e, m) = (count >> 10 & 31, (count & 1023) as f64);
                    let size = if e == 0 { m * 2f64.powi(-24) } else { (1.0 + m / 1024.0) * 2f64.powi(e as i32 - 15) };
                    number(if e == 31 { f64::NAN } else if count >> 15 == 1 { -size } else { size })
                }
                26 => number(f32::from_bits(count as u32) as f64),
                27 => number(f64::from_bits(count)),
                31 => return Some(None),
                _ => Value::Null,
            },
        }))
    }
    let mut rest = bytes;
    item(&mut rest, 0)?
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table(text: &str, rate: f32) -> Result<Table, String> {
        let sheet = Sheet::new(text)?;
        let mut all = sheet.read(&sheet.guess(), rate)?;
        assert_eq!(all.len(), 1);
        let r = all.remove(0);
        Ok((r.rate, r.axes, r.samples))
    }

    fn file(path: &Path) -> Read {
        super::read(&Item { path: path.into(), ..Item::default() }, &Options { rate: 100.0, ..Options::default() }).unwrap()
    }

    #[test]
    fn tables_of_every_kind() {
        let (rate, names, values) = table("timestamp,accX,accY\n0,1,2\n10,3,4\n20,5,6\n", 1.0).unwrap();
        assert_eq!((rate, names, values), (100.0, vec!["accX".into(), "accY".into()], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]));
        let (rate, names, values) = table("Zeit;x\n1,5;2,5\n1,6;3,5\n", 50.0).unwrap();
        assert!((rate - 10.0).abs() < 1e-3);
        assert_eq!((names, values), (vec!["x".to_string()], vec![2.5, 3.5]));
        let (rate, names, _) = table("weight;x\n1,5;2,5\n1,6;3,5\n", 50.0).unwrap();
        assert_eq!((rate, names.len()), (50.0, 2), "two rising numbers are no clock");
        let (rate, _, values) = table("time,x,y\n2024-05-01 23:59:59.50,1,5\n2024-05-02 00:00:00.00,2,\n2024-05-02 00:00:00.50,3,6\n", 1.0).unwrap();
        assert_eq!((rate, values), (2.0, vec![1.0, 5.0, 2.0, 5.0, 3.0, 6.0]), "a missing number is taken from before");
        let (rate, _, values) = table("0.00 9.81\n0.02 9.80\n0.04 9.79\n0.06 9.", 1.0).unwrap();
        assert!((rate - 50.0).abs() < 1e-3);
        assert_eq!(values, [9.81, 9.80, 9.79, 9.0]);
        let (rate, names, _) = table("1\n2\n1\n3\n", 25.0).unwrap();
        assert_eq!((rate, names), (25.0, vec!["axis 1".to_string()]));
        assert!(table("x,y\n1,2\n3\n4,5\n", 1.0).unwrap_err().contains("Line 3"));
    }

    #[test]
    fn files_of_edge_impulse() {
        let text = r#"{"protected":{},"signature":"0","payload":{"device_type":"X","interval_ms":16,
            "sensors":[{"name":"accX","units":"m/s2"},{"name":"accY","units":"m/s2"}],"values":[[1,2],[3,4]]}}"#;
        let (rate, axes, values) = edge_impulse(&serde_json::from_str(text).unwrap()).unwrap();
        assert_eq!((rate, axes.len(), values), (62.5, 2, vec![1.0, 2.0, 3.0, 4.0]));
        assert!(edge_impulse(&serde_json::json!({})).unwrap_err().contains("Edge Impulse"));
    }

    #[test]
    fn labels_come_from_names_and_folders() {
        let label = |p: &str| guess_label(Path::new(p));
        assert_eq!(label("a/wave.2f3k.csv").as_deref(), Some("wave"));
        assert_eq!(label("a/up-down_03.wav").as_deref(), Some("up-down"));
        assert_eq!(label("clap/0001.wav").as_deref(), Some("clap"));
        assert_eq!(label("clap/recording 12.wav").as_deref(), Some("clap"));
    }

    #[test]
    fn sound_becomes_one_channel_at_the_usual_rate() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("hum.wav");
        let spec = hound::WavSpec { channels: 2, sample_rate: 44_100, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
        let mut w = hound::WavWriter::create(&path, spec).unwrap();
        for i in 0..44_100 {
            let v = ((i as f32 * 0.05).sin() * 16_384.0) as i16;
            w.write_sample(v).unwrap();
            w.write_sample(v).unwrap();
        }
        w.finalize().unwrap();
        std::fs::write(folder.path().join("hum.txt"), "0.25\t0.75\tbeep\n\\\t100\t200\n0.9\t0.9\tclick\n").unwrap();
        let r = file(&path).recordings.remove(0);
        let spans: Vec<_> = r.spans.iter().map(|s| (s.from, s.to, s.label.as_str())).collect();
        assert_eq!(spans, [(4000, 12_000, "beep"), (12_800, 16_000, "click")]);
        assert_eq!(find(&[folder.path().into()]).0.len(), 1, "the labels are not a file of their own");
        std::fs::remove_file(folder.path().join("hum.txt")).unwrap();
        let r = file(&path).recordings.remove(0);
        assert_eq!((r.rate, r.axes.len(), r.len(), r.label()), (16_000.0, 1, 16_000, Some("hum")));
        let top = r.samples.iter().fold(0.0f32, |a, v| a.max(*v));
        assert!((top - 0.5).abs() < 0.02, "{top}");
    }

    #[test]
    fn a_table_with_people_and_activities() {
        // As in the well known data set with phones: no head, nanoseconds, a sign too many.
        let mut text = String::new();
        for person in [33, 17] {
            for i in 0..300u64 {
                let what = if i < 120 { "Jogging" } else { "Walking" };
                // In the middle the phone was switched off for a minute.
                let t = 49_105_962_326_000u64 + i * 50_000_000 + if i >= 200 { 60_000_000_000 } else { 0 };
                text += &format!("{person},{what},{t},{}.5,2,3;\n", i % 7);
            }
        }
        let sheet = Sheet::new(&text).unwrap();
        assert!(!sheet.has_head);
        assert_eq!(sheet.guess(), [Role::Value, Role::Label, Role::Value, Role::Value, Role::Value, Role::Value]);
        let roles = [Role::Group, Role::Label, Role::Time, Role::Value, Role::Value, Role::Value];
        let all = sheet.read(&roles, 1.0).unwrap();
        assert_eq!(all.len(), 4);
        let r = &all[0];
        assert_eq!((r.rate, r.axes.len(), r.samples.len(), r.group.as_str()), (20.0, 3, 600, "33"));
        let spans: Vec<_> = r.spans.iter().map(|s| (s.from, s.to, s.label.as_str())).collect();
        assert_eq!(spans, [(0, 120, "Jogging"), (120, 200, "Walking")]);
        assert_eq!((all[1].spans.len(), all[3].group.as_str()), (1, "17"));
    }

    #[test]
    fn columns_with_names_explain_themselves() {
        let text = "timestamp,subject,ax,ay,note,activity\n0,\"Meier, A\",1,2,x y,sit\n10,\"Meier, A\",1,2,,sit\n20,\"Meier, A\",3,2,,\n";
        let sheet = Sheet::new(text).unwrap();
        assert_eq!(sheet.guess(), [Role::Time, Role::Group, Role::Value, Role::Value, Role::Skip, Role::Label]);
        let all = sheet.read(&sheet.guess(), 1.0).unwrap();
        assert_eq!((all[0].group.as_str(), all[0].spans.len(), all[0].spans[0].to), ("Meier, A", 1, 2));
    }

    #[test]
    fn folders_and_lists() {
        let folder = tempfile::tempdir().unwrap();
        let put = |path: &str, text: &str| {
            let path = folder.path().join(path);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, text).unwrap();
        };
        put("a/training/up/0a_nohash_1.csv", "x\n1\n2\n");
        put("a/testing/down/7.csv", "x\n1\n2\n");
        put("a/testing/down/readme.md", "no data");
        let (items, notes) = find(&[folder.path().join("a")]);
        let short: Vec<_> = items.iter().map(|i| (i.label.as_deref(), i.test, i.group.as_str())).collect();
        assert_eq!(short, [(Some("down"), Some(true), ""), (Some("up"), Some(false), "0a")]);
        assert!(notes.is_empty());
        put(
            "b/info.labels",
            r#"{"version":1,"files":[
                {"path":"training/one.csv","name":"One","category":"training","label":{"type":"label","label":"up"}},
                {"path":"../a/secret.csv","category":"training","label":{"type":"label","label":"up"}},
                {"path":"testing/two.csv","category":"testing","label":{"type":"multi-label","labels":[{"label":"up","startIndex":1,"endIndex":2}]}}]}"#,
        );
        put("b/training/one.csv", "t,x\n0,1\n0.1,2\n0.2,2\n0.3,2\n");
        put("b/testing/two.csv", "t,x\n0,1\n0.1,2\n0.2,2\n0.3,2\n");
        let (items, notes) = find(&[folder.path().join("b")]);
        assert_eq!((items.len(), notes.len()), (2, 1));
        let options = Options { rate: 1.0, target: Some(20.0), ..Options::default() };
        let one = super::read(&items[0], &options).unwrap();
        assert!(one.note.unwrap().contains("10 readings per second and was brought to 20"));
        let r = &one.recordings[0];
        assert_eq!((r.name.as_str(), r.rate, r.len(), r.label(), r.test), ("One", 20.0, 8, Some("up"), false));
        let two = super::read(&items[1], &options).unwrap();
        assert_eq!((two.recordings[0].spans[0].from, two.recordings[0].spans[0].to, two.recordings[0].test), (2, 6, true));
    }

    #[test]
    fn cbor_says_the_same_as_json() {
        // {"a": [1, -2, 1.5 (half), 0.1 (double), true], "b": (_ "x", "y")}
        let bytes = [
            0xa2, 0x61, b'a', 0x9f, 0x01, 0x21, 0xf9, 0x3e, 0x00, 0xfb, 0x3f, 0xb9, 0x99, 0x99, 0x99, 0x99, 0x99, 0x9a, 0xf5, 0xff, 0x61, b'b', 0x7f, 0x61,
            b'x', 0x61, b'y', 0xff,
        ];
        assert_eq!(cbor(&bytes).unwrap(), serde_json::json!({"a": [1, -2.0, 1.5, 0.1, true], "b": "xy"}));
        assert!(cbor(&bytes[..9]).is_none());
        assert!(cbor(&[0x5b, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff]).is_none(), "a length that cannot be");
        assert!(cbor(&[0x81; 500]).is_none(), "no end of lists in lists");
    }
}
