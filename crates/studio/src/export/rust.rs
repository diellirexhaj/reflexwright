//! A crate without `std`, without `unsafe` and without dependencies.

use super::{File, quoted, table};
use crate::model::Model;
use crate::recipe::Goal;
use reflexwright_engine::features::{Block, EMPHASIS, Extractor, MOVEMENT_FLOOR, Movement, Plan, REACH, Sound, Use};
use reflexwright_engine::quant::Kind8;
use std::fmt::Write;

fn float(v: &f32) -> String {
    format!("{v:?}")
}

fn whole<T: std::fmt::Display>(v: &T) -> String {
    v.to_string()
}

fn array<T>(out: &mut String, kind: &str, name: &str, values: &[T], write: impl Fn(&T) -> String) {
    let _ = writeln!(out, "static {name}: [{kind}; {}] = [\n{}\n];\n", values.len(), table(values, write));
}

/// `Cargo.toml`, `README.md` and `src/lib.rs`.
pub fn files(m: &Model) -> Result<Vec<File>, String> {
    let e = Extractor::new(&m.block, m.input)?;
    let cargo = format!(
        "[package]\nname = \"reflex\"\ndescription = \"Made with Reflexwright\"\nversion = \"{}\"\nedition = \"2024\"\nrust-version = \"1.85\"\npublish = false\n\n[dependencies]\n",
        env!("CARGO_PKG_VERSION")
    );
    let readme = format!(
        "# reflex\n\nMade with [Reflexwright](https://github.com/diellirexhaj/reflexwright). It needs no `std`, no memory allocator and no other crate.\n\n```rust\nstatic REFLEX: Mutex<RefCell<Reflex>> = Mutex::new(RefCell::new(Reflex::new()));\n\n// {rate} times per second, with {axes}:\nif let Some(answer) = reflex.push(&reading) {{\n    {act}\n}}\n```\n\n{knows}\n",
        rate = m.input.rate,
        axes = m.axes.join(", "),
        act = match m.goal() {
            Goal::Kinds => "if answer.event {\n        println!(\"{}\", answer.heard.name());\n    }",
            Goal::Normal => "if answer.event {\n        println!(\"not normal: {}\", answer.unusual);\n    }",
            Goal::Number => "println!(\"{}\", answer.value);",
        },
        knows = match &m.number {
            Some(n) => format!("It predicts a number from {} to {}.", n.write(n.range[0]), n.write(n.range[1])),
            None if m.goal() == Goal::Normal => "It knows what is normal, and notices everything else.".into(),
            None => format!("It knows: {}.", m.classes.join(", ")),
        },
    );
    Ok(vec![File::new("Cargo.toml", cargo), File::new("README.md", readme), File::new("src/lib.rs", source(m, &e))])
}

const HEAD: &str = r#"/// What was heard after smoothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Heard {
    /// Not sure enough.
    Unsure,
    /// Unlike anything in training.
    Unusual,
    /// The number of a class in [`NAMES`].
    Class(usize),
}

impl Heard {
    pub fn name(self) -> &'static str {
        match self {
            Heard::Unsure => "unsure",
            Heard::Unusual => "unusual",
            Heard::Class(c) => NAMES[c],
        }
    }
}

"#;

const KINDS: &str = r#"#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Answer {
    /// How sure it is of every class. Adds up to 1.
    pub shares: [f32; CLASSES],
    /// Above 1 is unlike the training data.
    pub unusual: f32,
    pub heard: Heard,
    /// True once, when something new starts.
    pub event: bool,
}

"#;

const NORMAL: &str = r#"/// This model knows only what is normal.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Answer {
    /// Up to 1 is normal, 2 is twice as far away as nearly everything in training.
    pub unusual: f32,
    /// Class 0 is normal.
    pub heard: Heard,
    /// True once, when it stops being normal.
    pub event: bool,
}

"#;

const NUMBER: &str = r#"#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Answer {
    /// The number, as the mean of the last answers.
    pub value: f32,
    /// The number from this window alone.
    pub raw: f32,
    /// Above 1 is unlike the training data, so do not trust the number.
    pub unusual: f32,
    /// Class 0 when the value is ready.
    pub heard: Heard,
    /// True once, when the signal becomes unusual.
    pub event: bool,
}

"#;

const LN: &str = r#"fn ln(x: f32) -> f32 {
    const C: [f32; 8] = [
        -0.1151461, 0.11676999, -0.12420141, 0.14249323, -0.16668057, 0.20000715, -0.24999994, 0.3333333,
    ];
    let bits = x.to_bits();
    let mut e = (bits >> 23) as i32 - 126;
    let mut m = f32::from_bits((bits & 0x007f_ffff) | 0x3f00_0000);
    if m < core::f32::consts::FRAC_1_SQRT_2 {
        e -= 1;
        m = m + m - 1.0;
    } else {
        m -= 1.0;
    }
    let e = e as f32;
    let z = m * m;
    let mut y = 0.070376836;
    for c in C {
        y = y * m + c;
    }
    y *= m;
    y *= z;
    y += e * -0.00021219444;
    y -= 0.5 * z;
    m + y + e * 0.6933594
}

"#;

const EXP: &str = r#"fn exp(x: f32) -> f32 {
    const C: [f32; 5] = [0.0013981999, 0.008333452, 0.041665796, 0.16666666, 0.5];
    let x = x.clamp(-87.0, 88.0);
    let n = (core::f32::consts::LOG2_E * x + if x >= 0.0 { 0.5 } else { -0.5 }) as i32;
    let f = n as f32;
    let x = x - f * 0.6933594;
    let x = x - f * -0.00021219444;
    let z = x * x;
    let mut y = 0.00019875691;
    for c in C {
        y = y * x + c;
    }
    let y = y * z + x + 1.0;
    y * f32::from_bits(((n + 127) as u32) << 23)
}

"#;

const SQRT: &str = r#"/// Square root, rounded like the one of the processor. `core` has none.
fn sqrt(x: f32) -> f32 {
    let bits = x.to_bits();
    if bits < 1 << 23 {
        return 0.0;
    }
    let mut e = (bits >> 23) as i32 - 150;
    let mut m = ((bits & 0x007f_ffff) | 0x0080_0000) as u64;
    if e % 2 != 0 {
        m <<= 1;
        e -= 1;
    }
    let m = m << 26;
    let root = m.isqrt();
    let rest = (root * root != m) as u64;
    (root << 1 | rest) as f32 * f32::from_bits(((e / 2 - 14 + 127) as u32) << 23)
}

"#;

const FFT: &str = r#"/// Fourier transform of real numbers, in place.
fn fourier(x: &mut [f32; FFT]) {
    let half = FFT / 2;
    let mut j = 0;
    for i in 0..half {
        if i < j {
            x.swap(2 * i, 2 * j);
            x.swap(2 * i + 1, 2 * j + 1);
        }
        let mut bit = half >> 1;
        while bit > 0 && j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
    }
    let mut size = 2;
    while size <= half {
        let step = FFT / size;
        for start in (0..half).step_by(size) {
            for k in 0..size / 2 {
                let (c, s) = (CIRCLE[2 * k * step], CIRCLE[2 * k * step + 1]);
                let a = 2 * (start + k);
                let b = a + size;
                let re = x[b] * c + x[b + 1] * s;
                let im = x[b + 1] * c - x[b] * s;
                x[b] = x[a] - re;
                x[b + 1] = x[a + 1] - im;
                x[a] += re;
                x[a + 1] += im;
            }
        }
        size *= 2;
    }
    (x[0], x[1]) = (x[0] + x[1], x[0] - x[1]);
    for k in 1..=half / 2 {
        let (a, b) = (2 * k, 2 * (half - k));
        let (c, s) = (CIRCLE[a], CIRCLE[a + 1]);
        let even = [0.5 * (x[a] + x[b]), 0.5 * (x[a + 1] - x[b + 1])];
        let odd = [0.5 * (x[a + 1] + x[b + 1]), 0.5 * (x[b] - x[a])];
        let re = odd[0] * c + odd[1] * s;
        let im = odd[1] * c - odd[0] * s;
        x[a] = even[0] + re;
        x[a + 1] = even[1] + im;
        x[b] = even[0] - re;
        x[b + 1] = im - even[1];
    }
}

fn power_at(x: &[f32; FFT], k: usize) -> f32 {
    if k == 0 {
        x[0] * x[0]
    } else if k == FFT / 2 {
        x[1] * x[1]
    } else {
        x[2 * k] * x[2 * k] + x[2 * k + 1] * x[2 * k + 1]
    }
}

"#;

fn source(m: &Model, e: &Extractor) -> String {
    let mut out = String::new();
    let o = &mut out;
    let _ = write!(
        o,
        r#"//! Made with Reflexwright {version}. Do not edit, export it again instead. You may use this file in
//! any project, without conditions.
#![no_std]
#![forbid(unsafe_code)]
#![allow(clippy::all, clippy::pedantic)]

/// Readings per second.
pub const RATE: f32 = {rate};
/// Values per reading: {axes}.
pub const AXES: usize = {n_axes};
/// Readings per window.
pub const WINDOW: usize = {len};
/// Readings from one answer to the next.
pub const STRIDE: usize = {stride};
pub const CLASSES: usize = {classes};
pub static NAMES: [&str; CLASSES] = [
{names}
];

const STEPS: usize = {steps};
const CHANNELS: usize = {channels};

"#,
        version = env!("CARGO_PKG_VERSION"),
        rate = float(&m.input.rate),
        axes = m.axes.join(", ").replace(char::is_control, " "),
        n_axes = m.input.axes,
        len = m.input.len,
        stride = m.stride,
        classes = m.classes.len(),
        names = table(&m.classes, |c| quoted(c)),
        steps = e.steps,
        channels = e.channels,
    );
    let goal = m.goal();
    o.push_str(HEAD);
    o.push_str(match goal {
        Goal::Kinds => KINDS,
        Goal::Normal => NORMAL,
        Goal::Number => NUMBER,
    });
    if goal == Goal::Kinds {
        array(o, "bool", "QUIET", &m.quiet, whole);
    }
    array(o, "f32", "MEAN", &m.scaler.mean, float);
    array(o, "f32", "SCALE", &m.scaler.scale, float);
    if !matches!(e.plan, Plan::Waveform) && !matches!(&e.plan, Plan::Movement { fft: None, .. }) {
        o.push_str(LN);
    }
    if goal == Goal::Kinds {
        o.push_str(EXP);
    }
    let shape = matches!(&e.block, Block::Movement(Movement { shape: true, .. }));
    if shape || m.anomaly.is_some() {
        o.push_str(SQRT);
    }
    let framed = features(o, m, e);
    if goal != Goal::Normal {
        network(o, m);
    }
    answers(o, m);
    machine(o, m, e, framed);
    out
}

fn tables(o: &mut String, len: usize, circle: &[f32], hann: &[f32]) {
    let _ = writeln!(o, "const FFT: usize = {len};\n");
    array(o, "f32", "CIRCLE", circle, float);
    array(o, "f32", "HANN", hann, float);
    o.push_str(FFT);
}

/// Everything from readings to features. Returns frame and hop of the blocks that work step by step.
fn features(o: &mut String, m: &Model, e: &Extractor) -> Option<(usize, usize)> {
    match (&e.block, &e.plan) {
        (Block::Movement(b), Plan::Movement { sections, fft, hann, bins, norm }) => {
            if let Some(fft) = fft {
                tables(o, fft.len(), &fft.table, hann);
            }
            if b.uses.iter().any(|u| *u != Use::All) {
                let uses: Vec<u8> = (0..m.input.axes).map(|a| 2 - b.of(a) as u8).collect();
                array(o, "u8", "USE", &uses, whole);
            }
            if !sections.is_empty() {
                array(o, "f32", "FILTER", sections.as_flattened(), float);
            }
            o.push_str("fn features(readings: &[f32], out: &mut [f32], work: &mut [f32; WINDOW]");
            if fft.is_some() {
                o.push_str(", frame: &mut [f32; FFT]");
            }
            o.push_str(
                r#") {
    let mut out = out.iter_mut();
    let mut put = |v: f32| {
        if let Some(out) = out.next() {
            *out = v;
        }
    };
    let n = WINDOW as f32;
    for a in 0..AXES {
        /*off*/let mut mean = 0.0;
        for i in 0..WINDOW {
            work[i] = readings[i * AXES + a];
            mean += work[i];
        }
        mean /= n;
"#,
            );
            let mixed = b.uses.iter().any(|u| *u != Use::All);
            *o = o.replace("/*off*/", if mixed { "if USE[a] == 0 {\n            continue;\n        }\n        " } else { "" });
            if mixed {
                o.push_str("        if USE[a] == 1 {\n            put(mean);\n            continue;\n        }\n");
            }
            if b.tilt {
                o.push_str("        put(mean);\n");
            }
            o.push_str("        for v in work.iter_mut() {\n            *v -= mean;\n        }\n");
            if !sections.is_empty() {
                o.push_str(
                    r#"        for c in FILTER.chunks_exact(5) {
            let (mut s1, mut s2) = (0.0, 0.0);
            for v in work.iter_mut() {
                let input = *v;
                let y = c[0] * input + s1;
                s1 = c[1] * input - c[3] * y + s2;
                s2 = c[2] * input - c[4] * y;
                *v = y;
            }
        }
"#,
                );
            }
            if b.shape {
                let _ = write!(
                    o,
                    r#"        let (mut s2, mut s3, mut s4) = (0.0, 0.0, 0.0);
        for &v in work.iter() {{
            let q = v * v;
            s2 += q;
            s3 += q * v;
            s4 += q * q;
        }}
        let power = s2 / n;
        let rms = sqrt(power);
        put(rms);
        put(if power > {floor} {{ s3 / n / (power * rms) }} else {{ 0.0 }});
        put(if power > {floor} {{ s4 / n / (power * power) - 3.0 }} else {{ 0.0 }});
"#,
                    floor = float(&MOVEMENT_FLOOR)
                );
            }
            if b.extremes {
                o.push_str(
                    r#"        let (mut low, mut high) = (work[0], work[0]);
        for &v in work.iter() {
            if v < low {
                low = v;
            }
            if v > high {
                high = v;
            }
        }
        put(low);
        put(high);
"#,
                );
            }
            if b.crossings {
                o.push_str(
                    r#"        let count = work.windows(2).filter(|p| (p[0] < 0.0) != (p[1] < 0.0)).count();
        put(count as f32 / (WINDOW - 1) as f32);
"#,
                );
            }
            if let Some(fft) = fft {
                let _ = write!(
                    o,
                    r#"        let mut sums = [0.0; FFT / 2 + 1];
        for f in 0..{frames} {{
            for i in 0..FFT {{
                let from = f * (FFT / 2) + i;
                frame[i] = if from < WINDOW {{ work[from] * HANN[i] }} else {{ 0.0 }};
            }}
            fourier(frame);
            for k in 1..=FFT / 2 {{
{gather}            }}
        }}
        for sum in &sums[{first}..{last}] {{
            put(ln(sum * {norm} + {floor}));
        }}
"#,
                    gather = if b.peak {
                        "                let power = power_at(frame, k);\n                if power > sums[k] {\n                    sums[k] = power;\n                }\n"
                    } else {
                        "                sums[k] += power_at(frame, k);\n"
                    },
                    frames = Extractor::movement_frames(m.input.len, fft.len()),
                    first = bins.0,
                    last = bins.1,
                    norm = float(norm),
                    floor = float(&MOVEMENT_FLOOR),
                );
            }
            if b.quarters {
                o.push_str(
                    r#"        let mut gap = WINDOW / 2;
        while gap > 0 {
            for i in gap..WINDOW {
                let v = work[i];
                let mut at = i;
                while at >= gap && work[at - gap] > v {
                    work[at] = work[at - gap];
                    at -= gap;
                }
                work[at] = v;
            }
            gap /= 2;
        }
        for quarter in 1..4 {
            put(work[(WINDOW - 1) * quarter / 4]);
        }
"#,
                );
            }
            o.push_str("    }\n}\n\n");
            None
        }
        (_, Plan::Waveform) => {
            o.push_str(
                r#"fn features(readings: &[f32], out: &mut [f32]) {
    for step in 0..STEPS {
        let (from, to) = (step * WINDOW / STEPS, (step + 1) * WINDOW / STEPS);
        for a in 0..AXES {
            let mut sum = 0.0;
            for i in from..to {
                sum += readings[i * AXES + a];
            }
            out[step * AXES + a] = sum / (to - from) as f32;
        }
    }
}

"#,
            );
            None
        }
        (_, Plan::Spectrogram { fft, hann, hop, norm }) => {
            tables(o, fft.len(), &fft.table, hann);
            let _ = write!(
                o,
                r#"const FRAME: usize = FFT;
const HOP: usize = {hop};

fn step(readings: &[f32], out: &mut [f32], frame: &mut [f32; FFT]) {{
    for a in 0..AXES {{
        let mut mean = 0.0;
        for i in 0..FFT {{
            mean += readings[i * AXES + a];
        }}
        mean /= FFT as f32;
        for i in 0..FFT {{
            frame[i] = (readings[i * AXES + a] - mean) * HANN[i];
        }}
        fourier(frame);
        for k in 1..=FFT / 2 {{
            out[a * (FFT / 2) + k - 1] = ln(power_at(frame, k) * {norm} + {floor});
        }}
    }}
}}

"#,
                norm = float(norm),
                floor = float(&MOVEMENT_FLOOR),
            );
            Some((fft.len(), *hop))
        }
        (Block::Sound(s), Plan::Sound { fft, hann, frame, hop, bands, cosines, floor, norm }) => {
            tables(o, fft.len(), &fft.table, hann);
            array(o, "(u16, u16)", "SPANS", &bands.spans, |(a, b)| format!("({a}, {b})"));
            array(o, "f32", "WEIGHTS", &bands.weights, float);
            let _ = writeln!(o, "const FRAME: usize = {frame};\nconst HOP: usize = {hop};\n");
            if !cosines.is_empty() {
                let _ = writeln!(o, "const BANDS: usize = {};\n", s.bands);
                array(o, "f32", "COSINES", cosines, float);
            }
            let compress = s.coefficients > 0;
            let _ = write!(
                o,
                r#"fn step(readings: &[f32], out: &mut [f32], frame: &mut [f32; FFT]) {{
    frame.fill(0.0);
    frame[0] = readings[0] * {rest} * HANN[0];
    for i in 1..FRAME {{
        frame[i] = (readings[i] - {emphasis} * readings[i - 1]) * HANN[i];
    }}
    fourier(frame);
{bands}    let mut at = 0;
    for (b, &(first, count)) in SPANS.iter().enumerate() {{
        let (first, count) = (first as usize, count as usize);
        let mut sum = 0.0;
        for i in 0..count {{
            sum += power_at(frame, first + i) * WEIGHTS[at + i];
        }}
        at += count;
        {target}[b] = ln(sum * {norm} + {floor});
    }}
{cosines}}}

"#,
                rest = float(&(1.0 - EMPHASIS)),
                emphasis = float(&EMPHASIS),
                bands = if compress { "    let mut bands = [0.0; BANDS];\n" } else { "" },
                target = if compress { "bands" } else { "out" },
                norm = float(norm),
                floor = float(floor),
                cosines = if compress {
                    "    for (out, row) in out.iter_mut().zip(COSINES.chunks_exact(BANDS)) {\n        let mut sum = 0.0;\n        for (c, b) in row.iter().zip(&bands) {\n            sum += c * b;\n        }\n        *out = sum;\n    }\n"
                } else {
                    ""
                },
            );
            Some((*frame, *hop))
        }
        _ => unreachable!("a plan always belongs to its block"),
    }
}

const LAYERS: &str = r#"struct Layer {
    weights: &'static [i8],
    bias: &'static [i32],
    multiplier: &'static [i32],
    shift: &'static [u8],
    from: i32,
    to: i32,
    floor: i32,
}

impl Layer {
    fn finish(&self, sum: i32, c: usize) -> i8 {
        let v = sum as i64 * self.multiplier[c] as i64 + (1 << (self.shift[c] - 1));
        ((v >> self.shift[c]) as i32 + self.to).clamp(self.floor, 127) as i8
    }

    fn sum(&self, weights: &[i8], x: &[i8]) -> i32 {
        weights.iter().zip(x).map(|(&w, &x)| w as i32 * (x as i32 - self.from)).sum()
    }
}

/// The two ends of the memory: where a layer reads, and where it writes.
fn ends(memory: &mut [i8; ARENA], input: usize, output: usize, forward: bool) -> (&[i8], &mut [i8]) {
    if forward {
        let (x, y) = memory.split_at_mut(ARENA - output);
        (&x[..input], y)
    } else {
        let (y, x) = memory.split_at_mut(ARENA - input);
        (x, &mut y[..output])
    }
}

"#;

const DENSE: &str = r#"fn dense(l: &Layer, (x, y): (&[i8], &mut [i8])) {
    for (u, (y, w)) in y.iter_mut().zip(l.weights.chunks_exact(x.len())).enumerate() {
        *y = l.finish(l.sum(w, x) + l.bias[u], u);
    }
}

"#;

const OVERLAP: &str = r#"/// The part of a filter that lies inside the signal at step t.
fn overlap(t: usize, steps: usize, kernel: usize) -> (usize, usize, usize) {
    let before = (kernel - 1) / 2;
    let from = t.saturating_sub(before);
    let to = (t + kernel - before).min(steps);
    (from, before.saturating_sub(t), to - from)
}

"#;

const CONV: &str = r#"fn conv(l: &Layer, (x, y): (&[i8], &mut [i8]), channels: usize, filters: usize, kernel: usize) {
    for (t, y) in y.chunks_exact_mut(filters).enumerate() {
        let (from, skip, count) = overlap(t, x.len() / channels, kernel);
        let x = &x[from * channels..][..count * channels];
        for (f, y) in y.iter_mut().enumerate() {
            let w = &l.weights[(f * kernel + skip) * channels..][..count * channels];
            *y = l.finish(l.sum(w, x) + l.bias[f], f);
        }
    }
}

"#;

const DEPTHWISE: &str = r#"fn depthwise(l: &Layer, (x, y): (&[i8], &mut [i8]), channels: usize, kernel: usize) {
    for (t, y) in y.chunks_exact_mut(channels).enumerate() {
        let (from, skip, count) = overlap(t, x.len() / channels, kernel);
        for (c, y) in y.iter_mut().enumerate() {
            let mut sum = l.bias[c];
            for k in 0..count {
                sum += l.weights[(skip + k) * channels + c] as i32 * (x[(from + k) * channels + c] as i32 - l.from);
            }
            *y = l.finish(sum, c);
        }
    }
}

"#;

const POOL: &str = r#"fn pool((x, y): (&[i8], &mut [i8]), channels: usize, size: usize) {
    for (y, x) in y.chunks_exact_mut(channels).zip(x.chunks_exact(size * channels)) {
        for (c, y) in y.iter_mut().enumerate() {
            *y = (0..size).map(|k| x[k * channels + c]).max().unwrap_or(0);
        }
    }
}

"#;

const AVERAGE: &str = r#"fn average((x, y): (&[i8], &mut [i8]), channels: usize) {
    let steps = (x.len() / channels) as i32;
    for (c, y) in y.iter_mut().enumerate() {
        let sum: i32 = x[c..].iter().step_by(channels).map(|&v| v as i32 + 128).sum();
        *y = ((2 * sum + steps) / (2 * steps) - 128) as i8;
    }
}

"#;

fn network(o: &mut String, m: &Model) {
    let net = &m.net;
    let _ = writeln!(o, "const ARENA: usize = {};\n", net.memory());
    o.push_str(LAYERS);
    o.push_str(DENSE);
    let uses = |f: fn(&Kind8) -> bool| net.layers.iter().any(|l| f(&l.kind));
    let conv = uses(|k| matches!(k, Kind8::Conv { .. }));
    let depthwise = uses(|k| matches!(k, Kind8::Depthwise { .. }));
    for (used, code) in [
        (conv || depthwise, OVERLAP),
        (conv, CONV),
        (depthwise, DEPTHWISE),
        (uses(|k| matches!(k, Kind8::Pool { .. })), POOL),
        (uses(|k| matches!(k, Kind8::Average)), AVERAGE),
    ] {
        if used {
            o.push_str(code);
        }
    }
    for (i, l) in net.layers.iter().enumerate().filter(|(_, l)| !l.weights.is_empty()) {
        array(o, "i8", &format!("W{i}"), &l.weights, whole);
        array(o, "i32", &format!("B{i}"), &l.bias, whole);
        array(o, "i32", &format!("M{i}"), &l.multiplier, whole);
        array(o, "u8", &format!("S{i}"), &l.shift, whole);
        let _ = writeln!(
            o,
            "static L{i}: Layer = Layer {{ weights: &W{i}, bias: &B{i}, multiplier: &M{i}, shift: &S{i}, from: {}, to: {}, floor: {} }};\n",
            l.from.zero, l.to.zero, l.floor
        );
    }
    let loud = loud(m);
    let kinds = m.goal() == Goal::Kinds;
    let _ = write!(
        o,
        r#"/// One feature, brought to the size the network knows.
fn scaled(f: &[f32], t: usize, c: usize, loudness: f32) -> f32 {{
    {}
    ((v - MEAN[c]) * SCALE[c]).clamp(-{reach}, {reach})
}}

fn network(f: &[f32], loudness: f32, memory: &mut [i8; ARENA]) -> {gives} {{
    for t in 0..STEPS {{
        for c in 0..CHANNELS {{
            let v = scaled(f, t, c, loudness) / {scale};
            let q = if v >= 0.0 {{ v + 0.5 }} else {{ v - 0.5 }} as i32 + {zero};
            memory[t * CHANNELS + c] = q.clamp(-128, 127) as i8;
        }}
    }}
"#,
        match loud {
            Some(true) => "let v = if c == 0 { f[t * CHANNELS + c] - loudness } else { f[t * CHANNELS + c] };",
            Some(false) => "let v = f[t * CHANNELS + c] - loudness;",
            None => "let (v, _) = (f[t * CHANNELS + c], loudness);",
        },
        gives = if kinds { "[f32; CLASSES]" } else { "f32" },
        reach = float(&REACH),
        scale = float(&net.input.scale),
        zero = net.input.zero,
    );
    let mut forward = true;
    for (i, l) in net.layers.iter().enumerate() {
        let ends = format!("ends(memory, {}, {}, {forward})", l.inputs(), l.outputs());
        let channels = l.input.1;
        let _ = match l.kind {
            Kind8::Dense => writeln!(o, "    dense(&L{i}, {ends});"),
            Kind8::Conv { kernel } => writeln!(o, "    conv(&L{i}, {ends}, {channels}, {}, {kernel});", l.output.1),
            Kind8::Depthwise { kernel } => writeln!(o, "    depthwise(&L{i}, {ends}, {channels}, {kernel});"),
            Kind8::Pool { size } => writeln!(o, "    pool({ends}, {channels}, {size});"),
            Kind8::Average => writeln!(o, "    average({ends}, {channels});"),
        };
        forward = !forward;
    }
    let at = if forward { "0" } else { "ARENA - CLASSES" };
    if let Some(n) = &m.number {
        let _ = write!(
            o,
            "    (memory[{at}] as i32 - ({})) as f32 * {} * {} + {}\n}}\n\n",
            net.output.zero,
            float(&net.output.scale),
            float(&n.spread),
            float(&n.middle)
        );
        return;
    }
    let _ = write!(
        o,
        r#"    let mut shares = [0.0; CLASSES];
    for (share, &q) in shares.iter_mut().zip(&memory[{at}..]) {{
        *share = (q as i32 - ({zero})) as f32 * {scale};
    }}
    let mut top = shares[0];
    for &s in &shares {{
        if s > top {{
            top = s;
        }}
    }}
    let mut sum = 0.0;
    for s in &mut shares {{
        *s = exp(*s - top);
        sum += *s;
    }}
    for s in &mut shares {{
        *s /= sum;
    }}
    shares
}}

"#,
        zero = net.output.zero,
        scale = float(&net.output.scale),
    );
}

/// Whether the loudness is taken out, and then whether only the first channel carries it.
fn loud(m: &Model) -> Option<bool> {
    match m.block {
        Block::Sound(Sound { any_loudness: true, coefficients, .. }) => Some(coefficients > 0),
        _ => None,
    }
}

fn answers(o: &mut String, m: &Model) {
    let loud = loud(m);
    if let Some(a) = &m.anomaly {
        let _ = writeln!(o, "const WATCHED: usize = {};\n", a.width());
        array(o, "f32", "CENTRES", &a.centres, float);
        array(o, "f32", "REACH", &a.reach, float);
        if !a.shapes.is_empty() {
            array(o, "f32", "SHAPES", &a.shapes, float);
        }
        if !a.used.is_empty() {
            array(o, "u16", "PLACES", &a.used, whole);
        }
        let _ = write!(
            o,
            r#"/// How far the features are from everything in training.
fn unusual(f: &[f32]{loudness}) -> f32 {{
    let mut mean = [0.0; WATCHED];
    for (k, mean) in mean.iter_mut().enumerate() {{
        let c = {channel};
        let mut sum = 0.0;
        for t in 0..STEPS {{
            sum += {value};
        }}
        *mean = (sum / STEPS as f32 - MEAN[c]) * SCALE[c];
    }}
    let mut best = f32::MAX;
{groups}
        let score = sqrt(sum) * reach;
        if score < best {{
            best = score;
        }}
    }}
    best
}}

"#,
            loudness = if loud.is_some() { ", loudness: f32" } else { "" },
            channel = if a.used.is_empty() { "k" } else { "PLACES[k] as usize" },
            value = match loud {
                None => "f[t * CHANNELS + c]",
                Some(true) => "if c == 0 { f[t * CHANNELS + c] - loudness } else { f[t * CHANNELS + c] }",
                Some(false) => "f[t * CHANNELS + c] - loudness",
            },
            groups = if a.shapes.is_empty() {
                r#"    for (centre, reach) in CENTRES.chunks_exact(WATCHED).zip(&REACH) {
        let mut sum = 0.0;
        for (a, b) in mean.iter().zip(centre) {
            let d = a - b;
            sum += d * d;
        }"#
            } else {
                r#"    // A triangle of weights makes every group round before the distance is taken.
    let mut shape = SHAPES.iter();
    for (centre, reach) in CENTRES.chunks_exact(WATCHED).zip(&REACH) {
        let mut sum = 0.0;
        for k in 0..WATCHED {
            let mut s = 0.0;
            for ((a, b), w) in mean[..=k].iter().zip(centre).zip(&mut shape) {
                s += w * (a - b);
            }
            sum += s * s;
        }"#
            },
        );
    }
    let goal = m.goal();
    o.push_str(if goal == Goal::Normal { "fn answer(f: &[f32]) -> Answer {\n" } else { "fn answer(f: &[f32], memory: &mut [i8; ARENA]) -> Answer {\n" });
    match loud {
        None if goal == Goal::Normal => {}
        None => o.push_str("    let loudness = 0.0;\n"),
        Some(first) => {
            let used = if first { "1" } else { "CHANNELS" };
            let _ = write!(
                o,
                "    let mut loudness = 0.0;\n    for step in f.chunks_exact(CHANNELS) {{\n        for v in &step[..{used}] {{\n            loudness += v;\n        }}\n    }}\n    loudness /= (STEPS * {used}) as f32;\n"
            );
        }
    }
    let _ = write!(
        o,
        "    Answer {{\n{}        unusual: {},\n        heard: Heard::Unsure,\n        event: false,\n    }}\n}}\n\n",
        match goal {
            Goal::Kinds => "        shares: network(f, loudness, memory),\n",
            Goal::Number => "        value: 0.0,\n        raw: network(f, loudness, memory),\n",
            Goal::Normal => "",
        },
        match (&m.anomaly, loud) {
            (None, _) => "0.0",
            (_, None) => "unusual(f)",
            _ => "unusual(f, loudness)",
        }
    );
}

/// The struct that remembers readings and answers.
fn machine(o: &mut String, m: &Model, e: &Extractor, framed: Option<(usize, usize)>) {
    let l = &m.listening;
    let fft = matches!(&e.plan, Plan::Movement { fft: Some(_), .. }) || framed.is_some();
    let work = matches!(&e.plan, Plan::Movement { .. });
    let kept = if framed.is_some() { "FRAME" } else { "WINDOW" };
    let optional = |on: bool, text: &'static str| if on { text } else { "" };
    let goal = m.goal();
    let net = goal != Goal::Normal;
    let _ = write!(
        o,
        r#"/// Mean of this many answers in a row.
const AVERAGE: usize = {average};
{threshold}/// Answers without a new event after one.
const REST: usize = {rest};
/// Above this a signal counts as unusual. 0 switches it off.
const UNUSUAL_ABOVE: f32 = {unusual};

/// Takes readings and gives answers. Keep it in a `static`, it is too large for a small stack.
pub struct Reflex {{
    readings: [f32; {kept} * AXES],
    have: usize,
    features: [f32; STEPS * CHANNELS],
{fields}    filled: usize,
    /// Unusual answers in a row.
    odd: usize,
    resting: usize,
    last: Heard,
}}

impl Default for Reflex {{
    fn default() -> Self {{
        Self::new()
    }}
}}

impl Reflex {{
    pub const fn new() -> Self {{
        Self {{
            readings: [0.0; {kept} * AXES],
            have: 0,
            features: [0.0; STEPS * CHANNELS],
{starts}            filled: 0,
            odd: 0,
            resting: 0,
            last: Heard::Unsure,
        }}
    }}

"#,
        average = l.average.max(1),
        threshold = if goal == Goal::Kinds { format!("/// How sure the mean has to be.\nconst THRESHOLD: f32 = {};\n", float(&l.threshold)) } else { String::new() },
        rest = l.rest,
        unusual = float(&if m.anomaly.is_some() { l.unusual } else { 0.0 }),
        fields = [
            optional(work, "    work: [f32; WINDOW],\n"),
            optional(fft, "    frame: [f32; FFT],\n"),
            optional(framed.is_some(), "    steps: usize,\n    wait: usize,\n"),
            optional(net, "    memory: [i8; ARENA],\n    history: [[f32; CLASSES]; AVERAGE],\n    at: usize,\n"),
        ]
        .concat(),
        starts = [
            optional(work, "            work: [0.0; WINDOW],\n"),
            optional(fft, "            frame: [0.0; FFT],\n"),
            optional(framed.is_some(), "            steps: 0,\n            wait: 0,\n"),
            optional(net, "            memory: [0; ARENA],\n            history: [[0.0; CLASSES]; AVERAGE],\n            at: 0,\n"),
        ]
        .concat(),
    );
    match framed {
        None => {
            let memory = optional(net, ", &mut self.memory");
            let args = [optional(work, ", &mut self.work"), optional(fft, ", &mut self.frame")].concat();
            let _ = write!(
                o,
                r#"    /// Answers for one whole window, without smoothing.
    pub fn window(&mut self, readings: &[f32; WINDOW * AXES]) -> Answer {{
        features(readings, &mut self.features{args});
        answer(&self.features{memory})
    }}

    /// Takes one reading of all axes. Gives an answer when there is a new one.
    pub fn push(&mut self, reading: &[f32; AXES]) -> Option<Answer> {{
        self.readings[self.have * AXES..][..AXES].copy_from_slice(reading);
        self.have += 1;
        if self.have < WINDOW {{
            return None;
        }}
        features(&self.readings, &mut self.features{args});
        self.have -= STRIDE;
        self.readings.copy_within(STRIDE * AXES.., 0);
        let answer = answer(&self.features{memory});
        Some(self.listen(answer))
    }}
"#
            );
        }
        Some((_, hop)) => {
            let _ = write!(
                o,
                r#"    /// Answers for one whole window, without smoothing. It uses the same memory, so do not mix it
    /// with [`Reflex::push`].
    pub fn window(&mut self, readings: &[f32; WINDOW * AXES]) -> Answer {{
        for (t, out) in self.features.chunks_exact_mut(CHANNELS).enumerate() {{
            step(&readings[t * HOP * AXES..], out, &mut self.frame);
        }}
        (self.steps, self.have, self.wait) = (0, 0, 0);
        answer(&self.features{memory})
    }}

    /// Takes one reading of all axes. Gives an answer when there is a new one.
    pub fn push(&mut self, reading: &[f32; AXES]) -> Option<Answer> {{
        self.readings[self.have * AXES..][..AXES].copy_from_slice(reading);
        self.have += 1;
        if self.have < FRAME {{
            return None;
        }}
        if self.steps == STEPS {{
            self.features.copy_within(CHANNELS.., 0);
            self.steps -= 1;
        }}
        step(&self.readings, &mut self.features[self.steps * CHANNELS..][..CHANNELS], &mut self.frame);
        self.steps += 1;
        self.have = FRAME - HOP;
        self.readings.copy_within(HOP * AXES.., 0);
        self.wait = self.wait.saturating_sub(1);
        if self.steps < STEPS || self.wait > 0 {{
            return None;
        }}
        self.wait = {wait};
        let answer = answer(&self.features{memory});
        Some(self.listen(answer))
    }}
"#,
                wait = m.stride / hop,
                memory = optional(net, ", &mut self.memory"),
            );
        }
    }
    let means = match goal {
        Goal::Kinds => {
            r#"        self.history[self.at] = answer.shares;
        self.at = (self.at + 1) % AVERAGE;
        self.filled = (self.filled + 1).min(AVERAGE);
        let (mut best, mut best_mean) = (0, 0.0);
        for c in 0..CLASSES {
            let mut sum = 0.0;
            for shares in &self.history[..self.filled] {
                sum += shares[c];
            }
            sum /= self.filled as f32;
            if c == 0 || sum > best_mean {
                (best, best_mean) = (c, sum);
            }
        }
        let sure = best_mean >= THRESHOLD;
"#
        }
        Goal::Number => {
            r#"        self.history[self.at] = [answer.raw];
        self.at = (self.at + 1) % AVERAGE;
        self.filled = (self.filled + 1).min(AVERAGE);
        let mut sum = 0.0;
        for raw in &self.history[..self.filled] {
            sum += raw[0];
        }
        answer.value = sum / self.filled as f32;
        let (best, sure) = (0, true);
"#
        }
        Goal::Normal => "        self.filled = (self.filled + 1).min(AVERAGE);\n        let (best, sure) = (0, true);\n",
    };
    let quiet = if goal == Goal::Kinds { "matches!(answer.heard, Heard::Class(c) if QUIET[c])" } else { "matches!(answer.heard, Heard::Class(_))" };
    let _ = write!(
        o,
        r#"
    fn listen(&mut self, mut answer: Answer) -> Answer {{
{means}        let odd = UNUSUAL_ABOVE > 0.0 && answer.unusual > UNUSUAL_ABOVE;
        self.odd = if odd {{ (self.odd + 1).min(AVERAGE) }} else {{ 0 }};
        answer.heard = if self.odd == AVERAGE {{
            Heard::Unusual
        }} else if !odd && self.filled == AVERAGE && sure {{
            Heard::Class(best)
        }} else {{
            Heard::Unsure
        }};
        self.resting = self.resting.saturating_sub(1);
        let quiet = {quiet};
        let counts = answer.heard != Heard::Unsure && !quiet;
        answer.event = counts && answer.heard != self.last && self.resting == 0;
        if answer.event {{
            self.resting = REST;
        }}
        if answer.event || quiet || (answer.heard == Heard::Unsure && self.resting == 0) {{
            self.last = answer.heard;
        }}
        answer
    }}
}}
"#
    );
}
