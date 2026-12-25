//! Turns a window of samples into the few numbers that a small network can learn from.

use crate::fft::{Fft, hann};
use crate::filter::{self, Filter, Section};
use crate::math::ln;
use serde::{Deserialize, Serialize};

/// Shape of what goes in: `len` readings of `axes` values each.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Input {
    pub rate: f32,
    pub axes: usize,
    pub len: usize,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Block {
    /// How strong, how fast and in which direction something moves, over the whole window.
    Movement(Movement),
    /// The curve itself, averaged down to a few steps.
    Waveform(Waveform),
    /// Which frequencies are there, step by step.
    Spectrogram(Spectrogram),
    /// The same for sound, with bands spaced the way ears hear them.
    Sound(Sound),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Movement {
    /// Mean of every axis. For an accelerometer that says which way is up.
    pub tilt: bool,
    /// Strength and shape: root mean square, skewness and kurtosis.
    pub shape: bool,
    /// The smallest and the largest value.
    #[serde(default)]
    pub extremes: bool,
    /// How often it crosses its mean, as a share of all readings.
    #[serde(default)]
    pub crossings: bool,
    /// What a quarter, half and three quarters of the readings stay below.
    #[serde(default)]
    pub quarters: bool,
    pub filter: Filter,
    /// Power at every frequency.
    pub spectrum: bool,
    /// The highest power in the window instead of the mean, which finds short events.
    #[serde(default)]
    pub peak: bool,
    pub fft: usize,
    /// What every axis contributes. Axes without an entry contribute everything.
    #[serde(default)]
    pub uses: Vec<Use>,
}

/// What an axis contributes. A temperature has no spectrum worth looking at, and some axes only
/// disturb.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Use {
    #[default]
    All,
    Mean,
    Off,
}

impl Movement {
    pub fn of(&self, axis: usize) -> Use {
        self.uses.get(axis).copied().unwrap_or_default()
    }

    /// Numbers before the spectrum of an axis that contributes everything.
    fn before(&self) -> usize {
        self.tilt as usize + 3 * self.shape as usize + 2 * self.extremes as usize + self.crossings as usize
    }
}

/// Sorts without extra memory. The exports sort in the same way.
pub fn sort(values: &mut [f32]) {
    let mut gap = values.len() / 2;
    while gap > 0 {
        for i in gap..values.len() {
            let v = values[i];
            let mut at = i;
            while at >= gap && values[at - gap] > v {
                values[at] = values[at - gap];
                at -= gap;
            }
            values[at] = v;
        }
        gap /= 2;
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Waveform {
    pub steps: usize,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Spectrogram {
    pub fft: usize,
    /// Samples from one step to the next.
    pub hop: usize,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Sound {
    pub frame_ms: f32,
    pub hop_ms: f32,
    pub bands: usize,
    pub low_hz: f32,
    pub high_hz: f32,
    /// Compress the bands to this many cepstral coefficients. 0 keeps the bands.
    pub coefficients: usize,
    /// Quieter than this counts as silence, in decibels below full scale.
    pub floor_db: f32,
    /// Take the loudness of the whole window out, so that distance matters less.
    pub any_loudness: bool,
}

impl Default for Movement {
    fn default() -> Self {
        Self {
            tilt: true,
            shape: true,
            extremes: false,
            crossings: false,
            quarters: false,
            filter: Filter::None,
            spectrum: true,
            peak: false,
            fft: 32,
            uses: Vec::new(),
        }
    }
}

impl Default for Sound {
    fn default() -> Self {
        Self {
            frame_ms: 32.0,
            hop_ms: 20.0,
            bands: 32,
            low_hz: 80.0,
            high_hz: 7600.0,
            coefficients: 0,
            floor_db: -75.0,
            any_loudness: true,
        }
    }
}

/// Quieter movements than this are noise. In squared units of the sensor.
pub const MOVEMENT_FLOOR: f32 = 1e-6;
/// Lifts high tones, which carry consonants but little power.
pub const EMPHASIS: f32 = 0.97;

/// Triangle-shaped bands over the frequencies, stored without their zeros.
#[derive(Clone, Debug)]
pub struct Bands {
    /// First frequency and number of weights of every band.
    pub spans: Vec<(usize, usize)>,
    pub weights: Vec<f32>,
}

fn mel(hz: f64) -> f64 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

fn hertz(mel: f64) -> f64 {
    700.0 * (10f64.powf(mel / 2595.0) - 1.0)
}

impl Bands {
    fn new(count: usize, low: f32, high: f32, rate: f32, fft: usize) -> Self {
        let (from, to) = (mel(low as f64), mel(high as f64));
        let edge = |i: usize| hertz(from + (to - from) * i as f64 / (count + 1) as f64);
        let bin = rate as f64 / fft as f64;
        let mut bands = Self { spans: Vec::new(), weights: Vec::new() };
        for b in 0..count {
            let (l, c, r) = (edge(b), edge(b + 1), edge(b + 2));
            let weight = |k: usize| {
                let hz = k as f64 * bin;
                ((hz - l) / (c - l)).min((r - hz) / (r - c)).max(0.0)
            };
            let first = (0..=fft / 2).find(|&k| weight(k) > 0.0);
            match first {
                Some(first) => {
                    let span: Vec<f32> = (first..=fft / 2)
                        .map(weight)
                        .take_while(|&w| w > 0.0)
                        .map(|w| w as f32)
                        .collect();
                    bands.spans.push((first, span.len()));
                    bands.weights.extend(span);
                }
                // Narrower than one frequency step: take the nearest one.
                None => {
                    let nearest = ((c / bin).round() as usize).min(fft / 2);
                    bands.spans.push((nearest, 1));
                    bands.weights.push(1.0);
                }
            }
        }
        bands
    }
}

/// A block with all its tables, ready to run.
#[derive(Clone, Debug)]
pub struct Extractor {
    pub input: Input,
    pub block: Block,
    pub steps: usize,
    pub channels: usize,
    pub plan: Plan,
}

#[derive(Clone, Debug)]
pub enum Plan {
    Movement {
        sections: Vec<Section>,
        fft: Option<Fft>,
        hann: Vec<f32>,
        /// First and one past the last frequency that is used.
        bins: (usize, usize),
        /// Turns summed squares into power per reading.
        norm: f32,
    },
    Waveform,
    Spectrogram {
        fft: Fft,
        hann: Vec<f32>,
        hop: usize,
        norm: f32,
    },
    Sound {
        fft: Fft,
        hann: Vec<f32>,
        frame: usize,
        hop: usize,
        bands: Bands,
        /// Rows of the cosine transform, one per coefficient. Empty without coefficients.
        cosines: Vec<f32>,
        floor: f32,
        norm: f32,
    },
}

/// Memory for the calculation, so that windows can be processed without allocating.
#[derive(Clone, Debug, Default)]
pub struct Scratch {
    work: Vec<f32>,
    frame: Vec<f32>,
    power: Vec<f32>,
    bands: Vec<f32>,
}

fn check_fft(fft: usize) -> Result<(), String> {
    if fft.is_power_of_two() && (16..=2048).contains(&fft) {
        Ok(())
    } else {
        Err(format!("{fft} is not a usable length for the spectrum. Use 16, 32, 64 and so on up to 2048."))
    }
}

fn frames(len: usize, frame: usize, hop: usize) -> Result<usize, String> {
    if hop == 0 || hop > frame {
        return Err("The step from one frame to the next has to be between one sample and a whole frame.".into());
    }
    if len < frame {
        return Err(format!(
            "One frame needs {frame} samples, but the window has only {len}. Make the window longer or the frame shorter."
        ));
    }
    Ok((len - frame) / hop + 1)
}

impl Extractor {
    pub fn new(block: &Block, input: Input) -> Result<Self, String> {
        if input.axes == 0 || input.len < 8 || input.rate.is_nan() || input.rate <= 0.0 {
            return Err("The window is too short: it needs at least 8 readings.".into());
        }
        let (steps, channels, plan) = match block {
            Block::Movement(m) => {
                let sections = m.filter.sections(input.rate)?;
                let (mut fft, mut window, mut bins, mut norm) = (None, Vec::new(), (0, 0), 0.0);
                if m.spectrum {
                    check_fft(m.fft)?;
                    window = hann(m.fft);
                    let half = m.fft / 2;
                    let step = input.rate / m.fft as f32;
                    // What the filter removes is of no use as a feature.
                    bins = match m.filter {
                        Filter::Low { hz, .. } => (1, ((hz * 1.2 / step).ceil() as usize).clamp(1, half) + 1),
                        Filter::High { hz, .. } => (((hz / 1.2 / step).floor() as usize).clamp(1, half), half + 1),
                        Filter::None => (1, half + 1),
                    };
                    let count = if m.peak { 1 } else { Self::movement_frames(input.len, m.fft) };
                    let power: f64 = window.iter().map(|&w| (w as f64).powi(2)).sum();
                    norm = (2.0 / (power * m.fft as f64 * count as f64)) as f32;
                    fft = Some(Fft::new(m.fft));
                }
                let per_axis = m.before() + bins.1 - bins.0 + 3 * m.quarters as usize;
                let channels = (0..input.axes)
                    .map(|a| match m.of(a) {
                        Use::All => per_axis,
                        Use::Mean => 1,
                        Use::Off => 0,
                    })
                    .sum();
                if channels == 0 {
                    return Err("Nothing is switched on, so there is nothing to learn from.".into());
                }
                (1, channels, Plan::Movement { sections, fft, hann: window, bins, norm })
            }
            Block::Waveform(w) => {
                if w.steps == 0 || w.steps > input.len {
                    return Err(format!("Use between 1 and {} steps.", input.len));
                }
                (w.steps, input.axes, Plan::Waveform)
            }
            Block::Spectrogram(s) => {
                check_fft(s.fft)?;
                let steps = frames(input.len, s.fft, s.hop)?;
                let window = hann(s.fft);
                let power: f64 = window.iter().map(|&w| (w as f64).powi(2)).sum();
                let norm = (2.0 / (power * s.fft as f64)) as f32;
                let plan = Plan::Spectrogram { fft: Fft::new(s.fft), hann: window, hop: s.hop, norm };
                (steps, input.axes * s.fft / 2, plan)
            }
            Block::Sound(s) => {
                if input.axes != 1 {
                    return Err(format!(
                        "The sound block listens to one channel, but this data has {}. Use the spectrogram block for it.",
                        input.axes
                    ));
                }
                let frame = (s.frame_ms / 1000.0 * input.rate).round() as usize;
                let hop = (s.hop_ms / 1000.0 * input.rate).round() as usize;
                let size = frame.next_power_of_two();
                check_fft(size)?;
                let steps = frames(input.len, frame, hop)?;
                let high = s.high_hz.min(input.rate / 2.0);
                if !(s.low_hz >= 0.0 && s.low_hz < high) {
                    return Err(format!("The lowest band starts at {} Hz, above the highest at {high} Hz.", s.low_hz));
                }
                if !(4..=80).contains(&s.bands) || s.coefficients > s.bands {
                    return Err("Use 4 to 80 bands, and not more coefficients than bands.".into());
                }
                let window = hann(frame);
                let power: f64 = window.iter().map(|&w| (w as f64).powi(2)).sum();
                let channels = if s.coefficients > 0 { s.coefficients } else { s.bands };
                let cosines = (0..s.coefficients)
                    .flat_map(|k| {
                        let n = s.bands as f64;
                        let scale = (if k == 0 { 1.0 / n } else { 2.0 / n }).sqrt();
                        (0..s.bands).map(move |b| {
                            let a = std::f64::consts::PI * k as f64 * (b as f64 + 0.5) / n;
                            (scale * a.cos()) as f32
                        })
                    })
                    .collect();
                let plan = Plan::Sound {
                    bands: Bands::new(s.bands, s.low_hz, high, input.rate, size),
                    fft: Fft::new(size),
                    hann: window,
                    frame,
                    hop,
                    cosines,
                    floor: 10f64.powf(s.floor_db as f64 / 10.0) as f32,
                    norm: (2.0 / (power * frame as f64)) as f32,
                };
                (steps, channels, plan)
            }
        };
        Ok(Self { input, block: block.clone(), steps, channels, plan })
    }

    /// How many half-overlapping stretches of `fft` readings fit into a window. A shorter window
    /// is filled up with zeros.
    pub fn movement_frames(len: usize, fft: usize) -> usize {
        if len < fft { 1 } else { (len - fft) / (fft / 2) + 1 }
    }

    /// Where the spectrum of an axis is among the features of a movement.
    pub fn spectrum(&self, axis: usize) -> Option<std::ops::Range<usize>> {
        let (Block::Movement(m), Plan::Movement { bins, .. }) = (&self.block, &self.plan) else { return None };
        let count = bins.1 - bins.0;
        if count == 0 || m.of(axis) != Use::All {
            return None;
        }
        let each = m.before() + count + 3 * m.quarters as usize;
        let skipped: usize = (0..axis).map(|a| [each, 1, 0][m.of(a) as usize]).sum();
        Some(skipped + m.before()..skipped + m.before() + count)
    }

    /// How many numbers come out.
    pub fn len(&self) -> usize {
        self.steps * self.channels
    }

    pub fn is_empty(&self) -> bool {
        false
    }

    /// `samples` holds the readings one after the other, all axes of the first one first.
    pub fn run(&self, samples: &[f32], out: &mut [f32], scratch: &mut Scratch) {
        assert_eq!(samples.len(), self.input.len * self.input.axes);
        assert_eq!(out.len(), self.len());
        let axes = self.input.axes;
        match &self.plan {
            Plan::Movement { .. } => self.movement(samples, out, scratch),
            Plan::Waveform => {
                for step in 0..self.steps {
                    let from = step * self.input.len / self.steps;
                    let to = (step + 1) * self.input.len / self.steps;
                    for a in 0..axes {
                        let mut sum = 0.0;
                        for i in from..to {
                            sum += samples[i * axes + a];
                        }
                        out[step * axes + a] = sum / (to - from) as f32;
                    }
                }
            }
            Plan::Spectrogram { hop, .. } | Plan::Sound { hop, .. } => {
                for (step, out) in out.chunks_exact_mut(self.channels).enumerate() {
                    self.frame(&samples[step * hop * axes..], out, scratch);
                }
            }
        }
        self.finish(out);
    }

    /// The part that needs the whole window: takes the loudness out.
    pub fn finish(&self, out: &mut [f32]) {
        let Block::Sound(Sound { any_loudness: true, coefficients, .. }) = self.block else {
            return;
        };
        // The first coefficient is the loudness. Without coefficients all bands carry it.
        let used = if coefficients > 0 { 1 } else { self.channels };
        let mut sum = 0.0;
        for step in out.chunks_exact(self.channels) {
            for &v in &step[..used] {
                sum += v;
            }
        }
        let mean = sum / (self.steps * used) as f32;
        for step in out.chunks_exact_mut(self.channels) {
            for v in &mut step[..used] {
                *v -= mean;
            }
        }
    }

    /// One step of the blocks that work step by step.
    pub fn frame(&self, samples: &[f32], out: &mut [f32], scratch: &mut Scratch) {
        let axes = self.input.axes;
        match &self.plan {
            Plan::Spectrogram { fft, hann, norm, .. } => {
                let (len, half) = (fft.len(), fft.len() / 2);
                scratch.frame.resize(len, 0.0);
                for a in 0..axes {
                    let mut mean = 0.0;
                    for i in 0..len {
                        mean += samples[i * axes + a];
                    }
                    mean /= len as f32;
                    for i in 0..len {
                        scratch.frame[i] = (samples[i * axes + a] - mean) * hann[i];
                    }
                    fft.run(&mut scratch.frame);
                    let x = &scratch.frame;
                    for k in 1..=half {
                        let power = if k == half {
                            x[1] * x[1]
                        } else {
                            x[2 * k] * x[2 * k] + x[2 * k + 1] * x[2 * k + 1]
                        };
                        out[a * half + k - 1] = ln(power * norm + MOVEMENT_FLOOR);
                    }
                }
            }
            Plan::Sound { fft, hann, frame, bands, cosines, floor, norm, .. } => {
                let half = fft.len() / 2;
                scratch.frame.clear();
                scratch.frame.resize(fft.len(), 0.0);
                scratch.frame[0] = samples[0] * (1.0 - EMPHASIS) * hann[0];
                for i in 1..*frame {
                    scratch.frame[i] = (samples[i] - EMPHASIS * samples[i - 1]) * hann[i];
                }
                fft.run(&mut scratch.frame);
                scratch.power.resize(half + 1, 0.0);
                fft.power(&scratch.frame, &mut scratch.power);
                scratch.bands.resize(bands.spans.len(), 0.0);
                let mut at = 0;
                for (band, &(first, count)) in scratch.bands.iter_mut().zip(&bands.spans) {
                    let mut sum = 0.0;
                    for i in 0..count {
                        sum += scratch.power[first + i] * bands.weights[at + i];
                    }
                    at += count;
                    *band = ln(sum * norm + floor);
                }
                if cosines.is_empty() {
                    out.copy_from_slice(&scratch.bands);
                } else {
                    for (out, row) in out.iter_mut().zip(cosines.chunks_exact(bands.spans.len())) {
                        let mut sum = 0.0;
                        for (c, b) in row.iter().zip(&scratch.bands) {
                            sum += c * b;
                        }
                        *out = sum;
                    }
                }
            }
            _ => unreachable!("only for blocks that work step by step"),
        }
    }

    fn movement(&self, samples: &[f32], out: &mut [f32], scratch: &mut Scratch) {
        let (Block::Movement(m), Plan::Movement { sections, fft, hann, bins, norm }) = (&self.block, &self.plan)
        else {
            unreachable!()
        };
        let (axes, len) = (self.input.axes, self.input.len);
        let mut at = 0;
        let mut put = |v: f32| {
            out[at] = v;
            at += 1;
        };
        scratch.work.resize(len, 0.0);
        for a in 0..axes {
            if m.of(a) == Use::Off {
                continue;
            }
            let work = &mut scratch.work;
            let mut mean = 0.0;
            for i in 0..len {
                work[i] = samples[i * axes + a];
                mean += work[i];
            }
            mean /= len as f32;
            if m.of(a) == Use::Mean {
                put(mean);
                continue;
            }
            if m.tilt {
                put(mean);
            }
            for v in work.iter_mut() {
                *v -= mean;
            }
            filter::run(sections, work);
            if m.shape {
                let (mut s2, mut s3, mut s4) = (0.0, 0.0, 0.0);
                for &v in work.iter() {
                    let q = v * v;
                    s2 += q;
                    s3 += q * v;
                    s4 += q * q;
                }
                let n = len as f32;
                let power = s2 / n;
                let rms = power.sqrt();
                put(rms);
                if power > MOVEMENT_FLOOR {
                    put(s3 / n / (power * rms));
                    put(s4 / n / (power * power) - 3.0);
                } else {
                    put(0.0);
                    put(0.0);
                }
            }
            if m.extremes {
                let (mut low, mut high) = (work[0], work[0]);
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
            }
            if m.crossings {
                let count = work.windows(2).filter(|p| (p[0] < 0.0) != (p[1] < 0.0)).count();
                put(count as f32 / (len - 1) as f32);
            }
            if let Some(fft) = fft {
                let size = fft.len();
                let half = size / 2;
                scratch.power.clear();
                scratch.power.resize(half + 1, 0.0);
                scratch.frame.resize(size, 0.0);
                for f in 0..Self::movement_frames(len, size) {
                    for i in 0..size {
                        let from = f * half + i;
                        scratch.frame[i] = if from < len { work[from] * hann[i] } else { 0.0 };
                    }
                    fft.run(&mut scratch.frame);
                    let x = &scratch.frame;
                    for (k, sum) in scratch.power.iter_mut().enumerate().skip(1) {
                        let power = if k == half {
                            x[1] * x[1]
                        } else {
                            x[2 * k] * x[2 * k] + x[2 * k + 1] * x[2 * k + 1]
                        };
                        if !m.peak {
                            *sum += power;
                        } else if power > *sum {
                            *sum = power;
                        }
                    }
                }
                for power in &scratch.power[bins.0..bins.1] {
                    put(ln(power * norm + MOVEMENT_FLOOR));
                }
            }
            if m.quarters {
                sort(work);
                for quarter in 1..4 {
                    put(work[(len - 1) * quarter / 4]);
                }
            }
        }
    }

    /// What every channel stands for, in words.
    pub fn names(&self, axes: &[String]) -> Vec<String> {
        let hz = |v: f32| if v >= 100.0 { format!("{v:.0} Hz") } else { format!("{v:.1} Hz") };
        let axis = |a: usize| axes.get(a).cloned().unwrap_or_else(|| format!("axis {}", a + 1));
        let mut names = Vec::with_capacity(self.channels);
        match (&self.block, &self.plan) {
            (Block::Movement(m), Plan::Movement { bins, .. }) => {
                for a in 0..self.input.axes {
                    let axis = axis(a);
                    match m.of(a) {
                        Use::Off => continue,
                        Use::Mean => {
                            names.push(format!("{axis} mean"));
                            continue;
                        }
                        Use::All => {}
                    }
                    if m.tilt {
                        names.push(format!("{axis} mean"));
                    }
                    if m.shape {
                        for word in ["strength", "skew", "peaks"] {
                            names.push(format!("{axis} {word}"));
                        }
                    }
                    if m.extremes {
                        names.extend(["lowest", "highest"].map(|w| format!("{axis} {w}")));
                    }
                    if m.crossings {
                        names.push(format!("{axis} crossings"));
                    }
                    for k in bins.0..bins.1 {
                        names.push(format!("{axis} {}", hz(k as f32 * self.input.rate / m.fft as f32)));
                    }
                    if m.quarters {
                        names.extend(["quarter", "middle", "three quarters"].map(|w| format!("{axis} {w}")));
                    }
                }
            }
            (Block::Spectrogram(s), _) => {
                for a in 0..self.input.axes {
                    for k in 1..=s.fft / 2 {
                        names.push(format!("{} {}", axis(a), hz(k as f32 * self.input.rate / s.fft as f32)));
                    }
                }
            }
            (Block::Sound(s), _) if s.coefficients > 0 => {
                names.extend((0..s.coefficients).map(|k| format!("coefficient {}", k + 1)));
            }
            (Block::Sound(s), _) => {
                let high = s.high_hz.min(self.input.rate / 2.0);
                let (from, to) = (mel(s.low_hz as f64), mel(high as f64));
                names.extend((1..=s.bands).map(|b| {
                    hz(hertz(from + (to - from) * b as f64 / (s.bands + 1) as f64) as f32)
                }));
            }
            _ => names.extend((0..self.input.axes).map(axis)),
        }
        names
    }
}

/// Brings every channel to about the same size, which networks learn from much better.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Scaler {
    pub mean: Vec<f32>,
    /// One over the deviation.
    pub scale: Vec<f32>,
}

/// Numbers further out than this many deviations are cut off. One odd reading would otherwise
/// use up the range of the 8-bit numbers.
pub const REACH: f32 = 6.0;

impl Scaler {
    /// `features` holds steps of `channels` values, of any number of windows.
    pub fn fit(features: &[f32], channels: usize) -> Self {
        let n = (features.len() / channels).max(1) as f64;
        let (mut sum, mut square) = (vec![0.0f64; channels], vec![0.0f64; channels]);
        for step in features.chunks_exact(channels) {
            for (c, &v) in step.iter().enumerate() {
                sum[c] += v as f64;
                square[c] += v as f64 * v as f64;
            }
        }
        let mean: Vec<f32> = sum.iter().map(|s| (s / n) as f32).collect();
        let scale = square
            .iter()
            .zip(&sum)
            .map(|(q, s)| {
                let deviation = (q / n - (s / n) * (s / n)).max(0.0).sqrt();
                if deviation > 1e-5 { (1.0 / deviation) as f32 } else { 0.0 }
            })
            .collect();
        Self { mean, scale }
    }

    pub fn apply(&self, features: &mut [f32]) {
        for step in features.chunks_exact_mut(self.mean.len()) {
            for ((v, m), s) in step.iter_mut().zip(&self.mean).zip(&self.scale) {
                *v = ((*v - m) * s).clamp(-REACH, REACH);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wave(hz: f32, rate: f32, len: usize) -> Vec<f32> {
        (0..len).map(|i| (std::f32::consts::TAU * hz * i as f32 / rate).sin()).collect()
    }

    fn run(block: Block, input: Input, samples: &[f32]) -> (Extractor, Vec<f32>) {
        let e = Extractor::new(&block, input).unwrap();
        let mut out = vec![0.0; e.len()];
        e.run(samples, &mut out, &mut Scratch::default());
        (e, out)
    }

    #[test]
    fn every_axis_contributes_what_it_should() {
        let input = Input { rate: 100.0, axes: 3, len: 100 };
        let block = Movement {
            extremes: true,
            crossings: true,
            quarters: true,
            peak: true,
            uses: vec![Use::Mean, Use::Off],
            ..Default::default()
        };
        // A ramp with a constant beside it: everything is known in advance.
        let samples: Vec<f32> = (0..100).flat_map(|i| [21.5, 9.0, i as f32]).collect();
        let (e, out) = run(Block::Movement(block), input, &samples);
        let names = e.names(&["heat", "y", "z"].map(String::from));
        assert_eq!((names.len(), names[0].as_str(), out[0]), (e.channels, "heat mean", 21.5));
        let value = |name: &str| out[names.iter().position(|n| n == name).unwrap_or_else(|| panic!("{name} in {names:?}"))];
        assert_eq!((value("z mean"), value("z lowest"), value("z highest")), (49.5, -49.5, 49.5));
        assert_eq!(value("z crossings"), 1.0 / 99.0);
        assert_eq!((value("z quarter"), value("z middle"), value("z three quarters")), (-25.5, -0.5, 24.5));
        let spectrum = e.spectrum(2).unwrap();
        assert!(names[spectrum.start].ends_with("3.1 Hz") && names[spectrum.end - 1].ends_with("50.0 Hz"), "{names:?}");
        assert!(e.spectrum(0).is_none() && e.spectrum(1).is_none());
    }

    #[test]
    fn sorting() {
        for len in [1, 2, 7, 100, 333] {
            let mut v: Vec<f32> = (0..len).map(|i| ((i * 7919) % 263) as f32 - 100.0).collect();
            let mut expected = v.clone();
            expected.sort_by(f32::total_cmp);
            sort(&mut v);
            assert_eq!(v, expected);
        }
    }

    fn loudest(e: &Extractor, step: &[f32]) -> String {
        let best = (0..step.len()).max_by(|&a, &b| step[a].total_cmp(&step[b])).unwrap();
        e.names(&["x".into()])[best].clone()
    }

    #[test]
    fn movement_finds_strength_tilt_and_frequency() {
        let input = Input { rate: 100.0, axes: 1, len: 200 };
        let samples: Vec<f32> = wave(12.5, 100.0, 200).iter().map(|v| v * 2.0 + 9.81).collect();
        let (e, out) = run(Block::Movement(Movement::default()), input, &samples);
        assert_eq!(out.len(), 4 + 16);
        assert!((out[0] - 9.81).abs() < 1e-3);
        assert!((out[1] - 2f32.sqrt()).abs() < 1e-3, "{}", out[1]);
        assert!(out[2].abs() < 1e-3, "a sine is symmetric: {}", out[2]);
        assert!((out[3] + 1.5).abs() < 1e-2, "kurtosis of a sine: {}", out[3]);
        assert_eq!(loudest(&e, &out), "x mean");
        let e2 = Extractor::new(&Block::Movement(Movement { tilt: false, shape: false, ..Default::default() }), input).unwrap();
        let mut spectrum = vec![0.0; e2.len()];
        e2.run(&samples, &mut spectrum, &mut Scratch::default());
        assert_eq!(loudest(&e2, &spectrum), "x 12.5 Hz");
        // All the power of the wave is in the spectrum: 2 squared, over 2.
        let total: f32 = spectrum.iter().map(|v| v.exp() - MOVEMENT_FLOOR).sum();
        assert!((total - 2.0).abs() < 0.02, "{total}");
    }

    #[test]
    fn a_still_sensor_gives_plain_numbers() {
        let input = Input { rate: 100.0, axes: 3, len: 100 };
        let (_, out) = run(Block::Movement(Movement::default()), input, &[0.5; 300]);
        assert!(out.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn a_window_shorter_than_the_spectrum_still_works() {
        let input = Input { rate: 50.0, axes: 1, len: 20 };
        let (_, out) = run(Block::Movement(Movement::default()), input, &wave(5.0, 50.0, 20));
        assert!(out.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn sound_puts_a_tone_into_the_right_band() {
        let input = Input { rate: 16_000.0, axes: 1, len: 16_000 };
        for tone in [250.0, 1000.0, 4000.0] {
            let (e, out) = run(Block::Sound(Sound::default()), input, &wave(tone, 16_000.0, 16_000));
            assert_eq!((e.steps, e.channels), (49, 32));
            let band = loudest(&e, &out[20 * 32..21 * 32]);
            let hz: f32 = band.trim_end_matches(" Hz").parse().unwrap();
            assert!((hz / tone).ln().abs() < 0.2, "{tone} came out in the band at {band}");
        }
    }

    #[test]
    fn loudness_can_be_ignored() {
        let input = Input { rate: 16_000.0, axes: 1, len: 8_000 };
        // Noise has power in every band. A pure tone would leave most of them at the floor.
        let mut rng = crate::rng::Rng::new(1);
        let loud: Vec<f32> = (0..8_000).map(|_| rng.normal() * 0.3).collect();
        let quiet: Vec<f32> = loud.iter().map(|v| v * 0.3).collect();
        for coefficients in [0, 13] {
            let block = Block::Sound(Sound { coefficients, floor_db: -120.0, ..Default::default() });
            let (a, b) = (run(block.clone(), input, &loud).1, run(block, input, &quiet).1);
            let worst = a.iter().zip(&b).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            assert!(worst < 0.2, "{coefficients}: {worst}");
        }
    }

    #[test]
    fn every_channel_has_a_name() {
        let input = Input { rate: 104.0, axes: 6, len: 208 };
        for block in [
            Block::Movement(Movement { filter: Filter::Low { hz: 10.0, order: 4 }, ..Default::default() }),
            Block::Movement(Movement { filter: Filter::High { hz: 3.0, order: 2 }, ..Default::default() }),
            Block::Waveform(Waveform { steps: 50 }),
            Block::Spectrogram(Spectrogram { fft: 32, hop: 16 }),
        ] {
            let e = Extractor::new(&block, input).unwrap();
            assert_eq!(e.names(&[]).len(), e.channels, "{block:?}");
        }
    }

    #[test]
    fn impossible_settings_are_explained() {
        let input = Input { rate: 100.0, axes: 1, len: 50 };
        for (block, words) in [
            (Block::Spectrogram(Spectrogram { fft: 64, hop: 32 }), "Make the window longer"),
            (Block::Movement(Movement { fft: 33, ..Default::default() }), "33"),
            (Block::Movement(Movement { uses: vec![Use::Off; 3], ..Default::default() }), "Nothing"),
            (Block::Movement(Movement { tilt: false, shape: false, spectrum: false, ..Default::default() }), "Nothing"),
            (Block::Waveform(Waveform { steps: 51 }), "50"),
        ] {
            let e = Extractor::new(&block, input).unwrap_err();
            assert!(e.contains(words), "{e}");
        }
    }

    #[test]
    fn the_scaler_centres_and_cuts() {
        let mut v = vec![1.0, 5.0, 3.0, 5.0, 5.0, 5.0];
        let scaler = Scaler::fit(&v, 2);
        scaler.apply(&mut v);
        assert!((v[0] + 1.224_744_9).abs() < 1e-5);
        assert_eq!(v[1], 0.0, "a channel that never changes says nothing");
        let mut far = vec![1e6, 5.0];
        scaler.apply(&mut far);
        assert_eq!(far[0], REACH);
    }
}
