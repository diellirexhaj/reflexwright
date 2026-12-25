//! Recordings, their labels, and the windows that are cut from them.

use reflexwright_engine::rng::Rng;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::Arc;

/// A stretch of a recording in which one thing happens. Measured in readings.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Span {
    pub from: usize,
    pub to: usize,
    pub label: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Recording {
    pub id: u64,
    pub name: String,
    pub rate: f32,
    pub axes: Vec<String>,
    /// All axes of the first reading, then all of the second, and so on.
    pub samples: Arc<Vec<f32>>,
    pub spans: Vec<Span>,
    /// Kept away from training, to find out how good the model really is.
    pub test: bool,
    /// Not used for anything at the moment.
    pub off: bool,
    /// Who or what it comes from: a person, a day, a machine. Recordings of one group are never
    /// spread over training and test. Empty if it stands for itself.
    pub group: String,
    pub source: String,
    /// Seconds since 1970.
    pub made: u64,
}

impl Recording {
    /// Number of readings.
    pub fn len(&self) -> usize {
        self.samples.len() / self.axes.len().max(1)
    }

    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    pub fn seconds(&self) -> f32 {
        self.len() as f32 / self.rate
    }

    /// The label if there is only one, for lists.
    pub fn label(&self) -> Option<&str> {
        let first = &self.spans.first()?.label;
        self.spans.iter().all(|s| s.label == *first).then_some(first)
    }

    pub fn label_all(&mut self, label: &str) {
        self.spans = vec![Span { from: 0, to: self.len(), label: label.into() }];
    }

    /// Copies `len` readings that start at `start`. Outside of the recording the first or the last
    /// reading is repeated.
    pub fn copy(&self, start: isize, out: &mut [f32]) {
        let axes = self.axes.len();
        let last = self.len() as isize - 1;
        for (i, out) in out.chunks_exact_mut(axes).enumerate() {
            let at = (start + i as isize).clamp(0, last) as usize;
            out.copy_from_slice(&self.samples[at * axes..][..axes]);
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Dataset {
    pub recordings: Vec<Recording>,
}

/// One window: which recording, where it starts, and what it shows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cut {
    pub recording: usize,
    pub start: isize,
    pub class: usize,
    /// Windows of the same stretch overlap, and those of the same person resemble each other, so
    /// they have to stay together when some are held back.
    pub group: usize,
}

/// How much there is of a label.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Amount {
    pub spans: usize,
    pub training_seconds: f32,
    pub test_seconds: f32,
}

impl Dataset {
    /// Rate and axes that the recordings share. An error names the first one that does not fit.
    pub fn format(&self) -> Result<(f32, Vec<String>), String> {
        let mut used = self.recordings.iter().filter(|r| !r.off && !r.spans.is_empty());
        let first = used.next().ok_or("There are no labelled recordings yet.")?;
        for r in used {
            if r.axes.len() != first.axes.len() {
                return Err(format!(
                    "\"{}\" has {} axes and \"{}\" has {}. All recordings need the same ones.",
                    r.name,
                    r.axes.len(),
                    first.name,
                    first.axes.len()
                ));
            }
            if (r.rate / first.rate - 1.0).abs() > 0.02 {
                return Err(format!(
                    "\"{}\" has {:.0} readings per second and \"{}\" has {:.0}. Import it again at the same rate.",
                    r.name, r.rate, first.name, first.rate
                ));
            }
        }
        Ok((first.rate, first.axes.clone()))
    }

    /// All labels in alphabetical order, with how much there is of each.
    pub fn labels(&self) -> BTreeMap<String, Amount> {
        let mut out = BTreeMap::<String, Amount>::new();
        for r in self.recordings.iter().filter(|r| !r.off) {
            for s in &r.spans {
                let a = out.entry(s.label.clone()).or_default();
                a.spans += 1;
                let seconds = (s.to - s.from) as f32 / r.rate;
                *if r.test { &mut a.test_seconds } else { &mut a.training_seconds } += seconds;
            }
        }
        out
    }

    /// Cuts the windows for training or for the test.
    pub fn cut(&self, classes: &[String], len: usize, stride: usize, test: bool) -> Vec<Cut> {
        let mut out = Vec::new();
        let mut count = 0;
        let mut named = BTreeMap::<&str, usize>::new();
        for (recording, r) in self.recordings.iter().enumerate().filter(|(_, r)| !r.off && r.test == test) {
            for s in &r.spans {
                let Some(class) = classes.iter().position(|c| *c == s.label) else {
                    continue;
                };
                let own = if r.group.is_empty() { None } else { named.get(r.group.as_str()).copied() };
                let group = own.unwrap_or_else(|| {
                    count += 1;
                    named.insert(&r.group, count - 1);
                    count - 1
                });
                let span = s.to - s.from;
                if span <= len {
                    // Shorter than a window: put it in the middle.
                    let start = s.from as isize - ((len - span) / 2) as isize;
                    out.push(Cut { recording, start, class, group });
                } else {
                    for start in (s.from..=s.to - len).step_by(stride.max(1)) {
                        out.push(Cut { recording, start: start as isize, class, group });
                    }
                }
            }
        }
        out
    }

    /// Puts about `share` of every label aside for the test. Whole recordings only, and all of a
    /// group or none of it.
    pub fn split(&mut self, share: f32, seed: u64) {
        let labels: Vec<String> = self.labels().into_keys().collect();
        let mut units = Vec::<(String, Vec<usize>, Vec<(usize, f32)>)>::new();
        for (i, r) in self.recordings.iter_mut().enumerate() {
            r.test = false;
            if r.off || r.spans.is_empty() {
                continue;
            }
            let at = units.iter().position(|u| !r.group.is_empty() && u.0 == r.group).unwrap_or_else(|| {
                units.push((r.group.clone(), Vec::new(), Vec::new()));
                units.len() - 1
            });
            units[at].1.push(i);
            for s in &r.spans {
                let label = labels.iter().position(|l| *l == s.label).unwrap_or(0);
                units[at].2.push((label, (s.to - s.from) as f32 / r.rate));
            }
        }
        let amounts: Vec<_> = units.iter().map(|u| u.2.clone()).collect();
        let taken = share_out(&amounts, labels.len(), share, &mut Rng::new(seed));
        for (unit, _) in units.iter().zip(taken).filter(|(_, t)| *t) {
            for &i in &unit.1 {
                self.recordings[i].test = true;
            }
        }
    }

    /// Names of all groups.
    pub fn groups(&self) -> Vec<String> {
        let mut out: Vec<String> = self.recordings.iter().map(|r| r.group.clone()).filter(|g| !g.is_empty()).collect();
        out.sort();
        out.dedup();
        out
    }
}

/// Picks whole units so that about `share` of every class is taken. A unit is a list of classes
/// with how much of them it has. Something of every class always stays behind.
pub fn share_out(units: &[Vec<(usize, f32)>], classes: usize, share: f32, rng: &mut Rng) -> Vec<bool> {
    let mut have = vec![0.0f32; classes];
    let mut left = vec![0usize; classes];
    let sums: Vec<Vec<f32>> = units
        .iter()
        .map(|u| {
            let mut sum = vec![0.0; classes];
            u.iter().for_each(|(c, v)| sum[*c] += v);
            sum
        })
        .collect();
    for sum in &sums {
        for c in 0..classes {
            have[c] += sum[c];
            left[c] += (sum[c] > 0.0) as usize;
        }
    }
    let mut missing: Vec<f32> = have.iter().map(|h| h * share).collect();
    let mut order: Vec<usize> = (0..units.len()).collect();
    rng.shuffle(&mut order);
    let mut out = vec![false; units.len()];
    for i in order {
        let sum = &sums[i];
        let last = (0..classes).any(|c| sum[c] > 0.0 && left[c] < 2);
        // Taking it has to bring the whole closer to the goal, each class by its own measure.
        let better: f32 = (0..classes)
            .filter(|c| have[*c] > 0.0)
            .map(|c| (missing[c].abs() - (missing[c] - sum[c]).abs()) / have[c])
            .sum();
        if !last && better >= -1e-6 && sum.iter().any(|v| *v > 0.0) {
            out[i] = true;
            for c in 0..classes {
                missing[c] -= sum[c];
                left[c] -= (sum[c] > 0.0) as usize;
            }
        }
    }
    out
}

/// Finds the moments in which something happens: stretches that are louder than the rest.
/// Returns them from start to end, each at least `len` readings long.
pub fn events(samples: &[f32], axes: usize, len: usize) -> Vec<(usize, usize)> {
    let n = samples.len() / axes;
    let hop = (len / 16).max(1);
    if n < 2 * hop {
        return Vec::new();
    }
    // Power of what changes from reading to reading, in short pieces.
    let power: Vec<f32> = (0..n / hop)
        .map(|b| {
            let mut mean = vec![0.0f32; axes];
            let part = &samples[b * hop * axes..][..hop * axes];
            for r in part.chunks_exact(axes) {
                for (m, v) in mean.iter_mut().zip(r) {
                    *m += v / hop as f32;
                }
            }
            part.chunks_exact(axes)
                .flat_map(|r| r.iter().zip(&mean).map(|(v, m)| (v - m) * (v - m)))
                .sum::<f32>()
                / hop as f32
        })
        .collect();
    let mut sorted = power.clone();
    sorted.sort_by(f32::total_cmp);
    let (quiet, loud) = (sorted[sorted.len() / 5].max(1e-12), sorted[sorted.len() - 1]);
    if loud < quiet * 8.0 {
        return Vec::new();
    }
    // A tenth of the way from quiet to loud, as ears measure it.
    let limit = quiet * (loud / quiet).powf(0.4);
    let mut out: Vec<(usize, usize)> = Vec::new();
    for (b, _) in power.iter().enumerate().filter(|(_, p)| **p > limit) {
        let (from, to) = (b * hop, (b + 1) * hop);
        match out.last_mut() {
            Some(last) if from < last.1 + len / 3 => last.1 = to,
            _ => out.push((from, to)),
        }
    }
    let mut wide: Vec<(usize, usize)> = Vec::new();
    for (from, to) in out {
        let missing = len.saturating_sub(to - from);
        let from = from.saturating_sub(missing / 2);
        let to = (from + len).max(to).min(n);
        let from = to.saturating_sub(len.max(to - from));
        match wide.last_mut() {
            Some(last) if from < last.1 => {
                // Too close together for two windows: share the space in between.
                if to - last.0 < len * 3 / 2 {
                    last.1 = to;
                } else {
                    let middle = (from + last.1) / 2;
                    last.1 = middle;
                    wide.push((middle, to));
                }
            }
            _ => wide.push((from, to)),
        }
    }
    wide
}

/// Changes the rate. A filter takes out what the new rate cannot carry.
pub fn resample(samples: &[f32], axes: usize, from: f32, to: f32) -> Vec<f32> {
    let n = samples.len() / axes;
    if (from / to - 1.0).abs() < 1e-4 || n == 0 {
        return samples.to_vec();
    }
    let ratio = from as f64 / to as f64;
    let len = (n as f64 / ratio) as usize;
    // Sinc with a Hann window, wider when the rate goes down.
    let cutoff = (1.0 / ratio).min(1.0);
    let reach = 12.0 / cutoff;
    let mut out = Vec::with_capacity(len * axes);
    for i in 0..len {
        let centre = i as f64 * ratio;
        let (a, b) = ((centre - reach).ceil() as isize, (centre + reach).floor() as isize);
        let mut sums = vec![0.0f64; axes];
        let mut total = 0.0;
        for k in a..=b {
            let d = k as f64 - centre;
            let x = std::f64::consts::PI * d * cutoff;
            let sinc = if x.abs() < 1e-9 { 1.0 } else { x.sin() / x };
            let w = sinc * (0.5 + 0.5 * (std::f64::consts::PI * d / reach).cos());
            let at = k.clamp(0, n as isize - 1) as usize * axes;
            for (s, v) in sums.iter_mut().zip(&samples[at..at + axes]) {
                *s += w * *v as f64;
            }
            total += w;
        }
        out.extend(sums.iter().map(|s| (s / total) as f32));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    pub fn recording(label: &str, len: usize, test: bool) -> Recording {
        let mut r = Recording {
            id: 0,
            name: label.into(),
            rate: 100.0,
            axes: vec!["x".into()],
            samples: Arc::new((0..len).map(|i| i as f32).collect()),
            spans: Vec::new(),
            test,
            off: false,
            group: String::new(),
            source: String::new(),
            made: 0,
        };
        r.label_all(label);
        r
    }

    #[test]
    fn windows_stay_inside_their_span() {
        let mut r = recording("a", 100, false);
        r.spans = vec![
            Span { from: 10, to: 50, label: "a".into() },
            Span { from: 60, to: 70, label: "b".into() },
            Span { from: 80, to: 100, label: "other".into() },
        ];
        let data = Dataset { recordings: vec![r] };
        let cuts = data.cut(&["a".into(), "b".into()], 20, 10, false);
        let starts: Vec<_> = cuts.iter().map(|c| (c.start, c.class, c.group)).collect();
        assert_eq!(starts, [(10, 0, 0), (20, 0, 0), (30, 0, 0), (55, 1, 1)]);
        assert!(data.cut(&["a".into()], 20, 10, true).is_empty());
    }

    #[test]
    fn outside_of_a_recording_the_edge_is_repeated() {
        let mut out = [0.0; 5];
        recording("a", 3, false).copy(-1, &mut out);
        assert_eq!(out, [0.0, 0.0, 1.0, 2.0, 2.0]);
    }

    #[test]
    fn the_split_takes_some_of_every_label() {
        let mut data = Dataset::default();
        for i in 0..20 {
            data.recordings.push(recording(if i % 2 == 0 { "a" } else { "b" }, 100, false));
        }
        data.recordings.push(recording("only one", 100, false));
        data.split(0.2, 1);
        let labels = data.labels();
        assert_eq!(labels["a"].test_seconds, 2.0);
        assert_eq!(labels["b"].test_seconds, 2.0);
        assert_eq!(labels["only one"].test_seconds, 0.0, "training needs it");
    }

    #[test]
    fn a_group_is_never_spread_over_training_and_test() {
        let mut data = Dataset::default();
        for person in 0..10 {
            for label in ["a", "b", "b"] {
                let mut r = recording(label, 100, false);
                r.group = format!("person {person}");
                data.recordings.push(r);
            }
        }
        data.split(0.2, 3);
        for person in data.recordings.chunks(3) {
            assert!(person.iter().all(|r| r.test == person[0].test));
        }
        assert_eq!(data.recordings.iter().filter(|r| r.test).count(), 6);
        let cuts = data.cut(&["a".into(), "b".into()], 20, 20, false);
        let mut groups: Vec<_> = cuts.iter().map(|c| c.group).collect();
        groups.dedup();
        assert_eq!(groups.len(), 8, "one for every person that is left");
    }

    #[test]
    fn mixed_formats_are_named() {
        let mut data = Dataset { recordings: vec![recording("a", 100, false), recording("b", 100, false)] };
        assert!(data.format().is_ok());
        data.recordings[1].rate = 50.0;
        assert!(data.format().unwrap_err().contains("\"b\" has 50 readings"));
    }

    #[test]
    fn finds_three_bursts() {
        let mut rng = Rng::new(1);
        let samples: Vec<f32> = (0..16_000)
            .map(|i| {
                let loud = [3000, 7000, 12_000].iter().any(|&s| (s..s + 800).contains(&i));
                rng.normal() * if loud { 0.4 } else { 0.004 }
            })
            .collect();
        let found = events(&samples, 1, 2000);
        assert_eq!(found.len(), 3, "{found:?}");
        for ((from, to), start) in found.iter().zip([3000, 7000, 12_000]) {
            assert!(*from <= start && *to >= start + 800 && to - from >= 2000, "{found:?}");
        }
        let still: Vec<f32> = (0..16_000).map(|_| rng.normal()).collect();
        assert!(events(&still, 1, 2000).is_empty());
    }

    #[test]
    fn resampling_keeps_tones_and_drops_what_does_not_fit() {
        let tone = |hz: f32| -> Vec<f32> {
            (0..4800).map(|i| (std::f32::consts::TAU * hz * i as f32 / 48_000.0).sin()).collect()
        };
        let strength = |v: &[f32]| (v[200..1400].iter().map(|v| v * v).sum::<f32>() / 1200.0).sqrt();
        let kept = resample(&tone(1000.0), 1, 48_000.0, 16_000.0);
        assert_eq!(kept.len(), 1600);
        assert!((strength(&kept) - 0.5f32.sqrt()).abs() < 0.01);
        assert!(strength(&resample(&tone(12_000.0), 1, 48_000.0, 16_000.0)) < 0.02);
    }
}
