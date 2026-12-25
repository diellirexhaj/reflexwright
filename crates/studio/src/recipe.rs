//! Everything that decides what kind of model comes out.

use reflexwright_engine::features::{Block, Extractor, Input, Movement, Sound};
use reflexwright_engine::listen::Listening;
use reflexwright_engine::net::{Layer, Net};
use reflexwright_engine::train::Settings;
use serde::{Deserialize, Serialize};

/// What the model is for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Goal {
    /// Tell several things apart.
    #[default]
    Kinds,
    /// Know only what is normal, and notice everything else.
    Normal,
    /// Predict a number. The labels are numbers then.
    Number,
}

impl Goal {
    pub const ALL: [Goal; 3] = [Goal::Kinds, Goal::Normal, Goal::Number];

    pub fn word(self) -> &'static str {
        match self {
            Goal::Kinds => "kinds",
            Goal::Normal => "normal",
            Goal::Number => "number",
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Goal::Kinds => "Tell apart",
            Goal::Normal => "Notice change",
            Goal::Number => "Predict a number",
        }
    }
}

/// The number that a label stands for: `12.5`, `12,5` or `12.5 kg`.
pub fn number(label: &str) -> Option<f32> {
    let first = label.split_whitespace().next()?;
    first.replace(',', ".").parse().ok().filter(|v: &f32| v.is_finite())
}

/// What stands behind the numbers, if all labels agree: `kg`.
pub fn unit<'a>(labels: impl Iterator<Item = &'a String>) -> String {
    let mut units = labels.map(|l| l.trim().split_once(char::is_whitespace).map_or("", |u| u.1.trim()));
    let first = units.next().unwrap_or("");
    if units.all(|u| u == first) { first.into() } else { String::new() }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Recipe {
    #[serde(default)]
    pub goal: Goal,
    /// Labels that are normal, for the goal `Normal`. All others are kept out of the training and only
    /// show whether they are noticed. Empty means all labels are normal.
    #[serde(default)]
    pub normal: Vec<String>,
    pub window_ms: f32,
    pub stride_ms: f32,
    pub block: Block,
    pub layers: Vec<Layer>,
    pub training: Settings,
    /// Changed copies of every window: shifted, louder or quieter, turned a little.
    pub variations: usize,
    /// Groups for noticing unusual signals. 0 switches it off.
    pub groups: usize,
    /// Groups with a shape of their own instead of round ones.
    #[serde(default)]
    pub shaped: bool,
    /// Names of the features that are watched for unusual signals. Empty means all of them.
    #[serde(default)]
    pub watched: Vec<String>,
    pub listening: Listening,
}

impl Recipe {
    /// A good start for this kind of data.
    pub fn suggest(rate: f32, axes: usize) -> Self {
        let base = Self {
            goal: Goal::Kinds,
            normal: Vec::new(),
            window_ms: 2000.0,
            stride_ms: 250.0,
            block: Block::Movement(Movement::default()),
            layers: vec![Layer::Dense { units: 24 }, Layer::Dropout { rate: 0.1 }, Layer::Dense { units: 12 }],
            training: Settings::default(),
            variations: 1,
            groups: 0,
            shaped: false,
            watched: Vec::new(),
            listening: Listening::default(),
        };
        if rate >= 4000.0 && axes == 1 {
            return Self {
                window_ms: 1000.0,
                stride_ms: 200.0,
                block: Block::Sound(Sound { high_hz: (rate * 0.475).min(7600.0), ..Default::default() }),
                layers: vec![
                    Layer::Conv { filters: 16, kernel: 3 },
                    Layer::Pool { size: 2 },
                    Layer::Conv { filters: 24, kernel: 3 },
                    Layer::Pool { size: 2 },
                    Layer::Dropout { rate: 0.2 },
                    Layer::Average,
                ],
                variations: 2,
                // A clap is over quickly, so it must not take many answers.
                listening: Listening { average: 2, ..Listening::default() },
                ..base
            };
        }
        // Fast vibrations need no two seconds, slow sensors need more than a few readings.
        let window_ms = if rate > 500.0 { 500.0 } else { (32_000.0 / rate).max(2000.0) };
        let readings = (window_ms / 1000.0 * rate) as usize;
        let fft = (readings / 2).next_power_of_two().clamp(16, 256);
        Self {
            window_ms,
            stride_ms: window_ms / 8.0,
            block: Block::Movement(Movement { fft: fft.min(readings.next_power_of_two().max(16)), ..Default::default() }),
            ..base
        }
    }

    /// The settings that belong to a goal, in place of those of another one.
    pub fn aim(&mut self, goal: Goal) {
        if self.goal == goal {
            return;
        }
        self.goal = goal;
        self.listening.unusual = 0.0;
        // Changed copies would make the outline of what is normal wider than it is. Groups with a
        // shape need a few chosen features.
        (self.groups, self.shaped, self.variations) = match goal {
            Goal::Normal => (3, !self.watched.is_empty(), 0),
            _ => (0, false, self.variations.max(1)),
        };
    }

    /// Labels that count as normal, out of those that there are.
    pub fn is_normal(&self, label: &str) -> bool {
        self.normal.is_empty() || self.normal.iter().any(|n| n == label)
    }

    /// Length of a window and the step between two, in readings. The blocks that work step by step
    /// need both to fit their steps, so that a chip can keep what it has already calculated.
    pub fn input(&self, rate: f32, axes: usize) -> Result<(Input, usize), String> {
        let readings = |ms: f32| (ms / 1000.0 * rate).round() as usize;
        let mut len = readings(self.window_ms);
        let mut stride = readings(self.stride_ms).clamp(1, len.max(1));
        let step = match &self.block {
            Block::Spectrogram(s) => Some((s.fft, s.hop)),
            Block::Sound(s) => Some((readings(s.frame_ms), readings(s.hop_ms))),
            _ => None,
        };
        if let Some((frame, hop)) = step
            && hop > 0
            && len >= frame
        {
            len = (len - frame) / hop * hop + frame;
            stride = (stride as f32 / hop as f32).round().max(1.0) as usize * hop;
            while stride > len {
                stride -= hop;
            }
        }
        Ok((Input { rate, axes, len }, stride.max(1)))
    }

    /// Builds the empty network, which also checks all settings.
    pub fn network(&self, rate: f32, axes: usize, classes: usize) -> Result<(Extractor, Net), String> {
        let extractor = self.extractor(rate, axes)?;
        let outputs = if self.goal == Goal::Number { 1 } else { classes };
        let net = Net::new((extractor.steps, extractor.channels), &self.layers, outputs, self.training.seed)?;
        Ok((extractor, net))
    }

    pub fn extractor(&self, rate: f32, axes: usize) -> Result<Extractor, String> {
        Extractor::new(&self.block, self.input(rate, axes)?.0)
    }

    /// Places of the watched features. Names that this kind of features does not have are skipped.
    pub fn places(&self, names: &[String]) -> Vec<usize> {
        self.watched.iter().filter_map(|w| names.iter().position(|n| n == w)).collect()
    }
}

/// Layers as a line of text: `C16x3 P2 drop0.2 S24x3 avg D12`.
pub fn write_layers(layers: &[Layer]) -> String {
    let words: Vec<String> = layers
        .iter()
        .map(|l| match l {
            Layer::Dense { units } => format!("D{units}"),
            Layer::Conv { filters, kernel } => format!("C{filters}x{kernel}"),
            Layer::Separable { filters, kernel } => format!("S{filters}x{kernel}"),
            Layer::Pool { size } => format!("P{size}"),
            Layer::Average => "avg".into(),
            Layer::Dropout { rate } => format!("drop{rate}"),
        })
        .collect();
    words.join(" ")
}

pub fn read_layers(text: &str) -> Result<Vec<Layer>, String> {
    text.split_whitespace()
        .map(|word| {
            let wrong = || format!("\"{word}\" is no layer. Use D24, C16x3, S16x3, P2, avg or drop0.2.");
            let pair = |t: &str| -> Option<(usize, usize)> {
                let (a, b) = t.split_once('x')?;
                Some((a.parse().ok()?, b.parse().ok()?))
            };
            if word == "avg" {
                return Ok(Layer::Average);
            }
            if let Some(rate) = word.strip_prefix("drop") {
                return rate.parse().map(|rate| Layer::Dropout { rate }).map_err(|_| wrong());
            }
            let (kind, rest) = word.split_at_checked(1).ok_or_else(wrong)?;
            match kind {
                "D" => rest.parse().ok().map(|units| Layer::Dense { units }),
                "P" => rest.parse().ok().map(|size| Layer::Pool { size }),
                "C" => pair(rest).map(|(filters, kernel)| Layer::Conv { filters, kernel }),
                "S" => pair(rest).map(|(filters, kernel)| Layer::Separable { filters, kernel }),
                _ => None,
            }
            .ok_or_else(wrong)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suggestions_work_for_every_kind_of_sensor() {
        for (rate, axes) in [(1.0, 1), (10.0, 2), (50.0, 3), (104.0, 6), (1600.0, 3), (4000.0, 1), (8000.0, 1), (16_000.0, 1), (48_000.0, 1), (16_000.0, 2)] {
            let r = Recipe::suggest(rate, axes);
            let (e, net) = r.network(rate, axes, 4).unwrap_or_else(|e| panic!("{rate} {axes}: {e}"));
            assert!(e.len() < 5000 && net.params.len() < 100_000, "{rate} {axes}: {} {}", e.len(), net.params.len());
        }
    }

    #[test]
    fn labels_can_be_numbers() {
        assert_eq!(["12", "12,5", "-3 kg", " 4 l/min"].map(number), [Some(12.0), Some(12.5), Some(-3.0), Some(4.0)]);
        assert_eq!(["wave", "", "inf", "12kg"].map(number), [None; 4]);
        let labels = ["1 kg".to_string(), "2.5 kg".into()];
        assert_eq!(unit(labels.iter()), "kg");
        assert_eq!(unit(["1 kg".to_string(), "2".into()].iter()), "");
    }

    #[test]
    fn layers_can_be_typed() {
        let text = "C16x3 P2 drop0.2 S24x5 avg D12";
        assert_eq!(write_layers(&read_layers(text).unwrap()), text);
        assert!(read_layers("D12 X3").unwrap_err().contains("\"X3\""));
        assert!(read_layers("ü").is_err());
    }

    #[test]
    fn windows_of_sound_fit_their_steps() {
        let r = Recipe { window_ms: 1003.0, stride_ms: 130.0, ..Recipe::suggest(16_000.0, 1) };
        let (input, stride) = r.input(16_000.0, 1).unwrap();
        assert_eq!((input.len - 512) % 320, 0);
        assert_eq!(stride % 320, 0);
    }
}
