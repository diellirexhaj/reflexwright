//! The network in 8-bit whole numbers, a quarter of the size and much faster on a small chip.
//!
//! From here on there are only whole numbers, so every chip gets the same result as the computer,
//! down to the last bit.

use crate::math::softmax;
use crate::net::{Kind, Net, Op, Shape, overlap};
use crate::train::Examples;
use serde::{Deserialize, Serialize};

/// A real number `r` is stored as `r / scale + zero`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Range8 {
    pub scale: f32,
    pub zero: i32,
}

impl Range8 {
    /// Zero itself always has to be exact, otherwise empty edges would add up to something.
    fn covering(low: f32, high: f32) -> Self {
        let (low, high) = (low.min(0.0), high.max(0.0));
        let scale = ((high - low) / 255.0).max(1e-9);
        let zero = (-128.0 - low / scale).round().clamp(-128.0, 127.0) as i32;
        Self { scale, zero }
    }

    pub fn store(&self, r: f32) -> i8 {
        let v = r / self.scale;
        let rounded = if v >= 0.0 { (v + 0.5) as i32 } else { (v - 0.5) as i32 };
        (rounded + self.zero).clamp(-128, 127) as i8
    }

    pub fn read(&self, q: i8) -> f32 {
        (q as i32 - self.zero) as f32 * self.scale
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind8 {
    Dense,
    Conv { kernel: usize },
    Depthwise { kernel: usize },
    Pool { size: usize },
    Average,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Layer8 {
    pub kind: Kind8,
    pub input: Shape,
    pub output: Shape,
    pub weights: Vec<i8>,
    pub bias: Vec<i32>,
    /// The factor from sums to stored numbers of every output channel: `multiplier / 2^shift`.
    pub multiplier: Vec<i32>,
    pub shift: Vec<u8>,
    pub from: Range8,
    pub to: Range8,
    /// Lowest number that comes out: the zero of the range for layers that cut off below it.
    pub floor: i32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Net8 {
    pub input: Range8,
    pub output: Range8,
    pub layers: Vec<Layer8>,
}

/// `value * multiplier / 2^shift`, rounded to the nearest.
fn rescale(value: i32, multiplier: i32, shift: u8) -> i32 {
    ((value as i64 * multiplier as i64 + (1i64 << (shift - 1))) >> shift) as i32
}

/// Splits a factor into a whole number with 31 bits and a shift.
fn split(factor: f64) -> (i32, u8) {
    let mut shift = 0i32;
    let mut m = factor;
    if m <= 0.0 {
        return (0, 1);
    }
    while m < 0.5 {
        m *= 2.0;
        shift += 1;
    }
    while m >= 1.0 {
        m /= 2.0;
        shift -= 1;
    }
    let mut whole = (m * (1i64 << 31) as f64).round() as i64;
    let mut shift = 31 + shift;
    if whole == 1i64 << 31 {
        whole /= 2;
        shift -= 1;
    }
    // So small that nothing would be left of any sum.
    if shift > 62 { (0, 1) } else { (whole as i32, shift.max(1) as u8) }
}

impl Layer8 {
    pub fn inputs(&self) -> usize {
        self.input.0 * self.input.1
    }

    pub fn outputs(&self) -> usize {
        self.output.0 * self.output.1
    }

    /// Bytes of constants.
    pub fn size(&self) -> usize {
        self.weights.len() + 4 * self.bias.len() + 5 * self.multiplier.len()
    }

    fn run(&self, x: &[i8], y: &mut [i8]) {
        let (steps, channels) = self.input;
        let zero = self.from.zero;
        let finish = |sum: i32, c: usize| {
            (rescale(sum, self.multiplier[c], self.shift[c]) + self.to.zero).clamp(self.floor, 127) as i8
        };
        let sum = |w: &[i8], x: &[i8]| -> i32 {
            w.iter().zip(x).map(|(&w, &x)| w as i32 * (x as i32 - zero)).sum()
        };
        match self.kind {
            Kind8::Dense => {
                for (u, y) in y.iter_mut().enumerate() {
                    *y = finish(sum(&self.weights[u * x.len()..][..x.len()], x) + self.bias[u], u);
                }
            }
            Kind8::Conv { kernel } => {
                let filters = self.output.1;
                for t in 0..steps {
                    let (from, skip, count) = overlap(t, steps, kernel);
                    let x = &x[from * channels..][..count * channels];
                    for f in 0..filters {
                        let w = &self.weights[(f * kernel + skip) * channels..][..count * channels];
                        y[t * filters + f] = finish(sum(w, x) + self.bias[f], f);
                    }
                }
            }
            Kind8::Depthwise { kernel } => {
                for t in 0..steps {
                    let (from, skip, count) = overlap(t, steps, kernel);
                    for c in 0..channels {
                        let mut s = self.bias[c];
                        for k in 0..count {
                            s += self.weights[(skip + k) * channels + c] as i32
                                * (x[(from + k) * channels + c] as i32 - zero);
                        }
                        y[t * channels + c] = finish(s, c);
                    }
                }
            }
            Kind8::Pool { size } => {
                for t in 0..self.output.0 {
                    for c in 0..channels {
                        y[t * channels + c] = (0..size).map(|k| x[(t * size + k) * channels + c]).max().unwrap_or(0);
                    }
                }
            }
            Kind8::Average => {
                for (c, y) in y.iter_mut().enumerate() {
                    // Counted from the bottom, so that there are no negative numbers to round.
                    let s: i32 = (0..steps).map(|t| x[t * channels + c] as i32 + 128).sum();
                    let n = steps as i32;
                    *y = ((2 * s + n) / (2 * n) - 128) as i8;
                }
            }
        }
    }
}

impl Net8 {
    /// Converts a trained network. The examples show how large the numbers inside become.
    pub fn new(net: &Net, examples: &Examples) -> Result<Self, String> {
        if examples.is_empty() {
            return Err("Converting to 8 bits needs some training examples.".into());
        }
        let mut limits = vec![(0.0f32, 0.0f32); net.ops.len() + 1];
        let mut memory = net.memory();
        let every = examples.len().div_ceil(1000);
        for i in (0..examples.len()).step_by(every) {
            net.forward(examples.get(i), &mut memory, None);
            for (limit, values) in limits.iter_mut().zip(&memory.values) {
                for &v in values {
                    limit.0 = limit.0.min(v);
                    limit.1 = limit.1.max(v);
                }
            }
        }
        let range = |i: usize| Range8::covering(limits[i].0, limits[i].1);
        let input = range(0);
        let mut from = input;
        let mut layers = Vec::new();
        for (i, op) in net.ops.iter().enumerate() {
            let layer = match op.kind {
                Kind::Dropout { .. } => continue,
                Kind::Pool { size } => plain(op, Kind8::Pool { size }, from),
                Kind::Average => plain(op, Kind8::Average, from),
                Kind::Dense => weighted(net, op, Kind8::Dense, from, range(i + 1)),
                Kind::Conv { kernel } => weighted(net, op, Kind8::Conv { kernel }, from, range(i + 1)),
                Kind::Depthwise { kernel } => weighted(net, op, Kind8::Depthwise { kernel }, from, range(i + 1)),
            };
            from = layer.to;
            layers.push(layer);
        }
        Ok(Self { input, output: from, layers })
    }

    /// Bytes of memory for the numbers between the layers. Each layer reads from one end and
    /// writes to the other.
    pub fn memory(&self) -> usize {
        self.layers.iter().map(|l| l.inputs() + l.outputs()).max().unwrap_or(0)
    }

    pub fn size(&self) -> usize {
        self.layers.iter().map(Layer8::size).sum()
    }

    pub fn work(&self) -> usize {
        self.layers
            .iter()
            .map(|l| match l.kind {
                Kind8::Dense => l.inputs() * l.outputs(),
                Kind8::Conv { kernel } => l.outputs() * kernel * l.input.1,
                Kind8::Depthwise { kernel } => l.outputs() * kernel,
                _ => 0,
            })
            .sum()
    }

    /// Runs on scaled features and gives the share of every class.
    pub fn run(&self, features: &[f32]) -> Vec<f32> {
        let mut out = self.outputs(features);
        softmax(&mut out);
        out
    }

    /// What comes out of the last layer. Without any layer there is one class and nothing to decide.
    pub fn outputs(&self, features: &[f32]) -> Vec<f32> {
        if self.layers.is_empty() {
            return vec![0.0];
        }
        let mut x: Vec<i8> = features.iter().map(|&v| self.input.store(v)).collect();
        for layer in &self.layers {
            let mut y = vec![0; layer.outputs()];
            layer.run(&x, &mut y);
            x = y;
        }
        x.iter().map(|&q| self.output.read(q)).collect()
    }

    /// A network without layers, for models that only know what is usual.
    pub fn none() -> Self {
        let range = Range8 { scale: 1.0, zero: 0 };
        Self { input: range, output: range, layers: Vec::new() }
    }

    pub fn predict(&self, examples: &Examples) -> Vec<Vec<f32>> {
        use rayon::prelude::*;
        let numbers = !examples.values.is_empty();
        (0..examples.len()).into_par_iter().map(|i| if numbers { self.outputs(examples.get(i)) } else { self.run(examples.get(i)) }).collect()
    }
}

fn plain(op: &Op, kind: Kind8, range: Range8) -> Layer8 {
    Layer8 {
        kind,
        input: op.input,
        output: op.output,
        weights: Vec::new(),
        bias: Vec::new(),
        multiplier: Vec::new(),
        shift: Vec::new(),
        from: range,
        to: range,
        floor: -128,
    }
}

fn weighted(net: &Net, op: &Op, kind: Kind8, from: Range8, to: Range8) -> Layer8 {
    let (w, b) = (&net.params[op.weights.clone()], &net.params[op.bias.clone()]);
    let outputs = b.len();
    // Which output channel a weight belongs to.
    let owner = |i: usize| match kind {
        Kind8::Depthwise { .. } => i % outputs,
        _ => i / (w.len() / outputs),
    };
    let mut largest = vec![0.0f32; outputs];
    for (i, w) in w.iter().enumerate() {
        let o = owner(i);
        largest[o] = largest[o].max(w.abs());
    }
    let mut scales: Vec<f32> = largest.iter().map(|m| m.max(1e-9) / 127.0).collect();
    // A channel with tiny weights and a large bias must not overflow.
    for (s, b) in scales.iter_mut().zip(b) {
        *s = s.max(b.abs() / from.scale / (1 << 29) as f32);
    }
    let weights = w
        .iter()
        .enumerate()
        .map(|(i, w)| (w / scales[owner(i)]).round().clamp(-127.0, 127.0) as i8)
        .collect();
    let bias = b.iter().zip(&scales).map(|(b, s)| (*b as f64 / (from.scale as f64 * *s as f64)).round() as i32).collect();
    let (multiplier, shift) = scales
        .iter()
        .map(|s| split(from.scale as f64 * *s as f64 / to.scale as f64))
        .unzip();
    Layer8 {
        kind,
        input: op.input,
        output: op.output,
        weights,
        bias,
        multiplier,
        shift,
        from,
        to,
        floor: if op.relu { to.zero } else { -128 },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::net::Layer;
    use crate::train::tests::{bumps, rings};
    use crate::train::{Settings, predict, top, train};
    use std::sync::atomic::AtomicBool;

    #[test]
    fn factors_survive_the_split() {
        for factor in [1e-9, 0.0001, 0.3, 0.5, 0.999_999_999_9, 1.0, 1.7, 90.0] {
            let (m, s) = split(factor);
            let back = m as f64 / 2f64.powi(s as i32);
            assert!((back / factor - 1.0).abs() < 1e-6, "{factor} {back}");
        }
        assert_eq!(rescale(1000, split(0.01).0, split(0.01).1), 10);
        assert_eq!(rescale(-1000, split(0.01).0, split(0.01).1), -10);
    }

    #[test]
    fn eight_bits_answer_like_the_full_network() {
        let layers = [Layer::Conv { filters: 8, kernel: 5 }, Layer::Pool { size: 2 }, Layer::Separable { filters: 12, kernel: 3 }, Layer::Average, Layer::Dense { units: 10 }];
        let bumps_net = Net::new((32, 2), &layers, 3, 1).unwrap();
        let rings_net = Net::new((1, 2), &[Layer::Dense { units: 24 }, Layer::Dense { units: 16 }], 3, 1).unwrap();
        for (mut net, data) in [(bumps_net, bumps as fn(usize, u64) -> Examples), (rings_net, rings)] {
            train(&mut net, &data(900, 1), &data(150, 2), &Settings::default(), &AtomicBool::new(false), |_| {});
            let small = Net8::new(&net, &data(900, 1)).unwrap();
            let fresh = data(900, 9);
            let (a, b) = (predict(&net, &fresh), small.predict(&fresh));
            let same = a.iter().zip(&b).filter(|(a, b)| top(a) == top(b)).count();
            assert!(same >= 882, "only {same} of 900 answers are the same");
        }
    }

    #[test]
    fn stored_numbers_come_back() {
        let r = Range8::covering(-1.0, 3.0);
        for v in [-1.0, -0.5, 0.0, 0.3, 2.99] {
            assert!((r.read(r.store(v)) - v).abs() <= r.scale);
        }
        assert_eq!(r.read(r.store(0.0)), 0.0);
        assert_eq!(r.store(100.0), 127);
    }
}
