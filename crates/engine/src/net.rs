//! Small neural networks: the layers, running them, and the way back for training.

use crate::math::{add_scaled, dot};
use crate::rng::Rng;
use serde::{Deserialize, Serialize};
use std::ops::Range;

/// A layer as the user picks it.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Layer {
    Dense { units: usize },
    /// Looks for short patterns over time.
    Conv { filters: usize, kernel: usize },
    /// The same with far fewer weights: first over time, then across channels.
    Separable { filters: usize, kernel: usize },
    /// Keeps the largest of every few steps.
    Pool { size: usize },
    /// One mean per channel, so that it no longer matters when something happened.
    Average,
    /// Switches off random units while training, against learning by heart.
    Dropout { rate: f32 },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    Dense,
    Conv { kernel: usize },
    Depthwise { kernel: usize },
    Pool { size: usize },
    Average,
    Dropout { rate: f32 },
}

/// Steps and channels.
pub type Shape = (usize, usize);

/// A layer with its place in the list of all weights.
#[derive(Clone, Debug)]
pub struct Op {
    pub kind: Kind,
    pub input: Shape,
    pub output: Shape,
    pub relu: bool,
    pub weights: Range<usize>,
    pub bias: Range<usize>,
}

#[derive(Clone, Debug)]
pub struct Net {
    pub input: Shape,
    pub outputs: usize,
    pub ops: Vec<Op>,
    pub params: Vec<f32>,
}

fn size((steps, channels): Shape) -> usize {
    steps * channels
}

impl Op {
    pub fn inputs(&self) -> usize {
        size(self.input)
    }

    pub fn outputs(&self) -> usize {
        size(self.output)
    }

    pub fn has_weights(&self) -> bool {
        !self.weights.is_empty()
    }

    /// Multiplications for one run.
    pub fn work(&self) -> usize {
        match self.kind {
            Kind::Dense => self.inputs() * self.outputs(),
            Kind::Conv { kernel } => self.input.0 * self.output.1 * kernel * self.input.1,
            Kind::Depthwise { kernel } => self.input.0 * self.input.1 * kernel,
            _ => 0,
        }
    }
}

/// The part of the kernel that lies inside the signal at step `t`: first step of the signal,
/// first step of the kernel, and how many.
pub fn overlap(t: usize, steps: usize, kernel: usize) -> (usize, usize, usize) {
    let before = (kernel - 1) / 2;
    let from = t.saturating_sub(before);
    let skipped = before.saturating_sub(t);
    let to = (t + kernel - before).min(steps);
    (from, skipped, to - from)
}

impl Net {
    /// Builds the layers and adds the last one, which has one output per class.
    pub fn new(input: Shape, layers: &[Layer], outputs: usize, seed: u64) -> Result<Self, String> {
        let mut net = Self { input, outputs, ops: Vec::new(), params: Vec::new() };
        let mut shape = input;
        for layer in layers {
            shape = match *layer {
                Layer::Dense { units } => {
                    at_least_one(units, "units")?;
                    net.push(Kind::Dense, shape, (1, units), true)
                }
                Layer::Conv { filters, kernel } => {
                    at_least_one(filters, "filters")?;
                    at_least_one(kernel, "steps in a filter")?;
                    let kernel = kernel.min(shape.0);
                    net.push(Kind::Conv { kernel }, shape, (shape.0, filters), true)
                }
                Layer::Separable { filters, kernel } => {
                    at_least_one(filters, "filters")?;
                    at_least_one(kernel, "steps in a filter")?;
                    let kernel = kernel.min(shape.0);
                    net.push(Kind::Depthwise { kernel }, shape, shape, false);
                    net.push(Kind::Conv { kernel: 1 }, shape, (shape.0, filters), true)
                }
                Layer::Pool { size } => {
                    if size < 2 || size > shape.0 {
                        return Err(format!(
                            "A pooling layer takes {size} steps together, but only {} are left there. Remove it, or feed in more steps.",
                            shape.0
                        ));
                    }
                    net.push(Kind::Pool { size }, shape, (shape.0 / size, shape.1), false)
                }
                Layer::Average => net.push(Kind::Average, shape, (1, shape.1), false),
                Layer::Dropout { rate } => {
                    if !(0.0..=0.9).contains(&rate) {
                        return Err("Dropout has to lie between 0 and 90 %.".into());
                    }
                    net.push(Kind::Dropout { rate }, shape, shape, false)
                }
            };
        }
        net.push(Kind::Dense, shape, (1, outputs), false);
        net.start(seed);
        Ok(net)
    }

    fn push(&mut self, kind: Kind, input: Shape, output: Shape, relu: bool) -> Shape {
        let (weights, bias) = match kind {
            Kind::Dense => (size(input) * size(output), size(output)),
            Kind::Conv { kernel } => (output.1 * kernel * input.1, output.1),
            Kind::Depthwise { kernel } => (kernel * input.1, input.1),
            _ => (0, 0),
        };
        let at = self.params.len();
        self.params.resize(at + weights + bias, 0.0);
        self.ops.push(Op {
            kind,
            input,
            output,
            relu,
            weights: at..at + weights,
            bias: at + weights..at + weights + bias,
        });
        output
    }

    /// Random weights in the size that keeps signals from growing or fading away (He et al.).
    fn start(&mut self, seed: u64) {
        let mut rng = Rng::new(seed);
        for op in &self.ops {
            let inputs = match op.kind {
                Kind::Dense => op.inputs(),
                Kind::Conv { kernel } => kernel * op.input.1,
                Kind::Depthwise { kernel } => kernel,
                _ => continue,
            };
            let gain = if op.relu { 2.0 } else { 1.0 };
            let deviation = (gain / inputs as f32).sqrt();
            for w in &mut self.params[op.weights.clone()] {
                *w = rng.normal() * deviation;
            }
        }
    }

    pub fn inputs(&self) -> usize {
        size(self.input)
    }

    pub fn work(&self) -> usize {
        self.ops.iter().map(Op::work).sum()
    }

    pub fn memory(&self) -> Memory {
        Memory {
            values: std::iter::once(vec![0.0; self.inputs()])
                .chain(self.ops.iter().map(|op| vec![0.0; op.outputs()]))
                .collect(),
            slopes: std::iter::once(vec![0.0; self.inputs()])
                .chain(self.ops.iter().map(|op| vec![0.0; op.outputs()]))
                .collect(),
            masks: self
                .ops
                .iter()
                .map(|op| match op.kind {
                    Kind::Dropout { .. } => vec![1.0; op.outputs()],
                    _ => Vec::new(),
                })
                .collect(),
        }
    }

    /// Runs the network. The result is in the last of the values, before softmax. With a random
    /// generator it runs as in training, with dropout.
    pub fn forward<'m>(&self, input: &[f32], memory: &'m mut Memory, mut training: Option<&mut Rng>) -> &'m [f32] {
        memory.values[0].copy_from_slice(input);
        for (i, op) in self.ops.iter().enumerate() {
            let (done, rest) = memory.values.split_at_mut(i + 1);
            let (x, y) = (&done[i][..], &mut rest[0][..]);
            let (w, b) = (&self.params[op.weights.clone()], &self.params[op.bias.clone()]);
            let (steps, channels) = op.input;
            match op.kind {
                Kind::Dense => {
                    for ((y, w), b) in y.iter_mut().zip(w.chunks_exact(x.len())).zip(b) {
                        *y = dot(w, x) + b;
                    }
                }
                Kind::Conv { kernel } => {
                    let filters = op.output.1;
                    for t in 0..steps {
                        let (from, skip, count) = overlap(t, steps, kernel);
                        let x = &x[from * channels..(from + count) * channels];
                        for f in 0..filters {
                            let w = &w[(f * kernel + skip) * channels..][..count * channels];
                            y[t * filters + f] = dot(w, x) + b[f];
                        }
                    }
                }
                Kind::Depthwise { kernel } => {
                    for t in 0..steps {
                        let (from, skip, count) = overlap(t, steps, kernel);
                        let y = &mut y[t * channels..][..channels];
                        y.copy_from_slice(b);
                        for k in 0..count {
                            let x = &x[(from + k) * channels..][..channels];
                            let w = &w[(skip + k) * channels..][..channels];
                            for ((y, w), x) in y.iter_mut().zip(w).zip(x) {
                                *y += w * x;
                            }
                        }
                    }
                }
                Kind::Pool { size } => {
                    for (t, y) in y.chunks_exact_mut(channels).enumerate() {
                        y.copy_from_slice(&x[t * size * channels..][..channels]);
                        for k in 1..size {
                            for (y, x) in y.iter_mut().zip(&x[(t * size + k) * channels..]) {
                                *y = y.max(*x);
                            }
                        }
                    }
                }
                Kind::Average => {
                    y.fill(0.0);
                    for x in x.chunks_exact(channels) {
                        add_scaled(y, 1.0 / steps as f32, x);
                    }
                }
                Kind::Dropout { rate } => {
                    y.copy_from_slice(x);
                    if let Some(rng) = training.as_deref_mut() {
                        for (y, m) in y.iter_mut().zip(&mut memory.masks[i]) {
                            *m = if rng.unit() < rate { 0.0 } else { 1.0 / (1.0 - rate) };
                            *y *= *m;
                        }
                    }
                }
            }
            if op.relu {
                for y in y.iter_mut() {
                    *y = y.max(0.0);
                }
            }
        }
        &memory.values[self.ops.len()]
    }

    /// Goes back from the slope of the error at the output and adds up the slope of every weight.
    /// Has to follow a [`Net::forward`] with a random generator.
    pub fn backward(&self, slope: &[f32], memory: &mut Memory, sums: &mut [f32]) {
        memory.slopes[self.ops.len()].copy_from_slice(slope);
        for (i, op) in self.ops.iter().enumerate().rev() {
            let (before, after) = memory.slopes.split_at_mut(i + 1);
            let (dx, dy) = (&mut before[i][..], &mut after[0][..]);
            let (x, y) = (&memory.values[i][..], &memory.values[i + 1][..]);
            if op.relu {
                for (d, y) in dy.iter_mut().zip(y) {
                    if *y <= 0.0 {
                        *d = 0.0;
                    }
                }
            }
            dx.fill(0.0);
            let w = &self.params[op.weights.clone()];
            let at = op.weights.start;
            let bias = op.bias.start;
            let (steps, channels) = op.input;
            // The slope of the input data itself is of no use.
            let first = i == 0;
            match op.kind {
                Kind::Dense => {
                    let n = x.len();
                    for (u, &d) in dy.iter().enumerate().filter(|(_, d)| **d != 0.0) {
                        add_scaled(&mut sums[at + u * n..][..n], d, x);
                        sums[bias + u] += d;
                        if !first {
                            add_scaled(dx, d, &w[u * n..][..n]);
                        }
                    }
                }
                Kind::Conv { kernel } => {
                    let filters = op.output.1;
                    for t in 0..steps {
                        let (from, skip, count) = overlap(t, steps, kernel);
                        let span = from * channels..(from + count) * channels;
                        for f in 0..filters {
                            let d = dy[t * filters + f];
                            if d == 0.0 {
                                continue;
                            }
                            let place = (f * kernel + skip) * channels;
                            add_scaled(&mut sums[at + place..][..count * channels], d, &x[span.clone()]);
                            sums[bias + f] += d;
                            if !first {
                                add_scaled(&mut dx[span.clone()], d, &w[place..][..count * channels]);
                            }
                        }
                    }
                }
                Kind::Depthwise { kernel } => {
                    for t in 0..steps {
                        let (from, skip, count) = overlap(t, steps, kernel);
                        for c in 0..channels {
                            let d = dy[t * channels + c];
                            sums[bias + c] += d;
                            for k in 0..count {
                                let (xi, wi) = ((from + k) * channels + c, (skip + k) * channels + c);
                                sums[at + wi] += d * x[xi];
                                dx[xi] += d * w[wi];
                            }
                        }
                    }
                }
                Kind::Pool { size } => {
                    for t in 0..op.output.0 {
                        for c in 0..channels {
                            let top = y[t * channels + c];
                            let from = (0..size)
                                .map(|k| (t * size + k) * channels + c)
                                .find(|&i| x[i] == top)
                                .unwrap_or(t * size * channels + c);
                            dx[from] += dy[t * channels + c];
                        }
                    }
                }
                Kind::Average => {
                    for dx in dx.chunks_exact_mut(channels) {
                        add_scaled(dx, 1.0 / steps as f32, dy);
                    }
                }
                Kind::Dropout { .. } => {
                    for ((dx, dy), m) in dx.iter_mut().zip(dy.iter()).zip(&memory.masks[i]) {
                        *dx = dy * m;
                    }
                }
            }
        }
    }
}

fn at_least_one(n: usize, what: &str) -> Result<(), String> {
    if n == 0 { Err(format!("A layer has no {what}.")) } else { Ok(()) }
}

/// What a network needs while it runs.
#[derive(Clone, Debug)]
pub struct Memory {
    pub values: Vec<Vec<f32>>,
    slopes: Vec<Vec<f32>>,
    masks: Vec<Vec<f32>>,
}

#[cfg(test)]
mod tests {
    use super::*;

    const EVERY_LAYER: [Layer; 8] = [
        Layer::Conv { filters: 5, kernel: 3 },
        Layer::Pool { size: 2 },
        Layer::Separable { filters: 6, kernel: 4 },
        Layer::Conv { filters: 4, kernel: 2 },
        Layer::Dropout { rate: 0.2 },
        Layer::Average,
        Layer::Dense { units: 7 },
        Layer::Dropout { rate: 0.0 },
    ];

    /// The slopes have to match what happens when a weight is really moved a little.
    #[test]
    fn slopes_match_small_steps() {
        for layers in [&EVERY_LAYER[..], &[Layer::Separable { filters: 3, kernel: 3 }, Layer::Dense { units: 4 }]] {
            let mut net = Net::new((12, 3), layers, 3, 5).unwrap();
            let mut rng = Rng::new(11);
            let x: Vec<f32> = (0..36).map(|_| rng.normal()).collect();
            let pull = [0.7, -1.1, 0.4];
            let mut memory = net.memory();
            let error = |net: &Net, memory: &mut Memory| -> f32 {
                // The same generator every time, so that dropout hits the same units.
                dot(net.forward(&x, memory, Some(&mut Rng::new(3))), &pull)
            };
            error(&net, &mut memory);
            let mut sums = vec![0.0; net.params.len()];
            net.backward(&pull, &mut memory, &mut sums);
            let (mut checked, mut wrong) = (0, 0);
            for i in 0..net.params.len() {
                let old = net.params[i];
                let step = 2e-3;
                net.params[i] = old + step;
                let up = error(&net, &mut memory);
                net.params[i] = old - step;
                let down = error(&net, &mut memory);
                net.params[i] = old;
                let real = (up - down) / (2.0 * step);
                checked += 1;
                if (real - sums[i]).abs() > 0.01 + 0.02 * real.abs() {
                    wrong += 1;
                }
            }
            // A step can cross the corner of a ReLU or change which value is the largest.
            assert!(wrong * 50 <= checked, "{wrong} of {checked} slopes are wrong");
        }
    }

    #[test]
    fn filters_reach_over_the_edges() {
        assert_eq!(overlap(0, 10, 3), (0, 1, 2));
        assert_eq!(overlap(5, 10, 3), (4, 0, 3));
        assert_eq!(overlap(9, 10, 3), (8, 0, 2));
        assert_eq!(overlap(0, 10, 4), (0, 1, 3));
        assert_eq!(overlap(9, 10, 4), (8, 0, 2));
        assert_eq!(overlap(0, 1, 1), (0, 0, 1));
    }

    #[test]
    fn too_much_pooling_is_explained() {
        let layers = [Layer::Pool { size: 4 }, Layer::Pool { size: 4 }];
        let e = Net::new((8, 2), &layers, 2, 0).unwrap_err();
        assert!(e.contains("only 2 are left"), "{e}");
    }
}
