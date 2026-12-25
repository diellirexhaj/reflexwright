//! Teaches a network from examples.

use crate::math::softmax;
use crate::net::Net;
use crate::rng::Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Settings {
    /// Passes over all examples.
    pub epochs: usize,
    /// How far each step goes.
    pub rate: f32,
    pub batch: usize,
    /// Pulls weights towards zero, against learning by heart.
    pub decay: f32,
    /// Random noise on the features, in deviations, for the same reason.
    pub noise: f32,
    /// Counts rare classes more.
    pub balance: bool,
    /// Stops after this many passes without progress. 0 never stops early.
    pub patience: usize,
    pub seed: u64,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            epochs: 60,
            rate: 0.004,
            batch: 32,
            decay: 0.01,
            noise: 0.1,
            balance: true,
            patience: 15,
            seed: 1,
        }
    }
}

/// Examples that are ready for the network, one after the other.
#[derive(Clone, Debug, Default)]
pub struct Examples {
    pub features: Vec<f32>,
    pub classes: Vec<usize>,
    /// The number that each one stands for, if the network has to predict numbers. They should have
    /// a mean of 0 and a deviation of 1.
    pub values: Vec<f32>,
}

impl Examples {
    pub fn len(&self) -> usize {
        self.classes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.classes.is_empty()
    }

    pub fn width(&self) -> usize {
        self.features.len().checked_div(self.len()).unwrap_or(0)
    }

    pub fn get(&self, i: usize) -> &[f32] {
        let w = self.width();
        &self.features[i * w..][..w]
    }
}

/// How a pass over the examples went.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Epoch {
    pub loss: f32,
    /// Share of right answers. For numbers, the share of their variation that is explained.
    pub accuracy: f32,
    /// The same on examples that are held back from training.
    pub held_loss: f32,
    pub held_accuracy: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum End {
    Finished,
    NoMoreProgress,
    Stopped,
    /// The numbers grew without end. The step size is too large.
    Exploded,
}

/// Examples that one thread works on. Fixed, so that the result does not depend on how many
/// threads there are.
const SHARE: usize = 8;

/// Trains, and leaves the best weights on the examples that were held back.
pub fn train(
    net: &mut Net,
    examples: &Examples,
    held: &Examples,
    settings: &Settings,
    stop: &AtomicBool,
    mut progress: impl FnMut(Epoch),
) -> End {
    let n = examples.len();
    let count = net.outputs;
    let numbers = !examples.values.is_empty();
    let weights = if numbers { Vec::new() } else { class_weights(&examples.classes, count, settings.balance) };
    let mut rng = Rng::new(settings.seed);
    let mut order: Vec<usize> = (0..n).collect();
    let batch = settings.batch.clamp(1, n.max(1));
    let steps = (n.div_ceil(batch) * settings.epochs).max(1);
    let (mut first, mut second) = (vec![0.0f32; net.params.len()], vec![0.0f32; net.params.len()]);
    let shrinks = shrinking(net);
    let mut best = (f32::INFINITY, net.params.clone());
    let mut since = 0;
    let mut step = 0;

    for _ in 0..settings.epochs {
        rng.shuffle(&mut order);
        let (mut loss, mut right) = (0.0f64, 0.0f64);
        for picked in order.chunks(batch) {
            if stop.load(Ordering::Relaxed) {
                net.params = best.1;
                return End::Stopped;
            }
            let seed = rng.next();
            let shares: Vec<_> = picked
                .par_chunks(SHARE)
                .enumerate()
                .map(|(k, share)| {
                    let mut rng = Rng::new(seed ^ (k as u64).wrapping_mul(0x9e37_79b9));
                    let mut memory = net.memory();
                    let mut sums = vec![0.0f32; net.params.len()];
                    let (mut loss, mut right) = (0.0f64, 0.0f64);
                    let mut input = vec![0.0; examples.width()];
                    for &i in share {
                        input.copy_from_slice(examples.get(i));
                        if settings.noise > 0.0 {
                            for v in &mut input {
                                *v += rng.normal() * settings.noise;
                            }
                        }
                        if numbers {
                            let off = net.forward(&input, &mut memory, Some(&mut rng))[0] - examples.values[i];
                            loss += miss(off);
                            right += 1.0 - (off * off) as f64;
                            net.backward(&[off.clamp(-1.0, 1.0)], &mut memory, &mut sums);
                            continue;
                        }
                        let class = examples.classes[i];
                        let mut shares = net.forward(&input, &mut memory, Some(&mut rng)).to_vec();
                        right += (top(&shares) == class) as usize as f64;
                        softmax(&mut shares);
                        loss -= (shares[class].max(1e-12) as f64).ln() * weights[class] as f64;
                        shares[class] -= 1.0;
                        for s in &mut shares {
                            *s *= weights[class];
                        }
                        net.backward(&shares, &mut memory, &mut sums);
                    }
                    (loss, right, sums)
                })
                .collect();
            let mut sums = vec![0.0f32; net.params.len()];
            for (l, r, s) in &shares {
                loss += l;
                right += r;
                for (a, b) in sums.iter_mut().zip(s) {
                    *a += b;
                }
            }
            // Warm up, then slow down along a half cosine.
            step += 1;
            let warm = (steps / 20).clamp(1, 100);
            let rate = settings.rate
                * if step <= warm {
                    step as f32 / warm as f32
                } else {
                    let done = (step - warm) as f32 / (steps - warm).max(1) as f32;
                    0.02 + 0.98 * 0.5 * (1.0 + (std::f32::consts::PI * done).cos())
                };
            let (b1, b2) = (0.9f32, 0.999f32);
            let (c1, c2) = (1.0 - b1.powi(step as i32), 1.0 - b2.powi(step as i32));
            let share = 1.0 / picked.len() as f32;
            for (i, p) in net.params.iter_mut().enumerate() {
                let g = sums[i] * share;
                first[i] = b1 * first[i] + (1.0 - b1) * g;
                second[i] = b2 * second[i] + (1.0 - b2) * g * g;
                if shrinks[i] {
                    *p -= rate * settings.decay * *p;
                }
                *p -= rate * (first[i] / c1) / ((second[i] / c2).sqrt() + 1e-8);
            }
        }
        let (held_loss, held_accuracy) = if held.is_empty() {
            ((loss / n as f64) as f32, (right / n as f64) as f32)
        } else {
            measure(net, held)
        };
        let epoch = Epoch {
            loss: (loss / n as f64) as f32,
            accuracy: (right / n as f64) as f32,
            held_loss,
            held_accuracy,
        };
        if !epoch.loss.is_finite() || !held_loss.is_finite() {
            net.params = best.1;
            return End::Exploded;
        }
        progress(epoch);
        if held_loss < best.0 {
            best = (held_loss, net.params.clone());
            since = 0;
        } else {
            since += 1;
            if settings.patience > 0 && since >= settings.patience {
                net.params = best.1;
                return End::NoMoreProgress;
            }
        }
    }
    net.params = best.1;
    End::Finished
}

/// How bad a wrong number is: with the square of a small mistake, and evenly for a large one, so
/// that a few wild examples do not decide everything.
fn miss(off: f32) -> f64 {
    let off = off.abs() as f64;
    if off < 1.0 { 0.5 * off * off } else { off - 0.5 }
}

/// Weights shrink, biases do not.
fn shrinking(net: &Net) -> Vec<bool> {
    let mut out = vec![false; net.params.len()];
    for op in &net.ops {
        out[op.weights.clone()].fill(true);
    }
    out
}

fn class_weights(classes: &[usize], count: usize, balance: bool) -> Vec<f32> {
    let mut seen = vec![0usize; count];
    for &c in classes {
        seen[c] += 1;
    }
    let used = seen.iter().filter(|&&c| c > 0).count().max(1);
    seen.iter()
        .map(|&c| if balance && c > 0 { classes.len() as f32 / (used * c) as f32 } else { 1.0 })
        .collect()
}

/// Place of the largest number.
pub fn top(values: &[f32]) -> usize {
    let mut best = 0;
    for (i, v) in values.iter().enumerate() {
        if *v > values[best] {
            best = i;
        }
    }
    best
}

/// Shares of every class for every example, or its number.
pub fn predict(net: &Net, examples: &Examples) -> Vec<Vec<f32>> {
    (0..examples.len())
        .into_par_iter()
        .map_init(
            || net.memory(),
            |memory, i| {
                let mut out = net.forward(examples.get(i), memory, None).to_vec();
                if examples.values.is_empty() {
                    softmax(&mut out);
                }
                out
            },
        )
        .collect()
}

fn measure(net: &Net, examples: &Examples) -> (f32, f32) {
    let shares = predict(net, examples);
    let n = examples.len() as f64;
    if !examples.values.is_empty() {
        let off: Vec<f32> = shares.iter().zip(&examples.values).map(|(s, v)| s[0] - v).collect();
        let loss: f64 = off.iter().map(|o| miss(*o)).sum();
        let wrong: f64 = off.iter().map(|o| (o * o) as f64).sum();
        return ((loss / n) as f32, (1.0 - wrong / n) as f32);
    }
    let (mut loss, mut right) = (0.0f64, 0);
    for (s, &c) in shares.iter().zip(&examples.classes) {
        loss -= (s[c].max(1e-12) as f64).ln();
        right += (top(s) == c) as usize;
    }
    ((loss / n) as f32, (right as f64 / n) as f32)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::net::Layer;

    /// Three classes that no straight line can tell apart: rings around the middle.
    pub fn rings(n: usize, seed: u64) -> Examples {
        let mut rng = Rng::new(seed);
        let mut out = Examples::default();
        for i in 0..n {
            let class = i % 3;
            let a = rng.range(0.0, std::f32::consts::TAU);
            let r = 0.3 + class as f32 * 0.8 + rng.normal() * 0.08;
            out.features.extend([r * a.cos(), r * a.sin()]);
            out.classes.push(class);
        }
        out
    }

    /// A bump somewhere in the signal: up, down, or none.
    pub fn bumps(n: usize, seed: u64) -> Examples {
        let mut rng = Rng::new(seed);
        let mut out = Examples::default();
        for i in 0..n {
            let class = i % 3;
            let at = 4 + rng.below(24);
            let height = [0.0, 2.0, -2.0][class];
            for t in 0..32 {
                let d = t as f32 - at as f32;
                let v = height * (-d * d / 4.0).exp() + rng.normal() * 0.25;
                out.features.extend([v, rng.normal() * 0.25]);
            }
            out.classes.push(class);
        }
        out
    }

    fn accuracy(net: &Net, examples: &Examples) -> f32 {
        measure(net, examples).1
    }

    #[test]
    fn learns_rings() {
        let mut net = Net::new((1, 2), &[Layer::Dense { units: 24 }, Layer::Dense { units: 16 }], 3, 1).unwrap();
        let settings = Settings { noise: 0.02, ..Default::default() };
        let mut epochs = Vec::new();
        train(&mut net, &rings(900, 1), &rings(150, 2), &settings, &AtomicBool::new(false), |e| epochs.push(e));
        assert!(epochs.last().unwrap().loss < epochs[0].loss / 3.0);
        let a = accuracy(&net, &rings(600, 3));
        assert!(a > 0.97, "{a}");
    }

    #[test]
    fn finds_a_pattern_wherever_it_is() {
        let layers = [Layer::Conv { filters: 8, kernel: 5 }, Layer::Pool { size: 2 }, Layer::Separable { filters: 12, kernel: 3 }, Layer::Pool { size: 16 }, Layer::Dropout { rate: 0.1 }];
        let mut net = Net::new((32, 2), &layers, 3, 1).unwrap();
        train(&mut net, &bumps(900, 1), &bumps(150, 2), &Settings::default(), &AtomicBool::new(false), |_| {});
        let a = accuracy(&net, &bumps(600, 3));
        assert!(a > 0.95, "{a}");
    }

    #[test]
    fn the_same_seed_gives_the_same_network() {
        let run = || {
            let mut net = Net::new((1, 2), &[Layer::Dense { units: 8 }, Layer::Dropout { rate: 0.2 }], 3, 1).unwrap();
            let settings = Settings { epochs: 4, ..Default::default() };
            train(&mut net, &rings(300, 1), &rings(60, 2), &settings, &AtomicBool::new(false), |_| {});
            net.params
        };
        assert_eq!(run(), run());
    }

    #[test]
    fn stops_when_asked_and_when_nothing_gets_better() {
        let mut net = Net::new((1, 2), &[], 3, 1).unwrap();
        let end = train(&mut net, &rings(300, 1), &rings(60, 2), &Settings::default(), &AtomicBool::new(true), |_| {});
        assert_eq!(end, End::Stopped);
        let settings = Settings { epochs: 5000, patience: 5, ..Default::default() };
        let end = train(&mut net, &rings(300, 1), &rings(60, 2), &settings, &AtomicBool::new(false), |_| {});
        assert_eq!(end, End::NoMoreProgress);
    }

    #[test]
    fn learns_a_number() {
        // The radius, from two places on a ring.
        let radii = |n: usize, seed: u64| {
            let mut rng = Rng::new(seed);
            let mut out = Examples::default();
            for _ in 0..n {
                let (a, r) = (rng.range(0.0, std::f32::consts::TAU), rng.range(0.0, 2.0));
                out.features.extend([r * a.cos(), r * a.sin()]);
                out.classes.push(0);
                out.values.push((r - 1.0) / 0.577);
            }
            out
        };
        let mut net = Net::new((1, 2), &[Layer::Dense { units: 24 }, Layer::Dense { units: 16 }], 1, 1).unwrap();
        let settings = Settings { noise: 0.0, epochs: 120, ..Default::default() };
        train(&mut net, &radii(900, 1), &radii(150, 2), &settings, &AtomicBool::new(false), |_| {});
        let explained = measure(&net, &radii(600, 3)).1;
        assert!(explained > 0.98, "{explained}");
    }

    #[test]
    fn rare_classes_count_more() {
        assert_eq!(class_weights(&[0, 0, 0, 1], 3, true), [4.0 / 6.0, 2.0, 1.0]);
        assert_eq!(class_weights(&[0, 0, 0, 1], 2, false), [1.0, 1.0]);
    }
}
