//! Notices what was never seen in training.
//!
//! A network always answers with one of its classes, also to something completely new. This keeps
//! the middle and the outline of the places where the training examples lie. Whatever lies far
//! away from all of them is unusual.
//!
//! An outline is round, or it has a shape of its own. Round ones need little memory. With a shape
//! (a mixture of normal distributions) it also notices when every single feature looks usual, but
//! two of them no longer fit together.

use crate::features::Scaler;
use crate::rng::Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Anomaly {
    /// Middle of every group, one after the other.
    pub centres: Vec<f32>,
    /// One over the distance within which nearly all examples of a group lie.
    pub reach: Vec<f32>,
    /// Channels of a window. Compared is the mean of each over the window.
    pub channels: usize,
    /// The channels that are compared. Empty means all of them.
    #[serde(default)]
    pub used: Vec<usize>,
    /// For groups with a shape: the lower triangle, row by row, of the matrix that makes the group
    /// round. Empty for round groups.
    #[serde(default)]
    pub shapes: Vec<f32>,
}

/// How the outline is drawn.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Outline {
    pub groups: usize,
    pub shaped: bool,
    /// Channels to compare. Empty means all of them.
    pub used: Vec<usize>,
}

/// Share of the training examples that count as usual.
const USUAL: f32 = 0.98;

/// Most channels for groups with a shape: the matrix grows with the square.
pub const SHAPED: usize = 48;

/// Mean of the used channels over the steps of a window, in deviations. Unlike for the network
/// nothing is cut off, because what is far out is just what matters here.
pub fn summary(features: &[f32], scaler: &Scaler, used: &[usize], out: &mut [f32]) {
    let channels = scaler.mean.len();
    let steps = features.len() / channels;
    for (k, out) in out.iter_mut().enumerate() {
        let c = if used.is_empty() { k } else { used[k] };
        let mut sum = 0.0;
        for t in 0..steps {
            sum += features[t * channels + c];
        }
        *out = (sum / steps as f32 - scaler.mean[c]) * scaler.scale[c];
    }
}

/// The summaries of many windows, one after the other in `features`.
pub fn summaries(features: &[f32], width: usize, scaler: &Scaler, used: &[usize]) -> Vec<Vec<f32>> {
    let count = if used.is_empty() { scaler.mean.len() } else { used.len() };
    features
        .chunks_exact(width)
        .map(|f| {
            let mut p = vec![0.0; count];
            summary(f, scaler, used, &mut p);
            p
        })
        .collect()
}

fn distance(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0;
    for (a, b) in a.iter().zip(b) {
        let d = a - b;
        sum += d * d;
    }
    sum
}

/// Numbers in the lower triangle of a matrix.
pub fn triangle(n: usize) -> usize {
    n * (n + 1) / 2
}

/// The place below which a share of the values lies.
fn quantile(values: &mut [f32], share: f32) -> f32 {
    values.sort_by(f32::total_cmp);
    values.get(((values.len() as f32 * share) as usize).min(values.len().saturating_sub(1))).copied().unwrap_or(0.0)
}

fn closest(centres: &[Vec<f32>], p: &[f32]) -> (usize, f32) {
    (0..centres.len()).map(|c| (c, distance(p, &centres[c]))).min_by(|a, b| a.1.total_cmp(&b.1)).unwrap_or((0, 0.0))
}

/// Middles of round groups (k-means++).
fn middles(points: &[Vec<f32>], groups: usize, rng: &mut Rng) -> Vec<Vec<f32>> {
    let (n, width) = (points.len(), points[0].len());
    // Start with examples that are far from each other.
    let mut centres = vec![points[rng.below(n)].clone()];
    let mut nearest: Vec<f32> = points.iter().map(|p| distance(p, &centres[0])).collect();
    while centres.len() < groups {
        let mut left = rng.unit() * nearest.iter().sum::<f32>();
        let pick = nearest.iter().position(|d| {
            left -= d;
            left <= 0.0
        });
        let new = points[pick.unwrap_or(n - 1)].clone();
        for (d, p) in nearest.iter_mut().zip(points) {
            *d = d.min(distance(p, &new));
        }
        centres.push(new);
    }
    for _ in 0..50 {
        let homes: Vec<usize> = points.par_iter().map(|p| closest(&centres, p).0).collect();
        let mut sums = vec![(vec![0.0f32; width], 0usize); groups];
        for (p, &h) in points.iter().zip(&homes) {
            sums[h].1 += 1;
            for (s, v) in sums[h].0.iter_mut().zip(p) {
                *s += v;
            }
        }
        let mut moved = 0.0f32;
        for (centre, (sum, count)) in centres.iter_mut().zip(sums) {
            if count > 0 {
                let new: Vec<f32> = sum.iter().map(|s| s / count as f32).collect();
                moved = moved.max(distance(centre, &new));
                *centre = new;
            }
        }
        if moved < 1e-8 {
            break;
        }
    }
    centres
}

/// One normal distribution of a mixture.
struct Bell {
    centre: Vec<f64>,
    /// The matrix that makes it round, its lower triangle.
    round: Vec<f64>,
    /// Logarithm of its share and its height.
    level: f64,
}

/// The inverse of the Cholesky factor of a covariance, and the logarithm of its determinant.
fn whiten(cov: &[f64], n: usize) -> Option<(Vec<f64>, f64)> {
    let at = |i: usize, j: usize| triangle(i) + j;
    let mut l = vec![0.0; triangle(n)];
    let mut log = 0.0;
    for i in 0..n {
        for j in 0..=i {
            let s: f64 = (0..j).map(|k| l[at(i, k)] * l[at(j, k)]).sum();
            let v = cov[at(i, j)] - s;
            if i == j {
                if v <= 0.0 || !v.is_finite() {
                    return None;
                }
                l[at(i, i)] = v.sqrt();
                log += v.ln();
            } else {
                l[at(i, j)] = v / l[at(j, j)];
            }
        }
    }
    let mut w = vec![0.0; triangle(n)];
    for j in 0..n {
        w[at(j, j)] = 1.0 / l[at(j, j)];
        for i in j + 1..n {
            let s: f64 = (j..i).map(|k| l[at(i, k)] * w[at(k, j)]).sum();
            w[at(i, j)] = -s / l[at(i, i)];
        }
    }
    Some((w, log))
}

impl Bell {
    fn new(points: &[Vec<f32>], weights: &[f64], all: usize) -> Option<Self> {
        let width = points[0].len();
        let n: f64 = weights.iter().sum::<f64>().max(1e-9);
        let mut centre = vec![0.0f64; width];
        for (p, w) in points.iter().zip(weights) {
            centre.iter_mut().zip(p).for_each(|(c, v)| *c += w * *v as f64 / n);
        }
        let mut cov = vec![0.0f64; triangle(width)];
        let mut d = vec![0.0; width];
        for (p, w) in points.iter().zip(weights).filter(|(_, w)| **w > 1e-9) {
            d.iter_mut().zip(p).zip(&centre).for_each(|((d, v), c)| *d = *v as f64 - c);
            let mut k = 0;
            for i in 0..width {
                for j in 0..=i {
                    cov[k] += w * d[i] * d[j] / n;
                    k += 1;
                }
            }
        }
        // Few examples say little about what belongs together, so doubt it more the fewer they are.
        let doubt = width as f64 / (n + width as f64);
        for i in 0..width {
            for j in 0..i {
                cov[triangle(i) + j] *= 1.0 - doubt;
            }
            cov[triangle(i) + i] += 0.0025;
        }
        let (round, log) = whiten(&cov, width)?;
        Some(Self { centre, round, level: (n / all as f64).max(1e-12).ln() - 0.5 * log })
    }

    /// Squared distance, as the shape of the group measures it.
    fn far(&self, p: &[f32]) -> f64 {
        let mut k = 0;
        let mut sum = 0.0;
        for i in 0..p.len() {
            let mut s = 0.0;
            for j in 0..=i {
                s += self.round[k] * (p[j] as f64 - self.centre[j]);
                k += 1;
            }
            sum += s * s;
        }
        sum
    }
}

/// Fits a mixture of normal distributions, starting from round groups.
fn mixture(points: &[Vec<f32>], centres: &[Vec<f32>]) -> Option<Vec<Bell>> {
    let n = points.len();
    let mut shares: Vec<Vec<f64>> = vec![vec![0.0; n]; centres.len()];
    for (i, p) in points.iter().enumerate() {
        shares[closest(centres, p).0][i] = 1.0;
    }
    let mut last = f64::MIN;
    loop {
        let bells: Option<Vec<Bell>> = shares.par_iter().map(|s| Bell::new(points, s, n)).collect();
        let bells = bells?;
        let rows: Vec<(Vec<f64>, f64)> = points
            .par_iter()
            .map(|p| {
                let logs: Vec<f64> = bells.iter().map(|b| b.level - 0.5 * b.far(p)).collect();
                let top = logs.iter().copied().fold(f64::MIN, f64::max);
                let sum: f64 = logs.iter().map(|l| (l - top).exp()).sum();
                (logs.iter().map(|l| (l - top).exp() / sum).collect(), top + sum.ln())
            })
            .collect();
        let fit = rows.iter().map(|r| r.1).sum::<f64>() / n as f64;
        if fit < last + 1e-4 {
            return Some(bells);
        }
        last = fit;
        for (i, (row, _)) in rows.iter().enumerate() {
            for (s, r) in shares.iter_mut().zip(row) {
                s[i] = *r;
            }
        }
    }
}

impl Anomaly {
    /// Channels that are compared.
    pub fn width(&self) -> usize {
        if self.used.is_empty() { self.channels } else { self.used.len() }
    }

    /// Draws the outline around `points`, which are summaries of windows.
    pub fn fit(points: &[Vec<f32>], channels: usize, outline: &Outline, seed: u64) -> Result<Self, String> {
        let n = points.len();
        let groups = outline.groups.clamp(1, 64).min(n / 4);
        if groups == 0 {
            return Err("Noticing unusual signals needs more examples.".into());
        }
        let used = outline.used.clone();
        let width = if used.is_empty() { channels } else { used.len() };
        if outline.shaped && width > SHAPED {
            return Err(format!("Groups with a shape can compare at most {SHAPED} features, but there are {width}. Choose some of them, or take round groups."));
        }
        let round = middles(points, groups, &mut Rng::new(seed));
        let mut out = if outline.shaped {
            let bells = mixture(points, &round).ok_or("The features do not allow groups with a shape. Take round ones.")?;
            Self {
                centres: bells.iter().flat_map(|b| b.centre.iter().map(|v| *v as f32)).collect(),
                shapes: bells.iter().flat_map(|b| b.round.iter().map(|v| *v as f32)).collect(),
                reach: vec![1.0; groups],
                channels,
                used,
            }
        } else {
            Self { centres: round.concat(), shapes: Vec::new(), reach: vec![1.0; groups], channels, used }
        };
        let mut spread = vec![Vec::new(); groups];
        for p in points {
            let (g, d) = out.nearest(p);
            spread[g].push(d);
        }
        let overall = quantile(&mut spread.concat(), USUAL);
        // A group of a few equal examples would call everything else unusual.
        out.reach = spread.iter_mut().map(|d| 1.0 / quantile(d, USUAL).max(0.5 * overall).max(1e-3)).collect();
        Ok(out)
    }

    /// Scores of usual windows that were not used for the outline show how far usual signals really
    /// go. The reach is made wider if they need it. Returns how much wider.
    pub fn widen(&mut self, scores: &[f32]) -> f32 {
        let wider = if scores.len() < 20 { 1.0 } else { quantile(&mut scores.to_vec(), USUAL).max(1.0) };
        self.reach.iter_mut().for_each(|r| *r /= wider);
        wider
    }

    /// The group that is nearest by its own measure, and how far away it is.
    pub fn nearest(&self, point: &[f32]) -> (usize, f32) {
        let width = point.len();
        let mut best = (0, f32::MAX);
        for (g, (centre, reach)) in self.centres.chunks_exact(width).zip(&self.reach).enumerate() {
            let far = if self.shapes.is_empty() {
                distance(point, centre)
            } else {
                let shape = &self.shapes[g * triangle(width)..];
                let (mut sum, mut k) = (0.0, 0);
                for i in 0..width {
                    let mut s = 0.0;
                    for j in 0..=i {
                        s += shape[k] * (point[j] - centre[j]);
                        k += 1;
                    }
                    sum += s * s;
                }
                sum
            };
            let score = far.sqrt() * reach;
            if score < best.1 {
                best = (g, score);
            }
        }
        best
    }

    /// Up to 1 is usual. 2 means twice as far away as nearly everything in training.
    /// `features` are the ones that are not scaled yet.
    pub fn score(&self, features: &[f32], scaler: &Scaler) -> f32 {
        let mut point = vec![0.0; self.width()];
        summary(features, scaler, &self.used, &mut point);
        self.far(&point)
    }

    /// The same for a summary.
    pub fn far(&self, point: &[f32]) -> f32 {
        self.nearest(point).1
    }
}

/// A border between usual and unusual scores. With examples of something unusual it is the one with
/// the fewest mistakes on both sides, otherwise a little above everything usual.
pub fn border(usual: &[f32], unusual: &[f32]) -> f32 {
    let mut usual: Vec<f32> = usual.iter().copied().filter(|v| v.is_finite()).collect();
    let mut unusual: Vec<f32> = unusual.iter().copied().filter(|v| v.is_finite()).collect();
    let top = quantile(&mut usual, 0.995);
    unusual.sort_by(f32::total_cmp);
    let safe = (top * 1.15).max(1.0);
    if unusual.is_empty() || usual.is_empty() {
        return safe;
    }
    let mistakes = |b: f32| {
        let wrong = usual.len() - usual.partition_point(|v| *v <= b);
        let missed = unusual.partition_point(|v| *v <= b);
        // A false alarm is worse, because usual is what it hears all day.
        3.0 * wrong as f32 / usual.len() as f32 + missed as f32 / unusual.len() as f32
    };
    let tries: Vec<(f32, f32)> = (0..=240).map(|i| 0.5 * 1.02f32.powi(i)).map(|b| (b, mistakes(b))).collect();
    let least = tries.iter().map(|t| t.1).fold(f32::MAX, f32::min);
    let good: Vec<f32> = tries.iter().filter(|t| t.1 <= least + 1e-6).map(|t| t.0).collect();
    // The middle of the range, as the ear of a score: by its logarithm.
    (good[0] * good[good.len() - 1]).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn two_places() -> Vec<Vec<f32>> {
        let mut rng = Rng::new(4);
        (0..400).map(|i| [[-4.0, 0.0], [4.0, 1.0]][i % 2].map(|c| c + rng.normal() * 0.3).to_vec()).collect()
    }

    fn outline(groups: usize, shaped: bool) -> Outline {
        Outline { groups, shaped, used: Vec::new() }
    }

    #[test]
    fn far_away_is_unusual_and_the_middle_of_a_group_is_not() {
        let points = two_places();
        for shaped in [false, true] {
            let a = Anomaly::fit(&points, 2, &outline(2, shaped), 1).unwrap();
            let usual = points.iter().filter(|p| a.far(p) <= 1.0).count();
            assert!(usual > 385, "{usual}");
            assert!(a.far(&[-4.0, 0.0]) < 0.3);
            assert!(a.far(&[0.0, 0.5]) > 3.0, "between the groups");
            assert!(a.far(&[4.0, 9.0]) > 3.0);
        }
    }

    #[test]
    fn a_shape_notices_what_no_longer_fits_together() {
        // Two features that rise and fall together. Both alone stay in their range.
        let mut rng = Rng::new(9);
        let points: Vec<Vec<f32>> = (0..400)
            .map(|_| {
                let v = rng.normal();
                vec![v, v + rng.normal() * 0.1, rng.normal()]
            })
            .collect();
        let fit = |shaped| Anomaly::fit(&points, 3, &outline(1, shaped), 1).unwrap();
        let broken = [1.0, -1.0, 0.0];
        assert!(fit(false).far(&broken) < 1.0);
        assert!(fit(true).far(&broken) > 3.0);
        assert!(fit(true).far(&[1.0, 1.0, 0.0]) < 1.0);
    }

    #[test]
    fn what_was_held_back_widens_the_reach() {
        let wide: Vec<Vec<f32>> = two_places().iter().map(|p| p.iter().map(|v| v * 1.5).collect()).collect();
        let mut a = Anomaly::fit(&two_places(), 2, &outline(2, true), 1).unwrap();
        let scores: Vec<f32> = wide.iter().map(|p| a.far(p)).collect();
        assert!(a.widen(&scores) > 1.0);
        let usual = wide.iter().filter(|p| a.far(p) <= 1.0).count();
        assert!((385..=399).contains(&usual), "{usual}");
    }

    #[test]
    fn the_border_lies_between_both() {
        let usual: Vec<f32> = (0..100).map(|i| i as f32 / 100.0).collect();
        assert!((1.1..1.2).contains(&border(&usual, &[])));
        let b = border(&usual, &[4.0, 5.0, 9.0]);
        assert!((1.5..3.0).contains(&b), "{b}");
        // Where they overlap, usual signals have the say.
        let b = border(&usual, &[0.1, 0.2, 3.0, 5.0]);
        assert!((1.0..3.0).contains(&b), "{b}");
    }

    #[test]
    fn a_window_is_reduced_to_means() {
        let scaler = Scaler { mean: vec![1.0, 5.0], scale: vec![1.0, 10.0] };
        let window = [1.0, 10.0, 3.0, 20.0];
        assert_eq!(summaries(&window, 4, &scaler, &[]), [[1.0, 100.0]], "nothing is cut off");
        assert_eq!(summaries(&window, 4, &scaler, &[1]), [[100.0]]);
        let a = Anomaly { centres: vec![90.0], reach: vec![0.1], channels: 2, used: vec![1], shapes: Vec::new() };
        assert_eq!(a.score(&window, &scaler), 1.0);
    }
}
