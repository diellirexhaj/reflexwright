//! A map of all windows: those that look alike to the network lie close together.

use rayon::prelude::*;
use reflexwright_engine::rng::Rng;

/// The three directions in which the examples differ most. `points` holds rows of `width` numbers.
pub fn directions(points: &[f32], width: usize) -> Vec<[f32; 3]> {
    let n = points.len() / width.max(1);
    if n == 0 {
        return Vec::new();
    }
    let mut mean = vec![0.0f32; width];
    for p in points.chunks_exact(width) {
        for (m, v) in mean.iter_mut().zip(p) {
            *m += v / n as f32;
        }
    }
    let centred: Vec<f32> = points.chunks_exact(width).flat_map(|p| p.iter().zip(&mean).map(|(v, m)| v - m)).collect();
    let mut rng = Rng::new(1);
    let mut axes: Vec<Vec<f32>> = Vec::new();
    for _ in 0..3.min(width) {
        let mut axis: Vec<f32> = (0..width).map(|_| rng.normal()).collect();
        for _ in 0..60 {
            // One round of multiplying with the covariance matrix, without writing it down.
            let mut next = centred
                .par_chunks(width * 256)
                .map(|rows| {
                    let mut sum = vec![0.0f32; width];
                    for p in rows.chunks_exact(width) {
                        let along: f32 = p.iter().zip(&axis).map(|(a, b)| a * b).sum();
                        for (s, v) in sum.iter_mut().zip(p) {
                            *s += along * v;
                        }
                    }
                    sum
                })
                .reduce(|| vec![0.0; width], |a, b| a.iter().zip(&b).map(|(a, b)| a + b).collect());
            for old in &axes {
                let along: f32 = next.iter().zip(old).map(|(a, b)| a * b).sum();
                for (n, o) in next.iter_mut().zip(old) {
                    *n -= along * o;
                }
            }
            let length = next.iter().map(|v| v * v).sum::<f32>().sqrt();
            if length < 1e-9 {
                break;
            }
            axis = next.into_iter().map(|v| v / length).collect();
        }
        axes.push(axis);
    }
    fit(centred
        .chunks_exact(width)
        .map(|p| std::array::from_fn(|a| axes.get(a).map_or(0.0, |axis| p.iter().zip(axis).map(|(a, b)| a * b).sum())))
        .collect())
}

/// Brings a cloud to a radius of about one around the middle.
fn fit(mut cloud: Vec<[f32; 3]>) -> Vec<[f32; 3]> {
    let n = cloud.len().max(1) as f32;
    let mean: [f32; 3] = std::array::from_fn(|a| cloud.iter().map(|p| p[a]).sum::<f32>() / n);
    let mut far: Vec<f32> = cloud.iter().map(|p| (0..3).map(|a| (p[a] - mean[a]).powi(2)).sum::<f32>().sqrt()).collect();
    far.sort_by(f32::total_cmp);
    let size = far.get(far.len() * 98 / 100).copied().unwrap_or(1.0).max(1e-9);
    for p in &mut cloud {
        for a in 0..3 {
            p[a] = (p[a] - mean[a]) / size;
        }
    }
    cloud
}

/// Keeps neighbours together (t-SNE by van der Maaten and Hinton), which shows groups that no flat
/// view can separate. Takes the square of the number of points, so do not give it more than about
/// two thousand.
pub fn neighbours(points: &[f32], width: usize) -> Vec<[f32; 3]> {
    let n = points.len() / width.max(1);
    if n < 12 {
        return directions(points, width);
    }
    let row = |i: usize| &points[i * width..][..width];
    let perplexity = 30f32.min((n - 1) as f32 / 3.0);
    // How likely each point would pick each other one as its neighbour.
    let mut near: Vec<f32> = (0..n)
        .into_par_iter()
        .flat_map_iter(|i| {
            let d: Vec<f32> = (0..n).map(|j| row(i).iter().zip(row(j)).map(|(a, b)| (a - b) * (a - b)).sum()).collect();
            let (mut low, mut high, mut beta) = (0.0f32, f32::INFINITY, 1.0 / (d.iter().sum::<f32>() / n as f32).max(1e-9));
            let mut p = vec![0.0f32; n];
            for _ in 0..40 {
                let smallest = d.iter().enumerate().filter(|(j, _)| *j != i).map(|(_, d)| *d).fold(f32::MAX, f32::min);
                let mut sum = 0.0;
                for j in 0..n {
                    p[j] = if j == i { 0.0 } else { (-(d[j] - smallest) * beta).exp() };
                    sum += p[j];
                }
                let mut entropy = 0.0;
                for v in &mut p {
                    *v /= sum;
                    if *v > 1e-12 {
                        entropy -= *v * v.ln();
                    }
                }
                let error = entropy - perplexity.ln();
                if error.abs() < 1e-3 {
                    break;
                }
                if error > 0.0 {
                    low = beta;
                    beta = if high.is_finite() { (beta + high) / 2.0 } else { beta * 2.0 };
                } else {
                    high = beta;
                    beta = (beta + low) / 2.0;
                }
            }
            p
        })
        .collect();
    for i in 0..n {
        for j in 0..i {
            let both = ((near[i * n + j] + near[j * n + i]) / (2 * n) as f32).max(1e-12);
            near[i * n + j] = both;
            near[j * n + i] = both;
        }
    }
    let mut y: Vec<[f32; 3]> = directions(points, width).iter().map(|p| p.map(|v| v * 1e-2)).collect();
    let mut speed = vec![[0.0f32; 3]; n];
    let mut gain = vec![[1.0f32; 3]; n];
    let rounds = 350;
    for round in 0..rounds {
        let pull = if round < 100 { 8.0 } else { 1.0 };
        let sums: Vec<f32> = y
            .par_iter()
            .map(|a| y.iter().map(|b| 1.0 / (1.0 + (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f32>())).sum::<f32>() - 1.0)
            .collect();
        let total: f32 = sums.iter().sum::<f32>().max(1e-12);
        let slope: Vec<[f32; 3]> = (0..n)
            .into_par_iter()
            .map(|i| {
                let mut g = [0.0f32; 3];
                let a = y[i];
                for (b, p) in y.iter().zip(&near[i * n..][..n]) {
                    let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
                    let q = 1.0 / (1.0 + d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
                    let f = 4.0 * (pull * p - q / total) * q;
                    for k in 0..3 {
                        g[k] += f * d[k];
                    }
                }
                g
            })
            .collect();
        let inertia = if round < 100 { 0.5 } else { 0.8 };
        let rate = (n as f32 / 8.0).max(50.0);
        for i in 0..n {
            for k in 0..3 {
                let same = (slope[i][k] > 0.0) == (speed[i][k] > 0.0);
                gain[i][k] = if same { (gain[i][k] * 0.8).max(0.01) } else { gain[i][k] + 0.2 };
                speed[i][k] = inertia * speed[i][k] - rate * gain[i][k] * slope[i][k];
                y[i][k] += speed[i][k];
            }
        }
    }
    fit(y)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn groups() -> (Vec<f32>, usize) {
        let mut rng = Rng::new(2);
        let mut points = Vec::new();
        for i in 0..240 {
            for d in 0..10 {
                points.push(if d == i % 4 { 6.0 } else { 0.0 } + rng.normal() * 0.5);
            }
        }
        (points, 10)
    }

    /// Share of the points whose nearest neighbour on the map is of the same group.
    fn kept(map: &[[f32; 3]]) -> f32 {
        let near = |i: usize| {
            (0..map.len())
                .filter(|&j| j != i)
                .min_by(|&a, &b| {
                    let d = |j: usize| (0..3).map(|k| (map[i][k] - map[j][k]).powi(2)).sum::<f32>();
                    d(a).total_cmp(&d(b))
                })
                .unwrap()
        };
        (0..map.len()).filter(|&i| near(i) % 4 == i % 4).count() as f32 / map.len() as f32
    }

    #[test]
    fn both_maps_keep_groups_together() {
        let (points, width) = groups();
        for map in [directions(&points, width), neighbours(&points, width)] {
            assert_eq!(map.len(), 240);
            assert!(map.iter().flatten().all(|v| v.is_finite()));
            assert!(kept(&map) > 0.97, "{}", kept(&map));
        }
    }
}
