//! Butterworth filters, as a chain of sections of second order.

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum Filter {
    None,
    /// Keeps what is slower than this many hertz.
    Low {
        hz: f32,
        order: usize,
    },
    /// Keeps what is faster than this many hertz.
    High {
        hz: f32,
        order: usize,
    },
}

/// `b0, b1, b2, a1, a2`
pub type Section = [f32; 5];

impl Filter {
    /// The sections for this sample rate. Orders are even, from 2 to 8.
    pub fn sections(&self, rate: f32) -> Result<Vec<Section>, String> {
        let (hz, order, high) = match *self {
            Filter::None => return Ok(Vec::new()),
            Filter::Low { hz, order } => (hz, order, false),
            Filter::High { hz, order } => (hz, order, true),
        };
        if !(hz > 0.0 && hz < rate / 2.0) {
            return Err(format!(
                "The filter is set to {hz} Hz. With {rate} samples per second it has to lie between 0 and {} Hz.",
                rate / 2.0
            ));
        }
        if !(2..=8).contains(&order) || order % 2 != 0 {
            return Err(format!("A filter of order {order} is not supported, use 2, 4, 6 or 8."));
        }
        let w = std::f64::consts::TAU * hz as f64 / rate as f64;
        let (sin, cos) = w.sin_cos();
        Ok((0..order / 2)
            .map(|i| {
                let angle = std::f64::consts::PI * (2 * i + 1) as f64 / (2 * order) as f64;
                let alpha = sin * angle.cos();
                let a0 = 1.0 + alpha;
                let side = if high { (1.0 + cos) / 2.0 } else { (1.0 - cos) / 2.0 };
                let middle = if high { -(1.0 + cos) } else { 1.0 - cos };
                [side, middle, side, -2.0 * cos, 1.0 - alpha].map(|v| (v / a0) as f32)
            })
            .collect())
    }
}

/// Filters in place, starting from rest.
pub fn run(sections: &[Section], x: &mut [f32]) {
    for &[b0, b1, b2, a1, a2] in sections {
        let (mut s1, mut s2) = (0.0_f32, 0.0_f32);
        for v in x.iter_mut() {
            let input = *v;
            let out = b0 * input + s1;
            s1 = b1 * input - a1 * out + s2;
            s2 = b2 * input - a2 * out;
            *v = out;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gain(filter: Filter, hz: f32) -> f32 {
        let rate = 1000.0;
        let sections = filter.sections(rate).unwrap();
        let mut x: Vec<f32> = (0..4000)
            .map(|i| (std::f32::consts::TAU * hz * i as f32 / rate).sin())
            .collect();
        run(&sections, &mut x);
        let tail = &x[2000..];
        (tail.iter().map(|v| v * v).sum::<f32>() / tail.len() as f32 * 2.0).sqrt()
    }

    #[test]
    fn follows_the_butterworth_curve() {
        for order in [2, 4, 6, 8] {
            for hz in [20.0, 50.0, 100.0, 200.0] {
                let r: f32 = hz / 100.0;
                // The bilinear transform bends the frequencies, so compare where they are bent to.
                let bend = |f: f32| (std::f32::consts::PI * f / 1000.0).tan();
                let bent: f32 = bend(hz) / bend(100.0);
                let low = 1.0 / (1.0 + bent.powi(2 * order as i32)).sqrt();
                let high = 1.0 / (1.0 + bent.recip().powi(2 * order as i32)).sqrt();
                let ours = gain(Filter::Low { hz: 100.0, order }, hz);
                assert!((ours - low).abs() < 0.01, "low {order} {r}: {ours} {low}");
                let ours = gain(Filter::High { hz: 100.0, order }, hz);
                assert!((ours - high).abs() < 0.01, "high {order} {r}: {ours} {high}");
            }
        }
    }

    #[test]
    fn says_what_is_wrong() {
        let filter = Filter::Low { hz: 60.0, order: 4 };
        assert!(filter.sections(100.0).unwrap_err().contains("50 Hz"));
    }
}
