//! Fourier transform of real numbers, for lengths that are powers of two.

/// Tables for one length. The exported code contains the same table.
#[derive(Clone, Debug)]
pub struct Fft {
    len: usize,
    /// Cosine and sine of `2 pi k / len` for the first half of the circle, one after the other.
    pub table: Vec<f32>,
}

impl Fft {
    /// `len` has to be a power of two of at least 8.
    pub fn new(len: usize) -> Self {
        assert!(len.is_power_of_two() && len >= 8, "{len}");
        let table = (0..len / 2)
            .flat_map(|k| {
                let a = std::f64::consts::TAU * k as f64 / len as f64;
                [a.cos() as f32, a.sin() as f32]
            })
            .collect();
        Self { len, table }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        false
    }

    /// Transforms in place. Afterwards `x[0]` is the constant part, `x[1]` the highest
    /// frequency, and every pair after that the real and imaginary part of one frequency.
    pub fn run(&self, x: &mut [f32]) {
        let half = self.len / 2;
        assert_eq!(x.len(), self.len);
        // The samples are read as `half` complex numbers. Put them in bit-reversed order.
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
            let step = self.len / size;
            for start in (0..half).step_by(size) {
                for k in 0..size / 2 {
                    let (c, s) = (self.table[2 * k * step], self.table[2 * k * step + 1]);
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
        // Take the even and the odd samples apart again.
        let (first, last) = (x[0] + x[1], x[0] - x[1]);
        x[0] = first;
        x[1] = last;
        for k in 1..=half / 2 {
            let (a, b) = (2 * k, 2 * (half - k));
            let (c, s) = (self.table[a], self.table[a + 1]);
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

    /// Power of every frequency from 0 to half the sample rate, `len / 2 + 1` numbers.
    /// `x` is the result of [`Fft::run`].
    pub fn power(&self, x: &[f32], out: &mut [f32]) {
        let half = self.len / 2;
        out[0] = x[0] * x[0];
        out[half] = x[1] * x[1];
        for k in 1..half {
            out[k] = x[2 * k] * x[2 * k] + x[2 * k + 1] * x[2 * k + 1];
        }
    }
}

/// Bell-shaped weights that keep a tone from leaking into all the other frequencies.
pub fn hann(len: usize) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let a = std::f64::consts::TAU * i as f64 / len as f64;
            (0.5 - 0.5 * a.cos()) as f32
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    #[test]
    fn matches_the_definition() {
        for len in [8, 16, 64, 256] {
            let mut rng = Rng::new(len as u64);
            let input: Vec<f32> = (0..len).map(|_| rng.range(-1.0, 1.0)).collect();
            let mut x = input.clone();
            Fft::new(len).run(&mut x);
            for k in 0..=len / 2 {
                let (mut re, mut im) = (0.0f64, 0.0f64);
                for (i, v) in input.iter().enumerate() {
                    let a = std::f64::consts::TAU * (k * i % len) as f64 / len as f64;
                    re += *v as f64 * a.cos();
                    im -= *v as f64 * a.sin();
                }
                let ours = match k {
                    0 => (x[0], 0.0),
                    _ if k == len / 2 => (x[1], 0.0),
                    _ => (x[2 * k], x[2 * k + 1]),
                };
                assert!(
                    (ours.0 as f64 - re).abs() < 1e-4 && (ours.1 as f64 - im).abs() < 1e-4,
                    "{len} {k}: {ours:?} ({re}, {im})"
                );
            }
        }
    }
}
