//! Logarithm and exponential from plain arithmetic.
//!
//! The ones of the standard library differ between systems in the last bits. These do not, so a
//! chip gets exactly the numbers that were seen on the computer. The polynomials are the ones of
//! the Cephes library by Stephen Moshier.

/// Natural logarithm. `x` has to be a positive normal number.
pub fn ln(x: f32) -> f32 {
    let bits = x.to_bits();
    let mut e = (bits >> 23) as i32 - 126;
    let mut m = f32::from_bits((bits & 0x007f_ffff) | 0x3f00_0000);
    if m < std::f32::consts::FRAC_1_SQRT_2 {
        e -= 1;
        m = m + m - 1.0;
    } else {
        m -= 1.0;
    }
    let e = e as f32;
    let z = m * m;
    let mut y = 7.037_683_6e-2_f32;
    for c in LN {
        y = y * m + c;
    }
    y *= m;
    y *= z;
    y += e * -2.121_944_4e-4;
    y -= 0.5 * z;
    m + y + e * 0.693_359_4
}

const LN: [f32; 8] = [
    -1.151_461e-1,
    1.167_699_9e-1,
    -1.242_014_1e-1,
    1.424_932_3e-1,
    -1.666_805_7e-1,
    2.000_071_5e-1,
    -2.499_999_4e-1,
    3.333_333e-1,
];

/// Exponential. Clamped where a 32-bit number ends.
pub fn exp(x: f32) -> f32 {
    let x = x.clamp(-87.0, 88.0);
    let n = (std::f32::consts::LOG2_E * x + if x >= 0.0 { 0.5 } else { -0.5 }) as i32;
    let f = n as f32;
    let x = x - f * 0.693_359_4;
    let x = x - f * -2.121_944_4e-4;
    let z = x * x;
    let mut y = 1.987_569_1e-4_f32;
    for c in EXP {
        y = y * x + c;
    }
    let y = y * z + x + 1.0;
    y * f32::from_bits(((n + 127) as u32) << 23)
}

const EXP: [f32; 5] = [
    1.398_199_9e-3,
    8.333_452e-3,
    4.166_579_6e-2,
    1.666_666_6e-1,
    0.5,
];

/// Turns the last layer into shares that add up to one.
pub fn softmax(values: &mut [f32]) {
    let mut top = values[0];
    for &v in values.iter() {
        if v > top {
            top = v;
        }
    }
    let mut sum = 0.0;
    for v in values.iter_mut() {
        *v = exp(*v - top);
        sum += *v;
    }
    for v in values.iter_mut() {
        *v /= sum;
    }
}

/// Sum of products. Eight sums at once, which the compiler turns into vector instructions.
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let (a8, ar) = a.as_chunks::<8>();
    let (b8, br) = b.as_chunks::<8>();
    let mut sums = [0.0_f32; 8];
    for (x, y) in a8.iter().zip(b8) {
        for i in 0..8 {
            sums[i] += x[i] * y[i];
        }
    }
    let rest: f32 = ar.iter().zip(br).map(|(x, y)| x * y).sum();
    sums.iter().sum::<f32>() + rest
}

/// `y += k * x`
pub fn add_scaled(y: &mut [f32], k: f32, x: &[f32]) {
    for (y, x) in y.iter_mut().zip(x) {
        *y += k * x;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn logarithm_and_exponential_are_close_to_the_real_ones() {
        let mut x = 1e-12_f32;
        while x < 1e12 {
            let (ours, real) = (ln(x), (x as f64).ln());
            assert!(
                (ours as f64 - real).abs() < 2e-6 + real.abs() * 2e-7,
                "ln {x}: {ours} {real}"
            );
            x *= 1.0137;
        }
        for i in -860..880 {
            let x = i as f32 / 10.0;
            let (ours, real) = (exp(x) as f64, (x as f64).exp());
            assert!((ours / real - 1.0).abs() < 3e-7, "exp {x}: {ours} {real}");
        }
    }

    #[test]
    fn softmax_adds_up_to_one_and_survives_large_numbers() {
        let mut v = [1000.0, 999.0, -1000.0];
        softmax(&mut v);
        assert!((v.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!((v[0] - 0.731_058_6).abs() < 1e-6);
    }

    #[test]
    fn dot_handles_every_length() {
        for n in 0..40 {
            let a: Vec<f32> = (0..n).map(|v| v as f32).collect();
            let expected: f32 = a.iter().map(|v| v * v).sum();
            assert_eq!(dot(&a, &a), expected);
        }
    }
}
