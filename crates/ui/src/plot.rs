//! Charts: signals, spectrograms, lines, and the scales around them.

use crate::theme::*;
use egui::epaint::Vertex;
use egui::{Align2, Color32, ColorImage, Mesh, Painter, Pos2, Rect, Shape, Stroke, TextureHandle, TextureOptions, pos2, vec2};
use reflexwright_engine::fft::{Fft, hann};
use reflexwright_engine::math::ln;

/// Room for the numbers on the right.
pub const SCALE: f32 = 56.0;

/// A part of the screen with a scale in both directions.
#[derive(Clone, Copy, Debug)]
pub struct Pane {
    pub rect: Rect,
    pub x: [f64; 2],
    pub y: [f32; 2],
}

impl Pane {
    pub fn px(&self, x: f64) -> f32 {
        let share = (x - self.x[0]) / (self.x[1] - self.x[0]).max(1e-12);
        self.rect.left() + (share * self.rect.width() as f64) as f32
    }

    pub fn py(&self, y: f32) -> f32 {
        let share = (y - self.y[0]) / (self.y[1] - self.y[0]).max(1e-12);
        self.rect.bottom() - share * self.rect.height()
    }

    /// Where on the scale a pixel is.
    pub fn at(&self, px: f32) -> f64 {
        self.x[0] + ((px - self.rect.left()) / self.rect.width()) as f64 * (self.x[1] - self.x[0])
    }
}

/// Round steps: 1, 2 or 5 times a power of ten.
pub fn step(span: f64, most: usize) -> f64 {
    let raw = span / most.max(1) as f64;
    let size = 10f64.powf(raw.max(1e-12).log10().floor());
    [1.0, 2.0, 5.0, 10.0].into_iter().map(|k| k * size).find(|s| *s >= raw * 0.999).unwrap_or(10.0 * size)
}

/// All round numbers inside of a range.
pub fn ticks(from: f64, to: f64, most: usize) -> Vec<f64> {
    let s = step(to - from, most);
    let first = (from / s).ceil() as i64;
    (first..).map(|k| k as f64 * s).take_while(|v| *v <= to + s * 1e-6).take(100).collect()
}

/// As many decimals as the step needs.
pub fn number(v: f64, step: f64) -> String {
    let decimals = (-step.log10().floor()).clamp(0.0, 6.0) as usize;
    let text = format!("{v:.decimals$}");
    if text.trim_start_matches('-').chars().all(|c| matches!(c, '0' | '.')) { text.replace('-', "") } else { text }
}

pub fn back(p: &Painter, rect: Rect) {
    p.rect_filled(rect, 0.0, CHART);
}

/// Lines and numbers for the vertical scale, which stands on the right.
pub fn scale(p: &Painter, pane: &Pane, most: usize) {
    scale_around(p, pane, most, None);
}

/// Leaves out the numbers that a tag at height `taken` would cover.
pub fn scale_around(p: &Painter, pane: &Pane, most: usize, taken: Option<f32>) {
    let taken = taken.map(|y| y.clamp(pane.rect.top() + 7.0, pane.rect.bottom() - 7.0));
    let s = step((pane.y[1] - pane.y[0]) as f64, most);
    for v in ticks(pane.y[0] as f64, pane.y[1] as f64, most) {
        let y = pane.py(v as f32).round() + 0.5;
        p.hline(pane.rect.x_range(), y, Stroke::new(1.0, GRID));
        if y > pane.rect.top() + 5.0 && y < pane.rect.bottom() - 4.0 && taken.is_none_or(|t| (t - y).abs() > 13.0) {
            p.text(pos2(pane.rect.right() + 6.0, y), Align2::LEFT_CENTER, number(v, s), mono(10.0), FAINT);
        }
    }
}

/// Vertical lines at round times. `rate` turns readings into seconds.
pub fn times(p: &Painter, pane: &Pane, rate: f32, labels: Option<f32>) {
    let (from, to) = (pane.x[0] / rate as f64, pane.x[1] / rate as f64);
    let most = (pane.rect.width() / 90.0) as usize;
    let s = step(to - from, most);
    for t in ticks(from, to, most) {
        let x = pane.px(t * rate as f64).round() + 0.5;
        p.vline(x, pane.rect.y_range(), Stroke::new(1.0, GRID));
        if let Some(y) = labels {
            p.text(pos2(x + 3.0, y), Align2::LEFT_CENTER, format!("{} s", number(t, s)), mono(10.0), FAINT);
        }
    }
}

/// A number on the scale in reverse, for the cursor and the newest value.
pub fn tag(p: &Painter, pane: &Pane, y: f32, text: &str, fill: Color32) {
    let y = y.clamp(pane.rect.top() + 7.0, pane.rect.bottom() - 7.0);
    let rect = Rect::from_min_size(pos2(pane.rect.right() + 1.0, y - 7.0), vec2(SCALE - 3.0, 14.0));
    p.rect_filled(rect, 0.0, fill);
    p.text(rect.left_center() + vec2(5.0, 0.0), Align2::LEFT_CENTER, text, mono(10.0), CHART);
}

fn quad(mesh: &mut Mesh, rect: Rect, color: Color32) {
    mesh.add_colored_rect(rect, color);
}

/// Smallest and largest value of an axis in the visible part, with some air.
pub fn reach(samples: &[f32], axes: usize, axis: usize, first: usize, x: [f64; 2]) -> [f32; 2] {
    let n = samples.len() / axes;
    let a = (x[0] as i64 - first as i64).clamp(0, n as i64) as usize;
    let b = (x[1].ceil() as i64 - first as i64).clamp(0, n as i64) as usize;
    let (mut low, mut high) = (f32::MAX, f32::MIN);
    // For very long parts a sample of the readings is enough.
    let hop = ((b - a) / 200_000).max(1);
    for i in (a..b).step_by(hop) {
        let v = samples[i * axes + axis];
        low = low.min(v);
        high = high.max(v);
    }
    if low > high {
        return [-1.0, 1.0];
    }
    let air = ((high - low) * 0.12).max(1e-3).max(high.abs().max(low.abs()) * 0.01);
    [low - air, high + air]
}

/// A signal. Where many readings share a pixel, all of them are visible as a vertical line.
pub fn wave(p: &Painter, pane: &Pane, samples: &[f32], axes: usize, axis: usize, first: usize, color: Color32) {
    let n = samples.len() / axes;
    let a = (pane.x[0].floor() as i64 - first as i64).clamp(0, n as i64) as usize;
    let b = (pane.x[1].ceil() as i64 + 1 - first as i64).clamp(0, n as i64) as usize;
    if b <= a + 1 {
        return;
    }
    let ppp = p.pixels_per_point();
    let columns = pane.rect.width() * ppp;
    let per_pixel = (pane.x[1] - pane.x[0]) as f32 / columns;
    let p = p.with_clip_rect(pane.rect.intersect(p.clip_rect()));
    if per_pixel < 1.2 {
        let points = (a..b).map(|i| pos2(pane.px((i + first) as f64), pane.py(samples[i * axes + axis]))).collect();
        p.add(Shape::line(points, Stroke::new(1.25, color)));
        return;
    }
    let mut mesh = Mesh::default();
    let mut last: Option<(f32, f32)> = None;
    let thin = 1.0 / ppp;
    for c in 0..columns as usize {
        let at = |c: usize| pane.x[0] + c as f64 * per_pixel as f64 - first as f64;
        let from = (at(c).max(0.0) as usize).max(a);
        let to = (at(c + 1).max(0.0) as usize).min(b);
        if from >= to {
            continue;
        }
        let (mut low, mut high) = (f32::MAX, f32::MIN);
        for i in from..to {
            let v = samples[i * axes + axis];
            low = low.min(v);
            high = high.max(v);
        }
        let (mut top, mut bottom) = (pane.py(high), pane.py(low));
        let own = (top, bottom);
        // Touch the column before, so that steep parts have no holes.
        if let Some((t, b)) = last {
            top = top.min(b);
            bottom = bottom.max(t);
        }
        last = Some(own);
        if bottom - top < thin * 1.2 {
            bottom = top + thin * 1.2;
        }
        let x = pane.rect.left() + c as f32 * thin;
        quad(&mut mesh, Rect::from_min_max(pos2(x, top), pos2(x + thin, bottom)), color);
    }
    p.add(Shape::mesh(mesh));
}

/// A line through points, with a wash of the same colour down to `floor` if there is one.
pub fn line(p: &Painter, pane: &Pane, points: &[(f64, f32)], color: Color32, floor: Option<f32>, width: f32) {
    let p = p.with_clip_rect(pane.rect.expand(2.0).intersect(p.clip_rect()));
    let points: Vec<Pos2> = points.iter().map(|&(x, y)| pos2(pane.px(x), pane.py(y))).collect();
    if points.len() < 2 {
        if let Some(&only) = points.first() {
            p.circle_filled(only, 2.5, color);
        }
        return;
    }
    if let Some(floor) = floor {
        let y = pane.py(floor);
        let wash = fade(color, 0.20);
        let mut mesh = Mesh::default();
        for (i, q) in points.iter().enumerate() {
            for (y, c) in [(q.y, wash), (y, fade(color, 0.05))] {
                mesh.vertices.push(Vertex { pos: pos2(q.x, y), uv: egui::epaint::WHITE_UV, color: c });
            }
            if i > 0 {
                let k = 2 * i as u32;
                mesh.add_triangle(k - 2, k - 1, k);
                mesh.add_triangle(k - 1, k, k + 1);
            }
        }
        p.add(Shape::mesh(mesh));
    }
    p.add(Shape::line(points, Stroke::new(width, color)));
}

/// A limit: dashed, with its name.
pub fn limit(p: &Painter, pane: &Pane, y: f32, name: &str) {
    let py = pane.py(y);
    let stroke = Stroke::new(1.0, QUIET);
    p.extend(Shape::dashed_line(&[pos2(pane.rect.left(), py), pos2(pane.rect.right(), py)], stroke, 5.0, 4.0));
    if !name.is_empty() {
        p.text(pos2(pane.rect.left() + 4.0, py - 2.0), Align2::LEFT_BOTTOM, name, mono(10.0), QUIET);
    }
}

/// A bar made of small blocks, as on a text screen.
pub fn meter(p: &Painter, rect: Rect, share: f32, color: Color32) {
    meter_on(p, rect, share, color, LINE);
}

/// `rest` is the colour of the part that is not used.
pub fn meter_on(p: &Painter, rect: Rect, share: f32, color: Color32, rest: Color32) {
    let block = 4.0;
    let count = (rect.width() / block) as usize;
    let on = (share.clamp(0.0, 1.0) * count as f32).ceil() as usize;
    let mut mesh = Mesh::default();
    for i in 0..count {
        let x = rect.left() + i as f32 * block;
        let c = if i < on && share > 0.0 { color } else { rest };
        quad(&mut mesh, Rect::from_min_max(pos2(x, rect.top()), pos2(x + block - 1.0, rect.bottom())), c);
    }
    p.add(Shape::mesh(mesh));
}

const ROWS: usize = 72;

/// How loud every frequency is over time. Keeps what it has calculated while a signal grows.
pub struct Spectrum {
    rate: f32,
    axes: usize,
    fft: Fft,
    hann: Vec<f32>,
    hop: usize,
    /// Number of the first column, each `hop` readings after the one before.
    first: usize,
    columns: Vec<[f32; ROWS]>,
    /// First and last frequency of every row.
    rows: Vec<(usize, usize)>,
    texture: Option<TextureHandle>,
    drawn: (usize, usize),
}

impl Spectrum {
    pub fn new(rate: f32, axes: usize) -> Self {
        let sound = rate >= 4000.0;
        let len = if sound { 512 } else { ((rate * 0.64) as usize).next_power_of_two().clamp(16, 512) };
        let half = len / 2;
        let mel = |hz: f32| 1127.0 * (1.0 + hz / 700.0).ln();
        let edge = |r: usize| -> f32 {
            let share = r as f32 / ROWS as f32;
            if sound {
                let top = mel(rate / 2.0);
                700.0 * ((share * top / 1127.0).exp() - 1.0) / (rate / 2.0) * half as f32
            } else {
                share * half as f32
            }
        };
        let rows = (0..ROWS)
            .map(|r| {
                let a = (edge(r) as usize).clamp(1, half);
                (a, (edge(r + 1).ceil() as usize).clamp(a + 1, half + 1))
            })
            .collect();
        let hop = if sound { 256 } else { (len / 8).max(1) };
        Self { rate, axes, fft: Fft::new(len), hann: hann(len), hop, first: 0, columns: Vec::new(), rows, texture: None, drawn: (0, 0) }
    }

    pub fn clear(&mut self) {
        self.columns.clear();
        self.first = 0;
    }

    /// Calculates the columns that the readings now allow. `first` is the number of the first reading.
    pub fn grow(&mut self, samples: &[f32], first: usize) {
        let n = samples.len() / self.axes;
        let len = self.fft.len();
        if self.columns.is_empty() || self.first * self.hop < first {
            let keep = first.div_ceil(self.hop);
            let old = keep.saturating_sub(self.first).min(self.columns.len());
            self.columns.drain(..old);
            if self.columns.is_empty() {
                self.first = keep;
            } else {
                self.first += old;
            }
        }
        let mut x = vec![0.0; len];
        let mut power = vec![0.0; len / 2 + 1];
        loop {
            let from = (self.first + self.columns.len()) * self.hop - first;
            if from + len > n {
                break;
            }
            let mut sum = vec![0.0f32; len / 2 + 1];
            for a in 0..self.axes {
                let mean = (0..len).map(|i| samples[(from + i) * self.axes + a]).sum::<f32>() / len as f32;
                for i in 0..len {
                    x[i] = (samples[(from + i) * self.axes + a] - mean) * self.hann[i];
                }
                self.fft.run(&mut x);
                self.fft.power(&x, &mut power);
                for (s, p) in sum.iter_mut().zip(&power) {
                    *s += p;
                }
            }
            let mut column = [0.0; ROWS];
            for (out, &(a, b)) in column.iter_mut().zip(&self.rows) {
                let top = sum[a..b].iter().fold(0.0f32, |m, v| m.max(*v));
                *out = ln(top / (len * len) as f32 + 1e-12);
            }
            self.columns.push(column);
        }
    }

    fn row_of(&self, hz: f32) -> f32 {
        if self.rate >= 4000.0 {
            let mel = |hz: f32| 1127.0 * (1.0 + hz / 700.0).ln();
            mel(hz) / mel(self.rate / 2.0)
        } else {
            hz / (self.rate / 2.0)
        }
    }

    pub fn draw(&mut self, p: &Painter, rect: Rect, x: [f64; 2]) {
        back(p, rect);
        // A column belongs to the middle of what it was calculated from.
        let middle = self.fft.len() as f64 / 2.0;
        let column = |x: f64| (x - middle) / self.hop as f64 - self.first as f64;
        let a = (column(x[0]).floor().max(0.0) as usize).min(self.columns.len());
        let b = (column(x[1]).ceil().max(0.0) as usize + 1).min(self.columns.len());
        let pane = Pane { rect, x, y: [0.0, 1.0] };
        if b > a {
            // More columns than this do not fit on a screen.
            let skip = (b - a).div_ceil(1600);
            let used: Vec<&[f32; ROWS]> = self.columns[a..b].iter().step_by(skip).collect();
            let (mut low, mut high) = (f32::MAX, f32::MIN);
            for v in used.iter().flat_map(|c| c.iter()) {
                low = low.min(*v);
                high = high.max(*v);
            }
            let range = (high - low).clamp(4.0, if self.rate >= 4000.0 { 12.5 } else { 15.0 });
            let mut image = ColorImage::filled([used.len(), ROWS], CHART);
            for (i, c) in used.iter().enumerate() {
                for (r, v) in c.iter().enumerate() {
                    image.pixels[(ROWS - 1 - r) * used.len() + i] = heat(1.0 - (high - v) / range);
                }
            }
            let options = TextureOptions::LINEAR;
            let texture = match &mut self.texture {
                Some(t) => {
                    t.set(image, options);
                    t
                }
                None => self.texture.insert(p.ctx().load_texture("spectrum", image, options)),
            };
            self.drawn = (a, b);
            let at = |c: usize| pane.px((c + self.first) as f64 * self.hop as f64 + middle);
            let to = a + used.len() * skip;
            let area = Rect::from_min_max(pos2(at(a), rect.top()), pos2(at(to), rect.bottom()));
            let uv = Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));
            let p = p.with_clip_rect(rect.intersect(p.clip_rect()));
            p.image(texture.id(), area, uv, Color32::WHITE);
            // Half a transform at both ends has no column of its own and takes the nearest one.
            let edge = |from: f32, to: f32, u: f32| {
                let uv = Rect::from_min_max(pos2(u, 0.0), pos2(u, 1.0));
                p.image(texture.id(), Rect::from_min_max(pos2(from, rect.top()), pos2(to, rect.bottom())), uv, Color32::WHITE);
            };
            let half = 0.5 / used.len() as f32;
            if a == 0 {
                edge(pane.px((self.first * self.hop) as f64), at(a), half);
            }
            if b == self.columns.len() {
                edge(at(to), pane.px((self.first + self.columns.len()) as f64 * self.hop as f64 + 2.0 * middle), 1.0 - half);
            }
        }
        let marks: Vec<f32> = if self.rate >= 4000.0 {
            vec![250.0, 1000.0, 3000.0, 7000.0]
        } else {
            ticks(0.0, self.rate as f64 / 2.0, 4).into_iter().skip(1).map(|v| v as f32).collect()
        };
        for hz in marks {
            let y = rect.bottom() - self.row_of(hz) * rect.height();
            if y > rect.top() + 5.0 && y < rect.bottom() - 3.0 {
                p.hline(rect.right()..=rect.right() + 3.0, y, Stroke::new(1.0, FAINT));
                let text = if hz >= 1000.0 { format!("{} kHz", hz / 1000.0) } else { format!("{hz} Hz") };
                p.text(pos2(rect.right() + 6.0, y), Align2::LEFT_CENTER, text, mono(10.0), FAINT);
            }
        }
    }
}
