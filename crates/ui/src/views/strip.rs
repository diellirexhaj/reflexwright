//! Signals, their spectrum and the answers of the model, one below the other on the same time.

use crate::plot::{Pane, SCALE, Spectrum, back, limit, line, number, reach, scale_around, tag, times, wave};
use crate::theme::*;
use egui::{Align2, Color32, Painter, Rect, Stroke, StrokeKind, pos2, vec2};
use crate::desk::Desk;
use crate::live::Moment;
use reflexwright_engine::listen::Heard;
use reflexwright_studio::data::Span;
use reflexwright_studio::model::{Model, Number};
use reflexwright_studio::recipe::{Goal, number as number_of};

/// What the line of a lane means.
pub enum Measure {
    /// How sure the model is, from 0 to 1.
    Share,
    Number(Number),
    /// How unusual it is, with the border of the alarm.
    Unusual(f32),
}

/// One answer of the model over time.
pub struct Lane {
    pub name: String,
    pub color: Color32,
    pub points: Vec<(f64, f32)>,
    pub measure: Measure,
    /// Stretches whose real number is known, and the number.
    pub truth: Vec<(f64, f64, f32)>,
}

impl Lane {
    /// Large enough to read it.
    fn wish(&self) -> f32 {
        if matches!(self.measure, Measure::Number(_)) { 110.0 } else { 42.0 }
    }

    fn reach(&self, view: [f64; 2]) -> [f32; 2] {
        match &self.measure {
            Measure::Share => [0.0, 1.0],
            Measure::Number(n) => {
                let air = (n.range[1] - n.range[0]) * 0.12;
                [n.range[0] - air, n.range[1] + air]
            }
            Measure::Unusual(border) => {
                let most = self.points.iter().filter(|q| q.0 >= view[0] && q.0 <= view[1]).map(|q| q.1).fold(0.0, f32::max);
                // A strong fault may leave the chart, or the border would lie at the bottom of it.
                [0.0, (most * 1.1).clamp(border * 1.6, border * 6.0)]
            }
        }
    }

    fn write(&self, v: f32) -> String {
        match &self.measure {
            Measure::Share => format!("{:.1} %", v * 100.0),
            Measure::Number(n) => n.short(v),
            Measure::Unusual(_) => format!("{v:.2}"),
        }
    }
}

impl Desk {
    /// The answers of a model as lanes, and what it noticed as marks.
    pub fn lanes(&self, model: &Model, moments: &[&Moment], spans: &[Span]) -> (Vec<Lane>, Vec<(f64, String, Color32)>) {
        let mut lanes = Vec::new();
        let over = |f: &dyn Fn(&Moment) -> f32| moments.iter().map(|m| (m.at as f64, f(m))).collect::<Vec<_>>();
        match model.goal() {
            Goal::Kinds => {
                for (c, name) in model.classes.iter().enumerate() {
                    lanes.push(Lane { name: name.clone(), color: self.color(name), points: over(&|m| m.mean[c]), measure: Measure::Share, truth: Vec::new() });
                }
            }
            Goal::Number => {
                let n = model.number.clone().unwrap_or(Number { middle: 0.0, spread: 1.0, unit: String::new(), range: [0.0, 1.0] });
                let truth = spans.iter().filter_map(|s| number_of(&s.label).map(|v| (s.from as f64, s.to as f64, v))).collect();
                let name = if n.unit.is_empty() { "the number".into() } else { n.unit.clone() };
                lanes.push(Lane { name, color: CLASSES[0], points: over(&|m| m.mean[0]), measure: Measure::Number(n), truth });
            }
            Goal::Normal => {}
        }
        if model.anomaly.is_some() && model.listening.unusual > 0.0 {
            let border = model.listening.unusual;
            lanes.push(Lane { name: "unusual".into(), color: WARN, points: over(&|m| m.unusual), measure: Measure::Unusual(border), truth: Vec::new() });
        }
        let marks = moments.iter().filter(|m| m.event).map(|m| {
            let (name, color) = match m.heard {
                Heard::Class(c) => (model.classes[c].clone(), self.color(&model.classes[c])),
                _ => ("unusual".into(), WARN),
            };
            (m.at as f64, name, color)
        });
        (lanes, marks.collect())
    }
}

pub struct Strip<'a> {
    pub samples: &'a [f32],
    /// Number of the first reading in `samples`.
    pub first: usize,
    pub axes: &'a [String],
    pub rate: f32,
    /// Visible part, in readings.
    pub view: [f64; 2],
    pub spans: &'a [(Span, Color32)],
    pub picked: Option<usize>,
    pub range: Option<(usize, usize)>,
    pub lanes: Vec<Lane>,
    pub threshold: f32,
    /// Moments at which something was recognised.
    pub marks: Vec<(f64, String, Color32)>,
    /// Said where the answers would be.
    pub note: Option<String>,
    /// Marks the newest reading.
    pub live: bool,
}

/// Where things ended up, for the mouse.
pub struct Placed {
    /// Everything that shares the time.
    pub all: Rect,
    /// The band with the labels on top.
    pub band: Rect,
    pub time: Pane,
}

const BAND: f32 = 17.0;
const FOOT: f32 = 16.0;
const GAP_Y: f32 = 3.0;

pub fn draw(p: &Painter, rect: Rect, s: &Strip, spectrum: Option<&mut Spectrum>, cross: Option<f64>) -> Placed {
    p.rect_filled(rect, 0.0, GAP);
    let n = s.axes.len();
    let right = rect.right() - SCALE;
    let band = Rect::from_min_max(rect.min, pos2(right, rect.top() + BAND));
    let time = Pane { rect: Rect::from_min_max(rect.min, pos2(right, rect.bottom())), x: s.view, y: [0.0, 1.0] };
    let foot = Rect::from_min_max(pos2(rect.left(), rect.bottom() - FOOT), rect.max);
    let room = foot.top() - band.bottom() - GAP_Y;
    // The answers get what they need, the spectrum a fifth, the signals the rest.
    let lanes = if s.lanes.is_empty() { 34.0 } else { s.lanes.iter().map(Lane::wish).sum::<f32>().min(room * 0.42) };
    let picture = room * 0.2;
    let signals = room - lanes - picture - 2.0 * GAP_Y;
    let row = |top: f32, height: f32| Rect::from_min_size(pos2(rect.left(), top), vec2(right - rect.left(), height));

    // Labels
    p.rect_filled(Rect::from_min_max(band.min, pos2(rect.right(), band.bottom())), 0.0, PANEL);

    let mut panes = Vec::new();
    let each = signals / n as f32;
    let top = band.bottom() + 1.0;
    for a in 0..n {
        let area = row(top + a as f32 * each, each - GAP_Y);
        back(p, Rect::from_min_max(area.min, pos2(rect.right(), area.bottom())));
        let pane = Pane { rect: area, x: s.view, y: reach(s.samples, n, a, s.first, s.view) };
        // The newest value or the one under the mouse gets a tag on the scale.
        let n_readings = (s.samples.len() / n) as i64;
        let at = match cross.filter(|c| (s.view[0]..=s.view[1]).contains(c)) {
            Some(c) => c as i64 - s.first as i64,
            None if s.live => (s.view[1] as i64 - s.first as i64).min(n_readings) - 1,
            None => -1,
        };
        let taken = (0..n_readings).contains(&at).then(|| pane.py(s.samples[at as usize * n + a]));
        scale_around(p, &pane, (area.height() / 26.0) as usize, taken);
        times(p, &pane, s.rate, None);
        panes.push(pane);
    }
    let signal_area = Rect::from_min_max(pos2(rect.left(), top), pos2(right, top + signals - GAP_Y));
    for (i, (span, color)) in s.spans.iter().enumerate() {
        let (a, b) = (time.px(span.from as f64).max(rect.left()), time.px(span.to as f64).min(right));
        if b <= a {
            continue;
        }
        let picked = s.picked == Some(i);
        let area = Rect::from_min_max(pos2(a, band.top()), pos2(b, band.bottom()));
        p.rect_filled(area.shrink2(vec2(0.5, 1.0)), 0.0, if picked { REVERSE } else { RAISED });
        p.rect_filled(Rect::from_min_max(pos2(a + 0.5, band.bottom() - 4.0), pos2(b - 0.5, band.bottom() - 1.0)), 0.0, *color);
        let clip = p.with_clip_rect(area.shrink2(vec2(4.0, 0.0)).intersect(p.clip_rect()));
        clip.text(area.left_center() + vec2(5.0, -1.5), Align2::LEFT_CENTER, &span.label, text(11.0), if picked { PANEL } else { INK });
        p.rect_filled(Rect::from_x_y_ranges(a..=b, signal_area.y_range()), 0.0, fade(*color, if picked { 0.16 } else { 0.075 }));
        for x in [a, b] {
            p.vline(x, signal_area.y_range(), Stroke::new(1.0, fade(*color, 0.5)));
        }
    }
    if let Some((from, to)) = s.range {
        let area = Rect::from_x_y_ranges(time.px(from as f64)..=time.px(to as f64), band.top()..=signal_area.bottom());
        p.rect_filled(area, 0.0, fade(INK, 0.12));
        p.rect_stroke(area, 0.0, Stroke::new(1.0, INK), StrokeKind::Inside);
    }
    for (a, pane) in panes.iter().enumerate() {
        wave(p, pane, s.samples, n, a, s.first, SIGNAL);
        chip(p, pane.rect.min + vec2(5.0, 4.0), &s.axes[a], None);
    }

    let area = row(top + signals, picture);
    p.rect_filled(Rect::from_min_max(area.min, pos2(rect.right(), area.bottom())), 0.0, CHART);
    if let Some(sp) = spectrum {
        sp.draw(p, area, s.view);
    }
    chip(p, area.min + vec2(5.0, 4.0), "spectrum", None);

    let answers = row(area.bottom() + GAP_Y, lanes);
    p.rect_filled(Rect::from_min_max(answers.min, pos2(rect.right(), answers.bottom())), 0.0, CHART);
    if s.lanes.is_empty() {
        let note = s.note.as_deref().unwrap_or("Train a build to see its answers here");
        p.text(answers.center(), Align2::CENTER_CENTER, note, text(TEXT), QUIET);
    }
    let wishes = s.lanes.iter().map(Lane::wish).sum::<f32>().max(1.0);
    let mut lane_top = answers.top();
    let mut lane_panes = Vec::new();
    for (i, lane) in s.lanes.iter().enumerate() {
        let each = lane.wish() / wishes * answers.height();
        let area = Rect::from_min_size(pos2(answers.left(), lane_top), vec2(answers.width(), each - 1.0));
        lane_top += each;
        let pane = Pane { rect: area.shrink2(vec2(0.0, 2.0)), x: s.view, y: lane.reach(s.view) };
        times(p, &Pane { rect: area, ..pane }, s.rate, None);
        if i > 0 {
            p.hline(area.left()..=rect.right(), area.top() - 0.5, Stroke::new(1.0, LINE));
        }
        let newest = lane.points.last().filter(|_| s.live && cross.is_none());
        let floor = match &lane.measure {
            Measure::Share | Measure::Unusual(_) => Some(0.0),
            Measure::Number(_) => {
                scale_around(p, &pane, (each / 26.0) as usize, newest.map(|q| pane.py(q.1)));
                None
            }
        };
        for (from, to, v) in &lane.truth {
            let x = time.px(*from).max(rect.left())..=time.px(*to).min(right);
            if x.start() < x.end() {
                p.hline(x, pane.py(*v), Stroke::new(3.0, fade(INK, 0.28)));
            }
        }
        match lane.measure {
            Measure::Share if each > 24.0 => limit(p, &pane, s.threshold, ""),
            Measure::Unusual(border) if each > 24.0 => limit(p, &pane, border, ""),
            _ => {}
        }
        // Values beyond the chart stay at its edge.
        let held: Vec<(f64, f32)> = lane.points.iter().map(|q| (q.0, q.1.clamp(pane.y[0], pane.y[1]))).collect();
        line(p, &pane, &held, lane.color, floor, 1.5);
        chip(p, area.min + vec2(5.0, 3.0), &lane.name, Some(lane.color));
        if let Some((_, v)) = newest {
            match lane.measure {
                Measure::Number(_) => tag(p, &pane, pane.py(v.clamp(pane.y[0], pane.y[1])), &lane.write(*v), lane.color),
                _ => {
                    p.text(pos2(right + 6.0, area.center().y), Align2::LEFT_CENTER, format!("{:>7}", lane.write(*v)), mono(10.5), INK);
                }
            }
        }
        lane_panes.push(pane);
    }
    for (x, name, color) in &s.marks {
        let x = time.px(*x);
        if x < rect.left() || x > right {
            continue;
        }
        let ys = signal_area.top()..=answers.bottom();
        p.vline(x, ys, Stroke::new(1.0, *color));
        let galley = p.layout_no_wrap(name.clone(), text(10.5), PANEL);
        // At the right edge there is only room on the left of the line.
        let left = if x + galley.size().x + 9.0 > right { x - galley.size().x - 8.0 } else { x };
        let flag = Rect::from_min_size(pos2(left, signal_area.bottom() - 15.0), galley.size() + vec2(8.0, 2.0));
        p.rect_filled(flag, 0.0, *color);
        p.galley(flag.min + vec2(4.0, 1.0), galley, PANEL);
    }

    p.rect_filled(foot, 0.0, PANEL);
    let foot_pane = Pane { rect: Rect::from_min_max(foot.min, pos2(right, foot.bottom())), x: s.view, y: [0.0, 1.0] };
    times(p, &foot_pane, s.rate, Some(foot.center().y));

    if let Some(at) = cross.filter(|c| (s.view[0]..=s.view[1]).contains(c)) {
        let x = time.px(at).round() + 0.5;
        p.vline(x, band.bottom()..=foot.top(), Stroke::new(1.0, fade(INK, 0.55)));
        let i = at as i64 - s.first as i64;
        if i >= 0 && (i as usize) < s.samples.len() / n {
            for (a, pane) in panes.iter().enumerate() {
                let v = s.samples[i as usize * n + a];
                let y = pane.py(v);
                p.hline(pane.rect.x_range(), y, Stroke::new(1.0, fade(INK, 0.18)));
                p.circle_filled(pos2(x, y), 2.5, INK);
                tag(p, pane, y, &number(v as f64, ((pane.y[1] - pane.y[0]) / 200.0) as f64), REVERSE);
            }
        }
        for (lane, pane) in s.lanes.iter().zip(&lane_panes) {
            if let Some((_, v)) = lane.points.iter().rev().find(|q| q.0 <= at) {
                let y = if matches!(lane.measure, Measure::Number(_)) { pane.py(v.clamp(pane.y[0], pane.y[1])) } else { pane.rect.center().y };
                tag(p, pane, y, &lane.write(*v), REVERSE);
            }
        }
        let label = format!("{:.3} s", at / s.rate as f64);
        let galley = p.layout_no_wrap(label, mono(10.0), CHART);
        let area = Rect::from_center_size(pos2(x, foot.center().y), galley.size() + vec2(8.0, 2.0));
        p.rect_filled(area, 0.0, REVERSE);
        p.galley(area.min + vec2(4.0, 1.0), galley, CHART);
    }
    if s.live {
        // The newest value of every axis stands on its scale, like a price.
        if cross.is_none() {
            for (a, pane) in panes.iter().enumerate() {
                let last = (s.view[1] as i64 - s.first as i64).clamp(0, (s.samples.len() / n) as i64);
                if last > 0 {
                    let v = s.samples[(last as usize - 1) * n + a];
                    tag(p, pane, pane.py(v), &number(v as f64, ((pane.y[1] - pane.y[0]) / 200.0) as f64), SIGNAL);
                }
            }
        }
    }
    Placed { all: Rect::from_min_max(pos2(rect.left(), band.bottom()), pos2(right, foot.top())), band, time }
}

/// A small name on top of a chart.
fn chip(p: &Painter, at: egui::Pos2, name: &str, color: Option<Color32>) {
    let galley = p.layout_no_wrap(name.into(), text(11.0), INK);
    let extra = if color.is_some() { 11.0 } else { 0.0 };
    let area = Rect::from_min_size(at, galley.size() + vec2(8.0 + extra, 2.0));
    p.rect_filled(area, 0.0, fade(CHART, 0.82));
    if let Some(c) = color {
        p.rect_filled(Rect::from_center_size(area.left_center() + vec2(7.0, 0.0), vec2(7.0, 7.0)), 0.0, c);
    }
    p.galley(area.min + vec2(4.0 + extra, 1.0), galley, INK);
}
