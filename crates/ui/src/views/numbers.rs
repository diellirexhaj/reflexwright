//! For models that predict a number: what they say next to what is true. And the table of labels or
//! groups that all tests share.

use crate::desk::Desk;
use crate::plot::{Pane, SCALE, back, line, number, scale, step, ticks};
use crate::theme::*;
use crate::widgets::*;
use egui::{Align2, CursorIcon, Rect, ScrollArea, Sense, Stroke, Ui, pos2, vec2};
use reflexwright_studio::build::numbers;
use reflexwright_studio::data::Cut;

/// A label or a group with its windows and the mean of what counts.
pub struct Share {
    pub name: String,
    pub color: Option<egui::Color32>,
    pub windows: usize,
    pub mean: f32,
}

impl Desk {
    /// Sums up windows by label, or by group. A recording without a group stands for itself.
    pub fn shares_of(&self, labels: &[String], cuts: &[Cut], value: impl Fn(usize) -> f32) -> Vec<Share> {
        let mut out: Vec<Share> = if self.by_group { Vec::new() } else { labels.iter().map(|l| Share { name: l.clone(), color: Some(self.color(l)), windows: 0, mean: 0.0 }).collect() };
        for (i, cut) in cuts.iter().enumerate() {
            let at = if self.by_group {
                let Some(r) = self.project.data.recordings.get(cut.recording) else { continue };
                let name = if r.group.is_empty() { &r.name } else { &r.group };
                out.iter().position(|s| s.name == *name).unwrap_or_else(|| {
                    out.push(Share { name: name.clone(), color: None, windows: 0, mean: 0.0 });
                    out.len() - 1
                })
            } else {
                cut.class
            };
            out[at].windows += 1;
            out[at].mean += value(i);
        }
        out.retain(|s| s.windows > 0);
        out.iter_mut().for_each(|s| s.mean /= s.windows as f32);
        out
    }

    /// The table for it, with the switch between labels and groups. `show` gives the length of the
    /// bar and the text.
    pub fn shares_table(&mut self, ui: &mut Ui, rect: Rect, what: &str, rows: &[Share], show: impl Fn(f32) -> (f32, String)) {
        within(ui, rect, |ui| {
            ui.spacing_mut().item_spacing.y = 0.0;
            self.label_or_group(ui, "single windows");
            let table = Table::new(ui, &[(if self.by_group { "Group, the worst first" } else { "Label" }, 0.0), ("Windows", 66.0), (what, 170.0)]);
            ScrollArea::vertical().id_salt("shares").auto_shrink([false, false]).show_rows(ui, ROW - 1.0, rows.len(), |ui, range| {
                for s in &rows[range] {
                    let (bar, text) = show(s.mean);
                    let name = s.color.map_or_else(|| Cell::Text(s.name.clone()), |c| Cell::Class(c, s.name.clone()));
                    table.row(ui, false, &[name, Cell::Number(count(s.windows)), Cell::Meter(bar, text, SIGNAL)]);
                }
            });
        });
    }

    pub fn label_or_group(&mut self, ui: &mut Ui, note: &str) {
        let (bar, _) = ui.allocate_exact_size(vec2(ui.available_width(), 22.0), Sense::hover());
        title_at(ui.painter(), bar, "", note);
        within(ui, bar, |ui| {
            if let Some(i) = choice(ui, &["Each label", "Each group"], Some(self.by_group as usize)) {
                self.by_group = i == 1;
            }
        });
    }

    pub fn number_test(&mut self, ui: &mut Ui, rect: Rect) {
        let Some((build, trained)) = self.trained() else { return };
        let (Some(n), Some(t)) = (trained.model.number.clone(), self.tested.as_ref().filter(|t| t.build == build)) else { return };
        let e = t.scores.errors.unwrap_or_default();
        let known = numbers(&self.project.data);
        let real_of = |cut: &Cut| t.labels.get(cut.class).and_then(|l| known.iter().find(|k| k.0 == *l)).map_or(0.0, |k| k.1);
        let pairs: Vec<(f32, f32)> = t.cuts.iter().zip(&t.shares).map(|(c, s)| (real_of(c), s[0])).collect();
        let p = ui.painter().clone();
        let tiles = Rect::from_min_size(rect.min, vec2(rect.width(), 50.0));
        let values = [
            ("Off by, on average", n.write(e.mean), format!("{} windows", e.count)),
            ("Root mean square", n.write(e.root), "large mistakes count more".to_string()),
            ("Worst window", n.write(e.worst), String::new()),
            ("Variation explained", super::percent(e.explained), "0 % is always the mean".into()),
        ];
        within(ui, tiles, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 3.0;
                for (name, value, note) in &values {
                    tile(ui, (tiles.width() - 9.0) / 4.0, name, value, note);
                }
            });
        });
        let rest = Rect::from_min_max(pos2(rect.left(), tiles.bottom() + 3.0), rect.max);
        let half = vec2((rest.width() - 3.0) / 2.0, (rest.height() - 3.0) / 2.0);
        let part = |x: usize, y: usize| Rect::from_min_size(rest.min + vec2(x as f32 * (half.x + 3.0), y as f32 * (half.y + 3.0)), half);

        // What it said for every real number
        let a = Rect::from_min_size(rest.min, vec2(half.x, rest.height() * 0.62));
        back(&p, a);
        title_at(&p, Rect::from_min_size(a.min, vec2(a.width(), 22.0)), "What it said, and what is true", "on the line both are the same");
        let chart = Rect::from_min_max(a.min + vec2(8.0, 30.0), a.max - vec2(SCALE, 34.0));
        let (low, high) = pairs.iter().fold((n.range[0], n.range[1]), |(l, h), q| (l.min(q.0).min(q.1), h.max(q.0).max(q.1)));
        let air = (high - low).max(1e-6) * 0.05;
        let pane = Pane { rect: chart, x: [(low - air) as f64, (high + air) as f64], y: [low - air, high + air] };
        scale(&p, &pane, (chart.height() / 30.0) as usize);
        let most = (chart.width() / 60.0) as usize;
        for v in ticks(pane.x[0], pane.x[1], most) {
            p.vline(pane.px(v), chart.y_range(), Stroke::new(1.0, GRID));
            p.text(pos2(pane.px(v), chart.bottom() + 8.0), Align2::CENTER_CENTER, number(v, step(pane.x[1] - pane.x[0], most)), mono(10.0), FAINT);
        }
        let unit = if n.unit.is_empty() { String::new() } else { format!(", {}", n.unit) };
        p.text(pos2(chart.center().x, a.bottom() - 9.0), Align2::CENTER_CENTER, format!("true{unit}"), text(11.0), QUIET);
        p.text(chart.left_top() + vec2(4.0, 2.0), Align2::LEFT_TOP, format!("said{unit}"), text(11.0), QUIET);
        let place = |q: &(f32, f32)| pos2(pane.px(q.0 as f64), pane.py(q.1));
        p.line_segment([place(&(low, low)), place(&(high, high))], Stroke::new(1.0, QUIET));
        // Many windows have the same real number, so they stand side by side.
        let beside = |i: usize| ((i * 7919) % 97) as f32 / 97.0 * 10.0 - 5.0;
        let spots: Vec<egui::Pos2> = pairs.iter().enumerate().map(|(i, q)| place(q) + vec2(beside(i), 0.0)).collect();
        for at in &spots {
            p.circle_filled(*at, 2.0, fade(CLASSES[0], 0.5));
        }
        let mut open = None;
        let response = ui.interact(chart, ui.scope_id().with("pairs"), Sense::click()).on_hover_cursor(CursorIcon::Crosshair);
        let near = response.hover_pos().and_then(|m| (0..spots.len()).filter(|i| spots[*i].distance(m) < 9.0).min_by(|a, b| spots[*a].distance(m).total_cmp(&spots[*b].distance(m))));
        if let Some((i, r)) = near.and_then(|i| self.project.data.recordings.get(t.cuts[i].recording).map(|r| (i, r))) {
            p.circle_stroke(spots[i], 5.5, Stroke::new(1.5, INK));
            let start = t.cuts[i].start.max(0) as usize;
            if response.clicked() {
                open = Some((r.id, start, r.len()));
            }
            response.on_hover_text_at_pointer(format!("{} at {:.2} s\ntrue {}\nsaid {}", r.name, start as f32 / r.rate, n.write(pairs[i].0), n.write(pairs[i].1)));
        }

        // Each recording over time
        let b = Rect::from_min_max(pos2(rest.left(), a.bottom() + 3.0), pos2(a.right(), rest.bottom()));
        p.rect_filled(b, 0.0, PANEL);
        let mut own: Vec<(usize, Vec<usize>)> = Vec::new();
        for (i, cut) in t.cuts.iter().enumerate() {
            match own.iter_mut().find(|o| o.0 == cut.recording) {
                Some(o) => o.1.push(i),
                None => own.push((cut.recording, vec![i])),
            }
        }
        within(ui, b, |ui| {
            ui.spacing_mut().item_spacing.y = 0.0;
            title(ui, "Test recordings", "blue is what it said, grey what is true");
            ScrollArea::vertical().id_salt("said").auto_shrink([false, false]).show_rows(ui, 30.0, own.len(), |ui, rows| {
                for (recording, cuts) in &own[rows] {
                    let Some(r) = self.project.data.recordings.get(*recording) else { continue };
                    let (rect, response) = ui.allocate_exact_size(vec2(ui.available_width(), 30.0), Sense::click());
                    let p = ui.painter_at(rect);
                    if response.hovered() || response.has_focus() {
                        p.rect_filled(rect, 0.0, HOVER);
                    }
                    let name = short(&p, &r.name, text(TEXT), INK, 112.0);
                    p.galley(pos2(rect.left() + 8.0, rect.center().y - name.size().y / 2.0), name, INK);
                    let area = Rect::from_min_max(rect.min + vec2(126.0, 3.0), rect.max - vec2(94.0, 3.0));
                    let pane = Pane { rect: area, x: [0.0, r.len() as f64], y: [low - air, high + air] };
                    p.rect_filled(area, 0.0, CHART);
                    let over = |f: &dyn Fn(usize) -> f32| cuts.iter().map(|&i| (t.cuts[i].start.max(0) as f64 + trained.model.input.len as f64 / 2.0, f(i))).collect::<Vec<_>>();
                    line(&p, &pane, &over(&|i| pairs[i].0), QUIET, None, 1.0);
                    line(&p, &pane, &over(&|i| pairs[i].1), CLASSES[0], None, 1.5);
                    let off = cuts.iter().map(|&i| (pairs[i].1 - pairs[i].0).abs()).sum::<f32>() / cuts.len() as f32;
                    p.text(rect.right_center() - vec2(8.0, 0.0), Align2::RIGHT_CENTER, format!("off {}", n.short(off)), mono(10.5), QUIET);
                    response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, &r.name));
                    if response.clicked() {
                        open = Some((r.id, 0, r.len()));
                    }
                }
            });
        });

        let c = part(1, 0);
        p.rect_filled(c, 0.0, PANEL);
        let offs: Vec<f32> = pairs.iter().map(|q| (q.1 - q.0).abs()).collect();
        let mut rows = self.shares_of(&t.labels, &t.cuts, |i| offs[i]);
        if self.by_group {
            rows.sort_by(|a, b| b.mean.total_cmp(&a.mean));
        }

        let d = part(1, 1);
        p.rect_filled(d, 0.0, PANEL);
        let mut worst: Vec<usize> = (0..offs.len()).collect();
        worst.sort_by(|a, b| offs[*b].total_cmp(&offs[*a]));
        within(ui, d, |ui| {
            ui.spacing_mut().item_spacing.y = 0.0;
            title(ui, "Windows it got most wrong", "");
            let table = Table::new(ui, &[("Recording", 0.0), ("At", 66.0), ("True", 74.0), ("Said", 74.0), ("Off by", 74.0)]);
            ScrollArea::vertical().id_salt("worst").auto_shrink([false, false]).show_rows(ui, ROW - 1.0, worst.len().min(200), |ui, rows| {
                for &i in &worst[rows] {
                    let cut = t.cuts[i];
                    let Some(r) = self.project.data.recordings.get(cut.recording) else { continue };
                    let cells = [
                        Cell::Text(r.name.clone()),
                        Cell::Number(format!("{:.2} s", cut.start.max(0) as f32 / r.rate)),
                        Cell::Number(n.short(pairs[i].0)),
                        Cell::Number(n.short(pairs[i].1)),
                        Cell::Number(n.short(offs[i])),
                    ];
                    if table.row(ui, false, &cells).on_hover_text("Open it").clicked() {
                        open = Some((r.id, cut.start.max(0) as usize, r.len()));
                    }
                }
            });
        });
        let top = rows.iter().map(|r| r.mean).fold(1e-9, f32::max);
        self.shares_table(ui, c, "Off by, on average", &rows, |v| (v / top, n.short(v)));
        if let Some((id, start, len)) = open {
            self.open_at(id, start, len);
        }
    }
}
