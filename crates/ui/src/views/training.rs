//! The network, how it learned, and how well.

use crate::desk::{Desk, View};
use crate::plot::{Pane, SCALE, back, line, number, scale_around, step, tag, ticks};
use crate::theme::*;
use crate::widgets::*;
use egui::{Align2, Color32, Mesh, Painter, Rect, Sense, Shape, Stroke, StrokeKind, Ui, pos2, vec2};
use reflexwright_engine::features::{Extractor, Scratch};
use reflexwright_engine::math::softmax;
use reflexwright_engine::net::{Kind, Memory, Net};
use reflexwright_studio::build::Trained;
use reflexwright_studio::cost::{Stage, stages};
use reflexwright_studio::recipe::Goal;

/// The network of a build, with everything that goes on inside of it.
pub struct Glass {
    net: Net,
    memory: Memory,
    extractor: Extractor,
    scratch: Scratch,
    features: Vec<f32>,
    window: Vec<f32>,
    pub stages: Vec<Stage>,
    shares: Vec<f32>,
}

impl Glass {
    fn new(t: &Trained) -> Result<Self, String> {
        let net = t.network()?;
        let extractor = Extractor::new(&t.model.block, t.model.input)?;
        Ok(Self {
            memory: net.memory(),
            stages: stages(&net),
            features: vec![0.0; extractor.len()],
            window: vec![0.0; t.model.input.len * t.model.input.axes],
            scratch: Scratch::default(),
            shares: vec![0.0; net.outputs],
            extractor,
            net,
        })
    }

    fn run(&mut self, t: &Trained) {
        self.extractor.run(&self.window, &mut self.features, &mut self.scratch);
        t.model.scaler.apply(&mut self.features);
        self.shares.copy_from_slice(self.net.forward(&self.features, &mut self.memory, None));
        match &t.model.number {
            Some(n) => self.shares[0] = self.shares[0] * n.spread + n.middle,
            None => softmax(&mut self.shares),
        }
    }
}

impl Desk {
    pub fn training_view(&mut self, ui: &mut Ui, rect: Rect) {
        let training = self.job.as_ref().is_some_and(|j| j.name == "Training");
        if self.project.active.is_none() && !training && self.epochs.is_empty() {
            return empty(ui, rect, "No build yet", "Press Train or F5. It needs recordings with at least two different labels");
        }
        let p = ui.painter().clone();
        let mut y = rect.top();
        // Numbers
        let tiles = Rect::from_min_size(rect.min, vec2(rect.width(), 50.0));
        if let Some((build, t)) = self.trained() {
            let tested = self.tested.as_ref().filter(|x| x.build == build && x.scores.total() > 0).map(|x| super::result(&t.model, &x.scores));
            let outline = t.model.anomaly.as_ref();
            let need = self.cost.as_ref().map(|c| c.1).unwrap_or_default();
            let ms = self.board().time(&need);
            let watches = t.model.goal() == Goal::Normal;
            let values = [
                ("Test recordings", tested.unwrap_or("-".into()), if watches { "normal" } else { "never seen" }),
                (if watches { "Judged in turns" } else { "Held back" }, super::result(&t.model, &t.held), if watches { "normal" } else { "8 bit" }),
                match outline {
                    Some(a) if watches => ("Groups", format!("{}", a.reach.len()), if a.shapes.is_empty() { "round" } else { "shaped" }),
                    _ => ("Before rounding", super::result(&t.model, &t.held_full), "32 bit"),
                },
                match outline {
                    Some(a) if watches => ("Watched", count(a.width()), "features"),
                    _ => ("Weights", count(t.params.len()), "numbers"),
                },
                ("Memory", bytes(need.ram), "on the chip"),
                ("One answer", format!("{ms:.1} ms"), "estimated"),
            ];
            within(ui, tiles, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 3.0;
                    let w = (tiles.width() - 15.0) / 6.0;
                    for (name, value, note) in values {
                        tile(ui, w, name, &value, note);
                    }
                });
            });
            y = tiles.bottom() + 3.0;
        }

        if !training && self.trained().is_some_and(|t| t.1.model.goal() == Goal::Normal) {
            return self.watch_training(ui, Rect::from_min_max(pos2(rect.left(), y), rect.max));
        }

        // The network
        if self.trained().is_some_and(|t| t.1.model.goal() != Goal::Normal) {
            let area = Rect::from_min_size(pos2(rect.left(), y), vec2(rect.width(), (rect.height() * 0.34).clamp(150.0, 260.0)));
            self.network(ui, area);
            y = area.bottom() + 3.0;
        }

        // How it learned
        let rest = Rect::from_min_max(pos2(rect.left(), y), rect.max);
        let left = Rect::from_min_max(rest.min, pos2(rest.left() + (rest.width() * 0.52).round(), rest.bottom()));
        let right = Rect::from_min_max(pos2(left.right() + 3.0, rest.top()), rest.max);
        let epochs = if training || self.trained().is_none() { self.epochs.clone() } else { self.trained().map(|t| t.1.epochs.clone()).unwrap_or_default() };
        let most = if training { self.project.recipe.training.epochs } else { epochs.len() }.max(2);
        let half = (left.height() - 3.0) / 2.0;
        let number_goal = if training { self.project.recipe.goal } else { self.trained().map_or(Goal::Kinds, |t| t.1.model.goal()) } == Goal::Number;
        for (i, name) in ["Loss", if number_goal { "Explained, %" } else { "Right answers, %" }].into_iter().enumerate() {
            let part = Rect::from_min_size(pos2(left.left(), left.top() + i as f32 * (half + 3.0)), vec2(left.width(), half));
            back(&p, part);
            let own: Vec<(f64, f32)> = epochs.iter().enumerate().map(|(k, e)| ((k + 1) as f64, if i == 0 { e.loss } else { e.accuracy * 100.0 })).collect();
            let held: Vec<(f64, f32)> = epochs.iter().enumerate().map(|(k, e)| ((k + 1) as f64, if i == 0 { e.held_loss } else { e.held_accuracy * 100.0 })).collect();
            let inner = Rect::from_min_max(part.min + vec2(0.0, 22.0), part.max - vec2(SCALE, 16.0));
            let all = own.iter().chain(&held).map(|q| q.1);
            let (low, high) = all.fold((f32::MAX, f32::MIN), |(a, b), v| (a.min(v), b.max(v)));
            let y = if i == 0 { [0.0, if high > 0.0 { high * 1.05 } else { 1.0 }] } else { [(low - 4.0).clamp(0.0, 90.0), 101.0] };
            let pane = Pane { rect: inner, x: [1.0, most as f64], y };
            scale_around(&p, &pane, (inner.height() / 26.0) as usize, held.last().map(|h| pane.py(h.1)));
            for t in ticks(1.0, most as f64, (inner.width() / 70.0) as usize) {
                p.vline(pane.px(t), inner.y_range(), Stroke::new(1.0, GRID));
                p.text(pos2(pane.px(t) + 3.0, inner.bottom() + 8.0), Align2::LEFT_CENTER, number(t, step(most as f64, 8)), mono(10.0), FAINT);
            }
            p.text(part.min + vec2(8.0, 11.0), Align2::LEFT_CENTER, name, medium(TEXT), INK);
            let mut x = part.min.x + 130.0;
            for (color, word) in [(CLASSES[0], "training"), (CLASSES[1], "held back")] {
                p.hline(x..=x + 14.0, part.top() + 11.0, Stroke::new(2.0, color));
                x = p.text(pos2(x + 19.0, part.top() + 11.0), Align2::LEFT_CENTER, word, text(11.0), QUIET).right() + 14.0;
            }
            line(&p, &pane, &own, CLASSES[0], None, 2.0);
            line(&p, &pane, &held, CLASSES[1], None, 2.0);
            let response = ui.interact(inner, ui.scope_id().with(("curve", i)), Sense::hover());
            if let (Some(q), false) = (response.hover_pos(), epochs.is_empty()) {
                let k = (pane.at(q.x).round() as usize).clamp(1, epochs.len());
                p.vline(pane.px(k as f64), inner.y_range(), Stroke::new(1.0, fade(INK, 0.5)));
                let (a, b) = (own[k - 1].1, held[k - 1].1);
                p.circle_filled(pos2(pane.px(k as f64), pane.py(a)), 4.0, CLASSES[0]);
                p.circle_filled(pos2(pane.px(k as f64), pane.py(b)), 4.0, CLASSES[1]);
                response.on_hover_text_at_pointer(format!("epoch {k}\ntraining {a:.3}\nheld back {b:.3}"));
            } else if let Some(&(_, v)) = held.last() {
                tag(&p, &pane, pane.py(v), &format!("{v:.2}"), CLASSES[1]);
            }
        }

        // What it mixes up
        back(&p, right);
        let bar = Rect::from_min_size(right.min, vec2(right.width(), 22.0));
        let Some((_, t)) = self.trained() else {
            return empty(ui, right, "Training", "Mix-ups are shown here when it is done");
        };
        title_at(&p, bar, "Held back windows: what was taken for what", &format!("{} windows", t.held.total()));
        if let (Some(n), Some(small), Some(full)) = (t.model.number.clone(), t.held.errors, t.held_full.errors) {
            title_at(&p, bar, "Held back windows: how far off", &format!("{} windows", small.count));
            within(ui, Rect::from_min_max(pos2(right.left(), bar.bottom()), right.max), |ui| {
                ui.spacing_mut().item_spacing.y = 0.0;
                let table = Table::new(ui, &[("", 0.0), ("32 bit", 110.0), ("8 bit, as on the chip", 140.0)]);
                for (name, a, b) in [
                    ("Off by, on average", n.write(full.mean), n.write(small.mean)),
                    ("Root mean square", n.write(full.root), n.write(small.root)),
                    ("Worst window", n.write(full.worst), n.write(small.worst)),
                    ("Variation explained", super::percent(full.explained), super::percent(small.explained)),
                ] {
                    table.row(ui, false, &[Cell::Text(name.into()), Cell::Number(a), Cell::Number(b)]);
                }
                ui.add_space(6.0);
                table.note(ui, "The test shows it for every single number.");
            });
            return;
        }
        let (classes, table) = (t.model.classes.clone(), t.held.table.clone());
        let colors: Vec<Color32> = classes.iter().map(|c| self.color(c)).collect();
        let area = Rect::from_min_max(pos2(right.left() + 6.0, bar.bottom() + 6.0), right.max - vec2(6.0, 6.0));
        confusion(ui, area, &classes, &table, &colors);
    }

    /// The layers as blocks of cells, lit up by what goes on in them right now.
    fn network(&mut self, ui: &mut Ui, rect: Rect) {
        let p = ui.painter().clone();
        back(&p, rect);
        let Some(build) = self.project.active else { return };
        let Some(t) = self.project.builds.get(build) else { return };
        if self.glass.as_ref().is_none_or(|g| g.0 != build) {
            self.glass = Glass::new(t).ok().map(|g| (build, g));
        }
        let Some((_, glass)) = &mut self.glass else { return };
        // The newest window of the sensor, or the one under the cursor.
        let input = t.model.input;
        let live = self.live.connection.is_some() && self.live.ready && self.live.silent.is_none();
        let end = self.live.end() - self.live.first;
        let source = if live && end >= input.len {
            let from = (end - input.len) * input.axes;
            glass.window.copy_from_slice(&self.live.readings[from..from + input.len * input.axes]);
            "live, from the sensor".to_string()
        } else if let Some(r) = self.selected.and_then(|id| self.project.data.recordings.iter().find(|r| r.id == id)).filter(|r| r.axes.len() == input.axes) {
            r.copy(self.cursor as isize, &mut glass.window);
            format!("{} at {:.2} s", r.name, self.cursor as f32 / r.rate)
        } else {
            String::new()
        };
        glass.run(t);
        title_at(&p, Rect::from_min_size(rect.min, vec2(rect.width(), 22.0)), "Inside the network", &if source.is_empty() { source.clone() } else { format!("light lines push, orange lines hold back      {source}") });

        let shown: Vec<usize> = (0..glass.stages.len()).filter(|&i| !glass.stages[i].name.starts_with("Drop")).collect();
        let body = Rect::from_min_max(rect.min + vec2(10.0, 30.0), rect.max - vec2(150.0, 6.0));
        let slot = body.width() / shown.len() as f32;
        let tall = body.height() - 44.0;
        let mut before: Option<(Rect, egui::Vec2, usize)> = None;
        for (k, &i) in shown.iter().enumerate() {
            let s = &glass.stages[i];
            let values = &glass.memory.values[i];
            let last = k + 1 == shown.len();
            let (steps, channels) = s.shape;
            // A single step is a list, which fits better in several columns.
            let (columns, rows) = if steps == 1 { (channels.div_ceil(24), channels.min(24)) } else { (steps, channels) };
            let cell = vec2(((slot - 26.0) / columns as f32).min(11.0), (tall / rows as f32).min(if last { 24.0 } else { 11.0 }));
            let size = vec2(cell.x * columns as f32, cell.y * rows as f32);
            let area = Rect::from_center_size(pos2(body.left() + (k as f32 + 0.5) * slot, body.top() + tall / 2.0), size);
            if let Some((b, old, j)) = before {
                let op = &glass.net.ops[i - 1];
                if matches!(op.kind, Kind::Dense) {
                    // Every line is a weight times what comes in. Only the strongest are drawn.
                    let (x, w) = (&glass.memory.values[i - 1], &glass.net.params[op.weights.clone()]);
                    let mut flow: Vec<(f32, usize)> = w.iter().enumerate().map(|(n, w)| (w * x[n % x.len()], n)).collect();
                    let most = 110.min(flow.len());
                    flow.select_nth_unstable_by(most - 1, |a, b| b.0.abs().total_cmp(&a.0.abs()));
                    flow.truncate(most);
                    let top = flow.iter().fold(1e-6f32, |a, v| a.max(v.0.abs()));
                    flow.sort_by(|a, b| a.0.abs().total_cmp(&b.0.abs()));
                    let from = glass.stages[j].shape;
                    for (v, n) in flow {
                        let (a, z) = (cell_of(n % x.len(), from, b, old), cell_of(n / x.len(), s.shape, area, cell));
                        let color = if v > 0.0 { SIGNAL } else { CLASSES[1] };
                        let (a, z) = (pos2(b.right() + 2.0, a.y), pos2(area.left() - 2.0, z.y));
                        p.line_segment([a, z], Stroke::new(1.0, mix(CHART, color, 0.08 + 0.75 * v.abs() / top)));
                    }
                } else {
                    for (from, to) in [(b.right_top(), area.left_top()), (b.right_bottom(), area.left_bottom())] {
                        p.line_segment([from + vec2(3.0, 0.0), to - vec2(3.0, 0.0)], Stroke::new(1.0, LINE));
                    }
                }
            }
            before = Some((area, cell, i));
            let top = values.iter().fold(1e-6f32, |a, v| a.max(v.abs()));
            let shade = |v: f32| if k == 0 { heat(0.35 + v / 6.0) } else if last { heat(0.0) } else { heat(0.08 + 0.92 * (v / top).max(0.0)) };
            cells(&p, area, cell, columns, rows, |column, row| {
                let at = if steps == 1 { column * 24 + row } else { column * channels + (rows - 1 - row) };
                values.get(at).map(|v| shade(*v))
            });
            p.rect_stroke(area.expand(1.0), 0.0, Stroke::new(1.0, LINE), StrokeKind::Outside);
            let text_at = pos2(area.center().x, body.top() + tall + 10.0);
            p.text(text_at, Align2::CENTER_CENTER, if last { "Answer" } else { &s.name }, medium(11.5), INK);
            let shape = if steps == 1 { format!("{channels}") } else { format!("{steps} x {channels}") };
            p.text(text_at + vec2(0.0, 14.0), Align2::CENTER_CENTER, shape, mono(10.0), QUIET);
            if s.weights > 0 {
                p.text(text_at + vec2(0.0, 27.0), Align2::CENTER_CENTER, format!("{} w", count(s.weights)), mono(10.0), FAINT);
            }
            let hint = ui.interact(area.expand(4.0), ui.scope_id().with(("stage", i)), Sense::hover());
            hint.on_hover_text(format!("{}\n{} steps x {} channels\n{} weights\n{} multiplications", s.name, steps, channels, s.weights, s.work));
            if last {
                // The answer: a bar for every label.
                if let Some(n) = &t.model.number {
                    let v = glass.shares[0];
                    p.rect_filled(area, 0.0, amount((v - n.range[0]) / (n.range[1] - n.range[0]).max(1e-9)));
                    if !source.is_empty() {
                        p.text(area.right_center() + vec2(12.0, 0.0), Align2::LEFT_CENTER, n.write(v), medium(17.0), INK);
                    }
                }
                for (c, share) in glass.shares.iter().enumerate().filter(|_| t.model.number.is_none()) {
                    let y = area.top() + (c as f32 + 0.5) * cell.y;
                    let label = &t.model.classes[c];
                    let color = if self.project.quiet.contains(label) {
                        NOTHING
                    } else {
                        let place = self.project.order.iter().filter(|l| !self.project.quiet.contains(l)).position(|l| l == label);
                        place.and_then(|p| CLASSES.get(p)).copied().unwrap_or(NOTHING)
                    };
                    p.rect_filled(Rect::from_min_size(pos2(area.left(), y - cell.y / 2.0 + 0.5), vec2(size.x, cell.y - 1.0)), 0.0, mix(CHART, color, 0.15 + 0.85 * share));
                    if cell.y >= 9.0 {
                        let x = area.right() + 9.0;
                        let name = p.with_clip_rect(Rect::from_min_max(pos2(x, y - 9.0), pos2(rect.right() - 48.0, y + 9.0)));
                        name.text(pos2(x, y), Align2::LEFT_CENTER, label, text(11.5), if *share > 0.5 { INK } else { QUIET });
                        p.text(pos2(rect.right() - 8.0, y), Align2::RIGHT_CENTER, format!("{:.1}%", share * 100.0), mono(10.5), if *share > 0.5 { INK } else { QUIET });
                    }
                }
            }
        }
        if source.is_empty() && self.view == View::Training {
            p.text(body.center(), Align2::CENTER_CENTER, "Connect a sensor or select a recording to see it work", text(TEXT), QUIET);
        }
    }
}

/// The middle of the cell for one number of a layer.
fn cell_of(i: usize, (steps, channels): (usize, usize), area: Rect, cell: egui::Vec2) -> egui::Pos2 {
    let (column, row) = if steps == 1 { (i / 24, i % 24) } else { (i / channels, channels - 1 - i % channels) };
    area.min + vec2((column as f32 + 0.5) * cell.x, (row as f32 + 0.5) * cell.y)
}

fn cells(p: &Painter, area: Rect, cell: egui::Vec2, columns: usize, rows: usize, color: impl Fn(usize, usize) -> Option<Color32>) {
    let mut mesh = Mesh::default();
    // Only cells that are large enough get a gap.
    let gap = vec2(if cell.x > 4.0 { 1.0 } else { 0.0 }, if cell.y > 4.0 { 1.0 } else { 0.0 });
    for c in 0..columns {
        for r in 0..rows {
            if let Some(fill) = color(c, r) {
                let at = area.min + vec2(c as f32 * cell.x, r as f32 * cell.y);
                mesh.add_colored_rect(Rect::from_min_size(at, cell - gap), fill);
            }
        }
    }
    p.add(Shape::mesh(mesh));
}
