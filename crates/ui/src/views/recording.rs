//! One recording with its labels: look, select, name.

use super::strip::{Strip, draw};
use crate::command::quote;
use crate::desk::Desk;
use crate::icons::Icon;
use crate::plot::{Pane, Spectrum, reach, wave};
use crate::theme::*;
use crate::widgets::*;
use egui::{CursorIcon, Key, Rect, Sense, Stroke, StrokeKind, Ui, pos2, vec2};
use crate::live::Moment;
use reflexwright_studio::recipe::Goal;
use reflexwright_studio::rehearse;

impl Desk {
    pub fn recording_view(&mut self, ui: &mut Ui, rect: Rect) {
        let Some(r) = self.recording().cloned() else {
            return empty(ui, rect, "No recording is selected", "Record something in the Live view, or import files");
        };
        let playing = self.player.as_ref().map(|p| p.at() as f64);
        let head = Rect::from_min_size(rect.min, vec2(rect.width(), 33.0));
        let foot = Rect::from_min_max(pos2(rect.left(), rect.bottom() - 36.0), rect.max);
        let body = Rect::from_min_max(pos2(rect.left(), head.bottom() + 3.0), pos2(rect.right(), foot.top() - 3.0));
        self.recording_head(ui, head, &r);

        let len = r.len() as f64;
        let least = (r.rate * 0.05) as f64;
        self.zoom[1] = self.zoom[1].clamp(least.min(len), len);
        self.zoom[0] = self.zoom[0].clamp(0.0, self.zoom[1] - least.min(len));
        // While it plays, the view follows.
        if let Some(at) = playing {
            let size = self.zoom[1] - self.zoom[0];
            if at > self.zoom[1] - size * 0.04 && self.zoom[1] < len {
                let from = (at - size * 0.1).min(len - size).max(0.0);
                self.zoom = [from, from + size];
            }
        }
        let view = self.zoom;

        if self.spectrum.as_ref().is_none_or(|s| s.0 != r.id) {
            let mut s = Spectrum::new(r.rate, r.axes.len());
            s.grow(&r.samples, 0);
            self.spectrum = Some((r.id, s));
        }

        // What the active build makes of it.
        let (mut lanes, mut marks, mut note) = (Vec::new(), Vec::new(), None);
        if let Some((build, model)) = self.model() {
            if model.axes.len() == r.axes.len() && (model.input.rate / r.rate - 1.0).abs() < 0.03 {
                let (samples, m) = (r.samples.clone(), model.clone());
                let answers = self.played.get((r.id, build), ui.ctx(), move || rehearse::play(&samples, &m).unwrap_or_default());
                if let Some(answers) = answers {
                    let mut listener = model.listener(&model.listening);
                    let moments: Vec<Moment> = answers
                        .iter()
                        .enumerate()
                        .filter(|(_, a)| a.shares.len() == model.classes.len() || model.goal() == Goal::Normal)
                        .map(|(k, a)| {
                            let (heard, event) = listener.push(&a.shares, a.unusual);
                            Moment { at: model.input.len + k * model.stride, mean: listener.mean.clone(), unusual: a.unusual, heard, event }
                        })
                        .collect();
                    (lanes, marks) = self.lanes(&model, &moments.iter().collect::<Vec<_>>(), &r.spans);
                }
            } else {
                note = Some("The active build is for another kind of data".to_string());
            }
        }

        let spans: Vec<_> = r.spans.iter().map(|s| (s.clone(), self.color(&s.label))).collect();
        let strip = Strip {
            samples: &r.samples,
            first: 0,
            axes: &r.axes,
            rate: r.rate,
            view,
            spans: &spans,
            picked: self.span,
            range: self.range,
            lanes,
            threshold: self.project.recipe.listening.threshold,
            marks,
            note,
            live: false,
        };
        let placed = draw(ui.painter(), body, &strip, self.spectrum.as_mut().map(|s| &mut s.1), self.cross);

        if let Some(at) = playing.filter(|a| (view[0]..=view[1]).contains(a)) {
            ui.painter().vline(placed.time.px(at), placed.all.y_range(), Stroke::new(1.5, GOOD));
        }

        // Select with the mouse, zoom with the wheel.
        let response = ui.interact(placed.all, ui.scope_id().with("wave"), Sense::click_and_drag()).on_hover_cursor(CursorIcon::Crosshair);
        self.cross = response.hover_pos().map(|q| placed.time.at(q.x));
        let reading = |x: f32| placed.time.at(x).clamp(0.0, len) as usize;
        if let Some(at) = response.interact_pointer_pos() {
            if response.drag_started() {
                let from = reading(at.x - response.drag_delta().x);
                (self.range, self.span) = (Some((from, from)), None);
                ui.data_mut(|d| d.insert_temp(response.id, from));
            } else if response.dragged() {
                let from = ui.data(|d| d.get_temp::<usize>(response.id)).unwrap_or(0);
                let to = reading(at.x);
                self.range = Some((from.min(to), from.max(to)));
            } else if response.clicked() {
                self.range = None;
                self.cursor = reading(at.x);
                self.span = r.spans.iter().position(|s| (s.from..s.to).contains(&self.cursor));
            }
        }
        if response.drag_stopped() {
            // A part of a few readings is a click with a shaky hand.
            self.range = self.range.filter(|(a, b)| (b - a) as f32 > r.rate * 0.02);
        }
        if response.hovered() {
            let (turned, wiped, shift) = ui.input(|i| (i.smooth_scroll_delta().y, i.smooth_scroll_delta().x, i.modifiers.shift));
            let size = view[1] - view[0];
            if turned != 0.0 && !shift {
                let at = self.cross.unwrap_or(view[0]);
                let new = (size * (-turned as f64 * 0.004).exp()).clamp(least.min(len), len);
                let share = (at - view[0]) / size;
                let from = (at - share * new).clamp(0.0, len - new);
                self.zoom = [from, from + new];
            } else if wiped != 0.0 || shift && turned != 0.0 {
                let step = -(wiped + if shift { turned } else { 0.0 }) as f64 / placed.all.width() as f64 * size;
                let from = (view[0] + step).clamp(0.0, len - size);
                self.zoom = [from, from + size];
            }
        }
        self.drag_labels(ui, &placed, &r);

        // The whole recording, with the visible part marked.
        let p = ui.painter();
        p.rect_filled(foot, 0.0, CHART);
        let all = Pane { rect: foot.shrink2(vec2(0.0, 5.0)), x: [0.0, len], y: reach(&r.samples, r.axes.len(), 0, 0, [0.0, len]) };
        for (s, color) in &spans {
            let area = Rect::from_x_y_ranges(all.px(s.from as f64)..=all.px(s.to as f64), foot.bottom() - 4.0..=foot.bottom() - 1.0);
            p.rect_filled(area, 0.0, *color);
        }
        wave(p, &all, &r.samples, r.axes.len(), 0, 0, QUIET);
        let window = Rect::from_x_y_ranges(all.px(view[0])..=all.px(view[1]), foot.y_range());
        for side in [Rect::from_min_max(foot.min, pos2(window.left(), foot.bottom())), Rect::from_min_max(pos2(window.right(), foot.top()), foot.max)] {
            p.rect_filled(side, 0.0, fade(GAP, 0.62));
        }
        p.rect_stroke(window, 0.0, Stroke::new(1.0, QUIET), StrokeKind::Inside);
        let response = ui.interact(foot, ui.scope_id().with("overview"), Sense::click_and_drag());
        if let Some(at) = response.interact_pointer_pos() {
            let size = view[1] - view[0];
            let from = (all.at(at.x) - size / 2.0).clamp(0.0, len - size);
            self.zoom = [from, from + size];
        }
    }

    /// The edges of a label can be pulled, and a click on its name selects it.
    fn drag_labels(&mut self, ui: &mut Ui, placed: &super::strip::Placed, r: &reflexwright_studio::data::Recording) {
        for (i, s) in r.spans.iter().enumerate() {
            let (a, b) = (placed.time.px(s.from as f64), placed.time.px(s.to as f64));
            let area = Rect::from_x_y_ranges(a.max(placed.band.left())..=b.min(placed.band.right()), placed.band.y_range());
            if area.width() <= 0.0 {
                continue;
            }
            if ui.interact(area, ui.scope_id().with(("span", i)), Sense::click()).clicked() {
                (self.span, self.range) = (Some(i), None);
            }
            for (edge, x) in [a, b].into_iter().enumerate() {
                if !placed.band.x_range().expand(1.0).contains(x) {
                    continue;
                }
                let grip = Rect::from_center_size(pos2(x, placed.band.center().y), vec2(8.0, placed.band.height()));
                let response = ui.interact(grip, ui.scope_id().with(("edge", i, edge)), Sense::drag()).on_hover_cursor(CursorIcon::ResizeHorizontal);
                if response.drag_started() {
                    self.remember();
                }
                if let Some(at) = response.interact_pointer_pos().filter(|_| response.dragged()) {
                    let to = placed.time.at(at.x).clamp(0.0, r.len() as f64) as usize;
                    let least = (r.rate * 0.02).max(2.0) as usize;
                    let id = r.id;
                    let spans = self.project.data.recordings.iter_mut().find(|r| r.id == id).map(|r| &mut r.spans);
                    if let Some(s) = spans.and_then(|s| s.get_mut(i)) {
                        if edge == 0 { s.from = to.min(s.to.saturating_sub(least)) } else { s.to = to.max(s.from + least).min(r.len()) }
                    }
                    self.revision += 1;
                }
            }
        }
    }

    fn recording_head(&mut self, ui: &mut Ui, rect: Rect, r: &reflexwright_studio::data::Recording) {
        ui.painter().rect_filled(rect, 0.0, PANEL);
        let mut run = None;
        within(ui, rect.shrink2(vec2(8.0, 5.0)), |ui| {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new(&r.name).font(medium(13.0)).color(INK));
                let selected = match (self.span.and_then(|i| r.spans.get(i)), self.range) {
                    (Some(s), _) => format!("{}, {:.2} s", s.label, (s.to - s.from) as f32 / r.rate),
                    (_, Some((a, b))) => format!("selected {:.2} s", (b - a) as f32 / r.rate),
                    _ if self.marked().len() > 1 => format!("and {} more are selected", self.marked().len() - 1),
                    _ if r.group.is_empty() => format!("{:.1} s, {} Hz, {}", r.seconds(), r.rate, r.source),
                    _ => format!("{:.1} s, {} Hz, group {}", r.seconds(), r.rate, r.group),
                };
                ui.label(egui::RichText::new(selected).font(mono(10.5)));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let heard = self.player.is_some();
                    let play = |ui: &mut Ui| tool(ui, if heard { Icon::Stop } else { Icon::Play }, if heard { "Stop" } else { "Play" }, r.rate >= 400.0, "Play the selected part, or from the last click on (Space)");
                    if r.id > u64::MAX - 2 {
                        // A stream of the rehearsal can only be looked at and heard.
                        if play(ui) {
                            run = Some("play".to_string());
                        }
                        return;
                    }
                    if tool(ui, Icon::Delete, "", true, if self.span.is_some() { "Delete this label (Del)" } else { "Delete this recording (Del)" }) {
                        run = Some("delete".to_string());
                    }
                    if let Some(i) = choice(ui, &["Training", "Test"], Some(r.test as usize))
                        && (i == 1) != r.test
                    {
                        run = Some(format!("mark {}", if i == 1 { "test" } else { "training" }));
                    }
                    ui.add_space(4.0);
                    if play(ui) {
                        run = Some("play".into());
                    }
                    ui.add_space(8.0);
                    if tool(ui, Icon::Find, "Loud moments", true, "Find the moments in which something happens, and label each of them") {
                        run = Some(if self.label.trim().is_empty() { "cut".into() } else { format!("cut {}", quote(self.label.trim())) });
                    }
                    let what = if self.marked().len() > 1 { "Label them" } else if self.span.is_some() { "Rename label" } else if self.range.is_some() { "Label selection" } else { "Label all" };
                    let go = tool(ui, Icon::Test, what, !self.label.trim().is_empty(), "Give it the label in the field (Enter)");
                    let typed = ui.add(field(&mut self.label, "label", 120.0));
                    let enter = typed.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));
                    if (go || enter) && !self.label.trim().is_empty() {
                        run = Some(format!("label {}", quote(self.label.trim())));
                    }
                });
            });
        });
        if let Some(line) = run {
            self.run(&line);
        }
    }
}
