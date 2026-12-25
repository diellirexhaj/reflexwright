//! The left side: values of the sensor, labels, recordings.

use crate::desk::{Desk, View};
use crate::icons::Icon;
use crate::theme::*;
use crate::widgets::*;
use egui::{Align2, Rect, ScrollArea, Sense, Stroke, Ui, pos2, vec2};

impl Desk {
    pub fn navigator(&mut self, ui: &mut Ui) {
        ui.spacing_mut().item_spacing.y = 0.0;
        self.watch(ui);
        self.labels(ui);
        self.recordings(ui);
    }

    /// The axes of the sensor with their numbers, like quotes.
    fn watch(&mut self, ui: &mut Ui) {
        title(ui, "Sensor", &if self.live.ready { format!("{} Hz", self.live.rate) } else { String::new() });
        let table = Table::new(ui, &[("Axis", 56.0), ("Now", 62.0), ("Strength", 62.0), ("", 0.0)]);
        if !self.live.ready {
            table.note(ui, "not connected");
            return;
        }
        let axes = self.live.axes.len();
        let end = self.live.end() - self.live.first;
        let from = end.saturating_sub((self.live.rate * 1.5) as usize);
        for a in 0..axes {
            let part = &self.live.readings[from * axes..end * axes];
            let mut values = part.iter().skip(a).step_by(axes);
            let n = (part.len() / axes).max(1);
            let mean = values.clone().sum::<f32>() / n as f32;
            let rms = (values.clone().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n as f32).sqrt();
            // The largest of every few readings, so that short peaks stay visible.
            let hop = n.div_ceil(60).max(1);
            let few: Vec<f32> = values.clone().copied().collect::<Vec<_>>().chunks(hop).map(|c| c.iter().fold(c[0], |a, v| if v.abs() > a.abs() { *v } else { a })).collect();
            let now = values.next_back().copied().unwrap_or(0.0);
            let digits = |v: f32| if v.abs() >= 100.0 { format!("{v:.1}") } else { format!("{v:.3}") };
            table.row(ui, false, &[Cell::Text(self.live.axes[a].clone()), Cell::Number(digits(now)), Cell::Number(digits(rms)), Cell::Line(few)]);
        }
    }

    fn labels(&mut self, ui: &mut Ui) {
        ui.add_space(3.0);
        let labels = self.project.data.labels();
        title(ui, "Labels", &format!("{}", labels.len()));
        let table = Table::new(ui, &[("Label", 0.0), ("Training", 64.0), ("Test", 52.0)]);
        if labels.is_empty() {
            table.note(ui, "nothing recorded yet");
        }
        let mut run = None;
        for name in self.project.order.clone() {
            let Some(a) = labels.get(&name) else { continue };
            let color = self.color(&name);
            let quiet = self.project.quiet.contains(&name);
            let shown = if quiet { format!("{name}  (quiet)") } else { name.clone() };
            let seconds = |s: f32| if s == 0.0 { "-".into() } else { format!("{s:.0} s") };
            let chosen = self.label == name;
            let response = table.row(ui, chosen, &[Cell::Class(color, shown), Cell::Number(seconds(a.training_seconds)), Cell::Number(seconds(a.test_seconds))]);
            if response.clicked() {
                self.label = if chosen { String::new() } else { name.clone() };
            }
            response.context_menu(|ui| {
                let text = if quiet { "Something happens here" } else { "This means that nothing happens" };
                if ui.button(text).clicked() {
                    run = Some(format!("quiet {}", crate::command::quote(&name)));
                    ui.close();
                }
                if ui.button("Rename...").clicked() {
                    self.line = format!("rename {} ", crate::command::quote(&name));
                    ui.memory_mut(|m| m.request_focus(egui::Id::unique("command")));
                    ui.close();
                }
            });
        }
        if let Some(line) = run {
            self.run(&line);
        }
    }

    fn recordings(&mut self, ui: &mut Ui) {
        ui.add_space(3.0);
        let count = self.project.data.recordings.len();
        title(ui, "Recordings", &format!("{count}"));
        let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 27.0), Sense::hover());
        within(ui, rect.shrink2(vec2(5.0, 3.0)), |ui| {
            ui.add(field(&mut self.filter, "filter by name or label", rect.width() - 22.0));
        });
        let wanted = self.filter.trim().to_lowercase();
        let shown: Vec<usize> = self
            .project
            .data
            .recordings
            .iter()
            .enumerate()
            .filter(|(_, r)| wanted.is_empty() || r.name.to_lowercase().contains(&wanted) || r.spans.iter().any(|s| s.label.to_lowercase().contains(&wanted)))
            .map(|(i, _)| i)
            .collect();
        let high = 26.0;
        let mut pick = None;
        let mut run = None;
        let marked = self.marked();
        ScrollArea::vertical().auto_shrink([false, false]).show_rows(ui, high, shown.len(), |ui, rows| {
            for i in rows {
                let r = &self.project.data.recordings[shown[i]];
                let (rect, response) = ui.allocate_exact_size(vec2(ui.available_width(), high), Sense::click());
                let on = marked.contains(&r.id);
                let (fill, ink, weak) = match (on, response.hovered() || response.has_focus()) {
                    (true, _) => (REVERSE, PANEL, LINE),
                    (_, true) => (HOVER, INK, QUIET),
                    _ => (PANEL, INK, FAINT),
                };
                let p = ui.painter_at(rect);
                p.rect_filled(rect, 0.0, fill);
                p.hline(rect.x_range(), rect.bottom() - 0.5, Stroke::new(1.0, GRID));
                let mid = rect.center().y;
                // Its labels, as they lie over time.
                let band = Rect::from_min_max(pos2(rect.left() + 6.0, mid - 7.0), pos2(rect.left() + 12.0, mid + 7.0));
                match r.label() {
                    Some(l) => p.rect_filled(band, 0.0, self.color(l)),
                    None => p.rect_stroke(band, 0.0, Stroke::new(1.0, weak), egui::StrokeKind::Inside),
                };
                p.text(pos2(rect.left() + 19.0, mid), Align2::LEFT_CENTER, &r.name, text(TEXT), if r.off { weak } else { ink });
                let line = Rect::from_min_max(pos2(rect.left() + 122.0, rect.top() + 4.0), pos2(rect.right() - 84.0, rect.bottom() - 4.0));
                if line.width() > 10.0 {
                    let shape = self.shapes.entry((r.id, r.len())).or_insert_with(|| shape(r));
                    spark(&p, line, shape, weak);
                }
                p.text(pos2(rect.right() - 38.0, mid), Align2::RIGHT_CENTER, format!("{:.1} s", r.seconds()), mono(10.5), if on { PANEL } else { QUIET });
                let role = if r.off { "off" } else if r.test { "test" } else { "" };
                p.text(pos2(rect.right() - 7.0, mid), Align2::RIGHT_CENTER, role, mono(10.0), if on { PANEL } else { QUIET });
                response.widget_info(|| egui::WidgetInfo::selected(egui::Role::Button, true, on, &r.name));
                if response.clicked() || response.secondary_clicked() && !on {
                    pick = Some((r.id, ui.input(|i| i.modifiers)));
                }
                let (test, off, group) = (r.test, r.off, r.group.clone());
                response.context_menu(|ui| {
                    if marked.len() > 1 {
                        ui.label(format!("{} recordings", marked.len()));
                    }
                    for (text, line) in [
                        (if test { "Use for training" } else { "Set aside for the test" }, if test { "mark training" } else { "mark test" }),
                        (if off { "Switch on again" } else { "Switch off" }, if off { "mark on" } else { "mark off" }),
                        ("Delete", "delete"),
                    ] {
                        if ui.button(text).clicked() {
                            run = Some(line.to_string());
                            ui.close();
                        }
                    }
                    if ui.button("Group...").on_hover_text("A person, a day or a machine. What belongs together is never spread over training and test").clicked() {
                        run = Some(format!("\0group {group}"));
                        ui.close();
                    }
                });
                if !r.group.is_empty() {
                    response.on_hover_text(format!("Group: {}", r.group));
                }
            }
            if count == 0 {
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    ui.add_space(4.0);
                    if tool(ui, Icon::Import, "Import files...", true, "WAV, CSV or Edge Impulse files. Folders can be dropped on the window") {
                        self.run("import");
                    }
                });
            }
        });
        if let Some((id, keys)) = pick {
            let place = |id: u64| shown.iter().position(|&i| self.project.data.recordings[i].id == id);
            match (self.selected, self.selected.and_then(place), place(id)) {
                (Some(first), Some(a), Some(b)) if keys.shift => {
                    let ids = shown[a.min(b)..=a.max(b)].iter().map(|&i| self.project.data.recordings[i].id).collect();
                    self.select(first);
                    self.also = ids;
                }
                (Some(first), ..) if keys.command => {
                    match self.also.iter().position(|o| *o == id) {
                        Some(k) => {
                            self.also.remove(k);
                        }
                        None if id == first => {}
                        None => self.also.push(id),
                    }
                    if id == first && self.also.len() > 1 {
                        let rest: Vec<u64> = self.also.iter().copied().filter(|o| *o != id).collect();
                        self.select(rest[0]);
                        self.also = rest;
                    }
                }
                _ => self.select(id),
            }
            if !matches!(self.view, View::Recording | View::Features) {
                self.view = View::Recording;
            }
        }
        match run {
            // The name still has to be typed.
            Some(line) if line.starts_with('\0') => {
                self.line = line[1..].to_string();
                ui.memory_mut(|m| m.request_focus(egui::Id::unique("command")));
            }
            Some(line) => self.run(&line),
            None => {}
        }
    }
}

/// The first axis with few points. Each is the reading that is furthest from the mean of its part.
fn shape(r: &reflexwright_studio::data::Recording) -> Vec<f32> {
    let axes = r.axes.len();
    let mean = r.samples.iter().step_by(axes).sum::<f32>() / r.len().max(1) as f32;
    let hop = r.len().div_ceil(90).max(1);
    r.samples.chunks(hop * axes).map(|c| c.iter().step_by(axes).fold(mean, |a, v| if (v - mean).abs() > (a - mean).abs() { *v } else { a })).collect()
}
