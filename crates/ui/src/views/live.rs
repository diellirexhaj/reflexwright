//! The sensor right now.

use super::strip::{Strip, draw};
use crate::command::quote;
use crate::desk::Desk;
use crate::icons::Icon;
use crate::theme::*;
use crate::widgets::*;
use egui::{Align2, CursorIcon, DragValue, Rect, Sense, Ui, pos2, vec2};
use reflexwright_engine::listen::Heard;
use reflexwright_studio::device::Source;
use reflexwright_studio::recipe::Goal;
use reflexwright_studio::simulate::Scene;

impl Desk {
    pub fn live_view(&mut self, ui: &mut Ui, rect: Rect) {
        if self.live.connection.is_none() && !self.live.ready {
            return self.welcome(ui, rect);
        }
        let head = Rect::from_min_size(rect.min, vec2(rect.width(), 62.0));
        let body = Rect::from_min_max(pos2(rect.left(), head.bottom() + 3.0), rect.max);
        within(ui, head, |ui| self.live_head(ui, head));
        if !self.live.ready {
            return empty(ui, body, "Waiting for data", "The board has to send lines of numbers, like 0.12,9.81,-0.3");
        }

        let end = self.live.end() as f64;
        let view = [end - (self.live_seconds * self.live.rate) as f64, end];
        let model = self.model();
        let mut lanes = Vec::new();
        let mut marks = Vec::new();
        if let Some((_, m)) = &model {
            let visible = |at: usize| at as f64 >= view[0] - m.stride as f64 && at as f64 <= view[1];
            let moments: Vec<_> = self.live.moments.iter().filter(|m| visible(m.at)).collect();
            if self.live.silent.is_none() {
                (lanes, marks) = self.lanes(m, &moments, &[]);
            }
        }
        let mut spans = Vec::new();
        if let Some(t) = &self.live.take {
            let to = t.len.map_or(self.live.total(), |l| t.from + l);
            spans.push((reflexwright_studio::data::Span { from: t.from, to, label: format!("recording {}", t.label) }, BAD));
        }
        let strip = Strip {
            samples: &self.live.readings,
            first: self.live.first,
            axes: &self.live.axes,
            rate: self.live.rate,
            view,
            spans: &spans,
            picked: None,
            range: None,
            lanes,
            threshold: self.project.recipe.listening.threshold,
            marks,
            note: self.live.silent.clone(),
            live: true,
        };
        let placed = draw(ui.painter(), body, &strip, self.live.spectrum.as_mut(), self.cross);
        let response = ui.interact(placed.all, ui.scope_id().with("live"), Sense::click_and_drag()).on_hover_cursor(CursorIcon::Crosshair);
        self.cross = response.hover_pos().map(|q| placed.time.at(q.x));
        if response.hovered() {
            let turned = ui.input(|i| i.smooth_scroll_delta().y);
            if turned != 0.0 {
                self.live_seconds = (self.live_seconds * (-turned * 0.004).exp()).clamp(0.25, 40.0);
            }
        }
        if response.dragged() {
            // Pulling the chart looks back in time.
            let step = response.drag_delta().x / placed.all.width() * self.live_seconds * self.live.rate;
            let from = self.live.frozen.unwrap_or(self.live.total()) as f32 - step;
            let low = self.live.first as f32 + self.live_seconds * self.live.rate;
            self.live.frozen = Some(from.max(low).min(self.live.total() as f32) as usize);
        }
    }

    fn live_head(&mut self, ui: &mut Ui, rect: Rect) {
        let p = ui.painter().clone();
        p.rect_filled(rect, 0.0, PANEL);
        let model = self.model();
        // What it hears, large and in reverse, so that it can be read from across the room.
        let (name, color, share) = match (self.live.moments.back(), &model) {
            (Some(m), Some((_, model))) => match m.heard {
                Heard::Class(_) if model.goal() == Goal::Normal => ("normal".into(), GOOD, None),
                Heard::Class(_) if model.number.is_some() => (model.number.as_ref().map_or(String::new(), |n| n.write(m.mean[0])), CLASSES[0], None),
                Heard::Class(c) => (model.classes[c].clone(), self.color(&model.classes[c]), Some(m.mean[c])),
                Heard::Unusual => ("unusual".into(), WARN, None),
                Heard::Unsure => ("not sure".into(), FAINT, None),
            },
            _ => (String::new(), RAISED, None),
        };
        let heard = Rect::from_min_size(rect.min, vec2(212.0, rect.height()));
        if model.is_some() && !name.is_empty() {
            p.rect_filled(heard, 0.0, color);
            p.text(heard.left_center() + vec2(12.0, 5.0), Align2::LEFT_CENTER, name, medium(25.0), CHART);
            let note = match (share, self.live.moments.back()) {
                (Some(s), _) => format!("the model hears, {:.0} % sure", s * 100.0),
                (_, Some(m)) if m.unusual > 0.0 => format!("the model hears, {:.2} from normal", m.unusual),
                _ => "the model hears".into(),
            };
            p.text(heard.min + vec2(12.0, 7.0), Align2::LEFT_TOP, note, text(11.0), CHART);
        } else {
            p.rect_filled(heard, 0.0, RAISED);
            p.text(heard.min + vec2(12.0, 7.0), Align2::LEFT_TOP, "the model hears", text(11.0), QUIET);
            p.text(heard.left_center() + vec2(12.0, 5.0), Align2::LEFT_CENTER, "nothing yet", medium(20.0), QUIET);
        }

        let mut run = None;
        let left = Rect::from_min_max(pos2(heard.right() + 14.0, rect.top() + 6.0), rect.max - vec2(6.0, 4.0));
        within(ui, left, |ui| {
            ui.horizontal(|ui| {
                ui.label("Record");
                let labels: Vec<String> = self.project.data.labels().into_keys().collect();
                ui.add(field(&mut self.label, "label", 128.0));
                egui::ComboBox::from_id_salt("known").width(18.0).selected_text("").show_ui(ui, |ui| {
                    for l in labels {
                        ui.selectable_value(&mut self.label, l.clone(), l);
                    }
                });
                ui.add(DragValue::new(&mut self.take_seconds).range(0.5..=50.0).speed(0.1).suffix(" s").max_decimals(1));
                if self.live.take.is_some() {
                    if tool_in(ui, Icon::Stop, "End recording", true, "Keep what was recorded so far (R)", Some(BAD)) {
                        run = Some("stop".to_string());
                    }
                } else if tool_in(ui, Icon::Record, "Record", self.live.connection.is_some() && !self.label.trim().is_empty(), "Record with this label (R)", Some(BAD)) {
                    run = Some(self.record_line());
                }
                let frozen = self.live.frozen.is_some();
                let (icon, text) = if frozen { (Icon::Play, "Continue") } else { (Icon::Pause, "Freeze") };
                if tool(ui, icon, text, self.live.connection.is_some(), "Let the charts stand still or run (Space)") {
                    run = Some("pause".into());
                }
            });
            ui.horizontal(|ui| {
                if let Some(Source::Simulated(scene)) = self.live.source().cloned() {
                    ui.label("The simulated sensor does");
                    let chosen = self.live.class();
                    if let Some(i) = choice(ui, scene.classes(), Some(chosen)) {
                        run = Some(format!("sensor {}", quote(scene.classes()[i])));
                    }
                } else {
                    let text = match self.live.source() {
                        Some(Source::Mouse) => "Move the mouse anywhere in this window. Draw circles, zigzags or letters.",
                        Some(Source::Microphone(_)) => "Listening to the microphone. Nothing leaves this computer.",
                        Some(_) => "Reading from the board.",
                        None => "The sensor is disconnected. The charts show what came last.",
                    };
                    ui.label(text);
                }
            });
        });
        if let Some(line) = run {
            self.run(&line);
        }
    }

    /// The first thing that anybody sees.
    fn welcome(&mut self, ui: &mut Ui, rect: Rect) {
        let p = ui.painter().clone();
        p.rect_filled(rect, 0.0, CHART);
        let wide = (rect.width() - 48.0).min(960.0);
        let left = rect.center().x - wide / 2.0;
        let top = (rect.center().y - 190.0).max(rect.top() + 18.0);
        p.text(pos2(left, top), Align2::LEFT_TOP, "Teach a chip to understand a sensor", medium(24.0), INK);
        p.text(
            pos2(left, top + 36.0),
            Align2::LEFT_TOP,
            "Record a sensor, train a small network, and take it away as code for a microcontroller. All on this computer.",
            text(13.0),
            QUIET,
        );
        let mut run = None;
        let gap = 10.0;
        let w = (wide - 3.0 * gap) / 4.0;
        for (i, scene) in Scene::ALL.into_iter().enumerate() {
            let card = Rect::from_min_size(pos2(left + i as f32 * (w + gap), top + 74.0), vec2(w, 150.0));
            let response = ui.interact(card, ui.scope_id().with(("scene", i)), Sense::click()).on_hover_cursor(CursorIcon::PointingHand);
            let on = response.hovered() || response.has_focus();
            p.rect_filled(card, 0.0, if on { HOVER } else { PANEL });
            // A second or so of what this sensor delivers.
            let trace = &self.traces()[i];
            let axes = scene.axes().len();
            let area = Rect::from_min_max(card.min + vec2(0.0, 6.0), pos2(card.right(), card.top() + 84.0));
            for a in 0..axes {
                let h = area.height() / axes as f32;
                let part = Rect::from_min_size(pos2(area.left(), area.top() + a as f32 * h), vec2(area.width(), h - 3.0));
                let x = [0.0, (trace.len() / axes) as f64];
                let pane = crate::plot::Pane { rect: part, x, y: crate::plot::reach(trace, axes, a, 0, x) };
                crate::plot::wave(&p, &pane, trace, axes, a, 0, if on { INK } else { SIGNAL });
            }
            p.text(pos2(card.left() + 12.0, card.top() + 94.0), Align2::LEFT_TOP, scene.name(), medium(14.0), INK);
            let classes = scene.classes();
            let about = if scene == Scene::Pump { format!("a number, {} to {}", classes[0], classes[classes.len() - 1]) } else { classes[1..].join(", ") };
            let about = short(&p, &about, text(TEXT), QUIET, w - 20.0);
            p.galley(pos2(card.left() + 12.0, card.top() + 114.0), about, QUIET);
            p.text(pos2(card.left() + 12.0, card.top() + 130.0), Align2::LEFT_TOP, "simulated example", text(11.0), FAINT);
            response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, format!("Example: {}", scene.name())));
            if response.clicked() {
                run = Some(["example wrist", "example motor", "example room", "example pump"][i].to_string());
            }
        }
        let rest = Rect::from_min_size(pos2(left, top + 244.0), vec2(wide, 130.0));
        within(ui, rest, |ui| {
            ui.label(egui::RichText::new("Or use something real").color(INK));
            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                let ports = self.ports.iter().map(|(port, what)| (format!("{port}  {what}"), format!("connect {port}")));
                let microphones = self.microphones.iter().map(|m| (m.clone(), format!("connect mic {m}")));
                for (text, line) in ports.chain(microphones).chain([("Mouse movements".to_string(), "connect mouse".to_string())]) {
                    if tool(ui, Icon::Plug, &text, true, "Connect") {
                        run = Some(line);
                    }
                }
                if tool(ui, Icon::Import, "Import files...", true, "WAV, CSV or Edge Impulse JSON") {
                    run = Some("import".into());
                }
                if tool(ui, Icon::Save, "Open project...", true, "Open a project folder") {
                    run = Some("open".into());
                }
            });
        });
        if let Some(line) = run {
            self.run(&line);
        }
    }
}
