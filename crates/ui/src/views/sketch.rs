//! A sketch that sends readings from a board, before there is any model.

use super::journal::code;
use crate::desk::Desk;
use crate::icons::Icon;
use crate::theme::*;
use crate::widgets::*;
use egui::{ComboBox, Context, DragValue, Frame, Margin, RichText, ScrollArea, Stroke, vec2};
use reflexwright_studio::export::Sensor;

impl Desk {
    pub fn show_sketch(&mut self, ctx: &Context) {
        let Some(file) = self.collecting() else { return };
        let Some((sensor, rate)) = &mut self.sketch else { return };
        let (mut save, mut done) = (None, false);
        let screen = ctx.content_rect().size();
        let size = vec2((screen.x - 120.0).min(760.0), (screen.y - 120.0).min(620.0));
        let frame = Frame::new().fill(PANEL).stroke(Stroke::new(1.0, LINE)).inner_margin(Margin::same(16));
        let modal = egui::Modal::new(egui::Id::unique("sketch")).frame(frame).show(ctx, |ui| {
            ui.set_width(size.x - 32.0);
            ui.spacing_mut().item_spacing.y = 6.0;
            ui.label(RichText::new("Sketch for a board").font(medium(15.0)).color(INK));
            ui.label("It sends the readings of your sensor to Reflexwright. Load it onto the board, then choose the port under Device. The speed is found by itself.");
            ui.horizontal(|ui| {
                ui.label("Sensor");
                let before = *sensor;
                ComboBox::from_id_salt("which").width(250.0).selected_text(sensor.name()).show_ui(ui, |ui| {
                    for s in Sensor::ALL {
                        ui.selectable_value(sensor, s, s.name());
                    }
                });
                if *sensor != before {
                    *rate = sensor.rates().0;
                }
                ui.add_space(8.0);
                if sensor.is_sound() {
                    ui.label(format!("{rate} readings per second"));
                } else {
                    ui.add(DragValue::new(rate).range(1.0..=sensor.rates().1).speed(1.0).suffix(" per second"));
                }
            });
            ui.label(RichText::new(sensor.needs()).color(INK));
            Frame::new().fill(CHART).inner_margin(Margin::same(8)).show(ui, |ui| {
                ScrollArea::both().max_height(size.y - 230.0).auto_shrink([false, false]).show(ui, |ui| {
                    ui.add(egui::Label::new(code(&file.text, false)).extend());
                });
            });
            ui.horizontal(|ui| {
                if tool(ui, Icon::Save, "Save...", true, "Write it into a folder that the Arduino IDE can open") {
                    save = Some(format!("sketch {} {rate}", sensor.word()));
                }
                if tool(ui, Icon::Export, "Copy", true, "Copy it, to paste it into an empty sketch") {
                    ui.ctx().copy_text(file.text.clone());
                }
                ui.add_space(8.0);
                done = ui.button("Close").clicked();
            });
        });
        if let Some(line) = save {
            self.sketch = None;
            self.run(&line);
        } else if done || modal.should_close() {
            let sensor = self.sketch.take().map(|s| s.0);
            if self.project.sensor != sensor {
                (self.project.sensor, self.code) = (sensor, None);
            }
        }
    }
}
