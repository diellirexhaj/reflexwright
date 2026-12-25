//! Asks what the columns of a table mean, before the first one of its kind is read.

use crate::desk::Desk;
use crate::theme::*;
use crate::widgets::*;
use egui::{Align2, ComboBox, Context, DragValue, Frame, Margin, Rect, RichText, ScrollArea, Sense, Stroke, pos2, vec2};
use reflexwright_studio::import::{Role, is_table};

const WIDTH: f32 = 112.0;

fn said(role: Role) -> &'static str {
    match role {
        Role::Time => "Time",
        Role::Value => "Value",
        Role::Label => "Label",
        Role::Group => "Group",
        Role::Skip => "Leave out",
    }
}

impl Desk {
    pub fn ask_for_columns(&mut self, ctx: &Context) {
        let Some(c) = &mut self.columns else { return };
        let (mut go, mut leave) = (false, false);
        let tables = c.items.iter().filter(|i| is_table(&i.path)).count();
        let frame = Frame::new().fill(PANEL).stroke(Stroke::new(1.0, LINE)).inner_margin(Margin::same(16));
        let modal = egui::Modal::new(egui::Id::unique("columns")).frame(frame).show(ctx, |ui| {
            let wide = (c.look.names.len() as f32 * (WIDTH + 1.0)).clamp(430.0, 860.0);
            ui.set_width(wide);
            ui.spacing_mut().item_spacing.y = 5.0;
            ui.label(RichText::new("What do the columns mean?").font(medium(15.0)).color(INK));
            let name = c.path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            let more = if tables > 1 { format!("{name}, and {} more tables", tables - 1) } else { name };
            ui.label(RichText::new(more).font(mono(10.5)).color(QUIET));
            ui.add_space(4.0);
            ScrollArea::horizontal().show(ui, |ui| {
                ui.spacing_mut().item_spacing = vec2(1.0, 1.0);
                ui.horizontal(|ui| {
                    for (i, role) in c.look.roles.iter_mut().enumerate() {
                        ui.allocate_ui(vec2(WIDTH, ROW), |ui| {
                            ui.set_width(WIDTH);
                            let before = *role;
                            ComboBox::from_id_salt(("role", i)).width(WIDTH - 4.0).selected_text(said(*role)).show_ui(ui, |ui| {
                                for r in Role::ALL {
                                    ui.selectable_value(role, r, said(r));
                                }
                            });
                            if *role != before {
                                ui.data_mut(|d| d.insert_temp(egui::Id::unique("new role"), i));
                            }
                        });
                    }
                });
                let size = vec2((WIDTH + 1.0) * c.look.names.len() as f32, ROW * (c.look.rows.len() + 1) as f32);
                let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
                let p = ui.painter_at(rect);
                for (i, (name, role)) in c.look.names.iter().zip(&c.look.roles).enumerate() {
                    let x = rect.left() + i as f32 * (WIDTH + 1.0);
                    let used = *role != Role::Skip;
                    let ink = if used { INK } else { FAINT };
                    let column = Rect::from_min_size(pos2(x, rect.top()), vec2(WIDTH, size.y));
                    p.rect_filled(column, 0.0, CHART);
                    p.rect_filled(Rect::from_min_size(column.min, vec2(WIDTH, ROW)), 0.0, RAISED);
                    let title = short(&p, name, medium(11.5), ink, WIDTH - 12.0);
                    p.galley(pos2(x + 6.0, rect.top() + (ROW - title.size().y) / 2.0), title, ink);
                    for (k, row) in c.look.rows.iter().enumerate() {
                        let y = rect.top() + (k as f32 + 1.5) * ROW;
                        let cell = row.get(i).map_or("", |s| s.as_str());
                        let cell = short(&p, cell, mono(10.5), if used { SIGNAL } else { FAINT }, WIDTH - 12.0);
                        let left = if matches!(role, Role::Time | Role::Value) { x + WIDTH - 6.0 - cell.size().x } else { x + 6.0 };
                        p.galley(pos2(left, y - cell.size().y / 2.0), cell, ink);
                    }
                }
            });
            // Time, label and group can only stand in one column each. The newest choice counts.
            if let Some(new) = ui.data_mut(|d| d.remove_temp::<usize>(egui::Id::unique("new role"))) {
                let role = c.look.roles[new];
                for (i, r) in c.look.roles.iter_mut().enumerate() {
                    if i != new && *r == role && role != Role::Value {
                        *r = Role::Skip;
                    }
                }
            }
            ui.add_space(4.0);
            let has = |role: Role| c.look.roles.contains(&role);
            let line = |ui: &mut egui::Ui, text: &str| ui.label(RichText::new(text).font(text_font()).color(QUIET));
            if has(Role::Time) {
                line(ui, "The time tells how many readings there are per second. After a pause a new recording begins.");
            } else {
                ui.horizontal(|ui| {
                    ui.label("Readings per second");
                    ui.add(DragValue::new(&mut c.rate).range(0.1..=48_000.0).speed(1.0));
                });
            }
            line(ui, if has(Role::Label) { "Lines with the same label become one labelled part." } else { "The label comes from the name of the file or folder." });
            if has(Role::Group) {
                line(ui, "Each group gets its own recordings, and is never spread over training and test.");
            }
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                let ready = has(Role::Value);
                let text = if c.items.len() == 1 { "Import".to_string() } else { format!("Import {} files", c.items.len()) };
                go = ui.add_enabled(ready, egui::Button::new(text)).clicked();
                leave = ui.button("Cancel").clicked();
                if !ready {
                    ui.label(RichText::new("At least one column has to be a value.").color(WARN));
                }
            });
        });
        if go {
            let words: Vec<&str> = c.look.roles.iter().map(|r| r.word()).collect();
            let line = format!("columns {}", words.join(" "));
            self.run(&line);
        } else if leave || modal.should_close() {
            self.columns = None;
        }
    }

    /// Something is dragged over the window.
    pub fn show_drop(&self, ui: &egui::Ui) {
        if ui.input(|i| i.raw.hovered_files.is_empty()) {
            return;
        }
        let rect = ui.ctx().content_rect();
        let p = ui.ctx().layer_painter(egui::LayerId::new(egui::Order::Foreground, egui::Id::unique("drop")));
        p.rect_filled(rect, 0.0, fade(GAP, 0.7));
        p.rect_stroke(rect.shrink(8.0), 0.0, Stroke::new(1.5, INK), egui::StrokeKind::Inside);
        p.text(rect.center(), Align2::CENTER_CENTER, "Drop to import: files, folders, lists", medium(18.0), INK);
    }
}

fn text_font() -> egui::FontId {
    text(TEXT)
}
