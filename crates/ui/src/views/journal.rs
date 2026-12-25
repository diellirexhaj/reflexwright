//! The lower side: everything that happened, and the line for commands.

use crate::command::matching;
use crate::desk::{Desk, Kind};
use crate::theme::*;
use crate::widgets::*;
use egui::text::{LayoutJob, TextFormat};
use egui::{Align2, Color32, Id, Key, Modifiers, Rect, ScrollArea, Sense, Stroke, Ui, pos2, vec2};

impl Desk {
    pub fn toolbox(&mut self, ui: &mut Ui) {
        ui.spacing_mut().item_spacing.y = 0.0;
        // Takes all of the panel, which would shrink otherwise.
        let rect = ui.available_rect_before_wrap();
        ui.allocate_rect(rect, Sense::hover());
        let right = (rect.width() * 0.36).clamp(260.0, 520.0);
        let left = Rect::from_min_max(rect.min, pos2(rect.right() - right - 3.0, rect.bottom()));
        let builds = Rect::from_min_max(pos2(left.right() + 3.0, rect.top()), rect.max);
        ui.painter().rect_filled(Rect::from_min_max(pos2(left.right(), rect.top()), pos2(builds.left(), rect.bottom())), 0.0, GAP);
        within(ui, left, |ui| self.journal(ui, left));
        within(ui, builds, |ui| self.builds(ui));
    }

    fn journal(&mut self, ui: &mut Ui, rect: Rect) {
        title(ui, "Journal", "");
        let line = Rect::from_min_max(pos2(rect.left(), rect.bottom() - 25.0), rect.max);
        let body = Rect::from_min_max(pos2(rect.left(), rect.top() + 22.0), pos2(rect.right(), line.top()));
        ui.painter().rect_filled(body, 0.0, CHART);
        within(ui, body, |ui| {
            let high = 16.0;
            ScrollArea::vertical().auto_shrink([false, false]).stick_to_bottom(true).show_rows(ui, high, self.journal.len(), |ui, rows| {
                for e in &self.journal[rows] {
                    let (r, _) = ui.allocate_exact_size(vec2(ui.available_width(), high), Sense::hover());
                    let p = ui.painter_at(r);
                    let clock = format!("{:02}:{:06.3}", (e.at / 60.0) as u32, e.at % 60.0);
                    p.text(r.left_center() + vec2(8.0, 0.0), Align2::LEFT_CENTER, clock, mono(10.5), FAINT);
                    let (sign, color, ink) = match e.kind {
                        Kind::Command => (">", INK, INK),
                        Kind::Info => ("", FAINT, QUIET),
                        Kind::Good => ("ok", GOOD, INK),
                        Kind::Bad => ("!!", BAD, INK),
                        Kind::Event => ("ev", CLASSES[0], INK),
                        Kind::Device => ("<", QUIET, QUIET),
                    };
                    p.text(r.left_center() + vec2(84.0, 0.0), Align2::LEFT_CENTER, sign, mono(10.5), color);
                    p.text(r.left_center() + vec2(106.0, 0.0), Align2::LEFT_CENTER, &e.text, mono(11.0), ink);
                }
            });
        });
        self.command_line(ui, line);
    }

    fn command_line(&mut self, ui: &mut Ui, rect: Rect) {
        let id = Id::unique("command");
        let p = ui.painter().clone();
        p.rect_filled(rect, 0.0, RAISED);
        p.hline(rect.x_range(), rect.top() + 0.5, Stroke::new(1.0, LINE));
        p.text(rect.left_center() + vec2(9.0, 0.0), Align2::LEFT_CENTER, ">", mono(12.0), INK);
        if ui.input_mut(|i| i.consume_key(Modifiers::COMMAND, Key::K)) {
            ui.memory_mut(|m| m.request_focus(id));
        }
        let focused = ui.memory(|m| m.has_focus(id));
        let mut complete = false;
        if focused {
            // Taken before the field sees them.
            let (up, down, tab) = ui.input_mut(|i| {
                (i.consume_key(Modifiers::NONE, Key::ArrowUp), i.consume_key(Modifiers::NONE, Key::ArrowDown), i.consume_key(Modifiers::NONE, Key::Tab))
            });
            complete = tab;
            if up && !self.typed.is_empty() {
                let i = self.recall.map_or(self.typed.len() - 1, |i| i.saturating_sub(1));
                self.recall = Some(i);
                self.line = self.typed[i].clone();
            }
            if down && let Some(i) = self.recall {
                self.recall = (i + 1 < self.typed.len()).then_some(i + 1);
                self.line = self.recall.map_or(String::new(), |i| self.typed[i].clone());
            }
        }
        let first = matching(&self.line).next().map(|c| c.0);
        if complete && let Some(name) = first.filter(|_| !self.line.contains(' ')) {
            self.line = format!("{name} ");
        }
        let area = Rect::from_min_max(pos2(rect.left() + 20.0, rect.top() + 3.0), rect.max - vec2(4.0, 2.0));
        let response = within(ui, area, |ui| {
            ui.add(
                egui::TextEdit::singleline(&mut self.line)
                    .id(id)
                    .font(mono(12.0))
                    .hint_text("type a command, or help")
                    .desired_width(area.width())
                    .lock_focus(true)
                    .cursor_at_end(true)
                    .frame(egui::Frame::NONE),
            )
        });
        if response.changed() {
            self.recall = None;
        }
        // The rest of the command stands behind what is typed, and what it does on the right.
        if focused && !self.line.is_empty()
            && let Some((name, usage, what)) = matching(&self.line).next()
        {
            let typed = p.layout_no_wrap(self.line.clone(), mono(12.0), INK).size().x;
            if let Some(rest) = usage.strip_prefix(self.line.trim_end()).or_else(|| usage.strip_prefix(name).filter(|_| self.line.trim_end() == *name)) {
                p.text(pos2(area.left() + typed, rect.center().y), Align2::LEFT_CENTER, rest, mono(12.0), FAINT);
            }
            p.text(rect.right_center() - vec2(8.0, 0.0), Align2::RIGHT_CENTER, *what, text(11.0), QUIET);
        }
        if response.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter)) && !self.line.trim().is_empty() {
            let line = std::mem::take(&mut self.line);
            self.typed.push(line.clone());
            self.recall = None;
            self.run(line.trim());
            ui.memory_mut(|m| m.request_focus(id));
        }
    }

    fn builds(&mut self, ui: &mut Ui) {
        title(ui, "Builds", &format!("{}", self.project.builds.len()));
        let table = Table::new(ui, &[("", 30.0), ("Settings", 0.0), ("Held back", 84.0), ("Weights", 62.0), ("Time", 50.0)]);
        let mut pick = None;
        ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            if self.project.builds.is_empty() {
                table.note(ui, "press Train to make the first one");
            }
            for (i, b) in self.project.builds.iter().enumerate().rev() {
                let cells = [
                    Cell::Number(format!("{}", i + 1)),
                    Cell::Text(reflexwright_studio::tune::describe(&b.recipe)),
                    Cell::Number(super::result(&b.model, &b.held)),
                    Cell::Number(if b.params.is_empty() { "none".into() } else { count(b.params.len()) }),
                    Cell::Number(format!("{:.1} s", b.seconds)),
                ];
                if table.row(ui, self.project.active == Some(i), &cells).clicked() {
                    pick = Some(i);
                }
            }
        });
        if let Some(i) = pick.filter(|i| self.project.active != Some(*i)) {
            self.run(&format!("build {}", i + 1));
        }
    }
}

/// Source code with a little colour in it.
pub fn code(source: &str, rust: bool) -> LayoutJob {
    let words: &[&str] = if rust {
        &["fn", "let", "mut", "pub", "const", "static", "struct", "impl", "for", "in", "if", "else", "return", "match", "while", "enum", "use", "self", "Self", "as", "mod"]
    } else {
        &["static", "const", "void", "int", "float", "for", "if", "else", "return", "typedef", "struct", "while", "char", "unsigned", "bool", "long", "short", "extern"]
    };
    let mut job = LayoutJob::default();
    let mut put = |text: &str, color: Color32| job.append(text, 0.0, TextFormat::simple(mono(11.0), color));
    let mut in_block = false;
    for line in source.lines() {
        let trimmed = line.trim_start();
        let comment = in_block || trimmed.starts_with("//") || trimmed.starts_with("/*");
        if trimmed.contains("/*") {
            in_block = true;
        }
        if line.contains("*/") {
            in_block = false;
        }
        if comment {
            put(line, QUIET);
        } else if trimmed.starts_with('#') {
            put(line, CLASSES[6]);
        } else {
            let mut rest = line;
            while !rest.is_empty() {
                let first = rest.chars().next().unwrap_or(' ');
                let end = if first == '"' {
                    rest[1..].find('"').map_or(rest.len(), |i| i + 2)
                } else if first.is_alphanumeric() || first == '_' {
                    rest.find(|c: char| !(c.is_alphanumeric() || c == '_' || c == '.')).unwrap_or(rest.len())
                } else {
                    rest.find(|c: char| c.is_alphanumeric() || c == '_' || c == '"').unwrap_or(rest.len()).max(first.len_utf8())
                };
                let (word, after) = rest.split_at(end);
                let color = match first {
                    '"' => CLASSES[2],
                    '0'..='9' => CLASSES[3],
                    _ if words.contains(&word) => CLASSES[0],
                    _ => INK,
                };
                put(word, color);
                rest = after;
            }
        }
        put("\n", INK);
    }
    job
}
