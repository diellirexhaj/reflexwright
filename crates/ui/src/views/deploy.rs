//! From here it goes to the chip: boards, code, and the proof that the code is right.

use super::journal::code;
use crate::command::quote;
use crate::desk::{Desk, Draft};
use crate::icons::{self, Icon};
use crate::theme::*;
use crate::widgets::*;
use egui::{Align2, Rect, ScrollArea, Sense, Ui, pos2, vec2};
use reflexwright_studio::cost::{BOARDS, CORES};
use reflexwright_studio::export::{Sensor, Target};

impl Desk {
    pub fn deploy_view(&mut self, ui: &mut Ui, rect: Rect) {
        let Some((build, model)) = self.model() else {
            return empty(ui, rect, "No build yet", "Train one, then it can be exported for the chip");
        };
        let need = self.cost.as_ref().map(|c| c.1).unwrap_or_default();
        let every = model.stride as f32 / model.input.rate * 1000.0;
        let left = Rect::from_min_max(rect.min, pos2(rect.left() + (rect.width() * 0.57).round(), rect.bottom()));
        let right = Rect::from_min_max(pos2(left.right() + 3.0, rect.top()), rect.max);
        let boards = Rect::from_min_size(left.min, vec2(left.width(), 42.0 + self.boards.len() as f32 * (ROW - 1.0)).min(vec2(left.width(), left.height() - 250.0)));
        let below = Rect::from_min_max(pos2(left.left(), boards.bottom() + 3.0), left.max);
        let p = ui.painter().clone();
        let mut run = None;

        p.rect_filled(boards, 0.0, PANEL);
        within(ui, boards, |ui| {
            ui.spacing_mut().item_spacing.y = 0.0;
            let narrow = boards.width() < 500.0;
            title(ui, "Boards", if narrow { "" } else { "memory is counted, time is estimated" });
            let button = Rect::from_min_size(boards.min + vec2(62.0, -1.0), vec2(190.0, 24.0));
            within(ui, button, |ui| {
                ui.horizontal(|ui| {
                    if tool(ui, Icon::Plug, "Add your own", true, "Describe a board that is not in the list") {
                        self.draft = Some(Draft::usual());
                    }
                    if self.board >= BOARDS.len() && tool(ui, Icon::Delete, "", true, "Remove this board from the list") {
                        run = Some(format!("board remove {}", quote(&self.board().name)));
                    }
                });
            });
            let mut columns = vec![("Board", 0.0), ("Processor", 90.0), ("Memory", 104.0), ("Flash", 104.0), ("One answer", 76.0), ("", 30.0)];
            if narrow {
                columns.remove(1);
            }
            let table = Table::new(ui, &columns);
            ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                // Those of the user first.
                for i in (BOARDS.len()..self.boards.len()).chain(0..BOARDS.len()) {
                    let b = &self.boards[i];
                    let (ram, flash) = (need.ram as f32 / (b.ram_kb * 1024) as f32, need.flash as f32 / (b.flash_kb * 1024) as f32);
                    let ms = b.time(&need);
                    let share = |v: f32| if v < 0.001 { "<0.1 %".into() } else { format!("{:.1} %", v * 100.0) };
                    let shade = |v: f32| if v > 1.0 { BAD } else if v > 0.8 { WARN } else { SIGNAL };
                    let mut cells = vec![
                        Cell::Text(b.name.to_string()),
                        Cell::Text(b.core.name.into()),
                        Cell::Meter(ram, share(ram), shade(ram)),
                        Cell::Meter(flash, share(flash), shade(flash)),
                        Cell::Number(format!("{ms:.1} ms")),
                        Cell::Check(ram < 1.0 && flash < 1.0 && ms < every, String::new()),
                    ];
                    if narrow {
                        cells.remove(1);
                    }
                    if table.row(ui, self.board == i, &cells).clicked() {
                        self.board = i;
                    }
                }
            });
        });

        // Where the memory goes
        let parts = Rect::from_min_size(below.min, vec2(below.width(), 112.0));
        let below = Rect::from_min_max(pos2(below.left(), parts.bottom() + 3.0), below.max);
        p.rect_filled(parts, 0.0, PANEL);
        title_at(&p, Rect::from_min_size(parts.min, vec2(parts.width(), 22.0)), "Where it goes", &self.board().name);
        let (signal, network) = self.board().times(&need);
        let [readings, work, answers, layers] = need.ram_parts.map(|v| v as f32);
        let [weights, tables, program] = need.flash_parts.map(|v| v as f32);
        let size = |v: f32| bytes(v as usize);
        let time = |v: f32| format!("{v:.2} ms");
        type Parts = Vec<(&'static str, f32, String)>;
        let lines: [(&str, Parts); 3] = [
            (
                "Memory",
                vec![("readings", readings, size(readings)), ("network", layers, size(layers)), ("features", answers, size(answers)), ("transform", work, size(work))],
            ),
            ("Flash", vec![("weights", weights, size(weights)), ("code", program, size(program)), ("tables", tables, size(tables))]),
            ("Time", vec![("features", signal, time(signal)), ("network", network, time(network))]),
        ];
        for (i, (name, parts_of)) in lines.iter().enumerate() {
            let y = parts.top() + 38.0 + i as f32 * 28.0;
            p.text(pos2(parts.left() + 9.0, y), Align2::LEFT_CENTER, *name, text(TEXT), QUIET);
            let bar = Rect::from_min_max(pos2(parts.left() + 70.0, y - 11.0), pos2(parts.right() - 9.0, y + 11.0));
            let all = parts_of.iter().map(|v| v.1).sum::<f32>().max(1e-9);
            let mut x = bar.left();
            for (k, (what, v, text_of)) in parts_of.iter().enumerate() {
                let w = (bar.width() * v / all).max(1.0);
                let part = Rect::from_min_size(pos2(x, bar.top()), vec2(w - 1.0, bar.height()));
                x += w;
                // One hue from dark to light, since these are parts of one amount.
                p.rect_filled(part, 0.0, mix(CHART, SIGNAL, [0.42, 0.30, 0.20, 0.12][k]));
                let inside = p.with_clip_rect(part.shrink2(vec2(5.0, 0.0)));
                let galley = p.layout_no_wrap(format!("{what}  {text_of}"), mono(10.0), INK);
                let galley = if galley.size().x < part.width() - 10.0 { galley } else { p.layout_no_wrap(what.to_string(), mono(10.0), INK) };
                if galley.size().x < part.width() - 10.0 {
                    inside.galley(part.left_center() + vec2(6.0, -galley.size().y / 2.0), galley, INK);
                }
                ui.interact(part, ui.scope_id().with(("part", i, k)), Sense::hover()).on_hover_text(format!("{what}: {text_of}"));
            }
        }

        p.rect_filled(below, 0.0, PANEL);
        within(ui, below, |ui| {
            ui.spacing_mut().item_spacing.y = 0.0;
            title(ui, "Proof: the exported code gives the same answers", "");
            let inner = Rect::from_min_max(pos2(below.left() + 9.0, below.top() + 29.0), below.max - vec2(9.0, 6.0));
            within(ui, inner, |ui| {
                ui.spacing_mut().item_spacing.y = 5.0;
                // What the board itself said counts more than this computer.
                if let Some((_, v)) = self.verdict.as_ref().filter(|v| v.0 == build) {
                    let good = v.equal == v.count;
                    let head = if good { "On the board: equal in every bit".to_string() } else { format!("On the board: {} of {} answers are equal", v.equal, v.count) };
                    let estimate = self.board().time(&need);
                    let note = format!("{:.2} ms measured per answer, {estimate:.2} ms estimated for the {}", v.micros / 1000.0, self.board().name);
                    line_of(ui, if good { Icon::Proof } else { Icon::Delete }, if good { GOOD } else { BAD }, &head, &note);
                }
                let own: Vec<_> = self.proofs.iter().filter(|q| q.0 == build).collect();
                if own.is_empty() {
                    ui.add(egui::Label::new("The export is compiled on this computer and run on windows of your recordings. Every answer is compared with the app, down to the last bit.").wrap());
                }
                for (_, language, result) in own {
                    let (icon, color, head, note) = match result {
                        Ok(q) if q.holds() => (
                            Icon::Proof,
                            GOOD,
                            format!("{language:?}: equal in every bit"),
                            format!("{} windows and {} streamed answers, {}", q.windows, q.streamed.0, q.compiler),
                        ),
                        Ok(q) => (Icon::Delete, BAD, format!("{language:?}: differs by up to {}", q.worst), format!("{} of {} windows equal", q.equal, q.windows)),
                        Err(e) => (Icon::Delete, WARN, format!("{language:?}: not tried"), e.lines().next().unwrap_or("").to_string()),
                    };
                    line_of(ui, icon, color, &head, &note);
                }
                ui.horizontal(|ui| {
                    if tool(ui, Icon::Proof, "Compare now", self.job.is_none(), "Compile and compare (F8)") {
                        run = Some("verify".to_string());
                    }
                    if tool(ui, Icon::Save, "Write a report", true, "A page with all results, for your documentation") {
                        run = Some("report".into());
                    }
                });
            });
        });

        // The code
        if self.code.as_ref().is_none_or(|c| (c.0, c.1) != (build, self.target)) {
            match self.files(self.target, &model) {
                Ok(files) => self.code = Some((build, self.target, files)),
                Err(e) => return empty(ui, right, "This cannot be exported", &e),
            }
            // The file that somebody would read first.
            let names = self.code.iter().flat_map(|c| &c.2).map(|f| f.path.as_str());
            self.file = names.clone().position(|n| n.ends_with("Listen.ino")).or_else(|| names.clone().position(|n| n.ends_with(".h") || n.ends_with(".rs"))).unwrap_or(0);
        }
        p.rect_filled(right, 0.0, CHART);
        let head = Rect::from_min_size(right.min, vec2(right.width(), 84.0));
        p.rect_filled(head, 0.0, PANEL);
        title_at(&p, Rect::from_min_size(right.min, vec2(right.width(), 22.0)), "Export", self.target.what());
        let target = self.target;
        let names: Vec<String> = self.code.iter().flat_map(|c| &c.2).map(|f| f.path.rsplit('/').next().unwrap_or("").to_string()).collect();
        within(ui, Rect::from_min_max(head.min + vec2(6.0, 27.0), head.max), |ui| {
            ui.spacing_mut().item_spacing.y = 5.0;
            ui.horizontal(|ui| {
                let at = Target::ALL.iter().position(|t| *t == target);
                if let Some(i) = choice(ui, &Target::ALL.map(Target::name), at) {
                    self.target = Target::ALL[i];
                }
                if tool(ui, Icon::Export, "Save", true, "Write these files") {
                    run = Some(format!("export {}", target.word()));
                }
                if target == Target::Arduino {
                    let fits: Vec<Sensor> = Sensor::ALL.into_iter().filter(|s| s.fits(model.input.rate, model.input.axes)).collect();
                    let now = self.project.sensor.filter(|s| fits.contains(s)).unwrap_or(Sensor::suggest(model.input.rate, model.input.axes));
                    let mut wanted = now;
                    egui::ComboBox::from_id_salt("sensor").width(ui.available_width().clamp(60.0, 230.0) - 14.0).truncate().selected_text(now.name()).show_ui(ui, |ui| {
                        for s in fits {
                            ui.selectable_value(&mut wanted, s, s.name()).on_hover_text(s.needs());
                        }
                    });
                    if wanted != now {
                        (self.project.sensor, self.code, self.dirty) = (Some(wanted), None, true);
                    }
                }
            });
            egui::ScrollArea::horizontal().id_salt("files").show(ui, |ui| {
                if let Some(i) = choice(ui, &names, Some(self.file)) {
                    self.file = i;
                }
            });
        });
        let body = Rect::from_min_max(pos2(right.left(), head.bottom() + 1.0), right.max);
        if let Some(f) = self.code.as_ref().and_then(|c| c.2.get(self.file)) {
            let rust = f.path.ends_with(".rs") || f.path.ends_with(".toml");
            // Long tables would slow the window down, and nobody reads them here.
            let lines = f.text.lines().count();
            let start: String = f.text.lines().take(500).map(|l| format!("{l}\n")).collect();
            within(ui, body.shrink2(vec2(9.0, 4.0)), |ui| {
                egui::ScrollArea::both().id_salt((self.target.word(), self.file)).auto_shrink([false, false]).show(ui, |ui| {
                    ui.spacing_mut().item_spacing.y = 4.0;
                    ui.add(egui::Label::new(code(&start, rust)).extend());
                    if lines > 500 {
                        ui.label(format!("and {} more lines", lines - 500));
                    }
                });
            });
        }
        if let Some(line) = run {
            self.run(&line);
        }
    }
}

impl Draft {
    pub fn usual() -> Self {
        Self { name: String::new(), core: 1, mhz: 100.0, ram_kb: 128, flash_kb: 512 }
    }
}

impl Desk {
    /// Asks for the numbers of a board that is not in the list.
    pub fn ask_for_board(&mut self, ctx: &egui::Context) {
        let Some(d) = &mut self.draft else { return };
        let (mut go, mut leave) = (false, false);
        let frame = egui::Frame::new().fill(PANEL).stroke(egui::Stroke::new(1.0, LINE)).inner_margin(egui::Margin::same(16));
        let modal = egui::Modal::new(egui::Id::unique("board")).frame(frame).show(ctx, |ui| {
            ui.set_width(330.0);
            ui.spacing_mut().item_spacing.y = 6.0;
            ui.label(egui::RichText::new("Your own board").font(medium(15.0)).color(INK));
            ui.add(egui::Label::new("The data sheet of the chip has these numbers. The time is estimated from the kind of processor and its clock.").wrap());
            ui.add_space(4.0);
            setting(ui, "Name", "", |ui| {
                ui.add(field(&mut d.name, "Control unit rev B", 196.0));
            });
            setting(ui, "Processor", "", |ui| {
                egui::ComboBox::from_id_salt("core").width(120.0).selected_text(CORES[d.core].name).show_ui(ui, |ui| {
                    for (i, c) in CORES.iter().enumerate() {
                        ui.selectable_value(&mut d.core, i, c.name);
                    }
                });
            });
            setting(ui, "Clock", "", |ui| {
                ui.add(egui::DragValue::new(&mut d.mhz).range(1.0..=2000.0).suffix(" MHz").max_decimals(1));
            });
            setting(ui, "Memory", "", |ui| {
                ui.add(egui::DragValue::new(&mut d.ram_kb).range(1..=65_536).suffix(" kB"));
            });
            setting(ui, "Flash", "", |ui| {
                ui.add(egui::DragValue::new(&mut d.flash_kb).range(4..=1_048_576).suffix(" kB"));
            });
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                go = ui.add_enabled(!d.name.trim().is_empty(), egui::Button::new("Add board")).clicked();
                leave = ui.button("Cancel").clicked();
            });
        });
        if go {
            let line = format!("board add {} {} {} {} {}", quote(d.name.trim()), CORES[d.core].name.replace(' ', "-"), d.mhz, d.ram_kb, d.flash_kb);
            self.draft = None;
            self.run(&line);
        } else if leave || modal.should_close() {
            self.draft = None;
        }
    }
}

/// A line of the proof: a sign, what was found, and how.
fn line_of(ui: &mut Ui, icon: Icon, color: egui::Color32, head: &str, note: &str) {
    let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 38.0), Sense::hover());
    let p = ui.painter_at(rect);
    p.rect_filled(rect, 0.0, CHART);
    icons::draw(&p, Rect::from_center_size(rect.left_center() + vec2(18.0, 0.0), vec2(18.0, 18.0)), icon, color);
    p.text(rect.min + vec2(38.0, 5.0), Align2::LEFT_TOP, head, medium(TEXT), INK);
    let note = short(&p, note, mono(10.5), QUIET, rect.width() - 46.0);
    p.galley(rect.min + vec2(38.0, 21.0), note, QUIET);
}
