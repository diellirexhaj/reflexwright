//! Menu, toolbar, tabs and status line, and where everything else goes.

use crate::command::quote;
use crate::desk::{Desk, View, Draft};
use crate::icons::Icon;
use crate::plot::meter;
use crate::theme::*;
use crate::widgets::*;
use egui::{Align, Align2, CentralPanel, ComboBox, Frame, Key, KeyboardShortcut, Layout, Margin, MenuBar, Modifiers, Panel, Rect, Role, Sense, Stroke, Ui, ViewportCommand, WidgetInfo, pos2, vec2};
use reflexwright_studio::recipe::Goal;
use reflexwright_studio::export::Target;

fn bar(fill: egui::Color32) -> Frame {
    Frame::new().fill(fill).inner_margin(Margin::symmetric(6, 0))
}

impl Desk {
    /// The whole window.
    pub fn show(&mut self, ui: &mut Ui) {
        self.keys(ui);
        Panel::top("menu").exact_size(24.0).resizable(false).show_separator_line(false).frame(bar(PANEL)).show(ui, |ui| self.menu(ui));
        Panel::top("tools").exact_size(32.0).resizable(false).show_separator_line(false).frame(bar(RAISED)).show(ui, |ui| self.tools(ui));
        Panel::bottom("status").exact_size(21.0).resizable(false).show_separator_line(false).frame(bar(RAISED)).show(ui, |ui| self.status(ui));
        let dock = Frame::new().fill(PANEL);
        // On a small screen the charts keep their room.
        let small = ui.available_width() < 1420.0;
        let (left, right) = if small { (222.0, 268.0) } else { (276.0, 292.0) };
        let low = if ui.available_height() < 800.0 { 128.0 } else { 172.0 };
        Panel::bottom("journal").default_size(low).size_range(74.0..=520.0).resizable(true).frame(dock).show(ui, |ui| self.toolbox(ui));
        Panel::left("navigator").default_size(left).size_range(210.0..=460.0).resizable(true).frame(dock).show(ui, |ui| self.navigator(ui));
        Panel::right("inspector").default_size(right).size_range(250.0..=460.0).resizable(true).frame(dock).show(ui, |ui| self.inspector(ui));
        CentralPanel::default().frame(Frame::new().fill(GAP).inner_margin(Margin::symmetric(3, 0))).show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 0.0;
            self.tabs(ui);
            ui.add_space(3.0);
            let rect = ui.available_rect_before_wrap();
            within(ui, rect, |ui| match self.view {
                View::Live => self.live_view(ui, rect),
                View::Recording => self.recording_view(ui, rect),
                View::Features => self.features_view(ui, rect),
                View::Training => self.training_view(ui, rect),
                View::Map => self.map_view(ui, rect),
                View::Tuner => self.tuner_view(ui, rect),
                View::Test => self.test_view(ui, rect),
                View::Deploy => self.deploy_view(ui, rect),
            });
        });
        self.drop_files(ui);
        self.show_drop(ui);
        self.ask_before_closing(ui.ctx());
        self.ask_for_board(ui.ctx());
        self.ask_for_columns(ui.ctx());
        self.show_sketch(ui.ctx());
        // Without a sensor and without a job, the window sleeps until something happens.
        if self.live.connection.is_some() && self.live.frozen.is_none() || self.busy() || self.live.take.is_some() {
            ui.ctx().request_repaint_after(std::time::Duration::from_millis(16));
        }
    }

    fn keys(&mut self, ui: &mut Ui) {
        let typing = ui.ctx().text_edit_focused();
        let press = |m: Modifiers, k: Key| ui.input_mut(|i| i.consume_shortcut(&KeyboardShortcut::new(m, k)));
        let ctrl = Modifiers::COMMAND;
        for (m, k, line) in [
            (ctrl, Key::S, "save"),
            (ctrl, Key::O, "open"),
            (ctrl, Key::I, "import"),
            (ctrl, Key::E, "view deploy"),
            (Modifiers::NONE, Key::F5, "train"),
            (Modifiers::NONE, Key::F6, "tune"),
            (Modifiers::NONE, Key::F7, "test"),
            (Modifiers::NONE, Key::F8, "verify"),
            (Modifiers::NONE, Key::F9, "rehearse 10"),
        ] {
            if press(m, k) {
                self.run(line);
            }
        }
        for (i, (view, _)) in View::ALL.iter().enumerate() {
            let key = [Key::Num1, Key::Num2, Key::Num3, Key::Num4, Key::Num5, Key::Num6, Key::Num7, Key::Num8][i];
            if press(ctrl, key) {
                self.view = *view;
            }
        }
        if typing {
            return;
        }
        if press(ctrl | Modifiers::SHIFT, Key::Z) || press(ctrl, Key::Y) {
            self.run("redo");
        }
        if press(ctrl, Key::Z) {
            self.run("undo");
        }
        if press(Modifiers::NONE, Key::Space) {
            self.run(if self.view == View::Live { "pause" } else { "play" });
        }
        if press(ctrl, Key::A) {
            self.run("select all");
        }
        if press(Modifiers::NONE, Key::R) {
            self.record_or_stop();
        }
        if press(Modifiers::NONE, Key::Delete) && self.selected.is_some() {
            self.run("delete");
        }
    }

    pub fn record_or_stop(&mut self) {
        if self.live.take.is_some() {
            self.run("stop");
        } else if self.label.trim().is_empty() {
            self.bad("Type a label first: what will you do while it records?");
        } else {
            let line = self.record_line();
            self.run(&line);
        }
    }

    fn ask_before_closing(&mut self, ctx: &egui::Context) {
        if self.dirty && !self.project.data.recordings.is_empty() && !self.closing && ctx.input(|i| i.viewport().close_requested()) {
            ctx.send_viewport_cmd(ViewportCommand::CancelClose);
            self.closing = true;
        }
        if !self.closing {
            return;
        }
        let frame = Frame::new().fill(PANEL).stroke(Stroke::new(1.0, LINE)).inner_margin(Margin::same(16));
        let modal = egui::Modal::new(egui::Id::unique("closing")).frame(frame).show(ctx, |ui| {
            ui.set_width(340.0);
            ui.label(egui::RichText::new(format!("Save \"{}\" before closing?", self.project.name)).font(medium(14.0)).color(INK));
            ui.add_space(4.0);
            ui.label("What you changed since the last time is lost otherwise.");
            ui.add_space(12.0);
            ui.horizontal(|ui| {
                if ui.button("Save and close").clicked() {
                    self.run("save");
                    self.closing = false;
                    if !self.dirty {
                        ctx.send_viewport_cmd(ViewportCommand::Close);
                    }
                }
                if ui.button("Close without saving").clicked() {
                    self.dirty = false;
                    self.closing = false;
                    ctx.send_viewport_cmd(ViewportCommand::Close);
                }
                if ui.button("Stay").clicked() {
                    self.closing = false;
                }
            });
        });
        if modal.should_close() {
            self.closing = false;
        }
    }

    fn drop_files(&mut self, ui: &mut Ui) {
        let files: Vec<_> = ui.input(|i| i.raw.dropped_files.iter().map(|f| f.path().to_path_buf()).collect());
        if !files.is_empty() {
            self.import(files);
        }
    }

    fn menu(&mut self, ui: &mut Ui) {
        let mut run: Option<String> = None;
        let dot = if self.dirty { "  not saved" } else { "" };
        let right = ui.max_rect().right_center() - vec2(2.0, 0.0);
        ui.painter().text(right, Align2::RIGHT_CENTER, format!("{}{dot}", self.project.name), medium(TEXT), INK);
        ui.horizontal_centered(|ui| {
            let (rect, _) = ui.allocate_exact_size(vec2(16.0, 16.0), Sense::hover());
            mark(ui.painter(), rect);
            MenuBar::new().ui(ui, |ui| {
                let mut item = |ui: &mut Ui, text: &str, key: &str, line: &str| {
                    if ui.add(egui::Button::new(text).right_text(egui::RichText::new(key).font(mono(10.5)).color(QUIET))).clicked() {
                        run = Some(line.into());
                        ui.close();
                    }
                };
                ui.menu_button("File", |ui| {
                    ui.set_min_width(230.0);
                    item(ui, "New project", "", "new Untitled");
                    item(ui, "Open project...", "Ctrl O", "open");
                    item(ui, "Save", "Ctrl S", "save");
                    ui.separator();
                    item(ui, "Example: wristband", "", "example wrist");
                    item(ui, "Example: motor vibration", "", "example motor");
                    item(ui, "Example: room microphone", "", "example room");
                    item(ui, "Example: pump flow, a number", "", "example pump");
                    ui.separator();
                    if ui.button("Quit").clicked() {
                        ui.ctx().send_viewport_cmd(ViewportCommand::Close);
                    }
                });
                ui.menu_button("Data", |ui| {
                    ui.set_min_width(230.0);
                    item(ui, "Import files...", "Ctrl I", "import");
                    item(ui, "Import a folder...", "", "import folder");
                    item(ui, "Set 20 % aside for the test", "", "split 20");
                    item(ui, "Label the loud moments", "", "cut");
                    ui.separator();
                    item(ui, "Select all recordings", "Ctrl A", "select all");
                    item(ui, "Play the selection", "Space", "play");
                    item(ui, "Switch the selected ones off", "", "mark off");
                    item(ui, "Switch them on again", "", "mark on");
                    ui.separator();
                    item(ui, "Undo", "Ctrl Z", "undo");
                    item(ui, "Redo", "Ctrl Y", "redo");
                    item(ui, "Delete selection", "Del", "delete");
                });
                ui.menu_button("Device", |ui| {
                    ui.set_min_width(230.0);
                    self.device_menu(ui);
                });
                let mut item = |ui: &mut Ui, text: &str, key: &str, line: &str| {
                    if ui.add(egui::Button::new(text).right_text(egui::RichText::new(key).font(mono(10.5)).color(QUIET))).clicked() {
                        run = Some(line.into());
                        ui.close();
                    }
                };
                ui.menu_button("Model", |ui| {
                    ui.set_min_width(230.0);
                    item(ui, "Suggest settings", "", "suggest");
                    item(ui, "Train", "F5", "train");
                    item(ui, "Try 40 settings", "F6", "tune 40");
                    item(ui, "Test", "F7", "test");
                    item(ui, "Rehearse 10 minutes", "F9", "rehearse 10");
                    item(ui, "Map of all windows", "", "map");
                    ui.separator();
                    item(ui, "Compare export with the app", "F8", "verify");
                    for t in Target::ALL {
                        item(ui, &format!("Export: {}", t.name()), "", &format!("export {}", t.word()));
                    }
                    item(ui, "Write a report", "", "report");
                });
                ui.menu_button("View", |ui| {
                    ui.set_min_width(180.0);
                    for (i, (_, name)) in View::ALL.iter().enumerate() {
                        item(ui, name, &format!("Ctrl {}", i + 1), &format!("view {}", name.to_lowercase()));
                    }
                });
                ui.menu_button("Help", |ui| {
                    ui.set_min_width(180.0);
                    item(ui, "All commands", "", "help");
                });
            });
        });
        if let Some(line) = run {
            self.run(&line);
        }
    }

    fn device_menu(&mut self, ui: &mut Ui) {
        let mut run = None;
        let mut pick = |ui: &mut Ui, text: String, line: String| {
            if ui.button(text).clicked() {
                run = Some(line);
                ui.close();
            }
        };
        if self.ports.is_empty() {
            ui.add_enabled(false, egui::Button::new("No board is plugged in"));
        }
        for (port, what) in &self.ports {
            pick(ui, format!("{port}  {what}"), format!("connect {port}"));
        }
        for name in &self.microphones {
            pick(ui, name.clone(), format!("connect mic {name}"));
        }
        pick(ui, "Mouse movements".into(), "connect mouse".into());
        ui.separator();
        pick(ui, "Sketch for a board...".into(), "sketch".into());
        ui.separator();
        pick(ui, "Simulated wristband".into(), "connect wrist".into());
        pick(ui, "Simulated motor".into(), "connect motor".into());
        pick(ui, "Simulated microphone".into(), "connect room".into());
        pick(ui, "Simulated pump".into(), "connect pump".into());
        ui.separator();
        pick(ui, "Disconnect".into(), "disconnect".into());
        if ui.button("Look again").clicked() {
            self.look_for_devices();
        }
        if let Some(line) = run {
            self.run(&line);
        }
    }

    fn tools(&mut self, ui: &mut Ui) {
        let mut run: Option<String> = None;
        ui.horizontal_centered(|ui| {
            ui.spacing_mut().item_spacing.x = 2.0;
            let split = |ui: &mut Ui| {
                let (r, _) = ui.allocate_exact_size(vec2(9.0, 24.0), Sense::hover());
                ui.painter().vline(r.center().x.round() + 0.5, r.shrink(3.0).y_range(), Stroke::new(1.0, LINE));
            };
            let mut go = |clicked: bool, line: &str| {
                if clicked {
                    run = Some(line.into());
                }
            };
            go(tool(ui, Icon::Save, "", self.dirty, "Save (Ctrl S)"), "save");
            go(tool(ui, Icon::Undo, "", self.can_undo(), "Undo (Ctrl Z)"), "undo");
            go(tool(ui, Icon::Redo, "", self.can_redo(), "Redo (Ctrl Y)"), "redo");
            split(ui);
            go(tool(ui, Icon::Import, "Import", true, "Read WAV, CSV or Edge Impulse files (Ctrl I). You can also drop files or whole folders on the window"), "import");
            split(ui);
            let ready = self.project.data.labels().len() >= if self.project.recipe.goal == Goal::Normal { 1 } else { 2 } && self.job.is_none();
            let built = self.project.active.is_some() && self.job.is_none();
            go(tool(ui, Icon::Train, "Train", ready, "Train a new build (F5)"), "train");
            go(tool(ui, Icon::Tune, "Tune", ready, "Try many settings and compare them (F6)"), "tune 40");
            go(tool(ui, Icon::Test, "Test", built, "Try the build on recordings it never saw (F7)"), "test");
            go(tool(ui, Icon::Map, "Map", built, "Show all windows as a cloud of points"), "map");
            split(ui);
            go(tool(ui, Icon::Proof, "Verify", built, "Compile the export and compare it with the app, bit by bit (F8)"), "verify");
            go(tool(ui, Icon::Export, "Export", self.project.active.is_some(), "Write the code for the chip (Ctrl E)"), "view deploy");
            split(ui);
            go(tool_in(ui, Icon::Stop, "Stop", self.job.is_some(), "Stop the running job", Some(BAD)), "stop");
            if let Some(job) = &self.job {
                let (rect, _) = ui.allocate_exact_size(vec2(190.0, 24.0), Sense::hover());
                let p = ui.painter_at(rect);
                p.text(rect.left_center() + vec2(6.0, 0.0), Align2::LEFT_CENTER, job.name, text(TEXT), INK);
                let bar = Rect::from_min_max(pos2(rect.left() + 66.0, rect.top() + 8.0), pos2(rect.right() - 42.0, rect.bottom() - 8.0));
                let since = job.started.elapsed().as_secs_f32();
                meter(&p, bar, job.progress.unwrap_or(since.fract()), REVERSE);
                p.text(rect.right_center() - vec2(4.0, 0.0), Align2::RIGHT_CENTER, format!("{since:.1} s"), mono(10.5), QUIET);
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let mut board = self.board;
                ComboBox::from_id_salt("board").width(196.0).truncate().selected_text(&*self.board().name).show_ui(ui, |ui| {
                    for (i, b) in self.boards.iter().enumerate() {
                        ui.selectable_value(&mut board, i, &*b.name);
                    }
                    ui.separator();
                    if ui.button("Add your own...").clicked() {
                        self.draft = Some(Draft::usual());
                    }
                });
                if board != self.board {
                    go(true, &format!("board {}", quote(&self.boards[board].name)));
                }
                ui.label(egui::RichText::new("Board").color(QUIET));
            });
        });
        if let Some(line) = run {
            self.run(&line);
        }
    }

    fn tabs(&mut self, ui: &mut Ui) {
        let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 25.0), Sense::hover());
        ui.painter().rect_filled(rect, 0.0, PANEL);
        let mut x = rect.left();
        for (i, (view, name)) in View::ALL.iter().enumerate() {
            let galley = ui.painter().layout_no_wrap((*name).into(), medium(TEXT), INK);
            let area = Rect::from_min_size(pos2(x, rect.top()), vec2(galley.size().x + 26.0, rect.height()));
            x = area.right();
            let response = ui.interact(area, ui.scope_id().with(("tab", i)), Sense::click());
            let on = self.view == *view;
            let (fill, ink) = match (on, response.hovered() || response.has_focus()) {
                (true, _) => (REVERSE, PANEL),
                (_, true) => (HOVER, INK),
                _ => (PANEL, QUIET),
            };
            ui.painter().rect_filled(area, 0.0, fill);
            ui.painter().vline(area.right() - 0.5, area.y_range(), Stroke::new(1.0, LINE));
            ui.painter().galley_with_override_text_color(area.center() - galley.size() / 2.0, galley, ink);
            response.widget_info(|| WidgetInfo::selected(Role::Tab, true, on, *name));
            if response.clicked() {
                self.view = *view;
            }
        }
        let note = match self.trained() {
            Some((i, t)) => format!("build {}  {}", i + 1, reflexwright_studio::tune::describe(&t.recipe)),
            None => "no build yet".into(),
        };
        let note = short(ui.painter(), &note, mono(10.5), QUIET, rect.right() - x - 20.0);
        ui.painter().galley(pos2(rect.right() - 8.0 - note.size().x, rect.center().y - note.size().y / 2.0), note, QUIET);
    }

    fn status(&mut self, ui: &mut Ui) {
        let rect = ui.max_rect();
        let p = ui.painter().clone();
        let y = rect.center().y;
        let (color, text) = match (&self.live.connection, self.live.ready) {
            (Some(c), true) => (GOOD, format!("{}  {} axes  {} Hz", c.source.name(), self.live.axes.len(), self.live.rate)),
            (Some(c), false) => (WARN, format!("{}  waiting for data", c.source.name())),
            _ => (FAINT, "no sensor connected".into()),
        };
        p.circle_filled(pos2(rect.left() + 6.0, y), 3.5, color);
        let mut x = p.text(pos2(rect.left() + 15.0, y), Align2::LEFT_CENTER, text, mono(10.5), QUIET).right();
        let mut part = |text: String| {
            p.vline(x + 10.5, rect.shrink(4.0).y_range(), Stroke::new(1.0, LINE));
            x = p.text(pos2(x + 20.0, y), Align2::LEFT_CENTER, text, mono(10.5), QUIET).right();
        };
        let data = &self.project.data;
        let seconds: f32 = data.recordings.iter().filter(|r| !r.off).map(|r| r.seconds()).sum::<f32>() + 0.0;
        part(format!("{} recordings  {} labels  {seconds:.0} s", data.recordings.len(), data.labels().len()));
        if let Some((_, c)) = &self.cost {
            let board = self.board();
            part(format!("{} RAM  {} flash  {:.1} ms on {}", bytes(c.ram), bytes(c.flash), board.time(c), board.chip));
        }
        part(format!("{} events", self.live.events));
        let hint = match self.view {
            View::Live => "R records   Space freezes   Ctrl K commands",
            View::Recording => "Drag to select   Space plays   Wheel zooms   Del removes a label",
            View::Map => "Drag to turn   Click a point to open it",
            _ => "Ctrl K commands   F5 train",
        };
        p.text(pos2(rect.right() - 2.0, y), Align2::RIGHT_CENTER, hint, mono(10.5), FAINT);
    }
}

/// The sign of the app: a signal that turns into an answer.
pub fn mark(p: &egui::Painter, rect: Rect) {
    let at = |x: f32, y: f32| rect.min + vec2(x, y) * (rect.width() / 16.0);
    let k = rect.width() / 16.0;
    p.add(egui::Shape::line([(1.0, 8.0), (3.0, 8.0), (4.6, 3.0), (6.6, 13.0), (8.2, 8.0)].map(|(x, y)| at(x, y)).to_vec(), Stroke::new(1.5 * k, SIGNAL)));
    p.rect_filled(Rect::from_min_max(at(10.0, 4.5), at(15.0, 11.5)), 0.0, CLASSES[1]);
}
