//! How good it really is: recordings it never saw, played from start to end.

use crate::desk::Desk;
use crate::icons::Icon;
use crate::plot::{Pane, SCALE, back, line, scale, ticks};
use crate::theme::*;
use crate::widgets::*;
use egui::{Align2, Color32, CursorIcon, Rect, ScrollArea, Sense, Stroke, Ui, pos2, vec2};
use reflexwright_engine::listen::Listening;
use reflexwright_engine::train::top;
use reflexwright_studio::recipe::Goal;

impl Desk {
    pub fn test_view(&mut self, ui: &mut Ui, rect: Rect) {
        if self.trained().is_none() {
            return empty(ui, rect, "No build yet", "Train one, then it is tested on recordings that were set aside");
        }
        // Two pages: the recordings one by one, and a long stream.
        let goal = self.trained().map_or(Goal::Kinds, |t| t.1.model.goal());
        self.streams &= goal == Goal::Kinds;
        let head = Rect::from_min_size(rect.min, vec2(rect.width(), 27.0));
        ui.painter().rect_filled(head, 0.0, PANEL);
        let mut go = None;
        within(ui, head.shrink2(vec2(6.0, 3.0)), |ui| {
            ui.horizontal(|ui| {
                if goal != Goal::Kinds {
                    // A stream is about when something starts, which only kinds do.
                } else if let Some(i) = choice(ui, &["Recordings", "Long stream"], Some(self.streams as usize)) {
                    self.streams = i == 1;
                }
                let free = self.job.is_none();
                if self.streams {
                    if tool(ui, Icon::Play, "Rehearse", free, "Mix the test recordings into two streams of 10 minutes and find the best settings (F9)") {
                        go = Some("rehearse 10");
                    }
                } else if tool(ui, Icon::Test, "Test", free, "Try the build on the test recordings (F7)") {
                    go = Some("test");
                }
            });
        });
        if let Some(line) = go {
            self.run(line);
        }
        let rect = Rect::from_min_max(pos2(rect.left(), head.bottom() + 3.0), rect.max);
        if self.streams {
            return self.rehearsal_view(ui, rect);
        }
        let Some((build, trained)) = self.trained() else { return };
        let model = &trained.model;
        let classes = model.classes.clone();
        let Some(t) = self.tested.as_ref().filter(|t| t.build == build) else {
            let how = if self.job.is_some() { "Running" } else { "Set recordings aside with: Data, Set 20 % aside for the test. Then press Test" };
            return empty(ui, rect, "Not tested yet", how);
        };
        match goal {
            Goal::Normal => return self.watch_test(ui, rect),
            Goal::Number => return self.number_test(ui, rect),
            Goal::Kinds => {}
        }
        let listening = self.project.recipe.listening.clone();
        let now = t.sweep.iter().min_by(|a, b| (a.0 - listening.threshold).abs().total_cmp(&(b.0 - listening.threshold).abs())).map(|s| s.1).unwrap_or_default();
        let colors: Vec<Color32> = classes.iter().map(|c| self.color(c)).collect();
        let p = ui.painter().clone();
        let mut run = None;

        let tiles = Rect::from_min_size(rect.min, vec2(rect.width(), 50.0));
        let values = [
            ("Single windows right", super::percent(t.scores.accuracy()), format!("of {}", t.scores.total())),
            ("Heard in time", super::percent(now.found_share()), format!("{} of {}", now.found, now.found + now.missed)),
            ("False alarms", format!("{}", now.wrong), format!("in {:.0} s", now.seconds)),
            ("Until it reacts", format!("{:.2} s", now.delay), "on average".into()),
        ];
        within(ui, tiles, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 3.0;
                for (name, value, note) in values {
                    tile(ui, (tiles.width() - 9.0) / 4.0, name, &value, &note);
                }
            });
        });
        let rest = Rect::from_min_max(pos2(rect.left(), tiles.bottom() + 3.0), rect.max);
        let half = vec2((rest.width() - 3.0) / 2.0, (rest.height() - 3.0) / 2.0);
        let part = |x: usize, y: usize| Rect::from_min_size(rest.min + vec2(x as f32 * (half.x + 3.0), y as f32 * (half.y + 3.0)), half);

        // What was taken for what
        let a = part(0, 0);
        back(&p, a);
        title_at(&p, Rect::from_min_size(a.min, vec2(a.width(), 22.0)), "What was taken for what", "single windows");
        let inside = Rect::from_min_max(a.min + vec2(6.0, 28.0), a.max - vec2(6.0, 4.0));
        confusion(ui, inside, &classes, &t.scores.table, &colors);

        // Each label
        let b = part(1, 0);
        p.rect_filled(b, 0.0, PANEL);
        let mut open = None;
        let mut by_group = self.by_group;
        within(ui, b, |ui| {
            ui.spacing_mut().item_spacing.y = 0.0;
            let (bar, _) = ui.allocate_exact_size(vec2(ui.available_width(), 22.0), Sense::hover());
            title_at(ui.painter(), bar, "", "single windows");
            within(ui, bar, |ui| {
                if let Some(i) = choice(ui, &["Each label", "Each group"], Some(self.by_group as usize)) {
                    by_group = i == 1;
                }
            });
            if self.by_group {
                // How well it does for each person, day or machine.
                let mut rows = self.shares_of(&classes, &t.cuts, |i| (top(&t.shares[i]) == t.cuts[i].class) as usize as f32);
                rows.sort_by(|a, b| a.mean.total_cmp(&b.mean));
                let table = Table::new(ui, &[("Group, the worst first", 0.0), ("Windows", 70.0), ("Right", 150.0)]);
                let high = (classes.len() as f32 * (ROW - 1.0)).max(b.height() * 0.34);
                ScrollArea::vertical().id_salt("groups").max_height(high).auto_shrink([false, true]).show_rows(ui, ROW - 1.0, rows.len(), |ui, range| {
                    for s in &rows[range] {
                        table.row(ui, false, &[Cell::Text(s.name.clone()), Cell::Number(count(s.windows)), Cell::Meter(s.mean, super::percent(s.mean), SIGNAL)]);
                    }
                });
            }
            let table = (!self.by_group).then(|| Table::new(ui, &[("Label", 0.0), ("Found", 122.0), ("Said rightly", 122.0), ("Both", 60.0)]));
            for (table, (c, name)) in table.iter().flat_map(|t| classes.iter().enumerate().map(move |c| (t, c))) {
                let s = &t.scores;
                table.row(
                    ui,
                    false,
                    &[
                        Cell::Class(colors[c], name.clone()),
                        Cell::Meter(s.recall(c), super::percent(s.recall(c)), SIGNAL),
                        Cell::Meter(s.precision(c), super::percent(s.precision(c)), SIGNAL),
                        Cell::Number(format!("{:.3}", s.f1(c))),
                    ],
                );
            }
            ui.add_space(3.0);
            title(ui, "Test recordings: above what it is, below what it heard", "");
            // One line for every recording, as long as it lasted.
            let data = &self.project.data.recordings;
            let mut own: Vec<(usize, Vec<usize>)> = Vec::new();
            for (i, cut) in t.cuts.iter().enumerate() {
                match own.iter_mut().find(|o| o.0 == cut.recording) {
                    Some(o) => o.1.push(i),
                    None => own.push((cut.recording, vec![i])),
                }
            }
            let longest = own.iter().filter_map(|o| data.get(o.0)).map(|r| r.seconds()).fold(0.1, f32::max);
            let wide = own.iter().filter_map(|o| data.get(o.0)).map(|r| ui.painter().layout_no_wrap(r.name.clone(), text(TEXT), INK).size().x).fold(40.0, f32::max).min(170.0);
            ScrollArea::vertical().id_salt("played").auto_shrink([false, false]).show_rows(ui, 20.0, own.len(), |ui, rows| {
                for (recording, cuts) in &own[rows] {
                    let Some(r) = data.get(*recording) else { continue };
                    let (rect, response) = ui.allocate_exact_size(vec2(ui.available_width(), 20.0), Sense::click());
                    let p = ui.painter_at(rect);
                    if response.hovered() || response.has_focus() {
                        p.rect_filled(rect, 0.0, HOVER);
                    }
                    p.text(rect.left_center() + vec2(8.0, 0.0), Align2::LEFT_CENTER, &r.name, text(TEXT), INK);
                    let line = Rect::from_min_max(rect.min + vec2(wide + 18.0, 3.0), rect.max - vec2(54.0, 3.0));
                    let x = |reading: f32| line.left() + reading / r.rate / longest * line.width();
                    let stride = model.stride as f32;
                    // An answer belongs to the newest part of its window.
                    let mut bad = 0;
                    for &i in cuts {
                        let cut = &t.cuts[i];
                        let to = cut.start as f32 + model.input.len as f32;
                        let from = if i == cuts[0] { cut.start.max(0) as f32 } else { to - stride };
                        let best = top(&t.shares[i]);
                        bad += (best != cut.class) as usize;
                        let (a, z) = (x(from), x(to.min(r.len() as f32)));
                        let mid = line.top() + 5.0;
                        p.rect_filled(Rect::from_min_max(pos2(a, line.top()), pos2(z, mid)), 0.0, colors[cut.class]);
                        p.rect_filled(Rect::from_min_max(pos2(a, mid + 1.0), pos2(z, line.bottom())), 0.0, colors[best]);
                    }
                    let note = if bad == 0 { "right".into() } else { format!("{bad} wrong") };
                    p.text(rect.right_center() - vec2(8.0, 0.0), Align2::RIGHT_CENTER, note, mono(10.0), if bad == 0 { FAINT } else { INK });
                    response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, &r.name));
                    if response.clicked() {
                        open = Some((r.id, 0, r.len()));
                    }
                }
            });
        });

        // How strict it should be
        let c = part(0, 1);
        back(&p, c);
        title_at(&p, Rect::from_min_size(c.min, vec2(c.width(), 22.0)), "How sure it has to be", &format!("now {:.0} %", listening.threshold * 100.0));
        let button = Rect::from_min_size(pos2(c.left() + 150.0, c.top() - 1.0), vec2(130.0, 24.0));
        within(ui, button, |ui| {
            if tool(ui, Icon::Find, "Take the best", true, "The middle of the range with the fewest mistakes. It is chosen with this test, so new recordings may do a little worse") {
                run = Some("threshold best".to_string());
            }
        });
        let charts = Rect::from_min_max(c.min + vec2(0.0, 25.0), c.max - vec2(SCALE, 18.0));
        let tall = (charts.height() - 6.0) / 2.0;
        let most = t.sweep.iter().map(|s| s.1.wrong).max().unwrap_or(0).max(4) as f32;
        for (i, (name, y)) in [("heard in time, %", [0.0, 108.0]), ("false alarms", [0.0, most * 1.1])].into_iter().enumerate() {
            let area = Rect::from_min_size(pos2(charts.left(), charts.top() + i as f32 * (tall + 6.0)), vec2(charts.width(), tall));
            let pane = Pane { rect: area, x: [30.0, 98.0], y };
            scale(&p, &pane, (tall / 24.0) as usize);
            for v in ticks(30.0, 98.0, 7) {
                p.vline(pane.px(v), area.y_range(), Stroke::new(1.0, GRID));
                if i == 1 && v > 31.0 {
                    p.text(pos2(pane.px(v), area.bottom() + 9.0), Align2::CENTER_CENTER, format!("{v:.0} %"), mono(10.0), FAINT);
                }
            }
            let points: Vec<(f64, f32)> = t.sweep.iter().map(|(x, o)| (*x as f64 * 100.0, if i == 0 { o.found_share() * 100.0 } else { o.wrong as f32 })).collect();
            line(&p, &pane, &points, SIGNAL, Some(0.0), 2.0);
            p.text(area.left_bottom() + vec2(6.0, -4.0), Align2::LEFT_BOTTOM, name, text(11.0), QUIET);
            let x = pane.px(listening.threshold as f64 * 100.0);
            p.vline(x, area.y_range(), Stroke::new(1.5, INK));
        }
        let pane = Pane { rect: charts, x: [30.0, 98.0], y: [0.0, 1.0] };
        let response = ui.interact(charts, ui.scope_id().with("threshold"), Sense::click_and_drag()).on_hover_cursor(CursorIcon::ResizeHorizontal);
        let mut wanted = None;
        if let Some(at) = response.interact_pointer_pos() {
            wanted = Some((pane.at(at.x) / 100.0).clamp(0.3, 0.98) as f32);
        }

        // Where it was wrong
        let d = part(1, 1);
        p.rect_filled(d, 0.0, PANEL);
        let mut wrong: Vec<(usize, f32)> = t
            .cuts
            .iter()
            .enumerate()
            .filter(|(i, cut)| top(&t.shares[*i]) != cut.class)
            .map(|(i, cut)| (i, t.shares[i][top(&t.shares[i])] - t.shares[i][cut.class]))
            .collect();
        wrong.sort_by(|a, b| b.1.total_cmp(&a.1));
        within(ui, d, |ui| {
            ui.spacing_mut().item_spacing.y = 0.0;
            title(ui, "Windows it got wrong", &format!("{}", wrong.len()));
            let table = Table::new(ui, &[("Recording", 0.0), ("At", 66.0), ("It is", 96.0), ("Taken for", 96.0), ("Sure", 60.0)]);
            if wrong.is_empty() {
                table.note(ui, "none, all windows were right");
            }
            ScrollArea::vertical().id_salt("wrong").auto_shrink([false, false]).show_rows(ui, ROW - 1.0, wrong.len(), |ui, rows| {
                for (i, _) in &wrong[rows] {
                    let cut = t.cuts[*i];
                    let Some(r) = self.project.data.recordings.get(cut.recording) else { continue };
                    let best = top(&t.shares[*i]);
                    let cells = [
                        Cell::Text(r.name.clone()),
                        Cell::Number(format!("{:.2} s", cut.start.max(0) as f32 / r.rate)),
                        Cell::Class(colors[cut.class], classes[cut.class].clone()),
                        Cell::Class(colors[best], classes[best].clone()),
                        Cell::Number(format!("{:.0} %", t.shares[*i][best] * 100.0)),
                    ];
                    if table.row(ui, false, &cells).on_hover_text("Open it").clicked() {
                        open = Some((r.id, cut.start.max(0) as usize, r.len()));
                    }
                }
            });
        });
        self.by_group = by_group;
        if let Some(threshold) = wanted.filter(|w| (w - listening.threshold).abs() > 0.001) {
            self.listen(Listening { threshold, ..listening });
        }
        if let Some((id, start, len)) = open {
            self.open_at(id, start, len);
        }
        if let Some(line) = run {
            self.run(&line);
        }
    }
}
