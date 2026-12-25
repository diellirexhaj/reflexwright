//! The long stream: how it would go in real life, and which settings go best.

use crate::desk::Desk;
use crate::icons::Icon;
use crate::plot::{Pane, SCALE, back, line, scale, ticks};
use crate::theme::*;
use crate::widgets::*;
use egui::{Align2, Color32, CursorIcon, Rect, ScrollArea, Sense, Stroke, Ui, pos2, vec2};
use reflexwright_studio::rehearse::{Kind, front};

impl Desk {
    pub fn rehearsal_view(&mut self, ui: &mut Ui, rect: Rect) {
        let Some((build, trained)) = self.trained() else { return };
        let classes = trained.model.classes.clone();
        let Some(r) = self.rehearsal.as_ref().filter(|r| r.build == build) else {
            let how = if self.job.is_some() { "Running" } else { "It mixes the test recordings into ten minutes with pauses in between, like real life. Press Rehearse" };
            return empty(ui, rect, "No rehearsal yet", how);
        };
        let colors: Vec<Color32> = classes.iter().map(|c| self.color(c)).collect();
        let p = ui.painter().clone();
        let mut run = None;
        let mut open = None;
        let shown = ui.data(|d| d.get_temp::<usize>(egui::Id::unique("stage"))).unwrap_or(1);
        let o = r.stages[1].outcome;

        let tiles = Rect::from_min_size(rect.min, vec2(rect.width(), 50.0));
        let hour = |n: usize| format!("{:.0} per hour", n as f32 / o.seconds.max(1.0) * 3600.0);
        let values = [
            ("Heard", super::percent(o.found_share()), format!("{} of {}", o.found, o.found + o.missed)),
            ("False alarms", format!("{}", o.wrong), hour(o.wrong)),
            ("Heard twice", format!("{}", o.again), format!("in {:.0} min", o.seconds / 60.0)),
            ("Until it reacts", format!("{:.2} s", o.delay), "on average".into()),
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
        let high = (rest.height() * 0.52).round();
        let half = (rest.width() - 3.0) / 2.0;

        // Every combination of settings as a point.
        let a = Rect::from_min_size(rest.min, vec2(half, high));
        back(&p, a);
        title_at(&p, Rect::from_min_size(a.min, vec2(a.width(), 22.0)), "Settings", &format!("{} tried on stream A", r.found.len()));
        within(ui, Rect::from_min_size(pos2(a.left() + 76.0, a.top() - 1.0), vec2(130.0, 24.0)), |ui| {
            if tool(ui, Icon::Find, "Take the best", true, "The fewest mistakes, with the most room for things that are a little different") {
                run = Some("threshold best".to_string());
            }
        });
        let chart = Rect::from_min_max(a.min + vec2(6.0, 30.0), a.max - vec2(SCALE, 32.0));
        let minutes = r.stages[0].outcome.seconds / 60.0;
        let per_hour = |wrong: usize| wrong as f64 / minutes as f64 * 60.0;
        // Many settings are hopeless. The chart shows the part where the choice is made.
        let front = front(&r.found);
        let most = front.iter().map(|f| per_hour(f.outcome.wrong)).fold(per_hour(4), f64::max) * 1.4;
        let missed = |o: &reflexwright_studio::rehearse::Outcome| (1.0 - o.found_share()) * 100.0;
        let top = front.iter().map(|f| missed(&f.outcome)).fold(20.0, f32::max).min(100.0) * 1.15;
        let pane = Pane { rect: chart, x: [-most * 0.02, most], y: [-top * 0.03, top] };
        scale(&p, &pane, (chart.height() / 26.0) as usize);
        for v in ticks(0.0, most, (chart.width() / 70.0) as usize) {
            p.vline(pane.px(v), chart.y_range(), Stroke::new(1.0, GRID));
            p.text(pos2(pane.px(v), chart.bottom() + 8.0), Align2::CENTER_CENTER, format!("{v:.0}"), mono(10.0), FAINT);
        }
        p.text(pos2(chart.center().x, a.bottom() - 9.0), Align2::CENTER_CENTER, "false alarms per hour", text(11.0), QUIET);
        p.text(chart.right_top() + vec2(-4.0, 2.0), Align2::RIGHT_TOP, "missed, %", text(11.0), QUIET);
        let place = |o: &reflexwright_studio::rehearse::Outcome| pos2(pane.px(per_hour(o.wrong)), pane.py(missed(o)));
        for f in &r.found {
            let at = place(&f.outcome);
            if chart.expand(2.0).contains(at) {
                p.circle_filled(at, 2.2, fade(QUIET, 0.35));
            }
        }
        // What is possible at best, as stairs.
        let mut stairs: Vec<(f64, f32)> = Vec::new();
        for f in &front {
            let (x, y) = (per_hour(f.outcome.wrong), missed(&f.outcome));
            stairs.push((x, stairs.last().map_or(top, |l| l.1)));
            stairs.push((x, y));
        }
        stairs.push((most, stairs.last().map_or(0.0, |l| l.1)));
        line(&p, &pane, &stairs, SIGNAL, None, 1.5);
        for f in &front {
            p.circle_filled(place(&f.outcome), 4.0, SIGNAL);
        }
        let response = ui.interact(chart, ui.scope_id().with("settings"), Sense::click()).on_hover_cursor(CursorIcon::Crosshair);
        let near = |at: egui::Pos2| {
            r.found.iter().filter(|f| chart.expand(2.0).contains(place(&f.outcome))).min_by(|a, b| {
                // Of points in the same place, take the one that people would choose: the quicker one.
                let d = |f: &reflexwright_studio::rehearse::Found| (place(&f.outcome).distance(at) * 4.0).round() + f.outcome.delay;
                d(a).total_cmp(&d(b))
            })
        };
        if let Some(f) = response.hover_pos().and_then(near) {
            p.circle_stroke(place(&f.outcome), 6.0, Stroke::new(1.5, INK));
            let (l, o) = (&f.listening, &f.outcome);
            let every = trained.model.stride as f32 / trained.model.input.rate;
            let text = format!(
                "from {:.0} %, mean of {} answers, pause {:.1} s\nmissed {}, false alarms {}, heard twice {}\nreacts after {:.2} s",
                l.threshold * 100.0,
                l.average,
                l.rest as f32 * every,
                o.missed,
                o.wrong,
                o.again,
                o.delay
            );
            if response.clicked() {
                run = Some(format!("threshold {:.0} {} {}", l.threshold * 100.0, l.average, l.rest));
            }
            response.on_hover_text_at_pointer(text);
        }
        let now = place(&r.stages[0].outcome).clamp(chart.min, chart.max);
        p.circle_stroke(now, 6.5, Stroke::new(2.0, INK));
        let left = now.x > chart.center().x;
        p.text(now + vec2(if left { -11.0 } else { 11.0 }, -9.0), if left { Align2::RIGHT_CENTER } else { Align2::LEFT_CENTER }, "now", medium(11.0), INK);

        // What went wrong
        let b = Rect::from_min_size(pos2(a.right() + 3.0, a.top()), vec2(rest.right() - a.right() - 3.0, high));
        p.rect_filled(b, 0.0, PANEL);
        let stage = &r.stages[shown];
        let recording = stage.recording();
        let bad: Vec<_> = stage.happenings.iter().filter(|h| h.kind != Kind::Right).collect();
        within(ui, b, |ui| {
            ui.spacing_mut().item_spacing.y = 0.0;
            title(ui, "What went wrong", &format!("{} in {}", bad.len(), recording.name));
            let table = Table::new(ui, &[("At", 74.0), ("What", 0.0), ("Label", 118.0)]);
            if bad.is_empty() {
                table.note(ui, "nothing, everything was heard once and in time");
            }
            ScrollArea::vertical().id_salt("bad").auto_shrink([false, false]).show_rows(ui, ROW - 1.0, bad.len(), |ui, rows| {
                for h in &bad[rows] {
                    let what = match h.kind {
                        Kind::Missed => "missed",
                        Kind::Again => "heard twice",
                        _ => "false alarm",
                    };
                    let cells = [
                        Cell::Number(clock(h.at as f32 / recording.rate)),
                        Cell::Text(what.into()),
                        Cell::Class(colors[h.class], classes[h.class].clone()),
                    ];
                    if table.row(ui, false, &cells).on_hover_text("Open it, then listen to it with Space").clicked() {
                        // An event comes at the end of what caused it.
                        let back = if h.kind == Kind::Missed { 0 } else { trained.model.input.len };
                        open = Some((recording.id, h.at.saturating_sub(back), recording.len()));
                    }
                }
            });
        });

        // The stream from start to end, line by line.
        let c = Rect::from_min_max(pos2(rest.left(), a.bottom() + 3.0), rest.max);
        back(&p, c);
        title_at(&p, Rect::from_min_size(c.min, vec2(c.width(), 22.0)), "", if r.shared { "both streams share recordings, because there are too few for the test" } else { "chosen on A, proven on B" });
        let mut pick = None;
        within(ui, Rect::from_min_size(c.min, vec2(260.0, 22.0)), |ui| pick = choice(ui, &["Stream A", "Stream B"], Some(shown)));
        if let Some(k) = pick {
            ui.data_mut(|d| d.insert_temp(egui::Id::unique("stage"), k));
        }
        let area = Rect::from_min_max(c.min + vec2(0.0, 24.0), c.max);
        let seconds = recording.seconds();
        let row = 26.0;
        let per_line = [30.0, 60.0, 120.0, 300.0, 600.0].into_iter().find(|s| (seconds / s).ceil() * row <= area.height()).unwrap_or(600.0f32);
        let lines = (seconds / per_line).ceil() as usize;
        within(ui, area, |ui| {
            ScrollArea::vertical().id_salt("stream").auto_shrink([false, false]).show_rows(ui, row, lines, |ui, rows| {
                ui.spacing_mut().item_spacing.y = 0.0;
                for k in rows {
                    let (rect, response) = ui.allocate_exact_size(vec2(ui.available_width(), row), Sense::click());
                    let p = ui.painter_at(rect);
                    let from = k as f32 * per_line * recording.rate;
                    let time = Pane {
                        rect: Rect::from_min_max(rect.min + vec2(52.0, 4.0), rect.max - vec2(8.0, 3.0)),
                        x: [from as f64, (from + per_line * recording.rate) as f64],
                        y: [0.0, 1.0],
                    };
                    p.text(pos2(rect.left() + 46.0, rect.center().y), Align2::RIGHT_CENTER, clock(k as f32 * per_line), mono(10.0), FAINT);
                    p.rect_filled(time.rect, 0.0, PANEL);
                    let middle = time.rect.center().y;
                    for s in recording.spans.iter().filter(|s| (s.to as f64) > time.x[0] && (s.from as f64) < time.x[1]) {
                        let Some(class) = classes.iter().position(|c| *c == s.label) else { continue };
                        let x = time.px(s.from as f64).max(time.rect.left())..=time.px(s.to as f64).min(time.rect.right());
                        p.rect_filled(Rect::from_x_y_ranges(x, time.rect.top()..=middle - 1.0), 0.0, colors[class]);
                    }
                    for h in stage.happenings.iter().filter(|h| (time.x[0]..time.x[1]).contains(&(h.at as f64))) {
                        let x = time.px(h.at as f64);
                        match h.kind {
                            Kind::Missed => {
                                p.rect_filled(Rect::from_min_size(pos2(x, middle + 1.0), vec2(9.0, 2.0)), 0.0, BAD);
                            }
                            kind => {
                                // Right ones are plain ticks, wrong ones stand out by form and colour.
                                p.rect_filled(Rect::from_min_max(pos2(x - 1.5, middle + 1.0), pos2(x + 1.5, time.rect.bottom())), 0.0, colors[h.class]);
                                if kind != Kind::Right {
                                    let tip = pos2(x, middle + 1.0);
                                    let color = if kind == Kind::Wrong { BAD } else { WARN };
                                    p.add(egui::Shape::convex_polygon(vec![tip, tip + vec2(5.0, 9.0), tip + vec2(-5.0, 9.0)], color, Stroke::NONE));
                                }
                            }
                        }
                    }
                    if let Some(at) = response.interact_pointer_pos().filter(|_| response.clicked()) {
                        let reading = time.at(at.x).max(0.0) as usize;
                        open = Some((recording.id, reading.saturating_sub(trained.model.input.len / 2), recording.len()));
                    }
                    response.on_hover_text("Above what happens, below what was heard. A red triangle is a false alarm, a red line something missed. Click to open");
                }
            });
        });

        if let Some((id, start, len)) = open {
            self.open_at(id, start.min(len), len);
        }
        if let Some(line) = run {
            self.run(&line);
        }
    }
}

/// Minutes and seconds.
fn clock(seconds: f32) -> String {
    format!("{}:{:04.1}", (seconds / 60.0) as usize, seconds % 60.0)
}
