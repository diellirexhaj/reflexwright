//! Many settings side by side: how good they are, and what they cost.

use crate::desk::Desk;
use crate::icons::Icon;
use crate::plot::{Pane, SCALE, back, scale};
use crate::theme::*;
use crate::widgets::*;
use egui::{Align2, Rect, ScrollArea, Sense, Stroke, Ui, pos2, vec2};
use reflexwright_studio::recipe::Goal;
use reflexwright_studio::tune::{Origin, Try, describe};

impl Desk {
    pub fn tuner_view(&mut self, ui: &mut Ui, rect: Rect) {
        let head = Rect::from_min_size(rect.min, vec2(rect.width(), 27.0));
        self.limits_bar(ui, head);
        let rect = Rect::from_min_max(pos2(rect.left(), head.bottom() + 3.0), rect.max);
        if self.tries.is_empty() {
            let busy = self.job.is_some();
            return empty(
                ui,
                rect,
                if busy { "Trying the first settings" } else { "Let the computer look for good settings" },
                if busy {
                    "Each one is trained for a short time"
                } else {
                    "Press Tune or F6. It trains 40 variants, learns from each one what to try next, and trains the best three in full"
                },
            );
        }
        let both = Rect::from_min_size(rect.min, vec2(rect.width(), (rect.height() * 0.42).clamp(170.0, 340.0)));
        let top = Rect::from_min_size(both.min, vec2((both.width() * 0.56).round(), both.height()));
        self.progress(ui, Rect::from_min_max(pos2(top.right() + 3.0, both.top()), both.max));
        let goal = self.tries[0].recipe.goal;
        let what = measure(goal);
        // Lines are sorted again and again, so the choice sticks to the number of the try.
        let chosen = self.chosen.and_then(|n| self.tries.iter().position(|t| t.number == n)).unwrap_or(0);
        let budget = self.budget();
        let p = ui.painter().clone();
        back(&p, top);
        let board = self.board();
        title_at(&p, Rect::from_min_size(top.min, vec2(top.width(), 22.0)), &format!("{what} and memory"), &format!("limit {} on the {}", bytes(budget.ram), board.name));
        let inner = Rect::from_min_max(top.min + vec2(0.0, 30.0), top.max - vec2(SCALE, 24.0));
        // Memory differs by orders of magnitude, so every step doubles it.
        let size = |ram: usize| (ram as f64 / 1024.0).max(0.1).log2();
        let limit = budget.ram as f64 / 1024.0;
        let sizes = self.tries.iter().map(|t| size(t.cost.ram));
        let (low, high) = sizes.fold((f64::MAX, f64::MIN), |(a, b), v| (a.min(v), b.max(v)));
        let least = self.tries.iter().map(|t| t.accuracy).fold(1.0, f32::min) * 100.0;
        let pane = Pane { rect: inner, x: [low.floor(), high.ceil().max(low.floor() + 2.0)], y: [(least - 4.0).max(0.0), 101.5] };
        scale(&p, &pane, (inner.height() / 30.0) as usize);
        for k in pane.x[0] as i32..=pane.x[1] as i32 {
            let x = pane.px(k as f64);
            p.vline(x, inner.y_range(), Stroke::new(1.0, GRID));
            let kb = 2f64.powi(k);
            p.text(pos2(x + 3.0, inner.bottom() + 10.0), Align2::LEFT_CENTER, if kb < 1.0 { format!("{:.0} B", kb * 1024.0) } else { format!("{kb} kB") }, mono(10.0), FAINT);
        }
        p.text(inner.min + vec2(8.0, 0.0), Align2::LEFT_CENTER, format!("{}, %", what.to_lowercase()), text(11.0), QUIET);
        p.text(pos2(inner.right() - 8.0, inner.bottom() - 9.0), Align2::RIGHT_CENTER, "memory", text(11.0), QUIET);
        if size((limit * 1024.0) as usize) < pane.x[1] {
            let x = pane.px(limit.log2());
            p.vline(x, inner.y_range(), Stroke::new(1.0, WARN));
        }
        let (mut hovered, mut pick) = (None, None);
        for (i, t) in self.tries.iter().enumerate().rev() {
            let at = pos2(pane.px(size(t.cost.ram)), pane.py(t.accuracy * 100.0));
            let response = ui.interact(Rect::from_center_size(at, vec2(16.0, 16.0)), ui.scope_id().with(("try", i)), Sense::click());
            let on = chosen == i || response.hovered();
            if t.fits {
                p.circle_filled(at, if on { 6.5 } else { 4.5 }, if on || i == 0 { REVERSE } else { mix(CHART, SIGNAL, 0.55) });
            } else {
                p.circle_stroke(at, 4.0, Stroke::new(1.2, FAINT));
            }
            if on {
                p.circle_stroke(at, 9.5, Stroke::new(1.5, INK));
            }
            if response.clicked() {
                pick = Some(t.number);
            }
            if response.hovered() {
                hovered = Some(i);
            }
            response.on_hover_text(format!("{}\n{:.1} % {}\n{} RAM, {:.1} ms", describe(&t.recipe), t.accuracy * 100.0, crate::desk::theirs(goal), bytes(t.cost.ram), t.ms));
        }
        if let Some(best) = self.tries.first().filter(|_| hovered.is_none()) {
            let at = pos2(pane.px(size(best.cost.ram)), pane.py(best.accuracy * 100.0));
            let right = at.x > inner.right() - 90.0;
            let (align, off) = if right { (Align2::RIGHT_TOP, vec2(-8.0, 5.0)) } else { (Align2::LEFT_TOP, vec2(8.0, 5.0)) };
            p.text(at + off, align, "best", text(11.0), INK);
        }

        let bottom = Rect::from_min_max(pos2(rect.left(), both.bottom() + 3.0), rect.max);
        p.rect_filled(bottom, 0.0, PANEL);
        let mut run = Vec::new();
        within(ui, bottom, |ui| {
            ui.spacing_mut().item_spacing.y = 0.0;
            let (head, _) = ui.allocate_exact_size(vec2(ui.available_width(), 30.0), Sense::hover());
            within(ui, head.shrink2(vec2(6.0, 3.0)), |ui| {
                ui.horizontal(|ui| {
                    let line = chosen + 1;
                    ui.label(format!("Line {line}"));
                    if tool(ui, Icon::Test, "Use these settings", true, "Takes them over for the next training") {
                        run.push(format!("use {line}"));
                    }
                    if tool(ui, Icon::Train, "Use and train", self.job.is_none(), "Trains them for the full time") {
                        run.extend([format!("use {line}"), "train".into()]);
                    }
                });
            });
            let table = Table::new(ui, &[("", 34.0), ("Settings", 0.0), (what, 150.0), ("Came from", 112.0), ("Memory", 72.0), ("Flash", 72.0), ("Time", 72.0), ("Fits", 66.0)]);
            ScrollArea::vertical().auto_shrink([false, false]).show_rows(ui, ROW - 1.0, self.tries.len(), |ui, rows| {
                for i in rows {
                    let t = &self.tries[i];
                    let cells = [
                        Cell::Number(format!("{}", i + 1)),
                        Cell::Text(describe(&t.recipe)),
                        Cell::Meter(t.accuracy, super::percent(t.accuracy), SIGNAL),
                        Cell::Text(origin(t)),
                        Cell::Number(bytes(t.cost.ram)),
                        Cell::Number(bytes(t.cost.flash)),
                        Cell::Number(format!("{:.1} ms", t.ms)),
                        Cell::Check(t.fits, if t.fits { "yes".into() } else { "no".into() }),
                    ];
                    if table.row(ui, chosen == i, &cells).clicked() {
                        pick = Some(t.number);
                    }
                }
            });
        });
        self.chosen = pick.or(self.chosen);
        for line in run {
            self.run(&line);
        }
    }

    /// What the tuner may spend.
    fn limits_bar(&mut self, ui: &mut Ui, rect: Rect) {
        ui.painter().rect_filled(rect, 0.0, PANEL);
        let b = self.budget();
        let (mut ram, mut flash, mut ms, mut lean) = (b.ram as f32 / 1024.0, b.flash as f32 / 1024.0, b.ms, b.lean * 1000.0);
        let mut run = None;
        within(ui, rect.shrink2(vec2(8.0, 3.0)), |ui| {
            ui.horizontal(|ui| {
                let value = |v| egui::DragValue::new(v).max_decimals(0);
                ui.label("At most");
                let mut changed = ui.add(value(&mut ram).range(0.5..=65_536.0).max_decimals(1).speed(0.5).suffix(" kB memory")).changed();
                changed |= ui.add(value(&mut flash).range(4.0..=1_048_576.0).speed(1.0).suffix(" kB flash")).changed();
                changed |= ui
                    .add(value(&mut ms).range(0.0..=10_000.0).speed(0.2).max_decimals(1).custom_formatter(|v, _| if v == 0.0 { "any time".into() } else { format!("{v:.1} ms") }))
                    .on_hover_text("Longest time for an answer. 0 means until the next one is due")
                    .changed();
                ui.add_space(8.0);
                ui.label("Half the memory is worth");
                changed |= ui.add(value(&mut lean).range(0.0..=100.0).speed(0.1).max_decimals(1).custom_formatter(|v, _| format!("{:.1} %", v / 10.0)).custom_parser(|t| t.trim_end_matches([' ', '%']).parse::<f64>().ok().map(|v| v * 10.0))).on_hover_text("So much accuracy it gives up for a model that needs half of the memory").changed();
                if changed {
                    self.limits = Some(((ram * 1024.0) as usize, (flash * 1024.0) as usize, ms, lean / 1000.0));
                    let b = self.budget();
                    self.tries.sort_by(|x, y| b.order(x, y));
                }
                if self.limits.is_some() && tool(ui, Icon::Undo, "Limits of the board", true, "60 % of the memory and flash of the chosen board") {
                    run = Some("limits off");
                }
            });
        });
        if let Some(line) = run {
            self.run(line);
        }
    }

    /// Every try in its order, and how the best one became better.
    fn progress(&mut self, ui: &mut Ui, rect: Rect) {
        let p = ui.painter().clone();
        back(&p, rect);
        title_at(&p, Rect::from_min_size(rect.min, vec2(rect.width(), 22.0)), "How it learned", "");
        let mut x = rect.left() + 112.0;
        for (word, kind) in [("yours", 0), ("random", 1), ("learned", 2)] {
            dot(&p, pos2(x, rect.top() + 11.0), kind);
            x = p.text(pos2(x + 8.0, rect.top() + 11.0), Align2::LEFT_CENTER, word, text(11.0), QUIET).right() + 16.0;
        }
        let inner = Rect::from_min_max(rect.min + vec2(0.0, 30.0), rect.max - vec2(SCALE, 24.0));
        let mut order: Vec<&Try> = self.tries.iter().collect();
        order.sort_by_key(|t| t.number);
        let mut sorted: Vec<f32> = order.iter().map(|t| t.accuracy * 100.0).collect();
        sorted.sort_by(f32::total_cmp);
        // A few hopeless ones should not press all others to the top.
        let least = sorted[sorted.len() / 10];
        let last = order.last().map_or(1, |t| t.number).max(10) as f64;
        let pane = Pane { rect: inner, x: [0.0, last + 0.5], y: [(least - 3.0).max(0.0), 101.0] };
        scale(&p, &pane, (inner.height() / 30.0) as usize);
        for v in crate::plot::ticks(0.0, last, 8) {
            p.vline(pane.px(v), inner.y_range(), Stroke::new(1.0, GRID));
            p.text(pos2(pane.px(v), inner.bottom() + 10.0), Align2::CENTER_CENTER, format!("{v:.0}"), mono(10.0), FAINT);
        }
        p.text(pos2(inner.right() - 8.0, inner.bottom() - 9.0), Align2::RIGHT_CENTER, "number of the try", text(11.0), QUIET);
        let mut best = f32::MIN;
        let mut stairs: Vec<(f64, f32)> = Vec::new();
        for t in order.iter().filter(|t| t.fits) {
            if t.accuracy > best {
                if best > f32::MIN {
                    stairs.push((t.number as f64, best * 100.0));
                }
                best = t.accuracy;
                stairs.push((t.number as f64, best * 100.0));
            }
        }
        if best > f32::MIN {
            stairs.push((last, best * 100.0));
            let shown: Vec<(f64, f32)> = stairs.iter().map(|q| (q.0, q.1.max(pane.y[0]))).collect();
            crate::plot::line(&p, &pane, &shown, SIGNAL, None, 1.5);
        }
        for t in &order {
            let at = pos2(pane.px(t.number as f64), pane.py((t.accuracy * 100.0).max(pane.y[0])));
            dot(&p, at, match t.origin {
                Origin::Yours => 0,
                Origin::Random => 1,
                Origin::Learned(_) => 2,
            });
            let hint = ui.interact(Rect::from_center_size(at, vec2(10.0, 10.0)), ui.scope_id().with(("order", t.number)), Sense::hover());
            hint.on_hover_text(format!("try {}: {}\n{:.1} %, {}", t.number, describe(&t.recipe), t.accuracy * 100.0, origin(t)));
        }
    }
}

/// Where a try came from, as a sign: a ring for chance, a disc for what was learned.
fn dot(p: &egui::Painter, at: egui::Pos2, kind: usize) {
    match kind {
        0 => {
            p.rect_filled(Rect::from_center_size(at, vec2(8.0, 8.0)), 0.0, INK);
        }
        1 => {
            p.circle_stroke(at, 3.2, Stroke::new(1.3, QUIET));
        }
        _ => {
            p.circle_filled(at, 3.8, CLASSES[0]);
        }
    }
}

fn origin(t: &Try) -> String {
    let full = if t.full && t.recipe.goal != Goal::Normal { ", in full" } else { "" };
    match t.origin {
        Origin::Yours => format!("yours{full}"),
        Origin::Random => format!("random{full}"),
        Origin::Learned(_) => format!("learned{full}"),
    }
}

/// What the tuner compares, for each goal.
fn measure(goal: Goal) -> &'static str {
    match goal {
        Goal::Kinds => "Right answers",
        Goal::Normal => "Told apart",
        Goal::Number => "Explained",
    }
}
