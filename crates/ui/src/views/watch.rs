//! For models that know only what is normal: how far everything is from it, and why.

use crate::desk::{Desk, Tested};
use crate::icons::Icon;
use crate::plot::{Pane, back, line};
use crate::theme::*;
use crate::widgets::*;
use egui::{Align2, Color32, CursorIcon, Rect, ScrollArea, Sense, Stroke, Ui, pos2, vec2};
use reflexwright_engine::anomaly::summary;
use reflexwright_engine::features::{Extractor, Scratch};
use reflexwright_studio::build::Trained;
use reflexwright_studio::rehearse::Alarm;

/// Looks at one window with the features of a build.
pub struct Eye {
    extractor: Extractor,
    scratch: Scratch,
    features: Vec<f32>,
    window: Vec<f32>,
    names: Vec<String>,
}

impl Eye {
    fn new(t: &Trained) -> Result<Self, String> {
        let m = &t.model;
        let extractor = Extractor::new(&m.block, m.input)?;
        let all = extractor.names(&m.axes);
        let used = m.anomaly.as_ref().map_or(&[][..], |a| &a.used);
        let names = if used.is_empty() { all } else { used.iter().map(|&u| all[u].clone()).collect() };
        Ok(Self { scratch: Scratch::default(), features: vec![0.0; extractor.len()], window: vec![0.0; m.input.len * m.input.axes], extractor, names })
    }

    /// How far every feature is from the nearest group, in deviations, and the score of all together.
    fn look(&mut self, t: &Trained) -> (Vec<f32>, f32) {
        let Some(a) = &t.model.anomaly else { return (Vec::new(), 0.0) };
        self.extractor.run(&self.window, &mut self.features, &mut self.scratch);
        let mut point = vec![0.0; a.width()];
        summary(&self.features, &t.model.scaler, &a.used, &mut point);
        let (group, score) = a.nearest(&point);
        let centre = &a.centres[group * point.len()..][..point.len()];
        (point.iter().zip(centre).map(|(p, c)| p - c).collect(), score)
    }
}

/// One row of scores for a label.
struct Row {
    name: String,
    color: Color32,
    normal: bool,
    scores: Vec<f32>,
}

/// Rows of scores over a common scale, with the border of the alarm across all of them. Returns
/// where the border was dragged to.
fn ridge(ui: &mut Ui, rect: Rect, rows: &[Row], border: f32) -> Option<f32> {
    let p = ui.painter_at(rect);
    let wide = rows.iter().map(|r| p.layout_no_wrap(r.name.clone(), text(TEXT), INK).size().x).fold(40.0, f32::max).min(130.0) + 34.0;
    let chart = Rect::from_min_max(rect.min + vec2(wide, 4.0), rect.max - vec2(104.0, 30.0));
    let (mut low, mut high) = (0.2f32, border * 2.0);
    for v in rows.iter().flat_map(|r| &r.scores).filter(|v| v.is_finite()) {
        (low, high) = (low.min(v.max(0.02)), high.max(*v));
    }
    let x = [low.log2() as f64, high.min(4000.0).log2() as f64 + 0.15];
    let scale = Pane { rect: chart, x, y: [0.0, 1.0] };
    let place = |v: f32| scale.px(v.max(1e-3).log2() as f64);
    for v in [0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0] {
        let at = place(v);
        if chart.x_range().contains(at) {
            p.vline(at, chart.y_range(), Stroke::new(1.0, GRID));
            p.text(pos2(at, chart.bottom() + 9.0), Align2::CENTER_CENTER, format!("{v}"), mono(10.0), FAINT);
        }
    }
    p.text(pos2(chart.center().x, rect.bottom() - 7.0), Align2::CENTER_CENTER, "how unusual, 1 is the edge of what was learned", text(11.0), QUIET);
    let each = chart.height() / rows.len().max(1) as f32;
    let bins = ((chart.width() / 5.0) as usize).clamp(20, 160);
    for (k, r) in rows.iter().enumerate() {
        let area = Rect::from_min_size(pos2(chart.left(), chart.top() + k as f32 * each), vec2(chart.width(), each - 2.0));
        let y = area.center().y;
        swatch(&p, pos2(rect.left() + 12.0, y), r.color);
        let name = short(&p, &r.name, text(TEXT), INK, wide - 28.0);
        p.galley(pos2(rect.left() + 21.0, y - name.size().y / 2.0), name, INK);
        p.hline(area.x_range(), area.bottom(), Stroke::new(1.0, LINE));
        let mut counts = vec![0.0f32; bins];
        for v in &r.scores {
            let at = ((v.max(1e-3).log2() as f64 - x[0]) / (x[1] - x[0]) * bins as f64) as usize;
            counts[at.min(bins - 1)] += 1.0;
        }
        // Few windows would give a comb, so neighbours share a little.
        let soft: Vec<f32> = (0..bins)
            .map(|i| [(0usize, 0.4f32), (1, 0.22), (2, 0.08)].iter().map(|&(d, w)| w * (counts.get(i + d).unwrap_or(&0.0) + if d > 0 { i.checked_sub(d).map_or(0.0, |j| counts[j]) } else { 0.0 })).sum())
            .collect();
        let top = soft.iter().fold(1e-6f32, |a, v| a.max(*v));
        let pane = Pane { rect: area, x: [0.0, bins as f64], y: [0.0, 1.12] };
        let points: Vec<(f64, f32)> = soft.iter().enumerate().map(|(i, v)| (i as f64 + 0.5, v / top)).collect();
        line(&p, &pane, &points, r.color, Some(0.0), 1.5);
        let above = r.scores.iter().filter(|v| **v > border).count() as f32 / r.scores.len().max(1) as f32;
        let good = if r.normal { above <= 0.02 } else { above >= 0.9 };
        p.text(pos2(rect.right() - 8.0, y), Align2::RIGHT_CENTER, format!("{:.1} % above", above * 100.0), mono(10.5), if good { QUIET } else { WARN });
    }
    let at = place(border).clamp(chart.left(), chart.right());
    p.vline(at, chart.y_range(), Stroke::new(1.5, INK));
    let tag = p.layout_no_wrap(format!("{border:.2}"), mono(10.0), CHART);
    let area = Rect::from_center_size(pos2(at, chart.bottom() + 9.0), tag.size() + vec2(8.0, 2.0));
    p.rect_filled(area, 0.0, REVERSE);
    p.galley(area.min + vec2(4.0, 1.0), tag, CHART);
    let response = ui.interact(chart, ui.scope_id().with("border"), Sense::click_and_drag()).on_hover_cursor(CursorIcon::ResizeHorizontal);
    response.interact_pointer_pos().map(|q| 2f32.powf(scale.at(q.x) as f32).clamp(0.05, 1000.0))
}

impl Desk {
    fn rows(&self, t: &Tested) -> Vec<Row> {
        let row = |(i, name): (usize, &String)| Row {
            name: name.clone(),
            color: self.color(name),
            normal: i < t.spread.normal,
            scores: t.spread.cuts.iter().zip(&t.spread.unusual).filter(|(c, _)| c.class == i).map(|(_, u)| *u).collect(),
        };
        t.spread.labels.iter().enumerate().map(row).filter(|r| !r.scores.is_empty()).collect()
    }

    /// In place of the network: what is watched, and how far it is from normal right now.
    pub fn watch_training(&mut self, ui: &mut Ui, rect: Rect) {
        let Some((build, t)) = self.trained() else { return };
        let left = Rect::from_min_size(rect.min, vec2((rect.width() * 0.5).round(), rect.height()));
        let right = Rect::from_min_max(pos2(left.right() + 3.0, rect.top()), rect.max);
        let p = ui.painter().clone();
        back(&p, left);
        let border = t.model.listening.unusual;
        title_at(&p, Rect::from_min_size(left.min, vec2(left.width(), 22.0)), "How far from normal", "drag the line to move the alarm");
        let rows = match self.tested.as_ref().filter(|x| x.build == build) {
            Some(tested) if !tested.spread.cuts.is_empty() => self.rows(tested),
            _ => vec![Row { name: "normal".into(), color: CLASSES[0], normal: true, scores: t.usual.clone() }],
        };
        let wanted = ridge(ui, Rect::from_min_max(left.min + vec2(0.0, 26.0), left.max - vec2(0.0, 4.0)), &rows, border);

        // Every watched feature, the farthest first.
        p.rect_filled(right, 0.0, PANEL);
        if self.eye.as_ref().is_none_or(|e| e.0 != build) {
            self.eye = Eye::new(t).ok().map(|e| (build, e));
        }
        let mut source = String::new();
        let (mut far, mut score) = (Vec::new(), 0.0);
        if let (Some((_, eye)), Some(t)) = (&mut self.eye, self.project.builds.get(build)) {
            let input = t.model.input;
            let live = self.live.connection.is_some() && self.live.ready && self.live.silent.is_none();
            let end = self.live.end() - self.live.first;
            if live && end >= input.len {
                let from = (end - input.len) * input.axes;
                eye.window.copy_from_slice(&self.live.readings[from..from + input.len * input.axes]);
                source = "live, from the sensor".into();
            } else if let Some(r) = self.selected.and_then(|id| self.project.data.recordings.iter().find(|r| r.id == id)).filter(|r| r.axes.len() == input.axes) {
                r.copy(self.cursor as isize, &mut eye.window);
                source = format!("{} at {:.2} s", r.name, self.cursor as f32 / r.rate);
            }
            (far, score) = eye.look(t);
        }
        within(ui, right, |ui| {
            ui.spacing_mut().item_spacing.y = 0.0;
            title(ui, "What it watches", &source);
            let (head, _) = ui.allocate_exact_size(vec2(ui.available_width(), 44.0), Sense::hover());
            let p = ui.painter_at(head);
            let (word, color) = if source.is_empty() { ("no window", FAINT) } else if score > border { ("unusual", WARN) } else { ("normal", GOOD) };
            p.circle_filled(head.left_center() + vec2(15.0, 0.0), 5.0, color);
            p.text(head.left_center() + vec2(28.0, 0.0), Align2::LEFT_CENTER, word, medium(18.0), INK);
            p.text(head.right_center() - vec2(10.0, 0.0), Align2::RIGHT_CENTER, format!("{score:.2} of {border:.2}"), mono(13.0), INK);
            Table::new(ui, &[("Feature", 150.0), ("Deviations from the nearest group", 0.0), ("", 58.0)]);
            let Some((_, eye)) = &self.eye else { return };
            let mut order: Vec<usize> = (0..far.len()).collect();
            order.sort_by(|a, b| far[*b].abs().total_cmp(&far[*a].abs()));
            let most = far.iter().fold(4.0f32, |a, v| a.max(v.abs()));
            ScrollArea::vertical().id_salt("watched").auto_shrink([false, false]).show_rows(ui, 19.0, order.len(), |ui, rows| {
                for k in rows {
                    let i = order[k];
                    let (r, _) = ui.allocate_exact_size(vec2(ui.available_width(), 19.0), Sense::hover());
                    let p = ui.painter_at(r);
                    let name = short(&p, &eye.names[i], text(TEXT), INK, 136.0);
                    p.galley(pos2(r.left() + 7.0, r.center().y - name.size().y / 2.0), name, INK);
                    // Lower to the left, higher to the right of the middle.
                    let bar = Rect::from_min_max(pos2(r.left() + 154.0, r.top() + 5.0), pos2(r.right() - 62.0, r.bottom() - 5.0));
                    let middle = bar.center().x;
                    let reach = far[i] / most * bar.width() / 2.0;
                    p.rect_filled(bar, 0.0, GRID);
                    p.rect_filled(Rect::from_x_y_ranges(middle.min(middle + reach)..=middle.max(middle + reach), bar.y_range()), 0.0, if far[i].abs() > 4.0 { WARN } else { SIGNAL });
                    p.vline(middle, r.shrink(2.0).y_range(), Stroke::new(1.0, QUIET));
                    p.text(pos2(r.right() - 8.0, r.center().y), Align2::RIGHT_CENTER, format!("{:+.1}", far[i]), mono(DATA), INK);
                }
            });
        });
        self.move_alarm(wanted, border);
    }

    fn move_alarm(&mut self, wanted: Option<f32>, now: f32) {
        if let Some(unusual) = wanted.map(|w| (w * 100.0).round() / 100.0).filter(|w| (w - now).abs() > 0.004) {
            let mut listening = self.project.recipe.listening.clone();
            listening.unusual = unusual;
            self.listen(listening);
        }
    }

    pub fn watch_test(&mut self, ui: &mut Ui, rect: Rect) {
        let Some((build, trained)) = self.trained() else { return };
        let border = trained.model.listening.unusual;
        let Some(t) = self.tested.as_ref().filter(|t| t.build == build) else { return };
        let p = ui.painter().clone();
        let (usual, strange) = t.spread.sides();
        let share = |v: &[f32], above: bool| v.iter().filter(|s| (**s > border) == above).count() as f32 / v.len().max(1) as f32;
        let (sick, well): (Vec<&Alarm>, Vec<&Alarm>) = t.alarms.iter().partition(|a| a.strange);
        let found = sick.iter().filter(|a| a.right > 0).count();
        let wrong = well.iter().filter(|a| a.wrong > 0).count();
        let delays: Vec<f32> = sick.iter().filter_map(|a| a.delay).collect();
        let delay = delays.iter().sum::<f32>() / delays.len().max(1) as f32;
        let none = |v: &[f32], text: String| if v.is_empty() { "-".into() } else { text };
        let values = [
            ("Faults noticed", format!("{found} of {}", sick.len()), "recordings".to_string()),
            ("False alarms", format!("{wrong} of {}", well.len()), "normal recordings".into()),
            ("Normal windows", none(&usual, super::percent(share(&usual, false))), format!("of {} below", usual.len())),
            ("Unusual windows", none(&strange, super::percent(share(&strange, true))), format!("of {} above", strange.len())),
            ("Until it reacts", none(&delays, format!("{delay:.2} s")), "on average".into()),
        ];
        let tiles = Rect::from_min_size(rect.min, vec2(rect.width(), 50.0));
        within(ui, tiles, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 3.0;
                for (name, value, note) in &values {
                    tile(ui, (tiles.width() - 12.0) / 5.0, name, value, note);
                }
            });
        });
        let rest = Rect::from_min_max(pos2(rect.left(), tiles.bottom() + 3.0), rect.max);
        let top = Rect::from_min_size(rest.min, vec2(rest.width(), (rest.height() * 0.5).round()));
        back(&p, top);
        title_at(&p, Rect::from_min_size(top.min, vec2(top.width(), 22.0)), "How far from normal", "drag the line to move the alarm");
        let mut run = None;
        within(ui, Rect::from_min_size(pos2(top.left() + 132.0, top.top() - 1.0), vec2(130.0, 24.0)), |ui| {
            if tool(ui, Icon::Find, "Take the best", !t.others.is_empty(), "The border with the fewest mistakes on both sides, chosen with recordings outside of this test") {
                run = Some("alarm best".to_string());
            }
        });
        let rows = self.rows(t);
        let wanted = ridge(ui, Rect::from_min_max(top.min + vec2(0.0, 26.0), top.max - vec2(0.0, 4.0)), &rows, border);

        let low = Rect::from_min_max(pos2(rest.left(), top.bottom() + 3.0), rest.max);
        let a = Rect::from_min_size(low.min, vec2((low.width() * 0.56).round(), low.height()));
        let b = Rect::from_min_max(pos2(a.right() + 3.0, a.top()), low.max);
        p.rect_filled(a, 0.0, PANEL);
        let mut open = None;
        within(ui, a, |ui| {
            ui.spacing_mut().item_spacing.y = 0.0;
            title(ui, "Every recording, as the chip would hear it", if t.spread.borrowed { "no fault was set aside for the test" } else { "" });
            let table = Table::new(ui, &[("Recording", 0.0), ("It is", 128.0), ("Alarms", 54.0), ("After", 62.0), ("", 88.0)]);
            // What went wrong stands on top.
            let bad = |a: &Alarm| if a.strange { a.right == 0 } else { a.wrong > 0 };
            let mut order: Vec<_> = t.alarms.iter().collect();
            order.sort_by_key(|a| (!bad(a), !a.strange));
            ScrollArea::vertical().id_salt("alarms").auto_shrink([false, false]).show_rows(ui, ROW - 1.0, order.len(), |ui, rows| {
                for a in &order[rows] {
                    let Some(r) = self.project.data.recordings.get(a.recording) else { continue };
                    let label = r.spans.iter().map(|s| &s.label).find(|l| !trained.normal().contains(l)).or(r.spans.first().map(|s| &s.label)).cloned().unwrap_or_default();
                    let cells = [
                        Cell::Text(r.name.clone()),
                        Cell::Class(self.color(&label), label),
                        Cell::Number(format!("{}", a.right + a.wrong)),
                        Cell::Number(a.delay.map_or("-".into(), |d| format!("{d:.2} s"))),
                        Cell::Check(!bad(a), match (a.strange, bad(a)) {
                            (true, false) => "noticed".into(),
                            (true, true) => "missed".into(),
                            (false, false) => "quiet".into(),
                            _ => "false alarm".into(),
                        }),
                    ];
                    if table.row(ui, false, &cells).on_hover_text("Open it").clicked() {
                        open = Some((r.id, r.len()));
                    }
                }
            });
        });
        p.rect_filled(b, 0.0, PANEL);
        let right = |i: usize| (t.spread.unusual[i] <= border) == (t.spread.cuts[i].class < t.spread.normal);
        let rights: Vec<bool> = (0..t.spread.cuts.len()).map(right).collect();
        let mut rows = self.shares_of(&t.spread.labels, &t.spread.cuts, |i| rights[i] as usize as f32);
        if self.by_group {
            rows.sort_by(|a, b| a.mean.total_cmp(&b.mean));
        }
        self.shares_table(ui, b, "On the right side", &rows, |v| (v, super::percent(v)));
        if let Some((id, len)) = open {
            self.select(id);
            self.zoom = [0.0, len as f64];
            self.view = crate::desk::View::Recording;
        }
        if let Some(line) = run {
            self.run(&line);
        } else {
            self.move_alarm(wanted, border);
        }
    }
}
