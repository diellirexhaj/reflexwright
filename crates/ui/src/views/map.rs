//! All windows as a cloud of points. What looks alike to the network lies close together.

use crate::desk::{Desk, View};
use crate::theme::*;
use crate::widgets::*;
use reflexwright_studio::recipe::Goal;
use egui::{Color32, CursorIcon, Painter, Pos2, Rect, Sense, Shape, Stroke, Ui, pos2, vec2};

/// From where the cloud is seen.
pub struct Turn {
    pub yaw: f32,
    pub pitch: f32,
    pub size: f32,
    /// Shows only the windows that the model gets wrong in colour.
    pub mistakes: bool,
    /// The label under the mouse, which stands out.
    pub lit: Option<usize>,
}

impl Default for Turn {
    fn default() -> Self {
        Self { yaw: 0.6, pitch: 0.35, size: 1.0, mistakes: false, lit: None }
    }
}

/// A different shape for every label, so that colour is not the only difference.
fn point(p: &Painter, at: Pos2, r: f32, shape: usize, color: Color32) {
    let corner = |a: f32, r: f32| at + vec2(a.cos(), a.sin()) * r;
    let polygon = |n: usize, turn: f32, r: f32| Shape::convex_polygon((0..n).map(|i| corner(turn + std::f32::consts::TAU * i as f32 / n as f32, r)).collect(), color, Stroke::NONE);
    use std::f32::consts::{FRAC_PI_2, FRAC_PI_4};
    match shape % 6 {
        0 => {
            p.circle_filled(at, r, color);
        }
        1 => {
            p.add(polygon(4, FRAC_PI_4, r * 1.25));
        }
        2 => {
            p.add(polygon(3, -FRAC_PI_2, r * 1.4));
        }
        3 => {
            p.add(polygon(4, 0.0, r * 1.4));
        }
        4 => {
            p.add(polygon(3, FRAC_PI_2, r * 1.4));
        }
        _ => {
            p.circle_stroke(at, r * 0.9, Stroke::new(1.3, color));
        }
    }
}

impl Desk {
    pub fn map_view(&mut self, ui: &mut Ui, rect: Rect) {
        let Some((build, trained)) = self.trained() else {
            return empty(ui, rect, "No build yet", "The map shows what a trained network thinks of all windows");
        };
        let goal = trained.model.goal();
        let tenth = trained.model.number.as_ref().map(|n| n.write((n.range[1] - n.range[0]) * 0.1));
        let classes = self.cloud.as_ref().map_or(Vec::new(), |c| c.labels.clone());
        if self.cloud.as_ref().is_none_or(|c| c.build != build) {
            if self.job.is_none() {
                self.run("map");
            }
            return empty(ui, rect, "Drawing the map", "Windows that look alike to the network move together");
        }
        let colors: Vec<Color32> = classes.iter().map(|c| self.color(c)).collect();
        let p = ui.painter().clone();
        p.rect_filled(rect, 0.0, CHART);
        let bar = Rect::from_min_size(rect.min, vec2(rect.width(), 27.0));
        let mut mistakes = self.turn.mistakes;
        let Some(cloud) = &self.cloud else { return };
        let wrong = cloud.right.iter().filter(|r| !**r).count();
        p.rect_filled(bar, 0.0, PANEL);
        self.turn.lit = None;
        within(ui, bar.shrink2(vec2(6.0, 3.0)), |ui| {
            ui.horizontal(|ui| {
                if let Some(i) = choice(ui, &["All windows", "Only mistakes"], Some(mistakes as usize)) {
                    mistakes = i == 1;
                }
                ui.add_space(10.0);
                let number = goal == Goal::Number;
                if let (true, Some(low), Some(high)) = (number, classes.first(), classes.last()) {
                    // Numbers have an order, so one scale says more than a sign for each of them.
                    ui.label(egui::RichText::new(low).color(INK));
                    let (r, _) = ui.allocate_exact_size(vec2(150.0, ROW), Sense::hover());
                    let each = r.width() / 30.0;
                    for i in 0..30 {
                        let part = Rect::from_min_size(pos2(r.left() + i as f32 * each, r.center().y - 4.0), vec2(each - 1.0, 8.0));
                        ui.painter().rect_filled(part, 0.0, amount(i as f32 / 29.0));
                    }
                    ui.label(egui::RichText::new(high).color(INK));
                }
                for (i, c) in classes.iter().enumerate().filter(|_| !number) {
                    let galley = ui.painter().layout_no_wrap(c.clone(), text(TEXT), INK);
                    // The names also stand in the map, so the rest may be missing here.
                    if ui.available_width() < galley.size().x + 200.0 {
                        break;
                    }
                    let (r, response) = ui.allocate_exact_size(vec2(galley.size().x + 24.0, ROW), Sense::hover());
                    point(ui.painter(), pos2(r.left() + 7.0, r.center().y), 4.0, i, colors[i]);
                    ui.painter().galley(pos2(r.left() + 17.0, r.center().y - galley.size().y / 2.0), galley, INK);
                    if response.hovered() {
                        self.turn.lit = Some(i);
                    }
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(egui::RichText::new(format!("{} windows, {wrong} {}", cloud.points.len(), if number { "far off" } else { "wrong" })).font(mono(10.5)));
                });
            });
        });
        self.turn.mistakes = mistakes;

        let area = Rect::from_min_max(pos2(rect.left(), bar.bottom()), rect.max);
        let response = ui.interact(area, ui.scope_id().with("cloud"), Sense::click_and_drag()).on_hover_and_drag_cursor(CursorIcon::Grab);
        let turn = &mut self.turn;
        if response.dragged() {
            turn.yaw += response.drag_delta().x * 0.008;
            turn.pitch = (turn.pitch + response.drag_delta().y * 0.008).clamp(-1.5, 1.5);
        }
        if response.hovered() {
            let turned = ui.input(|i| i.smooth_scroll_delta().y);
            turn.size = (turn.size * (turned * 0.003).exp()).clamp(0.4, 8.0);
        }
        let p = p.with_clip_rect(area);
        let (sy, cy) = turn.yaw.sin_cos();
        let (sp, cp) = turn.pitch.sin_cos();
        let radius = area.width().min(area.height()) * 0.42 * turn.size;
        let center = area.center();
        let look = |q: [f32; 3]| -> (Pos2, f32) {
            let (x, z) = (q[0] * cy + q[2] * sy, q[2] * cy - q[0] * sy);
            let (y, z) = (q[1] * cp - z * sp, z * cp + q[1] * sp);
            let near = 1.0 / (1.0 - z * 0.22);
            (center + vec2(x, y) * radius * near, z)
        };
        // A cage around it makes the depth visible.
        let edge = 0.95;
        for i in 0..8usize {
            for axis in 0..3 {
                if i & (1 << axis) == 0 {
                    let corner = |i: usize| [0, 1, 2].map(|a| if i & (1 << a) == 0 { -edge } else { edge });
                    let ((a, za), (b, zb)) = (look(corner(i)), look(corner(i | (1 << axis))));
                    p.line_segment([a, b], Stroke::new(1.0, mix(CHART, LINE, 0.45 + 0.25 * (za + zb))));
                }
            }
        }
        let mut order: Vec<(usize, Pos2, f32)> = cloud.points.iter().enumerate().map(|(i, q)| (i, look(*q).0, look(*q).1)).collect();
        order.sort_by(|a, b| a.2.total_cmp(&b.2));
        let mouse = response.hover_pos();
        let mut nearest: Option<(f32, usize, Pos2)> = None;
        for &(i, at, z) in &order {
            let class = cloud.cuts[i].class;
            let depth = 0.62 + 0.38 * ((z + 1.0) / 2.0).clamp(0.0, 1.0);
            let faded = turn.lit.is_some_and(|l| l != class) || turn.mistakes && cloud.right[i];
            let color = if faded { mix(CHART, NOTHING, 0.22) } else { mix(CHART, colors[class], depth) };
            let r = (3.0 + z).clamp(2.2, 4.4) * if turn.mistakes && !cloud.right[i] { 1.5 } else { 1.0 };
            point(&p, at, r, if goal == Goal::Number { 0 } else { class }, color);
            if !cloud.right[i] && !faded {
                p.circle_stroke(at, r + 3.0, Stroke::new(1.2, INK));
            }
            if let Some(m) = mouse.filter(|_| !faded) {
                let d = m.distance(at);
                if d < 9.0 && nearest.is_none_or(|n| d <= n.0) {
                    nearest = Some((d, i, at));
                }
            }
        }
        // Names in the middle of their points
        for (c, name) in classes.iter().enumerate() {
            let own: Vec<Pos2> = order.iter().filter(|(i, ..)| cloud.cuts[*i].class == c).map(|o| o.1).collect();
            if own.is_empty() || turn.lit.is_some_and(|l| l != c) {
                continue;
            }
            // The median stays with the crowd when a few points lie far away.
            let middle = |f: fn(&Pos2) -> f32| {
                let mut v: Vec<f32> = own.iter().map(f).collect();
                v.sort_by(f32::total_cmp);
                v[v.len() / 2]
            };
            let galley = p.layout_no_wrap(name.clone(), medium(12.5), INK);
            let r = Rect::from_center_size(pos2(middle(|q| q.x), middle(|q| q.y)), galley.size() + vec2(12.0, 5.0));
            p.rect_filled(r, 0.0, fade(CHART, 0.84));
            p.hline(r.x_range(), r.bottom(), Stroke::new(2.0, colors[c]));
            p.galley(r.min + vec2(6.0, 2.0), galley, INK);
        }
        if let Some((_, i, at)) = nearest {
            p.circle_stroke(at, 7.0, Stroke::new(1.5, INK));
            let cut = cloud.cuts[i];
            let open = response.clicked();
            if let Some(r) = self.project.data.recordings.get(cut.recording) {
                let (id, len, rate) = (r.id, r.len(), r.rate);
                let seconds = cut.start.max(0) as f32 / rate;
                let verdict = match (goal, cloud.right[i]) {
                    (Goal::Kinds, true) => "recognised".to_string(),
                    (Goal::Kinds, false) => "taken for something else".into(),
                    (Goal::Normal, true) => "on the right side of the alarm".into(),
                    (Goal::Normal, false) => "on the wrong side of the alarm".into(),
                    (Goal::Number, true) => format!("off by less than {}", tenth.unwrap_or_default()),
                    (Goal::Number, false) => format!("off by more than {}", tenth.unwrap_or_default()),
                };
                response.on_hover_text_at_pointer(format!("{}\n{} at {seconds:.2} s\n{verdict}", classes[cut.class], r.name));
                if open {
                    self.open_at(id, cut.start.max(0) as usize, len);
                }
            }
        }
    }

    /// Opens a recording around one window.
    pub fn open_at(&mut self, id: u64, start: usize, len: usize) {
        self.select(id);
        let window = self.trained().map_or(100, |(_, t)| t.model.input.len);
        self.cursor = start;
        (self.range, self.span) = (Some((start, (start + window).min(len))), None);
        let air = window as f64;
        self.zoom = [(start as f64 - air).max(0.0), (start as f64 + 2.0 * air).min(len as f64)];
        self.view = View::Recording;
    }
}
