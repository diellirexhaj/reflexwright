//! Pieces that the panels are made of.

use crate::icons::{self, Icon};
use crate::plot::{meter, meter_on};
use crate::theme::*;
use egui::text::{LayoutJob, TextWrapping};
use egui::{Align, Align2, Color32, CursorIcon, Frame, Layout, Margin, Painter, Rect, Response, Role, Sense, Stroke, StrokeKind, TextEdit, Ui, UiBuilder, WidgetInfo, pos2, vec2};

/// Puts something into a fixed part of the screen.
pub fn within<R>(ui: &mut Ui, rect: Rect, show: impl FnOnce(&mut Ui) -> R) -> R {
    let mut child = ui.new_child(UiBuilder::new().max_rect(rect).layout(Layout::top_down(Align::Min)));
    child.set_clip_rect(rect.intersect(ui.clip_rect()));
    show(&mut child)
}

/// One line of text that ends with dots when it does not fit.
pub fn short(p: &Painter, text: &str, font: egui::FontId, color: Color32, width: f32) -> std::sync::Arc<egui::Galley> {
    let mut job = LayoutJob::simple_singleline(text.into(), font, color);
    job.wrap = TextWrapping::truncate_at_width(width.max(8.0));
    p.layout_job(job)
}

/// The bar above a panel: its name, and a note on the right.
pub fn title(ui: &mut Ui, name: &str, note: &str) {
    let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 22.0), Sense::hover());
    title_at(ui.painter(), rect, name, note);
}

pub fn title_at(p: &Painter, rect: Rect, name: &str, note: &str) {
    p.rect_filled(rect, 0.0, RAISED);
    p.hline(rect.x_range(), rect.bottom() - 0.5, Stroke::new(1.0, LINE));
    let name = p.text(rect.left_center() + vec2(8.0, 0.0), Align2::LEFT_CENTER, name, medium(TEXT), INK);
    let note = short(p, note, mono(10.5), QUIET, rect.right() - name.right() - 24.0);
    p.galley(pos2(rect.right() - 8.0 - note.size().x, rect.center().y - note.size().y / 2.0), note, QUIET);
}

/// A button with an icon.
pub fn tool(ui: &mut Ui, icon: Icon, text: &str, enabled: bool, hint: &str) -> bool {
    tool_in(ui, icon, text, enabled, hint, None)
}

pub fn tool_in(ui: &mut Ui, icon: Icon, text: &str, enabled: bool, hint: &str, color: Option<Color32>) -> bool {
    let font = text_font();
    let galley = ui.painter().layout_no_wrap(text.into(), font, INK);
    let wide = if text.is_empty() { 26.0 } else { galley.size().x + 32.0 };
    let sense = if enabled { Sense::click() } else { Sense::hover() };
    let (rect, response) = ui.allocate_exact_size(vec2(wide, 24.0), sense);
    let down = response.is_pointer_button_down_on();
    let (fill, ink) = match (enabled, down, response.hovered() || response.has_focus()) {
        (false, ..) => (Color32::TRANSPARENT, FAINT),
        (_, true, _) => (REVERSE, PANEL),
        (_, _, true) => (HOVER, INK),
        _ => (Color32::TRANSPARENT, INK),
    };
    ui.painter().rect_filled(rect, 1.0, fill);
    let place = Rect::from_min_size(rect.min + vec2(5.0, 4.0), vec2(16.0, 16.0));
    icons::draw(ui.painter(), place, icon, if enabled && !down { color.unwrap_or(ink) } else { ink });
    ui.painter().galley_with_override_text_color(pos2(rect.left() + 25.0, rect.center().y - galley.size().y / 2.0), galley, ink);
    let name = if text.is_empty() { hint } else { text };
    response.widget_info(|| WidgetInfo::labeled(Role::Button, enabled, name));
    let clicked = response.clicked();
    response.on_hover_text(hint).on_hover_cursor(CursorIcon::Default);
    clicked
}

fn text_font() -> egui::FontId {
    text(TEXT)
}

/// Several words of which one is chosen. The chosen one is drawn in reverse.
pub fn choice<S: AsRef<str>>(ui: &mut Ui, items: &[S], chosen: Option<usize>) -> Option<usize> {
    let mut out = None;
    let gap = std::mem::replace(&mut ui.spacing_mut().item_spacing.x, 0.0);
    ui.horizontal(|ui| {
        for (i, item) in items.iter().enumerate() {
            let galley = ui.painter().layout_no_wrap(item.as_ref().into(), text_font(), INK);
            let (rect, response) = ui.allocate_exact_size(vec2(galley.size().x + 16.0, ROW), Sense::click());
            let on = chosen == Some(i);
            let (fill, ink) = match (on, response.hovered() || response.has_focus()) {
                (true, _) => (REVERSE, PANEL),
                (_, true) => (HOVER, INK),
                _ => (RAISED, QUIET),
            };
            ui.painter().rect_filled(rect, 0.0, fill);
            if i > 0 {
                ui.painter().vline(rect.left() + 0.5, rect.y_range(), Stroke::new(1.0, LINE));
            }
            ui.painter().galley_with_override_text_color(rect.center() - galley.size() / 2.0, galley, ink);
            response.widget_info(|| WidgetInfo::selected(Role::RadioButton, true, on, item.as_ref()));
            if response.clicked() {
                out = Some(i);
            }
        }
    });
    ui.spacing_mut().item_spacing.x = gap;
    out
}

/// A name on the left and something to change it with on the right.
pub fn setting(ui: &mut Ui, name: &str, hint: &str, control: impl FnOnce(&mut Ui)) {
    ui.horizontal(|ui| {
        let (rect, response) = ui.allocate_exact_size(vec2(104.0, ROW), Sense::hover());
        ui.painter_at(rect).text(rect.left_center(), Align2::LEFT_CENTER, name, text(TEXT), QUIET);
        if !hint.is_empty() {
            response.on_hover_text(hint);
        }
        control(ui);
    });
}

/// A field for a line of text.
pub fn field<'a>(value: &'a mut String, hint: &'static str, width: f32) -> TextEdit<'a> {
    TextEdit::singleline(value)
        .font(mono(DATA))
        .hint_text(hint)
        .desired_width(width)
        .align(Align2::LEFT_CENTER)
        .min_size(vec2(0.0, ROW))
        .frame(Frame::new().fill(CHART).stroke(Stroke::new(1.0, LINE)).inner_margin(Margin::symmetric(5, 2)))
}

/// A large number with a name.
pub fn tile(ui: &mut Ui, width: f32, name: &str, value: &str, note: &str) {
    let (rect, response) = ui.allocate_exact_size(vec2(width, 50.0), Sense::hover());
    let p = ui.painter_at(rect);
    p.rect_filled(rect, 0.0, CHART);
    p.text(rect.min + vec2(8.0, 6.0), Align2::LEFT_TOP, name, text(11.0), QUIET);
    let end = p.text(rect.left_bottom() + vec2(8.0, -6.0), Align2::LEFT_BOTTOM, value, medium(18.0), INK).right_bottom();
    let room = rect.right() - end.x - 10.0;
    let whole = p.layout_no_wrap(note.into(), mono(10.0), QUIET);
    let cut = whole.size().x > room;
    // Half a word says nothing, so a note that does not fit moves into the hint.
    if !cut {
        p.galley(end + vec2(6.0, -2.0 - whole.size().y), whole, QUIET);
    }
    if cut && !note.is_empty() {
        response.on_hover_text(format!("{value} {note}"));
    }
}

pub fn swatch(p: &Painter, center: egui::Pos2, color: Color32) {
    p.rect_filled(Rect::from_center_size(center, vec2(8.0, 8.0)), 0.0, color);
}

/// Says that there is nothing to see yet, and what to do about it.
pub fn empty(ui: &Ui, rect: Rect, what: &str, how: &str) {
    let p = ui.painter();
    p.rect_filled(rect, 0.0, CHART);
    p.text(rect.center() - vec2(0.0, 4.0), Align2::CENTER_BOTTOM, what, medium(15.0), INK);
    p.text(rect.center() + vec2(0.0, 4.0), Align2::CENTER_TOP, how, text(TEXT), QUIET);
}

pub enum Cell {
    Text(String),
    /// Numbers stand on the right.
    Number(String),
    Class(Color32, String),
    /// A share from 0 to 1 with its number. The colour tells whether it is too much.
    Meter(f32, String, Color32),
    /// A sign that says yes or no, and a word.
    Check(bool, String),
    Line(Vec<f32>),
}

/// A table whose lines can be chosen.
pub struct Table {
    /// Left and right edge of every column, from the left edge of the table.
    columns: Vec<(f32, f32)>,
}

impl Table {
    /// Names and widths. A width of 0 takes what is left.
    pub fn new(ui: &mut Ui, columns: &[(&str, f32)]) -> Self {
        let all = ui.available_width();
        let loose = columns.iter().filter(|c| c.1 == 0.0).count().max(1) as f32;
        let wanted: f32 = columns.iter().map(|c| c.1).sum();
        // In a narrow panel the other columns give some of their room to the names.
        let names: f32 = columns.iter().filter(|c| c.1 == 0.0).map(|c| if c.0.is_empty() { 46.0 } else { 120.0 }).sum();
        let squeeze = ((all - names) / wanted.max(1.0)).clamp(0.62, 1.0);
        let fixed = wanted * squeeze;
        let mut x = 0.0;
        let columns: Vec<_> = columns
            .iter()
            .map(|(name, w)| {
                let w = if *w == 0.0 { ((all - fixed) / loose).max(40.0) } else { *w * squeeze };
                x += w;
                (*name, (x - w, x))
            })
            .collect();
        let (rect, _) = ui.allocate_exact_size(vec2(all, 20.0), Sense::hover());
        let p = ui.painter_at(rect);
        p.rect_filled(rect, 0.0, RAISED);
        p.hline(rect.x_range(), rect.bottom() - 0.5, Stroke::new(1.0, LINE));
        for (i, (name, (a, b))) in columns.iter().enumerate() {
            let x = rect.left() + a;
            if i > 0 {
                p.vline(x + 0.5, rect.shrink(4.0).y_range(), Stroke::new(1.0, LINE));
            }
            let galley = short(&p, name, text(11.0), QUIET, b - a - 8.0);
            p.galley(pos2(x + 7.0, rect.center().y - galley.size().y / 2.0), galley, QUIET);
        }
        Self { columns: columns.into_iter().map(|c| c.1).collect() }
    }

    /// A line that only says something.
    pub fn note(&self, ui: &mut Ui, what: &str) {
        let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), ROW - 1.0), Sense::hover());
        ui.painter_at(rect).text(rect.left_center() + vec2(7.0, 0.0), Align2::LEFT_CENTER, what, text(TEXT), QUIET);
    }

    pub fn row(&self, ui: &mut Ui, chosen: bool, cells: &[Cell]) -> Response {
        let spacing = std::mem::replace(&mut ui.spacing_mut().item_spacing.y, 0.0);
        let (rect, response) = ui.allocate_exact_size(vec2(ui.available_width(), ROW - 1.0), Sense::click());
        ui.spacing_mut().item_spacing.y = spacing;
        if !ui.is_rect_visible(rect) {
            return response;
        }
        let (fill, ink, weak) = match (chosen, response.hovered() || response.has_focus()) {
            (true, _) => (REVERSE, PANEL, LINE),
            (_, true) => (HOVER, INK, QUIET),
            _ => (Color32::TRANSPARENT, INK, QUIET),
        };
        let p = ui.painter_at(rect);
        p.rect_filled(rect, 0.0, fill);
        let mut words = Vec::new();
        for (cell, &(a, b)) in cells.iter().zip(&self.columns) {
            let area = Rect::from_min_max(pos2(rect.left() + a + 7.0, rect.top()), pos2(rect.left() + b - 8.0, rect.bottom()));
            let p = p.with_clip_rect(area.intersect(p.clip_rect()));
            match cell {
                Cell::Text(t) => {
                    let galley = short(&p, t, text(TEXT), ink, area.width());
                    p.galley(area.left_center() - vec2(0.0, galley.size().y / 2.0), galley, ink);
                    words.push(t.clone());
                }
                Cell::Number(t) => {
                    p.text(area.right_center(), Align2::RIGHT_CENTER, t, mono(DATA), ink);
                    words.push(t.clone());
                }
                Cell::Class(c, t) => {
                    swatch(&p, area.left_center() + vec2(4.0, 0.0), *c);
                    let galley = short(&p, t, text(TEXT), ink, area.width() - 14.0);
                    p.galley(area.left_center() + vec2(14.0, -galley.size().y / 2.0), galley, ink);
                    words.push(t.clone());
                }
                Cell::Meter(share, t, c) => {
                    let room = 54.0;
                    let bar = Rect::from_min_max(pos2(area.left(), area.top() + 6.0), pos2(area.right() - room, area.bottom() - 6.0));
                    if bar.width() < 14.0 {
                        // Only the number fits.
                    } else if chosen { meter_on(&p, bar, *share, PANEL, mix(REVERSE, PANEL, 0.22)) } else { meter(&p, bar, *share, *c) }
                    p.text(area.right_center(), Align2::RIGHT_CENTER, t, mono(DATA), ink);
                    words.push(t.clone());
                }
                Cell::Check(yes, t) => {
                    let (icon, c) = if *yes { (Icon::Test, GOOD) } else { (Icon::Delete, BAD) };
                    icons::draw(&p, Rect::from_center_size(area.left_center() + vec2(6.0, 0.0), vec2(12.0, 12.0)), icon, c);
                    p.text(area.left_center() + vec2(17.0, 0.0), Align2::LEFT_CENTER, t, text(TEXT), if *yes { ink } else { weak });
                    words.push(t.clone());
                }
                Cell::Line(values) => spark(&p, area.shrink2(vec2(0.0, 3.0)), values, weak),
            }
        }
        response.widget_info(|| WidgetInfo::selected(Role::Button, true, chosen, words.join(", ")));
        response
    }
}

/// A tiny chart without a scale.
pub fn spark(p: &Painter, rect: Rect, values: &[f32], color: Color32) {
    let (low, high) = values.iter().fold((f32::MAX, f32::MIN), |(a, b), v| (a.min(*v), b.max(*v)));
    if values.len() < 2 || low > high {
        return;
    }
    let size = (high - low).max(1e-6);
    let points = values
        .iter()
        .enumerate()
        .map(|(i, v)| pos2(rect.left() + i as f32 / (values.len() - 1) as f32 * rect.width(), rect.bottom() - (v - low) / size * rect.height()))
        .collect();
    p.add(egui::Shape::line(points, Stroke::new(1.0, color)));
}

/// How often each class was taken for each other one. Returns the cell under a click.
pub fn confusion(ui: &mut Ui, rect: Rect, classes: &[String], table: &[Vec<usize>], colors: &[Color32]) -> Option<(usize, usize)> {
    let n = classes.len();
    let unsure = table.iter().any(|r| r.last().is_some_and(|v| *v > 0));
    let columns = n + unsure as usize;
    let wide = classes.iter().map(|c| ui.painter().layout_no_wrap(c.clone(), text(TEXT), INK).size().x).fold(50.0, f32::max);
    let side = (wide + 26.0).min(rect.width() * 0.3);
    let head = 20.0;
    let cell = vec2(((rect.width() - side) / columns as f32).min(190.0), ((rect.height() - head) / n as f32).min(64.0));
    let mut clicked = None;
    let p = ui.painter_at(rect);
    for c in 0..columns {
        let x = rect.left() + side + c as f32 * cell.x;
        let name = classes.get(c).map_or("unsure", |s| s.as_str());
        let area = Rect::from_min_size(pos2(x, rect.top()), vec2(cell.x, head));
        let galley = short(&p, name, text(11.0), QUIET, cell.x - 4.0);
        p.galley(area.center() - galley.size() / 2.0, galley, QUIET);
    }
    for (r, row) in table.iter().enumerate() {
        let y = rect.top() + head + r as f32 * cell.y;
        let area = Rect::from_min_size(pos2(rect.left(), y), vec2(side, cell.y));
        swatch(&p, area.left_center() + vec2(6.0, 0.0), colors[r]);
        p.with_clip_rect(area.intersect(p.clip_rect())).galley(area.left_center() + vec2(16.0, -8.0), short(&p, &classes[r], text(TEXT), INK, side - 20.0), INK);
        let all = row.iter().sum::<usize>().max(1);
        for (c, &count) in row.iter().enumerate().take(columns) {
            let area = Rect::from_min_size(pos2(rect.left() + side + c as f32 * cell.x, y), cell).shrink(1.0);
            let share = count as f32 / all as f32;
            // Right answers in one colour, wrong ones in another, both stronger when there are more.
            let base = if r == c { CLASSES[0] } else { BAD };
            let fill = if count == 0 { CHART } else { mix(CHART, base, 0.18 + 0.62 * share) };
            p.rect_filled(area, 0.0, fill);
            let ink = if count == 0 { FAINT } else { INK };
            p.text(area.center(), Align2::CENTER_CENTER, match count {
                0 => "0".into(),
                _ if cell.x < 74.0 => format!("{:.0}%", share * 100.0),
                _ => format!("{count}  {:.0}%", share * 100.0),
            }, mono(10.5), ink);
            let response = ui.interact(area, ui.scope_id().with(("confusion", r, c)), Sense::click());
            if response.hovered() {
                p.rect_stroke(area, 0.0, Stroke::new(1.0, INK), StrokeKind::Inside);
            }
            if response.clicked() {
                clicked = Some((r, c));
            }
            let taken = classes.get(c).map_or("unsure", |s| s.as_str());
            response.on_hover_text(format!("{count} of {all} windows of \"{}\" were taken for \"{taken}\"", classes[r]));
        }
    }
    clicked
}

pub fn mix(a: Color32, b: Color32, share: f32) -> Color32 {
    let f = |a: u8, b: u8| (a as f32 * (1.0 - share) + b as f32 * share) as u8;
    Color32::from_rgb(f(a.r(), b.r()), f(a.g(), b.g()), f(a.b(), b.b()))
}

pub fn bytes(n: usize) -> String {
    if n < 1000 { format!("{n} B") } else { format!("{:.1} kB", n as f32 / 1024.0) }
}

pub fn count(n: usize) -> String {
    match n {
        0..10_000 => n.to_string(),
        10_000..10_000_000 => format!("{:.0} k", n as f32 / 1e3),
        _ => format!("{:.1} M", n as f32 / 1e6),
    }
}
