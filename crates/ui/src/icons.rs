//! Icons, drawn with lines on a grid of 16 by 16.

use egui::{Color32, Painter, Pos2, Rect, Shape, Stroke, StrokeKind, pos2};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Icon {
    Plug,
    Record,
    Stop,
    Train,
    Tune,
    Test,
    Map,
    Export,
    Import,
    Proof,
    Save,
    Undo,
    Redo,
    Pause,
    Play,
    Delete,
    Find,
    Up,
}

pub fn draw(p: &Painter, rect: Rect, icon: Icon, color: Color32) {
    let size = rect.width().min(rect.height()) / 16.0;
    let origin = rect.center() - egui::vec2(8.0, 8.0) * size;
    let at = |x: f32, y: f32| -> Pos2 { pos2(origin.x + x * size, origin.y + y * size) };
    let stroke = Stroke::new(1.3 * size, color);
    let line = |points: &[(f32, f32)]| {
        p.add(Shape::line(points.iter().map(|&(x, y)| at(x, y)).collect(), stroke));
    };
    let solid = |points: &[(f32, f32)]| {
        p.add(Shape::convex_polygon(points.iter().map(|&(x, y)| at(x, y)).collect(), color, Stroke::NONE));
    };
    let square = |x0: f32, y0: f32, x1: f32, y1: f32| Rect::from_min_max(at(x0, y0), at(x1, y1));
    match icon {
        Icon::Plug => {
            line(&[(5.5, 1.5), (5.5, 5.0)]);
            line(&[(10.5, 1.5), (10.5, 5.0)]);
            line(&[(3.5, 5.2), (12.5, 5.2), (12.5, 8.0), (10.0, 11.0), (6.0, 11.0), (3.5, 8.0), (3.5, 5.2)]);
            line(&[(8.0, 11.0), (8.0, 14.5)]);
        }
        Icon::Record => {
            p.circle_filled(at(8.0, 8.0), 4.6 * size, color);
        }
        Icon::Stop => {
            p.rect_filled(square(3.8, 3.8, 12.2, 12.2), 0.0, color);
        }
        Icon::Train => {
            // Three layers and what connects them.
            for (a, b) in [((3.0, 4.0), (8.0, 8.0)), ((3.0, 12.0), (8.0, 8.0)), ((8.0, 8.0), (13.0, 4.0)), ((8.0, 8.0), (13.0, 12.0))] {
                line(&[a, b]);
            }
            for (x, y) in [(3.0, 4.0), (3.0, 12.0), (8.0, 8.0), (13.0, 4.0), (13.0, 12.0)] {
                p.circle_filled(at(x, y), 1.9 * size, color);
            }
        }
        Icon::Tune => {
            for (y, x) in [(4.0, 10.5), (8.0, 5.0), (12.0, 9.0)] {
                line(&[(2.0, y), (14.0, y)]);
                p.rect_filled(square(x - 1.4, y - 2.0, x + 1.4, y + 2.0), 0.0, color);
            }
        }
        Icon::Up => line(&[(3.5, 10.0), (8.0, 5.5), (12.5, 10.0)]),
        Icon::Test => line(&[(2.5, 8.5), (6.3, 12.3), (13.5, 4.0)]),
        Icon::Map => {
            for (x, y, r) in [(4.0, 5.0, 1.7), (6.5, 3.2, 1.2), (3.5, 8.3, 1.2), (11.5, 10.0, 1.7), (13.0, 12.8, 1.2), (9.3, 12.5, 1.4), (11.8, 4.0, 1.2)] {
                p.circle_filled(at(x, y), r * size, color);
            }
        }
        Icon::Export => {
            line(&[(3.0, 9.0), (3.0, 13.5), (13.0, 13.5), (13.0, 9.0)]);
            line(&[(8.0, 10.5), (8.0, 2.5)]);
            line(&[(4.8, 5.5), (8.0, 2.3), (11.2, 5.5)]);
        }
        Icon::Import => {
            line(&[(3.0, 9.0), (3.0, 13.5), (13.0, 13.5), (13.0, 9.0)]);
            line(&[(8.0, 2.0), (8.0, 10.0)]);
            line(&[(4.8, 7.0), (8.0, 10.2), (11.2, 7.0)]);
        }
        Icon::Proof => {
            p.rect_stroke(square(2.5, 2.5, 13.5, 13.5), 0.0, stroke, StrokeKind::Middle);
            line(&[(5.0, 6.4), (11.0, 6.4)]);
            line(&[(5.0, 9.6), (11.0, 9.6)]);
        }
        Icon::Save => {
            line(&[(2.5, 2.5), (11.0, 2.5), (13.5, 5.0), (13.5, 13.5), (2.5, 13.5), (2.5, 2.5)]);
            line(&[(5.0, 2.5), (5.0, 6.0), (10.0, 6.0), (10.0, 2.5)]);
            line(&[(5.0, 13.5), (5.0, 9.5), (11.0, 9.5), (11.0, 13.5)]);
        }
        Icon::Undo | Icon::Redo => {
            let f = |x: f32| if icon == Icon::Undo { x } else { 16.0 - x };
            line(&[(f(6.0), 3.0), (f(2.8), 6.2), (f(6.0), 9.4)]);
            line(&[(f(3.0), 6.2), (f(10.0), 6.2), (f(13.0), 8.6), (f(13.0), 10.6), (f(10.0), 13.0), (f(6.0), 13.0)]);
        }
        Icon::Pause => {
            p.rect_filled(square(4.0, 3.5, 6.8, 12.5), 0.0, color);
            p.rect_filled(square(9.2, 3.5, 12.0, 12.5), 0.0, color);
        }
        Icon::Play => solid(&[(4.5, 3.0), (13.0, 8.0), (4.5, 13.0)]),
        Icon::Delete => {
            line(&[(4.0, 4.0), (12.0, 12.0)]);
            line(&[(12.0, 4.0), (4.0, 12.0)]);
        }
        Icon::Find => {
            p.circle_stroke(at(6.8, 6.8), 4.0 * size, stroke);
            line(&[(9.8, 9.8), (14.0, 14.0)]);
        }
    }
}
