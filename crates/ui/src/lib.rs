//! The workstation: panels, charts and commands.

#![forbid(unsafe_code)]

pub mod command;
pub mod desk;
pub mod icons;
pub mod lazy;
pub mod live;
pub mod offscreen;
pub mod plot;
pub mod theme;
mod views;
mod widgets;

pub use desk::Desk;

/// The icon of the app: its sign on a dark tile with round corners, which are transparent.
pub fn icon(size: u32) -> offscreen::Picture {
    let wide = size as f32;
    let mut screen = offscreen::Offscreen::new(egui::vec2(wide, wide), 1.0);
    let out = screen.frame(0.0, vec![], |ui| {
        let rect = ui.max_rect();
        ui.painter().rect_filled(rect, 0.0, theme::PANEL);
        views::mark(ui.painter(), rect.shrink(wide * 0.13));
    });
    let mut picture = screen.draw(out);
    let round = wide * 0.16;
    for (i, pixel) in picture.rgba.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        // How far the middle of the pixel is outside of the straight part, in both directions.
        let far = |at: usize| ((at as f32 + 0.5 - wide / 2.0).abs() - (wide / 2.0 - round)).max(0.0);
        let inside = round - far(i % size as usize).hypot(far(i / size as usize));
        pixel[3] = ((inside + 0.5).clamp(0.0, 1.0) * 255.0) as u8;
    }
    picture
}
