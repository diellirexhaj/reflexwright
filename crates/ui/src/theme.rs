//! Colours, type and sizes.
//!
//! The one rule: colour is only ever data or state. Everything that can be operated is drawn in
//! greys, and what is selected is drawn in reverse, as text terminals do it.

use egui::{Color32, CornerRadius, FontData, FontDefinitions, FontFamily, FontId, Margin, Shadow, Stroke, TextStyle, Vec2};
use std::sync::Arc;

const fn rgb(hex: u32) -> Color32 {
    Color32::from_rgb((hex >> 16) as u8, (hex >> 8) as u8, hex as u8)
}

/// Between the panels.
pub const GAP: Color32 = rgb(0x050708);
pub const CHART: Color32 = rgb(0x0a0e11);
pub const PANEL: Color32 = rgb(0x10161a);
pub const RAISED: Color32 = rgb(0x1a2227);
pub const HOVER: Color32 = rgb(0x253036);
pub const LINE: Color32 = rgb(0x2b363d);
pub const GRID: Color32 = rgb(0x182024);
pub const INK: Color32 = rgb(0xe3eaed);
pub const QUIET: Color32 = rgb(0x93a1a9);
/// For things that may be overlooked: disabled buttons, signs without a meaning of their own.
pub const FAINT: Color32 = rgb(0x5f6d75);
/// A signal of a sensor. Signals are light, classes are coloured.
pub const SIGNAL: Color32 = rgb(0xb9c9d1);
/// Behind selected things, with `PANEL` as the colour of the text.
pub const REVERSE: Color32 = rgb(0xd5dfe3);

pub const GOOD: Color32 = rgb(0x0aac23);
pub const WARN: Color32 = rgb(0xfbb315);
pub const BAD: Color32 = rgb(0xe5484a);

/// Checked for colour blindness and contrast on `CHART`, in this order.
pub const CLASSES: [Color32; 8] = [
    rgb(0x338ced),
    rgb(0xe76624),
    rgb(0x00a888),
    rgb(0xd28e05),
    rgb(0xe24d8b),
    rgb(0x0aac23),
    rgb(0x9887ef),
    rgb(0xeb6263),
];
/// A number from 0 to 1 as one hue, from dark to light.
pub fn amount(t: f32) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    let f = |a: f32, b: f32| (a + (b - a) * t) as u8;
    Color32::from_rgb(f(28.0, 205.0), f(92.0, 226.0), f(171.0, 251.0))
}

/// Classes in which nothing happens, and everything after the eighth.
pub const NOTHING: Color32 = rgb(0x7c8a92);

const MEDIUM: &str = "medium";

pub fn text(size: f32) -> FontId {
    FontId::new(size, FontFamily::Proportional)
}

pub fn medium(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name(MEDIUM.into()))
}

pub fn mono(size: f32) -> FontId {
    FontId::new(size, FontFamily::Monospace)
}

/// The usual sizes.
pub const TEXT: f32 = 12.5;
pub const DATA: f32 = 11.5;
pub const ROW: f32 = 21.0;

/// Quiet to loud in one hue, for spectrograms and heat maps.
pub fn heat(v: f32) -> Color32 {
    const STEPS: [[f32; 3]; 6] = [
        [10.0, 14.0, 17.0],
        [13.0, 38.0, 74.0],
        [18.0, 74.0, 146.0],
        [51.0, 140.0, 237.0],
        [140.0, 193.0, 246.0],
        [236.0, 246.0, 255.0],
    ];
    let v = v.clamp(0.0, 1.0) * (STEPS.len() - 1) as f32;
    let i = (v as usize).min(STEPS.len() - 2);
    let f = v - i as f32;
    let [r, g, b] = std::array::from_fn(|c| (STEPS[i][c] * (1.0 - f) + STEPS[i + 1][c] * f) as u8);
    Color32::from_rgb(r, g, b)
}

pub fn fade(c: Color32, alpha: f32) -> Color32 {
    c.gamma_multiply(alpha)
}

fn fonts() -> FontDefinitions {
    let mut fonts = FontDefinitions::default();
    let mut add = |name: &str, bytes: &'static [u8]| {
        fonts.font_data.insert(name.into(), Arc::new(FontData::from_static(bytes)));
    };
    add("inter", include_bytes!("../assets/Inter-Regular.ttf"));
    add(MEDIUM, include_bytes!("../assets/Inter-Medium.ttf"));
    fonts.families.insert(FontFamily::Proportional, vec!["inter".into(), "Hack".into()]);
    fonts.families.insert(FontFamily::Name(MEDIUM.into()), vec![MEDIUM.into(), "inter".into(), "Hack".into()]);
    fonts.families.insert(FontFamily::Monospace, vec!["Hack".into(), "inter".into()]);
    fonts
}

pub fn install(ctx: &egui::Context) {
    ctx.set_fonts(fonts());
    ctx.set_theme(egui::Theme::Dark);
    ctx.all_styles_mut(|style| {
        style.text_styles = [
            (TextStyle::Small, text(11.0)),
            (TextStyle::Body, text(TEXT)),
            (TextStyle::Button, text(TEXT)),
            (TextStyle::Monospace, mono(DATA)),
            (TextStyle::Heading, medium(15.0)),
        ]
        .into();
        let s = &mut style.spacing;
        s.item_spacing = Vec2::new(6.0, 4.0);
        s.button_padding = Vec2::new(7.0, 2.0);
        s.interact_size = Vec2::new(24.0, ROW);
        s.menu_margin = Margin::same(4);
        s.window_margin = Margin::same(10);
        s.icon_width = 13.0;
        s.icon_width_inner = 7.0;
        s.combo_width = 90.0;
        s.indent = 12.0;
        style.animation_time = 0.0;
        style.interaction.selectable_labels = false;
        style.interaction.tooltip_delay = 0.35;
        let v = &mut style.visuals;
        v.dark_mode = true;
        v.window_fill = PANEL;
        v.panel_fill = PANEL;
        v.extreme_bg_color = CHART;
        v.faint_bg_color = RAISED;
        v.hyperlink_color = INK;
        v.selection.bg_fill = REVERSE;
        v.selection.stroke = Stroke::new(1.0, PANEL);
        v.window_stroke = Stroke::new(1.0, LINE);
        v.window_shadow = Shadow { offset: [0, 6], blur: 18, spread: 0, color: Color32::from_black_alpha(140) };
        v.popup_shadow = v.window_shadow;
        // A blinking cursor would wake the window twice a second.
        v.text_cursor.blink = false;
        v.text_cursor.stroke = Stroke::new(2.0, INK);
        let round = CornerRadius::same(1);
        v.window_corner_radius = round;
        v.menu_corner_radius = round;
        let w = &mut v.widgets;
        for (state, fill, line, ink) in [
            (&mut w.noninteractive, PANEL, LINE, QUIET),
            (&mut w.inactive, RAISED, LINE, INK),
            (&mut w.hovered, HOVER, FAINT, INK),
            (&mut w.active, REVERSE, REVERSE, PANEL),
            (&mut w.open, HOVER, FAINT, INK),
        ] {
            state.bg_fill = fill;
            state.weak_bg_fill = fill;
            state.bg_stroke = Stroke::new(1.0, line);
            state.fg_stroke = Stroke::new(1.0, ink);
            state.corner_radius = round;
            state.expansion = 0.0;
        }
        w.noninteractive.bg_stroke = Stroke::new(1.0, LINE);
    });
}
