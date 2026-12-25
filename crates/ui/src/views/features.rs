//! What the network gets to see: the fingerprint of every label.

use crate::desk::{Desk, Fingerprints};
use crate::plot::{Pane, SCALE, back, line, scale, ticks};
use crate::theme::*;
use crate::widgets::*;
use egui::{Align2, Color32, Mesh, Painter, Rect, ScrollArea, Sense, Shape, Stroke, Ui, pos2, vec2};
use reflexwright_engine::features::{Block, Extractor, Scaler, Scratch};
use reflexwright_studio::build::extract;
use reflexwright_studio::data::Dataset;
use reflexwright_studio::recipe::Recipe;
use reflexwright_studio::rehearse::telling;

fn fingerprints(data: &Dataset, recipe: &Recipe) -> Result<Fingerprints, String> {
    let (rate, axes) = data.format()?;
    let (input, stride) = recipe.input(rate, axes.len())?;
    let extractor = Extractor::new(&recipe.block, input)?;
    let classes: Vec<String> = data.labels().into_keys().collect();
    let mut cuts = data.cut(&classes, input.len, stride, false);
    let skip = cuts.len().div_ceil(3000).max(1);
    cuts = cuts.into_iter().step_by(skip).collect();
    if cuts.is_empty() {
        return Err("There are no labelled recordings for the training.".into());
    }
    let mut features = extract(data, &cuts, &extractor);
    let width = extractor.len();
    let mut means = vec![vec![0.0f32; width]; classes.len()];
    let mut counts = vec![0; classes.len()];
    for (f, c) in features.chunks_exact(width).zip(&cuts) {
        counts[c.class] += 1;
        for (m, v) in means[c.class].iter_mut().zip(f) {
            *m += v;
        }
    }
    for (m, n) in means.iter_mut().zip(&counts) {
        for v in m {
            *v /= (*n).max(1) as f32;
        }
    }
    Scaler::fit(&features, extractor.channels).apply(&mut features);
    let numbers: Vec<usize> = cuts.iter().map(|c| c.class).collect();
    let spectra = axes.iter().enumerate().filter_map(|(a, name)| {
        let Block::Movement(m) = &recipe.block else { return None };
        Some((name.clone(), extractor.spectrum(a)?, rate / m.fft as f32))
    });
    Ok(Fingerprints {
        spectra: spectra.collect(),
        names: extractor.names(&axes),
        telling: telling(&features, &numbers, extractor.channels),
        steps: extractor.steps,
        channels: extractor.channels,
        classes,
        means,
        counts,
    })
}

/// Numbers over time and channel as a picture.
pub fn picture(p: &Painter, rect: Rect, values: &[f32], channels: usize, low: f32, high: f32) {
    let steps = values.len() / channels;
    let (w, h) = (rect.width() / steps as f32, rect.height() / channels as f32);
    let mut mesh = Mesh::default();
    for (t, row) in values.chunks_exact(channels).enumerate() {
        for (c, v) in row.iter().enumerate() {
            let at = pos2(rect.left() + t as f32 * w, rect.bottom() - (c + 1) as f32 * h);
            mesh.add_colored_rect(Rect::from_min_size(at, vec2(w + 0.3, h + 0.3)), heat((v - low) / (high - low).max(1e-6)));
        }
    }
    p.add(Shape::mesh(mesh));
}

impl Desk {
    pub fn features_view(&mut self, ui: &mut Ui, rect: Rect) {
        let recipe = self.project.recipe.clone();
        let key = (self.revision, format!("{} {} {:?}", recipe.window_ms, recipe.stride_ms, recipe.block));
        let data = self.project.data.clone();
        let colors: Vec<(String, Color32)> = self.project.order.iter().map(|l| (l.clone(), self.color(l))).collect();
        let color = |l: &str| colors.iter().find(|c| c.0 == l).map_or(NOTHING, |c| c.1);
        // The window under the cursor of the selected recording, to compare it with the labels.
        let own = self.recording().and_then(|r| {
            let (input, _) = recipe.input(r.rate, r.axes.len()).ok()?;
            let e = Extractor::new(&recipe.block, input).ok()?;
            let mut window = vec![0.0; input.len * input.axes];
            r.copy(self.cursor as isize, &mut window);
            let mut out = vec![0.0; e.len()];
            e.run(&window, &mut out, &mut Scratch::default());
            Some((r.name.clone(), self.cursor as f32 / r.rate, out))
        });
        let prints = self.prints.get(key, ui.ctx(), move || fingerprints(&data, &recipe));
        let f = match prints {
            None => return empty(ui, rect, "Calculating", ""),
            Some(Err(e)) => return empty(ui, rect, "No features yet", e),
            Some(Ok(f)) => f,
        };
        let own = own.filter(|o| o.2.len() == f.steps * f.channels);

        let low_part = (rect.height() * 0.36).clamp(140.0, 300.0);
        let top = Rect::from_min_max(rect.min, pos2(rect.right(), rect.bottom() - low_part - 3.0));
        let bottom = Rect::from_min_max(pos2(rect.left(), top.bottom() + 3.0), rect.max);
        let p = ui.painter().clone();
        let bar = Rect::from_min_size(top.min, vec2(top.width(), 22.0));
        let note = match &own {
            Some((name, at, _)) => format!("light: {name} at {at:.2} s"),
            None => String::new(),
        };
        title_at(&p, bar, "Mean features of every label", &note);
        // Legend
        let mut x = bar.left() + 200.0;
        for c in &f.classes {
            swatch(&p, pos2(x, bar.center().y), color(c));
            x = p.text(pos2(x + 9.0, bar.center().y), Align2::LEFT_CENTER, c, text(TEXT), INK).right() + 16.0;
        }
        let area = Rect::from_min_max(pos2(top.left(), bar.bottom() + 3.0), top.max);
        if f.steps == 1 {
            let n = f.spectra.len();
            if n == 0 {
                empty(ui, area, "The spectrum is switched off", "The list below shows what is left");
            } else {
                let w = area.width() / n as f32;
                for (a, (axis, range, step)) in f.spectra.iter().enumerate() {
                    let part = Rect::from_min_size(pos2(area.left() + a as f32 * w, area.top()), vec2(w - if a + 1 < n { 3.0 } else { 0.0 }, area.height()));
                    back(&p, part);
                    let (from, bins) = (range.start, range.len());
                    // The first name tells which frequency the first bin belongs to.
                    let first = f.names[from].split_whitespace().rev().nth(1).and_then(|v| v.parse::<f32>().ok()).unwrap_or(*step);
                    let hz = |k: usize| (first + k as f32 * *step) as f64;
                    let lines: Vec<&[f32]> = f.means.iter().map(|m| &m[from..from + bins]).chain(own.iter().map(|o| &o.2[from..from + bins])).collect();
                    let (low, high) = lines.iter().flat_map(|l| l.iter()).fold((f32::MAX, f32::MIN), |(a, b), v| (a.min(*v), b.max(*v)));
                    let inner = Rect::from_min_max(part.min + vec2(0.0, 22.0), part.max - vec2(SCALE - 14.0, 18.0));
                    let pane = Pane { rect: inner, x: [hz(0), hz(bins.max(2) - 1)], y: [low - 0.3, high + 0.3] };
                    scale(&p, &pane, (inner.height() / 34.0) as usize);
                    for t in ticks(pane.x[0], pane.x[1], (inner.width() / 60.0) as usize) {
                        p.vline(pane.px(t), inner.y_range(), Stroke::new(1.0, GRID));
                        p.text(pos2(pane.px(t), inner.bottom() + 9.0), Align2::CENTER_CENTER, format!("{t}"), mono(10.0), FAINT);
                    }
                    p.text(pos2(part.right() - 6.0, part.bottom() - 9.0), Align2::RIGHT_CENTER, "Hz", mono(10.0), FAINT);
                    p.text(part.min + vec2(8.0, 5.0), Align2::LEFT_TOP, format!("{axis}: power by frequency, logarithm"), text(11.0), QUIET);
                    for (c, l) in f.classes.iter().zip(&lines) {
                        let points: Vec<(f64, f32)> = l.iter().enumerate().map(|(k, v)| (hz(k), *v)).collect();
                        line(&p, &pane, &points, color(c), None, 2.0);
                    }
                    if let Some(o) = &own {
                        let points: Vec<(f64, f32)> = o.2[from..from + bins].iter().enumerate().map(|(k, v)| (hz(k), *v)).collect();
                        line(&p, &pane, &points, INK, None, 1.0);
                    }
                    let response = ui.interact(inner, ui.scope_id().with(("print", a)), Sense::hover());
                    if let Some(q) = response.hover_pos() {
                        let k = (((q.x - inner.left()) / inner.width() * (bins.max(2) - 1) as f32).round() as usize).min(bins.max(2) - 1);
                        p.vline(pane.px(hz(k)), inner.y_range(), Stroke::new(1.0, fade(INK, 0.5)));
                        response.on_hover_ui_at_pointer(|ui| {
                            ui.label(egui::RichText::new(format!("{:.1} Hz", hz(k))).color(INK));
                            for (c, l) in f.classes.iter().zip(&lines) {
                                ui.horizontal(|ui| {
                                    let (r, _) = ui.allocate_exact_size(vec2(10.0, 12.0), Sense::hover());
                                    swatch(ui.painter(), r.center(), color(c));
                                    ui.label(format!("{c}  {:.2}", l[k]));
                                });
                            }
                        });
                    }
                }
            }
        } else {
            // One picture for every label.
            let mut all: Vec<(String, Color32, &[f32])> = f.classes.iter().zip(&f.means).map(|(c, m)| (c.clone(), color(c), m.as_slice())).collect();
            if let Some((name, at, o)) = &own {
                all.push((format!("{name} at {at:.2} s"), INK, o));
            }
            let (low, high) = all.iter().flat_map(|a| a.2.iter()).fold((f32::MAX, f32::MIN), |(a, b), v| (a.min(*v), b.max(*v)));
            let columns = if all.len() <= 3 { all.len() } else { all.len().div_ceil(2) };
            let rows = all.len().div_ceil(columns);
            let cell = vec2(area.width() / columns as f32, area.height() / rows as f32);
            for (i, (name, c, values)) in all.iter().enumerate() {
                let at = area.min + vec2((i % columns) as f32 * cell.x, (i / columns) as f32 * cell.y);
                let part = Rect::from_min_size(at, cell - vec2(3.0, 3.0));
                back(&p, part);
                swatch(&p, part.min + vec2(11.0, 11.0), *c);
                p.text(part.min + vec2(20.0, 11.0), Align2::LEFT_CENTER, name, text(TEXT), INK);
                p.text(pos2(part.right() - 6.0, part.top() + 11.0), Align2::RIGHT_CENTER, format!("{} steps x {}", f.steps, f.channels), mono(10.0), FAINT);
                picture(&p, Rect::from_min_max(part.min + vec2(0.0, 22.0), part.max), values, f.channels, low.max(high - 14.0), high);
            }
        }

        // Which numbers matter
        within(ui, bottom, |ui| {
            ui.painter().rect_filled(bottom, 0.0, PANEL);
            ui.spacing_mut().item_spacing.y = 0.0;
            title(ui, "What tells the labels apart", &format!("{} channels", f.channels));
            let mut columns = vec![("Feature", 150.0), ("Alone it separates", 0.0)];
            columns.extend(f.classes.iter().map(|c| (c.as_str(), 84.0)));
            let table = Table::new(ui, &columns);
            let mut order: Vec<usize> = (0..f.channels).collect();
            order.sort_by(|a, b| f.telling[*b].total_cmp(&f.telling[*a]));
            let best = f.telling.iter().copied().fold(1e-6, f32::max);
            ScrollArea::vertical().auto_shrink([false, false]).show_rows(ui, ROW - 1.0, order.len(), |ui, rows| {
                for c in &order[rows] {
                    let mut cells = vec![Cell::Text(f.names[*c].clone()), Cell::Meter((f.telling[*c] / best).sqrt(), format!("{:.1}", f.telling[*c]), SIGNAL)];
                    for m in &f.means {
                        let mean = m.iter().skip(*c).step_by(f.channels).sum::<f32>() / f.steps as f32;
                        cells.push(Cell::Number(format!("{mean:.2}")));
                    }
                    table.row(ui, false, &cells);
                }
            });
        });
    }
}
