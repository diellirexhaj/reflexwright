//! The right side: every setting of the next training, and what it will cost on the chip.

use crate::desk::Desk;
use crate::icons::Icon;
use crate::plot::meter;
use crate::theme::*;
use crate::widgets::*;
use egui::{Align2, ComboBox, DragValue, Rect, RichText, ScrollArea, Sense, Ui, pos2, vec2};
use reflexwright_engine::features::{Block, Use};
use reflexwright_engine::filter::Filter;
use reflexwright_engine::net::Layer;
use reflexwright_studio::cost;
use reflexwright_studio::recipe::{Goal, read_layers, write_layers};

/// Lengths for the Fourier transform.
const LENGTHS: [usize; 8] = [16, 32, 64, 128, 256, 512, 1024, 2048];

fn length(ui: &mut Ui, name: &str, value: &mut usize) {
    ComboBox::from_id_salt(name).width(80.0).selected_text(value.to_string()).show_ui(ui, |ui| {
        for n in LENGTHS {
            ui.selectable_value(value, n, n.to_string());
        }
    });
}

fn head(ui: &mut Ui, name: &str) {
    ui.add_space(7.0);
    ui.label(RichText::new(name).font(medium(TEXT)).color(INK));
    ui.add_space(1.0);
}

impl Desk {
    pub fn inspector(&mut self, ui: &mut Ui) {
        ui.spacing_mut().item_spacing.y = 0.0;
        title(ui, "Chip", &self.board().chip);
        self.budget_panel(ui);
        ui.add_space(3.0);
        title(ui, "Settings", "for the next training");
        let before = (self.project.recipe.clone(), self.layers.clone());
        ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            egui::Frame::new().inner_margin(egui::Margin { left: 9, right: 9, top: 1, bottom: 10 }).show(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 4.0;
                self.settings(ui);
            });
        });
        if before.0 != self.project.recipe {
            self.dirty = true;
            if before.0.listening != self.project.recipe.listening {
                let l = self.project.recipe.listening.clone();
                self.listen(l);
            }
            if before.1 == self.layers {
                self.layers = write_layers(&self.project.recipe.layers);
            }
        }
    }

    /// Whether the plan fits the board, before anything is trained.
    fn budget_panel(&mut self, ui: &mut Ui) {
        let (rate, axes) = self.format();
        let mut classes: Vec<String> = self.project.data.labels().into_keys().collect();
        while classes.len() < 2 {
            classes.push(format!("class {}", classes.len() + 1));
        }
        let recipe = self.project.recipe.clone();
        let key = format!("{rate} {axes:?} {classes:?} {recipe:?}");
        let board = self.board().clone();
        let planned = self.planned.get(key, ui.ctx(), move || cost::plan(&recipe, rate, &axes, &classes));
        let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 88.0), Sense::hover());
        let p = ui.painter_at(rect);
        match planned {
            Some(Ok(plan)) => {
                let c = plan.cost;
                let ms = board.time(&c);
                let every = plan.stride as f32 / rate * 1000.0;
                let rows = [
                    ("Memory", c.ram as f32 / (board.ram_kb * 1024) as f32, bytes(c.ram), format!("of {} kB", board.ram_kb)),
                    ("Flash", c.flash as f32 / (board.flash_kb * 1024) as f32, bytes(c.flash), format!("of {} kB", board.flash_kb)),
                    ("Time", ms / every, format!("{ms:.1} ms"), format!("of {every:.0} ms")),
                ];
                for (i, (name, share, value, of)) in rows.into_iter().enumerate() {
                    let y = rect.top() + 17.0 + i as f32 * 27.0;
                    p.text(pos2(rect.left() + 9.0, y), Align2::LEFT_CENTER, name, text(TEXT), QUIET);
                    let bar = Rect::from_min_max(pos2(rect.left() + 66.0, y - 4.5), pos2(rect.right() - 136.0, y + 4.5));
                    // Colour only where something is wrong or close to it.
                    meter(&p, bar, share, if share > 1.0 { BAD } else if share > 0.8 { WARN } else { SIGNAL });
                    p.text(pos2(rect.right() - 78.0, y), Align2::RIGHT_CENTER, value, mono(DATA), INK);
                    p.text(pos2(rect.right() - 73.0, y), Align2::LEFT_CENTER, of, mono(10.0), if share > 1.0 { BAD } else { FAINT });
                }
            }
            Some(Err(e)) => {
                let galley = p.layout(e.clone(), text(TEXT), BAD, rect.width() - 20.0);
                p.galley(rect.min + vec2(9.0, 10.0), galley, BAD);
            }
            None => {
                p.text(rect.center(), Align2::CENTER_CENTER, "calculating", text(TEXT), FAINT);
            }
        }
    }

    fn settings(&mut self, ui: &mut Ui) {
        let (rate, axes) = self.format();
        let mut run = None;
        let trained_border = self.trained().map(|t| t.1.model.listening.unusual).filter(|b| *b > 0.0);
        let free = self.job.is_none();
        head(ui, "Goal");
        let goal = self.project.recipe.goal;
        if let Some(i) = choice(ui, &["Tell apart", "Notice change", "Number"], Some(goal as usize)) {
            run = Some(format!("goal {}", Goal::ALL[i].word()));
        }
        let hint = match goal {
            Goal::Kinds => "Says which of the labels it is.".to_string(),
            Goal::Normal => "Learns only what is normal. Everything else raises an alarm, even what nobody recorded.".into(),
            Goal::Number => "Reads a number off the signal. Every label has to be one, like 12.5 or 12.5 kg.".into(),
        };
        ui.add(egui::Label::new(RichText::new(hint).color(QUIET)).wrap());
        if goal == Goal::Normal {
            for label in self.project.order.clone() {
                let mut on = self.project.recipe.is_normal(&label);
                if ui.checkbox(&mut on, format!("{label} is normal")).changed() {
                    run = Some(format!("normal {}", crate::command::quote(&label)));
                }
            }
            head(ui, "Outline of normal");
            let r = &mut self.project.recipe;
            let watched = if r.watched.is_empty() { "all features".to_string() } else { format!("{} chosen", r.watched.len()) };
            setting(ui, "Watches", "A few features that show faults well notice more than all of them", |ui| {
                ui.label(RichText::new(watched).color(INK)).on_hover_text(r.watched.join("\n"));
                if tool(ui, Icon::Find, "Choose", free, "Looks for the features that show best what is not normal") {
                    run = Some("watch suggest".into());
                }
                if !r.watched.is_empty() && tool(ui, Icon::Delete, "", true, "Watch all features") {
                    run = Some("watch all".into());
                }
            });
            setting(ui, "Groups", "Different kinds of normal, like slow and fast", |ui| {
                ui.add(DragValue::new(&mut r.groups).range(1..=32).speed(0.05));
                ui.checkbox(&mut r.shaped, "shaped").on_hover_text("Follows how the features move together. For up to 48 features");
            });
        }
        head(ui, "Window");
        let r = &mut self.project.recipe;
        setting(ui, "Length", "How much of the signal the model sees at a time", |ui| {
            ui.add(DragValue::new(&mut r.window_ms).range(5.0..=30_000.0).speed(5.0).suffix(" ms").max_decimals(0));
        });
        setting(ui, "Answer every", "Time from one answer to the next", |ui| {
            ui.add(DragValue::new(&mut r.stride_ms).range(1.0..=r.window_ms.max(1.0)).speed(2.0).suffix(" ms").max_decimals(0));
        });

        head(ui, "Features");
        let kinds = [("Movement", "movement"), ("Waveform", "waveform"), ("Spectrogram", "spectrogram"), ("Sound", "sound"), ("Cepstrum", "cepstrum")];
        let current = match &r.block {
            Block::Movement(_) => 0,
            Block::Waveform(_) => 1,
            Block::Spectrogram(_) => 2,
            Block::Sound(s) => 3 + (s.coefficients > 0) as usize,
        };
        setting(ui, "Kind", "How readings become numbers for the network", |ui| {
            ComboBox::from_id_salt("block").width(120.0).selected_text(kinds[current].0).show_ui(ui, |ui| {
                for (i, (name, word)) in kinds.iter().enumerate() {
                    if ui.selectable_label(i == current, *name).clicked() {
                        run = Some(format!("block {word}"));
                    }
                }
            });
        });
        match &mut r.block {
            Block::Movement(m) => {
                ui.checkbox(&mut m.tilt, "Mean of each axis, which shows the tilt");
                ui.checkbox(&mut m.shape, "Strength, skew and peaks");
                ui.checkbox(&mut m.extremes, "Lowest and highest value");
                ui.checkbox(&mut m.crossings, "How often it crosses its mean");
                ui.checkbox(&mut m.quarters, "Quarter, middle, three quarters");
                ui.checkbox(&mut m.spectrum, "Spectrum");
                if m.spectrum {
                    ui.checkbox(&mut m.peak, "Its highest instead of its mean power").on_hover_text("Finds short events in a long window");
                    setting(ui, "Spectrum length", "Longer tells frequencies apart better, but takes more memory", |ui| length(ui, "fft", &mut m.fft));
                }
                if axes.len() > 1 {
                    m.uses.resize(axes.len(), Use::All);
                    for (axis, u) in axes.iter().zip(&mut m.uses) {
                        setting(ui, &format!("Axis {axis}"), "What this axis contributes", |ui| {
                            let word = |u: Use| ["everything", "only its mean", "nothing"][u as usize];
                            ComboBox::from_id_salt(("use", axis)).width(110.0).selected_text(word(*u)).show_ui(ui, |ui| {
                                for w in [Use::All, Use::Mean, Use::Off] {
                                    ui.selectable_value(u, w, word(w));
                                }
                            });
                        });
                    }
                    if m.uses.iter().all(|u| *u == Use::All) {
                        m.uses.clear();
                    }
                }
                let (mut kind, mut hz, mut order) = match m.filter {
                    Filter::None => (0, rate / 8.0, 4),
                    Filter::Low { hz, order } => (1, hz, order),
                    Filter::High { hz, order } => (2, hz, order),
                };
                let names = ["None", "Low pass", "High pass"];
                setting(ui, "Filter", "Removes frequencies that only disturb", |ui| {
                    ComboBox::from_id_salt("filter").width(80.0).selected_text(names[kind]).show_ui(ui, |ui| {
                        for (i, name) in names.iter().enumerate() {
                            ui.selectable_value(&mut kind, i, *name);
                        }
                    });
                });
                if kind > 0 {
                    setting(ui, "Limit", "", |ui| {
                        ui.add(DragValue::new(&mut hz).range(rate * 0.002..=rate * 0.49).speed(rate / 800.0).suffix(" Hz").max_decimals(1));
                        ComboBox::from_id_salt("order").width(54.0).selected_text(format!("{order}")).show_ui(ui, |ui| {
                            for o in [2, 4, 6, 8] {
                                ui.selectable_value(&mut order, o, format!("order {o}"));
                            }
                        });
                    });
                }
                m.filter = match kind {
                    0 => Filter::None,
                    1 => Filter::Low { hz, order },
                    _ => Filter::High { hz, order },
                };
            }
            Block::Waveform(w) => setting(ui, "Steps", "The window is shortened to this many means", |ui| {
                ui.add(DragValue::new(&mut w.steps).range(4..=1000));
            }),
            Block::Spectrogram(s) => {
                setting(ui, "Frame", "Readings per column", |ui| length(ui, "frame", &mut s.fft));
                setting(ui, "Step", "Readings from one column to the next", |ui| {
                    ui.add(DragValue::new(&mut s.hop).range(1..=s.fft));
                });
            }
            Block::Sound(s) => {
                setting(ui, "Frame", "Length of the sound for one column", |ui| {
                    ui.add(DragValue::new(&mut s.frame_ms).range(4.0..=128.0).speed(0.2).suffix(" ms").max_decimals(0));
                    ui.label("every");
                    ui.add(DragValue::new(&mut s.hop_ms).range(2.0..=s.frame_ms).speed(0.2).suffix(" ms").max_decimals(0));
                });
                setting(ui, "Bands", "Frequencies, spaced like the ear hears them", |ui| {
                    ui.add(DragValue::new(&mut s.bands).range(8..=80));
                });
                setting(ui, "From", "", |ui| {
                    ui.add(DragValue::new(&mut s.low_hz).range(0.0..=s.high_hz - 100.0).speed(5.0).suffix(" Hz").max_decimals(0));
                    ui.label("to");
                    ui.add(DragValue::new(&mut s.high_hz).range(s.low_hz + 100.0..=rate / 2.0).speed(20.0).suffix(" Hz").max_decimals(0));
                });
                if s.coefficients > 0 {
                    setting(ui, "Coefficients", "", |ui| {
                        ui.add(DragValue::new(&mut s.coefficients).range(4..=s.bands));
                    });
                }
                setting(ui, "Silence below", "Quieter than this counts as silence", |ui| {
                    ui.add(DragValue::new(&mut s.floor_db).range(-120.0..=-20.0).speed(0.3).suffix(" dB").max_decimals(0));
                });
                ui.checkbox(&mut s.any_loudness, "Loud or quiet makes no difference");
            }
        }

        if goal != Goal::Normal {
            head(ui, "Network");
            let mut gone = None;
            let mut up = None;
            for (i, l) in r.layers.iter_mut().enumerate() {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    let name = match l {
                        Layer::Dense { .. } => "Dense",
                        Layer::Conv { .. } => "Conv",
                        Layer::Separable { .. } => "Separable",
                        Layer::Pool { .. } => "Pool",
                        Layer::Average => "Average",
                        Layer::Dropout { .. } => "Dropout",
                    };
                    ComboBox::from_id_salt(("layer", i)).width(92.0).selected_text(name).show_ui(ui, |ui| {
                        for (name, new) in [
                            ("Dense", Layer::Dense { units: 16 }),
                            ("Conv", Layer::Conv { filters: 16, kernel: 3 }),
                            ("Separable", Layer::Separable { filters: 16, kernel: 3 }),
                            ("Pool", Layer::Pool { size: 2 }),
                            ("Average", Layer::Average),
                            ("Dropout", Layer::Dropout { rate: 0.2 }),
                        ] {
                            if ui.selectable_label(false, name).clicked() {
                                *l = new;
                            }
                        }
                    });
                    match l {
                        Layer::Dense { units } => {
                            ui.add(DragValue::new(units).range(1..=512));
                        }
                        Layer::Conv { filters, kernel } | Layer::Separable { filters, kernel } => {
                            ui.add(DragValue::new(filters).range(1..=256));
                            ui.label("x");
                            ui.add(DragValue::new(kernel).range(1..=31));
                        }
                        Layer::Pool { size } => {
                            ui.add(DragValue::new(size).range(2..=16));
                        }
                        Layer::Average => {}
                        Layer::Dropout { rate } => {
                            ui.add(DragValue::new(rate).range(0.0..=0.8).speed(0.005).max_decimals(2));
                        }
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if tool(ui, Icon::Delete, "", true, "Remove this layer") {
                            gone = Some(i);
                        }
                        if tool(ui, Icon::Up, "", i > 0, "Move it up") {
                            up = Some(i);
                        }
                    });
                });
            }
            if let Some(i) = gone {
                r.layers.remove(i);
            }
            if let Some(i) = up {
                r.layers.swap(i, i - 1);
            }
            ui.horizontal(|ui| {
                if ui.button("Add layer").clicked() {
                    r.layers.push(Layer::Dense { units: 16 });
                }
                let typed = ui.add(field(&mut self.layers, "C16x3 P2 avg", 150.0)).on_hover_text("The same layers as text. Press Enter to take over what you typed");
                if typed.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                    run = Some(format!("layers {}", self.layers));
                }
                if typed.has_focus() && read_layers(&self.layers).is_err() {
                    ui.painter().rect_stroke(typed.rect, 0.0, egui::Stroke::new(1.0, BAD), egui::StrokeKind::Outside);
                }
            });

            head(ui, "Training");
            let r = &mut self.project.recipe;
            let t = &mut r.training;
            setting(ui, "Epochs", "How often it sees all examples at most", |ui| {
                ui.add(DragValue::new(&mut t.epochs).range(1..=2000));
                ui.label("patience");
                ui.add(DragValue::new(&mut t.patience).range(0..=500)).on_hover_text("Stops after this many epochs without progress. 0 never stops early");
            });
            setting(ui, "Learning rate", "How far each step goes", |ui| {
                ui.add(DragValue::new(&mut t.rate).range(0.00001..=0.1).speed(0.0001).max_decimals(5));
                ui.label("batch");
                ui.add(DragValue::new(&mut t.batch).range(1..=512));
            });
            setting(ui, "Variations", "Changed copies of every window: shifted, louder, turned", |ui| {
                ui.add(DragValue::new(&mut r.variations).range(0..=10).speed(0.05));
                ui.label("noise");
                ui.add(DragValue::new(&mut t.noise).range(0.0..=1.0).speed(0.005).max_decimals(2));
            });
            setting(ui, "Weight decay", "Against learning by heart", |ui| {
                ui.add(DragValue::new(&mut t.decay).range(0.0..=0.5).speed(0.001).max_decimals(3));
                ui.label("seed");
                ui.add(DragValue::new(&mut t.seed).range(0..=9999));
            });
            ui.checkbox(&mut t.balance, "Count rare labels more");

        }
        head(ui, "Reaction");
        let r = &mut self.project.recipe;
        let l = &mut r.listening;
        if goal == Goal::Kinds {
            setting(ui, "Sure from", "How sure the mean has to be before it reacts", |ui| {
                let mut percent = l.threshold * 100.0;
                if ui.add(DragValue::new(&mut percent).range(0.0..=100.0).speed(0.3).suffix(" %").max_decimals(0)).changed() {
                    l.threshold = percent / 100.0;
                }
            });
        }
        setting(ui, "Mean of", "Several answers in a row decide together", |ui| {
            ui.add(DragValue::new(&mut l.average).range(1..=50).speed(0.05).suffix(" answers"));
        });
        setting(ui, "Rest", "After something was recognised", |ui| {
            ui.add(DragValue::new(&mut l.rest).range(0..=200).speed(0.05).suffix(" answers"));
        });
        let mut unusual = r.groups > 0 && goal != Goal::Normal;
        if goal == Goal::Normal {
            setting(ui, "Alarm above", "1 is the edge of what was learned", |ui| {
                let mut auto = r.listening.unusual <= 0.0;
                if auto {
                    ui.label(RichText::new(trained_border.map_or("automatic".into(), |b| format!("{b:.2}, automatic"))).color(INK));
                } else {
                    ui.add(DragValue::new(&mut r.listening.unusual).range(0.05..=1000.0).speed(0.01).max_decimals(2));
                }
                if ui.checkbox(&mut auto, "auto").changed() {
                    r.listening.unusual = if auto { 0.0 } else { trained_border.unwrap_or(1.2) };
                }
            });
        } else if ui.checkbox(&mut unusual, "Notice what is unlike all training data").changed() {
            r.groups = if unusual { 6 } else { 0 };
            r.listening.unusual = if unusual { 1.5 } else { 0.0 };
        }
        if unusual {
            setting(ui, "Unusual above", "1 is the edge of the training data", |ui| {
                ui.add(DragValue::new(&mut r.listening.unusual).range(0.0..=20.0).speed(0.02).max_decimals(2));
                ui.label("groups");
                ui.add(DragValue::new(&mut r.groups).range(1..=32).speed(0.05));
            });
        }
        ui.add_space(6.0);
        if ui.button("Suggest settings for this data").clicked() {
            run = Some("suggest".into());
        }
        if let Some(line) = run {
            self.run(&line);
        }
    }
}
