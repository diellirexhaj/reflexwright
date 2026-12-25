//! What comes from the sensor right now, and what the model makes of it.

use crate::plot::Spectrum;
use reflexwright_engine::listen::{Heard, Listener};
use reflexwright_studio::device::{Connection, Event, Source};
use reflexwright_studio::model::{Model, Runner};
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::Ordering;

/// Seconds that are kept.
const KEEP: f32 = 60.0;
/// Readings per second from the mouse.
const MOUSE_RATE: f32 = 50.0;

/// One answer of the model.
#[derive(Clone, Debug)]
pub struct Moment {
    /// Reading at which the window ended.
    pub at: usize,
    pub mean: Vec<f32>,
    pub unusual: f32,
    pub heard: Heard,
    pub event: bool,
}

struct Running {
    build: usize,
    runner: Runner<Arc<Model>>,
    listener: Listener,
    /// Reading at which the next window ends.
    next: usize,
}

/// A recording in progress.
pub struct Take {
    pub label: String,
    pub from: usize,
    /// Readings after which it ends by itself.
    pub len: Option<usize>,
}

pub enum News {
    Ready(String),
    Text(String),
    Ended(String),
    Event(usize, String),
    Taken { label: String, samples: Vec<f32> },
}

#[derive(Default)]
pub struct Live {
    pub connection: Option<Connection>,
    pub ready: bool,
    pub rate: f32,
    pub axes: Vec<String>,
    pub readings: Vec<f32>,
    /// Number of the first reading that is still there.
    pub first: usize,
    pub spectrum: Option<Spectrum>,
    pub moments: VecDeque<Moment>,
    pub take: Option<Take>,
    /// Where the charts stand still.
    pub frozen: Option<usize>,
    running: Option<Running>,
    /// Why the model does not listen, if it does not.
    pub silent: Option<String>,
    mouse: Option<(f64, egui::Pos2)>,
    pub events: usize,
}

impl Live {
    pub fn connect(&mut self, source: Source) {
        *self = Self { connection: Some(reflexwright_studio::device::connect(source.clone())), ..Self::default() };
        if source == Source::Mouse {
            self.begin(MOUSE_RATE, vec!["right".into(), "down".into()]);
        }
    }

    pub fn disconnect(&mut self) {
        // Everything stays on the screen, only nothing new comes.
        self.connection = None;
        self.take = None;
        self.frozen = Some(self.total());
    }

    fn begin(&mut self, rate: f32, axes: Vec<String>) {
        self.spectrum = Some(Spectrum::new(rate, axes.len()));
        (self.rate, self.axes, self.ready) = (rate, axes, true);
    }

    /// Number of readings since the start.
    pub fn total(&self) -> usize {
        self.first + self.readings.len() / self.axes.len().max(1)
    }

    /// The last visible reading.
    pub fn end(&self) -> usize {
        self.frozen.unwrap_or_else(|| self.total())
    }

    pub fn source(&self) -> Option<&Source> {
        self.connection.as_ref().map(|c| &c.source)
    }

    /// What the simulated sensor does.
    pub fn class(&self) -> usize {
        self.connection.as_ref().map_or(0, |c| c.class.load(Ordering::Relaxed))
    }

    pub fn set_class(&self, class: usize) {
        if let Some(c) = &self.connection {
            c.class.store(class, Ordering::Relaxed);
        }
    }

    fn mouse(&mut self, ctx: &egui::Context) {
        let (now, at) = ctx.input(|i| (i.time, i.pointer.latest_pos()));
        let Some(at) = at else { return };
        let (then, from) = *self.mouse.get_or_insert((now, at));
        let n = ((now - then) * MOUSE_RATE as f64) as usize;
        if n == 0 {
            return;
        }
        // After a long pause there is no point in catching up.
        let n = n.min(MOUSE_RATE as usize);
        let step = (at - from) / n as f32 / 10.0;
        for _ in 0..n {
            self.readings.extend([step.x, step.y]);
        }
        self.mouse = Some((if n == MOUSE_RATE as usize { now } else { then + n as f64 / MOUSE_RATE as f64 }, at));
    }

    /// Takes everything that has arrived. `model` is the active build with its number.
    pub fn tick(&mut self, ctx: &egui::Context, model: Option<(usize, &Arc<Model>)>) -> Vec<News> {
        let mut news = Vec::new();
        let mut arrived = Vec::new();
        if let Some(c) = &self.connection {
            arrived.extend(c.events.try_iter());
        }
        for event in arrived {
            match event {
                Event::Ready { rate, axes } => {
                    news.push(News::Ready(format!("{} axes ({}), {rate} readings per second", axes.len(), axes.join(", "))));
                    self.begin(rate, axes);
                }
                Event::Readings(r) => self.readings.extend(r),
                Event::Text(t) => news.push(News::Text(t)),
                Event::Ended(e) => {
                    self.disconnect();
                    news.push(News::Ended(e));
                }
            }
        }
        if self.source() == Some(&Source::Mouse) {
            self.mouse(ctx);
        }
        if !self.ready {
            return news;
        }
        self.forget();
        if let Some(s) = &mut self.spectrum {
            s.grow(&self.readings, self.first);
        }
        self.listen(model, &mut news);
        let total = self.total();
        if self.take.as_ref().is_some_and(|t| t.len.is_some_and(|l| total >= t.from + l)) {
            news.extend(self.finish_take());
        }
        news
    }

    /// Ends the recording and hands it over.
    pub fn finish_take(&mut self) -> Option<News> {
        let take = self.take.take()?;
        let axes = self.axes.len();
        let from = take.from.max(self.first) - self.first;
        let have = self.readings.len() / axes - from;
        let len = take.len.unwrap_or(have).min(have);
        let samples = self.readings[from * axes..][..len * axes].to_vec();
        Some(News::Taken { label: take.label, samples })
    }

    fn forget(&mut self) {
        let keep = (KEEP * self.rate) as usize;
        let have = self.readings.len() / self.axes.len();
        // In large pieces, because the rest has to move.
        if have > keep * 3 / 2 {
            let mut first = self.total() - keep;
            for needed in [self.take.as_ref().map(|t| t.from), self.frozen.map(|f| f.saturating_sub(keep / 2))].into_iter().flatten() {
                first = first.min(needed.max(self.first));
            }
            self.readings.drain(..(first - self.first) * self.axes.len());
            self.first = first;
            while self.moments.front().is_some_and(|m| m.at < first) {
                self.moments.pop_front();
            }
        }
    }

    fn listen(&mut self, model: Option<(usize, &Arc<Model>)>, news: &mut Vec<News>) {
        let Some((build, model)) = model else {
            (self.running, self.silent) = (None, Some("No model yet".into()));
            return;
        };
        if self.running.as_ref().is_none_or(|r| r.build != build) {
            self.moments.clear();
            self.running = None;
            let fits = model.axes.len() == self.axes.len() && (model.input.rate / self.rate - 1.0).abs() < 0.03;
            if !fits {
                self.silent = Some(format!(
                    "Build {} is for {} axes at {} Hz, not for this sensor",
                    build + 1,
                    model.axes.len(),
                    model.input.rate
                ));
                return;
            }
            match Runner::new(model.clone()) {
                Ok(runner) => {
                    let next = self.total().max(model.input.len);
                    let listener = model.listener(&model.listening);
                    self.running = Some(Running { build, runner, listener, next });
                    self.silent = None;
                }
                Err(e) => self.silent = Some(e),
            }
        }
        let (total, axes) = (self.total(), self.axes.len());
        let Some(r) = &mut self.running else { return };
        let input = r.runner.model.input;
        while r.next <= total {
            if let Some(from) = r.next.checked_sub(input.len).filter(|f| *f >= self.first) {
                let window = &self.readings[(from - self.first) * axes..][..input.len * axes];
                let a = r.runner.answer(window);
                let (heard, event) = r.listener.push(&a.shares, a.unusual);
                if event {
                    self.events += 1;
                    let name = match heard {
                        Heard::Class(c) => r.runner.model.classes[c].clone(),
                        _ => "unusual".into(),
                    };
                    news.push(News::Event(r.next, name));
                }
                let mean = r.listener.mean.clone();
                self.moments.push_back(Moment { at: r.next, mean, unusual: a.unusual, heard, event });
            }
            r.next += r.runner.model.stride;
        }
    }

    /// Starts the model again, after its settings have changed.
    pub fn restart(&mut self) {
        self.running = None;
    }
}
