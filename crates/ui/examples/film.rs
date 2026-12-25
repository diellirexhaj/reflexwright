//! Films the real app without a window: runs it at normal speed, keeps what it drew, and turns
//! that into pictures afterwards, with a camera that moves, a pointer, and the blur that a real
//! camera would add to both.
//!
//! cargo run -p reflexwright-ui --example film -- FFMPEG FOLDER "example motor; take live; hold 2; cut"
//!
//! Next to all commands of the app it knows: take NAME, cut, hold SECONDS, glide X Y SECONDS, tap,
//! pull X Y SECONDS, camera X Y ZOOM SECONDS, type TEXT, key NAME, pointer on|off, down, up, until (the app
//! is done), speed N (the film runs N times as fast as the app).

use egui::{Event, Key, Modifiers, PointerButton, Pos2, Rect, pos2, vec2};
use reflexwright_ui::Desk;
use reflexwright_ui::offscreen::{Offscreen, Picture, Take};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const WINDOW: egui::Vec2 = vec2(1280.0, 720.0);
const PICTURE: [usize; 2] = [1920, 1080];
const RATE: f64 = 30.0;
/// How many moments are mixed into a picture while something moves.
const MOMENTS: usize = 20;
/// Which part of the time between two pictures the shutter is open.
const SHUTTER: f32 = 0.75;

/// What the camera sees: the middle and how close it is.
#[derive(Clone, Copy)]
struct View {
    at: Pos2,
    zoom: f32,
}

impl View {
    fn rect(self) -> Rect {
        let size = WINDOW / self.zoom;
        let at = self.at.clamp((size / 2.0).to_pos2(), (WINDOW - size / 2.0).to_pos2());
        Rect::from_center_size(at, size)
    }
}

struct Set {
    screen: Offscreen,
    desk: Desk,
    pointer: Pos2,
    down: bool,
    shown: bool,
    from: View,
    to: View,
    /// How long the camera has been moving, and how long it takes.
    moving: (f32, f32),
    clock: Instant,
    frames: u64,
    speed: usize,
    /// Frames since the speed changed.
    step: usize,
    takes: Option<Vec<Kept>>,
    /// What a skipped frame did to the textures.
    missed: Option<Take>,
    last: Option<Moment>,
    tapped: f32,
}

fn ease(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

/// The state of camera and pointer at one moment.
#[derive(Clone, Copy)]
struct Moment {
    view: View,
    pointer: Pos2,
    down: bool,
    /// Seconds since the button went down.
    tapped: f32,
}

struct Kept {
    take: Take,
    from: Moment,
    to: Moment,
    /// Belongs to the same picture as the frame before.
    joined: bool,
}

fn mix(a: Moment, b: Moment, t: f32) -> Moment {
    Moment {
        view: View { at: a.view.at + (b.view.at - a.view.at) * t, zoom: a.view.zoom * (b.view.zoom / a.view.zoom).powf(t) },
        pointer: a.pointer + (b.pointer - a.pointer) * t,
        down: b.down,
        tapped: a.tapped + (b.tapped - a.tapped) * t,
    }
}

/// How much of a point the arrow covers, and whether it is its white inside. In points of the window.
fn arrow(p: egui::Vec2) -> (f32, f32) {
    const OUTLINE: [[f32; 2]; 7] = [[0.0, 0.0], [0.0, 17.0], [4.1, 13.4], [6.9, 19.6], [9.6, 18.4], [6.9, 12.4], [12.2, 12.0]];
    let (mut inside, mut far) = (false, f32::MAX);
    for i in 0..OUTLINE.len() {
        let ([ax, ay], [bx, by]) = (OUTLINE[i], OUTLINE[(i + 1) % OUTLINE.len()]);
        let (e, w) = (vec2(bx - ax, by - ay), vec2(p.x - ax, p.y - ay));
        far = far.min((w - e * (w.dot(e) / e.length_sq()).clamp(0.0, 1.0)).length());
        if (ay > p.y) != (by > p.y) && p.x < (bx - ax) * (p.y - ay) / (by - ay) + ax {
            inside = !inside;
        }
    }
    let d = if inside { -far } else { far };
    // The dark rim is 1.3 points wide.
    (d - 1.3, d)
}

/// Colour in linear light, so that mixed moments look like light and not like grey.
struct Light {
    to: Vec<f32>,
    back: Vec<u8>,
}

impl Light {
    fn new() -> Self {
        Self { to: (0..256).map(|v| (v as f32 / 255.0).powf(2.2)).collect(), back: (0..=4096).map(|v| ((v as f32 / 4096.0).powf(1.0 / 2.2) * 255.0).round() as u8).collect() }
    }

    fn byte(&self, v: f32) -> u8 {
        self.back[(v.clamp(0.0, 1.0) * 4096.0).round() as usize]
    }

    /// Adds what the camera sees at one moment. `source` shows the part `area` of the window.
    fn add(&self, sum: &mut [f32], source: &Picture, area: Rect, m: Moment, weight: f32) {
        let [width, height] = PICTURE;
        let rect = m.view.rect();
        let scale = width as f32 / rect.width();
        let k = source.width as f32 / area.width();
        // The arrow grows less than the picture, otherwise it hides what it points at.
        let size = scale.powf(0.6) * 1.75 * if m.down { 0.86 } else { 1.0 };
        let tip = (m.pointer - rect.min) * scale;
        let strip = height.div_ceil(4);
        std::thread::scope(|s| {
            for (n, part) in sum.chunks_mut(width * strip * 3).enumerate() {
                s.spawn(move || {
                    for (row, line) in part.chunks_mut(width * 3).enumerate() {
                        let y = (n * strip + row) as f32 + 0.5;
                        let v = ((rect.min.y + y / scale - area.min.y) * k - 0.5).clamp(0.0, source.height as f32 - 1.001);
                        let (v0, fv) = (v as usize, v.fract());
                        for (x, out) in line.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                            let x = x as f32 + 0.5;
                            let u = ((rect.min.x + x / scale - area.min.x) * k - 0.5).clamp(0.0, source.width as f32 - 1.001);
                            let (u0, fu) = (u as usize, u.fract());
                            let at = (v0 * source.width + u0) * 4;
                            let below = at + source.width * 4;
                            let mut c: [f32; 3] = std::array::from_fn(|i| {
                                let t = |a: usize| self.to[source.rgba[a + i] as usize];
                                (t(at) * (1.0 - fu) + t(at + 4) * fu) * (1.0 - fv) + (t(below) * (1.0 - fu) + t(below + 4) * fu) * fv
                            });
                            let d = vec2(x, y) - tip;
                            if m.tapped < 0.45 && d.length_sq() < (60.0 * size).powi(2) {
                                let t = m.tapped / 0.45;
                                let ring = 1.0 - ((d.length() - (6.0 + 30.0 * (1.0 - (1.0 - t).powi(3))) * size).abs() / (1.6 * size)).min(1.0);
                                c = c.map(|v| v + (0.9 - v) * ring * (1.0 - t));
                            }
                            if d.x > -3.0 * size && d.y > -3.0 * size && d.x < 16.0 * size && d.y < 24.0 * size && m.pointer.x >= 0.0 {
                                let (rim, white) = arrow(d / size);
                                let (rim, white) = ((0.5 - rim * size).clamp(0.0, 1.0), (0.5 - white * size).clamp(0.0, 1.0));
                                c = c.map(|v| (v * (1.0 - rim) + 0.004 * rim) * (1.0 - white) + white);
                            }
                            for i in 0..3 {
                                out[i] += c[i] * weight;
                            }
                        }
                    }
                });
            }
        });
    }
}

impl Set {
    fn view(&self) -> View {
        let t = if self.moving.1 > 0.0 { ease(self.moving.0 / self.moving.1) } else { 1.0 };
        // Even steps of the zoom look even only when they multiply.
        let zoom = self.from.zoom * (self.to.zoom / self.from.zoom).powf(t);
        // The middle follows the size of the picture, so that the target does not swing past.
        let s = if (self.to.zoom - self.from.zoom).abs() < 1e-4 { t } else { (1.0 / self.from.zoom - 1.0 / zoom) / (1.0 / self.from.zoom - 1.0 / self.to.zoom) };
        View { at: self.from.at + (self.to.at - self.from.at) * s, zoom }
    }

    /// One picture, at its time.
    fn frame(&mut self, events: Vec<Event>) {
        self.frames += 1;
        let due = Duration::from_secs_f64(self.frames as f64 / RATE);
        std::thread::sleep(due.saturating_sub(self.clock.elapsed()));
        self.desk.tick(&self.screen.ctx.clone());
        let desk = &mut self.desk;
        let take = self.screen.film(1.0 / RATE, events, |ui| desk.show(ui));
        self.moving.0 += 1.0 / RATE as f32;
        self.tapped += 1.0 / (RATE as f32 * self.speed as f32);
        // Fast scenes do not need every frame. What a frame changed in the textures still counts.
        let thin = self.speed.div_ceil(4);
        let take = match self.missed.take() {
            Some(before) => take.after(before),
            None => take,
        };
        if self.takes.is_some() && !self.step.is_multiple_of(thin) {
            self.step += 1;
            self.missed = Some(take);
            return;
        }
        let to = Moment { view: self.view(), pointer: if self.shown { self.pointer } else { pos2(-99.0, -99.0) }, down: self.down, tapped: self.tapped };
        let from = self.last.replace(to).unwrap_or(to);
        match &mut self.takes {
            Some(t) => {
                let joined = !(self.step / thin).is_multiple_of(self.speed.div_ceil(thin));
                self.step += 1;
                t.push(Kept { take, from, to, joined });
            }
            // Letters that appear now are needed later.
            None => self.screen.keep(take),
        }
    }

    fn button(&mut self, pressed: bool) {
        self.down = pressed;
        if pressed {
            self.tapped = 0.0;
        }
        self.frame(vec![Event::PointerButton { pos: self.pointer, button: PointerButton::Primary, pressed, modifiers: Modifiers::NONE }]);
    }

    fn glide(&mut self, to: Pos2, seconds: f32) {
        let from = self.pointer;
        let n = (seconds * RATE as f32).round().max(1.0) as usize;
        for k in 1..=n {
            self.pointer = from + (to - from) * ease(k as f32 / n as f32);
            self.frame(vec![Event::PointerMoved(self.pointer)]);
        }
    }

    fn hold(&mut self, seconds: f32) {
        for _ in 0..(seconds * RATE as f32).round() as usize {
            self.frame(vec![]);
        }
    }

    fn cut(&mut self, ffmpeg: &str, path: &Path) {
        let takes = self.takes.take().expect("a take");
        let (n, clock) = (takes.len(), Instant::now());
        let bytes: usize = takes.iter().map(|t| t.take.bytes()).sum();
        let light = Light::new();
        let mut child = Command::new(ffmpeg)
            .args(["-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", &format!("{}x{}", PICTURE[0], PICTURE[1]), "-r", &RATE.to_string(), "-i", "-"])
            .args(["-threads", "3", "-c:v", "libx264", "-preset", "veryfast", "-crf", "10", "-pix_fmt", "yuv444p"])
            .arg(path)
            .stdin(Stdio::piped())
            .spawn()
            .expect("ffmpeg");
        let mut pipe = child.stdin.take().unwrap();
        let mut takes = takes.into_iter().peekable();
        while let Some(first) = takes.next() {
            let mut group = vec![first];
            while let Some(next) = takes.next_if(|t| t.joined) {
                group.push(next);
            }
            let mut sum = vec![0.0f32; PICTURE[0] * PICTURE[1] * 3];
            let parts = group.len();
            for Kept { take, from, to, .. } in group {
                let end = mix(from, to, SHUTTER);
                let (a, b) = (from.view.rect(), end.view.rect());
                let still = a.min.distance(b.min) < 0.02 && a.max.distance(b.max) < 0.02;
                let quiet = still && from.pointer.distance(end.pointer) < 0.05;
                let area = if still { a } else { a.union(b) };
                // As sharp as the closest view needs, but never larger than twice the picture.
                let scale = (PICTURE[0] as f32 / a.width().min(b.width())).min(2.0 * PICTURE[0] as f32 / area.width());
                let size = [(area.width() * scale).round() as usize, (area.height() * scale).round() as usize];
                let source = self.screen.develop(take, area, size);
                let moments = if quiet { 1 } else { MOMENTS.div_ceil(parts) };
                for k in 0..moments {
                    let m = mix(from, end, if quiet { 0.0 } else { (k as f32 + 0.5) / moments as f32 });
                    light.add(&mut sum, &source, area, m, 1.0 / (moments * parts) as f32);
                }
            }
            let picture: Vec<u8> = sum.as_chunks::<3>().0.iter().flat_map(|c| [light.byte(c[0]), light.byte(c[1]), light.byte(c[2]), 255]).collect();
            pipe.write_all(&picture).expect("the picture");
        }
        drop(pipe);
        assert!(child.wait().expect("ffmpeg").success());
        println!("{}: {n} pictures, {} MB kept, drawn in {:.1} s", path.display(), bytes >> 20, clock.elapsed().as_secs_f32());
        // Drawing took a while, the next scene starts now.
        (self.clock, self.frames) = (Instant::now(), 0);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let folder = PathBuf::from(&args[1]);
    std::fs::create_dir_all(&folder).expect("the folder");
    let screen = Offscreen::new(WINDOW, 2.0);
    let mut desk = Desk::new(folder.join("home"));
    (desk.dialogs, desk.mute) = (false, true);
    reflexwright_ui::theme::install(&screen.ctx);
    let whole = View { at: (WINDOW / 2.0).to_pos2(), zoom: 1.0 };
    let mut set = Set {
        screen,
        desk,
        pointer: pos2(640.0, 400.0),
        down: false,
        shown: true,
        from: whole,
        to: whole,
        moving: (0.0, 0.0),
        clock: Instant::now(),
        frames: 0,
        speed: 1,
        step: 0,
        takes: None,
        missed: None,
        last: None,
        tapped: 9.0,
    };
    let mut name = String::new();
    set.frame(vec![]);
    for line in args[2].split(';').map(str::trim).filter(|l| !l.is_empty()) {
        let words: Vec<&str> = line.split_whitespace().collect();
        let n = |i: usize| words[i].parse::<f32>().expect("a number");
        match words[0] {
            "take" => {
                name = words[1].into();
                // No blur from wherever the camera was before.
                (set.takes, set.last, set.step) = (Some(vec![]), None, 0);
            }
            "cut" => set.cut(&args[0], &folder.join(format!("{name}.mp4"))),
            "hold" => set.hold(n(1)),
            "glide" => set.glide(pos2(n(1), n(2)), n(3)),
            "tap" => {
                set.button(true);
                set.hold(0.1);
                set.button(false);
            }
            "pull" => {
                set.button(true);
                set.glide(pos2(n(1), n(2)), n(3));
                set.button(false);
            }
            "down" => set.button(true),
            "up" => set.button(false),
            // Until the work that was started with a click is done.
            "until" => {
                while set.desk.busy() {
                    set.frame(vec![]);
                }
            }
            "camera" => {
                set.from = set.view();
                set.to = View { at: pos2(n(1), n(2)), zoom: n(3) };
                set.moving = (0.0, n(4));
            }
            "pointer" => set.shown = words[1] == "on",
            "speed" => (set.speed, set.step) = (n(1) as usize, 0),
            "type" => {
                let text = line["type".len()..].trim().to_string();
                for c in text.chars() {
                    set.frame(vec![Event::Text(c.to_string())]);
                    set.hold(0.034);
                }
            }
            "key" => {
                let key = Key::from_name(words[1]).expect("a key");
                let event = |pressed| Event::Key { key, physical_key: None, pressed, repeat: false, modifiers: Modifiers::NONE };
                set.frame(vec![event(true)]);
                set.frame(vec![event(false)]);
            }
            _ => {
                set.desk.queue(line);
                let start = Instant::now();
                loop {
                    set.frame(vec![]);
                    if !set.desk.busy() || start.elapsed().as_secs() > 120 {
                        break;
                    }
                }
                println!("{line}: {:.1} s", start.elapsed().as_secs_f32());
            }
        }
    }
    for e in &set.desk.journal {
        println!("  {}", e.text);
    }
}
