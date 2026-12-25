//! Drives the app without a window and saves pictures of it.
//!
//! cargo run -p reflexwright-ui --example pictures -- FOLDER 1600x1000 "example wrist; train; shot training"
//!
//! Next to all commands of the app it knows: shot NAME, wait SECONDS, move X Y, click X Y,
//! drag X Y X Y, wheel X Y AMOUNT, type TEXT, key NAME.

use egui::{Event, Key, Modifiers, PointerButton, pos2, vec2};
use reflexwright_ui::Desk;
use reflexwright_ui::offscreen::{Offscreen, Picture};
use std::path::Path;
use std::time::{Duration, Instant};

fn save(path: &Path, p: &Picture) {
    let file = std::io::BufWriter::new(std::fs::File::create(path).expect("a file for the picture"));
    let mut e = png::Encoder::new(file, p.width as u32, p.height as u32);
    e.set_color(png::ColorType::Rgba);
    e.set_depth(png::BitDepth::Eight);
    e.write_header().and_then(|mut w| w.write_image_data(&p.rgba)).expect("the picture");
}

struct Stage {
    screen: Offscreen,
    desk: Desk,
    last: Instant,
}

impl Stage {
    fn frame(&mut self, events: Vec<Event>) -> egui::FullOutput {
        let seconds = std::mem::replace(&mut self.last, Instant::now()).elapsed().as_secs_f64().max(0.001);
        self.desk.tick(&self.screen.ctx.clone());
        self.screen.frame(seconds, events, |ui| self.desk.show(ui))
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let folder = Path::new(&args[0]);
    std::fs::create_dir_all(folder).expect("the folder");
    let (w, h) = args[1].split_once('x').expect("a size like 1600x1000");
    let scale: f32 = std::env::var("SCALE").ok().and_then(|s| s.parse().ok()).unwrap_or(1.0);
    let screen = Offscreen::new(vec2(w.parse().unwrap(), h.parse().unwrap()), scale);
    let mut desk = Desk::new(folder.join("home"));
    (desk.dialogs, desk.mute) = (false, true);
    reflexwright_ui::theme::install(&screen.ctx);

    let mut stage = Stage { screen, desk, last: Instant::now() };
    let mut slowest = Duration::ZERO;
    stage.frame(vec![]);
    for line in args[2].split(';').map(str::trim).filter(|l| !l.is_empty()) {
        let words: Vec<&str> = line.split_whitespace().collect();
        let n = |i: usize| words[i].parse::<f32>().expect("a number");
        let button = |at, pressed| Event::PointerButton { pos: at, button: PointerButton::Primary, pressed, modifiers: Modifiers::NONE };
        match words[0] {
            "shot" => {
                // A second pass, because some things take their size from the pass before.
                for _ in 0..3 {
                    stage.frame(vec![]);
                }
                let out = stage.frame(vec![]);
                save(&folder.join(format!("{}.png", words[1])), &stage.screen.draw(out));
            }
            // Shows questions of the app itself, but never asks the system for a file.
            "ask" => stage.desk.dialogs = true,
            "wait" => {
                let end = Instant::now() + Duration::from_secs_f32(n(1));
                while Instant::now() < end {
                    let start = Instant::now();
                    stage.frame(vec![]);
                    slowest = slowest.max(start.elapsed());
                    std::thread::sleep(Duration::from_millis(16).saturating_sub(start.elapsed()));
                }
            }
            "move" => {
                stage.frame(vec![Event::PointerMoved(pos2(n(1), n(2)))]);
            }
            "click" => {
                let at = pos2(n(1), n(2));
                stage.frame(vec![Event::PointerMoved(at)]);
                stage.frame(vec![button(at, true)]);
                stage.frame(vec![button(at, false)]);
            }
            "drag" => {
                let (a, b) = (pos2(n(1), n(2)), pos2(n(3), n(4)));
                stage.frame(vec![Event::PointerMoved(a)]);
                stage.frame(vec![button(a, true)]);
                for k in 1..=8 {
                    stage.frame(vec![Event::PointerMoved(a + (b - a) * (k as f32 / 8.0))]);
                }
                stage.frame(vec![button(b, false)]);
            }
            "wheel" => {
                stage.frame(vec![Event::PointerMoved(pos2(n(1), n(2)))]);
                for _ in 0..10 {
                    let delta = vec2(0.0, n(3) / 10.0);
                    stage.frame(vec![Event::MouseWheel { unit: egui::MouseWheelUnit::Point, delta, phase: egui::TouchPhase::Move, source: egui::MouseWheelSource::Unknown, modifiers: Modifiers::NONE }]);
                }
            }
            "type" => {
                stage.frame(vec![Event::Text(words[1..].join(" "))]);
            }
            "key" => {
                let key = Key::from_name(words[1]).expect("a key");
                let event = |pressed| Event::Key { key, physical_key: None, pressed, repeat: false, modifiers: Modifiers::NONE };
                stage.frame(vec![event(true)]);
                stage.frame(vec![event(false)]);
            }
            _ => {
                stage.desk.queue(line);
                let start = Instant::now();
                loop {
                    stage.frame(vec![]);
                    if !stage.desk.busy() || start.elapsed().as_secs() > 120 {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(4));
                }
                println!("{line}: {:.1} s", start.elapsed().as_secs_f32());
            }
        }
    }
    for e in &stage.desk.journal {
        println!("  {}", e.text);
    }
    println!("slowest frame while waiting: {slowest:?}");
}
