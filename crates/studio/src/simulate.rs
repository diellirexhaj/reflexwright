//! Sensors that do not exist: for a first look at the app without hardware, and for tests.

use reflexwright_engine::rng::Rng;
use std::f32::consts::TAU;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scene {
    /// An accelerometer on a wrist.
    Wrist,
    /// An accelerometer on an electric motor.
    Machine,
    /// A microphone in a room.
    Room,
    /// An accelerometer on a water pump, from which the flow is to be read.
    Pump,
}

pub struct Simulator {
    pub scene: Scene,
    class: usize,
    rng: Rng,
    t: f32,
    phase: f32,
    /// Tempo and size drift from second to second, as they do with people.
    tempo: f32,
    size: f32,
    goal: (f32, f32),
    tilt: [f32; 2],
    ring: [f32; 2],
    next: f32,
    event: f32,
    pitch: f32,
    low: f32,
    /// How loud the room is, and the last event in it, and what it was.
    noise: f32,
    loud: f32,
    kind: usize,
}

impl Scene {
    pub const ALL: [Scene; 4] = [Scene::Wrist, Scene::Machine, Scene::Room, Scene::Pump];

    pub fn name(self) -> &'static str {
        match self {
            Scene::Wrist => "Wristband",
            Scene::Machine => "Motor vibration",
            Scene::Room => "Room microphone",
            Scene::Pump => "Pump flow",
        }
    }

    /// The first one means that nothing is happening. Those of the pump are numbers.
    pub fn classes(self) -> &'static [&'static str] {
        match self {
            Scene::Wrist => &["still", "wave", "circle", "shake"],
            Scene::Machine => &["off", "healthy", "unbalanced", "bearing worn"],
            Scene::Room => &["background", "clap", "whistle", "knock"],
            Scene::Pump => &["0 l/min", "5 l/min", "10 l/min", "15 l/min", "20 l/min", "25 l/min", "30 l/min", "35 l/min", "40 l/min"],
        }
    }

    pub fn axes(self) -> Vec<String> {
        let names: &[&str] = if self == Scene::Room { &["sound"] } else { &["x", "y", "z"] };
        names.iter().map(|n| n.to_string()).collect()
    }

    pub fn rate(self) -> f32 {
        match self {
            Scene::Wrist => 100.0,
            Scene::Machine => 1600.0,
            Scene::Room => 16_000.0,
            Scene::Pump => 800.0,
        }
    }
}

impl Simulator {
    pub fn new(scene: Scene, class: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let mut s = Self {
            scene,
            class: 0,
            t: 0.0,
            phase: rng.range(0.0, TAU),
            tempo: 1.0,
            size: 1.0,
            goal: (1.0, 1.0),
            tilt: [rng.normal() * 0.12, rng.normal() * 0.12],
            ring: [0.0; 2],
            next: 0.2,
            event: f32::MAX,
            pitch: 1.0,
            low: 0.0,
            noise: match scene {
                Scene::Room => rng.range(0.0, 1.7).exp(),
                Scene::Machine => rng.range(0.8, 1.7),
                Scene::Wrist | Scene::Pump => 1.0,
            },
            loud: 0.0,
            kind: 0,
            rng,
        };
        if scene == Scene::Machine {
            s.pitch = s.rng.range(0.75, 1.25);
            s.loud = s.rng.range(-0.75, 0.25).exp();
        }
        if scene == Scene::Pump {
            // The mains, and how firmly this pump is mounted.
            (s.pitch, s.loud) = (s.rng.range(0.99, 1.01), s.rng.range(0.88, 1.12));
        }
        s.switch(class);
        s
    }

    /// Something else happens from now on.
    pub fn switch(&mut self, class: usize) {
        self.class = class.min(self.scene.classes().len() - 1);
        self.goal = (self.rng.range(0.8, 1.25), self.rng.range(0.75, 1.3));
        (self.tempo, self.size) = self.goal;
    }

    pub fn class(&self) -> usize {
        self.class
    }

    /// Adds `readings` new ones to `out`.
    pub fn read(&mut self, readings: usize, out: &mut Vec<f32>) {
        for _ in 0..readings {
            let dt = 1.0 / self.scene.rate();
            self.t += dt;
            // About every second the tempo and the size take a new direction.
            if self.rng.unit() < dt {
                self.goal = (self.rng.range(0.8, 1.25), self.rng.range(0.75, 1.3));
            }
            self.tempo += (self.goal.0 - self.tempo) * dt * 2.0;
            self.size += (self.goal.1 - self.size) * dt * 2.0;
            match self.scene {
                Scene::Wrist => self.wrist(dt, out),
                Scene::Machine => self.machine(dt, out),
                Scene::Room => self.room(dt, out),
                Scene::Pump => self.pump(dt, out),
            }
        }
    }

    fn wrist(&mut self, dt: f32, out: &mut Vec<f32>) {
        let (hz, reach): (f32, [f32; 3]) = match self.class {
            1 => (2.1, [0.11, 0.015, 0.02]),
            2 => (1.3, [0.14, 0.02, 0.14]),
            3 => (2.6, [0.015, 0.02, 0.075]),
            _ => (0.3, [0.002, 0.002, 0.002]),
        };
        self.phase += TAU * hz * self.tempo * dt;
        let w = TAU * hz * self.tempo;
        for t in &mut self.tilt {
            *t += self.rng.normal() * 0.004 - *t * 0.0006;
        }
        // A waving hand also rolls, which moves gravity from one axis to another.
        let roll = self.tilt[0] + if self.class == 1 { 0.35 * self.phase.sin() } else { 0.0 };
        let gravity = [9.81 * self.tilt[1].sin(), 9.81 * roll.sin(), 9.81 * roll.cos() * self.tilt[1].cos()];
        let turn = [0.0, 0.6, std::f32::consts::FRAC_PI_2];
        for a in 0..3 {
            // The second swing makes it less perfect than a pendulum.
            let p = self.phase + turn[a];
            let push = p.sin() + 0.18 * (2.0 * p + 0.7).sin() * 4.0 * 0.25;
            out.push(gravity[a] - w * w * reach[a] * self.size * push + self.rng.normal() * 0.09);
        }
    }

    fn machine(&mut self, dt: f32, out: &mut Vec<f32>) {
        // Every machine turns at its own speed, stands on its own floor and is worn a different bit.
        let noise = [0.02, 0.10, 0.11, 0.13][self.class] * self.noise;
        let hz = 24.0 * self.pitch * (0.97 + 0.03 * self.tempo);
        self.phase += TAU * hz * dt;
        let (sin, cos) = self.phase.sin_cos();
        let once = [0.0, 0.22, 1.1 * self.loud, 0.26][self.class] * self.size;
        let twice = if self.class == 0 { 0.0 } else { 0.10 * (2.0 * self.phase + 0.4).sin() };
        // A damaged ball hits 3.57 times per turn and makes the housing ring at 420 Hz.
        self.next -= dt;
        if self.class == 3 && self.next <= 0.0 {
            self.next = 1.0 / (3.57 * hz) * self.rng.range(0.97, 1.03);
            self.ring[1] += self.rng.range(1.6, 2.6) * self.loud * self.size * (1.0 + 0.4 * sin);
        }
        let w = TAU * 420.0;
        let force = -w * w * self.ring[0] - 2.0 * 0.09 * w * self.ring[1] * w;
        self.ring[1] += force / w * dt;
        self.ring[0] += self.ring[1] * w * dt / w;
        let ring = self.ring[1];
        out.push(once * sin + twice + 0.9 * ring + self.rng.normal() * noise);
        out.push(once * cos + 0.6 * twice + 0.7 * ring + self.rng.normal() * noise);
        out.push(1.0 + 0.15 * once * sin + 0.4 * ring + self.rng.normal() * noise);
    }

    fn pump(&mut self, dt: f32, out: &mut Vec<f32>) {
        // The flow settles on its new value and swings a little around it.
        let goal = self.class as f32 / 8.0;
        self.event = if self.event > 1.0 { goal } else { self.event + (goal - self.event) * dt * 3.0 };
        let q = (self.event * (1.0 + 0.04 * (self.size - 1.0))).max(0.0);
        // The more it moves, the more the motor slips.
        let hz = 48.5 * self.pitch * (1.0 - 0.055 * q);
        self.phase = (self.phase + TAU * hz * dt) % (TAU * 100.0);
        // Five blades pass the outlet. They are quietest where the pump works best.
        let blades = 0.05 + 0.22 * (q - 0.65) * (q - 0.65);
        // Water that rushes makes the housing ring at about 130 Hz.
        let rush = 0.02 + 0.13 * q * q.sqrt();
        let push = self.rng.normal();
        let w = TAU * 130.0 * dt;
        self.ring[1] += (push * rush * 1.6 - self.ring[0]) * w - self.ring[1] * 0.18 * w;
        self.ring[0] += self.ring[1] * w;
        let turn = 0.09 * self.phase.sin();
        let pass = blades * (5.0 * self.phase + 0.3).sin();
        for (k, along) in [1.0f32, 0.7, 0.35].into_iter().enumerate() {
            let hiss = self.rng.normal() * (0.012 + 0.5 * rush);
            let still = if k == 2 { 1.0 } else { 0.0 };
            out.push(still + self.loud * along * (turn + pass + self.ring[0] + hiss));
        }
    }

    fn room(&mut self, dt: f32, out: &mut Vec<f32>) {
        let white = self.rng.normal();
        self.low += (white - self.low) * 0.12;
        self.phase = (self.phase + TAU * 50.0 * dt) % TAU;
        let mut v = self.noise * (0.004 * self.low + 0.0008 * white + 0.0015 * self.phase.sin());
        self.event += dt;
        self.next -= dt;
        if self.next <= 0.0 {
            self.next = if self.class == 0 { self.rng.range(1.2, 3.5) } else { self.rng.range(1.1, 1.7) };
            self.event = 0.0;
            self.pitch = self.rng.range(0.8, 1.25);
            // Near by or at the other end of the room.
            self.loud = 0.4 * self.rng.range(-2.2, 0.4).exp();
            self.kind = (self.rng.unit() * 3.0) as usize;
            self.ring = [0.0; 2];
        }
        let e = self.event;
        let loud = self.loud * self.size;
        match self.class {
            // A room is never empty: a door, a mouse button, somebody who says a word.
            0 if self.kind == 0 => {
                let push = if e < 0.012 { 1.0 + 0.3 * white } else { 0.0 };
                v += loud * self.resonate(push, 105.0 * self.pitch, 0.16, dt) * 3.0;
            }
            0 if self.kind == 1 => {
                let push = if e < 0.004 || (0.09..0.093).contains(&e) { white } else { 0.0 };
                v += loud * self.resonate(push, 2600.0 * self.pitch, 0.25, dt);
            }
            0 if e < 0.6 => {
                let hz = 150.0 * self.pitch * (1.0 + 0.1 * (TAU * 1.7 * e).sin());
                self.ring[0] = (self.ring[0] + TAU * hz * dt) % TAU;
                let open = (std::f32::consts::PI * e / 0.6).sin() * (0.6 + 0.4 * (TAU * 3.4 * e).sin());
                let voice: f32 = (1..14).map(|h| (h as f32 * self.ring[0]).sin() / (1.0 + ((h as f32 * hz - 650.0) / 420.0).powi(2))).sum();
                v += loud * 0.35 * open * voice;
            }
            1 => {
                // Noise through the hollow of two hands.
                let push = if e < 0.18 { white * (-e / (0.022 * self.tempo)).exp() } else { 0.0 };
                v += loud * self.resonate(push, 1500.0 * self.pitch, 0.35, dt) * 1.6;
            }
            2 if e < 0.55 => {
                let hz = 1500.0 * self.pitch * (1.0 + 0.35 * (e / 0.55) * (self.tempo - 0.6)) * (1.0 + 0.008 * (TAU * 6.0 * e).sin());
                self.ring[0] = (self.ring[0] + TAU * hz * dt) % TAU;
                let shape = (e / 0.04).min(1.0) * ((0.55 - e) / 0.08).min(1.0);
                v += loud * 0.55 * shape * (self.ring[0].sin() + 0.06 * (2.0 * self.ring[0]).sin() + 0.05 * white);
            }
            3 => {
                let gap = 0.17 / self.tempo;
                let since = e % gap;
                let push = if e < 2.0 * gap && since < 0.004 { 1.0 + 0.4 * white } else { 0.0 };
                v += loud * self.resonate(push, 210.0 * self.pitch, 0.10, dt) * 5.0;
            }
            _ => {}
        }
        out.push(v.clamp(-1.0, 1.0));
    }

    /// Something that rings when it is hit.
    fn resonate(&mut self, push: f32, hz: f32, damping: f32, dt: f32) -> f32 {
        let w = TAU * hz * dt;
        self.ring[1] += w * (push - self.ring[0] - 2.0 * damping * self.ring[1]);
        self.ring[0] += w * self.ring[1];
        self.ring[1]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_scene_stays_in_a_plausible_range() {
        for scene in Scene::ALL {
            for class in 0..scene.classes().len() {
                let mut out = Vec::new();
                Simulator::new(scene, class, 3).read((scene.rate() * 8.0) as usize, &mut out);
                let top = out.iter().fold(0.0f32, |a, v| a.max(v.abs()));
                let limit = match scene {
                    Scene::Wrist => 60.0,
                    Scene::Machine => 12.0,
                    Scene::Pump => 4.0,
                    Scene::Room => 1.0,
                };
                assert!(top.is_finite() && top <= limit, "{scene:?} {class}: {top}");
                assert_eq!(out.len() % scene.axes().len(), 0);
            }
        }
    }
}
