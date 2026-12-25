//! What a model needs on a chip.
//!
//! Memory and constants are counted exactly, from the same tables that are exported. The time is an
//! estimate: steps of the calculation times what such a step takes on average on this kind of
//! processor, in plain C without special instructions.

use crate::model::{Model, Number};
use crate::recipe::{Goal, Recipe};
use reflexwright_engine::anomaly::{Anomaly, triangle};
use reflexwright_engine::features::{Block, Extractor, Plan, Scaler, Use};
use reflexwright_engine::net::{Kind, Net, Shape};
use reflexwright_engine::quant::{Kind8, Net8};
use reflexwright_engine::train::Examples;
use serde::{Deserialize, Serialize};
use std::borrow::Cow;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Cost {
    pub ram: usize,
    pub constants: usize,
    /// Constants and about what the code takes.
    pub flash: usize,
    /// Steps with real numbers for one answer, in a running stream.
    pub real_steps: usize,
    /// Multiplications of the network.
    pub whole_steps: usize,
    /// Numbers that the network calculates.
    pub values: usize,
    /// Where the memory goes: readings, calculation of the features, features and answers, network.
    pub ram_parts: [usize; 4],
    /// Where the flash goes: weights, tables, code.
    pub flash_parts: [usize; 3],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Core {
    pub name: &'static str,
    /// Clock cycles for a step with real numbers, a multiplication and a finished value.
    pub cycles: [f32; 3],
}

const M0: Core = Core { name: "Cortex-M0+", cycles: [90.0, 9.0, 120.0] };
const M4: Core = Core { name: "Cortex-M4F", cycles: [3.5, 5.5, 25.0] };
const M33: Core = Core { name: "Cortex-M33", cycles: [3.5, 5.0, 22.0] };
const M7: Core = Core { name: "Cortex-M7", cycles: [1.8, 3.0, 14.0] };
const LX6: Core = Core { name: "Xtensa LX6", cycles: [5.0, 6.0, 35.0] };
const LX7: Core = Core { name: "Xtensa LX7", cycles: [4.5, 5.5, 30.0] };
const RISCV: Core = Core { name: "RISC-V", cycles: [60.0, 7.0, 35.0] };

/// Every kind of processor that there are numbers for.
pub const CORES: [Core; 7] = [M0, M4, M33, M7, LX6, LX7, RISCV];

impl Serialize for Core {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(self.name)
    }
}

impl<'de> Deserialize<'de> for Core {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        Core::try_from(String::deserialize(d)?).map_err(serde::de::Error::custom)
    }
}

impl TryFrom<String> for Core {
    type Error = String;

    /// Also takes a short form: `m4`, `cortex-m4`, `lx7`, `riscv`.
    fn try_from(name: String) -> Result<Self, String> {
        let plain = |s: &str| s.to_lowercase().replace([' ', '-', '+'], "");
        let wanted = plain(&name);
        let known = || CORES.map(|c| c.name).join(", ");
        let fits = |c: &&Core| wanted.len() > 1 && plain(c.name).contains(&wanted);
        CORES.iter().find(fits).copied().ok_or_else(|| format!("There are no numbers for the processor \"{name}\". Known are {}.", known()))
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Board {
    pub name: Cow<'static, str>,
    pub chip: Cow<'static, str>,
    pub core: Core,
    pub mhz: f32,
    pub ram_kb: usize,
    pub flash_kb: usize,
    /// Sensors that are already on it.
    #[serde(default)]
    pub sensors: Cow<'static, str>,
}

const fn board(
    name: &'static str,
    chip: &'static str,
    core: Core,
    mhz: f32,
    ram_kb: usize,
    flash_kb: usize,
    sensors: &'static str,
) -> Board {
    Board { name: Cow::Borrowed(name), chip: Cow::Borrowed(chip), core, mhz, ram_kb, flash_kb, sensors: Cow::Borrowed(sensors) }
}

pub static BOARDS: [Board; 14] = [
    board("Arduino Nano 33 BLE Sense", "nRF52840", M4, 64.0, 256, 1024, "motion, sound"),
    board("Seeed XIAO nRF52840 Sense", "nRF52840", M4, 64.0, 256, 1024, "motion, sound"),
    board("BBC micro:bit v2", "nRF52833", M4, 64.0, 128, 512, "motion, sound"),
    board("Arduino UNO R4", "RA4M1", M4, 48.0, 32, 256, ""),
    board("Raspberry Pi Pico", "RP2040", M0, 133.0, 264, 2048, ""),
    board("Raspberry Pi Pico 2", "RP2350", M33, 150.0, 520, 4096, ""),
    board("ESP32 DevKit", "ESP32", LX6, 240.0, 320, 4096, ""),
    board("ESP32-S3 DevKit", "ESP32-S3", LX7, 240.0, 512, 8192, ""),
    board("ESP32-C3 DevKit", "ESP32-C3", RISCV, 160.0, 400, 4096, ""),
    board("STM32 Black Pill", "STM32F411", M4, 100.0, 128, 512, ""),
    board("STM32 Nucleo-F446RE", "STM32F446", M4, 180.0, 128, 512, ""),
    board("STM32 Nucleo-L476RG", "STM32L476", M4, 80.0, 128, 1024, ""),
    board("STM32 Nucleo-H743ZI", "STM32H743", M7, 480.0, 1024, 2048, ""),
    board("Teensy 4.1", "i.MX RT1062", M7, 600.0, 1024, 7936, ""),
];

impl Board {
    /// Milliseconds for one answer.
    pub fn time(&self, cost: &Cost) -> f32 {
        let (features, network) = self.times(cost);
        features + network
    }

    /// Milliseconds for the features and for the network.
    pub fn times(&self, cost: &Cost) -> (f32, f32) {
        let [real, whole, value] = self.core.cycles;
        let clock = self.mhz * 1000.0;
        let network = cost.whole_steps as f32 * whole + cost.values as f32 * value;
        (cost.real_steps as f32 * real / clock, network / clock)
    }
}

/// Steps of a Fourier transform of `n` real numbers.
fn fourier(n: usize) -> usize {
    let half = n / 2;
    5 * half * half.ilog2() as usize + 8 * half
}

const LN: usize = 25;

pub fn of(m: &Model) -> Result<Cost, String> {
    let e = Extractor::new(&m.block, m.input)?;
    let (len, axes, classes) = (m.input.len, m.input.axes, m.classes.len());
    let features = e.len();
    let mut c = Cost::default();
    let goal = m.goal();
    // Numbers of 4 bytes: features, history, and the state between two readings.
    let mut words = features + 6;
    match goal {
        Goal::Normal => words -= 1,
        _ => words += m.listening.average.max(1) * classes,
    }
    let readings;
    let answers = words;
    // Tables of 4 bytes.
    let mut table = 2 * e.channels;
    let mut code = if goal == Goal::Normal { 1100 } else { 2200 };
    match &e.plan {
        Plan::Movement { sections, fft, bins, .. } => {
            readings = len * axes;
            words += len * axes + len;
            let Block::Movement(b) = &m.block else { unreachable!() };
            let of = |u: Use| (0..axes).filter(|a| b.of(*a) == u).count();
            let full = of(Use::All);
            c.real_steps += of(Use::Mean) * 2 * len;
            let extra = 2 * b.extremes as usize + 2 * b.crossings as usize + 3 * b.quarters as usize * len.ilog2() as usize;
            c.real_steps += full * (3 * len + 9 * len * sections.len() + 7 * b.shape as usize * len + extra * len);
            table += 5 * sections.len();
            code += 500;
            if let Some(fft) = fft {
                let n = fft.len();
                words += n + n / 2 + 1;
                table += 2 * n;
                code += 900;
                c.real_steps += full * (Extractor::movement_frames(len, n) * (fourier(n) + 3 * n) + LN * (bins.1 - bins.0));
            }
        }
        Plan::Waveform => {
            readings = len * axes;
            words += len * axes;
            c.real_steps += len * axes;
        }
        Plan::Spectrogram { fft, hop, .. } => {
            let n = fft.len();
            readings = n * axes;
            words += n * axes + n + 2;
            table += 2 * n;
            code += 1300;
            c.real_steps += m.stride / hop * axes * (3 * n + fourier(n) + 2 * n + LN * n / 2);
        }
        Plan::Sound { fft, frame, hop, bands, cosines, .. } => {
            let n = fft.len();
            readings = *frame;
            words += frame + n + 2;
            table += n + frame + bands.weights.len() + bands.spans.len() + cosines.len();
            code += 1500;
            let step = 3 * frame + fourier(n) + 5 * bands.weights.len() + LN * bands.spans.len() + 2 * cosines.len();
            c.real_steps += m.stride / hop * step;
        }
    }
    if goal != Goal::Normal {
        c.real_steps += 6 * features;
    }
    if let Some(a) = &m.anomaly {
        let width = a.width();
        words += width;
        table += a.centres.len() + a.reach.len() + a.shapes.len() + a.used.len().div_ceil(2);
        code += if a.shapes.is_empty() { 250 } else { 320 };
        c.real_steps += 2 * width * e.steps + 3 * a.centres.len() + 3 * a.shapes.len();
    }
    for l in &m.net.layers {
        c.values += l.outputs();
        code += match l.kind {
            Kind8::Dense => 40,
            _ => 120,
        };
    }
    c.whole_steps = m.net.work();
    c.ram = 4 * words + m.net.memory();
    c.constants = 4 * table + m.net.size() + classes + m.classes.iter().map(|c| c.len() + 1).sum::<usize>();
    c.flash = c.constants + code;
    c.ram_parts = [4 * readings, 4 * (words - readings - answers), 4 * answers, m.net.memory()];
    c.flash_parts = [m.net.size(), c.constants - m.net.size(), code];
    Ok(c)
}

/// A layer for the picture of a network.
#[derive(Clone, Debug, PartialEq)]
pub struct Stage {
    pub name: String,
    pub shape: Shape,
    pub weights: usize,
    pub work: usize,
}

/// What a recipe will lead to, known before any training.
#[derive(Clone, Debug)]
pub struct Planned {
    pub cost: Cost,
    pub stages: Vec<Stage>,
    /// Readings per window and from one to the next.
    pub window: usize,
    pub stride: usize,
}

/// The layers of a network, with the features as the first one.
pub fn stages(net: &Net) -> Vec<Stage> {
    let mut out = vec![Stage { name: "Features".into(), shape: net.input, weights: 0, work: 0 }];
    for op in &net.ops {
        let name = match op.kind {
            Kind::Dense => "Dense".into(),
            Kind::Conv { kernel } => format!("Conv {kernel}"),
            Kind::Depthwise { kernel } => format!("Depth {kernel}"),
            Kind::Pool { size } => format!("Pool {size}"),
            Kind::Average => "Average".into(),
            Kind::Dropout { rate } => format!("Drop {:.0} %", rate * 100.0),
        };
        out.push(Stage { name, shape: op.output, weights: op.weights.len() + op.bias.len(), work: op.work() });
    }
    out
}

pub fn plan(recipe: &Recipe, rate: f32, axes: &[String], classes: &[String]) -> Result<Planned, String> {
    let (input, stride) = recipe.input(rate, axes.len())?;
    let extractor = recipe.extractor(rate, axes.len())?;
    let goal = recipe.goal;
    let used = recipe.places(&extractor.names(axes));
    let groups = if goal == Goal::Normal { recipe.groups.max(1) } else { recipe.groups };
    let width = if used.is_empty() { extractor.channels } else { used.len() };
    let anomaly = (groups > 0).then(|| Anomaly {
        centres: vec![0.0; groups * width],
        reach: vec![1.0; groups],
        channels: extractor.channels,
        shapes: vec![0.0; if recipe.shaped { groups * triangle(width) } else { 0 }],
        used,
    });
    // The size does not depend on the numbers in the network, so untrained ones will do.
    let (net, stages) = if goal == Goal::Normal {
        let shape = (extractor.steps, extractor.channels);
        let weights = anomaly.as_ref().map_or(0, |a| a.centres.len() + a.shapes.len() + a.reach.len());
        let features = Stage { name: "Features".into(), shape, weights: 0, work: 0 };
        let watched = Stage { name: "Watched".into(), shape: (1, width), weights: 0, work: 0 };
        (Net8::none(), vec![features, watched, Stage { name: "Outline".into(), shape: (1, groups), weights, work: weights }])
    } else {
        let net = recipe.network(rate, axes.len(), classes.len())?.1;
        let some = Examples { features: vec![0.5; extractor.len()], classes: vec![0], values: Vec::new() };
        (Net8::new(&net, &some)?, stages(&net))
    };
    let classes = match goal {
        Goal::Kinds => classes.to_vec(),
        Goal::Normal => vec!["normal".to_string()],
        Goal::Number => vec!["value".to_string()],
    };
    let model = Model {
        name: String::new(),
        quiet: vec![false; classes.len()],
        classes,
        axes: axes.to_vec(),
        input,
        stride,
        block: recipe.block.clone(),
        scaler: Scaler { mean: vec![0.0; extractor.channels], scale: vec![1.0; extractor.channels] },
        net,
        anomaly,
        number: (goal == Goal::Number).then(|| Number { middle: 0.0, spread: 1.0, unit: String::new(), range: [0.0, 1.0] }),
        listening: recipe.listening.clone(),
    };
    Ok(Planned { cost: of(&model)?, stages, window: input.len, stride })
}
