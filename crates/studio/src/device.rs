//! Where readings come from: a serial port, a microphone, or a sensor that does not exist.

use crate::import::SOUND_RATE;
use crate::simulate::{Scene, Simulator};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use std::io::Read;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Clone, Debug, PartialEq)]
pub enum Source {
    Simulated(Scene),
    /// With a speed of 0 it finds out by itself which one the board uses.
    Serial { port: String, baud: u32 },
    Microphone(String),
    /// The window itself: how fast the mouse moves.
    Mouse,
}

impl Source {
    pub fn name(&self) -> String {
        match self {
            Source::Simulated(s) => format!("{} (simulated)", s.name()),
            Source::Serial { port, baud: 0 } => port.clone(),
            Source::Serial { port, baud } => format!("{port} at {baud}"),
            Source::Microphone(name) => name.clone(),
            Source::Mouse => "Mouse".into(),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    /// The kind of data is known now: readings per second and the names of the axes.
    Ready { rate: f32, axes: Vec<String> },
    Readings(Vec<f32>),
    /// A line that the device sent and that contains no readings.
    Text(String),
    /// The device is gone.
    Ended(String),
}

/// A connection that runs in the background until it is dropped.
pub struct Connection {
    pub source: Source,
    pub events: Receiver<Event>,
    stop: Arc<AtomicBool>,
    /// What the simulated sensor is doing.
    pub class: Arc<AtomicUsize>,
}

impl Drop for Connection {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

pub fn ports() -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = serialport::available_ports()
        .unwrap_or_default()
        .into_iter()
        .map(|p| {
            let what = match p.port_type {
                serialport::SerialPortType::UsbPort(u) => u.product.or(u.manufacturer).unwrap_or_else(|| "USB".into()),
                serialport::SerialPortType::BluetoothPort => "Bluetooth".into(),
                _ => String::new(),
            };
            (p.port_name, what)
        })
        .collect();
    out.sort();
    out
}

pub fn microphones() -> Vec<String> {
    let host = cpal::default_host();
    let first = host.default_input_device().and_then(|d| d.description().ok()).map(|d| d.name().to_string());
    let mut out: Vec<String> = first.into_iter().collect();
    if let Ok(devices) = host.input_devices() {
        for name in devices.filter_map(|d| d.description().ok()).map(|d| d.name().to_string()) {
            if !out.contains(&name) {
                out.push(name);
            }
        }
    }
    out
}

pub fn connect(source: Source) -> Connection {
    let (send, events) = channel();
    let stop = Arc::new(AtomicBool::new(false));
    let class = Arc::new(AtomicUsize::new(0));
    let (s, st, c) = (source.clone(), stop.clone(), class.clone());
    let run = move || {
        let end = match s {
            Source::Simulated(scene) => simulated(scene, &send, &st, &c),
            Source::Serial { port, baud } => serial(&port, baud, &send, &st),
            Source::Microphone(name) => microphone(&name, &send, &st),
            Source::Mouse => Ok(()),
        };
        if let Err(e) = end {
            let _ = send.send(Event::Ended(e));
        }
    };
    if source != Source::Mouse {
        std::thread::spawn(run);
    }
    Connection { source, events, stop, class }
}

fn simulated(scene: Scene, send: &Sender<Event>, stop: &AtomicBool, class: &AtomicUsize) -> Result<(), String> {
    let seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |d| d.as_nanos() as u64);
    let mut sensor = Simulator::new(scene, class.load(Ordering::Relaxed), seed);
    let _ = send.send(Event::Ready { rate: scene.rate(), axes: scene.axes() });
    let (start, mut done) = (Instant::now(), 0usize);
    while !stop.load(Ordering::Relaxed) {
        std::thread::sleep(Duration::from_millis(15));
        let now = class.load(Ordering::Relaxed);
        if now != sensor.class() {
            sensor.switch(now);
        }
        let due = (start.elapsed().as_secs_f32() * scene.rate()) as usize;
        let mut out = Vec::new();
        // After the computer slept there is no point in catching up.
        let missing = (due - done).min(scene.rate() as usize);
        sensor.read(missing, &mut out);
        done = due;
        if send.send(Event::Readings(out)).is_err() {
            break;
        }
    }
    Ok(())
}

/// Reads lines like `0.12,9.81,-0.3`, as Edge Impulse's data forwarder and the serial plotter of
/// Arduino use them, also with names: `x:0.12,y:9.81`.
#[derive(Default)]
pub struct Lines {
    rest: Vec<u8>,
    /// Lines in a row with the same number of values, before the format is certain.
    seen: Vec<Vec<f32>>,
    names: Vec<String>,
    columns: usize,
}

impl Lines {
    /// Takes bytes, gives the values of every whole line and the lines that contain something else.
    pub fn push(&mut self, bytes: &[u8]) -> (Vec<Vec<f32>>, Vec<String>) {
        let (mut rows, mut text) = (Vec::new(), Vec::new());
        self.rest.extend(bytes);
        while let Some(end) = self.rest.iter().position(|b| *b == b'\n') {
            let line: Vec<u8> = self.rest.drain(..=end).collect();
            let line = String::from_utf8_lossy(&line).trim().to_string();
            if line.is_empty() {
                continue;
            }
            match Self::values(&line) {
                Some((names, row)) => {
                    if self.columns != row.len() {
                        self.columns = row.len();
                        self.names = names;
                    }
                    rows.push(row);
                }
                None => text.push(line),
            }
        }
        // A device that never ends a line must not fill the memory.
        if self.rest.len() > 1 << 16 {
            self.rest.clear();
        }
        (rows, text)
    }

    fn values(line: &str) -> Option<(Vec<String>, Vec<f32>)> {
        let mut out = (Vec::new(), Vec::new());
        for (i, cell) in line.split([',', ';', '\t', ' ']).map(str::trim).filter(|c| !c.is_empty()).enumerate() {
            let (name, value) = match cell.split_once([':', '=']) {
                Some((name, value)) => (name.trim().to_string(), value.trim()),
                None => (format!("axis {}", i + 1), cell),
            };
            out.0.push(name);
            out.1.push(value.parse::<f32>().ok().filter(|v| v.is_finite())?);
        }
        (!out.1.is_empty()).then_some(out)
    }
}

/// Readings from a sketch that sends packets, because text would be too slow.
#[derive(Clone, Debug, PartialEq)]
pub struct Packet {
    pub rate: f32,
    pub axes: usize,
    pub readings: Vec<f32>,
}

/// Finds the packets between other bytes: `A5 5A`, kind, axes, rate, number of readings, the
/// readings, and the sum of their bytes.
#[derive(Default)]
pub struct Packets {
    rest: Vec<u8>,
}

impl Packets {
    /// Takes bytes. Returns whole packets, and everything that does not belong to one.
    pub fn push(&mut self, bytes: &[u8]) -> (Vec<Packet>, Vec<u8>) {
        self.rest.extend(bytes);
        let (mut out, mut other, mut at) = (Vec::new(), Vec::new(), 0);
        while at < self.rest.len() {
            let b = &self.rest[at..];
            if b[0] != 0xA5 || b.get(1).is_some_and(|m| *m != 0x5A) {
                other.push(b[0]);
                at += 1;
                continue;
            }
            if b.len() < 10 {
                break;
            }
            let (kind, axes) = (b[2], b[3] as usize);
            let rate = f32::from_le_bytes([b[4], b[5], b[6], b[7]]);
            let size = u16::from_le_bytes([b[8], b[9]]) as usize * axes * if kind == 1 { 2 } else { 4 };
            if !matches!(kind, 1 | 2) || axes == 0 || !(0.01..=200_000.0).contains(&rate) || size > 1 << 14 {
                other.push(b[0]);
                at += 1;
                continue;
            }
            let Some(body) = b.get(10..12 + size) else { break };
            let (body, sum) = body.split_at(size);
            if body.iter().fold(0u16, |a, v| a.wrapping_add(*v as u16)).to_le_bytes() != *sum {
                other.push(b[0]);
                at += 1;
                continue;
            }
            let readings: Vec<f32> = match kind {
                1 => body.as_chunks::<2>().0.iter().map(|b| i16::from_le_bytes(*b) as f32 / 32768.0).collect(),
                _ => body.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect(),
            };
            if readings.iter().all(|v| v.is_finite()) {
                out.push(Packet { rate, axes, readings });
            }
            at += 12 + size;
        }
        self.rest.drain(..at);
        (out, other)
    }
}

/// Speeds that boards use, the usual ones first.
const SPEEDS: [u32; 7] = [115_200, 921_600, 9600, 460_800, 230_400, 57_600, 1_000_000];

/// Whether this looks like what arrives at the wrong speed.
fn garbled(bytes: &[u8]) -> bool {
    let odd = bytes.iter().filter(|b| !matches!(b, b'\r' | b'\n' | b'\t' | b' '..=b'~')).count();
    odd * 5 > bytes.len()
}

/// How long to listen before the rate is certain.
const MEASURE: Duration = Duration::from_millis(1500);

fn serial(name: &str, baud: u32, send: &Sender<Event>, stop: &AtomicBool) -> Result<(), String> {
    let mut speed = 0;
    let first_speed = if baud == 0 { SPEEDS[0] } else { baud };
    let mut port = serialport::new(name, first_speed).timeout(Duration::from_millis(50)).open().map_err(|e| {
        format!("{name} could not be opened: {e}. Another program, like the serial monitor of Arduino, may be using it.")
    })?;
    // Many boards only start to send when somebody says that they are listening.
    let _ = port.write_data_terminal_ready(true);
    let (mut packets, mut lines) = (Packets::default(), Lines::default());
    let mut buffer = [0u8; 8192];
    let mut first: Option<Instant> = None;
    let (mut ready, mut size) = (false, 1.0);
    let started = Instant::now();
    let mut warned = false;
    // What could not be understood since the last change of the speed.
    let mut strange: Vec<u8> = Vec::new();
    while !stop.load(Ordering::Relaxed) {
        let n = match port.read(&mut buffer) {
            Ok(n) => n,
            Err(e) if e.kind() == std::io::ErrorKind::TimedOut => 0,
            Err(e) => return Err(format!("{name} is gone: {e}")),
        };
        let (found, other) = packets.push(&buffer[..n]);
        if !found.is_empty() {
            if !ready {
                ready = true;
                let p = &found[0];
                let axes = if p.axes == 1 && p.rate >= 4000.0 { vec!["sound".into()] } else { names(p.axes) };
                let _ = send.send(Event::Ready { rate: p.rate, axes });
            }
            let readings: Vec<f32> = found.into_iter().flat_map(|p| p.readings).collect();
            if send.send(Event::Readings(readings)).is_err() {
                break;
            }
            // From a board that sends packets, everything else is only text.
            for line in lines.push(&other).1 {
                let _ = send.send(Event::Text(line));
            }
            continue;
        }
        if baud == 0 && !ready {
            strange.extend(&other);
            if strange.len() >= 200 {
                if garbled(&strange[strange.len() - 200..]) {
                    speed = (speed + 1) % SPEEDS.len();
                    port.set_baud_rate(SPEEDS[speed]).map_err(|e| format!("{name} does not change its speed: {e}"))?;
                    let _ = port.clear(serialport::ClearBuffer::Input);
                    (packets, lines, first) = (Packets::default(), Lines::default(), None);
                    strange.clear();
                    continue;
                }
                strange.drain(..100);
            }
        }
        let (rows, text) = lines.push(&other);
        for line in text.into_iter().filter(|l| !garbled(l.as_bytes())) {
            // A board that checks itself has something to say, but no readings.
            warned |= line.starts_with("reflex ");
            let _ = send.send(Event::Text(line));
        }
        if !ready {
            // The first line is usually cut in half, and the first moments come in a burst.
            if first.is_none() && !rows.is_empty() {
                first = Some(Instant::now());
                continue;
            }
            lines.seen.extend(rows);
            let columns = lines.columns;
            lines.seen.retain(|r| r.len() == columns);
            if let Some(first) = first.filter(|f| f.elapsed() >= MEASURE && lines.seen.len() >= 5) {
                let rate = lines.seen.len() as f32 / first.elapsed().as_secs_f32();
                ready = true;
                let _ = send.send(Event::Ready { rate: tidy(rate), axes: lines.names.clone() });
                let readings: Vec<f32> = lines.seen.drain(..).flatten().collect();
                // Sound comes from most microphones in whole numbers of 16 bits.
                if columns == 1 && rate >= 4000.0 && readings.iter().any(|v| v.abs() > 1.5) {
                    size = 1.0 / 32768.0;
                }
                let _ = send.send(Event::Readings(readings.into_iter().map(|v| v * size).collect()));
            } else if !warned && started.elapsed() > Duration::from_secs(6) && lines.seen.is_empty() {
                warned = true;
                let _ = send.send(Event::Text(format!(
                    "{name} is open, but sends no numbers. Is the sketch for sending data on the board? Device, Sketch for a board writes one."
                )));
            }
            continue;
        }
        let columns = lines.columns;
        let readings: Vec<f32> = rows.into_iter().filter(|r| r.len() == columns).flatten().map(|v| v * size).collect();
        if !readings.is_empty() && send.send(Event::Readings(readings)).is_err() {
            break;
        }
    }
    Ok(())
}

fn names(axes: usize) -> Vec<String> {
    match axes {
        3 => ["x", "y", "z"].map(String::from).into(),
        n => (1..=n).map(|i| format!("axis {i}")).collect(),
    }
}

/// A measured rate is never exact. Close to a usual one, that is what was meant.
fn tidy(rate: f32) -> f32 {
    let usual = [
        10.0, 12.5, 20.0, 25.0, 26.0, 50.0, 52.0, 62.5, 100.0, 104.0, 119.0, 125.0, 200.0, 208.0, 250.0, 400.0, 416.0, 500.0,
        800.0, 833.0, 1000.0, 1600.0, 2000.0, 8000.0, 16_000.0,
    ];
    usual
        .into_iter()
        .filter(|u| (rate / u - 1.0).abs() < 0.02)
        .min_by(|a, b| (rate - a).abs().total_cmp(&(rate - b).abs()))
        .unwrap_or(rate)
}

/// Changes the rate of a running stream.
pub struct Converter {
    ratio: f64,
    kernel: f64,
    at: f64,
    past: Vec<f32>,
}

impl Converter {
    pub fn new(from: f32, to: f32) -> Self {
        let ratio = from as f64 / to as f64;
        let kernel = 12.0 * ratio.max(1.0);
        // Silence before the first reading, just long enough for the filter.
        let before = kernel.ceil();
        Self { ratio, kernel, at: before, past: vec![0.0; before as usize] }
    }

    pub fn run(&mut self, input: &[f32]) -> Vec<f32> {
        self.past.extend(input);
        let mut out = Vec::new();
        let cutoff = (1.0 / self.ratio).min(1.0);
        while self.at + self.kernel < self.past.len() as f64 {
            let (a, b) = ((self.at - self.kernel).ceil().max(0.0) as usize, (self.at + self.kernel) as usize);
            let (mut sum, mut total) = (0.0f64, 0.0f64);
            for k in a..=b {
                let d = k as f64 - self.at;
                let x = std::f64::consts::PI * d * cutoff;
                let sinc = if x.abs() < 1e-9 { 1.0 } else { x.sin() / x };
                let w = sinc * (0.5 + 0.5 * (std::f64::consts::PI * d / self.kernel).cos());
                sum += w * self.past[k] as f64;
                total += w;
            }
            out.push((sum / total) as f32);
            self.at += self.ratio;
        }
        let old = (self.at - self.kernel).max(0.0) as usize;
        let old = old.min(self.past.len());
        self.past.drain(..old);
        self.at -= old as f64;
        out
    }
}

fn microphone(name: &str, send: &Sender<Event>, stop: &AtomicBool) -> Result<(), String> {
    let host = cpal::default_host();
    let is = |d: &cpal::Device| d.description().is_ok_and(|d| d.name() == name);
    let device = host
        .default_input_device()
        .filter(is)
        .or_else(|| host.input_devices().ok()?.find(is))
        .ok_or_else(|| format!("The microphone \"{name}\" is not there."))?;
    let config = device.default_input_config().map_err(|e| format!("\"{name}\" cannot be used: {e}"))?;
    let channels = config.channels() as usize;
    let rate = config.sample_rate() as f32;
    let _ = send.send(Event::Ready { rate: SOUND_RATE, axes: vec!["sound".into()] });
    let mut converter = Converter::new(rate, SOUND_RATE);
    let out = send.clone();
    let mut take = move |samples: &mut dyn Iterator<Item = f32>| {
        let mut mono = Vec::new();
        let mut sum = (0.0, 0);
        for v in samples {
            sum = (sum.0 + v, sum.1 + 1);
            if sum.1 == channels {
                mono.push(sum.0 / channels as f32);
                sum = (0.0, 0);
            }
        }
        let ready = converter.run(&mono);
        if !ready.is_empty() {
            let _ = out.send(Event::Readings(ready));
        }
    };
    let broken = Arc::new(Mutex::new(None));
    let seen = broken.clone();
    let failed = move |e: cpal::Error| {
        if let Ok(mut b) = seen.lock() {
            *b = Some(e.to_string());
        }
    };
    let settings = config.config();
    let stream = match config.sample_format() {
        cpal::SampleFormat::F32 => device.build_input_stream(settings, move |d: &[f32], _: &_| take(&mut d.iter().copied()), failed, None),
        cpal::SampleFormat::I16 => {
            device.build_input_stream(settings, move |d: &[i16], _: &_| take(&mut d.iter().map(|v| *v as f32 / 32768.0)), failed, None)
        }
        cpal::SampleFormat::I32 => {
            device.build_input_stream(settings, move |d: &[i32], _: &_| take(&mut d.iter().map(|v| *v as f32 / 2147483648.0)), failed, None)
        }
        other => return Err(format!("\"{name}\" delivers {other}, which is not supported.")),
    }
    .map_err(|e| format!("\"{name}\" cannot be used: {e}"))?;
    stream.play().map_err(|e| format!("\"{name}\" does not start: {e}"))?;
    while !stop.load(Ordering::Relaxed) {
        std::thread::sleep(Duration::from_millis(50));
        if let Some(e) = broken.lock().ok().and_then(|mut b| b.take()) {
            return Err(format!("\"{name}\" stopped: {e}"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lines_of_every_kind() {
        let mut l = Lines::default();
        let (rows, text) = l.push(b"hello world\r\n1.0,2,-3e1\r\n4\t5\t6\nx:7,y:8,z:9\n10,1");
        assert_eq!(rows, [[1.0, 2.0, -30.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]);
        assert_eq!(text, ["hello world"]);
        assert_eq!(l.push(b"1,12\n").0, [[10.0, 11.0, 12.0]]);
        assert!(l.push(b"nan,1\n").0.is_empty());
    }

    #[test]
    fn packets_are_found_between_text_and_noise() {
        let mut one = vec![0xA5, 0x5A, 1, 1];
        one.extend(16_000f32.to_le_bytes());
        one.extend(3u16.to_le_bytes());
        // The marks may also appear inside of the readings.
        let body = [0xA5, 0x5A, 0x00, 0x40, 0x00, 0x80];
        one.extend(body);
        one.extend(body.iter().map(|b| *b as u16).sum::<u16>().to_le_bytes());
        let mut broken = one.clone();
        broken[11] ^= 1;
        let all: Vec<u8> = [&b"start\n"[..], &one, &broken, &one, b"end\n"].concat();
        for size in [1, 7, 1000] {
            let mut p = Packets::default();
            let (mut found, mut other) = (Vec::new(), Vec::new());
            for part in all.chunks(size) {
                let (f, o) = p.push(part);
                found.extend(f);
                other.extend(o);
            }
            assert_eq!(found.len(), 2, "in pieces of {size}");
            assert_eq!(found[0].readings, [0x5AA5 as f32 / 32768.0, 0.5, -1.0]);
            assert!(other.starts_with(b"start\n") && other.ends_with(b"end\n"));
        }
    }

    #[test]
    fn the_wrong_speed_is_noticed() {
        assert!(!garbled(b"x:0.1200,y:9.8100,z:-0.3000\r\nx:0.1300"));
        assert!(garbled(&[0x80, 0xf8, 0x00, 0x78, 0xff, 0x41, 0x80, 0x00]));
    }

    #[test]
    fn measured_rates_become_usual_ones() {
        assert_eq!(tidy(99.1), 100.0);
        assert_eq!(tidy(103.8), 104.0);
        assert_eq!(tidy(71.0), 71.0);
    }

    #[test]
    fn a_stream_changes_its_rate_without_seams() {
        let input: Vec<f32> = (0..48_000).map(|i| (std::f32::consts::TAU * 440.0 * i as f32 / 48_000.0).sin()).collect();
        for to in [16_000.0, 44_100.0] {
            let mut c = Converter::new(48_000.0, to);
            let out: Vec<f32> = input.chunks(441).flat_map(|b| c.run(b)).collect();
            assert!((out.len() as f32 - to).abs() < 40.0, "{}", out.len());
            for (i, v) in out.iter().enumerate().skip(100) {
                let expected = (std::f32::consts::TAU * 440.0 * i as f32 / to).sin();
                assert!((v - expected).abs() < 0.01, "{i}: {v} {expected}");
            }
        }
    }

    #[test]
    fn a_simulated_sensor_delivers_in_real_time() {
        let c = connect(Source::Simulated(Scene::Wrist));
        assert!(matches!(c.events.recv().unwrap(), Event::Ready { rate: 100.0, .. }));
        let (start, mut readings) = (Instant::now(), 0);
        while start.elapsed() < Duration::from_millis(500) {
            if let Ok(Event::Readings(r)) = c.events.recv_timeout(Duration::from_millis(100)) {
                readings += r.len() / 3;
            }
        }
        assert!((35..70).contains(&readings), "{readings}");
    }
}
