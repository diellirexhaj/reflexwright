//! The sketches run on a pretend board: a few lines that behave like Arduino, compiled with the
//! compiler of this computer. This proves the logic, not the wiring.

use reflexwright_studio::build::{Trained, build};
use reflexwright_studio::data::Dataset;
use reflexwright_studio::device::{Lines, Packets};
use reflexwright_studio::examples;
use reflexwright_studio::export::sketch::{Kind, collect, fingerprint};
use reflexwright_studio::export::{Checks, File, Kit, Sensor, Target, Verdict};
use reflexwright_studio::recipe::{Goal, Recipe};
use reflexwright_studio::simulate::Scene;
use reflexwright_studio::verify::compiler;
use std::path::Path;
use std::sync::atomic::AtomicBool;

const ARDUINO: &str = r#"#pragma once
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef uint8_t byte;
#define A0 0
#define constrain(v, low, high) ((v) < (low) ? (low) : ((v) > (high) ? (high) : (v)))
static unsigned long now_us = 0;
static inline unsigned long micros() { return now_us += 50; }
static inline void delay(unsigned long ms) { now_us += ms * 1000; }
static inline int analogRead(int pin) { return 100 * (pin + 1); }
struct Port {
  void begin(unsigned long) {}
  void print(const char *t) { fputs(t, stdout); }
  void print(double v, int digits = 2) { printf("%.*f", digits, v); }
  void print(int v) { printf("%d", v); }
  void print(unsigned long v) { printf("%lu", v); }
  template <class T> void println(T v) { print(v); fputs("\r\n", stdout); }
  void println(double v, int digits) { print(v, digits); fputs("\r\n", stdout); }
  size_t write(const byte *b, size_t n) { return fwrite(b, 1, n, stdout); }
};
static Port Serial;
"#;

/// Every axis measures 1000, 2000, 3000 and so on. The first byte is the high one if BIG is 1.
const WIRE: &str = r#"#pragma once
struct Bus {
  int at = 0;
  void begin() {}
  void setClock(long) {}
  void beginTransmission(int) {}
  void write(byte) {}
  int endTransmission(bool = true) { return 0; }
  int requestFrom(int, int n) { at = 0; return n; }
  int read() {
    int value = 1000 * (at / 2 + 1), high = (at % 2 == 0) == (BIG == 1);
    at++;
    return high ? value >> 8 & 255 : value & 255;
  }
};
static Bus Wire;
"#;

const PDM: &str = r#"#pragma once
struct Microphone {
  void (*call)() = 0;
  int at = 0;
  void onReceive(void (*c)()) { call = c; }
  bool begin(int, int) { return true; }
  int read(void *to, int bytes) {
    for (int i = 0; i < bytes / 2; i++) ((short *)to)[i] = (short)(at++ % 30000);
    return bytes;
  }
};
static Microphone PDM;
#define TICK PDM.call()
"#;

const I2S: &str = r#"#pragma once
#define I2S_MODE_STD 0
#define I2S_DATA_BIT_WIDTH_32BIT 32
#define I2S_SLOT_MODE_MONO 1
#define pdPASS 1
struct I2SClass {
  int at = 0;
  void setPins(int, int, int, int) {}
  bool begin(int, int, int, int) { return true; }
  size_t readBytes(char *to, size_t bytes) {
    if (at >= 1024) throw 0;
    for (size_t i = 0; i < bytes / 4; i++) ((int32_t *)to)[i] = (at++ % 30000) << 14;
    return bytes;
  }
};
/* The task runs before `loop` instead of beside it, until the microphone has nothing more to give. */
static int xTaskCreate(void (*task)(void *), const char *, int, void *, int, void *) {
  try { task(0); } catch (int) {}
  return pdPASS;
}
#define TICK
"#;

const IMU: &str = r#"#pragma once
struct Motion {
  bool begin() { return true; }
  int readAcceleration(float &x, float &y, float &z) { x = 0.25f; y = 0.5f; z = 0.75f; return 1; }
};
static Motion IMU;
"#;

/// Compiles a sketch, runs `loop` some times and returns what it sends.
fn run(sketch: &str, more: &[File], loops: usize, big: bool) -> Vec<u8> {
    let folder = tempfile::tempdir().unwrap();
    let put = |name: &str, text: &str| std::fs::write(folder.path().join(Path::new(name).file_name().unwrap()), text).unwrap();
    for (name, text) in [
        ("Arduino.h", ARDUINO),
        ("Wire.h", WIRE),
        ("PDM.h", PDM),
        ("ESP_I2S.h", I2S),
        ("Arduino_BMI270_BMM150.h", IMU),
        ("Arduino_LSM9DS1.h", IMU),
        ("sketch.ino", sketch),
    ] {
        put(name, text);
    }
    more.iter().for_each(|f| put(&f.path, &f.text));
    let binary = if cfg!(windows) { "#include <fcntl.h>\n#include <io.h>\n" } else { "" };
    let mode = if cfg!(windows) { "  _setmode(_fileno(stdout), _O_BINARY);\n" } else { "" };
    put(
        "main.cpp",
        &format!(
            "{binary}#include \"Arduino.h\"\n#define BIG {}\n#include \"sketch.ino\"\n#ifndef TICK\n#define TICK\n#endif\nint main() {{\n{mode}  setup();\n  for (int i = 0; i < {loops}; i++) {{ TICK; loop(); }}\n  return 0;\n}}\n",
            big as u8
        ),
    );
    let (name, mut command) = compiler().unwrap();
    command.current_dir(folder.path());
    let library = folder.path().join("reflex.c").exists();
    if name == "Microsoft C" {
        command.args(["/nologo", "/O2", "/W3", "/WX", "/wd4244", "/wd4267", "/EHsc", "/I.", "/D_CRT_SECURE_NO_WARNINGS", "main.cpp"]);
        command.args(library.then_some("reflex.c")).arg("/Fe:run.exe");
    } else {
        command.args(["-O2", "-Wall", "-Wno-unused-function", "-Wno-unknown-pragmas", "-I.", "-o", "run.exe", "main.cpp"]);
        command.args(library.then_some("reflex.c")).arg("-lm");
    }
    let done = command.output().unwrap();
    assert!(done.status.success(), "{}{}\n{sketch}", String::from_utf8_lossy(&done.stdout), String::from_utf8_lossy(&done.stderr));
    let done = std::process::Command::new(folder.path().join("run.exe")).output().unwrap();
    assert!(done.status.success());
    done.stdout
}

fn train(scene: Scene, goal: Goal, data: &Dataset) -> Trained {
    let mut recipe = Recipe::suggest(scene.rate(), scene.axes().len());
    recipe.aim(goal);
    recipe.shaped = false;
    recipe.training.epochs = 6;
    build(data, &recipe, "board", &[], &AtomicBool::new(false), |_| {}).unwrap()
}

/// Both sketches with a model: one listens, one compares its answers.
fn with_a_model(scene: Scene, goal: Goal) {
    let data = examples::dataset(scene, 4, 5.0);
    let trained = train(scene, goal, &data);
    let model = &trained.model;
    let kit = Kit { model, sensor: None, checks: Some(Checks::new(model, &data).unwrap()) };
    let files = Target::Arduino.files(&kit).unwrap();
    let find = |end: &str| files.iter().find(|f| f.path.ends_with(end)).unwrap();
    let library: Vec<File> = files.iter().filter(|f| f.path.starts_with("src/") || f.path.ends_with("checks.h")).cloned().collect();
    let said = String::from_utf8(run(&find("SelfTest.ino").text, &library, 1, false)).unwrap();
    let result = said.lines().find_map(Verdict::read).unwrap_or_else(|| panic!("{said}"));
    assert_eq!((result.equal, &result.model), (result.count, &fingerprint(model)), "{said}");
    assert!(result.count >= 2 && result.micros > 0.0, "{said}");
    // It runs. What it says about invented readings does not matter.
    run(&find("Listen.ino").text, &library, 5000, false);

    // The same check in plain C.
    let files = Target::C.files(&kit).unwrap();
    let folder = tempfile::tempdir().unwrap();
    files.iter().for_each(|f| std::fs::write(folder.path().join(Path::new(&f.path).file_name().unwrap()), &f.text).unwrap());
    let (name, mut command) = compiler().unwrap();
    command.current_dir(folder.path());
    if name == "Microsoft C" {
        command.args(["/nologo", "/O2", "/W3", "/WX", "check.c", "reflex.c", "/Fe:run.exe"]);
    } else {
        command.args(["-std=c99", "-O2", "-Wall", "-Wno-unknown-pragmas", "-o", "run.exe", "check.c", "reflex.c", "-lm"]);
    }
    let done = command.output().unwrap();
    assert!(done.status.success(), "{}", String::from_utf8_lossy(&done.stdout));
    assert!(std::process::Command::new(folder.path().join("run.exe")).output().unwrap().status.success(), "every answer is equal");
}

#[test]
fn a_board_with_a_motion_sensor() {
    with_a_model(Scene::Wrist, Goal::Kinds);
}

#[test]
fn a_board_that_knows_only_what_is_normal() {
    with_a_model(Scene::Machine, Goal::Normal);
}

#[test]
fn a_board_that_predicts_a_number() {
    with_a_model(Scene::Pump, Goal::Number);
}

#[test]
fn a_board_with_a_microphone() {
    with_a_model(Scene::Room, Goal::Kinds);
}

#[test]
fn collected_readings_arrive_in_the_app() {
    let jobs: Vec<_> = Sensor::ALL
        .into_iter()
        .map(|sensor| {
            std::thread::spawn(move || {
                let axes = if sensor == Sensor::Mpu6050 { ["ax", "ay", "az", "gx", "gy", "gz"].map(String::from).into() } else { sensor.axes() };
                let kind = Kind { sensor, rate: sensor.rates().1, axes };
                let sent = run(&collect(&kind).text, &[], 4000, sensor == Sensor::Mpu6050);
                let (packets, rest) = Packets::default().push(&sent);
                let first: Vec<f32> = if packets.is_empty() {
                    let (rows, text) = Lines::default().push(&rest);
                    assert!(text.is_empty() && rows.len() > 20, "{sensor:?}: {text:?}");
                    rows[1].clone()
                } else {
                    assert!(rest.is_empty() && packets[0].rate == kind.rate && packets[0].axes == kind.axes.len(), "{sensor:?}");
                    packets[0].readings.clone()
                };
                (sensor, first)
            })
        })
        .collect();
    for (sensor, first) in jobs.into_iter().map(|j| j.join().unwrap()) {
        let near = |expected: &[f32]| {
            assert!(first.iter().zip(expected).all(|(a, b)| (a - b).abs() < 1e-3), "{sensor:?}: {:?} is not {expected:?}", &first[..first.len().min(6)]);
        };
        match sensor {
            Sensor::Bmi270 | Sensor::Lsm9ds1 => near(&[0.25, 0.5, 0.75]),
            // The fourth value of the chip is its temperature.
            Sensor::Mpu6050 => near(&[0.24414, 0.48828, 0.73242, 152.439, 182.927, 213.415]),
            Sensor::Adxl345 => near(&[3.90625, 7.8125, 11.71875]),
            Sensor::Lis3dh => near(&[0.125, 0.25, 0.375]),
            Sensor::Pdm | Sensor::I2s => assert_eq!(first[..3], [0.0, 1.0 / 32768.0, 2.0 / 32768.0]),
            Sensor::Analog => near(&[100.0]),
        }
    }
}
