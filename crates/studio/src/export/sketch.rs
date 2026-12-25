//! Sketches for boards. The one that collects data, the one that listens and the one that checks
//! itself read the sensor with the same lines, so that the model sees on the chip what it saw in
//! training.

use super::{File, comment, quoted, table};
use crate::data::{Dataset, Recording};
use crate::model::Model;
use crate::recipe::Goal;
use serde::{Deserialize, Serialize};
use std::fmt::Write as _;

/// A sensor that a sketch can read.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Sensor {
    /// Nano 33 BLE Sense Rev2
    Bmi270,
    /// Nano 33 BLE Sense, first revision
    Lsm9ds1,
    Mpu6050,
    Adxl345,
    Lis3dh,
    /// Digital microphone of the Nano boards
    Pdm,
    /// Digital microphone on an ESP32
    I2s,
    Analog,
}

impl Sensor {
    pub const ALL: [Sensor; 8] =
        [Sensor::Bmi270, Sensor::Lsm9ds1, Sensor::Mpu6050, Sensor::Adxl345, Sensor::Lis3dh, Sensor::Pdm, Sensor::I2s, Sensor::Analog];

    pub fn word(self) -> &'static str {
        match self {
            Sensor::Bmi270 => "bmi270",
            Sensor::Lsm9ds1 => "lsm9ds1",
            Sensor::Mpu6050 => "mpu6050",
            Sensor::Adxl345 => "adxl345",
            Sensor::Lis3dh => "lis3dh",
            Sensor::Pdm => "pdm",
            Sensor::I2s => "i2s",
            Sensor::Analog => "analog",
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Sensor::Bmi270 => "Motion, Nano 33 BLE Sense Rev2",
            Sensor::Lsm9ds1 => "Motion, Nano 33 BLE Sense",
            Sensor::Mpu6050 => "MPU-6050, any board",
            Sensor::Adxl345 => "ADXL345, any board",
            Sensor::Lis3dh => "LIS3DH, any board",
            Sensor::Pdm => "Microphone of a Nano board",
            Sensor::I2s => "I2S microphone, ESP32",
            Sensor::Analog => "Analog pins, or your own",
        }
    }

    /// What has to be installed or connected.
    pub fn needs(self) -> &'static str {
        match self {
            Sensor::Bmi270 => "Install the library Arduino_BMI270_BMM150",
            Sensor::Lsm9ds1 => "Install the library Arduino_LSM9DS1",
            Sensor::Mpu6050 | Sensor::Adxl345 | Sensor::Lis3dh => "Connect SDA, SCL, 3.3 V and GND. No library is needed",
            Sensor::Pdm => "Nano 33 BLE Sense or Nano RP2040 Connect. PDM comes with the board",
            Sensor::I2s => "ESP32 boards 3.0 or newer. Write your pins at the top of the sketch",
            Sensor::Analog => "Up to six pins from A0 on, or put your own sensor in",
        }
    }

    pub fn is_sound(self) -> bool {
        matches!(self, Sensor::Pdm | Sensor::I2s)
    }

    /// Readings per second that suit it, and the most it can do.
    pub fn rates(self) -> (f32, f32) {
        match self {
            Sensor::Bmi270 => (100.0, 100.0),
            Sensor::Lsm9ds1 => (119.0, 119.0),
            Sensor::Mpu6050 => (100.0, 1000.0),
            Sensor::Adxl345 => (100.0, 800.0),
            Sensor::Lis3dh => (100.0, 1344.0),
            Sensor::Pdm | Sensor::I2s => (16_000.0, 16_000.0),
            Sensor::Analog => (100.0, 1000.0),
        }
    }

    pub fn axes(self) -> Vec<String> {
        match self {
            Sensor::Pdm | Sensor::I2s => vec!["sound".into()],
            Sensor::Analog => vec!["a0".into()],
            _ => ["x", "y", "z"].map(String::from).into(),
        }
    }

    /// Whether it can deliver this kind of data.
    pub fn fits(self, rate: f32, axes: usize) -> bool {
        match self {
            Sensor::Pdm | Sensor::I2s => axes == 1 && rate >= 4000.0,
            Sensor::Mpu6050 => matches!(axes, 3 | 6) && rate <= 1001.0,
            Sensor::Analog => rate < 4000.0,
            s => axes == 3 && rate <= s.rates().1 * 1.02,
        }
    }

    /// The first one that fits.
    pub fn suggest(rate: f32, axes: usize) -> Self {
        Self::ALL.into_iter().find(|s| s.fits(rate, axes)).unwrap_or(Sensor::Analog)
    }
}

/// What a sketch reads.
#[derive(Clone, Debug, PartialEq)]
pub struct Kind {
    pub sensor: Sensor,
    pub rate: f32,
    pub axes: Vec<String>,
}

impl Kind {
    pub fn of(m: &Model, sensor: Option<Sensor>) -> Self {
        let sensor = sensor.filter(|s| s.fits(m.input.rate, m.input.axes)).unwrap_or(Sensor::suggest(m.input.rate, m.input.axes));
        Self { sensor, rate: m.input.rate, axes: m.axes.clone() }
    }

    /// More than this does not fit through a serial line as text.
    fn fast(&self) -> bool {
        self.rate * self.axes.len() as f32 * 9.0 > 8000.0
    }

    pub fn baud(&self) -> u32 {
        if self.fast() { 921_600 } else { 115_200 }
    }
}

/// The lines that start the sensor and read it: `start_sensor`, and `read_sensor` or `read_sound`.
fn reading(k: &Kind) -> String {
    let n = k.axes.len();
    let rate = k.rate.round();
    let ring = |fill: &str| {
        format!(
            r#"// The microphone fills this ring in the background, so that nothing is lost while the chip is busy.
const unsigned RING = 4096;
static short ring[RING];
static volatile unsigned written = 0;
static unsigned taken = 0, lost = 0;

{fill}
// Takes what has arrived, at most `most` samples.
int read_sound(short *out, unsigned most) {{
  unsigned waiting = written - taken;
  if (waiting > RING) {{
    lost += waiting - RING;
    taken += waiting - RING;
    waiting = RING;
  }}
  if (waiting > most) waiting = most;
  for (unsigned i = 0; i < waiting; i++) out[i] = ring[(taken + i) % RING];
  taken += waiting;
  return waiting;
}}
"#
        )
    };
    let wire = |address: &str, start: &str, first: &str, count: usize, order: [usize; 2], scale: &str| {
        format!(
            r#"#include <Wire.h>

const byte ADDRESS = {address};

void write_register(byte name, byte value) {{
  Wire.beginTransmission(ADDRESS);
  Wire.write(name);
  Wire.write(value);
  Wire.endTransmission();
}}

bool start_sensor() {{
  Wire.begin();
  Wire.setClock(400000);
  Wire.beginTransmission(ADDRESS);
  if (Wire.endTransmission() != 0) return false;
{start}  return true;
}}

void read_sensor(float *reading) {{
  byte raw[{count}];
  Wire.beginTransmission(ADDRESS);
  Wire.write({first});
  Wire.endTransmission(false);
  Wire.requestFrom((int)ADDRESS, (int)sizeof raw);
  for (unsigned i = 0; i < sizeof raw; i++) raw[i] = Wire.read();
{scale}}}
"#,
            scale = scale.replace("HIGH", &order[0].to_string()).replace("LOW", &order[1].to_string()),
        )
    };
    match k.sensor {
        Sensor::Bmi270 | Sensor::Lsm9ds1 => format!(
            r#"#include <{library}.h>

bool start_sensor() {{
  return IMU.begin();
}}

// In g. The sensor measures {most} times per second.
void read_sensor(float *reading) {{
  IMU.readAcceleration(reading[0], reading[1], reading[2]);
}}
"#,
            library = if k.sensor == Sensor::Bmi270 { "Arduino_BMI270_BMM150" } else { "Arduino_LSM9DS1" },
            most = k.sensor.rates().1,
        ),
        Sensor::Mpu6050 => {
            // Acceleration, two bytes of temperature, rotation.
            let mut scale = String::from("  for (int a = 0; a < 3; a++)\n    reading[a] = (int16_t)(raw[2 * a + HIGH] << 8 | raw[2 * a + LOW]) / 4096.0f; // g\n");
            if n == 6 {
                scale += "  for (int a = 0; a < 3; a++)\n    reading[3 + a] = (int16_t)(raw[8 + 2 * a + HIGH] << 8 | raw[8 + 2 * a + LOW]) / 32.8f; // degrees per second\n";
            }
            let start = "  write_register(0x6B, 0x01); // wake up\n  write_register(0x1A, 0x01); // filter at 184 Hz\n  write_register(0x1B, 0x10); // up to 1000 degrees per second\n  write_register(0x1C, 0x10); // up to 8 g\n";
            wire("0x68", start, "0x3B", if n == 6 { 14 } else { 6 }, [0, 1], &scale)
        }
        Sensor::Adxl345 => {
            let speed = if k.rate > 200.0 { ("0x0D", 800) } else { ("0x0B", 200) };
            let start = format!(
                "  write_register(0x31, 0x0B); // up to 16 g, full resolution\n  write_register(0x2C, {}); // {} measurements per second\n  write_register(0x2D, 0x08); // start\n",
                speed.0, speed.1
            );
            wire("0x53", &start, "0x32", 6, [1, 0], "  for (int a = 0; a < 3; a++)\n    reading[a] = (int16_t)(raw[2 * a + HIGH] << 8 | raw[2 * a + LOW]) / 256.0f; // g\n")
        }
        Sensor::Lis3dh => {
            let speed = if k.rate > 400.0 { ("0x97", 1344) } else { ("0x77", 400) };
            let start = format!(
                "  write_register(0x20, {}); // {} measurements per second, all axes\n  write_register(0x23, 0x98); // up to 4 g, high resolution\n",
                speed.0, speed.1
            );
            wire("0x18", &start, "0x28 | 0x80", 6, [1, 0], "  for (int a = 0; a < 3; a++)\n    reading[a] = (int16_t)(raw[2 * a + HIGH] << 8 | raw[2 * a + LOW]) / 8000.0f; // g\n")
        }
        Sensor::Pdm => format!(
            "#include <PDM.h>\n\n{}",
            ring(&format!(
                r#"void on_sound() {{
  static short part[256];
  int n = PDM.read(part, sizeof part) / 2;
  for (int i = 0; i < n; i++) ring[(written + i) % RING] = part[i];
  written += n;
}}

bool start_sensor() {{
  PDM.onReceive(on_sound);
  return PDM.begin(1, {rate});
}}
"#
            ))
        ),
        Sensor::I2s => format!(
            "#include <ESP_I2S.h>\n\n// The pins of your microphone.\nconst int PIN_SCK = 14, PIN_WS = 15, PIN_SD = 32;\nstatic I2SClass sound;\n\n{}",
            ring(&format!(
                r#"// Runs beside `loop`.
void hear(void *) {{
  static int32_t part[256];
  for (;;) {{
    int n = sound.readBytes((char *)part, sizeof part) / 4;
    for (int i = 0; i < n; i++) ring[(written + i) % RING] = constrain(part[i] >> 14, -32768, 32767);
    written += n;
  }}
}}

bool start_sensor() {{
  sound.setPins(PIN_SCK, PIN_WS, -1, PIN_SD);
  if (!sound.begin(I2S_MODE_STD, {rate}, I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_MONO)) return false;
  return xTaskCreate(hear, "hear", 4096, NULL, 5, NULL) == pdPASS;
}}
"#
            ))
        ),
        Sensor::Analog => format!(
            r#"bool start_sensor() {{
  return true;
}}

// Put your sensor here: {n} values per reading ({axes}).
void read_sensor(float *reading) {{
  for (int i = 0; i < {n}; i++)
    reading[i] = analogRead(A0 + i);
}}
"#,
            axes = comment(&k.axes.join(", "))
        ),
    }
}

fn setup(k: &Kind, more: &str) -> String {
    format!(
        "void setup() {{\n  Serial.begin({baud});\n  if (!start_sensor()) {{\n    while (true) {{\n      Serial.println(\"The sensor does not answer.\");\n      delay(1000);\n    }}\n  }}\n{more}}}\n",
        baud = k.baud()
    )
}

/// `loop` for a sensor that is asked again and again, with `each` for every reading.
fn paced(k: &Kind, each: &str) -> String {
    format!(
        r#"void loop() {{
  static unsigned long next = micros();
  if ((long)(micros() - next) < 0) return;
  next += {every}; // {rate} readings per second
  float reading[{axes}];
  read_sensor(reading);
{each}}}
"#,
        every = (1e6 / k.rate).round(),
        rate = k.rate,
        axes = k.axes.len(),
    )
}

/// Sends the readings of the sensor to the app. It needs no model.
pub fn collect(k: &Kind) -> File {
    let packet = |kind: &str, what: &str| {
        format!(
            r#"
// Text would be too slow for this much. A packet has two marks, says what is in it, and ends with a sum.
void send_packet(const {what} *readings, uint16_t count) {{
  byte head[10] = {{0xA5, 0x5A, {kind}, {axes}}};
  float rate = {rate};
  uint16_t bytes = count * {axes} * sizeof({what}), sum = 0;
  memcpy(head + 4, &rate, 4);
  memcpy(head + 8, &count, 2);
  for (uint16_t i = 0; i < bytes; i++) sum += ((const byte *)readings)[i];
  Serial.write(head, sizeof head);
  Serial.write((const byte *)readings, bytes);
  Serial.write((const byte *)&sum, 2);
}}
"#,
            axes = k.axes.len(),
            rate = super::c::float(&k.rate),
        )
    };
    let body = if k.sensor.is_sound() {
        packet("1", "short") + "\nvoid loop() {\n  static short part[256];\n  int n = read_sound(part, 256);\n  if (n > 0) send_packet(part, n);\n}\n"
    } else if k.fast() {
        packet("2", "float") + "\n"
            + &paced(k, &format!("  static float part[32 * {n}];\n  static int have = 0;\n  memcpy(part + have * {n}, reading, sizeof reading);\n  if (++have == 32) {{\n    send_packet(part, have);\n    have = 0;\n  }}\n", n = k.axes.len()))
    } else {
        let lines: String = k
            .axes
            .iter()
            .enumerate()
            .map(|(i, a)| {
                let name: String = a.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect();
                let comma = if i > 0 { "," } else { "" };
                let end = if i + 1 == k.axes.len() { "println" } else { "print" };
                format!("  Serial.print(\"{comma}{name}:\");\n  Serial.{end}(reading[{i}], 4);\n")
            })
            .collect();
        format!("\n{}", paced(k, &lines))
    };
    let text = format!(
        "// Sends readings to Reflexwright, to record training data.\n// {needs}.\n// Then in Reflexwright: Device, and the port of this board.\n{sensor}\n{setup}{body}",
        needs = k.sensor.needs(),
        sensor = reading(k),
        setup = setup(k, ""),
    );
    File::new("Collect/Collect.ino", text)
}

/// Says what the model hears.
pub fn listen(m: &Model, k: &Kind) -> File {
    let act = match m.goal() {
        Goal::Kinds => "answer.event)\n      Serial.println(reflex_name(answer.heard));",
        Goal::Normal => "answer.event)\n      Serial.println(answer.unusual); // not normal any more",
        Goal::Number => "answer.heard == 0)\n      Serial.println(answer.value);",
    };
    let push = |reading: &str| format!("static reflex_answer answer;\n    if (reflex_push({reading}, &answer) && {act}\n");
    let body = if k.sensor.is_sound() {
        format!(
            r#"void loop() {{
  static short part[256];
  int n = read_sound(part, 256);
  for (int i = 0; i < n; i++) {{
    float reading = part[i] / 32768.0f;
    {push}  }}
  if (lost > 0) {{
    Serial.println("The chip is too slow, sound was lost. Use a smaller network or answer less often.");
    lost = 0;
  }}
}}
"#,
            push = push("&reading")
        )
    } else {
        let every = (1e6 / k.rate).round();
        let late = format!(
            "  {{\n    {push}  }}\n  // While it calculates, readings wait. If it never catches up, the answers are wrong.\n  if ((long)(micros() - next) > {}) {{\n    Serial.println(\"The chip is too slow for this many readings. Use a smaller network or answer less often.\");\n    next = micros();\n  }}\n",
            (every * 20.0).max(m.stride as f32 * every * 0.5) as u64,
            push = push("reading")
        );
        paced(k, &late)
    };
    let text = format!(
        "// Says on the serial monitor what the model hears.\n// {needs}.\n#include <reflex.h>\n{sensor}\n{setup}\n{body}",
        needs = k.sensor.needs(),
        sensor = reading(k),
        setup = setup(k, "  reflex_start();\n"),
    );
    File::new("examples/Listen/Listen.ino", text)
}

/// Windows of real recordings with the answers that the app gives.
pub struct Checks {
    sound: bool,
    goal: Goal,
    windows: Vec<Vec<f32>>,
    answers: Vec<Vec<f32>>,
    name: String,
}

/// A number for a model. Two that answer differently have different ones.
pub fn fingerprint(m: &Model) -> String {
    let bytes = serde_json::to_vec(&(&m.net, &m.scaler, &m.anomaly, &m.number, &m.block, m.input.len, m.stride)).unwrap_or_default();
    let hash = bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ *b as u64).wrapping_mul(0x100_0000_01b3));
    format!("{:08x}", hash >> 32)
}

impl Checks {
    /// Takes a few windows of every label, as many as fit into a small flash.
    pub fn new(m: &Model, data: &Dataset) -> Result<Self, String> {
        let sound = m.input.axes == 1 && m.input.rate >= 4000.0;
        let size = m.input.len * m.input.axes;
        let most = ((96 << 10) / (size * if sound { 2 } else { 4 })).clamp(2, 10);
        let usable = |r: &&Recording| !r.off && r.axes.len() == m.input.axes && r.len() >= m.input.len && (r.rate / m.input.rate - 1.0).abs() < 0.03;
        // A model for one class or one number is checked with everything there is.
        let labels: Vec<String> = if m.goal() == Goal::Kinds { m.classes.clone() } else { data.labels().into_keys().collect() };
        let mut own: Vec<Vec<(usize, usize)>> = vec![Vec::new(); labels.len()];
        for (i, r) in data.recordings.iter().enumerate().filter(|(_, r)| usable(r)) {
            for s in &r.spans {
                if let Some(c) = labels.iter().position(|c| *c == s.label) {
                    own[c].push((i, s.from.min(r.len() - m.input.len)));
                }
            }
        }
        // In turns, and the test recordings first.
        own.iter_mut().for_each(|o| o.sort_by_key(|(i, _)| !data.recordings[*i].test));
        let longest = own.iter().map(|o| o.len()).max().unwrap_or(0);
        let picks: Vec<(usize, usize)> = (0..longest).flat_map(|k| own.iter().filter_map(move |o| o.get(k).copied())).take(most).collect();
        let mut runner = m.runner()?;
        let mut out = Self { sound, goal: m.goal(), windows: Vec::new(), answers: Vec::new(), name: fingerprint(m) };
        for (i, from) in picks {
            let mut w = vec![0.0; size];
            data.recordings[i].copy(from as isize, &mut w);
            if sound {
                w.iter_mut().for_each(|v| *v = (*v * 32768.0).round().clamp(-32768.0, 32767.0) / 32768.0);
            }
            let a = runner.answer(&w);
            out.answers.push(a.shares.into_iter().chain([a.unusual]).collect());
            out.windows.push(w);
        }
        Ok(out)
    }

    /// Number of windows.
    pub fn count(&self) -> usize {
        self.windows.len()
    }

    /// The windows as numbers in the code.
    fn header(&self, m: &Model) -> File {
        let mut o = format!(
            "/* Windows of your own recordings, with the answers that Reflexwright gives for them. */\n#ifndef CHECKS_H\n#define CHECKS_H\n#include <stdint.h>\n\n#define CHECKS {}\n#define CHECK_MODEL {}\n\n",
            self.windows.len(),
            quoted(&self.name)
        );
        let size = m.input.len * m.input.axes;
        if self.sound {
            let _ = writeln!(o, "static const int16_t check_windows[CHECKS][{size}] = {{");
        } else {
            let _ = writeln!(o, "static const float check_windows[CHECKS][{size}] = {{");
        }
        for w in &self.windows {
            let values = if self.sound { table(w, |v| ((v * 32768.0) as i32).to_string()) } else { table(w, super::c::float) };
            let _ = writeln!(o, "{{\n{values}\n}},");
        }
        let _ = writeln!(o, "}};\n\n/* How sure it is of every class, and how unusual the window is. */\nstatic const float check_answers[CHECKS][{}] = {{", m.classes.len() + 1);
        for a in &self.answers {
            let _ = writeln!(o, "{{\n{}\n}},", table(a, super::c::float));
        }
        o.push_str("};\n#endif\n");
        File::new("checks.h", o)
    }

    /// The calculation, the same for every tool chain. `MICROS()` has to be the time.
    fn code(&self) -> String {
        format!(
            r#"/* Feeds one window into the model, reading by reading, and compares the answer.
 * Returns the largest difference, and how long one answer takes when it goes on listening. */
static float check(int which, unsigned long *time)
{{
    static reflex_answer answer;
    float worst = 0.0f, d;
    long k;
    int a, ready = 0;
    reflex_start();
    for (k = 0; k < REFLEX_WINDOW + REFLEX_STRIDE; k++) {{
        float reading[REFLEX_AXES];
        unsigned long from;
        for (a = 0; a < REFLEX_AXES; a++)
            reading[a] = check_windows[which][k % REFLEX_WINDOW * REFLEX_AXES + a]{scale};
        from = MICROS();
        ready = reflex_push(reading, &answer);
        *time = (k < REFLEX_WINDOW ? 0 : *time) + (MICROS() - from);
        if (k + 1 == REFLEX_WINDOW) {{
            if (!ready)
                return 1.0f;
            for (a = 0; a <= REFLEX_CLASSES; a++) {{
                d = (a < REFLEX_CLASSES ? {first} : answer.unusual) - check_answers[which][a];
                if (d < 0.0f)
                    d = -d;
                if (!(d <= worst))
                    worst = d;
            }}
        }}
    }}
    return worst;
}}
"#,
            scale = if self.sound { " / 32768.0f" } else { "" },
            first = match self.goal {
                Goal::Kinds => "answer.shares[a]",
                Goal::Normal => "1.0f",
                Goal::Number => "answer.raw",
            },
        )
    }

    /// The check as a sketch.
    pub fn sketch(&self, m: &Model) -> Vec<File> {
        let text = format!(
            r#"// Checks on the board itself that the model answers exactly like in Reflexwright, and measures
// how long it takes. Leave the board connected: Reflexwright reads the result by itself.
#include <reflex.h>
#include "checks.h"
#define MICROS() micros()

{code}
void setup() {{
  Serial.begin(115200);
}}

void loop() {{
  int equal = 0;
  unsigned long time = 0, longest = 0;
  for (int i = 0; i < CHECKS; i++) {{
    float worst = check(i, &time);
    if (time > longest) longest = time;
    equal += worst == 0.0f;
    Serial.print("reflex check ");
    Serial.print(i + 1);
    Serial.print(worst == 0.0f ? " equal " : " differs ");
    Serial.print(worst, 7);
    Serial.print(" ");
    Serial.println(time);
  }}
  Serial.print("reflex result " CHECK_MODEL " ");
  Serial.print(equal);
  Serial.print(" ");
  Serial.print(CHECKS);
  Serial.print(" ");
  Serial.println(longest);
  delay(3000);
}}
"#,
            code = self.code()
        );
        let mut header = self.header(m);
        header.path = "examples/SelfTest/checks.h".into();
        vec![File::new("examples/SelfTest/SelfTest.ino", text), header]
    }

    /// The check in plain C. `tools` brings the time, `head` and `tail` surround it.
    pub fn plain(&self, m: &Model, folder: &str, tools: &str, head: &str, tail: &str) -> Vec<File> {
        let text = format!(
            r#"/* Checks on the chip itself that the model answers exactly like in Reflexwright, and measures
 * how long it takes. If its output reaches a serial port, Reflexwright reads the result by itself. */
#include "reflex.h"
#include "checks.h"
#include <stdio.h>
{tools}
{code}
{head}
{{
    int i, equal = 0;
    unsigned long time = 0, longest = 0;
    for (i = 0; i < CHECKS; i++) {{
        float worst = check(i, &time);
        if (time > longest)
            longest = time;
        equal += worst == 0.0f;
        printf("reflex check %d %s %.7f %lu\n", i + 1, worst == 0.0f ? "equal" : "differs", (double)worst, time);
    }}
    printf("reflex result " CHECK_MODEL " %d %d %lu\n", equal, CHECKS, longest);
{tail}}}
"#,
            code = self.code()
        );
        let mut header = self.header(m);
        header.path = format!("{folder}/checks.h");
        vec![File::new(&format!("{folder}/check.c"), text), header]
    }
}

/// What a board says about its own check: model, equal answers, all answers, microseconds.
#[derive(Clone, Debug, PartialEq)]
pub struct Verdict {
    pub model: String,
    pub equal: usize,
    pub count: usize,
    pub micros: f32,
}

impl Verdict {
    pub fn read(line: &str) -> Option<Self> {
        let mut words = line.trim().strip_prefix("reflex result ")?.split(' ');
        let model = words.next()?.to_string();
        let mut number = || words.next()?.parse::<usize>().ok();
        Some(Self { model, equal: number()?, count: number()?, micros: number()? as f32 })
    }
}
