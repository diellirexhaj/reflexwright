//! Proof that the exported code gives the same answers: compile it, run it, compare every bit.

use crate::data::{Dataset, Recording};
use crate::export::{File, c, rust};
use crate::model::Model;
use crate::recipe::Goal;
use reflexwright_engine::listen::Heard;
use std::path::Path;
use std::process::Command;

#[derive(Clone, Debug, PartialEq)]
pub struct Proof {
    pub compiler: String,
    pub windows: usize,
    /// Answers whose shares are equal in every bit.
    pub equal: usize,
    /// Largest difference between two shares.
    pub worst: f32,
    /// Answers from the readings fed in one by one, and how many of them are equal.
    pub streamed: (usize, usize),
}

impl Proof {
    pub fn holds(&self) -> bool {
        self.equal == self.windows && self.streamed.0 == self.streamed.1
    }
}

const MAIN: &str = r#"#include "reflex.h"
#include <stdio.h>
#include <stdlib.h>

/* The three kinds of models have different answers. */
#if defined REFLEX_NUMBER
#define FIRST a.raw
#define MEAN a.value
#elif defined REFLEX_NORMAL
static const float one = 1.0f;
#define FIRST one
#define MEAN one
#else
#define FIRST a.shares
#define MEAN one
static const float one = 1.0f;
#endif

/* Reads whole windows and then a stream, writes the answers. */
int main(int argc, char **argv)
{
    static float window[REFLEX_WINDOW * REFLEX_AXES];
    reflex_answer a;
    int32_t counts[2], i;
    float reading[REFLEX_AXES];
    FILE *in, *out;
    if (argc != 3 || !(in = fopen(argv[1], "rb")) || !(out = fopen(argv[2], "wb")))
        return 2;
    if (fread(counts, 4, 2, in) != 2)
        return 3;
    for (i = 0; i < counts[0]; i++) {
        if (fread(window, sizeof window, 1, in) != 1)
            return 4;
        reflex_window(window, &a);
        fwrite(&FIRST, sizeof(float), REFLEX_CLASSES, out);
        fwrite(&a.unusual, sizeof(float), 1, out);
    }
    reflex_start();
    for (i = 0; i < counts[1]; i++) {
        if (fread(reading, sizeof reading, 1, in) != 1)
            return 5;
        if (reflex_push(reading, &a)) {
            float heard = (float)a.heard, event = (float)a.event;
            fwrite(&FIRST, sizeof(float), REFLEX_CLASSES, out);
            fwrite(&a.unusual, sizeof(float), 1, out);
            fwrite(&heard, sizeof(float), 1, out);
            fwrite(&event, sizeof(float), 1, out);
            fwrite(&MEAN, sizeof(float), 1, out);
        }
    }
    fclose(in);
    return fclose(out) ? 6 : 0;
}
"#;

/// Without this, a console flashes up for every compiler that a window starts.
fn hidden(command: &mut Command) -> &mut Command {
    #[cfg(windows)]
    std::os::windows::process::CommandExt::creation_flags(command, 0x0800_0000);
    command
}

/// The C compiler of this computer, if there is one.
pub fn compiler() -> Option<(String, Command)> {
    if cfg!(windows)
        && let Some(tool) = cc::windows_registry::find_tool("x86_64-pc-windows-msvc", "cl.exe")
    {
        return Some(("Microsoft C".into(), tool.to_command()));
    }
    ["cc", "gcc", "clang"].into_iter().find_map(|name| {
        let found = hidden(&mut Command::new(name)).arg("--version").output().ok()?.status.success();
        found.then(|| (name.to_string(), Command::new(name)))
    })
}

fn compile(folder: &Path) -> Result<String, String> {
    let (name, mut command) =
        compiler().ok_or("There is no C compiler on this computer, so the export cannot be tried out here.")?;
    command.current_dir(folder);
    if name == "Microsoft C" {
        command.args(["/nologo", "/O2", "/W3", "/WX", "/D_CRT_SECURE_NO_WARNINGS", "main.c", "reflex.c", "/Fe:run.exe"]);
    } else {
        command.args(["-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-Wno-unknown-pragmas", "-o", "run.exe", "main.c", "reflex.c", "-lm"]);
    }
    let done = hidden(&mut command).output().map_err(|e| format!("{name} could not be started: {e}"))?;
    if !done.status.success() {
        let text = String::from_utf8_lossy(&done.stdout).into_owned() + &String::from_utf8_lossy(&done.stderr);
        return Err(format!("{name} does not accept the exported code:\n{text}"));
    }
    Ok(name)
}

/// The same program around the exported Rust code.
const MAIN_RS: &str = r#"use reflex::{AXES, CLASSES, Heard, Reflex, WINDOW};

static REFLEX: std::sync::Mutex<Reflex> = std::sync::Mutex::new(Reflex::new());

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let bytes = std::fs::read(&args[1]).unwrap();
    let count = |i: usize| i32::from_le_bytes(bytes[4 * i..][..4].try_into().unwrap()) as usize;
    let numbers: Vec<f32> = bytes[8..].chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
    let (windows, stream) = numbers.split_at(count(0) * WINDOW * AXES);
    assert_eq!(stream.len(), count(1) * AXES);
    let mut out: Vec<f32> = Vec::with_capacity(CLASSES * count(0));
    let mut reflex = REFLEX.lock().unwrap();
    for w in windows.chunks_exact(WINDOW * AXES) {
        let a = reflex.window(w.try_into().unwrap());
        out.extend(FIRST);
        out.push(a.unusual);
    }
    *reflex = Reflex::new();
    for r in stream.chunks_exact(AXES) {
        if let Some(a) = reflex.push(r.try_into().unwrap()) {
            out.extend(FIRST);
            let heard = match a.heard {
                Heard::Unsure => -1.0,
                Heard::Unusual => -2.0,
                Heard::Class(c) => c as f32,
            };
            out.extend([a.unusual, heard, a.event as u8 as f32, MEAN]);
        }
    }
    std::fs::write(&args[2], out.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
}
"#;

fn compile_rust(folder: &Path) -> Result<String, String> {
    let run = |args: &[&str]| {
        let done = hidden(&mut Command::new("rustc"))
            .current_dir(folder)
            .args(["--edition=2024", "-O", "-Dwarnings"])
            .args(args)
            .output()
            .map_err(|_| "There is no Rust compiler on this computer.".to_string())?;
        if done.status.success() {
            Ok(())
        } else {
            Err(format!("Rust does not accept the exported code:\n{}", String::from_utf8_lossy(&done.stderr)))
        }
    };
    run(&["--crate-type=lib", "--crate-name=reflex", "src/lib.rs", "-o", "libreflex.rlib"])?;
    run(&["main.rs", "--extern", "reflex=libreflex.rlib", "-o", "run.exe"])?;
    Ok("Rust".into())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Language {
    C,
    Rust,
}

/// Compares the exported code with the app, on whole windows and on a stream of readings.
/// `folder` has to exist and is where the files go.
pub fn prove(
    language: Language,
    model: &Model,
    windows: &[Vec<f32>],
    stream: &[f32],
    folder: &Path,
) -> Result<Proof, String> {
    let io = |e: std::io::Error| format!("The files for the check could not be written: {e}");
    let mut files = match language {
        Language::C => c::files(model)?,
        Language::Rust => rust::files(model)?,
    };
    files.push(match language {
        Language::C => File { path: "main.c".into(), text: MAIN.into() },
        Language::Rust => {
            let (first, mean) = match model.goal() {
                Goal::Kinds => ("a.shares", "1.0"),
                Goal::Normal => ("[1.0]", "1.0"),
                Goal::Number => ("[a.raw]", "a.value"),
            };
            File { path: "main.rs".into(), text: MAIN_RS.replace("FIRST", first).replace("MEAN", mean) }
        }
    });
    for file in files {
        let path = folder.join(&file.path);
        std::fs::create_dir_all(path.parent().unwrap_or(folder)).map_err(io)?;
        std::fs::write(path, &file.text).map_err(io)?;
    }
    let axes = model.input.axes;
    let readings = stream.len() / axes;
    let mut input = Vec::new();
    input.extend((windows.len() as i32).to_le_bytes());
    input.extend((readings as i32).to_le_bytes());
    for v in windows.iter().flatten().chain(&stream[..readings * axes]) {
        input.extend(v.to_le_bytes());
    }
    std::fs::write(folder.join("in.bin"), input).map_err(io)?;
    let compiler = match language {
        Language::C => compile(folder)?,
        Language::Rust => compile_rust(folder)?,
    };
    let ran = hidden(&mut Command::new(folder.join("run.exe")))
        .current_dir(folder)
        .args(["in.bin", "out.bin"])
        .status()
        .map_err(|e| format!("The compiled export could not be started: {e}"))?;
    if !ran.success() {
        return Err(format!("The compiled export stopped with {ran}."));
    }
    let out: Vec<f32> = std::fs::read(folder.join("out.bin"))
        .map_err(io)?
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();

    let n = model.classes.len();
    let mut runner = model.runner()?;
    let (mut equal, mut worst) = (0, 0.0f32);
    let mut same = |theirs: &[f32], window: &[f32]| {
        let ours = runner.answer(window);
        let mut all = true;
        for (a, b) in ours.shares.iter().chain([&ours.unusual]).zip(theirs) {
            all &= a.to_bits() == b.to_bits();
            worst = worst.max((a - b).abs());
        }
        all
    };
    let (whole, streamed) = out.split_at((windows.len() * (n + 1)).min(out.len()));
    if whole.len() < windows.len() * (n + 1) {
        return Err("The compiled export gave too few answers.".into());
    }
    for (theirs, window) in whole.chunks_exact(n + 1).zip(windows) {
        equal += same(theirs, window) as usize;
    }
    let mut stream_equal = 0;
    let mut listener = model.listener(&model.listening);
    let expected = if readings < model.input.len { 0 } else { (readings - model.input.len) / model.stride + 1 };
    let answers = streamed.len() / (n + 4);
    for (k, theirs) in streamed.chunks_exact(n + 4).enumerate() {
        let from = k * model.stride * axes;
        let equal = same(&theirs[..n + 1], &stream[from..][..model.input.len * axes]);
        let (heard, event) = listener.push(&theirs[..n], theirs[n]);
        let heard = match heard {
            Heard::Unsure => -1.0,
            Heard::Unusual => -2.0,
            Heard::Class(c) => c as f32,
        };
        let mean = if model.number.is_some() { listener.mean[0] } else { 1.0 };
        let equal = equal && theirs[n + 3].to_bits() == mean.to_bits();
        stream_equal += (equal && theirs[n + 1] == heard && (theirs[n + 2] == 1.0) == event) as usize;
    }
    if answers != expected {
        return Err(format!("The stream should give {expected} answers, but the export gave {answers}."));
    }
    Ok(Proof { compiler, windows: windows.len(), equal, worst, streamed: (expected, stream_equal) })
}

/// Tries both languages with recordings of the project, in a folder that is removed afterwards.
pub fn check(model: &Model, data: &Dataset) -> Vec<(Language, Result<Proof, String>)> {
    let (len, axes) = (model.input.len, model.input.axes);
    let usable = |r: &&Recording| !r.off && r.axes.len() == axes && r.len() >= len;
    let mut windows = Vec::new();
    let mut stream = Vec::new();
    for r in data.recordings.iter().filter(usable) {
        for k in 0..4 {
            let start = (r.len() - len) * k / 3;
            windows.push(r.samples[start * axes..][..len * axes].to_vec());
        }
        if stream.len() < 12 * len * axes {
            stream.extend_from_slice(&r.samples[..(3 * len).min(r.len()) * axes]);
        }
    }
    windows.truncate(120);
    std::thread::scope(|s| {
        let jobs = [Language::C, Language::Rust].map(|language| {
            let (windows, stream) = (&windows, &stream);
            let job = s.spawn(move || {
                let folder = std::env::temp_dir().join(format!("reflexwright-{}-{language:?}", std::process::id()));
                std::fs::create_dir_all(&folder).map_err(|e| format!("No folder for the check: {e}"))?;
                let proof = prove(language, model, windows, stream, &folder);
                // Only leftovers in the temporary folder, so it does not matter if this fails.
                let _ = std::fs::remove_dir_all(&folder);
                proof
            });
            (language, job)
        });
        jobs.map(|(language, job)| (language, job.join().unwrap_or_else(|_| Err("The check crashed.".into())))).into()
    })
}
