//! Ready-made packages: what a tool chain expects, with an example that runs.

use super::sketch::{self, Checks, Kind, Sensor};
use super::{File, c, comment, rust};
use crate::build::{Trained, shorthand};
use crate::cost::{self, BOARDS};
use crate::model::Model;
use crate::recipe::Goal;
use std::fmt::Write as _;
use std::io::Write as _;
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    C,
    Arduino,
    EspIdf,
    Rust,
}

impl Target {
    pub const ALL: [Target; 4] = [Target::C, Target::Arduino, Target::EspIdf, Target::Rust];

    pub fn name(self) -> &'static str {
        match self {
            Target::C => "C99",
            Target::Arduino => "Arduino",
            Target::EspIdf => "ESP-IDF",
            Target::Rust => "Rust no_std",
        }
    }

    pub fn word(self) -> &'static str {
        match self {
            Target::C => "c",
            Target::Arduino => "arduino",
            Target::EspIdf => "espidf",
            Target::Rust => "rust",
        }
    }

    pub fn what(self) -> &'static str {
        match self {
            Target::C => "Two files for any C or C++ project",
            Target::Arduino => "A library with three sketches: collect data, listen, check itself",
            Target::EspIdf => "A component for ESP32 projects",
            Target::Rust => "A crate without std, unsafe or dependencies",
        }
    }

    pub fn files(self, kit: &Kit) -> Result<Vec<File>, String> {
        match self {
            Target::C => {
                let mut files = c::files(kit.model)?;
                if let Some(checks) = &kit.checks {
                    let tools = "#include <time.h>\n\n/* Put the clock of your chip here. */\n#define MICROS() ((unsigned long)(clock() * (1000000.0 / CLOCKS_PER_SEC)))\n";
                    files.extend(checks.plain(kit.model, "check", tools, "int main(void)", "    return equal == CHECKS ? 0 : 1;\n"));
                }
                Ok(files)
            }
            Target::Rust => rust::files(kit.model),
            Target::Arduino => arduino(kit),
            Target::EspIdf => esp_idf(kit),
        }
    }
}

/// Everything that an export is made of.
pub struct Kit<'a> {
    pub model: &'a Model,
    /// For the sketches. Without one, or if it does not fit, the usual one for this kind of data.
    pub sensor: Option<Sensor>,
    /// Without them there is no check for the board.
    pub checks: Option<Checks>,
}

/// Writes files into a folder, or into one archive if the path ends in `.zip`.
pub fn write(files: &[File], path: &Path) -> Result<(), String> {
    let failed = |e: &dyn std::fmt::Display| format!("Could not write {}: {e}", path.display());
    if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("zip")) {
        let file = std::fs::File::create(path).map_err(|e| failed(&e))?;
        let mut zip = zip::ZipWriter::new(file);
        for f in files {
            zip.start_file(f.path.as_str(), zip::write::SimpleFileOptions::default()).map_err(|e| failed(&e))?;
            zip.write_all(f.text.as_bytes()).map_err(|e| failed(&e))?;
        }
        zip.finish().map_err(|e| failed(&e))?;
        return Ok(());
    }
    for f in files {
        let to = path.join(&f.path);
        std::fs::create_dir_all(to.parent().unwrap_or(path)).map_err(|e| failed(&e))?;
        std::fs::write(&to, &f.text).map_err(|e| failed(&e))?;
    }
    Ok(())
}

fn arduino(kit: &Kit) -> Result<Vec<File>, String> {
    let m = kit.model;
    let kind = Kind::of(m, kit.sensor);
    let send = sketch::collect(&kind);
    let mut files = vec![
        File::new(
            "library.properties",
            format!(
                "name=Reflex\nversion={v}\nauthor=Made with Reflexwright\nmaintainer=You\nsentence={what}.\nparagraph=Runs on the chip, without a connection.\ncategory=Data Processing\nurl=https://github.com/diellirexhaj/reflexwright\narchitectures=*\nincludes=reflex.h\n",
                v = env!("CARGO_PKG_VERSION"),
                what = comment(&purpose(m)),
            ),
        ),
        sketch::listen(m, &kind),
        File::new("examples/Collect/Collect.ino", send.text),
    ];
    if let Some(checks) = &kit.checks {
        files.extend(checks.sketch(m));
    }
    files.extend(c::files(m)?.into_iter().map(|f| File::new(&format!("src/{}", f.path), f.text)));
    Ok(files)
}

fn esp_idf(kit: &Kit) -> Result<Vec<File>, String> {
    let m = kit.model;
    let mut files = vec![
        File::new("CMakeLists.txt", "idf_component_register(SRCS \"reflex.c\" INCLUDE_DIRS \"include\")\n"),
        File::new(
            "idf_component.yml",
            format!("version: \"{}\"\ndescription: Made with Reflexwright\ndependencies:\n  idf: \">=5.0\"\n", env!("CARGO_PKG_VERSION")),
        ),
        File::new(
            "README.md",
            format!(
                "# reflex\n\nPut this folder into `components/` of your project, then:\n\n```c\n#include \"reflex.h\"\n\nstatic reflex_answer answer;\nreflex_start();\n// {rate} times per second, with {axes}:\nif (reflex_push(reading, &answer) && {act}\n```\n",
                rate = m.input.rate,
                axes = m.axes.join(", "),
                act = match m.goal() {
                    Goal::Kinds => "answer.event)\n    ESP_LOGI(\"reflex\", \"%s\", reflex_name(answer.heard));",
                    Goal::Normal => "answer.event)\n    ESP_LOGI(\"reflex\", \"not normal: %f\", answer.unusual);",
                    Goal::Number => "answer.heard == 0)\n    ESP_LOGI(\"reflex\", \"%f\", answer.value);",
                }
            ),
        ),
    ];
    for f in c::files(m)? {
        let path = if f.path.ends_with(".h") { format!("include/{}", f.path) } else { f.path };
        files.push(File::new(&path, f.text));
    }
    if let Some(checks) = &kit.checks {
        let tools = "#include \"esp_timer.h\"\n#include \"freertos/FreeRTOS.h\"\n#include \"freertos/task.h\"\n\n#define MICROS() ((unsigned long)esp_timer_get_time())\n";
        files.extend(checks.plain(m, "examples/check/main", tools, "static void run(void)", ""));
        let last = files.len() - 2;
        files[last].text.push_str("\nvoid app_main(void)\n{\n    for (;;) {\n        run();\n        vTaskDelay(pdMS_TO_TICKS(3000));\n    }\n}\n");
        files.push(File::new("examples/check/main/CMakeLists.txt", "idf_component_register(SRCS \"check.c\" INCLUDE_DIRS \".\" REQUIRES reflex esp_timer)\n"));
        files.push(File::new(
            "examples/check/CMakeLists.txt",
            "cmake_minimum_required(VERSION 3.16)\nset(EXTRA_COMPONENT_DIRS \"../..\")\ninclude($ENV{IDF_PATH}/tools/cmake/project.cmake)\nproject(reflex_check)\n",
        ));
    }
    Ok(files)
}

/// What a model does, in one line.
pub fn purpose(m: &Model) -> String {
    match &m.number {
        Some(n) => format!("Predicts a number from {} to {}", n.write(n.range[0]), n.write(n.range[1])),
        None if m.goal() == Goal::Normal => "Knows what is normal and notices everything else".into(),
        None => format!("Recognises {}", m.classes.join(", ")),
    }
}

/// A page that says what the model can and cannot do.
pub fn report(t: &Trained, tested: Option<&crate::build::Scores>) -> Result<File, String> {
    let m = &t.model;
    let need = cost::of(m)?;
    let mut o = String::new();
    let _ = write!(
        o,
        "# {name}\n\nMade with Reflexwright {version}.\n\n| | |\n|---|---|\n| Purpose | {what} |\n| Data | {axes}, {rate} readings per second |\n| Window | {window:.0} ms, an answer every {every:.0} ms |\n| Network | {net}, {weights} weights |\n| Memory | {ram} bytes RAM, about {flash} bytes flash |\n",
        name = m.name,
        version = env!("CARGO_PKG_VERSION"),
        what = purpose(m),
        axes = m.axes.join(", "),
        rate = m.input.rate,
        window = m.input.len as f32 / m.input.rate * 1000.0,
        every = m.stride as f32 / m.input.rate * 1000.0,
        net = if m.goal() == Goal::Normal { "none".into() } else { shorthand(&t.recipe.layers) },
        weights = t.params.len(),
        ram = need.ram,
        flash = need.flash,
    );
    for (title, scores) in [("Recordings it never saw", tested), ("Held back during training", Some(&t.held))] {
        let Some(s) = scores else { continue };
        if let (Some(e), Some(n)) = (s.errors, &m.number) {
            let _ = write!(
                o,
                "\n## {title}\n\n| | |\n|---|---:|\n| Windows | {} |\n| Off by, on average | {} |\n| Root mean square error | {} |\n| Worst | {} |\n| Variation explained | {:.1} % |\n",
                e.count,
                n.write(e.mean),
                n.write(e.root),
                n.write(e.worst),
                e.explained * 100.0
            );
            continue;
        }
        if m.goal() == Goal::Normal {
            let _ = write!(o, "\n## {title}\n\n{:.1} % of {} normal windows were taken for normal.\n", s.accuracy() * 100.0, s.total());
            continue;
        }
        let _ = write!(o, "\n## {title}\n\nAccuracy {:.1} % on {} windows.\n\n| | {} | unsure |\n|---|", s.accuracy() * 100.0, s.total(), m.classes.join(" | "));
        o.push_str(&"---:|".repeat(m.classes.len() + 1));
        o.push('\n');
        for (c, row) in m.classes.iter().zip(&s.table) {
            let cells: Vec<String> = row.iter().map(|n| n.to_string()).collect();
            let _ = writeln!(o, "| **{c}** | {} |", cells.join(" | "));
        }
    }
    o.push_str("\n## Boards\n\nMemory is counted, the time is an estimate.\n\n| Board | One answer | RAM | Flash |\n|---|---:|---:|---:|\n");
    for b in &BOARDS {
        let _ = writeln!(
            o,
            "| {} | {:.1} ms | {:.1} % | {:.1} % |",
            b.name,
            b.time(&need),
            need.ram as f32 / (b.ram_kb * 1024) as f32 * 100.0,
            need.flash as f32 / (b.flash_kb * 1024) as f32 * 100.0
        );
    }
    Ok(File::new("REPORT.md", o))
}
