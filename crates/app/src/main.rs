//! Reflexwright in a window.

// Without this, Windows opens a console next to the window.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
#![forbid(unsafe_code)]

use eframe::egui::{Context, IconData, Ui, ViewportBuilder};
use reflexwright_ui::{Desk, theme};
use std::path::PathBuf;
use std::process::ExitCode;

const HELP: &str = "\
Reflexwright teaches small chips to recognise motion and sound

reflexwright [project folder or files to import]

  --version    print the version
  --help       print this text

Projects are kept in Documents/Reflexwright. REFLEXWRIGHT_HOME names another folder.
The program \"reflex\" does the same without a window, for scripts.";

struct App(Desk);

impl eframe::App for App {
    fn logic(&mut self, ctx: &Context, _: &mut eframe::Frame) {
        self.0.tick(ctx);
    }

    fn ui(&mut self, ui: &mut Ui, _: &mut eframe::Frame) {
        self.0.show(ui);
    }
}

/// The sign of the app on a dark tile.
fn icon() -> IconData {
    let picture = reflexwright_ui::icon(128);
    IconData { width: picture.width as u32, height: picture.height as u32, rgba: picture.rgba }
}

fn main() -> ExitCode {
    let mut files: Vec<PathBuf> = Vec::new();
    for arg in std::env::args().skip(1) {
        match arg.as_str() {
            "--version" => {
                println!("reflexwright {}", env!("CARGO_PKG_VERSION"));
                return ExitCode::SUCCESS;
            }
            "--help" | "-h" => {
                println!("{HELP}");
                return ExitCode::SUCCESS;
            }
            other if other.starts_with("--") => {
                eprintln!("reflexwright does not know {other:?}.\n\n{HELP}");
                return ExitCode::from(2);
            }
            file => files.push(file.into()),
        }
    }
    let options = eframe::NativeOptions {
        viewport: ViewportBuilder::default()
            .with_title("Reflexwright")
            .with_app_id("io.github.diellirexhaj.reflexwright")
            .with_icon(icon())
            .with_inner_size([1480.0, 920.0])
            .with_min_inner_size([1060.0, 640.0]),
        centered: true,
        ..Default::default()
    };
    let ran = eframe::run_native(
        "Reflexwright",
        options,
        Box::new(move |cc| {
            theme::install(&cc.egui_ctx);
            let mut desk = Desk::new(reflexwright_app::home());
            match files.as_slice() {
                [] => {}
                [folder] if folder.is_dir() => desk.run(&format!("open {}", reflexwright_ui::command::quote(&folder.display().to_string()))),
                _ => desk.import(files),
            }
            Ok(Box::new(App(desk)))
        }),
    );
    match ran {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("The window could not be opened: {e}");
            ExitCode::FAILURE
        }
    }
}
