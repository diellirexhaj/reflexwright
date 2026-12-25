//! Reflexwright without a window: runs the same commands that can be typed in the app.

#![forbid(unsafe_code)]

use reflexwright_ui::Desk;
use reflexwright_ui::command::COMMANDS;
use reflexwright_ui::desk::Kind;
use std::io::{BufRead, Write};
use std::process::ExitCode;
use std::time::Duration;

const HELP: &str = "\
reflex runs the commands of Reflexwright without a window

  reflex \"open Wristband; train; verify; export arduino\"
  reflex < commands.txt

Several commands are separated by ; or by new lines. It ends with 1 as soon as one of them fails.";

/// Runs the lines and prints what is new in the journal. Says whether all went well.
fn go(desk: &mut Desk, ctx: &eframe::egui::Context, lines: &str) -> bool {
    let mut shown = desk.journal.len();
    desk.queue(lines);
    loop {
        desk.tick(ctx);
        for e in &desk.journal[shown.min(desk.journal.len())..] {
            let sign = match e.kind {
                Kind::Command => "> ",
                Kind::Bad => "!! ",
                _ => "   ",
            };
            println!("{sign}{}", e.text);
        }
        shown = desk.journal.len();
        let _ = std::io::stdout().flush();
        if desk.failed {
            return false;
        }
        if !desk.busy() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("--version") => {
            println!("reflex {}", env!("CARGO_PKG_VERSION"));
            return ExitCode::SUCCESS;
        }
        Some("--help" | "-h") => {
            println!("{HELP}\n");
            for (_, usage, what) in COMMANDS {
                println!("  {usage:<62} {what}");
            }
            return ExitCode::SUCCESS;
        }
        _ => {}
    }
    let ctx = eframe::egui::Context::default();
    let mut desk = Desk::new(reflexwright_app::home());
    desk.dialogs = false;
    let good = if args.is_empty() {
        std::io::stdin().lock().lines().map_while(Result::ok).all(|line| go(&mut desk, &ctx, &line))
    } else {
        go(&mut desk, &ctx, &args.join(" "))
    };
    if good { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}
