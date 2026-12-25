//! The panels.

mod columns;
mod deploy;
mod features;
mod frame;
mod inspector;
mod journal;
mod live;
pub mod map;
mod navigator;
mod numbers;
mod recording;
mod rehearsal;
mod sketch;
mod strip;
mod test;
pub mod training;
mod tuner;
pub mod watch;

pub use frame::mark;

/// How good a model is, in the measure of its goal.
fn result(model: &reflexwright_studio::model::Model, s: &reflexwright_studio::build::Scores) -> String {
    match (&model.number, s.errors) {
        (Some(n), Some(e)) => format!("\u{b1}{}", n.write(e.mean)),
        _ => percent(s.accuracy()),
    }
}

/// How a class did, for tables.
fn percent(v: f32) -> String {
    format!("{:.1} %", v * 100.0)
}
