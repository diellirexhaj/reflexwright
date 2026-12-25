//! Plays recordings: sound as it is, and fast vibration, which sounds like the machine it comes from.

use crate::data::{Recording, resample};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Slower readings than this have no tones that ears could hear.
const LEAST_RATE: f32 = 400.0;

/// Something that is being played. It stops when it is dropped.
pub struct Player {
    pub recording: u64,
    /// The part that is played, in readings.
    pub from: usize,
    pub to: usize,
    rate: f32,
    started: Instant,
    /// Frames that have been handed to the loudspeaker, and how many of them there are per second.
    done: Arc<AtomicUsize>,
    speed: Arc<AtomicUsize>,
    stop: Arc<AtomicBool>,
    broken: Arc<Mutex<Option<String>>>,
    mute: bool,
}

impl Drop for Player {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

/// One channel that fits the loudspeaker: the strongest axis, without its mean, and for vibration
/// as loud as possible.
fn track(r: &Recording, from: usize, to: usize) -> Vec<f32> {
    let axes = r.axes.len();
    let part = &r.samples[from * axes..to * axes];
    let mut best = (0.0, Vec::new());
    for a in 0..axes {
        let values: Vec<f32> = part.iter().skip(a).step_by(axes).copied().collect();
        let mean = values.iter().sum::<f32>() / values.len().max(1) as f32;
        let power: f32 = values.iter().map(|v| (v - mean) * (v - mean)).sum();
        if a == 0 || power > best.0 {
            best = (power, values.into_iter().map(|v| v - mean).collect());
        }
    }
    let mut out = best.1;
    let top = out.iter().fold(0.0f32, |a, v| a.max(v.abs()));
    let sound = r.rate >= 4000.0 && axes == 1;
    if top > 0.0 && (!sound || top > 1.0) {
        out.iter_mut().for_each(|v| *v *= 0.7 / top);
    }
    // A hard start or end is heard as a click.
    let edge = ((r.rate * 0.004) as usize).min(out.len() / 2).max(1);
    let n = out.len();
    for i in 0..edge.min(n) {
        let k = i as f32 / edge as f32;
        out[i] *= k;
        out[n - 1 - i] *= k;
    }
    out
}

impl Player {
    /// Plays a part of a recording. With `mute` only the time runs.
    pub fn new(r: &Recording, from: usize, to: usize, mute: bool) -> Result<Self, String> {
        if r.rate < LEAST_RATE {
            return Err(format!("{} readings per second are too slow to be heard. Sound and fast vibration can be played.", r.rate));
        }
        let to = to.min(r.len());
        if from + 2 > to {
            return Err("There is nothing to play.".into());
        }
        let out = Self {
            recording: r.id,
            from,
            to,
            rate: r.rate,
            started: Instant::now(),
            done: Arc::default(),
            speed: Arc::default(),
            stop: Arc::default(),
            broken: Arc::default(),
            mute,
        };
        if !mute {
            let (track, rate) = (track(r, from, to), r.rate);
            let (done, speed, stop, broken) = (out.done.clone(), out.speed.clone(), out.stop.clone(), out.broken.clone());
            std::thread::spawn(move || {
                if let Err(e) = speak(&track, rate, &done, &speed, &stop, &broken)
                    && let Ok(mut b) = broken.lock()
                {
                    *b = Some(e);
                }
            });
        }
        Ok(out)
    }

    /// The reading that is heard now.
    pub fn at(&self) -> usize {
        let seconds = match self.speed.load(Ordering::Relaxed) {
            _ if self.mute => self.started.elapsed().as_secs_f64(),
            0 => 0.0,
            speed => self.done.load(Ordering::Relaxed) as f64 / speed as f64,
        };
        self.from + (seconds * self.rate as f64) as usize
    }

    pub fn ended(&self) -> bool {
        self.at() >= self.to
    }

    /// Why there is no sound, if there is none.
    pub fn trouble(&self) -> Option<String> {
        self.broken.lock().ok()?.take()
    }
}

fn speak(track: &[f32], rate: f32, done: &Arc<AtomicUsize>, speed: &AtomicUsize, stop: &AtomicBool, broken: &Arc<Mutex<Option<String>>>) -> Result<(), String> {
    let device = cpal::default_host().default_output_device().ok_or("There is no loudspeaker.")?;
    let config = device.default_output_config().map_err(|e| format!("The loudspeaker cannot be used: {e}"))?;
    let channels = config.channels() as usize;
    let to = config.sample_rate() as f32;
    let track = Arc::new(resample(track, 1, rate, to));
    let len = track.len();
    let (own, count) = (track.clone(), done.clone());
    let mut at = 0;
    let mut next = move |n: usize, put: &mut dyn FnMut(usize, f32)| {
        for i in 0..n {
            put(i, own.get(at + i / channels).copied().unwrap_or(0.0));
        }
        at += n / channels;
        count.store(at, Ordering::Relaxed);
    };
    let seen = broken.clone();
    let failed = move |e: cpal::Error| {
        if let Ok(mut b) = seen.lock() {
            *b = Some(e.to_string());
        }
    };
    let settings = config.config();
    macro_rules! stream {
        ($kind:ty, $turn:expr) => {
            device.build_output_stream(
                settings,
                move |d: &mut [$kind], _: &_| next(d.len(), &mut |i, v| d[i] = $turn(v)),
                failed,
                None,
            )
        };
    }
    let stream = match config.sample_format() {
        cpal::SampleFormat::F32 => stream!(f32, |v: f32| v),
        cpal::SampleFormat::I16 => stream!(i16, |v: f32| (v * 32767.0) as i16),
        cpal::SampleFormat::I32 => stream!(i32, |v: f32| (v as f64 * 2147483647.0) as i32),
        other => return Err(format!("The loudspeaker wants {other}, which is not supported.")),
    }
    .map_err(|e| format!("The loudspeaker cannot be used: {e}"))?;
    stream.play().map_err(|e| format!("The loudspeaker does not start: {e}"))?;
    speed.store(to as usize, Ordering::Relaxed);
    // A little longer than the sound, because the last piece is still on its way.
    while !stop.load(Ordering::Relaxed) && done.load(Ordering::Relaxed) < len + to as usize / 5 {
        std::thread::sleep(Duration::from_millis(10));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn recording(rate: f32, samples: Vec<f32>, axes: usize) -> Recording {
        Recording {
            id: 3,
            name: "r".into(),
            rate,
            axes: vec!["a".into(); axes],
            samples: Arc::new(samples),
            spans: Vec::new(),
            test: false,
            off: false,
            group: String::new(),
            source: String::new(),
            made: 0,
        }
    }

    #[test]
    fn the_strongest_axis_is_heard() {
        let samples = (0..4000).flat_map(|i| [9.81, (i as f32 * 0.3).sin() * 5.0]).collect();
        let out = track(&recording(1600.0, samples, 2), 0, 4000);
        let top = out.iter().fold(0.0f32, |a, v| a.max(v.abs()));
        assert!((top - 0.7).abs() < 0.01 && out[0] == 0.0 && out[3999] == 0.0, "{top}");
        let quiet = track(&recording(16_000.0, [0.1, -0.1].repeat(500), 1), 0, 1000);
        assert_eq!(quiet[500], 0.1, "sound stays as loud as it was");
    }

    #[test]
    fn the_time_runs_with_the_part() {
        let r = recording(16_000.0, vec![0.0; 16_000], 1);
        let p = Player::new(&r, 1000, 2600, true).unwrap();
        assert!(!p.ended() && p.at() < 2600);
        std::thread::sleep(Duration::from_millis(130));
        assert!(p.ended());
        assert!(Player::new(&recording(100.0, vec![0.0; 100], 1), 0, 100, true).is_err());
        assert!(Player::new(&r, 50, 50, true).is_err());
    }
}
