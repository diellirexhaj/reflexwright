//! How it feels to use the model: whole recordings run through it like on the chip, and what
//! counts is not single windows but whether it reacts once, in time, and only when it should.

use crate::data::{Dataset, Recording, Span};
use crate::model::{Answer, Model, Runner};
use rayon::prelude::*;
use reflexwright_engine::listen::{Heard, Listening};
use reflexwright_engine::rng::Rng;
use std::sync::Arc;

/// All answers for one recording, as the chip would give them.
#[derive(Clone, Debug)]
pub struct Take {
    pub recording: usize,
    pub answers: Vec<Answer>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Outcome {
    /// Labelled stretches in which it heard the right thing. If they follow each other faster than
    /// a window is long, it hears them as one, so this does not count how often something started.
    pub found: usize,
    pub missed: usize,
    /// Events that should not have happened.
    pub wrong: usize,
    /// Events for something that was already heard in the same stretch.
    pub again: usize,
    /// Length of everything that was played.
    pub seconds: f32,
    /// Mean time from the start of a stretch to its event, where a new one started.
    pub delay: f32,
}

impl Outcome {
    pub fn found_share(&self) -> f32 {
        self.found as f32 / (self.found + self.missed).max(1) as f32
    }

    pub fn wrong_per_hour(&self) -> f32 {
        self.wrong as f32 / self.seconds.max(1.0) * 3600.0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Right,
    Wrong,
    Again,
    Missed,
}

/// Something that was heard, or should have been.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Happening {
    pub recording: usize,
    /// Reading at which it was heard, or at which the missed stretch begins.
    pub at: usize,
    pub class: usize,
    pub kind: Kind,
}

/// One answer for every stride of a recording.
pub fn play(samples: &[f32], model: &Model) -> Result<Vec<Answer>, String> {
    Runner::new(model)?;
    let (len, step) = (model.input.len * model.input.axes, model.stride * model.input.axes);
    if samples.len() < len {
        return Ok(Vec::new());
    }
    let count = (samples.len() - len) / step + 1;
    let answer = |runner: &mut Option<Runner<&Model>>, k: usize| {
        let window = &samples[k * step..][..len];
        runner.as_mut().map_or(Answer { shares: Vec::new(), unusual: 0.0 }, |r| r.answer(window))
    };
    // Windows do not depend on each other, only what follows from them does.
    Ok((0..count).into_par_iter().with_min_len(32).map_init(|| Runner::new(model).ok(), answer).collect())
}

/// Plays all test recordings.
pub fn takes(data: &Dataset, model: &Model) -> Result<Vec<Take>, String> {
    takes_of(data, model, |r| r.test)
}

/// Plays the recordings that somebody wants to hear about.
pub fn takes_of(data: &Dataset, model: &Model, wanted: impl Fn(&Recording) -> bool) -> Result<Vec<Take>, String> {
    let fits = |r: &Recording| wanted(r) && !r.off && r.axes.len() == model.axes.len() && !r.spans.is_empty();
    let chosen: Vec<usize> = data.recordings.iter().enumerate().filter(|(_, r)| fits(r)).map(|(i, _)| i).collect();
    if chosen.is_empty() {
        return Err("No recordings are set aside for the test.".into());
    }
    chosen
        .into_par_iter()
        .map(|recording| Ok(Take { recording, answers: play(&data.recordings[recording].samples, model)? }))
        .collect()
}

/// Reading at which answer `k` is ready.
fn ready(model: &Model, k: usize) -> usize {
    model.input.len + k * model.stride
}

pub fn judge(data: &Dataset, model: &Model, takes: &[Take], listening: &Listening) -> Outcome {
    follow(data, model, takes, listening, |_| {})
}

/// Everything that happened, in the order of the time.
pub fn happenings(data: &Dataset, model: &Model, takes: &[Take], listening: &Listening) -> Vec<Happening> {
    let mut out = Vec::new();
    follow(data, model, takes, listening, |h| out.push(h));
    out.sort_by_key(|h| (h.recording, h.at));
    out
}

fn follow(data: &Dataset, model: &Model, takes: &[Take], listening: &Listening, mut tell: impl FnMut(Happening)) -> Outcome {
    let mut out = Outcome::default();
    let (mut delays, mut started) = (0.0, 0);
    for take in takes {
        let r = &data.recordings[take.recording];
        out.seconds += r.seconds();
        let mut listener = model.listener(listening);
        let mut spans: Vec<&Span> = r.spans.iter().collect();
        spans.sort_by_key(|s| s.from);
        let mut hit = vec![false; spans.len()];
        // What happens at the very end of a stretch is still in the window for a while.
        let slack = model.input.len + listening.average * model.stride;
        let mut first = 0;
        for (k, a) in take.answers.iter().enumerate() {
            let (heard, event) = listener.push(&a.shares, a.unusual);
            let at = ready(model, k);
            let Heard::Class(class) = heard else { continue };
            let label = &model.classes[class];
            while spans.get(first).is_some_and(|s| s.to + slack < at) {
                first += 1;
            }
            let (mut right, mut new) = (false, false);
            for (s, hit) in spans.iter().zip(&mut hit).skip(first).take_while(|(s, _)| s.from <= at) {
                if s.label == *label && at <= s.to + slack {
                    if event && !*hit && !right {
                        delays += (at - s.from) as f32 / r.rate;
                        started += 1;
                        new = true;
                    }
                    (*hit, right) = (true, true);
                }
            }
            if event {
                let kind = if new { Kind::Right } else if right { Kind::Again } else { Kind::Wrong };
                out.wrong += (kind == Kind::Wrong) as usize;
                out.again += (kind == Kind::Again) as usize;
                tell(Happening { recording: take.recording, at, class, kind });
            }
        }
        for (s, hit) in spans.iter().zip(hit) {
            let Some(class) = model.classes.iter().position(|c| *c == s.label) else { continue };
            if !model.quiet[class] {
                *if hit { &mut out.found } else { &mut out.missed } += 1;
                if !hit {
                    tell(Happening { recording: take.recording, at: s.from, class, kind: Kind::Missed });
                }
            }
        }
    }
    out.delay = delays / started.max(1) as f32;
    out
}

/// What a watching model did with one recording.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Alarm {
    pub recording: usize,
    /// Something in it is not normal.
    pub strange: bool,
    /// Alarms while something was not normal, and while everything was.
    pub right: usize,
    pub wrong: usize,
    /// Seconds from the start of the first thing that is not normal to the first alarm.
    pub delay: Option<f32>,
}

/// Which recordings raise an alarm because something in them is unusual.
pub fn alarms(data: &Dataset, model: &Model, normal: &[String], takes: &[Take], listening: &Listening) -> Vec<Alarm> {
    let mut out = Vec::new();
    for take in takes {
        let r = &data.recordings[take.recording];
        let strange: Vec<&Span> = r.spans.iter().filter(|s| !normal.contains(&s.label)).collect();
        let mut alarm = Alarm { recording: take.recording, strange: !strange.is_empty(), right: 0, wrong: 0, delay: None };
        let mut listener = model.listener(listening);
        let slack = model.input.len + listening.average * model.stride;
        for (k, a) in take.answers.iter().enumerate() {
            let (heard, event) = listener.push(&a.shares, a.unusual);
            if !event || heard != Heard::Unusual {
                continue;
            }
            let at = ready(model, k);
            match strange.iter().find(|s| s.from <= at && at <= s.to + slack) {
                Some(s) => {
                    alarm.right += 1;
                    alarm.delay.get_or_insert((at - s.from) as f32 / r.rate);
                }
                None => alarm.wrong += 1,
            }
        }
        out.push(alarm);
    }
    out
}

/// Which of the test recordings a stream is made of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Half {
    First,
    Second,
}

/// A long stream as it could happen in real life: mostly nothing, and now and then something from
/// the test recordings. The second value says that there were too few recordings for two halves
/// without a common one.
pub fn stream(data: &Dataset, model: &Model, minutes: f32, half: Half, seed: u64) -> Result<(Recording, bool), String> {
    let axes = model.input.axes;
    let rate = model.input.rate;
    let sound = rate >= 4000.0 && axes == 1;
    let quiet = |label: &str| model.classes.iter().position(|c| c == label).is_some_and(|c| model.quiet[c]);
    let least = (rate * 0.05) as usize;
    // Parts of the test recordings: what happens, and what the rest sounds like.
    let mut events: Vec<Vec<(usize, Span)>> = vec![Vec::new(); model.classes.len()];
    let mut calm: Vec<(usize, Span)> = Vec::new();
    for (i, r) in data.recordings.iter().enumerate().filter(|(_, r)| r.test && !r.off && r.axes.len() == axes) {
        let mut end = 0;
        for s in &r.spans {
            if sound && s.from > end + model.input.len {
                calm.push((i, Span { from: end, to: s.from, label: String::new() }));
            }
            end = end.max(s.to);
            match model.classes.iter().position(|c| *c == s.label) {
                Some(_) if quiet(&s.label) => calm.push((i, s.clone())),
                Some(c) if s.to - s.from > least => events[c].push((i, s.clone())),
                _ => {}
            }
        }
    }
    if events.iter().all(|e| e.is_empty()) {
        return Err("The test recordings contain nothing that should be heard.".into());
    }
    let mut shared = false;
    let mut pick = |all: &mut Vec<(usize, Span)>| {
        let mut own: Vec<usize> = all.iter().map(|p| p.0).collect();
        own.dedup();
        if own.len() < 2 {
            shared |= !own.is_empty();
            return;
        }
        let wanted = (half == Half::Second) as usize;
        all.retain(|p| own.iter().position(|o| *o == p.0).unwrap_or(0) % 2 == wanted);
    };
    events.iter_mut().for_each(&mut pick);
    pick(&mut calm);
    events.retain(|e| !e.is_empty());

    let mut rng = Rng::new(seed);
    let len = (minutes * 60.0 * rate) as usize;
    let mut samples: Vec<f32> = Vec::with_capacity(len * axes);
    let mut spans = Vec::new();
    let join = ((rate * if sound { 0.03 } else { 0.1 }) as usize).max(1);
    // Appends a part and lets it grow out of what is there.
    let append = |samples: &mut Vec<f32>, r: &Recording, from: usize, to: usize| {
        let have = samples.len() / axes;
        let over = join.min(have).min(to - from);
        for i in from..to {
            let k = i - from;
            for a in 0..axes {
                let v = r.samples[i * axes + a];
                if k < over {
                    let at = (have - over + k) * axes + a;
                    let w = (k + 1) as f32 / (over + 1) as f32;
                    samples[at] = samples[at] * (1.0 - w) + v * w;
                } else {
                    samples.push(v);
                }
            }
        }
    };
    let wait = |samples: &mut Vec<f32>, rng: &mut Rng, seconds: f32| {
        let goal = (samples.len() / axes + (seconds * rate) as usize).min(len);
        while samples.len() / axes < goal {
            let have = samples.len() / axes;
            if calm.is_empty() {
                // Nobody recorded what it is like when nothing happens.
                let last = samples.len().checked_sub(axes).map_or(vec![0.0; axes], |l| samples[l..].to_vec());
                (have..goal).for_each(|_| samples.extend(&last));
                break;
            }
            let (i, s) = &calm[rng.below(calm.len())];
            let from = s.from + rng.below((s.to - s.from).saturating_sub(join * 2).max(1));
            let to = s.to.min(from + goal - have + join);
            append(samples, &data.recordings[*i], from, to.max(from + 1));
        }
        samples.truncate(goal * axes);
    };
    wait(&mut samples, &mut rng, 4.0);
    while samples.len() / axes < len {
        let class = &events[rng.below(events.len())];
        let (i, s) = &class[rng.below(class.len())];
        let r = &data.recordings[*i];
        // Of something that goes on for long, a few seconds are enough.
        let most = ((rng.range(2.5, 6.0) * rate) as usize).max(model.input.len * 2);
        let size = (s.to - s.from).min(most);
        let from = s.from + rng.below(s.to - s.from - size + 1);
        let start = samples.len() / axes;
        if sound {
            wait(&mut samples, &mut rng, size as f32 / rate);
            let (gain, end) = (rng.range(0.6, 1.2), samples.len());
            for (k, v) in samples[start..end].iter_mut().enumerate() {
                let edge = (k.min(size.saturating_sub(k + 1)) as f32 / join as f32).min(1.0);
                *v = (*v + r.samples[(from + k).min(r.len() - 1)] * gain * edge).clamp(-1.0, 1.0);
            }
        } else {
            append(&mut samples, r, from, from + size);
        }
        let end = samples.len() / axes;
        spans.push(Span { from: start.saturating_sub(if sound { 0 } else { join }), to: end, label: s.label.clone() });
        let pause = 2.5 + rng.range(0.0, 1.0) * rng.range(0.0, 1.0) * 26.0;
        wait(&mut samples, &mut rng, pause);
    }
    samples.truncate(len * axes);
    spans.iter_mut().for_each(|s| s.to = s.to.min(len));
    // What was cut off at the end is no fair test.
    spans.retain(|s| s.from + model.input.len < s.to.max(len.saturating_sub(1)) && s.from < s.to);
    let recording = Recording {
        id: u64::MAX,
        name: "Rehearsal".into(),
        rate,
        axes: model.axes.clone(),
        samples: Arc::new(samples),
        spans,
        test: true,
        off: false,
        group: String::new(),
        source: format!("made of the test recordings, {minutes} min"),
        made: 0,
    };
    Ok((recording, shared))
}

/// Settings with what they lead to.
#[derive(Clone, Debug, PartialEq)]
pub struct Found {
    pub listening: Listening,
    pub outcome: Outcome,
}

impl Found {
    fn cost(&self) -> f32 {
        let o = &self.outcome;
        (o.missed + o.wrong) as f32 + 0.5 * o.again as f32
    }
}

/// Tries smoothing, pause and threshold together.
pub fn search(data: &Dataset, model: &Model, takes: &[Take], now: &Listening) -> Vec<Found> {
    let every = model.stride as f32 / model.input.rate;
    let mut rests: Vec<usize> = [0.25, 0.5, 1.0, 2.0].iter().map(|s| (s / every).round() as usize).collect();
    rests.dedup();
    let mut all = Vec::new();
    for average in [1, 2, 3, 4, 6, 8, 12] {
        for &rest in &rests {
            all.extend((0..=17).map(|i| Listening { average, rest, threshold: 0.30 + i as f32 * 0.04, ..now.clone() }));
        }
    }
    all.into_par_iter().map(|listening| Found { outcome: judge(data, model, takes, &listening), listening }).collect()
}

/// Those that no other one beats in both, false alarms and missed events. The strictest first.
pub fn front(all: &[Found]) -> Vec<Found> {
    let mut sorted: Vec<&Found> = all.iter().collect();
    let key = |f: &Found| (f.outcome.wrong, f.outcome.missed, f.outcome.again, (f.outcome.delay * 20.0) as usize);
    sorted.sort_by_key(|f| key(f));
    let mut out: Vec<Found> = Vec::new();
    for f in sorted {
        if out.last().is_none_or(|l| f.outcome.missed < l.outcome.missed) {
            out.push(f.clone());
        }
    }
    out
}

/// The settings with the fewest mistakes. Many are equally good, so it takes the smoothing with the
/// widest range of thresholds around them, because that one forgives most when things differ a
/// little from the recordings. In it, the threshold in the middle.
pub fn choose(all: &[Found]) -> Option<Found> {
    let least = all.iter().map(Found::cost).min_by(f32::total_cmp)?;
    let mut best: Vec<&Found> = Vec::new();
    let delay = |own: &[&Found]| own.iter().map(|f| f.outcome.delay).sum::<f32>() / own.len().max(1) as f32;
    for f in all {
        // Nearly as good counts too: one mistake more in a long stream is chance.
        let own: Vec<&Found> = all
            .iter()
            .filter(|g| (g.listening.average, g.listening.rest) == (f.listening.average, f.listening.rest) && g.cost() <= least + 1.0)
            .collect();
        if own.len() > best.len() || own.len() == best.len() && delay(&own) < delay(&best) - 1e-4 {
            best = own;
        }
    }
    best.get(best.len() / 2).map(|f| Found::clone(f))
}

/// The same for many thresholds: strict ones miss more, loose ones react too often.
pub fn sweep(data: &Dataset, model: &Model, takes: &[Take], listening: &Listening) -> Vec<(f32, Outcome)> {
    (0..=34)
        .into_par_iter()
        .map(|i| {
            let threshold = 0.30 + i as f32 * 0.02;
            (threshold, judge(data, model, takes, &Listening { threshold, ..listening.clone() }))
        })
        .collect()
}

/// The threshold with the fewest mistakes. Of several, the one in the middle, which is the safest.
pub fn best(sweep: &[(f32, Outcome)]) -> Option<f32> {
    let cost = |o: &Outcome| o.missed + o.wrong;
    let least = sweep.iter().map(|(_, o)| cost(o)).min()?;
    let good: Vec<f32> = sweep.iter().filter(|(_, o)| cost(o) == least).map(|(t, _)| *t).collect();
    Some(good[good.len() / 2])
}

/// How well each feature alone tells the classes apart: how far their means are from each other,
/// compared with how much a class varies in itself.
pub fn telling(features: &[f32], classes: &[usize], channels: usize) -> Vec<f32> {
    let width = features.len() / classes.len().max(1);
    let steps = (width / channels.max(1)).max(1);
    let count = classes.iter().max().map_or(0, |m| m + 1);
    (0..channels)
        .into_par_iter()
        .map(|c| {
            let value = |i: usize| (0..steps).map(|t| features[i * width + t * channels + c]).sum::<f32>() / steps as f32;
            let mut sums = vec![(0.0f32, 0.0f32, 0usize); count];
            for (i, &class) in classes.iter().enumerate() {
                let v = value(i);
                let s = &mut sums[class];
                *s = (s.0 + v, s.1 + v * v, s.2 + 1);
            }
            let used: Vec<(f32, f32)> = sums
                .iter()
                .filter(|s| s.2 > 1)
                .map(|s| {
                    let mean = s.0 / s.2 as f32;
                    (mean, (s.1 / s.2 as f32 - mean * mean).max(0.0))
                })
                .collect();
            let n = used.len().max(1) as f32;
            let middle = used.iter().map(|u| u.0).sum::<f32>() / n;
            let between = used.iter().map(|u| (u.0 - middle).powi(2)).sum::<f32>() / n;
            let within = used.iter().map(|u| u.1).sum::<f32>() / n;
            between / (within + 1e-3)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::build::build;
    use crate::examples;
    use crate::recipe::Recipe;
    use crate::simulate::Scene;
    use std::sync::atomic::AtomicBool;

    #[test]
    fn finds_claps_and_stays_quiet_otherwise() {
        let data = examples::dataset(Scene::Room, 5, 10.0);
        let mut recipe = Recipe::suggest(16_000.0, 1);
        recipe.training.epochs = 25;
        let model = build(&data, &recipe, "room", &["background".into()], &AtomicBool::new(false), |_| {}).unwrap().model;
        let takes = takes(&data, &model).unwrap();
        let sweep = sweep(&data, &model, &takes, &model.listening);
        let threshold = best(&sweep).unwrap();
        let o = judge(&data, &model, &takes, &Listening { threshold, ..model.listening.clone() });
        assert!(o.found_share() > 0.9, "{threshold}: {o:?}");
        assert!(o.wrong * 10 <= o.found, "{threshold}: {o:?}");
        assert!(o.delay > 0.0 && o.delay < 2.0, "{o:?}");
        let strict = judge(&data, &model, &takes, &Listening { threshold: 1.1, ..model.listening.clone() });
        assert_eq!((strict.found, strict.wrong), (0, 0));

        // The same in a long stream: chosen on one half, judged on the other.
        let data = examples::dataset(Scene::Room, 10, 10.0);
        let mut outcomes = Vec::new();
        let mut chosen = model.listening.clone();
        for half in [Half::First, Half::Second] {
            let (r, shared) = stream(&data, &model, 5.0, half, 1).unwrap();
            assert!(!shared && r.len() == 5 * 60 * 16_000 && r.spans.len() > 15, "{shared} {} {}", r.len(), r.spans.len());
            assert!(r.spans.windows(2).all(|w| w[0].to <= w[1].from));
            let data = Dataset { recordings: vec![r] };
            let takes = super::takes(&data, &model).unwrap();
            if half == Half::First {
                let all = search(&data, &model, &takes, &chosen);
                let front = front(&all);
                assert!(!front.is_empty() && front.windows(2).all(|w| w[0].outcome.wrong < w[1].outcome.wrong && w[0].outcome.missed > w[1].outcome.missed));
                chosen = choose(&all).unwrap().listening;
            }
            let o = judge(&data, &model, &takes, &chosen);
            let h = happenings(&data, &model, &takes, &chosen);
            let count = |k: Kind| h.iter().filter(|h| h.kind == k).count();
            assert_eq!((count(Kind::Wrong), count(Kind::Missed), count(Kind::Again)), (o.wrong, o.missed, o.again));
            outcomes.push(o);
        }
        println!("{chosen:?} {outcomes:?}");
        assert!(outcomes[0].found_share() > 0.8 && outcomes[1].found_share() > 0.7, "{chosen:?} {outcomes:?}");
    }

    #[test]
    fn a_stream_of_movements_has_no_jumps() {
        let data = examples::dataset(Scene::Wrist, 8, 6.0);
        let model = build(&data, &Recipe::suggest(100.0, 3), "wrist", &["still".into()], &AtomicBool::new(false), |_| {}).unwrap().model;
        let (r, shared) = stream(&data, &model, 3.0, Half::First, 2).unwrap();
        assert_eq!((r.len(), shared), (18_000, false), "two of every label are for the test");
        assert!(r.spans.iter().all(|s| s.label != "still") && r.spans.len() >= 8);
        let data = Dataset { recordings: vec![r] };
        let o = judge(&data, &model, &takes(&data, &model).unwrap(), &model.listening);
        assert!(o.found_share() > 0.8, "{o:?}");
    }

    #[test]
    fn the_feature_that_differs_is_named() {
        // Channel 1 differs between the classes, channel 0 does not.
        let features = [0.1, 1.0, 0.2, 1.1, 0.15, -1.0, 0.12, -1.1];
        let t = telling(&features, &[0, 0, 1, 1], 2);
        assert!(t[1] > 50.0 * t[0], "{t:?}");
    }
}
