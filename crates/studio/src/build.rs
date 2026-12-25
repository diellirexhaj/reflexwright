//! From recordings to a trained model.

use crate::data::{Cut, Dataset, Recording, share_out};
use crate::model::{Model, Number};
use crate::recipe::{Goal, Recipe, number, unit};
use rayon::prelude::*;
use reflexwright_engine::anomaly::{Anomaly, Outline, border, summaries};
use reflexwright_engine::features::{Extractor, Scaler, Scratch};
use reflexwright_engine::listen::Listening;
use reflexwright_engine::net::{Layer, Net};
use reflexwright_engine::quant::Net8;
use reflexwright_engine::rng::Rng;
use reflexwright_engine::train::{self, End, Epoch, Examples, predict, top};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

/// What a running build has to say.
#[derive(Clone, Debug)]
pub enum News {
    Line(String),
    Epoch(Epoch),
}

/// How often each class was taken for each other one.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Scores {
    /// One row per real class: how often each class was the answer, and last how often none was
    /// sure enough.
    pub table: Vec<Vec<usize>>,
    /// In place of the table, if the model predicts a number.
    #[serde(default)]
    pub errors: Option<Errors>,
}

/// How far predicted numbers are from the real ones, in their own unit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Errors {
    pub count: usize,
    /// Mean distance.
    pub mean: f32,
    /// Root of the mean square, in which large mistakes count more.
    pub root: f32,
    pub worst: f32,
    /// Share of the variation that is explained. Always saying the mean would give 0.
    pub explained: f32,
}

impl Errors {
    /// Pairs of a predicted and the real number.
    pub fn new(pairs: impl Iterator<Item = (f32, f32)> + Clone) -> Self {
        let count = pairs.clone().count();
        let n = count.max(1) as f64;
        let middle = pairs.clone().map(|p| p.1 as f64).sum::<f64>() / n;
        let around: f64 = pairs.clone().map(|p| (p.1 as f64 - middle).powi(2)).sum();
        let mut out = Self { count, ..Self::default() };
        let (mut sum, mut square) = (0.0f64, 0.0f64);
        for (said, real) in pairs {
            let off = (said - real).abs();
            sum += off as f64;
            square += (off as f64).powi(2);
            out.worst = out.worst.max(off);
        }
        (out.mean, out.root) = ((sum / n) as f32, (square / n).sqrt() as f32);
        out.explained = if around > 0.0 { (1.0 - square / around) as f32 } else { 0.0 };
        out
    }
}

impl Scores {
    pub fn new(shares: &[Vec<f32>], classes: &[usize], count: usize, threshold: f32) -> Self {
        let mut table = vec![vec![0; count + 1]; count];
        for (s, &c) in shares.iter().zip(classes) {
            let best = top(s);
            table[c][if s[best] >= threshold { best } else { count }] += 1;
        }
        Self { table, errors: None }
    }

    /// For a model that knows only what is normal: how many normal windows are normal to it.
    pub fn usual(scores: &[f32], border: f32) -> Self {
        let inside = scores.iter().filter(|s| **s <= border).count();
        Self { table: vec![vec![inside, scores.len() - inside]], errors: None }
    }

    pub fn total(&self) -> usize {
        self.errors.map_or_else(|| self.table.iter().flatten().sum(), |e| e.count)
    }

    /// Share of right answers. For numbers, the share of their variation that is explained.
    pub fn accuracy(&self) -> f32 {
        if let Some(e) = self.errors {
            return e.explained.max(0.0);
        }
        let right: usize = self.table.iter().enumerate().map(|(i, r)| r[i]).sum();
        right as f32 / self.total().max(1) as f32
    }

    /// Of the times it said this class, how often that was right.
    pub fn precision(&self, class: usize) -> f32 {
        let said: usize = self.table.iter().map(|r| r[class]).sum();
        self.table[class][class] as f32 / said.max(1) as f32
    }

    /// Of the times this class was there, how often it was found.
    pub fn recall(&self, class: usize) -> f32 {
        self.table[class][class] as f32 / self.table[class].iter().sum::<usize>().max(1) as f32
    }

    /// Both in one number, as their harmonic mean.
    pub fn f1(&self, class: usize) -> f32 {
        let (p, r) = (self.precision(class), self.recall(class));
        if p + r > 0.0 { 2.0 * p * r / (p + r) } else { 0.0 }
    }
}

/// A finished build.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Trained {
    pub model: Model,
    pub recipe: Recipe,
    /// The weights in full precision.
    pub params: Vec<f32>,
    pub epochs: Vec<Epoch>,
    /// On the windows that were held back from training.
    pub held: Scores,
    pub held_full: Scores,
    /// How unusual the windows are that were held back, from low to high.
    #[serde(default)]
    pub usual: Vec<f32>,
    pub windows: usize,
    pub seconds: f32,
    pub end: String,
}

/// Share of the training data that is held back to watch the progress.
const HELD: f32 = 0.2;

/// Features of all windows, in the order of the cuts.
pub fn extract(data: &Dataset, cuts: &[Cut], extractor: &Extractor) -> Vec<f32> {
    let (len, readings) = (extractor.len(), extractor.input.len * extractor.input.axes);
    let mut out = vec![0.0; cuts.len() * len];
    out.par_chunks_mut(len).zip(cuts).for_each_init(
        || (vec![0.0; readings], Scratch::default()),
        |(window, scratch), (out, cut)| {
            data.recordings[cut.recording].copy(cut.start, window);
            extractor.run(window, out, scratch);
        },
    );
    out
}

/// Holds back whole stretches or whole groups, because their windows overlap or resemble each
/// other. A class with fewer than four of them gives its last windows, without the ones that
/// overlap the rest.
fn hold_back(cuts: &[Cut], classes: usize, windows_per_len: usize, seed: u64) -> Vec<Option<bool>> {
    let mut out = vec![Some(false); cuts.len()];
    let count = cuts.iter().map(|c| c.group + 1).max().unwrap_or(0);
    let mut units = vec![Vec::new(); count];
    for c in cuts {
        units[c.group].push((c.class, 1.0));
    }
    let has = |g: usize, class: usize| units[g].iter().any(|(c, _)| *c == class);
    let few: Vec<bool> = (0..classes).map(|class| (0..count).filter(|&g| has(g, class)).count() < 4).collect();
    // What belongs to such a class stays, the rest is shared out.
    let free: Vec<Vec<(usize, f32)>> =
        units.iter().map(|u| if u.iter().any(|(c, _)| few[*c]) { Vec::new() } else { u.clone() }).collect();
    let taken = share_out(&free, classes, HELD, &mut Rng::new(seed ^ 0x5eed));
    for (o, c) in out.iter_mut().zip(cuts) {
        *o = Some(taken[c.group]);
    }
    for class in (0..classes).filter(|c| few[*c]) {
        for g in 0..count {
            let mine: Vec<usize> = (0..cuts.len()).filter(|&i| cuts[i].group == g && cuts[i].class == class).collect();
            let held = (mine.len() as f32 * HELD).round() as usize;
            let first = mine.len() - held;
            let gap = windows_per_len.min(first / 4);
            for (k, &i) in mine.iter().enumerate() {
                out[i] = match k {
                    _ if k >= first => Some(true),
                    _ if held > 0 && k >= first - gap => None,
                    _ => Some(false),
                };
            }
        }
    }
    out
}

/// Scores every window once by an outline that was drawn without its recording. One recording of the
/// same thing differs from the next, by how the sensor sits or how warm the machine is, and only this
/// shows by how much. A class with a single recording is left out piece by piece instead, together
/// with the `gap` windows around each piece that overlap it.
fn in_turns(points: &[Vec<f32>], cuts: &[Cut], classes: usize, gap: usize, draw: impl Fn(&[Vec<f32>]) -> Result<Anomaly, String> + Sync) -> Vec<f32> {
    const TURNS: usize = 8;
    // When a window is judged, and in which turns it must not help to draw.
    let mut judged = vec![0; cuts.len()];
    let mut silent = vec![[false; TURNS]; cuts.len()];
    for class in 0..classes {
        let mine: Vec<usize> = (0..cuts.len()).filter(|&i| cuts[i].class == class).collect();
        let single = mine.iter().all(|&i| cuts[i].group == cuts[mine[0]].group);
        for (k, &i) in mine.iter().enumerate() {
            let turn = |k: usize| k * TURNS / mine.len();
            if single {
                judged[i] = turn(k);
                (k.saturating_sub(gap)..=(k + gap).min(mine.len() - 1)).for_each(|n| silent[i][turn(n)] = true);
            } else {
                judged[i] = cuts[i].group % TURNS;
                silent[i][judged[i]] = true;
            }
        }
    }
    let turns = (0..TURNS).into_par_iter().filter_map(|turn| {
        let drawn: Vec<Vec<f32>> = points.iter().zip(&silent).filter(|(_, s)| !s[turn]).map(|(p, _)| p.clone()).collect();
        let a = draw(&drawn).ok()?;
        Some(points.iter().zip(&judged).filter(|(_, j)| **j == turn).map(|(p, _)| a.far(p)).collect::<Vec<f32>>())
    });
    turns.flatten().collect()
}

/// A changed copy: a little earlier or later, stronger or weaker, turned, and with some of the
/// quiet mixed in. For numbers the strength stays, because it may be what they are read from.
fn vary(window: &mut [f32], r: &Recording, cut: &Cut, quiet: Option<(&Recording, &Cut)>, strength: bool, rng: &mut Rng) {
    let axes = r.axes.len();
    let len = window.len() / axes;
    let shift = (rng.range(-0.1, 0.1) * len as f32) as isize;
    r.copy(cut.start + shift, window);
    let sound = r.rate >= 4000.0 && axes == 1;
    let gain = if !strength {
        1.0
    } else if sound { 10f32.powf(rng.range(-0.5, 0.25)) } else { rng.range(0.85, 1.18) };
    let mut mean = vec![0.0f32; axes];
    for v in window.chunks_exact(axes) {
        for (m, v) in mean.iter_mut().zip(v) {
            *m += v / len as f32;
        }
    }
    for v in window.chunks_exact_mut(axes) {
        for (v, m) in v.iter_mut().zip(&mean) {
            *v = m + (*v - m) * gain;
        }
    }
    // The sensor sits a few degrees differently next time. Triples are x, y and z.
    if axes.is_multiple_of(3) && !sound {
        let angles: [f32; 3] = std::array::from_fn(|_| rng.normal() * 0.09);
        for v in window.as_chunks_mut::<3>().0 {
            for (a, angle) in angles.iter().enumerate() {
                let (i, j) = ((a + 1) % 3, (a + 2) % 3);
                let (s, c) = angle.sin_cos();
                (v[i], v[j]) = (v[i] * c - v[j] * s, v[i] * s + v[j] * c);
            }
        }
    }
    if let (true, Some((quiet, at))) = (sound, quiet) {
        let mut under = vec![0.0; window.len()];
        quiet.copy(at.start, &mut under);
        let level = rng.range(0.0, 1.5);
        for (v, u) in window.iter_mut().zip(under) {
            *v = (*v + u * level).clamp(-1.0, 1.0);
        }
    }
}

/// What the labels mean for a recipe.
struct Lesson {
    /// Labels that are learned from.
    labels: Vec<String>,
    /// What the model says.
    classes: Vec<String>,
    /// The number of each label, if it is about numbers.
    values: Vec<f32>,
}

/// Labels that are numbers, from low to high.
pub fn numbers(data: &Dataset) -> Vec<(String, f32)> {
    let mut all: Vec<(String, f32)> = data.labels().into_keys().filter_map(|l| number(&l).map(|v| (l, v))).collect();
    all.sort_by(|a, b| a.1.total_cmp(&b.1));
    all
}

impl Lesson {
    fn new(data: &Dataset, recipe: &Recipe) -> Result<Self, String> {
        let there: Vec<String> =
            data.labels().into_iter().filter(|(_, a)| a.training_seconds > 0.0).map(|(l, _)| l).collect();
        match recipe.goal {
            Goal::Kinds if there.len() < 2 => Err(
                "Telling things apart needs at least two labels, for example one for the movement and one for everything else. If there is only one, choose the goal \"Notice change\".".into(),
            ),
            Goal::Kinds => Ok(Self { classes: there.clone(), labels: there, values: Vec::new() }),
            Goal::Normal => {
                let labels: Vec<String> = there.into_iter().filter(|l| recipe.is_normal(l)).collect();
                if labels.is_empty() {
                    return Err("There are no training recordings of anything that is marked as normal.".into());
                }
                Ok(Self { labels, classes: vec!["normal".into()], values: Vec::new() })
            }
            Goal::Number => {
                if let Some(l) = there.iter().find(|l| number(l).is_none()) {
                    return Err(format!("\"{l}\" is no number. To predict a number, every label has to be one, like 12.5 or 12.5 kg."));
                }
                let (labels, values): (Vec<_>, Vec<f32>) = numbers(data).into_iter().filter(|(l, _)| there.contains(l)).unzip();
                let mut different = values.clone();
                different.dedup();
                if different.len() < 3 {
                    return Err("Predicting a number needs recordings of at least three different ones.".into());
                }
                Ok(Self { labels, classes: vec!["value".into()], values })
            }
        }
    }
}

pub fn build(
    data: &Dataset,
    recipe: &Recipe,
    name: &str,
    quiet: &[String],
    stop: &AtomicBool,
    mut news: impl FnMut(News),
) -> Result<Trained, String> {
    let started = Instant::now();
    let (rate, axes) = data.format()?;
    let Lesson { labels, classes, values } = Lesson::new(data, recipe)?;
    let goal = recipe.goal;
    let (input, stride) = recipe.input(rate, axes.len())?;
    let extractor = recipe.extractor(rate, axes.len())?;
    let mut cuts = data.cut(&labels, input.len, stride, false);
    news(News::Line(format!(
        "{} windows of {:.0} ms, one every {:.0} ms, {}",
        cuts.len(),
        input.len as f32 / rate * 1000.0,
        stride as f32 / rate * 1000.0,
        match goal {
            Goal::Kinds => format!("{} classes", labels.len()),
            Goal::Normal => format!("normal is {}", labels.join(", ")),
            Goal::Number => format!("{} numbers from {} to {}", labels.len(), values[0], values[values.len() - 1]),
        }
    )));
    if goal == Goal::Kinds {
        for (c, name) in classes.iter().enumerate() {
            let n = cuts.iter().filter(|w| w.class == c).count();
            if n < 5 {
                return Err(format!("\"{name}\" has only {n} windows. Record more of it, or make the windows shorter."));
            }
        }
    } else if cuts.len() < 20 {
        return Err(format!("There are only {} windows. Record more, or make the windows shorter.", cuts.len()));
    }
    let mut separate: Vec<usize> = cuts.iter().map(|c| c.group).collect();
    separate.sort_unstable();
    separate.dedup();
    if goal == Goal::Normal && separate.len() < 8 {
        news(News::Line(format!(
            "only {} separate recordings of what is normal. No two sessions are quite the same, so more of them, from different days, mean fewer false alarms",
            separate.len()
        )));
    }
    let per_len = input.len.div_ceil(stride);
    // An outline is judged in turns, so it does not have to give anything away.
    let held = if goal == Goal::Normal { vec![Some(false); cuts.len()] } else { hold_back(&cuts, labels.len(), per_len, recipe.training.seed) };
    let mut keep = held.iter();
    cuts.retain(|_| keep.next().is_some_and(|h| h.is_some()));
    let held: Vec<bool> = held.into_iter().flatten().collect();

    let clock = Instant::now();
    let width = extractor.len();
    let features = extract(data, &cuts, &extractor);
    let training: Vec<usize> = (0..cuts.len()).filter(|&i| !held[i]).collect();
    // The quiet under a sound is part of what is normal already.
    let quiet_cuts: Vec<&Cut> =
        training.iter().map(|&i| &cuts[i]).filter(|c| goal == Goal::Kinds && quiet.contains(&labels[c.class])).collect();
    let mut extra = vec![0.0; training.len() * recipe.variations * width];
    extra.par_chunks_mut(width).enumerate().for_each_init(
        || (vec![0.0; input.len * input.axes], Scratch::default()),
        |(window, scratch), (k, out)| {
            let mut rng = Rng::new(recipe.training.seed.wrapping_add(k as u64 * 7919));
            let cut = &cuts[training[k % training.len()]];
            let under = (!quiet_cuts.is_empty()).then(|| {
                let c = quiet_cuts[rng.below(quiet_cuts.len())];
                (&data.recordings[c.recording], c)
            });
            vary(window, &data.recordings[cut.recording], cut, under, goal != Goal::Number, &mut rng);
            extractor.run(window, out, scratch);
        },
    );
    if stop.load(Ordering::Relaxed) {
        return Err("Stopped.".into());
    }
    let (middle, spread) = values_of(&cuts, &training, &values);
    let scale = Number {
        middle,
        spread,
        unit: unit(labels.iter()),
        range: [values.first().copied().unwrap_or(0.0), values.last().copied().unwrap_or(0.0)],
    };
    let (mut learn, mut check) = (Examples::default(), Examples::default());
    let add = |part: &mut Examples, class: usize| match goal {
        Goal::Kinds => part.classes.push(class),
        Goal::Normal => part.classes.push(0),
        Goal::Number => {
            part.classes.push(0);
            part.values.push((values[class] - scale.middle) / scale.spread);
        }
    };
    for (i, cut) in cuts.iter().enumerate() {
        let part = if held[i] { &mut check } else { &mut learn };
        part.features.extend(&features[i * width..][..width]);
        add(part, cut.class);
    }
    learn.features.extend(&extra);
    for k in 0..training.len() * recipe.variations {
        add(&mut learn, cuts[training[k % training.len()]].class);
    }
    drop(features);
    let scaler = Scaler::fit(&learn.features, extractor.channels);

    // What is usual, before the scaler cuts off what is far out.
    let names = extractor.names(&axes);
    let used = recipe.places(&names);
    if used.len() < recipe.watched.len() {
        news(News::Line(format!("{} of the watched features do not exist with these settings", recipe.watched.len() - used.len())));
    }
    let groups = if goal == Goal::Normal { recipe.groups.max(1) } else { recipe.groups };
    let mut usual = Vec::new();
    let mut anomaly = None;
    if groups > 0 {
        let points = summaries(&learn.features, width, &scaler, &used);
        let aside = summaries(&check.features, width, &scaler, &used);
        let outline = Outline { groups, shaped: recipe.shaped, used };
        let draw = |points: &[Vec<f32>]| Anomaly::fit(points, extractor.channels, &outline, recipe.training.seed);
        let mut a = draw(&points)?;
        usual = match goal {
            Goal::Normal => in_turns(&points[..cuts.len()], &cuts, labels.len(), per_len, draw),
            _ => aside.iter().map(|p| a.far(p)).collect(),
        };
        let wider = a.widen(&usual);
        usual.iter_mut().for_each(|u| *u /= wider);
        if usual.is_empty() {
            usual = points.iter().map(|p| a.far(p)).collect();
        }
        usual.sort_by(f32::total_cmp);
        news(News::Line(format!(
            "outline of {} {} groups around {} features",
            a.reach.len(),
            if recipe.shaped { "shaped" } else { "round" },
            a.width()
        )));
        anomaly = Some(a);
    }
    let listening = reaction(goal, &usual, &recipe.listening);
    if listening.unusual != recipe.listening.unusual {
        news(News::Line(format!("alarm above {:.2}, a little over what each recording looks like to an outline without it", listening.unusual)));
    }

    scaler.apply(&mut learn.features);
    scaler.apply(&mut check.features);
    news(News::Line(format!(
        "features {} x {} = {width}, {} for training with {} changed copies, {}, {:.2} s",
        extractor.steps,
        extractor.channels,
        learn.len(),
        extra.len() / width,
        if goal == Goal::Normal { "each judged once without its recording".into() } else { format!("{} held back", check.len()) },
        clock.elapsed().as_secs_f32()
    )));

    let mut epochs = Vec::new();
    let (small, params, end, held, held_full);
    if goal == Goal::Normal {
        (small, params, end) = (Net8::none(), Vec::new(), "drew the outline of what is normal");
        held = Scores::usual(&usual, listening.unusual);
        held_full = held.clone();
    } else {
        let mut net = recipe.network(rate, axes.len(), classes.len())?.1;
        news(News::Line(format!(
            "network with {} weights, {} multiplications per answer",
            net.params.len(),
            net.work()
        )));
        let clock = Instant::now();
        let ended = train::train(&mut net, &learn, &check, &recipe.training, stop, |e| {
            epochs.push(e);
            news(News::Epoch(e));
        });
        end = match ended {
            End::Finished => "ran all epochs",
            End::NoMoreProgress => "stopped, no more progress",
            End::Stopped if epochs.is_empty() => return Err("Stopped.".into()),
            End::Stopped => "stopped by you",
            End::Exploded => {
                return Err("The training ran out of control. Use a smaller learning rate.".into());
            }
        };
        news(News::Line(format!("{end} after {} epochs, {:.2} s", epochs.len(), clock.elapsed().as_secs_f32())));
        small = Net8::new(&net, &learn)?;
        let scored = if check.is_empty() { &learn } else { &check };
        let score = |shares: Vec<Vec<f32>>| match goal {
            Goal::Number => {
                let real = |v: f32| v * scale.spread + scale.middle;
                let errors = Errors::new(shares.iter().zip(&scored.values).map(|(s, v)| (real(s[0]), real(*v))));
                Scores { table: Vec::new(), errors: Some(errors) }
            }
            _ => Scores::new(&shares, &scored.classes, classes.len(), 0.0),
        };
        held_full = score(predict(&net, scored));
        held = score(small.predict(scored));
        news(News::Line(match (held_full.errors, held.errors) {
            (Some(a), Some(b)) => format!(
                "off by {} on average in 32 bits, {} in 8 bits, {:.1} % explained",
                scale.write(a.mean),
                scale.write(b.mean),
                b.explained * 100.0
            ),
            _ => format!("accuracy {:.1} % in 32 bits, {:.1} % in 8 bits", held_full.accuracy() * 100.0, held.accuracy() * 100.0),
        }));
        params = net.params;
    }
    Ok(Trained {
        model: Model {
            name: name.into(),
            // Only what a model tells apart can be an event.
            quiet: classes.iter().map(|c| goal != Goal::Kinds || quiet.contains(c)).collect(),
            classes,
            axes,
            input,
            stride,
            block: recipe.block.clone(),
            scaler,
            net: small,
            anomaly,
            number: (goal == Goal::Number).then_some(scale),
            listening,
        },
        recipe: Recipe { normal: if goal == Goal::Normal { labels } else { recipe.normal.clone() }, ..recipe.clone() },
        params,
        epochs,
        held,
        held_full,
        usual,
        windows: cuts.len(),
        seconds: started.elapsed().as_secs_f32(),
        end: end.into(),
    })
}

/// A model that knows only what is normal needs a border for its alarm. If nobody set one, it is a
/// little above what was held back.
fn reaction(goal: Goal, usual: &[f32], wanted: &Listening) -> Listening {
    let mut out = wanted.clone();
    if goal == Goal::Normal && out.unusual <= 0.0 {
        out.unusual = (border(usual, &[]) * 100.0).round() / 100.0;
    }
    out
}

/// Mean and deviation of the numbers in training.
fn values_of(cuts: &[Cut], training: &[usize], values: &[f32]) -> (f32, f32) {
    if values.is_empty() {
        return (0.0, 1.0);
    }
    let n = training.len().max(1) as f32;
    let all = || training.iter().map(|&i| values[cuts[i].class]);
    let middle = all().sum::<f32>() / n;
    let spread = (all().map(|v| (v - middle).powi(2)).sum::<f32>() / n).sqrt();
    (middle, spread.max(1e-6))
}

/// How a model did on recordings that training never saw.
#[derive(Clone, Debug, Default)]
pub struct Tried {
    /// What the class of a cut means. For a model with classes these are the same.
    pub labels: Vec<String>,
    pub cuts: Vec<Cut>,
    pub shares: Vec<Vec<f32>>,
    /// How unusual each window is.
    pub unusual: Vec<f32>,
    pub scores: Scores,
}

/// All answers of a model for some windows.
fn answers(data: &Dataset, model: &Model, cuts: &[Cut]) -> Result<(Vec<Vec<f32>>, Vec<f32>), String> {
    let extractor = Extractor::new(&model.block, model.input)?;
    if let Some(r) = cuts.iter().map(|c| &data.recordings[c.recording]).find(|r| r.axes.len() != model.axes.len()) {
        return Err(format!("\"{}\" has other axes than the model.", r.name));
    }
    let mut features = extract(data, cuts, &extractor);
    let unusual = features
        .par_chunks(extractor.len())
        .map(|f| model.anomaly.as_ref().map_or(0.0, |a| a.score(f, &model.scaler)))
        .collect();
    model.scaler.apply(&mut features);
    Ok((features.par_chunks(extractor.len()).map(|f| model.shares(f)).collect(), unusual))
}

/// Tests a model on the recordings that training never saw.
pub fn test(data: &Dataset, trained: &Trained, threshold: f32) -> Result<Tried, String> {
    let model = &trained.model;
    let (labels, values) = match model.goal() {
        Goal::Kinds => (model.classes.clone(), Vec::new()),
        Goal::Normal => (trained.recipe.normal.clone(), Vec::new()),
        // Numbers that were not in training are the best test there is.
        Goal::Number => numbers(data).into_iter().unzip(),
    };
    let cuts = data.cut(&labels, model.input.len, model.stride, true);
    if cuts.is_empty() {
        return Err("No recordings are set aside for the test.".into());
    }
    let (shares, unusual) = answers(data, model, &cuts)?;
    let scores = match model.goal() {
        Goal::Kinds => {
            let classes: Vec<usize> = cuts.iter().map(|c| c.class).collect();
            Scores::new(&shares, &classes, labels.len(), threshold)
        }
        Goal::Normal => Scores::usual(&unusual, model.listening.unusual),
        Goal::Number => {
            let pairs = shares.iter().zip(&cuts).map(|(s, c)| (s[0], values[c.class]));
            Scores { table: Vec::new(), errors: Some(Errors::new(pairs)) }
        }
    };
    Ok(Tried { labels, cuts, shares, unusual, scores })
}

/// How unusual everything is that the model does not know: the normal test recordings first, then
/// all recordings with other labels. None of them was in training.
#[derive(Clone, Debug, Default)]
pub struct Spread {
    pub labels: Vec<String>,
    /// So many of the labels are normal.
    pub normal: usize,
    pub cuts: Vec<Cut>,
    pub unusual: Vec<f32>,
    /// Nothing unusual was set aside for the test, so it had to use recordings that may also have
    /// chosen the features or the settings.
    pub borrowed: bool,
}

impl Spread {
    /// The scores of what is normal and of what is not.
    pub fn sides(&self) -> (Vec<f32>, Vec<f32>) {
        let side = |normal: bool| {
            let mine = self.cuts.iter().zip(&self.unusual).filter(|(c, _)| (c.class < self.normal) == normal);
            mine.map(|(_, u)| *u).collect()
        };
        (side(true), side(false))
    }
}

/// Scores of the recordings that are set aside for the test.
pub fn spread(data: &Dataset, trained: &Trained) -> Result<Spread, String> {
    let model = &trained.model;
    let known = trained.normal();
    let mut labels: Vec<String> = known.to_vec();
    labels.extend(data.labels().into_keys().filter(|l| !known.contains(l)));
    let normal = known.len();
    let (len, stride) = (model.input.len, model.stride);
    let mut cuts = data.cut(&labels, len, stride, true);
    let mut borrowed = false;
    if !cuts.iter().any(|c| c.class >= normal) {
        cuts.extend(data.cut(&labels, len, stride, false).into_iter().filter(|c| c.class >= normal));
        borrowed = cuts.iter().any(|c| c.class >= normal);
    }
    cuts.retain(|c| data.recordings[c.recording].axes.len() == model.axes.len());
    let unusual = answers(data, model, &cuts)?.1;
    Ok(Spread { labels, normal, cuts, unusual, borrowed })
}

/// Scores of unusual recordings that are not set aside. Settings and borders are chosen with these,
/// never with those of the test.
pub fn examples_of_change(data: &Dataset, trained: &Trained) -> Result<Vec<f32>, String> {
    let model = &trained.model;
    let other: Vec<String> = data.labels().into_keys().filter(|l| !trained.normal().contains(l)).collect();
    let mut cuts = data.cut(&other, model.input.len, model.stride, false);
    cuts.retain(|c| data.recordings[c.recording].axes.len() == model.axes.len());
    Ok(answers(data, model, &cuts)?.1)
}

impl Trained {
    /// Labels that the model knows. Everything else should be unusual to it.
    pub fn normal(&self) -> &[String] {
        if self.model.goal() == Goal::Normal { &self.recipe.normal } else { &self.model.classes }
    }

    /// Changes how the model reacts, which needs no new training.
    pub fn react(&mut self, wanted: &Listening) {
        self.model.listening = reaction(self.model.goal(), &self.usual, wanted);
    }

    /// The network in full precision.
    pub fn network(&self) -> Result<Net, String> {
        let m = &self.model;
        if m.goal() == Goal::Normal {
            return Err("This model has no network, it only knows what is normal.".into());
        }
        let mut net = self.recipe.network(m.input.rate, m.input.axes, m.classes.len())?.1;
        if net.params.len() != self.params.len() {
            return Err("The saved weights do not fit the recipe.".into());
        }
        net.params.clone_from(&self.params);
        Ok(net)
    }
}

/// Short description of a network, for lists: `C16x3 P2 D24`.
pub fn shorthand(layers: &[Layer]) -> String {
    let words: Vec<String> = layers
        .iter()
        .filter_map(|l| match l {
            Layer::Dense { units } => Some(format!("D{units}")),
            Layer::Conv { filters, kernel } => Some(format!("C{filters}x{kernel}")),
            Layer::Separable { filters, kernel } => Some(format!("S{filters}x{kernel}")),
            Layer::Pool { size } => Some(format!("P{size}")),
            Layer::Average => Some("avg".into()),
            Layer::Dropout { .. } => None,
        })
        .collect();
    if words.is_empty() { "linear".into() } else { words.join(" ") }
}
