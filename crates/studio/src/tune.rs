//! Tries many recipes and keeps the ones that are worth it.
//!
//! The first few are picked at random. From then on every result counts: a Gaussian process guesses
//! how good a recipe will be from how good the ones like it were, and what is tried next is the one
//! that is most likely to beat the best so far.

use crate::build::{News, Trained, build, examples_of_change, shorthand};
use crate::cost::{self, Board, Cost};
use crate::data::Dataset;
use crate::recipe::{Goal, Recipe};
use rayon::prelude::*;
use reflexwright_engine::features::{Block, Movement, Sound, Spectrogram, Waveform};
use reflexwright_engine::net::Layer;
use reflexwright_engine::rng::Rng;
use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Clone, Debug)]
pub struct Try {
    /// Number in the order of the search. One that is trained again in full keeps it.
    pub number: usize,
    pub recipe: Recipe,
    pub accuracy: f32,
    pub loss: f32,
    pub cost: Cost,
    pub ms: f32,
    /// Stays within the limits and answers before the next one is due.
    pub fits: bool,
    /// How it came to be tried.
    pub origin: Origin,
    /// Trained for as long as the recipe says, not only for a short time.
    pub full: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Origin {
    /// The settings that were on the screen.
    Yours,
    Random,
    /// Picked because of the tries before it, with the worth that was expected.
    Learned(f32),
}

/// What the user can spend, and what counts.
#[derive(Clone, Debug, PartialEq)]
pub struct Budget {
    pub board: Board,
    /// Most bytes of memory and of flash.
    pub ram: usize,
    pub flash: usize,
    /// Longest time for an answer in milliseconds. 0 means until the next one is due.
    pub ms: f32,
    /// So much worse, as a share, may a model be that needs half of the memory.
    pub lean: f32,
}

impl Budget {
    /// Leaves some of the board to the rest of the program.
    pub fn of(board: &Board) -> Self {
        let most = |kb: usize| kb * 1024 * 6 / 10;
        Self { board: board.clone(), ram: most(board.ram_kb), flash: most(board.flash_kb), ms: 0.0, lean: 0.004 }
    }

    /// One number for how good a try is. More is better.
    pub fn worth(&self, t: &Try) -> f32 {
        t.accuracy - self.lean * (t.cost.ram as f32 / 1024.0).max(1.0).log2() - 0.05 * t.loss.min(1.0) - if t.fits { 0.0 } else { 0.5 }
    }

    /// Better first.
    pub fn order(&self, a: &Try, b: &Try) -> std::cmp::Ordering {
        self.worth(b).total_cmp(&self.worth(a))
    }
}

pub fn describe(recipe: &Recipe) -> String {
    let block = match &recipe.block {
        Block::Movement(m) => {
            let more = [(m.tilt, "tilt"), (m.extremes, "extremes"), (m.crossings, "crossings"), (m.quarters, "quarters"), (m.peak, "peak")];
            let more: String = more.iter().filter(|m| m.0).map(|m| format!(" {}", m.1)).collect();
            format!("movement {}{more}", if m.spectrum { format!("fft {}", m.fft) } else { "without spectrum".into() })
        }
        Block::Waveform(w) => format!("waveform {} steps", w.steps),
        Block::Spectrogram(s) => format!("spectrogram {}/{}", s.fft, s.hop),
        Block::Sound(s) if s.coefficients > 0 => format!("cepstrum {} of {}", s.coefficients, s.bands),
        Block::Sound(s) => format!("sound {} bands", s.bands),
    };
    let rest = match recipe.goal {
        Goal::Normal => {
            let watched = if recipe.watched.is_empty() { "all".into() } else { recipe.watched.len().to_string() };
            format!("{} {} groups, {watched} features", recipe.groups, if recipe.shaped { "shaped" } else { "round" })
        }
        _ => shorthand(&recipe.layers),
    };
    format!("{:.0} ms, {block}, {rest}", recipe.window_ms)
}

/// Makes recipes that fit the data.
struct Maker<'a> {
    base: &'a Recipe,
    start: Recipe,
    rate: f32,
    axes: usize,
    /// Lengths of windows, as a multiple of the usual one.
    windows: Vec<f32>,
}

impl<'a> Maker<'a> {
    fn new(base: &'a Recipe, rate: f32, axes: usize) -> Self {
        Self { base, start: Recipe::suggest(rate, axes), rate, axes, windows: vec![0.5, 0.75, 1.0, 1.25, 1.5, 2.0] }
    }

    fn sound(&self) -> bool {
        matches!(self.start.block, Block::Sound(_))
    }

    fn works(&self, r: &Recipe) -> bool {
        match r.goal {
            Goal::Normal => r.extractor(self.rate, self.axes).is_ok_and(|e| !r.shaped || e.channels <= reflexwright_engine::anomaly::SHAPED || !r.watched.is_empty()),
            _ => r.network(self.rate, self.axes, 2).is_ok(),
        }
    }

    fn window(&self, r: &mut Recipe, rng: &mut Rng) {
        self.length(r, self.windows[rng.below(self.windows.len())]);
    }

    fn length(&self, r: &mut Recipe, times: f32) {
        r.window_ms = (self.start.window_ms * times).round();
        r.stride_ms = self.base.stride_ms.min(r.window_ms / 2.0);
    }

    /// Leaves out windows that are so long that the recordings hardly give any.
    fn only_enough(&mut self, data: &Dataset) {
        let labels: Vec<String> = data.labels().into_iter().filter(|(l, a)| a.training_seconds > 0.0 && (self.base.goal != Goal::Normal || self.base.is_normal(l))).map(|l| l.0).collect();
        let enough = |times: &f32| {
            let mut r = self.start.clone();
            self.length(&mut r, *times);
            let Ok((input, stride)) = r.input(self.rate, self.axes) else { return false };
            let cuts = data.cut(&labels, input.len, stride, false);
            let least = (0..labels.len()).map(|c| cuts.iter().filter(|w| w.class == c).count()).min().unwrap_or(0);
            cuts.len() >= 24 && (self.base.goal != Goal::Kinds || least >= 6)
        };
        let good: Vec<f32> = self.windows.iter().copied().filter(enough).collect();
        if !good.is_empty() {
            self.windows = good;
        }
    }

    fn block(&self, r: &mut Recipe, rng: &mut Rng) {
        let mut coin = |of: usize| rng.below(of) == 0;
        let was = r.block.clone();
        if self.sound() {
            let coefficients = if coin(3) { 13 } else { 0 };
            let hop_ms = if coin(2) { 20.0 } else { 32.0 };
            let any_loudness = !coin(6);
            let bands = [16, 24, 32, 40][rng.below(4)];
            let high_hz = (self.rate * 0.475).min(7600.0);
            r.block = Block::Sound(Sound { bands, coefficients, frame_ms: 32.0, hop_ms, high_hz, any_loudness, ..Default::default() });
            return;
        }
        // What the axes contribute was decided by a person who knows them.
        let chosen = match &self.base.block {
            Block::Movement(m) => m.clone(),
            _ => Movement::default(),
        };
        // For watching, whole windows say more than steps.
        let kind = if r.goal == Goal::Normal { 0 } else { rng.below(4) };
        r.block = match kind {
            2 => {
                let fft = 16 << rng.below(3);
                Block::Spectrogram(Spectrogram { fft, hop: fft / 2 })
            }
            3 => Block::Waveform(Waveform { steps: [32, 64, 96][rng.below(3)] }),
            _ => {
                let mut on = |one_in: usize| rng.below(one_in) == 0;
                let (tilt, extremes, crossings, quarters, peak, plain) = (on(2), on(3), on(3), on(4), on(4), on(10));
                let fft = 16 << rng.below(5);
                Block::Movement(Movement { fft, tilt, extremes, crossings, quarters, peak, spectrum: !plain, shape: true, ..chosen })
            }
        };
        // A network for steps makes no sense on one row, and the other way round.
        if std::mem::discriminant(&was) != std::mem::discriminant(&r.block) {
            self.layers(r, rng);
        }
    }

    fn layers(&self, r: &mut Recipe, rng: &mut Rng) {
        r.layers.clear();
        let drop = [0.0, 0.1, 0.2, 0.3][rng.below(4)];
        let layers = &mut r.layers;
        if matches!(r.block, Block::Movement(_)) {
            for k in 0..rng.below(3) {
                if k > 0 && drop > 0.0 {
                    layers.push(Layer::Dropout { rate: drop });
                }
                layers.push(Layer::Dense { units: [[16, 24, 32, 48, 64], [8, 12, 16, 24, 32]][k][rng.below(5)] });
            }
            return;
        }
        let depth = 1 + rng.below(3);
        for k in 0..depth {
            let filters = [8, 12, 16, 24, 32][rng.below(5)];
            let kernel = [3, 5][rng.below(2)];
            layers.push(if k > 0 && rng.below(3) == 0 { Layer::Separable { filters, kernel } } else { Layer::Conv { filters, kernel } });
            if k + 1 < depth || rng.below(2) == 0 {
                layers.push(Layer::Pool { size: 2 });
            }
        }
        if drop > 0.0 {
            layers.push(Layer::Dropout { rate: drop });
        }
        layers.push(if rng.below(4) == 0 { Layer::Dense { units: 16 } } else { Layer::Average });
    }

    fn outline(&self, r: &mut Recipe, rng: &mut Rng) {
        (r.groups, r.shaped) = (1 + rng.below(8), rng.below(3) > 0);
    }

    fn training(&self, r: &mut Recipe, rng: &mut Rng) {
        r.training.rate = [0.001, 0.002, 0.004, 0.008][rng.below(4)];
        r.training.noise = [0.0, 0.05, 0.1, 0.2][rng.below(4)];
        r.variations = [0, 1, 2, 3][rng.below(4)];
    }

    fn random(&self, rng: &mut Rng) -> Recipe {
        loop {
            let mut r = self.base.clone();
            self.window(&mut r, rng);
            self.block(&mut r, rng);
            match r.goal {
                Goal::Normal => self.outline(&mut r, rng),
                _ => {
                    self.layers(&mut r, rng);
                    if rng.below(2) == 0 {
                        self.training(&mut r, rng);
                    }
                }
            }
            if self.works(&r) {
                return r;
            }
        }
    }

    /// One or two things about it are different.
    fn like(&self, recipe: &Recipe, rng: &mut Rng) -> Recipe {
        for _ in 0..20 {
            let mut r = recipe.clone();
            for _ in 0..1 + rng.below(2) {
                match rng.below(4) {
                    0 => self.window(&mut r, rng),
                    1 => self.block(&mut r, rng),
                    _ if r.goal == Goal::Normal => self.outline(&mut r, rng),
                    2 => self.layers(&mut r, rng),
                    _ => self.training(&mut r, rng),
                }
            }
            if self.works(&r) {
                return r;
            }
        }
        self.random(rng)
    }

    /// A recipe as a point: recipes that are close to each other should do about equally well.
    fn point(&self, r: &Recipe) -> Vec<f32> {
        let log = |v: f32, low: f32, high: f32| ((v.max(1e-6) / low).log2() / (high / low).log2()).clamp(-0.5, 1.5);
        let yes = |b: bool| if b { 1.0 } else { 0.0 };
        let mut p = vec![log(r.window_ms / self.start.window_ms, 0.5, 2.0)];
        // Which kind it is, then its own numbers. Those of the other kinds stay in the middle.
        let mut own = [0.0f32; 14];
        match &r.block {
            Block::Movement(m) => {
                own[0] = 1.0;
                own[4] = log(m.fft as f32, 16.0, 256.0);
                for (k, on) in [m.spectrum, m.tilt, m.extremes, m.crossings, m.quarters, m.peak].into_iter().enumerate() {
                    own[5 + k] = 0.5 * yes(on);
                }
            }
            Block::Waveform(w) => (own[1], own[4]) = (1.0, log(w.steps as f32, 16.0, 128.0)),
            Block::Spectrogram(s) => (own[2], own[4]) = (1.0, log(s.fft as f32, 16.0, 256.0)),
            Block::Sound(s) => {
                (own[3], own[4]) = (1.0, log(s.bands as f32, 12.0, 48.0));
                (own[11], own[12], own[13]) = (yes(s.coefficients > 0), log(s.hop_ms, 10.0, 40.0), 0.5 * yes(s.any_loudness));
            }
        }
        p.extend(own);
        if r.goal == Goal::Normal {
            p.extend([log(r.groups as f32, 1.0, 8.0), yes(r.shaped)]);
            return p;
        }
        let (mut depth, mut width, mut parted, mut pools, mut drop) = (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for l in &r.layers {
            match *l {
                Layer::Dense { units } => (depth, width) = (depth + 1.0, width + (units as f32).log2()),
                Layer::Conv { filters, .. } => (depth, width) = (depth + 1.0, width + (filters as f32).log2()),
                Layer::Separable { filters, .. } => (depth, width, parted) = (depth + 1.0, width + (filters as f32).log2(), parted + 1.0),
                Layer::Pool { .. } => pools += 1.0,
                Layer::Dropout { rate } => drop = drop.max(rate),
                Layer::Average => pools += 0.5,
            }
        }
        let mean = if depth > 0.0 { width / depth } else { 2.0 };
        p.extend([depth / 3.0, (mean - 2.0) / 4.0, parted / 3.0, pools / 3.0, drop * 2.0]);
        p.extend([log(r.training.rate, 0.001, 0.008), r.training.noise * 4.0, r.variations as f32 / 4.0]);
        p
    }
}

/// Guesses the worth of a point from the worth of others.
struct Guess {
    points: Vec<Vec<f32>>,
    /// How much every number of a point matters. Most things about a recipe hardly do.
    weights: Vec<f32>,
    /// The lower triangle that belongs to the likeness of all points.
    root: Vec<Vec<f64>>,
    pull: Vec<f64>,
    middle: f64,
    spread: f64,
}

/// Rough enough for things that jump: the Matérn kernel of 3/2, from the square of a distance.
fn likeness(far: f32) -> f64 {
    let d = (3.0 * far.max(0.0) as f64).sqrt();
    (1.0 + d) * (-d).exp()
}

/// How likely the results are if this is how far apart the recipes are, with what follows from it.
fn explain(far: &[Vec<f32>], y: &[f64], noise: f64) -> Option<(f64, Vec<Vec<f64>>, Vec<f64>)> {
    let n = y.len();
    let mut root: Vec<Vec<f64>> = Vec::with_capacity(n);
    for (i, far) in far.iter().enumerate() {
        let mut row: Vec<f64> = Vec::with_capacity(i + 1);
        for j in 0..i {
            let s: f64 = row.iter().zip(&root[j]).map(|(a, b)| a * b).sum();
            row.push((likeness(far[j]) - s) / root[j][j]);
        }
        let left = 1.0 + noise - row.iter().map(|v| v * v).sum::<f64>();
        if left <= 1e-9 {
            return None;
        }
        row.push(left.sqrt());
        root.push(row);
    }
    let half = ahead(&root, y);
    let likely = -0.5 * half.iter().map(|h| h * h).sum::<f64>() - (0..n).map(|i| root[i][i].ln()).sum::<f64>();
    Some((likely, root, half))
}

impl Guess {
    fn new(points: Vec<Vec<f32>>, worth: &[f32]) -> Option<Self> {
        let n = worth.len();
        let middle = worth.iter().map(|w| *w as f64).sum::<f64>() / n as f64;
        let spread = (worth.iter().map(|w| (*w as f64 - middle).powi(2)).sum::<f64>() / n as f64).sqrt().max(1e-6);
        let y: Vec<f64> = worth.iter().map(|w| (*w as f64 - middle) / spread).collect();
        let square = |i: usize, j: usize, k: usize| (points[i][k] - points[j][k]).powi(2);
        // First as if everything mattered equally: the reach and the noise that explain the results best.
        let plain: Vec<Vec<f32>> = (0..n).map(|i| (0..i).map(|j| (0..points[i].len()).map(|k| square(i, j, k)).sum()).collect()).collect();
        let scaled = |weight: f32| plain.iter().map(|r| r.iter().map(|v| v * weight).collect()).collect::<Vec<Vec<f32>>>();
        let mut best: Option<(f64, f32, f64)> = None;
        for weight in [0.1, 0.3, 1.0, 3.0, 10.0] {
            let far = scaled(weight);
            for noise in [0.003, 0.03, 0.2] {
                let Some((likely, ..)) = explain(&far, &y, noise) else { continue };
                if best.is_none_or(|b| likely > b.0) {
                    best = Some((likely, weight, noise));
                }
            }
        }
        let (mut most, weight, noise) = best?;
        // Then one property after the other, as long as the results become easier to explain. Every
        // step away from the others costs a little, or chance would decide after a few tries.
        let mut far = scaled(weight);
        let mut steps = vec![0i32; points[0].len()];
        let price = |step: i32| 0.25 * (step * step) as f64;
        let size = |step: i32| weight * 4f32.powi(step);
        for _ in 0..3 {
            let before = most;
            for k in 0..steps.len() {
                for to in [steps[k] - 1, steps[k] + 1] {
                    let change = size(to) - size(steps[k]);
                    let moved: Vec<Vec<f32>> =
                        far.iter().enumerate().map(|(i, r)| r.iter().enumerate().map(|(j, v)| v + change * square(i, j, k)).collect()).collect();
                    let Some((likely, ..)) = explain(&moved, &y, noise) else { continue };
                    let rest: f64 = steps.iter().enumerate().filter(|(o, _)| *o != k).map(|(_, s)| price(*s)).sum();
                    if likely - rest - price(to) > most + 1e-6 {
                        (most, far, steps[k]) = (likely - rest - price(to), moved, to);
                        break;
                    }
                }
            }
            if most - before < 0.05 {
                break;
            }
        }
        let (_, root, mut pull) = explain(&far, &y, noise)?;
        for i in (0..n).rev() {
            let s: f64 = (i + 1..n).map(|k| root[k][i] * pull[k]).sum();
            pull[i] = (pull[i] - s) / root[i][i];
        }
        Some(Self { weights: steps.into_iter().map(size).collect(), points, root, pull, middle, spread })
    }

    /// The expected worth of a point and how far off that may be.
    fn at(&self, point: &[f32]) -> (f64, f64) {
        let far = |p: &Vec<f32>| p.iter().zip(point).zip(&self.weights).map(|((a, b), w)| w * (a - b) * (a - b)).sum::<f32>();
        let like: Vec<f64> = self.points.iter().map(|p| likeness(far(p))).collect();
        let mean: f64 = like.iter().zip(&self.pull).map(|(l, p)| l * p).sum();
        let known: f64 = ahead(&self.root, &like).iter().map(|v| v * v).sum();
        (mean * self.spread + self.middle, (1.0 - known).max(1e-9).sqrt() * self.spread)
    }
}

/// Solves a lower triangle from the top.
fn ahead(root: &[Vec<f64>], y: &[f64]) -> Vec<f64> {
    let mut out: Vec<f64> = Vec::with_capacity(y.len());
    for (row, y) in root.iter().zip(y) {
        let s: f64 = row.iter().zip(&out).map(|(r, o)| r * o).sum();
        out.push((y - s) / row[out.len()]);
    }
    out
}

/// How much better than `best` a guess is likely to be, on average.
fn gain((mean, off): (f64, f64), best: f64) -> f64 {
    let z = (mean - best) / off;
    let bell = (-0.5 * z * z).exp() / (2.0 * std::f64::consts::PI).sqrt();
    // The share below z of a normal distribution, by the logistic curve that is closest to it.
    let below = 1.0 / (1.0 + (-1.702 * z).exp());
    off * (z * below + bell)
}

/// What to try next, after `known` recipes with their worth.
fn next(maker: &Maker, known: &[(Recipe, f32)], seen: &HashSet<String>, rng: &mut Rng) -> (Recipe, Origin) {
    let random = |rng: &mut Rng| {
        // With very few possibilities they may all have been tried.
        let fresh = (0..200).map(|_| maker.random(rng)).find(|r| !seen.contains(&key(r)));
        (fresh.unwrap_or_else(|| maker.random(rng)), Origin::Random)
    };
    if known.len() < 5 {
        return random(rng);
    }
    let Some(guess) = Guess::new(known.iter().map(|k| maker.point(&k.0)).collect(), &known.iter().map(|k| k.1).collect::<Vec<_>>()) else {
        return random(rng);
    };
    let mut ranked: Vec<&(Recipe, f32)> = known.iter().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut pool: Vec<Recipe> = (0..200).map(|_| maker.random(rng)).collect();
    for (r, _) in ranked.iter().take(5) {
        pool.extend((0..50).map(|_| maker.like(r, rng)));
    }
    pool.retain(|r| !seen.contains(&key(r)));
    let best = ranked[0].1 as f64;
    let judged = pool.into_par_iter().map(|r| {
        let at = guess.at(&maker.point(&r));
        (gain(at, best), at.0, r)
    });
    match judged.max_by(|a, b| a.0.total_cmp(&b.0)) {
        Some((_, expected, r)) => (r, Origin::Learned(expected as f32)),
        None => random(rng),
    }
}

/// Tells recipes apart.
fn key(r: &Recipe) -> String {
    format!("{} {:?} {} {}", describe(r), r.block, r.training.rate, r.training.noise * 100.0 + r.variations as f32)
}

pub fn judge(data: &Dataset, trained: &Trained, budget: &Budget) -> Result<Try, String> {
    let cost = cost::of(&trained.model)?;
    let ms = budget.board.time(&cost);
    let every = trained.model.stride as f32 / trained.model.input.rate * 1000.0;
    let fits = cost.ram <= budget.ram && cost.flash <= budget.flash && ms < if budget.ms > 0.0 { budget.ms.min(every) } else { every };
    let (accuracy, loss) = match trained.recipe.goal {
        Goal::Normal => {
            // Held back windows against unusual ones, both from outside of the test.
            apart(&trained.usual, &examples_of_change(data, trained)?)
        }
        _ => (trained.held.accuracy(), trained.epochs.iter().map(|e| e.held_loss).fold(f32::MAX, f32::min)),
    };
    Ok(Try { number: 0, recipe: trained.recipe.clone(), accuracy, loss, cost, ms, fits, origin: Origin::Random, full: false })
}

/// How often something that is not normal scores higher than something that is, and how close the
/// two come to each other, from 0 to 1.
pub fn apart(usual: &[f32], strange: &[f32]) -> (f32, f32) {
    if usual.is_empty() || strange.is_empty() {
        return (0.0, 1.0);
    }
    let sorted = |v: &[f32]| {
        let mut v = v.to_vec();
        v.sort_by(f32::total_cmp);
        v
    };
    let (usual, strange) = (sorted(usual), sorted(strange));
    let above: usize = strange.iter().map(|s| usual.partition_point(|u| u < s)).sum();
    let high = usual[(usual.len() as f32 * 0.99) as usize];
    let low = strange[strange.len() / 20];
    (above as f32 / (usual.len() * strange.len()) as f32, (high / low.max(1e-6)).min(1.0))
}

/// Tries `count` recipes for a short time each, and trains the best three of them in full.
pub fn search(
    data: &Dataset,
    base: &Recipe,
    quiet: &[String],
    budget: &Budget,
    count: usize,
    stop: &AtomicBool,
    mut found: impl FnMut(Result<Try, String>),
) -> Result<(), String> {
    let (rate, axes) = data.format()?;
    if base.goal == Goal::Normal && !data.labels().iter().any(|(l, a)| !base.is_normal(l) && a.training_seconds > 0.0) {
        return Err("To compare settings, the tuner needs recordings of something that is not normal, and some of them outside of the test.".into());
    }
    let mut maker = Maker::new(base, rate, axes.len());
    maker.only_enough(data);
    let mut rng = Rng::new(base.training.seed ^ 0x7e57);
    let mut known: Vec<(Recipe, f32)> = Vec::new();
    let mut good: Vec<Try> = Vec::new();
    let mut seen = HashSet::new();
    let random = (count / 5).clamp(5, 20);
    for number in 1..=count {
        if stop.load(Ordering::Relaxed) {
            return Ok(());
        }
        let (recipe, origin) = match number {
            1 if maker.works(base) => (base.clone(), Origin::Yours),
            _ if number <= random => next(&maker, &[], &seen, &mut rng),
            _ => next(&maker, &known, &seen, &mut rng),
        };
        seen.insert(key(&recipe));
        let mut short = recipe.clone();
        short.training.epochs = short.training.epochs.min(25);
        short.training.patience = 6;
        let result = build(data, &short, "try", quiet, stop, |_: News| {}).and_then(|t| judge(data, &t, budget)).map(|t| {
            let full = recipe.goal == Goal::Normal;
            Try { number, origin, full, recipe: Recipe { normal: base.normal.clone(), ..recipe.clone() }, ..t }
        });
        // One that cannot be built is as bad as the worst, so nothing like it is tried again.
        let worst = known.iter().map(|k| k.1).fold(0.5, f32::min);
        known.push((recipe, result.as_ref().map_or(worst, |t| budget.worth(t))));
        good.extend(result.iter().cloned());
        found(result);
    }
    good.sort_by(|a, b| budget.order(a, b));
    for t in good.into_iter().take(3).filter(|t| !t.full) {
        if stop.load(Ordering::Relaxed) {
            return Ok(());
        }
        let again = build(data, &t.recipe, "try", quiet, stop, |_: News| {}).and_then(|b| judge(data, &b, budget));
        found(again.map(|a| Try { accuracy: a.accuracy, loss: a.loss, full: true, ..t }));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guesses_between_what_it_knows() {
        let f = |x: f32| (x * 3.0).sin();
        let points: Vec<Vec<f32>> = (0..12).map(|i| vec![i as f32 / 6.0]).collect();
        let worth: Vec<f32> = points.iter().map(|p| f(p[0])).collect();
        let g = Guess::new(points, &worth).unwrap();
        for x in [0.25, 0.9, 1.4] {
            let (mean, off) = g.at(&[x]);
            assert!((mean as f32 - f(x)).abs() < 0.15, "{x}: {mean} instead of {}", f(x));
            assert!(off < 0.4);
        }
        assert!(g.at(&[9.0]).1 > 0.5, "far away it knows nothing");
    }

    /// A made-up truth about recipes, to see whether the search learns from it, without any training.
    fn truth(maker: &Maker, r: &Recipe) -> f32 {
        let p = maker.point(r);
        let bend = |v: f32, at: f32| 1.0 - (v - at) * (v - at);
        0.4 * bend(p[0], 0.7) + 0.5 * p[1] + 0.3 * bend(p[5], 0.5) + 0.25 * bend(p[16], 0.4) + 0.2 * bend(p[21], 0.3) - 0.2 * p[9]
    }

    /// How far the best of the first tries stays below the best there is, on average.
    fn missing(learn: bool, after: [usize; 3]) -> [f32; 3] {
        let base = Recipe::suggest(100.0, 3);
        let maker = Maker::new(&base, 100.0, 3);
        let mut rng = Rng::new(99);
        let top = (0..60_000).map(|_| truth(&maker, &maker.random(&mut rng))).fold(f32::MIN, f32::max);
        let runs: Vec<[f32; 3]> = (0..12u64)
            .into_par_iter()
            .map(|seed| {
                let mut rng = Rng::new(seed);
                let (mut known, mut seen) = (Vec::new(), HashSet::new());
                for k in 0..after[2] {
                    let (r, _) = next(&maker, if learn && k >= 8 { &known } else { &[] }, &seen, &mut rng);
                    seen.insert(key(&r));
                    let worth = truth(&maker, &r);
                    known.push((r, worth));
                }
                after.map(|n| top - known[..n].iter().map(|k| k.1).fold(f32::MIN, f32::max))
            })
            .collect();
        [0, 1, 2].map(|k| runs.iter().map(|r| r[k]).sum::<f32>() / runs.len() as f32)
    }

    #[test]
    fn learning_beats_luck() {
        let (learned, lucky) = (missing(true, [15, 25, 40]), missing(false, [15, 25, 40]));
        println!("missing after 15, 25 and 40 tries: {learned:.3?} learned, {lucky:.3?} at random");
        assert!(learned[1] < lucky[1] * 0.6 && learned[2] < lucky[2] * 0.6, "{learned:?} {lucky:?}");
    }

    #[test]
    fn makes_recipes_for_every_sensor_and_goal() {
        let mut rng = Rng::new(3);
        for (rate, axes) in [(10.0, 2), (100.0, 3), (1600.0, 3), (16_000.0, 1)] {
            for goal in Goal::ALL {
                let mut base = Recipe::suggest(rate, axes);
                base.aim(goal);
                let maker = Maker::new(&base, rate, axes);
                let mut kinds = HashSet::new();
                let mut r = maker.random(&mut rng);
                for _ in 0..60 {
                    r = if rng.below(2) == 0 { maker.random(&mut rng) } else { maker.like(&r, &mut rng) };
                    assert!(maker.works(&r) && r.goal == goal);
                    assert!(maker.point(&r).iter().all(|v| (-1.0..=2.0).contains(v)), "{:?}", maker.point(&r));
                    kinds.insert(describe(&r));
                }
                assert!(kinds.len() > 20, "{}", kinds.len());
            }
        }
    }

    /// The test is worth nothing if its recordings took part in a choice before.
    #[test]
    fn recordings_of_the_test_choose_nothing() {
        let mut data = crate::examples::dataset(crate::simulate::Scene::Machine, 5, 3.0);
        let mut recipe = Recipe::suggest(1600.0, 3);
        recipe.aim(Goal::Normal);
        recipe.normal = vec!["off".into(), "healthy".into()];
        let all = |data: &Dataset| {
            let picks = crate::watch::suggest(data, &recipe, 8).unwrap();
            let mut tries = Vec::new();
            let budget = Budget::of(&crate::cost::BOARDS[0]);
            search(data, &recipe, &[], &budget, 8, &AtomicBool::new(false), |t| tries.push(t.unwrap())).unwrap();
            (picks, tries.iter().map(|t| (describe(&t.recipe), t.accuracy, t.loss)).collect::<Vec<_>>())
        };
        let before = all(&data);
        let mut changed = 0;
        for r in data.recordings.iter_mut().filter(|r| r.test) {
            r.samples = std::sync::Arc::new(r.samples.iter().map(|v| v * 3.0 + 1.0).collect());
            changed += 1;
        }
        assert!(changed >= 4);
        assert_eq!(before, all(&data));
    }

    #[test]
    fn normal_and_strange_are_told_apart() {
        assert_eq!(apart(&[0.1, 0.5, 1.0], &[2.0, 4.0]).0, 1.0);
        assert_eq!(apart(&[0.1, 3.0], &[2.0]).0, 0.5);
        assert_eq!(apart(&[0.1], &[]), (0.0, 1.0));
    }
}
