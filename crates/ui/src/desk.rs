//! Everything the window knows, and the commands that change it.

use crate::command::{COMMANDS, quote, words};
use crate::lazy::Lazy;
use crate::live::{Live, News as LiveNews, Take};
use crate::theme;
use crate::views::map::Turn;
use reflexwright_engine::anomaly::{border, summaries};
use reflexwright_engine::features::{Block, Sound, Spectrogram, Waveform};
use reflexwright_engine::listen::Listening;
use reflexwright_engine::train::Epoch;
use reflexwright_studio::build::{self, News, Scores, Spread, Trained};
use reflexwright_studio::cost::{BOARDS, Board, Core, Cost, Planned};
use reflexwright_studio::data::{Cut, Dataset, Recording, Span, events, resample};
use reflexwright_studio::device::{self, Source};
use reflexwright_studio::export::sketch::{Kind as SensorKind, collect, fingerprint};
use reflexwright_studio::export::{self, Checks, Kit, Sensor, Target, Verdict};
use reflexwright_studio::import::{Item, Look, Options, Read, Role};
use reflexwright_studio::model::{Answer, Model};
use reflexwright_studio::player::Player;
use reflexwright_studio::project::{self, Project};
use reflexwright_studio::recipe::{Goal, Recipe, number as number_of, read_layers};
use reflexwright_studio::rehearse::{self, Alarm, Found, Half, Happening, Outcome};
use reflexwright_studio::simulate::{Scene, Simulator};
use reflexwright_studio::tune::{self, Budget, Try};
use reflexwright_studio::verify::{self, Language, Proof};
use reflexwright_studio::watch::{self, Pick};
use reflexwright_studio::{cost, examples, explore, import};
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::Instant;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum View {
    #[default]
    Live,
    Recording,
    Features,
    Training,
    Map,
    Tuner,
    Test,
    Deploy,
}

impl View {
    pub const ALL: [(View, &'static str); 8] = [
        (View::Live, "Live"),
        (View::Recording, "Recording"),
        (View::Features, "Features"),
        (View::Training, "Training"),
        (View::Map, "Map"),
        (View::Tuner, "Tuner"),
        (View::Test, "Test"),
        (View::Deploy, "Deploy"),
    ];
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Command,
    Info,
    Good,
    Bad,
    Event,
    Device,
}

pub struct Entry {
    /// Seconds since the start.
    pub at: f32,
    pub kind: Kind,
    pub text: String,
}

/// Results of the test recordings.
pub struct Tested {
    pub build: usize,
    /// What the class of a cut means.
    pub labels: Vec<String>,
    pub cuts: Vec<Cut>,
    pub shares: Vec<Vec<f32>>,
    pub scores: Scores,
    pub sweep: Vec<(f32, Outcome)>,
    pub takes: Vec<rehearse::Take>,
    /// Only for models that know what is normal: how unusual everything else is, and what every
    /// recording led to.
    pub spread: Spread,
    pub alarms: Vec<Alarm>,
    /// Scores of unusual recordings that are not part of the test, to choose the border with.
    pub others: Vec<f32>,
    pub revision: u64,
}

/// Two long streams made of the test recordings. On one the settings are chosen, on the other they
/// have to prove themselves.
pub struct Rehearsal {
    pub build: usize,
    pub stages: [Stage; 2],
    /// Settings with what they lead to in the first stream.
    pub found: Vec<Found>,
    /// There were too few recordings for two streams without a common one.
    pub shared: bool,
}

pub struct Stage {
    /// Holds only the stream.
    pub data: Dataset,
    pub takes: Vec<rehearse::Take>,
    pub outcome: Outcome,
    pub happenings: Vec<Happening>,
}

impl Stage {
    fn judge(&mut self, model: &Model, listening: &Listening) {
        self.outcome = rehearse::judge(&self.data, model, &self.takes, listening);
        self.happenings = rehearse::happenings(&self.data, model, &self.takes, listening);
    }

    pub fn recording(&self) -> &Recording {
        &self.data.recordings[0]
    }
}

/// Asks what the columns of a table mean, before it is read.
pub struct Columns {
    pub items: Vec<Item>,
    pub path: PathBuf,
    pub look: Look,
    pub rate: f32,
}

/// All windows as points.
pub struct Cloud {
    pub build: usize,
    /// What the class of a cut means.
    pub labels: Vec<String>,
    pub cuts: Vec<Cut>,
    pub points: Vec<[f32; 3]>,
    /// Whether the model is right about each of them.
    pub right: Vec<bool>,
}

pub enum Done {
    Trained(Box<Trained>),
    Tuned,
    Tested(Box<Tested>),
    Rehearsed(Box<Rehearsal>),
    Mapped(Cloud),
    Watched(Vec<Pick>),
    Proved(Vec<(Language, Result<Proof, String>)>),
    Imported(Vec<Result<Read, String>>),
}

pub enum Note {
    News(News),
    Try(Box<Result<Try, String>>),
    Done(Result<Done, String>),
}

/// Something that takes a while. Only one runs at a time.
pub struct Job {
    pub name: &'static str,
    pub started: Instant,
    notes: Receiver<Note>,
    stop: Arc<AtomicBool>,
    /// From 0 to 1, if it is known.
    pub progress: Option<f32>,
    steps: usize,
    /// So many of the steps are done.
    done: usize,
}

/// Serial ports with what is behind them, and microphones.
type Devices = (Vec<(String, String)>, Vec<String>);

/// A board that is being described.
#[derive(Default)]
pub struct Draft {
    pub name: String,
    pub core: usize,
    pub mhz: f32,
    pub ram_kb: usize,
    pub flash_kb: usize,
}

/// Features of the training windows, summed up for every class.
pub struct Fingerprints {
    pub names: Vec<String>,
    pub classes: Vec<String>,
    pub steps: usize,
    pub channels: usize,
    pub means: Vec<Vec<f32>>,
    pub counts: Vec<usize>,
    /// How well each channel tells the classes apart.
    pub telling: Vec<f32>,
    /// Axis, place among the channels and Hz per step of every spectrum of a movement.
    pub spectra: Vec<(String, std::ops::Range<usize>, f32)>,
}

struct Snapshot {
    data: Dataset,
    quiet: Vec<String>,
}

pub struct Desk {
    pub project: Project,
    pub dirty: bool,
    pub view: View,
    pub live: Live,
    pub journal: Vec<Entry>,
    pub job: Option<Job>,
    queue: VecDeque<String>,
    /// Id of the selected recording.
    pub selected: Option<u64>,
    /// More of them that commands apply to as well.
    pub also: Vec<u64>,
    /// Number of the selected label in it.
    pub span: Option<usize>,
    /// Selected part of it, in readings.
    pub range: Option<(usize, usize)>,
    /// Visible part of it.
    pub zoom: [f64; 2],
    /// Where the features are taken from.
    pub cursor: usize,
    pub label: String,
    pub take_seconds: f32,
    pub live_seconds: f32,
    pub board: usize,
    /// The ones that are built in, and then those of the user.
    pub boards: Vec<Board>,
    pub draft: Option<Draft>,
    /// Limits of the user for the tuner: memory, flash, time and how much less memory counts.
    pub limits: Option<(usize, usize, f32, f32)>,
    /// Progress of the training that runs now.
    pub epochs: Vec<Epoch>,
    pub tries: Vec<Try>,
    pub tested: Option<Tested>,
    pub rehearsal: Option<Rehearsal>,
    /// The second page of the test.
    pub streams: bool,
    /// The test shows groups instead of labels.
    pub by_group: bool,
    pub player: Option<Player>,
    /// Lets only the time run instead of playing sound, for tests.
    pub mute: bool,
    pub columns: Option<Columns>,
    roles: HashMap<String, Vec<Role>>,
    pub cloud: Option<Cloud>,
    pub turn: Turn,
    pub proofs: Vec<(usize, Language, Result<Proof, String>)>,
    /// What a board says about its own check, with the build it is about.
    pub verdict: Option<(usize, Verdict)>,
    /// The sketch that is being chosen: sensor and readings per second.
    pub sketch: Option<(Sensor, f32)>,
    pub target: Target,
    pub file: usize,
    /// Rises with every change of the data.
    pub revision: u64,
    undo: Vec<Snapshot>,
    redo: Vec<Snapshot>,
    model: Option<(usize, Arc<Model>)>,
    pub cost: Option<(usize, Cost)>,
    pub planned: Lazy<String, Result<Planned, String>>,
    pub prints: Lazy<(u64, String), Result<Fingerprints, String>>,
    pub played: Lazy<(u64, usize), Vec<Answer>>,
    pub spectrum: Option<(u64, crate::plot::Spectrum)>,
    pub glass: Option<(usize, crate::views::training::Glass)>,
    pub eye: Option<(usize, crate::views::watch::Eye)>,
    traces: Option<[Vec<f32>; 4]>,
    /// The window wants to close, but something is not saved.
    pub closing: bool,
    /// Small curves for the list of recordings.
    pub shapes: HashMap<(u64, usize), Vec<f32>>,
    /// Number of the try that is chosen in the tuner.
    pub chosen: Option<usize>,
    pub code: Option<(usize, Target, Vec<export::File>)>,
    pub cross: Option<f64>,
    pub ports: Vec<(String, String)>,
    pub microphones: Vec<String>,
    looking: Option<Receiver<Devices>>,
    pub line: String,
    pub typed: Vec<String>,
    pub recall: Option<usize>,
    pub filter: String,
    pub layers: String,
    /// Asks for files with the dialogs of the system. Off in scripts and tests.
    pub dialogs: bool,
    /// Where projects are kept.
    pub home: PathBuf,
    started: Instant,
    /// Set by a command that failed, for scripts.
    pub failed: bool,
}

impl Desk {
    pub fn new(home: PathBuf) -> Self {
        let project = Project::new(home.join("Untitled"), "Untitled");
        let layers = reflexwright_studio::recipe::write_layers(&project.recipe.layers);
        let own = project::own_boards(&home);
        let mut desk = Self {
            project,
            dirty: false,
            view: View::Live,
            live: Live::default(),
            journal: Vec::new(),
            job: None,
            queue: VecDeque::new(),
            selected: None,
            also: Vec::new(),
            span: None,
            range: None,
            zoom: [0.0, 1.0],
            cursor: 0,
            label: String::new(),
            take_seconds: 10.0,
            live_seconds: 8.0,
            board: 0,
            boards: BOARDS.iter().cloned().chain(own.iter().flatten().cloned()).collect(),
            draft: None,
            limits: None,
            epochs: Vec::new(),
            tries: Vec::new(),
            tested: None,
            rehearsal: None,
            streams: false,
            by_group: false,
            player: None,
            mute: false,
            columns: None,
            roles: HashMap::new(),
            cloud: None,
            turn: Turn::default(),
            proofs: Vec::new(),
            verdict: None,
            sketch: None,
            target: Target::Arduino,
            file: 0,
            revision: 0,
            undo: Vec::new(),
            redo: Vec::new(),
            model: None,
            cost: None,
            planned: Lazy::default(),
            prints: Lazy::default(),
            played: Lazy::default(),
            spectrum: None,
            glass: None,
            eye: None,
            traces: None,
            closing: false,
            shapes: Default::default(),
            chosen: None,
            code: None,
            cross: None,
            ports: Vec::new(),
            microphones: Vec::new(),
            looking: None,
            line: String::new(),
            typed: Vec::new(),
            recall: None,
            filter: String::new(),
            layers,
            dialogs: true,
            home,
            started: Instant::now(),
            failed: false,
        };
        desk.info(format!("Reflexwright {}. Type help for all commands.", env!("CARGO_PKG_VERSION")));
        if let Err(e) = own {
            desk.bad(e);
        }
        desk.look_for_devices();
        desk
    }

    // Journal

    pub fn write(&mut self, kind: Kind, text: impl Into<String>) {
        let at = self.started.elapsed().as_secs_f32();
        self.journal.push(Entry { at, kind, text: text.into() });
        if self.journal.len() > 5000 {
            self.journal.drain(..1000);
        }
    }

    pub fn info(&mut self, text: impl Into<String>) {
        self.write(Kind::Info, text);
    }

    pub fn bad(&mut self, text: impl Into<String>) {
        self.failed = true;
        self.write(Kind::Bad, text);
    }

    // What others look up

    pub fn color(&self, label: &str) -> egui::Color32 {
        if self.project.recipe.goal == Goal::Number
            && let Some(v) = number_of(label)
        {
            let all = self.project.order.iter().filter_map(|l| number_of(l));
            let (low, high) = all.fold((v, v), |(a, b), v| (a.min(v), b.max(v)));
            return theme::amount((v - low) / (high - low).max(1e-9));
        }
        if self.project.quiet.iter().any(|q| q == label) {
            return theme::NOTHING;
        }
        let place = self.project.order.iter().filter(|l| !self.project.quiet.contains(l)).position(|l| l == label);
        place.and_then(|p| theme::CLASSES.get(p)).copied().unwrap_or(theme::NOTHING)
    }

    pub fn board(&self) -> &Board {
        self.boards.get(self.board).unwrap_or(&BOARDS[0])
    }

    pub fn recording(&self) -> Option<&Recording> {
        let id = self.selected?;
        if let Some(k) = stage_of(id) {
            return Some(self.rehearsal.as_ref()?.stages[k].recording());
        }
        self.project.data.recordings.iter().find(|r| r.id == id)
    }

    /// Everything that is selected in the list.
    pub fn marked(&self) -> Vec<u64> {
        let first = self.selected.filter(|id| stage_of(*id).is_none());
        first.into_iter().chain(self.also.iter().copied().filter(|id| Some(*id) != self.selected)).collect()
    }

    /// Refuses commands that change a recording, if there is none to change.
    fn own(&self) -> Result<(), String> {
        match self.selected {
            Some(id) if stage_of(id).is_some() => Err("This stream was made for the rehearsal. Change the recordings that it is made of.".into()),
            Some(_) => Ok(()),
            None => Err("Select a recording first.".into()),
        }
    }

    fn change(&mut self, ids: &[u64], mut change: impl FnMut(&mut Recording)) {
        self.remember();
        for r in self.project.data.recordings.iter_mut().filter(|r| ids.contains(&r.id)) {
            change(r);
        }
    }

    /// A short piece of every simulated sensor, for the first page.
    pub fn traces(&mut self) -> &[Vec<f32>; 4] {
        self.traces.get_or_insert_with(|| {
            [(Scene::Wrist, 1, 4.0), (Scene::Machine, 3, 0.35), (Scene::Room, 1, 5.0), (Scene::Pump, 6, 0.6)].map(|(scene, class, seconds)| {
                let mut out = Vec::new();
                Simulator::new(scene, class, 5).read((scene.rate() * seconds) as usize, &mut out);
                out
            })
        })
    }

    fn recording_mut(&mut self) -> Option<&mut Recording> {
        let id = self.selected?;
        self.project.data.recordings.iter_mut().find(|r| r.id == id)
    }

    pub fn trained(&self) -> Option<(usize, &Trained)> {
        let i = self.project.active?;
        Some((i, self.project.builds.get(i)?))
    }

    /// The active model, shared with whoever needs it for longer.
    pub fn model(&mut self) -> Option<(usize, Arc<Model>)> {
        let i = self.project.active?;
        if self.model.as_ref().is_none_or(|m| m.0 != i) {
            self.model = Some((i, Arc::new(self.project.builds.get(i)?.model.clone())));
        }
        self.model.clone()
    }

    pub fn budget(&self) -> Budget {
        let mut out = Budget::of(self.board());
        if let Some((ram, flash, ms, lean)) = self.limits {
            (out.ram, out.flash, out.ms, out.lean) = (ram, flash, ms, lean);
        }
        out
    }

    /// Rate and number of axes of the data, or of the sensor while there is no data.
    pub fn format(&self) -> (f32, Vec<String>) {
        self.project.data.format().unwrap_or_else(|_| {
            if self.live.ready { (self.live.rate, self.live.axes.clone()) } else { (100.0, vec!["x".into(), "y".into(), "z".into()]) }
        })
    }

    pub fn busy(&self) -> bool {
        self.job.is_some() || self.player.is_some() || !self.queue.is_empty() || self.planned.busy() || self.prints.busy() || self.played.busy()
    }

    pub fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo.is_empty()
    }

    // Changes

    /// Call this before the data changes.
    pub fn remember(&mut self) {
        self.undo.push(self.snapshot());
        self.redo.clear();
        if self.undo.len() > 60 {
            self.undo.remove(0);
        }
        self.changed();
    }

    fn snapshot(&self) -> Snapshot {
        Snapshot { data: self.project.data.clone(), quiet: self.project.quiet.clone() }
    }

    fn changed(&mut self) {
        self.revision += 1;
        self.dirty = true;
    }

    pub fn select(&mut self, id: u64) {
        self.also.clear();
        if self.selected != Some(id) {
            self.selected = Some(id);
            (self.span, self.range, self.cursor) = (None, None, 0);
            self.zoom = [0.0, self.recording().map_or(1, |r| r.len()) as f64];
        }
    }

    fn open_project(&mut self, project: Project) {
        let (home, journal) = (self.home.clone(), std::mem::take(&mut self.journal));
        let live = std::mem::take(&mut self.live);
        let hear = (self.mute, std::mem::take(&mut self.roles));
        let limits = (self.limits, self.by_group);
        let keep = (self.dialogs, self.board, self.started, self.view, std::mem::take(&mut self.typed), std::mem::take(&mut self.queue));
        let devices = (std::mem::take(&mut self.ports), std::mem::take(&mut self.microphones));
        *self = Self::new(home);
        (self.dialogs, self.board, self.started, self.view, self.typed, self.queue) = keep;
        (self.ports, self.microphones) = devices;
        (self.limits, self.by_group) = limits;
        (self.mute, self.roles) = hear;
        (self.journal, self.live) = (journal, live);
        self.live.restart();
        self.layers = reflexwright_studio::recipe::write_layers(&project.recipe.layers);
        self.project = project;
        self.shapes.clear();
        self.project.note_labels();
        self.tested = None;
        if let Some(r) = self.project.data.recordings.iter().find(|r| r.spans.iter().any(|s| !self.project.quiet.contains(&s.label))) {
            self.select(r.id);
        }
    }

    /// A folder for a new project that does not exist yet.
    fn fresh(&self, name: &str) -> PathBuf {
        let plain: String = name.chars().map(|c| if c.is_alphanumeric() || " -_".contains(c) { c } else { '-' }).collect();
        let plain = if plain.trim().is_empty() { "Untitled".to_string() } else { plain.trim().to_string() };
        (1..)
            .map(|i| self.home.join(if i == 1 { plain.clone() } else { format!("{plain} {i}") }))
            .find(|f| !f.exists())
            .unwrap_or_else(|| self.home.join(plain))
    }

    pub fn look_for_devices(&mut self) {
        let (send, receive) = channel();
        std::thread::spawn(move || {
            let _ = send.send((device::ports(), device::microphones()));
        });
        self.looking = Some(receive);
    }

    // Jobs

    fn start(
        &mut self,
        name: &'static str,
        steps: usize,
        run: impl FnOnce(&AtomicBool, &Sender<Note>) -> Result<Done, String> + Send + 'static,
    ) {
        if let Some(job) = &self.job {
            let text = format!("Wait until \"{}\" is finished, or stop it.", job.name);
            self.bad(text);
            return;
        }
        let (send, notes) = channel();
        let stop = Arc::new(AtomicBool::new(false));
        let flag = stop.clone();
        std::thread::spawn(move || {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(&flag, &send)));
            let result = result.unwrap_or_else(|_| Err("This should not have happened: the job crashed.".into()));
            let _ = send.send(Note::Done(result));
        });
        self.job = Some(Job { name, started: Instant::now(), notes, stop, progress: (steps > 0).then_some(0.0), steps, done: 0 });
    }

    fn training_data(&mut self) -> Result<(Dataset, Recipe, Vec<String>), String> {
        self.project.data.format()?;
        Ok((self.project.data.clone(), self.project.recipe.clone(), self.project.quiet.clone()))
    }

    fn train(&mut self) -> Result<(), String> {
        let (data, recipe, quiet) = self.training_data()?;
        self.epochs.clear();
        self.view = View::Training;
        let name = self.project.name.clone();
        self.start("Training", recipe.training.epochs, move |stop, send| {
            let news = |n| {
                let _ = send.send(Note::News(n));
            };
            build::build(&data, &recipe, &name, &quiet, stop, news).map(|t| Done::Trained(Box::new(t)))
        });
        Ok(())
    }

    fn tune(&mut self, count: usize) -> Result<(), String> {
        let (data, recipe, quiet) = self.training_data()?;
        let budget = self.budget();
        self.tries.clear();
        self.chosen = None;
        self.view = View::Tuner;
        self.info(format!("Trying {count} settings for {}, with up to {} kB of memory", budget.board.name, budget.ram / 1024));
        // The best three are trained again in full. An outline needs no second time.
        let steps = count + if recipe.goal == Goal::Normal { 0 } else { 3 };
        self.start("Tuner", steps, move |stop, send| {
            let found = |t| {
                let _ = send.send(Note::Try(Box::new(t)));
            };
            tune::search(&data, &recipe, &quiet, &budget, count, stop, found).map(|_| Done::Tuned)
        });
        Ok(())
    }

    /// A copy of the active build for a job.
    fn copy(&self) -> Result<(usize, Trained), String> {
        self.trained().map(|(i, t)| (i, t.clone())).ok_or("There is no build yet. Train one first.".into())
    }

    fn test(&mut self) -> Result<(), String> {
        let (build, trained) = self.copy()?;
        let (data, revision) = (self.project.data.clone(), self.revision);
        self.start("Test", 0, move |_, _| {
            let model = &trained.model;
            let goal = model.goal();
            let tried = build::test(&data, &trained, 0.0);
            let (mut takes, mut sweep, mut spread, mut alarms, mut others) = (Vec::new(), Vec::new(), Spread::default(), Vec::new(), Vec::new());
            match goal {
                Goal::Kinds if tried.is_ok() => {
                    takes = rehearse::takes(&data, model)?;
                    sweep = rehearse::sweep(&data, model, &takes, &model.listening);
                }
                Goal::Normal => {
                    spread = build::spread(&data, &trained)?;
                    others = build::examples_of_change(&data, &trained)?;
                    let normal = trained.normal();
                    takes = rehearse::takes_of(&data, model, |r| r.test || spread.borrowed && r.spans.iter().any(|s| !normal.contains(&s.label)))?;
                    alarms = rehearse::alarms(&data, model, normal, &takes, &model.listening);
                }
                _ => {}
            }
            let t = if goal == Goal::Normal { tried.unwrap_or_default() } else { tried? };
            let (labels, cuts, shares, scores) = (t.labels, t.cuts, t.shares, t.scores);
            Ok(Done::Tested(Box::new(Tested { build, labels, cuts, shares, scores, sweep, takes, spread, alarms, others, revision })))
        });
        Ok(())
    }

    /// Looks for the features that show best what is not normal.
    fn choose_features(&mut self, most: usize) -> Result<(), String> {
        let (data, recipe, _) = self.training_data()?;
        self.start("Features", 0, move |_, _| watch::suggest(&data, &recipe, most).map(Done::Watched));
        Ok(())
    }

    fn rehearse(&mut self, minutes: f32) -> Result<(), String> {
        let (build, model) = self.model().ok_or("There is no build yet. Train one first.")?;
        if model.goal() != Goal::Kinds {
            return Err("The long stream is for models that tell things apart. This one is judged by its test.".into());
        }
        let data = self.project.data.clone();
        (self.view, self.streams) = (View::Test, true);
        // Sound takes the most memory: ten minutes of it are 38 MB.
        let most = if model.input.rate >= 4000.0 { 30.0 } else { 240.0 };
        let minutes = minutes.clamp(1.0, most);
        self.info(format!("Building two streams of {minutes} minutes from the test recordings"));
        self.start("Rehearsal", 0, move |_, _| {
            let mut shared = false;
            let mut stages = Vec::new();
            for (k, half) in [Half::First, Half::Second].into_iter().enumerate() {
                let (mut r, s) = rehearse::stream(&data, &model, minutes, half, 7 + k as u64)?;
                shared |= s;
                (r.id, r.name) = (u64::MAX - k as u64, ["Stream A", "Stream B"][k].into());
                let data = Dataset { recordings: vec![r] };
                let takes = rehearse::takes(&data, &model)?;
                let mut stage = Stage { data, takes, outcome: Outcome::default(), happenings: Vec::new() };
                stage.judge(&model, &model.listening);
                stages.push(stage);
            }
            let found = rehearse::search(&stages[0].data, &model, &stages[0].takes, &model.listening);
            let stages = stages.try_into().map_err(|_| "Two streams were expected.")?;
            Ok(Done::Rehearsed(Box::new(Rehearsal { build, stages, found, shared })))
        });
        Ok(())
    }

    fn map(&mut self) -> Result<(), String> {
        let (build, trained) = self.copy()?;
        let data = self.project.data.clone();
        self.view = View::Map;
        self.start("Map", 0, move |_, _| {
            let model = &trained.model;
            let runner = model.runner()?;
            let (labels, values): (Vec<String>, Vec<f32>) = match model.goal() {
                Goal::Kinds => (model.classes.clone(), Vec::new()),
                Goal::Number => build::numbers(&data).into_iter().unzip(),
                Goal::Normal => {
                    let known = trained.normal();
                    (known.iter().cloned().chain(data.labels().into_keys().filter(|l| !known.contains(l))).collect(), Vec::new())
                }
            };
            let mut cuts = data.cut(&labels, model.input.len, model.stride, false);
            cuts.extend(data.cut(&labels, model.input.len, model.stride, true));
            // More points than this take too long and hide each other.
            let skip = cuts.len().div_ceil(1600).max(1);
            let cuts: Vec<Cut> = cuts.into_iter().step_by(skip).collect();
            let mut features = build::extract(&data, &cuts, &runner.extractor);
            let size = runner.extractor.len();
            let (mut inside, mut right, mut width) = (Vec::new(), Vec::new(), 1);
            if let (Goal::Normal, Some(a)) = (model.goal(), &model.anomaly) {
                // The watched features are all that this model knows about a window.
                for (point, cut) in summaries(&features, size, &model.scaler, &a.used).iter().zip(&cuts) {
                    right.push((a.far(point) <= model.listening.unusual) == (cut.class < trained.normal().len()));
                    width = point.len();
                    inside.extend_from_slice(point);
                }
            } else {
                model.scaler.apply(&mut features);
                let net = trained.network()?;
                let mut memory = net.memory();
                // What the last layer sees is what the network knows about a window.
                for (f, cut) in features.chunks_exact(size).zip(&cuts) {
                    let said = net.forward(f, &mut memory, None);
                    right.push(match &model.number {
                        // A tenth of the whole range is a mistake that everybody would notice.
                        Some(n) => (said[0] * n.spread + n.middle - values[cut.class]).abs() <= 0.1 * (n.range[1] - n.range[0]),
                        None => reflexwright_engine::train::top(said) == cut.class,
                    });
                    let last = &memory.values[net.ops.len() - 1];
                    width = last.len();
                    inside.extend_from_slice(last);
                }
            }
            Ok(Done::Mapped(Cloud { build, labels, points: explore::neighbours(&inside, width), cuts, right }))
        });
        Ok(())
    }

    fn verify(&mut self) -> Result<(), String> {
        let (_, model) = self.model().ok_or("There is no build yet. Train one first.")?;
        let data = self.project.data.clone();
        self.view = View::Deploy;
        self.info("Compiling the export and comparing every answer with the app");
        self.start("Proof", 0, move |_, _| Ok(Done::Proved(verify::check(&model, &data))));
        Ok(())
    }

    /// Takes what has arrived from the sensor and from the running job.
    pub fn tick(&mut self, ctx: &egui::Context) {
        let model = self.model();
        for news in self.live.tick(ctx, model.as_ref().map(|(i, m)| (*i, m))) {
            match news {
                LiveNews::Ready(t) => {
                    self.write(Kind::Good, format!("Connected: {t}"));
                    if self.project.data.recordings.is_empty() {
                        self.project.recipe = Recipe::suggest(self.live.rate, self.live.axes.len());
                        self.layers = reflexwright_studio::recipe::write_layers(&self.project.recipe.layers);
                        // Two seconds of a fast sensor say more than a smear of eight.
                        self.live_seconds = if self.live.rate >= 4000.0 { 6.0 } else { 8.0 };
                    }
                }
                LiveNews::Text(t) => {
                    match Verdict::read(&t) {
                        Some(v) => self.judged(v),
                        // One line for every window would only fill the journal, again and again.
                        None if t.starts_with("reflex check ") && t.contains(" equal ") => {}
                        None => self.write(Kind::Device, t),
                    }
                }
                LiveNews::Ended(t) => self.bad(t),
                LiveNews::Event(at, name) => {
                    let at = at as f32 / self.live.rate;
                    self.write(Kind::Event, format!("{name} at {at:.2} s"));
                }
                LiveNews::Taken { label, samples } => self.keep(&label, samples),
            }
        }
        if let Some(Ok((ports, microphones))) = self.looking.as_ref().map(|l| l.try_recv()) {
            (self.ports, self.microphones, self.looking) = (ports, microphones, None);
        }
        if let Some(p) = &self.player {
            if let Some(e) = p.trouble() {
                self.player = None;
                self.bad(e);
            } else if p.ended() || Some(p.recording) != self.selected {
                self.player = None;
            }
        }
        self.collect();
        if self.job.is_none()
            && let Some(line) = self.queue.pop_front()
        {
            self.run(&line);
        }
    }

    /// The board has checked itself.
    fn judged(&mut self, v: Verdict) {
        let build = self.project.builds.iter().position(|b| fingerprint(&b.model) == v.model);
        let Some(build) = build else {
            return self.write(Kind::Device, format!("The board checks a model that is not in this project ({})", v.model));
        };
        let new = Some((build, v.clone()));
        if self.verdict != new {
            let text = format!("On the board: {} of {} answers of build {} are equal in every bit, {:.2} ms per answer", v.equal, v.count, build + 1, v.micros / 1000.0);
            self.write(if v.equal == v.count { Kind::Good } else { Kind::Bad }, text);
        }
        self.verdict = new;
    }

    /// The files of an export.
    pub fn files(&self, target: Target, model: &Model) -> Result<Vec<export::File>, String> {
        // A project without recordings can still be exported, only without a check.
        let checks = Checks::new(model, &self.project.data).ok().filter(|c| c.count() > 0);
        target.files(&Kit { model, sensor: self.project.sensor, checks })
    }

    /// The sketch that is being chosen, with the names of the project if they fit.
    pub fn collecting(&self) -> Option<export::File> {
        let (sensor, rate) = self.sketch?;
        let own = self.project.data.format().ok().map(|f| f.1).filter(|a| sensor.fits(rate, a.len()));
        Some(collect(&SensorKind { sensor, rate, axes: own.unwrap_or_else(|| sensor.axes()) }))
    }

    fn collect(&mut self) {
        let Some(job) = &mut self.job else { return };
        let notes: Vec<Note> = job.notes.try_iter().collect();
        for note in notes {
            match note {
                Note::News(News::Line(l)) => self.info(l),
                Note::News(News::Epoch(e)) => {
                    self.epochs.push(e);
                    if let Some(job) = &mut self.job {
                        job.progress = Some(self.epochs.len() as f32 / job.steps.max(1) as f32);
                    }
                }
                Note::Try(t) => {
                    match *t {
                        Ok(t) => {
                            // One that was trained again in full takes the place of its first try.
                            match self.tries.iter_mut().find(|o| o.number == t.number) {
                                Some(old) => *old = t,
                                None => self.tries.push(t),
                            }
                            let budget = self.budget();
                            self.tries.sort_by(|a, b| budget.order(a, b));
                        }
                        Err(e) if e == "Stopped." => {}
                        Err(e) => self.info(format!("Left out: {e}")),
                    }
                    if let Some(job) = &mut self.job {
                        job.done += 1;
                        job.progress = Some(job.done as f32 / job.steps.max(1) as f32);
                    }
                }
                Note::Done(result) => {
                    let seconds = self.job.take().map_or(0.0, |j| j.started.elapsed().as_secs_f32());
                    match result {
                        Ok(done) => self.finish(done, seconds),
                        Err(e) => {
                            self.queue.clear();
                            self.bad(e);
                        }
                    }
                }
            }
        }
    }

    fn finish(&mut self, done: Done, seconds: f32) {
        match done {
            Done::Trained(t) => {
                let result = match (&t.model.number, t.held.errors) {
                    (Some(n), Some(e)) => format!("off by {} on average on held back windows", n.write(e.mean)),
                    _ if t.model.goal() == Goal::Normal => format!("{:.1} % of the windows are normal to an outline that never saw their recording", t.held.accuracy() * 100.0),
                    _ => format!("{:.1} % right on held back windows", t.held.accuracy() * 100.0),
                };
                let normal = t.model.goal() == Goal::Normal;
                self.project.builds.push(*t);
                let build = self.project.builds.len() - 1;
                self.activate(build);
                self.write(Kind::Good, format!("Build {} is ready: {result}", build + 1));
                let other = |r: &Recording| normal && r.spans.iter().any(|s| !self.project.recipe.is_normal(&s.label));
                if self.project.data.recordings.iter().any(|r| (r.test || other(r)) && !r.off) {
                    self.queue.push_front("test".into());
                }
            }
            Done::Tuned => {
                let text = match self.tries.first() {
                    Some(t) => format!("Tuner: {} settings in {seconds:.1} s. Best: {}, {:.1} % {}", self.tries.len(), tune::describe(&t.recipe), t.accuracy * 100.0, theirs(t.recipe.goal)),
                    None => "Tuner: nothing found".into(),
                };
                self.write(Kind::Good, text);
            }
            Done::Tested(t) => {
                let number = self.trained().and_then(|b| b.1.model.number.clone());
                let text = match (number, t.scores.errors) {
                    (Some(n), Some(e)) => format!("Test: off by {} on average on {} windows it never saw, {:.1} % explained", n.write(e.mean), e.count, e.explained * 100.0),
                    _ if !t.alarms.is_empty() && t.spread.borrowed => {
                        self.info("Nothing unusual is set aside for the test, so it used the recordings that also choose features and settings. New ones will do worse");
                        format!("Test: {}", noticed(&t.alarms))
                    }
                    _ if !t.alarms.is_empty() => format!("Test: {}", noticed(&t.alarms)),
                    _ => format!("Test: {:.1} % right on {} windows it never saw", t.scores.accuracy() * 100.0, t.scores.total()),
                };
                self.write(Kind::Good, text);
                self.tested = Some(*t);
            }
            Done::Rehearsed(r) => {
                let text = said(&r.stages[1].outcome);
                self.write(Kind::Good, format!("Rehearsal in {seconds:.1} s. With the present settings: {text}"));
                if stage_of(self.selected.unwrap_or(0)).is_some() {
                    self.selected = None;
                }
                self.played = Lazy::default();
                self.rehearsal = Some(*r);
            }
            Done::Watched(picks) => {
                for p in &picks {
                    let why = match &p.shows {
                        Some((label, far)) => format!("shows {label}, {far:.1} deviations from normal"),
                        None => format!("steady from one recording to the next, {:.0} %", p.steady * 100.0),
                    };
                    self.info(format!("{:<18} {why}", p.name));
                }
                self.write(Kind::Good, format!("{} features are watched now. They count from the next training on", picks.len()));
                self.project.recipe.watched = picks.into_iter().map(|p| p.name).collect();
                self.project.recipe.shaped = true;
                self.dirty = true;
            }
            Done::Mapped(c) => {
                self.info(format!("Map: {} windows in {seconds:.1} s", c.points.len()));
                self.cloud = Some(c);
            }
            Done::Proved(all) => {
                let build = self.project.active.unwrap_or(0);
                self.proofs.clear();
                for (language, result) in all {
                    match &result {
                        Ok(p) if p.holds() => self.write(
                            Kind::Good,
                            format!(
                                "{language:?}: {} of {} windows and {} of {} streamed answers equal in every bit ({})",
                                p.equal, p.windows, p.streamed.1, p.streamed.0, p.compiler
                            ),
                        ),
                        Ok(p) => self.bad(format!("{language:?}: answers differ by up to {}", p.worst)),
                        Err(e) => self.info(format!("{language:?}: {e}")),
                    }
                    self.proofs.push((build, language, result));
                }
            }
            Done::Imported(all) => self.imported(all),
        }
    }

    fn imported(&mut self, all: Vec<Result<Read, String>>) {
        self.remember();
        let (mut count, mut notes) = (0, Vec::new());
        for r in all {
            match r {
                Ok(read) => {
                    notes.extend(read.note);
                    for mut r in read.recordings {
                        r.id = self.project.next_id();
                        r.made = now();
                        self.select_new(r);
                        count += 1;
                    }
                }
                Err(e) => self.bad(e),
            }
        }
        let more = notes.len().saturating_sub(3);
        for n in notes.into_iter().take(3) {
            self.info(n);
        }
        if more > 0 {
            self.info(format!("The same for {more} more files"));
        }
        self.project.note_labels();
        if count > 0 {
            self.write(Kind::Good, format!("Imported {count} recordings"));
            if self.project.builds.is_empty() {
                self.suggest();
            }
            self.view = View::Recording;
        }
    }

    fn select_new(&mut self, r: Recording) {
        let id = r.id;
        self.project.data.recordings.push(r);
        self.select(id);
    }

    fn activate(&mut self, build: usize) {
        self.project.active = Some(build);
        self.dirty = true;
        (self.model, self.code, self.tested, self.rehearsal, self.glass, self.eye) = (None, None, None, None, None, None);
        self.cost = self.project.builds.get(build).and_then(|b| cost::of(&b.model).ok()).map(|c| (build, c));
        self.live.restart();
    }

    /// Settings for smoothing change the answers, but do not need a new training.
    pub fn listen(&mut self, listening: Listening) {
        self.project.recipe.listening = listening.clone();
        if let Some(b) = self.project.active.and_then(|i| self.project.builds.get_mut(i)) {
            b.react(&listening);
        }
        if let (Some(t), Some(b)) = (&mut self.tested, self.project.active.and_then(|i| self.project.builds.get(i)))
            && t.revision == self.revision
        {
            let data = &self.project.data;
            if b.model.goal() == Goal::Normal {
                let usual = t.spread.sides().0;
                t.scores = Scores::usual(&usual, b.model.listening.unusual);
                t.alarms = rehearse::alarms(data, &b.model, b.normal(), &t.takes, &b.model.listening);
            } else if !t.takes.is_empty() {
                t.sweep = rehearse::sweep(data, &b.model, &t.takes, &listening);
            }
        }
        (self.model, self.code) = (None, None);
        if let Some((_, model)) = self.model()
            && let Some(r) = &mut self.rehearsal
        {
            r.stages.iter_mut().for_each(|s| s.judge(&model, &listening));
        }
        self.dirty = true;
        self.live.restart();
    }

    /// Keeps a recording that has just been made.
    fn keep(&mut self, label: &str, samples: Vec<f32>) {
        let axes = self.live.axes.clone();
        if samples.len() / axes.len().max(1) < 8 {
            return self.bad("That was too short to keep.");
        }
        let rate = self.project.data.format().map_or(self.live.rate, |f| f.0);
        let samples = if (rate / self.live.rate - 1.0).abs() > 0.02 { resample(&samples, axes.len(), self.live.rate, rate) } else { samples };
        self.remember();
        let number = self.project.data.recordings.iter().filter(|r| r.label() == Some(label)).count() + 1;
        let mut r = Recording {
            id: self.project.next_id(),
            name: format!("{} {number:02}", label.replace(' ', "-")),
            rate,
            axes,
            samples: Arc::new(samples),
            spans: Vec::new(),
            test: false,
            off: false,
            group: String::new(),
            source: self.live.source().map(Source::name).unwrap_or_default(),
            made: now(),
        };
        let found = if r.rate >= 4000.0 && !self.project.quiet.iter().any(|q| q == label) { cuts(&r) } else { Vec::new() };
        if found.is_empty() {
            r.label_all(label);
        } else {
            r.spans = found.iter().map(|&(from, to)| Span { from, to, label: label.into() }).collect();
        }
        let text = match found.len() {
            0 => format!("Recorded {}: {:.1} s", r.name, r.seconds()),
            n => format!("Recorded {}: {:.1} s with {n} separate sounds", r.name, r.seconds()),
        };
        self.select_new(r);
        self.project.note_labels();
        self.write(Kind::Good, text);
    }

    fn suggest(&mut self) {
        let (rate, axes) = self.format();
        self.project.recipe = Recipe::suggest(rate, axes.len());
        let labels = &self.project.order;
        if labels.len() > 2 && labels.iter().all(|l| number_of(l).is_some()) {
            self.aim(Goal::Number);
        } else if labels.len() == 1 {
            self.aim(Goal::Normal);
        }
        self.layers = reflexwright_studio::recipe::write_layers(&self.project.recipe.layers);
        self.dirty = true;
    }

    fn aim(&mut self, goal: Goal) {
        self.project.recipe.aim(goal);
        if goal == Goal::Normal && self.project.recipe.normal.is_empty() {
            // Names that people give to what is normal. All others are for the test then.
            let usual = ["normal", "healthy", "ok", "good", "fine", "idle", "off", "background", "quiet", "baseline"];
            let labels = &self.project.order;
            let quiet = &self.project.quiet;
            let normal: Vec<String> = labels.iter().filter(|l| quiet.contains(l) || usual.contains(&l.to_lowercase().as_str())).cloned().collect();
            if normal.len() < labels.len() {
                self.project.recipe.normal = normal;
            }
        }
    }

    pub fn save_if_own(&mut self) {
        let own = self.project.folder.join("project.json").exists()
            || self.project.data.recordings.iter().any(|r| r.source != "simulated");
        if self.dirty && own {
            self.run("save");
        }
    }

    /// Runs commands one after the other, each when the one before is finished.
    pub fn queue(&mut self, lines: &str) {
        self.queue.extend(lines.split([';', '\n']).map(str::trim).filter(|l| !l.is_empty()).map(String::from));
    }

    // Commands

    /// Runs one command and writes it into the journal.
    pub fn run(&mut self, line: &str) {
        self.write(Kind::Command, line);
        self.failed = false;
        if let Err(e) = self.execute(line) {
            self.bad(e);
        }
    }

    fn execute(&mut self, line: &str) -> Result<(), String> {
        let words = words(line);
        let Some(name) = words.first() else { return Ok(()) };
        let args: Vec<&str> = words[1..].iter().map(String::as_str).collect();
        let usage = || {
            let what = COMMANDS.iter().find(|c| c.0 == name.as_str()).map_or("help", |c| c.1);
            format!("Type it like this: {what}")
        };
        let first = || args.first().copied().ok_or_else(usage);
        let number = |i: usize| -> Result<f32, String> { args.get(i).and_then(|a| a.parse().ok()).ok_or_else(usage) };
        match name.as_str() {
            "help" => {
                for (_, usage, what) in COMMANDS {
                    self.info(format!("{usage:<52} {what}"));
                }
            }
            "clear" => self.journal.clear(),
            "view" => {
                let wanted = first()?;
                self.view = View::ALL.iter().find(|v| v.1.eq_ignore_ascii_case(wanted)).ok_or_else(usage)?.0;
            }
            "example" => {
                let scene = scene(first()?).ok_or_else(usage)?;
                let (takes, seconds) = match scene {
                    Scene::Wrist => (8, 10.0),
                    Scene::Machine => (9, 5.0),
                    Scene::Room => (7, 12.0),
                    Scene::Pump => (8, 6.0),
                };
                let mut p = Project::new(self.fresh(scene.name()), scene.name());
                p.data = examples::dataset(scene, takes, seconds);
                p.recipe = Recipe::suggest(scene.rate(), scene.axes().len());
                if scene != Scene::Pump {
                    p.quiet = vec![scene.classes()[0].into()];
                }
                let count = p.data.recordings.len();
                self.open_project(p);
                if scene == Scene::Pump {
                    self.aim(Goal::Number);
                }
                self.live.connect(Source::Simulated(scene));
                self.live_seconds = if matches!(scene, Scene::Machine | Scene::Pump) { 2.0 } else { 8.0 };
                self.write(Kind::Good, format!("{}: {count} simulated recordings", scene.name()));
            }
            "new" => {
                let name = first()?;
                self.open_project(Project::new(self.fresh(name), name));
                self.info(format!("New project \"{name}\""));
            }
            "open" => {
                let folder = match args.first() {
                    // A name alone means one of the own projects.
                    Some(f) if self.home.join(f).join("project.json").exists() => self.home.join(f),
                    Some(f) => PathBuf::from(f),
                    None if self.dialogs => {
                        let _ = std::fs::create_dir_all(&self.home);
                        match rfd::FileDialog::new().set_directory(&self.home).set_title("Open a project folder").pick_folder() {
                            Some(f) => f,
                            None => return Ok(()),
                        }
                    }
                    None => return Err(usage()),
                };
                let (project, problems) = Project::open(&folder)?;
                let active = project.active;
                self.open_project(project);
                if let Some(a) = active {
                    self.activate(a);
                }
                self.dirty = false;
                for p in problems {
                    self.bad(p);
                }
                let text = format!("Opened {} with {} recordings", self.project.name, self.project.data.recordings.len());
                self.write(Kind::Good, text);
            }
            "save" => {
                if let Some(name) = args.first() {
                    (self.project.folder, self.project.name) = (self.fresh(name), name.to_string());
                }
                self.project.save()?;
                self.dirty = false;
                let text = format!("Saved to {}", self.project.folder.display());
                self.write(Kind::Good, text);
            }
            "connect" => {
                let what = first()?;
                let source = match what {
                    "mouse" => Source::Mouse,
                    "mic" => {
                        let name = args.get(1..).unwrap_or_default().join(" ");
                        let found = if name.is_empty() { device::microphones().first().cloned() } else { Some(name) };
                        Source::Microphone(found.ok_or("There is no microphone.")?)
                    }
                    _ => match scene(what) {
                        Some(s) => Source::Simulated(s),
                        None => Source::Serial { port: what.to_uppercase(), baud: if args.len() > 1 { number(1)? as u32 } else { 0 } },
                    },
                };
                // Names of ports are written in capitals only on Windows.
                let source = match source {
                    Source::Serial { baud, .. } if what.starts_with('/') => Source::Serial { port: what.into(), baud },
                    s => s,
                };
                self.info(format!("Connecting to {}", source.name()));
                self.live.connect(source);
                self.view = View::Live;
            }
            "disconnect" => self.live.disconnect(),
            "sensor" => {
                let Some(Source::Simulated(s)) = self.live.source() else {
                    return Err("Only a simulated sensor can be told what to do.".into());
                };
                let wanted = first()?;
                let class = s.classes().iter().position(|c| *c == wanted);
                self.live.set_class(class.ok_or_else(|| format!("It knows: {}", s.classes().join(", ")))?);
            }
            "record" => {
                if !self.live.ready || self.live.connection.is_none() {
                    return Err("Connect a sensor first.".into());
                }
                if self.live.take.is_some() {
                    return Err("It is already recording.".into());
                }
                let (rate, axes) = self.project.data.format().unwrap_or((self.live.rate, self.live.axes.clone()));
                if axes.len() != self.live.axes.len() {
                    return Err(format!("This project has {} axes, the sensor has {}. Start a new project for it.", axes.len(), self.live.axes.len()));
                }
                if (rate / self.live.rate - 1.0).abs() > 0.02 {
                    self.info(format!("The sensor sends {} readings per second. They are brought to {rate}, like the others.", self.live.rate));
                }
                let label = first()?.to_string();
                let len = if args.len() > 1 { Some((number(1)?.clamp(0.2, 50.0) * self.live.rate) as usize) } else { None };
                self.live.frozen = None;
                self.live.take = Some(Take { from: self.live.total(), label, len });
            }
            "stop" => {
                if let Some(LiveNews::Taken { label, samples }) = self.live.finish_take() {
                    self.keep(&label, samples);
                } else if let Some(job) = &self.job {
                    job.stop.store(true, Ordering::Relaxed);
                    self.queue.clear();
                }
            }
            "pause" => self.live.frozen = if self.live.frozen.is_some() { None } else { Some(self.live.total()) },
            "import" => {
                let files: Vec<PathBuf> = if first().is_ok_and(|a| a == "folder") && args.len() == 1 && self.dialogs {
                    rfd::FileDialog::new().set_title("Import everything in a folder").pick_folder().into_iter().collect()
                } else if !args.is_empty() {
                    args.iter().map(PathBuf::from).collect()
                } else if self.dialogs {
                    let dialog = rfd::FileDialog::new().add_filter("Recordings", &["wav", "csv", "tsv", "txt", "json", "cbor", "labels"]).set_title("Import recordings");
                    dialog.pick_files().unwrap_or_default()
                } else {
                    return Err(usage());
                };
                if !files.is_empty() {
                    self.import(files);
                }
            }
            "columns" => {
                let roles: Option<Vec<Role>> = args.iter().map(|a| Role::ALL.into_iter().find(|r| r.word() == *a)).collect();
                let roles = roles.filter(|r| r.contains(&Role::Value)).ok_or_else(usage)?;
                match self.columns.take() {
                    Some(c) if c.look.roles.len() == roles.len() => {
                        self.roles.insert(import::key(&c.look.names), roles);
                        self.read(c.items, c.rate);
                    }
                    other => {
                        self.columns = other;
                        return Err("Import a table with as many columns first.".into());
                    }
                }
            }
            "select" => {
                let wanted = args.join(" ").to_lowercase();
                let fits = |r: &&Recording| wanted == "all" || r.name.to_lowercase() == wanted || r.group.to_lowercase() == wanted || r.spans.iter().any(|s| s.label.to_lowercase() == wanted);
                let found: Vec<u64> = self.project.data.recordings.iter().filter(fits).map(|r| r.id).collect();
                match found.first() {
                    _ if wanted == "none" => (self.selected, self.also) = (None, Vec::new()),
                    Some(&id) => {
                        self.select(id);
                        self.also = found;
                    }
                    None => return Err(format!("Nothing is called \"{wanted}\". Give a recording, a label, a group, all or none.")),
                }
                let count = self.marked().len();
                self.info(format!("{count} recordings are selected"));
            }
            "group" => {
                self.own()?;
                let (name, ids) = (args.join(" "), self.marked());
                self.change(&ids, |r| r.group = name.clone());
            }
            "mark" => {
                self.own()?;
                let ids = self.marked();
                match first()? {
                    "test" => self.change(&ids, |r| r.test = true),
                    "training" => self.change(&ids, |r| r.test = false),
                    "off" => self.change(&ids, |r| r.off = true),
                    "on" => self.change(&ids, |r| r.off = false),
                    _ => return Err(usage()),
                }
            }
            "play" => {
                if self.player.take().is_some() && args.is_empty() {
                    return Ok(());
                }
                let r = self.recording().ok_or("Select a recording first.")?;
                let at = |s: f32| ((s.max(0.0) * r.rate) as usize).min(r.len());
                let (from, to) = match (args.len(), self.span.and_then(|i| r.spans.get(i)), self.range) {
                    (1.., ..) => (at(number(0)?), if args.len() > 1 { at(number(1)?) } else { r.len() }),
                    (_, _, Some(range)) => range,
                    (_, Some(s), _) => (s.from, s.to),
                    // From the place of the last click, or from what is visible.
                    _ if (self.zoom[0] as usize..self.zoom[1] as usize).contains(&self.cursor) && self.cursor > 0 => (self.cursor, r.len()),
                    _ => (self.zoom[0] as usize, r.len()),
                };
                self.player = Some(Player::new(r, from, to, self.mute)?);
            }
            "label" => self.label(first()?.to_string())?,
            "cut" => {
                self.own()?;
                let known = self.recording().and_then(|r| r.label()).map(String::from);
                let label = args.first().map(|a| a.to_string()).or(known).ok_or_else(usage)?;
                let found = self.recording().map(cuts).unwrap_or_default();
                if found.is_empty() {
                    return Err("Nothing stands out in this recording, so there is nothing to cut.".into());
                }
                self.remember();
                if let Some(r) = self.recording_mut() {
                    r.spans = found.iter().map(|&(from, to)| Span { from, to, label: label.clone() }).collect();
                }
                self.project.note_labels();
                self.write(Kind::Good, format!("Labelled {} moments as {label}", found.len()));
            }
            "quiet" => {
                let label = first()?.to_string();
                self.remember();
                let quiet = &mut self.project.quiet;
                match quiet.iter().position(|q| *q == label) {
                    Some(i) => {
                        quiet.remove(i);
                    }
                    None => quiet.push(label),
                }
            }
            "rename" => {
                let [from, to] = args[..] else { return Err(usage()) };
                self.remember();
                let p = &mut self.project;
                let spans = p.data.recordings.iter_mut().flat_map(|r| &mut r.spans).map(|s| &mut s.label);
                for label in spans.chain(&mut p.quiet).chain(&mut p.order).chain(&mut p.recipe.normal).filter(|l| *l == from) {
                    *label = to.into();
                }
                let mut seen = Vec::new();
                p.order.retain(|l| !seen.contains(l) && { seen.push(l.clone()); true });
            }
            "delete" => {
                self.own()?;
                self.remember();
                let ids = self.marked();
                if let Some(i) = self.span.take() {
                    if let Some(r) = self.recording_mut().filter(|r| i < r.spans.len()) {
                        r.spans.remove(i);
                    }
                } else {
                    self.selected = None;
                    self.also.clear();
                    let all = &mut self.project.data.recordings;
                    let at = all.iter().position(|r| ids.contains(&r.id)).unwrap_or(0);
                    all.retain(|r| !ids.contains(&r.id));
                    if let Some(next) = all.get(at.min(all.len().saturating_sub(1))).map(|r| r.id) {
                        self.select(next);
                    }
                }
            }
            "split" => {
                let share = if args.is_empty() { 0.2 } else { number(0)? / 100.0 };
                self.remember();
                self.project.data.split(share.clamp(0.0, 0.9), self.revision);
                let test = self.project.data.recordings.iter().filter(|r| r.test).count();
                self.info(format!("{test} recordings are set aside for the test"));
            }
            "goal" => {
                let goal = Goal::ALL.into_iter().find(|g| Some(&g.word()) == args.first()).ok_or_else(usage)?;
                self.aim(goal);
                let r = &self.project.recipe;
                let text = match goal {
                    Goal::Kinds => "The next build tells the labels apart".into(),
                    Goal::Normal if r.normal.is_empty() => "The next build learns that everything recorded so far is normal, and notices the rest".into(),
                    Goal::Normal => format!("The next build learns what is normal from {}, and notices the rest", r.normal.join(" and ")),
                    Goal::Number => "The next build predicts the number that the labels stand for".into(),
                };
                self.info(text);
                let known = self.project.data.labels();
                let seconds: f32 = known.iter().filter(|(l, _)| self.project.recipe.is_normal(l)).map(|(_, a)| a.training_seconds).sum();
                // A few good features notice far more than all of them together.
                if goal == Goal::Normal && self.project.recipe.watched.is_empty() && seconds > 15.0 {
                    self.queue.push_front("watch suggest".into());
                }
            }
            "normal" => {
                let label = first()?.to_string();
                let labels = self.project.order.clone();
                if !labels.contains(&label) {
                    return Err(format!("There is no label \"{label}\"."));
                }
                let normal = &mut self.project.recipe.normal;
                if normal.is_empty() {
                    normal.clone_from(&labels);
                }
                match normal.iter().position(|n| *n == label) {
                    Some(_) if normal.len() == 1 => return Err("At least one label has to be normal.".into()),
                    Some(i) => {
                        normal.remove(i);
                    }
                    None => normal.push(label),
                }
                if labels.iter().all(|l| normal.contains(l)) {
                    normal.clear();
                }
                // What shows a fault depends on what counts as one.
                let count = self.project.recipe.watched.len();
                if count > 0 && !self.queue.iter().any(|q| q.starts_with("watch suggest")) {
                    self.queue.push_front(format!("watch suggest {count}"));
                }
            }
            "watch" => match first()? {
                "suggest" => self.choose_features(if args.len() > 1 { (number(1)? as usize).clamp(2, 48) } else { 12 })?,
                "all" => (self.project.recipe.watched, self.project.recipe.shaped) = (Vec::new(), false),
                _ => {
                    let (rate, axes) = self.format();
                    let names = self.project.recipe.extractor(rate, axes.len())?.names(&axes);
                    if let Some(a) = args.iter().find(|a| !names.iter().any(|n| n == *a)) {
                        return Err(format!("There is no feature \"{a}\". They are called {}.", names.iter().step_by(names.len().div_ceil(8)).map(|n| quote(n)).collect::<Vec<_>>().join(", ")));
                    }
                    self.project.recipe.watched = args.iter().map(|a| a.to_string()).collect();
                }
            },
            "alarm" => {
                let mut listening = self.project.recipe.listening.clone();
                listening.unusual = match first()? {
                    "auto" => 0.0,
                    "best" => {
                        let t = self.tested.as_ref().filter(|t| !t.others.is_empty());
                        let t = t.ok_or("This needs a test of a build that notices change, and something unusual that is not set aside for the test.")?;
                        let usual = self.project.builds.get(t.build).map_or(&[][..], |b| &b.usual);
                        (border(usual, &t.others) * 100.0).round() / 100.0
                    }
                    _ => number(0)?.clamp(0.05, 1000.0),
                };
                if args.len() > 1 {
                    listening.average = (number(1)? as usize).clamp(1, 50);
                }
                if args.len() > 2 {
                    listening.rest = (number(2)? as usize).min(1000);
                }
                self.listen(listening);
                let now = self.trained().map_or(0.0, |t| t.1.model.listening.unusual);
                let told = self.tested.as_ref().filter(|t| !t.alarms.is_empty()).map_or(String::new(), |t| format!(": {}", noticed(&t.alarms)));
                self.info(format!("Alarm above {now:.2}{told}"));
            }
            "suggest" => {
                self.suggest();
                let text = tune::describe(&self.project.recipe);
                self.info(format!("Settings: {text}"));
            }
            "window" => {
                self.project.recipe.window_ms = number(0)?.max(1.0);
                self.project.recipe.stride_ms = if args.len() > 1 { number(1)?.max(1.0) } else { self.project.recipe.window_ms / 6.0 };
            }
            "block" => {
                let (rate, _) = self.format();
                let readings = self.project.recipe.window_ms / 1000.0 * rate;
                let fft = ((readings / 6.0) as usize).next_power_of_two().clamp(16, 256);
                let high_hz = (rate * 0.475).min(7600.0);
                self.project.recipe.block = match first()? {
                    "movement" => match Recipe::suggest(rate.min(3999.0), 3).block {
                        Block::Movement(m) => Block::Movement(m),
                        _ => return Err(usage()),
                    },
                    "waveform" => Block::Waveform(Waveform { steps: (readings as usize).clamp(8, 64) }),
                    "spectrogram" => Block::Spectrogram(Spectrogram { fft, hop: fft / 2 }),
                    "sound" => Block::Sound(Sound { high_hz, ..Default::default() }),
                    "cepstrum" => Block::Sound(Sound { high_hz, coefficients: 13, ..Default::default() }),
                    _ => return Err(usage()),
                };
            }
            "layers" => {
                self.project.recipe.layers = read_layers(&args.join(" "))?;
                self.layers = args.join(" ");
            }
            "epochs" => self.project.recipe.training.epochs = (number(0)? as usize).clamp(1, 2000),
            "train" => {
                let r = &self.project.recipe;
                let (rate, axes) = self.format();
                let names = r.extractor(rate, axes.len()).map(|e| e.names(&axes)).unwrap_or_default();
                if r.goal == Goal::Normal && !names.is_empty() && r.watched.iter().any(|w| !names.contains(w)) {
                    // The features have changed since some of them were chosen.
                    let count = r.watched.len();
                    self.queue.push_front("train".into());
                    self.queue.push_front(format!("watch suggest {count}"));
                } else {
                    self.train()?;
                }
            }
            "limits" => {
                self.limits = match first()? {
                    "off" => None,
                    _ => {
                        let start = Budget::of(self.board());
                        let more = |i: usize, usual: f32| if args.len() > i { number(i) } else { Ok(usual) };
                        let kb = |v: f32| (v.max(0.1) * 1024.0) as usize;
                        Some((kb(number(0)?), kb(number(1)?), more(2, 0.0)?.max(0.0), more(3, start.lean)?.clamp(0.0, 0.1)))
                    }
                };
                let budget = self.budget();
                self.tries.sort_by(|a, b| budget.order(a, b));
                let time = if budget.ms > 0.0 { format!("{} ms", budget.ms) } else { "until the next answer".into() };
                self.info(format!("The tuner may use {} kB of memory and {} kB of flash, and {time}", budget.ram / 1024, budget.flash / 1024));
            }
            "tune" => self.tune(if args.is_empty() { 40 } else { (number(0)? as usize).clamp(1, 500) })?,
            "use" => {
                let t = self.tries.get((number(0)? as usize).wrapping_sub(1)).ok_or("The tuner has no such line.")?;
                self.project.recipe = t.recipe.clone();
                self.layers = reflexwright_studio::recipe::write_layers(&self.project.recipe.layers);
                let text = tune::describe(&self.project.recipe);
                self.info(format!("Settings: {text}"));
            }
            "build" => {
                let i = (number(0)? as usize).wrapping_sub(1);
                if i >= self.project.builds.len() {
                    return Err(format!("There are {} builds.", self.project.builds.len()));
                }
                self.activate(i);
                self.queue.push_front("test".into());
            }
            "test" => {
                self.streams = false;
                self.test()?;
            }
            "rehearse" => self.rehearse(if args.is_empty() { 10.0 } else { number(0)? })?,
            "threshold" => {
                let mut listening = self.project.recipe.listening.clone();
                match first()? {
                    "best" if self.streams && self.rehearsal.is_some() => {
                        let found = self.rehearsal.as_ref().map(|r| rehearse::choose(&r.found));
                        listening = found.flatten().ok_or("Run the rehearsal first.")?.listening;
                    }
                    "best" => {
                        let t = self.tested.as_ref().ok_or("Run the test first.")?;
                        listening.threshold = rehearse::best(&t.sweep).ok_or("Run the test first.")?;
                    }
                    _ => {
                        listening.threshold = (number(0)? / 100.0).clamp(0.0, 1.0);
                        if args.len() > 1 {
                            listening.average = (number(1)? as usize).clamp(1, 50);
                        }
                        if args.len() > 2 {
                            listening.rest = (number(2)? as usize).min(1000);
                        }
                    }
                }
                let text = format!("Reacts from {:.0} % on, mean of {} answers, then a pause of {}", listening.threshold * 100.0, listening.average, listening.rest);
                self.listen(listening);
                self.info(text);
                if let Some(r) = self.rehearsal.as_ref().filter(|_| self.streams) {
                    let text = format!("On the stream it was not chosen on: {}", said(&r.stages[1].outcome));
                    self.info(text);
                }
            }
            "map" => self.map()?,
            "board" if args.first() == Some(&"add") => {
                let core = Core::try_from(args.get(2).ok_or_else(usage)?.to_string())?;
                let name = args[1].trim().to_string();
                if name.is_empty() || self.boards.iter().any(|b| b.name.eq_ignore_ascii_case(&name)) {
                    return Err(format!("There already is a board called \"{name}\"."));
                }
                let (mhz, ram, flash) = (number(3)?, number(4)?, number(5)?);
                if !(mhz > 0.0 && ram >= 1.0 && flash >= 1.0) {
                    return Err(usage());
                }
                self.boards.push(Board { name: name.into(), chip: core.name.into(), core, mhz, ram_kb: ram as usize, flash_kb: flash as usize, sensors: "".into() });
                project::keep_boards(&self.home, &self.boards[BOARDS.len()..])?;
                self.board = self.boards.len() - 1;
            }
            "board" if args.first() == Some(&"remove") => {
                let wanted = args[1..].join(" ");
                let at = self.boards.iter().position(|b| b.name.eq_ignore_ascii_case(&wanted)).ok_or("There is no such board in the list.")?;
                if at < BOARDS.len() {
                    return Err("Only boards that you described yourself can be removed.".into());
                }
                self.boards.remove(at);
                project::keep_boards(&self.home, &self.boards[BOARDS.len()..])?;
                self.board = if self.board == at { 0 } else { self.board - (self.board > at) as usize };
            }
            "board" => {
                let wanted = args.join(" ").to_lowercase();
                let names = || self.boards.iter().map(|b| b.name.to_lowercase());
                // "Pico" is also a part of "Pico 2".
                let found = names().position(|n| n == wanted).or_else(|| names().position(|n| n.contains(&wanted)));
                self.board = found.ok_or("There is no such board in the list.")?;
            }
            "verify" => self.verify()?,
            "export" => self.export(Target::ALL.into_iter().find(|t| Some(&t.word()) == args.first()).ok_or_else(usage)?, args.get(1))?,
            "sketch" => {
                let sensor = match args.first() {
                    Some(a) => Sensor::ALL.into_iter().find(|s| s.word() == *a).ok_or_else(usage)?,
                    None => {
                        let (rate, axes) = self.format();
                        let sensor = self.project.sensor.unwrap_or(Sensor::suggest(rate, axes.len()));
                        self.sketch = Some((sensor, if sensor.fits(rate, axes.len()) { rate } else { sensor.rates().0 }));
                        return Ok(());
                    }
                };
                let rate = if args.len() > 1 { number(1)?.clamp(0.1, sensor.rates().1) } else { sensor.rates().0 };
                if self.project.sensor != Some(sensor) {
                    (self.project.sensor, self.code, self.dirty) = (Some(sensor), None, true);
                }
                self.sketch = Some((sensor, rate));
                let file = self.collecting().ok_or_else(usage)?;
                self.sketch = None;
                if let Some(folder) = self.folder_for(args.get(2), "sketch")? {
                    let to = folder.join(&file.path);
                    export::write(&[file], &folder)?;
                    self.write(Kind::Good, format!("Wrote {}. Open it in the Arduino IDE, load it onto the board, then connect the board here", to.display()));
                }
            }
            "report" => {
                let (build, t) = self.trained().ok_or("There is no build yet. Train one first.")?;
                let tested = self.tested.as_ref().filter(|t| t.build == build).map(|t| &t.scores);
                let file = export::report(t, tested)?;
                let folder = self.folder_for(args.first(), "export")?;
                if let Some(folder) = folder {
                    export::write(&[file], &folder)?;
                    self.write(Kind::Good, format!("Wrote {}", folder.join("REPORT.md").display()));
                }
            }
            "undo" | "redo" => {
                let now = self.snapshot();
                let (from, to) = if name == "undo" { (&mut self.undo, &mut self.redo) } else { (&mut self.redo, &mut self.undo) };
                let before = from.pop().ok_or(format!("There is nothing to {name}."))?;
                to.push(now);
                (self.project.data, self.project.quiet) = (before.data, before.quiet);
                self.project.note_labels();
                (self.span, self.range) = (None, None);
                if self.recording().is_none() {
                    self.selected = None;
                }
                self.changed();
            }
            other => {
                let near = crate::command::matching(&other[..other.len().min(2)]).next().map_or(String::new(), |c| format!(" Did you mean {}?", c.0));
                return Err(format!("There is no command \"{other}\".{near}"));
            }
        }
        if matches!(name.as_str(), "suggest" | "window" | "block" | "layers" | "epochs" | "use" | "goal" | "normal" | "watch") {
            self.dirty = true;
        }
        Ok(())
    }

    pub fn import(&mut self, files: Vec<PathBuf>) {
        let (items, notes) = import::find(&files);
        for n in notes {
            self.info(n);
        }
        if items.is_empty() {
            return self.bad("There are no recordings in it.");
        }
        self.read(items, self.format().0);
    }

    /// Reads files in the background. A new kind of table is shown first, so that nobody has to
    /// find out later what a column was taken for.
    fn read(&mut self, items: Vec<Item>, rate: f32) {
        if self.dialogs {
            for i in items.iter().filter(|i| import::is_table(&i.path)) {
                if let Ok(look) = import::look(&i.path)
                    && !self.roles.contains_key(&import::key(&look.names))
                {
                    let path = i.path.clone();
                    self.columns = Some(Columns { items, path, look, rate });
                    return;
                }
            }
        }
        let options = Options { rate, target: self.project.data.format().ok().map(|f| f.0), roles: self.roles.clone() };
        self.start("Import", 0, move |stop, _| Ok(Done::Imported(import::read_all(&items, &options, stop))));
    }

    fn label(&mut self, name: String) -> Result<(), String> {
        self.own()?;
        let ids = self.marked();
        if ids.len() > 1 {
            self.change(&ids, |r| r.label_all(&name));
            self.project.note_labels();
            self.info(format!("Labelled {} recordings as {name}", ids.len()));
            self.label = name;
            return Ok(());
        }
        self.remember();
        let (span, range) = (self.span, self.range.take());
        if let Some(r) = self.recording_mut() {
            match (span, range) {
                (Some(i), _) if i < r.spans.len() => r.spans[i].label = name.clone(),
                (_, Some((from, to))) => {
                    // The new label wins where it covers old ones.
                    let mut rest = Vec::new();
                    for s in r.spans.drain(..) {
                        if s.from < from {
                            rest.push(Span { to: s.to.min(from), ..s.clone() });
                        }
                        if s.to > to {
                            rest.push(Span { from: s.from.max(to), ..s });
                        }
                    }
                    rest.push(Span { from, to, label: name.clone() });
                    rest.sort_by_key(|s| s.from);
                    r.spans = rest;
                }
                _ => r.label_all(&name),
            }
        }
        self.project.note_labels();
        self.label = name;
        Ok(())
    }

    fn folder_for(&self, given: Option<&&str>, title: &str) -> Result<Option<PathBuf>, String> {
        match given {
            Some(p) => Ok(Some(PathBuf::from(p))),
            None if self.dialogs => Ok(rfd::FileDialog::new().set_title(format!("Folder for the {title}")).pick_folder()),
            None => Err("Name a folder.".into()),
        }
    }

    fn export(&mut self, target: Target, path: Option<&&str>) -> Result<(), String> {
        let (_, model) = self.model().ok_or("There is no build yet. Train one first.")?;
        let files = self.files(target, &model)?;
        let path = match path {
            None if self.dialogs && target == Target::Arduino => {
                let dialog = rfd::FileDialog::new().set_file_name("reflex.zip").add_filter("Arduino library", &["zip"]);
                dialog.set_title("Save the library").save_file()
            }
            _ => self.folder_for(path, "export")?,
        };
        if let Some(path) = path {
            export::write(&files, &path)?;
            self.write(Kind::Good, format!("Wrote {} files for {} to {}", files.len(), target.name(), path.display()));
        }
        Ok(())
    }

    /// The command that records with the settings on the screen.
    pub fn record_line(&self) -> String {
        format!("record {} {}", quote(self.label.trim()), self.take_seconds)
    }
}

/// The two streams of the rehearsal have the highest numbers there are.
fn stage_of(id: u64) -> Option<usize> {
    (0..2).find(|k| id == u64::MAX - *k as u64)
}

/// An outcome in words.
fn said(o: &Outcome) -> String {
    let alarms = if o.wrong == 1 { "alarm" } else { "alarms" };
    format!("{} of {} heard, {} false {alarms} in {:.0} minutes, {} heard twice", o.found, o.found + o.missed, o.wrong, o.seconds / 60.0, o.again)
}

/// What the share of a goal is a share of.
pub fn theirs(goal: Goal) -> &'static str {
    match goal {
        Goal::Kinds => "right",
        Goal::Normal => "told apart",
        Goal::Number => "explained",
    }
}

/// What a watching model noticed, in words.
fn noticed(alarms: &[Alarm]) -> String {
    let count = |strange: bool| {
        let own = alarms.iter().filter(|a| a.strange == strange);
        (own.clone().filter(|a| if strange { a.right > 0 } else { a.wrong > 0 }).count(), own.count())
    };
    let ((found, strange), (wrong, normal)) = (count(true), count(false));
    format!("{found} of {strange} recordings with something unusual were noticed, false alarms in {wrong} of {normal} normal ones")
}

fn cuts(r: &Recording) -> Vec<(usize, usize)> {
    events(&r.samples, r.axes.len(), (r.rate * if r.rate >= 4000.0 { 0.9 } else { 1.5 }) as usize)
}

fn scene(word: &str) -> Option<Scene> {
    match word {
        "wrist" => Some(Scene::Wrist),
        "motor" => Some(Scene::Machine),
        "room" => Some(Scene::Room),
        "pump" => Some(Scene::Pump),
        _ => None,
    }
}

fn now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs())
}
