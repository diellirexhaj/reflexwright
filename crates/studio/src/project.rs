//! A project is a folder: `project.json`, recordings as WAV files that any audio program opens, and
//! the finished builds.

use crate::build::Trained;
use crate::cost::Board;
use crate::data::{Dataset, Recording, Span};
use crate::export::Sensor;
use crate::recipe::Recipe;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const VERSION: u32 = 1;

pub struct Project {
    pub folder: PathBuf,
    pub name: String,
    pub data: Dataset,
    pub recipe: Recipe,
    /// Labels that mean "nothing is happening".
    pub quiet: Vec<String>,
    /// All labels in the order in which they appeared, so that each keeps its colour.
    pub order: Vec<String>,
    pub builds: Vec<Trained>,
    /// The build that is used for live answers and for the export.
    pub active: Option<usize>,
    /// What the sketches read. Without a choice, whatever suits the data.
    pub sensor: Option<Sensor>,
    saved: Saved,
}

/// What already lies on the disk, so that saving again is quick.
#[derive(Default)]
struct Saved {
    folder: PathBuf,
    recordings: HashMap<u64, Arc<Vec<f32>>>,
    builds: usize,
}

#[derive(Serialize, Deserialize)]
struct Head {
    version: u32,
    name: String,
    recipe: Recipe,
    quiet: Vec<String>,
    #[serde(default)]
    order: Vec<String>,
    active: Option<usize>,
    #[serde(default)]
    sensor: Option<Sensor>,
    recordings: Vec<Entry>,
}

#[derive(Serialize, Deserialize)]
struct Entry {
    id: u64,
    name: String,
    rate: f32,
    axes: Vec<String>,
    spans: Vec<Span>,
    test: bool,
    off: bool,
    #[serde(default)]
    group: String,
    source: String,
    made: u64,
}

fn failed(what: &str, path: &Path, e: impl std::fmt::Display) -> String {
    format!("{what} {}: {e}", path.display())
}

pub fn write_wav(path: &Path, r: &Recording) -> Result<(), String> {
    let spec = hound::WavSpec {
        channels: r.axes.len() as u16,
        sample_rate: r.rate.round().max(1.0) as u32,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let new = path.with_extension("new");
    let write = || -> Result<(), hound::Error> {
        let mut w = hound::WavWriter::create(&new, spec)?;
        for &v in r.samples.iter() {
            w.write_sample(v)?;
        }
        w.finalize()
    };
    write().and_then(|_| Ok(std::fs::rename(&new, path)?)).map_err(|e| failed("Could not write", path, e))
}

/// Writes next to the old file first, so that a crash never leaves half a file.
fn replace(path: &Path, text: &str) -> Result<(), String> {
    let new = path.with_extension("new");
    std::fs::write(&new, text).and_then(|_| std::fs::rename(&new, path)).map_err(|e| failed("Could not write", path, e))
}

/// Boards that the user described. They belong to all projects, so they lie next to them.
pub fn own_boards(home: &Path) -> Result<Vec<Board>, String> {
    let path = home.join("boards.json");
    match std::fs::read_to_string(&path) {
        Ok(text) => serde_json::from_str(&text).map_err(|e| failed("Could not read", &path, e)),
        Err(_) => Ok(Vec::new()),
    }
}

pub fn keep_boards(home: &Path, boards: &[Board]) -> Result<(), String> {
    std::fs::create_dir_all(home).map_err(|e| failed("Could not create", home, e))?;
    let path = home.join("boards.json");
    replace(&path, &serde_json::to_string_pretty(boards).map_err(|e| failed("Could not write", &path, e))?)
}

impl Project {
    pub fn new(folder: PathBuf, name: &str) -> Self {
        Self {
            folder,
            name: name.into(),
            data: Dataset::default(),
            recipe: Recipe::suggest(100.0, 3),
            quiet: Vec::new(),
            order: Vec::new(),
            builds: Vec::new(),
            active: None,
            sensor: None,
            saved: Saved::default(),
        }
    }

    pub fn save(&mut self) -> Result<(), String> {
        if self.saved.folder != self.folder {
            self.saved = Saved { folder: self.folder.clone(), ..Saved::default() };
        }
        let (wavs, builds) = (self.folder.join("recordings"), self.folder.join("builds"));
        for f in [&wavs, &builds] {
            std::fs::create_dir_all(f).map_err(|e| failed("Could not create", f, e))?;
        }
        for r in &self.data.recordings {
            // Readings never change, only labels do. But a deleted number can come back with others.
            if !self.saved.recordings.get(&r.id).is_some_and(|s| Arc::ptr_eq(s, &r.samples)) {
                write_wav(&wavs.join(format!("{}.wav", r.id)), r)?;
                self.saved.recordings.insert(r.id, r.samples.clone());
            }
        }
        for (i, b) in self.builds.iter().enumerate() {
            let path = builds.join(format!("{}.json", i + 1));
            if i >= self.saved.builds {
                replace(&path, &serde_json::to_string(b).map_err(|e| failed("Could not write", &path, e))?)?;
                self.saved.builds = i + 1;
            }
        }
        let head = Head {
            version: VERSION,
            name: self.name.clone(),
            recipe: self.recipe.clone(),
            quiet: self.quiet.clone(),
            order: self.order.clone(),
            active: self.active,
            sensor: self.sensor,
            recordings: self
                .data
                .recordings
                .iter()
                .map(|r| Entry {
                    id: r.id,
                    name: r.name.clone(),
                    rate: r.rate,
                    axes: r.axes.clone(),
                    spans: r.spans.clone(),
                    test: r.test,
                    off: r.off,
                    group: r.group.clone(),
                    source: r.source.clone(),
                    made: r.made,
                })
                .collect(),
        };
        let path = self.folder.join("project.json");
        replace(&path, &serde_json::to_string_pretty(&head).map_err(|e| failed("Could not write", &path, e))?)
    }

    /// Opens a project. Recordings that cannot be read are left out and named in the second value.
    pub fn open(folder: &Path) -> Result<(Self, Vec<String>), String> {
        let path = folder.join("project.json");
        let text = std::fs::read_to_string(&path).map_err(|e| failed("Could not open", &path, e))?;
        let head: Head = serde_json::from_str(&text).map_err(|e| failed("Could not read", &path, e))?;
        if head.version > VERSION {
            return Err("This project was made with a newer version of Reflexwright.".into());
        }
        let mut problems = Vec::new();
        let mut data = Dataset::default();
        for e in head.recordings {
            let path = folder.join("recordings").join(format!("{}.wav", e.id));
            let samples = hound::WavReader::open(&path).and_then(|r| r.into_samples::<f32>().collect::<Result<Vec<_>, _>>());
            match samples {
                Ok(samples) if !e.axes.is_empty() && samples.len() % e.axes.len() == 0 => {
                    let len = samples.len() / e.axes.len();
                    let spans = e.spans.into_iter().filter(|s| s.from < s.to && s.to <= len).collect();
                    data.recordings.push(Recording {
                        id: e.id,
                        name: e.name,
                        rate: e.rate,
                        axes: e.axes,
                        samples: Arc::new(samples),
                        spans,
                        test: e.test,
                        off: e.off,
                        group: e.group,
                        source: e.source,
                        made: e.made,
                    });
                }
                Ok(_) => problems.push(format!("\"{}\" is damaged and was left out", e.name)),
                Err(error) => problems.push(format!("\"{}\" could not be read: {error}", e.name)),
            }
        }
        let mut builds = Vec::new();
        for i in 1.. {
            let path = folder.join("builds").join(format!("{i}.json"));
            let Ok(text) = std::fs::read_to_string(&path) else { break };
            match serde_json::from_str(&text) {
                Ok(b) => builds.push(b),
                Err(e) => {
                    problems.push(failed("Could not read", &path, e));
                    break;
                }
            }
        }
        let active = head.active.filter(|&a| a < builds.len());
        let saved = Saved {
            folder: folder.into(),
            recordings: data.recordings.iter().map(|r| (r.id, r.samples.clone())).collect(),
            builds: builds.len(),
        };
        let mut project = Self { folder: folder.into(), name: head.name, data, recipe: head.recipe, quiet: head.quiet, order: head.order, builds, active, sensor: head.sensor, saved };
        project.note_labels();
        Ok((project, problems))
    }

    /// Remembers labels that are new.
    pub fn note_labels(&mut self) {
        for s in self.data.recordings.iter().flat_map(|r| &r.spans) {
            if !self.order.contains(&s.label) {
                self.order.push(s.label.clone());
            }
        }
    }

    pub fn next_id(&self) -> u64 {
        self.data.recordings.iter().map(|r| r.id).max().unwrap_or(0) + 1
    }

    pub fn build(&self) -> Option<&Trained> {
        self.builds.get(self.active?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simulate::Scene;

    #[test]
    fn everything_comes_back() {
        let folder = tempfile::tempdir().unwrap();
        let mut p = Project::new(folder.path().join("demo"), "Demo ü");
        p.data = crate::examples::dataset(Scene::Wrist, 2, 3.0);
        p.quiet = vec!["still".into()];
        p.save().unwrap();
        p.save().unwrap();
        let (q, problems) = Project::open(&p.folder).unwrap();
        assert!(problems.is_empty(), "{problems:?}");
        assert_eq!((&q.name, &q.data, &q.recipe, &q.quiet), (&p.name, &p.data, &p.recipe, &p.quiet));
    }

    #[test]
    fn own_boards_are_kept() {
        let folder = tempfile::tempdir().unwrap();
        assert!(own_boards(folder.path()).unwrap().is_empty());
        let mine = Board { name: "My board".into(), chip: "STM32G4".into(), core: "m4".to_string().try_into().unwrap(), mhz: 170.0, ram_kb: 128, flash_kb: 512, sensors: "".into() };
        keep_boards(folder.path(), std::slice::from_ref(&mine)).unwrap();
        assert_eq!(own_boards(folder.path()).unwrap(), [mine]);
    }

    #[test]
    fn a_new_recording_never_gets_the_sound_of_a_deleted_one() {
        let folder = tempfile::tempdir().unwrap();
        let mut p = Project::new(folder.path().into(), "Demo");
        p.data = crate::examples::dataset(Scene::Wrist, 1, 2.0);
        p.save().unwrap();
        let mut last = p.data.recordings.pop().unwrap();
        last.id = p.next_id();
        last.samples = Arc::new(last.samples.iter().map(|v| v + 1.0).collect());
        p.data.recordings.push(last);
        p.save().unwrap();
        assert_eq!(Project::open(folder.path()).unwrap().0.data, p.data);
    }

    #[test]
    fn a_missing_recording_does_not_lose_the_project() {
        let folder = tempfile::tempdir().unwrap();
        let mut p = Project::new(folder.path().into(), "Demo");
        p.data = crate::examples::dataset(Scene::Wrist, 2, 3.0);
        p.save().unwrap();
        std::fs::remove_file(folder.path().join("recordings/1.wav")).unwrap();
        let (q, problems) = Project::open(folder.path()).unwrap();
        assert_eq!((q.data.recordings.len(), problems.len()), (7, 1));
    }
}
