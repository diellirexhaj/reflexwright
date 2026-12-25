//! Example projects from simulated sensors, to look around without any hardware.

use crate::data::{Dataset, Recording, Span, events};
use crate::simulate::{Scene, Simulator};
use std::sync::Arc;

/// Recordings of every class of a scene, some of them set aside for the test.
pub fn dataset(scene: Scene, takes: usize, seconds: f32) -> Dataset {
    let mut data = Dataset::default();
    for (class, label) in scene.classes().iter().enumerate() {
        for take in 0..takes {
            let seed = 1000 * class as u64 + take as u64 + 17;
            let mut samples = Vec::new();
            Simulator::new(scene, class, seed).read((scene.rate() * seconds) as usize, &mut samples);
            let mut r = Recording {
                id: (class * takes + take + 1) as u64,
                name: format!("{} {:02}", label.replace(' ', "-"), take + 1),
                rate: scene.rate(),
                axes: scene.axes(),
                samples: Arc::new(samples),
                spans: Vec::new(),
                test: false,
                off: false,
                group: String::new(),
                source: "simulated".into(),
                made: 0,
            };
            if scene == Scene::Room && class > 0 {
                // Single sounds with pauses in between: label only the sounds.
                let len = (scene.rate() * 0.9) as usize;
                r.spans = events(&r.samples, 1, len)
                    .into_iter()
                    .map(|(from, to)| Span { from, to, label: label.to_string() })
                    .collect();
            } else {
                r.label_all(label);
            }
            data.recordings.push(r);
        }
    }
    data.split(0.25, 1);
    data
}
