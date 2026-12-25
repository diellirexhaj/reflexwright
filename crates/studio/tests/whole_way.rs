//! From recordings to code for a chip, once for every kind of feature.

use reflexwright_engine::features::{Block, Movement, Sound, Spectrogram, Use, Waveform};
use reflexwright_engine::filter::Filter;
use reflexwright_engine::net::Layer;
use reflexwright_studio::build::{News, Trained, build, test};
use reflexwright_studio::cost;
use reflexwright_studio::data::Dataset;
use reflexwright_studio::examples;
use reflexwright_studio::recipe::Recipe;
use reflexwright_studio::simulate::{Scene, Simulator};
use reflexwright_studio::verify::{Language, compiler, prove};
use std::sync::atomic::AtomicBool;

use reflexwright_studio::build::spread;
use reflexwright_studio::recipe::Goal;
use reflexwright_studio::rehearse;

fn make(scene: Scene, data: &Dataset, change: impl FnOnce(&mut Recipe)) -> Trained {
    let mut recipe = Recipe::suggest(scene.rate(), scene.axes().len());
    recipe.training.epochs = 25;
    change(&mut recipe);
    let quiet = vec![scene.classes()[0].to_string()];
    build(data, &recipe, scene.name(), &quiet, &AtomicBool::new(false), |n| {
        if let News::Line(l) = n {
            println!("  {l}");
        }
    })
    .unwrap()
}

/// Bytes of memory and of tables in a compiled file of Microsoft C. The numbers inside of the
/// calculations lie in small shared sections of their own, they belong to the code.
fn sections(file: &std::path::Path) -> (usize, usize) {
    const SHARED: usize = 0x1000;
    let bytes = std::fs::read(file).unwrap();
    let short = |at: usize| u16::from_le_bytes([bytes[at], bytes[at + 1]]) as usize;
    let long = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
    let mut out = (0, 0);
    for i in 0..short(2) {
        let at = 20 + short(16) + 40 * i;
        let size = long(at + 16);
        if std::env::var_os("SECTIONS").is_some() {
            println!("    {} {size} {:x}", String::from_utf8_lossy(&bytes[at..at + 8]), long(at + 36));
        }
        if long(at + 36) & SHARED != 0 {
            continue;
        }
        match &bytes[at..at + 5] {
            b".bss\0" | b".data" => out.0 += size,
            b".rdat" => out.1 += size,
            _ => {}
        }
    }
    out
}

fn check(scene: Scene, data: &Dataset, change: impl FnOnce(&mut Recipe), at_least: f32) -> Trained {
    let trained = make(scene, data, change);
    let model = &trained.model;
    let (cuts, scores) = test(data, &trained, 0.0).map(|t| (t.cuts, t.scores)).unwrap();
    println!("  test accuracy {:.3} on {} windows {:?}", scores.accuracy(), scores.total(), scores.errors);
    let need = cost::of(model).unwrap();
    assert!(scores.accuracy() >= at_least, "{:.3}: {:?}", scores.accuracy(), scores.table);
    let windows: Vec<Vec<f32>> = cuts
        .iter()
        .step_by(cuts.len().div_ceil(60))
        .map(|c| {
            let mut w = vec![0.0; model.input.len * model.input.axes];
            data.recordings[c.recording].copy(c.start, &mut w);
            w
        })
        .collect();
    let mut stream = Vec::new();
    let mut sensor = Simulator::new(scene, 0, 99);
    for class in 0..scene.classes().len() {
        sensor.switch(class);
        sensor.read(model.input.len * 2, &mut stream);
    }
    std::thread::scope(|s| {
        for language in [Language::C, Language::Rust] {
            let (windows, stream) = (&windows, &stream);
            s.spawn(move || {
                if language == Language::C && compiler().is_none() {
                    println!("  no C compiler here, the C export was not tried");
                    return;
                }
                let folder = tempfile::tempdir().unwrap();
                let proof = prove(language, model, windows, stream, folder.path()).unwrap();
                println!("  {proof:?}");
                assert!(proof.holds(), "{proof:?}");
                if proof.compiler == "Microsoft C" {
                    let (memory, constants) = sections(&folder.path().join("reflex.obj"));
                    println!("  memory {memory} {}, constants {constants} {}", need.ram, need.constants);
                    // The compiler may add a few bytes to line things up.
                    assert!(memory.abs_diff(need.ram) <= 64, "{memory} bytes instead of {}", need.ram);
                    assert!(constants.abs_diff(need.constants) <= 400, "{constants} bytes instead of {}", need.constants);
                }
            });
        }
    });
    trained
}

fn layers() -> Vec<Layer> {
    vec![
        Layer::Conv { filters: 12, kernel: 5 },
        Layer::Pool { size: 2 },
        Layer::Separable { filters: 16, kernel: 3 },
        Layer::Average,
    ]
}

// One test for each kind of model, so that they run side by side.

#[test]
fn movement() {
    let data = examples::dataset(Scene::Wrist, 6, 10.0);
    check(Scene::Wrist, &data, |r| (r.groups, r.listening.unusual) = (4, 1.5), 0.95);
}

#[test]
fn filtered_movement() {
    let data = examples::dataset(Scene::Wrist, 6, 10.0);
    let filter = Filter::Low { hz: 12.0, order: 4 };
    let block = Block::Movement(Movement { tilt: false, filter, fft: 64, ..Default::default() });
    check(Scene::Wrist, &data, |r| r.block = block, 0.95);
}

#[test]
fn every_feature_of_movement() {
    let data = examples::dataset(Scene::Wrist, 6, 10.0);
    let block = Block::Movement(Movement {
        extremes: true,
        crossings: true,
        quarters: true,
        peak: true,
        uses: vec![Use::All, Use::Mean, Use::All],
        ..Default::default()
    });
    check(Scene::Wrist, &data, |r| r.block = block.clone(), 0.95);
    // And without the spectrum.
    let Block::Movement(m) = block else { unreachable!() };
    let block = Block::Movement(Movement { spectrum: false, uses: vec![Use::Off], ..m });
    check(Scene::Wrist, &data, |r| r.block = block, 0.85);
}

#[test]
fn waveform() {
    let data = examples::dataset(Scene::Wrist, 6, 10.0);
    check(Scene::Wrist, &data, |r| (r.block, r.layers) = (Block::Waveform(Waveform { steps: 50 }), layers()), 0.9);
}

#[test]
fn spectrogram() {
    let data = examples::dataset(Scene::Wrist, 6, 10.0);
    let block = Block::Spectrogram(Spectrogram { fft: 32, hop: 16 });
    check(Scene::Wrist, &data, |r| (r.block, r.layers) = (block, layers()), 0.9);
}

#[test]
fn machine() {
    let data = examples::dataset(Scene::Machine, 5, 6.0);
    check(Scene::Machine, &data, |r| r.groups = 3, 0.85);
}

/// Only what is normal is learned. The damaged machines are never shown to it.
fn watch(shaped: bool, watched: &[&str]) {
    let data = examples::dataset(Scene::Machine, 8, 5.0);
    let trained = check(
        Scene::Machine,
        &data,
        |r| {
            r.aim(Goal::Normal);
            r.normal = vec!["off".into(), "healthy".into()];
            r.shaped = shaped;
            r.watched = watched.iter().map(|w| w.to_string()).collect();
        },
        0.85,
    );
    let (usual, strange) = spread(&data, &trained).unwrap().sides();
    let apart = reflexwright_studio::tune::apart(&usual, &strange).0;
    // No fault was ever in training, but most of the normal recordings were, so those do not count.
    let normal = trained.normal();
    let takes = rehearse::takes_of(&data, &trained.model, |r| r.test || r.spans.iter().any(|s| !normal.contains(&s.label))).unwrap();
    let alarms = rehearse::alarms(&data, &trained.model, trained.normal(), &takes, &trained.model.listening);
    let count = |strange: bool, raised: bool| alarms.iter().filter(|a| a.strange == strange && (a.right + a.wrong > 0) == raised).count();
    let (faults, unseen) = (count(true, true) + count(true, false), count(false, true) + count(false, false));
    println!("  apart {apart:.3}, faults noticed {} of {faults}, false alarms in {} of {unseen} that it never saw", count(true, true), count(false, true));
    assert!(faults == 16 && unseen >= 4);
    assert!(apart > 0.9 && count(true, true) >= 13 && count(false, true) <= 1);
}

#[test]
fn only_what_is_normal() {
    watch(true, &["x strength", "y strength", "z strength", "x peaks", "y peaks", "z peaks", "x 400 Hz", "z 400 Hz"]);
}

/// The way the app goes by itself, judged by many sessions that did not exist when it was trained. A
/// handful of test recordings cannot show how often a false alarm comes.
#[test]
fn many_new_sessions() {
    let data = examples::dataset(Scene::Machine, 9, 5.0);
    let mut new = examples::dataset(Scene::Machine, 45, 4.0);
    new.recordings.retain(|r| r.name.rsplit(' ').next().unwrap().parse::<usize>().unwrap() > 9);
    let mut recipe = Recipe::suggest(1600.0, 3);
    recipe.aim(Goal::Normal);
    recipe.normal = vec!["off".into(), "healthy".into()];
    recipe.watched = reflexwright_studio::watch::suggest(&data, &recipe, 12).unwrap().into_iter().map(|p| p.name).collect();
    recipe.shaped = true;
    let trained = build(&data, &recipe, "sessions", &[], &AtomicBool::new(false), |_| {}).unwrap();
    let takes = rehearse::takes_of(&new, &trained.model, |_| true).unwrap();
    let alarms = rehearse::alarms(&new, &trained.model, trained.normal(), &takes, &trained.model.listening);
    let count = |strange: bool| {
        let own = alarms.iter().filter(|a| a.strange == strange);
        (own.clone().filter(|a| a.right + a.wrong > 0).count(), own.count())
    };
    let ((found, faults), (wrong, normal)) = (count(true), count(false));
    println!("  {found} of {faults} faults noticed, false alarms in {wrong} of {normal} normal sessions");
    assert_eq!((faults, normal), (72, 72));
    assert!(found >= 68 && wrong <= 5);
}

#[test]
fn only_what_is_normal_in_round_groups() {
    watch(false, &[]);
}

#[test]
fn a_number() {
    let mut data = examples::dataset(Scene::Pump, 6, 6.0);
    // Two values are never shown to it.
    for r in &mut data.recordings {
        r.test |= r.name.starts_with("15-") || r.name.starts_with("30-");
    }
    let trained = check(Scene::Pump, &data, |r| (r.goal, r.training.epochs, r.groups, r.listening.unusual) = (Goal::Number, 60, 3, 2.0), 0.9);
    let number = trained.model.number.as_ref().unwrap();
    assert_eq!((number.unit.as_str(), number.range), ("l/min", [0.0, 40.0]));
    let tried = test(&data, &trained, 0.0).unwrap();
    let new: Vec<f32> = tried
        .cuts
        .iter()
        .zip(&tried.shares)
        .filter(|(c, _)| tried.labels[c.class] == "15 l/min")
        .map(|(_, s)| s[0])
        .collect();
    let mean = new.iter().sum::<f32>() / new.len() as f32;
    println!("  15 l/min was never shown, and it says {mean:.2}");
    assert!((mean - 15.0).abs() < 3.0, "{mean}");
}

#[test]
fn sound_that_is_normal() {
    let data = examples::dataset(Scene::Room, 6, 12.0);
    let change = |r: &mut Recipe| {
        r.aim(Goal::Normal);
        r.normal = vec!["background".into()];
        (r.groups, r.shaped) = (2, false);
    };
    check(Scene::Room, &data, change, 0.6);
}

#[test]
fn sound() {
    let data = examples::dataset(Scene::Room, 6, 12.0);
    check(Scene::Room, &data, |_| {}, 0.9);
}

#[test]
fn compressed_sound() {
    let data = examples::dataset(Scene::Room, 6, 12.0);
    let block = Block::Sound(Sound { coefficients: 13, ..Default::default() });
    check(Scene::Room, &data, |r| (r.block, r.groups) = (block, 3), 0.9);
}

/// A short search for every goal. Whether it learns is tested where it is written.
#[test]
fn the_tuner_works_for_every_goal() {
    use reflexwright_studio::tune::{Budget, Origin, search};
    std::thread::scope(|s| {
        for (scene, goal) in [(Scene::Wrist, Goal::Kinds), (Scene::Machine, Goal::Normal), (Scene::Pump, Goal::Number)] {
            s.spawn(move || {
                let data = examples::dataset(scene, 4, 4.0);
                let mut recipe = Recipe::suggest(scene.rate(), scene.axes().len());
                recipe.aim(goal);
                // Every goal has to work with what it starts with.
                assert!(recipe.extractor(scene.rate(), scene.axes().len()).is_ok_and(|e| !recipe.shaped || e.channels <= 48));
                if goal == Goal::Normal {
                    assert!(search(&data, &recipe, &[], &Budget::of(&cost::BOARDS[0]), 3, &AtomicBool::new(false), |_| {}).is_err(), "nothing to compare with");
                    recipe.normal = vec!["healthy".into()];
                }
                let budget = Budget { ram: 20_000, ..Budget::of(&cost::BOARDS[0]) };
                let mut tries = Vec::new();
                search(&data, &recipe, &[], &budget, 12, &AtomicBool::new(false), |t| tries.push(t)).unwrap();
                let good: Vec<_> = tries.into_iter().filter_map(|t| t.map_err(|e| println!("  {goal:?}: {e}")).ok()).collect();
                assert!(good.len() >= 10 && good[0].origin == Origin::Yours);
                assert!(good.iter().any(|t| matches!(t.origin, Origin::Learned(_))) && good.iter().any(|t| t.full));
                let best = good.iter().min_by(|a, b| budget.order(a, b)).unwrap();
                println!("  {goal:?}: {:.3} {} {:?}", best.accuracy, reflexwright_studio::tune::describe(&best.recipe), best.origin);
                assert!(best.fits && best.accuracy > 0.8, "{best:?}");
                assert!(good.iter().all(|t| !t.fits || t.cost.ram <= 20_000));
            });
        }
    });
}

#[test]
fn packages_are_complete() {
    use reflexwright_studio::export::{Checks, Kit, Target, report, write};
    let data = examples::dataset(Scene::Wrist, 4, 6.0);
    let trained = make(Scene::Wrist, &data, |r| r.training.epochs = 8);
    let folder = tempfile::tempdir().unwrap();
    for target in Target::ALL {
        let checks = Checks::new(&trained.model, &data).unwrap();
        let files = target.files(&Kit { model: &trained.model, sensor: None, checks: Some(checks) }).unwrap();
        write(&files, &folder.path().join(target.word())).unwrap();
        write(&files, &folder.path().join(format!("{}.zip", target.word()))).unwrap();
        for f in &files {
            assert_eq!(std::fs::read_to_string(folder.path().join(target.word()).join(&f.path)).unwrap(), f.text);
            // Nothing may be left of the templates.
            assert!(!f.text.contains("{{") && !f.text.is_empty(), "{}", f.path);
        }
    }
    let sketch = std::fs::read_to_string(folder.path().join("arduino/examples/Listen/Listen.ino")).unwrap();
    assert!(sketch.contains("next += 10000; // 100 readings per second"), "{sketch}");
    let text = report(&trained, Some(&trained.held)).unwrap().text;
    assert!(text.contains("| **wave** |") && text.contains("Raspberry Pi Pico"), "{text}");
}
