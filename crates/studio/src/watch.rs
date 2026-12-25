//! Which features are worth watching. A few good ones notice more than hundreds of them, because
//! every one that says nothing hides a little of those that do.

use crate::build::extract;
use crate::data::{Cut, Dataset};
use crate::recipe::Recipe;
use rayon::prelude::*;
use reflexwright_engine::anomaly::summaries;
use reflexwright_engine::features::Scaler;

/// A feature that was picked, and why.
#[derive(Clone, Debug, PartialEq)]
pub struct Pick {
    pub name: String,
    /// The label it shows best, with how many deviations away from normal that is. Without examples of
    /// anything else: nothing.
    pub shows: Option<(String, f32)>,
    /// How steady it is from one normal recording to the next: 1 is as steady as within one.
    pub steady: f32,
}

fn mean_and_square(values: impl Iterator<Item = f32>) -> (f32, f32) {
    let (mut n, mut sum, mut square) = (0usize, 0.0f64, 0.0f64);
    for v in values {
        (n, sum, square) = (n + 1, sum + v as f64, square + v as f64 * v as f64);
    }
    let mean = sum / n.max(1) as f64;
    (mean as f32, (square / n.max(1) as f64 - mean * mean).max(0.0) as f32)
}

/// Picks up to `most` features. With recordings of something that is not normal, each of their
/// labels gets the features that show it best, in turns. Without them it takes the steadiest ones.
/// Features that rise and fall together are taken only once.
pub fn suggest(data: &Dataset, recipe: &Recipe, most: usize) -> Result<Vec<Pick>, String> {
    let (rate, axes) = data.format()?;
    let extractor = recipe.extractor(rate, axes.len())?;
    let (input, stride) = recipe.input(rate, axes.len())?;
    let names = extractor.names(&axes);
    let (normal, other): (Vec<String>, Vec<String>) = data.labels().into_keys().partition(|l| recipe.is_normal(l));
    let mut cuts: Vec<Cut> = data.cut(&normal, input.len, stride, false);
    if cuts.len() < 20 {
        return Err("Choosing features needs more training recordings of what is normal.".into());
    }
    let count = cuts.len();
    // What is set aside for the test stays unseen here too, or the test would praise a choice that
    // was made with its own recordings.
    let mut more = data.cut(&other, input.len, stride, false);
    more.iter_mut().for_each(|c| c.class += normal.len());
    cuts.extend(more);
    let features = extract(data, &cuts, &extractor);
    let width = extractor.len();
    let scaler = Scaler::fit(&features[..count * width], extractor.channels);
    let points = summaries(&features, width, &scaler, &[]);
    let (usual, strange) = points.split_at(count);

    let mut recordings: Vec<usize> = cuts[..count].iter().map(|c| c.recording).collect();
    recordings.dedup();
    let steady: Vec<f32> = (0..names.len())
        .into_par_iter()
        .map(|c| {
            let own: Vec<(f32, f32)> = recordings
                .iter()
                .map(|r| mean_and_square(usual.iter().zip(&cuts).filter(|(_, cut)| cut.recording == *r).map(|(p, _)| p[c])))
                .collect();
            let within = own.iter().map(|o| o.1).sum::<f32>() / own.len() as f32;
            let between = mean_and_square(own.iter().map(|o| o.0)).1;
            within / (within + between + 1e-9)
        })
        .collect();
    let deviation: Vec<f32> = (0..names.len()).map(|c| mean_and_square(usual.iter().map(|p| p[c])).1.sqrt()).collect();
    // A feature that never changes cannot be compared with anything.
    let usable: Vec<usize> = (0..names.len()).filter(|c| deviation[*c] > 1e-4).collect();

    // One ranking for every label that is not normal, or a single one by steadiness.
    type Ranking<'a> = (Option<&'a String>, Vec<(usize, f32)>);
    let mut rankings: Vec<Ranking> = other
        .iter()
        .enumerate()
        .filter_map(|(k, label)| {
            let mine: Vec<&Vec<f32>> = strange.iter().zip(&cuts[count..]).filter(|(_, c)| c.class == normal.len() + k).map(|(p, _)| p).collect();
            if mine.is_empty() {
                return None;
            }
            let far = |c: usize| {
                let middle = mean_and_square(usual.iter().map(|p| p[c])).0;
                // Half of the windows are at least this far away, so a few wild ones do not count.
                let mut off: Vec<f32> = mine.iter().map(|p| (p[c] - middle).abs() / deviation[c]).collect();
                off.sort_by(f32::total_cmp);
                off[off.len() / 2]
            };
            Some((Some(label), usable.iter().map(|&c| (c, far(c))).collect()))
        })
        .collect();
    if rankings.is_empty() {
        rankings.push((None, usable.iter().map(|&c| (c, steady[c])).collect()));
    }
    rankings.iter_mut().for_each(|r| r.1.sort_by(|a, b| b.1.total_cmp(&a.1)));

    let alike = |a: usize, b: usize| {
        let (ma, mb) = (mean_and_square(usual.iter().map(|p| p[a])).0, mean_and_square(usual.iter().map(|p| p[b])).0);
        let both = usual.iter().map(|p| ((p[a] - ma) * (p[b] - mb)) as f64).sum::<f64>() / count as f64;
        (both as f32 / (deviation[a] * deviation[b])).abs() > 0.95
    };
    let mut out: Vec<(usize, Pick)> = Vec::new();
    let mut next = vec![0; rankings.len()];
    while out.len() < most.min(usable.len()) {
        let before = out.len();
        for ((label, ranking), next) in rankings.iter().zip(&mut next) {
            while let Some(&(c, score)) = ranking.get(*next) {
                *next += 1;
                if out.len() < most && !out.iter().any(|(o, _)| *o == c || alike(*o, c)) {
                    let shows = label.map(|l| (l.clone(), score));
                    out.push((c, Pick { name: names[c].clone(), shows, steady: steady[c] }));
                    break;
                }
            }
        }
        if out.len() == before {
            break;
        }
    }
    Ok(out.into_iter().map(|o| o.1).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::examples;
    use crate::recipe::Goal;
    use crate::simulate::Scene;

    #[test]
    fn picks_what_shows_a_fault() {
        let mut data = examples::dataset(Scene::Machine, 6, 4.0);
        let mut recipe = Recipe::suggest(1600.0, 3);
        recipe.aim(Goal::Normal);
        recipe.normal = vec!["healthy".into()];
        let picks = suggest(&data, &recipe, 10).unwrap();
        assert_eq!(picks.len(), 10);
        let worn = picks.iter().filter_map(|p| p.shows.as_ref()).find(|s| s.0 == "bearing worn").unwrap();
        assert!(worn.1 > 3.0, "{picks:?}");
        let mut names: Vec<_> = picks.iter().map(|p| &p.name).collect();
        names.sort();
        names.dedup();
        assert_eq!(names.len(), 10);

        // Without any fault to look at it takes steady ones.
        data.recordings.retain(|r| r.label() == Some("healthy"));
        let picks = suggest(&data, &recipe, 6).unwrap();
        assert!(picks.len() == 6 && picks.iter().all(|p| p.shows.is_none() && p.steady > 0.5), "{picks:?}");
    }
}
