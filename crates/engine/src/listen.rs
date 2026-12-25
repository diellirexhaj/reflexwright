//! Turns a stream of answers into events: "somebody clapped", once, and not forty times.

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Listening {
    /// Mean of this many answers in a row.
    pub average: usize,
    /// How sure the answer has to be, from 0 to 1.
    pub threshold: f32,
    /// Silence after an event, in answers.
    pub rest: usize,
    /// Above this the signal counts as unusual. 0 switches it off. It takes `average` answers in a
    /// row, so that a single odd one is no alarm.
    pub unusual: f32,
}

impl Default for Listening {
    fn default() -> Self {
        Self { average: 3, threshold: 0.7, rest: 4, unusual: 0.0 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Heard {
    /// Not sure enough.
    Unsure,
    Unusual,
    Class(usize),
}

#[derive(Clone, Debug)]
pub struct Listener {
    settings: Listening,
    /// Classes that mean "nothing is happening" and never count as an event.
    quiet: Vec<bool>,
    history: Vec<f32>,
    filled: usize,
    at: usize,
    pub mean: Vec<f32>,
    rest: usize,
    last: Heard,
    /// Unusual answers in a row.
    odd: usize,
    /// The answers are a measured number and not shares, so there is nothing to be sure of.
    number: bool,
}

impl Listener {
    pub fn new(settings: &Listening, quiet: Vec<bool>, number: bool) -> Self {
        let n = quiet.len();
        let average = settings.average.max(1);
        Self {
            settings: Listening { average, ..settings.clone() },
            history: vec![0.0; n * average],
            mean: vec![0.0; n],
            quiet,
            filled: 0,
            at: 0,
            rest: 0,
            last: Heard::Unsure,
            odd: 0,
            number,
        }
    }

    /// Takes the next answer. Returns what is heard now, and whether a new event starts here.
    pub fn push(&mut self, shares: &[f32], unusual: f32) -> (Heard, bool) {
        let n = self.mean.len();
        self.history[self.at * n..][..n].copy_from_slice(shares);
        self.at = (self.at + 1) % self.settings.average;
        self.filled = (self.filled + 1).min(self.settings.average);
        for c in 0..n {
            let mut sum = 0.0;
            for k in 0..self.filled {
                sum += self.history[k * n + c];
            }
            self.mean[c] = sum / self.filled as f32;
        }
        let mut best = 0;
        for c in 1..n {
            if self.mean[c] > self.mean[best] {
                best = c;
            }
        }
        let odd = self.settings.unusual > 0.0 && unusual > self.settings.unusual;
        self.odd = if odd { (self.odd + 1).min(self.settings.average) } else { 0 };
        let sure = self.number || self.mean[best] >= self.settings.threshold;
        let heard = if self.odd == self.settings.average {
            Heard::Unusual
        } else if !odd && self.filled == self.settings.average && sure {
            Heard::Class(best)
        } else {
            Heard::Unsure
        };
        self.rest = self.rest.saturating_sub(1);
        let counts = match heard {
            Heard::Class(c) => !self.quiet[c],
            Heard::Unusual => true,
            Heard::Unsure => false,
        };
        let event = counts && heard != self.last && self.rest == 0;
        if event {
            self.rest = self.settings.rest;
        }
        // A short moment of doubt does not end what was heard, a quiet class does.
        if event || matches!(heard, Heard::Class(c) if self.quiet[c]) || (heard == Heard::Unsure && self.rest == 0) {
            self.last = heard;
        }
        (heard, event)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn events(settings: Listening, answers: &[[f32; 2]]) -> Vec<usize> {
        let mut l = Listener::new(&settings, vec![true, false], false);
        (0..answers.len()).filter(|&i| l.push(&answers[i], 0.0).1).collect()
    }

    const QUIET: [f32; 2] = [0.95, 0.05];
    const CLAP: [f32; 2] = [0.05, 0.95];

    #[test]
    fn one_clap_is_one_event() {
        let settings = Listening { average: 2, threshold: 0.7, rest: 3, unusual: 0.0 };
        let answers = [QUIET, QUIET, CLAP, CLAP, CLAP, CLAP, CLAP, CLAP, QUIET, QUIET, CLAP, CLAP];
        assert_eq!(events(settings, &answers), [3, 11]);
    }

    #[test]
    fn a_single_odd_answer_is_no_event() {
        let settings = Listening { average: 3, threshold: 0.7, rest: 3, unusual: 0.0 };
        assert!(events(settings, &[QUIET, QUIET, QUIET, CLAP, QUIET, QUIET]).is_empty());
    }

    #[test]
    fn unusual_signals_are_reported() {
        let settings = Listening { unusual: 1.5, ..Default::default() };
        let mut l = Listener::new(&settings, vec![true, false], false);
        let mut hear = |unusual: f32| l.push(&QUIET, unusual);
        assert_eq!([1.0, 1.0, 1.0].map(&mut hear).map(|h| h.0), [Heard::Unsure, Heard::Unsure, Heard::Class(0)]);
        assert_eq!([9.0, 9.0].map(&mut hear), [(Heard::Unsure, false); 2], "it may be a single knock");
        assert_eq!([9.0, 9.0].map(&mut hear), [(Heard::Unusual, true), (Heard::Unusual, false)]);
        assert_eq!(hear(1.0).0, Heard::Class(0));
    }

    #[test]
    fn a_number_is_only_smoothed() {
        let settings = Listening { average: 2, ..Default::default() };
        let mut l = Listener::new(&settings, vec![true], true);
        assert_eq!(l.push(&[-4.0], 0.0), (Heard::Unsure, false));
        assert_eq!(l.push(&[-2.0], 0.0), (Heard::Class(0), false));
        assert_eq!(l.mean, [-3.0]);
    }
}
