//! A trained model with everything it needs to answer.

use reflexwright_engine::anomaly::Anomaly;
use reflexwright_engine::features::{Block, Extractor, Input, Scaler, Scratch};
use reflexwright_engine::listen::{Listener, Listening};
use reflexwright_engine::quant::Net8;
use crate::recipe::Goal;
use serde::{Deserialize, Serialize};
use std::ops::Deref;

/// How the number of a network becomes a real one.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Number {
    pub middle: f32,
    pub spread: f32,
    pub unit: String,
    /// Smallest and largest one in training.
    pub range: [f32; 2],
}

impl Number {
    /// With as many places as make sense in this range, and the unit.
    pub fn write(&self, v: f32) -> String {
        let text = self.short(v);
        if self.unit.is_empty() { text } else { format!("{text} {}", self.unit) }
    }

    pub fn short(&self, v: f32) -> String {
        let places = (2.0 - (self.range[1] - self.range[0]).max(1e-6).log10()).ceil().clamp(0.0, 6.0) as usize;
        format!("{v:.places$}")
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Model {
    pub name: String,
    /// What it tells apart. A model for numbers has only the name of the number here, one that knows
    /// only what is normal has `normal`.
    pub classes: Vec<String>,
    /// Classes that mean "nothing is happening".
    pub quiet: Vec<bool>,
    pub axes: Vec<String>,
    pub input: Input,
    /// Readings from one answer to the next.
    pub stride: usize,
    pub block: Block,
    pub scaler: Scaler,
    pub net: Net8,
    pub anomaly: Option<Anomaly>,
    /// For models that predict a number.
    #[serde(default)]
    pub number: Option<Number>,
    pub listening: Listening,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Answer {
    /// How sure it is of every class. A model for numbers has its number here.
    pub shares: Vec<f32>,
    /// 0 without a check for unusual signals.
    pub unusual: f32,
}

/// A model that is ready to run, with its tables and memory. It borrows the model or shares it.
pub struct Runner<M> {
    pub model: M,
    pub extractor: Extractor,
    features: Vec<f32>,
    scratch: Scratch,
}

impl Model {
    pub fn goal(&self) -> Goal {
        match () {
            _ if self.number.is_some() => Goal::Number,
            _ if self.net.layers.is_empty() => Goal::Normal,
            _ => Goal::Kinds,
        }
    }

    pub fn listener(&self, listening: &Listening) -> Listener {
        Listener::new(listening, self.quiet.clone(), self.number.is_some())
    }

    /// Shares or numbers for features that are scaled already.
    pub fn shares(&self, features: &[f32]) -> Vec<f32> {
        match &self.number {
            Some(n) => vec![self.net.outputs(features)[0] * n.spread + n.middle],
            None => self.net.run(features),
        }
    }

    pub fn runner(&self) -> Result<Runner<&Model>, String> {
        Runner::new(self)
    }
}

impl<M: Deref<Target = Model>> Runner<M> {
    pub fn new(model: M) -> Result<Self, String> {
        let extractor = Extractor::new(&model.block, model.input)?;
        Ok(Self { model, features: vec![0.0; extractor.len()], extractor, scratch: Scratch::default() })
    }

    pub fn answer(&mut self, window: &[f32]) -> Answer {
        self.extractor.run(window, &mut self.features, &mut self.scratch);
        let unusual = self.model.anomaly.as_ref().map_or(0.0, |a| a.score(&self.features, &self.model.scaler));
        self.model.scaler.apply(&mut self.features);
        Answer { shares: self.model.shares(&self.features), unusual }
    }

    /// The scaled features of the last window.
    pub fn features(&self) -> &[f32] {
        &self.features
    }
}
