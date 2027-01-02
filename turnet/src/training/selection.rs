//! Prediction anchors for a shared sequence of sensor readings.
use crate::{core::io::EncoderInput, training::dataset::TrainingSequence};
use std::{ops::Deref, sync::Arc};
#[derive(Debug, Clone)]
pub struct SelectedSequence {
    pub data: Arc<TrainingSequence>,
    pub prediction_indices: Box<[usize]>,
    pub horizon_seconds: Option<f64>,
    pub horizon_band: usize,
}

impl Deref for SelectedSequence {
    type Target = TrainingSequence;
    fn deref(&self) -> &TrainingSequence {
        &self.data
    }
}

impl SelectedSequence {
    pub fn is_valid(&self, horizon: f64) -> bool {
        self.data.is_valid()
            && horizon.is_finite()
            && horizon > 0.0
            && !self.prediction_indices.is_empty()
            && self.prediction_indices.windows(2).all(|p| p[0] < p[1])
            && self
                .prediction_indices
                .iter()
                .all(|&i| i >= EncoderInput::MIN_HISTORY - 1 && i < self.readings.len())
    }
    pub fn horizon(&self, fallback: f64) -> f64 {
        self.horizon_seconds.unwrap_or(fallback)
    }
    pub fn pos_and_neg_count(&self, horizon: f64) -> (usize, usize) {
        let horizon = self.horizon(horizon);
        let positive = self
            .prediction_indices
            .iter()
            .filter(|&&i| self.label_at(i, horizon))
            .count();
        (positive, self.prediction_indices.len() - positive)
    }
}
