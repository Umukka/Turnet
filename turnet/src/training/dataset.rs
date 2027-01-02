//! Time-ordered observations and onset labels.
use crate::{MIN_READING_HISTORY, Reading};
use serde::{Deserialize, Serialize};
use std::ops::Range;
use unyk::time::sec::IntoSeconds;
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
/// Chronological readings with optional event intervals; prediction points are selected by the trainer.
pub struct TrainingSequence {
    /// Sensor observations in strictly increasing timestamp order.
    pub readings: Box<[Reading]>,
    /// Sorted, nonoverlapping event intervals. None is treated as an empty event list.
    pub events: Option<Box<[Range<crate::Timestamp>]>>,
}
impl TrainingSequence {
    /// Check finite readings, increasing timestamps, minimum history, and sorted nonoverlapping event intervals.
    pub fn is_valid(&self) -> bool {
        self.readings.len() >= MIN_READING_HISTORY
            && self.readings.iter().all(Reading::is_valid)
            && self
                .readings
                .windows(2)
                .all(|p| p[0].timestamp < p[1].timestamp)
            && self.events().iter().all(|e| {
                e.start.into_secs().inner().is_finite()
                    && e.end.into_secs().inner().is_finite()
                    && e.start < e.end
            })
            && self.events().windows(2).all(|p| p[0].end <= p[1].start)
    }
    /// Return whether an event starts strictly after this anchor and no later than its horizon endpoint. The index must address a reading.
    pub fn label_at(&self, index: usize, prediction_horizon_seconds: f64) -> bool {
        let time = self.readings[index].timestamp.into_secs().inner();
        self.events().iter().any(|event| {
            time < event.start.into_secs().inner()
                && time + prediction_horizon_seconds >= event.start.into_secs().inner()
        })
    }
    /// Borrow the event list, treating None as no recorded events.
    pub fn events(&self) -> &[Range<crate::Timestamp>] {
        self.events.as_deref().unwrap_or(&[])
    }
}
