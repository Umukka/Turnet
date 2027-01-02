//! Common stream interface for the hosted and embedded models.

use crate::core::runtime::Reading;
use unyk::time::{duration::Duration, sec::Seconds};

/// Forecast interval measured from the most recent reading.
pub type Horizon = Duration<Seconds<f32>>;

/// Keep a separate instance for each independent sensor stream.
pub trait Inference {
    /// Clear history and recurrent state while retaining the weights.
    fn reset(&mut self);
    /// Supply one valid reading with a strictly increasing timestamp.
    fn update(&mut self, input: &Reading);
    /// Query onset probability after warmup. Multiple horizons can share one update.
    fn predict(&self, horizon: Horizon) -> f32;
}
