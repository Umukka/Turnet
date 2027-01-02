#![cfg_attr(not(feature = "std"), no_std)]
//! Sensor-based turbulence onset forecasting.
pub mod core;
pub use core::{
    inference::{Horizon, Inference},
    runtime::{Reading, Timestamp},
};
/// Minimum number of readings needed to encode a time step.
pub const MIN_READING_HISTORY: usize = core::io::EncoderInput::MIN_HISTORY;
/// Construct a timestamp from seconds on the sensor clock.
pub fn timestamp(seconds: f64) -> Timestamp {
    use unyk::time::sec::{FromSeconds, Seconds};
    Timestamp::from_secs(Seconds::new(seconds))
}
#[cfg(feature = "burn-runtime")]
pub mod hosted;
#[cfg(feature = "burn-runtime")]
pub use hosted::{MainModel, TurbulenceRuntime};
#[cfg(feature = "embedded")]
pub mod embed;
#[cfg(feature = "embedded")]
pub use embed::Turnet;
#[cfg(all(feature = "dataset", not(feature = "training")))]
pub mod training {
    pub mod dataset;
    pub use dataset::TrainingSequence;
}
#[cfg(feature = "training")]
pub mod training;
