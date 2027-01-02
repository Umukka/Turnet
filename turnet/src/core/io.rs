//! The field order here defines the input vector used by training and both runtimes.

use crate::core::runtime::History;
use unyk::{
    FeatureEncoding,
    linalg::{QuatF64, Vec3f32},
    time::{duration::Duration, sec::Seconds},
};

pub type ElapsedTime = Duration<Seconds<f32>>;

#[derive(Debug, Clone, FeatureEncoding)]
pub struct EncoderInput {
    pub pressure_readings: [f32; 4],
    pub pressure_rates: [f32; 4],
    pub local_velocity: Vec3f32,
    pub local_acceleration: Vec3f32,
    pub orientation: QuatF64,
    pub angular_velocity: Vec3f32,
    pub time_delta: ElapsedTime,
}

impl EncoderInput {
    pub const FEATURE_SIZE: usize = <Self as unyk::ml::FeatureEncoding>::FEATURE_SIZE;
    pub fn as_array(&self) -> [f32; Self::FEATURE_SIZE] {
        use unyk::ml::FeatureEncoding;
        let mut out = [0.; Self::FEATURE_SIZE];
        self.write_feature_encoding(&mut out);
        out
    }
    pub const MIN_HISTORY: usize = 2;

    #[inline]
    pub fn from_history(history: &History) -> Option<Self> {
        let latest = history.last()?;
        let prev = history.prev()?;
        Some(EncoderInput {
            pressure_readings: latest.pressures,
            pressure_rates: latest.pressure_rates,
            local_velocity: latest.local_velocity,
            local_acceleration: latest.local_acceleration,
            orientation: latest.orientation,
            angular_velocity: latest.local_angular_velocity,
            time_delta: (latest.timestamp - prev.timestamp).inner_into(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Reading, timestamp};
    use unyk::linalg::Vec3f64;

    #[test]
    fn first_ready_features_have_velocity_and_no_acceleration_spike() {
        let mut history = History::new();
        for t in [0., 1., 3., 4., 6., 7.] {
            history.update(&Reading {
                pressures: [100. + 2. * t as f32; 4],
                position: Vec3f64::new(10. * t, 0., 0.),
                orientation: QuatF64::IDENTITY,
                timestamp: timestamp(t),
            });
            let features = EncoderInput::from_history(&history);
            if t == 0. {
                assert!(features.is_none());
                continue;
            }
            let row = features.unwrap().as_array();
            assert_eq!(&row[4..8], &[2.; 4]);
            assert_eq!(&row[8..14], &[10., 0., 0., 0., 0., 0.]);
        }
    }
}
