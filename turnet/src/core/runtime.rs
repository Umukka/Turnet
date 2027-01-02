//! Chronological sensor history and motion estimates in the sensor frame.

use ::core::array;

use unyk::{
    collections::RollingBuffer,
    linalg::{QuatF64, Vec3f32, Vec3f64},
    ops::sign::Signed,
    time::{
        instant::Instant,
        sec::{IntoSeconds, Seconds},
    },
};

pub type Timestamp = Instant<Seconds<f64>>;

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
/// One sensor sample. Use the same pressure order and units as the training data.
pub struct Reading {
    pub pressures: [f32; 4],
    /// World position in metres.
    pub position: Vec3f64,
    /// Quaternion rotating body coordinates into world coordinates.
    pub orientation: QuatF64,
    /// Seconds on a common clock for this sequence.
    pub timestamp: Timestamp,
}

impl Reading {
    pub fn is_valid(&self) -> bool {
        let norm_squared = self.orientation.norm_squared();
        self.pressures.iter().all(|value| value.is_finite())
            && self.position.is_finite()
            && self.orientation.is_finite()
            && norm_squared.is_finite()
            && norm_squared.is_positive()
    }
}

#[derive(Debug, Clone)]
pub(super) struct HistoryRecord {
    pub(super) pressures: [f32; 4],
    pub(super) position: Vec3f64,
    pub(super) orientation: QuatF64,
    pub(super) timestamp: Timestamp,
    pub(super) pressure_rates: [f32; 4],
    pub(super) world_velocity: Vec3f64,
    pub(super) local_velocity: Vec3f32,
    pub(super) local_acceleration: Vec3f32,
    pub(super) local_angular_velocity: Vec3f32,
}

const HISTORY_SIZE: usize = 4;

#[derive(Debug, Clone)]
pub struct History {
    buffer: RollingBuffer<HistoryRecord, HISTORY_SIZE>,
}

impl History {
    #[inline]
    pub fn new() -> Self {
        History {
            buffer: RollingBuffer::new(),
        }
    }

    pub fn update(&mut self, reading: &Reading) {
        debug_assert!(reading.is_valid());

        let orientation = reading.orientation.normalize();
        let timestamp = reading.timestamp;

        let mut pressure_rates = [0.0; 4];
        let mut world_velocity = Vec3f64::ZERO;
        let mut world_acceleration = Vec3f64::ZERO;
        let mut local_angular_velocity = Vec3f32::ZERO;

        if let Some(last) = self.last() {
            debug_assert!(
                reading.timestamp > last.timestamp,
                "Reading timestamps must increase strictly"
            );

            let time_delta = (timestamp - last.timestamp).into_secs().inner();
            debug_assert!(time_delta.is_finite() && time_delta > 0.0);

            pressure_rates = array::from_fn(|idx| {
                (reading.pressures[idx] - last.pressures[idx]) / time_delta as f32
            });
            world_velocity = (reading.position - last.position) / time_delta;
            if let Some(prev) = self.prev() {
                let last_delta = (last.timestamp - prev.timestamp).into_secs().inner();
                world_acceleration =
                    (world_velocity - last.world_velocity) / ((time_delta + last_delta) * 0.5);
            }
            let rotation_delta = last.orientation.conjugate() * orientation;
            local_angular_velocity = Vec3f32::from(rotation_delta.rotation_vector() / time_delta);
        }
        let world_to_local = orientation.conjugate();
        self.buffer.append(HistoryRecord {
            pressures: reading.pressures,
            position: reading.position,
            orientation,
            timestamp,
            pressure_rates,
            world_velocity,
            local_velocity: world_to_local.rotate_vector(world_velocity.into()).into(),
            local_acceleration: world_to_local
                .rotate_vector(world_acceleration.into())
                .into(),
            local_angular_velocity,
        });
    }

    #[inline]
    pub const fn len(&self) -> usize {
        self.buffer.len()
    }

    #[inline]
    pub fn last_timestamp(&self) -> Option<Timestamp> {
        Some(self.last()?.timestamp)
    }

    #[inline]
    pub(super) fn last(&self) -> Option<&HistoryRecord> {
        self.buffer.lookback(1)
    }

    #[inline]
    pub(super) fn prev(&self) -> Option<&HistoryRecord> {
        self.buffer.lookback(2)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl Default for History {
    fn default() -> Self {
        Self::new()
    }
}
