//! Online feature moments for fitting normalization on training observations.
//!
//! Accumulate statistics without retaining another copy of the dataset. Source
//! sequences shared by several horizon bands must only contribute once to fitting.

use core::array;
pub(crate) struct Moments<const N: usize> {
    count: u64,
    mean: [f64; N],
    squared_deviation: [f64; N],
}

impl<const N: usize> Moments<N> {
    pub(crate) fn new() -> Self {
        Self {
            count: 0,
            mean: [0.0; N],
            squared_deviation: [0.0; N],
        }
    }

    pub(crate) fn observe(&mut self, values: [f32; N]) {
        assert!(
            values.iter().all(|value| value.is_finite()),
            "Nonfinite normalization input"
        );
        self.count += 1;
        for (index, value) in values.into_iter().enumerate() {
            let difference = f64::from(value) - self.mean[index];
            self.mean[index] += difference / self.count as f64;
            self.squared_deviation[index] += difference * (f64::from(value) - self.mean[index]);
        }
    }

    pub(crate) fn finish(self) -> ([f32; N], [f32; N]) {
        assert!(self.count > 0, "Cannot fit normalization without samples");
        let scales = array::from_fn(|index| {
            let deviation = (self.squared_deviation[index].max(0.0) / self.count as f64).sqrt();
            if deviation > f64::from(f32::EPSILON) * self.mean[index].abs().max(1.0) {
                deviation as f32
            } else {
                1.0
            }
        });
        (self.mean.map(|value| value as f32), scales)
    }
}
