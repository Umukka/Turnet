//! Point objectives and auxiliary penalties, separate from reference reporting.
//!
//! BCE/focal terms use logits. Signed separation compares labeled class means;
//! distribution sharpening uses prediction variance and target mean without labels.
//! Both auxiliaries are computed within horizon bands and combined by configured
//! band multipliers; validation reference BCE omits them.

//! Sequence validity, horizon-dependent labels, and configurable classification loss.
use burn::{module::Module, tensor::Tensor};
use serde::{Deserialize, Serialize};
use std::{io, ops::Range};
use unyk::time::sec::IntoSeconds;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
/// Pointwise classification objective evaluated from predictor logits.
pub enum LossFunction {
    #[default]
    /// Binary cross entropy computed stably from logits.
    BinaryCrossEntropy,
    /// BCE weighted by classification difficulty using the supplied gamma.
    Focal {
        /// Nonnegative focal exponent controlling the emphasis on difficult points.
        gamma: f32,
    },
}
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LossWeights {
    pub positive_fraction: f32,
    pub function: LossFunction,
    pub separation_weight: f32,
    pub distribution_sharpener: bool,
    pub distribution_sharpener_weight: f32,
    pub distribution_positive_fraction: f32,
    pub point_weights: Option<[f32; 2]>,
    pub horizon_band_count: usize,
    pub horizon_multipliers: [f32; 32],
    pub horizon_ranges: [[u32; 2]; 32],
    pub horizon_point_weights: Option<[[f32; 2]; 32]>,
}
impl Default for LossWeights {
    fn default() -> Self {
        Self {
            positive_fraction: 0.5,
            function: LossFunction::default(),
            separation_weight: 0.0,
            distribution_sharpener: false,
            distribution_sharpener_weight: 0.1,
            distribution_positive_fraction: 0.5,
            point_weights: None,
            horizon_band_count: 0,
            horizon_multipliers: [1.0; 32],
            horizon_ranges: [[0, 0]; 32],
            horizon_point_weights: None,
        }
    }
}
impl LossWeights {
    pub fn normalized_for(
        mut self,
        samples: &[crate::training::SelectedSequence],
        horizon: f64,
    ) -> Self {
        if self.horizon_band_count > 0 {
            let mut counts = [[0usize; 2]; 32];
            for sample in samples {
                let (p, n) = sample.pos_and_neg_count(horizon);
                counts[sample.horizon_band][0] += n;
                counts[sample.horizon_band][1] += p;
            }
            let total: f64 = (0..self.horizon_band_count)
                .filter(|&i| counts[i][0] + counts[i][1] > 0)
                .map(|i| self.horizon_multipliers[i] as f64)
                .sum();
            let mut weights = [[0.0; 2]; 32];
            for band in 0..self.horizon_band_count {
                let [n, p] = counts[band];
                let class_mass = if n == 0 {
                    self.positive_fraction
                } else if p == 0 {
                    1.0 - self.positive_fraction
                } else {
                    1.0
                };
                let scale = if total > 0.0 && class_mass > 0.0 {
                    self.horizon_multipliers[band] as f64 / total * samples.len() as f64
                        / class_mass as f64
                } else {
                    0.0
                };
                weights[band] = [
                    if n == 0 {
                        0.0
                    } else {
                        ((1.0 - self.positive_fraction) as f64 * scale / n as f64) as f32
                    },
                    if p == 0 {
                        0.0
                    } else {
                        (self.positive_fraction as f64 * scale / p as f64) as f32
                    },
                ];
            }
            self.horizon_point_weights = Some(weights);
            return self;
        }
        let (positive, negative) = samples
            .iter()
            .map(|s| s.pos_and_neg_count(horizon))
            .fold((0, 0), |(p, n), (a, b)| (p + a, n + b));
        self.point_weights = Some(self.normalization(positive, negative, samples.len()));
        self
    }
    pub fn normalization(&self, positive: usize, negative: usize, sequences: usize) -> [f32; 2] {
        self.point_weights.unwrap_or([
            if negative == 0 {
                0.0
            } else {
                (1.0 - self.positive_fraction) * sequences as f32 / negative as f32
            },
            if positive == 0 {
                0.0
            } else {
                self.positive_fraction * sequences as f32 / positive as f32
            },
        ])
    }

    pub fn validate(&self) -> io::Result<()> {
        if self.horizon_band_count > 32 {
            return Err(io::Error::other("too many horizon bands"));
        }
        if !self.distribution_sharpener_weight.is_finite()
            || self.distribution_sharpener_weight < 0.0
            || !self.distribution_positive_fraction.is_finite()
            || !(0.0 < self.distribution_positive_fraction
                && self.distribution_positive_fraction < 1.0)
            || self
                .point_weights
                .is_some_and(|w| w.iter().any(|x| !x.is_finite() || *x < 0.0))
        {
            return Err(io::Error::other(
                "invalid distribution sharpener or point weights",
            ));
        }
        if !self.separation_weight.is_finite() || self.separation_weight < 0.0 {
            return Err(io::Error::other(
                "separation_weight must be finite and nonnegative",
            ));
        }
        if !self.positive_fraction.is_finite() || !(0.0..=1.0).contains(&self.positive_fraction) {
            return Err(io::Error::other(
                "positive_fraction must be finite and in 0..=1",
            ));
        }
        if let LossFunction::Focal { gamma } = self.function {
            if !gamma.is_finite() || !(0.0..=10.0).contains(&gamma) {
                return Err(io::Error::other("focal gamma must be finite and in 0..=10"));
            }
        }
        Ok(())
    }
}

/// Public loss settings; sampling fraction and multiplier belong to TrainingConfig.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct LossConfig {
    /// Pointwise BCE or focal classification objective.
    pub function: LossFunction,
    /// Add weight * (1 - mean_positive_probability + mean_negative_probability).
    pub separation_weight: f32,
    /// Enable the label-independent probability-distribution sharpening term.
    pub distribution_sharpener: bool,
    /// Multiplier of the optional distribution sharpening term.
    pub distribution_sharpener_weight: f32,
    /// Target probability mean for the distribution sharpening term; strictly between zero and one.
    pub distribution_positive_fraction: f32,
}
impl Default for LossConfig {
    fn default() -> Self {
        Self {
            function: LossFunction::default(),
            separation_weight: 1.0,
            distribution_sharpener: false,
            distribution_sharpener_weight: 0.1,
            distribution_positive_fraction: 0.5,
        }
    }
}
impl LossConfig {
    /// Validate classification, separation, and distribution-sharpening settings.
    pub fn validate(&self) -> io::Result<()> {
        self.weights(0.5).validate()
    }
    pub fn weights(&self, positive_fraction: f32) -> LossWeights {
        LossWeights {
            positive_fraction,
            function: self.function,
            separation_weight: self.separation_weight,
            distribution_sharpener: self.distribution_sharpener,
            distribution_sharpener_weight: self.distribution_sharpener_weight,
            distribution_positive_fraction: self.distribution_positive_fraction,
            point_weights: None,
            horizon_band_count: 0,
            horizon_multipliers: [1.0; 32],
            horizon_ranges: [[0, 0]; 32],
            horizon_point_weights: None,
        }
    }
}

pub use crate::training::dataset::TrainingSequence;

// Onset forecasting always excludes active events. Positive leads additionally
// exclude late warning points; neither group is relabeled as calm.
pub fn warning_point_is_eligible(
    timestamp: f64,
    events: &[Range<crate::Timestamp>],
    minimum_warning_lead_seconds: f64,
) -> bool {
    !events.iter().any(|event| {
        timestamp < event.end.into_secs().inner()
            && (timestamp >= event.start.into_secs().inner()
                || timestamp > event.start.into_secs().inner() - minimum_warning_lead_seconds)
    })
}

/// Check a finite nonnegative warning lead against the supplied horizon. Horizon validity is checked by training configuration.
pub fn warning_lead_is_valid(horizon: f64, minimum: f64) -> bool {
    minimum.is_finite() && minimum >= 0.0 && minimum <= horizon
}

pub trait SampleLoss: Module {
    type Sample: Send;
    fn fit_normalization(self, samples: impl Iterator<Item = Self::Sample>) -> Self;
    #[cfg(test)]
    fn batch_loss(
        &self,
        items: &[Self::Sample],
        loss: &LossWeights,
        horizon_seconds: f64,
    ) -> Tensor<1> {
        self.batch_loss_with_progress(items, loss, horizon_seconds, &mut |_, _, _| {})
    }
    fn batch_loss_with_progress(
        &self,
        items: &[Self::Sample],
        loss: &LossWeights,
        horizon_seconds: f64,
        progress: &mut dyn FnMut(&str, usize, usize),
    ) -> Tensor<1>;
}

#[cfg(test)]
mod test {
    use super::{LossFunction, LossWeights as LossConfig, TrainingSequence};
    use crate::Reading;
    use unyk::linalg::{QuatF64, Vec3f64};
    #[test]
    fn labels_use_configured_horizon_and_support_multiple_events() {
        let readings = [0.0, 0.5, 2.5, 7.5, 9.5].map(|time| Reading {
            pressures: [100.0; 4],
            position: Vec3f64::new(time, 0.0, 0.0),
            orientation: QuatF64::IDENTITY,
            timestamp: crate::timestamp(time),
        });
        let sample = TrainingSequence {
            readings: readings.into(),
            events: Some(
                vec![
                    crate::timestamp(1.0)..crate::timestamp(2.0),
                    crate::timestamp(8.0)..crate::timestamp(9.0),
                ]
                .into_boxed_slice(),
            ),
        };
        assert!(sample.is_valid());
        assert_eq!(
            [1, 2, 3, 4]
                .iter()
                .map(|&i| sample.label_at(i, 0.6))
                .collect::<Vec<_>>(),
            [true, false, true, false]
        );
        assert!(sample.label_at(2, 10.0));
        assert!(sample.is_valid());
    }
    #[test]
    fn invalid_loss_settings_are_rejected() {
        for value in [-0.1, 1.1, f32::NAN, f32::INFINITY] {
            assert!(
                LossConfig {
                    positive_fraction: value,
                    ..Default::default()
                }
                .validate()
                .is_err()
            );
        }
        for gamma in [-1.0, 11.0, f32::NAN] {
            assert!(
                LossConfig {
                    function: LossFunction::Focal { gamma },
                    ..Default::default()
                }
                .validate()
                .is_err()
            );
        }
        assert_eq!(LossConfig::default().positive_fraction, 0.5);
    }

    #[test]
    fn separation_settings_validate_and_saved_objectives_remain_explicit() {
        use super::LossConfig as PublicConfig;
        assert_eq!(PublicConfig::default().separation_weight, 1.0);
        let partial: PublicConfig = ron::from_str("(function:binary_cross_entropy)").unwrap();
        assert_eq!(partial, PublicConfig::default());
        let config = PublicConfig::default();
        let restored: PublicConfig = ron::from_str(&ron::to_string(&config).unwrap()).unwrap();
        assert_eq!(restored, config);
        assert!(!config.distribution_sharpener);
        for distribution_sharpener_weight in [-0.1, f32::NAN, f32::INFINITY] {
            assert!(
                PublicConfig {
                    distribution_sharpener_weight,
                    ..config
                }
                .validate()
                .is_err()
            );
        }
        for distribution_positive_fraction in [0., 1., -0.5, f32::NAN] {
            assert!(
                PublicConfig {
                    distribution_positive_fraction,
                    ..config
                }
                .validate()
                .is_err()
            );
        }
        for separation_weight in [-1.0, f32::NAN, f32::INFINITY] {
            assert!(
                PublicConfig {
                    separation_weight,
                    ..Default::default()
                }
                .validate()
                .is_err()
            );
        }
    }
}
