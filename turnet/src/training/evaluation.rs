//! Deterministic evaluation without optimizer updates or threshold fitting.
//!
//! Keep reference loss, threshold metrics, and probability summaries distinct.
//! Combine bands with their configured multipliers and retain per-band reports.
//! Undefined single-class metrics are represented as None/null, not invented zeros.

//! Fixed-reference validation/test metrics. The test split never drives adaptation.
use super::{LossWeights as LossConfig, SelectedSequence};
use crate::Inference;

use super::TrainingDevice;
use crate::hosted::MainModel;
use burn::module::Module;
use serde::{Deserialize, Serialize};

use std::io;
fn ratio(numerator: u64, denominator: u64) -> Option<f64> {
    (denominator != 0).then(|| numerator as f64 / denominator as f64)
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ProbabilitySummary {
    pub count: usize,
    pub mean: Option<f64>,
    pub std: Option<f64>,
    pub min: Option<f64>,
    pub max: Option<f64>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClassificationMetrics {
    pub threshold: f32,
    pub prediction_points: u64,
    pub true_positives: u64,
    pub true_negatives: u64,
    pub false_positives: u64,
    pub false_negatives: u64,
    pub positive: ProbabilitySummary,
    pub negative: ProbabilitySummary,
    pub accuracy: Option<f64>,
    pub precision: Option<f64>,
    pub recall: Option<f64>,
    pub specificity: Option<f64>,
    pub balanced_accuracy: Option<f64>,
    pub f1: Option<f64>,
    pub false_negative_rate: Option<f64>,
    pub false_positive_rate: Option<f64>,
    pub roc_auc: Option<f64>,
    pub brier_score: Option<f64>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BandEvaluation {
    pub metrics: ClassificationMetrics,
    pub loss: Option<f64>,
    pub start_seconds: u32,
    pub end_seconds: u32,
    pub end_inclusive: bool,
    pub loss_multiplier: f32,
}
#[derive(Default)]
struct Classification {
    tp: u64,
    tn: u64,
    fp: u64,
    fn_: u64,
    squared_probability_error: f64,
    probabilities: Vec<(f64, bool)>,
}

impl Classification {
    fn observe(&mut self, probability: f32, actual: bool, threshold: f32) -> io::Result<()> {
        if !probability.is_finite() || !(0.0..=1.0).contains(&probability) {
            return Err(io::Error::other(
                "nonfinite or invalid predicted probability",
            ));
        }
        self.probabilities.push((f64::from(probability), actual));
        match (probability >= threshold, actual) {
            (true, true) => self.tp += 1,
            (false, false) => self.tn += 1,
            (true, false) => self.fp += 1,
            (false, true) => self.fn_ += 1,
        }
        self.squared_probability_error +=
            (f64::from(probability) - f64::from(u8::from(actual))).powi(2);
        Ok(())
    }

    fn report(&self, threshold: f32) -> ClassificationMetrics {
        let points = self.tp + self.tn + self.fp + self.fn_;
        let recall = ratio(self.tp, self.tp + self.fn_);
        let specificity = ratio(self.tn, self.tn + self.fp);
        ClassificationMetrics {
            threshold,
            prediction_points: points,
            true_positives: self.tp,
            true_negatives: self.tn,
            false_positives: self.fp,
            false_negatives: self.fn_,
            positive: probability_summary(&self.probabilities, true),
            negative: probability_summary(&self.probabilities, false),
            roc_auc: roc_auc(&self.probabilities),
            accuracy: ratio(self.tp + self.tn, points),
            precision: ratio(self.tp, self.tp + self.fp),
            recall,
            specificity,
            balanced_accuracy: recall.zip(specificity).map(|(r, s)| (r + s) / 2.),
            f1: ratio(2 * self.tp, 2 * self.tp + self.fp + self.fn_),
            false_negative_rate: ratio(self.fn_, self.fn_ + self.tp),
            false_positive_rate: ratio(self.fp, self.fp + self.tn),
            brier_score: (points != 0).then(|| self.squared_probability_error / points as f64),
        }
    }
}

// Rank-sum AUC with average ranks for tied predictions; no threshold fitting.
fn roc_auc(points: &[(f64, bool)]) -> Option<f64> {
    let positives = points.iter().filter(|(_, label)| *label).count();
    let negatives = points.len() - positives;
    if positives == 0 || negatives == 0 {
        return None;
    }
    let mut sorted = points.to_vec();
    sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut rank_sum = 0.0;
    let mut start = 0;
    while start < sorted.len() {
        let mut end = start + 1;
        while end < sorted.len() && sorted[end].0 == sorted[start].0 {
            end += 1;
        }
        let rank = (start + 1 + end) as f64 / 2.0;
        rank_sum += rank
            * sorted[start..end]
                .iter()
                .filter(|(_, label)| *label)
                .count() as f64;
        start = end;
    }
    Some(
        (rank_sum - (positives * (positives + 1)) as f64 / 2.0)
            / (positives as f64 * negatives as f64),
    )
}

fn probability_summary(points: &[(f64, bool)], label: bool) -> ProbabilitySummary {
    let values = points
        .iter()
        .filter(|(_, actual)| *actual == label)
        .map(|(p, _)| *p)
        .collect::<Vec<_>>();
    if values.is_empty() {
        return ProbabilitySummary::default();
    }
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    ProbabilitySummary {
        count: values.len(),
        mean: Some(mean),
        std: Some(
            (values.iter().map(|p| (p - mean).powi(2)).sum::<f64>() / values.len() as f64).sqrt(),
        ),
        min: values.iter().copied().reduce(f64::min),
        max: values.iter().copied().reduce(f64::max),
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Fixed-reference loss and classification measurements for a selected split and horizon bands.
pub struct Evaluation {
    /// Combined fixed-reference BCE across the configured horizon bands.
    pub loss: f64,
    /// Threshold classification accuracy, combined using horizon-band multipliers.
    pub accuracy: f64,
    /// Mean of positive recall and negative specificity, when both are defined.
    pub balanced_accuracy: Option<f64>,
    /// Missed positive points divided by observed positive points, when defined.
    pub false_negative_rate: Option<f64>,
    /// False alarms divided by observed negative points, when defined.
    pub false_positive_rate: Option<f64>,
    pub samples: usize,
    pub pooled: ClassificationMetrics,
    pub horizon_bands: Vec<BandEvaluation>,
    pub separation_penalty: Option<f64>,
}
impl Evaluation {
    /// Exact loss-derived score; BCE is unbounded, so this may be negative.
    pub fn loss_score(&self) -> f64 {
        1.0 - self.loss
    }
}
pub fn evaluate(
    model: &MainModel,
    samples: &[SelectedSequence],
    device: &TrainingDevice,
    threshold: f32,
    reference: &LossConfig,
    prediction_horizon_seconds: f64,
) -> io::Result<Evaluation> {
    evaluate_with_progress(
        model,
        samples,
        device,
        threshold,
        reference,
        prediction_horizon_seconds,
        &mut |_, _, _, _| Ok(()),
    )
}

pub fn evaluate_with_progress(
    model: &MainModel,
    samples: &[SelectedSequence],
    device: &TrainingDevice,
    threshold: f32,
    reference: &LossConfig,
    prediction_horizon_seconds: f64,
    progress: &mut dyn FnMut(usize, usize, usize, usize) -> io::Result<()>,
) -> io::Result<Evaluation> {
    let model = model.valid();
    let mut counts = Classification::default();
    if samples.is_empty() {
        return Err(io::Error::other("empty evaluation pool"));
    }
    let normalized = reference.normalized_for(samples, prediction_horizon_seconds);
    let bands = reference.horizon_band_count.max(1);
    let mut band_counts = (0..bands)
        .map(|_| Classification::default())
        .collect::<Vec<_>>();
    let mut band_bce = vec![[0.0; 2]; bands];
    let mut total_loss = 0.0;
    for (sample_index, sample) in samples.iter().enumerate() {
        let mut runtime = device.runtime(model.clone());
        let horizon = sample.horizon(prediction_horizon_seconds);
        let [negative_weight, positive_weight] = normalized
            .horizon_point_weights
            .as_ref()
            .map(|weights| weights[sample.horizon_band])
            .unwrap_or_else(|| normalized.point_weights.unwrap());
        let mut points = sample.prediction_indices.iter().copied().peekable();
        for (index, reading) in sample
            .readings
            .iter()
            .take(sample.prediction_indices.last().unwrap() + 1)
            .enumerate()
        {
            if index % 32 == 0 {
                progress(
                    sample_index,
                    samples.len(),
                    index,
                    sample.prediction_indices.last().unwrap() + 1,
                )?;
            }
            runtime.update(reading);
            if points.peek() != Some(&index) {
                continue;
            }
            let z = f64::from(runtime.predict_logits(horizon as f32).into_scalar::<f32>());
            if !z.is_finite() {
                return Err(io::Error::other("nonfinite validation logit"));
            }
            let probability = if z >= 0.0 {
                1.0 / (1.0 + (-z).exp())
            } else {
                z.exp() / (1.0 + z.exp())
            };
            let actual = sample.label_at(index, horizon);
            counts.observe(probability as f32, actual, threshold)?;
            band_counts[sample.horizon_band].observe(probability as f32, actual, threshold)?;
            let bce = if actual {
                if z >= 0.0 {
                    (-z).exp().ln_1p()
                } else {
                    -z + z.exp().ln_1p()
                }
            } else if z >= 0.0 {
                z + (-z).exp().ln_1p()
            } else {
                z.exp().ln_1p()
            };
            band_bce[sample.horizon_band][usize::from(actual)] += bce;
            total_loss += bce
                * if actual {
                    f64::from(positive_weight)
                } else {
                    f64::from(negative_weight)
                };
            points.next();
        }
        progress(sample_index + 1, samples.len(), 0, 0)?;
    }
    let loss = total_loss / samples.len() as f64;
    if !loss.is_finite() {
        return Err(io::Error::other("nonfinite reference loss"));
    }
    let pooled = counts.report(threshold);
    let separation_penalty = pooled
        .positive
        .mean
        .zip(pooled.negative.mean)
        .map(|(p, n)| 1. - (p - n));
    let horizon_bands = if reference.horizon_band_count > 0 {
        band_counts
            .iter()
            .enumerate()
            .map(|(band, counts)| {
                let metrics = counts.report(threshold);
                let negative = counts.tn + counts.fp;
                let positive = counts.tp + counts.fn_;
                let mass = if positive == 0 {
                    1.0 - reference.positive_fraction
                } else if negative == 0 {
                    reference.positive_fraction
                } else {
                    1.0
                };
                let bce = if mass > 0.0 {
                    (if negative > 0 {
                        (1.0 - reference.positive_fraction) as f64 * band_bce[band][0]
                            / negative as f64
                    } else {
                        0.0
                    } + if positive > 0 {
                        reference.positive_fraction as f64 * band_bce[band][1] / positive as f64
                    } else {
                        0.0
                    }) / mass as f64
                } else {
                    0.0
                };
                BandEvaluation {
                    metrics,
                    loss: (positive + negative > 0).then_some(bce),
                    start_seconds: reference.horizon_ranges[band][0],
                    end_seconds: reference.horizon_ranges[band][1],
                    end_inclusive: band + 1 == bands,
                    loss_multiplier: reference.horizon_multipliers[band],
                }
            })
            .collect::<Vec<_>>()
    } else {
        Vec::new()
    };
    let average = |metric: fn(&ClassificationMetrics) -> Option<f64>| {
        if horizon_bands.is_empty() {
            return metric(&pooled);
        }
        let (sum, weight) = horizon_bands
            .iter()
            .filter_map(|band| metric(&band.metrics).map(|v| (v, band.loss_multiplier as f64)))
            .fold((0., 0.), |(sum, total), (value, weight)| {
                (sum + value * weight, total + weight)
            });
        (weight > 0.).then(|| sum / weight)
    };
    Ok(Evaluation {
        loss,
        accuracy: average(|m| m.accuracy).unwrap_or_default(),
        balanced_accuracy: average(|m| m.balanced_accuracy),
        false_negative_rate: average(|m| m.false_negative_rate),
        false_positive_rate: average(|m| m.false_positive_rate),
        samples: samples.len(),
        pooled,
        horizon_bands,
        separation_penalty,
    })
}
#[cfg(test)]
mod tests {
    use super::{Classification, roc_auc};

    #[test]
    fn confusion_metrics_include_misses_and_undefined_precision_is_null() {
        let mut metrics = Classification::default();
        for (p, actual) in [(0.9, true), (0.8, false), (0.2, true), (0.1, false)] {
            metrics.observe(p, actual, 0.5).unwrap();
        }
        let report = metrics.report(0.5);
        for value in [
            report.accuracy,
            report.precision,
            report.recall,
            report.f1,
            report.false_negative_rate,
            report.false_positive_rate,
        ] {
            assert_eq!(value, Some(0.5));
        }
        assert!((report.brier_score.unwrap() - 0.325).abs() < 1e-7);
        let mut misses = Classification::default();
        misses.observe(0.1, true, 0.5).unwrap();
        assert!(misses.report(0.5).precision.is_none());
        assert_eq!(misses.report(0.5).false_negative_rate, Some(1.0));
    }

    #[test]
    fn auc_handles_ranking_ties_and_absent_classes() {
        assert_eq!(
            roc_auc(&[(0.1, false), (0.8, true), (0.7, false), (0.9, true)]),
            Some(1.0)
        );
        assert_eq!(roc_auc(&[(0.9, false), (0.1, true)]), Some(0.0));
        assert_eq!(roc_auc(&[(0.6, false), (0.6, true)]), Some(0.5));
        assert_eq!(roc_auc(&[(0.6, true)]), None);
        assert_eq!(
            roc_auc(&[(0.1, false), (0.4, false), (0.35, true), (0.8, true)]),
            Some(0.75)
        );
    }
}

#[cfg(all(test, feature = "flex-backend"))]
mod reference_test {
    use super::{LossConfig, SelectedSequence, TrainingDevice, evaluate};
    use crate::{Reading, training::SampleLoss};
    use burn::module::Module;
    use std::sync::Arc;
    use unyk::linalg::{QuatF64, Vec3f64};
    #[test]
    fn scalar_reference_loss_matches_batched_bce_with_multiple_prediction_points() {
        let device = TrainingDevice::new("flex", 0, 0).unwrap();
        let sample = SelectedSequence {
            data: Arc::new(crate::training::TrainingSequence {
                readings: [0.0, 0.5, 1.5, 2.5, 3.5]
                    .map(|time| Reading {
                        pressures: [100000.0; 4],
                        position: Vec3f64::new(time, 0.0, 0.0),
                        orientation: QuatF64::IDENTITY,
                        timestamp: crate::timestamp(time),
                    })
                    .into(),
                events: Some(vec![crate::timestamp(3.0)..crate::timestamp(3.2)].into_boxed_slice()),
            }),
            prediction_indices: vec![1, 2, 3, 4].into(),
            horizon_seconds: None,
            horizon_band: 0,
        };
        assert!(sample.is_valid(1.0));
        let samples = [sample];
        let model = device
            .model()
            .fit_normalization(samples.iter().cloned())
            .valid();
        let reference = LossConfig::default();
        let batched = model
            .batch_loss(&samples, &reference, 1.0)
            .into_scalar::<f32>();
        let metrics = evaluate(&model, &samples, &device, 0.5, &reference, 1.0).unwrap();
        assert!((f64::from(batched) - metrics.loss).abs() < 1e-5);
        let _changed_training_loss = model.batch_loss(
            &samples,
            &LossConfig {
                positive_fraction: 0.9,
                function: super::super::LossFunction::Focal { gamma: 2.0 },
                ..Default::default()
            },
            1.0,
        );
        assert_eq!(
            evaluate(&model, &samples, &device, 0.5, &reference, 1.0)
                .unwrap()
                .loss,
            metrics.loss
        );
    }
}
