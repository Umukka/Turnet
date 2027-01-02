//! Bridge sequence samples to differentiable horizon-conditioned model execution.
//!
//! History preprocessing follows the runtime contract. Forward recurrence and
//! prediction masks determine which temporal states participate in the loss; the
//! optimizer never receives an alternative inference architecture.

//! Training-only normalization fitting and differentiable sequence loss.

use crate::training::{
    LossFunction, LossWeights as LossConfig, Moments, SampleLoss, SelectedSequence,
};
use crate::{
    MainModel, TurbulenceRuntime,
    core::{io::EncoderInput, runtime::History},
};
use burn::{
    module::Module,
    tensor::{
        Bool, Tensor, TensorData,
        activation::{log_sigmoid, sigmoid},
    },
};

impl SampleLoss for MainModel {
    type Sample = SelectedSequence;

    fn fit_normalization(mut self, samples: impl Iterator<Item = SelectedSequence>) -> Self {
        let device = self.devices().into_iter().next().unwrap();
        let mut moments = Moments::new();
        // Horizon variants share readings: fit each observed feature only once.
        let mut unique: Vec<SelectedSequence> = Vec::new();
        let mut positions = std::collections::HashMap::new();
        for sample in samples {
            let key = std::sync::Arc::as_ptr(&sample.data);
            if let Some(&index) = positions.get(&key) {
                let existing: &mut SelectedSequence = &mut unique[index];
                if sample.prediction_indices.last() > existing.prediction_indices.last() {
                    *existing = sample;
                }
            } else {
                positions.insert(key, unique.len());
                unique.push(sample);
            }
        }
        for sample in unique {
            let mut history = History::new();
            let last = *sample.prediction_indices.last().unwrap();
            for reading in sample.readings.iter().take(last + 1) {
                history.update(reading);
                if history.len() >= EncoderInput::MIN_HISTORY {
                    moments.observe(EncoderInput::from_history(&history).unwrap().as_array());
                }
            }
        }
        let (offsets, scales) = moments.finish();
        self.set_normalization(&offsets, &scales, &device);
        self
    }

    fn batch_loss_with_progress(
        &self,
        items: &[Self::Sample],
        loss: &LossConfig,
        prediction_horizon_seconds: f64,
        progress: &mut dyn FnMut(&str, usize, usize),
    ) -> Tensor<1> {
        loss.validate()
            .expect("invalid classification loss configuration");
        assert!(!items.is_empty(), "Training batches must not be empty");
        debug_assert!(
            items
                .iter()
                .all(|item| item.is_valid(prediction_horizon_seconds))
        );
        let device = self.devices().into_iter().next().unwrap();
        let batch_size = items.len();
        let first_step = EncoderInput::MIN_HISTORY - 1;
        let step_count = items
            .iter()
            .map(|item| item.prediction_indices.last().unwrap() - first_step + 1)
            .max()
            .unwrap();
        let rows = step_count * batch_size;
        let (positive_count, negative_count) = items
            .iter()
            .map(|item| item.pos_and_neg_count(prediction_horizon_seconds))
            .fold((0, 0), |(p, n), (more_p, more_n)| (p + more_p, n + more_n));
        // Class means cover all selected prediction points in the batch,
        // including classes occurring in different sequences. Missing-class
        // batches have no defined separation and retain classification loss.
        let bands = loss.horizon_band_count.max(1);
        let mut band_counts = vec![[0usize; 2]; bands];
        for item in items {
            let (p, n) = item.pos_and_neg_count(prediction_horizon_seconds);
            band_counts[item.horizon_band][0] += n;
            band_counts[item.horizon_band][1] += p;
        }
        let mass: f64 = (0..bands)
            .filter(|&b| band_counts[b][0] + band_counts[b][1] > 0)
            .map(|b| loss.horizon_multipliers[b] as f64)
            .sum();
        let band_weights = (0..bands)
            .map(|b| {
                if mass > 0.0 {
                    (loss.horizon_multipliers[b] as f64 / mass) as f32
                } else {
                    0.0
                }
            })
            .collect::<Vec<_>>();
        let separation_mass: f32 = (0..bands)
            .filter(|&b| band_counts[b][0] > 0 && band_counts[b][1] > 0)
            .map(|b| band_weights[b])
            .sum();
        let separate = loss.separation_weight > 0.0 && separation_mass > 0.0;
        let class_weights = loss.normalization(positive_count, negative_count, batch_size);
        let sharpen = loss.distribution_sharpener && loss.distribution_sharpener_weight > 0.0;
        let mut point_mask = vec![0.0; rows * bands];
        let mut features = vec![0.0; rows * EncoderInput::FEATURE_SIZE];
        let mut active = vec![false; rows];
        let mut targets = vec![0.0; rows];
        let mut weights = vec![0.0; rows];
        let mut separation_weights = vec![0.0; rows];
        let mut predict_at = vec![false; step_count];

        progress("preparing features", 0, step_count);
        for (sample_index, item) in items.iter().enumerate() {
            let mut history = History::new();
            let mut prediction_indices = item.prediction_indices.iter().peekable();
            let last = *item.prediction_indices.last().unwrap();
            for (index, reading) in item.readings.iter().take(last + 1).enumerate() {
                history.update(reading);
                if history.len() < EncoderInput::MIN_HISTORY {
                    continue;
                }
                let step = index - first_step;
                let row = step * batch_size + sample_index;
                let feature_start = row * EncoderInput::FEATURE_SIZE;
                features[feature_start..feature_start + EncoderInput::FEATURE_SIZE]
                    .copy_from_slice(&EncoderInput::from_history(&history).unwrap().as_array());
                active[row] = true;
                if prediction_indices
                    .peek()
                    .is_some_and(|&&point| point == index)
                {
                    let label = item.label_at(index, item.horizon(prediction_horizon_seconds));
                    targets[row] = if label { 1.0 } else { 0.0 };
                    point_mask[row * bands + item.horizon_band] = 1.0;
                    if separate {
                        let [n, p] = band_counts[item.horizon_band];
                        if n > 0 && p > 0 {
                            separation_weights[row] = band_weights[item.horizon_band]
                                * if label {
                                    -1.0 / p as f32
                                } else {
                                    1.0 / n as f32
                                };
                        }
                    }
                    weights[row] = loss
                        .horizon_point_weights
                        .as_ref()
                        .map_or(class_weights, |weights| weights[item.horizon_band])
                        [usize::from(label)];
                    predict_at[step] = true;
                    prediction_indices.next();
                }
            }
        }

        let features = Tensor::from_data(
            TensorData::new(features, [rows, EncoderInput::FEATURE_SIZE]),
            &device,
        );
        let mut runtime = TurbulenceRuntime::new_batched(self.clone(), &device, batch_size);
        let horizons = Tensor::from_data(
            TensorData::new(
                items
                    .iter()
                    .map(|item| item.horizon(prediction_horizon_seconds) as f32)
                    .collect::<Vec<_>>(),
                [batch_size, 1],
            ),
            &device,
        );
        let active = Tensor::<2, Bool>::from_data(TensorData::new(active, [rows, 1]), &device);
        let targets = Tensor::<1>::from_data(TensorData::new(targets, [rows]), &device);
        let weights = Tensor::<1>::from_data(TensorData::new(weights, [rows]), &device);
        let separation_weights =
            Tensor::<1>::from_data(TensorData::new(separation_weights, [rows]), &device);
        let mut separation_difference = Tensor::<1>::zeros([1], &device);
        let point_mask =
            Tensor::<2>::from_data(TensorData::new(point_mask, [rows, bands]), &device);
        let mut probability_sum = Tensor::<1>::zeros([bands], &device);
        let mut uncertainty_sum = Tensor::<1>::zeros([bands], &device);
        let mut losses = Tensor::<1>::zeros([batch_size], &device);

        for (step, predict) in predict_at.into_iter().enumerate() {
            if step % 32 == 0 {
                progress("forward readings", step, step_count);
            }
            let start = step * batch_size;
            let end = start + batch_size;
            runtime.advance(
                features
                    .clone()
                    .slice([start..end, 0..EncoderInput::FEATURE_SIZE]),
                Some(active.clone().slice([start..end, 0..1])),
            );
            if predict {
                let logits = runtime
                    .predict_logits_at(horizons.clone())
                    .reshape([batch_size]);
                if sharpen {
                    let p = sigmoid(logits.clone());
                    let mask = point_mask.clone().slice([start..end, 0..bands]);
                    probability_sum = probability_sum
                        + (p.clone().unsqueeze_dim::<2>(1) * mask.clone())
                            .sum_dim(0)
                            .reshape([bands]);
                    let uncertainty: Tensor<1> = p.clone() * (1.0 - p);
                    uncertainty_sum = uncertainty_sum
                        + (uncertainty.unsqueeze_dim::<2>(1) * mask)
                            .sum_dim(0)
                            .reshape([bands]);
                }
                if separate {
                    separation_difference = separation_difference
                        + (sigmoid(logits.clone())
                            * separation_weights.clone().slice_dim(0, start..end))
                        .sum();
                }
                let labels = targets.clone().slice_dim(0, start..end);
                let bce = (1.0 - labels.clone()) * logits.clone() - log_sigmoid(logits.clone());
                let loss_values = match loss.function {
                    LossFunction::BinaryCrossEntropy => bce,
                    LossFunction::Focal { gamma } => {
                        let probability = sigmoid(logits);
                        let correct = labels.clone() * probability.clone()
                            + (1.0 - labels) * (1.0 - probability);
                        let incorrect: Tensor<1> = 1.0 - correct;
                        bce * incorrect.clamp_min(1e-6).powf_scalar(gamma)
                    }
                };
                losses = losses + loss_values * weights.clone().slice_dim(0, start..end);
            }
        }
        progress("forward readings", step_count, step_count);
        let losses = if separate {
            // Broadcast the same scalar to each sequence, so the batch mean
            // adds the penalty exactly once, independent of batch size.
            losses + (separation_difference + separation_mass) * loss.separation_weight
        } else {
            losses
        };
        if sharpen {
            let count = Tensor::<1>::from_data(
                TensorData::new(
                    band_counts
                        .iter()
                        .map(|[n, p]| (n + p).max(1) as f32)
                        .collect::<Vec<_>>(),
                    [bands],
                ),
                &device,
            );
            let band_weights =
                Tensor::<1>::from_data(TensorData::new(band_weights, [bands]), &device);
            losses
                + (distribution_penalty(
                    probability_sum / count.clone(),
                    uncertainty_sum / count,
                    loss.distribution_positive_fraction,
                ) * band_weights)
                    .sum()
                    * loss.distribution_sharpener_weight
        } else {
            losses
        }
    }
}

/// Unlabeled confidence plus proportion matching. At target 0.5 this is
/// 1 - 4*Var(p), minimized by equally populated peaks at zero and one.
fn distribution_penalty(mean: Tensor<1>, uncertainty: Tensor<1>, target: f32) -> Tensor<1> {
    let offset = mean - target;
    (uncertainty + offset.clone() * offset) / (target * (1.0 - target))
}

#[cfg(all(test, feature = "flex-backend"))]
mod test {
    use super::MainModel;
    use crate::training::{LossWeights as LossConfig, SampleLoss, SelectedSequence};
    use crate::{Inference, Reading, TurbulenceRuntime};
    use burn::{
        module::{Module, ModuleVisitor, Param},
        optim::GradientsParams,
        tensor::{Device, Tensor, activation::log_sigmoid},
    };
    use core::array;
    use core::ops::Range;
    use std::sync::Arc;
    use unyk::{
        linalg::{QuatF64, Vec3f64},
        time::sec::IntoSeconds,
    };

    fn sequence(
        length: usize,
        prediction_indices: &[usize],
        event: Option<Range<f64>>,
        variation: f64,
    ) -> SelectedSequence {
        let mut time = 0.0;
        let readings = (0..length)
            .map(|index| {
                if index > 0 {
                    time += [0.2, 0.35, 0.15, 0.4][index % 4];
                }
                let angle = 0.04 * time + variation * 0.01;
                Reading {
                    pressures: array::from_fn(|sensor| {
                        (88_000.0
                            + 90.0 * sensor as f64
                            + (sensor + 1) as f64 * (time + variation).sin() * 25.0)
                            as f32
                    }),
                    position: Vec3f64::new(
                        50.0 * time + 0.3 * time * time,
                        variation * time + time.sin(),
                        0.2 * time * time,
                    ),
                    orientation: QuatF64::from_array([
                        (angle * 0.5).cos(),
                        0.0,
                        0.0,
                        (angle * 0.5).sin(),
                    ]),
                    timestamp: crate::timestamp(time),
                }
            })
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let sample = SelectedSequence {
            data: Arc::new(crate::training::TrainingSequence {
                readings,
                events: event
                    .map(|event| crate::timestamp(event.start)..crate::timestamp(event.end))
                    .map(|event| vec![event].into_boxed_slice()),
            }),
            prediction_indices: prediction_indices.into(),
            horizon_seconds: None,
            horizon_band: 0,
        };
        assert!(sample.is_valid(10.0));
        sample
    }

    // Use the public streaming runtime and scalar probability-space BCE as an
    // independent reference for the differentiable, logit-space training loss.
    fn weighted_streaming_loss(
        model: &MainModel,
        sample: &SelectedSequence,
        device: &Device,
        point_weights: [f64; 2],
    ) -> f64 {
        let mut runtime = TurbulenceRuntime::new(model.clone(), device);
        runtime.valid();
        let labels = sample
            .prediction_indices
            .iter()
            .map(|&index| {
                let time = sample.readings[index].timestamp;
                sample.events().iter().any(|event| {
                    time < event.start
                        && time.into_secs().inner() + 10.0 >= event.start.into_secs().inner()
                })
            })
            .collect::<Vec<_>>();
        let mut test_index = 0;
        let mut loss = 0.0;
        for (index, reading) in sample.readings.iter().enumerate() {
            runtime.update(reading);
            if sample.prediction_indices.get(test_index) != Some(&index) {
                continue;
            }
            assert!(runtime.is_ready());
            let probability = f64::from(runtime.predict_seconds(10.0));
            assert!(
                probability > 1e-6 && probability < 1.0 - 1e-6,
                "Test fixture must avoid saturated sigmoid outputs: {probability}"
            );
            loss += if labels[test_index] {
                -probability.ln() * point_weights[1]
            } else {
                -(-probability).ln_1p() * point_weights[0]
            };
            test_index += 1;
        }
        assert_eq!(test_index, sample.prediction_indices.len());
        loss
    }

    fn assert_matches_streaming(samples: Vec<SelectedSequence>) {
        let device = Device::flex();
        device.seed(42);
        let model = MainModel::new(&device)
            .fit_normalization(samples.iter().cloned())
            .train();
        let actual = model
            .batch_loss(&samples, &LossConfig::default(), 10.0)
            .into_data();
        let actual = actual.as_slice::<f32>().unwrap();
        assert_eq!(actual.len(), samples.len());
        for (index, sample) in samples.iter().enumerate() {
            let weights = LossConfig::default()
                .normalized_for(&samples, 10.0)
                .point_weights
                .unwrap();
            let expected = weighted_streaming_loss(&model, sample, &device, weights.map(f64::from));
            let actual = f64::from(actual[index]);
            assert!(
                (actual - expected).abs() <= 1e-5 * expected.abs().max(1.0),
                "Sequence {index}: batched loss {actual}, streaming loss {expected}"
            );
        }
    }

    #[test]
    fn separation_uses_point_means_across_sequences_and_not_batch_size() {
        let device = Device::flex();
        device.seed(42);
        let samples = vec![
            sequence(18, &[3, 6, 9, 13], Some(5.0..20.0), 0.0),
            sequence(10, &[1, 5, 8], None, 1.0),
        ];
        let model = MainModel::new(&device)
            .fit_normalization(samples.iter().cloned())
            .train();
        let mut probabilities = [Vec::new(), Vec::new()];
        for sample in &samples {
            let mut runtime = TurbulenceRuntime::new(model.clone().valid(), &device);
            for (i, reading) in sample.readings.iter().enumerate() {
                runtime.update(reading);
                if sample.prediction_indices.contains(&i) {
                    let z = runtime.predict_logits(10.0).into_scalar::<f32>();
                    let p = 1.0 / (1.0 + (-z).exp());
                    probabilities[usize::from(sample.label_at(i, 10.0))].push(p);
                }
            }
        }
        let mean = |class: usize| {
            probabilities[class].iter().sum::<f32>() / probabilities[class].len() as f32
        };
        let expected = 1.0 - (mean(1) - mean(0));
        let added = |items: &[SelectedSequence]| {
            let combined = model
                .clone()
                .valid()
                .batch_loss(
                    items,
                    &LossConfig {
                        separation_weight: 0.7,
                        ..Default::default()
                    },
                    10.0,
                )
                .mean()
                .into_scalar::<f32>();
            let base = model
                .clone()
                .valid()
                .batch_loss(items, &LossConfig::default(), 10.0)
                .mean()
                .into_scalar::<f32>();
            combined - base
        };
        assert!((added(&samples) - 0.7 * expected).abs() < 1e-5);
        let doubled = samples.iter().chain(&samples).cloned().collect::<Vec<_>>();
        assert!((added(&doubled) - added(&samples)).abs() < 1e-5);
        for sample in &samples {
            let one_class = std::slice::from_ref(sample);
            assert!(added(one_class).abs() < 1e-6);
        }
    }

    #[test]
    fn separation_alone_backpropagates_into_the_model() {
        let device = Device::flex();
        device.seed(42);
        let samples = vec![
            sequence(18, &[3, 6, 9, 13], Some(5.0..20.0), 0.0),
            sequence(10, &[1, 5, 8], None, 1.0),
        ];
        let model = MainModel::new(&device)
            .fit_normalization(samples.iter().cloned())
            .train();
        let combined = model
            .batch_loss(
                &samples,
                &LossConfig {
                    separation_weight: 1.0,
                    ..Default::default()
                },
                10.0,
            )
            .mean();
        let base = model
            .batch_loss(&samples, &LossConfig::default(), 10.0)
            .mean();
        let gradients = GradientsParams::from_grads((combined - base).backward(), &model);
        struct Magnitude<'a>(&'a GradientsParams, f32);
        impl ModuleVisitor for Magnitude<'_> {
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                if let Some(gradient) = self.0.get::<D>(param.id) {
                    let magnitude = gradient.abs().sum().into_scalar::<f32>();
                    assert!(magnitude.is_finite());
                    self.1 += magnitude;
                }
            }
        }
        let mut check = Magnitude(&gradients, 0.0);
        model.visit(&mut check);
        assert!(check.1 > 1e-7, "Separation penalty had no useful gradient");
    }

    #[test]
    fn concentrated_positives_keep_half_the_loss_even_in_single_class_minibatches() {
        let device = Device::flex();
        let mut samples = vec![sequence(2, &[1], Some(5.0..20.0), 0.0)];
        samples.extend((0..7).map(|_| sequence(2, &[1], None, 0.0)));
        let model = MainModel::new(&device)
            .fit_normalization(samples.iter().cloned())
            .valid();
        let mut runtime = TurbulenceRuntime::new(model.clone(), &device);
        for reading in &samples[0].readings {
            runtime.update(reading);
        }
        let p = runtime.predict_seconds(10.0) as f64;
        let expected = -0.5 * (p.ln() + (-p).ln_1p());
        let weights = LossConfig::default().normalized_for(&samples, 10.0);
        let full = model
            .batch_loss(&samples, &weights, 10.0)
            .mean()
            .into_scalar::<f32>();
        assert!((f64::from(full) - expected).abs() < 1e-5);
        let split = samples
            .chunks(3)
            .map(|batch| {
                model
                    .batch_loss(batch, &weights, 10.0)
                    .sum()
                    .into_scalar::<f32>()
            })
            .sum::<f32>()
            / samples.len() as f32;
        assert!((split - full).abs() < 1e-5);
        let metrics = crate::training::evaluation::evaluate(
            &model,
            &samples,
            &crate::training::TrainingDevice(device.clone()),
            0.5,
            &LossConfig::default(),
            10.0,
        )
        .unwrap();
        assert!((metrics.loss - expected).abs() < 1e-5);
        for enabled in [false, true] {
            let loss = model
                .batch_loss(
                    &samples,
                    &LossConfig {
                        distribution_sharpener: enabled,
                        distribution_sharpener_weight: 0.4,
                        ..weights
                    },
                    10.0,
                )
                .mean()
                .into_scalar::<f32>();
            assert!((loss - full - if enabled { 0.4 } else { 0.0 }).abs() < 1e-5);
        }
    }

    #[test]
    fn distribution_sharpener_favors_two_peaks_and_has_sharpening_gradients() {
        let device = Device::flex();
        for (values, expected) in [
            ([0.5, 0.5], 1.0),
            ([0., 1.], 0.0),
            ([1., 0.], 0.0),
            ([0., 0.], 1.0),
            ([1., 1.], 1.0),
        ] {
            let p = Tensor::<1>::from_floats(values, &device);
            let uncertainty: Tensor<1> = p.clone() * (1.0 - p.clone());
            let actual =
                super::distribution_penalty(p.mean(), uncertainty.mean(), 0.5).into_scalar::<f32>();
            assert!((actual - expected).abs() < 1e-6);
        }
        let logits = Tensor::<1>::from_floats([-1., 1.], &device)
            .autodiff()
            .require_grad();
        let p = burn::tensor::activation::sigmoid(logits.clone());
        let uncertainty: Tensor<1> = p.clone() * (1.0 - p.clone());
        let gradient = super::distribution_penalty(p.mean(), uncertainty.mean(), 0.5).backward();
        let data = logits.grad(&gradient).unwrap().into_data();
        let values = data.as_slice::<f32>().unwrap();
        assert!(values[0] > 0.0 && values[1] < 0.0);
    }

    #[test]
    fn focal_configuration_is_finite_and_gamma_zero_matches_bce() {
        use crate::training::LossFunction;
        let device = Device::flex();
        let samples = vec![
            sequence(18, &[3, 6, 9, 13], Some(12.0..12.5), 0.0),
            sequence(10, &[1, 5, 8], None, 1.0),
        ];
        let model = MainModel::new(&device)
            .fit_normalization(samples.iter().cloned())
            .train();
        let bce = model
            .valid()
            .batch_loss(&samples, &LossConfig::default(), 10.0)
            .into_data();
        let zero = model
            .valid()
            .batch_loss(
                &samples,
                &LossConfig {
                    function: LossFunction::Focal { gamma: 0.0 },
                    ..Default::default()
                },
                10.0,
            )
            .into_data();
        for (a, b) in bce
            .as_slice::<f32>()
            .unwrap()
            .iter()
            .zip(zero.as_slice::<f32>().unwrap())
        {
            assert!((a - b).abs() < 1e-6);
        }
        let focal = model.batch_loss(
            &samples,
            &LossConfig {
                function: LossFunction::Focal { gamma: 2.0 },
                ..Default::default()
            },
            10.0,
        );
        let values = focal.clone().into_data();
        for (a, b) in values
            .as_slice::<f32>()
            .unwrap()
            .iter()
            .zip(bce.as_slice::<f32>().unwrap())
        {
            assert!(a.is_finite() && *a >= 0.0 && a <= b);
        }
        let gradients = GradientsParams::from_grads(focal.mean().backward(), &model);
        struct Finite<'a>(&'a GradientsParams, usize);
        impl ModuleVisitor for Finite<'_> {
            fn visit_float<const D: usize>(&mut self, p: &Param<Tensor<D>>) {
                if let Some(g) = self.0.get::<D>(p.id) {
                    assert!(g.abs().sum().into_scalar::<f32>().is_finite());
                    self.1 += 1;
                }
            }
        }
        let mut check = Finite(&gradients, 0);
        model.visit(&mut check);
        assert!(check.1 > 0);
    }

    #[test]
    fn configurable_loss_matches_streaming_for_mixed_and_single_class_sequences() {
        let device = Device::flex();
        device.seed(42);
        let samples = vec![
            sequence(18, &[3, 6, 9, 13], Some(12.0..12.5), 0.0),
            sequence(18, &[3, 6, 9, 13], None, 1.0),
            sequence(18, &[3, 6, 9, 13], Some(5.0..20.0), 2.0),
        ];
        let model = MainModel::new(&device)
            .fit_normalization(samples.iter().cloned())
            .train();
        for fraction in [0.0_f32, 0.5, 0.6, 1.0] {
            let actual = model
                .valid()
                .batch_loss(
                    &samples,
                    &LossConfig {
                        positive_fraction: fraction,
                        ..LossConfig::default()
                    },
                    10.0,
                )
                .into_data();
            for (actual, sample) in actual.as_slice::<f32>().unwrap().iter().zip(&samples) {
                let weights = LossConfig {
                    positive_fraction: fraction,
                    ..Default::default()
                }
                .normalized_for(&samples, 10.0)
                .point_weights
                .unwrap();
                let expected =
                    weighted_streaming_loss(&model, sample, &device, weights.map(f64::from));
                assert!((f64::from(*actual) - expected).abs() <= 1e-5 * expected.abs().max(1.0));
            }
        }
    }

    #[test]
    fn singleton_batch_matches_streaming_at_first_ready_reading() {
        assert_matches_streaming(vec![sequence(2, &[1], None, 0.0)]);
    }

    #[test]
    fn batched_loss_matches_streaming_for_equal_length_sequences() {
        let mixed = sequence(18, &[3, 6, 9, 13], Some(12.0..12.5), 0.0);
        let (positives, negatives) = mixed.pos_and_neg_count(10.0);
        assert!(positives > 0 && negatives > 0);
        assert_matches_streaming(vec![
            mixed,
            sequence(18, &[3, 6, 9, 13], None, 1.0),
            sequence(18, &[3, 6, 9, 13], Some(5.0..20.0), 2.0),
        ]);
    }

    #[test]
    fn batched_loss_matches_streaming_with_unequal_lengths_and_sparse_prediction_indices() {
        assert_matches_streaming(vec![
            sequence(18, &[3, 6, 9, 13], Some(12.0..12.5), 0.0),
            sequence(10, &[3, 5, 8], None, 1.0),
            sequence(14, &[4, 7, 11], Some(5.0..20.0), 2.0),
            sequence(6, &[3], None, 3.0),
        ]);
    }

    #[test]
    fn training_loss_reaches_all_three_model_components() {
        struct GradientSummary<'a> {
            gradients: &'a GradientsParams,
            count: usize,
            magnitude: f32,
        }

        impl ModuleVisitor for GradientSummary<'_> {
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                if let Some(gradient) = self.gradients.get::<D>(param.id) {
                    self.count += 1;
                    let magnitude = gradient.abs().sum().into_scalar::<f32>();
                    assert!(magnitude.is_finite());
                    self.magnitude += magnitude;
                }
            }
        }

        let device = Device::flex();
        device.seed(42);
        let samples = vec![
            sequence(18, &[3, 6, 9, 13], Some(12.0..12.5), 0.0),
            sequence(10, &[3, 5, 8], None, 1.0),
        ];
        let model = MainModel::new(&device)
            .fit_normalization(samples.iter().cloned())
            .train();
        let output = crate::training::train_batch(&model, &samples);

        fn summarize(module: &impl Module, gradients: &GradientsParams) -> (usize, f32) {
            let mut summary = GradientSummary {
                gradients,
                count: 0,
                magnitude: 0.0,
            };
            module.visit(&mut summary);
            (summary.count, summary.magnitude)
        }

        let (encoder, state_model, predictor) = model.components();
        for (name, (count, magnitude)) in [
            ("encoder", summarize(encoder, &output.grads)),
            ("state", summarize(state_model, &output.grads)),
            ("predictor", summarize(predictor, &output.grads)),
        ] {
            assert!(count > 0 && magnitude > 0.0, "Missing {name} gradients");
        }
    }

    #[test]
    fn batched_gradients_match_independently_streamed_sequences() {
        let device = Device::flex();
        device.seed(42);
        let samples = vec![
            sequence(18, &[3, 6, 9, 13], Some(12.0..12.5), 0.0),
            sequence(10, &[3, 5, 8], None, 1.0),
            sequence(14, &[4, 7, 11], Some(5.0..20.0), 2.0),
            sequence(6, &[3], None, 3.0),
        ];
        let model = MainModel::new(&device)
            .fit_normalization(samples.iter().cloned())
            .train();
        let positive_loss_fraction = 0.6;
        let batched = crate::training::train_weighted_batch(
            &model,
            &samples,
            &LossConfig {
                positive_fraction: positive_loss_fraction,
                ..LossConfig::default()
            },
            10.0,
        )
        .grads;

        // Reference: independent streaming runtimes with globally normalized point weights.
        let point_weights = LossConfig {
            positive_fraction: positive_loss_fraction,
            ..Default::default()
        }
        .normalized_for(&samples, 10.0)
        .point_weights
        .unwrap();
        let losses = samples
            .iter()
            .map(|sample| {
                let mut runtime = TurbulenceRuntime::new(model.clone(), &device);
                let mut loss = Tensor::<1>::zeros([1], &device);
                for (index, reading) in sample.readings.iter().enumerate() {
                    runtime.update(reading);
                    if !sample.prediction_indices.contains(&index) {
                        continue;
                    }
                    let logits = runtime.predict_logits(10.0).reshape([1]);
                    loss = loss
                        + if sample.label_at(index, 10.0) {
                            -log_sigmoid(logits) * point_weights[1]
                        } else {
                            -log_sigmoid(-logits) * point_weights[0]
                        };
                }
                loss
            })
            .collect();
        let reference =
            GradientsParams::from_grads(Tensor::cat(losses, 0).mean().backward(), &model);

        struct CompareGradients<'a> {
            batched: &'a GradientsParams,
            reference: &'a GradientsParams,
            compared: usize,
        }
        impl ModuleVisitor for CompareGradients<'_> {
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                match (
                    self.batched.get::<D>(param.id),
                    self.reference.get::<D>(param.id),
                ) {
                    (Some(actual), Some(expected)) => {
                        let scale = expected.clone().abs().max().into_scalar::<f32>();
                        let error = (actual - expected).abs().max().into_scalar::<f32>();
                        assert!(error <= 1e-5 * scale.max(1.0), "Gradient mismatch: {error}");
                        self.compared += 1;
                    }
                    (None, None) => {}
                    _ => panic!("Batched and streamed training reached different parameters"),
                }
            }
        }
        let mut comparison = CompareGradients {
            batched: &batched,
            reference: &reference,
            compared: 0,
        };
        model.visit(&mut comparison);
        assert!(comparison.compared > 0);
    }
}

#[cfg(all(test, feature = "flex-backend"))]
mod horizon_tests {
    use crate::hosted::MainModel;
    use crate::training::{LossWeights, SampleLoss, SelectedSequence, TrainingSequence};
    use crate::{Inference, Reading, TurbulenceRuntime};
    use burn::{module::Module, tensor::Device};
    use std::sync::Arc;
    use unyk::linalg::{QuatF64, Vec3f64};
    #[test]
    fn band_weighted_training_and_evaluation_match_independent_probability_losses() {
        let device = Device::flex();
        device.seed(92);
        let mut samples = Vec::new();
        for (band, horizon) in [(0, 5.0), (1, 15.0)] {
            for positive in [true, false] {
                samples.push(SelectedSequence {
                    data: Arc::new(TrainingSequence {
                        readings: vec![
                            Reading {
                                pressures: [100.0; 4],
                                position: Vec3f64::ZERO,
                                orientation: QuatF64::IDENTITY,
                                timestamp: crate::timestamp(0.0),
                            },
                            Reading {
                                pressures: [100.0; 4],
                                position: Vec3f64::new(1.0, 0.0, 0.0),
                                orientation: QuatF64::IDENTITY,
                                timestamp: crate::timestamp(1.0),
                            },
                        ]
                        .into(),
                        events: positive.then(|| {
                            vec![crate::timestamp(horizon)..crate::timestamp(horizon + 1.0)]
                                .into_boxed_slice()
                        }),
                    }),
                    prediction_indices: vec![1].into_boxed_slice(),
                    horizon_seconds: Some(horizon),
                    horizon_band: band,
                });
            }
        }
        let model = MainModel::new(&device)
            .fit_normalization(samples.iter().cloned())
            .valid();
        let mut weights = LossWeights {
            horizon_band_count: 2,
            ..Default::default()
        };
        weights.horizon_multipliers[0] = 1.0;
        weights.horizon_multipliers[1] = 3.0;
        weights.horizon_ranges[0] = [5, 10];
        weights.horizon_ranges[1] = [10, 20];
        weights = weights.normalized_for(&samples, 20.0);
        let mut runtime = TurbulenceRuntime::new(model.clone(), &device);
        for reading in &samples[0].readings {
            runtime.update(reading);
        }
        let bce = |h| {
            let p = runtime.predict_seconds(h) as f64;
            -0.5 * (p.ln() + (-p).ln_1p())
        };
        let expected = 0.25 * bce(5.0) + 0.75 * bce(15.0);
        let actual = model
            .batch_loss(&samples, &weights, 20.0)
            .mean()
            .into_scalar::<f32>() as f64;
        assert!((actual - expected).abs() < 1e-5);
        let evaluation = crate::training::evaluation::evaluate(
            &model,
            &samples,
            &crate::training::TrainingDevice(device.clone()),
            0.5,
            &weights,
            20.0,
        )
        .unwrap();
        assert!((evaluation.loss - expected).abs() < 1e-5);
        assert!((evaluation.horizon_bands[0].loss.unwrap() - bce(5.0)).abs() < 1e-5);
        assert!((evaluation.horizon_bands[1].loss.unwrap() - bce(15.0)).abs() < 1e-5);
        // One-class minibatches still use the globally normalized point weights.
        let split = samples
            .iter()
            .map(|s| {
                model
                    .batch_loss(std::slice::from_ref(s), &weights, 20.0)
                    .into_scalar::<f32>() as f64
            })
            .sum::<f64>()
            / samples.len() as f64;
        assert!((split - expected).abs() < 1e-5);
    }
}
