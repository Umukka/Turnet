//! Run-dependent horizon sampling and eligible prediction anchors.
//!
//! Each horizon band shares immutable source readings through Arc. Anchor masks
//! respect context, observed future coverage, event onset, and minimum warning lead.
//! Training horizons resample per epoch; evaluation selection stays deterministic.

//! Runtime-only prediction selection. No prediction indices are serialized.
use std::sync::Arc;
use turnet::core::io::EncoderInput;
use turnet::training::{SelectedSequence, TrainingSequence, warning_point_is_eligible};
use unyk::time::sec::IntoSeconds;

const MINIMUM_PREDICTION_GAP_SECONDS: f64 = 1.0;

#[cfg(test)]
pub(crate) fn select(
    data: TrainingSequence,
    horizon: f64,
    lead: f64,
    budget: usize,
    context: f64,
) -> Option<SelectedSequence> {
    select_shared(Arc::new(data), horizon, lead, budget, context)
}
fn select_shared(
    data: Arc<TrainingSequence>,
    horizon: f64,
    lead: f64,
    budget: usize,
    context: f64,
) -> Option<SelectedSequence> {
    let start = data.readings.first()?.timestamp.into_secs().inner();
    let end = data.readings.last()?.timestamp.into_secs().inner();
    let first = start + context;
    let mut classes = [Vec::new(), Vec::new()];
    let mut next_allowed = [first, first];
    for (i, reading) in data
        .readings
        .iter()
        .enumerate()
        .skip(EncoderInput::MIN_HISTORY - 1)
    {
        let t = reading.timestamp.into_secs().inner();
        // The last reading bounds known observation coverage for every horizon.
        if t + horizon > end {
            break;
        }
        if warning_point_is_eligible(t, data.events(), lead) {
            let class = usize::from(data.label_at(i, horizon));
            if t >= next_allowed[class] {
                classes[class].push(i);
                next_allowed[class] = t + MINIMUM_PREDICTION_GAP_SECONDS;
            }
        }
    }
    if budget == 0 {
        return None;
    }
    let mut indices = Vec::with_capacity(budget.min(classes[0].len() + classes[1].len()));
    if !classes[0].is_empty() && !classes[1].is_empty() && budget >= 2 {
        // Reserve room for both labels before spending the point budget. Any
        // unused capacity from a scarce class goes to the other class.
        let mut positive_count = classes[1].len().min(budget / 2);
        let mut negative_count = classes[0].len().min(budget - positive_count);
        positive_count = positive_count.min(budget - negative_count);
        negative_count = negative_count.min(budget - positive_count);
        indices.extend(evenly_spaced(&classes[1], positive_count));
        indices.extend(evenly_spaced(&classes[0], negative_count));
    } else {
        let all = classes[0]
            .iter()
            .chain(classes[1].iter())
            .copied()
            .collect::<Vec<_>>();
        indices.extend(evenly_spaced(&all, budget.min(all.len())));
    }
    indices.sort_unstable();
    (!indices.is_empty()).then(|| SelectedSequence {
        data,
        prediction_indices: indices.into_boxed_slice(),
        horizon_seconds: Some(horizon),
        horizon_band: 0,
    })
}

fn evenly_spaced(indices: &[usize], count: usize) -> Vec<usize> {
    if count >= indices.len() {
        return indices.to_vec();
    }
    if count == 1 {
        return vec![indices[indices.len() / 2]];
    }
    (0..count)
        .map(|rank| indices[rank * (indices.len() - 1) / (count - 1)])
        .collect()
}

/// Undersample classes without replacement, spreading each class selection
/// across its eligible points. The seed varies training samples per epoch and
/// keeps evaluation samples deterministic when held constant.
pub(crate) fn balanced(
    samples: &[SelectedSequence],
    horizon: f64,
    positive_fraction: f32,
    mut seed: u64,
) -> Vec<SelectedSequence> {
    let mut classes = [Vec::new(), Vec::new()];
    for (row, sample) in samples.iter().enumerate() {
        for &i in &sample.prediction_indices {
            classes[usize::from(sample.label_at(i, sample.horizon(horizon)))].push((row, i));
        }
    }
    let fraction = f64::from(positive_fraction);
    let negatives = classes[0].len();
    let positives = classes[1].len();
    if positives == 0 || negatives == 0 {
        return Vec::new();
    }
    let counts = if positives as f64 * (1.0 - fraction) <= negatives as f64 * fraction {
        [
            ((positives as f64 * (1.0 - fraction) / fraction).round() as usize).clamp(1, negatives),
            positives,
        ]
    } else {
        [
            negatives,
            ((negatives as f64 * fraction / (1.0 - fraction)).round() as usize).clamp(1, positives),
        ]
    };
    let mut indices = vec![Vec::new(); samples.len()];
    for (class_index, class) in classes.iter_mut().enumerate() {
        let count = counts[class_index];
        for rank in 0..count {
            let lower = rank * class.len() / count;
            let upper = ((rank + 1) * class.len() / count).max(lower + 1);
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let position = lower + (seed % (upper - lower) as u64) as usize;
            let (row, i) = class[position];
            indices[row].push(i);
        }
    }
    samples
        .iter()
        .zip(indices)
        .filter_map(|(sample, mut indices)| {
            if indices.is_empty() {
                return None;
            }
            indices.sort_unstable();
            Some(SelectedSequence {
                data: Arc::clone(&sample.data),
                prediction_indices: indices.into_boxed_slice(),
                horizon_seconds: sample.horizon_seconds,
                horizon_band: sample.horizon_band,
            })
        })
        .collect()
}

/// Choose one uniformly sampled integer horizon in each band, sharing raw readings.
pub(crate) fn select_bands(
    data: Arc<TrainingSequence>,
    config: &crate::training::TrainingConfig,
    mut seed: u64,
) -> Vec<SelectedSequence> {
    (0..config.band_count())
        .filter_map(|band| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let start = config.horizon_boundaries_seconds[band];
            let end = config.horizon_boundaries_seconds[band + 1];
            let first = data
                .readings
                .iter()
                .skip(EncoderInput::MIN_HISTORY - 1)
                .find(|r| {
                    r.timestamp.into_secs().inner()
                        >= data.readings[0].timestamp.into_secs().inner() + config.context_seconds
                        && warning_point_is_eligible(
                            r.timestamp.into_secs().inner(),
                            data.events(),
                            config.minimum_warning_lead_seconds,
                        )
                })?;
            let available = (data.readings.last()?.timestamp.into_secs().inner()
                - first.timestamp.into_secs().inner())
            .floor()
            .max(0.0) as u32;
            let upper = (end - u32::from(band + 1 < config.band_count())).min(available);
            if upper < start {
                return None;
            }
            let count = upper - start + 1;
            let horizon = (start + (seed % u64::from(count)) as u32) as f64;
            let mut sample = select_shared(
                Arc::clone(&data),
                horizon,
                config.minimum_warning_lead_seconds,
                config.prediction_points_per_sequence,
                config.context_seconds,
            )?;
            sample.horizon_band = band;
            Some(sample)
        })
        .collect()
}
pub(crate) fn resample(
    samples: &[SelectedSequence],
    config: &crate::training::TrainingConfig,
    seed: u64,
) -> Vec<SelectedSequence> {
    let mut seen = std::collections::HashSet::new();
    samples
        .iter()
        .filter(|sample| seen.insert(Arc::as_ptr(&sample.data)))
        .enumerate()
        .flat_map(|(i, sample)| {
            select_bands(
                Arc::clone(&sample.data),
                config,
                seed.wrapping_add(i as u64),
            )
        })
        .collect()
}
pub(crate) fn balanced_bands(
    samples: &[SelectedSequence],
    horizon: f64,
    fraction: f32,
    seed: u64,
) -> Vec<SelectedSequence> {
    let bands = samples.iter().map(|s| s.horizon_band).max().unwrap_or(0) + 1;
    (0..bands)
        .flat_map(|band| {
            let pool = samples
                .iter()
                .filter(|s| s.horizon_band == band)
                .cloned()
                .collect::<Vec<_>>();
            let selected = balanced(&pool, horizon, fraction, seed.wrapping_add(band as u64));
            if selected.is_empty() { pool } else { selected }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{balanced, select};
    use crate::training::TrainingSequence;
    use turnet::Reading;
    use unyk::{
        linalg::{QuatF64, Vec3f64},
        time::sec::IntoSeconds,
    };

    fn sequence() -> TrainingSequence {
        TrainingSequence {
            readings: (0..=120)
                .map(|i| Reading {
                    pressures: [100.0; 4],
                    position: Vec3f64::new(i as f64, 0.0, 0.0),
                    orientation: QuatF64::IDENTITY,
                    timestamp: turnet::timestamp(i as f64),
                })
                .collect(),
            events: Some(vec![turnet::timestamp(60.0)..turnet::timestamp(65.0)].into_boxed_slice()),
        }
    }

    #[test]
    fn runtime_selection_respects_lead_history_and_observed_future() {
        let sample = select(sequence(), 10.0, 5.0, 1000, 1.0).unwrap();
        assert_eq!(sample.prediction_indices.first(), Some(&1));
        assert_eq!(sample.prediction_indices.last(), Some(&110));
        assert!(sample.prediction_indices.contains(&55));
        assert!(sample.prediction_indices.contains(&65));
        assert!(
            !sample
                .prediction_indices
                .iter()
                .any(|&i| (56..65).contains(&i))
        );
        let positive = sample
            .prediction_indices
            .iter()
            .copied()
            .filter(|&i| sample.label_at(i, 10.0))
            .collect::<Vec<_>>();
        assert_eq!(positive, (50..=55).collect::<Vec<_>>());
        let longer = select(sequence(), 40.0, 5.0, 1000, 1.0).unwrap();
        assert_eq!(longer.prediction_indices.last(), Some(&80));
        assert!(longer.pos_and_neg_count(40.0).0 > sample.pos_and_neg_count(10.0).0);
        assert!(select(sequence(), 200.0, 5.0, 1000, 1.0).is_none());
    }

    #[test]
    fn epoch_sampling_is_balanced_reproducible_unique_and_preserves_evaluation_pool() {
        let pool = vec![select(sequence(), 10.0, 5.0, 1000, 1.0).unwrap()];
        let original = pool[0].prediction_indices.clone();
        let first = balanced(&pool, 10.0, 0.5, 42);
        let again = balanced(&pool, 10.0, 0.5, 42);
        let next = balanced(&pool, 10.0, 0.5, 43);
        assert_eq!(first[0].pos_and_neg_count(10.0), (6, 6));
        assert_eq!(first[0].prediction_indices, again[0].prediction_indices);
        assert_ne!(first[0].prediction_indices, next[0].prediction_indices);
        assert!(first[0].prediction_indices.windows(2).all(|p| p[0] < p[1]));
        assert_eq!(pool[0].prediction_indices, original);
        assert_eq!(pool[0].readings.len(), 121);
        assert!(pool[0].pos_and_neg_count(10.0).1 > 6);
        let spaced = select(sequence(), 10.0, 5.0, 12, 5.0).unwrap();
        assert_eq!(spaced.prediction_indices.first(), Some(&5));
        assert_eq!(spaced.prediction_indices.len(), 12);
        assert_eq!(spaced.prediction_indices.last(), Some(&110));
        assert!(spaced.prediction_indices.windows(2).all(|p| p[0] < p[1]));
        let quarter = balanced(&pool, 10.0, 0.25, 42);
        assert_eq!(quarter[0].pos_and_neg_count(10.0), (6, 18));
    }

    #[test]
    fn horizon_bands_resample_without_crossing_boundaries_or_future_coverage() {
        let config = crate::training::TrainingConfig {
            horizon_boundaries_seconds: vec![5, 10, 20],
            minimum_warning_lead_seconds: 2.0,
            ..Default::default()
        };
        let data = std::sync::Arc::new(sequence());
        let first = super::select_bands(data.clone(), &config, 42);
        let same = super::select_bands(data, &config, 42);
        assert_eq!(first.len(), 2);
        assert_eq!(
            first.iter().map(|s| s.horizon_seconds).collect::<Vec<_>>(),
            same.iter().map(|s| s.horizon_seconds).collect::<Vec<_>>()
        );
        assert!(std::sync::Arc::ptr_eq(&first[0].data, &first[1].data));
        let mut observed = [
            std::collections::HashSet::new(),
            std::collections::HashSet::new(),
        ];
        for seed in 0..40 {
            for sample in super::resample(&first, &config, seed) {
                let band = sample.horizon_band;
                let h = sample.horizon_seconds.unwrap();
                assert!(h >= config.horizon_boundaries_seconds[band] as f64);
                assert!(if band == 0 { h < 10.0 } else { h <= 20.0 });
                assert!(
                    sample.prediction_indices.iter().all(|&i| sample.readings[i]
                        .timestamp
                        .into_secs()
                        .inner()
                        + h
                        <= 120.0)
                );
                observed[band].insert(h as u32);
            }
        }
        assert!(observed.iter().all(|h| h.len() > 1));
    }

    #[test]
    fn point_budget_never_overrides_the_density_limit() {
        let mut raw = sequence();
        for (i, reading) in raw.readings.iter_mut().enumerate() {
            reading.timestamp = turnet::timestamp(i as f64 * 0.01);
        }
        raw.events = None;
        let selected = select(raw.clone(), 0.1, 0.05, 10000, 0.0).unwrap();
        assert_eq!(selected.prediction_indices.len(), 2);
        assert!(selected.prediction_indices.windows(2).all(|p| {
            selected.readings[p[1]].timestamp.into_secs().inner()
                - selected.readings[p[0]].timestamp.into_secs().inner()
                >= 1.0
        }));
        let single = select(raw, 0.1, 0.05, 1, 0.0).unwrap();
        assert_eq!(single.prediction_indices.len(), 1);
    }
}
