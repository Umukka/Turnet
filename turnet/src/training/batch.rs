//! Recurrent sequence batching with explicit active and prediction masks.
//!
//! Shorter sequences stop advancing while other batch rows continue. Unselected
//! context still updates hidden state but contributes no prediction loss. Class
//! normalization comes from the epoch selection pool, not each possibly single-class
//! minibatch, so class balance does not drift with batch composition.

use super::{LossWeights as LossConfig, SampleLoss};
use burn::{
    Tensor,
    optim::GradientsParams,
    train::{
        ItemLazy, TrainOutput,
        metric::{Adaptor, LossInput},
    },
};
use burn_std::ExecutionError;

#[derive(Debug, Clone)]
pub struct BatchMetrics {
    pub losses: Tensor<1>,
}

impl ItemLazy for BatchMetrics {
    fn sync(self) -> Result<Self, ExecutionError> {
        self.losses.device().flush()?;
        Ok(Self {
            losses: self.losses.without_autodiff(),
        })
    }
}

impl Adaptor<LossInput> for BatchMetrics {
    fn adapt(&self) -> LossInput {
        LossInput::new(self.losses.clone())
    }
}

#[cfg(test)]
pub fn train_batch<M: SampleLoss>(model: &M, batch: &[M::Sample]) -> TrainOutput<BatchMetrics> {
    train_weighted_batch(model, batch, &LossConfig::default(), 10.0)
}

#[cfg(test)]
pub fn train_weighted_batch<M: SampleLoss>(
    model: &M,
    batch: &[M::Sample],
    loss: &LossConfig,
    prediction_horizon_seconds: f64,
) -> TrainOutput<BatchMetrics> {
    train_weighted_batch_with_progress(
        model,
        batch,
        loss,
        prediction_horizon_seconds,
        &mut |_, _, _| {},
    )
}

pub fn train_weighted_batch_with_progress<M: SampleLoss>(
    model: &M,
    batch: &[M::Sample],
    loss: &LossConfig,
    prediction_horizon_seconds: f64,
    progress: &mut dyn FnMut(&str, usize, usize),
) -> TrainOutput<BatchMetrics> {
    assert!(!batch.is_empty(), "Training batches must not be empty");

    let losses = model.batch_loss_with_progress(batch, loss, prediction_horizon_seconds, progress);
    assert_eq!(losses.dims(), [batch.len()]);
    progress("backward pass", 0, 1);
    let gradients = GradientsParams::from_grads(losses.clone().mean().backward(), model);

    TrainOutput {
        grads: gradients,
        item: BatchMetrics {
            losses: losses.without_autodiff(),
        },
    }
}
