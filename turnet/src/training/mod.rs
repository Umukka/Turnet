//! Differentiable sequence training and evaluation on the hosted Turnet model.
mod batch;
pub mod dataset;
mod engine;
pub use engine::{
    BatchUpdate, Optimizer, OptimizerKind, TrainingDevice, available_backends, compute_update,
};
mod evaluation;
mod model;
mod moments;
mod sample_loss;
mod selection;
mod stopping;
pub use batch::{BatchMetrics, train_weighted_batch_with_progress};
#[cfg(test)]
pub(crate) use batch::{train_batch, train_weighted_batch};
pub use evaluation::{
    BandEvaluation, ClassificationMetrics, Evaluation, ProbabilitySummary, evaluate,
    evaluate_with_progress,
};
use moments::Moments;
pub use sample_loss::{
    LossConfig, LossFunction, LossWeights, SampleLoss, TrainingSequence, warning_lead_is_valid,
    warning_point_is_eligible,
};
pub use selection::SelectedSequence;
pub use stopping::StoppingState;
