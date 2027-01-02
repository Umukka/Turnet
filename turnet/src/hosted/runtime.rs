//! Recurrent state for a single stream or a batch of independent sequences.

use crate::{
    core::{
        inference::{Horizon, Inference},
        io::EncoderInput,
        runtime::{History, Reading},
    },
    hosted::MainModel,
};
use burn::{
    module::Module,
    tensor::{Bool, Device, Tensor, activation::sigmoid},
};
use unyk::time::sec::IntoSeconds;

#[derive(Debug, Clone)]
pub struct TurbulenceRuntime {
    device: Device,
    state: RuntimeState,
    model: MainModel,
}

impl TurbulenceRuntime {
    #[inline]
    pub fn new(model: MainModel, device: &Device) -> Self {
        Self::new_batched(model, device, 1)
    }

    /// Training supplies preprocessed histories and advances all rows together.
    /// The single-stream history is unused in this internal execution mode.

    pub fn new_batched(model: MainModel, device: &Device, batch_size: usize) -> Self {
        Self {
            device: device.clone(),
            state: RuntimeState::with_batch_size(device, batch_size),
            model: model.to_device(device),
        }
    }

    #[inline]
    pub fn valid(&mut self) {
        self.model = self.model.valid();
        self.state.rstate = self.state.rstate.clone().without_autodiff();
    }

    /// One independently requested horizon per stream, without advancing state.
    pub fn predict_logits_at(&self, horizon_seconds: Tensor<2>) -> Tensor<2> {
        self.model
            .forward_predictor(self.state.rstate.clone(), horizon_seconds)
    }

    /// Returns logits without extracting data, preserving autodiff when enabled.
    /// Returns one row per stream, after a reading or preprocessed batch update.
    #[inline]
    pub fn predict_logits(&self, horizon_secs: f32) -> Tensor<2> {
        assert!(horizon_secs.is_finite() && horizon_secs >= 0.0);
        self.predict_logits_at(Tensor::full(
            [self.state.rstate.dims()[0], 1],
            horizon_secs,
            &self.device,
        ))
    }

    /// Whether enough chronological readings have been ingested to construct encoder features.
    #[inline]
    pub fn is_ready(&self) -> bool {
        self.state.history.len() >= EncoderInput::MIN_HISTORY
    }

    /// Advances every batch row together; inactive padding retains its old state.
    pub fn advance(&mut self, encoder_inputs: Tensor<2>, active: Option<Tensor<2, Bool>>) {
        let next = self
            .model
            .next_state(encoder_inputs, self.state.rstate.clone());
        self.state.rstate = match active {
            Some(mask) => self
                .state
                .rstate
                .clone()
                .mask_where(mask.expand(next.dims()), next),
            None => next,
        };
    }
}

impl Inference for TurbulenceRuntime {
    #[inline]
    fn predict(&self, horizon: Horizon) -> f32 {
        debug_assert!(self.is_ready());
        sigmoid(self.predict_logits(horizon.into_secs().into_inner())).into_scalar::<f32>()
    }

    fn update(&mut self, reading: &Reading) {
        self.state.history.update(reading);
        let Some(features) = EncoderInput::from_history(&self.state.history) else {
            return;
        };
        let encoder_input = Tensor::from_data([features.as_array()], &self.device);
        self.advance(encoder_input, None);
    }

    #[inline]
    fn reset(&mut self) {
        self.state = RuntimeState::with_batch_size(&self.device, self.state.rstate.dims()[0]);
    }
}

#[derive(Debug, Clone)]
struct RuntimeState {
    rstate: Tensor<2>,
    history: History,
}

impl RuntimeState {
    fn with_batch_size(device: &Device, batch_size: usize) -> Self {
        assert!(batch_size > 0);
        Self {
            rstate: Tensor::zeros([batch_size, MainModel::STATE_SIZE], device),
            history: History::new(),
        }
    }
}

impl TurbulenceRuntime {
    pub fn last_timestamp(&self) -> Option<crate::Timestamp> {
        self.state.history.last_timestamp()
    }
    pub fn predict_seconds(&self, seconds: f32) -> f32 {
        use unyk::time::sec::{FromSeconds, Seconds};
        self.predict(Horizon::from_secs(Seconds::new(seconds)))
    }
}
