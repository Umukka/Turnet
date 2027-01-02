//! Fixed Burn network and weight packing for the embedded implementation.

use crate::core::io::EncoderInput;
use burn::{
    Tensor,
    module::{Module, Param},
    nn::{Gru, GruConfig, Linear, LinearConfig, Relu},
    tensor::{Device, TensorData},
};

#[derive(Module, Debug)]
pub struct MainModel {
    pub(super) encoder: EncoderModel,
    pub(super) state: Gru,
    pub(super) predictor: PredictorModel,
}

impl MainModel {
    pub const STATE_SIZE: usize = 32;
    pub const ENCODER_SIZE: usize = 16;
    pub const PARAMETER_COUNT: usize = 5905;

    pub fn new(device: &Device) -> Self {
        let encoder = EncoderModel::new(device);
        let mut state = GruConfig::new(Self::ENCODER_SIZE, Self::STATE_SIZE, true)
            .with_reset_after(false)
            .init(device);
        // One bias per gate, matching the embedded reset-before GRU.
        for gate in [
            &mut state.reset_gate,
            &mut state.update_gate,
            &mut state.new_gate,
        ] {
            gate.hidden_transform.bias = None;
        }
        Self {
            encoder,
            state,
            predictor: PredictorModel::new(device),
        }
    }

    /// Encode a batch of 22-feature rows and update the matching previous state rows.
    #[inline]
    pub fn next_state(&self, input: Tensor<2>, prev_state: Tensor<2>) -> Tensor<2> {
        let encoded = self.encoder.forward(input);
        self.state
            .forward(encoded.unsqueeze_dim(1), Some(prev_state))
            .squeeze_dim(1)
    }

    /// Return logits for state rows and a matching [batch, 1] tensor of horizon seconds.
    #[inline]
    pub fn forward_predictor(&self, state: Tensor<2>, horizon_seconds: Tensor<2>) -> Tensor<2> {
        self.predictor.forward(state, horizon_seconds)
    }

    /// Installs normalization fitted from training observations.
    #[inline]
    pub fn set_normalization(&mut self, offsets: &[f32], scales: &[f32], device: &Device) {
        self.encoder.set_normalization(offsets, scales, device);
    }
}

#[derive(Module, Debug)]
pub(super) struct ScalingModel {
    offset: Param<Tensor<2>>,
    scale: Param<Tensor<2>>,
}

#[derive(Module, Debug)]
pub(super) struct EncoderModel {
    scaling: ScalingModel,
    hidden: Linear,
    output: Linear,
    activation: Relu,
}

impl EncoderModel {
    pub(super) const INPUT_SIZE: usize = EncoderInput::FEATURE_SIZE;

    pub(super) fn new(device: &Device) -> Self {
        let scales: [f32; Self::INPUT_SIZE] = [
            100000., 100000., 100000., 100000., 10000., 10000., 10000., 10000., 100., 100., 100.,
            10., 10., 10., 1., 1., 1., 1., 1., 1., 1., 0.1,
        ];
        Self {
            scaling: ScalingModel::new(&scales, device),
            hidden: LinearConfig::new(Self::INPUT_SIZE, 16).init(device),
            output: LinearConfig::new(16, MainModel::ENCODER_SIZE).init(device),
            activation: Relu::new(),
        }
    }

    pub(super) fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        let x = self.scaling.normalize(x);
        self.output
            .forward(self.activation.forward(self.hidden.forward(x)))
    }

    pub(super) fn set_normalization(&mut self, offsets: &[f32], scales: &[f32], device: &Device) {
        assert_eq!(offsets.len(), Self::INPUT_SIZE);
        self.scaling = ScalingModel::from_statistics(offsets, scales, device);
    }
}

impl ScalingModel {
    pub(super) fn new(scales: &[f32], device: &Device) -> Self {
        Self::from_statistics(&vec![0.0; scales.len()], scales, device)
    }

    pub(super) fn from_statistics(offsets: &[f32], scales: &[f32], device: &Device) -> Self {
        assert_eq!(offsets.len(), scales.len());
        assert!(offsets.iter().all(|value| value.is_finite()));
        assert!(scales.iter().all(|value| value.is_finite() && *value > 0.0));
        Self {
            offset: Param::from_tensor(Tensor::from_data(
                TensorData::new(offsets.to_vec(), [1, offsets.len()]),
                device,
            ))
            .set_require_grad(false),
            scale: Param::from_tensor(Tensor::from_data(
                TensorData::new(scales.to_vec(), [1, scales.len()]),
                device,
            ))
            .set_require_grad(false),
        }
    }

    pub(super) fn normalize(&self, values: Tensor<2>) -> Tensor<2> {
        (values - self.offset.val()) / self.scale.val()
    }
}

#[derive(Module, Debug)]
pub(super) struct PredictorModel {
    hidden: Linear,
    output: Linear,
}

impl PredictorModel {
    fn new(device: &Device) -> Self {
        Self {
            hidden: LinearConfig::new(MainModel::STATE_SIZE + 1, 16).init(device),
            output: LinearConfig::new(16, 1).init(device),
        }
    }

    fn forward(&self, state: Tensor<2>, horizon_seconds: Tensor<2>) -> Tensor<2> {
        // Nonnegative horizon and output weights keep probability monotone in time.
        let n = MainModel::STATE_SIZE;
        let x = Tensor::cat(vec![state, horizon_seconds / 60.0], 1);
        let weight = self.hidden.weight.val();
        let constrained = Tensor::cat(
            vec![
                weight.clone().slice([0..n, 0..16]),
                weight.slice([n..n + 1, 0..16]).abs(),
            ],
            0,
        );
        let hidden =
            (x.matmul(constrained) + self.hidden.bias.as_ref().unwrap().val().unsqueeze()).tanh();
        hidden.matmul(self.output.weight.val().abs())
            + self.output.bias.as_ref().unwrap().val().unsqueeze()
    }
}

impl MainModel {
    #[cfg(test)]
    pub(crate) fn components(&self) -> (&impl Module, &impl Module, &impl Module) {
        (&self.encoder, &self.state, &self.predictor)
    }
}

#[cfg(feature = "embedded")]
impl MainModel {
    pub fn turnet_weights(&self) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
        let weights = self.packed_weights(crate::embed::Turnet::WEIGHT_COUNT)?;
        crate::embed::Turnet::new(&weights).map_err(|_| "Invalid Turnet coefficients")?;
        Ok(weights)
    }
    // Fold the predictor's monotonicity constraints into the exported matrices.
    fn packed_weights(&self, count: usize) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
        let mut weights = Vec::with_capacity(count);
        for parameter in [&self.encoder.scaling.offset, &self.encoder.scaling.scale] {
            weights.extend_from_slice(parameter.val().into_data().as_slice::<f32>()?);
        }
        let s = &self.state;
        let mut append = |layer: &Linear,
                          absolute_from: Option<usize>|
         -> Result<(), Box<dyn std::error::Error>> {
            let matrix = layer.weight.val();
            let cols = matrix.dims()[1];
            let start = weights.len();
            weights.extend_from_slice(matrix.into_data().as_slice::<f32>()?);
            if let Some(row) = absolute_from {
                for value in &mut weights[start + row * cols..] {
                    *value = value.abs();
                }
            }
            if let Some(bias) = &layer.bias {
                weights.extend_from_slice(bias.val().into_data().as_slice::<f32>()?);
            }
            Ok(())
        };
        append(&self.encoder.hidden, None)?;
        append(&self.encoder.output, None)?;
        for gate in [&s.reset_gate, &s.update_gate, &s.new_gate] {
            append(&gate.input_transform, None)?;
            append(&gate.hidden_transform, None)?;
        }
        append(&self.predictor.hidden, Some(Self::STATE_SIZE))?;
        append(&self.predictor.output, Some(0))?;
        Ok(weights)
    }
}
