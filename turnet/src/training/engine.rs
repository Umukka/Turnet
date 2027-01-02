//! Device selection, model modes, gradient updates and in-memory checkpoint records.
use super::{LossWeights, SelectedSequence, train_weighted_batch_with_progress};
use crate::MainModel;
#[cfg(feature = "safetensors")]
use burn::store::{ModuleSnapshot, SafetensorsStore};
use burn::{
    module::Module,
    optim::{AdamConfig, AdamWConfig, GradientsParams, ModuleOptimizer, SgdConfig},
    store::ModuleRecord,
    tensor::{Bytes, Device},
};
use serde::{Deserialize, Serialize};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
/// Optimizer family used for gradient updates; changing family resets optimizer state.
pub enum OptimizerKind {
    #[default]
    /// Adam updates with first and second moment estimates.
    Adam,
    #[serde(rename = "adamw")]
    /// Adam with decoupled weight decay.
    AdamW,
    /// Stochastic gradient descent.
    Sgd,
}
impl OptimizerKind {
    pub fn init(self) -> Optimizer {
        Optimizer(match self {
            Self::Adam => AdamConfig::new().init(),
            Self::AdamW => AdamWConfig::new().init(),
            Self::Sgd => SgdConfig::new().init(),
        })
    }
}
/// Execution backends actually compiled into this training library.
pub fn available_backends() -> &'static [&'static str] {
    &[
        #[cfg(feature = "flex-backend")]
        "flex",
        #[cfg(feature = "cuda-backend")]
        "cuda",
        #[cfg(feature = "rocm-backend")]
        "rocm",
        #[cfg(feature = "wgpu-backend")]
        "wgpu",
    ]
}

/// Backend selected for model creation, evaluation and inference.
pub struct TrainingDevice(pub(super) Device);
impl TrainingDevice {
    pub fn new(backend: &str, _index: u32, seed: u64) -> Result<Self> {
        let device: Device = match backend {
            #[cfg(feature = "flex-backend")]
            "flex" => Device::flex(),
            #[cfg(feature = "cuda-backend")]
            "cuda" => Device::cuda(_index),
            #[cfg(feature = "rocm-backend")]
            "rocm" => Device::rocm(_index),
            #[cfg(feature = "wgpu-backend")]
            "wgpu" => Device::wgpu(Default::default()),
            _ => {
                return Err(format!(
                    "Backend '{backend}' is unavailable. Available backends: {}",
                    available_backends().join(", ")
                )
                .into());
            }
        };
        device.seed(seed);
        Ok(Self(device))
    }
    pub fn seed(&self, seed: u64) {
        self.0.seed(seed);
    }
    pub fn model(&self) -> MainModel {
        MainModel::new(&self.0)
    }
    pub fn runtime(&self, model: MainModel) -> crate::TurbulenceRuntime {
        crate::TurbulenceRuntime::new(model, &self.0)
    }
}

impl MainModel {
    pub fn for_training(self) -> Self {
        self.train()
    }
    pub fn for_inference(self) -> Self {
        self.valid()
    }
    #[cfg(feature = "safetensors")]
    pub fn safetensors_bytes(&self) -> Result<Vec<u8>> {
        let mut store = SafetensorsStore::from_bytes(None);
        self.save_into(&mut store)?;
        Ok(store.get_bytes()?)
    }
    #[cfg(feature = "safetensors")]
    pub fn restore_safetensors(mut self, bytes: Vec<u8>) -> Result<Self> {
        let mut store = SafetensorsStore::from_bytes(Some(bytes));
        self.load_from(&mut store)?;
        Ok(self)
    }
    pub fn weight_bytes(&self) -> Result<Vec<u8>> {
        Ok(self.clone().into_record().into_bytes()?.to_vec())
    }
    pub fn restore_weights(self, bytes: Vec<u8>) -> Result<Self> {
        Ok(self.try_load_record(ModuleRecord::from_bytes(Bytes::from_elems(bytes))?)?)
    }
}

pub struct Optimizer(ModuleOptimizer);
pub struct BatchUpdate {
    loss_sum: f64,
    gradients: GradientsParams,
}
impl BatchUpdate {
    pub fn loss_sum(&self) -> f64 {
        self.loss_sum
    }
}
pub fn compute_update(
    model: &MainModel,
    batch: &[SelectedSequence],
    loss: &LossWeights,
    horizon: f64,
    progress: &mut dyn FnMut(&str, usize, usize),
) -> Result<BatchUpdate> {
    let output = train_weighted_batch_with_progress(model, batch, loss, horizon, progress);
    let losses = output.item.losses.into_data();
    let loss_sum = losses
        .as_slice::<f32>()?
        .iter()
        .copied()
        .map(f64::from)
        .sum();
    Ok(BatchUpdate {
        loss_sum,
        gradients: output.grads,
    })
}
impl Optimizer {
    pub fn step(&mut self, rate: f64, model: MainModel, update: BatchUpdate) -> MainModel {
        self.0.step(rate, model, update.gradients)
    }
    pub fn record_bytes(&self) -> Result<Vec<u8>> {
        Ok(self.0.into_bytes()?.to_vec())
    }
    pub fn restore(self, bytes: Vec<u8>) -> Result<Self> {
        Ok(Self(self.0.from_bytes(Bytes::from_elems(bytes))?))
    }
}

#[cfg(all(test, feature = "flex-backend"))]
mod tests {
    use super::*;

    #[test]
    fn optimizer_moments_roundtrip_without_changing_the_next_update() {
        use burn::{
            nn::{Linear, LinearConfig},
            optim::GradientsParams,
            tensor::Tensor,
        };
        #[derive(Module, Debug)]
        struct Turnet {
            linear: Linear,
        }
        fn step(model: Turnet, optimizer: &mut ModuleOptimizer, device: &Device) -> Turnet {
            let loss = model
                .linear
                .forward(Tensor::<2>::from_data([[1.0, 2.0]], device))
                .powf_scalar(2.0)
                .mean();
            let grads = GradientsParams::from_grads(loss.backward(), &model);
            optimizer.step(0.001, model, grads)
        }
        let device = Device::flex();
        for kind in [
            OptimizerKind::Adam,
            OptimizerKind::AdamW,
            OptimizerKind::Sgd,
        ] {
            device.seed(7);
            let model = Turnet {
                linear: LinearConfig::new(2, 1).init(&device),
            }
            .train();
            let mut optimizer = kind.init().0;
            let model = step(model, &mut optimizer, &device);
            let weights = model.clone().into_record().into_bytes().unwrap();
            let state = Optimizer(optimizer);
            let bytes = state.record_bytes().unwrap();
            let mut optimizer = state.0;
            let restored = Turnet {
                linear: LinearConfig::new(2, 1).init(&device),
            }
            .try_load_record(ModuleRecord::from_bytes(weights).unwrap())
            .unwrap()
            .train();
            let mut restored_optimizer = kind.init().restore(bytes).unwrap().0;
            let expected = step(model, &mut optimizer, &device);
            let actual = step(restored, &mut restored_optimizer, &device);
            let difference = (expected.linear.weight.val() - actual.linear.weight.val())
                .abs()
                .max()
                .into_scalar::<f32>();
            assert!(
                difference < 1e-7,
                "{kind:?}: optimizer state was lost ({difference})"
            );
        }
    }
}
