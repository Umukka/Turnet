//! Run ownership, configuration validation, epoch execution, and durable control.
//!
//! One process holds the run lock. Commit checkpoint data before publishing its
//! pointer/state; live progress is replaceable telemetry. Pause/update/stop requests
//! are acknowledged at epoch boundaries, and optimizer-family changes reset its
//! accumulators. New-weight initialization and checkpoint resume are distinct paths.

use super::{
    Evaluation, StoppingState, evaluate_with_progress,
    loading::{DatasetIdentity, load_dataset},
    progress::Reporter,
};
use super::{LossConfig, LossFunction, LossWeights, SampleLoss, SelectedSequence};
use crate::storage::{atomic_bytes, atomic_ron, resolve_destination, sync_directory};
use serde::{Deserialize, Serialize};
use std::result;
use std::{
    error::Error,
    fs::{self, File, OpenOptions},
    io,
    path::{Path, PathBuf},
    thread,
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use turnet::hosted::MainModel;
use turnet::training::{Optimizer, OptimizerKind, TrainingDevice, available_backends};
type Result<T> = result::Result<T, Box<dyn Error>>;
fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}
fn remove_aborted_run(root: &Path) -> io::Result<()> {
    match fs::remove_dir_all(root) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        result => result,
    }
}
/// Current version of standalone training configuration RON.
pub const TRAINING_CONFIG_SCHEMA_VERSION: u32 = 1;

/// Current version of durable run/checkpoint state RON.
pub const RUN_STATE_SCHEMA_VERSION: u32 = 1;
/// Current version of final result and model metadata RON.
pub const TRAINING_RESULT_SCHEMA_VERSION: u32 = 1;
/// Current version of committed per-epoch RON/line-delimited RON records.
pub const EPOCH_RECORD_SCHEMA_VERSION: u32 = 1;

fn stamp() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
/// Validated model, dataset, sampling, loss, optimizer, and execution settings for a run.
pub struct TrainingConfig {
    pub schema_version: u32,
    /// Optional run or checkpoint directory; otherwise initialize from scratch.
    pub initial_weights: Option<PathBuf>,
    /// Directory containing the compiled dataset.bin.
    pub dataset: PathBuf,
    /// Directory receiving the new model or training run; input files stay in their source location.
    pub output: PathBuf,
    /// Labels and eligible prediction times are selected separately for each run.
    pub horizon_boundaries_seconds: Vec<u32>,
    /// Empty means equal weights for every horizon band.
    pub horizon_loss_multipliers: Vec<f32>,
    /// Exclude points too close to the next onset to satisfy this warning lead.
    pub minimum_warning_lead_seconds: f64,
    /// Maximum selected prediction anchors per source sequence and horizon band.
    pub prediction_points_per_sequence: usize,
    /// Required sensor-history duration before a prediction anchor is eligible.
    pub context_seconds: f64,
    /// Maximum completed epochs before the run finishes.
    pub max_epochs: usize,
    /// Maximum optimizer batches per epoch; zero processes the complete training split.
    pub max_batches_per_epoch: usize,
    /// Number of selected sequences processed in an optimizer batch.
    pub batch_size: usize,
    /// Optimizer learning rate for gradient updates.
    pub learning_rate: f64,
    /// Optimizer family; switching family discards its previous accumulator state.
    pub optimizer: OptimizerKind,
    /// Classification objective and optional separation/distribution penalties.
    pub loss: LossConfig,
    /// Requested positive fraction of selected training prediction points.
    pub sampling_positive_fraction: f32,
    /// Multiplier applied to the optimizer objective, independent of fixed-reference reporting.
    pub loss_fraction: f32,
    /// Immutable within a run for comparable reference metrics.
    pub reference_positive_fraction: f32,
    /// Probability threshold used only for classification metrics.
    pub classification_threshold: f32,
    /// Elapsed epochs allowed since sufficient validation improvement; None disables patience stopping.
    pub early_stopping_patience: Option<usize>,
    /// Minimum reference-loss improvement required to reset validation patience.
    pub early_stopping_min_delta: f64,
    /// Initial epoch window during which patience cannot stop the run.
    pub early_stopping_warmup: usize,
    /// Seed for reproducible selection, shuffling, and model initialization.
    pub seed: u64,
    /// Compiled execution backend name, such as flex, cuda, rocm, or wgpu.
    pub backend: String,
    /// CUDA device ordinal, used only with the CUDA backend.
    pub cuda_device: u32,
    /// ROCm device ordinal, used only with the ROCm backend.
    pub rocm_device: u32,
}
impl Default for TrainingConfig {
    fn default() -> Self {
        Self {
            schema_version: TRAINING_CONFIG_SCHEMA_VERSION,
            initial_weights: None,
            dataset: PathBuf::new(),
            output: PathBuf::new(),
            horizon_boundaries_seconds: vec![10, 20, 30],
            horizon_loss_multipliers: Vec::new(),
            minimum_warning_lead_seconds: 5.0,
            prediction_points_per_sequence: 64,
            context_seconds: 5.0,
            max_epochs: 50,
            max_batches_per_epoch: 0,
            batch_size: 64,
            learning_rate: 0.001,
            optimizer: OptimizerKind::Adam,
            loss: LossConfig::default(),
            sampling_positive_fraction: 0.5,
            loss_fraction: 1.0,
            reference_positive_fraction: 0.5,
            classification_threshold: 0.5,
            early_stopping_patience: Some(8),
            early_stopping_min_delta: 1e-4,
            early_stopping_warmup: 7,
            seed: 42,
            backend: available_backends()
                .first()
                .copied()
                .unwrap_or("flex")
                .into(),
            cuda_device: 0,
            rocm_device: 0,
        }
    }
}
impl TrainingConfig {
    /// Number of adjacent horizon intervals; call after validating the boundary list.
    pub fn band_count(&self) -> usize {
        self.horizon_boundaries_seconds.len() - 1
    }
    /// Format configured horizon boundaries and their band weights for display.
    pub fn horizon_summary(&self) -> String {
        format!(
            "{}–{}",
            self.horizon_boundaries_seconds[0],
            self.horizon_boundaries_seconds.last().unwrap()
        )
    }
    /// Largest configured horizon in seconds; requires a validated boundary list.
    pub fn max_horizon(&self) -> f64 {
        *self.horizon_boundaries_seconds.last().unwrap() as f64
    }
    /// Return a configured band multiplier, or one when the multiplier list is empty.
    pub fn band_multiplier(&self, band: usize) -> f32 {
        self.horizon_loss_multipliers
            .get(band)
            .copied()
            .unwrap_or(1.0)
    }
    pub(crate) fn configured_weights(&self, weights: LossWeights) -> LossWeights {
        let mut weights = weights;
        weights.horizon_band_count = self.band_count();
        for band in 0..self.band_count() {
            weights.horizon_multipliers[band] = self.band_multiplier(band);
            weights.horizon_ranges[band] = [
                self.horizon_boundaries_seconds[band],
                self.horizon_boundaries_seconds[band + 1],
            ];
        }
        weights
    }
    /// Read RON, resolve dataset/output/initial-weight paths relative to the file, and validate configuration.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = fs::canonicalize(path)?;
        let mut config: Self = ron::de::from_bytes(&fs::read(&path)?)?;
        if config.schema_version != TRAINING_CONFIG_SCHEMA_VERSION {
            return Err(invalid(format!(
                "Unsupported training configuration schema version {}",
                config.schema_version
            ))
            .into());
        }
        if config.dataset.as_os_str().is_empty() || config.output.as_os_str().is_empty() {
            return Err(invalid("dataset and output are required").into());
        }
        let base = path.parent().unwrap();
        config.resolve_paths(base);
        config.dataset = fs::canonicalize(&config.dataset)?;
        config.validate()?;
        Ok(config)
    }
    pub(crate) fn resolve_paths(&mut self, base: &Path) {
        self.dataset = crate::storage::resolved_path(base, &self.dataset);
        self.output = crate::storage::resolved_path(base, &self.output);
        self.initial_weights = self
            .initial_weights
            .as_ref()
            .map(|p| crate::storage::resolved_path(base, p));
    }
    pub(crate) fn stored(&self, base: &Path) -> Self {
        let mut config = self.clone();
        config.dataset = crate::storage::stored_path(base, &self.dataset);
        config.output = crate::storage::stored_path(base, &self.output);
        config.initial_weights = self
            .initial_weights
            .as_ref()
            .map(|p| crate::storage::stored_path(base, p));
        config
    }
    /// Validate and atomically save this configuration with its schema version.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        self.validate()?;
        let mut config = self.clone();
        config.schema_version = TRAINING_CONFIG_SCHEMA_VERSION;
        let path = path.as_ref();
        if let Some(parent) = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            fs::create_dir_all(parent)?;
        }
        atomic_ron(
            path,
            &config.stored(path.parent().unwrap_or(Path::new("."))),
        )
    }
    /// Reject invalid horizon bands, nonfinite numeric settings, and inconsistent loss/sampling options.
    pub fn validate(&self) -> io::Result<()> {
        if self.schema_version != TRAINING_CONFIG_SCHEMA_VERSION {
            return Err(invalid(format!(
                "Unsupported training configuration schema version {}",
                self.schema_version
            )));
        }
        if self.horizon_boundaries_seconds.len() < 2
            || self.horizon_boundaries_seconds.len() > 33
            || self.horizon_boundaries_seconds[0] == 0
            || !self
                .horizon_boundaries_seconds
                .windows(2)
                .all(|w| w[0] < w[1])
            || (!self.horizon_loss_multipliers.is_empty()
                && self.horizon_loss_multipliers.len() != self.band_count())
            || self
                .horizon_loss_multipliers
                .iter()
                .any(|w| !w.is_finite() || *w < 0.0)
            || (!self.horizon_loss_multipliers.is_empty()
                && self.horizon_loss_multipliers.iter().all(|w| *w == 0.0))
        {
            return Err(invalid(
                "Horizon boundaries must be 2–33 strictly increasing positive integer seconds; optional multipliers must match the bands and have a positive total",
            ));
        }
        if !available_backends().contains(&self.backend.as_str()) {
            return Err(invalid(format!(
                "Backend '{}' is not compiled; available backends: {}",
                self.backend,
                available_backends().join(", ")
            )));
        }
        self.loss.validate()?;
        LossWeights {
            positive_fraction: self.reference_positive_fraction,
            function: LossFunction::BinaryCrossEntropy,
            separation_weight: 0.0,
            ..Default::default()
        }
        .validate()?;
        if !self.sampling_positive_fraction.is_finite()
            || !(0.0 < self.sampling_positive_fraction && self.sampling_positive_fraction < 1.0)
        {
            return Err(invalid(
                "sampling_positive_fraction must be strictly between 0 and 1",
            ));
        }
        if !self.loss_fraction.is_finite()
            || self.loss_fraction < 0.0
            || !self.effective_positive_fraction().is_finite()
            || !(0.0..=1.0).contains(&self.effective_positive_fraction())
        {
            return Err(invalid(
                "loss_fraction must be nonnegative and sampling_positive_fraction * loss_fraction must be in 0..=1",
            ));
        }
        if self.dataset.as_os_str().is_empty()
            || self.output.as_os_str().is_empty()
            || !self.minimum_warning_lead_seconds.is_finite()
            || self.minimum_warning_lead_seconds < 0.0
            || self.minimum_warning_lead_seconds > self.horizon_boundaries_seconds[0] as f64
            || self.prediction_points_per_sequence < 2
            || !self.context_seconds.is_finite()
            || self.context_seconds < 0.0
            || self.max_epochs == 0
            || self.batch_size == 0
            || !self.learning_rate.is_finite()
            || self.learning_rate <= 0.0
            || !self.classification_threshold.is_finite()
            || !(0.0..=1.0).contains(&self.classification_threshold)
            || self.early_stopping_patience == Some(0)
            || !self.early_stopping_min_delta.is_finite()
            || self.early_stopping_min_delta < 0.0
        {
            return Err(invalid(
                "invalid training paths, horizon, epochs, batch size, rate, threshold or stopping settings",
            ));
        }
        Ok(())
    }
    /// Construct the configured backend/device and reject backends absent from this build.
    pub fn device(&self) -> Result<TrainingDevice> {
        let index = if self.backend == "rocm" {
            self.rocm_device
        } else {
            self.cuda_device
        };
        TrainingDevice::new(&self.backend, index, self.seed)
    }
    fn effective_positive_fraction(&self) -> f32 {
        self.sampling_positive_fraction * self.loss_fraction
    }
    pub(crate) fn reference(&self) -> LossWeights {
        self.configured_weights(LossWeights {
            positive_fraction: self.reference_positive_fraction,
            function: LossFunction::BinaryCrossEntropy,
            separation_weight: 0.0,
            ..Default::default()
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Committed training and optional validation measurements plus the settings used for that epoch.
pub struct EpochRecord {
    pub schema_version: u32,
    /// Epoch index associated with this observation or committed record.
    pub epoch: usize,
    /// Fixed-reference evaluation of training prediction points.
    pub train: Evaluation,
    /// `None` when this epoch did not run validation.
    pub validation: Option<Evaluation>,
    /// Optimizer objective including enabled auxiliary penalties, separate from reference BCE.
    pub optimization_loss: f64,
    /// Optimizer learning rate for gradient updates.
    pub learning_rate: f64,
    /// Requested positive fraction of selected training prediction points.
    pub sampling_positive_fraction: f32,
    /// Multiplier applied to the optimizer objective, independent of fixed-reference reporting.
    pub loss_fraction: f32,
    /// Observed positive fraction after prediction-point selection.
    pub effective_positive_fraction: f32,
    /// Optimizer family; switching family discards its previous accumulator state.
    pub optimizer: OptimizerKind,
    /// Pointwise classification objective used for optimizer updates.
    pub loss_function: LossFunction,
    /// Multiplier of the signed positive/negative mean-probability separation penalty.
    pub separation_weight: f32,
    /// Enable the label-independent probability-distribution sharpening term.
    pub distribution_sharpener: bool,
    /// Multiplier of the optional distribution sharpening term.
    pub distribution_sharpener_weight: f32,
    /// Target probability mean for the distribution sharpening term; strictly between zero and one.
    pub distribution_positive_fraction: f32,
}
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
/// Durable lifecycle state of the trainer, shared by the training loop and its callers.
pub enum RunStatus {
    /// The owning trainer is processing epochs.
    Running,
    /// The trainer is alive but waits for an explicit resume command.
    Paused,
    /// An explicit stop was acknowledged after preserving committed training state.
    Stopped,
    /// The configured maximum epoch count was reached.
    Completed,
    /// Validation patience ended the run before its maximum epoch count.
    EarlyStopped,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
enum RunEvent {
    OptimizerReset {
        epoch: usize,
        optimizer: OptimizerKind,
    },
    ControlApplied {
        epoch: usize,
        command: ControlCommand,
    },
}
#[derive(Debug, Clone, Serialize, Deserialize)]
struct CheckpointPointer {
    schema_version: u32,
    checkpoint: String,
}
#[derive(Serialize, Deserialize)]
pub struct ControlResponse {
    pub id: Option<String>,
    pub accepted: bool,
    pub epoch: usize,
    pub message: String,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
struct RunState {
    schema_version: u32,
    config: TrainingConfig,
    dataset: DatasetIdentity,
    epoch: usize,
    revision: usize,
    status: RunStatus,
    stopping: StoppingState,
    shuffle_state: u64,
    best_checkpoint: Option<String>,
    history: Vec<EpochRecord>,
    commands: Vec<String>,
    events: Vec<RunEvent>,
}
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
/// Optional replacements for settings mutable at an epoch boundary; omitted fields remain unchanged.
pub struct ControlUpdate {
    /// Replacement value when present. Optimizer family; switching family discards its previous accumulator state.
    pub optimizer: Option<OptimizerKind>,
    /// Replacement value when present. Requested positive fraction of selected training prediction points.
    pub sampling_positive_fraction: Option<f32>,
    /// Replacement value when present. Multiplier applied to the optimizer objective, independent of fixed-reference reporting.
    pub loss_fraction: Option<f32>,
    /// Replacement value when present. Optimizer learning rate for gradient updates.
    pub learning_rate: Option<f64>,
    /// Replacement value when present. Maximum completed epochs before the run finishes.
    pub max_epochs: Option<usize>,
    /// Replacement value when present. Maximum optimizer batches per epoch; zero processes every selected batch.
    pub max_batches_per_epoch: Option<usize>,
    /// Replacement value when present. Pointwise classification objective used for optimizer updates.
    pub loss_function: Option<LossFunction>,
    /// Replacement value when present. Multiplier of the signed positive/negative mean-probability separation penalty.
    pub separation_weight: Option<f32>,
    /// Replacement value when present. Enable the label-independent probability-distribution sharpening term.
    pub distribution_sharpener: Option<bool>,
    /// Replacement value when present. Multiplier of the optional distribution sharpening term.
    pub distribution_sharpener_weight: Option<f32>,
    /// Replacement value when present. Target probability mean for the distribution sharpening term; strictly between zero and one.
    pub distribution_positive_fraction: Option<f32>,
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
/// Pause and stop can also apply after rolling an unfinished epoch back.
pub enum ControlAction {
    /// Pause training at an epoch boundary.
    Pause,
    /// Continue a paused trainer.
    Resume,
    /// Commit work and stop at an epoch boundary.
    Stop,
    /// Interrupt the worker and delete this run and its checkpoints.
    Abort,
    /// Apply the accompanying settings patch at an epoch boundary.
    Update,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
/// Identified control request written to a run and acknowledged by its owning trainer.
pub struct ControlCommand {
    /// Run-local request identifier used to deduplicate and acknowledge control commands.
    pub id: String,
    /// Requested lifecycle or configuration operation.
    pub action: ControlAction,
    #[serde(default)]
    /// Settings patch accompanying an Update command; absent for lifecycle-only commands.
    pub update: Option<ControlUpdate>,
}
impl ControlCommand {
    fn validate(&self) -> io::Result<()> {
        if self.id.is_empty()
            || self.id.len() > 128
            || !self
                .id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        {
            return Err(invalid("invalid command ID"));
        }
        if matches!(self.action, ControlAction::Update) != self.update.is_some() {
            return Err(invalid(
                "update action requires a patch; other actions take no patch",
            ));
        }
        Ok(())
    }
}
fn apply_update(config: &TrainingConfig, update: &ControlUpdate) -> io::Result<TrainingConfig> {
    let mut next = config.clone();
    if let Some(v) = update.optimizer {
        next.optimizer = v;
    }
    if let Some(v) = update.sampling_positive_fraction {
        next.sampling_positive_fraction = v;
    }
    if let Some(v) = update.loss_fraction {
        next.loss_fraction = v;
    }
    if let Some(v) = update.learning_rate {
        next.learning_rate = v;
    }
    if let Some(v) = update.max_epochs {
        next.max_epochs = v;
    }
    if let Some(v) = update.max_batches_per_epoch {
        next.max_batches_per_epoch = v;
    }
    if let Some(v) = update.loss_function {
        next.loss.function = v;
    }
    if let Some(v) = update.separation_weight {
        next.loss.separation_weight = v;
    }
    if let Some(v) = update.distribution_sharpener {
        next.loss.distribution_sharpener = v;
    }
    if let Some(v) = update.distribution_sharpener_weight {
        next.loss.distribution_sharpener_weight = v;
    }
    if let Some(v) = update.distribution_positive_fraction {
        next.loss.distribution_positive_fraction = v;
    }
    next.validate()?;
    Ok(next)
}
/// Export committed epoch history and per-band metrics as CSV.
pub fn metrics_csv(history: &[EpochRecord]) -> String {
    let mut csv = String::from(
        "epoch,train_loss,validation_loss,train_accuracy,validation_accuracy,train_balanced_accuracy,validation_balanced_accuracy,validation_fnr,validation_fpr,optimization_loss,learning_rate,sampling_positive_fraction,loss_fraction,effective_positive_fraction,optimizer,validation_performed,train_loss_score,validation_loss_score,validation_positive_mean_prediction,validation_negative_mean_prediction,separation_weight\n",
    );
    for e in history {
        let number = |v: Option<f64>| v.map(|n| n.to_string()).unwrap_or_default();
        let validation = e.validation.as_ref();
        csv.push_str(&format!(
            "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{:?},{},{},{},{},{},{}\n",
            e.epoch,
            e.train.loss,
            number(validation.map(|v| v.loss)),
            e.train.accuracy,
            number(validation.map(|v| v.accuracy)),
            number(e.train.balanced_accuracy),
            number(validation.and_then(|v| v.balanced_accuracy)),
            number(validation.and_then(|v| v.false_negative_rate)),
            number(validation.and_then(|v| v.false_positive_rate)),
            e.optimization_loss,
            e.learning_rate,
            e.sampling_positive_fraction,
            e.loss_fraction,
            e.effective_positive_fraction,
            e.optimizer,
            validation.is_some(),
            e.train.loss_score(),
            number(validation.map(Evaluation::loss_score)),
            number(validation.and_then(|v| v.pooled.positive.mean)),
            number(validation.and_then(|v| v.pooled.negative.mean)),
            e.separation_weight,
        ));
    }
    csv
}
fn save_state(dir: &Path, filename: &str, state: &RunState) -> Result<()> {
    let mut stored = state.clone();
    stored.config = state.config.stored(dir);
    atomic_ron(&dir.join(filename), &stored)
}
fn publish(root: &Path, state: &RunState) -> Result<()> {
    save_state(root, "status.ron", state)?;
    let mut metrics = Vec::new();
    for epoch in &state.history {
        metrics.extend_from_slice(ron::to_string(epoch)?.as_bytes());
        metrics.push(b'\n');
    }
    atomic_bytes(&root.join("metrics.ronl"), &metrics)?;
    atomic_bytes(
        &root.join("metrics.csv"),
        metrics_csv(&state.history).as_bytes(),
    )?;
    Ok(())
}
fn checkpoint(
    root: &Path,
    model: &MainModel,
    optimizer: &Optimizer,
    state: &mut RunState,
    promote: bool,
) -> Result<()> {
    state.revision += 1;
    let id = format!(
        "epoch-{:06}-revision-{:06}-{}",
        state.epoch,
        state.revision,
        stamp()
    );
    if promote {
        state.best_checkpoint = Some(id.clone());
    }
    let directory = root.join("checkpoints");
    ensure_folder(&directory)?;
    let staging = directory.join(format!(".{id}.partial"));
    fs::create_dir(&staging)?;
    crate::weights::save_model(model, &staging)?;
    fs::write(staging.join("optimizer.bpk"), optimizer.record_bytes()?)?;
    for filename in ["model.bpk", "optimizer.bpk"] {
        File::open(staging.join(filename))?.sync_all()?;
    }
    save_state(&staging, "state.ron", state)?;
    sync_directory(&staging)?;
    fs::rename(&staging, directory.join(&id))?;
    sync_directory(&directory)?;
    atomic_ron(
        &root.join("last.ron"),
        &CheckpointPointer {
            schema_version: RUN_STATE_SCHEMA_VERSION,
            checkpoint: id.clone(),
        },
    )?;
    publish(root, state)?;
    for entry in fs::read_dir(&directory)? {
        let entry = entry?;
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if name.starts_with("epoch-")
            && name != id
            && state.best_checkpoint.as_deref() != Some(name.as_ref())
            && entry.file_type()?.is_dir()
        {
            fs::remove_dir_all(entry.path())?;
        }
    }
    Ok(())
}
pub(crate) fn exportable_weights(root: &Path, active: bool) -> Result<PathBuf> {
    let final_weights = root.join("model.bpk");
    if root.join("last.ron").is_file() {
        let (state, checkpoint) = read_state(root)?;
        if state.status == RunStatus::Paused
            || (!active
                && (matches!(state.status, RunStatus::Running | RunStatus::Stopped)
                    || !final_weights.is_file()))
        {
            let weights = checkpoint.join("model.bpk");
            if !weights.is_file() {
                return Err(invalid("The latest checkpoint is missing model.bpk").into());
            }
            return Ok(weights);
        }
    }
    if final_weights.is_file() {
        return Ok(final_weights);
    }
    if active {
        return Err(invalid("Pause the run before exporting checkpoint weights").into());
    }
    Err(invalid("This run has no saved weights or committed checkpoint").into())
}

fn read_state(root: &Path) -> Result<(RunState, PathBuf)> {
    let pointer: CheckpointPointer = ron::de::from_bytes(&fs::read(root.join("last.ron"))?)?;
    if pointer.schema_version != RUN_STATE_SCHEMA_VERSION {
        return Err(invalid("unsupported checkpoint pointer schema").into());
    }
    let id = pointer.checkpoint;
    if id.is_empty() {
        return Err(invalid("empty checkpoint name").into());
    }
    if !id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-') {
        return Err(invalid("invalid checkpoint name").into());
    }
    let path = root.join("checkpoints").join(id);
    let mut state: RunState = ron::de::from_bytes(&fs::read(path.join("state.ron"))?)?;
    state.config.resolve_paths(&fs::canonicalize(&path)?);
    if state.schema_version != RUN_STATE_SCHEMA_VERSION {
        return Err(invalid("unsupported training checkpoint schema").into());
    }
    if state.config.schema_version != TRAINING_CONFIG_SCHEMA_VERSION {
        return Err(invalid("unsupported training configuration schema in checkpoint").into());
    }
    for record in &state.history {
        if record.schema_version != EPOCH_RECORD_SCHEMA_VERSION {
            return Err(invalid("unsupported epoch record schema in checkpoint").into());
        }
    }
    state.config.validate()?;
    Ok((state, path))
}
/// Publish a validated, identified request to the run commands directory for its owner to acknowledge.
pub fn submit_control(root: &Path, command: &ControlCommand) -> Result<Option<PathBuf>> {
    command.validate()?;
    if matches!(command.action, ControlAction::Abort) {
        let lock = File::open(root.join("run.lock"))?;
        if !matches!(lock.try_lock(), Err(std::fs::TryLockError::WouldBlock)) {
            return Err(invalid("Run is no longer active").into());
        }
        // Claim the current session before it can finish. A later resume
        // must never act on a cancellation for an earlier trainer.
        fs::rename(root.join("active"), root.join("abort"))?;
        return Ok(None);
    }
    if !root.join("last.ron").is_file() {
        return Err(invalid("run has no committed checkpoint").into());
    }
    let folder = root.join("commands");
    ensure_folder(&folder)?;
    let path = folder.join(format!("{}-{}.ron", stamp(), command.id));
    atomic_ron(&path, command)?;
    Ok(Some(path))
}

// Rename and unlink compete with the worker's atomic claim. Once claimed,
// the UI cannot report a successful cancellation for a command being applied.
pub fn revise_control(path: &Path, discard: bool) -> io::Result<()> {
    if discard {
        fs::rename(path, path.with_extension("now"))
    } else {
        fs::remove_file(path)
    }
}

fn discard_requested(root: &Path) -> io::Result<bool> {
    for entry in fs::read_dir(root.join("commands"))? {
        if entry?.path().extension().is_some_and(|ext| ext == "now") {
            return Ok(true);
        }
    }
    Ok(false)
}
// Never recreate a run or workspace that was removed while a worker was paused.
fn ensure_folder(path: &Path) -> io::Result<()> {
    match fs::create_dir(path) {
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists && path.is_dir() => Ok(()),
        result => result,
    }
}

fn controls(
    root: &Path,
    model: &MainModel,
    optimizer: &mut Optimizer,
    state: &mut RunState,
) -> Result<()> {
    let folder = root.join("commands");
    let mut files = fs::read_dir(&folder)?
        .map(|e| e.map(|e| e.path()))
        .collect::<io::Result<Vec<_>>>()?;
    files.retain(|p| {
        matches!(
            p.extension().and_then(|v| v.to_str()),
            Some("ron" | "now" | "claimed")
        )
    });
    files.sort();
    if files.is_empty() {
        return Ok(());
    }
    ensure_folder(&root.join("responses"))?;
    ensure_folder(&root.join("processed-commands"))?;
    for file in files {
        // Retry a claim left by a crashed worker. Committed command IDs are idempotent.
        let claimed = file.with_extension("claimed");
        if file != claimed {
            match fs::rename(&file, &claimed) {
                Ok(()) => {}
                Err(e) if e.kind() == io::ErrorKind::NotFound => {
                    // The UI may have expedited the request after the directory scan.
                    match fs::rename(file.with_extension("now"), &claimed) {
                        Ok(()) => {}
                        Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                        Err(e) => return Err(e.into()),
                    }
                }
                Err(e) => return Err(e.into()),
            }
        }
        let file = claimed;
        let parsed = (|| -> Result<ControlCommand> {
            let command: ControlCommand = ron::de::from_bytes(&fs::read(&file)?)?;
            command.validate()?;
            Ok(command)
        })();
        let response = match parsed {
            Err(error) => ControlResponse {
                id: None,
                accepted: false,
                epoch: state.epoch,
                message: error.to_string(),
            },
            Ok(command) => {
                let prepare = (|| -> Result<(RunState, Option<Optimizer>)> {
                    let mut candidate = state.clone();
                    let mut replacement = None;
                    if candidate.commands.contains(&command.id) {
                        return Ok((candidate, None));
                    }
                    match command.action {
                        ControlAction::Pause => candidate.status = RunStatus::Paused,
                        ControlAction::Stop => candidate.status = RunStatus::Stopped,
                        ControlAction::Abort => {
                            return Err(invalid("Abort requires an active training session").into());
                        }
                        ControlAction::Resume => {
                            if matches!(
                                candidate.status,
                                RunStatus::EarlyStopped | RunStatus::Stopped | RunStatus::Completed
                            ) {
                                candidate.stopping.restart_patience(candidate.epoch);
                            }
                            candidate.status = RunStatus::Running;
                        }
                        ControlAction::Update => {
                            let next =
                                apply_update(&candidate.config, command.update.as_ref().unwrap())?;
                            let changed_optimizer = next.optimizer != candidate.config.optimizer;
                            let changed_objective = next.loss != candidate.config.loss
                                || next.sampling_positive_fraction
                                    != candidate.config.sampling_positive_fraction
                                || next.loss_fraction != candidate.config.loss_fraction;
                            let changed_rate = next.learning_rate != candidate.config.learning_rate;
                            if changed_optimizer {
                                replacement = Some(next.optimizer.init());
                                candidate.events.push(RunEvent::OptimizerReset {
                                    epoch: candidate.epoch,
                                    optimizer: next.optimizer,
                                });
                            }
                            if changed_optimizer || changed_objective || changed_rate {
                                candidate.stopping.restart_patience(candidate.epoch);
                            }
                            candidate.config = next;
                        }
                    }
                    candidate.commands.push(command.id.clone());
                    candidate.events.push(RunEvent::ControlApplied {
                        epoch: candidate.epoch,
                        command: command.clone(),
                    });
                    Ok((candidate, replacement))
                })();
                let result = match prepare {
                    Err(error) => ControlResponse {
                        id: Some(command.id.clone()),
                        accepted: false,
                        epoch: state.epoch,
                        message: error.to_string(),
                    },
                    Ok((mut candidate, replacement)) => {
                        if !state.commands.contains(&command.id) {
                            // Disk/checkpoint errors are fatal, not rejected controls. Never
                            // continue with an uncommitted optimizer/configuration change.
                            checkpoint(
                                root,
                                model,
                                replacement.as_ref().unwrap_or(&*optimizer),
                                &mut candidate,
                                false,
                            )?;
                            *state = candidate;
                            if let Some(next) = replacement {
                                *optimizer = next;
                            }
                        }
                        ControlResponse {
                            id: Some(command.id.clone()),
                            accepted: true,
                            epoch: state.epoch,
                            message: "applied at epoch boundary".into(),
                        }
                    }
                };
                atomic_ron(
                    &root.join("responses").join(format!("{}.ron", command.id)),
                    &result,
                )?;
                result
            }
        };
        // Malformed commands also receive a response identified by the source filename.
        if response.id.is_none() {
            atomic_ron(
                &root
                    .join("responses")
                    .join(file.file_name().unwrap())
                    .with_extension("ron"),
                &response,
            )?;
        }
        fs::rename(
            &file,
            root.join("processed-commands")
                .join(file.file_name().unwrap())
                .with_extension("ron"),
        )?;
    }
    Ok(())
}
// Persisted SplitMix64 drives unbiased Fisher-Yates shuffling. Device RNG is
// seeded per epoch; the current model has no stochastic forward layers.
fn random(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}
fn shuffle(items: &mut [usize], state: &mut u64) {
    for end in (1..items.len()).rev() {
        let bound = (end + 1) as u64;
        let limit = bound.wrapping_neg() % bound;
        let draw = loop {
            let v = random(state);
            if v >= limit {
                break v;
            }
        };
        items.swap(end, (draw % bound) as usize);
    }
}
fn has_both(samples: &[SelectedSequence], horizon: f64) -> bool {
    let (p, n) = samples
        .iter()
        .map(|sample| sample.pos_and_neg_count(horizon))
        .fold((0, 0), |(p, n), (a, b)| (p + a, n + b));
    p > 0 && n > 0
}

/// Start a fresh run, optionally importing weights.
pub fn train_turbulence(config: &TrainingConfig) -> Result<()> {
    config.validate()?;
    let mut config = config.clone();
    config.dataset = fs::canonicalize(&config.dataset)?;
    config.output = resolve_destination(&config.output)?;
    let initial = if let Some(path) = &config.initial_weights {
        Some(fs::canonicalize(path)?)
    } else {
        None
    };
    if let Some(path) = &initial {
        config.initial_weights = Some(path.clone());
    }
    execute(config, false, initial)
}
/// Restore an existing committed run, including optimizer and shuffle state, after checking dataset identity.
pub fn resume_training(output: &Path) -> Result<()> {
    let (state, _) = read_state(output)?;
    let mut config = state.config;
    config.output = fs::canonicalize(output)?;
    execute(config, true, None)
}
fn execute(config: TrainingConfig, resume: bool, initial_weights: Option<PathBuf>) -> Result<()> {
    let dataset_path = fs::canonicalize(&config.dataset)?;
    let destination = resolve_destination(&config.output)?;
    if destination.starts_with(&dataset_path) {
        return Err(invalid("run output must be outside the reusable dataset directory").into());
    }

    if !resume && config.output.exists() {
        // A failed preflight can leave only the advisory lock file. Retrying a
        // fresh run is safe; real checkpoint/output files are never overwritten.
        for entry in fs::read_dir(&config.output)? {
            let name = entry?.file_name();
            if name != "run.lock" && name != "progress.ron" {
                return Err(invalid(
                    "new run output must be empty; use resume for an existing run",
                )
                .into());
            }
        }
    }
    fs::create_dir_all(&config.output)?;
    let root = fs::canonicalize(&config.output)?;
    let lock = OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(root.join("run.lock"))?;
    lock.try_lock()
        .map_err(|e| invalid(format!("another trainer owns this run: {e}")))?;
    ensure_folder(&root.join("commands"))?;
    let active = root.join("active");
    let abort = root.join("abort");
    if abort.exists() {
        return Err(invalid("This run was aborted").into());
    }
    let session = stamp().to_string();
    atomic_bytes(&active, session.as_bytes())?;
    // Training runs in a dedicated process. Watch independently of Burn so
    // long device operations and dataset reads cannot delay cancellation.
    thread::scope(|scope| {
        let (stop, stopped) = std::sync::mpsc::channel::<()>();
        let worker_root = root.clone();
        let watcher = scope.spawn(move || {
            let root = worker_root;
            loop {
                let finished = !matches!(
                    stopped.recv_timeout(Duration::from_millis(50)),
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout)
                );
                if fs::read_to_string(&abort).ok().as_ref() == Some(&session) {
                    // Move the owned directory out of the trainer's path first.
                    let trash = root.with_file_name(format!(".turnet-aborted-{session}"));
                    if let Err(e) =
                        fs::rename(&root, &trash).and_then(|_| remove_aborted_run(&trash))
                    {
                        eprintln!("Failed to clean up aborted run {}: {e}", root.display());
                        std::process::exit(1);
                    }
                    std::process::exit(0);
                }
                if finished {
                    break;
                }
                if !root.join("run.lock").exists() {
                    std::process::exit(1);
                }
            }
        });
        let result = train_locked(config, resume, initial_weights, root);
        let _ = fs::remove_file(&active);
        let _ = stop.send(());
        watcher.join().expect("training cancellation watcher");
        result
    })
}

fn restore_training(
    device: &TrainingDevice,
    state: &RunState,
    path: &Path,
) -> Result<(MainModel, Optimizer)> {
    let model = device
        .model()
        .restore_weights(fs::read(path.join("model.bpk"))?)?
        .for_training();
    let optimizer = state
        .config
        .optimizer
        .init()
        .restore(fs::read(path.join("optimizer.bpk"))?)?;
    Ok((model, optimizer))
}

fn train_locked(
    config: TrainingConfig,
    resume: bool,
    initial_weights: Option<PathBuf>,
    root: PathBuf,
) -> Result<()> {
    let _loading = Reporter::new(&root, 0, "loading dataset", 0)?;
    let data = load_dataset(&config.dataset, &config)?;
    if !has_both(&data.train, config.max_horizon()) {
        return Err(invalid("training data requires both classes").into());
    }
    if !has_both(&data.validation, config.max_horizon())
        || !has_both(&data.test, config.max_horizon())
    {
        return Err(invalid(
            "validation and test data each require positive and negative prediction points for balanced evaluation",
        )
        .into());
    }
    let validation_evaluation = crate::training::selection::balanced_bands(
        &data.validation,
        config.max_horizon(),
        0.5,
        config.seed.wrapping_add(1),
    );
    let test_evaluation = crate::training::selection::balanced_bands(
        &data.test,
        config.max_horizon(),
        0.5,
        config.seed.wrapping_add(2),
    );
    let device = config.device()?;
    let (mut state, mut model, mut optimizer) = if resume {
        let (mut state, path) = read_state(&root)?;
        if state.dataset != data.identity {
            return Err(invalid("dataset contents changed since checkpoint").into());
        }
        state.config.output = root.clone();
        // A deliberately restarted finished run gets a new stopping window;
        // interrupted/paused runs retain their existing stopping progress.
        if matches!(
            state.status,
            RunStatus::EarlyStopped | RunStatus::Stopped | RunStatus::Completed
        ) {
            state.stopping.restart_patience(state.epoch);
        }
        state.status = RunStatus::Running;
        let (model, optimizer) = restore_training(&device, &state, &path)?;
        (state, model, optimizer)
    } else {
        let model = if let Some(path) = &initial_weights {
            let model = crate::weights::load_model(path, &device)?;
            model.for_training()
        } else {
            let mut progress = Reporter::new(&root, 0, "normalization", data.train.len())?;
            let mut progress_error = None;
            let model = device
                .model()
                .fit_normalization(data.train.iter().cloned().enumerate().map(|(i, sample)| {
                    if let Err(error) = progress.update(i, "fitting training features") {
                        progress_error = Some(error);
                    }
                    sample
                }))
                .for_training();
            if let Some(error) = progress_error {
                return Err(error.into());
            }
            progress.update(data.train.len(), "normalization complete")?;
            model
        };
        let optimizer = config.optimizer.init();
        let state = RunState {
            schema_version: RUN_STATE_SCHEMA_VERSION,
            shuffle_state: config.seed,
            dataset: data.identity,
            config,
            epoch: 0,
            revision: 0,
            status: RunStatus::Running,
            stopping: StoppingState::default(),
            best_checkpoint: None,
            history: Vec::new(),
            commands: Vec::new(),
            events: Vec::new(),
        };
        atomic_ron(
            &root.join("initial-config.ron"),
            &state.config.stored(&root),
        )?;
        (state, model, optimizer)
    };
    checkpoint(&root, &model, &optimizer, &mut state, false)?;
    loop {
        controls(&root, &model, &mut optimizer, &mut state)?;
        if state.status == RunStatus::Stopped {
            println!(
                "Stopped after epoch {}; resume with this run directory",
                state.epoch
            );
            return Ok(());
        }
        if state.status == RunStatus::Paused {
            thread::sleep(Duration::from_millis(250));
            continue;
        }
        if state.epoch >= state.config.max_epochs {
            state.status = RunStatus::Completed;
            checkpoint(&root, &model, &optimizer, &mut state, false)?;
            break;
        }
        let epoch = state.epoch + 1;
        let used = state.config.clone();
        device.seed(used.seed.wrapping_add(epoch as u64));
        let sampled = crate::training::selection::resample(
            &data.train,
            &used,
            used.seed.wrapping_add(epoch as u64),
        );
        let epoch_samples = crate::training::selection::balanced_bands(
            &sampled,
            used.max_horizon(),
            used.sampling_positive_fraction,
            used.seed.wrapping_add(epoch as u64),
        );
        let mut order = (0..epoch_samples.len()).collect::<Vec<_>>();
        shuffle(&mut order, &mut state.shuffle_state);
        let all_batches = order.len().div_ceil(used.batch_size);
        let total_batches = if used.max_batches_per_epoch == 0 {
            all_batches
        } else {
            all_batches.min(used.max_batches_per_epoch)
        };
        order.truncate(total_batches.saturating_mul(used.batch_size));
        let processed_samples = order.len();
        let epoch_evaluation = order
            .iter()
            .map(|&index| epoch_samples[index].clone())
            .collect::<Vec<_>>();
        let mut online = 0.0;
        let epoch_weights = used.loss.weights(used.effective_positive_fraction());
        let epoch_weights = used
            .configured_weights(epoch_weights)
            .normalized_for(&epoch_evaluation, used.max_horizon());
        let mut progress = Reporter::new(&root, epoch, "training", total_batches)?;
        let measurements = 'work: {
            for (batch_index, indices) in order.chunks(used.batch_size).enumerate() {
                if discard_requested(&root)? {
                    break;
                }
                let batch = indices
                    .iter()
                    .map(|&i| epoch_samples[i].clone())
                    .collect::<Vec<_>>();
                let mut progress_error = None;
                let mut last_stage = String::new();
                let output = turnet::training::compute_update(
                    &model,
                    &batch,
                    &epoch_weights,
                    used.max_horizon(),
                    &mut |stage, completed, total| {
                        let detail = format!(
                            "Batch {}/{} · {stage} {completed}/{total}",
                            batch_index + 1,
                            total_batches
                        );
                        let result = if stage != last_stage {
                            last_stage = stage.into();
                            progress.update_now(batch_index, detail)
                        } else {
                            progress.update(batch_index, detail)
                        };
                        if let Err(error) = result {
                            progress_error = Some(error);
                        }
                    },
                )?;
                if let Some(error) = progress_error {
                    return Err(error.into());
                }
                let sum = output.loss_sum();
                if !sum.is_finite() {
                    return Err(invalid(
                        "nonfinite training loss; last completed checkpoint remains resumable",
                    )
                    .into());
                }
                online += sum;
                progress.update_now(
                    batch_index,
                    format!(
                        "Batch {}/{} · optimizer step",
                        batch_index + 1,
                        total_batches
                    ),
                )?;
                model = optimizer.step(used.learning_rate, model, output);
                progress.update(
                    batch_index + 1,
                    format!("Batch {}/{} complete", batch_index + 1, total_batches),
                )?;
            }
            if discard_requested(&root)? {
                break 'work None;
            }
            let train = match evaluate_phase(
                &root,
                epoch,
                "training evaluation",
                &model,
                &epoch_evaluation,
                &device,
                &used,
            ) {
                Ok(value) => value,
                Err(_) if discard_requested(&root)? => break 'work None,
                Err(error) => return Err(error),
            };
            let validation = match evaluate_phase(
                &root,
                epoch,
                "validation",
                &model,
                &validation_evaluation,
                &device,
                &used,
            ) {
                Ok(value) => value,
                Err(_) if discard_requested(&root)? => break 'work None,
                Err(error) => return Err(error),
            };
            Some((train, validation))
        };
        // Never publish partial metrics or reuse uncommitted optimizer moments.
        if measurements.is_none() || discard_requested(&root)? {
            let (saved, path) = read_state(&root)?;
            (model, optimizer) = restore_training(&device, &saved, &path)?;
            state = saved;
            let _ = fs::remove_file(root.join("progress.ron"));
            continue;
        }
        let (train, validation) = measurements.unwrap();
        let validation = Some(validation);
        let promote = validation.as_ref().is_some_and(|result| {
            state
                .stopping
                .observe(epoch, result.loss, used.early_stopping_min_delta)
        });
        let stop = validation.is_some()
            && state.stopping.should_stop(
                epoch,
                used.early_stopping_patience,
                used.early_stopping_warmup,
            );
        let record = EpochRecord {
            schema_version: EPOCH_RECORD_SCHEMA_VERSION,
            epoch,
            train,
            validation,
            optimization_loss: online / processed_samples as f64,
            learning_rate: used.learning_rate,
            sampling_positive_fraction: used.sampling_positive_fraction,
            loss_fraction: used.loss_fraction,
            effective_positive_fraction: used.effective_positive_fraction(),
            optimizer: used.optimizer,
            loss_function: used.loss.function,
            separation_weight: used.loss.separation_weight,
            distribution_sharpener: used.loss.distribution_sharpener,
            distribution_sharpener_weight: used.loss.distribution_sharpener_weight,
            distribution_positive_fraction: used.loss.distribution_positive_fraction,
        };
        if let Some(validation) = &record.validation {
            println!(
                "Epoch {epoch}/{}: loss(train/valid)={:.6}/{:.6}, 1-loss={:.2}%/{:.2}%, validation threshold accuracy={:.2}%, lr={:.7}, point-positive={:.4}, loss-multiplier={:.4}, effective-positive-loss={:.4}",
                used.max_epochs,
                record.train.loss,
                validation.loss,
                record.train.loss_score() * 100.0,
                validation.loss_score() * 100.0,
                validation.accuracy * 100.0,
                used.learning_rate,
                used.sampling_positive_fraction,
                used.loss_fraction,
                used.effective_positive_fraction(),
            );
        }
        state.epoch = epoch;
        state.history.push(record);
        if stop {
            state.status = RunStatus::EarlyStopped;
        }
        checkpoint(&root, &model, &optimizer, &mut state, promote)?;
        // Commands submitted during the final epoch get a boundary before exit.
        controls(&root, &model, &mut optimizer, &mut state)?;
        if state.status == RunStatus::EarlyStopped {
            break;
        }
    }
    let best = state
        .best_checkpoint
        .as_ref()
        .ok_or_else(|| invalid("no completed validation checkpoint"))?;
    let best_model = device
        .model()
        .restore_weights(fs::read(
            root.join("checkpoints").join(best).join("model.bpk"),
        )?)?
        .for_inference();
    crate::weights::save_model(&best_model, &root)?;
    let test = evaluate_phase(
        &root,
        state.epoch,
        "test evaluation",
        &best_model,
        &test_evaluation,
        &device,
        &state.config,
    )?;
    #[derive(Serialize)]
    struct Results<'a> {
        schema_version: u32,
        best_epoch: Option<usize>,
        config: &'a TrainingConfig,
        epochs: &'a [EpochRecord],
        test: &'a Evaluation,
        dataset: &'a DatasetIdentity,
    }
    atomic_ron(&root.join("test.ron"), &test)?;
    atomic_ron(
        &root.join("training-results.ron"),
        &Results {
            schema_version: TRAINING_RESULT_SCHEMA_VERSION,
            best_epoch: state.stopping.best_epoch,
            config: &state.config.stored(&root),
            epochs: &state.history,
            test: &test,
            dataset: &state.dataset,
        },
    )?;
    Reporter::new(&root, state.epoch, "complete", 1)?
        .update(1, "training and final test complete")?;
    println!(
        "Finished at epoch {}; best epoch {:?}. Weights: {}",
        state.epoch,
        state.stopping.best_epoch,
        root.join("model.bpk").display()
    );
    Ok(())
}
fn evaluate_phase(
    root: &Path,
    epoch: usize,
    phase: &str,
    model: &MainModel,
    samples: &[SelectedSequence],
    device: &TrainingDevice,
    config: &TrainingConfig,
) -> Result<Evaluation> {
    let mut progress = Reporter::new(root, epoch, phase, samples.len())?;
    let mut checked = std::time::Instant::now();
    Ok(evaluate_with_progress(
        model,
        samples,
        device,
        config.classification_threshold,
        &config.reference(),
        config.max_horizon(),
        &mut |completed, total, reading, readings| {
            if phase != "test evaluation" && checked.elapsed() >= Duration::from_millis(100) {
                checked = std::time::Instant::now();
                if discard_requested(root)? {
                    return Err(io::Error::new(io::ErrorKind::Interrupted, "Discard epoch"));
                }
            }
            let detail = if readings == 0 {
                format!("{completed}/{total} sequences complete")
            } else {
                format!(
                    "Sequence {}/{} · reading {reading}/{readings}",
                    completed + 1,
                    total
                )
            };
            progress.update(completed, detail)
        },
    )?)
}

/// Evaluate committed weights on a named split and create a fresh RON report without training.
#[cfg(test)]
pub fn evaluate_saved(run: &Path, split: &str, output: &Path) -> Result<()> {
    let (state, _) = read_state(run)?;
    let data = load_dataset(&state.config.dataset, &state.config)?;
    if data.identity != state.dataset {
        return Err(invalid("dataset changed since checkpoint").into());
    }
    let source_samples = match split {
        "train" => &data.train,
        "validation" => &data.validation,
        "test" => &data.test,
        _ => return Err(invalid("split must be train, validation or test").into()),
    };
    if !has_both(source_samples, state.config.max_horizon()) {
        return Err(invalid("selected split requires both classes for balanced evaluation").into());
    }
    let samples = crate::training::selection::balanced_bands(
        source_samples,
        state.config.max_horizon(),
        0.5,
        state.config.seed,
    );
    let device = state.config.device()?;
    let best = state
        .best_checkpoint
        .ok_or_else(|| invalid("no best checkpoint"))?;
    let model = device
        .model()
        .restore_weights(fs::read(
            run.join("checkpoints").join(best).join("model.bpk"),
        )?)?
        .for_inference();
    let report = super::evaluate(
        &model,
        &samples,
        &device,
        state.config.classification_threshold,
        &state.config.reference(),
        state.config.max_horizon(),
    )?;
    let mut file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(output)?;
    std::io::Write::write_all(
        &mut file,
        ron::ser::to_string_pretty(&report, Default::default())?.as_bytes(),
    )?;
    Ok(())
}

#[cfg(all(test, feature = "flex-backend"))]
mod test {
    use super::{
        ControlAction, ControlCommand, ControlUpdate, DatasetIdentity, OptimizerKind, PathBuf,
        RUN_STATE_SCHEMA_VERSION, RunState, RunStatus, StoppingState,
        TRAINING_CONFIG_SCHEMA_VERSION, TrainingConfig, TrainingDevice, apply_update, checkpoint,
        controls, fs, read_state, resolve_destination, shuffle, stamp, submit_control,
    };
    use std::env;
    use std::process;
    #[test]
    fn default_horizons_are_ten_twenty_and_thirty_seconds() {
        assert_eq!(
            TrainingConfig::default().horizon_boundaries_seconds,
            vec![10, 20, 30]
        );
        assert_eq!(TrainingConfig::default().context_seconds, 5.0);
    }

    fn config() -> TrainingConfig {
        TrainingConfig {
            dataset: "/tmp/fixture-dataset".into(),
            output: "/tmp/fixture-run".into(),
            horizon_boundaries_seconds: vec![10, 11],
            ..TrainingConfig::default()
        }
    }
    #[test]
    fn horizon_configuration_rejects_ambiguous_bands_and_invalid_weights() {
        let mut c = config();
        for boundaries in [vec![], vec![5], vec![0, 10], vec![10, 5], vec![5, 5]] {
            c.horizon_boundaries_seconds = boundaries;
            assert!(c.validate().is_err());
        }
        c.horizon_boundaries_seconds = vec![5, 10, 20];
        for multipliers in [
            vec![1.0],
            vec![0.0, 0.0],
            vec![-1.0, 1.0],
            vec![1.0, f32::NAN],
        ] {
            c.horizon_loss_multipliers = multipliers;
            assert!(c.validate().is_err());
        }
        c.horizon_loss_multipliers = vec![];
        assert!(c.validate().is_ok());
        assert_eq!(c.band_multiplier(0), 1.0);
        c.horizon_loss_multipliers = vec![1.0, 3.0];
        assert!(c.validate().is_ok());
        c.minimum_warning_lead_seconds = 6.0;
        assert!(c.validate().is_err());
    }
    #[test]
    fn training_configuration_serialization_rejects_future_versions() {
        let mut future = config();
        future.schema_version += 1;
        assert!(
            future
                .validate()
                .unwrap_err()
                .to_string()
                .contains("schema version")
        );

        let root = directory();
        fs::create_dir(root.join("dataset")).unwrap();
        let mut saved_config = config();
        saved_config.dataset = root.join("dataset");
        saved_config.output = root.join("run");
        let path = root.join("training.ron");
        saved_config.save(&path).unwrap();
        let saved: TrainingConfig = ron::de::from_bytes(&fs::read(&path).unwrap()).unwrap();
        assert_eq!(saved.schema_version, TRAINING_CONFIG_SCHEMA_VERSION);
        assert_eq!(
            TrainingConfig::load(&path).unwrap().schema_version,
            TRAINING_CONFIG_SCHEMA_VERSION
        );
        let mut updated = saved;
        updated.schema_version += 1;
        fs::write(&path, ron::to_string(&updated).unwrap()).unwrap();
        assert!(TrainingConfig::load(&path).is_err());
        fs::remove_dir_all(root).unwrap();
    }
    fn directory() -> PathBuf {
        let path =
            env::temp_dir().join(format!("turnet-control-test-{}-{}", process::id(), stamp()));
        fs::create_dir(&path).unwrap();
        path
    }
    fn state(config: TrainingConfig) -> RunState {
        RunState {
            schema_version: RUN_STATE_SCHEMA_VERSION,
            config,
            dataset: DatasetIdentity {
                fingerprint: "fixture".into(),
            },
            epoch: 0,
            revision: 0,
            status: RunStatus::Running,
            stopping: StoppingState::default(),
            shuffle_state: 42,
            best_checkpoint: None,
            history: vec![],
            commands: vec![],
            events: vec![],
        }
    }

    #[test]
    fn backend_settings_validate_without_initializing_gpu_hardware() {
        let mut value = config();
        value.backend = "rocm".into();
        value.rocm_device = 2;
        assert_eq!(value.validate().is_ok(), cfg!(feature = "rocm-backend"));
        value.backend = "unavailable-backend".into();
        assert!(
            value
                .validate()
                .unwrap_err()
                .to_string()
                .contains("not compiled")
        );
    }

    #[test]
    fn sampling_fraction_and_loss_multiplier_are_validated_independently() {
        let mut value = config();
        value.sampling_positive_fraction = 0.4;
        value.loss_fraction = 1.5;
        assert!(value.validate().is_ok());
        assert!((value.effective_positive_fraction() - 0.6).abs() < 1e-6);
        value.loss_fraction = 3.0;
        assert!(value.validate().is_err());
        value.loss_fraction = 1.0;
        value.prediction_points_per_sequence = 0;
        assert!(value.validate().is_err());
        value.prediction_points_per_sequence = 64;
        value.sampling_positive_fraction = 0.0;
        assert!(value.validate().is_err());
    }

    #[test]
    fn manual_updates_validate_transactionally_without_automatic_adjustment() {
        let original = config();
        let changed = apply_update(
            &original,
            &ControlUpdate {
                learning_rate: Some(0.002),
                sampling_positive_fraction: Some(0.7),
                optimizer: Some(OptimizerKind::Sgd),
                max_epochs: Some(200),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(changed.learning_rate, 0.002);
        assert_eq!(changed.sampling_positive_fraction, 0.7);
        assert_eq!(changed.optimizer, OptimizerKind::Sgd);
        assert_eq!(original.learning_rate, 0.001);
        assert!(
            apply_update(
                &changed,
                &ControlUpdate {
                    learning_rate: Some(-1.0),
                    ..Default::default()
                }
            )
            .is_err()
        );
        assert!(
            apply_update(
                &changed,
                &ControlUpdate {
                    sampling_positive_fraction: Some(1.1),
                    ..Default::default()
                }
            )
            .is_err()
        );
        assert_eq!(changed.learning_rate, 0.002);
    }
    #[test]
    fn controls_checkpoint_before_acknowledgement_and_deduplicate_replays() {
        let root = directory();
        let device = TrainingDevice::new("flex", 0, 0).unwrap();
        let model = device.model().for_training();
        let mut optimizer = OptimizerKind::Adam.init();
        let mut state = state(config());
        checkpoint(&root, &model, &optimizer, &mut state, false).unwrap();
        let queue = |id: &str, action, update| {
            submit_control(
                &root,
                &ControlCommand {
                    id: id.into(),
                    action,
                    update,
                },
            )
            .unwrap()
        };
        queue(
            "bad",
            ControlAction::Update,
            Some(ControlUpdate {
                sampling_positive_fraction: Some(1.8),
                ..Default::default()
            }),
        );
        controls(&root, &model, &mut optimizer, &mut state).unwrap();
        assert_eq!(state.config.sampling_positive_fraction, 0.5);
        let response: super::ControlResponse =
            ron::de::from_bytes(&fs::read(root.join("responses/bad.ron")).unwrap()).unwrap();
        assert!(!response.accepted);
        queue(
            "manual",
            ControlAction::Update,
            Some(ControlUpdate {
                sampling_positive_fraction: Some(0.7),
                learning_rate: Some(0.002),
                optimizer: Some(OptimizerKind::Sgd),
                ..Default::default()
            }),
        );
        controls(&root, &model, &mut optimizer, &mut state).unwrap();
        let (restored, path) = read_state(&root).unwrap();
        assert_eq!(restored.config.sampling_positive_fraction, 0.7);
        assert!(path.join("optimizer.bpk").is_file());
        queue("pause", ControlAction::Pause, None);
        controls(&root, &model, &mut optimizer, &mut state).unwrap();
        assert_eq!(read_state(&root).unwrap().0.status, RunStatus::Paused);
        queue("resume", ControlAction::Resume, None);
        controls(&root, &model, &mut optimizer, &mut state).unwrap();
        let revision = state.revision;
        queue("pause", ControlAction::Pause, None);
        controls(&root, &model, &mut optimizer, &mut state).unwrap();
        assert_eq!(state.status, RunStatus::Running);
        assert_eq!(state.revision, revision);
        queue("stop", ControlAction::Stop, None);
        controls(&root, &model, &mut optimizer, &mut state).unwrap();
        assert_eq!(read_state(&root).unwrap().0.status, RunStatus::Stopped);
        fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn checkpoint_rotation_retains_the_best_and_last_generations() {
        let root = directory();
        let device = TrainingDevice::new("flex", 0, 0).unwrap();
        let model = device.model();
        let optimizer = OptimizerKind::Adam.init();
        let mut state = state(config());
        state.epoch = 1;
        state.stopping.observe(1, 0.2, 0.0);
        checkpoint(&root, &model, &optimizer, &mut state, true).unwrap();
        let best = state.best_checkpoint.clone().unwrap();
        let (restored, _) = read_state(&root).unwrap();
        assert_eq!(restored.schema_version, RUN_STATE_SCHEMA_VERSION);
        assert_eq!(
            restored.config.schema_version,
            TRAINING_CONFIG_SCHEMA_VERSION
        );
        state.epoch = 2;
        state.stopping.observe(2, 0.4, 0.0);
        checkpoint(&root, &model, &optimizer, &mut state, false).unwrap();
        state.epoch = 3;
        checkpoint(&root, &model, &optimizer, &mut state, false).unwrap();
        assert!(root.join("checkpoints").join(best).is_dir());
        assert_eq!(read_state(&root).unwrap().0.epoch, 3);
        assert_eq!(fs::read_dir(root.join("checkpoints")).unwrap().count(), 2);
        fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn shuffle_state_roundtrips_and_output_resolution_handles_parent_components() {
        let mut rng = 42;
        let mut first = (0..50).collect::<Vec<_>>();
        shuffle(&mut first, &mut rng);
        let saved = rng;
        let mut expected = (0..50).collect::<Vec<_>>();
        shuffle(&mut expected, &mut rng);
        let mut actual = (0..50).collect::<Vec<_>>();
        let mut restored = saved;
        shuffle(&mut actual, &mut restored);
        assert_eq!(actual, expected);
        let root = directory();
        assert_eq!(
            resolve_destination(&root.join("missing/../output")).unwrap(),
            root.join("output")
        );
        fs::remove_dir_all(root).unwrap();
    }
}
