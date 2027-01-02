//! Small live phase snapshots and throttled process output.
//!
//! Progress can be replaced frequently without committing optimizer/checkpoint
//! state. ETA is derived from completed units in this phase and remains unknown
//! until some work has completed; it is not a whole-run forecast.

//! Small live snapshots, separate from durable epoch checkpoints.
/// Current version of the replaceable live progress snapshot format.
pub const TRAINING_PROGRESS_SCHEMA_VERSION: u32 = 1;

use crate::storage::atomic_ron;
use serde::{Deserialize, Serialize};
use std::{
    io,
    path::{Path, PathBuf},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Replaceable live phase telemetry; committed epoch results are stored separately.
pub struct TrainingProgress {
    pub schema_version: u32,
    /// Epoch index associated with this observation or committed record.
    pub epoch: usize,
    /// Current phase label, such as training or validation.
    pub phase: String,
    /// Completed work units within the current phase.
    pub completed: usize,
    /// Planned work units within the current phase.
    pub total: usize,
    /// Human-readable substage or batch progress detail.
    pub detail: String,
    /// Elapsed wall-clock seconds since this phase reporter started.
    pub elapsed_seconds: f64,
    /// UTC Unix timestamp of the latest telemetry publication, in seconds.
    pub updated_unix_seconds: f64,
    /// Estimate for this phase only, from completed work units.
    pub remaining_seconds: Option<f64>,
}

pub(crate) struct Reporter {
    path: PathBuf,
    started: Instant,
    published: Instant,
    logged: Instant,
    value: TrainingProgress,
}

impl Reporter {
    pub fn new(root: &Path, epoch: usize, phase: &str, total: usize) -> io::Result<Self> {
        let now = Instant::now();
        let mut reporter = Self {
            path: root.join("progress.ron"),
            started: now,
            published: now,
            logged: now,
            value: TrainingProgress {
                schema_version: TRAINING_PROGRESS_SCHEMA_VERSION,
                epoch,
                phase: phase.into(),
                completed: 0,
                total,
                detail: String::new(),
                elapsed_seconds: 0.0,
                updated_unix_seconds: 0.0,
                remaining_seconds: None,
            },
        };
        reporter.publish()?;
        println!("Epoch {epoch}: {phase} · 0/{total}");
        Ok(reporter)
    }
    pub fn update(&mut self, completed: usize, detail: impl Into<String>) -> io::Result<()> {
        self.value.completed = completed.min(self.value.total);
        self.value.detail = detail.into();
        let finished = completed >= self.value.total && self.value.total > 0;
        if finished || self.published.elapsed() >= Duration::from_millis(500) {
            self.publish()?;
        }
        if finished || self.logged.elapsed() >= Duration::from_secs(1) {
            println!(
                "Epoch {}: {} · {}/{} · {} · elapsed {:.0}s",
                self.value.epoch,
                self.value.phase,
                self.value.completed,
                self.value.total,
                self.value.detail,
                self.started.elapsed().as_secs_f64()
            );
            self.logged = Instant::now();
        }
        Ok(())
    }
    pub fn update_now(&mut self, completed: usize, detail: impl Into<String>) -> io::Result<()> {
        self.update(completed, detail)?;
        self.publish()
    }
    fn publish(&mut self) -> io::Result<()> {
        self.value.elapsed_seconds = self.started.elapsed().as_secs_f64();
        self.value.updated_unix_seconds = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs_f64();
        self.value.remaining_seconds = (self.value.completed > 0).then(|| {
            self.value.elapsed_seconds * (self.value.total - self.value.completed) as f64
                / self.value.completed as f64
        });
        atomic_ron(&self.path, &self.value).map_err(|e| io::Error::other(e.to_string()))?;
        self.published = Instant::now();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{Reporter, TRAINING_PROGRESS_SCHEMA_VERSION, TrainingProgress};
    use std::{
        env, fs, process,
        time::{SystemTime, UNIX_EPOCH},
    };
    #[test]
    fn snapshots_start_without_an_eta_and_finish_with_zero_remaining() {
        let root = env::temp_dir().join(format!(
            "turnet-progress-{}-{}",
            process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&root).unwrap();
        let mut reporter = Reporter::new(&root, 3, "training", 2).unwrap();
        let read = || {
            ron::de::from_bytes::<TrainingProgress>(&fs::read(root.join("progress.ron")).unwrap())
                .unwrap()
        };
        assert!(read().remaining_seconds.is_none());
        assert_eq!(
            read().schema_version,
            TRAINING_PROGRESS_SCHEMA_VERSION,
            "new telemetry carries the current schema marker"
        );
        reporter.update(2, "completed").unwrap();
        let value = read();
        assert_eq!(value.epoch, 3);
        assert_eq!(value.completed, value.total);
        assert_eq!(value.remaining_seconds, Some(0.0));
        fs::remove_dir_all(root).unwrap();
    }
}
