//! The owning window keeps each worker alive through its stdin pipe.
use crate::{Result, storage, training::*, workspace::stamp};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
};
use turnet::{Reading, timestamp};
use unyk::linalg::{QuatF64, Vec3f64};

#[derive(Serialize, Deserialize)]
pub enum Task {
    Train(TrainingConfig),
    Resume(PathBuf),
    Demo { data: PathBuf, run: PathBuf },
}
impl Task {
    pub fn map_paths(&mut self, base: &Path, storing: bool) {
        let transform = |path: &Path| {
            if storing {
                storage::stored_path(base, path)
            } else {
                storage::resolved_path(base, path)
            }
        };
        match self {
            Self::Train(config) => {
                if storing {
                    *config = config.stored(base);
                } else {
                    config.resolve_paths(base);
                }
            }
            Self::Resume(path) => *path = transform(path),
            Self::Demo { data, run } => {
                *data = transform(data);
                *run = transform(run);
            }
        }
    }
    pub fn execute(self) -> Result<()> {
        match self {
            Self::Train(c) => train_turbulence(&c),
            Self::Resume(dir) => resume_training(&dir),
            Self::Demo { data, run } => {
                let c = demo(&data, run)?;
                train_turbulence(&c)
            }
        }
    }
}
/// The OS closes the pipe even if the desktop process crashes.
pub fn watch_parent() -> std::io::Result<()> {
    std::thread::Builder::new()
        .name("turnet-parent".into())
        .spawn(|| {
            let _ = std::io::copy(&mut std::io::stdin().lock(), &mut std::io::sink());
            std::process::exit(0);
        })?;
    Ok(())
}

pub struct Job {
    pub process: Child,
    pub output: PathBuf,
    pub training: bool,
    pub inputs: Vec<PathBuf>,
}
impl Job {
    pub fn launch(dir: &Path, task: Task, output: PathBuf) -> Result<Self> {
        let training = matches!(task, Task::Train(_) | Task::Demo { .. } | Task::Resume(_));
        let inputs = match &task {
            Task::Train(c) => std::iter::once(c.dataset.clone())
                .chain(c.initial_weights.clone())
                .collect(),
            Task::Resume(_) => Vec::new(),
            Task::Demo { data, .. } => vec![data.clone()],
        };
        let request = dir.join("jobs").join(format!("{}.ron", stamp()));
        let mut task = task;
        task.map_paths(request.parent().unwrap(), true);
        storage::atomic_ron(&request, &task)?;
        let process = Command::new(std::env::current_exe()?)
            .arg("--worker")
            .arg(request)
            .stdin(Stdio::piped())
            .spawn()?;
        Ok(Self {
            process,
            output,
            training,
            inputs,
        })
    }
}
/// A tiny deterministic workload for trying the monitor. Each split has distinct sensor traces.
pub fn demo(data: &Path, run: PathBuf) -> Result<TrainingConfig> {
    let temp = tempfile::tempdir()?;
    for (i, split) in ["train", "validation", "test"].iter().enumerate() {
        let mut file = fs::File::create_new(temp.path().join(format!("sequences-{split}.ronl")))?;
        for j in 0..4 {
            let onset = (12 + j * 3 + i) as f64;
            let readings = (0..36)
                .map(|t| {
                    let t = t as f64;
                    let pulse = (-(t - onset + 3.).powi(2) / 14.).exp();
                    let p = 100000. + (t * 1.8 + i as f64 + j as f64).sin() * 6.;
                    Reading {
                        timestamp: timestamp(t),
                        orientation: QuatF64::IDENTITY,
                        position: Vec3f64::new(t * 42., 0., 0.),
                        pressures: std::array::from_fn(|k| {
                            (p + 40. * (k + 1) as f64 * pulse) as f32
                        }),
                    }
                })
                .collect();
            let sample = TrainingSequence {
                readings,
                events: Some(Box::new([timestamp(onset)..timestamp(onset + 2.)])),
            };
            writeln!(file, "{}", ron::to_string(&sample)?)?;
        }
    }
    compiled::import(temp.path(), data, |_| {})?;
    Ok(TrainingConfig {
        dataset: data.to_owned(),
        output: run,
        max_epochs: 24,
        batch_size: 8,
        context_seconds: 2.,
        minimum_warning_lead_seconds: 1.,
        horizon_boundaries_seconds: vec![2, 5, 8],
        learning_rate: 0.003,
        early_stopping_patience: None,
        ..Default::default()
    })
}
