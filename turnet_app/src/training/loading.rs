//! Load compiled sequences and select prediction points for the run's horizons.
use super::{
    SelectedSequence, TrainingConfig, compiled, dataset::DatasetSplit, selection::select_bands,
};
use serde::{Deserialize, Serialize};
use std::{io, path::Path};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
/// Fingerprint of the compiled sequences and split assignments.
pub struct DatasetIdentity {
    /// Sixteen hexadecimal digits of length-framed, ordered split bytes hashed with FNV-1a64.
    pub fingerprint: String,
}

pub(super) struct Dataset {
    pub train: Vec<SelectedSequence>,
    pub validation: Vec<SelectedSequence>,
    pub test: Vec<SelectedSequence>,
    pub identity: DatasetIdentity,
}
fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}
pub(super) fn load_dataset(root: &Path, config: &TrainingConfig) -> io::Result<Dataset> {
    config.validate()?;
    let mut splits: [Vec<SelectedSequence>; 3] = std::array::from_fn(|_| Vec::new());
    let fingerprint = compiled::read(root, |split, seed, sequence| {
        let index = match split {
            DatasetSplit::Train => 0,
            DatasetSplit::Validation => 1,
            DatasetSplit::Test => 2,
        };
        splits[index].extend(select_bands(
            std::sync::Arc::new(sequence),
            config,
            config.seed.wrapping_add(seed),
        ));
    })?;
    for (index, split) in splits.iter().enumerate() {
        if split.is_empty() {
            return Err(invalid(format!(
                "dataset split {} is empty",
                ["train", "validation", "test"][index]
            )));
        }
        for band in 0..config.band_count() {
            if !split.iter().any(|sample| sample.horizon_band == band) {
                return Err(invalid(format!(
                    "dataset split {} has no eligible prediction in horizon band {band}",
                    ["train", "validation", "test"][index]
                )));
            }
        }
    }
    Ok(Dataset {
        train: std::mem::take(&mut splits[0]),
        validation: std::mem::take(&mut splits[1]),
        test: std::mem::take(&mut splits[2]),
        identity: DatasetIdentity {
            fingerprint: format!("{fingerprint:016x}"),
        },
    })
}
#[cfg(test)]
mod test {
    use super::load_dataset;
    use crate::training::TrainingConfig;
    use crate::training::TrainingSequence;
    use std::env;
    use std::process;
    use std::time;
    use std::{fs, path::PathBuf};
    use turnet::Reading;
    use unyk::linalg::{QuatF64, Vec3f64};
    fn fixture() -> PathBuf {
        let root = env::temp_dir().join(format!(
            "turnet-dataset-test-{}-{}",
            process::id(),
            time::SystemTime::now()
                .duration_since(time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&root).unwrap();
        for (number, split) in ["train", "validation", "test"].iter().enumerate() {
            let sample = TrainingSequence {
                readings: [0.0, 1.0, 5.0, 15.0, 30.0, 60.0]
                    .map(|time| Reading {
                        pressures: [100.0 + number as f32; 4],
                        position: Vec3f64::new(time, 0.0, 0.0),
                        orientation: QuatF64::IDENTITY,
                        timestamp: turnet::timestamp(time),
                    })
                    .into(),
                events: Some(
                    vec![turnet::timestamp(5.0)..turnet::timestamp(6.0)].into_boxed_slice(),
                ),
            };
            let row = ron::to_string(&sample).unwrap();
            fs::write(
                root.join(format!("sequences-{split}.ronl")),
                format!("{}\n", row),
            )
            .unwrap();
        }
        root
    }

    fn compile(root: &PathBuf) -> PathBuf {
        let out = root.join("compiled");
        super::compiled::import(root, &out, |_| {}).unwrap();
        out
    }
    fn config(root: &PathBuf, horizon: f64) -> TrainingConfig {
        TrainingConfig {
            dataset: root.clone(),
            output: root.join("run"),
            horizon_boundaries_seconds: vec![horizon as u32, horizon as u32 + 1],
            minimum_warning_lead_seconds: 0.0,
            context_seconds: 0.0,
            ..Default::default()
        }
    }
    #[test]
    fn horizons_are_dynamic_and_identity_only_tracks_split_contents() {
        let root = fixture();
        let compiled = compile(&root);
        let before = load_dataset(&compiled, &config(&root, 10.0)).unwrap();
        let other = load_dataset(&compiled, &config(&root, 40.0)).unwrap();
        assert_eq!(before.identity, other.identity);
        assert_ne!(
            before.train[0].prediction_indices,
            other.train[0].prediction_indices
        );
        let path = root.join("sequences-test.ronl");
        let mut bytes = fs::read(&path).unwrap();
        bytes.push(b'\n');
        fs::write(&path, bytes).unwrap();
        assert_eq!(
            load_dataset(&compiled, &config(&root, 10.0))
                .unwrap()
                .identity,
            before.identity
        );
        fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn stored_prediction_indices_are_rejected_and_inputs_are_immutable() {
        let root = fixture();
        let path = root.join("sequences-train.ronl");
        let before = fs::read(&path).unwrap();
        let data = load_dataset(&compile(&root), &config(&root, 10.0)).unwrap();
        assert!(data.train[0].data.is_valid());
        assert_eq!(fs::read(&path).unwrap(), before);
        let row = String::from_utf8(before)
            .unwrap()
            .replacen('(', "(test_points:[1],", 1);
        fs::write(path, row).unwrap();
        assert!(super::compiled::import(&root, &root.join("invalid"), |_| {}).is_err());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn mixed_jsonl_splits_and_invalid_rows() {
        let root = fixture();
        let ron = root.join("sequences-train.ronl");
        let json = ron.with_extension("jsonl");
        let sequence: TrainingSequence = ron::from_str(&fs::read_to_string(&ron).unwrap()).unwrap();
        let row = serde_json::to_string(&sequence).unwrap();
        fs::write(&json, format!("\n{row}\r\n")).unwrap();
        assert!(super::compiled::import(&root, &root.join("invalid"), |_| {}).is_err());
        fs::remove_file(ron).unwrap();
        let compiled = compile(&root);
        assert!(crate::dataset::is_dataset(&compiled));
        assert_eq!(crate::dataset::datasource_info(&json).unwrap().1, 1);
        let data = load_dataset(&compiled, &config(&root, 10.)).unwrap();
        assert_eq!(data.train[0].data.events, sequence.events);
        fs::write(&json, format!("{row}\n\nbad")).unwrap();
        assert!(
            crate::dataset::datasource_info(&json)
                .unwrap_err()
                .to_string()
                .contains("jsonl:3")
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn file_datasource_allocations_load_validated_sequence_ranges() {
        let root = fixture();
        let source = root.join("source.ronl");
        let mut rows = Vec::new();
        for split in ["train", "validation", "test"] {
            let contents =
                fs::read_to_string(root.join(format!("sequences-{split}.ronl"))).unwrap();
            rows.push(contents);
        }
        fs::write(&source, rows.concat()).unwrap();

        assert!(crate::dataset::is_datasource(&source));
        let invalid_source = root.join("invalid.ronl");
        fs::write(&invalid_source, "{\"not\":\"a sequence\"}\n").unwrap();
        assert!(!crate::dataset::is_datasource(&invalid_source));
        let allocations: Vec<_> = [
            (crate::dataset::DatasetSplit::Train, 0, 1),
            (crate::dataset::DatasetSplit::Validation, 1, 2),
            (crate::dataset::DatasetSplit::Test, 2, 3),
        ]
        .into_iter()
        .map(|(split, start, end)| crate::dataset::DatasetAllocation {
            datasource: source.clone(),
            split,
            start: Some(start),
            end: Some(end),
        })
        .collect();
        use crate::data_job::{Completion, DataJob, Request, Sources};
        let job = DataJob::start(Request::Import(vec![source.clone()]), Sources::new()).unwrap();
        let Completion::Imported { mut files, .. } = job.finish().unwrap() else {
            panic!("expected imported source")
        };
        let (_, file, info) = files.pop().unwrap();
        assert_eq!(info.count, 3);
        let sources = Sources::from([(file, info)]);
        let out = root.join("saved");
        let save = |path: PathBuf| {
            DataJob::start(Request::Save(path, allocations.clone()), sources.clone())
                .unwrap()
                .finish()
        };
        assert!(matches!(save(out.clone()), Ok(Completion::Saved(..))));
        assert!(load_dataset(&out, &config(&out, 10.0)).is_ok());

        // A changed file must invalidate the count cached by import.
        fs::write(&source, &rows[0]).unwrap();
        let invalid = root.join("invalid");
        assert!(save(invalid.clone()).is_err());
        assert!(!invalid.exists());
        fs::remove_dir_all(root).unwrap();
    }
    #[cfg(feature = "flex-backend")]
    #[test]
    fn train_reload_evaluate_and_fine_tune() -> Result<(), Box<dyn std::error::Error>> {
        use crate::training::{evaluate_saved, load_model, train_turbulence};
        let data = fixture();
        let mut config = config(&compile(&data), 10.);
        config.max_epochs = 1;
        config.output = data.with_extension("run");
        train_turbulence(&config)?;
        let run = config.output.clone();
        crate::training::resume_training(&run)?;
        load_model(&run, &config.device()?)?;
        evaluate_saved(&run, "test", &run.join("recheck.ron"))?;
        let evaluation: crate::training::Evaluation =
            ron::de::from_bytes(&fs::read(run.join("recheck.ron"))?)?;
        assert!(evaluation.loss.is_finite());
        let mut monitor = crate::workspace::Monitor::default();
        monitor.refresh(&run);
        assert_eq!(monitor.snapshot.unwrap().history.len(), 1);
        let report = run.join("report");
        crate::plots::export(&run, &report)?;
        let svg = fs::read_to_string(report.join("charts.svg"))?;
        assert!(svg.contains("<svg") && !svg.contains("NaN"));
        config.output = data.with_extension("tuned");
        config.initial_weights = Some(run.clone());
        train_turbulence(&config)?;
        assert!(config.output.join("model.bpk").is_file());
        fs::remove_dir_all(config.output)?;
        fs::remove_dir_all(run)?;
        fs::remove_dir_all(data)?;
        Ok(())
    }
}

#[cfg(test)]
mod dataset_tests {
    use crate::dataset::build_datasource;
    use crate::training::{TrainingConfig, loading::load_dataset};
    use std::fs;
    use std::{env, process, time};
    #[test]
    fn reusable_sequences_retain_future_observations_and_event_intervals() {
        use unyk::time::sec::IntoSeconds as _;
        let root = env::temp_dir().join(format!(
            "turnet-builder-{}-{}",
            process::id(),
            time::SystemTime::now()
                .duration_since(time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&root).unwrap();
        let mut runs = Vec::new();
        for split in ["train", "validation", "test"] {
            let path = root.join(format!("{split}.ron"));
            let readings = (0..=120)
                .map(|t| turnet::Reading {
                    pressures: [100.; 4],
                    position: unyk::linalg::Vec3f64::new(t as f64, 0., 0.),
                    orientation: unyk::linalg::QuatF64::IDENTITY,
                    timestamp: turnet::timestamp(t as f64),
                })
                .collect::<Vec<_>>();
            fs::write(&path,format!("(readings:{},events:[(start:60.0,end:65.0)],discard_before_s:0.0,observed_until_s:120.0)",ron::to_string(&readings).unwrap())).unwrap();
            runs.push(format!("(id:{split:?},parent:{split:?},path:{path:?})"));
        }
        let index = root.join("index.ron");
        fs::write(
            &index,
            format!(
                "(runs:[{}],window_seconds:120.0,context_seconds:1.0,stride_seconds:120.0)",
                runs.join(",")
            ),
        )
        .unwrap();
        let output = root.join("dataset");
        build_datasource(&index, &output).unwrap();
        assert!(!output.join("manifest.ron").exists());
        let sequences =
            crate::dataset::read_datasource_sequences(&output.join("sequences.ronl")).unwrap();
        assert_eq!(sequences.len(), 3);
        assert_eq!(sequences[0].readings.len(), 121);
        let json = root.join("json");
        let source = fs::read_to_string(&index).unwrap();
        fs::write(&index, source.replacen("(runs:", "(format:jsonl,runs:", 1)).unwrap();
        build_datasource(&index, &json).unwrap();
        assert!(json.join("sequences.jsonl").is_file());
        assert_eq!(crate::dataset::datasource_info(&json).unwrap().1, 3);
        for source in [output, json] {
            use crate::dataset::{DatasetAllocation, DatasetSplit::*};
            let rows: Vec<_> = [Train, Validation, Test]
                .into_iter()
                .enumerate()
                .map(|(i, split)| DatasetAllocation {
                    datasource: source.clone(),
                    split,
                    start: Some(i),
                    end: Some(i + 1),
                })
                .collect();
            let output = source.join("compiled");
            super::compiled::compile(&output, &rows, false, |_| {}).unwrap();
            for horizon in [10.0, 20.0, 40.0] {
                let config = TrainingConfig {
                    dataset: output.clone(),
                    output: root.join("run"),
                    horizon_boundaries_seconds: vec![horizon as u32, horizon as u32 + 1],
                    ..Default::default()
                };
                let data = load_dataset(&output, &config).unwrap();
                assert_eq!(data.train[0].events().len(), 1);
                assert!(data.train[0].prediction_indices.iter().all(|&i| {
                    data.train[0].readings[i].timestamp.into_secs().inner() + horizon <= 120.0
                }));
            }
        }
        fs::remove_dir_all(root).unwrap();
    }
}
