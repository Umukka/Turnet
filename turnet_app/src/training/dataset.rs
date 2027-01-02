//! Dataset shape and event-onset labels independent of optimizer choices.
//!
//! A missing event list means no recorded events, not an unknown label to mask out.
//! The trainer chooses horizons and excludes active/too-late anchors separately;
//! raw sequences never cache run-specific prediction indices.

use serde::{Deserialize, Serialize};
use std::{
    collections::HashSet,
    error::Error,
    fs::{self, File},
    io::{self, BufRead, BufReader, Write},
    ops::Range,
    path::{Path, PathBuf},
};
use turnet::{MIN_READING_HISTORY, Reading, training::TrainingSequence};
use unyk::time::sec::IntoSeconds;

/// Half-open sequence range assigned to one split. Omitted bounds mean start/end.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DatasetAllocation {
    pub datasource: std::path::PathBuf,
    pub split: DatasetSplit,
    #[serde(default)]
    pub start: Option<usize>,
    #[serde(default)]
    pub end: Option<usize>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DatasetSplit {
    Train,
    Validation,
    Test,
}

/// Metadata for a datasource, whose sequence file is independent of any split.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DatasourceManifest {
    pub schema_version: u32,
    pub sequences: std::path::PathBuf,
    pub sequence_count: usize,
}

pub(crate) fn split_path(root: &Path, split: &str) -> io::Result<PathBuf> {
    let [ron, json] = ["ronl", "jsonl"].map(|ext| root.join(format!("sequences-{split}.{ext}")));
    match (ron.is_file(), json.is_file()) {
        (true, false) => Ok(ron),
        (false, true) => Ok(json),
        (true, true) => Err(invalid(format!(
            "Both {} and {} exist. Keep one file for this split.",
            ron.display(),
            json.display()
        ))),
        _ => Err(invalid(format!(
            "Missing sequences-{split}.ronl or .jsonl in {}",
            root.display()
        ))),
    }
}

pub fn validate_dataset_path(path: &Path) -> io::Result<()> {
    if !path.join(super::compiled::FILE).is_file() {
        return Err(invalid(
            "Missing dataset.bin. Rebuild the dataset from sources.",
        ));
    }
    Ok(())
}

pub fn is_dataset(path: &Path) -> bool {
    validate_dataset_path(path).is_ok()
}

/// Check whether a path contains valid datasource sequences.
#[cfg(test)]
pub fn is_datasource(path: &Path) -> bool {
    datasource_info(path).is_ok()
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

/// Resolve a registered line-delimited RON or JSON datasource.
pub fn datasource_file(path: &Path) -> io::Result<(PathBuf, Option<usize>)> {
    let (file, count) = if path.is_dir() {
        let manifest: DatasourceManifest =
            ron::de::from_bytes(&fs::read(path.join("datasource.ron"))?)
                .map_err(|err| invalid(err.to_string()))?;
        if manifest.schema_version != 1 {
            return Err(invalid("unsupported datasource schema"));
        }
        (path.join(manifest.sequences), Some(manifest.sequence_count))
    } else {
        (path.to_owned(), None)
    };
    let path = file.as_path();
    if !path.is_file() {
        return Err(invalid(format!(
            "{} is not a datasource file",
            path.display()
        )));
    }
    SequenceFormat::from_path(path)?;
    Ok((fs::canonicalize(path)?, count))
}

#[cfg(test)]
pub fn datasource_info(path: &Path) -> io::Result<(PathBuf, usize)> {
    let (file, expected) = datasource_file(path)?;
    let count = scan_sequences(&file, expected, |_, _, _| {})?;
    Ok((file, count))
}

/// Stream records so validation retains at most one sequence at a time.
pub fn scan_sequences(
    path: &Path,
    expected: Option<usize>,
    mut visit: impl FnMut(TrainingSequence, u64, usize),
) -> io::Result<usize> {
    SequenceFormat::from_path(path)?;
    let mut reader = BufReader::new(File::open(path)?);
    let mut line = String::new();
    let (mut bytes, mut number, mut count) = (0u64, 0, 0);
    loop {
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            break;
        }
        bytes += n as u64;
        number += 1;
        if !line.trim().is_empty() {
            let sequence = parse_sequence(path, number, &line)?;
            count += 1;
            visit(sequence, bytes, count);
        }
    }
    if count == 0 {
        return Err(invalid("datasource contains no sequences"));
    }
    if expected.is_some_and(|n| n != count) {
        return Err(invalid(
            "datasource sequence_count does not match its sequence file",
        ));
    }
    Ok(count)
}

/// Read and validate every sequence in a line-delimited RON or JSON datasource file.
#[cfg(test)]
pub fn read_datasource_sequences(path: &Path) -> io::Result<Vec<TrainingSequence>> {
    let mut sequences = Vec::new();
    scan_sequences(path, None, |sample, _, _| sequences.push(sample))?;
    Ok(sequences)
}

#[derive(Default, Deserialize, Clone, Copy)]
#[serde(rename_all = "lowercase")]
enum SequenceFormat {
    #[default]
    Ronl,
    Jsonl,
}
impl SequenceFormat {
    fn from_path(path: &Path) -> io::Result<Self> {
        match path.extension().and_then(|ext| ext.to_str()) {
            Some("ronl") => Ok(Self::Ronl),
            Some("jsonl") => Ok(Self::Jsonl),
            _ => Err(invalid(format!(
                "Expected a .ronl or .jsonl file at {}",
                path.display()
            ))),
        }
    }
    fn filename(self) -> &'static str {
        match self {
            Self::Ronl => "sequences.ronl",
            Self::Jsonl => "sequences.jsonl",
        }
    }
}

pub(crate) fn parse_sequence(path: &Path, line: usize, text: &str) -> io::Result<TrainingSequence> {
    let sample: TrainingSequence = match SequenceFormat::from_path(path)? {
        SequenceFormat::Ronl => ron::from_str(text).map_err(|e| e.to_string()),
        SequenceFormat::Jsonl => serde_json::from_str(text).map_err(|e| e.to_string()),
    }
    .map_err(|e| invalid(format!("{}:{line}: {e}", path.display())))?;
    if !sample.is_valid() {
        return Err(invalid(format!(
            "{}:{line}: invalid readings or event intervals",
            path.display()
        )));
    }
    Ok(sample)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Index {
    #[serde(default)]
    format: SequenceFormat,
    runs: Vec<Source>,
    window_seconds: f64,
    #[serde(default)]
    min_window_seconds: Option<f64>,
    context_seconds: f64,
    stride_seconds: f64,
}

#[derive(Deserialize)]
struct Source {
    id: String,
    parent: String,
    path: PathBuf,
}

#[derive(Deserialize)]
struct Run {
    readings: Vec<Reading>,
    events: Vec<Range<turnet::Timestamp>>,
    discard_before_s: f64,
    observed_until_s: f64,
}

fn row(
    format: SequenceFormat,
    writer: &mut impl Write,
    value: &impl Serialize,
) -> Result<(), Box<dyn Error>> {
    match format {
        SequenceFormat::Ronl => writer.write_all(ron::to_string(value)?.as_bytes())?,
        SequenceFormat::Jsonl => serde_json::to_writer(&mut *writer, value)?,
    }
    writer.write_all(b"\n")?;
    Ok(())
}

/// Build a split-independent datasource without horizon-dependent targets.
pub fn build_datasource(index_path: &Path, output: &Path) -> Result<(), Box<dyn Error>> {
    let index_path = fs::canonicalize(index_path)?;
    let mut index: Index = ron::de::from_bytes(&fs::read(&index_path)?)?;
    if [index.window_seconds, index.stride_seconds]
        .iter()
        .any(|value| !value.is_finite() || *value <= 0.0)
        || !index.context_seconds.is_finite()
        || index.context_seconds < 0.0
        || index.context_seconds >= index.window_seconds
    {
        return Err(invalid("invalid window/context/stride intervals").into());
    }
    let minimum_window = index.min_window_seconds.unwrap_or(index.window_seconds);
    if !minimum_window.is_finite()
        || minimum_window <= index.context_seconds
        || minimum_window > index.window_seconds
    {
        return Err(invalid("invalid minimum sequence duration").into());
    }
    let mut ids = HashSet::new();
    let mut paths = HashSet::new();
    for source in &mut index.runs {
        if !ids.insert(source.id.clone()) || source.parent.is_empty() {
            return Err(invalid("duplicate run ID or empty parent ID").into());
        }
        source.path = fs::canonicalize(index_path.parent().unwrap().join(&source.path))?;
        if !paths.insert(source.path.clone()) {
            return Err(invalid("duplicate source run file").into());
        }
    }
    let staging = output.with_extension("partial");
    if output.exists() || staging.exists() {
        return Err(invalid("dataset output or .partial staging directory already exists").into());
    }
    fs::create_dir_all(&staging)?;
    let mut writer = io::BufWriter::new(File::create(staging.join(index.format.filename()))?);
    let mut count = 0_usize;
    for source in &index.runs {
        let run: Run = ron::de::from_bytes(&fs::read(&source.path)?)?;
        if run.readings.len() < MIN_READING_HISTORY
            || !run.readings.iter().all(Reading::is_valid)
            || !run
                .readings
                .windows(2)
                .all(|pair| pair[0].timestamp < pair[1].timestamp)
            || !run.discard_before_s.is_finite()
            || !run.observed_until_s.is_finite()
            || run.observed_until_s <= run.discard_before_s
            || run.events.iter().any(|event| {
                !event.start.into_secs().inner().is_finite()
                    || !event.end.into_secs().inner().is_finite()
                    || event.start >= event.end
            })
            || !run
                .events
                .windows(2)
                .all(|pair| pair[0].end <= pair[1].start)
        {
            return Err(invalid(format!("invalid run: {}", source.id)).into());
        }
        let mut start = run
            .discard_before_s
            .max(run.readings[0].timestamp.into_secs().inner());
        let final_time = run
            .observed_until_s
            .min(run.readings.last().unwrap().timestamp.into_secs().inner());
        let timestamps = run
            .readings
            .iter()
            .map(|r| r.timestamp.into_secs().inner())
            .collect::<Vec<_>>();
        let mut length_seed = source.id.bytes().fold(42_u64, |state, byte| {
            state
                .wrapping_mul(1099511628211)
                .wrapping_add(u64::from(byte))
        });
        let mut window_number = 0;
        while start + minimum_window <= final_time + 1e-8 {
            let begin = run
                .readings
                .partition_point(|reading| reading.timestamp.into_secs().inner() < start);
            let end = if index.min_window_seconds.is_some() {
                length_seed = length_seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1);
                // Include both ends of the duration range, then reproducible
                // continuous draws. Only windows with a complete future tail fit.
                let fraction = match window_number {
                    0 => 1.0,
                    1 => 0.0,
                    _ => (length_seed >> 11) as f64 / ((1_u64 << 53) as f64),
                };
                window_number += 1;
                bounded_window_end(
                    &timestamps,
                    begin,
                    final_time,
                    minimum_window,
                    index.window_seconds,
                    fraction,
                )
            } else {
                Some(run.readings.partition_point(|reading| {
                    reading.timestamp.into_secs().inner() <= start + index.window_seconds + 1e-8
                }))
            };
            let Some(end) = end else {
                break;
            };
            let readings = &run.readings[begin..end];
            if readings.len() >= MIN_READING_HISTORY {
                let earliest = readings.first().unwrap().timestamp;
                let latest = readings.last().unwrap().timestamp;
                let relevant = run
                    .events
                    .iter()
                    .filter(|event| event.end > earliest && event.start <= latest)
                    .cloned()
                    .collect::<Vec<_>>();
                let sequence = TrainingSequence {
                    readings: readings.to_vec().into_boxed_slice(),
                    events: (!relevant.is_empty()).then(|| relevant.into_boxed_slice()),
                };
                if !sequence.is_valid() {
                    return Err(invalid("constructed sequence is invalid").into());
                }
                row(index.format, &mut writer, &sequence)?;
                count += 1;
            }
            let next = start + index.stride_seconds;
            if next <= start {
                return Err(invalid("stride is too small for timestamp precision").into());
            }
            start = next;
        }
    }
    if count == 0 {
        return Err(invalid("datasource contains no complete observation sequences").into());
    }
    writer.flush()?;
    drop(writer);
    let manifest = DatasourceManifest {
        schema_version: 1,
        sequences: index.format.filename().into(),
        sequence_count: count,
    };
    fs::write(
        staging.join("datasource.ron"),
        ron::ser::to_string_pretty(&manifest, Default::default())?,
    )?;
    fs::rename(staging, output)?;
    println!(
        "Datasource created at {}: {count} sequences",
        output.display(),
    );
    Ok(())
}

// Use actual sensor timestamps: a nominal 15s slice can otherwise be shorter
// than 15s when observations have irregular intervals.
fn bounded_window_end(
    times: &[f64],
    begin: usize,
    final_time: f64,
    minimum: f64,
    maximum: f64,
    fraction: f64,
) -> Option<usize> {
    let first = *times.get(begin)?;
    let latest = (first + maximum).min(final_time);
    let available = latest - first;
    if available < minimum {
        return None;
    }
    let target = first + minimum + fraction * (available - minimum);
    let mut end = times.partition_point(|time| *time <= target);
    if times.get(end.checked_sub(1)?).copied()? - first < minimum {
        end += 1;
    }
    let duration = times.get(end.checked_sub(1)?).copied()? - first;
    (duration >= minimum && duration <= maximum && times[end - 1] <= latest).then_some(end)
}

#[cfg(test)]
mod window_tests {
    use super::bounded_window_end;
    #[test]
    fn irregular_windows_obey_actual_duration_and_future_tail() {
        let times = (0..1000)
            .map(|i| 0.07 * i as f64 + 0.01 * (i % 3) as f64)
            .collect::<Vec<_>>();
        let mut lengths = Vec::new();
        for fraction in [0.0, 0.13, 0.5, 0.81, 1.0] {
            let end = bounded_window_end(&times, 1, 64.0, 15.0, 60.0, fraction).unwrap();
            let length = times[end - 1] - times[1];
            assert!((15.0..=60.0).contains(&length));
            assert!(times[end - 1] <= 64.0);
            lengths.push(length);
        }
        assert!(lengths.windows(2).all(|pair| pair[0] < pair[1]));
        assert!(bounded_window_end(&times, 800, 64.0, 15.0, 60.0, 1.0).is_none());
    }
}
