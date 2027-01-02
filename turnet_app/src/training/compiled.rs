//! Standalone datasets. Each frame stores the split, sampling seed offset and raw
//! sequence. The footer covers frame lengths and contents, independent of paths.
use super::dataset::{self, DatasetAllocation, DatasetSplit, parse_sequence};
use std::{
    collections::HashMap,
    fs::{self, File},
    io::{self, BufRead, BufReader, BufWriter, Read, Write},
    path::{Path, PathBuf},
};
use turnet::training::TrainingSequence;
use unyk::hash::Fnv1a64;

pub const FILE: &str = "dataset.bin";
const MAGIC: &[u8; 8] = b"TURNET\0\x01";
fn invalid(e: impl ToString) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, e.to_string())
}

pub fn read(
    root: &Path,
    mut visit: impl FnMut(DatasetSplit, u64, TrainingSequence),
) -> io::Result<u64> {
    let mut input = BufReader::new(File::open(root.join(FILE))?);
    let mut word = [0; 8];
    input.read_exact(&mut word)?;
    if &word != MAGIC {
        return Err(invalid("Unsupported dataset format"));
    }
    let mut hash = Fnv1a64::new();
    let mut buf = Vec::new();
    loop {
        input.read_exact(&mut word)?;
        let len = u64::from_le_bytes(word);
        if len == 0 {
            break;
        }
        buf.clear();
        if (&mut input).take(len).read_to_end(&mut buf)? as u64 != len {
            return Err(invalid("Truncated dataset record"));
        }
        hash.update(&word);
        hash.update(&buf);
        let ((split, seed, sample), rest) =
            postcard::take_from_bytes::<(DatasetSplit, u64, TrainingSequence)>(&buf)
                .map_err(invalid)?;
        if !rest.is_empty() || !sample.is_valid() {
            return Err(invalid("Invalid dataset record"));
        }
        visit(split, seed, sample);
    }
    input.read_exact(&mut word)?;
    let fingerprint = hash.finish();
    if fingerprint != u64::from_le_bytes(word) || !input.fill_buf()?.is_empty() {
        return Err(invalid("Dataset checksum mismatch"));
    }
    Ok(fingerprint)
}

pub fn import(path: &Path, out: &Path, progress: impl FnMut(f32)) -> io::Result<()> {
    let mut rows = Vec::new();
    for (split, label) in [
        (DatasetSplit::Train, "train"),
        (DatasetSplit::Validation, "validation"),
        (DatasetSplit::Test, "test"),
    ] {
        rows.push(DatasetAllocation {
            datasource: dataset::split_path(path, label)?,
            split,
            start: None,
            end: None,
        });
    }
    compile(out, &rows, true, progress)
}

pub fn compile(
    out: &Path,
    rows: &[DatasetAllocation],
    line_seeds: bool,
    mut progress: impl FnMut(f32),
) -> io::Result<()> {
    use DatasetSplit::*;
    if ![Train, Validation, Test]
        .iter()
        .all(|s| rows.iter().any(|r| r.split == *s))
    {
        return Err(invalid("Assign sequences to train, validation and test"));
    }
    let staging = out.with_file_name(format!(".compiling-{}", crate::workspace::stamp()));
    fs::create_dir(&staging)?;
    let result = (|| {
        let mut writer = BufWriter::new(File::create_new(staging.join(FILE))?);
        writer.write_all(MAGIC)?;
        let mut hash = Fnv1a64::new();
        let mut ranges: HashMap<PathBuf, Vec<std::ops::Range<usize>>> = HashMap::new();
        let mut buf = Vec::new();
        for (i, row) in rows.iter().enumerate() {
            let (path, expected) = dataset::datasource_file(&row.datasource)?;
            let start = row.start.unwrap_or(0);
            let end = row.end.unwrap_or(usize::MAX);
            let claimed = ranges.entry(path.clone()).or_default();
            if claimed.iter().any(|r| start < r.end && r.start < end) {
                return Err(invalid(format!("Overlapping ranges in {}", path.display())));
            }
            claimed.push(start..end);
            let file = File::open(&path)?;
            let before = file.metadata()?;
            let mut reader = BufReader::new(file);
            let mut line = String::new();
            let (mut count, mut number, mut bytes) = (0usize, 0u64, 0u64);
            loop {
                line.clear();
                let n = reader.read_line(&mut line)?;
                if n == 0 {
                    break;
                }
                number += 1;
                bytes += n as u64;
                if line.trim().is_empty() {
                    continue;
                }
                let index = count;
                count += 1;
                progress(
                    (i as f32 + bytes as f32 / before.len().max(1) as f32) / rows.len() as f32,
                );
                if index < start || index >= end {
                    continue;
                }
                let sample = parse_sequence(&path, number as usize, &line)?;
                let seed = if line_seeds { number } else { index as u64 };
                buf.clear();
                buf = postcard::to_extend(&(row.split, seed, &sample), buf).map_err(invalid)?;
                let len = (buf.len() as u64).to_le_bytes();
                hash.update(&len);
                hash.update(&buf);
                writer.write_all(&len)?;
                writer.write_all(&buf)?;
            }
            let after = fs::metadata(&path)?;
            if before.len() != after.len() || before.modified().ok() != after.modified().ok() {
                return Err(invalid("Source changed during compilation"));
            }
            if start >= row.end.unwrap_or(count)
                || row.end.is_some_and(|e| e > count)
                || expected.is_some_and(|e| e != count)
            {
                return Err(invalid(format!(
                    "Invalid sequence range or count in {}",
                    path.display()
                )));
            }
        }
        writer.write_all(&0u64.to_le_bytes())?;
        writer.write_all(&hash.finish().to_le_bytes())?;
        writer.flush()?;
        writer.get_ref().sync_all()?;
        drop(writer);
        if out.try_exists()? {
            return Err(invalid("Dataset already exists"));
        }
        fs::rename(&staging, out)
    })();
    if result.is_err() {
        let _ = fs::remove_dir_all(staging);
    }
    result
}
