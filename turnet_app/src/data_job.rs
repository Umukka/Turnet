//! A single background job owns a snapshot of the dataset draft while it runs.
use crate::{
    Result,
    dataset::{self, DatasetAllocation},
    training::compiled,
    workspace::name,
};
use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    thread::{self, JoinHandle},
    time::{Duration, Instant, SystemTime},
};

#[derive(Clone)]
pub struct SourceInfo {
    size: u64,
    modified: Option<SystemTime>,
    pub count: usize,
    pub origin: Option<PathBuf>,
    temporary: Option<Arc<tempfile::TempDir>>,
}
pub type Sources = HashMap<PathBuf, SourceInfo>;

pub enum Request {
    Import(Vec<PathBuf>),
    Save(PathBuf, Vec<DatasetAllocation>),
}
pub enum Completion {
    Imported {
        files: Vec<(PathBuf, PathBuf, SourceInfo)>,
        errors: Vec<String>,
    },
    Saved(PathBuf),
}

type Progress = Arc<Mutex<(String, f32)>>;
pub struct DataJob {
    progress: Progress,
    handle: JoinHandle<std::result::Result<Completion, String>>,
}
impl DataJob {
    pub fn start(request: Request, mut sources: Sources) -> Result<Self> {
        let label = match &request {
            Request::Import(paths) => format!("Opening {} sources", paths.len()),
            Request::Save(path, _) => format!("Saving {}", name(path)),
        };
        let progress = Arc::new(Mutex::new((label, 0.)));
        let status = progress.clone();
        let handle = thread::Builder::new()
            .name("turnet-dataset".into())
            .spawn(move || run(request, &mut sources, &status).map_err(|e| e.to_string()))?;
        Ok(Self { progress, handle })
    }
    pub fn progress(&self) -> (String, f32) {
        self.progress.lock().unwrap().clone()
    }
    pub fn finished(&self) -> bool {
        self.handle.is_finished()
    }
    pub fn finish(self) -> Result<Completion> {
        Ok(self
            .handle
            .join()
            .map_err(|_| "Dataset worker stopped unexpectedly")??)
    }
}

fn inspect(
    file: &Path,
    expected: Option<usize>,
    cache: &Sources,
    progress: &Progress,
    index: usize,
    total: usize,
    budget: f32,
) -> Result<SourceInfo> {
    let meta = fs::metadata(file)?;
    let size = meta.len();
    let modified = meta.modified().ok();
    if let Some(info) = cache.get(file)
        && modified.is_some()
        && modified == info.modified
        && size == info.size
        && expected.is_none_or(|n| n == info.count)
    {
        return Ok(info.clone());
    }
    let label = format!("{} of {total} · {}", index + 1, name(file));
    let mut last = None::<Instant>;
    let count = dataset::scan_sequences(file, expected, |_, bytes, count| {
        if last.is_none_or(|t| t.elapsed() >= Duration::from_millis(80)) {
            let fraction = bytes as f32 / size.max(1) as f32;
            *progress.lock().unwrap() = (
                format!(
                    "Validating {label} · {count} sequences · {:.1} / {:.1} MiB",
                    bytes as f64 / 1048576.,
                    size as f64 / 1048576.
                ),
                budget * (index as f32 + fraction.min(1.)) / total as f32,
            );
            last = Some(Instant::now());
        }
    })?;
    let after = fs::metadata(file)?;
    if size != after.len() || modified != after.modified().ok() {
        return Err(format!("{label} changed during validation. Try again.").into());
    }
    Ok(SourceInfo {
        size,
        modified,
        origin: None,
        temporary: None,
        count,
    })
}

fn run(request: Request, sources: &mut Sources, progress: &Progress) -> Result<Completion> {
    let (dir, rows) = match request {
        Request::Import(paths) => return import_sources(paths, sources, progress),
        Request::Save(dir, rows) => (dir, rows),
    };
    let mut last = None::<Instant>;
    compiled::compile(&dir, &rows, false, |fraction| {
        if last.is_none_or(|t| t.elapsed() >= Duration::from_millis(80)) {
            *progress.lock().unwrap() = (format!("Compiling {}", name(&dir)), fraction);
            last = Some(Instant::now());
        }
    })?;
    Ok(Completion::Saved(dir))
}

fn import_sources(
    paths: Vec<PathBuf>,
    sources: &Sources,
    progress: &Progress,
) -> Result<Completion> {
    let mut files = Vec::new();
    let mut errors = Vec::new();
    let total = paths.len();
    for (i, path) in paths.into_iter().enumerate() {
        let result = (|| -> Result<_> {
            let path = path.canonicalize()?;
            if sources
                .values()
                .any(|info| info.origin.as_ref() == Some(&path))
                || files.iter().any(|(p, _, _)| p == &path)
            {
                return Err("Source already in draft".into());
            }
            let temp = if path.is_file() && path.extension().is_some_and(|ext| ext == "ron") {
                let temp = Arc::new(tempfile::tempdir()?);
                dataset::build_datasource(&path, &temp.path().join("source"))?;
                Some(temp)
            } else {
                None
            };
            let source = temp
                .as_ref()
                .map(|dir| dir.path().join("source"))
                .unwrap_or_else(|| path.clone());
            let (file, expected) = dataset::datasource_file(&source)?;
            let mut info = inspect(&file, expected, sources, progress, i, total, 1.)?;
            info.origin = Some(path.clone());
            info.temporary = temp;
            Ok((path, file, info))
        })();
        match result {
            Ok(entry) => files.push(entry),
            Err(e) => errors.push(format!("{} · {e}", name(&path))),
        }
    }
    Ok(Completion::Imported { files, errors })
}
