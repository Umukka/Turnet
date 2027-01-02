//! Project files stay local. The global registry stores project directories.
use crate::{
    Result, storage,
    training::{EpochRecord, RunStatus, TrainingConfig, TrainingProgress},
};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::{
    fs,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

pub fn stamp() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos()
}
pub fn read<T: DeserializeOwned>(path: impl AsRef<Path>) -> Result<T> {
    let path = path.as_ref();
    let bytes = fs::read(path).map_err(|e| format!("{} · {e}", path.display()))?;
    Ok(ron::de::from_bytes(&bytes).map_err(|e| format!("{} · {e}", path.display()))?)
}
pub fn name(p: &Path) -> String {
    p.file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned()
}
pub fn safe_name(s: &str) -> Result<&str> {
    if s.is_empty()
        || s.trim() != s
        || s.chars().count() > 80
        || !s.chars().all(|c| c.is_alphanumeric() || " _-".contains(c))
    {
        return Err("Use 1–80 letters, numbers, spaces, dashes or underscores for the name".into());
    }
    Ok(s)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Kind {
    Run,
    Dataset,
    Config,
}
impl Kind {
    pub fn folder(self) -> &'static str {
        match self {
            Self::Run => "runs",
            Self::Dataset => "datasets",
            Self::Config => "configs",
        }
    }
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Item {
    pub kind: Kind,
    pub path: PathBuf,
}

impl Item {
    pub fn references(&self, path: &Path) -> bool {
        path.starts_with(&self.path)
    }

    // Read references from existing manifests too, including imported relative paths.
    fn referenced_paths(&self, target: Kind) -> Result<Vec<PathBuf>> {
        let resolve = |base: &Path, path: PathBuf| {
            let full = storage::resolved_path(base, &path);
            full.canonicalize().unwrap_or(full)
        };
        match (self.kind, target) {
            (Kind::Config | Kind::Run, Kind::Dataset | Kind::Run) => {
                let file = if self.kind == Kind::Run {
                    self.path.join("initial-config.ron")
                } else {
                    self.path.clone()
                };
                if !file.is_file() {
                    return Ok(Vec::new());
                }
                #[derive(Deserialize)]
                struct Inputs {
                    dataset: PathBuf,
                    initial_weights: Option<PathBuf>,
                }
                let inputs: Inputs = read(&file)?;
                let base = file.parent().unwrap();
                Ok(std::iter::once(inputs.dataset)
                    .chain(inputs.initial_weights)
                    .map(|p| resolve(base, p))
                    .collect())
            }
            _ => Ok(Vec::new()),
        }
    }
}

#[derive(Clone, Serialize, Deserialize, Default)]
pub struct Preferences {
    pub items: Vec<Item>,
    names: std::collections::BTreeMap<PathBuf, String>,
    inputs: std::collections::BTreeMap<PathBuf, Vec<PathBuf>>,
}

impl Preferences {
    fn map_paths(&mut self, mut map: impl FnMut(&Path) -> PathBuf) {
        for item in &mut self.items {
            item.path = map(&item.path);
        }
        self.names = std::mem::take(&mut self.names)
            .into_iter()
            .map(|(p, n)| (map(&p), n))
            .collect();
        self.inputs = std::mem::take(&mut self.inputs)
            .into_iter()
            .map(|(p, inputs)| (map(&p), inputs.iter().map(|i| map(i)).collect()))
            .collect();
    }
    fn save(&self, root: &Path) -> Result<()> {
        let mut stored = self.clone();
        stored.map_paths(|p| storage::stored_path(root, p));
        storage::atomic_ron(&root.join("workspace.ron"), &stored)
    }
    fn load(root: &Path) -> Result<Self> {
        let mut prefs: Self = read(root.join("workspace.ron"))?;
        prefs.map_paths(|p| storage::resolved_path(root, p));
        Ok(prefs)
    }

    fn label(&self, path: &Path) -> String {
        self.names.get(path).cloned().unwrap_or_else(|| name(path))
    }
    fn conflicts(&self, folder: &Path, kind: Kind, label: &str, except: Option<&Path>) -> bool {
        self.items.iter().any(|i| {
            i.kind == kind
                && i.path.starts_with(folder)
                && Some(i.path.as_path()) != except
                && Path::new(&self.label(&i.path)).file_stem() == Some(label.as_ref())
        })
    }
    fn insert(&mut self, kind: Kind, path: PathBuf) {
        let item = Item { kind, path };
        if !self.items.contains(&item) {
            self.items.insert(0, item);
        }
    }
    fn check_removal(&self, item: &Item) -> Result<()> {
        let mut dependents = Vec::new();
        for entry in self.items.iter().filter(|entry| *entry != item) {
            let recorded = self.inputs.get(&entry.path).into_iter().flatten();
            let paths = entry.referenced_paths(item.kind)?;
            if recorded
                .chain(paths.iter())
                .any(|path| item.references(path))
                || (entry.path != item.path && entry.path.starts_with(&item.path))
            {
                dependents.push(format!("{:?} {}", entry.kind, self.label(&entry.path)));
            }
        }
        if !dependents.is_empty() {
            return Err(format!("Remove these first: {}", dependents.join(", ")).into());
        }
        Ok(())
    }
    fn remove(&mut self, item: &Item) {
        self.items.retain(|entry| entry != item);
        if !self.items.iter().any(|entry| entry.path == item.path) {
            self.names.remove(&item.path);
            self.inputs.remove(&item.path);
        }
    }
}

pub struct Workspace {
    pub root: PathBuf,
    pub prefs: Preferences,
    global_root: PathBuf,
    pub global: GlobalIndex,
}

#[derive(Serialize, Deserialize)]
pub struct GlobalIndex {
    pub workspaces: Vec<PathBuf>,
}

impl GlobalIndex {
    fn lock(root: &Path) -> Result<fs::File> {
        let lock = fs::File::options()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(root.join("workspaces.lock"))?;
        lock.lock()?;
        Ok(lock)
    }
    fn load(global: &Path) -> Result<Self> {
        let path = global.join("workspaces.ron");
        if path.try_exists()? {
            read(path)
        } else {
            Ok(Self {
                workspaces: Vec::new(),
            })
        }
    }
    fn save(&self, root: &Path) -> Result<()> {
        storage::atomic_ron(&root.join("workspaces.ron"), self)
    }
}

impl Workspace {
    pub fn open(directory: PathBuf, global_root: PathBuf) -> Result<Self> {
        fs::create_dir_all(&global_root)?;
        let directory = directory.canonicalize()?;
        let global_root = global_root.canonicalize()?;
        let root = directory.join(".turnet");
        fs::create_dir_all(&root)?;
        // Hold the lock through registration so simultaneous launches keep both entries.
        let _lock = GlobalIndex::lock(&global_root)?;
        let mut global = GlobalIndex::load(&global_root)?;
        let projects = &mut global.workspaces;
        for d in ["runs", "datasets", "configs", "jobs"] {
            fs::create_dir_all(root.join(d))?;
        }
        let prefs = {
            let _local = (root != global_root)
                .then(|| GlobalIndex::lock(&root))
                .transpose()?;
            if root.join("workspace.ron").try_exists()? {
                Preferences::load(&root)?
            } else {
                let prefs = Preferences::default();
                prefs.save(&root)?;
                prefs
            }
        };
        projects.retain(|path| path != &directory);
        projects.insert(0, directory);
        global.save(&global_root)?;
        Ok(Self {
            root,
            prefs,
            global_root,
            global,
        })
    }
    pub fn refresh_global(&mut self) -> Result<()> {
        self.global = GlobalIndex::load(&self.global_root)?;
        Ok(())
    }
    pub fn forget_workspace(&mut self, directory: &Path) -> Result<()> {
        self.update_global(|index| index.workspaces.retain(|path| path != directory))
    }
    fn update_global(&mut self, change: impl FnOnce(&mut GlobalIndex)) -> Result<()> {
        // Merge one change into the latest index so other windows keep their edits.
        let _lock = GlobalIndex::lock(&self.global_root)?;
        let mut index = GlobalIndex::load(&self.global_root)?;
        change(&mut index);
        index.save(&self.global_root)?;
        self.global = index;
        Ok(())
    }
    pub fn items(&self) -> impl Iterator<Item = &Item> {
        self.prefs.items.iter()
    }
    pub fn label(&self, path: &Path) -> String {
        self.prefs.label(path)
    }
    pub fn owns(&self, item: &Item) -> bool {
        let folder = self.root.join(item.kind.folder());
        item.path.starts_with(&folder)
            && item.path != folder
            && item
                .path
                .canonicalize()
                .is_ok_and(|p| p.starts_with(&self.root))
    }
    pub fn rename(&mut self, item: &Item, label: &str) -> Result<()> {
        let label = safe_name(label)?;
        if !self.owns(item) {
            return Err("Only workspace artifacts can be renamed".into());
        }
        let folder = self.root.join(item.kind.folder());
        self.update_items(|prefs| {
            if !prefs.items.contains(item) {
                return Err("Item is no longer indexed".into());
            }
            if prefs.conflicts(&folder, item.kind, label, Some(&item.path)) {
                return Err("That name is already in use".into());
            }
            let mut display = PathBuf::from(label);
            if let Some(ext) = item.path.extension() {
                display.set_extension(ext);
            }
            prefs.names.insert(item.path.clone(), name(&display));
            Ok(())
        })
    }
    // Merge changes with the latest index so another window cannot resurrect removed items.
    fn update_items(&mut self, change: impl FnOnce(&mut Preferences) -> Result<()>) -> Result<()> {
        let _lock = GlobalIndex::lock(&self.root)?;
        let mut prefs = Preferences::load(&self.root)?;
        change(&mut prefs)?;
        prefs.save(&self.root)?;
        self.prefs = prefs;
        Ok(())
    }
    pub fn register_run(&mut self, path: PathBuf, inputs: Vec<PathBuf>) -> Result<()> {
        self.update_items(|prefs| {
            if !inputs.is_empty() {
                prefs.inputs.insert(path.clone(), inputs);
            }
            prefs.insert(Kind::Run, path);
            Ok(())
        })
    }
    pub fn register(&mut self, kind: Kind, path: PathBuf) -> Result<()> {
        self.register_many(kind, [path])
    }
    pub fn register_many(
        &mut self,
        kind: Kind,
        paths: impl IntoIterator<Item = PathBuf>,
    ) -> Result<()> {
        self.update_items(|prefs| {
            for path in paths {
                prefs.insert(kind, path);
            }
            Ok(())
        })
    }
    pub fn forget(&mut self, item: &Item) -> Result<()> {
        self.update_items(|prefs| {
            prefs.check_removal(item)?;
            prefs.remove(item);
            Ok(())
        })
    }
    pub fn check_removal(&self, item: &Item) -> Result<()> {
        Preferences::load(&self.root)?.check_removal(item)
    }
    pub fn refresh_items(&mut self) -> Result<()> {
        self.prefs = Preferences::load(&self.root)?;
        Ok(())
    }
    pub fn fresh(&self, kind: Kind, label: &str) -> Result<PathBuf> {
        let folder = self.root.join(kind.folder());
        let mut path = folder.join(safe_name(label)?);
        if kind == Kind::Config {
            path.set_extension("ron");
        }
        let filename = path.file_name().unwrap();
        if Preferences::load(&self.root)?.conflicts(&folder, kind, label, None) {
            return Err(format!("{label} is already in the library. Choose a new name.").into());
        }
        // Keep unindexed files at their original paths for existing references.
        if path.try_exists()? {
            let revision = folder.join(format!(".revision-{}", stamp()));
            fs::create_dir(&revision)?;
            return Ok(revision.join(filename));
        }
        Ok(path)
    }
}
#[derive(Deserialize)]
pub struct Snapshot {
    pub config: TrainingConfig,
    pub status: RunStatus,
    pub history: Vec<EpochRecord>,
    pub epoch: usize,
    pub stopping: turnet::training::StoppingState,
}
pub(crate) fn run_locked(dir: &Path) -> bool {
    fs::File::open(dir.join("run.lock"))
        .is_ok_and(|f| matches!(f.try_lock(), Err(std::fs::TryLockError::WouldBlock)))
}

#[derive(Default)]
pub struct RunIndicator {
    modified: Option<SystemTime>,
    pub status: Option<RunStatus>,
    pub active: bool,
}
impl RunIndicator {
    pub fn refresh(&mut self, dir: &Path, local: bool) -> bool {
        #[derive(Deserialize)]
        struct Status {
            status: RunStatus,
        }
        let path = dir.join("status.ron");
        let modified = path.metadata().and_then(|m| m.modified()).ok();
        let old = (self.status, self.active);
        if modified != self.modified {
            self.status = read::<Status>(&path).ok().map(|s| s.status);
            self.modified = modified.filter(|_| self.status.is_some());
        }
        self.active = local || run_locked(dir);
        old != (self.status, self.active)
    }
}

#[derive(Default)]
pub struct Monitor {
    pub snapshot: Option<Snapshot>,
    pub progress: Option<TrainingProgress>,
    modified: [Option<SystemTime>; 2],
    pub active: bool,
    pub error: Option<String>,
}
impl Monitor {
    pub fn refresh(&mut self, dir: &Path) -> bool {
        let active = run_locked(dir);
        let mut changed = self.active != active;
        self.active = active;
        for (i, file) in ["status.ron", "progress.ron"].iter().enumerate() {
            let p = dir.join(file);
            let Ok(m) = p.metadata().and_then(|m| m.modified()) else {
                // Discarding an epoch invalidates its live progress, even while paused.
                if i == 1 && self.progress.take().is_some() {
                    self.modified[i] = None;
                    changed = true;
                }
                continue;
            };
            if self.modified[i] == Some(m) {
                continue;
            }
            let result = if i == 0 {
                read::<Snapshot>(&p).map(|mut v| {
                    v.config.resolve_paths(dir);
                    self.snapshot = Some(v)
                })
            } else {
                read(&p).map(|v| self.progress = Some(v))
            };
            match result {
                Ok(()) => {
                    self.modified[i] = Some(m);
                    if i == 0 {
                        self.error = None
                    }
                }
                Err(e) => self.error = Some(e.to_string()),
            }
            changed = true;
        }
        changed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workspace_list_is_shared_but_libraries_and_runs_stay_local() -> Result<()> {
        let base = std::env::temp_dir().join(format!("turnet-workspaces-{}", stamp()));
        let global = base.join("global");
        let first = base.join("one");
        let second = base.join("two");
        for path in [&global, &first, &second] {
            fs::create_dir_all(path)?;
        }
        let mut a = Workspace::open(first.clone(), global.clone())?;
        assert_eq!(a.items().count(), 0);
        let run = a.fresh(Kind::Run, "first")?;

        a.register(Kind::Run, run.clone())?;
        let b = Workspace::open(second.clone(), global.clone())?;
        assert!(b.prefs.items.is_empty());
        let reopened = Workspace::open(first.clone(), global.clone())?;
        assert!(reopened.items().any(|item| item.path == run));
        let paths = read::<GlobalIndex>(global.join("workspaces.ron"))?.workspaces;
        assert_eq!(paths, vec![first.canonicalize()?, second.canonicalize()?]);
        fs::remove_dir_all(base)?;
        Ok(())
    }
}
