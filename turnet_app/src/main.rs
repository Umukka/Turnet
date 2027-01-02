//! Desktop workspace and training worker.
mod chart;
mod data_job;
mod forms;
mod plots;
mod storage;
mod training;
mod views;
mod weights;
mod worker;
mod workspace;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

use data_job::{Completion, DataJob, Request, Sources};
use forms::{Edit, Field, Target};
use gpui::{
    App, Bounds, Context, FocusHandle, KeyDownEvent, PathPromptOptions, SharedString,
    TitlebarOptions, Window, WindowBounds, WindowOptions, prelude::*, px, size,
};
use std::{
    env, fs,
    path::{Path, PathBuf},
    time::Duration,
};
use training::dataset::{self, DatasetAllocation, DatasetSplit};
use training::*;
use worker::{Job, Task};
use workspace::*;

const BG: u32 = 0x0e131c;
const PANEL: u32 = 0x121925;
const CARD: u32 = 0x182130;
const EDGE: u32 = 0x2b384b;
const INK: u32 = 0xeff4fe;
const MUTED: u32 = 0x9baec5;
const MINT: u32 = 0x55e1bf;
const LILAC: u32 = 0xb09aff;
const AMBER: u32 = 0xffb668;
const RED: u32 = 0xff8b91;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Page {
    Monitor,
    Train,
    Data,
    Library,
    Live,
}
#[derive(Clone, Debug, PartialEq, Eq)]
enum Tab {
    View(Page),
    Run(PathBuf),
}
const PAGES: [(Page, &str); 3] = [
    (Page::Train, "Training"),
    (Page::Data, "Datasets"),
    (Page::Library, "Library"),
];
#[derive(Clone, Copy, Debug)]
enum Pick {
    File,
    Folder,
}
#[derive(Clone, Debug)]
enum Action {
    Page(Page),
    Switch(Tab),
    Close(Tab),
    Edit(Target),
    Accept,
    Cancel,
    Pick(Pick),
    Open(Item),
    Forget(Item),
    ArtifactMenu(PathBuf),
    Workspaces,
    OpenWorkspace(PathBuf),
    SwitchWorkspace(PathBuf),
    ForgetWorkspace(PathBuf),
    SelectConfig(PathBuf),
    NewConfig,
    SaveConfig,
    SaveData,
    Optimizer(OptimizerKind),
    Loss(LossFunction),
    Sharpen(bool),
    DisableStopping,
    AllBatches,
    Backend(&'static str),
    ChooseWeights,
    Initialize(PathBuf),
    FromScratch,
    Control(ControlAction),
    CancelRequest,
    DiscardEpoch,
    ConfirmAbort(PathBuf),
    Restart,
    Apply,
    Export,
    ToggleOutput(usize),
    ConfirmExport,
    CancelExport,
    Band(usize),
    NewDataset,
    Split(usize),
    Remove(usize),
    Refresh,
    Focus(Option<plots::Metric>),
}
struct Output([bool; 4]);
impl Output {
    fn write(self, run: &Path, folder: &Path) -> Result<()> {
        let [bpk, c, charts, metrics] = self.0;
        for (enabled, file) in [
            (bpk, "model.bpk"),
            (c, "weights.h"),
            (charts, "charts.svg"),
            (metrics, "metrics.csv"),
            (metrics, "metrics.ron"),
        ] {
            if enabled && folder.join(file).try_exists()? {
                return Err(format!("{file} already exists. Choose another folder.").into());
            }
        }
        if bpk || c {
            let weights = exportable_weights(run, run_locked(run))?;
            if c {
                weights::export_c(&weights, &folder.join("weights.h"))?;
            }
            if bpk {
                let mut input = fs::File::open(weights)?;
                let mut output = fs::File::create_new(folder.join("model.bpk"))?;
                std::io::copy(&mut input, &mut output)?;
            }
        }
        if charts || metrics {
            plots::export_selected(run, folder, charts, metrics)?;
        }
        Ok(())
    }
}
struct Pending {
    run: PathBuf,
    id: String,
    action: ControlAction,
    queued: Option<PathBuf>,
}
struct Studio {
    focus: FocusHandle,
    ws: Workspace,
    page: Page,
    tabs: Vec<Tab>,
    navigating: bool,
    drafts: std::collections::HashMap<PathBuf, TrainingConfig>,
    config: TrainingConfig,
    config_source: Option<PathBuf>,
    live: TrainingConfig,
    config_name: String,
    data_name: String,
    allocations: Vec<DatasetAllocation>,
    data_job: Option<DataJob>,
    sources: Sources,
    selected: Option<PathBuf>,
    monitor: Monitor,
    indicators: std::collections::HashMap<PathBuf, RunIndicator>,
    jobs: Vec<Job>,
    workspaces_open: bool,
    confirm_abort: bool,
    pending: Vec<Pending>,
    edit: Option<Edit>,
    artifact_menu: Option<PathBuf>,
    edit_error: Option<String>,
    notification: Option<(String, bool, std::time::Instant)>,
    bands: Option<Vec<usize>>,
    expanded: Option<plots::Metric>,
    outputs: Option<[bool; 4]>,
}
fn unique(prefix: &str) -> String {
    format!("{prefix}-{}", stamp() / 1_000_000)
}
fn launch() -> Result<()> {
    let mut args = env::args_os().skip(1);
    if let Some(flag) = args.next() {
        let path = PathBuf::from(args.next().ok_or("Expected a path")?);
        if flag == "--compile" {
            let out = PathBuf::from(args.next().ok_or("Expected a new dataset directory")?);
            return Ok(compiled::import(&path, &out, |_| {})?);
        }
        if flag == "--worker" {
            worker::watch_parent()?;
            let mut task = read::<Task>(&path)?;
            task.map_paths(path.parent().unwrap(), false);
            return task.execute();
        }
        if flag == "--export-model" {
            let out = PathBuf::from(args.next().ok_or("Expected an output model path")?);
            return weights::export_model(&path, &out);
        }
        if flag == "--export-c" {
            let out = PathBuf::from(args.next().ok_or("Expected an output header path")?);
            return weights::export_c(&path, &out);
        }
        if flag == "--export" {
            let out = PathBuf::from(args.next().ok_or("Expected a fresh report directory")?);
            return plots::export(&path, &out);
        }
        if flag == "--train" {
            return train_turbulence(&TrainingConfig::load(path)?);
        }
        if flag == "--resume" {
            return resume_training(&path);
        }
        if flag == "--demo" {
            fs::create_dir_all(&path)?;
            return Task::Demo {
                data: path.join("data"),
                run: path.join("run"),
            }
            .execute();
        }
        return Err(
            "Expected --compile, --train, --resume, --demo, --export-model, --export-c or --export"
                .into(),
        );
    }
    #[cfg(any(target_os = "linux", target_os = "freebsd"))]
    {
        if env::var_os("GPUI_HEADLESS").is_some() {
            return Err("Unset GPUI_HEADLESS to open the Turnet window".into());
        }
        if !["WAYLAND_DISPLAY", "DISPLAY"]
            .iter()
            .any(|key| env::var_os(key).is_some_and(|s| !s.is_empty()))
        {
            return Err("Turnet needs a Wayland or X11 desktop. Neither WAYLAND_DISPLAY nor DISPLAY is set.".into());
        }
    }
    let ws = Workspace::open(env::current_dir()?, storage::data_dir()?)?;
    gpui_platform::application().run(move |cx: &mut App| {
        cx.on_window_closed(|cx, _| {
            if cx.windows().is_empty() {
                cx.quit()
            }
        })
        .detach();
        let bounds = Bounds::centered(None, size(px(1340.), px(890.)), cx);
        let options = WindowOptions {
            window_bounds: Some(WindowBounds::Windowed(bounds)),
            window_min_size: Some(size(px(970.), px(650.))),
            titlebar: Some(TitlebarOptions {
                title: Some("Turnet".into()),
                ..Default::default()
            }),
            ..Default::default()
        };
        let window = cx.open_window(options, move |w, cx| cx.new(|cx| Studio::new(ws, w, cx)));
        cx.spawn(async move |cx| {
            let result = window.await;
            cx.update(|cx| match result {
                Ok(_) => cx.activate(true),
                Err(error) => {
                    eprintln!("Could not open Turnet: {error:#}");
                    cx.quit();
                }
            });
        })
        .detach();
    });
    Ok(())
}
fn main() {
    if let Err(e) = launch() {
        eprintln!("{e}");
        std::process::exit(1)
    }
}
impl Studio {
    fn new(ws: Workspace, w: &mut Window, cx: &mut Context<Self>) -> Self {
        cx.on_app_quit(|studio, _| {
            studio.stop_workers();
            std::future::ready(())
        })
        .detach();
        cx.on_release(|studio, _| studio.stop_workers()).detach();
        let focus = cx.focus_handle();
        focus.focus(w, cx);
        let mut s = Self {
            focus,
            selected: None,
            ws,
            page: Page::Library,
            tabs: vec![Tab::View(self::Page::Library)],
            navigating: false,
            drafts: Default::default(),
            config: TrainingConfig::default(),
            config_source: None,
            live: TrainingConfig::default(),
            config_name: unique("config"),
            data_name: "My dataset".into(),
            allocations: vec![],
            data_job: None,
            sources: Sources::new(),
            monitor: Monitor::default(),
            indicators: Default::default(),
            jobs: vec![],
            workspaces_open: false,
            confirm_abort: false,
            pending: vec![],
            edit: None,
            artifact_menu: None,
            edit_error: None,
            notification: None,
            bands: None,
            expanded: None,
            outputs: None,
        };
        s.refresh_indicators();
        cx.spawn(async move |view, cx| {
            let mut ticks = 0;
            loop {
                cx.background_executor()
                    .timer(Duration::from_millis(120))
                    .await;
                if view
                    .update(cx, |this, cx| {
                        ticks = (ticks + 1) % 5;
                        let mut changed = ticks == 0 && this.poll();
                        if let Some((_, _, started)) = &this.notification {
                            let elapsed = started.elapsed();
                            if elapsed >= Duration::from_secs(5) {
                                this.notification = None;
                                changed = true;
                            } else if elapsed >= Duration::from_millis(4100) {
                                changed = true;
                            }
                        }
                        if this.data_job.is_some() {
                            if this.data_job.as_ref().is_some_and(DataJob::finished)
                                && let Err(error) = this.finish_data_job()
                            {
                                this.fail(error);
                            }
                            cx.notify();
                        } else if changed {
                            cx.notify();
                        }
                    })
                    .is_err()
                {
                    break;
                }
            }
        })
        .detach();
        s
    }
    fn completed(&mut self, message: impl Into<String>) {
        self.notification = Some((message.into(), false, std::time::Instant::now()));
    }
    fn fail(&mut self, e: impl ToString) {
        self.notification = Some((e.to_string(), true, std::time::Instant::now()));
    }
    fn start_data_job(&mut self, request: Request) -> Result<()> {
        if self.data_job.is_some() {
            return Err("A dataset operation is already running".into());
        }
        self.data_job = Some(DataJob::start(request, self.sources.clone())?);
        Ok(())
    }
    fn finish_data_job(&mut self) -> Result<()> {
        match self.data_job.take().unwrap().finish()? {
            Completion::Imported { files, errors } => {
                let count = files.len();
                for (_, file, info) in files {
                    if self.allocations.iter().any(|row| row.datasource == file) {
                        continue;
                    }
                    let count = info.count;
                    self.sources.insert(file.clone(), info);
                    let split = match self.allocations.len() {
                        0 => DatasetSplit::Train,
                        1 => DatasetSplit::Validation,
                        _ => DatasetSplit::Test,
                    };
                    self.allocations.push(DatasetAllocation {
                        datasource: file.clone(),
                        split,
                        start: Some(0),
                        end: Some(count),
                    });
                }
                if !errors.is_empty() {
                    self.fail(format!(
                        "Added {count} · Failed {} · {}",
                        errors.len(),
                        errors.join(" · ")
                    ));
                }
            }
            Completion::Saved(dir) => {
                self.ws.register(Kind::Dataset, dir.clone())?;
                self.sources.clear();
                self.allocations.clear();
                self.completed(format!("Dataset saved · {}", self.ws.label(&dir)));
            }
        }
        Ok(())
    }
    fn stop_workers(&mut self) {
        for job in &mut self.jobs {
            let _ = job.process.kill();
        }
        for mut job in self.jobs.drain(..) {
            let _ = job.process.wait();
        }
    }
    fn refresh_indicators(&mut self) -> bool {
        let mut changed = false;
        for item in self.ws.items().filter(|i| i.kind == Kind::Run) {
            let local = self.jobs.iter().any(|job| job.output == item.path);
            changed |= self
                .indicators
                .entry(item.path.clone())
                .or_default()
                .refresh(&item.path, local);
        }
        changed
    }
    fn poll(&mut self) -> bool {
        let mut changed = false;
        for i in (0..self.jobs.len()).rev() {
            let Some(exit) = self.jobs[i].process.try_wait().transpose() else {
                continue;
            };
            let job = self.jobs.remove(i);
            changed = true;
            match exit {
                Ok(status) if status.success() => self.completed(format!(
                    "Training finished · {}",
                    self.ws.label(&job.output)
                )),
                Ok(status) => {
                    self.fail(format!("{} stopped ({status})", self.ws.label(&job.output)))
                }
                Err(e) => self.fail(e),
            }
        }
        if let Some(dir) = &self.selected {
            changed |= self.monitor.refresh(dir)
        }
        for i in (0..self.pending.len()).rev() {
            let Pending { run: dir, id, .. } = &self.pending[i];
            let response = dir.join("responses").join(format!("{id}.ron"));
            if !dir.exists() {
                let path = self.pending.swap_remove(i).run;
                if let Err(error) = self.forget_run(&path) {
                    self.fail(error);
                }
                changed = true;
                continue;
            }
            if !response.exists() {
                continue;
            }
            let label = self.ws.label(dir);
            self.pending.swap_remove(i);
            match read::<ControlResponse>(&response) {
                Ok(r) if r.accepted => {}
                Ok(r) => self.fail(format!("{label} · {}", r.message)),
                Err(e) => self.fail(e),
            }
            changed = true;
        }
        changed |= self.refresh_indicators();
        changed
    }
    fn active_tab(&self) -> Tab {
        match (&self.selected, self.page) {
            (Some(path), Page::Live | Page::Monitor) => Tab::Run(path.clone()),
            _ => Tab::View(self.page),
        }
    }
    fn show(&mut self, page: Page) {
        self.page = page;
        let tab = self.active_tab();
        if !self.tabs.contains(&tab) {
            self.tabs.push(tab);
        }
    }
    fn switch(&mut self, tab: Tab) -> Result<()> {
        if tab == self.active_tab() {
            return Ok(());
        }
        if self.page == Page::Live {
            self.drafts.insert(self.current()?, self.live.clone());
        }
        match tab {
            Tab::View(page) => self.show(page),
            Tab::Run(path) => self.select(path)?,
        }
        Ok(())
    }
    fn close_tab(&mut self, tab: Tab) -> Result<()> {
        if tab == Tab::View(Page::Library) {
            return Ok(());
        }
        let Some(i) = self.tabs.iter().position(|t| t == &tab) else {
            return Ok(());
        };
        self.tabs.remove(i);
        if tab == Tab::View(Page::Data) && self.data_job.is_none() {
            self.allocations.clear();
            self.sources.clear();
        }
        if tab == self.active_tab() {
            self.switch(self.tabs[i - 1].clone())?;
        }
        if let Tab::Run(path) = &tab {
            self.drafts.remove(path);
            if self.selected.as_ref() == Some(path) {
                self.selected = None;
                self.monitor = Monitor::default();
            }
        }
        Ok(())
    }
    fn forget_run(&mut self, path: &Path) -> Result<()> {
        self.ws.forget(&Item {
            kind: Kind::Run,
            path: path.to_owned(),
        })?;
        self.close_tab(Tab::Run(path.to_owned()))?;
        self.indicators.remove(path);
        if self.selected.as_deref() == Some(path) {
            self.selected = None;
            self.monitor = Monitor::default();
            if matches!(self.page, Page::Monitor | Page::Live) {
                self.show(Page::Library);
            }
        }
        if self.config.initial_weights.as_deref() == Some(path) {
            self.config.initial_weights = None;
        }
        Ok(())
    }
    fn select(&mut self, p: PathBuf) -> Result<()> {
        self.expanded = None;
        self.selected = Some(p.clone());
        self.monitor = Monitor::default();
        self.monitor.refresh(&p);
        if let Some(draft) = self.drafts.remove(&p) {
            self.live = draft;
            self.show(Page::Live);
        } else {
            self.show(Page::Monitor);
        }
        self.bands = None;
        Ok(())
    }
    fn current(&self) -> Result<PathBuf> {
        self.selected
            .clone()
            .ok_or_else(|| "Select a run first".into())
    }
    fn busy(&self) -> bool {
        self.monitor.active
            || self
                .jobs
                .iter()
                .any(|j| j.training && Some(&j.output) == self.selected.as_ref())
    }
    fn start(&mut self, task: Task, path: PathBuf, config_source: Option<PathBuf>) -> Result<()> {
        if self.jobs.iter().any(|j| j.output == path) {
            return Err("This job is already running".into());
        }
        let mut job = Job::launch(&self.ws.root, task, path.clone())?;
        job.inputs.extend(config_source);
        let training = job.training;
        if training {
            self.ws.register_run(path.clone(), job.inputs.clone())?;
        }
        self.jobs.push(job);
        if training {
            self.select(path)?;
        }
        Ok(())
    }
    fn picker(&self, pick: Pick, cx: &mut Context<Self>) {
        let directories = matches!(pick, Pick::Folder);
        let receiver = cx.prompt_for_paths(PathPromptOptions {
            directories,
            files: !directories,
            multiple: true,
            prompt: Some("Add to dataset".into()),
        });
        cx.spawn(async move |view, cx| {
            let result = receiver.await;
            let _ = view.update(cx, |s, cx| {
                match result {
                    Ok(Ok(Some(paths))) if !paths.is_empty() => {
                        if let Err(e) = s.start_data_job(Request::Import(paths)) {
                            s.fail(e);
                        }
                    }
                    Ok(Ok(_)) => {}
                    Ok(Err(e)) => s.fail(e),
                    Err(e) => s.fail(e),
                }
                cx.notify()
            });
        })
        .detach();
    }
    fn open(&mut self, item: Item) -> Result<()> {
        let Item { kind, path: p } = item;
        match kind {
            Kind::Run => {
                if !p.join("last.ron").exists()
                    && !self.jobs.iter().any(|j| j.output == p)
                    && !p.join("run.lock").exists()
                {
                    return Err("No Turnet run here".into());
                }
                return self.select(p);
            }
            Kind::Dataset => {
                dataset::validate_dataset_path(&p)?;
                self.config.dataset = p;
                self.show(Page::Train);
                return Ok(());
            }
            Kind::Config => {
                self.config = TrainingConfig::load(&p)?;
                self.config_source = Some(p.clone());
                self.config_name = Path::new(&self.ws.label(&p))
                    .file_stem()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned();
                self.show(Page::Train);
            }
        }
        Ok(())
    }
    fn send(&mut self, action: ControlAction) -> Result<()> {
        let run = self.current()?;
        let update = matches!(action, ControlAction::Update).then(|| forms::patch(&self.live));
        let id = format!("ui-{}", stamp());
        let queued = submit_control(
            &run,
            &ControlCommand {
                id: id.clone(),
                action,
                update,
            },
        )?;
        self.drafts.remove(&run);
        self.show(Page::Monitor);
        self.pending.push(Pending {
            run,
            id,
            action,
            queued,
        });
        Ok(())
    }
    fn edit(&mut self, target: Target) {
        let (title, input) = match target {
            Target::Config(Field::Steps)
                if (if self.page == Page::Live {
                    &self.live
                } else {
                    &self.config
                })
                .max_batches_per_epoch
                    == 0 =>
            {
                ("Batch limit", String::new())
            }
            Target::Config(f) => (
                f.label(),
                f.text(if self.page == Page::Live {
                    &self.live
                } else {
                    &self.config
                }),
            ),
            Target::Rename(ref item) => (
                "Rename in workspace",
                Path::new(&self.ws.label(&item.path))
                    .file_stem()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned(),
            ),
            Target::ConfigName => ("Config name", self.config_name.clone()),
            Target::Run(_) => ("New run", unique("run")),
            Target::NewDataset => ("New dataset name", unique("dataset")),
            Target::Dataset => ("Dataset name", self.data_name.clone()),
            Target::RangeStart(i) => (
                "First sequence",
                self.allocations[i].start.unwrap_or(0).to_string(),
            ),
            Target::RangeEnd(i) => (
                "End sequence · exclusive",
                self.allocations[i].end.unwrap_or_default().to_string(),
            ),
        };
        self.edit = Some(Edit::new(target, title, input));
    }
    fn apply(&mut self) -> Result<()> {
        let e = self.edit.as_ref().ok_or("No field selected")?;
        let text = e.input.trim();
        match e.target {
            Target::Config(f) => f.apply(
                if self.page == Page::Live {
                    &mut self.live
                } else {
                    &mut self.config
                },
                text,
            )?,
            Target::Rename(ref item) => {
                self.ws.rename(item, text)?;
                if self.config_source.as_ref() == Some(&item.path) {
                    self.config_name = text.into();
                }
            }
            Target::ConfigName => self.config_name = safe_name(text)?.into(),
            Target::Run(ref selected) => {
                let path = selected.clone().ok_or("Select a saved config first")?;
                let mut config = TrainingConfig::load(&path)?;
                dataset::validate_dataset_path(&config.dataset)?;
                let output = self.ws.fresh(Kind::Run, text)?;
                config.output = output.clone();
                config.validate()?;
                self.start(Task::Train(config), output, Some(path))?;
                self.edit = None;
                return Ok(());
            }
            Target::NewDataset => {
                self.data_name = safe_name(text)?.into();
                self.sources.clear();
                self.allocations.clear();
                self.show(Page::Data);
            }
            Target::Dataset => self.data_name = safe_name(text)?.into(),
            Target::RangeStart(i) | Target::RangeEnd(i) => {
                let a = &mut self.allocations[i];
                let n: usize = text.parse()?;
                let (start, end) = if matches!(e.target, Target::RangeStart(_)) {
                    (n, a.end.unwrap_or_default())
                } else {
                    (a.start.unwrap_or(0), n)
                };
                if start >= end {
                    return Err("End must be greater than start".into());
                }
                if self
                    .sources
                    .get(&a.datasource)
                    .is_some_and(|info| end > info.count)
                {
                    return Err("End exceeds the source sequence count".into());
                }
                a.start = Some(start);
                a.end = Some(end);
            }
        }
        self.edit = None;
        Ok(())
    }
}
impl Studio {
    fn act(&mut self, a: Action, cx: &mut Context<Self>) {
        self.navigating = false;
        if !matches!(&a, Action::ArtifactMenu(_)) {
            self.artifact_menu = None;
        }
        self.edit_error = None;
        if let Err(e) = self.handle(a, cx) {
            if self.edit.is_some() {
                self.edit_error = Some(e.to_string());
            } else {
                self.fail(e);
            }
        }
        cx.notify()
    }
    fn handle(&mut self, a: Action, cx: &mut Context<Self>) -> Result<()> {
        use Action::*;
        let confirming = std::mem::take(&mut self.confirm_abort);
        if self.data_job.is_some()
            && matches!(
                a,
                SaveData
                    | NewDataset
                    | Remove(_)
                    | Split(_)
                    | Edit(Target::RangeStart(_) | Target::RangeEnd(_) | Target::Dataset)
                    | Pick(_)
            )
        {
            return Err("Wait for the dataset operation to finish".into());
        }
        match a {
            Switch(tab) => self.switch(tab)?,
            Close(tab) => self.close_tab(tab)?,
            Action::Page(p) => {
                if p == self::Page::Live {
                    self.live = self
                        .monitor
                        .snapshot
                        .as_ref()
                        .ok_or("Waiting for first checkpoint")?
                        .config
                        .clone()
                }
                if p == self::Page::Live {
                    self.show(p);
                } else {
                    self.switch(Tab::View(p))?;
                }
            }
            Edit(t) => self.edit(t),
            Accept => self.apply()?,
            Cancel => {
                self.workspaces_open = false;
                self.confirm_abort = false;
                self.edit = None;
            }
            Pick(p) => self.picker(p, cx),
            Open(i) => self.open(i)?,
            Workspaces => {
                self.ws.refresh_global()?;
                self.workspaces_open = true;
            }
            ForgetWorkspace(dir) => {
                self.ws.forget_workspace(&dir)?;
            }
            OpenWorkspace(dir) => {
                if !dir.join(".turnet/workspace.ron").is_file() {
                    return Err(format!("Workspace not found in {}", dir.display()).into());
                }
                std::process::Command::new(env::current_exe()?)
                    .current_dir(&dir)
                    .spawn()?;
                self.workspaces_open = false;
            }
            SwitchWorkspace(dir) => {
                if !self.jobs.is_empty() || self.data_job.is_some() {
                    return Err("Finish active work before switching workspaces".into());
                }
                if !dir.join(".turnet/workspace.ron").is_file() {
                    return Err(format!("Workspace not found in {}", dir.display()).into());
                }
                self.ws = Workspace::open(dir, storage::data_dir()?)?;
                self.workspaces_open = false;
                self.config_name = unique("config");
                self.data_name = "My dataset".into();
                self.pending.clear();
                self.page = self::Page::Library;
                self.tabs = vec![Tab::View(self::Page::Library)];
                self.selected = None;
                self.monitor = Monitor::default();
                self.indicators.clear();
                self.drafts.clear();
                self.config = TrainingConfig::default();
                self.config_source = None;
                self.live = TrainingConfig::default();
                self.sources = Sources::new();
                self.allocations.clear();
                self.refresh_indicators();
            }
            ArtifactMenu(path) => {
                self.artifact_menu = (self.artifact_menu.as_ref() != Some(&path)).then_some(path)
            }
            Forget(i) => {
                if self
                    .jobs
                    .iter()
                    .any(|j| j.output == i.path || j.inputs.iter().any(|p| i.references(p)))
                {
                    return Err("A worker is using this entry".into());
                }
                if i.kind == Kind::Run {
                    self.forget_run(&i.path)?;
                } else {
                    self.ws.forget(&i)?;
                    match i.kind {
                        Kind::Config if self.config_source.as_ref() == Some(&i.path) => {
                            self.config_source = None
                        }
                        Kind::Dataset if self.config.dataset == i.path => {
                            self.config.dataset.clear()
                        }
                        _ => {}
                    }
                }
            }
            SelectConfig(path) => {
                if let Some(forms::Edit {
                    target: Target::Run(selected),
                    ..
                }) = &mut self.edit
                {
                    *selected = Some(path);
                }
            }
            NewConfig => {
                self.config = TrainingConfig::default();
                self.config_source = None;
                self.config_name = unique("config");
                self.show(self::Page::Train);
            }
            SaveConfig => {
                let mut c = self.config.clone();
                // Standalone CLI configs need a destination. The desktop prompts on each launch.
                c.output = self.ws.root.join(Kind::Run.folder()).join(unique("run"));
                c.validate()?;
                if !dataset::is_dataset(&c.dataset) {
                    return Err("Select a valid dataset".into());
                }
                let existing = self.ws.items().find(|item| {
                    item.kind == Kind::Config
                        && self.config_source.as_ref() == Some(&item.path)
                        && self.ws.owns(item)
                        && Path::new(&self.ws.label(&item.path)).file_stem()
                            == Some(self.config_name.as_ref())
                });
                let path = match existing {
                    Some(item) => item.path.clone(),
                    None => self.ws.fresh(Kind::Config, &self.config_name)?,
                };
                c.save(&path)?;
                self.ws.register(Kind::Config, path.clone())?;
                self.config_source = Some(path);
            }
            SaveData => {
                let dir = self.ws.fresh(Kind::Dataset, &self.data_name)?;
                self.start_data_job(Request::Save(dir, self.allocations.clone()))?;
            }
            Split(i) => {
                use DatasetSplit::*;
                self.allocations[i].split = match self.allocations[i].split {
                    Train => Validation,
                    Validation => Test,
                    Test => Train,
                };
            }
            Remove(i) => {
                let row = self.allocations.remove(i);
                self.sources.remove(&row.datasource);
            }
            DisableStopping => self.config.early_stopping_patience = None,
            Loss(_) | Sharpen(_) | Optimizer(_) | AllBatches => {
                let c = if self.page == self::Page::Live {
                    &mut self.live
                } else {
                    &mut self.config
                };
                match a {
                    AllBatches => c.max_batches_per_epoch = 0,
                    Loss(loss) => c.loss.function = loss,
                    Sharpen(on) => c.loss.distribution_sharpener = on,
                    Optimizer(o) => c.optimizer = o,
                    _ => unreachable!(),
                }
            }
            Backend(b) => self.config.backend = b.into(),
            ChooseWeights => {
                let receiver = cx.prompt_for_paths(PathPromptOptions {
                    directories: false,
                    files: true,
                    multiple: false,
                    prompt: Some("Choose weights".into()),
                });
                cx.spawn(async move |view, cx| {
                    let result = receiver.await;
                    let _ = view.update(cx, |s, cx| {
                        match result {
                            Ok(Ok(Some(paths))) => {
                                if let Some(path) = paths.into_iter().next() {
                                    s.act(Action::Initialize(path), cx);
                                }
                            }
                            Ok(Ok(None)) => {}
                            Ok(Err(e)) => s.fail(e),
                            Err(e) => s.fail(e),
                        }
                        cx.notify();
                    });
                })
                .detach();
            }
            Initialize(path) => {
                weights::model_file(&path)?;
                self.config.initial_weights = Some(path);
            }
            FromScratch => {
                self.config.initial_weights = None;
            }
            Control(ControlAction::Abort) => self.confirm_abort = true,
            ConfirmAbort(path) => {
                if !confirming || self.selected.as_ref() != Some(&path) || !self.busy() {
                    return Err("This run is no longer active".into());
                }
                let item = Item {
                    kind: Kind::Run,
                    path,
                };
                self.ws.check_removal(&item)?;
                if self
                    .jobs
                    .iter()
                    .any(|job| job.inputs.iter().any(|p| item.references(p)))
                {
                    return Err("A worker is using this run".into());
                }
                self.send(ControlAction::Abort)?;
            }
            CancelRequest | DiscardEpoch => {
                let run = self.current()?;
                let index = self
                    .pending
                    .iter()
                    .position(|p| {
                        p.run == run
                            && matches!(p.action, ControlAction::Pause | ControlAction::Stop)
                    })
                    .ok_or("Request already handled")?;
                let path = self.pending[index]
                    .queued
                    .as_deref()
                    .ok_or("Request already in progress")?;
                let discard = matches!(a, DiscardEpoch);
                revise_control(path, discard)?;
                if discard {
                    self.pending[index].queued = None;
                } else {
                    self.pending.swap_remove(index);
                }
            }
            Control(c) => self.send(c)?,
            Restart => {
                let dir = self.current()?;
                self.start(Task::Resume(dir.clone()), dir, None)?;
            }
            Apply => {
                self.live.validate()?;
                let resume = !self.busy();
                if resume
                    && self
                        .monitor
                        .snapshot
                        .as_ref()
                        .is_some_and(|s| self.live.max_epochs <= s.epoch)
                {
                    return Err("Increase the epoch limit to continue training".into());
                }
                self.send(ControlAction::Update)?;
                if resume {
                    let dir = self.current()?;
                    self.start(Task::Resume(dir.clone()), dir, None)?;
                }
            }
            Export => self.outputs = Some([false; 4]),
            CancelExport => self.outputs = None,
            ToggleOutput(i) => {
                if let Some(flags) = &mut self.outputs {
                    flags[i] = !flags[i];
                }
            }
            ConfirmExport => {
                let [bpk, c, charts, metrics] = self.outputs.ok_or("Choose export formats")?;
                if !(bpk || c || charts || metrics) {
                    return Ok(());
                }
                let dir = self.current()?;
                self.outputs = None;
                self.choose_export(dir, Output([bpk, c, charts, metrics]), cx);
            }
            Band(i) => {
                let count = self
                    .monitor
                    .snapshot
                    .as_ref()
                    .map_or(0, |s| s.config.band_count());
                let selected = self.bands.get_or_insert_with(|| (0..count).collect());
                if let Some(position) = selected.iter().position(|band| *band == i) {
                    selected.remove(position);
                } else {
                    selected.push(i);
                    selected.sort_unstable();
                }
                if selected.len() == count {
                    self.bands = None;
                }
            }
            Focus(m) => self.expanded = m,
            NewDataset => self.edit(Target::NewDataset),
            Refresh => {
                self.ws.refresh_global()?;
                self.ws.refresh_items()?;
                self.monitor = Monitor::default();
                self.poll();
            }
        }
        Ok(())
    }
    fn choose_export(&self, run: PathBuf, output: Output, cx: &mut Context<Self>) {
        let receiver = cx.prompt_for_paths(PathPromptOptions {
            directories: true,
            files: false,
            multiple: false,
            prompt: Some("Export here".into()),
        });
        cx.spawn(async move |view, cx| {
            let result = async {
                let Some(folder) = receiver
                    .await
                    .map_err(|e| e.to_string())?
                    .map_err(|e| e.to_string())?
                    .and_then(|paths| paths.into_iter().next())
                else {
                    return Ok(false);
                };
                cx.background_executor()
                    .spawn(async move { output.write(&run, &folder).map_err(|e| e.to_string()) })
                    .await?;
                Ok::<_, String>(true)
            }
            .await;
            let _ = view.update(cx, |s, cx| {
                match result {
                    Ok(true) => s.completed("Export complete"),
                    Ok(false) => return,
                    Err(e) => s.fail(e),
                }
                cx.notify();
            });
        })
        .detach();
    }
    fn key(&mut self, e: &KeyDownEvent, _: &mut Window, cx: &mut Context<Self>) {
        let key = &e.keystroke;
        if self.workspaces_open {
            if key.key == "escape" {
                self.act(Action::Cancel, cx);
            }
            return;
        }
        if self.outputs.is_some() {
            match key.key.as_str() {
                "escape" => self.act(Action::CancelExport, cx),
                "enter" => self.act(Action::ConfirmExport, cx),
                _ => {}
            }
            return;
        }
        if self.confirm_abort && key.key == "escape" {
            self.confirm_abort = false;
            cx.notify();
            return;
        }
        let k = key.key.as_str();
        if self.edit.is_some() {
            match k {
                "escape" => self.act(Action::Cancel, cx),
                "enter" => self.act(Action::Accept, cx),
                _ => {
                    self.edit.as_mut().unwrap().key(key, cx);
                    cx.notify()
                }
            }
            return;
        }
        if k == "tab" || (self.navigating && matches!(k, "left" | "right" | "up" | "down")) {
            let index = self
                .tabs
                .iter()
                .position(|t| *t == self.active_tab())
                .unwrap_or(0);
            let count = self.tabs.len();
            let backward = matches!(k, "left" | "up") || (k == "tab" && key.modifiers.shift);
            let next = (index + if backward { count - 1 } else { 1 }) % count;
            self.act(Action::Switch(self.tabs[next].clone()), cx);
            self.navigating = true;
        } else if self.navigating && matches!(k, "enter" | "escape") {
            self.navigating = false;
            cx.notify();
        } else if key.modifiers.control || key.modifiers.platform {
            match k {
                "n" => self.act(Action::Page(Page::Train), cx),
                "o" => self.act(Action::Page(Page::Library), cx),
                "s" if self.page == Page::Train => self.act(Action::SaveConfig, cx),
                _ => {}
            }
        } else if k == "escape" {
            self.expanded = None;
            if self.page == Page::Live {
                self.show(Page::Monitor);
            }
            cx.notify()
        }
    }
}
