//! Desktop views dispatch actions to Studio, which owns drafts and worker lifetimes.

use super::*;
use Action as A;
use gpui::{Div, FontWeight, Stateful, div, relative, rgb, rgba};
use plots::{METRICS, Plot};
fn row() -> Div {
    div().flex().items_center().gap_2()
}
fn wrap() -> Div {
    row().flex_wrap()
}
fn stack() -> Div {
    div().flex().flex_col().gap_3().min_w_0()
}
fn box_panel() -> Div {
    stack()
        .bg(rgb(CARD))
        .rounded(px(3.))
        .border_1()
        .border_color(rgb(EDGE))
        .p_4()
        .flex_none()
}
fn text(t: impl Into<String>, color: u32) -> Div {
    div().text_color(rgb(color)).child(t.into())
}
fn hint(t: impl Into<String>) -> Div {
    text(t, MUTED).text_size(px(12.))
}
fn heading(t: impl Into<String>) -> Div {
    text(t, INK)
        .text_size(px(16.))
        .font_weight(FontWeight::SEMIBOLD)
}
fn title(t: impl Into<String>) -> Div {
    text(t, INK)
        .text_size(px(24.))
        .font_weight(FontWeight::BOLD)
}
fn btn(label: impl Into<String>, action: Action, cx: &mut Context<Studio>) -> Stateful<Div> {
    let label = label.into();
    div()
        .id(SharedString::from(format!("{action:?}-{label}")))
        .cursor_pointer()
        .rounded(px(2.))
        .px_3()
        .py_2()
        .bg(rgb(0x233045))
        .text_color(rgb(INK))
        .whitespace_nowrap()
        .text_size(px(13.))
        .font_weight(FontWeight::MEDIUM)
        .hover(|d| d.bg(rgb(0x35465d)))
        .on_click(cx.listener(move |s, _, _, cx| s.act(action.clone(), cx)))
        .child(label)
}
fn tab(
    label: impl Into<String>,
    action: Action,
    active: bool,
    cx: &mut Context<Studio>,
) -> Stateful<Div> {
    btn(label, action, cx)
        .bg(rgb(if active { 0x253e45 } else { PANEL }))
        .text_color(rgb(if active { MINT } else { MUTED }))
}
fn stat(k: &str, v: String, c: u32) -> Div {
    box_panel().p_2().flex_1().gap_1().child(hint(k)).child(
        text(v, c)
            .text_size(px(18.))
            .font_weight(FontWeight::SEMIBOLD),
    )
}
fn pct(v: Option<f64>) -> String {
    v.map_or("—".into(), |n| format!("{:.1}%", 100. * n))
}
fn path_label(p: &Path) -> String {
    if p.as_os_str().is_empty() {
        "No selection".into()
    } else {
        p.display().to_string()
    }
}
fn progress(f: f32, color: u32) -> Div {
    div()
        .w_full()
        .rounded_full()
        .overflow_hidden()
        .bg(rgb(EDGE))
        .h(px(5.))
        .child(div().h_full().bg(rgb(color)).w(relative(f.clamp(0., 1.))))
}
impl Studio {
    fn primary(&self, t: &str, a: Action, cx: &mut Context<Self>) -> Stateful<Div> {
        btn(t, a, cx).bg(rgb(MINT)).text_color(rgb(BG))
    }
    fn run_dot(&self, path: &Path) -> Div {
        let state = self.indicators.get(path);
        let active = state.is_some_and(|s| s.active) || self.jobs.iter().any(|j| j.output == path);
        let color = match (active, state.and_then(|s| s.status)) {
            (true, Some(RunStatus::Paused)) => 0xffdf52,
            (true, _) => 0x50da83,
            (_, Some(RunStatus::Completed | RunStatus::EarlyStopped)) => 0xffffff,
            _ => 0xff9145,
        };
        div().flex_none().size(px(6.)).rounded_full().bg(rgb(color))
    }
    fn tab_bar(&self, cx: &mut Context<Self>) -> Div {
        let current = self.active_tab();
        let mut tabs = wrap().flex_1().min_w_0();
        for item in self.tabs.iter().skip(1) {
            let label = match item {
                Tab::Run(path) => self.ws.label(path),
                Tab::View(page) => PAGES
                    .iter()
                    .find(|(p, _)| p == page)
                    .map_or("Run", |(_, label)| *label)
                    .into(),
            };
            let active = item == &current;
            tabs = tabs.child(
                row()
                    .gap_0()
                    .rounded(px(2.))
                    .bg(rgb(if active { 0x253e45 } else { PANEL }))
                    .hover(|d| d.bg(rgb(0x35465d)))
                    .child(
                        row()
                            .id(SharedString::from(format!("switch-{item:?}")))
                            .cursor_pointer()
                            .px_2()
                            .py_1()
                            .rounded(px(2.))
                            .max_w(px(200.))
                            .on_click(cx.listener({
                                let item = item.clone();
                                move |s, _, _, cx| s.act(A::Switch(item.clone()), cx)
                            }))
                            .when_some(
                                match item {
                                    Tab::Run(path) => Some(path),
                                    _ => None,
                                },
                                |r, path| r.child(self.run_dot(path)),
                            )
                            .child(
                                text(label, if active { MINT } else { MUTED })
                                    .font_weight(FontWeight::MEDIUM)
                                    .min_w_0()
                                    .truncate(),
                            ),
                    )
                    .child(
                        btn("×", A::Close(item.clone()), cx)
                            .bg(rgba(0x00000000))
                            .text_color(rgb(MUTED))
                            .hover(|d| d.text_color(rgb(INK)))
                            .px_2(),
                    ),
            );
        }
        row()
            .flex_none()
            .bg(rgb(PANEL))
            .border_b_1()
            .border_color(rgb(EDGE))
            .px_0()
            .py_0()
            .child(tabs)
    }
    fn bottom_bar(&self, cx: &mut Context<Self>) -> Div {
        row()
            .flex_none()
            .bg(rgb(PANEL))
            .border_t_1()
            .border_color(rgb(EDGE))
            .px_4()
            .py_0()
            .child(
                btn("⌂", A::Page(Page::Library), cx)
                    .bg(rgb(PANEL))
                    .text_color(rgb(if self.page == Page::Library {
                        MINT
                    } else {
                        MUTED
                    }))
                    .text_size(px(18.))
                    .px_2()
                    .py_0(),
            )
            .child(div().flex_1())
            .child(hint(format!(
                "{} workers · {}",
                self.jobs.len(),
                self.config.backend
            )))
            .child(
                btn("↻", A::Refresh, cx)
                    .bg(rgb(PANEL))
                    .text_color(rgb(MUTED))
                    .border_1()
                    .border_color(rgb(PANEL))
                    .py_0(),
            )
            .child(
                btn("Change workspace", A::Workspaces, cx)
                    .py_0()
                    .px_2()
                    .bg(rgb(PANEL))
                    .text_color(rgb(MUTED))
                    .hover(|d| d.text_color(rgb(INK))),
            )
    }
    fn can_export_weights(&self, dir: &Path) -> bool {
        let indicator = self.indicators.get(dir);
        let active =
            self.jobs.iter().any(|j| j.output == dir) || indicator.is_some_and(|s| s.active);
        dir.join("model.bpk").is_file()
            || (dir.join("last.ron").is_file()
                && (!active || indicator.is_some_and(|s| s.status == Some(RunStatus::Paused))))
    }
    fn monitor_view(&self, cx: &mut Context<Self>) -> Div {
        let Some(dir) = self.selected.as_ref() else {
            return self.train(cx);
        };
        let s = self.monitor.snapshot.as_ref();
        let busy = self.busy();
        let paused = s.is_some_and(|s| s.status == RunStatus::Paused);
        let mut controls = wrap().gap_1();
        if busy {
            if let Some(request) = self.pending.iter().find(|p| {
                &p.run == dir && matches!(p.action, ControlAction::Pause | ControlAction::Stop)
            }) {
                controls = controls.child(hint(format!("{:?} requested", request.action)));
                if request.queued.as_ref().is_some_and(|path| path.is_file()) {
                    controls = controls
                        .child(btn("Cancel request", A::CancelRequest, cx))
                        .child(
                            btn("Discard epoch now", A::DiscardEpoch, cx).text_color(rgb(AMBER)),
                        );
                }
            } else if s.is_some_and(|s| matches!(s.status, RunStatus::Running | RunStatus::Paused))
            {
                let (t, c) = if paused {
                    ("▶  Continue", ControlAction::Resume)
                } else {
                    ("Ⅱ  Pause", ControlAction::Pause)
                };
                controls = controls
                    .child(btn(t, A::Control(c), cx))
                    .child(btn("⚙  Update", A::Page(Page::Live), cx))
                    .child(btn("■  Stop", A::Control(ControlAction::Stop), cx));
            }
            controls = controls
                .child(btn("×  Abort", A::Control(ControlAction::Abort), cx).text_color(rgb(RED)));
        } else if s.is_some() {
            controls = controls
                .when(s.is_some_and(|s| s.epoch < s.config.max_epochs), |d| {
                    d.child(btn("▶  Resume", A::Restart, cx))
                })
                .child(btn("✎  Edit & resume", A::Page(Page::Live), cx));
        }
        controls = controls.child(btn("↓  Export", A::Export, cx));
        let mut body = stack().gap_2();
        if let Some(e) = &self.monitor.error {
            body = body.child(text(e, RED))
        }
        let status = s
            .map(|v| {
                if !busy && matches!(v.status, RunStatus::Running | RunStatus::Paused) {
                    "Interrupted".into()
                } else {
                    format!("{:?}", v.status)
                }
            })
            .unwrap_or_else(|| {
                if busy {
                    "Starting".into()
                } else {
                    "No checkpoint".into()
                }
            });
        let mut panel = box_panel().gap_1().p_2();
        let mut info = row().child(self.run_dot(dir)).child(text(status, INK));
        if let Some(s) = s {
            info = info.child(hint(format!(
                "Epoch {} / {}    ·    {}    ·    {} s",
                s.epoch,
                s.config.max_epochs,
                s.config.backend,
                s.config.horizon_summary()
            )));
        }
        panel = panel.child(wrap().justify_between().child(info).child(controls));
        if let Some(p) = &self.monitor.progress {
            panel = panel.child(
                wrap()
                    .justify_between()
                    .child(hint(format!("{}    ·    {}", p.phase, p.detail)))
                    .child(hint(format!(
                        "{} / {}   ·   {:.1}s elapsed{}",
                        p.completed,
                        p.total,
                        p.elapsed_seconds,
                        p.remaining_seconds
                            .filter(|_| busy)
                            .map_or(String::new(), |n| format!("   ·   {n:.0}s left"))
                    ))),
            );
            if busy && p.total > 0 {
                panel = panel.child(progress(p.completed as f32 / p.total as f32, LILAC))
            }
        }
        body = body.child(panel);
        let Some(s) = s else {
            return body.child(hint(if busy {
                "Loading observations and fitting normalization…"
            } else {
                "No checkpoint is available."
            }));
        };
        let best = s
            .stopping
            .best_epoch
            .and_then(|epoch| s.history.iter().find(|record| record.epoch == epoch))
            .or_else(|| s.history.last());
        let val = best.and_then(|e| e.validation.as_ref());
        body = body.child(
            div()
                .flex()
                .gap_2()
                .child(stat(
                    "Train loss",
                    best.map_or("—".into(), |r| format!("{:.4}", r.train.loss)),
                    MINT,
                ))
                .child(stat(
                    "Validation loss",
                    val.map_or("—".into(), |r| format!("{:.4}", r.loss)),
                    LILAC,
                ))
                .child(stat(
                    "Balanced accuracy",
                    pct(val.and_then(|v| v.balanced_accuracy)),
                    INK,
                ))
                .child(stat(
                    "Best validation epoch",
                    s.stopping
                        .best_epoch
                        .map_or("—".into(), |e| format!("●  {e}")),
                    AMBER,
                )),
        );
        let mut bands = wrap().gap_1();
        for (i, pair) in s.config.horizon_boundaries_seconds.windows(2).enumerate() {
            let checked = self
                .bands
                .as_ref()
                .is_none_or(|selected| selected.contains(&i));
            bands = bands.child(tab(
                format!(
                    "{} {}–{} s",
                    if checked { "☑" } else { "☐" },
                    pair[0],
                    pair[1]
                ),
                A::Band(i),
                checked,
                cx,
            ))
        }
        body = body.child(bands);
        let plot = |m| {
            Plot::new(
                &s.history,
                m,
                self.bands.as_deref(),
                s.config.band_count(),
                s.stopping.best_epoch,
            )
        };
        if let Some(m) = self.expanded {
            body = body
                .child(
                    wrap()
                        .child(btn("←", A::Focus(None), cx))
                        .children(METRICS.map(|v| tab(v.title(), A::Focus(Some(v)), m == v, cx))),
                )
                .child(
                    div()
                        .flex()
                        .flex_none()
                        .child(chart::chart(plot(m), 410., cx)),
                );
        } else {
            for pair in METRICS.chunks(2) {
                let mut charts = div().flex().gap_2().flex_none().gap_3();
                for &m in pair {
                    charts = charts.child(
                        div()
                            .flex()
                            .flex_1()
                            .min_w_0()
                            .id(SharedString::from(m.title()))
                            .cursor_pointer()
                            .on_click(cx.listener(move |s, _, _, cx| s.act(A::Focus(Some(m)), cx)))
                            .child(chart::chart(plot(m), 200., cx)),
                    );
                }
                body = body.child(charts);
            }
        }
        body
    }
}
impl Studio {
    fn fields(&self, name: &str, fields: &[Field], cx: &mut Context<Self>) -> Div {
        let c = if self.page == Page::Live {
            &self.live
        } else {
            &self.config
        };
        let mut group = box_panel().child(heading(name));
        use Field::*;
        let fields = fields
            .iter()
            .copied()
            .filter(|f| match f {
                Strength | Target => c.loss.distribution_sharpener,
                Delta | Warmup => c.early_stopping_patience.is_some(),
                _ => true,
            })
            .collect::<Vec<_>>();
        for pair in fields.chunks(2) {
            let mut r = row().gap_4();
            for &f in pair {
                let mut field = stack().gap_1().flex_1().child(hint(f.label()));
                field = match f {
                    Function => {
                        let focal = matches!(c.loss.function, LossFunction::Focal { .. });
                        let mut options = wrap()
                            .child(tab(
                                "Binary cross entropy",
                                A::Loss(LossFunction::BinaryCrossEntropy),
                                !focal,
                                cx,
                            ))
                            .child(tab(
                                "Focal",
                                A::Loss(if focal {
                                    c.loss.function
                                } else {
                                    LossFunction::Focal { gamma: 2. }
                                }),
                                focal,
                                cx,
                            ));
                        if focal {
                            options = options.child(btn(
                                format!("Gamma  {}", Gamma.text(c)),
                                A::Edit(forms::Target::Config(Gamma)),
                                cx,
                            ));
                        }
                        field.child(options)
                    }
                    Sharp => field.child(
                        row()
                            .child(tab(
                                "Off",
                                A::Sharpen(false),
                                !c.loss.distribution_sharpener,
                                cx,
                            ))
                            .child(tab(
                                "On",
                                A::Sharpen(true),
                                c.loss.distribution_sharpener,
                                cx,
                            )),
                    ),
                    Steps => field.child(
                        row()
                            .child(tab("All", A::AllBatches, c.max_batches_per_epoch == 0, cx))
                            .child(tab(
                                if c.max_batches_per_epoch == 0 {
                                    "Set limit…".into()
                                } else {
                                    c.max_batches_per_epoch.to_string()
                                },
                                A::Edit(forms::Target::Config(Steps)),
                                c.max_batches_per_epoch != 0,
                                cx,
                            )),
                    ),
                    Patience => field.child(
                        row()
                            .child(tab(
                                "Off",
                                A::DisableStopping,
                                c.early_stopping_patience.is_none(),
                                cx,
                            ))
                            .child(tab(
                                c.early_stopping_patience
                                    .map(|n| format!("{n} epochs"))
                                    .unwrap_or_else(|| "Set epochs…".into()),
                                A::Edit(forms::Target::Config(Patience)),
                                c.early_stopping_patience.is_some(),
                                cx,
                            )),
                    ),
                    _ => {
                        let mut label = f.text(c);
                        if label.is_empty() {
                            label = if f == Weights {
                                "Equal weights"
                            } else {
                                "Unset"
                            }
                            .into()
                        }
                        field.child(btn(label, A::Edit(forms::Target::Config(f)), cx).truncate())
                    }
                };
                r = r.child(field);
            }
            if pair.len() == 1 {
                r = r.child(if pair == [Seed] {
                    self.optimizer(c, cx)
                } else {
                    div().flex_1()
                })
            }
            group = group.child(r)
        }
        group
    }
    fn train(&self, cx: &mut Context<Self>) -> Div {
        let live = self.page == Page::Live;
        let c = if live { &self.live } else { &self.config };
        let mut body = stack();
        if live {
            body = body
                .child(
                    wrap()
                        .justify_between()
                        .child(title("Update at epoch boundary"))
                        .child(self.primary(
                            if self.busy() {
                                "Apply updates"
                            } else {
                                "Apply & resume"
                            },
                            A::Apply,
                            cx,
                        )),
                )
                .child(hint(
                    "Changing the optimizer resets its accumulated moments.",
                ))
                .child(self.fields("Live parameters", forms::LIVE, cx))
        } else {
            body = body.child(
                box_panel()
                    .gap_4()
                    .child(
                        wrap()
                            .justify_between()
                            .gap_3()
                            .child(
                                row().min_w_0().child(hint("Config name")).child(
                                    btn(self.config_name.clone(), A::Edit(Target::ConfigName), cx)
                                        .bg(rgb(BG))
                                        .border_1()
                                        .border_color(rgb(EDGE))
                                        .max_w(px(320.))
                                        .truncate(),
                                ),
                            )
                            .child(self.primary("Save", A::SaveConfig, cx)),
                    )
                    .child(div().h(px(1.)).bg(rgb(EDGE)))
                    .child(self.saved_datasets(cx))
                    .child(
                        wrap()
                            .child(btn("Initialize from weights…", A::ChooseWeights, cx))
                            .when_some(c.initial_weights.as_ref(), |d, p| {
                                d.child(hint(self.ws.label(p))).child(btn(
                                    "Clear",
                                    A::FromScratch,
                                    cx,
                                ))
                            }),
                    ),
            );
        }
        if live {
            return body.child(self.optimizer(c, cx));
        }
        let mut choices = wrap().child(hint("Backend"));
        for &backend in available_backends() {
            choices = choices.child(tab(backend, A::Backend(backend), backend == c.backend, cx))
        }
        for (b, f) in [("cuda", Field::Cuda), ("rocm", Field::Rocm)] {
            if c.backend == b {
                choices = choices.child(btn(
                    format!("Device {}", f.text(c)),
                    A::Edit(Target::Config(f)),
                    cx,
                ))
            }
        }
        body = body.child(choices);
        for &(t, fields) in forms::GROUPS {
            body = body.child(self.fields(t, fields, cx))
        }
        body
    }
    fn optimizer(&self, c: &TrainingConfig, cx: &mut Context<Self>) -> Div {
        let mut choices = wrap();
        for opt in [
            OptimizerKind::Adam,
            OptimizerKind::AdamW,
            OptimizerKind::Sgd,
        ] {
            choices = choices.child(tab(
                format!("{opt:?}"),
                A::Optimizer(opt),
                opt == c.optimizer,
                cx,
            ))
        }
        stack()
            .gap_1()
            .flex_1()
            .child(hint("Optimizer"))
            .child(choices)
    }
    fn saved_datasets(&self, cx: &mut Context<Self>) -> Div {
        let mut panel = stack().gap_2().child(
            row()
                .justify_between()
                .child(heading("Saved datasets"))
                .when(self.page == Page::Data, |r| {
                    r.child(btn("+", A::NewDataset, cx))
                })
                .when(self.page == Page::Train, |d| {
                    d.child(btn("Create dataset", A::Page(Page::Data), cx))
                }),
        );
        let mut list = stack()
            .gap_1()
            .id("saved-datasets")
            .max_h(px(210.))
            .overflow_y_scroll();
        let mut empty = true;
        let mut selected_in_list = false;
        for item in self.ws.items().filter(|item| item.kind == Kind::Dataset) {
            empty = false;
            let selected = self.config.dataset == item.path;
            selected_in_list |= selected;
            let action = A::Open(item.clone());
            list = list.child(
                row()
                    .id(SharedString::from(format!(
                        "dataset-{}",
                        item.path.display()
                    )))
                    .flex_none()
                    .cursor_pointer()
                    .rounded(px(2.))
                    .px_3()
                    .py_2()
                    .bg(rgb(if selected { 0x253e45 } else { PANEL }))
                    .hover(|d| d.bg(rgb(0x35465d)))
                    .on_click(cx.listener(move |s, _, _, cx| s.act(action.clone(), cx)))
                    .child(
                        stack()
                            .gap_0()
                            .flex_1()
                            .child(text(self.ws.label(&item.path), INK).truncate())
                            .child(hint(path_label(&item.path)).truncate()),
                    )
                    .child(text(
                        if selected {
                            "Selected"
                        } else if self.page == Page::Data {
                            "Use for training"
                        } else {
                            "Select"
                        },
                        MINT,
                    )),
            );
        }
        if !selected_in_list && !self.config.dataset.as_os_str().is_empty() {
            panel = panel.child(
                hint(format!(
                    "Current dataset · {}",
                    path_label(&self.config.dataset)
                ))
                .truncate(),
            );
        }
        if empty {
            panel.child(hint(
                "No saved datasets yet. Add a source and assign the three splits in Datasets.",
            ))
        } else {
            panel.child(list)
        }
    }
    fn data_page(&self, cx: &mut Context<Self>) -> Div {
        let mut d = stack().child(box_panel().child(self.saved_datasets(cx)))
            .child(wrap().child(heading("Sequence sources"))
                .child(btn("Add files…", A::Pick(Pick::File),cx))
                .child(btn("Add folders…", A::Pick(Pick::Folder),cx)))
            .child(hint("Click a split to cycle train, validation and test. Sequence numbers start at zero. Until is excluded."));
        for (i, a) in self.allocations.iter().enumerate() {
            d = d.child(
                row()
                    .bg(rgb(CARD))
                    .p_3()
                    .rounded(px(2.))
                    .child(btn("-", A::Remove(i), cx))
                    .child(
                        text(
                            self.sources
                                .get(&a.datasource)
                                .and_then(|info| info.origin.as_deref())
                                .map(name)
                                .unwrap_or_else(|| name(&a.datasource)),
                            INK,
                        )
                        .flex_1()
                        .truncate(),
                    )
                    .child(btn(format!("{:?}", a.split), A::Split(i), cx).text_color(rgb(MINT)))
                    .child(hint("From"))
                    .child(btn(
                        a.start.unwrap_or(0).to_string(),
                        A::Edit(Target::RangeStart(i)),
                        cx,
                    ))
                    .child(hint("Until"))
                    .child(btn(
                        a.end.unwrap_or_default().to_string(),
                        A::Edit(Target::RangeEnd(i)),
                        cx,
                    )),
            )
        }
        d.child(
            wrap()
                .child(hint("Output name"))
                .child(btn(self.data_name.clone(), A::Edit(Target::Dataset), cx))
                .child(self.primary("Save dataset", A::SaveData, cx)),
        )
    }
    fn library(&self, cx: &mut Context<Self>) -> Div {
        let mut columns = div().flex().flex_1().min_h_0().gap_4();
        for (kind, label, create) in [
            (Kind::Run, "Runs", A::Edit(Target::Run(None))),
            (Kind::Dataset, "Datasets", A::NewDataset),
            (Kind::Config, "Configs", A::NewConfig),
        ] {
            let mut items = self.ws.items().filter(|i| i.kind == kind).peekable();
            let mut list = stack()
                .gap_2()
                .id(SharedString::from(format!("list-{label}")))
                .flex_1()
                .min_h_0()
                .overflow_y_scroll();
            if items.peek().is_none() {
                list = list.child(hint(format!("No {} yet", kind.folder())).p_3());
            }
            for i in items {
                let item = i.clone();
                list = list.child(
                    // Keep the opener, dots and menu in disjoint layout boxes. Absolute
                    // overlays let GPUI dispatch clicks to the card underneath.
                    stack()
                        .gap_0()
                        .flex_none()
                        .bg(rgb(CARD))
                        .rounded(px(3.))
                        .child(
                            row()
                                .items_start()
                                .flex_none()
                                .gap_1()
                                .rounded(px(2.))
                                .bg(rgb(CARD))
                                .hover(|d| d.bg(rgb(0x233045)))
                                .child(
                                    stack()
                                        .gap_1()
                                        .p_3()
                                        .id(SharedString::from(format!(
                                            "artifact-{label}-{}",
                                            i.path.display()
                                        )))
                                        .flex_1()
                                        .min_w_0()
                                        .cursor_pointer()
                                        .on_click(cx.listener(move |s, _, _, cx| {
                                            s.act(A::Open(item.clone()), cx)
                                        }))
                                        .child(
                                            row()
                                                .when(kind == Kind::Run, |r| {
                                                    r.child(self.run_dot(&i.path))
                                                })
                                                .child(
                                                    text(self.ws.label(&i.path), INK)
                                                        .min_w_0()
                                                        .truncate(),
                                                ),
                                        )
                                        .child(
                                            hint(path_label(&storage::stored_path(
                                                &self.ws.root,
                                                &i.path,
                                            )))
                                            .truncate(),
                                        ),
                                )
                                .child(
                                    div()
                                        .id(SharedString::from(format!(
                                            "artifact-menu-{}",
                                            i.path.display()
                                        )))
                                        .on_click(cx.listener({
                                            let path = i.path.clone();
                                            move |s, _, _, cx| {
                                                cx.stop_propagation();
                                                s.act(A::ArtifactMenu(path.clone()), cx);
                                            }
                                        }))
                                        .flex_none()
                                        .mt(px(3.))
                                        .mr(px(3.))
                                        .w(px(32.))
                                        .h(px(30.))
                                        .flex()
                                        .items_center()
                                        .justify_center()
                                        .cursor_pointer()
                                        .text_size(px(18.))
                                        .text_color(rgb(MUTED))
                                        .hover(|d| d.text_color(rgb(INK)))
                                        .child("⋯"),
                                ),
                        )
                        .when(self.artifact_menu.as_ref() == Some(&i.path), |card| {
                            card.child(
                                row()
                                    .justify_end()
                                    .p_1()
                                    .when(self.ws.owns(i), |menu| {
                                        menu.child(btn(
                                            "Rename",
                                            A::Edit(Target::Rename(i.clone())),
                                            cx,
                                        ))
                                    })
                                    .child(btn("Remove", A::Forget(i.clone()), cx)),
                            )
                        }),
                );
            }
            columns = columns.child(
                stack()
                    .flex_1()
                    .min_h_0()
                    .bg(rgb(PANEL))
                    .rounded(px(3.))
                    .p_3()
                    .child(
                        wrap()
                            .justify_between()
                            .child(heading(label))
                            .child(btn("+", create, cx).py_1()),
                    )
                    .child(list),
            );
        }
        stack().h_full().child(columns)
    }
    fn workspace_popup(&self, cx: &mut Context<Self>) -> Div {
        let busy = !self.jobs.is_empty() || self.data_job.is_some();
        let mut list = stack().id("workspaces").max_h(px(350.)).overflow_y_scroll();
        for dir in &self.ws.global.workspaces {
            let current = self.ws.root.parent() == Some(dir.as_path());
            let mut line = row()
                .flex_none()
                .child(hint(path_label(dir)).min_w_0().flex_1().truncate());
            if current {
                line = line.child(text("Current", MINT));
            } else {
                if !busy {
                    line = line.child(btn("Switch here", A::SwitchWorkspace(dir.clone()), cx));
                }
                line = line.child(btn("Open in new window", A::OpenWorkspace(dir.clone()), cx));
            }
            list = list.child(line.child(btn("Forget", A::ForgetWorkspace(dir.clone()), cx)));
        }
        div().absolute().inset_0().bg(rgba(0x060a13cf)).occlude().flex().justify_center().items_center()
            .child(box_panel().w(px(800.))
                .child(row().justify_between().child(heading("Change workspace")).child(btn("×", A::Cancel, cx)))
                .child(list)
                .when(busy, |p| p.child(hint("Finish active work before switching in this window.")))
                .child(hint("Launch Turnet from another directory to add it. Switching closes unsaved drafts.")))
    }
    fn abort_popup(&self, cx: &mut Context<Studio>) -> Div {
        let Some(dir) = self.selected.as_ref() else {
            return div();
        };
        div()
            .absolute()
            .inset_0()
            .bg(rgba(0x060a13cf))
            .occlude()
            .flex()
            .justify_center()
            .items_center()
            .child(
                box_panel()
                    .w(px(420.))
                    .p_5()
                    .gap_4()
                    .child(heading("Abort training?"))
                    .child(text(
                        format!(
                            "Abort {} and delete its checkpoints and results?",
                            self.ws.label(dir)
                        ),
                        INK,
                    ))
                    .child(
                        row()
                            .justify_end()
                            .child(btn("Cancel", A::Cancel, cx))
                            .child(
                                btn("Abort and delete", A::ConfirmAbort(dir.clone()), cx)
                                    .bg(rgb(RED))
                                    .text_color(rgb(BG)),
                            ),
                    ),
            )
    }
    fn export_popup(&self, flags: &[bool; 4], cx: &mut Context<Self>) -> Div {
        let weights = self
            .selected
            .as_deref()
            .is_some_and(|dir| self.can_export_weights(dir));
        let results = self
            .monitor
            .snapshot
            .as_ref()
            .is_some_and(|s| !s.history.is_empty());
        let mut panel = box_panel().w(px(360.)).p_5().child(heading("Export run"));
        for (i, (label, available)) in [
            ("BPK weights", weights),
            ("C weights", weights),
            ("Charts · SVG", results),
            ("Metrics · CSV and RON", results),
        ]
        .into_iter()
        .enumerate()
        {
            let checked = flags[i];
            let option = row()
                .id(("export-option", i))
                .rounded(px(2.))
                .p_2()
                .child(
                    div()
                        .size(px(16.))
                        .rounded_sm()
                        .border_1()
                        .border_color(rgb(if checked { MINT } else { MUTED }))
                        .flex()
                        .items_center()
                        .justify_center()
                        .when(checked, |d| d.bg(rgb(MINT)).child(text("✓", BG))),
                )
                .child(text(label, if available { INK } else { MUTED }));
            panel = panel.child(if available {
                option
                    .cursor_pointer()
                    .hover(|d| d.bg(rgb(PANEL)))
                    .on_click(cx.listener(move |s, _, _, cx| s.act(A::ToggleOutput(i), cx)))
            } else {
                option.opacity(0.55)
            });
        }
        if !weights {
            panel = panel.child(hint(
                "Weight export needs a paused or finished run with a checkpoint.",
            ));
        }
        if !results {
            panel = panel.child(hint("Charts and metrics need a completed epoch."));
        }
        panel = panel.child(
            row()
                .justify_end()
                .child(btn("Cancel", A::CancelExport, cx))
                .child(if flags.iter().any(|f| *f) {
                    self.primary("Export", A::ConfirmExport, cx)
                        .into_any_element()
                } else {
                    text("Export", MUTED).px_3().py_2().into_any_element()
                }),
        );
        div()
            .absolute()
            .inset_0()
            .bg(rgba(0x060a13cf))
            .occlude()
            .flex()
            .justify_center()
            .items_center()
            .child(panel)
    }
    fn run_configs(&self, selected: Option<&Path>, cx: &mut Context<Self>) -> Div {
        let mut configs = self
            .ws
            .items()
            .filter(|item| item.kind == Kind::Config)
            .peekable();
        if configs.peek().is_none() {
            return hint("Save a training config in the Configs column before starting a run.");
        }
        let mut choices = stack()
            .gap_1()
            .id("run-configs")
            .max_h(px(220.))
            .overflow_y_scroll();
        for config in configs {
            let active = selected == Some(config.path.as_path());
            let label = self.ws.label(&config.path);
            choices = choices.child(
                tab(
                    format!("{}  {label}", if active { "●" } else { "○" }),
                    A::SelectConfig(config.path.clone()),
                    active,
                    cx,
                )
                .flex_none()
                .truncate(),
            );
        }
        stack().gap_2().child(hint("Saved config")).child(choices)
    }
    fn dialog(&self, e: &Edit, cx: &mut Context<Self>) -> Div {
        let mut input = row()
            .gap_0()
            .overflow_hidden()
            .bg(rgb(BG))
            .border_1()
            .border_color(rgb(MINT))
            .rounded(px(2.))
            .p_3();
        if e.selected {
            input = input.child(text(&e.input, INK).bg(rgb(0x364e71)))
        } else {
            input = input
                .child(text(&e.input[..e.cursor], INK))
                .child(div().bg(rgb(MINT)).w(px(2.)).h(px(18.)))
                .child(text(&e.input[e.cursor..], INK))
        }
        div()
            .absolute()
            .inset_0()
            .bg(rgba(0x060a13cf))
            .occlude()
            .flex()
            .justify_center()
            .items_center()
            .child(
                box_panel()
                    .w(px(560.))
                    .gap_4()
                    .p_5()
                    .child(heading(&e.title))
                    .when(matches!(e.target, Target::Run(_)), |panel| panel.child(hint("Run name")))
                    .child(input)
                    .when_some(match &e.target { Target::Run(selected) => Some(selected.as_deref()), _ => None },
                        |panel, selected| panel.child(self.run_configs(selected,cx)))
                    .when_some(match e.target {
                        Target::NewDataset if !self.allocations.is_empty() => Some("Starting a new dataset replaces the current draft. Saved datasets are kept."),
                        Target::Rename(_) => Some("Changes the workspace name only. The file path stays the same."),
                        Target::Config(Field::Weights)=>Some("One multiplier per band, separated by commas. Leave blank for equal weights."),
                        Target::Config(Field::Horizons)=>Some("Enter increasing boundaries in seconds, for example 10, 20, 30."),
                        _=>None
                    },|d,help|d.child(hint(help)))
                    .child(if let Some(error) = &self.edit_error {
                        text(error, RED)
                    } else {
                        hint(match e.target {
                            Target::Run(None) => "Select a config to start training.",
                            Target::Run(Some(_)) => "Enter to start   ·   Esc to cancel",
                            _ => "Enter to apply   ·   Esc to cancel   ·   Ctrl + A selects all",
                        })
                    })
                    .child(
                        row()
                            .justify_end()
                            .child(btn("Cancel", A::Cancel, cx))
                            .when(matches!(e.target, Target::Run(None)), |d| d.child(text("Start training", MUTED).px_3().py_2().bg(rgb(PANEL)).rounded(px(2.))))
                            .when(!matches!(e.target, Target::Run(None)), |d| d.child(self.primary(if matches!(e.target, Target::Run(_)) { "Start training" } else { "Apply" }, A::Accept, cx))),
                    ),
            )
    }
}
impl Render for Studio {
    fn render(&mut self, _w: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let body = match self.page {
            Page::Monitor => self.monitor_view(cx),
            Page::Train | Page::Live => self.train(cx),
            Page::Data => self.data_page(cx),
            Page::Library => self.library(cx),
        };
        div()
            .relative()
            .track_focus(&self.focus)
            .on_key_down(cx.listener(Self::key))
            .flex()
            .size_full()
            .text_size(px(13.))
            .text_color(rgb(INK))
            .bg(rgb(BG))
            .flex_col()
            .when(self.tabs.len() > 1, |d| d.child(self.tab_bar(cx)))
            .child(
                stack()
                    .gap_0()
                    .flex_1()
                    .min_h_0()
                    .child(
                        div()
                            .id(SharedString::from(format!(
                                "body-{:?}-{:?}",
                                self.page,
                                self.active_tab()
                            )))
                            .overflow_y_scroll()
                            .flex_1()
                            .p_6()
                            .child(body),
                    )
                    .when_some(self.data_job.as_ref(), |d, job| {
                        let (label, fraction) = job.progress();
                        d.child(
                            stack()
                                .flex_none()
                                .bg(rgb(PANEL))
                                .gap_2()
                                .px_4()
                                .py_3()
                                .child(
                                    row()
                                        .justify_between()
                                        .child(text(label, INK).flex_1().truncate())
                                        .child(text(format!("{:.0}%", 100. * fraction), MINT)),
                                )
                                .child(progress(fraction, MINT)),
                        )
                    }),
            )
            .child(self.bottom_bar(cx))
            .when(self.workspaces_open, |d| d.child(self.workspace_popup(cx)))
            .when_some(
                self.notification.as_ref(),
                |d, (message, error, started)| {
                    let elapsed = started.elapsed().as_secs_f32();
                    let opacity = ((5.0 - elapsed) / 0.9).clamp(0.0, 1.0);
                    let color = if *error { RED } else { MINT };
                    d.child(
                        div()
                            .absolute()
                            .right(px(20.))
                            .bottom(px(60.))
                            .max_w(px(520.))
                            .px_4()
                            .py_3()
                            .rounded(px(2.))
                            .border_1()
                            .border_color(rgb(EDGE).opacity(opacity))
                            .bg(rgb(CARD).opacity(opacity))
                            .text_color(rgb(color).opacity(opacity))
                            .child(message.clone()),
                    )
                },
            )
            .when(self.confirm_abort, |d| d.child(self.abort_popup(cx)))
            .when_some(self.outputs.as_ref(), |d, flags| {
                d.child(self.export_popup(flags, cx))
            })
            .when_some(self.edit.as_ref(), |d, e| d.child(self.dialog(e, cx)))
    }
}
