# turnet_app

Turnet's GPUI desktop app and command-line trainer share one executable. Use it to compile labeled sensor sequences, train the [Turnet model](../turnet/README.md) and export weights or reports.

## Build the app

Build on the target OS. Install a recent stable Rust toolchain with Cargo and a native linker. Run the commands below from the repository root. Cargo uses the checked-in lockfile.

| Platform | Native prerequisites | Window support selected by Cargo |
| --- | --- | --- |
| Linux | C/C++ toolchain, pkg-config, development files for Wayland, X11/XCB, xkbcommon and fonts, working graphics driver | Wayland and X11 |
| FreeBSD | Native compiler, pkgconf, Wayland, X11/XCB, xkbcommon and font development packages | Wayland and X11 |
| macOS | Xcode command line tools and macOS SDK | Native GPUI with font-kit |
| Windows | Rust MSVC toolchain, Visual Studio C++ Build Tools and Windows SDK | Native GPUI with Windows manifest |

For example, on Debian or Ubuntu a starting set of native dependencies is

```sh
sudo apt install build-essential pkg-config cmake clang libwayland-dev libx11-dev libxcb1-dev libxkbcommon-dev libxkbcommon-x11-dev libfontconfig1-dev libfreetype-dev libvulkan1
```

For the default CPU build, run

```sh
cargo build --locked --release -p turnet_app
```

The executable is `target/release/turnet_app` or `target\release\turnet_app.exe` on Windows. Launch it from the directory where you want to store your work. Use `cargo run --locked --release -p turnet_app` for a workspace in the repository root.

### Choose a training backend

Window support is automatic. Cargo features choose which compute backends appear in the training configuration. Add the flags below to the build command.

| Hardware or preference | Extra flags | Backend in the app |
| --- | --- | --- |
| CPU, or unsure | None | `flex` |
| Integrated or discrete GPU with a compatible graphics driver, including Apple Silicon | `--features wgpu-backend` | `wgpu` or `flex` |
| NVIDIA with CUDA driver and toolkit | `--features cuda-backend` | `cuda` or `flex` |
| AMD with a supported ROCm installation, typically Linux | `--features rocm-backend` | `rocm` or `flex` |
| GPU only, for example CUDA | `--no-default-features --features cuda-backend` | `cuda` |

Keep at least one backend enabled. Flex is selected first when compiled in. Select the desired backend before saving the config. CUDA and ROCm expose a device index starting at zero. WGPU uses the default adapter. A saved run needs its configured backend when resumed.

For a build with both CPU and WGPU training plus optional SafeTensors support, use

```sh
cargo build --locked --release -p turnet_app --features wgpu-backend,safetensors
```

BPK support is built in. SafeTensors adds weight loading and CLI conversion. The desktop export dialog offers BPK, C weights, SVG charts and metrics. Use the same feature flags on subsequent Cargo invocations to keep the same capabilities.

If the Linux window fails to open, run from a graphical session with Wayland or X11 available and unset `GPUI_HEADLESS`. CPU training still needs graphics support for the desktop. The CLI commands below run without opening a window.

## Train in the desktop app

1. In **Datasets → +**, name the dataset. Add one or more JSONL or RONL files, or datasource folders containing `datasource.ron`. Assign sequences to training, validation and test splits. Save to compile a self-contained `dataset.bin`. The original sources can then move.
2. In **Configs → +**, select a saved dataset. Choose a backend and an optimizer under **Optimization**. Save the configuration. **Initialize from weights** starts a new run with existing weights and normalization and a fresh optimizer.
3. In **Runs → +**, name the run and choose the saved config. Open the run from the Library to return to its monitor.
4. Summary cards use the best validation epoch. Charts average available values across checked horizon bands. Hover for epoch values, click to expand and use the back arrow to return.
5. **Export** writes selected files into a destination folder. Exports stay outside the Library. Choose a folder without conflicting filenames.

### Run controls

- **Pause** and **Stop** normally finish the epoch. While the request is queued, **Cancel request** keeps training and **Discard epoch now** restores the last checkpoint before applying the request. The worker checks between batches and during evaluation. An operation already running can finish first.
- **Continue** unpauses the worker. **Resume** restarts a stopped or interrupted run from its checkpoint, including optimizer and shuffle state. The dataset fingerprint must match.
- **Update** applies changes at an epoch boundary. Changing optimizer family resets optimizer state.
- **Abort and delete** removes the run and checkpoints after confirmation. Closing a tab leaves its worker running. Closing the app stops its workers and keeps committed checkpoints.

### Workspaces

The launch directory contains `.turnet/workspace.ron` and local datasets, configs, runs and job requests. To move a workspace, close the app, move the entire directory including `.turnet`, then launch from the new location. Local references are relative. External weight paths must still resolve. Older app formats are not migrated.

Use **Change workspace** at the bottom right to switch, open another window or forget a directory. Switching closes drafts. Forgetting removes only the global listing. The global file is `workspaces.ron` under the following directory, overridable with an absolute `TURNET_DATA_DIR`.

| OS | Directory |
| --- | --- |
| Linux and FreeBSD | `$XDG_DATA_HOME/turnet` or `~/.local/share/turnet` |
| macOS | `~/Library/Application Support/Turnet` |
| Windows | `%APPDATA%\Turnet` |

Use **⋯** to rename or remove a Library entry. Rename changes its display name. Remove dependent entries first. Removing an entry leaves its files on disk.

## Command line

The examples use `turnet_app` on your PATH. You can also substitute the full executable path. Try a synthetic run in a fresh directory without preparing data.

```sh
turnet_app --demo demo
turnet_app --export demo/run demo/report
```

### Prepare a dataset

Place one file per split in `raw-splits/`. Use `sequences-train.jsonl`, `sequences-validation.jsonl` and `sequences-test.jsonl`. Each split can instead use `.ronl`. Supply only one extension per split.

Each nonblank line serializes one [TrainingSequence](../turnet/src/training/dataset.rs). Use `serde_json::to_string(&sequence)` or `ron::to_string(&sequence)`. The [demo generator](src/worker.rs) constructs complete examples. Keep readings chronological and event intervals sorted and nonoverlapping. Include enough history and future coverage for both positive and negative examples in each split. Keep sequences from the same recording together to avoid leaking data between splits.

```sh
turnet_app --compile raw-splits data
```

### Train and export

Save the following as `training.ron`. Paths resolve from the config file. Use a fresh output directory outside the compiled dataset.

```ron
(
    dataset: "data",
    output: "runs/first",
    horizon_boundaries_seconds: [10, 20, 30],
    max_epochs: 50,
    early_stopping_warmup: 7,
    early_stopping_patience: Some(8),
)
```

The two bands sample integer horizons of 10–19 and 20–30 seconds. Training resamples horizons each epoch. Evaluation uses fixed selections. See [TrainingConfig](src/training/run.rs) for all defaults.

```sh
turnet_app --train training.ron
turnet_app --export runs/first reports/first
turnet_app --export-model runs/first first.bpk
turnet_app --export-c runs/first weights.h
```

Use `turnet_app --resume runs/first` after an interruption. Report export creates a new directory. With the `safetensors` feature, use `turnet_app --export-model first.bpk first.safetensors` to convert weights. See [embedded inference](../turnet/README.md#embedded-inference) for linking the C header.
