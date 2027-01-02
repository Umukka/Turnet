# Turnet

Turnet estimates the probability that turbulence will start within a chosen number of seconds using pressure and motion readings.

- [Desktop app and CLI](turnet_app/README.md) — build for your OS and hardware, prepare data, train a model and export results.
- [Rust library](turnet/README.md) — use the model for streaming inference, integrate training or deploy to embedded Rust and C.

## Quick start

With Rust installed, run this from the repository root for the default CPU build.

```sh
cargo run --locked --release -p turnet_app
```

The app uses its launch directory as the workspace. See the [build guide](turnet_app/README.md#build-the-app) for platform prerequisites and GPU options.

[MIT license](LICENSE)
