# turnet

Rust library for turbulence onset forecasting. It provides the sensor history, model, training primitives and streaming inference. The [desktop app and CLI](../turnet_app/README.md) handle files, datasets, checkpoints and training jobs.

## What a prediction means

At time `t`, a horizon of 10 seconds asks whether a new event will start in `(t, t + 10]`. An event already in progress does not count as a new onset. Use horizons covered by training.

Each [Reading](src/core/runtime.rs) supplies four pressure channels in a consistent order, world position in metres, a body-to-world quaternion and a timestamp in seconds. Use finite values, a nonzero quaternion and strictly increasing timestamps. Keep the units and channel order used for training.

The [encoder input](src/core/io.rs) combines pressures, pressure rates, local velocity and acceleration, orientation, angular velocity and elapsed time. The GRU advances once per encoded reading. Querying another horizon reuses that state.

## Choose library features

Run these commands from the repository root.

| Use | Cargo command |
| --- | --- |
| Training and hosted inference on CPU | `cargo build -p turnet` |
| Hosted model with Flex, without the training API | `cargo build -p turnet --no-default-features --features flex-backend` |
| Read and validate labeled sequences | `cargo build -p turnet --no-default-features --features dataset` |
| Embedded Rust inference | `cargo build -p turnet --no-default-features --features embedded` |

The default features are `training` and `flex-backend`. The [backend guide](../turnet_app/README.md#choose-a-training-backend) lists GPU options. Enable `safetensors` for SafeTensors conversion and `embedded` alongside training to pack weights for firmware.

## Hosted inference

This example uses the default features and a BPK file exported from a trained run. Use one runtime per independent stream.

```rust
use turnet::{Inference, Reading, training::TrainingDevice};

fn forecast(readings: &[Reading]) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    let device = TrainingDevice::new("flex", 0, 42)?;
    let bytes = std::fs::read("model.bpk")?;
    let model = device.model().restore_weights(bytes)?.for_inference();
    let mut stream = device.runtime(model);
    let mut predictions = Vec::new();
    for reading in readings {
        stream.update(reading);
        if stream.is_ready() {
            predictions.push(stream.predict_seconds(10.0));
        }
    }
    Ok(predictions)
}
```

Call `reset()` before reusing a runtime for a different sequence. The [training module](src/training/mod.rs) exposes batch training, loss functions, evaluation and early stopping. The [app trainer](../turnet_app/src/training/run.rs) shows how to combine them in a resumable run.

## Embedded inference

The hosted and embedded models share a fixed architecture with 5,905 trainable parameters. A 16-unit encoder feeds a 32-unit GRU. The predictor combines its state with the requested horizon and uses a 16-unit hidden layer to estimate onset probability.

`turnet::Turnet`
implements `turnet::Inference` and runs without heap allocation. Enable
`embedded` with default features disabled for bare-metal Rust. Pass the slice
from `MainModel::turnet_weights()` to `Turnet::new()`. Keep the weights alive for
the stream's lifetime. Use `try_update` and `predict_seconds` for recoverable
input errors. The trait methods expect valid chronological readings and a ready
stream for prediction.

For C, choose **Export → C weights** in the run monitor or export a saved run with
the CLI. The output header must be a new file.

```sh
cargo run -p turnet_app -- --export-c runs/first weights.h
rustup target add aarch64-unknown-none
CARGO_PROFILE_RELEASE_PANIC=abort cargo rustc -p turnet --no-default-features \
  --features standalone --target aarch64-unknown-none --release --lib --crate-type staticlib
```

Link `target/aarch64-unknown-none/release/libturnet.a` and add
`turnet/src/embed` to the C include path. The standalone panic handler spins
forever. Use the `ffi` feature when the enclosing Rust firmware supplies its
own panic handler.

For a Turnet export, initialize once per stream and feed each sample in order.

```c
#include "weights.h"

static turnet_stream stream;

int start(void) {
    return turnet_init(&stream, turnet_weights, TURNET_WEIGHTS);
}

int predict_next_10_seconds(const turnet_reading *sample, float *probability) {
    int status = turnet_update(&stream, sample);
    if (status != TURNET_OK) return status;
    if (!turnet_ready(&stream)) return TURNET_NOT_READY;
    return turnet_predict(&stream, 10.0f, probability);
}
```

Check that `start()` succeeds before sending readings. Call `turnet_reset`
between independent sequences.
