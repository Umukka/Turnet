//! Fixed-layout, allocation-free inference. One immutable weight array can back many streams.
use crate::{
    Horizon, Inference, Reading,
    core::{io::EncoderInput, runtime::History},
};
use unyk::time::sec::IntoSeconds;

#[cfg(feature = "ffi")]
pub mod ffi;
#[cfg(all(feature = "standalone", not(any(feature = "std", test))))]
#[panic_handler]
fn panic(_: &::core::panic::PanicInfo<'_>) -> ! {
    loop {
        ::core::hint::spin_loop()
    }
}

const FEATURES: usize = EncoderInput::FEATURE_SIZE;
const fn dense(input: usize, output: usize) -> usize {
    (input + 1) * output
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    InvalidWeights,
    InvalidReading,
    NotReady,
    InvalidHorizon,
    NonFinite,
}

// Input-major matrices followed by optional bias, in forward execution order.
struct Layers<'a>(&'a [f32]);
impl Layers<'_> {
    fn layer<const N: usize>(&mut self, x: &[f32], bias: bool) -> [f32; N] {
        let (matrix, tail) = self.0.split_at(x.len() * N);
        let mut y = [0.; N];
        for (&v, row) in x.iter().zip(matrix.chunks_exact(N)) {
            for (out, &w) in y.iter_mut().zip(row) {
                *out += v * w;
            }
        }
        self.0 = if bias {
            let (b, rest) = tail.split_at(N);
            for (out, &v) in y.iter_mut().zip(b) {
                *out += v;
            }
            rest
        } else {
            tail
        };
        y
    }
    fn gate<const N: usize>(&mut self, x: &[f32], prev: &[f32]) -> [f32; N] {
        let mut y = self.layer::<N>(x, true);
        let p = self.layer::<N>(prev, false);
        for i in 0..N {
            y[i] += p[i];
        }
        y.map(sigmoid)
    }
    fn recurrent<const N: usize>(&mut self, x: &[f32], prev: &[f32]) -> [f32; N] {
        let reset = self.gate::<N>(x, prev);
        let update = self.gate::<N>(x, prev);
        let input = self.layer::<N>(x, true);
        let gated: [f32; N] = ::core::array::from_fn(|i| prev[i] * reset[i]);
        let prior = self.layer::<N>(&gated, false);
        ::core::array::from_fn(|i| {
            update[i] * prev[i] + (1. - update[i]) * libm::tanhf(input[i] + prior[i])
        })
    }
}
fn relu(x: f32) -> f32 {
    x.max(0.)
}
fn sigmoid(x: f32) -> f32 {
    1. / (1. + libm::expf(-x))
}

mod turnet;
pub use turnet::Turnet;

#[cfg(all(test, feature = "flex-backend"))]
mod tests {
    use super::*;
    use crate::{MainModel, TurbulenceRuntime, timestamp};
    use burn::{module::Module, tensor::Device};
    use unyk::{
        linalg::{QuatF64, Vec3f64},
        time::sec::{FromSeconds, Seconds},
    };

    fn compare<T: Inference>(mut embedded: T, mut hosted: TurbulenceRuntime) {
        for _ in 0..2 {
            for i in 0..32 {
                let t = i as f64 / 10.;
                let reading = Reading {
                    pressures: [i as f32, 1., 3., 4.],
                    timestamp: timestamp(t),
                    position: Vec3f64::new(t * t, t, 0.),
                    orientation: QuatF64::from_array([1., 0., t * 0.1, 0.]),
                };
                hosted.update(&reading);
                embedded.update(&reading);
                if hosted.is_ready() {
                    for h in [0., 5., 30., 120., 5.] {
                        let a = hosted.predict_seconds(h);
                        let b = embedded.predict(Horizon::from_secs(Seconds::new(h)));
                        assert!((a - b).abs() < 2e-5, "step {i} horizon {h}: {a} vs {b}");
                    }
                }
            }
            embedded.reset();
            hosted.reset();
        }
    }
    #[test]
    fn embedded_matches_hosted_streams() {
        let device = Device::flex();
        device.seed(33);
        let mut model = MainModel::new(&device).valid();
        model.set_normalization(&[0.2; 22], &[12.; 22], &device);
        let weights = model.turnet_weights().unwrap();
        compare(
            Turnet::new(&weights).unwrap(),
            TurbulenceRuntime::new(model, &device),
        );
    }
}
