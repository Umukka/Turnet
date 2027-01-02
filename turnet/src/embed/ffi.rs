//! C ABI for the Turnet model. See turnet.h for storage and lifetime requirements.
use super::{Error, Turnet};
use crate::{Inference, Reading, timestamp};
use ::core::mem::{align_of, size_of};
use unyk::linalg::{QuatF64, Vec3f64};

#[repr(C)]
pub struct SensorReading {
    pub pressures: [f32; 4],
    pub position: [f64; 3],
    pub orientation: [f64; 4],
    pub timestamp: f64,
}
fn status(error: Error) -> i32 {
    match error {
        Error::InvalidWeights => -2,
        Error::InvalidReading => -3,
        Error::NotReady => -4,
        Error::InvalidHorizon => -5,
        Error::NonFinite => -6,
    }
}

#[repr(C, align(8))]
pub struct TurnetContext([::core::mem::MaybeUninit<u8>; 1152]);
const _: () = {
    assert!(size_of::<Turnet>() <= size_of::<TurnetContext>());
    assert!(align_of::<Turnet>() <= align_of::<TurnetContext>());
};

/// # Safety
/// Provide exclusive aligned context storage and a disjoint immutable array of
/// count floats that remains valid until the context is discarded or reinitialized.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn turnet_init(
    ctx: *mut TurnetContext,
    weights: *const f32,
    count: usize,
) -> i32 {
    if ctx.is_null() || weights.is_null() {
        return -1;
    }
    if count != Turnet::WEIGHT_COUNT {
        return -2;
    }
    let weights = unsafe { ::core::slice::from_raw_parts(weights, count) };
    match Turnet::new(weights) {
        Ok(stream) => {
            unsafe { ctx.cast::<Turnet>().write(stream) };
            0
        }
        Err(e) => status(e),
    }
}
/// # Safety
/// Context must be initialized and exclusively accessible.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn turnet_reset(ctx: *mut TurnetContext) -> i32 {
    let Some(stream) = (unsafe { ctx.cast::<Turnet>().as_mut() }) else {
        return -1;
    };
    stream.reset();
    0
}
/// # Safety
/// Context must be initialized and exclusively accessible. Input must point to
/// a valid, disjoint sensor record.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn turnet_update(
    ctx: *mut TurnetContext,
    input: *const SensorReading,
) -> i32 {
    let Some(stream) = (unsafe { ctx.cast::<Turnet>().as_mut() }) else {
        return -1;
    };
    let Some(r) = (unsafe { input.as_ref() }) else {
        return -1;
    };
    if !r.timestamp.is_finite() {
        return -3;
    }
    let [x, y, z] = r.position;
    let reading = Reading {
        pressures: r.pressures,
        position: Vec3f64::new(x, y, z),
        orientation: QuatF64::from_array(r.orientation),
        timestamp: timestamp(r.timestamp),
    };
    match stream.try_update(&reading) {
        Ok(()) => 0,
        Err(e) => status(e),
    }
}
/// # Safety
/// Context must be initialized and remain unmodified during the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn turnet_ready(ctx: *const TurnetContext) -> i32 {
    let Some(stream) = (unsafe { ctx.cast::<Turnet>().as_ref() }) else {
        return -1;
    };
    i32::from(stream.is_ready())
}
/// # Safety
/// An initialized context must remain unmodified. Output must point to one
/// writable float, disjoint from the context and weights.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn turnet_predict(
    ctx: *const TurnetContext,
    seconds: f32,
    out: *mut f32,
) -> i32 {
    if out.is_null() {
        return -1;
    }
    let Some(stream) = (unsafe { ctx.cast::<Turnet>().as_ref() }) else {
        return -1;
    };
    match stream.predict_seconds(seconds) {
        Ok(p) => {
            unsafe { out.write(p) };
            0
        }
        Err(e) => status(e),
    }
}
