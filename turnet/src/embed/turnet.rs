//! Turnet with direct GRU gates.
use super::*;
/// An independent stream borrowing the packed weights for its lifetime.
pub struct Turnet<'a> {
    weights: &'a [f32; Turnet::WEIGHT_COUNT],
    history: History,
    state: [f32; 32],
}
impl<'a> Turnet<'a> {
    const PREDICTOR: usize =
        2 * FEATURES + dense(FEATURES, 16) + dense(16, 16) + 3 * (dense(16, 32) + 32 * 32);
    /// Includes one offset and scale per feature in addition to trained parameters.
    pub const WEIGHT_COUNT: usize = Self::PREDICTOR + dense(33, 16) + dense(16, 1);
    /// Validate the packed array before starting an empty stream.
    pub fn new(weights: &'a [f32]) -> Result<Self, Error> {
        if weights.len() != Self::WEIGHT_COUNT
            || !weights.iter().all(|x| x.is_finite())
            || weights[FEATURES..2 * FEATURES].iter().any(|x| *x <= 0.)
        {
            return Err(Error::InvalidWeights);
        }
        Ok(Self {
            weights: weights.try_into().map_err(|_| Error::InvalidWeights)?,
            history: History::new(),
            state: [0.; 32],
        })
    }
    pub fn is_ready(&self) -> bool {
        self.history.len() >= EncoderInput::MIN_HISTORY
    }
    pub fn try_update(&mut self, reading: &Reading) -> Result<(), Error> {
        let t = reading.timestamp.into_secs().inner();
        if !reading.is_valid()
            || !t.is_finite()
            || self.history.last_timestamp().is_some_and(|last| {
                let dt = t - last.into_secs().inner();
                !dt.is_finite() || dt as f32 <= 0. || !(dt as f32).is_finite()
            })
        {
            return Err(Error::InvalidReading);
        }
        let mut history = self.history.clone();
        history.update(reading);
        if let Some(input) = EncoderInput::from_history(&history) {
            let mut x = input.as_array();
            let w = self.weights;
            for i in 0..FEATURES {
                x[i] = (x[i] - w[i]) / w[FEATURES + i];
            }
            if !x.iter().all(|v| v.is_finite()) {
                return Err(Error::NonFinite);
            }
            let mut layers = Layers(&w[2 * FEATURES..]);
            let next = self.forward(&mut layers, &x);
            debug_assert_eq!(w.len() - layers.0.len(), Self::PREDICTOR);
            if !next.iter().all(|v| v.is_finite()) {
                return Err(Error::NonFinite);
            }
            self.state = next;
        }
        self.history = history;
        Ok(())
    }
    /// Read the current prediction without advancing the GRU.
    pub fn predict_seconds(&self, seconds: f32) -> Result<f32, Error> {
        if !seconds.is_finite() || seconds < 0. {
            return Err(Error::InvalidHorizon);
        }
        if !self.is_ready() {
            return Err(Error::NotReady);
        }
        let mut layers = Layers(&self.weights[Self::PREDICTOR..]);
        let mut x = [0.; 32 + 1];
        x[..32].copy_from_slice(&self.state);
        x[32] = seconds / 60.;
        let hidden = Self::predictor(&mut layers, &x);
        let [logit] = layers.layer::<1>(&hidden.map(libm::tanhf), true);
        debug_assert!(layers.0.is_empty());
        if !logit.is_finite() {
            return Err(Error::NonFinite);
        }
        Ok(sigmoid(logit))
    }
}

impl Turnet<'_> {
    fn forward(&self, layers: &mut Layers, x: &[f32; FEATURES]) -> [f32; 32] {
        let a = layers.layer::<16>(x, true).map(relu);
        let encoded = layers.layer::<16>(&a, true);
        layers.recurrent::<32>(&encoded, &self.state)
    }
    fn predictor(layers: &mut Layers, x: &[f32; 33]) -> [f32; 16] {
        layers.layer::<16>(x, true)
    }
}

impl Inference for Turnet<'_> {
    fn reset(&mut self) {
        self.history = History::new();
        self.state = [0.; 32];
    }
    fn update(&mut self, reading: &Reading) {
        self.try_update(reading).expect("invalid sensor reading")
    }
    fn predict(&self, horizon: Horizon) -> f32 {
        self.predict_seconds(horizon.into_secs().into_inner())
            .expect("invalid prediction request")
    }
}
