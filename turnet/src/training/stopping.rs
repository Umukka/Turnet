//! Validation-based best-loss tracking and patience decisions.
//!
//! Only comparable reference validation loss advances patience; training/test
//! measurements do not tune stopping. Warmup and minimum improvement are explicit.

//! Serializable early stopping against a fixed reference validation loss.
use serde::{Deserialize, Serialize};
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StoppingState {
    pub best_loss: Option<f64>,
    pub best_epoch: Option<usize>,
    anchor: Option<f64>,
    last_improvement: usize,
}
impl StoppingState {
    pub fn restart_patience(&mut self, epoch: usize) {
        self.last_improvement = epoch;
    }
    pub fn observe(&mut self, epoch: usize, loss: f64, delta: f64) -> bool {
        let best = self.best_loss.is_none_or(|old| loss < old);
        if best {
            self.best_loss = Some(loss);
            self.best_epoch = Some(epoch);
        }
        if self.anchor.is_none_or(|old| loss < old - delta) {
            self.anchor = Some(loss);
            self.last_improvement = epoch;
        }
        best
    }
    pub fn should_stop(&self, epoch: usize, patience: Option<usize>, warmup: usize) -> bool {
        epoch >= warmup
            && patience.is_some_and(|p| epoch.saturating_sub(self.last_improvement) >= p)
    }
}
#[cfg(test)]
mod test {
    use super::StoppingState;
    #[test]
    fn tiny_improvements_save_best_but_do_not_restart_patience() {
        let mut state = StoppingState::default();
        assert!(state.observe(1, 1.0, 0.01));
        assert!(state.observe(2, 0.999, 0.01));
        assert!(!state.should_stop(2, Some(2), 0));
        assert!(state.observe(3, 0.998, 0.01));
        assert!(state.should_stop(3, Some(2), 0));
        assert_eq!(state.best_epoch, Some(3));
        let resumed: StoppingState = ron::from_str(&ron::to_string(&state).unwrap()).unwrap();
        assert!(resumed.should_stop(3, Some(2), 0));
        state.observe(4, 0.98, 0.01);
        assert!(!state.should_stop(4, Some(2), 0));
    }
}
