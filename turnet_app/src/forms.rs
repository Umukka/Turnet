//! Small typed editors. Only accepted edits are applied to the training draft.
use crate::{Result, training::*};
use gpui::{App, ClipboardItem, Keystroke};

fn numbers<T: std::fmt::Display>(values: &[T]) -> String {
    values
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(", ")
}
fn parse_numbers<T: std::str::FromStr>(text: &str) -> Result<Vec<T>> {
    let text = text.trim();
    let text = text
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(text);
    if text.trim().is_empty() {
        return Ok(Vec::new());
    }
    text.split(',')
        .map(|part| {
            part.trim()
                .parse()
                .map_err(|_| format!("Expected a number at “{}”", part.trim()).into())
        })
        .collect()
}

macro_rules! fields {
    ($($key:ident => $label:literal, $($path:ident).+ ;)+) => {
        #[derive(Clone,Copy,Debug,PartialEq)]
        pub enum Field { $($key,)+ Patience, Function, Sharp, Gamma, Horizons, Weights }
        impl Field {
            pub fn label(self)->&'static str {match self {
                $(Self::$key=>$label,)+
                Patience=>"Early stopping · patience in epochs", Function=>"Point loss", Sharp=>"Sharpening",Gamma=>"Focal gamma",
                Horizons=>"Horizon edges · seconds",Weights=>"Band multipliers",
            }}
            pub fn text(self,c:&TrainingConfig)->String {
                match self {
                    $(Self::$key=>c.$($path).+.to_string(),)+
                    Patience=>c.early_stopping_patience.map(|n|n.to_string()).unwrap_or_default(),
                    Gamma=>match c.loss.function {LossFunction::Focal{gamma}=>gamma.to_string(),_=>"2".into()},
                    Horizons=>numbers(&c.horizon_boundaries_seconds),
                    Weights=>numbers(&c.horizon_loss_multipliers),
                    Function|Sharp=>unreachable!("choice field"),
                }
            }
            pub fn apply(self,c:&mut TrainingConfig,text:&str)->Result<()> {
                match self {
                    $(Self::$key=>c.$($path).+ = text.parse()?,)+
                    Patience=>{
                        let n:usize=text.parse()?;
                        if n==0{return Err("Use at least one epoch or turn early stopping off".into())}
                        c.early_stopping_patience=Some(n);
                    }
                    Gamma=>{
                        let gamma:f32=text.parse()?;
                        if !gamma.is_finite()||gamma<0.{return Err("Gamma must be a finite, nonnegative number".into())}
                        c.loss.function=LossFunction::Focal{gamma};
                    }
                    Horizons=>{
                        let values=parse_numbers(text)?;
                        if values.len()<2 || values.windows(2).any(|w|w[0]>=w[1]) {
                            return Err("Enter at least two increasing boundaries".into())
                        }
                        c.horizon_boundaries_seconds=values;
                    }
                    Weights=>c.horizon_loss_multipliers=parse_numbers(text)?,
                    Function|Sharp=>return Err("Select an option".into()),
                }
                Ok(())
            }
        }
    };
}
fields! {
    Epochs=>"Epoch limit", max_epochs;
    Batch=>"Batch size",batch_size;
    Steps=>"Batches per epoch",max_batches_per_epoch;
    Rate=>"Learning rate",learning_rate;
    Seed=>"Random seed",seed;
    Lead=>"Warning lead · s",minimum_warning_lead_seconds;
    Context=>"History · s",context_seconds;
    Budget=>"Points per sequence",prediction_points_per_sequence;
    Positive=>"Positive sampling",sampling_positive_fraction;
    Fraction=>"Loss multiplier",loss_fraction;
    Separation=>"Separation weight",loss.separation_weight;
    Strength=>"Sharpening weight",loss.distribution_sharpener_weight;
    Target=>"Target fraction",loss.distribution_positive_fraction;
    Warmup=>"Warmup epochs",early_stopping_warmup;
    Delta=>"Minimum improvement",early_stopping_min_delta;
    Reference=>"Reference fraction",reference_positive_fraction;
    Threshold=>"Decision threshold",classification_threshold;
    Cuda=>"CUDA device",cuda_device;
    Rocm=>"ROCm device",rocm_device;
}
use Field::*;
pub const GROUPS: &[(&str, &[Field])] = &[
    ("Optimization", &[Epochs, Batch, Rate, Steps, Seed]),
    (
        "Horizons and history",
        &[Horizons, Weights, Lead, Context, Budget],
    ),
    (
        "Loss",
        &[
            Function, Positive, Fraction, Separation, Sharp, Strength, Target,
        ],
    ),
    (
        "Validation and stopping",
        &[Patience, Warmup, Delta, Reference, Threshold],
    ),
];
pub const LIVE: &[Field] = &[
    Epochs, Steps, Rate, Positive, Fraction, Function, Separation, Sharp, Strength, Target,
];
pub fn patch(c: &TrainingConfig) -> ControlUpdate {
    ControlUpdate {
        optimizer: Some(c.optimizer),
        learning_rate: Some(c.learning_rate),
        max_epochs: Some(c.max_epochs),
        max_batches_per_epoch: Some(c.max_batches_per_epoch),
        sampling_positive_fraction: Some(c.sampling_positive_fraction),
        loss_fraction: Some(c.loss_fraction),
        loss_function: Some(c.loss.function),
        separation_weight: Some(c.loss.separation_weight),
        distribution_sharpener: Some(c.loss.distribution_sharpener),
        distribution_sharpener_weight: Some(c.loss.distribution_sharpener_weight),
        distribution_positive_fraction: Some(c.loss.distribution_positive_fraction),
    }
}

#[derive(Clone, Debug)]
pub enum Target {
    Rename(crate::Item),
    Config(Field),
    ConfigName,
    Run(Option<std::path::PathBuf>),
    Dataset,
    NewDataset,
    RangeStart(usize),
    RangeEnd(usize),
}
pub struct Edit {
    pub target: Target,
    pub title: String,
    pub input: String,
    pub cursor: usize,
    pub selected: bool,
}
impl Edit {
    pub fn new(target: Target, title: &str, input: String) -> Self {
        Self {
            target,
            title: title.into(),
            cursor: input.len(),
            input,
            selected: true,
        }
    }
    pub fn key(&mut self, k: &Keystroke, cx: &mut App) {
        let ctrl = k.modifiers.control || k.modifiers.platform;
        let prev = self.input[..self.cursor]
            .char_indices()
            .last()
            .map_or(0, |v| v.0);
        let next = self.cursor
            + self.input[self.cursor..]
                .chars()
                .next()
                .map_or(0, char::len_utf8);
        let insert = match (ctrl, k.key.as_str()) {
            (true, "a") => {
                self.selected = true;
                return;
            }
            (true, "c" | "x") => {
                cx.write_to_clipboard(ClipboardItem::new_string(self.input.clone()));
                if k.key == "c" {
                    return;
                }
                self.selected = true;
                Some(String::new())
            }
            (true, "v") => cx.read_from_clipboard().and_then(|v| v.text()),
            (false, "home") => {
                self.cursor = 0;
                None
            }
            (false, "end") => {
                self.cursor = self.input.len();
                None
            }
            (false, "left") => {
                self.cursor = if self.selected { 0 } else { prev };
                None
            }
            (false, "right") => {
                self.cursor = if self.selected {
                    self.input.len()
                } else {
                    next
                };
                None
            }
            (false, "backspace" | "delete") if self.selected => Some(String::new()),
            (false, "backspace") => {
                self.input.replace_range(prev..self.cursor, "");
                self.cursor = prev;
                None
            }
            (false, "delete") => {
                self.input.replace_range(self.cursor..next, "");
                None
            }
            (false, "space") => Some(" ".into()),
            (false, _) => match &k.key_char {
                Some(c) if !c.is_empty() => Some(c.clone()),
                _ => return,
            },
            _ => return,
        };
        if let Some(s) = insert {
            if self.selected {
                self.input.clear();
                self.cursor = 0
            }
            let s: String = s.chars().filter(|c| !c.is_control()).take(4096).collect();
            self.input.insert_str(self.cursor, &s);
            self.cursor += s.len();
        }
        self.selected = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn plain_values_preserve_config_types() {
        let mut c = TrainingConfig::default();
        assert_eq!(Patience.text(&c), "15");
        Patience.apply(&mut c, "8").unwrap();
        assert!(Patience.apply(&mut c, "0").is_err());
        assert_eq!(c.early_stopping_patience, Some(8));
        Gamma.apply(&mut c, "1.5").unwrap();
        assert!(Gamma.apply(&mut c, "-1").is_err());
        assert_eq!(c.loss.function, LossFunction::Focal { gamma: 1.5 });
        Horizons.apply(&mut c, "2, 6, 12").unwrap();
        assert!(Horizons.apply(&mut c, "2, 2").is_err());
        assert_eq!(Horizons.text(&c), "2, 6, 12");
        let saved = ron::to_string(&c).unwrap();
        let restored: TrainingConfig = ron::from_str(&saved).unwrap();
        assert_eq!(restored.early_stopping_patience, Some(8));
        assert_eq!(restored.loss.function, c.loss.function);
    }
}
