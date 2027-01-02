//! Shared plot data for the native monitor and portable SVG reports.
use crate::{
    Result,
    training::{EpochRecord, Evaluation},
    workspace::{Snapshot, read},
};
use std::{fmt::Write, fs, path::Path};
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Metric {
    Loss,
    Accuracy,
    Errors,
    Probability,
    Deviation,
    Ranking,
}
pub const METRICS: [Metric; 6] = [
    Metric::Loss,
    Metric::Accuracy,
    Metric::Errors,
    Metric::Probability,
    Metric::Deviation,
    Metric::Ranking,
];
pub const PALETTE: [u32; 3] = [0x55e1bf, 0xb09aff, 0xffb668];
impl Metric {
    pub fn title(self) -> &'static str {
        match self {
            Self::Loss => "Reference loss",
            Self::Accuracy => "Balanced accuracy",
            Self::Errors => "Validation errors",
            Self::Probability => "Mean onset probability",
            Self::Deviation => "Probability deviation",
            Self::Ranking => "Validation quality",
        }
    }
    pub fn labels(self) -> [&'static str; 2] {
        match self {
            Self::Loss | Self::Accuracy => ["Train", "Validation"],
            Self::Errors => ["Miss rate", "False alarm"],
            Self::Probability | Self::Deviation => ["Positive", "Negative"],
            Self::Ranking => ["ROC AUC", "F1 score"],
        }
    }
    pub fn format(self, value: f64) -> String {
        match self {
            Self::Loss | Self::Ranking => format!("{value:.4}"),
            _ => format!("{:.1}%", value * 100.),
        }
    }
    fn values(self, r: &EpochRecord, band: Option<usize>) -> [Option<f64>; 2] {
        let extract = |e: &Evaluation, which: usize| -> Option<f64> {
            let b = match band {
                Some(i) => Some(e.horizon_bands.get(i)?),
                None => None,
            };
            let m = b.map_or(&e.pooled, |v| &v.metrics);
            let class = if which == 0 { &m.positive } else { &m.negative };
            match self {
                Self::Loss => b.map_or(Some(e.loss), |v| v.loss),
                Self::Accuracy => b.map_or(e.balanced_accuracy, |v| v.metrics.balanced_accuracy),
                Self::Errors => {
                    if which == 0 {
                        b.map_or(e.false_negative_rate, |v| v.metrics.false_negative_rate)
                    } else {
                        b.map_or(e.false_positive_rate, |v| v.metrics.false_positive_rate)
                    }
                }
                Self::Probability => class.mean,
                Self::Deviation => class.std,
                Self::Ranking => {
                    if which == 0 {
                        m.roc_auc
                    } else {
                        m.f1
                    }
                }
            }
            .filter(|n| n.is_finite())
        };
        let val = r.validation.as_ref();
        let first = if matches!(self, Self::Loss | Self::Accuracy) {
            Some(&r.train)
        } else {
            val
        };
        [
            first.and_then(|v| extract(v, 0)),
            val.and_then(|v| extract(v, 1)),
        ]
    }
}
#[derive(Clone)]
pub struct Plot {
    pub metric: Metric,
    pub epochs: Vec<usize>,
    pub raw: Vec<Vec<Option<f64>>>,
    pub labels: Vec<String>,
    pub colors: Vec<u32>,
    pub min: f64,
    pub max: f64,
    pub best: Option<usize>,
}
impl Plot {
    pub fn new(
        rows: &[EpochRecord],
        metric: Metric,
        bands: Option<&[usize]>,
        band_count: usize,
        best: Option<usize>,
    ) -> Self {
        let epochs = rows.iter().map(|e| e.epoch).collect::<Vec<_>>();
        let indices: Vec<usize> = bands.map_or_else(|| (0..band_count).collect(), |v| v.to_vec());
        let labels = metric.labels().map(String::from).to_vec();
        let colors = PALETTE[..2].to_vec();
        let mut raw = vec![
            Vec::with_capacity(rows.len()),
            Vec::with_capacity(rows.len()),
        ];
        // Average each series independently. Missing validation values must leave gaps.
        for record in rows {
            let mut sums = [0.; 2];
            let mut counts = [0usize; 2];
            for &band in &indices {
                for (col, value) in metric.values(record, Some(band)).into_iter().enumerate() {
                    if let Some(n) = value {
                        sums[col] += n;
                        counts[col] += 1;
                    }
                }
            }
            for col in 0..2 {
                raw[col].push((counts[col] > 0).then(|| sums[col] / counts[col] as f64));
            }
        }
        let (min, max) = domain(&raw, metric);
        Self {
            metric,
            epochs,
            raw,
            labels,
            colors,
            min,
            max,
            best: best.and_then(|e| rows.iter().position(|r| r.epoch == e)),
        }
    }
    pub fn x(&self, i: usize) -> f32 {
        if self.epochs.len() < 2 {
            0.5
        } else {
            i as f32 / (self.epochs.len() - 1) as f32
        }
    }
    pub fn y(&self, n: f64) -> f32 {
        ((self.max - n) / (self.max - self.min)) as f32
    }
}
fn domain(data: &[Vec<Option<f64>>], metric: Metric) -> (f64, f64) {
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for n in data.iter().flatten().flatten() {
        lo = lo.min(*n);
        hi = hi.max(*n)
    }
    if !lo.is_finite() {
        return (0., 1.);
    }
    let pad = ((hi - lo) * 0.12).max(0.015);
    let top = if metric == Metric::Loss {
        hi + pad
    } else {
        (hi + pad).min(1.)
    };
    ((lo - pad).max(0.), top)
}
pub fn export(dir: &Path, out: &Path) -> Result<()> {
    fs::create_dir(out)?;
    export_selected(dir, out, true, true)
}
pub fn export_selected(dir: &Path, out: &Path, charts: bool, metrics: bool) -> Result<()> {
    let snapshot: Snapshot = read(dir.join("status.ron"))?;
    if snapshot.history.is_empty() {
        return Err("No completed epochs".into());
    }
    if charts {
        write_charts(&snapshot, out)?;
    }
    if metrics {
        use std::io::Write;
        fs::File::create_new(out.join("metrics.csv"))?
            .write_all(crate::training::metrics_csv(&snapshot.history).as_bytes())?;
        fs::File::create_new(out.join("metrics.ron"))?.write_all(
            ron::ser::to_string_pretty(&snapshot.history, Default::default())?.as_bytes(),
        )?;
    }
    Ok(())
}
fn write_charts(snapshot: &Snapshot, out: &Path) -> Result<()> {
    let mut svg = String::from(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="1120" viewBox="0 0 1280 1120" font-family="DejaVu Sans, sans-serif" fill="#eff4fe">
    <defs><linearGradient id="back" x2="1" y2="1"><stop stop-color="#101926"/><stop offset="1" stop-color="#0b1019"/></linearGradient></defs>
    <rect width="100%" height="100%" fill="url(#back)"/>
    <path stroke="#55e1bf" stroke-width="5" stroke-linecap="round" d="M34 43v14M44 35v30M54 40v20M64 45v10"/>
    <text x="82" y="59" font-weight="bold" font-size="27">Turnet</text><text x="210" y="58" font-size="21" fill="#acbbd1">Training report</text>"##,
    );
    write!(
        svg,
        "<text x='1245' y='56' text-anchor='end' fill='#c0ccde' font-size='16'>{} epochs    /    {} s</text>",
        snapshot.epoch,
        snapshot.config.horizon_summary()
    )?;
    for (index, metric) in METRICS.into_iter().enumerate() {
        let p = Plot::new(
            &snapshot.history,
            metric,
            None,
            snapshot.config.band_count(),
            snapshot.stopping.best_epoch,
        );
        write!(
            svg,
            "<g transform='translate({} {})'><rect x='-20' y='-33' width='596' height='310' rx='15' fill='#172130' stroke='#2b384b'/><text font-weight='bold' font-size='17'>{}</text>",
            44 + (index % 2) * 620,
            130 + (index / 2) * 330,
            metric.title()
        )?;
        for k in 0..=4 {
            let y = 44 + k * 45;
            let n = p.max - (p.max - p.min) * k as f64 / 4.;
            write!(
                svg,
                "<path d='M76 {y}h475' stroke='#303947'/><text y='{y}' font-size='13' fill='#a6b1c4'>{}</text>",
                metric.format(n)
            )?;
        }
        for i in 0..p.raw.len() {
            let color = p.colors[i];
            let label = &p.labels[i];
            write!(
                svg,
                "<circle cx='{}' cy='-5' r='4' fill='#{color:06x}'/><text x='{}' font-size='13' fill='#{color:06x}'>{label}</text>",
                300 + 135 * i,
                310 + 135 * i
            )?;
            let mut path = String::new();
            let mut op = 'M';
            for (j, values) in p.raw[i].iter().enumerate() {
                if let Some(n) = values {
                    let (x, y) = (76. + 475. * p.x(j), 44. + 180. * p.y(*n));
                    write!(path, "{op}{x:.2} {y:.2}")?;
                    op = 'L';
                    if p.epochs.len() <= 80 {
                        write!(
                            svg,
                            "<circle cx='{x}' cy='{y}' r='2.6' fill='#{color:06x}'/>"
                        )?
                    }
                } else {
                    op = 'M'
                }
            }
            write!(
                svg,
                "<path d='{path}' fill='none' stroke='#{color:06x}' stroke-opacity='.08' stroke-width='8' stroke-linejoin='round'/><path d='{path}' fill='none' stroke='#{color:06x}' stroke-width='2.4' stroke-linejoin='round'/>"
            )?;
        }
        if let Some(i) = p.best {
            write!(
                svg,
                "<path d='M{} 44v180' stroke='#ffb668' stroke-dasharray='4 5'/>",
                76. + 475. * p.x(i)
            )?
        }
        let n = p.epochs.len().min(7);
        svg.push_str("<text y='251' fill='#9baec5' font-size='12'>Epoch</text>");
        for i in 0..n {
            let j = i * (p.epochs.len() - 1) / (n - 1).max(1);
            write!(
                svg,
                "<text x='{}' y='251' font-size='12' text-anchor='middle' fill='#9baec5'>{}</text>",
                76. + 475. * p.x(j),
                p.epochs[j]
            )?;
        }
        svg.push_str("</g>");
    }
    write!(
        svg,
        "<circle cx='36' cy='1093' r='4' fill='#ffb668'/><text x='50' y='1098' fill='#ffb668' font-size='14'>Best validation epoch {}</text><text x='1245' y='1098' text-anchor='end' fill='#9baec5' font-size='14'>All horizons   /   Raw values</text></svg>",
        snapshot.stopping.best_epoch.unwrap_or_default()
    )?;
    std::io::Write::write_all(
        &mut fs::File::create_new(out.join("charts.svg"))?,
        svg.as_bytes(),
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn constant_and_missing_series_have_valid_scales() {
        for m in METRICS {
            for n in [None, Some(0.), Some(1.)] {
                let (a, b) = domain(&[[n, None]], m);
                assert!(a.is_finite() && a < b);
                if let Some(v) = n {
                    assert!(a <= v && v <= b)
                }
            }
        }
    }
}
