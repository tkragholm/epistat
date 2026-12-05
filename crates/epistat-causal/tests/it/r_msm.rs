//! Treatment weights over periods checked against R 4.6 (`data/msm.R`):
//! `WeightIt`'s `weightitMSM` with a model per period, and `ipw::ipwtm` with
//! a pooled model, with and without truncation, for a treatment that switches
//! and one that stays on once started.
//!
//! # The tolerances
//!
//! Every logistic fit runs to its root on both sides, so a coefficient
//! differs by `bound = 8 kappa eps` relative to `max(|b|, 1)`, with `kappa`
//! the largest condition number of the fits' information that R records.
//! A factor of a weight is `1 / p` or `q / p` with `|d log p / d eta| < 1`,
//! so its log moves by the change of two linear predictors, at most `bound`
//! times the sum of the design's absolute values, below 10 here; a weight
//! over three periods moves by six of those and the rounding of the
//! products, `2 K eps`. A truncated weight is a type 7 quantile, an
//! interpolation of two weights, and moves as they do.

use epistat_causal::CaseWeights;
use epistat_causal::msm::{
    ModelForm, PeriodInput, PeriodOptions, PeriodWeights, TreatmentHistory, period_weights,
};
use epistat_core::Panel;
use epistat_linalg::Mat;
use epistat_stats::weighted::ProbabilityBounds;
use epistat_testkit::load_json;
use serde::Deserialize;

const EPS: f64 = f64::EPSILON;
/// A bound on the sum of the absolute values of a row of any design here.
const ROW: f64 = 10.0;

#[derive(Deserialize)]
struct Versions {
    weightit: String,
    ipw: String,
}

#[derive(Deserialize)]
struct PerPeriod {
    weighted: bool,
    kappa: f64,
    plain: Vec<Vec<f64>>,
    stabilised: Vec<Vec<f64>>,
    /// `summary()` of the stabilised weights through each period: the
    /// minimum, the quartiles with the mean after the median, the maximum.
    summary: Vec<Vec<f64>>,
}

#[derive(Deserialize)]
struct Pooled {
    truncated: bool,
    kappa: f64,
    weights: Vec<f64>,
    untruncated: Vec<f64>,
}

#[derive(Deserialize)]
#[expect(non_snake_case, reason = "the names of the R script")]
struct Draw {
    L: Vec<f64>,
    A: Vec<f64>,
}

#[derive(Deserialize)]
struct FirstPooled {
    stabilised: Vec<f64>,
    kappa: f64,
}

#[derive(Deserialize)]
struct FirstPerPeriod {
    plain: Vec<f64>,
    stabilised: Vec<f64>,
    kappa: f64,
}

#[derive(Deserialize)]
struct Reference {
    versions: Versions,
    n: usize,
    periods: usize,
    x: Vec<f64>,
    b: Vec<f64>,
    sw: Vec<f64>,
    all: Draw,
    first: Draw,
    per_period: Vec<PerPeriod>,
    pooled: Vec<Pooled>,
    first_pooled: FirstPooled,
    first_per_period: FirstPerPeriod,
}

/// The person-period table of a draw: the key, the treatment and the
/// columns the designs take.
struct Table {
    unit: Vec<u32>,
    period: Vec<i64>,
    treatment: Vec<bool>,
    /// x, b, L, the treatment one and two periods before, the cumulative
    /// treatment, and indicators of periods 2 and 3.
    x: Vec<[f64; 8]>,
}

impl Table {
    fn new(r: &Reference, d: &Draw) -> Self {
        let k = r.periods;
        let (mut unit, mut period, mut treatment, mut x) = (vec![], vec![], vec![], vec![]);
        for i in 0..r.n {
            let mut cum = 0.0;
            for t in 0..k {
                let row = i * k + t;
                let lag = |l: usize| if t >= l { d.A[row - l] } else { 0.0 };
                cum += d.A[row];
                unit.push(u32::try_from(i).expect("unit"));
                period.push(i64::try_from(t + 1).expect("period"));
                treatment.push(d.A[row] > 0.5);
                let p = |q: usize| f64::from(u8::from(t + 1 == q));
                x.push([r.x[i], r.b[i], d.L[row], lag(1), lag(2), cum, p(2), p(3)]);
            }
        }
        Self {
            unit,
            period,
            treatment,
            x,
        }
    }

    fn design(&self, columns: &[Column]) -> Mat<f64> {
        Mat::from_fn(self.x.len(), columns.len(), |r, j| {
            columns[j].value(&self.x[r])
        })
    }

    fn weights(
        &self,
        design: &Mat<f64>,
        numerator: &Mat<f64>,
        weight: Option<&[f64]>,
        options: &PeriodOptions,
    ) -> PeriodWeights {
        let input = PeriodInput {
            key: Panel::new(&self.unit, &self.period).expect("key"),
            treatment: &self.treatment,
            design: design.as_ref(),
            numerator: Some(numerator.as_ref()),
            weight: weight.map(|w| CaseWeights::new(w).expect("weights")),
        };
        period_weights(&input, options).expect("weights")
    }
}

#[derive(Clone, Copy)]
enum Column {
    One,
    At(usize),
    /// The product of the treatment one and two periods before.
    Lags,
}

impl Column {
    fn value(self, x: &[f64; 8]) -> f64 {
        match self {
            Self::One => 1.0,
            Self::At(j) => x[j],
            Self::Lags => x[3] * x[4],
        }
    }
}

use Column::{At, Lags, One};
const X: Column = At(0);
const B: Column = At(1);
const L: Column = At(2);
const LAG1: Column = At(3);
const LAG2: Column = At(4);
const P2: Column = At(6);
const P3: Column = At(7);

fn close(got: f64, want: f64, tolerance: f64, what: &str) {
    assert!(
        (got - want).abs() <= tolerance * want.abs().max(1.0),
        "{what}: {got} against {want}, tolerance {tolerance:e}"
    );
}

fn all_close(got: &[f64], want: &[f64], tolerance: f64, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        close(*g, *w, tolerance, &format!("{what} [{i}]"));
    }
}

fn reference() -> Reference {
    let r: Reference = load_json(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/msm.json"));
    assert!(r.versions.weightit.starts_with("2."));
    assert!(r.versions.ipw.starts_with("1."));
    r
}

/// The tolerance of a weight over `k` periods from the coefficients' bound.
fn weight_tolerance(bound: f64, k: usize) -> f64 {
    #[expect(clippy::cast_precision_loss, reason = "a few periods")]
    let k = k as f64;
    2.0 * k * bound * ROW + 2.0 * k * EPS
}

#[test]
fn per_period_weights_match_weightit() {
    let r = reference();
    let k = r.periods;
    let t = Table::new(&r, &r.all);
    let design = t.design(&[One, X, B, L, LAG1]);
    let numerator = t.design(&[One, LAG1, LAG2, Lags]);
    let options = PeriodOptions {
        models: ModelForm::PerPeriod,
        ..PeriodOptions::default()
    };
    for s in &r.per_period {
        let what = if s.weighted { "weighted" } else { "unweighted" };
        let w = t.weights(
            &design,
            &numerator,
            s.weighted.then_some(&r.sw[..]),
            &options,
        );
        let bound = 8.0 * s.kappa * EPS;
        let tol = weight_tolerance(bound, k);
        for p in 0..k {
            let at = |v: &[f64]| (0..r.n).map(|i| v[i * k + p]).collect::<Vec<_>>();
            all_close(
                &at(w.plain()),
                &s.plain[p],
                tol,
                &format!("{what} plain {p}"),
            );
            let stabilised = w.stabilised().expect("stabilised");
            all_close(
                &at(stabilised),
                &s.stabilised[p],
                tol,
                &format!("{what} stabilised {p}"),
            );
        }
        for (q, want) in w
            .summary(w.weights())
            .expect("summary")
            .iter()
            .zip(&s.summary)
        {
            let got = [
                q.min,
                q.quartiles[0],
                q.quartiles[1],
                q.mean,
                q.quartiles[2],
                q.max,
            ];
            all_close(&got, want, tol, &format!("{what} summary"));
        }
    }
}

#[test]
fn pooled_weights_match_ipwtm() {
    let r = reference();
    let k = r.periods;
    let t = Table::new(&r, &r.all);
    let design = t.design(&[One, P2, P3, X, B, L, LAG1]);
    let numerator = t.design(&[One, P2, P3, LAG1]);
    for s in &r.pooled {
        let what = if s.truncated { "truncated" } else { "pooled" };
        let options = PeriodOptions {
            truncation: s
                .truncated
                .then(|| ProbabilityBounds::new(0.05, 0.95).expect("bounds")),
            ..PeriodOptions::default()
        };
        let w = t.weights(&design, &numerator, None, &options);
        let bound = 8.0 * s.kappa * EPS;
        let tol = weight_tolerance(bound, k);
        all_close(w.weights(), &s.weights, tol, what);
        let untruncated = w.untruncated().unwrap_or(w.weights());
        all_close(untruncated, &s.untruncated, tol, what);
    }
}

#[test]
fn absorbing_weights_match_ipwtm_first_and_models_per_period() {
    let r = reference();
    let k = r.periods;
    let t = Table::new(&r, &r.first);
    let pooled = t.weights(
        &t.design(&[One, P2, P3, X, B, L]),
        &t.design(&[One, P2, P3]),
        None,
        &PeriodOptions {
            history: TreatmentHistory::Absorbing,
            ..PeriodOptions::default()
        },
    );
    let tol = weight_tolerance(8.0 * r.first_pooled.kappa * EPS, k);
    all_close(
        pooled.weights(),
        &r.first_pooled.stabilised,
        tol,
        "first pooled",
    );
    let per_period = t.weights(
        &t.design(&[One, X, B, L]),
        &t.design(&[One]),
        None,
        &PeriodOptions {
            history: TreatmentHistory::Absorbing,
            models: ModelForm::PerPeriod,
            ..PeriodOptions::default()
        },
    );
    let tol = weight_tolerance(8.0 * r.first_per_period.kappa * EPS, k);
    all_close(
        per_period.plain(),
        &r.first_per_period.plain,
        tol,
        "first plain",
    );
    all_close(
        per_period.weights(),
        &r.first_per_period.stabilised,
        tol,
        "first stabilised",
    );
    // Rows after the first treated row are out of the fits and carry its
    // weight.
    let fit = per_period.in_fit();
    for (row, &in_fit) in fit.iter().enumerate() {
        let started = row % k > 0 && t.treatment[row - 1];
        assert_eq!(in_fit, !started, "row {row}");
        if started {
            assert_eq!(per_period.weights()[row], per_period.weights()[row - 1]);
        }
    }
}
