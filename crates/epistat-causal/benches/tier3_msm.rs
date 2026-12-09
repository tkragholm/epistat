//! Wall time of treatment weights over periods and the marginal structural
//! model fitted with them, set against `ipw` and `WeightIt` on the same data
//! (`bench/tier3/msm.R`). The driver and the environment are described in
//! `bench/tier1/common.rs`.
//!
//! The data (`msmd`) have `N` person-period rows, four periods per unit: a
//! baseline covariate, a confounder affected by earlier treatment, a
//! treatment that switches, an outcome in each period and one at the end.
//! Method `msm_pooled`: pooled treatment models with period terms and
//! stabilised weights (`ipw::ipwtm`), and the outcome in each period on the
//! cumulative treatment and the period over every row, with the stacked
//! variance. Method `msm_period`: a treatment model per period
//! (`WeightIt::weightitMSM`), and the outcome at the end on the cumulative
//! treatment, with the stacked variance (`glm_weightit`). The numbers
//! compared are the outcome model's coefficients and, for `msm_period`,
//! their standard errors.

#[path = "../../../bench/tier1/common.rs"]
mod common;

use common::{Lines, Rng, Table, Writer};
use epistat_causal::balancing::WeightVariance;
use epistat_causal::msm::{ModelForm, MsmInput, PeriodInput, PeriodOptions, period_weights};
use epistat_core::Panel;
use epistat_glm::Family;
use epistat_linalg::Mat;

const SEED: u64 = 20_261_205;
const PERIODS: usize = 4;

fn expit(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}

fn generate(n: usize) {
    let mut rng = Rng(SEED);
    let mut out = Writer::create(
        &common::data_path("msmd", n),
        "id,period,x,l,a,lag1,cum,yt,y",
    );
    for id in 0..n / PERIODS {
        let x = rng.normal();
        let (mut l, mut lag, mut cum) = (0.0, 0.0, 0.0);
        let mut rows = Vec::with_capacity(PERIODS);
        for t in 0..PERIODS {
            l = 0.5 * x + 0.4 * l - 0.5 * lag + rng.normal();
            let a = f64::from(u8::from(
                rng.bernoulli(expit(-0.6 + 0.6 * l + 0.4 * x + 0.8 * lag)),
            ));
            cum += a;
            let yt = f64::from(u8::from(
                rng.bernoulli(expit(-1.5 + 0.3 * x + 0.4 * l - 0.3 * cum)),
            ));
            #[expect(clippy::cast_precision_loss, reason = "small counts")]
            rows.push([id as f64, (t + 1) as f64, x, l, a, lag, cum, yt]);
            lag = a;
        }
        let y = f64::from(u8::from(
            rng.bernoulli(expit(-1.0 + 0.3 * x + 0.4 * l - 0.3 * cum)),
        ));
        for row in rows {
            let mut values = row.to_vec();
            values.push(y);
            out.row(&values);
        }
    }
}

fn main() {
    let (method, n) = (common::method(), common::size());
    if method == "gen_msmd" {
        generate(n);
        return;
    }
    let t = Table::read(&common::data_path("msmd", n));
    let rows = t.len();
    let unit: Vec<u32> = t.ints("id");
    let period: Vec<i64> = t.ints("period");
    let treatment = t.flags("a");
    let (x, l, lag, cum) = (t.col("x"), t.col("l"), t.col("lag1"), t.col("cum"));
    let p = |r: usize, q: i64| f64::from(u8::from(period[r] == q));
    let (design, numerator, pooled) = match method.as_str() {
        "msm_pooled" => (
            Mat::from_fn(rows, 7, |r, j| {
                [1.0, p(r, 2), p(r, 3), p(r, 4), x[r], l[r], lag[r]][j]
            }),
            Mat::from_fn(rows, 5, |r, j| [1.0, p(r, 2), p(r, 3), p(r, 4), lag[r]][j]),
            true,
        ),
        "msm_period" => (
            Mat::from_fn(rows, 4, |r, j| [1.0, x[r], l[r], lag[r]][j]),
            Mat::from_fn(rows, 2, |r, j| [1.0, lag[r]][j]),
            false,
        ),
        other => panic!("unknown method {other}"),
    };
    let input = PeriodInput {
        key: Panel::new(&unit, &period).expect("key"),
        treatment: &treatment,
        design: design.as_ref(),
        numerator: Some(numerator.as_ref()),
        weight: None,
    };
    let options = PeriodOptions {
        models: if pooled {
            ModelForm::Pooled
        } else {
            ModelForm::PerPeriod
        },
        ..PeriodOptions::default()
    };
    let (yt, y) = (t.col("yt"), t.col("y"));
    let (times, fit) = common::timed(common::reps(), || {
        let w = period_weights(&input, &options).expect("weights");
        if pooled {
            let msm = Mat::from_fn(rows, 5, |r, j| [1.0, cum[r], p(r, 2), p(r, 3), p(r, 4)][j]);
            let input = MsmInput {
                rows: None,
                outcome: yt,
                design: msm.as_ref(),
                cluster: None,
            };
            w.weighted_glm(&input, Family::Binomial, WeightVariance::Estimated)
        } else {
            let last = w.last_rows();
            let msm = Mat::from_fn(last.len(), 2, |i, j| [1.0, cum[last[i]]][j]);
            let outcome: Vec<f64> = last.iter().map(|&r| y[r]).collect();
            let input = MsmInput {
                rows: Some(&last),
                outcome: &outcome,
                design: msm.as_ref(),
                cluster: None,
            };
            w.weighted_glm(&input, Family::Binomial, WeightVariance::Estimated)
        }
        .expect("msm")
    });
    let mut lines = Lines::default();
    lines.push_all("b", &fit.coefficients);
    if !pooled {
        for j in 0..fit.coefficients.len() {
            lines.push_opt(&format!("se{j}"), fit.se(j));
        }
    }
    common::finish(&method, n, &times, &lines);
}
