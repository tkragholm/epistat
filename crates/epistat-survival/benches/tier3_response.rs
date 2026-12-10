//! Wall time of the Cox model of the complete cases weighted by inverse
//! probability of response weights, `epistat_survival::weighting::response`.
//! The driver environment is described in `bench/tier1/common.rs`: one
//! process times one method on one size. There is no R side: R has no
//! function for the stacked variance.
//!
//! `N` persons with a covariate `x1` missing at random given an observed `v`
//! and the event indicator, two thirds complete, exponential event and
//! censoring times. Method `ipw_missing_cox`: the logistic response model on
//! `(1, v, status, x2)` and the weighted Cox model on `(x1, x2)` with Efron
//! ties, both variances. The numbers written are the coefficients and their
//! standard errors.

#![allow(
    clippy::cast_precision_loss,
    reason = "a benchmark program: person numbers are small"
)]

#[path = "../../../bench/tier1/common.rs"]
mod common;

use common::{Lines, Rng, Table, Writer};
use epistat_glm::response::{ResponseModel, ResponseOptions};
use epistat_kernels::math;
use epistat_linalg::Mat;
use epistat_survival::engine::SurvData;
use epistat_survival::{Cox, Surv};

const SEED: u64 = 20_261_204;

fn generate(n: usize) {
    let mut rng = Rng(SEED);
    let mut out = Writer::create(
        &common::data_path("ipwc", n),
        "v,x1,x2,stop,status,complete",
    );
    for _ in 0..n {
        let v = rng.normal();
        let x1 = 0.7 * v + 0.714 * rng.normal();
        let x2 = f64::from(u8::from(rng.bernoulli(0.4)));
        let t = -math::ln(rng.uniform()) / (0.2 * math::exp(0.5 * x1 + 0.4 * x2));
        let c = -math::ln(rng.uniform()) / 0.1;
        let stop = (t.min(c).min(6.0) * 10.0).round() / 10.0 + 0.1;
        let status = f64::from(u8::from(t <= c.min(6.0)));
        let eta = 1.0 + 0.8 * v + 0.6 * status - 0.3 * x2;
        let complete = rng.bernoulli(math::expit(eta));
        out.row(&[v, x1, x2, stop, status, f64::from(u8::from(complete))]);
    }
}

fn main() {
    let (method, n) = (common::method(), common::size());
    if method == "gen_ipwc" {
        return generate(n);
    }
    assert_eq!(method, "ipw_missing_cox", "unknown method {method}");
    let t = Table::read(&common::data_path("ipwc", n));
    let (v, x1, x2) = (t.col("v"), t.col("x1"), t.col("x2"));
    let stop = t.col("stop");
    let status: Vec<i32> = t.ints("status");
    let complete = t.flags("complete");
    let z = Mat::from_fn(n, 4, |i, j| match j {
        0 => 1.0,
        1 => v[i],
        2 => f64::from(status[i]),
        _ => x2[i],
    });
    let x = Mat::from_fn(n, 2, |i, j| if j == 0 { x1[i] } else { x2[i] });
    let data = SurvData::builder(stop, &status).build().expect("data");
    let (times, fit) = common::timed(common::reps(), || {
        let model = ResponseModel::fit(&complete, z.as_ref(), None, &ResponseOptions::default())
            .expect("response model");
        epistat_survival::engine::weighting::response::cox_fit(
            &data,
            x.as_ref(),
            &model,
            None,
            &Cox::new(Surv::engine()),
        )
        .expect("fit")
    });
    let mut lines = Lines::default();
    let coefficients: Vec<f64> = fit
        .estimates()
        .iter()
        .map(|c| c.unwrap_or(f64::NAN))
        .collect();
    let se: Vec<f64> = fit.se().iter().map(|s| s.unwrap_or(f64::NAN)).collect();
    lines.push_all("beta", &coefficients);
    lines.push_all("se", &se);
    common::finish(&method, n, &times, &lines);
}
