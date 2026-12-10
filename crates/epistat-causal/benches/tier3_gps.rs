//! Wall time of the generalised propensity score weights for a treatment with
//! three levels and the weighted means of the levels with the M-estimation
//! covariance, set against `WeightIt::weightit(method = "glm")` and
//! `glm_weightit` on the same data (`bench/tier3/gps.R`). The driver and the
//! environment are described in `bench/tier1/common.rs`.
//!
//! The data (`gpsd`) have two covariates, a treatment with three levels and a
//! continuous outcome. Method `gps_levels`: the ATE weights and the regression
//! of the outcome on the levels. The numbers compared are its coefficients and
//! standard errors; `WeightIt` stops its multinomial fit at a relative change
//! of the log-likelihood of `1e-12`, so they agree to about `1e-7`.

#[path = "../../../bench/tier1/common.rs"]
mod common;

use common::{Lines, Rng, Table, Writer};
use epistat_causal::balancing::WeightVariance;
use epistat_causal::engine::{GpsInput, GpsTreatment};
use epistat_causal::gps::{Gps, GpsEstimand};
use epistat_kernels::math;
use epistat_linalg::Mat;

const SEED: u64 = 20_261_206;

fn generate(n: usize) {
    let mut rng = Rng(SEED);
    let mut out = Writer::create(&common::data_path("gpsd", n), "x1,x2,a,y");
    for _ in 0..n {
        let x1 = rng.normal();
        let x2 = f64::from(u8::from(rng.bernoulli(0.4)));
        let e = [0.0, 0.5 * x1 - 0.3 * x2, -0.4 + 0.3 * x1 + 0.6 * x2].map(math::exp);
        let total = e[0] + e[1] + e[2];
        let u = rng.uniform();
        let level = usize::from(u >= e[0] / total) + usize::from(u >= (e[0] + e[1]) / total);
        let effect = [0.0, 0.5, -0.3][level];
        let y = 1.0 + effect + x1 - 0.5 * x2 + rng.normal();
        let a = [0.0, 1.0, 2.0][level];
        out.row(&[x1, x2, a, y]);
    }
}

/// The level written as 0, 1 or 2.
fn level(v: f64) -> usize {
    usize::from(v > 0.5) + usize::from(v > 1.5)
}

fn main() {
    let (method, n) = (common::method(), common::size());
    if method == "gen_gpsd" {
        generate(n);
        return;
    }
    assert_eq!(method, "gps_levels", "unknown method {method}");
    let t = Table::read(&common::data_path("gpsd", n));
    let (x1, x2) = (t.col("x1"), t.col("x2"));
    let a: Vec<usize> = t.col("a").iter().map(|&v| level(v)).collect();
    let design = Mat::from_fn(n, 3, |i, j| [1.0, x1[i], x2[i]][j]);
    let levels = Mat::from_fn(n, 3, |i, j| match j {
        0 => 1.0,
        _ => f64::from(u8::from(a[i] == j)),
    });
    let input = GpsInput {
        treatment: GpsTreatment::Levels(&a),
        design: design.as_ref(),
        weight: None,
    };
    let (times, fit) = common::timed(common::reps(), || {
        let w = Gps::new(GpsEstimand::Ate)
            .fit_data(&input)
            .expect("gps_weights");
        w.weighted_regression(t.col("y"), levels.as_ref(), None, WeightVariance::Estimated)
            .expect("regression")
    });
    let mut lines = Lines::default();
    for j in 0..3 {
        lines.push(&format!("coef{j}"), fit.estimates()[j]);
        lines.push_opt(&format!("se{j}"), fit.se(j));
    }
    common::finish(&method, n, &times, &lines);
}
