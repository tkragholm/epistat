//! Wall time of inverse probability weighting for a missing covariate, set
//! against `glm` for the response model and the weighted outcome model on the
//! same data (`bench/tier3/missing.R`). The driver and the environment are
//! described in `bench/tier1/common.rs`.
//!
//! The data (`ipwd`) have two covariates observed on everyone, a covariate
//! missing at random given them and the binary outcome, and the outcome.
//! Method `ipw_missing`: the response weights and the weighted logistic
//! outcome model with the stacked covariance. R fits the two models without
//! the stacked covariance, so the numbers compared are the coefficients; the
//! crate iterates to the root where R stops at its deviance rule, so they
//! agree to within R's last step.

#[path = "../../../bench/tier1/common.rs"]
mod common;

use common::{Lines, Rng, Table, Writer};
use epistat_causal::balancing::WeightVariance;
use epistat_causal::engine::{ResponseInput, ResponseOptions, response_weights};
use epistat_glm::Family;
use epistat_kernels::math;
use epistat_linalg::Mat;

const SEED: u64 = 20_261_207;

fn expit(z: f64) -> f64 {
    math::expit(z)
}

fn generate(n: usize) {
    let mut rng = Rng(SEED);
    let mut out = Writer::create(&common::data_path("ipwd", n), "z1,z2,x,y,r");
    for _ in 0..n {
        let z1 = rng.normal();
        let z2 = f64::from(u8::from(rng.bernoulli(0.4)));
        let x = 0.5 * z1 + rng.normal();
        let y = f64::from(u8::from(rng.bernoulli(expit(-0.5 + 0.8 * x + 0.4 * z1))));
        let r = rng.bernoulli(expit(0.8 + 0.6 * z1 - 0.5 * z2 + 0.8 * y));
        out.row(&[z1, z2, if r { x } else { 0.0 }, y, f64::from(u8::from(r))]);
    }
}

fn main() {
    let (method, n) = (common::method(), common::size());
    if method == "gen_ipwd" {
        generate(n);
        return;
    }
    assert_eq!(method, "ipw_missing", "unknown method {method}");
    let t = Table::read(&common::data_path("ipwd", n));
    let (z1, z2, x, y) = (t.col("z1"), t.col("z2"), t.col("x"), t.col("y"));
    let complete: Vec<bool> = t.col("r").iter().map(|&r| r > 0.5).collect();
    let z = Mat::from_fn(n, 4, |i, j| [1.0, z1[i], z2[i], y[i]][j]);
    let design = Mat::from_fn(n, 3, |i, j| [1.0, x[i], z1[i]][j]);
    let input = ResponseInput {
        complete: &complete,
        design: z.as_ref(),
        weight: None,
    };
    let (times, fit) = common::timed(common::reps(), || {
        let w = response_weights(&input, &ResponseOptions::default()).expect("weights");
        w.weighted_glm_data(
            y,
            design.as_ref(),
            Family::Binomial,
            None,
            WeightVariance::Estimated,
        )
        .expect("outcome model")
    });
    let mut lines = Lines::default();
    for (j, &b) in fit.estimates().iter().enumerate() {
        lines.push(&format!("coef{j}"), b);
    }
    common::finish(&method, n, &times, &lines);
}
