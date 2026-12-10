//! Wall time of the estimators for a treatment given once, set against
//! `stdReg::stdGlm` on the same data (`bench/tier3/point.R`). The driver and
//! the environment are described in `bench/tier1/common.rs`.
//!
//! The data (`ptd`) have two covariates, a binary treatment whose
//! probability depends on them, and a binary outcome.
//! Method `gcomp`: g-computation with a logistic outcome model that has the
//! product of the treatment and the first covariate, and the variance that
//! includes the model. The numbers compared are the two means and their
//! standard errors, which R gives with the divisor `n - 1` (see
//! `epistat_causal::gcomputation`), so they agree to `1 / (2 n)` relative.
//! Method `ipw`: the Hájek means of the effect in the population from a
//! logistic propensity model, with the variance that includes the model,
//! against `WeightIt::lm_weightit`. Method `dr_clever`: the outcome model
//! of `gcomp` with the clever covariates of the ATE from that propensity
//! model, standardised, with the variance of both models; R fits the two
//! models and averages the predictions, so the numbers compared are the
//! means.

#[path = "../../../bench/tier1/common.rs"]
mod common;

use common::{Lines, Rng, Table, Writer};
use epistat_causal::Estimand;
use epistat_causal::engine::{GcomputationInput, IpwInput};
use epistat_causal::gcomputation::{Gcomputation, RegressionForm};
use epistat_causal::ipw::Ipw;
use epistat_glm::Family;
use epistat_glm::engine::GlmData;
use epistat_kernels::math;
use epistat_linalg::Mat;

const SEED: u64 = 20_261_205;

fn expit(z: f64) -> f64 {
    math::expit(z)
}

fn generate(n: usize) {
    let mut rng = Rng(SEED);
    let mut out = Writer::create(&common::data_path("ptd", n), "x1,x2,a,y");
    for _ in 0..n {
        let x1 = rng.normal();
        let x2 = f64::from(u8::from(rng.bernoulli(0.4)));
        let a = f64::from(u8::from(rng.bernoulli(expit(0.4 * x1 - 0.5 * x2 - 0.1))));
        let y = f64::from(u8::from(
            rng.bernoulli(expit(-0.5 + 0.8 * x1 + 0.6 * x2 + 0.7 * a)),
        ));
        out.row(&[x1, x2, a, y]);
    }
}

fn main() {
    let (method, n) = (common::method(), common::size());
    if method == "gen_ptd" {
        generate(n);
        return;
    }
    let t = Table::read(&common::data_path("ptd", n));
    let (x1, x2, y) = (t.col("x1"), t.col("x2"), t.col("y"));
    let treatment = t.flags("a");
    let design = |a: f64| Mat::from_fn(n, 5, |i, j| [1.0, a, x1[i], x2[i], a * x1[i]][j]);
    let (treated, control) = (design(1.0), design(0.0));
    let input = GcomputationInput {
        outcome: y,
        treatment: &treatment,
        treated_design: treated.as_ref(),
        control_design: control.as_ref(),
        weight: None,
        cluster: None,
    };
    let z = Mat::from_fn(n, 3, |i, j| [1.0, x1[i], x2[i]][j]);
    let contrast = match method.as_str() {
        "gcomp" => {
            let (times, fit) = common::timed(common::reps(), || {
                Gcomputation::new(Estimand::Ate, Family::Binomial)
                    .fit_data(&input)
                    .expect("g-computation")
            });
            (times, *fit.contrast())
        }
        "ipw" => {
            let a: Vec<f64> = treatment.iter().map(|&a| f64::from(u8::from(a))).collect();
            let propensity = GlmData::builder(z.as_ref(), &a)
                .build()
                .expect("propensity data");
            let input = IpwInput {
                propensity: &propensity,
                outcome: y,
                cluster: None,
            };
            let (times, fit) = common::timed(common::reps(), || {
                Ipw::new(Estimand::Ate)
                    .outcome("y")
                    .fit_data(&input)
                    .expect("weighting")
            });
            (times, *fit.contrast())
        }
        "dr_clever" => {
            let (times, fit) = common::timed(common::reps(), || {
                Gcomputation::new(Estimand::Ate, Family::Binomial)
                    .doubly_robust(RegressionForm::CleverCovariates)
                    .fit_doubly_robust_data(&input, z.as_ref())
                    .expect("clever covariates")
            });
            (times, *fit.contrast())
        }
        other => panic!("unknown method {other}"),
    };
    let (times, c) = contrast;
    let mut lines = Lines::default();
    lines.push("mean1", c.mean1.estimate);
    lines.push("mean0", c.mean0.estimate);
    if method != "dr_clever" {
        lines.push_opt("se_mean1", c.mean1.se);
        lines.push_opt("se_mean0", c.mean0.se);
    }
    common::finish(&method, n, &times, &lines);
}
