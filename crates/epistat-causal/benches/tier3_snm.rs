//! Wall time of g-estimation of a structural nested mean model at two stages,
//! set against `DTRreg` on the same data (`bench/tier3/snm.R`). The driver and
//! the environment are described in `bench/tier1/common.rs`.
//!
//! The data (`snmd`) have a covariate and a treatment at each of two stages
//! and the outcome. Method `gest`: the blip parameters of both stages with the
//! stacked covariance. `DTRreg` takes the treatment models and the later stage
//! as given in its sandwich, so the numbers compared are the blip parameters;
//! `DTRreg` stops its treatment models at glm's default rule where the crate
//! iterates to the root, so they agree to within R's last step.
//!
//! Method `gest_log`: the log blip of the binary outcome `y > 1.5` at both
//! stages, set against `gesttools::gestSingle` (type 4, the effect modified
//! by the stage's covariate). The treatment-free model of each stage is that
//! of `gesttools`: an intercept, the stage's covariate and the fitted
//! probability of treatment with its product with the covariate, so the
//! treatment models are fitted first, inside the timing, as `gesttools`
//! fits its own.

#[path = "../../../bench/tier1/common.rs"]
mod common;

use common::{Lines, Rng, Table, Writer};
use epistat_causal::engine::{GestInput, GestStage};
use epistat_causal::snm::{BlipScale, GEstimation, StageTerms};
use epistat_glm::engine::GlmData;
use epistat_glm::{Family, Glm, Link};
use epistat_kernels::math;
use epistat_linalg::Mat;

const SEED: u64 = 20_261_208;

fn expit(z: f64) -> f64 {
    math::expit(z)
}

fn generate(n: usize) {
    let mut rng = Rng(SEED);
    let mut out = Writer::create(&common::data_path("snmd", n), "x1,a1,x2,a2,y");
    for _ in 0..n {
        let x1 = rng.normal();
        let a1 = f64::from(u8::from(rng.bernoulli(expit(0.3 * x1))));
        let x2 = 0.5 * x1 + 0.3 * a1 + rng.normal();
        let a2 = f64::from(u8::from(rng.bernoulli(expit(-0.2 + 0.5 * x2))));
        let y = 1.0 + x1 + 0.5 * x2 + a1 * (0.8 - 0.4 * x1) + a2 * (0.5 + 0.6 * x2) + rng.normal();
        out.row(&[x1, a1, x2, a2, y]);
    }
}

fn main() {
    let (method, n) = (common::method(), common::size());
    if method == "gen_snmd" {
        generate(n);
        return;
    }
    if method == "gest_log" {
        log_blip(&method, n);
        return;
    }
    assert_eq!(method, "gest", "unknown method {method}");
    let t = Table::read(&common::data_path("snmd", n));
    let (x1, a1, x2, a2, y) = (
        t.col("x1"),
        t.col("a1"),
        t.col("x2"),
        t.col("a2"),
        t.col("y"),
    );
    let one_x1 = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { x1[i] });
    let one_x2 = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { x2[i] });
    let one_x1_x2 = Mat::from_fn(n, 3, |i, j| [1.0, x1[i], x2[i]][j]);
    let stages = [
        GestStage {
            treatment: a1,
            propensity: one_x1.as_ref(),
            blip: one_x1.as_ref(),
            treatment_free: one_x1.as_ref(),
        },
        GestStage {
            treatment: a2,
            propensity: one_x2.as_ref(),
            blip: one_x2.as_ref(),
            treatment_free: one_x1_x2.as_ref(),
        },
    ];
    let input = GestInput {
        outcome: y,
        stages: &stages,
        weight: None,
        cluster: None,
        association: None,
    };
    let (times, fit) = common::timed(common::reps(), || {
        GEstimation::new(Vec::<StageTerms>::new())
            .fit_data(&input)
            .expect("g_estimation")
    });
    let mut lines = Lines::default();
    for (j, &b) in fit.blip().iter().enumerate() {
        lines.push(&format!("psi{j}"), b);
    }
    common::finish(&method, n, &times, &lines);
}

/// The fitted probabilities of a logistic regression of `a` on `(1, x)`.
fn propensity(x: &[f64], a: &[f64]) -> Vec<f64> {
    let design = Mat::from_fn(x.len(), 2, |i, j| if j == 0 { 1.0 } else { x[i] });
    let data = GlmData::builder(design.as_ref(), a)
        .build()
        .expect("propensity data");
    Glm::new(Family::Binomial, Link::Logit)
        .fit_data(&data)
        .expect("propensity")
        .fitted()
        .to_vec()
}

fn log_blip(method: &str, n: usize) {
    let t = Table::read(&common::data_path("snmd", n));
    let (x1, a1, x2, a2, y) = (
        t.col("x1"),
        t.col("a1"),
        t.col("x2"),
        t.col("a2"),
        t.col("y"),
    );
    let binary: Vec<f64> = y.iter().map(|&v| f64::from(u8::from(v > 1.5))).collect();
    let one_x1 = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { x1[i] });
    let one_x2 = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { x2[i] });
    let (times, fit) = common::timed(common::reps(), || {
        let (p1, p2) = (propensity(x1, a1), propensity(x2, a2));
        let free1 = Mat::from_fn(n, 4, |i, j| [1.0, x1[i], p1[i], p1[i] * x1[i]][j]);
        let free2 = Mat::from_fn(n, 4, |i, j| [1.0, x2[i], p2[i], p2[i] * x2[i]][j]);
        let stages = [
            GestStage {
                treatment: a1,
                propensity: one_x1.as_ref(),
                blip: one_x1.as_ref(),
                treatment_free: free1.as_ref(),
            },
            GestStage {
                treatment: a2,
                propensity: one_x2.as_ref(),
                blip: one_x2.as_ref(),
                treatment_free: free2.as_ref(),
            },
        ];
        let input = GestInput {
            outcome: &binary,
            stages: &stages,
            weight: None,
            cluster: None,
            association: None,
        };
        GEstimation::new(Vec::<StageTerms>::new())
            .scale(BlipScale::Log)
            .fit_data(&input)
            .expect("g_estimation")
    });
    let mut lines = Lines::default();
    for (j, &b) in fit.blip().iter().enumerate() {
        lines.push(&format!("psi{j}"), b);
    }
    common::finish(method, n, &times, &lines);
}
