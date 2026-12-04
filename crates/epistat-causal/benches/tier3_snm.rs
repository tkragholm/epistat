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

#[path = "../../../bench/tier1/common.rs"]
mod common;

use common::{Lines, Rng, Table, Writer};
use epistat_causal::snm::{GestInput, GestOptions, GestStage, g_estimation};
use epistat_linalg::Mat;

const SEED: u64 = 20_261_208;

fn expit(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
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
    };
    let (times, fit) = common::timed(common::reps(), || {
        g_estimation(&input, &GestOptions::default()).expect("g_estimation")
    });
    let mut lines = Lines::default();
    for (j, &b) in fit.blip().iter().enumerate() {
        lines.push(&format!("psi{j}"), b);
    }
    common::finish(&method, n, &times, &lines);
}
