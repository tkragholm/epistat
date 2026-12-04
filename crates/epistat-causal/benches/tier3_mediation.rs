//! Wall time of regression-based mediation, set against `regmedint::regmedint`
//! on the same data (`bench/tier3/mediation.R`). The driver and the
//! environment are described in `bench/tier1/common.rs`.
//!
//! The data (`med`) have a binary exposure, a continuous mediator, a binary
//! outcome and two covariates. Method `med_linear_logistic`: a linear mediator
//! model and a logistic outcome model with the exposure-mediator product, the
//! covariates at their means, the model-based delta-method variance. The
//! numbers compared are the six effects on the log odds ratio scale and their
//! standard errors. Method `med_bootstrap`, Rust alone: the same models with
//! the bootstrap variance of 200 replicates of persons.

#[path = "../../../bench/tier1/common.rs"]
mod common;

use common::{Lines, Rng, Table, Writer};
use epistat_causal::mediation::{
    MediationInput, MediationOptions, MediationVariance, Regression, mediate_regression,
};
use epistat_causal::{Bootstrap, Seed};
use epistat_linalg::Mat;

const SEED: u64 = 20_261_205;

fn expit(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}

fn generate(n: usize) {
    let mut rng = Rng(SEED);
    let mut out = Writer::create(&common::data_path("med", n), "x,g,a,m,y");
    for _ in 0..n {
        let x = rng.normal();
        let g = f64::from(u8::from(rng.bernoulli(0.4)));
        let a = f64::from(u8::from(rng.bernoulli(expit(0.3 * x - 0.2 * g))));
        let m = 0.6 * a + 0.4 * x - 0.3 * g + rng.normal();
        let p = expit(-1.0 + 0.4 * a + 0.5 * m + 0.3 * a * m + 0.4 * x - 0.2 * g);
        let y = f64::from(u8::from(rng.bernoulli(p)));
        out.row(&[x, g, a, m, y]);
    }
}

fn main() {
    let (method, n) = (common::method(), common::size());
    if method == "gen_med" {
        generate(n);
        return;
    }
    let variance = match method.as_str() {
        "med_linear_logistic" => MediationVariance::ModelBased,
        "med_bootstrap" => MediationVariance::Bootstrap(Bootstrap::new(200, Seed(1))),
        _ => panic!("unknown method {method}"),
    };
    let t = Table::read(&common::data_path("med", n));
    let (x, g) = (t.col("x"), t.col("g"));
    let c = Mat::from_fn(n, 2, |i, j| if j == 0 { x[i] } else { g[i] });
    let input = MediationInput {
        outcome: t.col("y"),
        exposure: t.col("a"),
        mediator: t.col("m"),
        covariates: c.as_ref(),
        covariates_at: None,
        weight: None,
        cluster: None,
    };
    let opts = MediationOptions {
        outcome_model: Regression::Logistic,
        variance,
        ..MediationOptions::default()
    };
    let (times, fit) = common::timed(common::reps(), || {
        mediate_regression(&input, &opts).expect("mediate_regression")
    });
    let mut lines = Lines::default();
    for (name, e) in [
        ("cde", fit.controlled_direct),
        ("pnde", fit.pure_direct),
        ("tnie", fit.total_indirect),
        ("tnde", fit.total_direct),
        ("pnie", fit.pure_indirect),
        ("te", fit.total),
    ] {
        lines.push(name, e.estimate.ln());
        lines.push_opt(&format!("se_{name}"), e.se);
    }
    common::finish(&method, n, &times, &lines);
}
