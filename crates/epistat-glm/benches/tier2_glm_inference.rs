//! Wall time of the diagnostics, predictions and tests of a fitted GLM. The
//! driver and the environment are those of `bench/tier1/common.rs`; the
//! program runs on its own, with `SCRATCH`, `N` and `METHOD` set, up to
//! `10^5` rows.
//!
//! Data kind: `gcount` has two normal covariates, a three-level factor, an
//! exposure time and a Poisson count `y`. Every method fits the Poisson model
//! with the log of the exposure as offset outside the timing and times one
//! call: `residuals` (all five kinds), `influence`, `predictions` (on the
//! rows of the fit), `compare` (the model without the factor against the
//! full model), `drop1`, `dispersion` (the NB2 form), `wald` (the factor
//! with the HC3 sandwich), `combinations` (two contrasts with the HC3
//! sandwich) and `qqnorm` (the deviance residuals).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "a benchmark program: sizes and codes are small whole numbers"
)]

use epistat_kernels::math;

#[path = "../../../bench/tier1/common.rs"]
mod common;

use common::{Lines, Rng, Table, Writer};
use epistat_core::Level;
use epistat_glm::diagnostics::Residual;
use epistat_glm::engine::GlmData;
use epistat_glm::engine::compare;
use epistat_glm::engine::dispersion_test;
use epistat_glm::hypotheses::WaldReference;
use epistat_glm::hypotheses::WaldVcov;
use epistat_glm::nested::NestedTest;
use epistat_glm::overdispersion::{Alternative, Trafo};
use epistat_glm::{Family, Glm, Link, SandwichType};
use epistat_linalg::Mat;
use epistat_stats::quantile_plot::qqnorm;

const SEED: u64 = 20_261_204;
const NAMES: [&str; 5] = ["(Intercept)", "x1", "x2", "fb", "fc"];
const TERMS: [&str; 5] = ["(Intercept)", "x1", "x2", "f", "f"];

fn generate(n: usize) {
    let mut rng = Rng(SEED);
    let mut out = Writer::create(&common::data_path("gcount", n), "x1,x2,f,t,y");
    for _ in 0..n {
        let (x1, x2) = (rng.normal(), rng.normal());
        let f = rng.below(3);
        let t = 0.5 + 2.0 * rng.uniform();
        let eta = 0.2 + 0.3 * x1 - 0.2 * x2 + 0.25 * f64::from(u8::from(f == 1));
        let y = rng.poisson(t * math::exp(eta));
        out.row(&[x1, x2, f as f64, t, y]);
    }
}

fn main() {
    let (method, n) = (common::method(), common::size());
    if method == "gen_gcount" {
        return generate(n);
    }
    let t = Table::read(&common::data_path("gcount", n));
    let (x1, x2, f) = (t.col("x1"), t.col("x2"), t.col("f"));
    let x = Mat::from_fn(t.len(), 5, |i, j| match j {
        0 => 1.0,
        1 => x1[i],
        2 => x2[i],
        3 => f64::from(u8::from(f[i] as u8 == 1)),
        _ => f64::from(u8::from(f[i] as u8 == 2)),
    });
    let offset: Vec<f64> = t.col("t").iter().map(|&v| math::ln(v)).collect();
    let y = t.col("y");
    let data = GlmData::builder(x.as_ref(), y)
        .offset(&offset)
        .names(&NAMES)
        .terms(&TERMS)
        .build()
        .expect("data");
    let model = Glm::new(Family::Poisson, Link::Log);
    let fit = model.fit_data(&data).expect("fit");
    let mut lines = Lines::default();
    let reps = common::reps();
    let times = match method.as_str() {
        "residuals" => {
            let (times, r) = common::timed(reps, || {
                [
                    Residual::Response,
                    Residual::Working,
                    Residual::Pearson,
                    Residual::Deviance,
                    Residual::Anscombe,
                ]
                .map(|kind| fit.residuals_data(&data, kind).expect("residuals"))
            });
            lines.push("deviance_residual0", r[3][0]);
            times
        }
        "influence" => {
            let (times, i) = common::timed(reps, || fit.influence_data(&data).expect("influence"));
            lines.push_opt("cooks0", i.cooks_distance[0]);
            times
        }
        "predictions" => {
            let (times, p) = common::timed(reps, || {
                fit.predictions(x.as_ref(), Some(&offset), Level::P95)
                    .expect("predictions")
            });
            lines.push_opt("se0", p.link_se[0]);
            times
        }
        "compare" => {
            let small = Mat::from_fn(t.len(), 3, |i, j| x[(i, j)]);
            let small_data = GlmData::builder(small.as_ref(), y)
                .offset(&offset)
                .build()
                .expect("data");
            let small_fit = model.fit_data(&small_data).expect("fit");
            let (times, c) = common::timed(reps, || {
                compare(
                    &epistat_glm::Anova::new().test(NestedTest::ChiSquare),
                    &small_fit,
                    &small_data,
                    &fit,
                    &data,
                )
                .expect("compare")
            });
            lines.push_opt("statistic", c.test().statistic());
            times
        }
        "drop1" => {
            let (times, d) = common::timed(reps, || {
                fit.drop1_data(&data, NestedTest::ChiSquare).expect("drop1")
            });
            for row in &d.terms {
                lines.push_opt(&format!("lrt_{}", row.term), row.test.statistic());
            }
            times
        }
        "dispersion" => {
            let (times, d) = common::timed(reps, || {
                dispersion_test(
                    &epistat_glm::Overdispersion::new()
                        .trafo(Trafo::Quadratic)
                        .alternative(Alternative::Greater),
                    &fit,
                    &data,
                )
                .expect("dispersion")
            });
            lines.push("alpha", d.estimate());
            times
        }
        "wald" => {
            let (times, w) = common::timed(reps, || {
                fit.wald_test_data(
                    &data,
                    &["fb", "fc"],
                    WaldVcov::Robust(SandwichType::Hc3),
                    WaldReference::ChiSquare,
                )
                .expect("wald")
            });
            lines.push_opt("statistic", w.statistic());
            times
        }
        "combinations" => {
            let combos: [&[(&str, f64)]; 2] =
                [&[("x1", 1.0), ("x2", 1.0)], &[("fb", 1.0), ("fc", -1.0)]];
            let (times, e) = common::timed(reps, || {
                fit.linear_combinations_data(
                    &data,
                    &combos,
                    WaldVcov::Robust(SandwichType::Hc3),
                    Level::P95,
                )
                .expect("combinations")
            });
            lines.push("estimate0", e[0].estimate);
            times
        }
        "qqnorm" => {
            let r = fit
                .residuals_data(&data, Residual::Deviance)
                .expect("residuals");
            let (times, q) = common::timed(reps, || qqnorm(&r).expect("qqnorm"));
            lines.push("x0", q.theoretical[0]);
            times
        }
        other => panic!("unknown method {other}"),
    };
    common::finish(&method, n, &times, &lines);
}
