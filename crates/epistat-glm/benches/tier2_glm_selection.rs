//! Wall time of the scores and bread of a fit, the calibration of a binary
//! prediction and stepwise selection. The driver and the environment are
//! those of `bench/tier1/common.rs`; the program runs on its own, with
//! `SCRATCH`, `N` and `METHOD` set, up to `10^5` rows.
//!
//! Data kind: `gbinary` has four normal covariates, a three-level factor and
//! a binary `y` from a logistic model in two of the covariates and the
//! factor. Every method fits the logistic model of all five terms outside the
//! timing and times one call: `scores`, `bread`, `coefficient_influence`
//! (with its variance clustered in groups of ten rows), `hosmer_lemeshow` (ten
//! groups at the quantiles of the fitted risks), `calibration_line` (of
//! the fitted risks), `add1` (each term added to the model of x1 alone),
//! `step` (both ways by AIC from every term), `eliminate` (backward by the
//! chi-square test at 0.05), `bootstrap` (`eliminate` on 20 resamples) and
//! `design` (the design of x1, the factor and their interaction, built from
//! the columns).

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
use epistat_core::{Bootstrap, Level, Seed};
use epistat_glm::calibration::{Grouping, calibration_line};
use epistat_glm::engine::GlmData;
use epistat_glm::engine::{eliminate, step};
use epistat_glm::nested::NestedTest;
use epistat_glm::selection_bootstrap::bootstrap_selection;
use epistat_glm::stepwise::{Elimination, Step};
use epistat_glm::{Family, Glm, Link};
use epistat_linalg::Mat;
use epistat_linalg::design::{Design, Factor, Intercept, Terms};

const SEED: u64 = 20_261_206;
const NAMES: [&str; 7] = ["(Intercept)", "x1", "x2", "x3", "x4", "fb", "fc"];
const TERMS: [&str; 7] = ["(Intercept)", "x1", "x2", "x3", "x4", "f", "f"];

fn generate(n: usize) {
    let mut rng = Rng(SEED);
    let mut out = Writer::create(&common::data_path("gbinary", n), "x1,x2,x3,x4,f,y");
    for _ in 0..n {
        let x: [f64; 4] = std::array::from_fn(|_| rng.normal());
        let f = rng.below(3);
        let eta = -0.3 + 0.5 * x[0] - 0.4 * x[2] + 0.3 * f64::from(u8::from(f == 1));
        let y = f64::from(u8::from(rng.bernoulli(math::expit(eta))));
        out.row(&[x[0], x[1], x[2], x[3], f as f64, y]);
    }
}

fn main() {
    let (method, n) = (common::method(), common::size());
    if method == "gen_gbinary" {
        return generate(n);
    }
    let t = Table::read(&common::data_path("gbinary", n));
    let columns = [t.col("x1"), t.col("x2"), t.col("x3"), t.col("x4")];
    let f = t.col("f");
    let x = Mat::from_fn(t.len(), 7, |i, j| match j {
        0 => 1.0,
        1..=4 => columns[j - 1][i],
        5 => f64::from(u8::from(f[i] as u8 == 1)),
        _ => f64::from(u8::from(f[i] as u8 == 2)),
    });
    let y = t.col("y");
    let data = GlmData::builder(x.as_ref(), y)
        .names(&NAMES)
        .terms(&TERMS)
        .build()
        .expect("data");
    let model = Glm::new(Family::Binomial, Link::Logit);
    let fit = model.fit_data(&data).expect("fit");
    let mut lines = Lines::default();
    let reps = common::reps();
    let times = match method.as_str() {
        "scores" => {
            let (times, s) = common::timed(reps, || fit.scores_data(&data).expect("scores"));
            lines.push("score0", s.as_slice()[0]);
            times
        }
        "bread" => {
            let (times, b) = common::timed(reps, || fit.bread_data(&data).expect("bread"));
            lines.push("bread0", b.as_slice()[0]);
            times
        }
        "coefficient_influence" => {
            let groups: Vec<u32> = (0..n as u32).map(|i| i / 10).collect();
            let clusters = epistat_glm::Clusters::per_row(&groups).expect("clusters");
            let (times, v) = common::timed(reps, || {
                fit.coefficient_influence_data(&data)
                    .expect("influence")
                    .variance(Some(&clusters))
                    .expect("variance")
            });
            lines.push_opt("variance0", v.get(0, 0));
            times
        }
        "hosmer_lemeshow" => {
            let (times, h) = common::timed(reps, || {
                fit.hosmer_lemeshow_data(&data, Grouping::Quantiles(10))
                    .expect("hosmer_lemeshow")
            });
            lines.push_opt("statistic", h.test.statistic());
            times
        }
        "calibration_line" => {
            let (times, c) = common::timed(reps, || {
                calibration_line(y, fit.fitted(), Level::P95).expect("calibration_line")
            });
            lines.push("slope", c.slope.estimate);
            times
        }
        "add1" => {
            let small = Mat::from_fn(t.len(), 2, |i, j| x[(i, j)]);
            let small_data = GlmData::builder(small.as_ref(), y)
                .terms(&TERMS[..2])
                .build()
                .expect("data");
            let small_fit = model.fit_data(&small_data).expect("fit");
            let (times, a) = common::timed(reps, || {
                small_fit
                    .add1(&small_data, &data, NestedTest::ChiSquare)
                    .expect("add1")
            });
            for row in &a.terms {
                lines.push_opt(&format!("lrt_{}", row.term), row.test.statistic());
            }
            times
        }
        "step" => {
            let (times, s) = common::timed(reps, || {
                step(&Step::new(model.clone()), &data).expect("step")
            });
            lines.push("selected_columns", s.columns().len() as f64);
            times
        }
        "eliminate" => {
            let (times, s) = common::timed(reps, || {
                eliminate(&Elimination::new(model.clone(), 0.05), &data).expect("eliminate")
            });
            lines.push("selected_columns", s.columns().len() as f64);
            times
        }
        "bootstrap" => {
            let (times, b) = common::timed(reps, || {
                bootstrap_selection(&data, Bootstrap::new(20, Seed(SEED)), "x2", |d| {
                    Ok(eliminate(&Elimination::new(model.clone(), 0.05), d)?.into())
                })
                .expect("bootstrap")
            });
            lines.push_opt("inclusion_x2", b.inclusion[2].frequency);
            times
        }
        "design" => {
            let codes: Vec<u32> = f.iter().map(|&v| v as u32).collect();
            let table = epistat_core::Table::builder()
                .col("x1", columns[0])
                .col("f", &codes)
                .build()
                .expect("table");
            let terms = Terms::new()
                .numeric("x1")
                .factor(Factor::new("f").reference("0"))
                .interaction(["x1", "f"]);
            let (times, d) = common::timed(reps, || {
                Design::build(&terms, &table, Intercept::Included).expect("design")
            });
            lines.push("columns", d.x().ncols() as f64);
            times
        }
        other => panic!("unknown method {other}"),
    };
    common::finish(&method, n, &times, &lines);
}
