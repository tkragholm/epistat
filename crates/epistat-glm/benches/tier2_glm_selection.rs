//! Wall time of the scores and bread of a fit, the calibration of a binary
//! prediction and stepwise selection. The driver and the environment are
//! those of `bench/tier1/common.rs`; the program runs on its own, with
//! `SCRATCH`, `N` and `METHOD` set, up to `10^5` rows.
//!
//! Data kind: `gbinary` has four normal covariates, a three-level factor and
//! a binary `y` from a logistic model in two of the covariates and the
//! factor. Every method fits the logistic model of all five terms outside the
//! timing and times one call: `scores`, `bread`, `hosmer_lemeshow` (ten
//! groups at the quantiles of the fitted risks) and `calibration_line` (of
//! the fitted risks).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "a benchmark program: sizes and codes are small whole numbers"
)]

#[path = "../../../bench/tier1/common.rs"]
mod common;

use common::{Lines, Rng, Table, Writer};
use epistat_core::Level;
use epistat_glm::calibration::{Grouping, calibration_line};
use epistat_glm::{Family, Glm, GlmData, Link};
use epistat_linalg::Mat;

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
        let y = f64::from(u8::from(rng.bernoulli(1.0 / (1.0 + (-eta).exp()))));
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
    let fit = model.fit(&data).expect("fit");
    let mut lines = Lines::default();
    let reps = common::reps();
    let times = match method.as_str() {
        "scores" => {
            let (times, s) = common::timed(reps, || fit.scores(&data).expect("scores"));
            lines.push("score0", s.as_slice()[0]);
            times
        }
        "bread" => {
            let (times, b) = common::timed(reps, || fit.bread(&data).expect("bread"));
            lines.push("bread0", b.as_slice()[0]);
            times
        }
        "hosmer_lemeshow" => {
            let (times, h) = common::timed(reps, || {
                fit.hosmer_lemeshow(&data, Grouping::Quantiles(10))
                    .expect("hosmer_lemeshow")
            });
            lines.push_opt("statistic", h.test.statistic);
            times
        }
        "calibration_line" => {
            let (times, c) = common::timed(reps, || {
                calibration_line(y, &fit.fitted, Level::P95).expect("calibration_line")
            });
            lines.push("slope", c.slope.estimate);
            times
        }
        other => panic!("unknown method {other}"),
    };
    common::finish(&method, n, &times, &lines);
}
