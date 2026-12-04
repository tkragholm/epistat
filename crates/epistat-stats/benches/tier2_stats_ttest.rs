//! Wall time of the t-tests. The driver and the environment are those of
//! `bench/tier1/common.rs`; the program runs on its own, with `SCRATCH`, `N`
//! and `METHOD` set, up to `10^5` rows.
//!
//! Data kind: `tpair` has a normal `x`, `y = x - 0.1` plus normal noise, and
//! a group `g` of 0 or 1. The methods time one call each: `one_sample` (of
//! `x`), `paired` (of `x` and `y`), `welch` and `pooled` (of `x` by group).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "a benchmark program: sizes and codes are small whole numbers"
)]

#[path = "../../../bench/tier1/common.rs"]
mod common;

use common::{Lines, Rng, Table, Writer};
use epistat_stats::ttest::{TTestOptions, Variance, one_sample, paired, two_sample};

const SEED: u64 = 20_261_209;

fn generate(n: usize) {
    let mut rng = Rng(SEED);
    let mut out = Writer::create(&common::data_path("tpair", n), "x,y,g");
    for _ in 0..n {
        let x = 5.0 + 1.3 * rng.normal();
        let y = x - 0.1 + 0.5 * rng.normal();
        let g = rng.below(2) as f64;
        out.row(&[x, y, g]);
    }
}

fn main() {
    let (method, n) = (common::method(), common::size());
    if method == "gen_tpair" {
        return generate(n);
    }
    let t = Table::read(&common::data_path("tpair", n));
    let (x, y, g) = (t.col("x"), t.col("y"), t.col("g"));
    let first: Vec<f64> = x
        .iter()
        .zip(g)
        .filter(|(_, g)| **g == 0.0)
        .map(|(x, _)| *x)
        .collect();
    let second: Vec<f64> = x
        .iter()
        .zip(g)
        .filter(|(_, g)| **g != 0.0)
        .map(|(x, _)| *x)
        .collect();
    let options = TTestOptions::default();
    let mut lines = Lines::default();
    let reps = common::reps();
    let (times, result) = match method.as_str() {
        "one_sample" => common::timed(reps, || one_sample(x, options).expect("test")),
        "paired" => common::timed(reps, || paired(x, y, options).expect("test")),
        "welch" => common::timed(reps, || {
            two_sample(&first, &second, Variance::Welch, options).expect("test")
        }),
        "pooled" => common::timed(reps, || {
            two_sample(&first, &second, Variance::Pooled, options).expect("test")
        }),
        other => panic!("unknown method {other}"),
    };
    lines.push_opt("statistic", result.test.statistic);
    lines.push_opt("p", result.test.p_value);
    common::finish(&method, n, &times, &lines);
}
