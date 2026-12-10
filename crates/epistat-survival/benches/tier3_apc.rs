//! Wall time of the age-period-cohort model of `epistat_survival::apc`, set
//! against `Epi::apc.fit` (`bench/tier3/apc.R`). The driver environment is
//! described in `bench/tier1/common.rs`: one process times one method on one
//! size.
//!
//! `N` is the number of cells: 100 single years of age by `N / 100` periods
//! over 60 years, with person-time 10^4 per cell and Poisson events from a
//! rate with smooth age, period and cohort effects. Method `apc`: the default
//! model (`ACP`, five knots per scale, person-time weights). The numbers
//! compared are the drift and the deviance of the full model.

#![allow(
    clippy::cast_precision_loss,
    reason = "a benchmark program: cell numbers are small"
)]

#[path = "../../../bench/tier1/common.rs"]
mod common;

use common::{Lines, Rng, Table, Writer};
use epistat_core::Level;
use epistat_kernels::math;
use epistat_survival::engine::apc::{ApcOptions, apc_fit};

const SEED: u64 = 20_261_204;

fn generate(n: usize) {
    let mut rng = Rng(SEED);
    let periods = (n / 100).max(1);
    let mut out = Writer::create(&common::data_path("apc", n), "A,P,D,Y");
    for i in 0..n {
        let a = (i % 100) as f64;
        let p = 1950.0 + 60.0 * ((i / 100) % periods) as f64 / periods as f64;
        let c = p - a;
        let log_rate =
            -11.0 + 0.06 * a + 0.01 * (p - 1980.0) + 0.3 * math::sin((c - 1900.0) / 20.0);
        let y = 1e4;
        out.row(&[a, p, rng.poisson(y * math::exp(log_rate)), y]);
    }
}

fn main() {
    let (method, n) = (common::method(), common::size());
    if method == "gen_apc" {
        return generate(n);
    }
    assert_eq!(method, "apc", "unknown method {method}");
    let t = Table::read(&common::data_path("apc", n));
    let (times, fit) = common::timed(common::reps(), || {
        apc_fit(
            t.col("A"),
            t.col("P"),
            t.col("D"),
            t.col("Y"),
            &ApcOptions::default(),
            Level::P95,
        )
        .expect("fit")
    });
    let mut lines = Lines::default();
    lines.push_opt("drift", fit.drift().map(|d| d.estimate));
    lines.push("deviance", fit.deviances().age_period_cohort().deviance());
    common::finish(&method, n, &times, &lines);
}
