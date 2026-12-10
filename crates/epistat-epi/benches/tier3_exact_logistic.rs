//! Wall time of exact conditional logistic regression, which runs alone: no
//! R package computes it deterministically. The driver and the environment
//! are described in `bench/tier1/common.rs`.
//!
//! `N` is the number of rows, in matched sets of one case and four
//! controls, with a binary exposure of interest that raises the odds of
//! being the case by a factor of 2. Each set has its own intercept, so the
//! enumeration conditions on one event per set. Method: `exact_logistic`.

#[path = "../../../bench/tier1/common.rs"]
mod common;

use common::{Lines, Rng, Table, Writer};
use epistat_epi::engine::ExactData;
use epistat_epi::exact_logistic::ExactLogistic;

const SEED: u64 = 20_261_204;
const SET: usize = 5;

fn generate(n: usize) {
    let mut rng = Rng(SEED);
    let mut out = Writer::create(&common::data_path("exl", n), "set,x,y");
    for set in 0..n / SET {
        let x: Vec<f64> = (0..SET)
            .map(|_| f64::from(u8::from(rng.bernoulli(0.3))))
            .collect();
        let weights: Vec<f64> = x.iter().map(|&v| 1.0 + v).collect();
        let total: f64 = weights.iter().sum();
        let mut u = rng.uniform() * total;
        let mut case = SET - 1;
        for (i, w) in weights.iter().enumerate() {
            if u < *w {
                case = i;
                break;
            }
            u -= w;
        }
        for (i, &v) in x.iter().enumerate() {
            #[expect(clippy::cast_precision_loss, reason = "set numbers below 2^53")]
            out.row(&[set as f64, v, f64::from(u8::from(i == case))]);
        }
    }
}

fn main() {
    let (method, n) = (common::method(), common::size());
    if method == "gen_exl" {
        return generate(n);
    }
    assert_eq!(method, "exact_logistic", "unknown method {method}");
    let t = Table::read(&common::data_path("exl", n));
    let set: Vec<u32> = t.ints("set");
    let (x, y) = (t.col("x"), t.col("y"));
    let (times, fit) = common::timed(common::reps(), || {
        let data = ExactData::new(y).term("x", x).strata(&set);
        ExactLogistic::default().fit_data(&data).expect("fit")
    });
    let term = &fit.terms()[0];
    let mut lines = Lines::default();
    lines.push("estimate", term.estimate().map_or(f64::NAN, |e| e.estimate));
    lines.push(
        "p_sufficient",
        term.sufficient().p_value().unwrap_or(f64::NAN),
    );
    #[expect(
        clippy::cast_precision_loss,
        reason = "a count reported to a few digits"
    )]
    lines.push("work", fit.work() as f64);
    common::finish(&method, n, &times, &lines);
}
