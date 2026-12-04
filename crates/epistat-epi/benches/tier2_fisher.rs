//! Wall time of Fisher's exact test, with the conditional odds ratio and its
//! interval, on `N` two-by-two tables of up to 400 people each. The driver
//! and the environment are those of `bench/tier1/common.rs`, run by
//! `bench/run.sh`. The data kind `fish` is written by `METHOD=gen_fish` from
//! a fixed seed and read by both sides (`bench/tier2/sparse_bench.R` is the R
//! side, `fisher.test`).
//!
//! Method: `fisher`, `N` tables.

#[path = "../../../bench/tier1/common.rs"]
mod common;

use common::{Lines, Rng, Table, Writer};
use epistat_epi::Counts2x2;
use epistat_epi::fisher::{FisherOptions, fisher_test};

const SEED: u64 = 20_261_204;

fn generate(n: usize) {
    let mut rng = Rng(SEED);
    let mut out = Writer::create(&common::data_path("fish", n), "a,b,c,d");
    for _ in 0..n {
        let cells: Vec<f64> = (0..4).map(|_| rng.below(100) as f64).collect();
        out.row(&cells);
    }
}

fn main() {
    let (method, n) = (common::method(), common::size());
    if method == "gen_fish" {
        return generate(n);
    }
    assert_eq!(method, "fisher", "unknown method {method}");
    let t = Table::read(&common::data_path("fish", n));
    let (a, b, c, d) = (t.col("a"), t.col("b"), t.col("c"), t.col("d"));
    let options = FisherOptions::default();
    let (times, sums) = common::timed(common::reps(), || {
        let (mut p, mut lower) = (0.0, 0.0);
        for i in 0..n {
            let table = Counts2x2 {
                exposed_cases: a[i],
                exposed_noncases: b[i],
                unexposed_cases: c[i],
                unexposed_noncases: d[i],
            };
            let test = fisher_test(&table, &options).expect("test");
            p += test.p_value;
            lower += test.interval.lower.unwrap_or(0.0);
        }
        (p, lower)
    });
    let mut lines = Lines::default();
    lines.push("sum_p", sums.0);
    lines.push("sum_lower", sums.1);
    common::finish(&method, n, &times, &lines);
}
