//! Wall time of the prescription sequence symmetry analysis, which runs alone:
//! its R reference is the method written out day by day. The driver and the
//! environment are described in `bench/tier1/common.rs`.
//!
//! `N` is the number of persons, each with a first use of the index drug and
//! of the marker in 40 percent of cases, over a period of ten years and a
//! window of 365 days. Method: `ssa`.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "a benchmark program: days are small whole numbers"
)]

#[path = "../../../bench/tier1/common.rs"]
mod common;

use common::{Lines, Rng, Table, Writer};
use epistat_core::Level;
use epistat_epi::sequence_symmetry::{Design, sequence_symmetry};

const SEED: u64 = 20_261_204;
const DAYS: u64 = 3_650;

fn generate(n: usize) {
    let mut rng = Rng(SEED);
    let mut out = Writer::create(&common::data_path("ssa", n), "index,marker");
    for _ in 0..n {
        let index = if rng.bernoulli(0.4) {
            rng.below(DAYS) as f64
        } else {
            f64::NAN
        };
        let marker = if rng.bernoulli(0.4) {
            rng.below(DAYS) as f64
        } else {
            f64::NAN
        };
        out.row(&[index, marker]);
    }
}

fn main() {
    let (method, n) = (common::method(), common::size());
    if method == "gen_ssa" {
        return generate(n);
    }
    assert_eq!(method, "ssa", "unknown method {method}");
    let t = Table::read(&common::data_path("ssa", n));
    let day = |name: &str| -> Vec<Option<i64>> {
        t.col(name)
            .iter()
            .map(|&v| (!v.is_nan()).then_some(v as i64))
            .collect()
    };
    let (index, marker) = (day("index"), day("marker"));
    let design = Design {
        first_day: 0,
        last_day: DAYS as i64 - 1,
        window: 365,
    };
    let (times, s) = common::timed(common::reps(), || {
        sequence_symmetry(&index, &marker, &design, Level::P95).expect("analysis")
    });
    let mut lines = Lines::default();
    lines.push("index_first", s.index_first as f64);
    lines.push("marker_first", s.marker_first as f64);
    lines.push("null_effect", s.null_effect.unwrap_or(f64::NAN));
    common::finish(&method, n, &times, &lines);
}
