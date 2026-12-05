//! Wall time of the trimmed mean, the kernel density bandwidths and the
//! influence function of a quantile. The driver and the environment are those
//! of `bench/tier1/common.rs`; `bench/run.sh` is the driver, and the program
//! runs alone, up to `10^5` rows.
//!
//! Data kind: `tloc` has one column `x`, normal with one value in twenty
//! drawn from a wider normal. The methods time one call each: `trimmed_mean` (20 percent from each end),
//! `bandwidth_sj` (the Sheather-Jones bandwidth), `density_nrd0` (the
//! density at 100 points with the `bw.nrd0` bandwidth) and
//! `quantile_influence` (of the median, with the Sheather-Jones bandwidth).

#[path = "../../../bench/tier1/common.rs"]
mod common;

use common::{Lines, Rng, Table, Writer};
use epistat_stats::density::{Bandwidth, KernelDensity, quantile_influence};
use epistat_stats::trimmed::trimmed_mean;

const SEED: u64 = 20_261_205;

fn generate(n: usize) {
    let mut rng = Rng(SEED);
    let mut out = Writer::create(&common::data_path("tloc", n), "x");
    for _ in 0..n {
        let spread = if rng.bernoulli(0.05) { 6.0 } else { 1.0 };
        out.row(&[5.0 + spread * rng.normal()]);
    }
}

fn main() {
    let (method, n) = (common::method(), common::size());
    if method == "gen_tloc" {
        return generate(n);
    }
    let t = Table::read(&common::data_path("tloc", n));
    let x = t.col("x");
    let mut lines = Lines::default();
    let reps = common::reps();
    let times = match method.as_str() {
        "trimmed_mean" => {
            let (times, r) = common::timed(reps, || trimmed_mean(x, 0.2).expect("trimmed"));
            lines.push_opt("estimate", Some(r.estimate));
            lines.push_opt("se", r.se);
            times
        }
        "bandwidth_sj" => {
            let (times, h) = common::timed(reps, || {
                Bandwidth::SheatherJones.select(x).expect("bandwidth")
            });
            lines.push_opt("bw", Some(h));
            times
        }
        "density_nrd0" => {
            let points: Vec<f64> = (0..100).map(|i| 1.0 + 0.08 * f64::from(i)).collect();
            let (times, f) = common::timed(reps, || {
                KernelDensity::new(x, Bandwidth::Nrd0)
                    .expect("density")
                    .evaluate(&points)
            });
            lines.push_opt("density_50", Some(f[50]));
            times
        }
        "quantile_influence" => {
            let (times, q) = common::timed(reps, || {
                quantile_influence(x, 0.5, Bandwidth::SheatherJones).expect("influence")
            });
            lines.push_opt("quantile", Some(q.quantile));
            lines.push_opt("se", Some(q.se));
            times
        }
        other => panic!("unknown method {other}"),
    };
    common::finish(&method, n, &times, &lines);
}
