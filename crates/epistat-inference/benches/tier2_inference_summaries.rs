//! Wall time of the one-step correction and of a simulation study's
//! summary. The driver and the environment are
//! those of `bench/tier1/common.rs`; `bench/run.sh` is the driver, and the
//! program runs alone, up to `10^5` rows.
//!
//! Data kind: `onestep` has an outcome `y` observed where `r` is 1, and the
//! fitted values `m` of an outcome model and `pi` of a response model. The
//! method `one_step` forms the influence values of the mean of `y`, corrects
//! the plug-in mean of `m` by them and clusters the variance in groups of
//! five rows. The method `simsum` takes `m` as estimates of 1, `pi` as their
//! standard errors, and gives their performance measures.

use epistat_kernels::math;

#[path = "../../../bench/tier1/common.rs"]
mod common;

use common::{Lines, Rng, Table, Writer};
use epistat_core::Level;
use epistat_inference::one_step::one_step;
use epistat_inference::simulation::summarise;
use epistat_inference::{ClusterRule, Clusters, Influence, InfluenceScale, Keys};

const SEED: u64 = 20_261_205;

fn generate(n: usize) {
    let mut rng = Rng(SEED);
    let mut out = Writer::create(&common::data_path("onestep", n), "y,r,m,pi");
    for _ in 0..n {
        let x = rng.normal();
        let m = 1.0 + x;
        let pi = math::expit(0.5 + 0.8 * x);
        let r = rng.bernoulli(pi);
        let y = if r { m + rng.normal() } else { 0.0 };
        out.row(&[y, f64::from(u8::from(r)), m, pi]);
    }
}

fn main() {
    let (method, n) = (common::method(), common::size());
    if method == "gen_onestep" {
        return generate(n);
    }
    let t = Table::read(&common::data_path("onestep", n));
    let (y, r, m, pi) = (t.col("y"), t.col("r"), t.col("m"), t.col("pi"));
    if method == "simsum" {
        let mut lines = Lines::default();
        let (times, s) = common::timed(common::reps(), || {
            summarise(m, pi, &[1.0], Level::P95).expect("summary")
        });
        lines.push_opt("bias", s.bias.value);
        lines.push_opt("coverage", s.coverage.value);
        common::finish(&method, n, &times, &lines);
        return;
    }
    assert_eq!(method, "one_step", "unknown method {method}");
    let rows = u32::try_from(n).expect("a size below 2^32");
    let groups: Vec<u32> = (0..rows).map(|i| i / 5).collect();
    let mut lines = Lines::default();
    let (times, corrected) = common::timed(common::reps(), || {
        let plug_in = m.iter().sum::<f64>() / m.len() as f64;
        let d: Vec<f64> = (0..m.len())
            .map(|i| r[i] * (y[i] - m[i]) / pi[i] + m[i] - plug_in)
            .collect();
        let influence = Influence::from_values(
            d,
            Keys::Rows((0..rows).collect()),
            1,
            InfluenceScale::PerUnit,
            ClusterRule::SmallSample,
        )
        .expect("influence");
        let clusters = Clusters::per_row(&groups).expect("clusters");
        one_step(&[plug_in], &influence, Some(&clusters)).expect("one step")
    });
    lines.push("estimate", corrected.estimate[0]);
    lines.push_opt("se", corrected.standard_errors()[0]);
    common::finish(&method, n, &times, &lines);
}
