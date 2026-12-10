//! Wall time of the separation check, the profile likelihood intervals of a
//! logistic model and Firth's penalised logistic regression, on a rare binary
//! outcome with an exposure, a normal confounder and a rare dummy without
//! events, so that the data are quasi-separated. The driver and the
//! environment are those of `bench/tier1/common.rs`, run by `bench/run.sh`.
//! The data kind `sbin` is written by `METHOD=gen_sbin` from a fixed seed and
//! read by both sides (`bench/tier2/sparse_bench.R` is the R side:
//! `detectseparation`, `confint()` and `logistf`). The fit that the profile
//! starts from is not timed.
//!
//! Methods: `separation`, `profile_confint`, `firth` (the fit and its profile
//! intervals) and `firth_fit` (the fit alone), `N` rows.

#![allow(
    clippy::cast_precision_loss,
    reason = "a benchmark program: row numbers are small whole numbers"
)]

use epistat_kernels::math;

#[path = "../../../bench/tier1/common.rs"]
mod common;

use common::{Lines, Rng, Table, Writer};
use epistat_core::Level;
use epistat_glm::engine::GlmData;
use epistat_glm::firth::Firth;
use epistat_glm::profile::Profile;
use epistat_glm::separation;
use epistat_glm::{Family, Glm, Link};
use epistat_linalg::Mat;

const SEED: u64 = 20_261_204;

fn generate(n: usize) {
    let mut rng = Rng(SEED);
    let mut out = Writer::create(&common::data_path("sbin", n), "e,z,d,y");
    for _ in 0..n {
        let z = rng.normal();
        let e = f64::from(u8::from(rng.bernoulli(0.4)));
        let d = f64::from(u8::from(rng.bernoulli(0.02)));
        let eta = -3.0 + 0.7 * e + 0.5 * z;
        let event = rng.bernoulli(math::expit(eta));
        let y = f64::from(u8::from(event && d == 0.0));
        out.row(&[e, z, d, y]);
    }
}

fn main() {
    let (method, n) = (common::method(), common::size());
    if method == "gen_sbin" {
        return generate(n);
    }
    let t = Table::read(&common::data_path("sbin", n));
    let (e, z, d, y) = (t.col("e"), t.col("z"), t.col("d"), t.col("y"));
    let x = Mat::from_fn(n, 4, |i, j| [1.0, e[i], z[i], d[i]][j]);
    let data = GlmData::builder(x.as_ref(), y).build().expect("data");
    let mut lines = Lines::default();
    let times = match method.as_str() {
        "separation" => {
            let (times, check) =
                common::timed(common::reps(), || separation::check(&data).expect("check"));
            let infinite: Vec<f64> = check.infinite().iter().map(|&j| j as f64).collect();
            lines.push_all("infinite", &infinite);
            times
        }
        "profile_confint" => {
            let fit = Glm::new(Family::Binomial, Link::Logit)
                .fit_data(&data)
                .expect("fit");
            let (times, intervals) = common::timed(common::reps(), || {
                fit.profile_intervals_data(&data, &Profile::default())
                    .expect("profile")
            });
            for (j, ci) in intervals.iter().enumerate() {
                let ci = ci.expect("not aliased");
                lines.push_opt(&format!("lower{j}"), ci.lower);
                lines.push_opt(&format!("upper{j}"), ci.upper);
            }
            times
        }
        "firth" => {
            let (times, (fit, intervals)) = common::timed(common::reps(), || {
                let fit = Firth::default().fit_data(&data).expect("firth");
                let intervals = fit
                    .profile_intervals_data(&data, Level::P95)
                    .expect("profile");
                (fit, intervals)
            });
            lines.push_all("coef", fit.estimates());
            for (j, ci) in intervals.iter().enumerate() {
                lines.push_opt(&format!("lower{j}"), ci.lower);
                lines.push_opt(&format!("upper{j}"), ci.upper);
            }
            times
        }
        "firth_fit" => {
            let (times, fit) = common::timed(common::reps(), || {
                Firth::default().fit_data(&data).expect("firth")
            });
            lines.push_all("coef", fit.estimates());
            times
        }
        other => panic!("unknown method {other}"),
    };
    common::finish(&method, n, &times, &lines);
}
