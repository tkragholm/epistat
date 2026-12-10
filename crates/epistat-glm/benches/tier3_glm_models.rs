//! Wall time of the count, risk-ratio and quantile models. The driver and the
//! environment are those of `bench/tier1/common.rs`, run by `bench/run.sh`
//! without an R side, or on its own with `SCRATCH`, `N` and `METHOD` set.
//!
//! Data kind: `zcount` has a normal and a binary covariate, an exposure time,
//! a count `y` with structural zeros and log-normal heterogeneity. Methods:
//! `hurdle_poisson`, `hurdle_negbin`, `zeroinfl_poisson` and
//! `zeroinfl_negbin`, each fitting the model with the log exposure as the
//! count offset and both covariates in both parts, `logbinomial`, the
//! log-binomial model of `y > 0` on both covariates, and `quantreg`, the
//! quantile regression of `ln t + x1` plus noise at `τ = 0.1, 0.5, 0.9` with
//! the `nid` standard errors, and `conditional_poisson`, the count on both
//! covariates with the log exposure as offset within families of three
//! consecutive rows.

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
use epistat_core::OpenProbability;
use epistat_glm::engine::ConditionalPoissonData;
use epistat_glm::engine::GlmData;
use epistat_glm::{
    Clusters, ConditionalPoisson, CountDist, Hurdle, LogBinomial, QuantReg, ZeroInfl,
};
use epistat_linalg::Mat;

const SEED: u64 = 20_261_204;

fn generate(n: usize) {
    let mut rng = Rng(SEED);
    let mut out = Writer::create(&common::data_path("zcount", n), "x1,x2,t,y");
    for _ in 0..n {
        let x1 = rng.normal();
        let x2 = f64::from(u8::from(rng.bernoulli(0.4)));
        let t = 0.5 + 2.0 * rng.uniform();
        let pi = math::expit(0.6 * x1 - 0.8);
        let y = if rng.bernoulli(pi) {
            0.0
        } else {
            let eta = 0.4 + 0.3 * x1 - 0.5 * x2 + 0.5 * rng.normal();
            rng.poisson(t * math::exp(eta))
        };
        out.row(&[x1, x2, t, y]);
    }
}

fn main() {
    let (method, n) = (common::method(), common::size());
    if method == "gen_zcount" {
        return generate(n);
    }
    let t = Table::read(&common::data_path("zcount", n));
    let (x1, x2) = (t.col("x1"), t.col("x2"));
    let x = Mat::from_fn(t.len(), 3, |i, j| match j {
        0 => 1.0,
        1 => x1[i],
        _ => x2[i],
    });
    let offset: Vec<f64> = t.col("t").iter().map(|&v| math::ln(v)).collect();
    let y = t.col("y");
    let count = GlmData::builder(x.as_ref(), y)
        .offset(&offset)
        .build()
        .expect("data");
    let zero = GlmData::builder(x.as_ref(), y).build().expect("data");
    let mut lines = Lines::default();
    let reps = common::reps();
    let dist = if method.ends_with("negbin") {
        CountDist::NegBin
    } else {
        CountDist::Poisson
    };
    let times = match method.as_str() {
        "hurdle_poisson" | "hurdle_negbin" => {
            let (times, fit) = common::timed(reps, || {
                Hurdle::new(dist).fit_data(&count, &zero).expect("hurdle")
            });
            lines.push_all("count", fit.count());
            lines.push_all("zero", fit.zero());
            lines.push("loglik", fit.log_likelihood());
            times
        }
        "zeroinfl_poisson" | "zeroinfl_negbin" => {
            let (times, fit) = common::timed(reps, || {
                ZeroInfl::new(dist)
                    .fit_data(&count, &zero)
                    .expect("zeroinfl")
            });
            lines.push_all("count", fit.count());
            lines.push_all("zero", fit.zero());
            lines.push("loglik", fit.log_likelihood());
            times
        }
        "logbinomial" => {
            let any: Vec<f64> = y.iter().map(|&c| f64::from(u8::from(c > 0.0))).collect();
            let data = GlmData::builder(x.as_ref(), &any).build().expect("data");
            let (times, fit) = common::timed(reps, || {
                LogBinomial::new().fit_data(&data).expect("log-binomial")
            });
            lines.push_all("beta", fit.estimates());
            lines.push("loglik", fit.log_likelihood());
            lines.push("active", fit.n_active_constraints() as f64);
            times
        }
        "quantreg" => {
            let tt = t.col("t");
            let outcome: Vec<f64> = (0..t.len())
                .map(|i| math::ln(tt[i]) + x1[i] + (1.0 + x2[i]) * (y[i] - 1.0))
                .collect();
            let data = GlmData::builder(x.as_ref(), &outcome)
                .build()
                .expect("data");
            let taus = [0.1, 0.5, 0.9].map(|tau| OpenProbability::new(tau).expect("tau"));
            let (times, fits) = common::timed(reps, || {
                QuantReg::new()
                    .fit_quantiles_data(&data, &taus)
                    .into_iter()
                    .map(|fit| fit.expect("quantreg"))
                    .collect::<Vec<_>>()
            });
            for fit in &fits {
                lines.push_all(&format!("beta_{}_", fit.tau()), fit.estimates());
                lines.push(
                    &format!("iterations_{}", fit.tau()),
                    fit.iterations() as f64,
                );
            }
            times
        }
        "conditional_poisson" => {
            let codes: Vec<u32> = (0..t.len()).map(|i| (i / 3) as u32).collect();
            let groups = Clusters::from_codes(&codes);
            let (times, fit) = common::timed(reps, || {
                ConditionalPoisson::new()
                    .fit_data(&ConditionalPoissonData::new(count, &groups).unwrap())
                    .expect("conditional Poisson")
            });
            for (j, c) in fit.estimates().iter().enumerate() {
                lines.push_opt(&format!("beta{j}"), *c);
            }
            lines.push("loglik", fit.log_likelihood());
            times
        }
        other => panic!("unknown method {other}"),
    };
    common::finish(&method, n, &times, &lines);
}
