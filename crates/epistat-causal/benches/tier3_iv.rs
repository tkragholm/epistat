//! Wall time of the instrumental variable estimators, set against
//! `AER::ivreg` and two-stage residual inclusion written out with `lm` and
//! `glm` on the same data (`bench/tier3/iv.R`). The driver and the
//! environment are described in `bench/tier1/common.rs`.
//!
//! The data (`ivd`) have two endogenous regressors, three instruments, a
//! covariate, a continuous and a binary outcome. Methods:
//!
//! * `iv_2sls`: two-stage least squares of the continuous outcome on both
//!   regressors and the covariate, with the robust covariance and the
//!   diagnostics;
//! * `iv_tsri`: two-stage residual inclusion of the binary outcome on the first
//!   regressor and the covariate, with the stacked covariance. R gives the
//!   naive second-stage standard errors, so only the coefficients are compared;
//! * `iv_weak`: the Anderson-Rubin and conditional likelihood ratio tests of
//!   the coefficient 0.5 of the first regressor with the instruments `z1` and
//!   `z3` and the covariate, with their 95% sets, against `ivmodel`'s
//!   `AR.test` and `CLR`.
//!
//! The numbers compared are the coefficients, and the two statistics for
//! `iv_weak`.

#[path = "../../../bench/tier1/common.rs"]
mod common;

use common::{Lines, Rng, Table, Writer};
use epistat_causal::iv::{IvInput, IvOptions, TsriOptions, tsri, two_sls};
use epistat_causal::weak_iv::{AndersonRubinOptions, ClrOptions, anderson_rubin, conditional_lr};
use epistat_linalg::Mat;

const SEED: u64 = 20_261_204;

fn generate(n: usize) {
    let mut rng = Rng(SEED);
    let mut out = Writer::create(&common::data_path("ivd", n), "x,z1,z2,z3,a1,a2,y,yb");
    for _ in 0..n {
        let (x, u) = (rng.normal(), rng.normal());
        let (z1, z2) = (rng.normal(), rng.normal());
        let z3 = f64::from(u8::from(rng.bernoulli(0.4)));
        let a1 = 0.8 * z1 + 0.4 * z3 + 0.3 * x + u + rng.normal();
        let a2 = 0.6 * z2 - 0.5 * z1 + 0.5 * u + rng.normal();
        let y = 1.0 + 0.7 * a1 - 0.4 * a2 + 0.5 * x + 1.5 * u + rng.normal();
        let p = 1.0 / (1.0 + (-(-0.5 + 0.6 * a1 + 0.4 * x + 0.8 * u)).exp());
        let yb = f64::from(u8::from(rng.bernoulli(p)));
        out.row(&[x, z1, z2, z3, a1, a2, y, yb]);
    }
}

fn main() {
    let (method, n) = (common::method(), common::size());
    if method == "gen_ivd" {
        generate(n);
        return;
    }
    let t = Table::read(&common::data_path("ivd", n));
    let (x, a1, a2) = (t.col("x"), t.col("a1"), t.col("a2"));
    let (z1, z2, z3) = (t.col("z1"), t.col("z2"), t.col("z3"));
    let exogenous = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { x[i] });
    let mut lines = Lines::default();
    let times = match method.as_str() {
        "iv_2sls" => {
            let endogenous = Mat::from_fn(n, 2, |i, j| if j == 0 { a1[i] } else { a2[i] });
            let instruments = Mat::from_fn(n, 3, |i, j| [z1[i], z2[i], z3[i]][j]);
            let input = IvInput {
                outcome: t.col("y"),
                endogenous: endogenous.as_ref(),
                exogenous: exogenous.as_ref(),
                instruments: instruments.as_ref(),
                weight: None,
                cluster: None,
            };
            let (times, fit) = common::timed(common::reps(), || {
                two_sls(&input, &IvOptions::default()).expect("two_sls")
            });
            lines.push_all("coef", &fit.coefficients);
            times
        }
        "iv_tsri" => {
            let endogenous = Mat::from_fn(n, 1, |i, _| a1[i]);
            let instruments = Mat::from_fn(n, 2, |i, j| if j == 0 { z1[i] } else { z3[i] });
            let input = IvInput {
                outcome: t.col("yb"),
                endogenous: endogenous.as_ref(),
                exogenous: exogenous.as_ref(),
                instruments: instruments.as_ref(),
                weight: None,
                cluster: None,
            };
            let (times, fit) = common::timed(common::reps(), || {
                tsri(&input, &TsriOptions::default()).expect("tsri")
            });
            lines.push_all("coef", &fit.coefficients);
            times
        }
        "iv_weak" => {
            let endogenous = Mat::from_fn(n, 1, |i, _| a1[i]);
            let instruments = Mat::from_fn(n, 2, |i, j| if j == 0 { z1[i] } else { z3[i] });
            let input = IvInput {
                outcome: t.col("y"),
                endogenous: endogenous.as_ref(),
                exogenous: exogenous.as_ref(),
                instruments: instruments.as_ref(),
                weight: None,
                cluster: None,
            };
            let (times, stats) = common::timed(common::reps(), || {
                let ar = anderson_rubin(
                    &input,
                    &AndersonRubinOptions {
                        null: 0.5,
                        ..AndersonRubinOptions::default()
                    },
                )
                .expect("anderson_rubin");
                let clr = conditional_lr(
                    &input,
                    &ClrOptions {
                        null: 0.5,
                        ..ClrOptions::default()
                    },
                )
                .expect("conditional_lr");
                [ar.test.statistic, clr.test.statistic].map(|s| s.unwrap_or(f64::NAN))
            });
            lines.push_all("coef", &stats);
            times
        }
        other => panic!("unknown method {other}"),
    };
    common::finish(&method, n, &times, &lines);
}
