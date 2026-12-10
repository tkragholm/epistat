//! `cox::fit` and `cox::score_residuals` give identical bits in rayon pools of
//! 1, 2, 3, 4 and 8 threads.

#![expect(
    clippy::cast_possible_truncation,
    reason = "the inputs are a few thousand rows, far below the limits of the casts"
)]

use epistat_survival::Seed;
use epistat_linalg::Mat;
use epistat_rng::Stream;
use epistat_survival::engine::SurvData;
use crate::common::fit;
use epistat_survival::CoxTies;
use epistat_survival::engine::cox::score_residuals;
use epistat_testkit::{POOLS, absent, absent_all, assert_same_on_pools};

/// Strata, delayed entry, case weights with zeros, clusters, tied times, three
/// event codes and a design of four columns of which one is aliased.
#[test]
fn cox_fit_and_residuals() {
    let n = 2503;
    let mut rng = Stream::seeded(Seed(12));
    let mut stop = Vec::new();
    let mut start = Vec::new();
    let mut status = Vec::new();
    let mut weight = Vec::new();
    let mut stratum = Vec::new();
    let mut cluster = Vec::new();
    let mut base = Vec::new();
    for _ in 0..n {
        let a = rng.normal();
        let t = (rng.exp1() * (-0.4 * a).exp() * 8.0).ceil() / 10.0 + 0.1;
        stop.push(t);
        start.push((rng.uniform() * t * 8.0).floor() / 10.0 * 0.9);
        status.push(match rng.below(5) {
            0 | 1 => 1,
            2 => 2,
            _ => 0,
        });
        weight.push(match rng.below(7) {
            0 => 0.0,
            1 => 2.0,
            _ => 1.0,
        });
        stratum.push(rng.below(3) as u32);
        cluster.push(rng.below(37) as u32);
        base.push(a);
    }
    let noise: Vec<f64> = (0..n).map(|_| rng.uniform() - 0.5).collect();
    let x = Mat::from_fn(n, 4, |i, j| match j {
        1 => noise[i],
        2 => base[i] + noise[i] * 0.5,
        _ => base[i],
    });
    let data = SurvData::builder(&stop, &status)
        .n_codes(2)
        .entry(&start)
        .weights(epistat_survival::CaseWeights::new(&weight).unwrap())
        .strata(&stratum)
        .cluster(&cluster)
        .build()
        .unwrap();
    for ties in [CoxTies::Breslow, CoxTies::Efron] {
        let options = crate::common::cox().ties(ties).cause(1);
        assert_same_on_pools(&POOLS, || {
            let model = fit(&data, x.as_ref(), &options).unwrap();
            assert!(model.converged() && model.estimates()[0].is_some());
            assert!(
                model.estimates()[3].is_none(),
                "the duplicate is aliased"
            );
            let mut out = absent_all(model.estimates());
            out.extend(absent_all(
                model.se(epistat_core::VarianceKind::ModelBased).unwrap(),
            ));
            out.extend(absent_all(
                model
                    .se(epistat_core::VarianceKind::Robust)
                    .ok()
                    .as_ref()
                    .unwrap(),
            ));
            out.extend([
                absent(model.log_likelihood()),
                absent(model.null_log_likelihood()),
                model.n_events(),
                model.n_rows() as f64,
                model.n_used() as f64,
                model.rank() as f64,
                f64::from(u32::try_from(model.iterations()).unwrap()),
                f64::from(u8::from(model.converged())),
            ]);
            out.extend(model.monotone_columns().iter().map(|&c| c as f64));
            out.extend(absent_all(
                model
                    .vcov(epistat_core::VarianceKind::ModelBased)
                    .unwrap()
                    .as_slice(),
            ));
            out.extend(absent_all(
                model
                    .vcov(epistat_core::VarianceKind::Robust)
                    .ok()
                    .as_ref()
                    .unwrap()
                    .as_slice(),
            ));
            let residuals =
                score_residuals(&data, x.as_ref(), model.estimates(), &options).unwrap();
            for column in residuals {
                out.extend(column.unwrap_or_default());
            }
            out
        });
    }
}
