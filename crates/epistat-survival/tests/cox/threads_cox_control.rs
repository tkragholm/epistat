//! `cox::fit` with an offset, starting values, an iteration limit and its
//! tests gives identical bits in rayon pools of 1, 2, 3, 4 and 8 threads.

#![expect(
    clippy::cast_possible_truncation,
    reason = "the inputs are a few thousand rows, far below the limits of the casts"
)]

use crate::common::fit;
use epistat_core::Test;
use epistat_kernels::math;
use epistat_linalg::Mat;
use epistat_rng::Stream;
use epistat_survival::CoxTies;
use epistat_survival::Seed;
use epistat_survival::engine::SurvData;
use epistat_testkit::{POOLS, absent, assert_same_on_pools};

fn test(value: Option<Test>) -> [f64; 3] {
    value.map_or([absent(None); 3], |t| {
        [
            t.statistic().unwrap(),
            t.df().unwrap(),
            t.p_value().unwrap(),
        ]
    })
}

#[test]
fn cox_control_and_tests() {
    let n = 2203;
    let mut rng = Stream::seeded(Seed(41));
    let mut stop = Vec::new();
    let mut start = Vec::new();
    let mut status = Vec::new();
    let mut weight = Vec::new();
    let mut stratum = Vec::new();
    let mut cluster = Vec::new();
    let mut offset = Vec::new();
    let mut base = Vec::new();
    for _ in 0..n {
        let a = rng.normal();
        let t = (rng.exp1() * math::exp(-0.4 * a) * 8.0).ceil() / 10.0 + 0.1;
        stop.push(t);
        start.push((rng.uniform() * t * 8.0).floor() / 10.0 * 0.9);
        status.push(i32::from(rng.below(3) != 0));
        weight.push(if rng.below(7) == 0 { 2.0 } else { 1.0 });
        stratum.push(rng.below(3) as u32);
        cluster.push(rng.below(31) as u32);
        offset.push(0.3 * rng.normal());
        base.push(a);
    }
    let x = Mat::from_fn(n, 3, |i, j| match j {
        2 => base[i] + base[i],
        1 => f64::from(u8::from(i % 3 == 0)),
        _ => base[i],
    });
    let data = SurvData::builder(&stop, &status)
        .entry(&start)
        .weights(epistat_survival::CaseWeights::new(&weight).unwrap())
        .strata(&stratum)
        .cluster(&cluster)
        .offset(&offset)
        .build()
        .unwrap();
    let init = [0.4, -0.3, 0.2];
    for (iter_max, init) in [
        (20, None),
        (20, Some(&init[..])),
        (0, Some(&init[..])),
        (2, None),
    ] {
        for ties in [CoxTies::Breslow, CoxTies::Efron] {
            let options = crate::common::with_start(
                crate::common::cox().ties(ties),
                init.map(<[f64]>::to_vec),
            )
            .max_iterations(iter_max);
            assert_same_on_pools(&POOLS, || {
                let model = fit(&data, x.as_ref(), &options).unwrap();
                assert!(model.tests().score().is_some() && model.tests().wald().is_some());
                let mut out: Vec<f64> = model.estimates().iter().copied().map(absent).collect();
                out.extend(
                    model
                        .se(epistat_core::VarianceKind::ModelBased)
                        .unwrap()
                        .iter()
                        .copied()
                        .map(absent),
                );
                out.extend([
                    absent(model.log_likelihood()),
                    absent(model.null_log_likelihood()),
                    f64::from(u32::try_from(model.iterations()).unwrap()),
                ]);
                let t = model.tests();
                for value in [
                    t.wald(),
                    t.robust_wald(),
                    t.score(),
                    t.robust_score(),
                    t.likelihood_ratio(),
                ] {
                    out.extend(test(value));
                }
                out
            });
        }
    }
}
