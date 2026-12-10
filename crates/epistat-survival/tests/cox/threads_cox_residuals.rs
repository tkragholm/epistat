//! `cox::residuals` and `cox::zph` give identical bits in rayon pools of 1, 2,
//! 3, 4 and 8 threads.

#![expect(
    clippy::cast_possible_truncation,
    reason = "the inputs are a few thousand rows, far below the limits of the casts"
)]

use epistat_survival::Seed;
use epistat_linalg::Mat;
use epistat_rng::Stream;
use epistat_survival::engine::SurvData;
use epistat_survival::cox::{Collapse, CoxResidualKind, ZphTransform};
use epistat_survival::engine::cox::{residuals, zph};
use crate::common::fit;
use epistat_survival::engine::cox::{ResidualOptions, ZphOptions};
use epistat_survival::CoxTies;
use epistat_testkit::{POOLS, absent, assert_same_on_pools};

#[test]
fn residuals_and_zph() {
    let n = 2203;
    let mut rng = Stream::seeded(Seed(53));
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
        status.push(i32::from(rng.below(3) != 0));
        weight.push(if rng.below(7) == 0 { 2.0 } else { 1.0 });
        stratum.push(rng.below(3) as u32);
        cluster.push(rng.below(31) as u32);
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
        .build()
        .unwrap();
    let codes: Vec<u32> = (0..n).map(|i| (i % 11) as u32).collect();
    // The same data with other groups as its clusters, to collapse within them.
    let grouped = SurvData::builder(&stop, &status)
        .entry(&start)
        .weights(epistat_survival::CaseWeights::new(&weight).unwrap())
        .strata(&stratum)
        .cluster(&codes)
        .build()
        .unwrap();
    for ties in [CoxTies::Breslow, CoxTies::Efron] {
        let cox = crate::common::cox().ties(ties);
        assert_same_on_pools(&POOLS, || {
            let model = fit(&data, x.as_ref(), &cox).unwrap();
            let mut out = Vec::new();
            for (kind, collapse, on) in [
                (CoxResidualKind::Martingale, Collapse::None, &data),
                (CoxResidualKind::Martingale, Collapse::Cluster, &data),
                (CoxResidualKind::Deviance, Collapse::Cluster, &grouped),
                (CoxResidualKind::Score, Collapse::None, &data),
                (CoxResidualKind::Schoenfeld, Collapse::None, &data),
                (CoxResidualKind::ScaledSchoenfeld, Collapse::None, &data),
                (CoxResidualKind::Dfbeta, Collapse::Cluster, &data),
                (CoxResidualKind::Dfbetas, Collapse::None, &data),
            ] {
                let opts = ResidualOptions {
                    collapse,
                    ..ResidualOptions::new(kind)
                };
                let got = residuals(on, x.as_ref(), &model, &opts).unwrap();
                for column in got.columns().iter().flatten() {
                    out.extend_from_slice(column);
                }
                out.extend(got.time().iter().copied());
            }
            for transform in [
                ZphTransform::Km,
                ZphTransform::Rank,
                ZphTransform::Identity,
                ZphTransform::Log,
            ] {
                let groups = [vec![0], vec![1, 2]];
                let opts = ZphOptions {
                    cox: cox.clone(),
                    transform,
                    groups: Some(groups.to_vec()),
                    singledf: false,
                    ..Default::default()
                };
                let got = zph(&data, x.as_ref(), &model, &opts).unwrap();
                for t in got.tests().iter().chain(std::iter::once(&got.global())) {
                    let t = t.expect("the test is defined");
                    out.extend([
                        t.statistic().unwrap(),
                        t.df().unwrap(),
                        t.p_value().unwrap(),
                    ]);
                }
                out.extend(got.x().iter().copied());
                for column in got.y() {
                    out.extend(column.iter().copied().map(absent));
                }
                out.extend(got.covariance().as_slice().iter().copied().map(absent));
            }
            out
        });
    }
}
