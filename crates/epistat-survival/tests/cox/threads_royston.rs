//! `metrics::royston` gives identical bits in rayon pools of 1, 2, 3, 4 and 8
//! threads.
//!
//! 6001 rows (an odd number above rayon's cut-off for a parallel sort) with
//! times and a predictor that tie, delayed entry, weights of 0 on some rows and
//! a status with two codes. The pairwise sum of `C.GH` runs over about 18
//! million pairs and is split into rows, so pools of different sizes group the
//! rows differently.

#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "the grid values are far below the limits of the casts"
)]

use crate::common::fit;
use epistat_linalg::Mat;
use epistat_rng::Stream;
use epistat_survival::Seed;
use epistat_survival::engine::SurvData;
use epistat_survival::engine::metrics::royston::estimate;
use epistat_survival::engine::metrics::royston::{FitOptions, RoystonOptions, from_fit};
use epistat_survival::metrics::royston::{RankTies, RoystonAdjustment};
use epistat_testkit::{POOLS, absent, assert_same_on_pools};

#[test]
fn royston_does_not_depend_on_the_number_of_threads() {
    let n = 6001usize;
    let mut rng = Stream::seeded(Seed(4242));
    let mut stop = Vec::new();
    let mut start = Vec::new();
    let mut status = Vec::new();
    let mut weight = Vec::new();
    let mut x = Mat::<f64>::zeros(n, 2);
    for i in 0..n {
        let t = 1.0 + rng.below(400) as f64 / 10.0;
        let entry = if rng.below(4) == 0 {
            (rng.below(100) as f64 / 10.0).min(t - 0.1)
        } else {
            0.0
        };
        stop.push(t);
        start.push(entry);
        status.push(rng.below(3) as i32);
        weight.push(if rng.below(50) == 0 { 0.0 } else { 1.0 });
        x[(i, 0)] = rng.below(5) as f64 / 2.0;
        x[(i, 1)] = rng.below(30) as f64 / 10.0;
    }
    let data = SurvData::builder(&stop, &status)
        .entry(&start)
        .weights(epistat_survival::CaseWeights::new(&weight).unwrap())
        .n_codes(2)
        .build()
        .unwrap();
    let cox = crate::common::cox().cause(1);
    let model = fit(&data, x.as_ref(), &cox).unwrap();
    let eta: Vec<f64> = (0..n).map(|i| 0.4 * x[(i, 0)] + 0.3 * x[(i, 1)]).collect();
    let pack = |r: &epistat_survival::metrics::royston::RoystonFit| {
        [
            r.d(),
            r.se_d(),
            r.r_d(),
            r.r_ko(),
            r.r_n(),
            r.c_gh(),
            r.beta(),
        ]
        .map(absent)
        .to_vec()
    };
    assert_same_on_pools(&POOLS, || {
        let mut out = Vec::new();
        for ties in [true, false] {
            let r = estimate(
                &data,
                &eta,
                &RoystonOptions {
                    cause: Some(1),
                    ties: if ties {
                        RankTies::MeanScore
                    } else {
                        RankTies::MeanRank
                    },
                    adjust: Some(RoystonAdjustment::new(900.0, 2)),
                    ..RoystonOptions::default()
                },
            )
            .unwrap();
            out.extend(pack(&r));
        }
        let r = from_fit(&data, x.as_ref(), &model, &cox, &FitOptions::default()).unwrap();
        out.extend(pack(&r));
        out
    });
}
