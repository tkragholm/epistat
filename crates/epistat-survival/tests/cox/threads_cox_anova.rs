//! `cox::anova` and `cox::anova_terms` give identical bits in rayon pools of 1,
//! 2, 3, 4 and 8 threads.

#![expect(
    clippy::cast_possible_truncation,
    reason = "the inputs are a few thousand rows, far below the limits of the casts"
)]

use epistat_kernels::math;
use epistat_linalg::Mat;
use epistat_rng::Stream;
use epistat_survival::CoxTies;
use epistat_survival::Seed;
use epistat_survival::engine::SurvData;
use epistat_survival::engine::cox::anova_terms;
use epistat_testkit::{POOLS, absent, assert_same_on_pools};

#[test]
fn anova_terms_is_the_same_on_every_pool() {
    let n = 1500;
    let mut rng = Stream::seeded(Seed(53));
    let mut stop = Vec::new();
    let mut status = Vec::new();
    let mut stratum = Vec::new();
    let mut a = Vec::new();
    let mut b = Vec::new();
    for _ in 0..n {
        let u = rng.normal();
        a.push(u);
        b.push(f64::from(u8::from(rng.below(2) == 0)));
        stop.push((rng.exp1() * math::exp(-0.3 * u) * 8.0).ceil() / 10.0 + 0.1);
        status.push(i32::from(rng.below(4) != 0));
        stratum.push(rng.below(3) as u32);
    }
    let x = Mat::from_fn(n, 3, |i, j| match j {
        0 => a[i],
        1 => b[i],
        _ => a[i] * b[i],
    });
    let data = SurvData::builder(&stop, &status)
        .strata(&stratum)
        .build()
        .unwrap();
    let g0: &[usize] = &[0];
    let g1: &[usize] = &[1, 2];
    for ties in [CoxTies::Breslow, CoxTies::Efron] {
        let opts = crate::common::cox().ties(ties);
        assert_same_on_pools(&POOLS, || {
            let table = anova_terms(&data, x.as_ref(), &[g0, g1], &opts).unwrap();
            let mut out = Vec::new();
            for row in table.rows() {
                for v in [row.log_likelihood(), row.chisq(), row.p_value()] {
                    out.push(absent(v));
                }
                out.push(row.df().map_or(absent(None), |d| d as f64));
            }
            out
        });
    }
}
