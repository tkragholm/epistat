//! The separation check, the profile likelihood intervals and Firth's
//! penalised logistic regression give identical bits in rayon pools of 1,
//! 2, 3, 4 and 8 threads.

use epistat_core::{FitPolicy, Level};
use epistat_glm::engine::GlmData;
use epistat_glm::firth::Firth;
use epistat_glm::profile::Profile;
use epistat_glm::separation;
use epistat_glm::{Family, Glm, Link};
use epistat_kernels::math;
use epistat_linalg::Mat;
use epistat_testkit::{POOLS, SplitMix64, assert_same_on_pools};

/// `n` rows of an intercept, a normal covariate, a binary exposure and a
/// dummy whose rows all have no event, so the data are quasi-separated.
fn sample(n: usize) -> (Mat<f64>, Vec<f64>) {
    let mut rng = SplitMix64::new(91);
    let rows: Vec<[f64; 4]> = (0..n)
        .map(|_| {
            let (a, b) = (1.0 - rng.unit(), rng.unit());
            let z = (-2.0 * math::ln(a)).sqrt() * (std::f64::consts::TAU * b).cos();
            let e = f64::from(u8::from(rng.unit() < 0.4));
            let d = f64::from(u8::from(rng.unit() < 0.05));
            [1.0, z, e, d]
        })
        .collect();
    let y = rows
        .iter()
        .map(|r| {
            let eta = -0.5 + 0.6 * r[1] + 0.4 * r[2];
            let event = rng.unit() < math::expit(eta);
            f64::from(u8::from(event && r[3] == 0.0))
        })
        .collect();
    (Mat::from_fn(n, 4, |i, j| rows[i][j]), y)
}

#[test]
fn separation_does_not_depend_on_the_number_of_threads() {
    let (x, y) = sample(20_000);
    let data = GlmData::builder(x.as_ref(), &y).build().unwrap();
    assert_same_on_pools(&POOLS, || {
        let got = separation::check(&data).unwrap();
        assert!(got.separated());
        got.direction.iter().map(|d| d.unwrap()).collect()
    });
}

#[test]
fn profile_intervals_do_not_depend_on_the_number_of_threads() {
    let (x, y) = sample(2_000);
    let data = GlmData::builder(x.as_ref(), &y).build().unwrap();
    let fit = Glm::new(Family::Binomial, Link::Logit)
        .policy(FitPolicy::strict().accept_separation())
        .fit_data(&data)
        .unwrap();
    assert_same_on_pools(&POOLS, || {
        let got = fit
            .profile_intervals_data(&data, &Profile::default())
            .unwrap();
        assert_eq!(got[3].unwrap().lower, Some(f64::NEG_INFINITY));
        got.iter()
            .flat_map(|ci| {
                let ci = ci.unwrap();
                [ci.lower.unwrap(), ci.upper.unwrap()]
            })
            .collect()
    });
}

#[test]
fn firth_does_not_depend_on_the_number_of_threads() {
    let (x, y) = sample(1_000);
    let data = GlmData::builder(x.as_ref(), &y).build().unwrap();
    assert_same_on_pools(&POOLS, || {
        let fit = Firth::default().fit_data(&data).unwrap();
        // The dummy without events, whose estimate is finite only through
        // the penalty.
        let ci = fit.profile_interval_data(&data, 3, Level::P95).unwrap();
        let mut out = fit.estimates().to_vec();
        out.extend([ci.lower.unwrap(), ci.upper.unwrap()]);
        out
    });
}
