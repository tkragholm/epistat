//! The hurdle, zero-inflated and conditional Poisson models, whose sums run
//! over blocks of rows or groups in parallel, and the quantile regression,
//! whose preprocessing and standard errors run over chunks of rows and fits
//! in parallel, give identical bits in rayon pools of 1, 2, 3, 4 and 8
//! threads on data of several blocks.

use epistat_glm::engine::ConditionalPoissonData;
use epistat_glm::engine::GlmData;
use epistat_glm::{Clusters, ConditionalPoisson, CountDist, Hurdle, QuantReg, ZeroInfl};
use epistat_kernels::math;
use epistat_linalg::Mat;
use epistat_testkit::{POOLS, SplitMix64, assert_same_on_pools};

fn normal(rng: &mut SplitMix64) -> f64 {
    let (u, v) = (1.0 - rng.unit(), rng.unit());
    (-2.0 * math::ln(u)).sqrt() * (std::f64::consts::TAU * v).cos()
}

/// A Poisson draw by inversion, for small means.
fn poisson(rng: &mut SplitMix64, mean: f64) -> f64 {
    let (mut k, mut p, u) = (0.0, math::exp(-mean), rng.unit());
    let mut total = p;
    while u > total && k < 1000.0 {
        k += 1.0;
        p *= mean / k;
        total += p;
    }
    k
}

/// `n` rows of an intercept, a normal and a binary column, an offset, and
/// counts with structural zeros and log-normal heterogeneity.
fn sample(n: usize) -> (Mat<f64>, Vec<f64>, Vec<f64>) {
    let mut rng = SplitMix64::new(4096);
    let x = Mat::from_fn(n, 3, |_, j| match j {
        0 => 1.0,
        1 => normal(&mut rng),
        _ => f64::from(u8::from(rng.unit() < 0.4)),
    });
    let offset: Vec<f64> = (0..n).map(|_| 0.5 * rng.unit()).collect();
    let counts = (0..n)
        .map(|i| {
            let pi = math::expit(0.6 * x[(i, 1)] - 0.8);
            if rng.unit() < pi {
                return 0.0;
            }
            let eta = 0.4 + 0.3 * x[(i, 1)] - 0.5 * x[(i, 2)] + offset[i] + 0.5 * normal(&mut rng);
            poisson(&mut rng, math::exp(eta))
        })
        .collect();
    (x, offset, counts)
}

#[test]
fn zero_count_models_do_not_depend_on_the_number_of_threads() {
    let (x, offset, y) = sample(10_000);
    let count = GlmData::builder(x.as_ref(), &y)
        .offset(&offset)
        .build()
        .unwrap();
    let zero = GlmData::builder(x.as_ref(), &y).build().unwrap();
    assert_same_on_pools(&POOLS, || {
        let hurdle = Hurdle::new(CountDist::NegBin)
            .fit_data(&count, &zero)
            .unwrap();
        let inflated = ZeroInfl::new(CountDist::Poisson)
            .fit_data(&count, &zero)
            .unwrap();
        let mut out = Vec::new();
        for fit in [&hurdle, &inflated] {
            out.extend(fit.count());
            out.extend(fit.zero());
            out.push(fit.log_likelihood());
            out.extend(fit.covariance().as_slice().iter().map(|v| v.unwrap()));
        }
        out
    });
}

#[test]
fn conditional_poisson_does_not_depend_on_the_number_of_threads() {
    let (x, offset, y) = sample(15_000);
    let count = GlmData::builder(x.as_ref(), &y)
        .offset(&offset)
        .build()
        .unwrap();
    let families: Vec<u32> = (0..y.len())
        .map(|i| u32::try_from(i / 3).unwrap())
        .collect();
    let groups = Clusters::from_codes(&families);
    assert_same_on_pools(&POOLS, || {
        let fit = ConditionalPoisson::new()
            .fit_data(&ConditionalPoissonData::new(count, &groups).unwrap())
            .unwrap();
        let mut out: Vec<f64> = fit
            .estimates()
            .iter()
            .map(|c| c.unwrap_or(f64::NAN))
            .collect();
        out.push(fit.log_likelihood());
        for cov in [&fit.covariance(), &fit.robust_covariance()] {
            out.extend(cov.as_slice().iter().map(|v| v.unwrap_or(f64::NAN)));
        }
        out
    });
}

#[test]
fn quantile_regression_does_not_depend_on_the_number_of_threads() {
    let (x, offset, y) = sample(40_000);
    let outcome: Vec<f64> = y.iter().zip(&offset).map(|(c, o)| c + o).collect();
    let data = GlmData::builder(x.as_ref(), &outcome).build().unwrap();
    assert_same_on_pools(&POOLS, || {
        let fits = QuantReg::new()
            .fit_quantiles_data(&data, &crate::common::taus(&[0.25, 0.75]))
            .into_iter()
            .map(Result::unwrap)
            .collect::<Vec<_>>();
        let mut out = Vec::new();
        for fit in fits {
            out.extend(fit.estimates());
            out.push(fit.objective());
            out.extend(fit.covariance().as_slice().iter().map(|v| v.unwrap()));
        }
        out
    });
}
