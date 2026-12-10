//! The check of a fit's data, its residuals, influence measures and HC3
//! sandwich, which run over chunks of rows in parallel, and drop1 and step,
//! whose refits run one at a time on few threads and several at once on
//! more, give identical bits in rayon pools of 1, 2, 3, 4 and 8 threads, on
//! a row-major design of several chunks.

use epistat_glm::diagnostics::Residual;
use epistat_glm::engine::GlmData;
use epistat_glm::engine::step;
use epistat_glm::nested::NestedTest;
use epistat_glm::stepwise::Step;
use epistat_glm::{Family, Glm, Link, SandwichType};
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

/// The transpose of a design of `n` rows, an intercept, a normal
/// covariate, a binary exposure and a normal covariate without effect, and
/// Poisson counts.
fn sample(n: usize) -> (Mat<f64>, Vec<f64>) {
    let mut rng = SplitMix64::new(2026);
    let mut transposed = Mat::zeros(4, n);
    let mut y = vec![0.0; n];
    for i in 0..n {
        let (z, e, noise) = (normal(&mut rng), rng.unit() < 0.4, normal(&mut rng));
        let e = f64::from(u8::from(e));
        transposed[(0, i)] = 1.0;
        transposed[(1, i)] = z;
        transposed[(2, i)] = e;
        transposed[(3, i)] = noise;
        y[i] = poisson(&mut rng, math::exp(0.3 * z + 0.5 * e));
    }
    (transposed, y)
}

#[test]
fn diagnostics_and_refits_do_not_depend_on_the_number_of_threads() {
    // 40,000 rows give one or two threads 16,384 rows or more each, so that
    // their refits run one at a time, and three or more threads fewer.
    let (transposed, y) = sample(40_000);
    let x = transposed.as_ref().transpose();
    let names = ["(Intercept)", "z", "e", "noise"];
    let data = GlmData::builder(x, &y).names(&names).build().unwrap();
    let model = Glm::new(Family::Poisson, Link::Log);
    let fit = model.fit_data(&data).unwrap();
    assert_same_on_pools(&POOLS, || {
        let mut out = fit.residuals_data(&data, Residual::Deviance).unwrap();
        let influence = fit.influence_data(&data).unwrap();
        out.extend(influence.cooks_distance.iter().map(|v| v.unwrap()));
        let sandwich = fit.sandwich_data(&data, None, SandwichType::Hc3).unwrap();
        out.extend(sandwich.as_slice().iter().map(|v| v.unwrap()));
        let drop1 = fit.drop1_data(&data, NestedTest::ChiSquare).unwrap();
        out.extend(drop1.terms.iter().map(|row| row.deviance));
        let selection = step(&Step::new(model.clone()), &data).unwrap();
        out.extend(selection.columns().iter().map(|&j| j as f64));
        out.extend(selection.fit().estimates().iter().map(|c| c.unwrap()));
        out
    });
}
