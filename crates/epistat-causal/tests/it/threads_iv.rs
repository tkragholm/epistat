//! The instrumental variable estimators and the weak-instrument tests give
//! identical bits in rayon pools of 1, 2, 3, 4 and 8 threads, on data of one
//! block of rows and of several.

use crate::iv_sim;

use epistat_causal::engine::IvInput;
use epistat_causal::iv::{Tsri, TwoSls};
use epistat_glm::Family;
use epistat_testkit::{POOLS, assert_same_on_pools};

#[test]
fn estimators_are_the_same_on_every_pool() {
    let s = iv_sim::simulate();
    assert_same_on_pools(&POOLS, || iv_sim::run(&s));
}

#[test]
fn weak_instrument_tests_are_the_same_on_every_pool() {
    let s = iv_sim::simulate_n(10_000);
    assert_same_on_pools(&POOLS, || iv_sim::run_weak(&s));
}

#[test]
fn estimators_without_clusters_are_the_same_on_every_pool() {
    let s = iv_sim::simulate_n(10_000);
    let input = IvInput {
        outcome: &s.y,
        endogenous: s.endogenous.as_ref(),
        exogenous: s.exogenous.as_ref(),
        instruments: s.instruments.as_ref(),
        weight: None,
        cluster: None,
    };
    assert_same_on_pools(&POOLS, || {
        let fit = TwoSls::new().fit_data(&input).expect("two_sls");
        let mut out = fit.estimates().to_vec();
        out.extend(fit.robust_covariance().as_slice().iter().flatten());
        out.extend(fit.model_covariance().as_slice().iter().flatten());
        out.extend(fit.residuals());
        for first in fit.first_stage() {
            out.extend(first.f().statistic());
        }
        out.extend(fit.wu_hausman().and_then(|t| t.statistic()));
        out.extend(fit.sargan().and_then(|t| t.statistic()));
        let binary = IvInput {
            outcome: &s.yb,
            ..input
        };
        let fit = Tsri::new(Family::Binomial)
            .fit_data(&binary)
            .expect("tsri");
        out.extend(fit.estimates());
        out.extend(fit.covariance().as_slice().iter().flatten());
        out
    });
}
