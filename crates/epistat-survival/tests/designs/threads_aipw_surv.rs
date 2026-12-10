//! The augmented risk gives identical bits in rayon pools of 1, 2, 3, 4 and 8
//! threads.

use crate::aipw_surv_sim;

use epistat_survival::aipw::{AipwEstimator, Nuisance};
use epistat_testkit::{POOLS, assert_same_on_pools};

#[test]
fn the_risks_are_the_same_on_every_pool() {
    let s = aipw_surv_sim::simulate(1200, 7);
    for estimator in [AipwEstimator::Aiptw, AipwEstimator::Iptw] {
        for km in [true, false] {
            assert_same_on_pools(&POOLS, || {
                aipw_surv_sim::flatten(&aipw_surv_sim::run(&s, estimator, km, &[2.0, 5.0, 8.0]))
            });
        }
    }
    assert_same_on_pools(&POOLS, || {
        aipw_surv_sim::rmst(&s, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 5.5)
    });
    for km in [true, false] {
        assert_same_on_pools(&POOLS, || {
            aipw_surv_sim::flatten(&aipw_surv_sim::run_with(
                &s,
                AipwEstimator::Iptw,
                km,
                &[2.0, 5.0, 8.0],
                Nuisance::Estimated,
            ))
        });
    }
}
