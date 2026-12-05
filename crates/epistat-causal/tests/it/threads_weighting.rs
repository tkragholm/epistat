//! The generalised propensity score weights, the weights for missing
//! covariates and g-estimation, with each blip scale, give identical bits in
//! rayon pools of 1, 2, 3, 4 and 8 threads.

use crate::balance_sim;
use crate::weighting_run;

use epistat_testkit::{POOLS, assert_same_on_pools};

#[test]
fn estimates_are_the_same_on_every_pool() {
    let s = balance_sim::simulate(3000);
    assert_same_on_pools(&POOLS, || weighting_run::gps(&s));
    assert_same_on_pools(&POOLS, || weighting_run::missing(&s));
    assert_same_on_pools(&POOLS, || weighting_run::snm(&s));
    assert_same_on_pools(&POOLS, || weighting_run::snm_scale(&s));
}
