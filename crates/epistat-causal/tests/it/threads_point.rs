//! The point-treatment estimators give identical bits in rayon pools of 1, 2,
//! 3, 4 and 8 threads.

use crate::point_run;
use crate::sim;

use epistat_testkit::{POOLS, assert_same_on_pools};

#[test]
fn gcomputation_is_the_same_on_every_pool() {
    let s = sim::simulate();
    assert_same_on_pools(&POOLS, || point_run::gcomputation(&s));
}

#[test]
fn ipw_is_the_same_on_every_pool() {
    let s = sim::simulate();
    assert_same_on_pools(&POOLS, || point_run::ipw(&s));
}

#[test]
fn regression_forms_are_the_same_on_every_pool() {
    let s = sim::simulate();
    assert_same_on_pools(&POOLS, || point_run::regression_dr(&s));
}

#[test]
fn trimming_is_the_same_on_every_pool() {
    let s = sim::simulate();
    assert_same_on_pools(&POOLS, || point_run::aipw_trim(&s));
}
