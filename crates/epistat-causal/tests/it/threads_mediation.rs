//! Regression-based mediation gives identical bits in rayon pools of 1, 2, 3,
//! 4 and 8 threads, the bootstrap included.

use crate::mediation_sim;

use epistat_testkit::{POOLS, assert_same_on_pools};

#[test]
fn estimates_are_the_same_on_every_pool() {
    let s = mediation_sim::simulate();
    assert_same_on_pools(&POOLS, || mediation_sim::run(&s));
}
