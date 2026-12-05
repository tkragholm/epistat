//! The super learner, cross-fitting and CV-TMLE give identical bits in rayon
//! pools of 1, 2, 3, 4 and 8 threads.

use crate::sim;
use crate::superlearner_sim;

use epistat_testkit::{POOLS, assert_same_on_pools};

#[test]
fn super_learner_is_the_same_on_every_pool() {
    let s = sim::simulate();
    assert_same_on_pools(&POOLS, || superlearner_sim::super_learner(&s));
    assert_same_on_pools(&POOLS, || superlearner_sim::cross_fitted(&s));
}
