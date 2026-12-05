//! The weighting and interventional mediation estimators give identical bits
//! in rayon pools of 1, 2, 3, 4 and 8 threads.

use crate::mediation_sim;

use epistat_testkit::{POOLS, assert_same_on_pools};

#[test]
fn estimates_are_the_same_on_every_pool() {
    let d = mediation_sim::simulate_confounded();
    assert_same_on_pools(&POOLS, || mediation_sim::run_marginal(&d));
}
