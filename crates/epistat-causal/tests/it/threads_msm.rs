//! Treatment weights over periods and the marginal structural model give
//! identical bits in rayon pools of 1, 2, 3, 4 and 8 threads.

use crate::msm_sim;

use epistat_testkit::{POOLS, assert_same_on_pools};

#[test]
fn weights_and_models_are_the_same_on_every_pool() {
    let s = msm_sim::simulate();
    assert_same_on_pools(&POOLS, || msm_sim::run(&s));
}
