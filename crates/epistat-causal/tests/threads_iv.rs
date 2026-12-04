//! The instrumental variable estimators give identical bits in rayon pools of
//! 1, 2, 3, 4 and 8 threads.

mod iv_sim;

use epistat_testkit::{POOLS, assert_same_on_pools};

#[test]
fn estimators_are_the_same_on_every_pool() {
    let s = iv_sim::simulate();
    assert_same_on_pools(&POOLS, || iv_sim::run(&s));
}
