//! Entropy balancing and CBPS give identical bits in rayon pools of 1, 2, 3, 4 and 8
//! threads. The simulated data have more rows than one block of rows.

use crate::balance_sim;

use epistat_causal::CaseWeights;
use epistat_causal::Estimand;
use epistat_causal::balancing::{
    Cbps, EntropyBalance, Identification, TwoStepStart, balance_columns,
};
use epistat_causal::engine::{CbpsInput, EntropyInput};
use epistat_testkit::{POOLS, assert_same_on_pools};

#[test]
fn entropy_balancing_is_the_same_on_every_pool() {
    let s = balance_sim::simulate(4500);
    let cols = balance_columns(s.c.as_ref(), 2, true).unwrap();
    for target in [Estimand::Att, Estimand::Ate, Estimand::Atc] {
        assert_same_on_pools(&POOLS, || {
            let r = EntropyBalance::new(target)
                .fit_data(&EntropyInput {
                    treatment: &s.a,
                    covariates: cols.as_ref(),
                    sample_weight: Some(CaseWeights::new(&s.s).expect("weights")),
                    base_weight: Some(&s.q),
                })
                .unwrap();
            let mut v = balance_sim::flatten(r.balance(), &s);
            v.push(r.max_imbalance());
            v
        });
    }
}

#[test]
fn cbps_is_the_same_on_every_pool() {
    let s = balance_sim::simulate(4500);
    for (target, identification, start) in [
        (Estimand::Ate, Identification::Exact, TwoStepStart::Package),
        (Estimand::Att, Identification::Over, TwoStepStart::Package),
        (Estimand::Atc, Identification::Over, TwoStepStart::Updated),
    ] {
        assert_same_on_pools(&POOLS, || {
            let r = Cbps::new(target)
                .identification(identification)
                .start(start)
                .fit_data(&CbpsInput {
                    treatment: &s.a,
                    design: s.x.as_ref(),
                    sample_weight: Some(CaseWeights::new(&s.s).expect("weights")),
                })
                .unwrap();
            let mut v = balance_sim::flatten(r.balance(), &s);
            v.extend(r.estimates());
            v.extend(r.propensity());
            v.extend([r.objective().unwrap_or(f64::NAN), r.max_imbalance()]);
            v
        });
    }
}
