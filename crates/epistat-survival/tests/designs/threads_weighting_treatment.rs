//! The overlap, matching and optimal-subset weights and the pooled logistic
//! treatment weights, with the Cox fit weighted by them, give identical bits in
//! rayon pools of 1, 2, 3, 4 and 8 threads.

use crate::treatment_sim;

use crate::iptw::{self, IptwOptions, OptimalSubset};
use epistat_core::Estimand;
use epistat_core::Probability;
use epistat_core::Stabilisation;
use epistat_linalg::Mat;
use epistat_stats::weighted::ProbabilityBounds;
use epistat_survival::engine;
use epistat_survival::engine::SurvData;
use epistat_survival::engine::weighting::pooled::PooledOptions;
use epistat_survival::engine::weighting::pooled::{PooledEvent, TreatmentHistory};
use epistat_survival::weighting::{OutcomeCensoring, OutcomeWeights, WeightAt};
use epistat_survival::{Cox, Surv};
use epistat_testkit::{POOLS, assert_same_on_pools};

#[test]
fn overlap_weights_are_the_same_on_every_pool() {
    let s = treatment_sim::simulate();
    for (estimand, optimal_subset) in [
        (Estimand::Ato, None),
        (Estimand::Atm, None),
        (Estimand::Ate, Some(OptimalSubset::Crump)),
    ] {
        assert_same_on_pools(&POOLS, || {
            let w = iptw::fit(
                &s.treat,
                s.z.as_ref(),
                &IptwOptions {
                    estimand,
                    stabilisation: Stabilisation::None,
                    optimal_subset,
                    ..Default::default()
                },
            )
            .unwrap();
            let mut out = w.weights().to_vec();
            out.extend(w.propensity());
            out.extend(w.model().estimates().iter().map(|c| c.unwrap()));
            out.extend(w.cutoff());
            for g in [w.treated().unwrap(), w.control().unwrap()] {
                out.extend([
                    g.sum(),
                    g.min(),
                    g.max(),
                    g.mean(),
                    g.coefficient_of_variation().unwrap(),
                    g.effective_sample_size().unwrap(),
                ]);
            }
            out
        });
    }
}

#[test]
fn treatment_weights_are_the_same_on_every_pool() {
    let s = treatment_sim::simulate();
    let rows = s.stop.len();
    let x = Mat::from_fn(rows, 2, |i, j| {
        if j == 0 {
            f64::from(u8::from(s.row_treated[i]))
        } else {
            s.design[(i, 1)]
        }
    });
    let data = SurvData::builder(&s.stop, &s.status)
        .entry(&s.start)
        .id(&s.id)
        .build()
        .unwrap();
    let numerator = Mat::from_fn(rows, 2, |i, j| s.design[(i, 3 * j)]);
    for (history, stabilise, trunc) in [
        (TreatmentHistory::All, false, None),
        (TreatmentHistory::All, true, Some((0.02, 0.98))),
        (TreatmentHistory::First, true, None),
    ] {
        assert_same_on_pools(&POOLS, || {
            let w = epistat_survival::engine::weighting::pooled::fit(
                &data,
                PooledEvent::Treatment {
                    treated: &s.row_treated,
                    history,
                },
                s.design.as_ref(),
                stabilise.then(|| numerator.as_ref()),
                &PooledOptions {
                    truncation: trunc.map(|(l, u): (f64, f64)| {
                        ProbabilityBounds::new(
                            Probability::new(l).unwrap(),
                            Probability::new(u).unwrap(),
                        )
                        .unwrap()
                    }),
                },
            )
            .unwrap();
            let mut out = w.weight().to_vec();
            out.extend(w.weight_before());
            out.extend(w.probability());
            out.extend(w.estimates());
            out.extend(w.untruncated().into_iter().flatten());
            let estimated = OutcomeWeights {
                iptw: None,
                subject: None,
                censoring: Some(OutcomeCensoring::Pooled {
                    fit: &w,
                    at: WeightAt::Stop,
                }),
            };
            let cox = engine::weighting::cox::fit(
                &data,
                x.as_ref(),
                &Cox::new(Surv::engine()),
                &estimated,
            )
            .unwrap();
            out.extend(cox.estimates().iter().map(|c| c.unwrap()));
            out.extend(cox.covariance().as_slice().iter().map(|v| v.unwrap()));
            out.extend(
                cox.known_weights_covariance()
                    .as_slice()
                    .iter()
                    .map(|v| v.unwrap()),
            );
            out
        });
    }
}
