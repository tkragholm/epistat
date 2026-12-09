//! Treatment weights over periods: with one period they are the inverse
//! probability weights of `ipw`, with the same stacked variance of the
//! weighted model; and the refusals of bad input.

use crate::msm_sim::{self, PERIODS};

use epistat_causal::balancing::WeightVariance;
use epistat_causal::ipw::{PropensityInput, PropensityOptions, propensity_weights};
use epistat_causal::msm::{
    ModelForm, MsmInput, PeriodInput, PeriodOptions, TreatmentHistory, WeightsAt, period_weights,
};
use epistat_causal::{CaseWeights, Error};
use epistat_core::{Classify, Panel};
use epistat_glm::Family;
use epistat_linalg::Mat;

#[test]
fn one_period_gives_the_weights_and_variance_of_ipw() {
    let s = msm_sim::simulate_n(400);
    // The first period of each unit, alone.
    let rows: Vec<usize> = (0..s.unit.len()).step_by(PERIODS).collect();
    let n = rows.len();
    let treatment: Vec<bool> = rows.iter().map(|&r| s.treatment[0][r]).collect();
    let design = Mat::from_fn(n, 3, |i, j| s.design[0][(rows[i], j)]);
    let msm = Mat::from_fn(n, 2, |i, j| s.msm[0][(rows[i], j)]);
    let outcome: Vec<f64> = rows.iter().map(|&r| s.outcome[r]).collect();
    let unit: Vec<u32> = (0..n).map(|i| u32::try_from(i).expect("unit")).collect();
    let period = vec![0; n];
    let weight = CaseWeights::new(&s.weight[..n]).expect("weights");
    let w = period_weights(
        &PeriodInput {
            key: Panel::new(&unit, &period).expect("key"),
            treatment: &treatment,
            design: design.as_ref(),
            numerator: None,
            weight: Some(weight),
        },
        &PeriodOptions::default(),
    )
    .expect("weights");
    let p = propensity_weights(
        &PropensityInput {
            treatment: &treatment,
            design: design.as_ref(),
            weight: Some(weight),
        },
        &PropensityOptions::default(),
    )
    .expect("ipw");
    for (a, b) in w.weights().iter().zip(p.weights()) {
        assert!((a - b).abs() <= 1e-14 * b, "{a} against {b}");
    }
    let input = MsmInput {
        rows: None,
        outcome: &outcome,
        design: msm.as_ref(),
        cluster: Some(&s.cluster[..n]),
    };
    for variance in [WeightVariance::Estimated, WeightVariance::Fixed] {
        let got = w
            .weighted_glm(&input, Family::Binomial, variance)
            .expect("msm");
        let want = p
            .weighted_glm(
                &outcome,
                msm.as_ref(),
                Family::Binomial,
                Some(&s.cluster[..n]),
                variance,
            )
            .expect("ipw");
        // The same equations, summed in another order.
        for (a, b) in got.coefficients.iter().zip(&want.coefficients) {
            assert!((a - b).abs() <= 1e-12, "{variance:?}: {a} against {b}");
        }
        for (a, b) in got
            .covariance
            .as_slice()
            .iter()
            .flatten()
            .zip(want.covariance.as_slice().iter().flatten())
        {
            assert!(
                (a - b).abs() <= 1e-12 * b.abs(),
                "{variance:?}: {a} against {b}"
            );
        }
    }
}

fn code<T: std::fmt::Debug>(r: Result<T, Error>) -> &'static str {
    r.expect_err("refused").code()
}

#[test]
fn bad_input_is_refused() {
    let s = msm_sim::simulate_n(50);
    let key = Panel::new(&s.unit, &s.period).expect("key");
    let input = PeriodInput {
        key,
        treatment: &s.treatment[0],
        design: s.design[0].as_ref(),
        numerator: None,
        weight: None,
    };
    let options = PeriodOptions::default();
    assert_eq!(
        code(period_weights(
            &PeriodInput {
                treatment: &s.treatment[0][1..],
                ..input
            },
            &options
        )),
        "input.length"
    );
    let short = Mat::from_fn(10, 4, |_, _| 1.0);
    assert_eq!(
        code(period_weights(
            &PeriodInput {
                design: short.as_ref(),
                ..input
            },
            &options
        )),
        "input.length"
    );
    let mut nan = s.design[0].clone();
    nan[(3, 1)] = f64::NAN;
    assert_eq!(
        code(period_weights(
            &PeriodInput {
                design: nan.as_ref(),
                ..input
            },
            &options
        )),
        "input.not_finite"
    );
    let few = [1.0; 3];
    let weight = Some(CaseWeights::new(&few).expect("weights"));
    assert_eq!(
        code(period_weights(&PeriodInput { weight, ..input }, &options)),
        "input.length"
    );
    // No intercept column.
    let no_intercept = Mat::from_fn(s.unit.len(), 2, |r, j| s.design[0][(r, j + 1)]);
    assert_eq!(
        code(period_weights(
            &PeriodInput {
                design: no_intercept.as_ref(),
                ..input
            },
            &options
        )),
        "causal.invalid"
    );
    // A switching treatment is not absorbing.
    let absorbing = PeriodOptions {
        history: TreatmentHistory::Absorbing,
        ..options
    };
    match period_weights(&input, &absorbing) {
        Err(Error::Invalid {
            what: "treatment",
            index: Some(_),
            ..
        }) => {}
        other => panic!("{other:?}"),
    }
    // A period whose units are all treated.
    let mut treatment = s.treatment[0].clone();
    for (r, t) in treatment.iter_mut().enumerate() {
        *t |= r % PERIODS == 2;
    }
    let per_period = PeriodOptions {
        models: ModelForm::PerPeriod,
        ..options
    };
    match period_weights(
        &PeriodInput {
            treatment: &treatment,
            ..input
        },
        &per_period,
    ) {
        Err(Error::Invalid {
            what: "period",
            index: Some(2),
            ..
        }) => {}
        other => panic!("{other:?}"),
    }
    // The outcome model's rows, outcome, design, clusters and family.
    let w = period_weights(&input, &options).expect("weights");
    let msm = MsmInput {
        rows: None,
        outcome: &s.outcome,
        design: s.msm[0].as_ref(),
        cluster: None,
    };
    let fit = |m: &MsmInput<'_>, family| code(w.weighted_glm(m, family, WeightVariance::Estimated));
    assert_eq!(
        fit(
            &MsmInput {
                rows: Some(&[3, 2]),
                ..msm
            },
            Family::Binomial
        ),
        "input.unsorted"
    );
    assert_eq!(
        fit(
            &MsmInput {
                rows: Some(&[0, 100_000]),
                ..msm
            },
            Family::Binomial
        ),
        "input.unsorted"
    );
    assert_eq!(
        fit(
            &MsmInput {
                outcome: &s.outcome[1..],
                ..msm
            },
            Family::Binomial
        ),
        "input.length"
    );
    assert_eq!(
        fit(
            &MsmInput {
                cluster: Some(&[0, 1]),
                ..msm
            },
            Family::Binomial
        ),
        "input.length"
    );
    assert_eq!(fit(&msm, Family::Gamma), "causal.invalid");
    assert_eq!(code(w.summary(&[1.0])), "input.length");
    assert_eq!(
        code(w.balance(short.as_ref(), WeightsAt::Row)),
        "input.length"
    );
}
