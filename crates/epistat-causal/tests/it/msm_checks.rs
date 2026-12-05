//! Treatment weights over periods: with one period they are the inverse
//! probability weights of `ipw`; and the refusals of bad input.

use crate::msm_sim::{self, PERIODS};

use epistat_causal::ipw::{PropensityInput, PropensityOptions, propensity_weights};
use epistat_causal::msm::{
    ModelForm, PeriodInput, PeriodOptions, TreatmentHistory, period_weights,
};
use epistat_causal::{CaseWeights, Error};
use epistat_core::{Classify, Panel};
use epistat_linalg::Mat;

#[test]
fn one_period_gives_the_weights_of_ipw() {
    let s = msm_sim::simulate_n(400);
    // The first period of each unit, alone.
    let rows: Vec<usize> = (0..s.unit.len()).step_by(PERIODS).collect();
    let n = rows.len();
    let treatment: Vec<bool> = rows.iter().map(|&r| s.treatment[0][r]).collect();
    let design = Mat::from_fn(n, 3, |i, j| s.design[0][(rows[i], j)]);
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
    let w = period_weights(&input, &options).expect("weights");
    assert_eq!(code(w.summary(&[1.0])), "input.length");
}
