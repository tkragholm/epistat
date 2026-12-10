//! Treatment weights over periods: with one period they are the inverse
//! probability weights of `ipw`, with the same stacked variance of the
//! weighted model; and the refusals of bad input.

use crate::msm_sim::{self, PERIODS};

use epistat_causal::balancing::WeightVariance;
use epistat_causal::engine::{IpwInput, MsmInput, PeriodInput};
use epistat_causal::ipw::Ipw;
use epistat_causal::msm::{ModelForm, MsmWeights, PeriodWeights, TreatmentHistory, WeightsAt};
use epistat_causal::{CaseWeights, Concept, Error, Estimand, FitError};
use epistat_core::{Classify, Panel, Table};
use epistat_glm::Family;
use epistat_glm::engine::GlmData;
use epistat_linalg::Mat;
use epistat_linalg::design::Terms;

fn period_weights(
    input: &PeriodInput<'_>,
    spec: &MsmWeights,
) -> Result<PeriodWeights, Error> {
    spec.fit_data(input).map_err(FitError::into_error)
}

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
        &MsmWeights::new(),
    )
    .expect("weights");
    let a: Vec<f64> = treatment.iter().map(|&t| f64::from(u8::from(t))).collect();
    let propensity = GlmData::builder(design.as_ref(), &a)
        .weights(weight)
        .build()
        .expect("propensity data");
    let arms = Table::builder()
        .col("y", &outcome)
        .col("a", &a)
        .build()
        .expect("table");
    let input = MsmInput {
        rows: None,
        outcome: &outcome,
        design: msm.as_ref(),
        cluster: Some(&s.cluster[..n]),
    };
    for variance in [WeightVariance::Estimated, WeightVariance::Fixed] {
        let p = Ipw::new(Estimand::Ate)
            .outcome("y")
            .variance(variance)
            .fit_data(&IpwInput {
                propensity: &propensity,
                outcome: &outcome,
                cluster: Some(&s.cluster[..n]),
            })
            .expect("ipw");
        for (a, b) in w.weights().iter().zip(p.weights()) {
            assert!((a - b).abs() <= 1e-14 * b, "{a} against {b}");
        }
        let got = w
            .weighted_glm(&input, Family::Binomial, variance)
            .expect("msm");
        let want = p
            .weighted_glm(&arms, Terms::new().numeric("a"), Family::Binomial)
            .expect("ipw");
        // The same equations, summed in another order.
        for (a, b) in got.estimates().iter().zip(want.estimates()) {
            assert!((a - b).abs() <= 1e-12, "{variance:?}: {a} against {b}");
        }
        for (a, b) in got
            .covariance()
            .as_slice()
            .iter()
            .flatten()
            .zip(want.covariance().as_slice().iter().flatten())
        {
            assert!(
                (a - b).abs() <= 1e-12 * b.abs(),
                "{variance:?}: {a} against {b}"
            );
        }
    }
}

fn code<T: std::fmt::Debug>(r: Result<T, Error>) -> Concept {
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
    let options = MsmWeights::new();
    assert_eq!(
        code(period_weights(
            &PeriodInput {
                treatment: &s.treatment[0][1..],
                ..input
            },
            &options
        )),
        Concept::Length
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
        Concept::Length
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
        Concept::NotFinite
    );
    let few = [1.0; 3];
    let weight = Some(CaseWeights::new(&few).expect("weights"));
    assert_eq!(
        code(period_weights(&PeriodInput { weight, ..input }, &options)),
        Concept::Length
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
        Concept::Domain
    );
    // A switching treatment is not absorbing.
    let absorbing = MsmWeights::new().history(TreatmentHistory::Absorbing);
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
    let per_period = MsmWeights::new().models(ModelForm::PerPeriod);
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
        Concept::Unsorted
    );
    assert_eq!(
        fit(
            &MsmInput {
                rows: Some(&[0, 100_000]),
                ..msm
            },
            Family::Binomial
        ),
        Concept::Unsorted
    );
    assert_eq!(
        fit(
            &MsmInput {
                outcome: &s.outcome[1..],
                ..msm
            },
            Family::Binomial
        ),
        Concept::Length
    );
    assert_eq!(
        fit(
            &MsmInput {
                cluster: Some(&[0, 1]),
                ..msm
            },
            Family::Binomial
        ),
        Concept::Length
    );
    assert_eq!(fit(&msm, Family::Gamma), Concept::Domain);
    assert_eq!(code(w.summary(&[1.0])), Concept::Length);
    assert_eq!(
        code(w.balance(short.as_ref(), WeightsAt::Row)),
        Concept::Length
    );
}
