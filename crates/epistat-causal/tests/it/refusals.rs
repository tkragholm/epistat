//! The refusals and coefficient tables of the estimators: predictions of a
//! binary outcome that are not probabilities, unless they are clamped on
//! request, designs without an intercept,
//! asymmetric propensity bounds where only symmetric ones apply, and the
//! tables of the two means.

use epistat_causal::aipw::{Aipw, AipwInput, ArmPredictions, GlmInput};

use epistat_causal::tmle::Tmle;
use epistat_causal::{Error, Estimand, FitError, OpenProbability, PredictionRange, PropensityRule};
use epistat_core::{InputError, Level, Tidy, VarianceKind};
use epistat_glm::Family;
use epistat_kernels::math;
use epistat_linalg::Mat;

const N: usize = 60;

fn x(i: usize) -> f64 {
    ((i * 7 % 13) as f64 - 6.0) / 6.5
}

fn data() -> (Vec<f64>, Vec<bool>, Vec<f64>, Vec<f64>) {
    let a: Vec<bool> = (0..N).map(|i| (i * 5 + 3) % 7 < 3).collect();
    let y: Vec<f64> = (0..N)
        .map(|i| f64::from(u8::from((i * 3 + 1) % 5 < 2)))
        .collect();
    let e: Vec<f64> = (0..N).map(|i| 0.4 + 0.2 * x(i)).collect();
    let mu: Vec<f64> = (0..N).map(|i| 0.4 + 0.1 * x(i)).collect();
    (y, a, e, mu)
}

#[test]
fn predictions_of_a_binary_outcome_outside_zero_one_are_refused() {
    let (y, a, e, mu) = data();
    // Log odds passed where probabilities belong.
    let log_odds: Vec<f64> = mu.iter().map(|&p| math::ln(p / (1.0 - p))).collect();
    let input = AipwInput {
        outcome: &y,
        treatment: &a,
        predictions: ArmPredictions {
            treated: &log_odds,
            control: &mu,
        },
        propensity: &e,
        weight: None,
        cluster: None,
    };
    let augmented = Aipw::new(Estimand::Ate, Family::Binomial);
    let targeted = Tmle::new(Estimand::Ate, Family::Binomial);
    for result in [
        augmented
            .fit_predictions(&input)
            .map(|_| ())
            .map_err(FitError::into_error),
        targeted
            .fit_predictions(&input)
            .map(|_| ())
            .map_err(FitError::into_error),
    ] {
        assert!(
            matches!(
                result,
                Err(Error::Input(InputError::Domain { what: "mu1", .. }))
            ),
            "{result:?}"
        );
    }
    // On request they are moved to the nearer bound and counted.
    let outside = log_odds
        .iter()
        .filter(|&&v| !(0.0..=1.0).contains(&v))
        .count();
    assert!(outside > 0);
    let clamped = augmented
        .clone()
        .predictions(PredictionRange::Clamp)
        .fit_predictions(&input)
        .expect("clamped aipw");
    assert_eq!(clamped.n_clamped(), outside);
    let moved: Vec<f64> = log_odds.iter().map(|&v| v.clamp(0.0, 1.0)).collect();
    let clamped_input = AipwInput {
        predictions: ArmPredictions {
            treated: &moved,
            ..input.predictions
        },
        ..input
    };
    let reference = augmented.fit_predictions(&clamped_input).expect("aipw");
    assert_eq!(
        clamped.contrast().mean1.estimate,
        reference.contrast().mean1.estimate
    );
    assert_eq!(reference.n_clamped(), 0);
    let targeted = targeted
        .predictions(PredictionRange::Clamp)
        .fit_predictions(&input)
        .expect("clamped tmle");
    assert_eq!(targeted.n_clamped(), outside);
    // A continuous outcome takes predictions on its own scale.
    let continuous: Vec<f64> = (0..N).map(|i| 2.0 + x(i)).collect();
    let input = AipwInput {
        outcome: &continuous,
        predictions: ArmPredictions {
            treated: &log_odds,
            ..input.predictions
        },
        ..input
    };
    assert!(
        Aipw::new(Estimand::Ate, Family::Gaussian)
            .fit_predictions(&input)
            .is_ok()
    );
}

#[test]
fn a_nuisance_design_without_an_intercept_is_refused() {
    let (y, a, ..) = data();
    let with = Mat::from_fn(N, 2, |i, j| if j == 0 { 1.0 } else { x(i) });
    let without = Mat::from_fn(N, 1, |i, _| x(i));
    let input = GlmInput {
        outcome: &y,
        treatment: &a,
        outcome_design: with.as_ref(),
        propensity_design: without.as_ref(),
        weight: None,
        cluster: None,
    };
    let spec = Aipw::new(Estimand::Ate, Family::Binomial);
    assert!(matches!(
        spec.fit_data(&input).map_err(FitError::into_error),
        Err(Error::Invalid {
            what: "propensity_design",
            ..
        })
    ));
    let input = GlmInput {
        propensity_design: with.as_ref(),
        ..input
    };
    assert!(spec.fit_data(&input).is_ok());
}

#[test]
fn asymmetric_bounds_are_taken_by_the_population_effect_only() {
    let (y, a, e, mu) = data();
    let input = AipwInput {
        outcome: &y,
        treatment: &a,
        predictions: ArmPredictions {
            treated: &mu,
            control: &mu,
        },
        propensity: &e,
        weight: None,
        cluster: None,
    };
    let rule = PropensityRule::Truncate {
        lower: OpenProbability::new(0.3).expect("bound"),
        upper: OpenProbability::new(0.6).expect("bound"),
    };
    let ate = Tmle::new(Estimand::Ate, Family::Binomial).propensity_rule(rule);
    let fit = ate.fit_predictions(&input).expect("ate");
    let bounds = fit.propensity_bound().expect("bounds");
    assert_eq!((bounds.lower(), bounds.upper()), (0.3, 0.6));
    let att = Tmle::new(Estimand::Att, Family::Binomial).propensity_rule(rule);
    assert!(matches!(
        att.fit_predictions(&input).map_err(FitError::into_error),
        Err(Error::Invalid {
            what: "propensity_rule",
            ..
        })
    ));
}

#[test]
fn the_table_of_the_two_means_reproduces_the_contrast() {
    let (y, a, e, mu) = data();
    let input = AipwInput {
        outcome: &y,
        treatment: &a,
        predictions: ArmPredictions {
            treated: &mu,
            control: &mu,
        },
        propensity: &e,
        weight: None,
        cluster: None,
    };
    let fit = Aipw::new(Estimand::Ate, Family::Binomial)
        .fit_predictions(&input)
        .expect("aipw");
    let table = fit.tidy().expect("table");
    assert_eq!(table.variance(), VarianceKind::Robust);
    let mean1 = table.get("mean1").and_then(|t| t.estimate).expect("mean1");
    let mean0 = table.get("mean0").and_then(|t| t.estimate).expect("mean0");
    // Both are formed by the same Wald routine from the same variance.
    assert_eq!(mean1, fit.contrast().mean1);
    assert_eq!(mean0, fit.contrast().mean0);
    assert!(
        fit.coefficients(Level::default(), VarianceKind::ModelBased)
            .is_err()
    );
    let targeted = Tmle::new(Estimand::Ate, Family::Binomial)
        .fit_predictions(&input)
        .expect("tmle");
    let table = targeted.tidy().expect("table");
    assert_eq!(
        table.get("mean1").and_then(|t| t.estimate),
        Some(targeted.contrast().mean1)
    );
}
