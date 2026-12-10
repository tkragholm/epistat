//! The weighted fluctuation of the targeted estimator checked against the
//! estimator written out in R and against `ltmle` 1.3.0. See
//! `data/tmle_weighted.R`.
//!
//! # The tolerances
//!
//! The nuisance models are fitted by IRLS from the same start with the same
//! stopping rule as R's, so a coefficient differs by `8 kappa eps` relative to
//! `max(|beta|, 1)`, with `kappa` the largest condition number of their
//! information matrices on scaled columns, as in `r_tmle.rs`. R records `L =
//! sum_j |dv / dbeta_j| max(|beta_j|, 1)` of every reported number `v` with
//! respect to the nuisance coefficients, the fluctuation solved again, and the
//! tolerance against the hand-written estimator is `8 kappa eps L + 16 n eps
//! max(|v|, 1)`, the second term for the sums over `n` persons. Both solve the
//! fluctuation's equations to the rounding of the score.
//!
//! `ltmle` fits the fluctuation with `glm` at its default tolerance, whose
//! coefficient `e_a` is within `b_a = sqrt(2e-8 (D + 0.1) / I)` of the root
//! (see the R script). Against it a number `v` has the tolerance above plus
//! `sum_a |dv / de_a| b_a`.

use epistat_causal::CaseWeights;
use epistat_causal::aipw::ArmPredictions;
use epistat_causal::engine::{AipwInput, GlmInput};
use epistat_causal::tmle::{Fluctuation, OutcomeModel, Targeting, Tmle, TmleFit};
use epistat_causal::{Estimand, FitError};
use epistat_glm::Family;
use epistat_linalg::Mat;
use epistat_testkit::load_json;
use serde::Deserialize;

const EPS: f64 = f64::EPSILON;

#[derive(Deserialize)]
struct Versions {
    r: String,
    ltmle: String,
}

#[derive(Deserialize)]
struct Scenario {
    name: String,
    outcome: String,
    model: String,
    y: Vec<f64>,
    weights: Vec<f64>,
    cluster: Option<Vec<u32>>,
    mu1: Vec<f64>,
    mu0: Vec<f64>,
    propensity: Vec<f64>,
    eps: Vec<f64>,
    numbers: Vec<f64>,
    d_eps: Vec<Vec<f64>>,
    glm_bound: Vec<f64>,
    lip_nuis: Vec<f64>,
    kappa: f64,
    ltmle: Option<Vec<f64>>,
}

#[derive(Deserialize)]
struct Reference {
    versions: Versions,
    x: Vec<Vec<f64>>,
    treatment: Vec<u8>,
    scenarios: Vec<Scenario>,
}

fn load() -> Reference {
    let r: Reference = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/tmle_weighted.json"
    ));
    assert!(r.versions.r.starts_with("R version 4.6"));
    assert_eq!(r.versions.ltmle, "1.3.0");
    r
}

/// The six numbers of the reference: the means, the difference and their
/// standard errors.
fn numbers(r: &TmleFit) -> [f64; 6] {
    let c = r.contrast();
    [
        c.mean1.estimate,
        c.mean0.estimate,
        c.difference.estimate,
        c.mean1.se.unwrap(),
        c.mean0.se.unwrap(),
        c.difference.se.unwrap(),
    ]
}

fn spec(estimand: Estimand, family: Family) -> Tmle {
    Tmle::new(estimand, family).fluctuation(Fluctuation::Weighted)
}

#[test]
fn weighted_fluctuation_matches_r_and_ltmle() {
    let r = load();
    let x = Mat::from_fn(r.x.len(), r.x[0].len(), |i, j| r.x[i][j]);
    let treatment: Vec<bool> = r.treatment.iter().map(|&t| t == 1).collect();
    let n = treatment.len() as f64;
    for s in &r.scenarios {
        // Weights of 1 are the estimator's weights without any.
        let weight = Some(CaseWeights::new(&s.weights).unwrap());
        let input = GlmInput {
            outcome: &s.y,
            treatment: &treatment,
            outcome_design: x.as_ref(),
            propensity_design: x.as_ref(),
            weight,
            cluster: s.cluster.as_deref(),
        };
        let family = if s.outcome == "binary" {
            Family::Binomial
        } else {
            Family::Gaussian
        };
        let fitted = spec(Estimand::Ate, family)
            .outcome_model(if s.model == "pooled" {
                OutcomeModel::Pooled
            } else {
                OutcomeModel::ByArm
            })
            .fit_data(&input)
            .unwrap();
        // The estimator on R's predictions has the nuisance coefficients
        // fixed, so only the sums' rounding is left.
        let given = spec(Estimand::Ate, family)
            .fit_predictions(&AipwInput {
                outcome: &s.y,
                treatment: &treatment,
                predictions: ArmPredictions {
                    treated: &s.mu1,
                    control: &s.mu0,
                },
                propensity: &s.propensity,
                weight,
                cluster: s.cluster.as_deref(),
            })
            .unwrap();
        for (result, nuisance) in [(&fitted, 1.0), (&given, 0.0)] {
            let &Targeting::Weighted { epsilon } = result.targeting() else {
                panic!("{}: targeting", s.name);
            };
            assert_eq!(*result.fluctuation_root(), [true, true]);
            let got = numbers(result);
            for (k, (&g, &want)) in got.iter().zip(&s.numbers).enumerate() {
                let tol = nuisance * 8.0 * s.kappa * EPS * s.lip_nuis[k]
                    + 16.0 * n * EPS * want.abs().max(1.0);
                assert!(
                    (g - want).abs() <= tol,
                    "{} number {k}: {g} against {want}, tolerance {tol:e}",
                    s.name
                );
                if let Some(l) = &s.ltmle {
                    let tol = tol
                        + s.d_eps[k][0].abs() * s.glm_bound[0]
                        + s.d_eps[k][1].abs() * s.glm_bound[1];
                    assert!(
                        (g - l[k]).abs() <= tol,
                        "{} number {k} against ltmle: {g} against {}, tolerance {tol:e}",
                        s.name,
                        l[k]
                    );
                }
            }
            // The coefficients move the means by `d_eps`, so they agree to
            // the means' tolerance over that derivative. The mean of the
            // treated (number 0) has the coefficient of the treated (1), and
            // the other way round.
            for a in 0..2 {
                let k = 1 - a;
                let slope = s.d_eps[k][a].abs();
                let tol = (nuisance * 8.0 * s.kappa * EPS * s.lip_nuis[k]
                    + 16.0 * n * EPS * s.numbers[k].abs().max(1.0))
                    / slope;
                assert!(
                    (epsilon[a] - s.eps[a]).abs() <= tol,
                    "{} epsilon {a}: {} against {}",
                    s.name,
                    epsilon[a],
                    s.eps[a]
                );
            }
        }
    }
}

#[test]
fn weighted_fluctuation_is_for_the_effect_in_the_population() {
    use epistat_causal::Error;
    let r = load();
    let s = &r.scenarios[0];
    let treatment: Vec<bool> = r.treatment.iter().map(|&t| t == 1).collect();
    let input = AipwInput {
        outcome: &s.y,
        treatment: &treatment,
        predictions: ArmPredictions {
            treated: &s.mu1,
            control: &s.mu0,
        },
        propensity: &s.propensity,
        weight: None,
        cluster: None,
    };
    for estimand in [Estimand::Att, Estimand::Atc] {
        let refused = spec(estimand, Family::Binomial)
            .fit_predictions(&input)
            .map_err(FitError::into_error);
        assert!(matches!(
            refused,
            Err(Error::Invalid {
                what: "fluctuation",
                ..
            })
        ));
    }
}
