//! The stacked variance of the targeted estimator with fitted models, checked
//! against the estimating equations stacked in R with their derivatives by
//! numDeriv. See `data/tmle_stacked.R`.
//!
//! # The tolerances
//!
//! The models are fitted by IRLS from the same start with the same stopping
//! rule as R's, and the fluctuation is solved to the rounding of its score on
//! both sides; the sums over `n` persons and the solves with condition number
//! `kappa`, the largest of the models' information matrices on scaled
//! columns, leave a relative difference of at most `64 kappa n eps` in a
//! mean or a standard error. R's derivatives of the fluctuation's and the
//! means' equations are numDeriv's, whose error R estimates by the relative
//! change of the standard errors between two step sizes (`jacobian_error`);
//! a standard error has four times that added.

use epistat_causal::CaseWeights;
use epistat_causal::aipw::{GlmInput, Variance};
use epistat_causal::tmle::{Fluctuation, OutcomeModel, TmleGlmOptions, TmleOptions, tmle_glm};
use epistat_glm::Family;
use epistat_linalg::Mat;
use epistat_testkit::load_json;
use serde::Deserialize;

const EPS: f64 = f64::EPSILON;

#[derive(Deserialize)]
struct Versions {
    r: String,
}

#[derive(Deserialize)]
struct Scenario {
    name: String,
    outcome: String,
    model: String,
    form: String,
    kappa: f64,
    design: Vec<usize>,
    y: Vec<f64>,
    weights: Vec<f64>,
    cluster: Option<Vec<u32>>,
    means: Vec<f64>,
    se: Vec<f64>,
    se_eif: Vec<f64>,
    jacobian_error: f64,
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
        "/tests/data/tmle_stacked.json"
    ));
    assert!(r.versions.r.starts_with("R version 4.6"));
    r
}

#[test]
fn stacked_variance_matches_the_stacked_equations_in_r() {
    let r = load();
    let x = Mat::from_fn(r.x.len(), r.x[0].len(), |i, j| r.x[i][j]);
    let treatment: Vec<bool> = r.treatment.iter().map(|&t| t == 1).collect();
    let n = treatment.len() as f64;
    for s in &r.scenarios {
        let outcome_design = Mat::from_fn(x.nrows(), s.design.len(), |i, j| x[(i, s.design[j])]);
        let input = GlmInput {
            outcome: &s.y,
            treatment: &treatment,
            outcome_design: outcome_design.as_ref(),
            propensity_design: x.as_ref(),
            // Weights of 1 are the estimator's weights without any.
            weight: Some(CaseWeights::new(&s.weights).unwrap()),
            cluster: s.cluster.as_deref(),
        };
        let family = if s.outcome == "binary" {
            Family::Binomial
        } else {
            Family::Gaussian
        };
        let run = |variance| {
            tmle_glm(
                &input,
                family,
                &TmleGlmOptions {
                    tmle: TmleOptions {
                        fluctuation: if s.form == "weighted" {
                            Fluctuation::Weighted
                        } else {
                            Fluctuation::Covariate
                        },
                        ..TmleOptions::default()
                    },
                    outcome_model: if s.model == "pooled" {
                        OutcomeModel::Pooled
                    } else {
                        OutcomeModel::ByArm
                    },
                    variance,
                    ..Default::default()
                },
            )
            .unwrap()
        };
        let stacked = run(Variance::Stacked);
        let efficient = run(Variance::Efficient);
        assert_eq!(stacked.variance, Variance::Stacked);
        assert_eq!(efficient.variance, Variance::Efficient);
        let relative = 64.0 * s.kappa * n * EPS;
        let c = &stacked.contrast;
        for (k, (got, want)) in [c.mean1.estimate, c.mean0.estimate]
            .iter()
            .zip(&s.means)
            .enumerate()
        {
            let tol = relative * want.abs().max(1.0);
            assert!(
                (got - want).abs() <= tol,
                "{} mean {k}: {got} against {want}",
                s.name
            );
        }
        // The estimates do not depend on the variance.
        assert_eq!(
            c.difference.estimate.to_bits(),
            efficient.contrast.difference.estimate.to_bits()
        );
        let se = |r: &epistat_causal::tmle::Tmle| {
            let c = &r.contrast;
            [c.mean1.se, c.mean0.se, c.difference.se].map(Option::unwrap)
        };
        for (which, got, want, numerical) in [
            ("stacked", se(&stacked), &s.se, s.jacobian_error),
            ("efficient", se(&efficient), &s.se_eif, 0.0),
        ] {
            for (k, (g, w)) in got.iter().zip(want).enumerate() {
                let tol = (relative + 4.0 * numerical) * w;
                assert!(
                    (g - w).abs() <= tol,
                    "{} {which} se {k}: {g} against {w}, tolerance {tol:e}",
                    s.name
                );
            }
        }
        if s.name == "binary_misspecified" {
            // With the outcome model wrong the two variances differ by far
            // more than the tolerance.
            let (a, b) = (se(&stacked)[2], se(&efficient)[2]);
            assert!((a - b).abs() > 1e-3 * b, "{a} against {b}");
        }
    }
}

#[test]
fn stacked_variance_is_for_the_effect_in_the_population() {
    use epistat_causal::{Error, Estimand};
    let r = load();
    let s = &r.scenarios[0];
    let x = Mat::from_fn(r.x.len(), r.x[0].len(), |i, j| r.x[i][j]);
    let treatment: Vec<bool> = r.treatment.iter().map(|&t| t == 1).collect();
    let input = GlmInput {
        outcome: &s.y,
        treatment: &treatment,
        outcome_design: x.as_ref(),
        propensity_design: x.as_ref(),
        weight: None,
        cluster: None,
    };
    let refused = tmle_glm(
        &input,
        Family::Binomial,
        &TmleGlmOptions {
            tmle: TmleOptions {
                estimand: Estimand::Att,
                ..TmleOptions::default()
            },
            variance: Variance::Stacked,
            ..Default::default()
        },
    );
    assert!(matches!(
        refused,
        Err(Error::Invalid {
            what: "variance",
            ..
        })
    ));
}
