//! Cross-fitted predictions and CV-TMLE checked against the estimator written
//! out in R on the same folds. See `data/crossfit.R`.
//!
//! # The tolerances
//!
//! The glm fits run IRLS from the same start with the same stopping rule as
//! R's, so a coefficient differs by `8 kappa eps max(|beta|, 1)`, with `kappa`
//! the condition number of the information matrix on scaled columns (as in
//! `r_tmle.rs`). R carries that to each prediction by the absolute design row,
//! and the cross-fitted predictions agree within the largest of these,
//! `pred_bound`. Every reported number `v` is a smooth function of the
//! coefficients of every fold's models and of the fluctuation, and R records
//! `L = sum_j |dv / dbeta_j| max(|beta_j|, 1)` for both, so the tolerance is
//! `8 kappa eps L + 16 n eps max(|v|, 1)`, as in `r_tmle.rs`. On R's
//! predictions only the fluctuation's term is left.

use epistat_causal::CaseWeights;
use epistat_causal::Estimand;
use epistat_causal::aipw::ArmPredictions;
use epistat_causal::engine::{AipwInput, CrossFitInput, CrossFitOptions, cross_fit};
use epistat_causal::superlearner::{FoldAssignment, GlmLearner};
use epistat_causal::tmle::{Fluctuation, OutcomeModel, Tmle, TmleFit};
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
struct CfScenario {
    name: String,
    by_arm: bool,
    weighted: bool,
    y: Vec<f64>,
    weights: Vec<f64>,
    cluster: Option<Vec<u32>>,
    mu1: Vec<f64>,
    mu0: Vec<f64>,
    propensity: Vec<f64>,
    numbers: Vec<f64>,
    lip_nuis: Vec<f64>,
    lip_eps: Vec<f64>,
    kappa: f64,
    pred_bound: f64,
}

#[derive(Deserialize)]
struct Reference {
    versions: Versions,
    x1: Vec<f64>,
    x2: Vec<f64>,
    treatment: Vec<u8>,
    fold: Vec<usize>,
    crossfit: Vec<CfScenario>,
}

fn load() -> Reference {
    let r: Reference = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/crossfit.json"
    ));
    assert!(r.versions.r.starts_with("R version 4.6"));
    r
}

/// `None` for weights that are all 1, so that the path without weights runs.
#[expect(clippy::float_cmp, reason = "R writes weights of exactly 1")]
fn weights(w: &[f64]) -> Option<CaseWeights<'_>> {
    (!w.iter().all(|&v| v == 1.0)).then(|| CaseWeights::new(w).unwrap())
}

/// The eight numbers of the reference: the means, the difference, their
/// standard errors, and the initial plug-ins.
fn numbers(r: &TmleFit) -> [f64; 8] {
    let c = r.contrast();
    [
        c.mean1.estimate,
        c.mean0.estimate,
        c.difference.estimate,
        c.mean1.se.unwrap(),
        c.mean0.se.unwrap(),
        c.difference.se.unwrap(),
        r.initial().mean1(),
        r.initial().mean0(),
    ]
}

#[test]
fn cross_fitting_and_cv_tmle_match_the_estimator_written_out() {
    let r = load();
    let n = r.x1.len();
    let nf = n as f64;
    let treatment: Vec<bool> = r.treatment.iter().map(|&t| t == 1).collect();
    let x = Mat::from_fn(n, 2, |i, j| [r.x1[i], r.x2[i]][j]);
    for s in &r.crossfit {
        let weight = weights(&s.weights);
        let data = CrossFitInput {
            outcome: &s.y,
            treatment: &treatment,
            covariates: x.as_ref(),
            weight,
            cluster: s.cluster.as_deref(),
        };
        let family = if s.y.iter().all(|&y| matches!(y, 0.0 | 1.0)) {
            Family::Binomial
        } else {
            Family::Gaussian
        };
        let options = CrossFitOptions {
            outcome_model: if s.by_arm {
                OutcomeModel::ByArm
            } else {
                OutcomeModel::Pooled
            },
            ..CrossFitOptions::new(FoldAssignment::Given(r.fold.clone()), family)
        };
        let glm = GlmLearner::default();
        let fitted = cross_fit(&data, &glm, &glm, &options).unwrap();
        assert_eq!(fitted.fold(), r.fold);
        for (name, got, want) in [
            ("mu1", fitted.mu1(), &s.mu1),
            ("mu0", fitted.mu0(), &s.mu0),
            ("propensity", fitted.propensity(), &s.propensity),
        ] {
            for i in 0..n {
                assert!(
                    (got[i] - want[i]).abs() <= s.pred_bound,
                    "{} {name} row {i}: {} against {}",
                    s.name,
                    got[i],
                    want[i]
                );
            }
        }
        let spec = Tmle::new(Estimand::Ate, Family::Binomial).fluctuation(if s.weighted {
            Fluctuation::Weighted
        } else {
            Fluctuation::Covariate
        });
        let own = spec
            .fit_cross_validated(&fitted.input(&data), fitted.fold())
            .unwrap();
        let given = spec
            .fit_cross_validated(
                &AipwInput {
                    outcome: &s.y,
                    treatment: &treatment,
                    predictions: ArmPredictions {
                        treated: &s.mu1,
                        control: &s.mu0,
                    },
                    propensity: &s.propensity,
                    weight,
                    cluster: s.cluster.as_deref(),
                },
                &r.fold,
            )
            .unwrap();
        for (result, nuisance) in [(&own, 1.0), (&given, 0.0)] {
            for (k, (&g, &want)) in numbers(result).iter().zip(&s.numbers).enumerate() {
                let tol = 8.0 * s.kappa * EPS * (nuisance * s.lip_nuis[k] + s.lip_eps[k])
                    + 16.0 * nf * EPS * want.abs().max(1.0);
                assert!(
                    (g - want).abs() <= tol,
                    "{} number {k}: {g} against {want}, tolerance {tol:e}",
                    s.name
                );
            }
        }
    }
}
