//! Efficient one-step and targeted estimators of interventional and natural
//! effects checked against the R package `medoutcon` at a pinned commit, on
//! the same folds with main-terms glm learners and its propensity bounds.
//! See `data/medoutcon.R`, which also records a defect of `medoutcon`'s
//! targeted estimator that it corrects.
//!
//! # The tolerances
//!
//! The glm fits run IRLS from the same start with the same stopping rule as
//! R's, so a coefficient, and with it a prediction, differs by `8 kappa eps`
//! relative, `kappa` the largest condition number of the fits' information
//! matrices; the ratio `c` of the influence function multiplies six such
//! predictions, and its terms carry weights up to `W = 1 / 0.005`, the
//! inverse of the lower propensity bound, so the efficient influence
//! function of a person moves by up to `48 kappa eps W` on the scale of
//! `Y* = (Y - l) / (u - l)`. `medoutcon` rounds `u(1) - u(0)` to 10 decimal
//! places, a change of up to `5e-11` in the term `D_Z`, whose stabilised
//! weights average 1 in each fold, and in the covariate of the fluctuation
//! of `q`: `2 * 5e-11` on the scale of `Y*`. For the natural effects
//! `medoutcon` fits an intercept model to a confounder of all ones, whose
//! prediction `1 - delta` (`delta` recorded by R) enters `c` twice and the
//! pseudo-outcome of `v` once, as `4 delta`. On the scale of `Y` the mean
//! then differs by
//!
//! ```text
//! T = (u - l) (1e-10 + 4 delta + 48 kappa eps W)
//! ```
//!
//! and an effect, the difference of two means, by `2 T`. A standard error
//! moves by at most the root mean square of the change of the influence
//! function over `sqrt(n)`; the weights' root mean square is at most
//! `sqrt(W)` when they average 1, which gives `sqrt(W) T / sqrt(n)` for a
//! mean and twice that for an effect. R's variances divide by `n - 1` and
//! the crate's by `n`.

use epistat_causal::engine::{
    EfficientEstimator, EfficientInput, EfficientLearners, EfficientOptions, mediate_efficient,
};
use epistat_causal::mediation::MarginalMediation;
use epistat_causal::superlearner::{FoldAssignment, GlmLearner};
use epistat_causal::{OpenProbability, PropensityRule};
use epistat_glm::Family;
use epistat_linalg::Mat;
use epistat_testkit::load_json;
use serde::Deserialize;

const EPS: f64 = f64::EPSILON;

#[derive(Deserialize)]
struct Versions {
    r: String,
    medoutcon: String,
}

#[derive(Deserialize)]
struct Fit {
    estimator: String,
    est: Vec<f64>,
    var: Vec<f64>,
}

#[derive(Deserialize)]
struct Scenario {
    name: String,
    m: Vec<Vec<f64>>,
    z: Option<Vec<f64>>,
    y: Vec<f64>,
    kappa: f64,
    one: f64,
    fits: Vec<Fit>,
}

#[derive(Deserialize)]
struct Reference {
    versions: Versions,
    w1: Vec<f64>,
    w2: Vec<f64>,
    a: Vec<u8>,
    fold: Vec<usize>,
    scenarios: Vec<Scenario>,
}

/// The nine estimates in the order of the reference: the means y11, y10,
/// y01 and y00, then pnde, tnie, tnde, pnie and te.
fn estimates(fit: &MarginalMediation) -> [epistat_core::Estimate; 9] {
    let [[y00, y01], [y10, y11]] = *fit.nested();
    [
        y11,
        y10,
        y01,
        y00,
        *fit.pure_direct(),
        *fit.total_indirect(),
        *fit.total_direct(),
        *fit.pure_indirect(),
        *fit.total(),
    ]
}

#[test]
fn efficient_estimators_match_medoutcon() {
    let r: Reference = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/medoutcon.json"
    ));
    assert!(r.versions.r.starts_with("R version 4.6"));
    assert!(r.versions.medoutcon.starts_with("307b5767"));
    let n = r.a.len();
    let w = Mat::from_fn(n, 2, |i, j| if j == 0 { r.w1[i] } else { r.w2[i] });
    let exposure: Vec<bool> = r.a.iter().map(|&a| a == 1).collect();
    let glm = GlmLearner::default();
    for s in &r.scenarios {
        let (lo, hi) =
            s.y.iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), &y| {
                    (l.min(y), h.max(y))
                });
        let weight = 1.0 / 0.005;
        let mean_tolerance =
            (hi - lo) * (1e-10 + 4.0 * (1.0 - s.one) + 48.0 * s.kappa * EPS * weight);
        let m = Mat::from_fn(n, s.m[0].len(), |i, j| s.m[i][j]);
        let input = EfficientInput {
            outcome: &s.y,
            exposure: &exposure,
            mediator: m.as_ref(),
            confounder: s.z.as_deref(),
            covariates: w.as_ref(),
            weight: None,
            cluster: None,
        };
        for f in &s.fits {
            let estimator = if f.estimator == "tmle" {
                EfficientEstimator::Tmle
            } else {
                EfficientEstimator::OneStep
            };
            // The family of the outcome scaled to [0, 1].
            let family = if s
                .y
                .iter()
                .all(|&y| y.to_bits() == lo.to_bits() || y.to_bits() == hi.to_bits())
            {
                Family::Binomial
            } else {
                Family::Gaussian
            };
            let options = EfficientOptions {
                estimator,
                propensity_rule: PropensityRule::Truncate {
                    lower: OpenProbability::new(0.005).unwrap(),
                    upper: OpenProbability::new(0.995).unwrap(),
                },
                ..EfficientOptions::new(family, Some(FoldAssignment::Given(r.fold.clone())))
            };
            let fit = mediate_efficient(&input, &EfficientLearners::all(&glm), &options)
                .expect("mediate_efficient");
            let name = format!("{} {}", s.name, f.estimator);
            for (j, got) in estimates(&fit).iter().enumerate() {
                let want = f.est[j];
                let scale = if j < 4 { 1.0 } else { 2.0 };
                let tolerance = scale * mean_tolerance;
                assert!(
                    (got.estimate - want).abs() <= tolerance,
                    "{name} {j}: {} against {want}, tolerance {tolerance}",
                    got.estimate
                );
                let se = (f.var[j] * (n as f64 - 1.0) / n as f64).sqrt();
                let tolerance = scale * weight.sqrt() * mean_tolerance / (n as f64).sqrt();
                let g = got.se.expect("se");
                assert!(
                    (g - se).abs() <= tolerance,
                    "{name} se {j}: {g} against {se}, tolerance {tolerance}"
                );
            }
        }
    }
}
