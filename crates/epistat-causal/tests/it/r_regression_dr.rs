//! The regression forms of the doubly robust estimator, and g-computation,
//! checked against R 4.6: the outcome model fitted with inverse probability
//! weights or with clever covariates, standardised, with the standard errors
//! of the infinitesimal jackknife of the whole procedure (refits of both
//! models with case weights, differentiated numerically), for the ATE, ATT
//! and ATC, with case weights and clusters. See `data/regression_dr.R`.
//!
//! # The tolerances
//!
//! As in `r_aipw.rs`: both sides fit the models to their roots, so a
//! coefficient differs by `bound = 8 kappa eps` relative to `max(|beta|, 1)`,
//! with `kappa` the largest condition number of the two information matrices
//! on scaled columns, and a mean by `bound L` with the Lipschitz constant `L`
//! of the means in the coefficients of both models, plus the rounding of the
//! sums, `16 n eps max(|theta|, 1)`. The jackknife's variance `V = se^2`
//! carries the truncation of its finite differences (twice the difference
//! between the variance from the plain central differences and from the
//! Richardson-extrapolated ones), the rounding of its refits, `3 * 1e-13 / h`
//! per influence, times `sqrt(n_units V)` twice, and the relative error of the
//! influences, `bound L sqrt(n_units) / se` (a Cauchy-Schwarz bound).
//!
//! # The variance rule
//!
//! The jackknife's variance is `sum IF^2` over the units, times `G / (G - 1)`
//! with `G` clusters, the crate's rule.

use crate::point_data;
use crate::r_gcomputation::{Summary, compare, family, target};

use epistat_causal::CaseWeights;
use epistat_causal::gcomputation::{
    GcomputationInput, GcomputationOptions, RegressionForm, gcomputation_glm, regression_dr_glm,
};
use epistat_linalg::Mat;
use epistat_testkit::load_json;
use serde::Deserialize;

const EPS: f64 = f64::EPSILON;
const H: f64 = 1e-4;
const FIT_TOLERANCE: f64 = 1e-13;

#[derive(Deserialize)]
struct Versions {
    r: String,
}

#[derive(Deserialize)]
struct Scenario {
    name: String,
    form: String,
    outcome: String,
    target: String,
    weighted: bool,
    clustered: bool,
    coefficients: Vec<f64>,
    propensity_coefficients: Vec<f64>,
    stacked: Summary,
    stacked_plain: Summary,
    n_units: usize,
    lipschitz: Vec<f64>,
    kappa: f64,
}

#[derive(Deserialize)]
struct Reference {
    versions: Versions,
    scenarios: Vec<Scenario>,
}

#[test]
fn regression_forms_match_the_jackknife_of_refits() {
    let r: Reference = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/regression_dr.json"
    ));
    assert!(r.versions.r.starts_with("R version 4.6"));
    let d = point_data::load();
    let n = d.n as f64;
    let (x1, x0) = (d.interaction_design(1.0), d.interaction_design(0.0));
    let z = Mat::from_fn(d.n, 3, |i, j| [1.0, d.x1[i], d.x2[i]][j]);
    for s in &r.scenarios {
        let input = GcomputationInput {
            outcome: d.outcome(&s.outcome),
            treatment: &d.treatment,
            treated_design: x1.as_ref(),
            control_design: x0.as_ref(),
            weight: s
                .weighted
                .then(|| CaseWeights::new(&d.weight).expect("weights")),
            cluster: s.clustered.then_some(d.cluster.as_slice()),
        };
        let opts = GcomputationOptions {
            estimand: target(&s.target),
            ..GcomputationOptions::default()
        };
        let fam = family(&s.outcome);
        let got = match s.form.as_str() {
            "weighted" => {
                regression_dr_glm(&input, z.as_ref(), fam, RegressionForm::Weighted, &opts)
            }
            "clever" => regression_dr_glm(
                &input,
                z.as_ref(),
                fam,
                RegressionForm::CleverCovariates,
                &opts,
            ),
            _ => gcomputation_glm(&input, fam, &opts),
        }
        .unwrap();
        let bound = 8.0 * s.kappa * EPS;
        for (j, (&g, &w)) in got.coefficients.iter().zip(&s.coefficients).enumerate() {
            assert!(
                (g - w).abs() <= bound * w.abs().max(1.0),
                "{} coefficient {j}: {g} against {w}",
                s.name
            );
        }
        assert_eq!(got.coefficients.len(), s.coefficients.len());
        assert_eq!(
            got.propensity.is_some(),
            !s.propensity_coefficients.is_empty() && s.form != "gcomputation"
        );
        let want = &s.stacked;
        let theta = [want.mean1, want.mean0];
        let point =
            [0, 1].map(|m| bound * s.lipschitz[m] + 16.0 * n * EPS * theta[m].abs().max(1.0));
        let units = s.n_units as f64;
        let plain = [
            s.stacked_plain.se_mean1,
            s.stacked_plain.se_mean0,
            s.stacked_plain.se_diff,
            s.stacked_plain.se_ratio,
        ];
        let lipschitz: f64 = s.lipschitz.iter().sum();
        let worst = compare(&s.name, &got.contrast, want, point, |k, w| {
            let v = w * w;
            let truncation = (plain[k] * plain[k] - v).abs();
            let rounding = 3.0 * FIT_TOLERANCE / H * (units * v).sqrt() * 2.0;
            let rel = 4.0 * (bound * lipschitz * units.sqrt() / w.max(1e-3) + 16.0 * n * EPS);
            (2.0 * truncation + rounding + rel * v) / (2.0 * w)
        });
        println!("{}: worst deviation in tolerances {worst:.3e}", s.name);
    }
}
