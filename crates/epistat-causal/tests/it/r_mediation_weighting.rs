//! Natural effects by weighting checked against the estimator and its
//! stacked sandwich written out in R 4.6: the ratio of mediator
//! probabilities with a linear and a binary mediator (with the controlled
//! direct effect), the exposure models, case weights, clusters and swapped
//! levels. See `data/mediation_weighting.R`.
//!
//! # The tolerances
//!
//! Both sides fit the models to the root of their score equations, R to
//! `glm.control(epsilon = 1e-14)`, so a coefficient differs by `bound = 16 p
//! kappa eps` relative to `max(|phi|, 1)`, with `kappa` the largest condition
//! number of the information matrices and `p` the number of parameters
//! (Higham 2002, section 20.4; the factor 16 for the sums over the rows). A
//! mean is a smooth function of the parameters with `L = sum_j |d estimate
//! / d phi_j| max(|phi_j|, 1)`, recorded by R from its Jacobian, so it
//! differs by `bound L`, and the Hájek sums over `n` persons add `16 n eps`
//! relative. A standard error is the square root of a quadratic form in the
//! gradient and the parameters' influences, each of which moves by the same
//! relative amount, so it gets `4 bound (1 + L)` relative; the reference has
//! a numerical Jacobian, and four times the relative difference between its
//! standard errors at steps `1e-4` and `1e-3` is added, with the rounding of
//! the finest difference of its Jacobian, `JACOBIAN = 4 eps / (1e-4 2^-5)`
//! relative (numDeriv's Richardson steps halve the step five times with `r =
//! 6`).

use epistat_causal::CaseWeights;
use epistat_causal::mediation::{
    MarginalMediation, MediationInput, Regression, WeightingForm, WeightingOptions,
    mediate_weighting,
};
use epistat_core::{Tidy, VarianceKind};
use epistat_linalg::Mat;
use epistat_testkit::load_json;
use serde::Deserialize;

const EPS: f64 = f64::EPSILON;
/// The rounding of the reference's finest Jacobian difference, relative.
const JACOBIAN: f64 = 4.0 * EPS * 32.0 / 1e-4;

#[derive(Deserialize)]
struct Versions {
    r: String,
}

#[derive(Deserialize)]
struct Scenario {
    name: String,
    y: Vec<f64>,
    m: Vec<f64>,
    form: String,
    mreg: String,
    a1: f64,
    a0: f64,
    m_cde: f64,
    weights: Option<Vec<f64>>,
    cluster: Option<Vec<u32>>,
    est: Vec<Option<f64>>,
    se: Vec<Option<f64>>,
    se_alt: Vec<Option<f64>>,
    propensity_coef: Vec<f64>,
    second_coef: Vec<f64>,
    residual_variance: Option<f64>,
    kappa: f64,
    lipschitz: Vec<f64>,
}

#[derive(Deserialize)]
struct Reference {
    versions: Versions,
    x: Vec<f64>,
    g: Vec<f64>,
    a: Vec<f64>,
    scenarios: Vec<Scenario>,
}

fn run(r: &Reference, s: &Scenario) -> MarginalMediation {
    let n = s.y.len();
    let c = Mat::from_fn(n, 2, |i, j| if j == 0 { r.x[i] } else { r.g[i] });
    let input = MediationInput {
        outcome: &s.y,
        exposure: &r.a,
        mediator: &s.m,
        covariates: c.as_ref(),
        covariates_at: None,
        weight: s
            .weights
            .as_deref()
            .map(|w| CaseWeights::new(w).expect("weights")),
        cluster: s.cluster.as_deref(),
    };
    mediate_weighting(
        &input,
        &WeightingOptions {
            form: if s.form == "ratio" {
                WeightingForm::MediatorRatio
            } else {
                WeightingForm::ExposureModels
            },
            mediator_model: if s.mreg == "linear" {
                Regression::Linear
            } else {
                Regression::Logistic
            },
            exposed: s.a1,
            reference: s.a0,
            mediator_level: s.m_cde,
            ..WeightingOptions::default()
        },
    )
    .expect("mediate_weighting")
}

/// The eleven estimates in the order of the reference: the four means, the
/// controlled direct effect, the five effects and the proportion mediated.
fn estimates(fit: &MarginalMediation) -> [Option<epistat_core::Estimate>; 11] {
    let [[y00, y01], [y10, y11]] = fit.nested;
    [
        Some(y11),
        Some(y10),
        Some(y01),
        Some(y00),
        fit.controlled_direct,
        Some(fit.pure_direct),
        Some(fit.total_indirect),
        Some(fit.total_direct),
        Some(fit.pure_indirect),
        Some(fit.total),
        fit.proportion_mediated,
    ]
}

#[test]
fn weighting_matches_the_estimator_written_out() {
    let r: Reference = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/mediation_weighting.json"
    ));
    assert!(r.versions.r.starts_with("R version 4."));
    for s in &r.scenarios {
        let name = &s.name;
        let fit = run(&r, s);
        let n = s.y.len() as f64;
        let p = (s.propensity_coef.len() + s.second_coef.len() + 1) as f64;
        let bound = 16.0 * p * s.kappa * EPS;
        let models = &fit.models;
        for (got, want) in [
            (&models[0].coefficients, &s.propensity_coef),
            (&models[1].coefficients, &s.second_coef),
        ] {
            for (g, w) in got.iter().zip(want) {
                assert!(
                    (g - w).abs() <= bound * w.abs().max(1.0),
                    "{name}: {g} against {w}"
                );
            }
        }
        match (models[1].residual_variance, s.residual_variance) {
            (Some(g), Some(w)) => assert!((g - w).abs() <= bound * w, "{name}: s2"),
            (None, None) => {}
            _ => panic!("{name}: residual variance"),
        }
        for (j, got) in estimates(&fit).iter().enumerate() {
            let Some(want) = s.est[j] else {
                assert!(got.is_none(), "{name} {j}: given where R has none");
                continue;
            };
            let got = got.expect("estimate");
            let l = s.lipschitz[j];
            let tolerance = bound * l.max(1.0) + 16.0 * n * EPS * want.abs().max(1.0);
            assert!(
                (got.estimate - want).abs() <= tolerance,
                "{name} {j}: {} against {want}, tolerance {tolerance}",
                got.estimate
            );
            let (se, alt) = (s.se[j].expect("se"), s.se_alt[j].expect("se"));
            let tolerance = 4.0 * bound * (1.0 + l) + 4.0 * (se - alt).abs() / se + JACOBIAN;
            let g = got.se.expect("se");
            assert!(
                (g - se).abs() <= tolerance * se,
                "{name} se {j}: {g} against {se}, tolerance {tolerance}"
            );
        }
        // The table's rows are the means, the controlled direct effect when
        // there is one, and the effects, with the estimates' errors.
        let table = fit.tidy().expect("table");
        assert_eq!(table.variance(), VarianceKind::Robust);
        let rows: Vec<_> = estimates(&fit)[..10].iter().flatten().copied().collect();
        assert_eq!(table.terms().len(), rows.len(), "{name}: table");
        for (term, e) in table.terms().iter().zip(&rows) {
            let t = term.estimate.expect("estimate");
            assert_eq!(t.estimate.to_bits(), e.estimate.to_bits(), "{name}: table");
            assert_eq!(t.se, e.se, "{name}: table se");
        }
    }
}
