//! Interventional effects checked against g-computation and its stacked
//! sandwich written out in R 4.6: every combination of a binary and a
//! normal confounder, mediator and outcome that needs a sum or an integral,
//! case weights with clusters and no interaction, and a continuous exposure.
//! See `data/mediation_interventional.R`.
//!
//! # The tolerances
//!
//! Both sides fit the models to the root of their score equations, so a
//! coefficient differs by `bound = 16 p kappa eps` relative to `max(|phi|,
//! 1)`, with `kappa` the largest condition number of the information
//! matrices and `p` the number of parameters, and a mean by `bound L`, with
//! `L = sum_j |d estimate / d phi_j| max(|phi_j|, 1)` recorded by R; the sums
//! over `n` persons and `K` nodes add `16 (n + K) eps` relative. R
//! integrates by the product rule over every variable without the shortcuts
//! through a variable's mean, which differ from the crate's by rounding only,
//! as a Gauss-Hermite rule is exact for a linear function. A standard error
//! gets `4 bound (1 + L)` relative, and four times the relative difference
//! between the reference's standard errors at Jacobian steps `1e-4` and
//! `1e-3`, and the rounding of the finest difference of its Jacobian,
//! `JACOBIAN = 4 eps / (1e-4 2^-5)` relative (numDeriv's Richardson steps
//! halve the step five times with `r = 6`).

use epistat_causal::CaseWeights;
use epistat_causal::mediation::{
    InterventionalInput, InterventionalOptions, MarginalMediation, Regression,
    mediate_interventional,
};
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
    a: Vec<f64>,
    l: Vec<f64>,
    m: Vec<f64>,
    y: Vec<f64>,
    lreg: String,
    mreg: String,
    yreg: String,
    interaction: bool,
    a1: f64,
    a0: f64,
    m_cde: f64,
    weights: Option<Vec<f64>>,
    cluster: Option<Vec<u32>>,
    est: Vec<f64>,
    se: Vec<f64>,
    se_alt: Vec<f64>,
    confounder_coef: Vec<f64>,
    mediator_coef: Vec<f64>,
    outcome_coef: Vec<f64>,
    kappa: f64,
    lipschitz: Vec<f64>,
    quadrature: f64,
}

#[derive(Deserialize)]
struct Reference {
    versions: Versions,
    x: Vec<f64>,
    g: Vec<f64>,
    scenarios: Vec<Scenario>,
}

fn model(name: &str) -> Regression {
    if name == "linear" {
        Regression::Linear
    } else {
        Regression::Logistic
    }
}

fn run(r: &Reference, s: &Scenario) -> MarginalMediation {
    let n = s.y.len();
    let c = Mat::from_fn(n, 2, |i, j| if j == 0 { r.x[i] } else { r.g[i] });
    let input = InterventionalInput {
        outcome: &s.y,
        exposure: &s.a,
        mediator: &s.m,
        confounder: &s.l,
        covariates: c.as_ref(),
        weight: s
            .weights
            .as_deref()
            .map(|w| CaseWeights::new(w).expect("weights")),
        cluster: s.cluster.as_deref(),
    };
    mediate_interventional(
        &input,
        &InterventionalOptions {
            confounder_model: model(&s.lreg),
            mediator_model: model(&s.mreg),
            outcome_model: model(&s.yreg),
            interaction: s.interaction,
            exposed: s.a1,
            reference: s.a0,
            mediator_level: s.m_cde,
            ..InterventionalOptions::default()
        },
    )
    .expect("mediate_interventional")
}

/// The eleven estimates in the order of the reference, the proportion
/// mediated `None` where the direct and indirect effects have opposite
/// signs.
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
fn interventional_effects_match_g_computation_written_out() {
    let r: Reference = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/mediation_interventional.json"
    ));
    assert!(r.versions.r.starts_with("R version 4."));
    for s in &r.scenarios {
        let name = &s.name;
        // The rule of 32 nodes is within 1e-12 of that of 60.
        assert!(s.quadrature <= 1e-12, "{name}: quadrature {}", s.quadrature);
        let fit = run(&r, s);
        let n = s.y.len() as f64;
        let p = (s.confounder_coef.len() + s.mediator_coef.len() + s.outcome_coef.len() + 3) as f64;
        let bound = 16.0 * p * s.kappa * EPS;
        for (got, want) in
            fit.models
                .iter()
                .zip([&s.confounder_coef, &s.mediator_coef, &s.outcome_coef])
        {
            for (g, w) in got.coefficients.iter().zip(want) {
                assert!(
                    (g - w).abs() <= bound * w.abs().max(1.0),
                    "{name}: {g} against {w}"
                );
            }
        }
        for (j, got) in estimates(&fit).iter().enumerate() {
            let want = s.est[j];
            let Some(got) = got else {
                assert!(j == 10 && s.est[5] * s.est[6] < 0.0, "{name} {j}: missing");
                continue;
            };
            let l = s.lipschitz[j];
            let tolerance = bound * l.max(1.0) + 16.0 * (n + 32.0) * EPS * want.abs().max(1.0);
            assert!(
                (got.estimate - want).abs() <= tolerance,
                "{name} {j}: {} against {want}, tolerance {tolerance}",
                got.estimate
            );
            let (se, alt) = (s.se[j], s.se_alt[j]);
            let tolerance = 4.0 * bound * (1.0 + l) + 4.0 * (se - alt).abs() / se + JACOBIAN;
            let g = got.se.expect("se");
            assert!(
                (g - se).abs() <= tolerance * se,
                "{name} se {j}: {g} against {se}, tolerance {tolerance}"
            );
        }
    }
}
