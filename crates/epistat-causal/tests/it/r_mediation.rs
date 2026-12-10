//! Regression-based mediation checked against R 4.6: `regmedint` for the
//! estimates and their delta-method standard errors and covariance, the robust
//! variance written out with `sandwich::estfun` and `bread` and the gradient of
//! `regmedint`'s own effect functions by `numDeriv`, and a bootstrap of
//! `regmedint`. See `data/mediation.R` for the construction.
//!
//! # The tolerances
//!
//! The models are fitted by IRLS from R's start with R's stopping rule, so a
//! coefficient differs by `16 p kappa eps` relative to `max(|phi|, 1)`, with
//! `kappa` the larger 2-norm condition of the two information matrices and
//! `p` the number of parameters (Higham 2002, section 20.4; the factor 16 for
//! the sums over `n` rows). An effect is a smooth function of the parameters
//! with `L = sum_j |d effect / d phi_j| max(|phi_j|, 1)`, recorded by R, so it
//! differs by at most `bound L`. A standard error is the square root of a
//! quadratic form in the gradient and the parameters' covariance, each of
//! which moves by the same relative amount, so it gets `4 bound (1 + L)`
//! relative. The robust reference has a numerical Jacobian; four times the
//! largest relative difference between its steps `1e-4` and `1e-3` is added.
//! The bootstrap standard errors of both sides, `B = 2000` each, are compared
//! within four Monte Carlo errors of their difference, `4 sqrt(2) se /
//! sqrt(2 (B - 1))`.

use epistat_causal::engine::MediationInput;
use epistat_causal::mediation::{
    ExposureLevels, MediateRegression, Mediation, MediationModels, MediationVariance, Regression,
};
use epistat_causal::{Bootstrap, CaseWeights, Seed};
use epistat_core::{Tidy, VarianceKind};
use epistat_kernels::math;
use epistat_linalg::Mat;
use epistat_testkit::load_json;
use serde::Deserialize;

const EPS: f64 = f64::EPSILON;

#[derive(Deserialize)]
struct Versions {
    r: String,
    regmedint: String,
}

#[derive(Deserialize)]
struct Scenario {
    name: String,
    y: Vec<f64>,
    a: Vec<f64>,
    m: Vec<f64>,
    mreg: String,
    yreg: String,
    interaction: bool,
    a0: f64,
    a1: f64,
    m_cde: f64,
    weights: Option<Vec<f64>>,
    cluster: Option<Vec<u32>>,
    est: Option<Vec<f64>>,
    se: Option<Vec<f64>>,
    mreg_coef: Option<Vec<f64>>,
    yreg_coef: Option<Vec<f64>>,
    kappa: f64,
    lipschitz: Vec<f64>,
    robust_est: Vec<f64>,
    robust_vcov: Vec<Vec<f64>>,
    robust_vcov_alt: Vec<Vec<f64>>,
    boot_b: Option<usize>,
    boot_se: Option<Vec<f64>>,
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

fn run(r: &Reference, s: &Scenario, variance: MediationVariance) -> Mediation {
    let n = s.y.len();
    let c = Mat::from_fn(n, 2, |i, j| if j == 0 { r.x[i] } else { r.g[i] });
    let input = MediationInput {
        outcome: &s.y,
        exposure: &s.a,
        mediator: &s.m,
        covariates: c.as_ref(),
        covariates_at: None,
        weight: s
            .weights
            .as_deref()
            .map(|w| CaseWeights::new(w).expect("weights")),
        cluster: s.cluster.as_deref(),
    };
    MediateRegression::new(
        MediationModels {
            mediator: model(&s.mreg),
            outcome: model(&s.yreg),
        },
        ExposureLevels {
            exposed: s.a1,
            reference: s.a0,
        },
    )
    .interaction(s.interaction)
    .mediator_level(s.m_cde)
    .variance(variance)
    .fit_data(&input)
    .expect("mediate_regression")
}

/// The seven estimates on the outcome model's scale, `pm` last, NaN when it is
/// undefined.
fn effects(fit: &Mediation) -> [f64; 7] {
    let log = fit.scale().is_log();
    let value = |e: &epistat_core::Estimate| {
        if log {
            math::ln(e.estimate)
        } else {
            e.estimate
        }
    };
    [
        value(fit.controlled_direct()),
        value(fit.pure_direct()),
        value(fit.total_indirect()),
        value(fit.total_direct()),
        value(fit.pure_indirect()),
        value(fit.total()),
        fit.proportion_mediated().map_or(f64::NAN, |e| e.estimate),
    ]
}

fn ses(fit: &Mediation) -> [Option<f64>; 7] {
    [
        fit.controlled_direct().se,
        fit.pure_direct().se,
        fit.total_indirect().se,
        fit.total_direct().se,
        fit.pure_indirect().se,
        fit.total().se,
        fit.proportion_mediated().and_then(|e| e.se),
    ]
}

fn parameters(s: &Scenario) -> f64 {
    (4 + 5 + usize::from(s.interaction) + 1) as f64
}

#[test]
fn delta_method_matches_regmedint() {
    let r: Reference = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/mediation.json"
    ));
    assert!(r.versions.r.starts_with("R version 4."));
    assert!(r.versions.regmedint.starts_with("1."));
    for s in r.scenarios.iter().filter(|s| s.est.is_some()) {
        let name = &s.name;
        let fit = run(&r, s, MediationVariance::ModelBased);
        let bound = 16.0 * parameters(s) * s.kappa * EPS;
        for (got, want) in [
            (fit.mediator_coefficients(), s.mreg_coef.as_ref().unwrap()),
            (fit.outcome_coefficients(), s.yreg_coef.as_ref().unwrap()),
        ] {
            for (g, w) in got.iter().zip(want) {
                assert!(
                    (g - w).abs() <= bound * w.abs().max(1.0),
                    "{name}: {g} against {w}"
                );
            }
        }
        let (est, se) = (s.est.as_ref().unwrap(), s.se.as_ref().unwrap());
        let got = effects(&fit);
        let got_se = ses(&fit);
        for j in 0..7 {
            let l = s.lipschitz[j];
            if j == 6 && got[6].is_nan() {
                // The direct and indirect effects have opposite signs.
                assert!(est[1] * est[2] < 0.0, "{name}: pm");
                continue;
            }
            assert!(
                (got[j] - est[j]).abs() <= bound * l.max(1.0),
                "{name} {j}: {} against {}, tolerance {}",
                got[j],
                est[j],
                bound * l
            );
            let g = got_se[j].expect("se");
            let tolerance = 4.0 * bound * (1.0 + l);
            assert!(
                (g - se[j]).abs() <= tolerance * se[j],
                "{name} se {j}: {g} against {}, tolerance {tolerance}",
                se[j]
            );
        }
        // The table's standard errors are those of the estimates.
        let table = fit.tidy().expect("table");
        assert_eq!(table.variance(), VarianceKind::ModelBased);
        for (j, term) in table.terms().iter().enumerate() {
            assert_eq!(
                term.estimate.and_then(|e| e.se),
                got_se[j],
                "{name} table {j}"
            );
        }
    }
}

#[test]
fn robust_variance_matches_the_sandwich_written_out() {
    let r: Reference = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/mediation.json"
    ));
    for s in &r.scenarios {
        let name = &s.name;
        let fit = run(&r, s, MediationVariance::Robust);
        let bound = 16.0 * parameters(s) * s.kappa * EPS;
        let fd = s
            .robust_vcov
            .iter()
            .zip(&s.robust_vcov_alt)
            .flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| (x - y).abs()))
            .fold(0.0_f64, f64::max)
            / s.robust_vcov
                .iter()
                .flatten()
                .fold(0.0_f64, |a, b| a.max(b.abs()));
        let got = effects(&fit);
        let got_se = ses(&fit);
        for j in 0..7 {
            if got[j].is_nan() {
                assert!(s.robust_est[1] * s.robust_est[2] < 0.0, "{name}: pm");
                continue;
            }
            let l = s.lipschitz[j];
            assert!(
                (got[j] - s.robust_est[j]).abs() <= bound * l.max(1.0),
                "{name} {j}: {} against {}",
                got[j],
                s.robust_est[j]
            );
            let want = s.robust_vcov[j][j].sqrt();
            let tolerance = 4.0 * bound * (1.0 + l) + 4.0 * fd;
            let g = got_se[j].expect("se");
            assert!(
                (g - want).abs() <= tolerance * want,
                "{name} robust se {j}: {g} against {want}, tolerance {tolerance}"
            );
        }
    }
}

#[test]
fn bootstrap_agrees_with_regmedint_refits() {
    let r: Reference = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/mediation.json"
    ));
    let s = r
        .scenarios
        .iter()
        .find(|s| s.boot_se.is_some())
        .expect("a bootstrapped scenario");
    let b = s.boot_b.unwrap();
    let fit = run(
        &r,
        s,
        MediationVariance::Bootstrap(Bootstrap::new(b, Seed(20_261_205))),
    );
    assert_eq!(fit.failed_replicates(), 0);
    let got = ses(&fit);
    for (j, &want) in s.boot_se.as_ref().unwrap().iter().enumerate() {
        let g = got[j].expect("se");
        let mc = 2.0_f64.sqrt() * want / (2.0 * (b as f64 - 1.0)).sqrt();
        assert!(
            (g - want).abs() <= 4.0 * mc,
            "bootstrap se {j}: {g} against {want}, Monte Carlo error {mc}"
        );
    }
    assert_eq!(fit.tidy().unwrap().variance(), VarianceKind::Replicate);
}
