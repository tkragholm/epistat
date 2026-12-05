//! G-computation checked against R 4.6: `stdReg::stdGlm` with the outcome
//! model `glm(y ~ a * x1 + x2)`, over everyone, the treated and the
//! controls, clustered and with case weights, and
//! `riskRegression::ate(estimator = "GFORMULA")` for a binary outcome. See
//! `data/gcomputation.R`.
//!
//! # The tolerances
//!
//! The glm fits run IRLS from the same start with the same stopping rule as
//! R's, so a coefficient differs by `bound = 8 kappa eps` relative to
//! `max(|beta|, 1)`, with `kappa` the condition number of the information on
//! scaled columns, as in `r_aipw.rs`. A mean is a smooth function of the
//! coefficients with the Lipschitz constant `L` that R records, so it differs by
//! at most `bound L`, and the sums over `n` persons add `16 n eps max(|theta|,
//! 1)`. A standard error moves with the influences, each of which moves by the
//! same relative amount as the means: a Cauchy-Schwarz bound for the sum of
//! `n` squares with an error in one factor gives `bound L sqrt(n) / se`
//! relative, and the rounding of the sums `16 n eps`.
//!
//! The scores of the crate, like `sandwich::estfun` and `riskRegression`, take
//! the working weights of the fit's last iteration; `stdGlm` takes the response
//! residuals, which are those weights at the estimate. Every score differs by at
//! most the largest relative difference between the two, which R records, and
//! so does the standard error. Both sides fit to the root (R to
//! `glm.control(epsilon = 1e-14)`), where that difference is about `1e-8`; at
//! R's default rule it is about `1e-5`.
//!
//! # The variance rule
//!
//! `stdGlm` takes the sample covariance of the stacked estimating functions,
//! with the divisor `n - 1`, and with clusters that of the cluster sums times
//! `G / n^2`. The crate's rule has the divisor `n` without clusters, so the
//! reference's variances are multiplied by `(n - 1) / n` there. With clusters
//! the two agree when the clusters are of one size, as the 60 clusters of 5
//! here are. `ate` gives `sqrt(sum IF^2)`, the crate's rule without clusters.

use crate::point_data;

use epistat_causal::CaseWeights;
use epistat_causal::Estimand;
use epistat_causal::gcomputation::{
    Gcomputation, GcomputationInput, GcomputationOptions, gcomputation_glm,
};
use epistat_glm::Family;
use epistat_testkit::load_json;
use serde::Deserialize;

const EPS: f64 = f64::EPSILON;

#[derive(Deserialize)]
struct Versions {
    r: String,
    #[serde(rename = "stdReg")]
    std_reg: String,
    #[serde(rename = "riskRegression")]
    risk_regression: String,
}

#[derive(Deserialize)]
pub struct Summary {
    pub mean1: f64,
    pub mean0: f64,
    pub diff: f64,
    pub ratio: f64,
    pub se_mean1: f64,
    pub se_mean0: f64,
    pub se_diff: f64,
    pub se_ratio: f64,
}

#[derive(Deserialize)]
struct Scenario {
    name: String,
    outcome: String,
    target: String,
    weighted: bool,
    clustered: bool,
    coefficients: Vec<f64>,
    stdglm: Summary,
    lipschitz: Vec<f64>,
    kappa: f64,
    weight_shift: f64,
}

#[derive(Deserialize)]
struct Reference {
    versions: Versions,
    scenarios: Vec<Scenario>,
    riskregression: Summary,
}

fn load() -> Reference {
    let r: Reference = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/gcomputation.json"
    ));
    assert!(r.versions.r.starts_with("R version 4.6"));
    assert_eq!(r.versions.std_reg, "3.4.2");
    assert_eq!(r.versions.risk_regression, "2026.3.11");
    r
}

pub fn target(name: &str) -> Estimand {
    match name {
        "ATE" => Estimand::Ate,
        "ATT" => Estimand::Att,
        "ATC" => Estimand::Atc,
        "ATO" => Estimand::Ato,
        other => panic!("target {other}"),
    }
}

pub fn family(name: &str) -> Family {
    match name {
        "binary" => Family::Binomial,
        "gaussian" => Family::Gaussian,
        "poisson" => Family::Poisson,
        other => panic!("family {other}"),
    }
}

/// The deviation of `got` from `want` in units of the tolerances: `point`
/// for the two means, `se_tol(k, se)` for the standard error `k` (mean 1,
/// mean 0, difference, ratio) of the reference's value `se`.
pub fn compare(
    name: &str,
    got: &epistat_causal::Contrast,
    want: &Summary,
    point: [f64; 2],
    se_tol: impl Fn(usize, f64) -> f64,
) -> f64 {
    let mut worst = 0.0f64;
    let mut check = |what: &str, g: f64, w: f64, tol: f64| {
        let d = (g - w).abs() / tol;
        assert!(
            d <= 1.0,
            "{name} {what}: {g} against {w} (tolerance {tol:e})"
        );
        worst = worst.max(d);
    };
    let [t1, t0] = point;
    check("mean1", got.mean1.estimate, want.mean1, t1);
    check("mean0", got.mean0.estimate, want.mean0, t0);
    check("difference", got.difference.estimate, want.diff, t1 + t0);
    let r = got.ratio.unwrap();
    check(
        "ratio",
        r.estimate,
        want.ratio,
        (t1 + want.ratio.abs() * t0) / want.mean0.abs(),
    );
    for (k, (what, g, w)) in [
        ("se mean1", got.mean1.se.unwrap(), want.se_mean1),
        ("se mean0", got.mean0.se.unwrap(), want.se_mean0),
        ("se difference", got.difference.se.unwrap(), want.se_diff),
        ("se ratio", r.se.unwrap(), want.se_ratio),
    ]
    .into_iter()
    .enumerate()
    {
        check(what, g, w, se_tol(k, w));
    }
    worst
}

fn run(d: &point_data::Data, s: &Scenario) -> Gcomputation {
    let (x1, x0) = (d.interaction_design(1.0), d.interaction_design(0.0));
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
    gcomputation_glm(
        &input,
        family(&s.outcome),
        &GcomputationOptions {
            estimand: target(&s.target),
            ..GcomputationOptions::default()
        },
    )
    .unwrap()
}

#[test]
fn gcomputation_matches_stdglm() {
    let reference = load();
    let d = point_data::load();
    let n = d.n as f64;
    for s in &reference.scenarios {
        let got = run(&d, s);
        let bound = 8.0 * s.kappa * EPS;
        for (j, (&g, &w)) in got.coefficients.iter().zip(&s.coefficients).enumerate() {
            assert!(
                (g - w).abs() <= bound * w.abs().max(1.0),
                "{} coefficient {j}: {g} against {w}",
                s.name
            );
        }
        let want = &s.stdglm;
        let theta = [want.mean1, want.mean0];
        let point =
            [0, 1].map(|m| bound * s.lipschitz[m] + 16.0 * n * EPS * theta[m].abs().max(1.0));
        // stdGlm's divisor n - 1 without clusters, see the module documentation.
        let factor = if s.clustered {
            1.0
        } else {
            ((n - 1.0) / n).sqrt()
        };
        let converted = Summary {
            se_mean1: want.se_mean1 * factor,
            se_mean0: want.se_mean0 * factor,
            se_diff: want.se_diff * factor,
            se_ratio: want.se_ratio * factor,
            ..*want
        };
        let lipschitz: f64 = s.lipschitz.iter().sum();
        let worst = compare(&s.name, &got.contrast, &converted, point, |_, se| {
            se * (bound * lipschitz * n.sqrt() / se.max(1e-3) + 16.0 * n * EPS + s.weight_shift)
        });
        println!("{}: worst deviation in tolerances {worst:.3e}", s.name);
    }
}

#[test]
fn gcomputation_matches_riskregression_ate() {
    let reference = load();
    let d = point_data::load();
    let n = d.n as f64;
    let s = reference
        .scenarios
        .iter()
        .find(|s| s.name == "binary_ate")
        .unwrap();
    let got = run(&d, s);
    let bound = 8.0 * s.kappa * EPS;
    let want = &reference.riskregression;
    let theta = [want.mean1, want.mean0];
    let point = [0, 1].map(|m| bound * s.lipschitz[m] + 16.0 * n * EPS * theta[m].abs().max(1.0));
    let lipschitz: f64 = s.lipschitz.iter().sum();
    let worst = compare("ate", &got.contrast, want, point, |_, se| {
        se * (bound * lipschitz * n.sqrt() / se.max(1e-3) + 16.0 * n * EPS)
    });
    println!("riskRegression::ate: worst deviation in tolerances {worst:.3e}");
}
