//! Inverse probability of treatment weighting checked against R 4.6:
//! `WeightIt::weightit(method = "glm")` and `lm_weightit(y ~ 0 + factor(a))`,
//! for the ATE, ATT, ATC and ATO weights, with the M-estimation covariance
//! (`vcov = "asympt"`) and with the weights taken as known (`vcov = "HC0"`),
//! with case weights and clusters. `PSweight` gives `WeightIt`'s numbers for
//! the ATE, ATT and overlap weights, which `data/ipw.R` checks.
//!
//! # The tolerances
//!
//! The propensity model is fitted to its root on both sides, so a coefficient
//! differs by `bound = 8 kappa eps` relative to `max(|gamma|, 1)`, with `kappa`
//! the condition number of the information on scaled columns. The means are
//! smooth in the coefficients with the Lipschitz constants `L` that R records
//! (numDeriv), so they differ by `bound L` and the rounding of the sums, `16 n
//! eps max(|theta|, 1)`. A standard error differs by the Cauchy-Schwarz bound
//! `bound L sqrt(n) / se` relative, the rounding of the sums, and, for the
//! estimated variance, the largest relative difference between the propensity
//! model's working weights at its last iteration, which the crate's influence
//! functions take, and at the estimate, which `WeightIt` takes. `WeightIt` forms
//! the derivative of the outcome model's scores with respect to the propensity
//! model's coefficients by central differences with the step `h = 1e-8`, whose
//! rounding error is `eps / h` relative to the scores, so the estimated
//! variance's standard errors carry that term too.
//!
//! # The variance rule
//!
//! `WeightIt`'s M-estimation and `HC0` covariances have the `n` divisor, and
//! with clusters the factor `G / (G - 1)`, the crate's rule.

use crate::point_data;
use crate::r_gcomputation::{Summary, compare, target};

use epistat_causal::CaseWeights;
use epistat_causal::balancing::WeightVariance;
use epistat_causal::engine::IpwInput;
use epistat_causal::ipw::Ipw;
use epistat_glm::engine::GlmData;
use epistat_linalg::Mat;
use epistat_testkit::load_json;
use serde::Deserialize;

const EPS: f64 = f64::EPSILON;
/// The step of `WeightIt`'s central differences.
const STEP: f64 = 1e-8;

#[derive(Deserialize)]
struct Versions {
    r: String,
    #[serde(rename = "WeightIt")]
    weightit: String,
    #[serde(rename = "PSweight")]
    psweight: String,
}

#[derive(Deserialize)]
struct Scenario {
    name: String,
    outcome: String,
    target: String,
    weighted: bool,
    clustered: bool,
    coefficients: Vec<f64>,
    estimated: Summary,
    fixed: Summary,
    lipschitz: Vec<f64>,
    kappa: f64,
    weight_shift: f64,
}

#[derive(Deserialize)]
struct Reference {
    versions: Versions,
    scenarios: Vec<Scenario>,
}

#[test]
fn hajek_means_match_weightit() {
    let r: Reference = load_json(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/ipw.json"));
    assert!(r.versions.r.starts_with("R version 4.6"));
    assert_eq!(r.versions.weightit, "2.1.0");
    assert_eq!(r.versions.psweight, "2.1.2");
    let d = point_data::load();
    let n = d.n as f64;
    let z = Mat::from_fn(d.n, 3, |i, j| [1.0, d.x1[i], d.x2[i]][j]);
    for s in &r.scenarios {
        let treatment: Vec<f64> = d
            .treatment
            .iter()
            .map(|&a| f64::from(u8::from(a)))
            .collect();
        let mut builder = GlmData::builder(z.as_ref(), &treatment);
        if s.weighted {
            builder = builder.weights(CaseWeights::new(&d.weight).expect("weights"));
        }
        let propensity = builder.build().unwrap();
        let fit = |variance| {
            Ipw::new(target(&s.target))
                .variance(variance)
                .fit_data(&IpwInput {
                    propensity: &propensity,
                    outcome: d.outcome(&s.outcome),
                    cluster: s.clustered.then_some(d.cluster.as_slice()),
                })
                .unwrap()
        };
        let bound = 8.0 * s.kappa * EPS;
        let coefficients = fit(WeightVariance::Estimated);
        let coefficients = coefficients.propensity_model().model().estimates();
        for (j, (g, &want)) in coefficients.iter().zip(&s.coefficients).enumerate() {
            let g = g.expect("coefficient");
            assert!(
                (g - want).abs() <= bound * want.abs().max(1.0),
                "{} coefficient {j}: {g} against {want}",
                s.name
            );
        }
        let theta = [s.estimated.mean1, s.estimated.mean0];
        let point =
            [0, 1].map(|m| bound * s.lipschitz[m] + 16.0 * n * EPS * theta[m].abs().max(1.0));
        let lipschitz: f64 = s.lipschitz.iter().sum();
        for (variance, want, shift) in [
            (
                WeightVariance::Estimated,
                &s.estimated,
                s.weight_shift + EPS / STEP,
            ),
            (WeightVariance::Fixed, &s.fixed, 0.0),
        ] {
            let got = fit(variance);
            let worst = compare(&s.name, got.contrast(), want, point, |_, se| {
                se * (bound * lipschitz * n.sqrt() / se.max(1e-3) + 16.0 * n * EPS + shift)
            });
            println!(
                "{} {variance:?}: worst deviation in tolerances {worst:.3e}",
                s.name
            );
        }
    }
}
