//! The targeted estimator of the risk by a time with censoring checked against
//! the estimator written out by hand in R 4.6.2, on R's glm predictions of the
//! event and censoring hazards and of the propensity. See
//! `data/tmle_survival.R`.
//!
//! # The tolerances
//!
//! The two sides get the same predictions and take the same number of targeting
//! rounds, which the test checks. They differ by the rounding of the sums and
//! products, `16 (n K) eps max(|v|, 1)` for `K` intervals, and by the
//! fluctuation coefficients, which come from logistic fits that run IRLS from
//! the same start with the same stopping rule as R's: a coefficient differs by
//! `8 eps` relative to `max(|e|, 1)` (one column, so the scaled information has
//! condition number 1), and R records `L = sum_j |dv / de_j| max(|e_j|, 1)` for
//! every reported number `v`. Later rounds take their clever covariate from the
//! earlier ones, which `L` includes.
//!
//! The R estimator's variances are the sums of squares of the dfbeta
//! influences, `survtmle`'s rule, and with clusters `G / (G - 1)` times those
//! of the cluster sums. That is the estimator's rule (`NoSmallSample` without
//! clusters, `SmallSample` with them) but for the centring. The influence
//! function has the mean of the targeting score, so the reference's standard
//! errors are converted by the centring ratio of `rule::conversion` (see there
//! for the derivation). Its stopping rule uses the uncentred standard error,
//! which differs from the estimator's by less than the margin of either rule,
//! as the equal number of rounds shows.

use epistat_causal::engine::SurvivalInput;
use epistat_causal::tmle::survival::TmleSurvival;
use epistat_causal::{CaseWeights, OpenProbability, PropensityRule};
use epistat_linalg::Mat;
use epistat_testkit::load_json;
use serde::Deserialize;

use crate::rule;
use epistat_kernels::math;

const EPS: f64 = f64::EPSILON;

#[derive(Deserialize)]
struct Versions {
    r: String,
}

#[derive(Deserialize)]
struct Scenario {
    name: String,
    horizon: usize,
    bound: f64,
    weighted: bool,
    weights: Vec<f64>,
    cluster: Option<Vec<u32>>,
    hazard1: Vec<Vec<f64>>,
    hazard0: Vec<Vec<f64>>,
    censoring1: Vec<Vec<f64>>,
    censoring0: Vec<Vec<f64>>,
    propensity: Vec<f64>,
    numbers: Vec<f64>,
    iterations: Vec<usize>,
    epsilon1: Vec<f64>,
    epsilon0: Vec<f64>,
    scores: Vec<f64>,
    one_step: Vec<f64>,
    lipschitz: Vec<f64>,
}

#[derive(Deserialize)]
struct Reference {
    versions: Versions,
    time: Vec<usize>,
    event: Vec<bool>,
    treatment: Vec<u8>,
    scenarios: Vec<Scenario>,
}

fn matrix(rows: &[Vec<f64>]) -> Mat<f64> {
    Mat::from_fn(rows.len(), rows[0].len(), |i, j| rows[i][j])
}

#[test]
fn matches_the_hand_written_estimator() {
    let r: Reference = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/tmle_survival.json"
    ));
    assert!(r.versions.r.starts_with("R version 4.6"));
    let treatment: Vec<bool> = r.treatment.iter().map(|&a| a == 1).collect();
    let n = treatment.len();
    for s in &r.scenarios {
        let (h1, h0) = (matrix(&s.hazard1), matrix(&s.hazard0));
        let (c1, c0) = (matrix(&s.censoring1), matrix(&s.censoring0));
        let input = SurvivalInput {
            time: &r.time,
            event: &r.event,
            treatment: &treatment,
            hazard1: h1.as_ref(),
            hazard0: h0.as_ref(),
            censoring1: c1.as_ref(),
            censoring0: c0.as_ref(),
            propensity: &s.propensity,
            weight: s
                .weighted
                .then(|| CaseWeights::new(&s.weights).expect("weights")),
            cluster: s.cluster.as_deref(),
        };
        let rule = if s.bound > 0.0 {
            PropensityRule::truncate_symmetric(OpenProbability::new(s.bound).unwrap())
        } else {
            PropensityRule::None
        };
        let got = TmleSurvival::new(s.horizon)
            .propensity_rule(rule)
            .fit_predictions(&input)
            .unwrap();
        let contrast = got.contrast();
        assert_eq!(got.iterations().to_vec(), s.iterations, "{}", s.name);
        let ratio = contrast.ratio.unwrap();
        let values = [
            contrast.mean1.estimate,
            contrast.mean0.estimate,
            contrast.difference.estimate,
            ratio.estimate,
            contrast.mean1.se.unwrap(),
            contrast.mean0.se.unwrap(),
            contrast.difference.se.unwrap(),
            ratio.se.unwrap(),
        ];
        let labels = [
            "risk1",
            "risk0",
            "difference",
            "ratio",
            "se risk1",
            "se risk0",
            "se difference",
            "se ratio",
        ];
        let cells = (n * s.horizon) as f64;
        let mut worst = 0.0f64;
        let combinations = rule::combinations(contrast.mean0.estimate, ratio.estimate);
        for (k, (label, v)) in labels.iter().zip(values).enumerate() {
            let want = if k < 4 {
                s.numbers[k]
            } else {
                let r =
                    rule::conversion(got.influence(), combinations[k - 4], s.cluster.as_deref());
                s.numbers[k] * r.sqrt()
            };
            let tol = 8.0 * EPS * s.lipschitz[k] + 16.0 * cells * EPS * want.abs().max(1.0);
            let d = (v - want).abs() / tol;
            assert!(
                d <= 1.0,
                "{} {label}: {v} against {want} (tolerance {tol:e})",
                s.name
            );
            worst = worst.max(d);
        }
        for (got, want) in got.epsilon().iter().zip([&s.epsilon1, &s.epsilon0]) {
            for (g, w) in got.iter().zip(want) {
                let tol = 16.0 * cells * EPS * w.abs().max(1.0);
                let d = (g - w).abs() / tol;
                assert!(d <= 1.0, "{} epsilon: {g} against {w}", s.name);
                worst = worst.max(d);
            }
        }
        // Targeting stopped by its rule, at the mean R found.
        let stop = (n as f64).sqrt() * math::ln(n as f64);
        for ((g, w), se) in got
            .score()
            .iter()
            .zip(&s.scores)
            .zip([contrast.mean1.se.unwrap(), contrast.mean0.se.unwrap()])
        {
            assert!(g.abs() <= se / stop, "{}: score {g}", s.name);
            let tol = 8.0 * EPS * s.lipschitz[2] + 16.0 * cells * EPS;
            assert!((g - w).abs() <= tol, "{}: score {g} against {w}", s.name);
        }
        // The targeted risks differ from the one-step (augmented) estimates on the
        // same predictions by a term of second order, here below a tenth of the
        // standard error.
        for (g, w) in [contrast.mean1.estimate, contrast.mean0.estimate]
            .iter()
            .zip(&s.one_step)
        {
            assert!(
                (g - w).abs() < 0.1 * contrast.difference.se.unwrap(),
                "{}",
                s.name
            );
        }
        println!("{}: worst deviation in tolerances {worst:.3e}", s.name);
    }
}
