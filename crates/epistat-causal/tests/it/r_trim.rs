//! Trimming by the propensity in the augmented estimator, checked against R
//! 4.6: `PSweight::PStrim` for the persons kept and
//! `riskRegression::ate(estimator = "AIPTW")` on them, for the binary outcome
//! and the ATE. See `data/trim.R`.
//!
//! # The tolerances
//!
//! `aipw_glm` selects the persons by the propensity model fitted to everyone
//! and refits the three models to those kept, as the reference does, with R's
//! stopping rule. As in `r_aipw.rs`, a mean differs by `bound L + 16 n eps
//! max(|theta|, 1)`, with `bound = 8 kappa eps`, `kappa` the largest
//! condition number of the three information matrices and `L` the Lipschitz
//! constants of the means, both recorded by R, and `n` the persons kept. A
//! standard error moves by `bound L sqrt(n) / se` relative with `L` summed
//! over the means (a Cauchy-Schwarz bound), and `16 n eps` for the sums. The
//! scores of the crate take the working weights of each fit's last iteration;
//! the reference's differ from those by at most the largest relative
//! difference between the weights of the last iteration and those at the
//! estimate, which R records, and so does the standard error.
//!
//! The core takes R's predictions, so it differs by the rounding of the sums,
//! `64 n eps` relative, as in `r_aipw.rs`. It trims by the propensities
//! given, which after the refit are not all within the bounds that selected
//! the persons, so it gets the smallest and largest of them as its bounds,
//! with the persons removed given a propensity below.
//!
//! `ate` gives `sqrt(sum IF^2)`, the estimator's rule without clusters.

use epistat_causal::aipw::{Aipw, AipwFit};
use epistat_causal::engine::{AipwInput, ArmPredictions, GlmInput};
use epistat_causal::{Estimand, PropensityRule};
use epistat_core::OpenProbability;
use epistat_glm::Family;
use epistat_linalg::Mat;
use epistat_testkit::load_json;
use serde::Deserialize;

use crate::point_data;

const EPS: f64 = f64::EPSILON;

#[derive(Deserialize)]
struct Versions {
    r: String,
}

#[derive(Deserialize)]
struct Summary {
    mean0: f64,
    mean1: f64,
    se_mean0: f64,
    se_mean1: f64,
    diff: f64,
    se_diff: f64,
    ratio: f64,
    se_ratio: f64,
}

#[derive(Deserialize)]
struct Scenario {
    delta: f64,
    kept: Vec<usize>,
    n_removed: usize,
    trim_sum: Vec<usize>,
    mu1: Vec<f64>,
    mu0: Vec<f64>,
    propensity: Vec<f64>,
    lipschitz: Vec<f64>,
    kappa: f64,
    weight_shift: f64,
    stacked: Summary,
    known: Summary,
}

#[derive(Deserialize)]
struct Reference {
    versions: Versions,
    scenarios: Vec<Scenario>,
}

/// The deviation of `got` from `want` in units of the tolerances, the two
/// means' `point` and a standard error's `se_tol(se)`.
fn compare(
    name: &str,
    got: &AipwFit,
    want: &Summary,
    point: [f64; 2],
    se_tol: impl Fn(f64) -> f64,
) -> f64 {
    let c = got.contrast();
    let r = c.ratio.unwrap();
    let [t1, t0] = point;
    let ratio_tol = (t1 + want.ratio.abs() * t0) / want.mean0.abs();
    let mut worst = 0.0f64;
    for (what, g, w, tol) in [
        ("mean1", c.mean1.estimate, want.mean1, t1),
        ("mean0", c.mean0.estimate, want.mean0, t0),
        ("difference", c.difference.estimate, want.diff, t1 + t0),
        ("ratio", r.estimate, want.ratio, ratio_tol),
        (
            "se mean1",
            c.mean1.se.unwrap(),
            want.se_mean1,
            se_tol(want.se_mean1),
        ),
        (
            "se mean0",
            c.mean0.se.unwrap(),
            want.se_mean0,
            se_tol(want.se_mean0),
        ),
        (
            "se difference",
            c.difference.se.unwrap(),
            want.se_diff,
            se_tol(want.se_diff),
        ),
        (
            "se ratio",
            r.se.unwrap(),
            want.se_ratio,
            se_tol(want.se_ratio),
        ),
    ] {
        let d = (g - w).abs() / tol;
        assert!(
            d <= 1.0,
            "{name} {what}: {g} against {w} (tolerance {tol:e})"
        );
        worst = worst.max(d);
    }
    worst
}

#[test]
fn trimming_matches_psweight_and_riskregression() {
    let r: Reference = load_json(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/trim.json"));
    assert!(r.versions.r.starts_with("R version 4.6"));
    let d = point_data::load();
    let x = Mat::from_fn(d.n, 3, |i, j| [1.0, d.x1[i], d.x2[i]][j]);
    for s in &r.scenarios {
        let trim = |lower: f64, upper: f64| PropensityRule::Trim {
            lower: OpenProbability::new(lower).unwrap(),
            upper: OpenProbability::new(upper).unwrap(),
        };
        let got = Aipw::new(Estimand::Ate, Family::Binomial)
            .propensity_rule(trim(s.delta, 1.0 - s.delta))
            .fit_data(&GlmInput {
                outcome: &d.binary,
                treatment: &d.treatment,
                outcome_design: x.as_ref(),
                propensity_design: x.as_ref(),
                weight: None,
                cluster: None,
            })
            .unwrap();
        let t = got.trimmed().unwrap();
        let kept: Vec<usize> = (0..d.n).filter(|&i| t.kept()[i]).collect();
        assert_eq!(kept, s.kept, "delta {}", s.delta);
        assert_eq!(t.n_removed(), s.n_removed);
        assert_eq!(t.n_removed(), s.trim_sum.iter().sum::<usize>());
        let n = s.kept.len() as f64;
        let bound = 8.0 * s.kappa * EPS;
        let want = &s.stacked;
        let point = [want.mean1, want.mean0]
            .map(|t| 16.0 * n * EPS * t.abs().max(1.0))
            .into_iter()
            .zip(&s.lipschitz)
            .map(|(r, l)| r + bound * l)
            .collect::<Vec<_>>();
        let lipschitz: f64 = s.lipschitz.iter().sum();
        let name = format!("delta {}", s.delta);
        let worst = compare(&name, &got, want, [point[0], point[1]], |se| {
            se * (bound * lipschitz * n.sqrt() / se + 16.0 * n * EPS + s.weight_shift)
        });
        println!("{name}: aipw_glm, worst deviation in tolerances {worst:.3e}");
        // The core on the reference's predictions.
        let lower = s.propensity.iter().copied().fold(f64::INFINITY, f64::min);
        let upper = s.propensity.iter().copied().fold(0.0, f64::max);
        let (mut mu1, mut mu0, mut e) = (vec![0.5; d.n], vec![0.5; d.n], vec![lower / 2.0; d.n]);
        for (t, &i) in s.kept.iter().enumerate() {
            (mu1[i], mu0[i], e[i]) = (s.mu1[t], s.mu0[t], s.propensity[t]);
        }
        let core = Aipw::new(Estimand::Ate, Family::Binomial)
            .propensity_rule(trim(lower, upper))
            .fit_predictions(&AipwInput {
                outcome: &d.binary,
                treatment: &d.treatment,
                predictions: ArmPredictions {
                    treated: &mu1,
                    control: &mu0,
                },
                propensity: &e,
                weight: None,
                cluster: None,
            })
            .unwrap();
        assert_eq!(core.trimmed().unwrap().n_removed(), s.n_removed);
        let rel = 64.0 * n * EPS;
        let k = &s.known;
        let worst = compare(
            &name,
            &core,
            k,
            [rel * k.mean1.abs(), rel * k.mean0.abs()],
            |se| rel * se,
        );
        println!("{name}: aipw, worst deviation in tolerances {worst:.3e}");
    }
}
