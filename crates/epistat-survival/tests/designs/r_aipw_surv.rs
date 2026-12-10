//! The risk by a time with censoring, `epistat_survival::aipw`, checked against
//! `riskRegression::ate` with `estimator = "AIPTW"` and `"IPTW"`, with
//! `known.nuisance = TRUE`. See `data/aipw_surv.R`. The weighting estimator's
//! standard error with the models estimated is checked against the influence
//! function by reweighting the persons of each model, and against `ate` with
//! `known.nuisance = FALSE` for the Kaplan-Meier censoring curve. See
//! `data/aipw_surv_nuisance.R`.
//!
//! # The tolerances
//!
//! Both implementations fit the Cox models by Newton-Raphson from zero with the
//! same stopping rule and the logistic model by IRLS from the same start, so the
//! coefficients differ by `8 kappa eps` relative to `max(|c|, 1)` with `kappa`
//! the condition number of the information matrix, at most `10^2` for the
//! standardised covariates here. A term of the estimate depends on the linear
//! predictors through the risk `1 - exp(-theta H)`, the weight `1 / pi` and the
//! integral, with a derivative with respect to a linear predictor of at most
//! `L = 1 + w_max` times the largest cumulative hazard, which is below 10 at
//! the times asked for. The mean of `n` such terms then differs by `8 kappa eps
//! L = 2e-12`, which is the tolerance of the estimates. A standard error is a
//! square root of sums of squares of the same terms and has the relative
//! tolerance `1e-11`.

use epistat_linalg::Mat;
use epistat_survival::CoxTies;
use epistat_survival::aipw::{AipwCensoring, AipwEstimator, Nuisance};
use epistat_survival::engine::SurvData;
use epistat_survival::engine::aipw::{AipwSurvOptions, AipwSurvSpec, aipw_cox};
use epistat_survival::standardise::Counterfactual;
use epistat_testkit::load_json;
use serde::Deserialize;

#[derive(Deserialize)]
struct Block {
    mean1: Vec<f64>,
    se1: Vec<f64>,
    mean0: Vec<f64>,
    se0: Vec<f64>,
    diff: Vec<f64>,
    diff_se: Vec<f64>,
    ratio: Vec<f64>,
}

#[derive(Deserialize)]
struct Scenario {
    name: String,
    times: Vec<f64>,
    censor: String,
    time: Vec<f64>,
    status: Vec<i32>,
    a: Vec<f64>,
    x1: Vec<f64>,
    x2: Vec<f64>,
    aiptw: Block,
    iptw: Block,
    iptw_full: Block,
}

#[derive(Deserialize)]
struct Reference {
    scenarios: Vec<Scenario>,
}

fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(1e-300)
}

#[test]
fn the_risks_agree_with_ate() {
    let r: Reference = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/aipw_surv.json"
    ));
    for s in &r.scenarios {
        let n = s.time.len();
        let treated: Vec<bool> = s.a.iter().map(|&a| a > 0.5).collect();
        let x = Mat::from_fn(n, 3, |i, j| [s.a[i], s.x1[i], s.x2[i]][j]);
        let z = Mat::from_fn(n, 3, |i, j| [1.0, s.x1[i], s.x2[i]][j]);
        let cx = Mat::from_fn(n, 3, |i, j| [s.a[i], s.x1[i], s.x2[i]][j]);
        let group: Vec<u32> = s.a.iter().map(|&a| u32::from(a > 0.5)).collect();
        let data = SurvData::builder(&s.time, &s.status).build().unwrap();
        let cols = [(0usize, 0.0)];
        let cols1 = [(0usize, 1.0)];
        let censoring = if s.censor == "km" {
            AipwCensoring::KaplanMeier {
                groups: Some(&group),
            }
        } else {
            AipwCensoring::Cox { x: cx.as_ref() }
        };
        for (est, block) in [
            (AipwEstimator::Aiptw, &s.aiptw),
            (AipwEstimator::Iptw, &s.iptw),
        ] {
            let spec = AipwSurvSpec {
                treatment: &treated,
                outcome_x: x.as_ref(),
                levels: [
                    Counterfactual::Columns(&cols),
                    Counterfactual::Columns(&cols1),
                ],
                propensity_x: z.as_ref(),
                censoring,
            };
            let out = aipw_cox(
                &data,
                &spec,
                &s.times,
                &AipwSurvOptions {
                    estimator: est,
                    ties: CoxTies::Breslow,
                    ..AipwSurvOptions::default()
                },
            )
            .unwrap();
            let k = s.times.len();
            let c = out.risks().contrast(1, 0).unwrap();
            let mut worst = [0.0f64; 5];
            for t in 0..k {
                worst[0] =
                    worst[0].max((out.risks().risk()[k + t].unwrap() - block.mean1[t]).abs());
                worst[0] = worst[0].max((out.risks().risk()[t].unwrap() - block.mean0[t]).abs());
                let se = out.risks().se().unwrap();
                worst[1] = worst[1].max(rel(se[k + t].unwrap(), block.se1[t]));
                worst[1] = worst[1].max(rel(se[t].unwrap(), block.se0[t]));
                worst[2] = worst[2].max((c.difference()[t].unwrap() - block.diff[t]).abs());
                worst[3] = worst[3].max(rel(
                    c.difference_inference().as_ref().unwrap().se()[t].unwrap(),
                    block.diff_se[t],
                ));
                worst[4] = worst[4].max((c.ratio()[t].unwrap() - block.ratio[t]).abs());
            }
            let label = format!("{} {:?}", s.name, est);
            assert!(worst[0] < 2e-12, "{label}: risks {}", worst[0]);
            assert!(worst[1] < 1e-11, "{label}: standard errors {}", worst[1]);
            assert!(worst[2] < 2e-12, "{label}: differences {}", worst[2]);
            assert!(worst[3] < 1e-11, "{label}: difference se {}", worst[3]);
            assert!(worst[4] < 2e-12, "{label}: ratios {}", worst[4]);
            assert_eq!(out.n_trimmed(), 0);
        }
    }
}

#[derive(Deserialize)]
struct Reweighting {
    se0: Vec<f64>,
    se1: Vec<f64>,
    diff_se: Vec<f64>,
}

#[derive(Deserialize)]
struct NuisanceScenario {
    name: String,
    risk0: Vec<f64>,
    risk1: Vec<f64>,
    reweighting: Reweighting,
    step_error: f64,
}

#[derive(Deserialize)]
struct NuisanceReference {
    scenarios: Vec<NuisanceScenario>,
}

#[test]
fn the_estimated_nuisance_variance_agrees_with_reweighting() {
    let r: Reference = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/aipw_surv.json"
    ));
    let q: NuisanceReference = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/aipw_surv_nuisance.json"
    ));
    for (s, w) in r.scenarios.iter().zip(&q.scenarios) {
        assert_eq!(s.name, w.name);
        let n = s.time.len();
        let treated: Vec<bool> = s.a.iter().map(|&a| a > 0.5).collect();
        let x = Mat::from_fn(n, 3, |i, j| [s.a[i], s.x1[i], s.x2[i]][j]);
        let z = Mat::from_fn(n, 3, |i, j| [1.0, s.x1[i], s.x2[i]][j]);
        let group: Vec<u32> = s.a.iter().map(|&a| u32::from(a > 0.5)).collect();
        let data = SurvData::builder(&s.time, &s.status).build().unwrap();
        let cols = [(0usize, 0.0)];
        let cols1 = [(0usize, 1.0)];
        let censoring = if s.censor == "km" {
            AipwCensoring::KaplanMeier {
                groups: Some(&group),
            }
        } else {
            AipwCensoring::Cox { x: x.as_ref() }
        };
        let spec = AipwSurvSpec {
            treatment: &treated,
            outcome_x: x.as_ref(),
            levels: [
                Counterfactual::Columns(&cols),
                Counterfactual::Columns(&cols1),
            ],
            propensity_x: z.as_ref(),
            censoring,
        };
        let out = aipw_cox(
            &data,
            &spec,
            &s.times,
            &AipwSurvOptions {
                estimator: AipwEstimator::Iptw,
                ties: CoxTies::Breslow,
                nuisance: Nuisance::Estimated,
                ..AipwSurvOptions::default()
            },
        )
        .unwrap();
        let k = s.times.len();
        let c = out.risks().contrast(1, 0).unwrap();
        let se = out.risks().se().unwrap();
        // The reweighting's derivatives are within `step_error` of the
        // exact ones (a hundredth of it for central differences), and the
        // models agree to the `1e-11` of the test above.
        let tol = w.step_error + 1e-11;
        let diff_se = &c.difference_inference().as_ref().unwrap().se();
        for t in 0..k {
            assert!(rel(out.risks().risk()[t].unwrap(), w.risk0[t]) < 2e-12);
            assert!(rel(out.risks().risk()[k + t].unwrap(), w.risk1[t]) < 2e-12);
            for (got, want, what) in [
                (se[t].unwrap(), w.reweighting.se0[t], "se0"),
                (se[k + t].unwrap(), w.reweighting.se1[t], "se1"),
                (
                    diff_se[t].unwrap(),
                    w.reweighting.diff_se[t],
                    "difference se",
                ),
            ] {
                assert!(
                    rel(got, want) < tol,
                    "{} {what} at {t}: {got} against {want}",
                    s.name
                );
            }
            // ate adds the same terms for the Kaplan-Meier censoring curve.
            // For the Cox censoring model its standard error is smaller than
            // the derivative by reweighting, by up to 6 percent here.
            if s.censor == "km" {
                let got = diff_se[t].unwrap();
                assert!(
                    rel(got, s.iptw_full.diff_se[t]) < 1e-11,
                    "{} against ate at {t}: {got} against {}",
                    s.name,
                    s.iptw_full.diff_se[t]
                );
            }
        }
    }
}

#[test]
fn the_estimated_nuisance_variance_is_for_the_weighting_estimator() {
    let r: Reference = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/aipw_surv.json"
    ));
    let s = &r.scenarios[0];
    let n = s.time.len();
    let treated: Vec<bool> = s.a.iter().map(|&a| a > 0.5).collect();
    let x = Mat::from_fn(n, 3, |i, j| [s.a[i], s.x1[i], s.x2[i]][j]);
    let z = Mat::from_fn(n, 3, |i, j| [1.0, s.x1[i], s.x2[i]][j]);
    let data = SurvData::builder(&s.time, &s.status).build().unwrap();
    let (cols, cols1) = ([(0usize, 0.0)], [(0usize, 1.0)]);
    let spec = AipwSurvSpec {
        treatment: &treated,
        outcome_x: x.as_ref(),
        levels: [
            Counterfactual::Columns(&cols),
            Counterfactual::Columns(&cols1),
        ],
        propensity_x: z.as_ref(),
        censoring: AipwCensoring::KaplanMeier { groups: None },
    };
    let refused = aipw_cox(
        &data,
        &spec,
        &s.times,
        &AipwSurvOptions {
            nuisance: Nuisance::Estimated,
            ..AipwSurvOptions::default()
        },
    );
    assert!(refused.is_err());
}
