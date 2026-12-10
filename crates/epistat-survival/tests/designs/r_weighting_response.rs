//! The Cox model of the complete cases weighted by inverse probability of
//! response weights, checked against R 4.6 (`glm` and `survival::coxph` with
//! weights, and the stacked sandwich written out in
//! `data/weighting_response.R`, for which no R function exists), and the
//! sandwich against a bootstrap of both steps. Three scenarios: Efron ties,
//! Breslow ties with stabilised weights and 29 per cent complete, and delayed
//! entry with clusters of two persons and sample weights. The covariate of
//! the incomplete persons is given as 99 here: their rows have weight 0.
//!
//! # The tolerances
//!
//! Both sides fit the response model and the Cox model to their roots, so
//! they differ by the error of the solves, about the condition number
//! `kappa` of the information matrices on their scaled columns times the
//! machine epsilon, the larger of the two recorded by R. A coefficient
//! differs by `bound = 8 kappa eps` relative to `max(|c|, 1)`, as in
//! `r_weighting.rs`. A weight `w = R / p` has `|d log w / d eta| <= 1`, so
//! its relative error is below `omega = 2 bound sum_j |z_ij| max(|alpha_j|,
//! 1) + 4 eps`, and the measured one is checked against it.
//!
//! A Cox coefficient moves with the log weights by `sum_k IF_k delta_k`, at
//! most `omega sqrt(n V_jj)` by Cauchy-Schwarz with `V` the variance that
//! takes the weights as known, so it is compared to
//! `bound max(|beta_j|, 1) + omega sqrt(n V_jj)`. The covariances are compared to `16 (bound X +
//! omega) + 16 n eps` relative to `sqrt(V_ii V_jj)`, with `X = sum_j max_i
//! |x_ij| max(|beta_j|, 1)`, the rule of `r_weighting.rs` for the stacked
//! Cox variance, with one more term in the stacked one. The influence of the
//! response model takes the working weights of its last iteration, as
//! `sandwich::estfun` does, and R's sandwich those at the estimate. The fit
//! stops on a change of the coefficients below `1e-10` relative to each
//! column's part of the linear predictor, so the two linear predictors differ
//! by at most `lag = 1e-10 sum_j max_i |z_ij| max(|alpha_j|, 1)`, and a
//! logistic working weight, with `|d log W / d eta| <= 1`, by `lag` relative.
//! The stacked covariance adds `16 lag` to its tolerance.
//!
//! The bootstrap standard error of `B` replicates has a Monte Carlo standard
//! error of about `se / sqrt(2 (B - 1))`, and the sandwich is compared to it
//! within three of those. The test prints the largest deviation of each kind
//! in units of its tolerance.

use epistat_core::CaseWeights;
use epistat_core::Stabilisation;
use epistat_glm::response::{ResponseModel, ResponseOptions};
use epistat_linalg::Mat;
use epistat_survival::engine;
use epistat_survival::engine::SurvData;
use epistat_survival::{Cox, CoxTies, Surv};
use epistat_testkit::load_json;
use serde::Deserialize;

const EPS: f64 = f64::EPSILON;

#[derive(Deserialize)]
struct Versions {
    r: String,
    survival: String,
}

#[derive(Deserialize)]
struct Bootstrap {
    replicates: usize,
    se: Vec<f64>,
}

#[derive(Deserialize)]
struct Scenario {
    name: String,
    stabilise: bool,
    ties: String,
    v: Vec<f64>,
    x1: Vec<Option<f64>>,
    x2: Vec<f64>,
    start: Option<Vec<f64>>,
    stop: Vec<f64>,
    status: Vec<i32>,
    complete: Vec<bool>,
    sample_weight: Option<Vec<f64>>,
    cluster: Option<Vec<u32>>,
    coefficients: Vec<f64>,
    alpha: Vec<f64>,
    weights: Vec<f64>,
    covariance: Vec<Vec<f64>>,
    known_covariance: Vec<Vec<f64>>,
    kappa: f64,
    bootstrap: Option<Bootstrap>,
}

#[derive(Deserialize)]
struct Reference {
    versions: Versions,
    scenarios: Vec<Scenario>,
}

#[test]
fn the_stacked_variance_matches_the_sandwich_written_out_in_r() {
    let reference: Reference = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/weighting_response.json"
    ));
    println!(
        "{}, survival {}",
        reference.versions.r, reference.versions.survival
    );
    let mut boot_checked = false;
    for c in &reference.scenarios {
        let n = c.v.len();
        let z = Mat::from_fn(n, 4, |i, j| match j {
            0 => 1.0,
            1 => c.v[i],
            2 => f64::from(c.status[i]),
            _ => c.x2[i],
        });
        let model = ResponseModel::fit(
            &c.complete,
            z.as_ref(),
            c.sample_weight
                .as_deref()
                .map(|w| CaseWeights::new(w).unwrap()),
            &ResponseOptions {
                stabilisation: if c.stabilise {
                    Stabilisation::Marginal
                } else {
                    Stabilisation::None
                },
                ..Default::default()
            },
        )
        .unwrap();
        let bound = 8.0 * c.kappa * EPS;

        // The response model and its weights.
        for (got, want) in model.coefficients().iter().zip(&c.alpha) {
            assert!(
                (got - want).abs() <= bound * want.abs().max(1.0),
                "{} alpha: {got} against {want}",
                c.name
            );
        }
        let omega_bound = (0..n)
            .map(|i| {
                let eta: f64 = (0..4)
                    .map(|j| z[(i, j)].abs() * c.alpha[j].abs().max(1.0))
                    .sum();
                2.0 * bound * eta + 4.0 * EPS
            })
            .fold(0.0, f64::max);
        let omega = model
            .weights()
            .iter()
            .zip(&c.weights)
            .filter(|(_, w)| **w > 0.0)
            .map(|(g, w)| (g - w).abs() / w)
            .fold(0.0, f64::max);
        assert!(
            omega <= omega_bound,
            "{} weights: {omega:e} above {omega_bound:e}",
            c.name
        );
        assert!(
            model
                .weights()
                .iter()
                .zip(&c.complete)
                .all(|(w, &k)| k || *w == 0.0)
        );

        // The weighted Cox fit.
        let x = Mat::from_fn(n, 2, |i, j| {
            if j == 0 {
                c.x1[i].unwrap_or(99.0)
            } else {
                c.x2[i]
            }
        });
        let mut builder = SurvData::builder(&c.stop, &c.status);
        if let Some(start) = &c.start {
            builder = builder.entry(start);
        }
        if let Some(cluster) = &c.cluster {
            builder = builder.cluster(cluster);
        }
        let data = builder.build().unwrap();
        let opts = Cox::new(Surv::engine())
            .ties(if c.ties == "breslow" {
                CoxTies::Breslow
            } else {
                CoxTies::Efron
            })
            .tolerance(1e-13);
        let got =
            engine::weighting::response::cox_fit(&data, x.as_ref(), &model, None, &opts).unwrap();

        let mut worst = [0.0_f64; 3];
        for j in 0..2 {
            let g = got.estimates()[j].unwrap();
            let want = c.coefficients[j];
            let tol = bound * want.abs().max(1.0)
                + omega_bound * (n as f64 * c.known_covariance[j][j]).sqrt();
            let d = (g - want).abs() / tol;
            assert!(d <= 1.0, "{} beta {j}: {g} against {want}", c.name);
            worst[0] = worst[0].max(d);
        }
        let big_x: f64 = (0..2)
            .map(|j| {
                let m = (0..n)
                    .filter(|&i| c.complete[i])
                    .map(|i| x[(i, j)].abs())
                    .fold(0.0, f64::max);
                m * c.coefficients[j].abs().max(1.0)
            })
            .sum();
        let lag = 1e-10
            * (0..4)
                .map(|j| {
                    let m = (0..n).map(|i| z[(i, j)].abs()).fold(0.0, f64::max);
                    m * c.alpha[j].abs().max(1.0)
                })
                .sum::<f64>();
        let known_rel = 16.0 * (bound * big_x + omega_bound) + 16.0 * n as f64 * EPS;
        for (k, (cov, want)) in [
            (&got.covariance(), &c.covariance),
            (&got.known_weights_covariance(), &c.known_covariance),
        ]
        .into_iter()
        .enumerate()
        {
            for a in 0..2 {
                for b in 0..2 {
                    let g = cov.get(a, b).unwrap();
                    let w = want[a][b];
                    let rel = if k == 0 {
                        known_rel + 16.0 * lag
                    } else {
                        known_rel
                    };
                    let tol = rel * (want[a][a] * want[b][b]).sqrt();
                    let d = (g - w).abs() / tol;
                    assert!(
                        d <= 1.0,
                        "{} covariance {k} [{a}, {b}]: {g} against {w}",
                        c.name
                    );
                    worst[1 + k] = worst[1 + k].max(d);
                }
            }
        }
        // Accounting for the estimated weights changes the variance.
        assert!(
            (got.covariance().get(0, 0).unwrap() - c.known_covariance[0][0]).abs()
                > 1e-3 * c.known_covariance[0][0],
            "{}",
            c.name
        );
        println!(
            "{}: coefficients {:.2e}, stacked covariance {:.2e}, known-weights covariance {:.2e} of their tolerances",
            c.name, worst[0], worst[1], worst[2]
        );

        if let Some(boot) = &c.bootstrap {
            for j in 0..2 {
                let se = got.se()[j].unwrap();
                let mc = boot.se[j] / (2.0 * (boot.replicates as f64 - 1.0)).sqrt();
                let d = (se - boot.se[j]).abs() / mc;
                assert!(
                    d <= 3.0,
                    "{} bootstrap {j}: {se} against {}",
                    c.name,
                    boot.se[j]
                );
                println!(
                    "{}: standard error {j} {d:.2} Monte Carlo errors from the bootstrap",
                    c.name
                );
            }
            boot_checked = true;
        }
    }
    assert!(boot_checked);
}
