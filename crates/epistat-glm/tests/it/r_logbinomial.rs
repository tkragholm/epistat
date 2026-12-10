//! The log-binomial model checked against `glm(family = binomial(link =
//! "log"))` at interior maxima, with and without weights, and against
//! `logbin::logbin(method = "ab")` (logbin 2.0.6) at a maximum on the
//! boundary, with the conditions of a constrained maximum checked directly.

use epistat_core::{CaseWeights, Tidy};
use epistat_glm::LogBinomial;
use epistat_glm::engine::GlmData;
use epistat_kernels::math;
use epistat_linalg::Mat;
use epistat_testkit::load_json;
use serde::Deserialize;

#[derive(Deserialize)]
struct Reference {
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    x: Vec<Vec<f64>>,
    y: Vec<f64>,
    weights: Option<Vec<f64>>,
    coef: Vec<f64>,
    se: Option<Vec<f64>>,
    loglik: f64,
    boundary: bool,
    n_active: Option<usize>,
    cem: Option<Cem>,
}

#[derive(Deserialize)]
struct Cem {
    loglik: f64,
}

fn reference() -> Reference {
    load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/logbinomial.json"
    ))
}

fn matrix(rows: &[Vec<f64>]) -> Mat<f64> {
    Mat::from_fn(rows.len(), rows[0].len(), |i, j| rows[i][j])
}

fn log_likelihood(x: &Mat<f64>, y: &[f64], beta: &[f64]) -> Option<f64> {
    let mut total = 0.0;
    for (i, &yi) in y.iter().enumerate() {
        let eta: f64 = (0..beta.len()).map(|j| x[(i, j)] * beta[j]).sum();
        if eta > 0.0 {
            return None;
        }
        total += yi * eta
            + if yi < 1.0 {
                (1.0 - yi) * math::ln(-math::exp_m1(eta))
            } else {
                0.0
            };
    }
    Some(total)
}

#[test]
fn log_binomial_matches_glm_and_logbin() {
    let mut worst = [0.0_f64; 5];
    for (k, case) in reference().cases.iter().enumerate() {
        let x = matrix(&case.x);
        let mut builder = GlmData::builder(x.as_ref(), &case.y);
        if let Some(w) = &case.weights {
            builder = builder.weights(CaseWeights::new(w).unwrap());
        }
        let data = builder.build().unwrap();
        let fit = LogBinomial::new().fit_data(&data).unwrap();
        assert_eq!(fit.on_boundary(), case.boundary, "case {k}");
        if case.boundary {
            // logbin's adaptive barrier and the barrier here both stop within
            // a duality gap of the maximum: here 1e-10 (|l| + 1), about 1e-8;
            // constrOptim's outer tolerance 1e-5 relative, about 1e-3 at
            // l = -137. The log likelihood here must be at least logbin's
            // less 1e-8, and higher than the EM fit of "cem", which stops
            // short of the boundary.
            let ll = fit.log_likelihood();
            assert!(ll >= case.loglik - 1e-8, "{ll} against {}", case.loglik);
            assert!(ll > case.cem.as_ref().unwrap().loglik);
            worst[4] = (ll - case.loglik) / case.loglik.abs();
            assert_eq!(fit.n_active_constraints(), case.n_active.unwrap());
            assert!(
                fit.covariance()
                    .standard_errors()
                    .iter()
                    .all(Option::is_none)
            );
            // A constrained maximum: no feasible step along a coordinate, of
            // 1e-4 in either direction with the intercept lowered to stay
            // inside, raises the log likelihood by more than the gap.
            for j in 1..fit.estimates().len() {
                for step in [-1e-4, 1e-4] {
                    let mut beta = fit.estimates().to_vec();
                    beta[j] += step;
                    let largest = (0..case.y.len())
                        .map(|i| (0..beta.len()).map(|c| x[(i, c)] * beta[c]).sum::<f64>())
                        .fold(f64::NEG_INFINITY, f64::max);
                    beta[0] -= largest.max(0.0);
                    let l = log_likelihood(&x, &case.y, &beta).unwrap();
                    assert!(l <= ll + 1e-8, "column {j} step {step}: {l} > {ll}");
                }
            }
            // The coefficients agree with logbin's to constrOptim's accuracy,
            // which is coarse: its gap of 1e-3 allows about sqrt(2e-3), 0.05,
            // in a direction of unit curvature.
            for (got, want) in fit.estimates().iter().zip(&case.coef) {
                worst[3] = worst[3].max((got - want).abs());
                assert!((got - want).abs() < 0.05);
            }
            continue;
        }
        // glm runs at epsilon = 1e-14 in the script, this fit's glm at
        // 1e-10, which leaves Fisher scoring within about sqrt(1e-10 D)
        // standard errors of the maximum, 1e-6 here at a deviance of 1300.
        let se = fit.covariance().standard_errors();
        for (j, want) in case.coef.iter().enumerate() {
            let want_se = case.se.as_ref().unwrap()[j];
            let d = (fit.estimates()[j] - want).abs() / want_se;
            worst[0] = worst[0].max(d);
            assert!(d < 1e-5, "case {k} coefficient {j}: {d:e}");
            let d = (se[j].unwrap() - want_se).abs() / want_se;
            worst[2] = worst[2].max(d);
            assert!(d < 1e-5, "case {k} se {j}: {d:e}");
        }
        let d = (fit.log_likelihood() - case.loglik).abs() / case.loglik.abs();
        worst[1] = worst[1].max(d);
        assert!(d < 1e-12, "case {k} log likelihood {d:e}");
        assert_eq!(fit.n_active_constraints(), 0);
        assert!(fit.tidy().unwrap().exp().is_some());
    }
    eprintln!(
        "interior, largest deviation: coefficients {:e} standard errors, log likelihood {:e} \
         relative, standard errors {:e} relative; boundary: coefficients {:e} absolute, \
         log likelihood above logbin's by {:e} relative",
        worst[0], worst[1], worst[2], worst[3], worst[4]
    );
}
