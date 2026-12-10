//! The score contributions and the bread of a fit checked against R 4.6's
//! `sandwich::estfun` and `sandwich::bread` on the fits of
//! `tests/data/diagnostics.R`, every family and link with prior weights (some
//! 0), offsets and an aliased column.
//!
//! Both fits run to a relative change of the deviance of `1e-12` from R's
//! starting values and differ by the rounding of their solvers, about
//! `κ² ε ≈ 1e-14` relative on these designs, as `r_diagnostics.rs` sets out.
//! The scores are products of a residual and a column, and the bread is
//! `(X'WX)^-1` scaled by a sum of squares, each smooth in the coefficients
//! with derivatives of order 1, so each is checked to `1e-11` of the largest
//! value of its kind, a hundred times that rounding.

use epistat_core::CaseWeights;
use epistat_glm::engine::GlmData;
use epistat_glm::{Family, Glm, Link, SandwichType};
use epistat_linalg::Mat;
use epistat_testkit::load_json;
use serde::Deserialize;

const TOLERANCE: f64 = 1e-11;

#[derive(Deserialize)]
struct Reference {
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    x: Vec<Vec<f64>>,
    y: Vec<f64>,
    weights: Option<Vec<f64>>,
    offset: Option<Vec<f64>>,
    estfun: Vec<Vec<f64>>,
    bread: Vec<Vec<f64>>,
}

fn model(name: &str) -> Glm {
    let (family, link) = match name {
        "poisson_log" | "poisson_aliased" => (Family::Poisson, Link::Log),
        "binomial_logit_trials" => (Family::Binomial, Link::Logit),
        "binomial_probit" => (Family::Binomial, Link::Probit),
        "binomial_cloglog" => (Family::Binomial, Link::Cloglog),
        "gaussian_identity" => (Family::Gaussian, Link::Identity),
        "gamma_log" => (Family::Gamma, Link::Log),
        "quasipoisson_log" => (Family::QuasiPoisson, Link::Log),
        "quasibinomial_logit" => (Family::QuasiBinomial, Link::Logit),
        "negbin_log" => (Family::NegativeBinomial { theta: 1.5 }, Link::Log),
        "tweedie_log" => (Family::Tweedie { power: 1.5 }, Link::Log),
        other => panic!("no model for {other}"),
    };
    Glm::new(family, link).tolerance(1e-12).max_iterations(100)
}

/// The largest deviation of `got` from `want`, row-major, over the largest
/// absolute reference value.
fn worst(got: &[f64], want: &[Vec<f64>], label: &str) -> f64 {
    let want: Vec<f64> = want.iter().flatten().copied().collect();
    assert_eq!(got.len(), want.len(), "{label}: sizes");
    let scale = want.iter().fold(0.0_f64, |a, &b| a.max(b.abs()));
    let largest = got
        .iter()
        .zip(&want)
        .fold(0.0_f64, |a, (g, w)| a.max((g - w).abs() / scale));
    assert!(
        largest < TOLERANCE,
        "{label}: deviation {largest:e} of the largest value"
    );
    largest
}

#[test]
fn scores_and_bread_match_sandwich() {
    let reference: Reference = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/diagnostics.json"
    ));
    let mut overall = 0.0_f64;
    for case in &reference.cases {
        let name = case.name.as_str();
        let x = Mat::from_fn(case.x.len(), case.x[0].len(), |i, j| case.x[i][j]);
        let mut builder = GlmData::builder(x.as_ref(), &case.y);
        if let Some(w) = &case.weights {
            builder = builder.weights(CaseWeights::new(w).unwrap());
        }
        if let Some(o) = &case.offset {
            builder = builder.offset(o);
        }
        let data = builder.build().unwrap();
        let fit = model(name).fit_data(&data).unwrap();
        let scores = fit.scores_data(&data).unwrap();
        let bread = fit.bread_data(&data).unwrap();
        overall = overall.max(worst(
            scores.as_slice(),
            &case.estfun,
            &format!("{name} estfun"),
        ));
        overall = overall.max(worst(
            bread.as_slice(),
            &case.bread,
            &format!("{name} bread"),
        ));
    }
    println!("largest deviation from sandwich: {overall:e}");
}

/// `B M B / N²`, with `M` the sum of the outer products of the scores, is
/// the unadjusted sandwich of `Fit::sandwich`, the dispersion of the scores
/// cancelling.
#[test]
fn scores_and_bread_rebuild_the_sandwich() {
    let reference: Reference = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/diagnostics.json"
    ));
    for case in reference.cases.iter().filter(|c| c.name == "gamma_log") {
        let x = Mat::from_fn(case.x.len(), case.x[0].len(), |i, j| case.x[i][j]);
        let w = case.weights.as_deref().unwrap();
        let data = GlmData::builder(x.as_ref(), &case.y)
            .weights(CaseWeights::new(w).unwrap())
            .offset(case.offset.as_deref().unwrap())
            .build()
            .unwrap();
        let fit = model(&case.name).fit_data(&data).unwrap();
        let (s, b) = (
            fit.scores_data(&data).unwrap(),
            fit.bread_data(&data).unwrap(),
        );
        let k = b.row(0).unwrap().len();
        let n = (fit.rank() + fit.residual_df()) as f64;
        let meat = |a: usize, c: usize| -> f64 { s.rows().map(|r| r[a] * r[c]).sum() };
        let sandwich = fit
            .sandwich_data(&data, None, SandwichType::Unadjusted)
            .unwrap();
        for a in 0..k {
            for c in 0..k {
                let mut v = 0.0;
                for i in 0..k {
                    for j in 0..k {
                        v += b.get(a, i).unwrap() * meat(i, j) * b.get(j, c).unwrap();
                    }
                }
                let v = v / (n * n);
                let want = sandwich.get(a, c).unwrap();
                // Two orders of summation over 160 rows and five columns:
                // a few hundred roundings of the largest entry.
                assert!(
                    (v - want).abs() <= 1e-12 * sandwich.get(0, 0).unwrap().abs(),
                    "{a},{c}: {v} against {want}"
                );
            }
        }
    }
}

/// The influence functions are `B ψ_i / N` of the scores and bread to the
/// bit, for every family, prior weights of 0 and an aliased column.
#[test]
fn the_influence_is_the_bread_times_the_scores() {
    let reference: Reference = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/diagnostics.json"
    ));
    for case in &reference.cases {
        let x = Mat::from_fn(case.x.len(), case.x[0].len(), |i, j| case.x[i][j]);
        let mut builder = GlmData::builder(x.as_ref(), &case.y);
        if let Some(w) = &case.weights {
            builder = builder.weights(CaseWeights::new(w).unwrap());
        }
        if let Some(o) = &case.offset {
            builder = builder.offset(o);
        }
        let data = builder.build().unwrap();
        let fit = model(&case.name).fit_data(&data).unwrap();
        let (s, b) = (
            fit.scores_data(&data).unwrap(),
            fit.bread_data(&data).unwrap(),
        );
        let influence = fit.influence_functions_data(&data).unwrap();
        let n = (fit.rank() + fit.residual_df()) as f64;
        assert_eq!(influence.shape(), s.shape(), "{}", case.name);
        for (i, row) in s.rows().enumerate() {
            for a in 0..row.len() {
                let want: f64 = (0..row.len())
                    .map(|c| b.get(a, c).unwrap() / n * row[c])
                    .sum();
                let got = influence.get(i, a).unwrap();
                assert_eq!(got.to_bits(), want.to_bits(), "{} [{i}, {a}]", case.name);
            }
        }
    }
}
