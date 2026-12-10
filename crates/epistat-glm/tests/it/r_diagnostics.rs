//! Residuals, leverages, influence measures, goodness-of-fit tests and
//! predictions with standard errors checked against R 4.6's `residuals.glm`,
//! `hatvalues`, `rstandard`, `rstudent`, `cooks.distance` and the standard
//! errors of `predict.glm` (`tests/data/diagnostics.R`).
//!
//! Both fits run to a relative change of the deviance of `1e-12` from R's
//! starting values, so they take the same iterations and differ by the
//! rounding of their solvers: R's QR of `sqrt(W) X` against the normal
//! equations here, which square the condition number. The designs have
//! condition numbers of `X'WX` near 10, so the coefficients agree to about
//! `κ² ε ≈ 1e-14` relative per iteration. Every quantity compared is a smooth
//! function of the coefficients with derivatives of order 1 on these data,
//! so each is checked to `1e-11` of the largest value of its kind, a hundred
//! times the largest deviation seen, `1e-13`.

use epistat_core::{CaseWeights, Level};
use epistat_glm::diagnostics::{GoodnessOfFit, Residual};
use epistat_glm::engine::GlmData;
use epistat_glm::{Family, Glm, Link};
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
    coef: Vec<Option<f64>>,
    dispersion: f64,
    deviance: f64,
    df_residual: f64,
    response: Vec<f64>,
    working: Vec<f64>,
    pearson: Vec<f64>,
    deviance_residuals: Vec<f64>,
    anscombe: Option<Vec<f64>>,
    hat: Vec<Option<f64>>,
    rstandard_pearson: Vec<Option<f64>>,
    rstandard_deviance: Vec<Option<f64>>,
    rstudent: Vec<Option<f64>>,
    cooks: Vec<Option<f64>>,
    pearson_chi_square: f64,
    gof_deviance: Option<f64>,
    gof_pearson: Option<f64>,
    xnew: Vec<Vec<f64>>,
    offset_new: Option<Vec<f64>>,
    link: Vec<f64>,
    se_link: Vec<f64>,
    mean: Vec<f64>,
    se_mean: Vec<f64>,
    lower: Vec<f64>,
    upper: Vec<f64>,
}

fn reference() -> Reference {
    load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/diagnostics.json"
    ))
}

fn matrix(rows: &[Vec<f64>]) -> Mat<f64> {
    Mat::from_fn(rows.len(), rows[0].len(), |i, j| rows[i][j])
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

/// The largest deviation over the largest absolute reference value, with
/// undefined values required to match.
fn worst(got: &[Option<f64>], want: &[Option<f64>], label: &str) -> f64 {
    assert_eq!(got.len(), want.len(), "{label}: lengths");
    let scale = want
        .iter()
        .flatten()
        .fold(0.0_f64, |a, &b| a.max(b.abs()))
        .max(f64::MIN_POSITIVE);
    let mut largest = 0.0_f64;
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        match (g, w) {
            (None, None) => {}
            (Some(g), Some(w)) => largest = largest.max((g - w).abs() / scale),
            _ => panic!("{label} row {i}: {g:?} against {w:?}"),
        }
    }
    assert!(
        largest < TOLERANCE,
        "{label}: deviation {largest:e} of the largest value"
    );
    largest
}

fn some(values: &[f64]) -> Vec<Option<f64>> {
    values.iter().copied().map(Some).collect()
}

#[test]
fn diagnostics_match_r() {
    let mut overall = 0.0_f64;
    for case in &reference().cases {
        let name = case.name.as_str();
        let x = matrix(&case.x);
        let mut builder = GlmData::builder(x.as_ref(), &case.y);
        if let Some(w) = &case.weights {
            builder = builder.weights(CaseWeights::new(w).unwrap());
        }
        if let Some(o) = &case.offset {
            builder = builder.offset(o);
        }
        let data = builder.build().unwrap();
        let fit = model(name).fit_data(&data).unwrap();
        let label = |what: &str| format!("{name} {what}");
        let mut largest = worst(fit.estimates(), &case.coef, &label("coefficients"));
        largest = largest.max(worst(
            &[fit.dispersion(), Some(fit.deviance())],
            &[Some(case.dispersion), Some(case.deviance)],
            &label("dispersion and deviance"),
        ));
        assert_eq!(fit.residual_df() as f64, case.df_residual, "{name}");

        for (kind, want) in [
            (Residual::Response, &case.response),
            (Residual::Working, &case.working),
            (Residual::Pearson, &case.pearson),
            (Residual::Deviance, &case.deviance_residuals),
        ] {
            // R's binomial family sets the response of a row of weight 0 to
            // 0 before the fit, so its response and working residuals there
            // are those of y = 0. Those rows are left out of the comparison.
            let mut got = some(&fit.residuals_data(&data, kind).unwrap());
            let mut want = some(want);
            if name.starts_with("binomial") {
                for i in 0..got.len() {
                    if case.weights.as_ref().is_some_and(|w| w[i] == 0.0) {
                        (got[i], want[i]) = (None, None);
                    }
                }
            }
            largest = largest.max(worst(&got, &want, &label(&format!("{kind:?}"))));
        }
        match &case.anscombe {
            Some(want) => {
                let got = fit.residuals_data(&data, Residual::Anscombe).unwrap();
                largest = largest.max(worst(&some(&got), &some(want), &label("Anscombe")));
            }
            None => assert!(
                fit.residuals_data(&data, Residual::Anscombe).is_err(),
                "{name}"
            ),
        }

        let influence = fit.influence_data(&data).unwrap();
        assert_eq!(
            fit.leverages_data(&data).unwrap(),
            influence.leverage,
            "{name}"
        );
        for (got, want, what) in [
            (&influence.leverage, &case.hat, "hat values"),
            (
                &influence.standardised_pearson,
                &case.rstandard_pearson,
                "rstandard pearson",
            ),
            (
                &influence.standardised_deviance,
                &case.rstandard_deviance,
                "rstandard deviance",
            ),
            (&influence.studentised, &case.rstudent, "rstudent"),
            (&influence.cooks_distance, &case.cooks, "Cook's distance"),
        ] {
            largest = largest.max(worst(got, want, &label(what)));
        }

        let x2 = fit.pearson_chi_square_data(&data).unwrap();
        largest = largest.max(worst(
            &[Some(x2)],
            &[Some(case.pearson_chi_square)],
            &label("Pearson statistic"),
        ));
        for (statistic, want) in [
            (GoodnessOfFit::Deviance, case.gof_deviance),
            (GoodnessOfFit::Pearson, case.gof_pearson),
        ] {
            match (fit.goodness_of_fit_data(&data, statistic), want) {
                (Ok(test), Some(p)) => {
                    assert_eq!(test.df(), Some(case.df_residual), "{name}");
                    largest = largest.max(worst(
                        &[test.p_value()],
                        &[Some(p)],
                        &label("goodness of fit"),
                    ));
                }
                (Err(_), None) => {}
                (got, want) => panic!("{name} {statistic:?}: {got:?} against {want:?}"),
            }
        }

        let xnew = matrix(&case.xnew);
        let p = fit
            .predictions(xnew.as_ref(), case.offset_new.as_deref(), Level::P95)
            .unwrap();
        let lower: Vec<Option<f64>> = p.interval.iter().map(|i| i.and_then(|i| i.lower)).collect();
        let upper: Vec<Option<f64>> = p.interval.iter().map(|i| i.and_then(|i| i.upper)).collect();
        for (got, want, what) in [
            (some(&p.link), &case.link, "link"),
            (p.link_se.clone(), &case.se_link, "link se"),
            (some(&p.mean), &case.mean, "mean"),
            (p.mean_se.clone(), &case.se_mean, "mean se"),
            (lower, &case.lower, "lower limit"),
            (upper, &case.upper, "upper limit"),
        ] {
            largest = largest.max(worst(&got, &some(want), &label(what)));
        }
        overall = overall.max(largest);
    }
    println!("largest relative deviation from R: {overall:e}");
}
