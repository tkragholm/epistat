//! Firth's penalised logistic regression against `logistf` 1.26.1 on R
//! 4.6.1, run to `1e-12` on the coefficients, the score and the
//! log-likelihood, from `tests/data/firth.json`: the `sex2` data of
//! `logistf`, a separated two-by-two table, and a weighted sample.

#![expect(clippy::float_cmp, reason = "unit weights are exactly 1")]

use epistat_core::{CaseWeights, Level};
use epistat_glm::Error;
use epistat_glm::engine::GlmData;
use epistat_glm::firth::{Firth, FirthFit};
use epistat_linalg::Mat;
use epistat_testkit::load_json;
use serde::Deserialize;

#[derive(Deserialize)]
struct Reference {
    cases: Vec<Case>,
}

/// A vector, or R's `NULL` where `flac` failed.
#[derive(Deserialize)]
#[serde(untagged)]
enum Maybe {
    Values(Vec<f64>),
    Missing {},
}

/// One column or several.
#[derive(Deserialize)]
#[serde(untagged)]
enum Columns {
    One(usize),
    Many(Vec<usize>),
}

#[derive(Deserialize)]
struct Case {
    name: String,
    x: Vec<Vec<f64>>,
    y: Vec<f64>,
    weights: Vec<f64>,
    level: f64,
    coefficients: Vec<f64>,
    se: Vec<f64>,
    loglik: f64,
    null_loglik: f64,
    hat: Vec<f64>,
    profile_lower: Vec<f64>,
    profile_upper: Vec<f64>,
    profile_p: Vec<f64>,
    profile_p_precise: Vec<f64>,
    wald_lower: Vec<f64>,
    wald_upper: Vec<f64>,
    wald_p: Vec<f64>,
    flic: Vec<f64>,
    flic_weighted: Vec<f64>,
    flac: Maybe,
    test_columns: Option<Columns>,
    test_statistic: Option<f64>,
    test_df: Option<f64>,
    test_p: Option<f64>,
}

fn cases() -> Vec<Case> {
    let reference: Reference = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/firth.json"
    ));
    reference.cases
}

fn design(case: &Case) -> Mat<f64> {
    Mat::from_fn(case.x.len(), case.x[0].len(), |i, j| case.x[i][j])
}

fn data<'a>(case: &'a Case, x: &'a Mat<f64>) -> GlmData<'a> {
    GlmData::builder(x.as_ref(), &case.y)
        .weights(CaseWeights::new(&case.weights).unwrap())
        .build()
        .unwrap()
}

/// Tracks the largest ratio of a deviation to its tolerance.
struct Worst(f64, String);

impl Worst {
    #[track_caller]
    fn check(&mut self, what: &str, got: f64, want: f64, tol: f64) {
        let ratio = (got - want).abs() / tol;
        if ratio > self.0 {
            *self = Worst(ratio, what.to_owned());
        }
        assert!(
            ratio <= 1.0,
            "{what}: {got} against {want}, tolerance {tol}"
        );
    }
}

#[test]
fn firth_matches_logistf() {
    let mut worst = Worst(0.0, String::new());
    for case in &cases() {
        let x = design(case);
        let data = data(case, &x);
        let fit: FirthFit = Firth::default().fit_data(&data).unwrap();
        let level = Level::confidence(case.level).unwrap();
        let name = &case.name;
        let se = fit.standard_errors();
        // Both sides iterate until the step is below 1e-10 (here) or 1e-12
        // (R); Newton's method converges quadratically, so the estimates
        // agree to far less than the last step, and 1e-9 (1 + |β|) bounds
        // it with a margin. The standard errors, hat values and Wald
        // results are smooth functions of the estimates and inherit that
        // error relative to their size, and the log-likelihoods, at a
        // maximum, only its square.
        for j in 0..se.len() {
            let tol = 1e-9 * (1.0 + case.coefficients[j].abs());
            worst.check(
                &format!("{name} β{j}"),
                fit.estimates()[j],
                case.coefficients[j],
                tol,
            );
            worst.check(
                &format!("{name} se{j}"),
                se[j],
                case.se[j],
                1e-8 * case.se[j],
            );
        }
        for (i, (&h, &want)) in fit.hat().iter().zip(&case.hat).enumerate() {
            worst.check(&format!("{name} hat{i}"), h, want, 1e-8 * want + 1e-15);
        }
        let ll_tol = 1e-12 * case.loglik.abs();
        worst.check(&format!("{name} loglik"), fit.loglik(), case.loglik, ll_tol);
        worst.check(
            &format!("{name} null loglik"),
            fit.null_loglik(),
            case.null_loglik,
            1e-12 * case.null_loglik.abs(),
        );

        for (j, (ci, test)) in fit
            .wald_intervals(level)
            .iter()
            .zip(fit.wald_tests())
            .enumerate()
        {
            let tol = 1e-8 * (1.0 + case.wald_lower[j].abs());
            worst.check(
                &format!("{name} wald lower {j}"),
                ci.lower.unwrap(),
                case.wald_lower[j],
                tol,
            );
            let tol = 1e-8 * (1.0 + case.wald_upper[j].abs());
            worst.check(
                &format!("{name} wald upper {j}"),
                ci.upper.unwrap(),
                case.wald_upper[j],
                tol,
            );
            let p = test.p_value().unwrap();
            worst.check(
                &format!("{name} wald p {j}"),
                p,
                case.wald_p[j],
                1e-7 * case.wald_p[j],
            );
        }

        // The profile limits: R's search stops on the penalised likelihood
        // to 1e-12 and this crate's to 1e-8 standard errors, with every
        // constrained fit to 1e-10, which moves the statistic by about
        // 1e-10 and a limit by that over its slope, about `2 z_c / se`.
        let profiles = fit.profile_intervals_data(&data, level).unwrap();
        for (j, ci) in profiles.iter().enumerate() {
            let tol = 2e-8 * se[j];
            worst.check(
                &format!("{name} profile lower {j}"),
                ci.lower.unwrap(),
                case.profile_lower[j],
                tol,
            );
            worst.check(
                &format!("{name} profile upper {j}"),
                ci.upper.unwrap(),
                case.profile_upper[j],
                tol,
            );
            // The penalised likelihood ratio test of β_j = 0: a statistic
            // from two log-likelihoods each within about 1e-10 of their
            // maxima, which moves the p-value by about half that relative to
            // itself. logistf's `prob` stops its constrained fit earlier on
            // the separated table, by 8e-4 of the p-value, so it is compared
            // more loosely, and the maximum found precisely in R tightly.
            let test = fit.likelihood_ratio_test_data(&data, &[j]).unwrap();
            let p = test.p_value().unwrap();
            let precise = case.profile_p_precise[j];
            worst.check(&format!("{name} profile p {j}"), p, precise, 1e-7 * precise);
            assert!(
                (p - case.profile_p[j]).abs() <= 1e-3 * p,
                "{name} logistf p {j}"
            );
        }

        if let (Some(columns), Some(statistic)) = (&case.test_columns, case.test_statistic) {
            let columns = match columns {
                Columns::One(j) => vec![*j],
                Columns::Many(js) => js.clone(),
            };
            let test = fit.likelihood_ratio_test_data(&data, &columns).unwrap();
            worst.check(
                &format!("{name} test"),
                test.statistic().unwrap(),
                statistic,
                1e-8,
            );
            assert_eq!(test.df(), case.test_df);
            let p = test.p_value().unwrap();
            worst.check(&format!("{name} test p"), p, case.test_p.unwrap(), 1e-7 * p);
        }

        // FLIC and FLAC refit by maximum likelihood to a relative change of
        // the deviance of 1e-10, near which Newton's method has converged
        // quadratically.
        // logistf refits the FLIC intercept without the weights, which
        // leaves the weighted mean of the predictions off the weighted
        // proportion; the reference refits it with them, and agrees with
        // logistf on unweighted data.
        let flic = fit.flic_data(&data).unwrap();
        for (j, (&got, &want)) in flic.iter().zip(&case.flic_weighted).enumerate() {
            worst.check(
                &format!("{name} flic {j}"),
                got,
                want,
                1e-8 * (1.0 + want.abs()),
            );
        }
        if case.weights.iter().all(|&w| w == 1.0) {
            // logistf's own refit stops at glm's default tolerance, 1e-8.
            for (j, (&got, &want)) in flic.iter().zip(&case.flic).enumerate() {
                worst.check(
                    &format!("{name} logistf flic {j}"),
                    got,
                    want,
                    1e-8 * (1.0 + want.abs()),
                );
            }
        }
        if let Maybe::Values(flac_r) = &case.flac {
            let augmented = fit.flac_data(&data).unwrap();
            for (j, (&got, &want)) in augmented.iter().zip(flac_r).enumerate() {
                worst.check(
                    &format!("{name} flac {j}"),
                    got,
                    want,
                    1e-8 * (1.0 + want.abs()),
                );
            }
        }
    }
    println!(
        "largest deviation {:.3} of its tolerance, at {}",
        worst.0, worst.1
    );
}

#[test]
fn bad_input_is_refused() {
    let case = cases().into_iter().nth(2).unwrap();
    let x = design(&case);
    let data = data(&case, &x);
    let fit = Firth::default().fit_data(&data).unwrap();
    let mut y = case.y.clone();
    y[0] = 1.5;
    let bad = GlmData::builder(x.as_ref(), &y).build().unwrap();
    assert_eq!(
        Error::from(Firth::default().fit_data(&bad).unwrap_err()),
        Error::Response { row: 0, value: 1.5 }
    );
    let settings = Firth::default().tolerance(0.0);
    assert!(matches!(
        settings.fit_data(&data).map_err(Error::from),
        Err(Error::Input(_))
    ));
    assert!(matches!(
        fit.likelihood_ratio_test_data(&data, &[7]),
        Err(Error::Input(_))
    ));
    assert!(matches!(
        fit.likelihood_ratio_test_data(&data, &[]),
        Err(Error::Input(_))
    ));
    y[0] = 1.0 - case.y[0];
    let other = GlmData::builder(x.as_ref(), &y)
        .weights(CaseWeights::new(&case.weights).unwrap())
        .build()
        .unwrap();
    assert_eq!(fit.flic_data(&other).unwrap_err(), Error::OtherData);
    // An aliased column leaves the information matrix singular.
    let doubled = Mat::from_fn(x.nrows(), 4, |i, j| x[(i, j.min(2))]);
    let aliased = GlmData::builder(doubled.as_ref(), &case.y).build().unwrap();
    assert_eq!(
        Error::from(Firth::default().fit_data(&aliased).unwrap_err()),
        Error::Singular
    );
}
