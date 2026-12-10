//! Hurdle and zero-inflated count models checked against `pscl::hurdle` and
//! `pscl::zeroinfl` (pscl 1.5.9), Poisson and negative binomial, with an
//! offset in the count part and frequency weights.

use epistat_core::{CaseWeights, Fitted, Tidy};
use epistat_glm::engine::GlmData;
use epistat_glm::{CountDist, Hurdle, ZeroCountFit, ZeroInfl};
use epistat_linalg::Mat;
use epistat_testkit::load_json;
use serde::Deserialize;

#[derive(Deserialize)]
struct Reference {
    x: Vec<Vec<f64>>,
    z: Vec<Vec<f64>>,
    offset: Vec<f64>,
    new_x: Vec<Vec<f64>>,
    new_z: Vec<Vec<f64>>,
    new_offset: Vec<f64>,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    model: String,
    dist: String,
    y: Vec<f64>,
    weights: Option<Vec<f64>>,
    count: Vec<f64>,
    zero: Vec<f64>,
    se: Vec<f64>,
    theta: Option<f64>,
    se_log_theta: Option<f64>,
    loglik: f64,
    df: usize,
    aic: f64,
    bic: f64,
    fitted: Vec<f64>,
    predict: Predict,
}

#[derive(Deserialize)]
struct Predict {
    response: Vec<f64>,
    count: Vec<f64>,
    zero: Vec<f64>,
    prob0: Vec<f64>,
}

fn reference() -> Reference {
    load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/zeroinfl.json"
    ))
}

fn matrix(rows: &[Vec<f64>]) -> Mat<f64> {
    Mat::from_fn(rows.len(), rows[0].len(), |i, j| rows[i][j])
}

fn fit(r: &Reference, case: &Case, x: &Mat<f64>, z: &Mat<f64>) -> ZeroCountFit {
    let dist = if case.dist == "negbin" {
        CountDist::NegBin
    } else {
        CountDist::Poisson
    };
    let mut count = GlmData::builder(x.as_ref(), &case.y).offset(&r.offset);
    let mut zero = GlmData::builder(z.as_ref(), &case.y);
    if let Some(w) = &case.weights {
        count = count.weights(CaseWeights::new(w).unwrap());
        zero = zero.weights(CaseWeights::new(w).unwrap());
    }
    let (count, zero) = (count.build().unwrap(), zero.build().unwrap());
    if case.model == "hurdle" {
        Hurdle::new(dist).fit_data(&count, &zero).unwrap()
    } else {
        ZeroInfl::new(dist).fit_data(&count, &zero).unwrap()
    }
}

#[test]
fn hurdle_and_zero_inflated_fits_match_pscl() {
    let r = reference();
    let (x, z) = (matrix(&r.x), matrix(&r.z));
    let (new_x, new_z) = (matrix(&r.new_x), matrix(&r.new_z));
    let mut worst = [0.0_f64; 4];
    for case in &r.cases {
        let label = format!("{} {}", case.model, case.dist);
        let fit = fit(&r, case, &x, &z);
        // pscl stops BFGS at a relative change of the log likelihood of
        // reltol = 1e-14 (set in the script), about 2e-11 absolute here, which
        // leaves it within sqrt(2 * 2e-11), about 1e-5, standard errors of
        // the maximum; Newton's method here stops within 1e-10 of a standard
        // error. Coefficients are compared in standard errors with 1e-4.
        let se = fit.covariance().standard_errors();
        for (j, (got, want)) in fit
            .count()
            .iter()
            .chain(fit.zero())
            .zip(case.count.iter().chain(&case.zero))
            .enumerate()
        {
            let d = (got - want).abs() / case.se[j];
            worst[0] = worst[0].max(d);
            assert!(d < 1e-4, "{label} coefficient {j}: {got} against {want}");
        }
        // The log likelihood at the two points differs by the same 2e-11
        // absolute, below 1e-12 relative.
        let d = (fit.log_likelihood() - case.loglik).abs() / case.loglik.abs();
        worst[1] = worst[1].max(d);
        assert!(d < 1e-12, "{label} log likelihood {d:e}");
        // pscl's covariance is the inverse of a Hessian from central
        // differences of the analytic gradient with step 1e-3, whose error
        // is h^2/6 times the third derivative, about 2e-7 relative for these
        // likelihoods, plus the 1e-5 standard errors between the two points
        // times the relative change of the Hessian per standard error, about
        // 1/sqrt(n) = 0.05. 1e-5 relative covers both.
        for (j, want) in case.se.iter().enumerate() {
            let d = (se[j].unwrap() - want).abs() / want;
            worst[2] = worst[2].max(d);
            assert!(d < 1e-5, "{label} se {j}: {d:e} {:?} {want}", se[j]);
        }
        if let Some(theta) = case.theta {
            let d = (fit.theta().unwrap() - theta).abs() / (theta * case.se_log_theta.unwrap());
            assert!(d < 1e-4, "{label} theta {d:e}");
            let d = (fit.log_theta_se().unwrap() - case.se_log_theta.unwrap()).abs()
                / case.se_log_theta.unwrap();
            assert!(d < 1e-5, "{label} se of ln theta {d:e}");
        } else {
            assert!(fit.theta().is_none() && fit.log_theta_se().is_none());
        }
        let glance = fit.glance();
        assert_eq!(fit.n_parameters(), case.df, "{label}");
        assert!(
            (glance.aic.unwrap() - case.aic).abs() < 1e-12 * case.aic,
            "{label} AIC"
        );
        assert!(
            (glance.bic.unwrap() - case.bic).abs() < 1e-12 * case.bic,
            "{label} BIC"
        );
        // Predictions are smooth in the coefficients, so they agree to the
        // coefficients' 1e-4 standard errors, below 1e-5 relative here.
        let check = |got: &[f64], want: &[f64], what: &str, worst: &mut f64| {
            for (g, w) in got.iter().zip(want) {
                let d = (g - w).abs() / w.abs();
                *worst = worst.max(d);
                assert!(d < 1e-5, "{label} {what}: {g} against {w}");
            }
        };
        check(&fit.fitted()[..10], &case.fitted, "fitted", &mut worst[3]);
        let p = fit
            .predict(new_x.as_ref(), new_z.as_ref(), Some(&r.new_offset), None)
            .unwrap();
        check(&p.mean, &case.predict.response, "mean", &mut worst[3]);
        check(&p.count_mean, &case.predict.count, "count", &mut worst[3]);
        check(
            &p.probability_zero,
            &case.predict.prob0,
            "P(Y = 0)",
            &mut worst[3],
        );
        if case.model == "zeroinfl" {
            check(&p.zero_part, &case.predict.zero, "zero", &mut worst[3]);
        }
        let table = fit.tidy().unwrap();
        assert_eq!(table.len(), fit.count().len() + fit.zero().len());
        assert!(table.get("count_x1").is_some() && table.get("zero_x0").is_some());
    }
    eprintln!(
        "largest deviation: coefficients {:e} standard errors, log likelihood {:e}, \
         standard errors {:e}, predictions {:e} relative",
        worst[0], worst[1], worst[2], worst[3]
    );
}
