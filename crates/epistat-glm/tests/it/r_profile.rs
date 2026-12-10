//! Profile likelihood intervals against R 4.6.1's `confint()` on a `glm`,
//! and against the same limits found precisely in R, from
//! `tests/data/profile.json` and `tests/data/profile_separated.json`.

#![expect(clippy::float_cmp, reason = "infinite limits are compared exactly")]

use epistat_core::{CaseWeights, FitPolicy, Level};
use epistat_glm::GlmFit;
use epistat_glm::engine::GlmData;
use epistat_glm::profile::Profile;
use epistat_glm::{Error, Family, Glm, Link};
use epistat_linalg::Mat;
use epistat_testkit::load_json;
use serde::Deserialize;

#[derive(Deserialize)]
struct Reference {
    cases: Vec<Case>,
}

/// A number or R's `"inf"` and `"-inf"`.
#[derive(Deserialize)]
#[serde(untagged)]
enum Number {
    Finite(f64),
    Named(String),
}

impl Number {
    fn value(&self) -> f64 {
        match self {
            Self::Finite(v) => *v,
            Self::Named(s) if s == "inf" => f64::INFINITY,
            Self::Named(s) if s == "-inf" => f64::NEG_INFINITY,
            Self::Named(s) => panic!("unknown number {s}"),
        }
    }
}

#[derive(Deserialize)]
struct Case {
    name: String,
    family: String,
    link: String,
    x: Vec<Vec<f64>>,
    y: Vec<f64>,
    weights: Vec<f64>,
    offset: Vec<f64>,
    level: f64,
    deviance: f64,
    /// `NA` where `confint()` found no limit.
    r_lower: Vec<Option<Number>>,
    r_upper: Vec<Option<Number>>,
    lower: Vec<Number>,
    upper: Vec<Number>,
}

fn cases() -> Vec<Case> {
    let reference: Reference = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/profile.json"
    ));
    reference.cases
}

/// The cases of `profile.json` and of `profile_separated.json`, a dummy
/// without events whose other columns are profiled on the rows it does not
/// mark.
fn all_cases() -> Vec<Case> {
    let separated: Reference = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/profile_separated.json"
    ));
    cases().into_iter().chain(separated.cases).collect()
}

fn model(case: &Case) -> Glm {
    let family = match case.family.as_str() {
        "binomial" => Family::Binomial,
        "poisson" => Family::Poisson,
        "quasipoisson" => Family::QuasiPoisson,
        "Gamma" => Family::Gamma,
        "gaussian" => Family::Gaussian,
        "Negative Binomial(2.5)" => Family::NegativeBinomial { theta: 2.5 },
        other => panic!("unknown family {other}"),
    };
    let link = match case.link.as_str() {
        "logit" => Link::Logit,
        "probit" => Link::Probit,
        "log" => Link::Log,
        "identity" => Link::Identity,
        other => panic!("unknown link {other}"),
    };
    // The separated case is profiled to its infinite limit, so its fit is
    // accepted.
    Glm::new(family, link).policy(FitPolicy::strict().accept_separation())
}

fn design(case: &Case) -> Mat<f64> {
    Mat::from_fn(case.x.len(), case.x[0].len(), |i, j| case.x[i][j])
}

fn data<'a>(case: &'a Case, x: &'a Mat<f64>) -> GlmData<'a> {
    GlmData::builder(x.as_ref(), &case.y)
        .weights(CaseWeights::new(&case.weights).unwrap())
        .offset(&case.offset)
        .build()
        .unwrap()
}

fn options(case: &Case) -> Profile {
    Profile {
        level: Level::confidence(case.level).unwrap(),
        ..Profile::default()
    }
}

/// The tolerance against the precise reference, for a limit whose standard
/// error is `se`. Both sides solve `z(b) = ±z_c`, R to `1e-12` and this
/// crate to `1e-8 se`. The constrained fits stop at a relative change of
/// the deviance `D` of `1e-14` (R) and `1e-10` (here), and `se` is the
/// scale of the search, the smaller of the standard error and `1 + |β̂|`; Newton's method
/// converges quadratically, so the deviance is then far closer than that
/// to its minimum, but taking it as `1e-10 D` bounds the error of `z` by
/// `1e-10 D / (2 z_c φ)`, and that of `b` by it times `1 / z'(b)`, about
/// `se`. Twice the sum of the two is the tolerance.
fn tolerance(se: f64, deviance: f64, dispersion: f64, cutoff: f64) -> f64 {
    2.0 * se * (1e-8 + 1e-10 * deviance / (2.0 * cutoff * dispersion))
}

#[test]
fn profile_intervals_match_r() {
    let (mut worst_precise, mut worst_confint) = (0.0_f64, 0.0_f64);
    for case in &all_cases() {
        let x = design(case);
        let data = data(case, &x);
        let fit = model(case).fit_data(&data).unwrap();
        // The deviance of the fit as R found it, to R's own tolerance.
        assert!(
            (fit.deviance() - case.deviance).abs() <= 1e-7 * case.deviance,
            "{}",
            case.name
        );
        let got = fit.profile_intervals_data(&data, &options(case)).unwrap();
        let se = fit.standard_errors();
        let cutoff = epistat_stats::dist::Normal::STANDARD.quantile(0.5 + case.level / 2.0);
        let dispersion = fit.dispersion().unwrap();
        for (j, interval) in got.iter().enumerate() {
            let interval = interval.unwrap();
            let se = se[j].unwrap();
            let estimate = fit.estimates()[j].unwrap();
            let tol = tolerance(
                se.min(1.0 + estimate.abs()),
                fit.deviance(),
                dispersion,
                cutoff,
            );
            for (got, precise, confint) in [
                (interval.lower.unwrap(), &case.lower[j], &case.r_lower[j]),
                (interval.upper.unwrap(), &case.upper[j], &case.r_upper[j]),
            ] {
                let want = precise.value();
                if want.is_infinite() {
                    assert_eq!(got, want, "{} column {j}", case.name);
                    continue;
                }
                worst_precise = worst_precise.max((got - want).abs() / tol);
                assert!(
                    (got - want).abs() <= tol,
                    "{} column {j}: {got} against {want}, tolerance {tol}",
                    case.name
                );
                // confint() interpolates a spline through constrained fits
                // half a standard error apart; its error against the root
                // is that of the interpolation, below `1e-3 se` on these
                // smooth profiles.
                if let (false, Some(r)) = (case.name == "separated", confint) {
                    let r = r.value();
                    worst_confint = worst_confint.max((got - r).abs() / se);
                    assert!(
                        (got - r).abs() <= 1e-3 * se,
                        "{} column {j}: {got} against confint {r}",
                        case.name
                    );
                }
            }
        }
    }
    println!(
        "largest deviation {worst_precise:.3} of the tolerance from the precise limits, \
         {worst_confint:.2e} standard errors from confint"
    );
}

fn first_case() -> (Case, Mat<f64>) {
    let case = cases().into_iter().next().unwrap();
    let x = design(&case);
    (case, x)
}

fn fitted(case: &Case, x: &Mat<f64>) -> GlmFit {
    model(case).fit_data(&data(case, x)).unwrap()
}

#[test]
fn bad_input_is_refused() {
    let (case, x) = first_case();
    let data = data(&case, &x);
    let fit = fitted(&case, &x);
    let options = Profile::default();
    assert!(matches!(
        fit.profile_interval_data(&data, 9, &options),
        Err(Error::Input(_))
    ));
    let bad = Profile {
        tolerance: 0.0,
        ..Profile::default()
    };
    assert!(matches!(
        fit.profile_interval_data(&data, 1, &bad),
        Err(Error::Input(_))
    ));
    // Other data than the fit's.
    let mut y = case.y.clone();
    y[0] = if y[0] == 0.25 { 0.75 } else { 0.25 };
    let other = GlmData::builder(x.as_ref(), &y)
        .weights(CaseWeights::new(&case.weights).unwrap())
        .offset(&case.offset)
        .build()
        .unwrap();
    assert_eq!(
        fit.profile_interval_data(&other, 1, &options).unwrap_err(),
        Error::OtherData
    );
    // A ridge.
    let ridge = model(&case).ridge(0.5).fit_data(&data).unwrap();
    assert!(matches!(
        ridge.profile_interval_data(&data, 1, &options),
        Err(Error::Unsupported { .. })
    ));
}
