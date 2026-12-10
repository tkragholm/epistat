//! `frailty::lognormal::fit` against `coxme::coxme` with `(1 | cluster)` and
//! `survival::coxph` with `frailty(cluster, distribution = "gaussian")`
//! (`tests/data/frailty_lognormal.R`), on the data sets of
//! `tests/data/frailty.json`.
//!
//! Deviations of the coefficients and the log frailties are measured in
//! standard errors: R's for the coefficients, and for a log frailty the square
//! root of `frailty_variances`. With `eps = 1e-12` the stopping rule R ran
//! with, a relative change of the log likelihood `l`, the bound `b` in those
//! units is:
//!
//! * for the whole information (`coxme` dense, `coxph` with `sparse =
//!   FALSE`): Newton's method converges quadratically, so the step before the
//!   last, at most `sqrt(2 eps |l|)` standard errors, leaves an error of the
//!   order of its square, `b = 2 eps (1 + |l|)`, plus `1e-9` for our own
//!   stopping rule, a decrement below `1e-10` before a last full step;
//! * for `coxme`'s sparse form, whose steps use the diagonal of the frailty
//!   block and converge linearly at a rate of at most a half, the distance
//!   left in `l` is at most the last change, so `b = sqrt(2 eps (1 + |l|))`.
//!
//! A covariance entry is compared relative to the largest diagonal entry with
//! the bound `b + 1e-10`, the last term for the conjugate gradient solve. The
//! penalised likelihood is stationary, so it differs by at most
//! `b^2 (p + G) / 2`. The partial likelihood is not stationary in the log
//! frailties, whose gradient there is the penalty's `b_i / sigma^2`, so it
//! may differ by `b` times the sum of `|b_i| / sigma^2` times a standard
//! error. The log determinant of the integrated likelihood is not stationary
//! either: a change of the parameters by `b` standard errors changes the risk
//! scores by about `b` relative and each of the `G` eigenvalues of the
//! frailty block by as much, so the integrated likelihood may differ by
//! `G b` more. Each value also carries rounding of `1e-12 (1 + |l|)`.

use crate::common::lognormal_fit as fit;
use epistat_core::Fitted;
use epistat_kernels::math;
use epistat_linalg::Mat;
use epistat_survival::CoxTies;
use epistat_survival::engine::SurvBuf;
use epistat_survival::frailty::ThetaInterval;
use epistat_survival::frailty::ThetaStatus;
use epistat_survival::frailty::lognormal::{Criterion, LogDeterminant, LogNormalFit, Variance};
use epistat_testkit::load_json;
use serde::Deserialize;
use std::collections::BTreeMap;

const R_EPS: f64 = 1e-12;

#[derive(Deserialize)]
struct Versions {
    r: String,
    coxme: String,
    bdsmatrix: String,
}

#[derive(Deserialize)]
struct Dataset {
    time: Vec<f64>,
    start: Vec<f64>,
    status: Vec<f64>,
    x1: Vec<f64>,
    x2: Vec<f64>,
    cluster: Vec<f64>,
    stratum: Vec<f64>,
    weight: Vec<f64>,
    offset: Vec<f64>,
}

#[derive(Deserialize)]
struct Datasets {
    datasets: BTreeMap<String, Dataset>,
}

#[derive(Deserialize)]
struct RFit {
    name: String,
    dataset: String,
    ties: String,
    #[serde(default)]
    sparse: bool,
    variance: f64,
    coef: Vec<f64>,
    var: Vec<f64>,
    frail: Vec<f64>,
    integrated: Option<f64>,
    penalised: Option<f64>,
    partial: f64,
}

#[derive(Deserialize)]
struct REstimate {
    name: String,
    dataset: String,
    ties: String,
    sparse: bool,
    restricted: bool,
    variance: f64,
    integrated: f64,
}

#[derive(Deserialize)]
struct Reference {
    versions: Versions,
    fits: Vec<RFit>,
    seconds: Vec<RFit>,
    estimates: Vec<REstimate>,
}

fn reference() -> (Reference, BTreeMap<String, Dataset>) {
    let r: Reference = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/frailty_lognormal.json"
    ));
    let d: Datasets = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/frailty.json"
    ));
    (r, d.datasets)
}

fn ties(name: &str) -> CoxTies {
    if name == "breslow" {
        CoxTies::Breslow
    } else {
        CoxTies::Efron
    }
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "statuses, clusters and strata are small whole numbers written by R as doubles"
)]
fn run(
    d: &Dataset,
    ties: CoxTies,
    variance: Variance,
    criterion: Criterion,
    sparse: bool,
) -> LogNormalFit {
    let n = d.time.len();
    let status: Vec<i32> = d.status.iter().map(|&s| s as i32).collect();
    let mut b = SurvBuf::builder(d.time.clone(), status)
        .cluster(d.cluster.iter().map(|&c| c as u32).collect());
    if d.start.iter().any(|&s| s > 0.0) {
        b = b.entry(d.start.clone());
    }
    if d.stratum.iter().any(|&s| s != 0.0) {
        b = b.strata(d.stratum.iter().map(|&s| s as u32).collect());
    }
    if d.weight.iter().any(|&w| w - 1.0 != 0.0) {
        b = b.weights(d.weight.clone());
    }
    if d.offset.iter().any(|&o| o != 0.0) {
        b = b.offset(d.offset.clone());
    }
    let buf = b.build().unwrap();
    let x = Mat::from_fn(n, 2, |i, j| [d.x1[i], d.x2[i]][j]);
    let opts = crate::common::lognormal()
        .ties(ties)
        .variance(variance)
        .criterion(criterion)
        .log_determinant(if sparse {
            LogDeterminant::Diagonal
        } else {
            LogDeterminant::Exact
        })
        .variance_tolerance(1e-9)
        .variance_interval(ThetaInterval::None);
    fit(&buf.as_data(), x.as_ref(), &opts).unwrap()
}

/// The worst ratio of a deviation to its bound over the checks of one fit.
struct Worst {
    name: String,
    ratio: f64,
    what: &'static str,
}

impl Worst {
    fn check(&mut self, what: &'static str, deviation: f64, bound: f64) {
        let ratio = deviation / bound;
        assert!(
            ratio <= 1.0,
            "{}: {what} deviates by {deviation:e}, bound {bound:e}",
            self.name
        );
        if ratio > self.ratio {
            self.ratio = ratio;
            self.what = what;
        }
    }
}

#[expect(clippy::cast_precision_loss, reason = "parameter counts are small")]
fn compare_fit(f: &RFit, got: &LogNormalFit) -> Worst {
    let mut worst = Worst {
        name: f.name.clone(),
        ratio: 0.0,
        what: "",
    };
    let l = f.partial.abs();
    let rounding = 1e-12 * (1.0 + l);
    let b = if f.sparse {
        (2.0 * R_EPS * (1.0 + l)).sqrt()
    } else {
        2.0 * R_EPS * (1.0 + l) + 1e-9
    };
    let (p, g) = (2usize, f.frail.len());
    for a in 0..p {
        let se = f.var[a * p + a].sqrt();
        worst.check(
            "coefficient",
            (got.estimates()[a].unwrap() - f.coef[a]).abs() / se,
            b,
        );
    }
    let frail_se: Vec<f64> = got
        .frailty_variances()
        .iter()
        .map(|v| v.unwrap().sqrt())
        .collect();
    for ((w, &want), se) in got.frailties().iter().zip(&f.frail).zip(&frail_se) {
        worst.check("log frailty", (w.unwrap() - want).abs() / se, b);
    }
    let cov = if f.sparse {
        &got.diagonal_covariance()
    } else {
        &got.covariance()
    };
    let scale = f.var[0].abs().max(f.var[3].abs());
    for (c, &want) in cov.as_slice().iter().zip(&f.var) {
        worst.check("var", (c.unwrap() - want).abs() / scale, b + 1e-10);
    }
    let slope: f64 = got
        .frailties()
        .iter()
        .zip(&frail_se)
        .map(|(w, se)| w.unwrap().abs() / f.variance * se)
        .sum();
    worst.check(
        "partial log likelihood",
        (got.log_partial_likelihood() - f.partial).abs(),
        b * slope + rounding,
    );
    let stationary = 0.5 * b * b * (p + g) as f64;
    if let Some(ppl) = f.penalised {
        worst.check(
            "penalised log likelihood",
            (got.penalised_log_likelihood() - ppl).abs(),
            stationary + rounding,
        );
    }
    if let Some(ipl) = f.integrated {
        worst.check(
            "integrated log likelihood",
            (got.integrated_log_likelihood() - ipl).abs(),
            g as f64 * b + stationary + rounding,
        );
    }
    worst
}

#[test]
fn fits_equal_coxme_and_coxph() {
    let (r, datasets) = reference();
    assert_eq!(r.versions.coxme, "2.2.22");
    println!(
        "{}, coxme {}, bdsmatrix {}",
        r.versions.r, r.versions.coxme, r.versions.bdsmatrix
    );
    for f in r.fits.iter().chain(&r.seconds) {
        let d = &datasets[&f.dataset];
        let got = run(
            d,
            ties(&f.ties),
            Variance::Fixed(f.variance),
            Criterion::MaximumLikelihood,
            f.sparse,
        );
        assert!(got.diagnostics().converged().unwrap(), "{}", f.name);
        assert_eq!(got.variance_status(), ThetaStatus::Fixed);
        let worst = compare_fit(f, &got);
        println!("{:36} worst {:.3} ({})", f.name, worst.ratio, worst.what);
    }
}

/// The maximum of the integrated likelihood, and of the restricted criterion,
/// agrees with `optimize` run on `coxme`'s to `1e-9` on `log sigma^2`. Near the maximum the integrated
/// likelihood `f` is quadratic in `t = log sigma^2`, so the two maxima agree
/// in `f` to the error of R's fits, and in `t` to the square root of twice
/// that over the curvature `-f''`, which is estimated from fits at
/// `t +- 0.05`. R's error in `f` is the rounding `2e-12 (1 + |f|)` for the
/// whole information, and for the sparse form the bound of
/// [`compare_fit`] for the integrated likelihood, `G b + b^2 (p + G) / 2`.
#[expect(clippy::cast_precision_loss, reason = "parameter counts are small")]
#[test]
fn estimates_equal_optimize() {
    let (r, datasets) = reference();
    for e in &r.estimates {
        let d = &datasets[&e.dataset];
        let criterion = if e.restricted {
            Criterion::Restricted
        } else {
            Criterion::MaximumLikelihood
        };
        let got = run(d, ties(&e.ties), Variance::Estimated, criterion, e.sparse);
        assert_eq!(got.variance_status(), ThetaStatus::Interior, "{}", e.name);
        let m = got.integrated_log_likelihood();
        let mut noise = 2e-12 * (1.0 + m.abs());
        if e.sparse {
            let b = (2.0 * R_EPS * (1.0 + m.abs())).sqrt();
            let g = got.n_clusters() as f64;
            noise += g * b + 0.5 * b * b * (2.0 + g);
        }
        assert!(
            (m - e.integrated).abs() <= noise,
            "{}: {m} {}",
            e.name,
            e.integrated
        );
        let h = 0.05;
        let at = |t: f64| {
            run(
                d,
                ties(&e.ties),
                Variance::Fixed(math::exp(t)),
                criterion,
                e.sparse,
            )
            .integrated_log_likelihood()
        };
        let t = math::ln(got.variance());
        let curvature = -(at(t + h) - 2.0 * m + at(t - h)) / (h * h);
        assert!(curvature > 0.0, "{}", e.name);
        let bound = (2.0 * noise / curvature).sqrt() + 1e-8;
        let dt = (t - math::ln(e.variance)).abs();
        assert!(
            dt <= bound,
            "{}: variance {} {}, bound on log {bound:e}",
            e.name,
            got.variance(),
            e.variance
        );
        let lr = got.likelihood_ratio().unwrap();
        assert!(
            (lr.statistic() - 2.0 * (m - got.cox_log_likelihood())).abs() <= 1e-9 * (1.0 + m.abs())
        );
        println!(
            "{:36} variance {:.9} vs {:.9} (bound on log {bound:.1e}), integrated {:.3e}",
            e.name,
            got.variance(),
            e.variance,
            m - e.integrated
        );
    }
}
