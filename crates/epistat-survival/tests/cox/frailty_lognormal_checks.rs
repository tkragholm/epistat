//! Edge cases of `frailty::lognormal::fit`: what is refused, an aliased
//! column, a variance of 0 as the Cox model, the boundary and singleton ends
//! of the search, the profile-likelihood interval, and the coefficient table.

use epistat_core::{Classify, ErrorKind, Tidy};
use epistat_linalg::Mat;
use epistat_rng::Stream;
use epistat_stats::dist::chi_square::quantile as chi_square_quantile;
use epistat_survival::cox::Ties;
use epistat_survival::frailty::ThetaStatus;
use epistat_survival::frailty::lognormal::{LogDeterminant, LogNormalOptions, Variance, fit};
use epistat_survival::{SurvBuf, SurvData};

struct Sim {
    time: Vec<f64>,
    status: Vec<i32>,
    cluster: Vec<u32>,
    x: Mat<f64>,
}

/// `g` clusters of 2 to 5 rows with normal log frailties of standard
/// deviation `sd`, a covariate of the row and one of the cluster.
fn simulate(g: usize, sd: f64, seed: u64) -> Sim {
    let mut rng = Stream::seeded(seed);
    let (mut time, mut status, mut cluster) = (Vec::new(), Vec::new(), Vec::new());
    let mut rows = Vec::new();
    for c in 0..g {
        let b = sd * rng.normal();
        let size = 2 + rng.below(4);
        let x2 = f64::from(u8::from(rng.below(2) == 0));
        for _ in 0..size {
            let x1 = rng.normal();
            let t = rng.exp1() / (0.2 * (b + 0.5 * x1 - 0.4 * x2).exp());
            let cens = rng.exp1() * 10.0;
            time.push((t.min(cens) * 10.0).ceil() / 10.0);
            status.push(i32::from(t <= cens));
            cluster.push(u32::try_from(c).unwrap());
            rows.push([x1, x2]);
        }
    }
    let x = Mat::from_fn(rows.len(), 2, |i, j| rows[i][j]);
    Sim {
        time,
        status,
        cluster,
        x,
    }
}

fn data(s: &Sim) -> SurvBuf {
    SurvBuf::builder(s.time.clone(), s.status.clone())
        .cluster(s.cluster.clone())
        .build()
        .unwrap()
}

fn fixed(variance: f64) -> LogNormalOptions {
    LogNormalOptions {
        variance: Variance::Fixed(variance),
        ..LogNormalOptions::default()
    }
}

#[test]
fn refuses_what_is_not_defined() {
    let s = simulate(20, 0.7, 1);
    let buf = data(&s);
    let d = buf.as_data();
    let kind = |r: Result<_, epistat_survival::Error>| r.map(|_| ()).unwrap_err().kind();
    let no_cluster = SurvData::builder(&s.time, &s.status).build().unwrap();
    assert!(fit(&no_cluster, s.x.as_ref(), &fixed(0.5)).is_err());
    let exact = LogNormalOptions {
        ties: Ties::Exact,
        ..fixed(0.5)
    };
    assert!(fit(&d, s.x.as_ref(), &exact).is_err());
    for v in [-0.1, f64::NAN, f64::INFINITY] {
        assert_eq!(kind(fit(&d, s.x.as_ref(), &fixed(v))), ErrorKind::Input);
    }
    for opts in [
        LogNormalOptions {
            tolerance: 0.0,
            ..fixed(0.5)
        },
        LogNormalOptions {
            max_iterations: 0,
            ..fixed(0.5)
        },
        LogNormalOptions {
            variance_tolerance: f64::NAN,
            ..LogNormalOptions::default()
        },
    ] {
        assert_eq!(kind(fit(&d, s.x.as_ref(), &opts)), ErrorKind::Input);
    }
    let short = Mat::from_fn(3, 2, |_, _| 0.0);
    assert!(fit(&d, short.as_ref(), &fixed(0.5)).is_err());
    let mut bad = s.x.clone();
    bad[(0, 0)] = f64::NAN;
    assert!(fit(&d, bad.as_ref(), &fixed(0.5)).is_err());
    let censored = vec![0; s.time.len()];
    let none = SurvBuf::builder(s.time.clone(), censored)
        .cluster(s.cluster.clone())
        .build()
        .unwrap();
    assert!(fit(&none.as_data(), s.x.as_ref(), &fixed(0.5)).is_err());
}

/// At a variance of 0 the fit is the Cox model (the gamma frailty's tests
/// compare that fit with `cox::fit`), and the integrated, penalised and
/// partial log likelihoods are one number.
#[test]
fn variance_zero_is_the_cox_model() {
    let s = simulate(40, 0.7, 2);
    let buf = data(&s);
    let got = fit(&buf.as_data(), s.x.as_ref(), &fixed(0.0)).unwrap();
    let l = got.log_partial_likelihood;
    assert_eq!(got.integrated_log_likelihood.to_bits(), l.to_bits());
    assert_eq!(got.penalised_log_likelihood.to_bits(), l.to_bits());
    assert_eq!(got.cox_log_likelihood.to_bits(), l.to_bits());
    assert!(got.frailties.iter().all(|b| b == &Some(0.0)));
}

#[test]
fn an_aliased_column_has_no_coefficient() {
    let s = simulate(30, 0.7, 3);
    let buf = data(&s);
    let x = Mat::from_fn(s.x.nrows(), 3, |i, j| s.x[(i, j.min(1))]);
    let got = fit(&buf.as_data(), x.as_ref(), &fixed(0.5)).unwrap();
    assert!(got.coefficients[0].is_some() && got.coefficients[1].is_some());
    assert_eq!(got.coefficients[2], None);
    assert_eq!(got.se[2], None);
    let reference = fit(&buf.as_data(), s.x.as_ref(), &fixed(0.5)).unwrap();
    assert_eq!(got.coefficients[..2], reference.coefficients[..]);
}

/// Without heterogeneity in the data the integrated likelihood rises towards
/// a variance of 0, and the estimate is the Cox model.
#[test]
fn no_heterogeneity_gives_the_boundary() {
    let s = simulate(60, 0.0, 4);
    let buf = data(&s);
    let got = fit(&buf.as_data(), s.x.as_ref(), &LogNormalOptions::default()).unwrap();
    assert_eq!(got.variance_status, ThetaStatus::Boundary);
    assert_eq!(got.variance.to_bits(), 0.0_f64.to_bits());
    assert!(got.frailties.iter().all(|b| b == &Some(0.0)));
    let lr = got.likelihood_ratio.unwrap();
    assert_eq!(lr.p_value.to_bits(), 1.0_f64.to_bits());
    let interval = got.variance_interval.unwrap();
    assert_eq!(interval.lower, Some(0.0));
    assert!(interval.upper.unwrap() > 0.0);
}

/// With one row per cluster the variance is not identified: the search
/// either ends on the boundary or is refused.
#[test]
fn singleton_clusters_are_not_identified() {
    let s = simulate(80, 1.0, 5);
    let n = s.time.len();
    let buf = SurvBuf::builder(s.time.clone(), s.status.clone())
        .cluster((0..u32::try_from(n).unwrap()).collect())
        .build()
        .unwrap();
    match fit(&buf.as_data(), s.x.as_ref(), &LogNormalOptions::default()) {
        Ok(f) => assert_eq!(f.variance_status, ThetaStatus::Boundary),
        Err(e) => assert!(
            matches!(e, epistat_survival::Error::NotIdentified { .. }),
            "{e}"
        ),
    }
}

/// The ends of the interval are where the integrated likelihood is `q / 2`
/// below its maximum. They are roots found to `1e-6` on `ln sigma^2`, where
/// the slope of the likelihood is of order 1 to 10, so the likelihood there
/// is within `1e-4` of the cut.
#[test]
fn the_interval_is_where_the_likelihood_drops_by_half_the_quantile() {
    let s = simulate(60, 0.8, 6);
    let buf = data(&s);
    let d = buf.as_data();
    let got = fit(&d, s.x.as_ref(), &LogNormalOptions::default()).unwrap();
    assert_eq!(got.variance_status, ThetaStatus::Interior);
    let interval = got.variance_interval.unwrap();
    let (lower, upper) = (interval.lower.unwrap(), interval.upper.unwrap());
    assert!(lower < got.variance && got.variance < upper);
    let cut = got.integrated_log_likelihood - 0.5 * chi_square_quantile(0.95, 1.0);
    for end in [lower, upper] {
        if end > 0.0 {
            let at = fit(&d, s.x.as_ref(), &fixed(end))
                .unwrap()
                .integrated_log_likelihood;
            assert!((at - cut).abs() <= 1e-4, "{end}: {at} {cut}");
        }
    }
    let lr = got.likelihood_ratio.unwrap();
    assert!(lr.statistic > 0.0 && lr.p_value < 0.5);
    assert!(got.history.len() > 3);
    assert!(got.history.iter().all(|h| h.converged));
}

/// The diagonal form of the log determinant is at least the exact one at the
/// same fit (Hadamard's inequality), so its integrated likelihood is at most
/// the exact form's, and the fits at a fixed variance are otherwise the same.
#[test]
fn the_diagonal_form_bounds_the_integrated_likelihood() {
    let s = simulate(40, 0.7, 7);
    let buf = data(&s);
    let d = buf.as_data();
    let exact = fit(&d, s.x.as_ref(), &fixed(0.5)).unwrap();
    let diagonal = fit(
        &d,
        s.x.as_ref(),
        &LogNormalOptions {
            log_determinant: LogDeterminant::Diagonal,
            ..fixed(0.5)
        },
    )
    .unwrap();
    assert_eq!(exact.coefficients, diagonal.coefficients);
    assert!(diagonal.integrated_log_likelihood <= exact.integrated_log_likelihood);
}

#[test]
fn the_table_has_the_model_based_covariance() {
    let s = simulate(30, 0.7, 8);
    let buf = data(&s);
    let got = fit(&buf.as_data(), s.x.as_ref(), &fixed(0.5)).unwrap();
    let table = got.tidy().unwrap();
    for (term, se) in table.terms().iter().zip(&got.se) {
        assert_eq!(term.estimate.unwrap().se, *se);
    }
}
