//! The instrumental variable estimators checked against R 4.6: `AER::ivreg`
//! with `vcov`, `sandwich::vcovHC` and `vcovCL` and `summary(fit, diagnostics =
//! TRUE)` for two-stage least squares and the Wald estimator, and two-stage
//! residual inclusion written out by hand with the stacked sandwich from a
//! numerical Jacobian and a bootstrap. See `data/iv.R` for the construction.
//!
//! # The tolerances
//!
//! The crate solves the normal equations by Cholesky, R by Householder QR.
//! The normal equations of a Gram matrix with 2-norm condition `kappa` solve to
//! a relative error of about `p kappa eps` (Higham 2002, section 20.4), so the
//! first-stage fitted values carry `l kappa_G eps` and the coefficients `p
//! kappa_A eps` on top, `kappa_G` and `kappa_A` the conditions of `W' Omega W`
//! and `X_hat' Omega X_hat` recorded by R. The coefficient bound is
//! `16 (p kappa_A + l kappa_G) eps` relative to `max(|beta|_inf, 1)`, the
//! factor 16 for the sums of `n` terms in blocks and R's own error, which is
//! smaller. A covariance is a product of the inverse and squared residuals, so
//! it gets twice the bound, relative to its largest entry.
//!
//! An F statistic is a difference of two residual sums divided by one of
//! them. Each sum has the relative error of its regression, `16 p kappa eps`
//! with the recorded condition of that design, and the difference amplifies it
//! by `RSS_0 / (RSS_0 - RSS_1)`, which is `1 / partial R^2` for the first
//! stage, `1 + df2 / (df1 F)` for Wu-Hausman, and `n / S` for Sargan. A
//! p-value is compared within the change of the survival function over the
//! statistic's interval, plus `1e-14` relative for the F and chi-square
//! functions of the two sides.
//!
//! The Wald estimator is a ratio of weighted means: `16 n eps` relative for
//! the sums of both sides.
//!
//! Two-stage residual inclusion fits the logistic second stage by IRLS from
//! R's start with R's stopping rule, so its coefficients differ by the bound
//! of the linear algebra, `16 (p kappa_I + l kappa_G) eps` with the condition
//! `kappa_I` of the second-stage information. The reference covariance is
//! the stacked sandwich with a Richardson Jacobian; it was computed with steps
//! `1e-4` and `1e-3`, and four times their largest relative difference bounds
//! its error. The bootstrap standard errors, with `B = 2000`, are compared
//! within four Monte Carlo errors of a standard deviation, `4 se / sqrt(2 (B -
//! 1))`.

use epistat_causal::iv::{
    IvInput, IvOptions, TsriOptions, TwoSls, WaldInput, WaldOptions, tsri, two_sls, wald_iv,
};
use epistat_causal::{CaseWeights, Covariance};
use epistat_core::{Reference, Test, Tidy, VarianceKind};
use epistat_glm::Family;
use epistat_inference::sandwich::SandwichAdjustment;
use epistat_linalg::Mat;
use epistat_testkit::load_json;
use serde::Deserialize;

const EPS: f64 = f64::EPSILON;

#[derive(Deserialize)]
struct Versions {
    r: String,
    #[serde(rename = "AER")]
    aer: String,
    sandwich: String,
}

#[derive(Deserialize)]
struct Diagnostic {
    df1: f64,
    df2: Option<f64>,
    statistic: Option<f64>,
    p: Option<f64>,
}

#[derive(Deserialize)]
struct Tsls {
    name: String,
    y: Vec<f64>,
    endogenous: Vec<Vec<f64>>,
    exogenous: Vec<Vec<f64>>,
    instruments: Vec<Vec<f64>>,
    weights: Option<Vec<f64>>,
    cluster: Option<Vec<u32>>,
    coefficients: Vec<f64>,
    vcov: Vec<Vec<f64>>,
    sigma: f64,
    df_residual: usize,
    kappa_a: f64,
    kappa_g: f64,
    kappa_h: f64,
    diagnostics: Vec<Diagnostic>,
    sargan_uncentered: f64,
    hc0: Vec<Vec<f64>>,
    hc1: Vec<Vec<f64>>,
}

#[derive(Deserialize)]
struct WaldCase {
    weights: Option<Vec<f64>>,
    cluster: Option<Vec<u32>>,
    effect: f64,
    se: f64,
    dy: f64,
    da: f64,
}

#[derive(Deserialize)]
struct Wald {
    y: Vec<f64>,
    a: Vec<f64>,
    z: Vec<u8>,
    cases: Vec<WaldCase>,
}

#[derive(Deserialize)]
struct TsriCase {
    weights: Option<Vec<f64>>,
    cluster: Option<Vec<u32>>,
    coefficients: Vec<f64>,
    kappa_i: f64,
    kappa_g: f64,
    covariance: Vec<Vec<f64>>,
    covariance_alt: Vec<Vec<f64>>,
    naive: Vec<Vec<f64>>,
    boot_b: Option<f64>,
    boot_se: Option<Vec<f64>>,
}

#[derive(Deserialize)]
struct TsriData {
    y: Vec<f64>,
    a: Vec<f64>,
    x: Vec<f64>,
    z1: Vec<f64>,
    z2: Vec<f64>,
    cases: Vec<TsriCase>,
}

#[derive(Deserialize)]
struct Reference_ {
    versions: Versions,
    tsls: Vec<Tsls>,
    wald: Wald,
    tsri: TsriData,
}

fn reference() -> Reference_ {
    load_json(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/iv.json"))
}

fn matrix(rows: &[Vec<f64>], n: usize) -> Mat<f64> {
    let k = rows.first().map_or(0, Vec::len);
    Mat::from_fn(n, k, |i, j| rows[i][j])
}

fn max_abs(m: &[Vec<f64>]) -> f64 {
    m.iter().flatten().fold(0.0_f64, |a, &b| a.max(b.abs()))
}

/// The largest difference of a covariance from R's, relative to R's largest
/// entry.
fn covariance_deviation(got: &Covariance, want: &[Vec<f64>]) -> f64 {
    let scale = max_abs(want);
    let mut worst = 0.0_f64;
    for (i, row) in want.iter().enumerate() {
        for (j, &w) in row.iter().enumerate() {
            let g = got.get(i, j).expect("a defined covariance");
            worst = worst.max((g - w).abs() / scale);
        }
    }
    worst
}

/// A statistic within `relative` of R's, and its p-value within the change of
/// `sf` over that interval plus `1e-14` relative.
fn assert_test(what: &str, got: &Test, want: &Diagnostic, relative: f64, sf: impl Fn(f64) -> f64) {
    let (s, w) = (
        got.statistic.expect("a statistic"),
        want.statistic.expect("R's statistic"),
    );
    assert!(
        (s - w).abs() <= relative * w.abs(),
        "{what}: statistic {s} against {w}, tolerance {relative} relative"
    );
    assert_eq!(got.df, Some(want.df1), "{what}: df1");
    if let Reference::F { df2 } = got.distribution {
        assert_eq!(Some(df2), want.df2, "{what}: df2");
    }
    let (p, pw) = (
        got.p_value.expect("a p-value"),
        want.p.expect("R's p-value"),
    );
    let spread = (sf(w * (1.0 - relative)) - sf(w * (1.0 + relative))).abs();
    assert!(
        (p - pw).abs() <= spread + 1e-14 * pw,
        "{what}: p {p} against {pw}, tolerance {spread}"
    );
}

fn fit(s: &Tsls, adjustment: SandwichAdjustment) -> TwoSls {
    let n = s.y.len();
    let (x1, x0, z1) = (
        matrix(&s.endogenous, n),
        matrix(&s.exogenous, n),
        matrix(&s.instruments, n),
    );
    let input = IvInput {
        outcome: &s.y,
        endogenous: x1.as_ref(),
        exogenous: x0.as_ref(),
        instruments: z1.as_ref(),
        weight: s
            .weights
            .as_deref()
            .map(|w| CaseWeights::new(w).expect("weights")),
        cluster: s.cluster.as_deref(),
    };
    two_sls(
        &input,
        &IvOptions {
            adjustment,
            ..IvOptions::default()
        },
    )
    .expect("two_sls")
}

#[test]
fn two_stage_least_squares_matches_aer() {
    let r = reference();
    assert!(r.versions.r.starts_with("R version 4."), "{}", r.versions.r);
    assert!(!r.versions.aer.is_empty() && !r.versions.sandwich.is_empty());
    let f = |x: f64, d1: f64, d2: f64| epistat_stats::dist::f::sf(x, d1, d2);
    for s in &r.tsls {
        let name = &s.name;
        let (k, l) = (
            s.coefficients.len(),
            s.exogenous[0].len() + s.instruments[0].len(),
        );
        let k1 = s.endogenous[0].len();
        let bound = 16.0 * (k as f64 * s.kappa_a + l as f64 * s.kappa_g) * EPS;
        let fit0 = fit(s, SandwichAdjustment::None);
        let scale = s.coefficients.iter().fold(1.0_f64, |a, b| a.max(b.abs()));
        for (j, (&g, &w)) in fit0.coefficients.iter().zip(&s.coefficients).enumerate() {
            assert!(
                (g - w).abs() <= bound * scale,
                "{name}: coefficient {j} {g} against {w}, tolerance {}",
                bound * scale
            );
        }
        assert_eq!(fit0.df_residual, s.df_residual, "{name}");
        let sigma = fit0.sigma.expect("sigma");
        assert!(
            (sigma - s.sigma).abs() <= 2.0 * bound * s.sigma,
            "{name}: sigma"
        );
        let cov = 2.0 * bound;
        let d = covariance_deviation(&fit0.model_covariance, &s.vcov);
        assert!(d <= cov, "{name}: vcov {d} against {cov}");
        // vcovCL(type = "HC0", cadjust = TRUE) has the factor G / (G - 1).
        let hc0 = if s.cluster.is_some() {
            fit(s, SandwichAdjustment::ClusterCount)
        } else {
            fit(s, SandwichAdjustment::None)
        };
        let d = covariance_deviation(&hc0.robust_covariance, &s.hc0);
        assert!(d <= cov, "{name}: HC0 {d} against {cov}");
        let fit1 = fit(s, SandwichAdjustment::Hc1);
        let d = covariance_deviation(&fit1.robust_covariance, &s.hc1);
        assert!(d <= cov, "{name}: HC1 {d} against {cov}");
        assert_eq!(fit1.coefficients, fit0.coefficients);

        // The table: model-based without clusters, the sandwich with them.
        let table = fit1.tidy().expect("table");
        let expected = if s.cluster.is_some() {
            VarianceKind::Robust
        } else {
            VarianceKind::ModelBased
        };
        assert_eq!(table.variance(), expected, "{name}");
        assert_eq!(table.df(), Some(s.df_residual as f64));

        // Diagnostics: the weak-instrument F of each endogenous regressor,
        // Wu-Hausman, Sargan.
        let rss_bound = 16.0 * l as f64 * s.kappa_g * EPS;
        for (j, first) in fit0.first_stage.iter().enumerate() {
            let partial = first.partial_r2.expect("partial R^2");
            let df2 = s.diagnostics[j].df2.expect("df2");
            assert_test(
                &format!("{name}: weak instruments {j}"),
                &first.f,
                &s.diagnostics[j],
                2.0 * rss_bound / partial,
                |x| f(x, s.diagnostics[j].df1, df2),
            );
        }
        let hausman = &s.diagnostics[k1];
        let h = fit0.wu_hausman.as_ref().expect("Wu-Hausman");
        let (d1, d2) = (hausman.df1, hausman.df2.expect("df2"));
        let amplification = 1.0 + d2 / (d1 * hausman.statistic.expect("statistic"));
        assert_test(
            &format!("{name}: Wu-Hausman"),
            h,
            hausman,
            2.0 * 16.0 * (k + k1) as f64 * s.kappa_h * EPS * amplification,
            |x| f(x, d1, d2),
        );
        let sargan = &s.diagnostics[k1 + 1];
        match &fit0.sargan {
            None => assert!(sargan.statistic.is_none(), "{name}: Sargan"),
            Some(got) => {
                let n = s.y.len() as f64;
                let tolerance = 2.0 * (rss_bound + bound) * n / s.sargan_uncentered;
                let uncentered = Diagnostic {
                    statistic: Some(s.sargan_uncentered),
                    p: Some(epistat_stats::dist::chi_square::sf(
                        s.sargan_uncentered,
                        sargan.df1,
                    )),
                    df1: sargan.df1,
                    df2: None,
                };
                assert_test(
                    &format!("{name}: Sargan"),
                    got,
                    &uncentered,
                    tolerance,
                    |x| epistat_stats::dist::chi_square::sf(x, sargan.df1),
                );
                // AER centres the R^2; with an intercept among the
                // instruments the two agree.
                if !s.exogenous[0].is_empty() {
                    assert_test(
                        &format!("{name}: AER's Sargan"),
                        got,
                        sargan,
                        tolerance,
                        |x| epistat_stats::dist::chi_square::sf(x, sargan.df1),
                    );
                }
            }
        }
    }
}

#[test]
fn the_weak_instrument_is_reported_not_refused() {
    let r = reference();
    let weak = r.tsls.iter().find(|s| s.name == "weak").expect("weak");
    let fit = fit(weak, SandwichAdjustment::Hc1);
    let f = fit.first_stage[0].f.statistic.expect("F");
    assert!(f < 10.0, "F {f}");
    // The reciprocal condition reflects the weak instrument: the estimate of
    // the 1-norm condition is within a factor of 3 of the exact one and the
    // 1-norm and 2-norm conditions of a 4 x 4 matrix within a factor of 4.
    let kappa = 1.0 / fit.rcond;
    assert!(
        kappa >= weak.kappa_a / 12.0 && kappa <= weak.kappa_a * 12.0,
        "kappa {kappa} against {}",
        weak.kappa_a
    );
}

#[test]
fn wald_estimator_matches_ivreg() {
    let r = reference();
    let w = &r.wald;
    let n = w.y.len();
    let z: Vec<bool> = w.z.iter().map(|&v| v == 1).collect();
    let tolerance = 16.0 * n as f64 * EPS;
    for case in &w.cases {
        let got = wald_iv(
            &WaldInput {
                outcome: &w.y,
                exposure: &w.a,
                instrument: &z,
                weight: case
                    .weights
                    .as_deref()
                    .map(|v| CaseWeights::new(v).expect("weights")),
                cluster: case.cluster.as_deref(),
            },
            &WaldOptions::default(),
        )
        .expect("wald_iv");
        let effect = got.effect.expect("an effect");
        let close = |a: f64, b: f64| (a - b).abs() <= tolerance * b.abs();
        assert!(
            close(effect.estimate, case.effect),
            "{} {}",
            effect.estimate,
            case.effect
        );
        assert!(close(got.outcome_difference.estimate, case.dy));
        assert!(close(got.exposure_difference.estimate, case.da));
        let se = effect.se.expect("se");
        assert!(
            (se - case.se).abs() <= 2.0 * tolerance * case.se,
            "se {se} against {}",
            case.se
        );
    }
}

fn tsri_input<'a>(d: &'a TsriData, case: &'a TsriCase, m: &'a [Mat<f64>; 3]) -> IvInput<'a> {
    IvInput {
        outcome: &d.y,
        endogenous: m[0].as_ref(),
        exogenous: m[1].as_ref(),
        instruments: m[2].as_ref(),
        weight: case
            .weights
            .as_deref()
            .map(|w| CaseWeights::new(w).expect("weights")),
        cluster: case.cluster.as_deref(),
    }
}

fn tsri_designs(d: &TsriData) -> [Mat<f64>; 3] {
    let n = d.y.len();
    [
        Mat::from_fn(n, 1, |i, _| d.a[i]),
        Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { d.x[i] }),
        Mat::from_fn(n, 2, |i, j| if j == 0 { d.z1[i] } else { d.z2[i] }),
    ]
}

#[test]
fn residual_inclusion_matches_the_stacked_sandwich_and_the_bootstrap() {
    let r = reference();
    let d = &r.tsri;
    let m = tsri_designs(d);
    for case in &d.cases {
        let got = tsri(&tsri_input(d, case, &m), &TsriOptions::default()).expect("tsri");
        let (p, l) = (4.0, 4.0);
        let bound = 16.0 * (p * case.kappa_i + l * case.kappa_g) * EPS;
        let scale = case
            .coefficients
            .iter()
            .fold(1.0_f64, |a, b| a.max(b.abs()));
        for (j, (&g, &w)) in got.coefficients.iter().zip(&case.coefficients).enumerate() {
            assert!(
                (g - w).abs() <= bound * scale,
                "coefficient {j}: {g} against {w}, tolerance {}",
                bound * scale
            );
        }
        // The finite-difference error of the reference, and the change of the
        // covariance with the coefficients, whose relative derivative is
        // below 100 on these data (|D_ij| below 5, four coefficients, and
        // the variance function's relative derivative below 5).
        let fd = max_abs(
            &case
                .covariance
                .iter()
                .zip(&case.covariance_alt)
                .map(|(a, b)| a.iter().zip(b).map(|(x, y)| x - y).collect())
                .collect::<Vec<Vec<f64>>>(),
        ) / max_abs(&case.covariance);
        let tolerance = 4.0 * fd + 100.0 * bound;
        let dev = covariance_deviation(&got.covariance, &case.covariance);
        assert!(
            dev <= tolerance,
            "stacked covariance {dev} against {tolerance}"
        );
        let naive = covariance_deviation(&got.second_stage_covariance, &case.naive);
        assert!(naive <= 2.0 * bound, "second-stage covariance {naive}");
        if let (Some(b), Some(boot)) = (case.boot_b, &case.boot_se) {
            for (j, &want) in boot.iter().enumerate() {
                let se = got.covariance.get(j, j).expect("variance").sqrt();
                let mc = want / (2.0 * (b - 1.0)).sqrt();
                assert!(
                    (se - want).abs() <= 4.0 * mc,
                    "bootstrap se {j}: {se} against {want}, Monte Carlo error {mc}"
                );
            }
        }
        // The endogeneity test is the Wald test of the residual's coefficient.
        let v = got.covariance.get(3, 3).expect("variance");
        let wald = got.coefficients[3] * got.coefficients[3] / v;
        let s = got.endogeneity.statistic.expect("statistic");
        assert!((s - wald).abs() <= 1e-12 * wald, "{s} against {wald}");
    }
}

#[test]
fn gaussian_residual_inclusion_is_two_stage_least_squares() {
    // Exactly identified, so the stacked covariance of the control function is
    // the sandwich of two-stage least squares without a small-sample factor.
    let r = reference();
    let s = r.tsls.iter().find(|s| s.name == "just").expect("just");
    let n = s.y.len();
    let (x1, x0, z1) = (
        matrix(&s.endogenous, n),
        matrix(&s.exogenous, n),
        matrix(&s.instruments, n),
    );
    let input = IvInput {
        outcome: &s.y,
        endogenous: x1.as_ref(),
        exogenous: x0.as_ref(),
        instruments: z1.as_ref(),
        weight: None,
        cluster: None,
    };
    let control = tsri(
        &input,
        &TsriOptions {
            family: Family::Gaussian,
            ..TsriOptions::default()
        },
    )
    .expect("tsri");
    let tsls = two_sls(
        &input,
        &IvOptions {
            adjustment: SandwichAdjustment::None,
            ..IvOptions::default()
        },
    )
    .expect("two_sls");
    let (k, l) = (4.0, 4.0);
    let bound = 16.0 * (k * s.kappa_h + l * s.kappa_g) * EPS;
    let scale = (0..16).fold(0.0_f64, |a, e| {
        a.max(tsls.robust_covariance.get(e / 4, e % 4).unwrap().abs())
    });
    for j in 0..4 {
        let (a, b) = (control.coefficients[j], tsls.coefficients[j]);
        assert!((a - b).abs() <= bound * 2.0, "{j}: {a} against {b}");
        for i in 0..4 {
            let (a, b) = (
                control.covariance.get(i, j).unwrap(),
                tsls.robust_covariance.get(i, j).unwrap(),
            );
            assert!(
                (a - b).abs() <= 4.0 * bound * scale,
                "({i}, {j}): {a} against {b}"
            );
        }
    }
}
