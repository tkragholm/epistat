//! The restricted mean survival time of the standardised and the augmented
//! curves, checked against `adjustedCurves::adjusted_rmst` and against the
//! area written out from the influence values of `riskRegression::ate`. See
//! `data/adjusted_rmst.R`.
//!
//! # The tolerances
//!
//! The risks agree with `ate` to `2e-12` and their standard errors to a
//! relative `1e-11`, as in `r_aipw_surv.rs`, for the same models fitted the
//! same way. The area is a sum of the risks times widths that add to `tau`,
//! so it agrees to `2e-12 tau`, and its standard error, a sum of squares of
//! the same influence values, to a relative `1e-11`. `adjusted_rmst` sums the
//! same steps; with the Kaplan-Meier censoring curve it needs a stratified Cox
//! model of the censoring, whose survival in the augmentation is not the
//! product limit of `ate`, so that case is checked against the area from `ate`
//! only.

use epistat_core::StandardErrors;
use epistat_linalg::Mat;
use epistat_survival::aipw::AipwCensoring;
use epistat_survival::engine::SurvData;
use epistat_survival::engine::aipw::{AipwSurvOptions, AipwSurvSpec, aipw_cox};
use epistat_survival::engine::standardise::{StandardiseOptions, cox_rmst};
use epistat_survival::standardise::{Counterfactual, ExposureLevel, StandardisedRmst};
use epistat_survival::{Cox, CoxTies, Surv};
use epistat_testkit::load_json;
use serde::Deserialize;

#[derive(Deserialize)]
struct Area {
    rmst0: f64,
    rmst1: f64,
    se0: f64,
    se1: f64,
    diff: f64,
    diff_se: f64,
    ratio: f64,
    log_ratio_se: f64,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    censor: String,
    tau: f64,
    exits: Vec<f64>,
    direct: Area,
    aiptw: Area,
    adjustedcurves_direct: Vec<f64>,
    adjustedcurves_aiptw: Vec<f64>,
}

#[derive(Deserialize)]
struct Areas {
    scenarios: Vec<Case>,
}

#[derive(Deserialize)]
struct Data {
    name: String,
    time: Vec<f64>,
    status: Vec<i32>,
    a: Vec<f64>,
    x1: Vec<f64>,
    x2: Vec<f64>,
}

#[derive(Deserialize)]
struct Cohorts {
    scenarios: Vec<Data>,
}

fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs()
}

fn check(label: &str, got: &StandardisedRmst, want: &Area, tau: f64) {
    let close = |what: &str, g: f64, w: f64, tol: f64| {
        assert!((g - w).abs() <= tol, "{label} {what}: {g} against {w}");
    };
    let se = got.se().unwrap();
    let c = got.contrast(1, 0).unwrap();
    let abs = 2e-12 * tau;
    close("rmst0", got.rmst()[0], want.rmst0, abs);
    close("rmst1", got.rmst()[1], want.rmst1, abs);
    close("difference", c.difference.estimate, want.diff, 2.0 * abs);
    close("ratio", c.ratio.unwrap().estimate, want.ratio, 4.0 * abs);
    for (what, g, w) in [
        ("se0", se[0].unwrap(), want.se0),
        ("se1", se[1].unwrap(), want.se1),
        ("difference se", c.difference.se.unwrap(), want.diff_se),
        (
            "log ratio se",
            c.ratio.unwrap().se.unwrap(),
            want.log_ratio_se,
        ),
    ] {
        assert!(rel(g, w) < 1e-11, "{label} {what}: {g} against {w}");
    }
}

#[test]
fn the_areas_agree_with_adjusted_rmst_and_ate() {
    let areas: Areas = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/adjusted_rmst.json"
    ));
    let cohorts: Cohorts = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/aipw_surv.json"
    ));
    for case in &areas.scenarios {
        let s = cohorts
            .scenarios
            .iter()
            .find(|s| s.name == case.name)
            .unwrap();
        let n = s.time.len();
        let treated: Vec<bool> = s.a.iter().map(|&a| a > 0.5).collect();
        let x = Mat::from_fn(n, 3, |i, j| [s.a[i], s.x1[i], s.x2[i]][j]);
        let z = Mat::from_fn(n, 3, |i, j| [1.0, s.x1[i], s.x2[i]][j]);
        let group: Vec<u32> = treated.iter().map(|&a| u32::from(a)).collect();
        let data = SurvData::builder(&s.time, &s.status).build().unwrap();
        let (set0, set1) = ([(0usize, 0.0)], [(0usize, 1.0)]);
        let tau = case.tau;

        // The g-formula.
        let options = Cox::new(Surv::engine()).ties(CoxTies::Breslow);
        let fit = options.fit_data(&data, x.as_ref()).unwrap();
        let levels = [
            ExposureLevel::single(Counterfactual::Columns(&set0)),
            ExposureLevel::single(Counterfactual::Columns(&set1)),
        ];
        let direct = cox_rmst(
            &data,
            x.as_ref(),
            &fit,
            &options,
            &levels,
            tau,
            &StandardiseOptions {
                se: StandardErrors::Compute,
                ..StandardiseOptions::default()
            },
        )
        .unwrap();
        check(&format!("{} direct", case.name), &direct, &case.direct, tau);
        for (l, &want) in case.adjustedcurves_direct.iter().enumerate() {
            assert!((direct.rmst()[l] - want).abs() <= 2e-12 * tau);
        }

        // The augmented estimator at every exit time up to tau.
        let censoring = if case.censor == "km" {
            AipwCensoring::KaplanMeier {
                groups: Some(&group),
            }
        } else {
            AipwCensoring::Cox { x: x.as_ref() }
        };
        let spec = AipwSurvSpec {
            treatment: &treated,
            outcome_x: x.as_ref(),
            levels: [
                Counterfactual::Columns(&set0),
                Counterfactual::Columns(&set1),
            ],
            propensity_x: z.as_ref(),
            censoring,
        };
        let curves = aipw_cox(
            &data,
            &spec,
            &case.exits,
            &AipwSurvOptions {
                ties: CoxTies::Breslow,
                ..AipwSurvOptions::default()
            },
        )
        .unwrap();
        let aiptw = curves.rmst(tau).unwrap();
        check(&format!("{} aiptw", case.name), &aiptw, &case.aiptw, tau);
        if case.censor == "cox" {
            for (l, &want) in case.adjustedcurves_aiptw.iter().enumerate() {
                assert!((aiptw.rmst()[l] - want).abs() <= 2e-12 * tau);
            }
        }
    }
}

#[test]
fn a_horizon_before_every_time_is_the_horizon() {
    let areas: Areas = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/adjusted_rmst.json"
    ));
    let cohorts: Cohorts = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/aipw_surv.json"
    ));
    let s = &cohorts.scenarios[0];
    let n = s.time.len();
    let x = Mat::from_fn(n, 3, |i, j| [s.a[i], s.x1[i], s.x2[i]][j]);
    let data = SurvData::builder(&s.time, &s.status).build().unwrap();
    let options = Cox::new(Surv::engine()).ties(CoxTies::Breslow);
    let fit = options.fit_data(&data, x.as_ref()).unwrap();
    let (set0, set1) = ([(0usize, 0.0)], [(0usize, 1.0)]);
    let levels = [
        ExposureLevel::single(Counterfactual::Columns(&set0)),
        ExposureLevel::single(Counterfactual::Columns(&set1)),
    ];
    let first = areas.scenarios[0].exits[0];
    let r = cox_rmst(
        &data,
        x.as_ref(),
        &fit,
        &options,
        &levels,
        first / 2.0,
        &StandardiseOptions::default(),
    )
    .unwrap();
    assert_eq!(r.rmst(), vec![first / 2.0; 2]);
    assert!(r.se().is_none());
    for tau in [0.0, -1.0, f64::NAN, 1e9] {
        assert!(
            cox_rmst(
                &data,
                x.as_ref(),
                &fit,
                &options,
                &levels,
                tau,
                &StandardiseOptions::default()
            )
            .is_err()
        );
    }
}
