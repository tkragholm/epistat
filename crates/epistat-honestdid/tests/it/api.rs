//! The public entry points against the R references of `HonestDiD` 0.2.8
//! and `pretrends` 0.1.0, and their refusals of input they cannot use.
//!
//! The engine behind them is checked case by case in the crate's own tests
//! (`src/tests`); these check that the entry points reach it with the
//! arguments R was given. Tolerances, derived:
//!
//! - the Wald interval of [`honest::original`] is a closed form of a few
//!   operations on numbers R wrote with 15 significant digits, so it agrees
//!   to `1e-8` on intervals of size `O(0.1)` with a wide margin;
//! - identified sets are the optima of linear programs that Clarabel and the
//!   dense simplex solve to `1e-8`; a hundred times that, relative to the
//!   bound, `1e-6 (1 + |bound|)`, covers the solver tolerance and R's own;
//! - the conditional confidence sets are found on R's grid of 1,000 points
//!   over the identified set widened by the interval's half-width, so each
//!   end is off by at most one grid step, below `5e-3` on these sets;
//! - a pre-trend probability is a randomly shifted lattice estimate with the
//!   standard error `e` it reports, and the tight reference has its own
//!   `e_ref`: the difference of two independent unbiased estimates has
//!   standard error at most `e + e_ref`, and five of those bound it.

use crate::calls;
use crate::calls::{HonestOptions, JointPathOptions, Method};
use epistat_core::Concept;
use epistat_core::{Bootstrap, Classify, Covariance, ErrorKind, EventStudy, Fitted, Level, Seed};
use epistat_honestdid::Error;
use epistat_honestdid::honest::JointCalibration;
use epistat_honestdid::honest::SensitivityMethod;
use epistat_honestdid::honest::{
    self, Directions, Grid, JointMethod, Restriction, RmBound, Target,
};
use epistat_honestdid::pretrends::{Critical, Pretrends, Violation};
use epistat_testkit::{
    BadInput, Tolerance, absent, assert_rejects_bad_input_with_codes, load_json,
};
use serde::Deserialize;

#[derive(Deserialize)]
struct HonestRef {
    betahat: Vec<f64>,
    sigma: Vec<Vec<f64>>,
    pre_indices: Vec<usize>,
    post_indices: Vec<usize>,
}

#[derive(Deserialize)]
struct Bounds {
    lb: f64,
    ub: f64,
}

#[derive(Deserialize)]
struct RmRow {
    lb: f64,
    ub: f64,
    id_lb: f64,
    id_ub: f64,
    #[serde(rename = "Delta")]
    delta: String,
    #[serde(rename = "Mbar")]
    mbar: f64,
}

#[derive(Deserialize)]
struct RmFixture {
    l_vec: Vec<f64>,
    original: Bounds,
    relative_magnitude: Vec<RmRow>,
}

/// An event study from coefficients and a covariance given as rows, with
/// `n_pre` coefficients before the reference period -1.
fn study(betahat: Vec<f64>, sigma: &[Vec<f64>], n_pre: usize) -> EventStudy {
    let k = betahat.len();
    let values: Vec<f64> = sigma.iter().flatten().copied().collect();
    let n_pre = i64::try_from(n_pre).expect("small");
    let periods = (0..i64::try_from(k).expect("small"))
        .map(|i| if i < n_pre { i - n_pre - 1 } else { i - n_pre })
        .collect();
    EventStudy::new(
        betahat,
        Covariance::from_values(k, &values).expect("covariance"),
        periods,
        -1,
    )
    .expect("event study")
}

fn bc_study() -> EventStudy {
    let r: HonestRef = load_json("tests/data/honest_did_ref.json");
    assert_eq!(r.betahat.len(), r.pre_indices.len() + r.post_indices.len());
    study(r.betahat, &r.sigma, r.pre_indices.len())
}

#[test]
fn relative_magnitude_matches_the_package_on_the_average_effect() {
    let study = bc_study();
    let r: RmFixture = load_json("tests/data/honest_did_rm_avg_ref.json");
    let target = Target::Weights(r.l_vec.clone());

    let original = honest::original(&study, &target, Level::default()).expect("original");
    assert!(
        Tolerance::exact()
            .abs(1e-8)
            .accepts(absent(original.lower()), r.original.lb)
    );
    assert!(
        Tolerance::exact()
            .abs(1e-8)
            .accepts(absent(original.upper()), r.original.ub)
    );
    let averaged = honest::original(
        &study,
        &Target::Average { first: 0, last: 3 },
        Level::default(),
    )
    .expect("original of the average");
    assert_eq!(averaged, original);

    let restriction = Restriction::RelativeMagnitude {
        mbar: Grid::Values(r.relative_magnitude.iter().map(|row| row.mbar).collect()),
        bound: RmBound::ParallelTrends,
    };
    let summary = calls::summarize(
        &study,
        &target,
        &restriction,
        &HonestOptions {
            least_favorable: Some(Bootstrap::new(1_000, Seed(0))),
            ..HonestOptions::default()
        },
    )
    .expect("summary");
    let identified = calls::summarize(
        &study,
        &target,
        &restriction,
        &HonestOptions {
            method: Some(Method::IdentifiedSet),
            least_favorable: Some(Bootstrap::new(1_000, Seed(0))),
            ..HonestOptions::default()
        },
    )
    .expect("identified sets");
    assert_eq!(summary.rows().len(), r.relative_magnitude.len());
    for ((row, set), reference) in summary
        .rows()
        .iter()
        .zip(identified.rows())
        .zip(&r.relative_magnitude)
    {
        assert_eq!(row.delta().label(), reference.delta);
        assert_eq!(
            row.method(),
            SensitivityMethod::ConditionalLeastFavourable(Bootstrap::new(1_000, Seed(0)))
        );
        assert_eq!(row.method().label(), "C-LF");
        assert!(
            Tolerance::exact()
                .abs(5e-3)
                .accepts(absent(row.interval().and_then(|i| i.lower)), reference.lb),
            "Mbar {}",
            reference.mbar
        );
        assert!(
            Tolerance::exact()
                .abs(5e-3)
                .accepts(absent(row.interval().and_then(|i| i.upper)), reference.ub),
            "Mbar {}",
            reference.mbar
        );
        let lp = 1e-6 * (1.0 + reference.id_lb.abs().max(reference.id_ub.abs()));
        let id = row.identified().expect("identified set");
        assert!(
            Tolerance::exact()
                .abs(lp)
                .accepts(absent(id.lower), reference.id_lb)
        );
        assert!(
            Tolerance::exact()
                .abs(lp)
                .accepts(absent(id.upper), reference.id_ub)
        );
        assert_eq!(set.identified(), row.identified());
        assert_eq!(set.interval(), None);
    }
    // The intervals widen with Mbar, so the breakdown value is the last Mbar
    // whose interval excludes zero.
    let excluding = summary
        .rows()
        .iter()
        .take_while(|row| {
            row.interval()
                .and_then(|i| i.lower)
                .is_some_and(|l| l > 0.0)
        })
        .last()
        .map(epistat_honestdid::honest::SensitivityRow::value);
    assert_eq!(summary.breakdown().map(|b| b.value), excluding);
}

#[derive(Deserialize)]
struct SmoothnessRef {
    datasets: Vec<SmoothnessDataset>,
}

#[derive(Deserialize)]
struct SmoothnessDataset {
    name: String,
    betahat: Vec<f64>,
    sigma: Vec<Vec<f64>>,
    num_pre: usize,
    cases: Vec<SmoothnessCase>,
}

#[derive(Deserialize)]
struct SmoothnessCase {
    l_vec: Vec<f64>,
    m: f64,
    identified: Identified,
}

#[derive(Deserialize)]
struct Identified {
    feasible: bool,
    lb: f64,
    ub: f64,
}

#[test]
fn smoothness_identified_sets_match_the_package() {
    let r: SmoothnessRef = load_json("tests/data/honest_did_smoothness_ref.json");
    let mut checked = 0;
    for dataset in &r.datasets {
        let study = study(dataset.betahat.clone(), &dataset.sigma, dataset.num_pre);
        for case in &dataset.cases {
            let summary = calls::summarize(
                &study,
                &Target::Weights(case.l_vec.clone()),
                &Restriction::Smoothness {
                    m: Grid::Values(vec![case.m]),
                },
                &HonestOptions {
                    method: Some(Method::IdentifiedSet),
                    least_favorable: Some(Bootstrap::new(1_000, Seed(0))),
                    ..HonestOptions::default()
                },
            )
            .expect("identified set");
            let set = summary.rows()[0].identified().expect("identified set");
            if case.identified.feasible {
                let lp = 1e-6 * (1.0 + case.identified.lb.abs().max(case.identified.ub.abs()));
                assert!(
                    Tolerance::exact()
                        .abs(lp)
                        .accepts(absent(set.lower), case.identified.lb),
                    "{}",
                    dataset.name
                );
                assert!(
                    Tolerance::exact()
                        .abs(lp)
                        .accepts(absent(set.upper), case.identified.ub),
                    "{}",
                    dataset.name
                );
            } else {
                assert_eq!((set.lower, set.upper), (None, None), "{}", dataset.name);
            }
            checked += 1;
        }
    }
    assert!(checked > 0);
}

#[derive(Deserialize)]
struct PretrendRef {
    alpha: f64,
    cases: Vec<PretrendCase>,
}

#[derive(Deserialize)]
struct PretrendCase {
    name: String,
    betahat: Vec<f64>,
    sigma: Vec<Vec<f64>>,
    tvec: Vec<f64>,
    reference: f64,
    delta: Vec<f64>,
    tight: Tight,
}

#[derive(Deserialize)]
struct Tight {
    pass: f64,
    pass_error: f64,
    mean_post: Vec<f64>,
    mean_post_error: Vec<f64>,
}

#[test]
fn pretrend_power_matches_the_tight_reference() {
    let r: PretrendRef = load_json("tests/data/pretrends_ref.json");
    let case = r
        .cases
        .iter()
        .find(|c| c.name == "hewang_linear50")
        .expect("case");
    let k = case.betahat.len();
    let values: Vec<f64> = case.sigma.iter().flatten().copied().collect();
    #[expect(clippy::cast_possible_truncation, reason = "integer relative periods")]
    let periods = case.tvec.iter().map(|&t| t as i64).collect();
    #[expect(clippy::cast_possible_truncation, reason = "an integer reference")]
    let reference = case.reference as i64;
    let study = EventStudy::new(
        case.betahat.clone(),
        Covariance::from_values(k, &values).expect("covariance"),
        periods,
        reference,
    )
    .expect("event study");
    let options = Pretrends::new(
        Violation::Delta(case.delta.clone()),
        Bootstrap::new(12, Seed(20_260_125)),
    )
    .critical(Critical::Level(Level::alpha(r.alpha).expect("level")))
    .tolerance(1e-6);
    let analysis = options.fit(&study).expect("power");
    let tol = 5.0 * (analysis.pass_probability().error + case.tight.pass_error);
    assert!((analysis.pass_probability().value - case.tight.pass).abs() <= tol);
    for (i, m) in analysis.mean_post_after_pretest().iter().enumerate() {
        let tol = 5.0 * (m.error + case.tight.mean_post_error[i]);
        assert!(
            (m.value - case.tight.mean_post[i]).abs() <= tol,
            "post mean {i}"
        );
    }
    assert_eq!(analysis.delta(), case.delta);

    // The slope with half the power, then the power at that slope.
    let at_half = (options.clone().violation(Violation::Power(0.5)))
        .fit(&study)
        .expect("slope for power");
    let slope = at_half.slope().expect("a slope").value;
    assert!(slope > 0.0);
    assert!((at_half.power().value - 0.5).abs() <= 5.0 * at_half.power().error + 1e-9);
    let linear = (options.violation(Violation::LinearTrend { slope }))
        .fit(&study)
        .expect("linear trend");
    assert_eq!(linear.delta(), at_half.delta());
    assert_eq!(linear.power(), at_half.power());
}

fn small_study() -> EventStudy {
    let covariance: Vec<f64> = (0..25)
        .map(|i| if i / 5 == i % 5 { 0.04 } else { 0.005 })
        .collect();
    EventStudy::new(
        vec![0.02, -0.01, 0.03, 0.5, 0.7],
        Covariance::from_values(5, &covariance).expect("covariance"),
        vec![-4, -3, -2, 0, 1],
        -1,
    )
    .expect("event study")
}

#[test]
fn joint_regions_cover_every_period_and_calibrate_below_bonferroni() {
    let study = small_study();
    let restriction = Restriction::RelativeMagnitude {
        mbar: Grid::Values(vec![0.5]),
        bound: RmBound::ParallelTrends,
    };
    let bonferroni = calls::joint_path(
        &study,
        &restriction,
        &JointPathOptions {
            least_favorable: Some(Bootstrap::new(1_000, Seed(0))),
            ..JointPathOptions::default()
        },
    )
    .expect("path");
    let gaussian = calls::joint_path(
        &study,
        &restriction,
        &JointPathOptions {
            calibration: JointCalibration::Gaussian(Bootstrap::new(5_000, Seed(7))),
            least_favorable: Some(Bootstrap::new(1_000, Seed(0))),
            ..JointPathOptions::default()
        },
    )
    .expect("calibrated path");
    assert_eq!(bonferroni.points().len(), 2);
    assert_eq!(bonferroni.points()[1].period(), Some(1));
    // Bonferroni's critical value is the normal quantile of its pointwise
    // level; the simulated one is smaller.
    assert_eq!(
        bonferroni.critical_value().to_bits(),
        epistat_stats::dist::normal::quantile(f64::midpoint(
            1.0,
            bonferroni.pointwise_level().confidence_value()
        ))
        .to_bits()
    );
    assert!(gaussian.critical_value() < bonferroni.critical_value());
    // Two intervals at 1 - 0.05 / 2 each; the simulated level is lower.
    let pointwise = |region: &honest::JointPathRegion| region.pointwise_level().confidence_value();
    assert!((pointwise(&bonferroni) - 0.975).abs() < 1e-12);
    assert!(pointwise(&gaussian) <= pointwise(&bonferroni));

    let flci = calls::joint_path(
        &study,
        &Restriction::Smoothness {
            m: Grid::Values(vec![0.05]),
        },
        &JointPathOptions {
            method: JointMethod::Flci,
            directions: Directions::Weights(vec![vec![1.0, 0.0], vec![0.5, 0.5]]),
            least_favorable: Some(Bootstrap::new(1_000, Seed(0))),
            ..JointPathOptions::default()
        },
    )
    .expect("joint FLCI");
    assert_eq!(flci.points().len(), 2);
    assert_eq!(flci.points()[0].period(), None);
    for point in flci.points() {
        let (lower, upper) = (
            point.robust().lower.expect("lower"),
            point.robust().upper.expect("upper"),
        );
        assert!(lower < upper);
        assert!(point.original().se.is_some());
    }
}

#[test]
fn unusable_input_is_refused_with_a_code() {
    let study = small_study();
    let rm = |mbar: Vec<f64>| Restriction::RelativeMagnitude {
        mbar: Grid::Values(mbar),
        bound: RmBound::ParallelTrends,
    };
    let options = HonestOptions {
        least_favorable: Some(Bootstrap::new(1_000, Seed(0))),
        ..HonestOptions::default()
    };
    let cases: Vec<(Error, Concept, ErrorKind)> = vec![
        (
            calls::summarize(
                &study,
                &Target::Weights(vec![1.0]),
                &rm(vec![1.0]),
                &options,
            )
            .unwrap_err(),
            Concept::Length,
            ErrorKind::Input,
        ),
        (
            calls::summarize(
                &study,
                &Target::Weights(vec![0.0, 0.0]),
                &rm(vec![1.0]),
                &options,
            )
            .unwrap_err(),
            Concept::Domain,
            ErrorKind::Input,
        ),
        (
            calls::summarize(&study, &Target::Period(5), &rm(vec![1.0]), &options).unwrap_err(),
            Concept::Domain,
            ErrorKind::Input,
        ),
        (
            calls::summarize(&study, &Target::Period(0), &rm(vec![-1.0]), &options).unwrap_err(),
            Concept::Domain,
            ErrorKind::Input,
        ),
        (
            calls::summarize(
                &study,
                &Target::Period(0),
                &rm(vec![1.0]),
                &HonestOptions {
                    method: Some(Method::Flci),
                    ..options
                },
            )
            .unwrap_err(),
            Concept::UnsupportedCombination,
            ErrorKind::Unsupported,
        ),
        (
            calls::joint_path(
                &study,
                &rm(vec![0.5, 1.0]),
                &JointPathOptions {
                    least_favorable: Some(Bootstrap::new(1_000, Seed(0))),
                    ..JointPathOptions::default()
                },
            )
            .unwrap_err(),
            Concept::Length,
            ErrorKind::Input,
        ),
        (
            calls::joint_path(
                &study,
                &Restriction::RelativeMagnitude {
                    mbar: Grid::Values(vec![1.0]),
                    bound: RmBound::LinearTrend,
                },
                &JointPathOptions {
                    method: JointMethod::Flci,
                    least_favorable: Some(Bootstrap::new(1_000, Seed(0))),
                    ..JointPathOptions::default()
                },
            )
            .unwrap_err(),
            Concept::UnsupportedCombination,
            ErrorKind::Unsupported,
        ),
        (
            (Pretrends::new(Violation::Power(1.5), Bootstrap::new(12, Seed(1))))
                .fit(&study)
                .unwrap_err(),
            Concept::Domain,
            ErrorKind::Input,
        ),
        (
            (Pretrends::new(Violation::Delta(vec![0.0; 5]), Bootstrap::new(1, Seed(1))))
                .fit(&study)
                .unwrap_err(),
            Concept::Domain,
            ErrorKind::Input,
        ),
    ];
    for (error, code, kind) in &cases {
        assert_eq!(error.code(), *code, "{error}");
        assert_eq!(error.kind(), *kind, "{error}");
    }
    let one_pre = EventStudy::new(
        vec![0.1, 0.2],
        Covariance::from_values(2, &[0.04, 0.0, 0.0, 0.04]).expect("covariance"),
        vec![-2, 0],
        -1,
    )
    .expect("event study");
    let error = honest::smoothness_bound_from_pretrends(
        &one_pre,
        honest::OneSided(Level::alpha(0.05).expect("level")),
    )
    .unwrap_err();
    assert_eq!(error.code(), Concept::Length);
}

/// The columns the entry points take besides the event study, which
/// `EventStudy::new` checks, refused through the testkit's bad inputs. An
/// empty column is one of the wrong length; an empty list of values asks for
/// the default grid, and the values have no order, so those kinds are not
/// tried there; a value that is not finite is outside `[0, inf)`.
#[test]
fn bad_columns_are_input_errors() {
    let study = small_study();
    let options = HonestOptions {
        method: Some(Method::IdentifiedSet),
        least_favorable: Some(Bootstrap::new(1_000, Seed(0))),
        ..HonestOptions::default()
    };
    let rm = |mbar: Vec<f64>| Restriction::RelativeMagnitude {
        mbar: Grid::Values(mbar),
        bound: RmBound::ParallelTrends,
    };
    let length_if_empty = |bad: BadInput| match bad {
        BadInput::Empty => Concept::Length,
        other => other.code(),
    };
    let rows = |summary: honest::SensitivitySummary| summary.rows().len();
    assert_rejects_bad_input_with_codes("summarize target weights", length_if_empty, |bad| {
        (bad != BadInput::Unsorted).then(|| {
            let weights = Target::Weights(bad.column(&[0.5, 0.5]));
            calls::summarize(&study, &weights, &rm(vec![1.0]), &options).map(rows)
        })
    });
    assert_rejects_bad_input_with_codes(
        "summarize Mbar",
        |_| Concept::Domain,
        |bad| {
            matches!(bad, BadInput::Nan | BadInput::Infinite).then(|| {
                let values = rm(bad.column(&[0.0, 0.5, 1.0]));
                calls::summarize(&study, &Target::Period(0), &values, &options).map(rows)
            })
        },
    );
    assert_rejects_bad_input_with_codes("pretrends violation", length_if_empty, |bad| {
        (bad != BadInput::Unsorted).then(|| {
            let violation = Violation::Delta(bad.column(&[0.0, 0.0, 0.0, 0.1, 0.2]));
            (Pretrends::new(violation, Bootstrap::new(12, Seed(3))))
                .fit(&study)
                .map(|analysis| analysis.power().value)
        })
    });
}

/// HonestDiD's restrictions difference neighbouring periods, so a gap in the
/// relative periods is refused rather than read as two adjacent periods.
#[test]
fn relative_periods_with_a_gap_are_refused() {
    let covariance: Vec<f64> = (0..16)
        .map(|i| if i / 4 == i % 4 { 0.04 } else { 0.005 })
        .collect();
    let gapped = EventStudy::new(
        vec![0.02, -0.01, 0.5, 0.7],
        Covariance::from_values(4, &covariance).expect("covariance"),
        vec![-4, -2, 0, 1],
        -1,
    )
    .expect("event study");
    assert!(!gapped.is_consecutive());
    let restriction = Restriction::Smoothness {
        m: Grid::Values(vec![0.0]),
    };
    let error = calls::summarize(
        &gapped,
        &Target::Period(0),
        &restriction,
        &HonestOptions::default(),
    )
    .unwrap_err();
    assert_eq!(error.code(), Concept::Domain);
    assert!(error.to_string().contains("consecutive"), "{error}");
    let error = honest::original(&gapped, &Target::Period(0), Level::default()).unwrap_err();
    assert_eq!(error.code(), Concept::Domain);
    let error =
        honest::smoothness_bound_from_pretrends(&gapped, honest::OneSided::default()).unwrap_err();
    assert_eq!(error.code(), Concept::Domain);
}

/// The breakdown value reads the rows in increasing order, so a grid that
/// decreases is refused; repeated values are allowed.
#[test]
fn a_grid_must_not_decrease() {
    let study = small_study();
    let options = HonestOptions {
        method: Some(Method::IdentifiedSet),
        ..HonestOptions::default()
    };
    let rm = |values: Vec<f64>| Restriction::RelativeMagnitude {
        mbar: Grid::Values(values),
        bound: RmBound::ParallelTrends,
    };
    let error =
        calls::summarize(&study, &Target::Period(0), &rm(vec![1.0, 0.5]), &options).unwrap_err();
    assert_eq!(error.code(), Concept::Unsorted);
    let error = calls::summarize(&study, &Target::Period(0), &rm(vec![]), &options).unwrap_err();
    assert_eq!(error.code(), Concept::Empty);
    let summary = calls::summarize(&study, &Target::Period(0), &rm(vec![0.0, 0.0]), &options)
        .expect("repeated values");
    assert_eq!(summary.rows().len(), 2);
}

/// Only the C-LF hybrid draws, so the other methods need no seed, and the
/// identified set carries no confidence level.
#[test]
fn methods_that_never_draw_need_no_seed() {
    let study = small_study();
    let rm = Restriction::RelativeMagnitude {
        mbar: Grid::Values(vec![0.0, 0.5, 1.0, 4.0]),
        bound: RmBound::ParallelTrends,
    };
    let error =
        calls::summarize(&study, &Target::Period(0), &rm, &HonestOptions::default()).unwrap_err();
    assert_eq!(error.code(), Concept::UnsupportedCombination);
    assert!(
        error.to_string().contains("ConditionalLeastFavourable"),
        "{error}"
    );

    let identified = calls::summarize(
        &study,
        &Target::Period(0),
        &rm,
        &HonestOptions {
            method: Some(Method::IdentifiedSet),
            ..HonestOptions::default()
        },
    )
    .expect("identified sets without draws");
    assert!(identified.rows().iter().all(|row| row.interval().is_none()));
    assert!(
        identified
            .rows()
            .iter()
            .all(|row| row.identified().is_some())
    );
    let breakdown = identified
        .breakdown()
        .expect("the set at Mbar 0 excludes zero");
    let last_excluding = identified
        .rows()
        .iter()
        .take_while(|row| {
            let set = row.identified().expect("set");
            set.lower.is_some_and(|l| l > 0.0) || set.upper.is_some_and(|u| u < 0.0)
        })
        .last()
        .expect("a row");
    assert_eq!(breakdown.value, last_excluding.value());
    assert_eq!(
        breakdown.exact,
        identified
            .rows()
            .last()
            .map(epistat_honestdid::honest::SensitivityRow::value)
            != Some(breakdown.value)
    );

    let smoothness = calls::summarize(
        &study,
        &Target::Period(0),
        &Restriction::Smoothness {
            m: Grid::Values(vec![0.0, 0.1]),
        },
        &HonestOptions::default(),
    )
    .expect("the FLCI does not draw");
    assert!(smoothness.rows().iter().all(|row| row.interval().is_some()));
}

/// A critical value given as a number is the threshold `pretrends` uses.
#[test]
fn a_critical_value_replaces_the_level() {
    let study = small_study();
    let run = |critical| {
        (Pretrends::new(
            Violation::LinearTrend { slope: 0.05 },
            Bootstrap::new(12, Seed(5)),
        )
        .critical(critical))
        .fit(&study)
        .expect("power")
    };
    let wide = run(Critical::Value(3.0));
    let narrow = run(Critical::Level(Level::confidence(0.5).expect("level")));
    assert!(wide.pass_probability().value > narrow.pass_probability().value);
    let error = (Pretrends::new(
        Violation::LinearTrend { slope: 0.0 },
        Bootstrap::new(12, Seed(5)),
    )
    .critical(Critical::Value(-1.0)))
    .fit(&study)
    .unwrap_err();
    assert_eq!(error.code(), Concept::Domain);
}

/// Bad options that only the engine behind the entry points checks reach the
/// caller as typed errors with their codes: the joint region's directions and
/// surface, the adaptive surface's settings, draws of zero, a covariance that
/// is not positive semi-definite, and an empty list of targets.
#[test]
fn bad_options_checked_inside_the_engine_are_errors_with_a_code() {
    let study = small_study();
    let smoothness = |m: f64| Restriction::Smoothness {
        m: Grid::Values(vec![m]),
    };
    let rm = |mbar: f64| Restriction::RelativeMagnitude {
        mbar: Grid::Values(vec![mbar]),
        bound: RmBound::ParallelTrends,
    };
    let joint = |directions: Directions| JointPathOptions {
        directions,
        least_favorable: Some(Bootstrap::new(200, Seed(0))),
        ..JointPathOptions::default()
    };
    let mut no_batch = honest::Adaptive::default();
    no_batch.batch = 0;
    let mut no_iterations = honest::Adaptive::default();
    no_iterations.max_iterations = 0;
    let mut negative_tolerance = honest::Adaptive::default();
    negative_tolerance.tolerance = -1e-3;
    let mut empty_surface = honest::Surface::new(0, Seed(1));
    empty_surface.basis = false;
    empty_surface.pairwise_contrasts = false;
    let indefinite = EventStudy::new(
        vec![0.01, -0.02, 0.3, 0.4],
        Covariance::from_values(
            4,
            &[
                0.01, 0.02, 0.0, 0.0, 0.02, 0.01, 0.0, 0.0, 0.0, 0.0, 0.02, 0.0, 0.0, 0.0, 0.0,
                0.02,
            ],
        )
        .expect("covariance"),
        vec![-3, -2, 0, 1],
        -1,
    )
    .expect("event study");
    let cases: Vec<(&str, Error, Concept)> = vec![
        (
            "no directions",
            calls::joint_path(&study, &rm(0.5), &joint(Directions::Weights(vec![]))).unwrap_err(),
            Concept::Empty,
        ),
        (
            "a direction of the wrong length",
            calls::joint_path(
                &study,
                &rm(0.5),
                &joint(Directions::Weights(vec![vec![1.0]])),
            )
            .unwrap_err(),
            Concept::Length,
        ),
        (
            "a direction of zeros",
            calls::joint_path(
                &study,
                &smoothness(0.1),
                &joint(Directions::Weights(vec![vec![0.0, 0.0]])),
            )
            .unwrap_err(),
            Concept::Domain,
        ),
        (
            "an adaptive batch of zero",
            calls::joint_path(
                &study,
                &rm(0.5),
                &joint(Directions::AdaptiveSurface(
                    honest::Surface::new(4, Seed(1)),
                    no_batch,
                )),
            )
            .unwrap_err(),
            Concept::Domain,
        ),
        (
            "no adaptive iterations",
            calls::joint_path(
                &study,
                &rm(0.5),
                &joint(Directions::AdaptiveSurface(
                    honest::Surface::new(4, Seed(1)),
                    no_iterations,
                )),
            )
            .unwrap_err(),
            Concept::Domain,
        ),
        (
            "a negative adaptive tolerance",
            calls::joint_path(
                &study,
                &rm(0.5),
                &joint(Directions::AdaptiveSurface(
                    honest::Surface::new(4, Seed(1)),
                    negative_tolerance,
                )),
            )
            .unwrap_err(),
            Concept::Domain,
        ),
        (
            "a surface without directions",
            calls::joint_path(&study, &rm(0.5), &joint(Directions::Surface(empty_surface)))
                .unwrap_err(),
            Concept::Empty,
        ),
        (
            "no calibration draws",
            calls::joint_path(
                &study,
                &rm(0.5),
                &JointPathOptions {
                    calibration: JointCalibration::Gaussian(Bootstrap::new(0, Seed(1))),
                    ..joint(Directions::Periods)
                },
            )
            .unwrap_err(),
            Concept::Domain,
        ),
        (
            "no least-favourable draws",
            calls::summarize(
                &study,
                &Target::Period(0),
                &rm(0.5),
                &HonestOptions {
                    least_favorable: Some(Bootstrap::new(0, Seed(0))),
                    ..HonestOptions::default()
                },
            )
            .unwrap_err(),
            Concept::Domain,
        ),
        (
            "an indefinite covariance",
            calls::summarize(
                &indefinite,
                &Target::Period(0),
                &smoothness(0.1),
                &HonestOptions::default(),
            )
            .unwrap_err(),
            Concept::Domain,
        ),
        (
            "no targets",
            calls::summarize_many(&study, &[], &rm(0.5), &HonestOptions::default()).unwrap_err(),
            Concept::Empty,
        ),
    ];
    for (what, error, code) in &cases {
        assert_eq!(error.code(), *code, "{what}: {error}");
    }
}

/// One call for several targets gives each target the rows of its own call,
/// to the bit, under both restrictions.
#[test]
fn summarize_many_gives_each_target_its_own_rows() {
    let study = small_study();
    let targets = [
        Target::Period(0),
        Target::Period(1),
        Target::Average { first: 0, last: 1 },
        Target::Weights(vec![1.0, -1.0]),
    ];
    let options = HonestOptions {
        least_favorable: Some(Bootstrap::new(500, Seed(0))),
        ..HonestOptions::default()
    };
    for restriction in [
        Restriction::RelativeMagnitude {
            mbar: Grid::Values(vec![0.0, 0.5, 1.0]),
            bound: RmBound::ParallelTrends,
        },
        Restriction::Smoothness {
            m: Grid::Values(vec![0.0, 0.05]),
        },
    ] {
        let many =
            calls::summarize_many(&study, &targets, &restriction, &options).expect("summaries");
        assert_eq!(many.len(), targets.len());
        for (target, summary) in targets.iter().zip(&many) {
            let alone = calls::summarize(&study, target, &restriction, &options).expect("one");
            assert_eq!(
                summary.rows(),
                alone.rows(),
                "{target:?} under {restriction:?}"
            );
        }
    }
}

/// A summary or region whose programs were all solved is returned by the
/// default specification, which refuses programs that end almost solved,
/// as it is by one that accepts them.
#[test]
fn the_default_solver_returns_fully_solved_analyses() {
    let study = small_study();
    let rm = Restriction::RelativeMagnitude {
        mbar: Grid::Values(vec![0.0, 0.5, 1.0]),
        bound: RmBound::ParallelTrends,
    };
    let draws = Bootstrap::new(1_000, Seed(0));
    let spec = honest::Sensitivity::new(rm.clone())
        .method(SensitivityMethod::ConditionalLeastFavourable(draws));
    assert_eq!(spec.get_solver(), &epistat_core::Solver::Error);
    let summary = spec.fit(&study, &Target::Period(0)).expect("solved");
    assert_eq!(summary.solver().almost_solved, 0);
    assert_eq!(
        summary.rows(),
        calls::summarize(
            &study,
            &Target::Period(0),
            &rm,
            &HonestOptions {
                least_favorable: Some(draws),
                ..HonestOptions::default()
            },
        )
        .expect("accepting")
        .rows()
    );

    let rm = Restriction::RelativeMagnitude {
        mbar: Grid::Values(vec![0.5]),
        bound: RmBound::ParallelTrends,
    };
    let joint =
        honest::JointPath::new(rm.clone()).first_stage(honest::FirstStage::LeastFavourable(draws));
    assert_eq!(joint.get_solver(), &epistat_core::Solver::Error);
    let region = joint.fit(&study).expect("solved");
    assert_eq!(
        region.points(),
        calls::joint_path(
            &study,
            &rm,
            &JointPathOptions {
                least_favorable: Some(draws),
                ..JointPathOptions::default()
            },
        )
        .expect("accepting")
        .points()
    );
}

/// The programs are solved in unit scale, so an outcome in units a power of
/// two larger gives every number times that power, to the bit.
#[test]
fn results_scale_with_the_units_of_the_outcome() {
    const UNITS: f64 = 1_048_576.0;
    let small = small_study();
    let large = {
        let covariance: Vec<f64> = (0..25)
            .map(|i| {
                let value = small.covariance().get(i / 5, i % 5).expect("an entry");
                value * UNITS * UNITS
            })
            .collect();
        EventStudy::new(
            small.coefficients().iter().map(|b| b * UNITS).collect(),
            Covariance::from_values(5, &covariance).expect("covariance"),
            vec![-4, -3, -2, 0, 1],
            -1,
        )
        .expect("event study")
    };
    let smoothness = |m: f64| Restriction::Smoothness {
        m: Grid::Values(vec![0.0, m]),
    };
    let relative = |mbar: Vec<f64>| Restriction::RelativeMagnitude {
        mbar: Grid::Values(mbar),
        bound: RmBound::ParallelTrends,
    };
    let default = Restriction::Smoothness { m: Grid::Default };
    let draws = Some(Bootstrap::new(1_000, Seed(0)));
    let scaled = |value: Option<f64>| value.map(|value| value * UNITS);

    let target = Target::Average { first: 0, last: 1 };
    let same = relative(vec![0.0, 0.7]);
    let cases = [
        (smoothness(0.05), smoothness(0.05 * UNITS), None, None),
        (default.clone(), default, None, None),
        (same.clone(), same.clone(), None, draws),
        (same.clone(), same, Some(Method::IdentifiedSet), None),
    ];
    for (in_small, in_large, method, least_favorable) in cases {
        let of_value = if matches!(in_small, Restriction::Smoothness { .. }) {
            UNITS
        } else {
            1.0
        };
        let options = HonestOptions {
            method,
            least_favorable,
            ..HonestOptions::default()
        };
        let summary = |study: &EventStudy, restriction: &Restriction| {
            calls::summarize(study, &target, restriction, &options).expect("summary")
        };
        let (before, after) = (summary(&small, &in_small), summary(&large, &in_large));
        assert_eq!(
            Some(after.original().estimate),
            scaled(Some(before.original().estimate))
        );
        assert_eq!(after.original().se, scaled(before.original().se));
        assert_eq!(after.rows().len(), before.rows().len());
        for (row, unit) in after.rows().iter().zip(before.rows()) {
            assert_eq!(row.value(), unit.value() * of_value);
            let ends = row.interval().map(|i| (i.lower, i.upper));
            let unit_ends = unit.interval().map(|i| (scaled(i.lower), scaled(i.upper)));
            assert_eq!(ends, unit_ends);
            let set = row.identified().map(|i| (i.lower, i.upper));
            let unit_set = unit
                .identified()
                .map(|i| (scaled(i.lower), scaled(i.upper)));
            assert_eq!(set, unit_set);
        }
    }

    let region = |study: &EventStudy, restriction: Restriction, null: f64| {
        let options = JointPathOptions {
            null,
            least_favorable: draws,
            hybrid: matches!(restriction, Restriction::RelativeMagnitude { .. }),
            ..JointPathOptions::default()
        };
        calls::joint_path(study, &restriction, &options).expect("path")
    };
    let one = |m: f64| Restriction::Smoothness {
        m: Grid::Values(vec![m]),
    };
    for (before, after) in [
        (
            region(&small, one(0.05), 0.1),
            region(&large, one(0.05 * UNITS), 0.1 * UNITS),
        ),
        (
            region(&small, relative(vec![0.5]), 0.1),
            region(&large, relative(vec![0.5]), 0.1 * UNITS),
        ),
    ] {
        assert_eq!(after.critical_value(), before.critical_value());
        for (point, unit) in after.points().iter().zip(before.points()) {
            assert_eq!(point.original().se, scaled(unit.original().se));
            assert_eq!(point.robust().lower, scaled(unit.robust().lower));
            assert_eq!(point.robust().upper, scaled(unit.robust().upper));
            assert_eq!(point.identified().lower, scaled(unit.identified().lower));
            assert_eq!(point.robustly_significant(), unit.robustly_significant());
        }
    }
}

#[test]
fn a_summary_holds_the_estimate_under_parallel_trends() {
    let study = small_study();
    let target = Target::Period(1);
    let restriction = Restriction::Smoothness {
        m: Grid::Values(vec![0.0, 0.05]),
    };
    let summary = calls::summarize(&study, &target, &restriction, &HonestOptions::default())
        .expect("summary");
    let original = honest::original(&study, &target, Level::default()).expect("original");
    assert_eq!(summary.original(), &original);
    let table = summary.to_table();
    let estimates = table.f64("estimate").expect("estimates");
    assert_eq!((estimates.get(0), estimates.get(1)), (Some(0.7), Some(0.7)));
}
