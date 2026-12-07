//! Propensity scores whose iterations end away from the maximum of their
//! likelihood.
//!
//! The three covariates of [`SEPARATED`] separate five treated from five
//! comparison units, and the Newton steps of R's `glm` overshoot on them: they
//! stop, reported as converged, with a deviance of 144, above the 13.9 of the
//! intercept alone, and coefficients of `8e15`. The doubly robust standard
//! error formed from that fit, at the default options, is `1.7e7`. `DRDID` 1.4.1, whose logit halves
//! such a step, gives 2.33, and `did` 2.5.1 sets the cell to NA for poor
//! overlap.
//!
//! [`OVERLAPPING`] differs in one value. The maximum exists, near separation:
//! the coefficients reach 145, the largest score is 1 to 15 digits and the
//! reciprocal condition number of the information matrix is `2e-7`. Its
//! references are `DRDID` 1.4.1's:
//!
//! ```r
//! x <- cbind(1, c(4,2,9,1,2,3,0,9,3,2), c(3,5,5,4,8,8,7,6,8,7),
//!            c(0,8,0,5,0,9,3,4,3,3))
//! y <- c(3,2,3,7,6,6,0,0,3,3)
//! DRDID::drdid_panel(y, 0 * y, rep(1:0, each = 5), x)
//! ```

use epistat_did::att_gt::{self, AttGtOptions, FitFailure, SkipReason};
use epistat_did::triple_did::{self, TripleDidData, TripleDidOptions};
use epistat_did::two_period::{
    self, Estimator, NuisanceOptions, TwoPeriodData, TwoPeriodOptions, nuisance,
};
use epistat_did::{Error, StaggeredPanel};
use epistat_linalg::{Mat, MatRef};

const UNITS: usize = 10;
const SEPARATED: [[f64; UNITS]; 3] = [
    [4.0, 2.0, 9.0, 1.0, 2.0, 3.0, 0.0, 9.0, 3.0, 2.0],
    [3.0, 5.0, 5.0, 4.0, 8.0, 8.0, 7.0, 6.0, 8.0, 7.0],
    [0.0, 8.0, 0.0, 5.0, 0.0, 9.0, 6.0, 4.0, 3.0, 3.0],
];
const OVERLAPPING: [[f64; UNITS]; 3] = [
    SEPARATED[0],
    SEPARATED[1],
    [0.0, 8.0, 0.0, 5.0, 0.0, 9.0, 3.0, 4.0, 3.0, 3.0],
];
const TREATED: [bool; UNITS] = [
    true, true, true, true, true, false, false, false, false, false,
];
const CHANGE: [f64; UNITS] = [3.0, 2.0, 3.0, 7.0, 6.0, 6.0, 0.0, 0.0, 3.0, 3.0];

fn options(estimator: Estimator) -> TwoPeriodOptions {
    TwoPeriodOptions {
        estimator,
        ..TwoPeriodOptions::default()
    }
}

/// `columns` with each row repeated `times` times in turn.
fn design(columns: &[[f64; UNITS]; 3], times: usize) -> Mat<f64> {
    Mat::from_fn(UNITS * times, 3, |row, col| columns[col][row / times])
}

/// The panel as two rows per unit, at periods 1 and 2, the change at 2.
fn long<T: Copy>(column: &[T; UNITS]) -> Vec<T> {
    column.iter().flat_map(|&value| [value, value]).collect()
}

fn long_outcome() -> Vec<f64> {
    CHANGE.iter().flat_map(|&change| [0.0, change]).collect()
}

fn staggered(x: MatRef<'_, f64>, options: &AttGtOptions) -> Result<att_gt::AttGt, Error> {
    let unit: Vec<u32> = long(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
    let period = [1_i64, 2].repeat(UNITS);
    let cohort: Vec<Option<i64>> = long(&TREATED.map(|treated| treated.then_some(2)));
    let outcome = long_outcome();
    let panel = StaggeredPanel::builder(&unit, &period, &cohort[..], &outcome)
        .covariates(x)
        .build()?;
    att_gt::estimate(&panel, options)
}

fn without_overlap_check() -> AttGtOptions {
    AttGtOptions {
        refuse_poor_overlap: false,
        refuse_small_never_treated: false,
        skip_failed_cells: false,
        ..AttGtOptions::default()
    }
}

#[test]
fn a_score_that_overshot_is_refused_by_the_two_period_estimators() {
    let x = design(&SEPARATED, 1);
    let panel = TwoPeriodData::panel(&TREATED, &CHANGE)
        .covariates(x.as_ref())
        .build()
        .expect("data");
    let (treated, post, outcome) = (long(&TREATED), [false, true].repeat(UNITS), long_outcome());
    let x_long = design(&SEPARATED, 2);
    let repeated = TwoPeriodData::repeated_cross_section(&treated, &post, &outcome)
        .covariates(x_long.as_ref())
        .build()
        .expect("data");
    for (data, estimator) in [
        (&panel, Estimator::DoublyRobust),
        (&panel, Estimator::InverseProbabilityWeighting),
        (&repeated, Estimator::DoublyRobust),
        (&repeated, Estimator::TraditionalDoublyRobust),
        (&repeated, Estimator::InverseProbabilityWeighting),
    ] {
        assert_eq!(
            two_period::estimate(data, &options(estimator)),
            Err(Error::PropensityFit { fold: None }),
            "{estimator:?}"
        );
    }
    // Without a propensity score there is nothing to refuse.
    assert!(two_period::estimate(&panel, &options(Estimator::OutcomeRegression)).is_ok());
}

#[test]
fn a_score_that_overshot_is_reported_by_the_nuisance_fit() {
    for (columns, converged) in [(SEPARATED, false), (OVERLAPPING, true)] {
        let x = design(&columns, 1);
        let data = TwoPeriodData::panel(&TREATED, &CHANGE)
            .covariates(x.as_ref())
            .build()
            .expect("data");
        let score = nuisance::propensity(&data, &NuisanceOptions::default()).expect("fit");
        assert_eq!(score.converged, converged);
        assert!(score.iterations < NuisanceOptions::default().max_iterations);
    }
}

#[test]
fn a_score_that_overshot_is_refused_by_the_triple_difference() {
    // The units in the eligible partition of both groups are the separated
    // sample; the other partitions repeat it.
    let x = design(&SEPARATED, 2);
    let (group, change) = (long(&TREATED), long(&CHANGE));
    let partition = [true, false].repeat(UNITS);
    let data = TripleDidData::builder(&group, &partition, &change)
        .covariates(x.as_ref())
        .build()
        .expect("data");
    assert_eq!(
        triple_did::estimate(&data, &TripleDidOptions::default()).err(),
        Some(Error::PropensityFit { fold: None })
    );
}

#[test]
fn a_score_that_overshot_leaves_the_cell_out_with_its_reason() {
    let x = design(&SEPARATED, 2);
    let reason = |options: &AttGtOptions| match staggered(x.as_ref(), options) {
        Err(Error::CellFailed { reason, .. }) => reason,
        other => panic!("{other:?}"),
    };
    let propensity = SkipReason::FitFailed(FitFailure::Propensity);
    assert_eq!(reason(&without_overlap_check()), propensity);
    assert_eq!(propensity.code(), "fit.propensity");
    // `did`'s overlap check, on by default, comes first.
    assert_eq!(
        reason(&AttGtOptions {
            refuse_poor_overlap: true,
            ..without_overlap_check()
        }),
        SkipReason::PoorOverlap
    );
}

#[test]
fn a_score_near_separation_keeps_its_estimate() {
    const ATT: f64 = 7.828_735_208_467_38;
    const SE: f64 = 1.562_986_711_460_83;
    let x = design(&OVERLAPPING, 1);
    let data = TwoPeriodData::panel(&TREATED, &CHANGE)
        .covariates(x.as_ref())
        .build()
        .expect("data");
    // `DRDID` has no ridge.
    let options = TwoPeriodOptions {
        nuisance: NuisanceOptions {
            ridge: 0.0,
            ..NuisanceOptions::default()
        },
        ..options(Estimator::DoublyRobust)
    };
    let pair = two_period::estimate(&data, &options).expect("estimate");
    let x = design(&OVERLAPPING, 2);
    let cells = staggered(
        x.as_ref(),
        &AttGtOptions {
            nuisance: options.nuisance,
            ..without_overlap_check()
        },
    )
    .expect("estimate");
    let cell = cells.cells()[0].estimate.expect("estimated");
    for estimate in [pair.estimate, cell] {
        // Both logits stop at a relative change in the deviance of 1e-8.
        let se = estimate.se.expect("standard error");
        assert!((estimate.estimate / ATT - 1.0).abs() < 1e-8, "{estimate:?}");
        assert!((se / SE - 1.0).abs() < 1e-8, "{estimate:?}");
    }
}
