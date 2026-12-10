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

use epistat_core::{CellFailure, FitError, FitPolicy, SkippedCell};
use epistat_did::Error;
use epistat_did::att_gt::{
    AttGt, AttGtFit, Comparison, FitFailure, PoorOverlap, SkipReason, SmallNeverTreated,
};
use epistat_did::engine::{StaggeredPanel, TripleDidData, TwoPeriodData, nuisance};
use epistat_did::triple_did::TripleDid;
use epistat_did::two_period::{NuisanceOptions, TwoPeriod, TwoPeriodEstimator as Estimator};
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

/// The design separates the arms, which the default policy refuses before
/// the fit is judged; these tests look past that check.
fn separation() -> FitPolicy {
    FitPolicy::strict().accept_separation()
}

fn options(estimator: Estimator) -> TwoPeriod {
    TwoPeriod::new()
        .estimator(estimator)
        .nuisance_policy(separation())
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

fn staggered(x: MatRef<'_, f64>, spec: &AttGt) -> Result<AttGtFit, FitError<AttGtFit, Error>> {
    let unit: Vec<u32> = long(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
    let period = [1_i64, 2].repeat(UNITS);
    let cohort: Vec<Option<i64>> = long(&TREATED.map(|treated| treated.then_some(2)));
    let outcome = long_outcome();
    let panel = StaggeredPanel::builder(&unit, &period, &cohort[..], &outcome)
        .covariates(x)
        .build()
        .map_err(FitError::Failed)?;
    spec.fit_data(&panel)
}

/// The panel of [`staggered`] at periods 1 to 3, with five more units
/// treated from period 3 whose covariates are those of the comparators, so
/// that their cells are estimated and a failed cell of cohort 2 is reported
/// with the fit. Cell (2, 2) is the cell of [`staggered`].
fn staggered_with_a_fitted_cohort(spec: &AttGt) -> Result<AttGtFit, FitError<AttGtFit, Error>> {
    const PERIODS: usize = 3;
    let units = 2 * UNITS - UNITS / 2;
    let unit: Vec<u32> = (0..u32::try_from(units).expect("units"))
        .flat_map(|unit| [unit; PERIODS])
        .collect();
    let period = [1_i64, 2, 3].repeat(units);
    let source = |unit: usize| if unit < UNITS { unit } else { unit - UNITS / 2 };
    let cohort: Vec<Option<i64>> = (0..units)
        .flat_map(|unit| {
            let cohort = if unit >= UNITS {
                Some(3)
            } else {
                TREATED[unit].then_some(2)
            };
            [cohort; PERIODS]
        })
        .collect();
    let outcome: Vec<f64> = (0..units)
        .flat_map(|unit| {
            let change = CHANGE[source(unit)];
            [0.0, change, 2.0 * change]
        })
        .collect();
    let x = Mat::from_fn(units * PERIODS, 3, |row, col| {
        SEPARATED[col][source(row / PERIODS)]
    });
    let panel = StaggeredPanel::builder(&unit, &period, &cohort[..], &outcome)
        .covariates(x.as_ref())
        .build()
        .map_err(FitError::Failed)?;
    spec.fit_data(&panel)
}

fn without_overlap_check() -> AttGt {
    AttGt::new(Comparison::NeverTreated)
        .poor_overlap(PoorOverlap::Accept)
        .small_never_treated(SmallNeverTreated::Accept)
        .cells(CellFailure::Error)
        .nuisance_policy(separation())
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
            options(estimator).fit_data(data),
            Err(FitError::Failed(Error::PropensityFit { fold: None })),
            "{estimator:?}"
        );
    }
    // The default policy refuses the separating design itself.
    for (data, estimator) in [
        (&panel, Estimator::DoublyRobust),
        (&repeated, Estimator::TraditionalDoublyRobust),
    ] {
        assert_eq!(
            TwoPeriod::new().estimator(estimator).fit_data(data),
            Err(FitError::Failed(Error::Separation)),
            "{estimator:?}"
        );
    }
    // Without a propensity score there is nothing to refuse.
    assert!(
        options(Estimator::OutcomeRegression)
            .fit_data(&panel)
            .is_ok()
    );
}

#[test]
fn a_score_that_overshot_is_reported_by_the_nuisance_fit() {
    for (columns, converged) in [(SEPARATED, false), (OVERLAPPING, true)] {
        let x = design(&columns, 1);
        let data = TwoPeriodData::panel(&TREATED, &CHANGE)
            .covariates(x.as_ref())
            .build()
            .expect("data");
        let policy = FitPolicy::strict()
            .accept_separation()
            .accept_non_convergence();
        let score = nuisance::propensity(&data, &NuisanceOptions::new(), policy).expect("fit");
        assert_eq!(score.converged, converged);
        assert!(score.iterations < *NuisanceOptions::new().get_max_iterations());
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
        TripleDid::new()
            .nuisance_policy(separation())
            .fit_data(&data)
            .err(),
        Some(FitError::Failed(Error::PropensityFit { fold: None }))
    );
    assert_eq!(
        TripleDid::new().fit_data(&data).err(),
        Some(FitError::Failed(Error::Separation))
    );
}

#[test]
fn a_score_that_overshot_leaves_the_cell_out_with_its_reason() {
    let reason = |spec: &AttGt| match staggered_with_a_fitted_cohort(spec) {
        Err(FitError::Refused(refused)) => {
            let cells = refused.fit().cells();
            assert!(cells.iter().any(|cell| cell.estimate.is_some()));
            let cell = cells
                .iter()
                .find(|cell| (cell.group, cell.time) == (2, 2))
                .expect("cell (2, 2)");
            cell.skipped.expect("skipped")
        }
        other => panic!("{other:?}"),
    };
    let propensity = SkipReason::FitFailed(FitFailure::Propensity);
    assert_eq!(reason(&without_overlap_check()), propensity);
    assert_eq!(propensity.code(), "fit.propensity");
    // `did`'s overlap check, on by default, comes first.
    assert_eq!(
        reason(&without_overlap_check().poor_overlap(PoorOverlap::Error)),
        SkipReason::PoorOverlap
    );
    // The default policy refuses the separating design before the fit.
    assert_eq!(
        reason(&without_overlap_check().nuisance_policy(FitPolicy::strict())),
        SkipReason::FitFailed(FitFailure::Separation)
    );
    // When no cell is estimated there is no fit to return, and the error
    // names the cell and its reason, whether failed cells are skipped or not.
    let x = design(&SEPARATED, 2);
    for cells in [CellFailure::Error, CellFailure::Skip] {
        match staggered(x.as_ref(), &without_overlap_check().cells(cells)) {
            Err(FitError::Failed(Error::NoEstimableCells { failed })) => assert_eq!(
                failed,
                [SkippedCell::new(
                    "cohort(2):period(2)",
                    propensity.concept(),
                    propensity.code()
                )]
            ),
            other => panic!("{other:?}"),
        }
    }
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
    let nuisance = NuisanceOptions::new().ridge(0.0);
    let pair = TwoPeriod::new()
        .estimator(Estimator::DoublyRobust)
        .nuisance(nuisance)
        .fit_data(&data)
        .expect("estimate");
    let x = design(&OVERLAPPING, 2);
    let cells = staggered(
        x.as_ref(),
        &without_overlap_check()
            .nuisance_policy(FitPolicy::strict())
            .nuisance(nuisance),
    )
    .expect("estimate");
    let cell = cells.cells()[0].estimate.expect("estimated");
    for estimate in [*pair.effect(), cell] {
        // Both logits stop at a relative change in the deviance of 1e-8.
        let se = estimate.se.expect("standard error");
        assert!((estimate.estimate / ATT - 1.0).abs() < 1e-8, "{estimate:?}");
        assert!((se / SE - 1.0).abs() < 1e-8, "{estimate:?}");
    }
}
