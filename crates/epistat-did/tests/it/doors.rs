//! The table doors that take a column in another coding: a two-period panel
//! given as one row per unit with its change in outcome, and a cohort column
//! in R's coding of never treated.

use epistat_core::{CellFailure, FitError, InputError, Table};
use epistat_did::att_gt::{AttGt, Comparison, SmallNeverTreated};
use epistat_did::engine::{StaggeredPanel, TwoPeriodData};
use epistat_did::two_period::{TwoPeriod, TwoPeriodEstimator};
use epistat_did::{Error, cohort_from_r};
use epistat_kernels::math;
use epistat_linalg::MatRef;

/// Eight units: whether treated, the outcome at the earlier and later
/// period, and a covariate.
const TREATED: [bool; 8] = [true, true, true, false, false, false, false, true];
const BEFORE: [f64; 8] = [1.0, 2.5, 0.5, 1.5, 3.0, 2.0, 0.25, 1.75];
const AFTER: [f64; 8] = [4.0, 4.5, 3.75, 2.0, 3.25, 2.5, 1.0, 4.5];
const X: [f64; 8] = [0.3, -1.2, 0.8, 0.1, -0.4, 1.5, -0.9, 0.6];

fn change() -> Vec<f64> {
    AFTER.iter().zip(&BEFORE).map(|(a, b)| a - b).collect()
}

fn spec() -> TwoPeriod {
    TwoPeriod::new()
        .estimator(TwoPeriodEstimator::OutcomeRegression)
        .treated("treated")
        .terms("x")
}

/// The change door reads the same panel as the long form and as the view, so
/// the three fits agree to the bit.
#[test]
fn a_panel_given_by_its_changes_is_the_long_panel() {
    let change = change();
    let wide = Table::builder()
        .col("treated", &TREATED[..])
        .col("change", change.clone())
        .col("x", X.to_vec())
        .build()
        .expect("table");
    let by_change = spec().change("change").fit(&wide).expect("change door");

    let n = TREATED.len();
    let id: Vec<i64> = (0..8_i64).flat_map(|u| [u, u]).collect();
    let period: Vec<i64> = (0..n).flat_map(|_| [1, 2]).collect();
    let treated: Vec<bool> = TREATED.iter().flat_map(|&t| [t, t]).collect();
    let outcome: Vec<f64> = BEFORE
        .iter()
        .zip(&AFTER)
        .flat_map(|(&b, &a)| [b, a])
        .collect();
    let x: Vec<f64> = X.iter().flat_map(|&x| [x, x]).collect();
    let long = Table::builder()
        .col("id", id)
        .col("period", period)
        .col("treated", treated)
        .col("y", outcome)
        .col("x", x)
        .build()
        .expect("table");
    let by_rows = spec()
        .id("id")
        .period("period")
        .outcome("y")
        .fit(&long)
        .expect("long door");

    let data = TwoPeriodData::panel(&TREATED, &change)
        .covariates(MatRef::from_column_major_slice(&X, n, 1))
        .build()
        .expect("view");
    let by_view = spec().fit_data(&data).expect("view");

    for fit in [&by_rows, &by_view] {
        assert_eq!(by_change.effect(), fit.effect());
        assert_eq!(by_change.influence(), fit.influence());
    }
    // The outcome regression without a ridge is the treated mean change minus
    // the comparators' predicted change, here a regression on x by hand.
    let comparators: Vec<usize> = (0..n).filter(|&i| !TREATED[i]).collect();
    let m = comparators.len() as f64;
    let mean = |f: &dyn Fn(usize) -> f64| comparators.iter().map(|&i| f(i)).sum::<f64>() / m;
    let (x_bar, y_bar) = (mean(&|i| X[i]), mean(&|i| change[i]));
    let slope =
        mean(&|i| (X[i] - x_bar) * (change[i] - y_bar)) / mean(&|i| math::powi(X[i] - x_bar, 2));
    let treated: Vec<usize> = (0..n).filter(|&i| TREATED[i]).collect();
    let att = treated
        .iter()
        .map(|&i| change[i] - (y_bar + slope * (X[i] - x_bar)))
        .sum::<f64>()
        / treated.len() as f64;
    // The default ridge of 1e-8 on a Gram matrix with entries of order one
    // moves the estimate by about 1e-8.
    assert!((by_change.effect().estimate - att).abs() < 1e-7);
}

#[test]
fn a_change_column_is_refused_beside_the_long_roles() {
    let change = change();
    let table = Table::builder()
        .col("id", (0..8_i64).collect::<Vec<_>>())
        .col("treated", &TREATED[..])
        .col("change", change)
        .col("x", X.to_vec())
        .build()
        .expect("table");
    let refused = spec().change("change").id("id").fit(&table);
    assert!(
        matches!(refused, Err(FitError::Failed(Error::Unsupported { .. }))),
        "{refused:?}"
    );
}

/// R's `did` codes never treated as 0; the panel refuses that code, with
/// `cohort_from_r` named in the message, and the converted column fits as
/// the column with `None` does.
#[test]
fn a_cohort_column_in_r_coding_is_refused_and_converted() {
    let unit: Vec<u32> = (0..6).flat_map(|u| [u, u, u]).collect();
    let period: Vec<i64> = (0..6).flat_map(|_| [1, 2, 3]).collect();
    let gname: Vec<f64> = [3.0, 3.0, 0.0, 0.0, f64::INFINITY, 3.0]
        .iter()
        .flat_map(|&g| [g, g, g])
        .collect();
    let y: Vec<f64> = (0..18)
        .map(|i| f64::from(i % 5) + if i % 3 == 2 { 1.0 } else { 0.0 })
        .collect();

    let as_zero: Vec<Option<i64>> = gname
        .iter()
        .map(|&g| g.is_finite().then_some(if g > 0.0 { 3 } else { 0 }))
        .collect();
    let refused = StaggeredPanel::builder(&unit, &period, &as_zero, &y).build();
    match refused {
        Err(Error::Input(error @ InputError::Domain { .. })) => {
            assert!(error.to_string().contains("cohort_from_r"), "{error}");
        }
        other => panic!("{other:?}"),
    }

    let converted = cohort_from_r(&gname).expect("R coding");
    let by_hand: Vec<Option<i64>> = gname
        .iter()
        .map(|&g| (g.is_finite() && g > 0.0).then_some(3))
        .collect();
    assert_eq!(converted, by_hand);
    let spec = AttGt::new(Comparison::NeverTreated)
        .small_never_treated(SmallNeverTreated::Accept)
        .cells(CellFailure::Skip);
    let fit = |cohort: &[Option<i64>]| {
        let panel = StaggeredPanel::builder(&unit, &period, cohort, &y)
            .build()
            .expect("panel");
        spec.fit_data(&panel).expect("fit")
    };
    assert_eq!(fit(&converted).cells(), fit(&by_hand).cells());
}
