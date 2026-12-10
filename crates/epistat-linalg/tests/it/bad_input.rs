//! The entry points that take columns or a system refuse an empty, short,
//! NaN, infinite or unsorted argument with an `Input` error and the code of
//! the check that refuses it, through
//! `epistat_testkit::assert_rejects_bad_input_with_codes`. A kind an entry
//! point accepts is not tried: an empty set of internal knots is a spline
//! without internal knots. The solves of the fallback sequence refuse NaN or
//! an infinity in the matrix or the right-hand side before they factorise;
//! the wrappers of `solve` return faer's result for them as it is.

use epistat_core::{Concept, Table};
use epistat_linalg::basis::{
    BSpline, NaturalSpline, RestrictedCubic, harrell_knots, natural_spline_knots,
};
use epistat_linalg::design::{Design, Intercept, Terms, independent_columns};
use epistat_linalg::{
    Attempt, Error, Mat, congruence, inverse, small, solve, weighted_gram, weighted_xtz,
};
use epistat_testkit::{BadInput, assert_rejects_bad_input_with_codes};

const X: [f64; 6] = [0.3, 1.2, -0.4, 2.2, 0.9, 1.7];
const WEIGHTS: [f64; 6] = [1.0, 0.5, 2.0, 1.0, 0.25, 1.0];

/// The code of a bad column among several: an empty column differs in length
/// from the others, so it is a length error.
fn several(bad: BadInput) -> Concept {
    match bad {
        BadInput::Empty => Concept::Length,
        other => other.code(),
    }
}

/// The kinds that spoil one of several columns of numbers in any order.
fn columns(bad: BadInput) -> bool {
    bad != BadInput::Unsorted
}

/// A design with an intercept and the column `X`.
fn design() -> Mat<f64> {
    let table = Table::builder().col("x", X).build().unwrap();
    let terms = Terms::new().numeric("x");
    Design::build(&terms, &table, Intercept::Included)
        .unwrap()
        .x()
        .to_owned()
}

/// The design of the numeric columns `a` and `b`, without an intercept.
fn design_of(a: &[f64], b: &[f64]) -> Result<Design, epistat_linalg::Error> {
    let table = Table::builder().col("a", a).col("b", b).build()?;
    Design::build(
        &Terms::new().numeric("a").numeric("b"),
        &table,
        Intercept::Excluded,
    )
}

#[test]
fn designs_and_products_refuse_bad_columns() {
    // An empty column differs in length from the other, so the table
    // refuses it as a length error, as the other spoiled lengths.
    assert_rejects_bad_input_with_codes("Design::build", several, |bad| {
        columns(bad).then(|| design_of(&bad.column(&X), &X))
    });
    let x = design();
    assert_rejects_bad_input_with_codes("weighted_gram", several, |bad| {
        columns(bad).then(|| weighted_gram(x.as_ref(), &bad.column(&WEIGHTS)))
    });
    assert_rejects_bad_input_with_codes("weighted_xtz weights", several, |bad| {
        columns(bad).then(|| weighted_xtz(x.as_ref(), &bad.column(&WEIGHTS), &X))
    });
    assert_rejects_bad_input_with_codes(
        "weighted_xtz z",
        |_| Concept::Length,
        |bad| {
            matches!(bad, BadInput::Empty | BadInput::Mismatched)
                .then(|| weighted_xtz(x.as_ref(), &WEIGHTS, &bad.column(&X)))
        },
    );
    assert_rejects_bad_input_with_codes("independent_columns", several, |bad| {
        columns(bad).then(|| independent_columns(x.as_ref(), &bad.column(&WEIGHTS), None, 1e-8))
    });
}

#[test]
fn solves_refuse_a_right_hand_side_of_another_length() {
    let a = Mat::from_fn(3, 3, |i, j| if i == j { 2.0 } else { 0.5 });
    let b = [1.0, 2.0, 3.0];
    let rhs = |bad: BadInput| {
        let column = bad.column(&b);
        Mat::from_fn(column.len(), 1, |i, _| column[i])
    };
    let shape = |bad: BadInput| matches!(bad, BadInput::Empty | BadInput::Mismatched);
    let length = |_: BadInput| Concept::Length;
    let solvable = |bad: BadInput| bad != BadInput::Unsorted;
    let checked = |bad: BadInput| match bad {
        BadInput::Nan | BadInput::Infinite => Concept::NotFinite,
        _ => Concept::Length,
    };
    assert_rejects_bad_input_with_codes("solve", checked, |bad| {
        solvable(bad).then(|| solve(a.as_ref(), rhs(bad).as_ref(), &Attempt::SYMMETRIC))
    });
    assert_rejects_bad_input_with_codes("Factor::solve", checked, |bad| {
        solvable(bad).then(|| {
            epistat_linalg::Factor::new(a.as_ref(), &Attempt::SYMMETRIC)
                .and_then(|factor| factor.solve(rhs(bad).as_ref()))
        })
    });
    assert_rejects_bad_input_with_codes(
        "solve matrix",
        |_| Concept::NotFinite,
        |bad| {
            matches!(bad, BadInput::Nan | BadInput::Infinite).then(|| {
                let mut spoiled = a.clone();
                spoiled[(2, 1)] = bad.column(&[1.0])[0];
                solve(
                    spoiled.as_ref(),
                    Mat::<f64>::ones(3, 1).as_ref(),
                    &Attempt::SYMMETRIC,
                )
            })
        },
    );
    assert_rejects_bad_input_with_codes(
        "solve attempts",
        |_| Concept::Empty,
        |bad| {
            (bad == BadInput::Empty)
                .then(|| solve(a.as_ref(), Mat::<f64>::ones(3, 1).as_ref(), &[]))
        },
    );
    assert_eq!(
        solve(a.as_ref(), Mat::<f64>::ones(3, 1).as_ref(), &[]).unwrap_err(),
        Error::NoAttempts
    );
    assert_rejects_bad_input_with_codes("lu_partial", length, |bad| {
        shape(bad).then(|| epistat_linalg::solve::lu_partial(a.as_ref(), rhs(bad).as_ref()))
    });
    assert_rejects_bad_input_with_codes("llt", length, |bad| {
        shape(bad).then(|| epistat_linalg::solve::llt(a.as_ref(), rhs(bad).as_ref()))
    });
    assert_rejects_bad_input_with_codes("least_squares", length, |bad| {
        shape(bad).then(|| epistat_linalg::solve::least_squares(a.as_ref(), rhs(bad).as_ref()))
    });
    assert_rejects_bad_input_with_codes("congruence", length, |bad| {
        shape(bad).then(|| {
            let side = bad.column(&b).len();
            congruence(a.as_ref(), Mat::<f64>::identity(side, side).as_ref())
        })
    });
    let not_square = Mat::from_fn(3, 2, |i, j| (i + j) as f64);
    assert_rejects_bad_input_with_codes("inverse", length, |bad| {
        (bad == BadInput::Mismatched).then(|| inverse(not_square.as_ref(), &Attempt::SYMMETRIC))
    });
    let lower = [2.0, 0.0, 0.0, 0.5, 1.5, 0.0, 0.2, 0.3, 1.0];
    assert_rejects_bad_input_with_codes("small::cholesky_solve", length, |bad| {
        shape(bad).then(|| small::cholesky_solve(&lower, 3, &mut bad.column(&b)))
    });
    assert_rejects_bad_input_with_codes("small::cholesky_inverse", length, |bad| {
        shape(bad).then(|| small::cholesky_inverse(&bad.column(&lower), 3))
    });
}

#[test]
fn bases_refuse_bad_knots() {
    let internal = [0.3, 0.5, 0.7];
    // A knot that is NaN or infinite is not strictly inside the boundary.
    let inside = |bad: BadInput| match bad {
        BadInput::Nan | BadInput::Infinite => Concept::Domain,
        other => other.code(),
    };
    let spoils =
        |bad: BadInput| matches!(bad, BadInput::Nan | BadInput::Infinite | BadInput::Unsorted);
    assert_rejects_bad_input_with_codes("BSpline::new", inside, |bad| {
        spoils(bad).then(|| BSpline::new(3, &bad.column(&internal), 0.0, 1.0))
    });
    assert_rejects_bad_input_with_codes("NaturalSpline::new", inside, |bad| {
        spoils(bad).then(|| NaturalSpline::new(&bad.column(&internal), (0.0, 1.0), false))
    });
    let knots = [0.0, 1.0, 2.0, 3.0, 4.0];
    // Fewer than three knots, none included, is the crate's own refusal.
    let rcs = |bad: BadInput| match bad {
        BadInput::Empty => Concept::Domain,
        other => other.code(),
    };
    assert_rejects_bad_input_with_codes("RestrictedCubic::new", rcs, |bad| {
        (bad != BadInput::Mismatched).then(|| RestrictedCubic::new(&bad.column(&knots), false))
    });
    let sample: Vec<f64> = (0..40).map(|i| f64::from(i) / 4.0).collect();
    // No observations are too few to place knots on.
    let observations = |bad: BadInput| match bad {
        BadInput::Empty => Concept::Empty,
        other => other.code(),
    };
    let values =
        |bad: BadInput| matches!(bad, BadInput::Empty | BadInput::Nan | BadInput::Infinite);
    assert_rejects_bad_input_with_codes("harrell_knots", observations, |bad| {
        values(bad).then(|| harrell_knots(&bad.column(&sample), 4, 0.05))
    });
    // No observations have no range to place the boundary knots at.
    let boundary = |bad: BadInput| match bad {
        BadInput::Empty => Concept::Domain,
        other => other.code(),
    };
    assert_rejects_bad_input_with_codes("natural_spline_knots", boundary, |bad| {
        values(bad).then(|| natural_spline_knots(&bad.column(&sample), 4, false, None))
    });
    // The variants behind the shared concepts above.
    for bad in [BadInput::Nan, BadInput::Infinite] {
        let knots = bad.column(&internal);
        assert_eq!(
            BSpline::new(3, &knots, 0.0, 1.0).unwrap_err(),
            Error::OutsideBoundary
        );
        assert_eq!(
            NaturalSpline::new(&knots, (0.0, 1.0), false).unwrap_err(),
            Error::OutsideBoundary
        );
    }
    assert_eq!(
        RestrictedCubic::new(&[], false).unwrap_err(),
        Error::TooFewKnots
    );
    assert_eq!(
        harrell_knots(&[], 4, 0.05).unwrap_err(),
        Error::TooFewObservations
    );
    assert_eq!(
        natural_spline_knots(&[], 4, false, None).unwrap_err(),
        Error::Boundary
    );
}
