//! The checks of this crate refuse bad input with an `Input` error, and its
//! errors name the concepts the documentation gives them. Uses the helpers
//! of `epistat-testkit`.

use epistat_core::{Concept, InputError, check};
use epistat_testkit::{
    BadInput, assert_concepts, assert_concepts_documented, assert_origin,
    assert_rejects_bad_input_with_codes,
};

#[test]
fn column_checks_reject_bad_columns() {
    let x = [1.0, 2.0, 3.0, 4.0];
    let y = [0.1, 0.2, 0.3, 0.4];
    assert_rejects_bad_input_with_codes("finite and sorted_by", BadInput::code, |bad| {
        Some(match bad {
            BadInput::Empty => check::non_empty("x", bad.column(&x).len()).map(|()| 0),
            BadInput::Mismatched => {
                check::same_length("y", x.len(), bad.column(&y).len()).map(|()| 0)
            }
            BadInput::Nan | BadInput::Infinite => check::finite("x", &bad.column(&x)).map(|()| 0),
            BadInput::Unsorted => {
                check::sorted_by("x", &bad.column(&x), f64::total_cmp).map(|()| 0)
            }
        })
    });
}

#[test]
fn input_errors_name_their_concepts() {
    let errors = [
        InputError::Length {
            what: "a",
            expected: 1,
            found: 0,
        },
        InputError::Empty { what: "a" },
        InputError::NotFinite {
            what: "a",
            row: 0,
            column: None,
        },
        InputError::Domain {
            what: "a",
            value: 0.0,
            domain: "x",
            row: None,
        },
        InputError::Unsorted { what: "a", row: 1 },
        InputError::Duplicate { what: "a", row: 1 },
        InputError::NotConstant { what: "a", unit: 0 },
        InputError::TooLarge {
            what: "a",
            limit: 1,
            found: 2,
        },
        InputError::NotBelow {
            what: "a",
            value: 1.0,
            limit: 1.0,
        },
        InputError::AllZero { what: "a" },
        InputError::Percentage {
            what: "a",
            value: 95.0,
        },
    ];
    let concepts = [
        Concept::Length,
        Concept::Empty,
        Concept::NotFinite,
        Concept::Domain,
        Concept::Unsorted,
        Concept::Duplicate,
        Concept::NotConstant,
        Concept::Domain,
        Concept::Domain,
        Concept::Domain,
        Concept::Domain,
    ];
    let cases: Vec<_> = errors.iter().cloned().zip(concepts).collect();
    assert_concepts(&cases);
    assert_concepts_documented(include_str!("../src/check.rs"), &errors);
    assert_origin("epistat-core", &errors);
}

/// Crate errors wrap these, and clippy's `result_large_err` flags a
/// `Result` whose error passes 128 bytes, so each stays well under it.
#[test]
fn errors_stay_small() {
    use epistat_core::{CoefficientError, CurveError, Refusal};
    assert!(size_of::<InputError>() <= 80, "{}", size_of::<InputError>());
    assert!(size_of::<Refusal>() <= 32, "{}", size_of::<Refusal>());
    assert!(
        size_of::<CoefficientError>() <= 80,
        "{}",
        size_of::<CoefficientError>()
    );
    assert!(size_of::<CurveError>() <= 80, "{}", size_of::<CurveError>());
}
