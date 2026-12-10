//! The entry points that take floating-point columns meet bad input with an
//! error of kind input and the shared code of the check, never a panic, and
//! the error codes are unique.

use crate::days::*;
use std::fmt::Debug;

use epistat_core::Col;
use epistat_core::{Classify, Concept, DateCol, Day};
use epistat_register::comorbidity::{
    ComorbidityMap, IndexDay, IndexTable, ScoreWeights, charlson_quan2011, flags_at_index,
};
use epistat_register::engine::{Purchases, drug_use_periods, fit_waiting_times, waiting_times};
use epistat_register::events::{ConfirmBy, EventRows, Lookback, PersonWindows, Rule, evaluate};
use epistat_register::exposure::{
    Assumption, Dispensings, DoseRule, Periods, Stock, Supply, exposure_periods,
};
use epistat_register::intervals::{
    SpanSet, clip, complement_within, intersect, subtract, validate_intervals,
};
use epistat_register::lexis::{Cuts, labels, split_at, split_at_into};
use epistat_register::pedigree::{
    CousinKinds, ParentRule, Pedigree, SiblingKinds, consensus_parents, delivery_order,
    multiple_birth_groups,
};
use epistat_register::pre2dup::{GroupParameters, Pre2dup};
use epistat_register::relations::connected_components;
use epistat_register::residence::{
    Direction, Events, SameDay, first_departure_on_or_after, residence_spells, resident_on,
};
use epistat_register::spans::merge_sorted_spans;
use epistat_register::wtd::{WaitingTime, Wtd, WtdFamily};
use epistat_register::{AgeRule, CodeItemProblem, CrosswalkProblem, Error, PedigreeProblem};
use epistat_testkit::{
    BadInput, assert_concepts, assert_input_error_code, assert_rejects_bad_input_with_codes,
};

/// `call` fails with an input error of `concept`, and the error is the
/// variant `variant` matches.
fn assert_refused<T: Debug>(
    label: &str,
    concept: Concept,
    variant: impl Fn(&Error) -> bool,
    call: impl Fn() -> Result<T, Error>,
) {
    assert_input_error_code(label, concept, &call);
    let error = call().expect_err(label);
    assert!(variant(&error), "{label}: {error:?}");
}

#[test]
fn the_waiting_time_fit_rejects_bad_times() {
    let times = [1.0, 2.0, 4.0, 7.0, 9.0];
    let wtd = Wtd::new(WtdFamily::LogNormal, uday(0), uday(30));
    // An empty column has fewer than the three times the fit needs, which is
    // empty in the concepts' terms.
    assert_rejects_bad_input_with_codes("fit_waiting_times", BadInput::code, |bad| match bad {
        BadInput::Empty | BadInput::Nan | BadInput::Infinite => {
            Some(fit_waiting_times(&wtd, &bad.column(&times)))
        }
        _ => None,
    });
    assert!(matches!(
        fit_waiting_times(&wtd, &[]),
        Err(epistat_core::FitError::Failed(Error::TooFew {
            needed: 3,
            ..
        }))
    ));
}

#[test]
fn exposure_periods_reject_bad_quantities() {
    let offsets = [0, 2, 4];
    let group = [Some(0); 4];
    let day = [0, 20, 5, 30];
    let quantity = [30.0, 30.0, 60.0, 30.0];
    let assumptions = [Assumption {
        dose_default: 1.0,
        dose_min: 0.5,
        dose_max: 2.0,
        max_stock_days: 30.0,
        grace_days: 7.0,
    }];
    let supply = Supply {
        assumptions: &assumptions,
        rule: DoseRule::Default,
        stock: Stock::CarryForward,
        pauses: None,
    };
    // The quantity has one value per day, so an empty one is of the wrong
    // length.
    let code = |bad: BadInput| match bad {
        BadInput::Empty => Concept::Length,
        other => other.code(),
    };
    assert_rejects_bad_input_with_codes("exposure_periods", code, |bad| match bad {
        BadInput::Empty | BadInput::Nan | BadInput::Infinite | BadInput::Mismatched => {
            let quantity = bad.column(&quantity);
            Some(exposure_periods(
                &Dispensings {
                    person_offsets: &offsets,
                    group: &group,
                    day: ucol(day),
                    quantity: &quantity,
                },
                &supply,
            ))
        }
        BadInput::Unsorted => None,
    });
}

#[test]
fn drug_use_periods_reject_bad_packages() {
    let offsets = [0, 2, 4];
    let group = [Some(0); 4];
    let day = [0, 20, 5, 30];
    let ddd = [Some(30.0); 4];
    let packages = [1.0, 1.0, 2.0, 1.0];
    let refill = [None; 4];
    let groups = [GroupParameters {
        lower_ddd_per_day: 0.5,
        common_ddd_per_day: 1.0,
        upper_ddd_per_day: 2.0,
        min_period_days: 14.0,
        max_refill_days: 90.0,
    }];
    let pre2dup = Pre2dup::new(groups);
    let code = |bad: BadInput| match bad {
        BadInput::Empty => Concept::Length,
        other => other.code(),
    };
    assert_rejects_bad_input_with_codes("drug_use_periods", code, |bad| match bad {
        BadInput::Empty | BadInput::Nan | BadInput::Infinite | BadInput::Mismatched => {
            let packages = bad.column(&packages);
            Some(drug_use_periods(
                &Purchases {
                    person_offsets: &offsets,
                    group: &group,
                    day: ucol(day),
                    ddd: Col::from(&ddd[..]),
                    packages: &packages,
                    typical_refill_days: Col::from(&refill[..]),
                },
                &pre2dup,
                None,
            ))
        }
        BadInput::Unsorted => None,
    });
}

#[test]
fn a_missing_period_has_no_end_day() {
    let periods = Periods::default();
    assert_eq!(periods.end_day(0), None);
    assert_eq!(periods.last_day(0), None);
}

#[test]
fn the_errors_name_their_concepts() {
    use Concept::{Domain, Duplicate, Empty, Role, UnsupportedOption};
    let errors = [
        Error::EndBeforeStart { what: "x", row: 0 },
        Error::OutOfRange {
            what: "x",
            row: Some(0),
            value: 1,
            limit: 1,
        },
        Error::FirstRowBeginsNoKey { what: "x" },
        Error::DayOverflow { what: "x", row: 0 },
        Error::CodeItem {
            item: String::new(),
            problem: CodeItemProblem::Empty,
        },
        Error::DuplicateName {
            what: "x",
            name: String::new(),
        },
        Error::UnknownName {
            what: "x",
            name: String::new(),
        },
        Error::Supersedes {
            key: String::new(),
            target: String::new(),
        },
        Error::SharedCode {
            what: "x",
            first: String::new(),
            second: String::new(),
        },
        Error::NoItems { set: String::new() },
        Error::Crosswalk {
            from: String::new(),
            to: String::new(),
            problem: CrosswalkProblem::Repeated,
        },
        Error::Pedigree {
            person: 0,
            problem: PedigreeProblem::SameParents,
        },
        Error::GroupTooLarge {
            what: "x",
            id: 0,
            size: 2,
            limit: 1,
        },
        Error::Required { what: "x", by: "y" },
        Error::TooFew {
            what: "x",
            needed: 3,
            found: 0,
        },
        Error::MissingReferenceYear(1900),
        Error::MissingYears(vec![1900]),
    ];
    let concepts = [
        Domain,
        Domain,
        Domain,
        Domain,
        Domain,
        Duplicate,
        Domain,
        Domain,
        Duplicate,
        UnsupportedOption,
        Duplicate,
        Domain,
        Domain,
        Role,
        Empty,
        Domain,
        Domain,
    ];
    assert_eq!(errors.len(), concepts.len());
    let cases: Vec<(Error, Concept)> = errors.into_iter().zip(concepts).collect();
    assert_concepts(&cases);
    assert_eq!(Error::MissingYears(vec![]).code(), Domain);
}

/// A column of days spoiled as `bad` spoils a column; NaN and infinities have
/// no counterpart among days.
fn days(bad: BadInput, good: &[i64]) -> Option<Vec<i64>> {
    let mut column = good.to_vec();
    match bad {
        BadInput::Empty => column.clear(),
        BadInput::Mismatched => {
            column.pop();
        }
        BadInput::Unsorted => column.reverse(),
        BadInput::Nan | BadInput::Infinite => return None,
    }
    Some(column)
}

#[test]
fn the_day_columns_refuse_a_wrong_length() {
    let new_key = [true, false, false, true];
    let start = [0_i64, 10, 20, 5];
    let end = [8_i64, 15, 30, 9];
    let length = |_: BadInput| Concept::Length;
    assert_rejects_bad_input_with_codes("merge_sorted_spans", length, |bad| {
        matches!(bad, BadInput::Empty | BadInput::Mismatched).then(|| {
            let end = days(bad, &end).expect("a day column");
            merge_sorted_spans(&new_key, &start, &end, 0)
        })
    });
    assert_rejects_bad_input_with_codes("split_at", length, |bad| {
        matches!(bad, BadInput::Empty | BadInput::Mismatched).then(|| {
            let end = days(bad, &end).expect("a day column");
            split_at(&ucol(start), &ucol(&end), &[Cuts::CalendarYears])
        })
    });
}

#[test]
fn waiting_times_refuse_bad_offsets_and_days() {
    let offsets = [0_usize, 2, 4];
    let day = [3_i64, 40, 10, 200];
    assert_rejects_bad_input_with_codes("waiting_times", BadInput::code, |bad| {
        let day = days(bad, &day)?;
        // The days of a person need no order: the first and last in the
        // window are found by scanning.
        matches!(bad, BadInput::Mismatched).then(|| {
            waiting_times(
                &offsets,
                &ucol(&day),
                uday(0),
                uday(365),
                WaitingTime::Forward,
            )
        })
    });
}

/// A column of any type spoiled as `bad`: emptied, one row short or reversed.
/// NaN and infinities have no counterpart outside floating-point columns.
fn rows<T: Clone>(bad: BadInput, good: &[T]) -> Option<Vec<T>> {
    let mut column = good.to_vec();
    match bad {
        BadInput::Empty => column.clear(),
        BadInput::Mismatched => {
            column.pop();
        }
        BadInput::Unsorted => column.reverse(),
        BadInput::Nan | BadInput::Infinite => return None,
    }
    Some(column)
}

/// The code of a column that is one of several: emptied, it differs in
/// length from the others.
fn among_several(bad: BadInput) -> Concept {
    match bad {
        BadInput::Empty => Concept::Length,
        other => other.code(),
    }
}

/// Whether `bad` changes the length of a column.
fn length_only(bad: BadInput) -> bool {
    matches!(bad, BadInput::Empty | BadInput::Mismatched)
}

#[test]
fn the_residence_entry_points_refuse_bad_columns() {
    let offsets = [0_usize, 2, 4];
    let day = [3_i64, 9, 5, 20];
    let direction = [Direction::Out, Direction::In, Direction::Out, Direction::In];
    let person = [0_u32, 1, 1];
    let query = [4_i64, 7, 30];
    let window_start = [0_i64, 10];
    let window_end = [100_i64, 100];
    let spells = residence_spells(
        &Events {
            person_offsets: &offsets,
            day: ucol(day),
            direction: &direction,
        },
        SameDay::Cancel,
    )
    .expect("valid events");

    // The days of a person must not decrease, and the offsets must lay out
    // the events; a reversed offset column starts at a nonzero offset, which
    // has its own code.
    assert_rejects_bad_input_with_codes("residence_spells days", among_several, |bad| {
        let day = rows(bad, &day)?;
        Some(residence_spells(
            &Events {
                person_offsets: &offsets,
                day: ucol(&day),
                direction: &direction,
            },
            SameDay::Cancel,
        ))
    });
    assert_rejects_bad_input_with_codes("residence_spells direction", among_several, |bad| {
        let direction = rows(bad, &direction).filter(|_| length_only(bad))?;
        Some(residence_spells(
            &Events {
                person_offsets: &offsets,
                day: ucol(day),
                direction: &direction,
            },
            SameDay::Cancel,
        ))
    });
    assert_rejects_bad_input_with_codes("residence_spells offsets", BadInput::code, |bad| {
        let offsets = rows(bad, &offsets).filter(|_| bad != BadInput::Unsorted)?;
        Some(residence_spells(
            &Events {
                person_offsets: &offsets,
                day: ucol(day),
                direction: &direction,
            },
            SameDay::Cancel,
        ))
    });
    // The query columns are paired by row and need no order.
    assert_rejects_bad_input_with_codes("resident_on person", among_several, |bad| {
        let person = rows(bad, &person).filter(|_| length_only(bad))?;
        Some(resident_on(&spells, &person, &ucol(query)))
    });
    assert_rejects_bad_input_with_codes("resident_on day", among_several, |bad| {
        let query = rows(bad, &query).filter(|_| length_only(bad))?;
        Some(resident_on(&spells, &person, &ucol(&query)))
    });
    assert_rejects_bad_input_with_codes("first_departure day", among_several, |bad| {
        let query = rows(bad, &query).filter(|_| length_only(bad))?;
        Some(first_departure_on_or_after(
            &Events {
                person_offsets: &offsets,
                day: ucol(day),
                direction: &direction,
            },
            SameDay::Cancel,
            &person,
            &ucol(&query),
        ))
    });
    // One window per person.
    assert_rejects_bad_input_with_codes("span_set window start", among_several, |bad| {
        let window_start = rows(bad, &window_start).filter(|_| length_only(bad))?;
        Some(spells.span_set(&ucol(&window_start), &ucol(window_end)))
    });
    assert_rejects_bad_input_with_codes("span_set window end", among_several, |bad| {
        let window_end = rows(bad, &window_end).filter(|_| length_only(bad))?;
        Some(spells.span_set(&ucol(window_start), &ucol(&window_end)))
    });
    assert_refused(
        "span_set window",
        Concept::Domain,
        |e| matches!(e, Error::EndBeforeStart { .. }),
        || spells.span_set(&ucol([50, 10]), &ucol([40, 100])),
    );
    assert_refused(
        "resident_on person",
        Concept::Domain,
        |e| matches!(e, Error::OutOfRange { .. }),
        || resident_on(&spells, &[2], &ucol([0])),
    );
}

#[test]
fn the_interval_entry_points_refuse_bad_columns() {
    let key_offsets = [0_usize, 2, 4];
    let start = [0_i64, 10, 0, 20];
    let end = [5_i64, 15, 8, 25];
    let set = |start: &[i64], end: &[i64], offsets: &[usize]| {
        SpanSet::new(udays(start), udays(end), offsets.to_vec())
    };
    let good = set(&start, &end, &key_offsets).expect("a valid set");
    let one_key = set(&start[..2], &end[..2], &key_offsets[..2]).expect("a valid set");
    let no_key = set(&[], &[], &[0]).expect("a valid set");
    let window_start = [0_i64, 0];
    let window_end = [30_i64, 30];

    // An interval column of the wrong length, and intervals that overlap.
    assert_rejects_bad_input_with_codes("SpanSet::new start", among_several, |bad| {
        let start = rows(bad, &start).filter(|_| length_only(bad))?;
        Some(set(&start, &end, &key_offsets))
    });
    assert_rejects_bad_input_with_codes("SpanSet::new end", among_several, |bad| {
        let end = rows(bad, &end).filter(|_| length_only(bad))?;
        Some(set(&start, &end, &key_offsets))
    });
    assert_rejects_bad_input_with_codes("SpanSet::new offsets", BadInput::code, |bad| {
        let offsets = rows(bad, &key_offsets).filter(|_| bad != BadInput::Unsorted)?;
        Some(set(&start, &end, &offsets))
    });
    assert_input_error_code("SpanSet::new overlap", Concept::Unsorted, || {
        set(&[0, 3], &[5, 8], &[0, 2])
    });
    assert_refused(
        "SpanSet::new inverted",
        Concept::Domain,
        |e| matches!(e, Error::EndBeforeStart { .. }),
        || set(&[9], &[4], &[0, 1]),
    );
    assert_rejects_bad_input_with_codes("from_closed last_day", among_several, |bad| {
        let last = rows(bad, &[4_i64, 14, 7, 24]).filter(|_| length_only(bad))?;
        Some(SpanSet::from_closed(
            &ucol(start),
            &ucol(&last),
            key_offsets.to_vec(),
        ))
    });
    assert_refused(
        "from_closed",
        Concept::Domain,
        |e| matches!(e, Error::DayOverflow { .. }),
        || SpanSet::from_closed(&ucol([0]), &DateCol::of_days(vec![Day::MAX]), vec![0, 1]),
    );
    let open_start = [Some(0_i64), None, Some(0), Some(20)];
    let open_end = [Some(4_i64), Some(14), None, Some(24)];
    assert_rejects_bad_input_with_codes("from_closed_within start", among_several, |bad| {
        let open_start = rows(bad, &open_start).filter(|_| length_only(bad))?;
        Some(SpanSet::from_closed_within(
            &uocol(&open_start),
            &uocol(open_end),
            &key_offsets,
            &ucol(window_start),
            &ucol(window_end),
        ))
    });
    assert_rejects_bad_input_with_codes("from_closed_within window", among_several, |bad| {
        let window_end = rows(bad, &window_end).filter(|_| length_only(bad))?;
        Some(SpanSet::from_closed_within(
            &uocol(open_start),
            &uocol(open_end),
            &key_offsets,
            &ucol(window_start),
            &ucol(&window_end),
        ))
    });
    assert_refused(
        "from_closed_within window",
        Concept::Domain,
        |e| matches!(e, Error::EndBeforeStart { .. }),
        || {
            SpanSet::from_closed_within(
                &uocol(open_start),
                &uocol(open_end),
                &key_offsets,
                &ucol([30, 0]),
                &ucol([0, 30]),
            )
        },
    );
    // The other set must have the keys of the first.
    assert_rejects_bad_input_with_codes("intersect", among_several, |bad| {
        let other = match bad {
            BadInput::Empty => &no_key,
            BadInput::Mismatched => &one_key,
            _ => return None,
        };
        Some(intersect(&good, other))
    });
    assert_rejects_bad_input_with_codes("subtract", among_several, |bad| {
        let other = match bad {
            BadInput::Empty => &no_key,
            BadInput::Mismatched => &one_key,
            _ => return None,
        };
        Some(subtract(&good, other))
    });
    assert_rejects_bad_input_with_codes("clip lo", among_several, |bad| {
        let lo = rows(bad, &window_start).filter(|_| length_only(bad))?;
        Some(clip(&good, &ucol(&lo), &ucol(window_end)))
    });
    assert_rejects_bad_input_with_codes("clip hi", among_several, |bad| {
        let hi = rows(bad, &window_end).filter(|_| length_only(bad))?;
        Some(clip(&good, &ucol(window_start), &ucol(&hi)))
    });
    assert_rejects_bad_input_with_codes("complement_within", among_several, |bad| {
        let hi = rows(bad, &window_end).filter(|_| length_only(bad))?;
        Some(complement_within(&good, &ucol(window_start), &ucol(&hi)))
    });
    assert_refused(
        "clip window",
        Concept::Domain,
        |e| matches!(e, Error::EndBeforeStart { .. }),
        || clip(&good, &ucol([30, 0]), &ucol([0, 30])),
    );
    // The origins and windows of the time-scale views have one entry per key.
    assert_rejects_bad_input_with_codes("switches", among_several, |bad| {
        let origin = rows(bad, &[0_i64, 0]).filter(|_| length_only(bad))?;
        Some(good.switches(&ucol(&origin)))
    });
    assert_rejects_bad_input_with_codes("follow_up_rows origin", among_several, |bad| {
        let origin = rows(bad, &[0_i64, 0]).filter(|_| length_only(bad))?;
        Some(good.follow_up_rows(&ucol(window_start), &ucol(window_end), &ucol(&origin)))
    });
    assert_rejects_bad_input_with_codes("follow_up_rows window", among_several, |bad| {
        let hi = rows(bad, &window_end).filter(|_| length_only(bad))?;
        Some(good.follow_up_rows(&ucol(window_start), &ucol(&hi), &ucol([0, 0])))
    });
    // Raw columns with missing values are counted, not refused, but they
    // must be of one length.
    let raw_start = [Some(0_i64), None, Some(4)];
    let raw_end = [Some(5_i64), Some(9), None];
    assert_rejects_bad_input_with_codes("validate_intervals", among_several, |bad| {
        let raw_end = rows(bad, &raw_end).filter(|_| length_only(bad))?;
        Some(validate_intervals(&uocol(raw_start), &uocol(&raw_end)))
    });
}

#[test]
fn merged_spans_refuse_bad_columns() {
    let new_key = [true, false, false, true];
    let start = [0_i64, 10, 20, 5];
    let end = [8_i64, 15, 30, 9];
    let merged = merge_sorted_spans(&new_key, &start, &end, 0).expect("valid spans");
    assert_rejects_bad_input_with_codes("merge_sorted_spans start", among_several, |bad| {
        let start = rows(bad, &start).filter(|_| length_only(bad))?;
        Some(merge_sorted_spans(&new_key, &start, &end, 0))
    });
    assert_rejects_bad_input_with_codes("merge_sorted_spans new_key", among_several, |bad| {
        let new_key = rows(bad, &new_key).filter(|_| length_only(bad))?;
        Some(merge_sorted_spans(&new_key, &start, &end, 0))
    });
    // A reversed end column puts a row's end before its start.
    assert_rejects_bad_input_with_codes(
        "merge_sorted_spans end order",
        |_| Concept::Domain,
        |bad| {
            let end = rows(bad, &end).filter(|_| bad == BadInput::Unsorted)?;
            Some(merge_sorted_spans(&new_key, &start, &end, 0))
        },
    );
    let mut reversed = end;
    reversed.reverse();
    assert_refused(
        "merge_sorted_spans end order",
        Concept::Domain,
        |e| matches!(e, Error::EndBeforeStart { .. }),
        || merge_sorted_spans(&new_key, &start, &reversed, 0),
    );
    assert_refused(
        "merge_sorted_spans",
        Concept::Domain,
        |e| matches!(e, Error::FirstRowBeginsNoKey { .. }),
        || merge_sorted_spans(&[false, true], &[0, 5], &[1, 6], 0),
    );
    // The starts of a key must not decrease, and the grace is not negative.
    assert_input_error_code("merge_sorted_spans start order", Concept::Unsorted, || {
        merge_sorted_spans(&[true, false], &[5, 4], &[6, 6], 0)
    });
    assert_input_error_code("merge_sorted_spans grace", Concept::Domain, || {
        merge_sorted_spans(&new_key, &start, &end, -1)
    });
    assert_rejects_bad_input_with_codes("bounds start", among_several, |bad| {
        let start = rows(bad, &start).filter(|_| length_only(bad))?;
        Some(merged.bounds(&ucol(&start), &ucol(end)))
    });
    assert_rejects_bad_input_with_codes("bounds end", among_several, |bad| {
        let end = rows(bad, &end).filter(|_| length_only(bad))?;
        Some(merged.bounds(&ucol(start), &ucol(&end)))
    });
    assert_refused(
        "bounds",
        Concept::Domain,
        |e| matches!(e, Error::OutOfRange { .. }),
        || merged.bounds(&ucol(&start[..1]), &ucol(&end[..1])),
    );
}

#[test]
fn the_lexis_cuts_refuse_bad_columns() {
    let start = [0_i64, 10, 20, 5];
    let end = [8_i64, 15, 30, 9];
    let birth = [-9000_i64, -8000, -7000, -6000];
    let entry = [0_i64, 1, 2, 3];
    let per_row_offsets = [0_usize, 1, 2, 3, 4];
    let per_row_at = [4_i64, 12, 25, 7];
    let rule = AgeRule::CivilYears(epistat_register::LeapBirthday::March1);

    // Each cut source must have one entry per row.
    assert_rejects_bad_input_with_codes("split_at start", among_several, |bad| {
        let start = rows(bad, &start).filter(|_| length_only(bad))?;
        Some(split_at(&ucol(&start), &ucol(end), &[Cuts::CalendarYears]))
    });
    assert_rejects_bad_input_with_codes("split_at birth", among_several, |bad| {
        let birth = rows(bad, &birth).filter(|_| length_only(bad))?;
        Some(split_at(
            &ucol(start),
            &ucol(end),
            &[Cuts::AgeYears {
                birth: &ucol(&birth),
                ages: &[1, 2],
                rule,
            }],
        ))
    });
    assert_rejects_bad_input_with_codes("split_at entry", among_several, |bad| {
        let entry = rows(bad, &entry).filter(|_| length_only(bad))?;
        Some(split_at(
            &ucol(start),
            &ucol(end),
            &[Cuts::TimeSinceEntry {
                entry: &ucol(&entry),
                offsets: &[3],
            }],
        ))
    });
    // The offsets of per-row cuts run from 0 to the number of cuts, one more
    // than there are rows. An emptied column has the wrong length.
    assert_rejects_bad_input_with_codes("split_at per-row offsets", among_several, |bad| {
        let offsets = rows(bad, &per_row_offsets).filter(|_| length_only(bad))?;
        Some(split_at(
            &ucol(start),
            &ucol(end),
            &[Cuts::PerRow {
                offsets: &offsets,
                at: &ucol(per_row_at),
            }],
        ))
    });
    assert_rejects_bad_input_with_codes("split_at per-row cuts", among_several, |bad| {
        let at = rows(bad, &per_row_at).filter(|_| length_only(bad))?;
        Some(split_at_into(
            &ucol(start),
            &ucol(end),
            &[Cuts::PerRow {
                offsets: &per_row_offsets,
                at: &ucol(&at),
            }],
            |_, _, _| {},
        ))
    });
    assert_rejects_bad_input_with_codes(
        "split_at end order",
        |_| Concept::Domain,
        |bad| {
            let end = rows(bad, &end).filter(|_| bad == BadInput::Unsorted)?;
            Some(split_at(&ucol(start), &ucol(&end), &[Cuts::CalendarYears]))
        },
    );
    let mut reversed = end;
    reversed.reverse();
    assert_refused(
        "split_at end order",
        Concept::Domain,
        |e| matches!(e, Error::EndBeforeStart { .. }),
        || split_at(&ucol(start), &ucol(reversed), &[Cuts::CalendarYears]),
    );
    // The columns of a split to label must have one entry per piece.
    let cuts = [Cuts::CalendarPeriods(&[uday(6), uday(12)])];
    let split = split_at(&ucol(start), &ucol(end), &cuts).expect("a valid split");
    assert_rejects_bad_input_with_codes("labels source_row", among_several, |bad| {
        let mut split = split.clone();
        split.source_row = rows(bad, &split.source_row).filter(|_| length_only(bad))?;
        Some(labels(&split, &cuts))
    });
    assert_rejects_bad_input_with_codes("labels end", among_several, |bad| {
        let mut split = split.clone();
        split.end = rows(bad, &split.end).filter(|_| length_only(bad))?;
        Some(labels(&split, &cuts))
    });
}

#[test]
fn connected_components_refuse_bad_key_columns() {
    let first = [Some(0_u32), Some(0), None, Some(3)];
    let second = [None, Some(1), Some(2), Some(3)];
    assert_input_error_code("connected_components", Concept::Empty, || {
        connected_components::<u32>(&[])
    });
    assert_rejects_bad_input_with_codes("connected_components", among_several, |bad| {
        let second = rows(bad, &second).filter(|_| length_only(bad))?;
        Some(connected_components(&[&first, &second]))
    });
}

#[test]
fn the_pedigree_entry_points_refuse_bad_columns() {
    let person = [1_u64, 2, 3, 4];
    let mother = [None, None, Some(1), Some(1)];
    let father = [None, None, Some(2), Some(2)];
    let day = [Some(100_i64), Some(100), Some(500), Some(900)];

    assert_rejects_bad_input_with_codes("Pedigree::new person", among_several, |bad| {
        let person = rows(bad, &person).filter(|_| length_only(bad))?;
        Some(Pedigree::new(&person, &mother, &father))
    });
    assert_rejects_bad_input_with_codes("Pedigree::new mother", among_several, |bad| {
        let mother = rows(bad, &mother).filter(|_| length_only(bad))?;
        Some(Pedigree::new(&person, &mother, &father))
    });
    assert_rejects_bad_input_with_codes("Pedigree::new father", among_several, |bad| {
        let father = rows(bad, &father).filter(|_| length_only(bad))?;
        Some(Pedigree::new(&person, &mother, &father))
    });
    assert_refused(
        "Pedigree::new",
        Concept::Duplicate,
        |e| matches!(e, Error::DuplicateName { .. }),
        || Pedigree::new(&[1, 1], &[None, None], &[None, None]),
    );
    assert_refused(
        "Pedigree::new",
        Concept::Domain,
        |e| matches!(e, Error::Pedigree { .. }),
        || Pedigree::new(&[1, 2], &[Some(7), None], &[Some(7), None]),
    );
    assert_refused(
        "Pedigree::new",
        Concept::Domain,
        |e| matches!(e, Error::Pedigree { .. }),
        || Pedigree::new(&[1, 2], &[Some(2), Some(1)], &[None, None]),
    );

    assert_rejects_bad_input_with_codes("consensus_parents mother", among_several, |bad| {
        let mother = rows(bad, &mother).filter(|_| length_only(bad))?;
        Some(consensus_parents(
            &person,
            &mother,
            &father,
            ParentRule::SmallestId,
        ))
    });
    assert_rejects_bad_input_with_codes("consensus_parents person", among_several, |bad| {
        let person = rows(bad, &person).filter(|_| length_only(bad))?;
        Some(consensus_parents(
            &person,
            &mother,
            &father,
            ParentRule::MostFrequent,
        ))
    });
    assert_rejects_bad_input_with_codes("multiple_birth_groups mother", among_several, |bad| {
        let mother = rows(bad, &mother).filter(|_| length_only(bad))?;
        Some(multiple_birth_groups(&mother, &uocol(day), 0))
    });
    assert_rejects_bad_input_with_codes("multiple_birth_groups day", among_several, |bad| {
        let day = rows(bad, &day).filter(|_| length_only(bad))?;
        Some(multiple_birth_groups(&mother, &uocol(&day), 0))
    });
    assert_rejects_bad_input_with_codes("delivery_order mother", among_several, |bad| {
        let mother = rows(bad, &mother).filter(|_| length_only(bad))?;
        Some(delivery_order(&mother, &uocol(day), 0))
    });
    assert_rejects_bad_input_with_codes("delivery_order day", among_several, |bad| {
        let day = rows(bad, &day).filter(|_| length_only(bad))?;
        Some(delivery_order(&mother, &uocol(&day), 0))
    });

    let pedigree = Pedigree::new(&person, &mother, &father).expect("a valid pedigree");
    assert_input_error_code("cousin_pairs degree 0", Concept::Domain, || {
        pedigree.cousin_pairs(0, CousinKinds::ALL, 10)
    });
    assert_input_error_code("cousin_pairs degree 11", Concept::Domain, || {
        pedigree.cousin_pairs(11, CousinKinds::ALL, 10)
    });
    assert_refused(
        "sibling_pairs",
        Concept::Domain,
        |e| matches!(e, Error::GroupTooLarge { .. }),
        || pedigree.sibling_pairs(SiblingKinds::ALL, 1),
    );
    assert_refused(
        "relatedness",
        Concept::Domain,
        |e| matches!(e, Error::OutOfRange { .. }),
        || pedigree.relatedness(&[(0, 4)], 0),
    );
}

#[test]
fn the_event_rules_refuse_bad_columns() {
    let offsets = [0_usize, 2, 4];
    let day = [10_i64, 40, 12, 90];
    let mask = [1_u64, 1, 1, 1];
    let contact = [0_u32, 1, 0, 1];
    let entry = [20_i64, 20];
    let exit = [100_i64, 100];
    let history = [0_i64, 0];
    let rules = [Rule::new(Lookback::Days(30))];
    let run = |offsets: &[usize],
               day: &[i64],
               mask: &[u64],
               contact: Option<&[u32]>,
               windows: [&[i64]; 3],
               rules: &[Rule]| {
        evaluate(
            &EventRows {
                person_offsets: offsets,
                day: ucol(day),
                mask,
                contact,
            },
            &PersonWindows {
                entry: ucol(windows[0]),
                exit: ucol(windows[1]),
                history_start: ucol(windows[2]),
            },
            rules,
        )
    };
    let windows = [&entry[..], &exit[..], &history[..]];

    assert_rejects_bad_input_with_codes("evaluate offsets", BadInput::code, |bad| {
        let offsets = rows(bad, &offsets).filter(|_| bad != BadInput::Unsorted)?;
        Some(run(&offsets, &day, &mask, None, windows, &rules))
    });
    // The offsets cover the day column, so a shorter or emptied column
    // leaves them with the wrong total.
    assert_rejects_bad_input_with_codes("evaluate day", among_several, |bad| {
        let day = rows(bad, &day)?;
        Some(run(&offsets, &day, &mask, None, windows, &rules))
    });
    assert_rejects_bad_input_with_codes("evaluate mask", among_several, |bad| {
        let mask = rows(bad, &mask).filter(|_| length_only(bad))?;
        Some(run(&offsets, &day, &mask, None, windows, &rules))
    });
    assert_rejects_bad_input_with_codes("evaluate contact", among_several, |bad| {
        let contact = rows(bad, &contact).filter(|_| length_only(bad))?;
        Some(run(&offsets, &day, &mask, Some(&contact), windows, &rules))
    });
    for (which, label) in ["entry", "exit", "history_start"].into_iter().enumerate() {
        assert_rejects_bad_input_with_codes(label, among_several, |bad| {
            let spoilt = rows(bad, windows[which]).filter(|_| length_only(bad))?;
            let mut windows = windows;
            windows[which] = &spoilt;
            Some(run(&offsets, &day, &mask, None, windows, &rules))
        });
    }
    assert_input_error_code("evaluate rules", Concept::Empty, || {
        run(&offsets, &day, &mask, None, windows, &[])
    });
    assert_input_error_code("evaluate rules", Concept::Domain, || {
        run(&offsets, &day, &mask, None, windows, &[rules[0]; 65])
    });
    let rule = rules[0].require(3);
    assert_input_error_code("evaluate require", Concept::Domain, || {
        run(&offsets, &day, &mask, None, windows, &[rule])
    });
    let rule = rules[0].require(2).confirm_by(ConfirmBy::Contacts);
    assert_refused(
        "evaluate contacts",
        Concept::Role,
        |e| matches!(e, Error::Required { .. }),
        || run(&offsets, &day, &mask, None, windows, &[rule]),
    );
    assert_refused(
        "evaluate window",
        Concept::Domain,
        |e| matches!(e, Error::EndBeforeStart { .. }),
        || {
            run(
                &offsets,
                &day,
                &mask,
                None,
                [&exit, &entry, &history],
                &rules,
            )
        },
    );
}

#[test]
fn the_comorbidity_entry_points_refuse_bad_columns() {
    let map = ComorbidityMap::charlson_quan_icd10();
    let offsets = [0_usize, 2, 4];
    let day = [10_i64, 40, 12, 90];
    let mask = [1_u64, 2, 1, 4];
    let person = [0_u32, 1];
    let index_day = [50_i64, 60];
    let history = [0_i64, 0];
    let weights = charlson_quan2011();
    let lookback = Lookback::Days(365);
    let flags = |offsets: &[usize], day: &[i64], mask: &[u64], index: IndexTable<'_>| {
        flags_at_index(
            &EventRows {
                person_offsets: offsets,
                day: ucol(day),
                mask,
                contact: None,
            },
            &index,
            lookback,
            IndexDay::Excluded,
        )
    };

    assert_rejects_bad_input_with_codes("score weights", among_several, |bad| {
        (bad != BadInput::Unsorted)
            .then(|| map.score(1, &ScoreWeights::new("w", bad.column(&weights.value))))
    });
    assert_refused(
        "score flags",
        Concept::Domain,
        |e| matches!(e, Error::OutOfRange { .. }),
        || map.score(1 << 40, &weights),
    );

    assert_rejects_bad_input_with_codes("flags_at_index offsets", BadInput::code, |bad| {
        let offsets = rows(bad, &offsets).filter(|_| bad != BadInput::Unsorted)?;
        Some(flags(
            &offsets,
            &day,
            &mask,
            IndexTable {
                person: &person,
                day: ucol(index_day),
                history_start: ucol(history),
            },
        ))
    });
    assert_rejects_bad_input_with_codes("flags_at_index day", among_several, |bad| {
        let day = rows(bad, &day)?;
        Some(flags(
            &offsets,
            &day,
            &mask,
            IndexTable {
                person: &person,
                day: ucol(index_day),
                history_start: ucol(history),
            },
        ))
    });
    assert_rejects_bad_input_with_codes("flags_at_index mask", among_several, |bad| {
        let mask = rows(bad, &mask).filter(|_| length_only(bad))?;
        Some(flags(
            &offsets,
            &day,
            &mask,
            IndexTable {
                person: &person,
                day: ucol(index_day),
                history_start: ucol(history),
            },
        ))
    });
    assert_rejects_bad_input_with_codes("flags_at_index index day", among_several, |bad| {
        let index_day = rows(bad, &index_day).filter(|_| length_only(bad))?;
        Some(flags(
            &offsets,
            &day,
            &mask,
            IndexTable {
                person: &person,
                day: ucol(&index_day),
                history_start: ucol(history),
            },
        ))
    });
    assert_rejects_bad_input_with_codes("flags_at_index history", among_several, |bad| {
        let history = rows(bad, &history).filter(|_| length_only(bad))?;
        Some(flags(
            &offsets,
            &day,
            &mask,
            IndexTable {
                person: &person,
                day: ucol(index_day),
                history_start: ucol(&history),
            },
        ))
    });
    assert_rejects_bad_input_with_codes("flags_at_index person", among_several, |bad| {
        let person = rows(bad, &person).filter(|_| length_only(bad))?;
        Some(flags(
            &offsets,
            &day,
            &mask,
            IndexTable {
                person: &person,
                day: ucol(index_day),
                history_start: ucol(history),
            },
        ))
    });
    assert_refused(
        "flags_at_index person",
        Concept::Domain,
        |e| matches!(e, Error::OutOfRange { .. }),
        || {
            flags(
                &offsets,
                &day,
                &mask,
                IndexTable {
                    person: &[0, 2],
                    day: ucol(index_day),
                    history_start: ucol(history),
                },
            )
        },
    );
}
