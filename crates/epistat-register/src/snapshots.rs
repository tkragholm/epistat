//! Reading one value per person from repeated register rows.
//!
//! Many registers are delivered as one file per year. A population register
//! holds a snapshot of each person per year, and a study needs one value per
//! person: [`at_index`] picks the snapshot that describes a person on an index
//! date. An annual register should hold one row per person and year but can
//! repeat a few; [`agreed`] keeps a value only when the repeats agree, so that
//! an arbitrary choice between conflicting records does not pass for a
//! measurement, and [`Agreed`] does the same row by row. A register delivered
//! as spells, such as the highest completed education with the date from which
//! each record is valid, holds a record per change; [`in_force`] picks the one
//! that applied in a given year.
//!
//! These are rules over one person's rows, so a pipeline that aggregates
//! in its own engine, over columns of any type, can test its aggregation
//! against them. [`at_index`] and [`in_force`] are two rules of the keyed
//! lookup [`crate::asof::as_of`] applied to one person's rows in any order.

use epistat_core::Day;

use crate::asof::{AsOfRule, AsofTies, Granularity, Roll, Undated, choose_unsorted};

/// The position of the snapshot that describes a person on `index`: the
/// latest snapshot dated on or before it, or, when there is none, the
/// earliest after it. Among snapshots of the chosen date the last in input
/// order is taken. A snapshot without a date is never taken, and without an
/// index day there is no snapshot.
#[must_use]
pub fn at_index(days: &[Option<Day>], index: Option<Day>) -> Option<usize> {
    let rule = AsOfRule::new()
        .roll(Roll::OnOrBeforeElseAfter)
        .ties(AsofTies::Last)
        .undated(Undated::Skip)
        .granularity(Granularity::Day);
    chosen(days, index?.unix_days(), &rule)
}

/// The position of the spell in force in `reference_year`, from the day each
/// spell is valid from.
///
/// A spell is in force when its first day falls in or before the reference
/// year, compared by calendar year, so a spell that starts on any day of that
/// year counts. A spell without a first day is in force too: the register
/// holds the record without dating it, and dropping it would move the person
/// to an earlier record or to none. Among the spells in force the latest
/// first day wins, and a dated spell wins over an undated one, so an undated
/// record never wins on a recency it cannot show. Among spells of the chosen
/// first day, or among undated ones, the last in input order is taken, so a
/// caller that orders its rows by a tie-break settles ties by it. `None` when
/// no spell is in force.
///
/// Only the first day is read. A rule that ranks by the level a record
/// attains before its recency is a different rule.
#[must_use]
pub fn in_force(valid_from: &[Option<Day>], reference_year: i64) -> Option<usize> {
    let rule = AsOfRule::new()
        .roll(Roll::OnOrBefore)
        .ties(AsofTies::Last)
        .undated(Undated::Earliest)
        .granularity(Granularity::Year);
    chosen(valid_from, reference_year, &rule)
}

/// The position in `days`, in any order, that [`crate::asof`] chooses by
/// `rule` for the query in the unit of its granularity, as if the rows were
/// sorted stably with the undated first, so that a tie between rows keeps
/// their input order. One scan, with nothing allocated.
fn chosen(days: &[Option<Day>], query_unit: i64, rule: &AsOfRule) -> Option<usize> {
    choose_unsorted(days, query_unit, rule)
}

/// The value the non-missing values agree on, or `None` when they disagree
/// or are all missing.
#[must_use]
pub fn agreed<T: PartialEq>(values: impl IntoIterator<Item = Option<T>>) -> Option<T> {
    let mut found: Option<T> = None;
    for value in values.into_iter().flatten() {
        match &found {
            None => found = Some(value),
            Some(seen) if *seen == value => {}
            Some(_) => return None,
        }
    }
    found
}

/// [`agreed`] as an accumulator, for a pass over a register that meets the
/// rows of a key far apart: one value is held per key and never the rows.
///
/// ```
/// use epistat_register::snapshots::Agreed;
///
/// let mut weight = Agreed::default();
/// for record in [Some(3500), None, Some(3500)] {
///     weight.add(record);
/// }
/// assert_eq!(weight.clone().value(), Some(3500));
/// weight.add(Some(3700));
/// assert_eq!(weight.value(), None);
/// ```
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Agreed<T> {
    /// No row had a value.
    #[default]
    Empty,
    /// Every value seen is this one.
    One(T),
    /// Two values differed.
    Conflict,
}

impl<T: PartialEq> Agreed<T> {
    /// Takes `value` in; a missing one changes nothing.
    pub fn add(&mut self, value: Option<T>) {
        let Some(value) = value else { return };
        match self {
            Self::Empty => *self = Self::One(value),
            Self::One(held) if *held == value => {}
            _ => *self = Self::Conflict,
        }
    }

    /// Takes in what `later` holds, as if its values had been added after
    /// the ones held here.
    pub fn merge(&mut self, later: Self) {
        match later {
            Self::Empty => {}
            Self::One(value) => self.add(Some(value)),
            Self::Conflict => *self = Self::Conflict,
        }
    }
}

impl<T> Agreed<T> {
    /// The agreed value, `None` for no value and for a disagreement.
    #[must_use]
    pub fn value(self) -> Option<T> {
        match self {
            Self::One(value) => Some(value),
            _ => None,
        }
    }
}

impl Agreed<String> {
    /// [`add`](Self::add) of borrowed text, copied only when it is the first
    /// value.
    pub fn add_str(&mut self, value: Option<&str>) {
        let Some(value) = value else { return };
        match self {
            Self::Empty => *self = Self::One(value.to_owned()),
            Self::One(held) if held == value => {}
            _ => *self = Self::Conflict,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::person_time::year_from_days;
    use crate::test_days::*;

    /// The selection loop `at_index` had before it called `asof`.
    fn at_index_by_scan(days: &[Option<i64>], index: Option<i64>) -> Option<usize> {
        let index = index?;
        days.iter()
            .enumerate()
            .filter_map(|(row, day)| {
                let day = (*day)?;
                let before = day <= index;
                let nearness = if before { day } else { -day };
                Some(((before, nearness), row))
            })
            .max()
            .map(|(_, row)| row)
    }

    /// The selection loop `in_force` had before it called `asof`.
    fn in_force_by_scan(valid_from: &[Option<i64>], reference_year: i64) -> Option<usize> {
        valid_from
            .iter()
            .enumerate()
            .filter_map(|(row, day)| match *day {
                None => Some(((false, 0), row)),
                Some(day) if year_from_days(day) <= reference_year => Some(((true, day), row)),
                Some(_) => None,
            })
            .max()
            .map(|(_, row)| row)
    }

    #[test]
    fn the_lookups_agree_with_the_scans_they_replace() {
        let mut state = 13_u64;
        let mut below = |m: u64| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 33) % m).cast_signed()
        };
        for _ in 0..20_000 {
            let n = below(8);
            let days: Vec<Option<i64>> = (0..n)
                .map(|_| (below(5) != 0).then(|| 14_000 + below(3_000)))
                .collect();
            let index = (below(10) != 0).then(|| 13_950 + below(3_100));
            assert_eq!(
                at_index(&uodays(&days), index.map(uday)),
                at_index_by_scan(&days, index),
                "{days:?}"
            );
            let year = 2006 + below(12);
            assert_eq!(
                in_force(&uodays(&days), year),
                in_force_by_scan(&days, year),
                "{days:?}"
            );
        }
        for year in [i64::MIN, -1, i64::MAX] {
            let days = [None, Some(0), Some(-5)];
            assert_eq!(
                in_force(&uodays(&days), year),
                in_force_by_scan(&days, year)
            );
        }
    }

    #[test]
    fn the_snapshot_at_the_index_is_the_latest_before_it() {
        let days = [Some(10), Some(20), None, Some(30)];
        assert_eq!(at_index(&uodays(&days), Some(uday(25))), Some(1));
        assert_eq!(at_index(&uodays(&days), Some(uday(20))), Some(1));
        assert_eq!(at_index(&uodays(&days), Some(uday(5))), Some(0));
        assert_eq!(at_index(&uodays(&days), Some(uday(99))), Some(3));
        assert_eq!(at_index(&uodays(&days), None), None);
        assert_eq!(at_index(&[None, None], Some(uday(1))), None);
        assert_eq!(
            at_index(&[Some(uday(10)), Some(uday(10))], Some(uday(12))),
            Some(1)
        );
    }

    #[test]
    fn the_spell_in_force_is_the_latest_started_by_the_year() {
        use crate::person_time::days_from_civil;
        let day = |y, m, d| Some(days_from_civil(y, m, d));
        // 2010, 2015, an undated record, and 31 December 2020.
        let from = [day(2010, 8, 1), day(2015, 6, 30), None, day(2020, 12, 31)];
        assert_eq!(in_force(&uodays(&from), 2016), Some(1));
        assert_eq!(in_force(&uodays(&from), 2015), Some(1));
        // A spell that starts on the last day of the year is in force in it.
        assert_eq!(in_force(&uodays(&from), 2020), Some(3));
        // Before any dated spell only the undated one is in force.
        assert_eq!(in_force(&uodays(&from), 2009), Some(2));
        assert_eq!(in_force(&uodays(&from[..2]), 2009), None);
        // A tie on the first day goes to the later position, as do undated ones.
        assert_eq!(
            in_force(
                &[day(2010, 1, 1).map(uday), day(2010, 1, 1).map(uday)],
                2010
            ),
            Some(1)
        );
        assert_eq!(in_force(&[None, None], 2010), Some(1));
        assert_eq!(in_force(&[], 2010), None);
    }

    #[test]
    fn repeats_keep_a_value_only_when_they_agree() {
        assert_eq!(agreed([Some(1), None, Some(1)]), Some(1));
        assert_eq!(agreed([Some(1), Some(2)]), None);
        assert_eq!(agreed::<i32>([None, None]), None);
        assert_eq!(agreed(["a", "a"].map(Some)), Some("a"));
    }

    #[test]
    fn a_field_read_in_parts_agrees_as_its_rows_do() {
        let values = [None, Some(0.0), Some(-0.0), Some(1.0)];
        for n in 0..4_usize.pow(4) {
            let row: Vec<Option<f64>> = (0..4)
                .map(|place| values[n / 4_usize.pow(place) % 4])
                .collect();
            for cut in 0..=row.len() {
                let (mut first, mut second) = (Agreed::default(), Agreed::default());
                row[..cut].iter().for_each(|&value| first.add(value));
                row[cut..].iter().for_each(|&value| second.add(value));
                first.merge(second);
                assert_eq!(
                    first.value().map(f64::to_bits),
                    agreed(row.iter().copied()).map(f64::to_bits),
                    "{row:?} cut at {cut}"
                );
            }
        }
        let mut text = Agreed::default();
        text.add_str(Some("a"));
        text.add_str(None);
        text.add_str(Some("a"));
        assert_eq!(text.clone().value().as_deref(), Some("a"));
        text.add_str(Some("b"));
        assert_eq!(text.value(), None);
    }
}
