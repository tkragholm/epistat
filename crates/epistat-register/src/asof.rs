//! The record in force at a date, per key: an as-of lookup with policies.
//!
//! Registers delivered as dated records, such as yearly snapshots of the
//! population, a register of educations with the date from which each is
//! valid, or repeated measurements, are read at a date: which record of the
//! person applied on the index date, or was the last before it, or is the
//! nearest to it. [`as_of`] answers this for many queries at once, with the
//! policy, a maximum gap, the rule for several records on one day, the
//! reading of an undated record and the granularity of the comparison named
//! by the caller in [`AsOf`]. It returns the row of the chosen record, so the
//! caller reads any of its columns.
//!
//! # Policies
//!
//! With `q` the query date and `d` a record's date, the candidates and the
//! choice among them are
//!
//! ```text
//! Before                 d <  q    the latest
//! OnOrBefore             d <= q    the latest
//! After                  d >  q    the earliest
//! OnOrAfter              d >= q    the earliest
//! Nearest                the OnOrBefore choice and the After choice,
//!                        whichever is nearer, the OnOrBefore one on a tie
//! OnOrBeforeElseAfter    the OnOrBefore choice, else the After choice
//! ```
//!
//! A maximum gap `m` removes the candidates with `|q - d| > m` before the
//! choice, so with a gap a policy can return no record where it would
//! otherwise return a distant one, and `OnOrBeforeElseAfter` falls back to the
//! later record when the earlier one is too far away.
//!
//! Under [`Granularity::Year`] the comparison and the distance are of calendar
//! years, `year(d)` against `year(q)`, and the choice among the candidates is
//! still by day: `OnOrBefore` takes the latest record dated in or before the
//! year of the query, so a record dated on any day of that year is in force in
//! it.
//!
//! When the chosen date has several records, [`Ties::Last`] takes the last in
//! row order and [`Ties::First`] the first, so a caller that orders the rows of
//! a day by a tie-breaking column settles ties by it.
//!
//! A record without a date is read by [`Undated`]. [`Undated::Skip`] never
//! takes it. [`Undated::Earliest`] reads it as in force from before every date:
//! it is a candidate of `Before`, `OnOrBefore`, and the before side of
//! `Nearest` and `OnOrBeforeElseAfter`, ranked below every dated candidate,
//! and at an unknown, so infinite, distance, which no maximum gap admits and
//! any dated record on the after side beats. A query without a date has no
//! record.
//!
//! # Correspondence
//!
//! | elsewhere | here |
//! |---|---|
//! | `data.table` `x[i, roll = Inf]` | `OnOrBefore`, `Ties::Last` on rows unique by key and day |
//! | `data.table` `x[i, roll = -Inf]` | `OnOrAfter`, `Ties::First` on rows unique by key and day |
//! | `data.table` `x[i, roll = g]`, `roll = -g` | the same with `max_gap: Some(g)` |
//! | `data.table` `x[i, roll = "nearest"]` | `Nearest` |
//! | polars `join_asof(strategy = "backward")` | `OnOrBefore` (`Before` without exact matches) |
//! | polars `join_asof(strategy = "forward")` | `OnOrAfter` (`After` without exact matches) |
//! | polars `join_asof(tolerance = g)` | `max_gap: Some(g)` |
//! | [`crate::snapshots::at_index`] | `OnOrBeforeElseAfter`, `Ties::Last`, `Undated::Skip`, day |
//! | [`crate::snapshots::in_force`] | `OnOrBefore`, `Ties::Last`, `Undated::Earliest`, year |
//!
//! A rolling join of `data.table` takes the row beside the date it rolls to,
//! the last of the day when it rolls forward and the first when it rolls
//! back, and applies `mult` only to exact matches, so its ties agree with one
//! rule here only on rows with one record per key and day.
//!
//! # Algorithm
//!
//! The records of each key are sorted with the undated first, then by date.
//! Each query is two binary searches in its key's records, one for the
//! boundary of the candidates and one for the edge of the chosen day's run of
//! ties: `O((n + q) log n)` with `n` records and `q` queries, nothing
//! allocated but the output. The output is in query order and depends only on
//! the input.
//!
//! # Edge cases
//!
//! - A key with no records gives no record for any query.
//! - Records out of order within a key (a dated record before an undated one,
//!   or a date before the one above it), a query key beyond the keys and a
//!   negative gap are refused.
//!
//! # References
//!
//! 1. Dowle M, Srinivasan A. data.table: Extension of `data.frame`. R
//!    package, rolling joins (`roll`, `rollends`).

#![expect(
    clippy::cast_possible_truncation,
    reason = "row numbers are checked against the u32 limit before they are narrowed"
)]

use epistat_core::{Extensible, InputError};

use crate::Error;
use crate::error::{csr, length, row_count};
use crate::person_time::year_from_days;

/// Dated records of keys, in CSR layout.
#[derive(Clone, Copy, Debug)]
pub struct Records<'a> {
    /// Record range of each key, of length keys plus one.
    pub key_offsets: &'a [usize],
    /// The date of each record, a day count, or `None` for an undated
    /// record. Within a key the undated come first, then the dated in order
    /// of date.
    pub day: &'a [Option<i64>],
}

/// Which records are candidates and which of them is chosen.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Policy {
    /// The latest record dated strictly before the query.
    Before,
    /// The latest record dated on or before the query.
    #[default]
    OnOrBefore,
    /// The earliest record dated strictly after the query.
    After,
    /// The earliest record dated on or after the query.
    OnOrAfter,
    /// The nearer of the latest on or before and the earliest after; the
    /// earlier on a tie.
    Nearest,
    /// The latest on or before, or, when there is none, the earliest after.
    OnOrBeforeElseAfter,
}

/// Which of several records of the chosen date is taken.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Ties {
    /// The first in row order.
    First,
    /// The last in row order.
    #[default]
    Last,
}

/// How a record without a date is read.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Undated {
    /// It is never taken.
    #[default]
    Skip,
    /// It is in force from before every date, ranked below every dated
    /// record, at an unknown distance.
    Earliest,
}

/// The unit in which dates are compared.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Granularity {
    /// Days.
    #[default]
    Day,
    /// Calendar years: a record is compared by the year of its date, and its
    /// distance is a number of years.
    Year,
}

/// The rule of an as-of lookup. The default is the latest record on or
/// before the query, with no limit on the gap, the last of a day, undated
/// records skipped and days compared.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct AsOf {
    /// Which records are candidates and which is chosen.
    pub policy: Policy,
    /// The largest distance of a candidate from the query, in the unit of the
    /// granularity, or `None` for no limit.
    pub max_gap: Option<i64>,
    /// Which of several records of one date is taken.
    pub ties: Ties,
    /// How an undated record is read.
    pub undated: Undated,
    /// The unit of comparison.
    pub granularity: Granularity,
    #[doc(hidden)]
    pub _extensible: Extensible,
}

/// The row of the record in force for each query, by the rule.
///
/// Query `i` asks for key `query_key[i]` at `query_day[i]`. The answer is the
/// row of `records` chosen by `rule`, or `None` when the key has no candidate
/// or the query has no date. The policies are in the
/// [module documentation](self).
///
/// # Errors
///
/// [`Error::Input`] when the query columns differ in length, the offsets are
/// not a layout over the records, there are more records than a `u32`
/// numbers, the records of a key are out of order ([`InputError::Unsorted`]
/// at the row), or the gap is negative ([`InputError::Domain`]);
/// [`Error::OutOfRange`] when a query key is not below the number of keys.
pub fn as_of(
    records: &Records<'_>,
    query_key: &[u32],
    query_day: &[Option<i64>],
    rule: &AsOf,
) -> Result<Vec<Option<u32>>, Error> {
    let n = records.day.len();
    length("query_day", query_key.len(), query_day.len())?;
    csr("key offsets", records.key_offsets, n)?;
    row_count("day", n)?;
    if let Some(gap) = rule.max_gap
        && gap < 0
    {
        return Err(InputError::Domain {
            what: "max_gap",
            #[expect(clippy::cast_precision_loss, reason = "a number of days or years")]
            value: gap as f64,
            domain: "[0, inf)",
            row: None,
        }
        .into());
    }
    for w in records.key_offsets.windows(2) {
        for row in w[0] + 1..w[1] {
            let in_order = match (records.day[row - 1], records.day[row]) {
                (Some(_), None) => false,
                (Some(a), Some(b)) => a <= b,
                (None, _) => true,
            };
            if !in_order {
                return Err(InputError::Unsorted { what: "day", row }.into());
            }
        }
    }
    let keys = records.key_offsets.len() - 1;
    query_key
        .iter()
        .zip(query_day)
        .enumerate()
        .map(|(i, (&key, &day))| {
            let k = key as usize;
            if k >= keys {
                return Err(Error::OutOfRange {
                    what: "query_key",
                    row: Some(i),
                    value: u64::from(key),
                    limit: keys as u64,
                });
            }
            let lookup = Lookup {
                day: records.day,
                lo: records.key_offsets[k],
                hi: records.key_offsets[k + 1],
                rule,
            };
            Ok(day.and_then(|q| lookup.find(q)).map(|row| row as u32))
        })
        .collect()
}

/// A chosen row and its distance from the query, `None` for unknown.
type Candidate = (usize, Option<i128>);

struct Lookup<'a> {
    day: &'a [Option<i64>],
    lo: usize,
    hi: usize,
    rule: &'a AsOf,
}

impl Lookup<'_> {
    fn unit(&self, day: i64) -> i64 {
        match self.rule.granularity {
            Granularity::Day => day,
            Granularity::Year => year_from_days(day),
        }
    }

    fn day(&self, row: usize) -> i64 {
        self.day[row].expect("a dated row")
    }

    /// The first dated row of the key.
    fn dated(&self) -> usize {
        self.lo + self.day[self.lo..self.hi].partition_point(Option::is_none)
    }

    /// The first row from `from` on for which `before` fails.
    fn boundary(&self, from: usize, before: impl Fn(i64) -> bool) -> usize {
        from + self.day[from..self.hi].partition_point(|d| before(d.expect("a dated row")))
    }

    fn distance(&self, q: i64, row: usize) -> i128 {
        (i128::from(self.unit(q)) - i128::from(self.unit(self.day(row)))).abs()
    }

    /// The latest candidate dated before `q`, or on or before it when not
    /// `strict`, with the undated as the last resort.
    fn before(&self, q: i64, strict: bool) -> Option<Candidate> {
        let dated = self.dated();
        let uq = self.unit(q);
        let end = self.boundary(dated, |d| {
            let u = self.unit(d);
            u < uq || (!strict && u == uq)
        });
        if end > dated {
            let last = end - 1;
            let row = match self.rule.ties {
                Ties::Last => last,
                Ties::First => {
                    let chosen = self.day(last);
                    self.boundary(dated, |d| d < chosen)
                }
            };
            return Some((row, Some(self.distance(q, row))));
        }
        match (self.rule.undated, dated > self.lo) {
            (Undated::Earliest, true) => {
                let row = match self.rule.ties {
                    Ties::Last => dated - 1,
                    Ties::First => self.lo,
                };
                Some((row, None))
            }
            _ => None,
        }
    }

    /// The earliest candidate dated after `q`, or on or after it when not
    /// `strict`.
    fn after(&self, q: i64, strict: bool) -> Option<Candidate> {
        let dated = self.dated();
        let uq = self.unit(q);
        let first = self.boundary(dated, |d| {
            let u = self.unit(d);
            u < uq || (strict && u == uq)
        });
        if first == self.hi {
            return None;
        }
        let row = match self.rule.ties {
            Ties::First => first,
            Ties::Last => {
                let chosen = self.day(first);
                self.boundary(first, |d| d <= chosen) - 1
            }
        };
        Some((row, Some(self.distance(q, row))))
    }

    fn within(&self, candidate: Option<Candidate>) -> Option<Candidate> {
        candidate.filter(|&(_, distance)| match (self.rule.max_gap, distance) {
            (None, _) => true,
            (Some(gap), Some(d)) => d <= i128::from(gap),
            (Some(_), None) => false,
        })
    }

    fn find(&self, q: i64) -> Option<usize> {
        let pick = match self.rule.policy {
            Policy::Before => self.within(self.before(q, true)),
            Policy::OnOrBefore => self.within(self.before(q, false)),
            Policy::After => self.within(self.after(q, true)),
            Policy::OnOrAfter => self.within(self.after(q, false)),
            Policy::Nearest => {
                match (
                    self.within(self.before(q, false)),
                    self.within(self.after(q, true)),
                ) {
                    (Some(b), Some(a)) => {
                        let b_nearer = match (b.1, a.1) {
                            (Some(db), Some(da)) => db <= da,
                            (None, _) => false,
                            (Some(_), None) => true,
                        };
                        Some(if b_nearer { b } else { a })
                    }
                    (b, a) => b.or(a),
                }
            }
            Policy::OnOrBeforeElseAfter => self
                .within(self.before(q, false))
                .or_else(|| self.within(self.after(q, true))),
        };
        pick.map(|(row, _)| row)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::person_time::days_from_civil;
    use crate::snapshots::{at_index, in_force};
    use epistat_core::Classify;

    fn one_key(day: &[Option<i64>], q: Option<i64>, rule: &AsOf) -> Option<u32> {
        let offsets = [0, day.len()];
        let records = Records {
            key_offsets: &offsets,
            day,
        };
        as_of(&records, &[0], &[q], rule).unwrap()[0]
    }

    fn rule(policy: Policy) -> AsOf {
        AsOf {
            policy,
            ..AsOf::default()
        }
    }

    #[test]
    fn each_policy_on_a_hand_worked_key() {
        // Rows: 0 undated, 1 day 10, 2 and 3 day 20, 4 day 30.
        let day = [None, Some(10), Some(20), Some(20), Some(30)];
        let at = |policy, q| one_key(&day, Some(q), &rule(policy));
        assert_eq!(at(Policy::OnOrBefore, 20), Some(3));
        assert_eq!(at(Policy::Before, 20), Some(1));
        assert_eq!(at(Policy::OnOrAfter, 20), Some(3));
        assert_eq!(at(Policy::After, 20), Some(4));
        assert_eq!(at(Policy::OnOrBefore, 5), None);
        assert_eq!(at(Policy::After, 30), None);
        assert_eq!(at(Policy::OnOrBeforeElseAfter, 5), Some(1));
        assert_eq!(at(Policy::OnOrBeforeElseAfter, 99), Some(4));
        // Nearest: 15 is as near to 10 as to 20, and the earlier wins.
        assert_eq!(at(Policy::Nearest, 15), Some(1));
        assert_eq!(at(Policy::Nearest, 16), Some(3));
        assert_eq!(at(Policy::Nearest, 26), Some(4));
        assert_eq!(at(Policy::Nearest, -50), Some(1));
        let first = AsOf {
            ties: Ties::First,
            ..rule(Policy::OnOrAfter)
        };
        assert_eq!(one_key(&day, Some(11), &first), Some(2));
        let first = AsOf {
            ties: Ties::First,
            ..rule(Policy::OnOrBefore)
        };
        assert_eq!(one_key(&day, Some(25), &first), Some(2));
        assert_eq!(one_key(&day, None, &rule(Policy::OnOrBefore)), None);
    }

    #[test]
    fn a_gap_removes_distant_candidates_before_the_choice() {
        let day = [Some(10), Some(40)];
        let gap = |policy, g| AsOf {
            max_gap: Some(g),
            ..rule(policy)
        };
        assert_eq!(
            one_key(&day, Some(20), &gap(Policy::OnOrBefore, 10)),
            Some(0)
        );
        assert_eq!(one_key(&day, Some(21), &gap(Policy::OnOrBefore, 10)), None);
        assert_eq!(
            one_key(&day, Some(31), &gap(Policy::OnOrBeforeElseAfter, 10)),
            Some(1)
        );
        assert_eq!(
            one_key(&day, Some(21), &gap(Policy::OnOrBeforeElseAfter, 10)),
            None
        );
        assert_eq!(one_key(&day, Some(25), &gap(Policy::Nearest, 14)), None);
        assert_eq!(one_key(&day, Some(25), &gap(Policy::Nearest, 15)), Some(0));
        assert_eq!(one_key(&day, Some(40), &gap(Policy::After, 1000)), None);
    }

    #[test]
    fn undated_records_rank_below_every_dated_one() {
        let day = [None, None, Some(10)];
        let earliest = |policy| AsOf {
            undated: Undated::Earliest,
            ..rule(policy)
        };
        assert_eq!(
            one_key(&day, Some(5), &earliest(Policy::OnOrBefore)),
            Some(1)
        );
        assert_eq!(
            one_key(&day, Some(10), &earliest(Policy::OnOrBefore)),
            Some(2)
        );
        assert_eq!(one_key(&day, Some(10), &earliest(Policy::Before)), Some(1));
        assert_eq!(one_key(&day, Some(5), &earliest(Policy::After)), Some(2));
        // The dated record after the query is nearer than an undated one.
        assert_eq!(one_key(&day, Some(5), &earliest(Policy::Nearest)), Some(2));
        assert_eq!(
            one_key(&day[..2], Some(5), &earliest(Policy::Nearest)),
            Some(1)
        );
        let first = AsOf {
            ties: Ties::First,
            ..earliest(Policy::OnOrBefore)
        };
        assert_eq!(one_key(&day, Some(5), &first), Some(0));
        // No gap admits an unknown distance.
        let gap = AsOf {
            max_gap: Some(1_000),
            ..earliest(Policy::OnOrBefore)
        };
        assert_eq!(one_key(&day, Some(5), &gap), None);
        assert_eq!(one_key(&day, Some(5), &rule(Policy::OnOrBefore)), None);
    }

    #[test]
    fn years_compare_by_calendar_year_and_choose_by_day() {
        let d = |y, m, dd| Some(days_from_civil(y, m, dd));
        let day = [
            d(2010, 8, 1),
            d(2015, 6, 30),
            d(2015, 12, 31),
            d(2020, 1, 1),
        ];
        let year = |policy| AsOf {
            granularity: Granularity::Year,
            ..rule(policy)
        };
        let q = d(2015, 1, 1);
        assert_eq!(one_key(&day, q, &year(Policy::OnOrBefore)), Some(2));
        assert_eq!(one_key(&day, q, &year(Policy::Before)), Some(0));
        assert_eq!(one_key(&day, q, &year(Policy::OnOrAfter)), Some(1));
        assert_eq!(one_key(&day, q, &year(Policy::After)), Some(3));
        let gap = AsOf {
            max_gap: Some(4),
            ..year(Policy::Before)
        };
        assert_eq!(one_key(&day, q, &gap), None);
        let gap = AsOf {
            max_gap: Some(5),
            ..gap
        };
        assert_eq!(one_key(&day, q, &gap), Some(0));
        // 2017 is two years from 2015 and three from 2020.
        assert_eq!(
            one_key(&day, d(2017, 12, 31), &year(Policy::Nearest)),
            Some(2)
        );
        assert_eq!(
            one_key(&day, d(2018, 1, 1), &year(Policy::Nearest)),
            Some(3)
        );
    }

    struct Lcg(u64);

    impl Lcg {
        fn below(&mut self, m: u64) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 33) % m
        }
    }

    /// Rows of one key in random order, and the same rows sorted with the
    /// undated first, with the map from sorted to original position.
    fn random_key(rng: &mut Lcg, origin: i64, span: u64) -> (Vec<Option<i64>>, Vec<usize>) {
        let n = rng.below(7) as usize;
        let raw: Vec<Option<i64>> = (0..n)
            .map(|_| (rng.below(5) != 0).then(|| origin + rng.below(span).cast_signed()))
            .collect();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by_key(|&i| (raw[i].is_some(), raw[i]));
        (raw, order)
    }

    #[test]
    fn the_snapshot_at_an_index_is_on_or_before_else_after() {
        let mut rng = Lcg(11);
        let at = AsOf {
            policy: Policy::OnOrBeforeElseAfter,
            ..AsOf::default()
        };
        for _ in 0..3000 {
            let (raw, order) = random_key(&mut rng, 0, 40);
            let sorted: Vec<_> = order.iter().map(|&i| raw[i]).collect();
            let q = (rng.below(10) != 0).then(|| rng.below(50).cast_signed() - 5);
            let got = one_key(&sorted, q, &at).map(|r| order[r as usize]);
            assert_eq!(got, at_index(&raw, q), "{raw:?} at {q:?}");
        }
    }

    #[test]
    fn the_spell_in_force_is_on_or_before_by_year_with_undated_earliest() {
        let mut rng = Lcg(12);
        let rule = AsOf {
            undated: Undated::Earliest,
            granularity: Granularity::Year,
            ..AsOf::default()
        };
        let origin = days_from_civil(2008, 1, 1);
        for _ in 0..3000 {
            let (raw, order) = random_key(&mut rng, origin, 3000);
            let sorted: Vec<_> = order.iter().map(|&i| raw[i]).collect();
            let year = 2007 + rng.below(12).cast_signed();
            let q = days_from_civil(year, 1 + rng.below(12).cast_signed(), 1);
            let got = one_key(&sorted, Some(q), &rule).map(|r| order[r as usize]);
            assert_eq!(got, in_force(&raw, year), "{raw:?} in {year}");
        }
    }

    #[test]
    fn queries_follow_their_keys() {
        let offsets = [0, 2, 2, 3];
        let day = [Some(1), Some(5), Some(3)];
        let records = Records {
            key_offsets: &offsets,
            day: &day,
        };
        let got = as_of(
            &records,
            &[2, 0, 1, 0],
            &[Some(9), Some(4), Some(9), Some(0)],
            &AsOf::default(),
        )
        .unwrap();
        assert_eq!(got, [Some(2), Some(0), None, None]);
    }

    #[test]
    fn refusals() {
        let offsets = [0, 2];
        let call = |day: &[Option<i64>], key: &[u32], q: &[Option<i64>], rule: &AsOf| {
            as_of(
                &Records {
                    key_offsets: &offsets,
                    day,
                },
                key,
                q,
                rule,
            )
        };
        let ok = AsOf::default();
        let unsorted = call(&[Some(5), Some(4)], &[0], &[Some(1)], &ok).unwrap_err();
        assert_eq!(
            unsorted,
            InputError::Unsorted {
                what: "day",
                row: 1
            }
            .into()
        );
        let undated_late = call(&[Some(5), None], &[0], &[Some(1)], &ok).unwrap_err();
        assert_eq!(undated_late.code(), "input.unsorted");
        let key = call(&[Some(1), Some(4)], &[1], &[Some(1)], &ok).unwrap_err();
        assert_eq!(key.code(), "register.out_of_range");
        let gap = AsOf {
            max_gap: Some(-1),
            ..ok
        };
        let negative = call(&[Some(1), Some(4)], &[0], &[Some(1)], &gap).unwrap_err();
        assert_eq!(negative.code(), "input.domain");
        assert!(call(&[Some(1), Some(4)], &[0, 0], &[Some(1)], &ok).is_err());
        assert!(call(&[Some(1)], &[0], &[Some(1)], &ok).is_err());
    }
}
