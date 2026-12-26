//! The record in force at a date, per key: an as-of lookup with policies.
//!
//! Registers delivered as dated records, such as yearly snapshots of the
//! population, a register of educations with the date from which each is
//! valid, or repeated measurements, are read at a date: which record of the
//! person applied on the index date, or was the last before it, or is the
//! nearest to it. [`as_of`] answers this for many queries at once, with the
//! policy, a maximum gap, the rule for several records on one day, the
//! reading of an undated record and the granularity of the comparison named
//! by the caller in [`AsOfRule`]. It returns the row of the chosen record, so the
//! caller reads any of its columns.
//!
//! # Policies
//!
//! With $q$ the query date and $d$ a record's date, the candidates and the
//! choice among them are
//!
//! | [`Roll`] | candidates | choice |
//! |---|---|---|
//! | `Before` | $d \lt q$ | the latest |
//! | `OnOrBefore` | $d \le q$ | the latest |
//! | `After` | $d > q$ | the earliest |
//! | `OnOrAfter` | $d \ge q$ | the earliest |
//! | `Nearest` | | the `OnOrBefore` choice and the `After` choice, whichever is nearer, the `OnOrBefore` one on a tie |
//! | `OnOrBeforeElseAfter` | | the `OnOrBefore` choice, else the `After` choice |
//!
//! A maximum gap $m$, in days under day granularity and in years under year
//! granularity, removes the candidates with $\lvert q - d \rvert > m$ before the
//! choice, so with a gap a policy can return no record where it would
//! otherwise return a distant one, and `OnOrBeforeElseAfter` falls back to the
//! later record when the earlier one is too far away.
//!
//! Under [`Granularity::Year`] the comparison and the distance are of calendar
//! years, $\operatorname{year}(d)$ against $\operatorname{year}(q)$, and the
//! choice among the candidates is still by day: `OnOrBefore` takes the latest
//! record dated in or before the year of the query, so a record dated on any
//! day of that year is in force in it.
//!
//! When the chosen date has several records, [`AsofTies::Last`] takes the last in
//! row order and [`AsofTies::First`] the first, so a caller that orders the rows of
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
//! | `data.table` `x[i, roll = Inf]` | `OnOrBefore`, `AsofTies::Last` on rows unique by key and day |
//! | `data.table` `x[i, roll = -Inf]` | `OnOrAfter`, `AsofTies::First` on rows unique by key and day |
//! | `data.table` `x[i, roll = g]`, `roll = -g` | the same with `.max_gap_days(g)` |
//! | `data.table` `x[i, roll = "nearest"]` | `Nearest` |
//! | polars `join_asof(strategy = "backward")` | `OnOrBefore` (`Before` without exact matches) |
//! | polars `join_asof(strategy = "forward")` | `OnOrAfter` (`After` without exact matches) |
//! | polars `join_asof(tolerance = g)` | `.max_gap_days(g)` |
//! | [`crate::snapshots::at_index`] | `OnOrBeforeElseAfter`, `AsofTies::Last`, `Undated::Skip`, day |
//! | [`crate::snapshots::in_force`] | `OnOrBefore`, `AsofTies::Last`, `Undated::Earliest`, year |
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
//! ties: $O((n + k) \log n)$ with $n$ records and $k$ queries, nothing
//! allocated but the output. The output is in query order and depends only on
//! the input. [`crate::snapshots`] applies the same rules to one key's rows in
//! any order by a scan per side, which picks the row a stable sort followed by
//! these searches would pick.
//!
//! # Edge cases
//!
//! - A key with no records gives no record for any query.
//! - Records out of order within a key (a dated record before an undated one,
//!   or a date before the one above it) and a query key beyond the keys are
//!   refused.
//!
//! # References
//!
//! 1. Dowle M, Srinivasan A. data.table: Extension of `data.frame`. R
//!    package, rolling joins (`roll`, `rollends`).

#![expect(
    clippy::cast_possible_truncation,
    reason = "row numbers are checked against the u32 limit before they are narrowed"
)]

use epistat_core::{Col, DateCol, Day, InputError};

use crate::Error;
use crate::dates;
pub use crate::door::{AsOf, AsOfRows};
use crate::error::{csr, length, row_count};
use crate::person_time::year_from_days;

/// Dated records of keys, in CSR layout.
#[derive(Clone, Debug)]
pub struct Records<'a> {
    /// Record range of each key, of length keys plus one.
    pub key_offsets: &'a [usize],
    /// The date of each record, null for an undated record. Within a key the
    /// undated come first, then the dated in order of date.
    pub day: DateCol<'a>,
}

/// Which records are candidates and which of them is chosen.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Roll {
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
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum AsofTies {
    /// The first in row order.
    First,
    /// The last in row order.
    #[default]
    Last,
}

/// How a record without a date is read.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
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
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Granularity {
    /// Days.
    #[default]
    Day,
    /// Calendar years: a record is compared by the year of its date, and its
    /// distance is a number of years.
    Year,
}

epistat_core::spec! {
    /// The rule of an as-of lookup. By default the latest record on or
    /// before the query, with no limit on the gap, the last of a day,
    /// undated records skipped and days compared.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct AsOfRule {
        optional {
            /// Which records are candidates and which is chosen.
            roll / get_roll: Roll = Roll::OnOrBefore, r "roll";
            /// Which of several records of one date is taken.
            ties / get_ties: AsofTies = AsofTies::Last, r "mult";
            /// How an undated record is read.
            undated / get_undated: Undated = Undated::Skip, r _;
            /// The unit of comparison.
            granularity / get_granularity: Granularity = Granularity::Day, r _;
        }
        maybe {
            /// The largest distance of a candidate from the query in days,
            /// for [`Granularity::Day`]; no limit when unset.
            max_gap_days / get_max_gap_days: u32, r "roll";
            /// The largest distance of a candidate from the query in calendar
            /// years, for [`Granularity::Year`]; no limit when unset.
            max_gap_years / get_max_gap_years: u32, r "roll";
        }
    }
}

impl Default for AsOfRule {
    fn default() -> Self {
        Self::new()
    }
}

/// For each query, the row of the latest record of its key on or before
/// its day, under the defaults of [`AsOfRule`]; [`as_of_with`] takes a rule.
///
/// # Errors
///
/// As [`as_of_with`].
pub fn as_of(
    records: &Records<'_>,
    query_key: &[u32],
    query_day: &DateCol<'_>,
) -> Result<Vec<Option<u32>>, Error> {
    as_of_with(records, query_key, query_day, &AsOfRule::new())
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
/// numbers, or the records of a key are out of order
/// ([`InputError::Unsorted`] at the row); [`Error::OutOfRange`] when a query
/// key is not below the number of keys.
pub fn as_of_with(
    records: &Records<'_>,
    query_key: &[u32],
    query_day: &DateCol<'_>,
    rule: &AsOfRule,
) -> Result<Vec<Option<u32>>, Error> {
    let (stray, stray_name) = match rule.granularity {
        Granularity::Day => (rule.max_gap_years, "max_gap_years"),
        Granularity::Year => (rule.max_gap_days, "max_gap_days"),
    };
    if let Some(value) = stray {
        return Err(InputError::Domain {
            what: stray_name,
            value: f64::from(value),
            domain: "unset under this granularity",
            row: None,
        }
        .into());
    }
    let day = dates::nullable(&records.day);
    let query_day = dates::nullable(query_day);
    let n = day.len();
    length("query_day", query_key.len(), query_day.len())?;
    csr("key offsets", records.key_offsets, n)?;
    row_count("day", n)?;
    for w in records.key_offsets.windows(2) {
        for row in w[0] + 1..w[1] {
            let in_order = match (day.get(row - 1), day.get(row)) {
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
        .zip(query_day.iter())
        .enumerate()
        .map(|(i, (&key, query))| {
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
                day: &day,
                lo: records.key_offsets[k],
                hi: records.key_offsets[k + 1],
                rule,
            };
            Ok(query
                .and_then(|q| pick(&lookup, rule, unit(rule, q)))
                .map(|row| row as u32))
        })
        .collect()
}

/// A column of days, each a count since 1970-01-01 or `None`, read by row.
pub(crate) trait DayColumn {
    /// The number of rows.
    fn rows(&self) -> usize;
    /// The day of row `row`, `None` where it has none.
    fn day_at(&self, row: usize) -> Option<i64>;
}

impl DayColumn for [Option<i64>] {
    fn rows(&self) -> usize {
        self.len()
    }

    fn day_at(&self, row: usize) -> Option<i64> {
        self[row]
    }
}

impl DayColumn for [Option<Day>] {
    fn rows(&self) -> usize {
        self.len()
    }

    fn day_at(&self, row: usize) -> Option<i64> {
        self[row].map(Day::unix_days)
    }
}

impl DayColumn for Col<'_, i64> {
    fn rows(&self) -> usize {
        self.len()
    }

    fn day_at(&self, row: usize) -> Option<i64> {
        self.get(row)
    }
}

/// The first row of `lo..hi` for which `pred` fails, where `pred` holds on
/// a prefix of the rows.
fn partition_point(lo: usize, hi: usize, pred: impl Fn(usize) -> bool) -> usize {
    let (mut lo, mut hi) = (lo, hi);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if pred(mid) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

/// A chosen row and its distance from the query, `None` for unknown.
type Candidate = (usize, Option<i128>);

/// The position chosen by `rule` among the dates of one key, which are
/// sorted with the undated first, for a query given in the unit of the
/// granularity: a day, or a calendar year. The order is not checked.
pub(crate) fn choose_sorted<D: DayColumn + ?Sized>(
    day: &D,
    query_unit: i64,
    rule: &AsOfRule,
) -> Option<usize> {
    let lookup = Lookup {
        day,
        lo: 0,
        hi: day.rows(),
        rule,
    };
    pick(&lookup, rule, query_unit)
}

/// The position chosen by `rule` among dates in any order, for a query
/// given in the unit of the granularity: a day, or a calendar year. It is the
/// choice [`as_of`] makes on the same dates sorted stably with the undated
/// first, found in one scan per side with nothing allocated.
pub(crate) fn choose_unsorted<D: DayColumn + ?Sized>(
    day: &D,
    query_unit: i64,
    rule: &AsOfRule,
) -> Option<usize> {
    pick(&Scan { day, rule }, rule, query_unit)
}

/// The two sides of a choice: the candidate before the query unit and the
/// candidate after it.
trait Sides {
    /// The latest candidate dated before the query unit `uq`, or on or
    /// before it when not `strict`, with the undated as the last resort.
    fn before(&self, uq: i64, strict: bool) -> Option<Candidate>;
    /// The earliest candidate dated after the query unit `uq`, or on or
    /// after it when not `strict`.
    fn after(&self, uq: i64, strict: bool) -> Option<Candidate>;
}

fn unit(rule: &AsOfRule, day: i64) -> i64 {
    match rule.granularity {
        Granularity::Day => day,
        Granularity::Year => year_from_days(day),
    }
}

fn distance(rule: &AsOfRule, uq: i64, day: i64) -> i128 {
    (i128::from(uq) - i128::from(unit(rule, day))).abs()
}

fn within(rule: &AsOfRule, candidate: Option<Candidate>) -> Option<Candidate> {
    let gap = match rule.granularity {
        Granularity::Day => rule.max_gap_days,
        Granularity::Year => rule.max_gap_years,
    };
    candidate.filter(|&(_, distance)| match (gap, distance) {
        (None, _) => true,
        (Some(gap), Some(d)) => d <= i128::from(gap),
        (Some(_), None) => false,
    })
}

/// The chosen row for the query unit `q`.
fn pick(sides: &impl Sides, rule: &AsOfRule, q: i64) -> Option<usize> {
    let chosen = match rule.roll {
        Roll::Before => within(rule, sides.before(q, true)),
        Roll::OnOrBefore => within(rule, sides.before(q, false)),
        Roll::After => within(rule, sides.after(q, true)),
        Roll::OnOrAfter => within(rule, sides.after(q, false)),
        Roll::Nearest => {
            match (
                within(rule, sides.before(q, false)),
                within(rule, sides.after(q, true)),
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
        Roll::OnOrBeforeElseAfter => {
            within(rule, sides.before(q, false)).or_else(|| within(rule, sides.after(q, true)))
        }
    };
    chosen.map(|(row, _)| row)
}

/// The sides of one key's dates in any order, each found in one scan. Among
/// rows of one day, or among the undated, the first and the last in row
/// order are those a stable sort keeps first and last.
struct Scan<'a, D: ?Sized> {
    day: &'a D,
    rule: &'a AsOfRule,
}

impl<D: DayColumn + ?Sized> Scan<'_, D> {
    /// The row of the best day among the dated rows whose unit passes
    /// `candidate`, where `better(d, best)` says day `d` beats the best day
    /// so far; a tie goes to the later row under [`AsofTies::Last`].
    fn best(
        &self,
        candidate: impl Fn(i64) -> bool,
        better: impl Fn(i64, i64) -> bool,
    ) -> Option<(usize, i64)> {
        let last = self.rule.ties == AsofTies::Last;
        let mut best: Option<(usize, i64)> = None;
        for row in 0..self.day.rows() {
            let Some(d) = self.day.day_at(row) else {
                continue;
            };
            if !candidate(unit(self.rule, d)) {
                continue;
            }
            let wins = best.is_none_or(|(_, b)| better(d, b) || (last && d == b));
            if wins {
                best = Some((row, d));
            }
        }
        best
    }
}

impl<D: DayColumn + ?Sized> Sides for Scan<'_, D> {
    fn before(&self, uq: i64, strict: bool) -> Option<Candidate> {
        let found = self.best(|u| u < uq || (!strict && u == uq), |d, b| d > b);
        if let Some((row, d)) = found {
            return Some((row, Some(distance(self.rule, uq, d))));
        }
        if self.rule.undated != Undated::Earliest {
            return None;
        }
        let undated = |row: &usize| self.day.day_at(*row).is_none();
        let rows = 0..self.day.rows();
        let row = match self.rule.ties {
            AsofTies::Last => rows.rev().find(undated),
            AsofTies::First => rows.into_iter().find(undated),
        }?;
        Some((row, None))
    }

    fn after(&self, uq: i64, strict: bool) -> Option<Candidate> {
        let (row, d) = self.best(|u| u > uq || (!strict && u == uq), |d, b| d < b)?;
        Some((row, Some(distance(self.rule, uq, d))))
    }
}

/// The sides of one key's dates in the records, sorted with the undated
/// first, each found by binary search.
struct Lookup<'a, D: ?Sized> {
    day: &'a D,
    lo: usize,
    hi: usize,
    rule: &'a AsOfRule,
}

impl<D: DayColumn + ?Sized> Lookup<'_, D> {
    fn day(&self, row: usize) -> i64 {
        self.day.day_at(row).expect("a dated row")
    }

    /// The first dated row of the key.
    fn dated(&self) -> usize {
        partition_point(self.lo, self.hi, |row| self.day.day_at(row).is_none())
    }

    /// The first row from `from` on for which `before` fails.
    fn boundary(&self, from: usize, before: impl Fn(i64) -> bool) -> usize {
        partition_point(from, self.hi, |row| before(self.day(row)))
    }
}

// Inlined into each copy of `pick` for the lookup, rather than called
// through a shared symbol.
impl<D: DayColumn + ?Sized> Sides for Lookup<'_, D> {
    #[inline(always)]
    #[expect(clippy::inline_always, reason = "timed with the searches inlined")]
    fn before(&self, uq: i64, strict: bool) -> Option<Candidate> {
        let dated = self.dated();
        let end = self.boundary(dated, |d| {
            let u = unit(self.rule, d);
            u < uq || (!strict && u == uq)
        });
        if end > dated {
            let last = end - 1;
            let row = match self.rule.ties {
                AsofTies::Last => last,
                AsofTies::First => {
                    let chosen = self.day(last);
                    self.boundary(dated, |d| d < chosen)
                }
            };
            return Some((row, Some(distance(self.rule, uq, self.day(row)))));
        }
        match (self.rule.undated, dated > self.lo) {
            (Undated::Earliest, true) => {
                let row = match self.rule.ties {
                    AsofTies::Last => dated - 1,
                    AsofTies::First => self.lo,
                };
                Some((row, None))
            }
            _ => None,
        }
    }

    #[inline(always)]
    #[expect(clippy::inline_always, reason = "timed with the searches inlined")]
    fn after(&self, uq: i64, strict: bool) -> Option<Candidate> {
        let dated = self.dated();
        let first = self.boundary(dated, |d| {
            let u = unit(self.rule, d);
            u < uq || (strict && u == uq)
        });
        if first == self.hi {
            return None;
        }
        let row = match self.rule.ties {
            AsofTies::First => first,
            AsofTies::Last => {
                let chosen = self.day(first);
                self.boundary(first, |d| d <= chosen) - 1
            }
        };
        Some((row, Some(distance(self.rule, uq, self.day(row)))))
    }
}

#[cfg(test)]
mod tests {
    use epistat_core::Table;

    use super::*;
    use crate::person_time::days_from_civil;
    use crate::test_days::*;
    use epistat_core::{Classify, Concept};

    #[test]
    fn columns_break_a_tie_and_the_row_order_only_what_they_leave() {
        let records = |rows: [usize; 6]| {
            let text = ["7", "10", "7", "", "9", "9"].map(str::to_owned);
            let source = [Some(2.0), Some(f64::NAN), Some(1.0), None, None, Some(0.0)];
            Table::builder()
                .col("person", [0_u32; 6])
                .col(
                    "from",
                    uodays(&[Some(5), Some(5), Some(5), Some(5), None, None]),
                )
                .col("code", text.to_vec())
                .col("source", source.to_vec())
                .build()
                .unwrap()
                .select(&rows)
                .unwrap()
        };
        let queries = Table::builder()
            .col("person", [0_u32, 0])
            .col("from", udays(&[6, 4]))
            .build()
            .unwrap();
        let spec = AsOf::new("person", "from").undated(Undated::Earliest);
        // Text is ordered as text, a null below and a NaN above any number.
        for rows in [[0, 1, 2, 3, 4, 5], [5, 4, 3, 2, 1, 0], [2, 5, 0, 3, 4, 1]] {
            let records = records(rows);
            let chosen = |spec: AsOf| -> Vec<Option<usize>> {
                let found = spec.apply(&records, &queries).unwrap();
                found
                    .rows()
                    .iter()
                    .map(|row| row.map(|row| rows[row as usize]))
                    .collect()
            };
            let by = |columns: &[&str]| spec.clone().tie_break(columns.iter().copied());
            assert_eq!(chosen(by(&["code", "source"])), [Some(0), Some(5)]);
            assert_eq!(chosen(by(&["source"])), [Some(1), Some(5)]);
            assert_eq!(
                chosen(by(&["code", "source"]).ties(AsofTies::First)),
                [Some(3), Some(4)]
            );
        }
        let missing = spec
            .tie_break(["level"])
            .apply(&records([0, 1, 2, 3, 4, 5]), &queries);
        assert!(matches!(missing, Err(Error::Input(_))));
    }

    #[test]
    fn a_scan_of_unsorted_rows_picks_what_a_stable_sort_and_the_search_pick() {
        let mut state = 29_u64;
        let mut below = |m: u64| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 33) % m).cast_signed()
        };
        let policies = [
            Roll::Before,
            Roll::OnOrBefore,
            Roll::After,
            Roll::OnOrAfter,
            Roll::Nearest,
            Roll::OnOrBeforeElseAfter,
        ];
        for _ in 0..5_000 {
            let n = below(9);
            // Few distinct days, so that ties and years with several records
            // are common.
            let days: Vec<Option<i64>> = (0..n)
                .map(|_| (below(4) != 0).then(|| 14_000 + 200 * below(8)))
                .collect();
            let mut order: Vec<usize> = (0..days.len()).collect();
            order.sort_by_key(|&row| (days[row].is_some(), days[row]));
            let sorted: Vec<Option<i64>> = order.iter().map(|&row| days[row]).collect();
            for &policy in &policies {
                for ties in [AsofTies::First, AsofTies::Last] {
                    for undated in [Undated::Skip, Undated::Earliest] {
                        for granularity in [Granularity::Day, Granularity::Year] {
                            let max_gap = [None, Some(0), Some(1), Some(300)]
                                [below(4).unsigned_abs() as usize];
                            let rule = AsOfRule::new()
                                .roll(policy)
                                .ties(ties)
                                .undated(undated)
                                .granularity(granularity);
                            let rule = match max_gap {
                                Some(gap) => with_gap(rule, gap),
                                None => rule,
                            };
                            let q = 13_900 + below(1_900);
                            let q = unit(&rule, q);
                            assert_eq!(
                                choose_unsorted(&days[..], q, &rule),
                                choose_sorted(&sorted[..], q, &rule).map(|p| order[p]),
                                "{days:?} {q} {rule:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    fn one_key(day: &[Option<i64>], q: Option<i64>, rule: &AsOfRule) -> Option<u32> {
        let offsets = [0, day.len()];
        let records = Records {
            key_offsets: &offsets,
            day: uocol(day),
        };
        as_of_with(&records, &[0], &uocol([q]), rule).unwrap()[0]
    }

    fn rule(policy: Roll) -> AsOfRule {
        AsOfRule::new().roll(policy)
    }

    /// The rule with a largest gap in the unit of its granularity.
    fn with_gap(rule: AsOfRule, gap: u32) -> AsOfRule {
        match rule.granularity {
            Granularity::Day => rule.max_gap_days(gap),
            Granularity::Year => rule.max_gap_years(gap),
        }
    }

    #[test]
    fn each_policy_on_a_hand_worked_key() {
        // Rows: 0 undated, 1 day 10, 2 and 3 day 20, 4 day 30.
        let day = [None, Some(10), Some(20), Some(20), Some(30)];
        let at = |policy, q| one_key(&day, Some(q), &rule(policy));
        assert_eq!(at(Roll::OnOrBefore, 20), Some(3));
        assert_eq!(at(Roll::Before, 20), Some(1));
        assert_eq!(at(Roll::OnOrAfter, 20), Some(3));
        assert_eq!(at(Roll::After, 20), Some(4));
        assert_eq!(at(Roll::OnOrBefore, 5), None);
        assert_eq!(at(Roll::After, 30), None);
        assert_eq!(at(Roll::OnOrBeforeElseAfter, 5), Some(1));
        assert_eq!(at(Roll::OnOrBeforeElseAfter, 99), Some(4));
        // Nearest: 15 is as near to 10 as to 20, and the earlier wins.
        assert_eq!(at(Roll::Nearest, 15), Some(1));
        assert_eq!(at(Roll::Nearest, 16), Some(3));
        assert_eq!(at(Roll::Nearest, 26), Some(4));
        assert_eq!(at(Roll::Nearest, -50), Some(1));
        let first = rule(Roll::OnOrAfter).ties(AsofTies::First);
        assert_eq!(one_key(&day, Some(11), &first), Some(2));
        let first = rule(Roll::OnOrBefore).ties(AsofTies::First);
        assert_eq!(one_key(&day, Some(25), &first), Some(2));
        assert_eq!(one_key(&day, None, &rule(Roll::OnOrBefore)), None);
    }

    #[test]
    fn a_gap_removes_distant_candidates_before_the_choice() {
        let day = [Some(10), Some(40)];
        let gap = |policy, g| with_gap(rule(policy), g);
        assert_eq!(one_key(&day, Some(20), &gap(Roll::OnOrBefore, 10)), Some(0));
        assert_eq!(one_key(&day, Some(21), &gap(Roll::OnOrBefore, 10)), None);
        assert_eq!(
            one_key(&day, Some(31), &gap(Roll::OnOrBeforeElseAfter, 10)),
            Some(1)
        );
        assert_eq!(
            one_key(&day, Some(21), &gap(Roll::OnOrBeforeElseAfter, 10)),
            None
        );
        assert_eq!(one_key(&day, Some(25), &gap(Roll::Nearest, 14)), None);
        assert_eq!(one_key(&day, Some(25), &gap(Roll::Nearest, 15)), Some(0));
        assert_eq!(one_key(&day, Some(40), &gap(Roll::After, 1000)), None);
    }

    #[test]
    fn undated_records_rank_below_every_dated_one() {
        let day = [None, None, Some(10)];
        let earliest = |policy| rule(policy).undated(Undated::Earliest);
        assert_eq!(one_key(&day, Some(5), &earliest(Roll::OnOrBefore)), Some(1));
        assert_eq!(
            one_key(&day, Some(10), &earliest(Roll::OnOrBefore)),
            Some(2)
        );
        assert_eq!(one_key(&day, Some(10), &earliest(Roll::Before)), Some(1));
        assert_eq!(one_key(&day, Some(5), &earliest(Roll::After)), Some(2));
        // The dated record after the query is nearer than an undated one.
        assert_eq!(one_key(&day, Some(5), &earliest(Roll::Nearest)), Some(2));
        assert_eq!(
            one_key(&day[..2], Some(5), &earliest(Roll::Nearest)),
            Some(1)
        );
        let first = earliest(Roll::OnOrBefore).ties(AsofTies::First);
        assert_eq!(one_key(&day, Some(5), &first), Some(0));
        // No gap admits an unknown distance.
        let gap = with_gap(earliest(Roll::OnOrBefore), 1_000);
        assert_eq!(one_key(&day, Some(5), &gap), None);
        assert_eq!(one_key(&day, Some(5), &rule(Roll::OnOrBefore)), None);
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
        let year = |policy| rule(policy).granularity(Granularity::Year);
        let q = d(2015, 1, 1);
        assert_eq!(one_key(&day, q, &year(Roll::OnOrBefore)), Some(2));
        assert_eq!(one_key(&day, q, &year(Roll::Before)), Some(0));
        assert_eq!(one_key(&day, q, &year(Roll::OnOrAfter)), Some(1));
        assert_eq!(one_key(&day, q, &year(Roll::After)), Some(3));
        let gap = with_gap(year(Roll::Before), 4);
        assert_eq!(one_key(&day, q, &gap), None);
        let gap = with_gap(gap, 5);
        assert_eq!(one_key(&day, q, &gap), Some(0));
        // 2017 is two years from 2015 and three from 2020.
        assert_eq!(
            one_key(&day, d(2017, 12, 31), &year(Roll::Nearest)),
            Some(2)
        );
        assert_eq!(one_key(&day, d(2018, 1, 1), &year(Roll::Nearest)), Some(3));
    }

    #[test]
    fn queries_follow_their_keys() {
        let offsets = [0, 2, 2, 3];
        let day = [Some(1), Some(5), Some(3)];
        let records = Records {
            key_offsets: &offsets,
            day: uocol(day),
        };
        let got = as_of(
            &records,
            &[2, 0, 1, 0],
            &uocol([Some(9), Some(4), Some(9), Some(0)]),
        )
        .unwrap();
        assert_eq!(got, [Some(2), Some(0), None, None]);
    }

    #[test]
    fn refusals() {
        let offsets = [0, 2];
        let call = |day: &[Option<i64>], key: &[u32], q: &[Option<i64>], rule: &AsOfRule| {
            as_of_with(
                &Records {
                    key_offsets: &offsets,
                    day: uocol(day),
                },
                key,
                &uocol(q),
                rule,
            )
        };
        let ok = AsOfRule::default();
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
        assert_eq!(undated_late.code(), Concept::Unsorted);
        let key = call(&[Some(1), Some(4)], &[1], &[Some(1)], &ok).unwrap_err();
        assert!(matches!(
            key,
            Error::OutOfRange {
                what: "query_key",
                ..
            }
        ));
        // A gap in the unit the granularity does not use.
        let years = ok.max_gap_years(1);
        let stray = call(&[Some(1), Some(4)], &[0], &[Some(1)], &years).unwrap_err();
        assert!(matches!(
            stray,
            Error::Input(InputError::Domain {
                what: "max_gap_years",
                ..
            })
        ));
        let days = ok.granularity(Granularity::Year).max_gap_days(1);
        assert!(call(&[Some(1), Some(4)], &[0], &[Some(1)], &days).is_err());
        assert!(call(&[Some(1), Some(4)], &[0, 0], &[Some(1)], &ok).is_err());
        assert!(call(&[Some(1)], &[0], &[Some(1)], &ok).is_err());
    }
}
