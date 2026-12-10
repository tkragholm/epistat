//! Hospital stays from contacts, with the contacts that make up each stay.
//!
//! Hospital registers record a contact per department or per unit. A patient
//! moved from one department to another has one contact in each, the second
//! starting when, or shortly after, the first ends. Counts of admissions,
//! lengths of stay, readmissions and the removal of hospital time from drug
//! exposure all need those contacts joined into stays. [`stays`] joins them in
//! one sweep and returns, beside each stay's bounds, its member contacts, so
//! that a caller asks "did any contact of the stay have an acute admission",
//! "which department admitted" or "how many contacts" ([`Stays::any`],
//! [`Stays::min`], [`Stays::size`]) by row number, without joining back on
//! interval bounds.
//!
//! # Rule
//!
//! The contacts of a person are sorted by start. A contact joins the current
//! stay when its start is at most the latest discharge of the stay's earlier
//! contacts plus the transfer gap $g$, and begins a new stay otherwise. With
//! $\text{reach}$ the latest discharge so far of the current stay, contact
//! $i$ begins a stay when
//!
//! $$
//! i \text{ is the first contact of the person} \lor \text{start}_ i > \text{reach} + g.
//! $$
//!
//! A stay runs from the start of its first contact to the latest discharge of
//! its contacts, both included, so its length is $\text{end} - \text{start}$
//! in the unit of the columns. The members of a stay are consecutive rows, since a contact
//! that does not begin a stay belongs to the one in progress.
//!
//! The ends are closed, as in [`crate::spans::merge_sorted_spans`], which
//! is this sweep with every discharge known and without the members. With $g = 0$, contacts
//! that overlap or share a day join, and contacts that touch with no day
//! between them, such as days 1 to 5 and 6 to 7, do not. Registers that date
//! contacts by day usually record a transfer as a discharge on one day and an
//! admission the same day or the next, so the transfer rule for dates is
//! $g = 1$. For times in seconds the gap is a clock time, such as
//! $4 \cdot 3600$. The gap moves the number of admissions, so it is the caller's
//! to state.
//!
//! # Edge cases
//!
//! - Overlapping and nested contacts join; a contact inside an earlier one
//!   does not shorten the reach.
//! - A same-day contact (start equal to discharge) is a stay of length 0, and
//!   joins any contact that covers or touches its day within the gap.
//! - A contact with no discharge is still in progress when the register was
//!   drawn. It covers every later time, so every later contact of the person
//!   joins its stay, and the stay's end is `None`: the stay has not ended,
//!   and no length is reported for it. A caller that refuses open contacts
//!   checks the column before the call.
//! - A person with no contacts has no stays.
//! - Contacts out of start order within a person, a discharge before
//!   admission and a negative gap are refused.
//!
//! # Algorithm
//!
//! One pass over the rows, $O(n)$, with the reach held as the latest discharge
//! or as open. The sum of reach and gap saturates at the `i64` limit. The
//! output is in row order and depends only on the input.
//!
//! # References
//!
//! 1. Schmidt M, Schmidt SAJ, Sandegaard JL, Ehrenstein V, Pedersen L, Sorensen
//!    HT. The Danish National Patient Registry: a review of content, data
//!    quality, and research potential. Clin Epidemiol. 2015;7:449-90.
//! 2. Gerds TA, Ozenne B and others. heaven: Health Data Science Tools,
//!    `getAdmLimits`. R package.

#![expect(
    clippy::cast_possible_truncation,
    reason = "row and stay numbers are checked against the u32 limit before they are narrowed"
)]

use std::ops::Range;

use epistat_core::InputError;

use crate::Error;
use crate::error::{csr, length, row_count};

/// Hospital contacts of persons, in CSR layout.
#[derive(Clone, Copy, Debug)]
pub struct Contacts<'a> {
    /// Contact range of each person, of length persons plus one.
    pub key_offsets: &'a [usize],
    /// Admission of each contact, in any one unit (days or seconds). Within a
    /// person it must not decrease.
    pub start: &'a [i64],
    /// Discharge of each contact, the last time included, or `None` when the
    /// contact had not ended when the register was drawn.
    pub end: &'a [Option<i64>],
}

/// Stays and their member contacts.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Stays {
    /// Stay range of each person, of length persons plus one.
    pub key_offsets: Vec<usize>,
    /// Admission of each stay: the start of its first contact.
    pub start: Vec<i64>,
    /// Discharge of each stay: the latest discharge of its contacts, or `None`
    /// when a contact of the stay has no discharge.
    pub end: Vec<Option<i64>>,
    /// Member range of each stay, of length stays plus one: stay `j` holds
    /// the contacts `member_offsets[j]..member_offsets[j + 1]`, so its first
    /// contact is row `member_offsets[j]`.
    pub member_offsets: Vec<usize>,
    /// For each stay, the first row that holds its discharge: the first
    /// contact with no discharge in an open stay.
    pub last_row: Vec<u32>,
    /// The stay of each contact, in row order.
    pub stay_of_row: Vec<u32>,
}

impl Stays {
    /// The number of stays.
    #[must_use]
    pub fn len(&self) -> usize {
        self.start.len()
    }

    /// Whether there are no stays.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.start.is_empty()
    }

    /// The rows of the contacts of stay `stay`.
    ///
    /// # Panics
    ///
    /// When `stay` is not below [`Stays::len`].
    #[must_use]
    pub fn members(&self, stay: usize) -> Range<usize> {
        self.member_offsets[stay]..self.member_offsets[stay + 1]
    }

    /// The number of contacts of each stay.
    #[must_use]
    pub fn size(&self) -> Vec<u32> {
        self.member_offsets
            .windows(2)
            .map(|w| (w[1] - w[0]) as u32)
            .collect()
    }

    /// The length of each stay, $\text{end} - \text{start}$ in the unit of the
    /// columns, or `None` for a stay that has not ended. A stay of one
    /// same-day contact has length 0.
    #[must_use]
    pub fn length(&self) -> Vec<Option<i64>> {
        self.start
            .iter()
            .zip(&self.end)
            .map(|(&s, e)| e.map(|e| e - s))
            .collect()
    }

    /// Whether any contact of each stay has the flag. `flag` has one value per
    /// contact.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] when `flag` does not have one value per contact.
    pub fn any(&self, flag: &[bool]) -> Result<Vec<bool>, Error> {
        self.fold("flag", flag, |members| members.iter().any(|&f| f))
    }

    /// The least value of each stay's contacts. `values` has one value per
    /// contact; for `Option` values a `None` is the least.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] when `values` does not have one value per contact.
    pub fn min<T: Ord + Copy>(&self, values: &[T]) -> Result<Vec<T>, Error> {
        self.fold("values", values, |members| {
            members.iter().copied().fold(members[0], Ord::min)
        })
    }

    /// The greatest value of each stay's contacts. `values` has one value per
    /// contact.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] when `values` does not have one value per contact.
    pub fn max<T: Ord + Copy>(&self, values: &[T]) -> Result<Vec<T>, Error> {
        self.fold("values", values, |members| {
            members.iter().copied().fold(members[0], Ord::max)
        })
    }

    fn fold<T, U>(
        &self,
        what: &'static str,
        values: &[T],
        f: impl Fn(&[T]) -> U,
    ) -> Result<Vec<U>, Error> {
        length(what, self.stay_of_row.len(), values.len())?;
        Ok(self
            .member_offsets
            .windows(2)
            .map(|w| f(&values[w[0]..w[1]]))
            .collect())
    }
}

/// Join contacts into stays: a contact that starts at most `transfer_gap`
/// after the latest discharge of the stay in progress belongs to it.
///
/// Ends are closed, so with `transfer_gap = 0` contacts join when they
/// overlap or share a day, and with `transfer_gap = 1` also when one starts
/// the day after the other ends. A contact without a discharge holds its stay
/// open to the end of the person's contacts. The rule and its edge cases are
/// in the [module documentation](self).
///
/// # Errors
///
/// [`Error::Input`] when the columns differ in length, the offsets are not a
/// layout over the contacts, there are more contacts than a `u32` numbers, a
/// contact starts before the one before it within a person
/// ([`InputError::Unsorted`]), or `transfer_gap` is negative
/// ([`InputError::Domain`]); [`Error::EndBeforeStart`] for a contact
/// discharged before it starts.
pub fn stays(contacts: &Contacts<'_>, transfer_gap: i64) -> Result<Stays, Error> {
    let n = contacts.start.len();
    length("end", n, contacts.end.len())?;
    csr("key offsets", contacts.key_offsets, n)?;
    row_count("start", n)?;
    if transfer_gap < 0 {
        return Err(InputError::Domain {
            what: "transfer_gap",
            #[expect(clippy::cast_precision_loss, reason = "a time difference")]
            value: transfer_gap as f64,
            domain: "[0, inf)",
            row: None,
        }
        .into());
    }

    sweep(contacts, transfer_gap, true)
}

/// The sweep of [`stays`] on checked columns. The start order within a key
/// is checked only when `check_order` is set; the gap is not checked.
pub(crate) fn sweep(
    contacts: &Contacts<'_>,
    transfer_gap: i64,
    check_order: bool,
) -> Result<Stays, Error> {
    let n = contacts.start.len();
    let mut out = Stays {
        key_offsets: Vec::with_capacity(contacts.key_offsets.len()),
        stay_of_row: Vec::with_capacity(n),
        ..Stays::default()
    };
    out.key_offsets.push(0);
    out.member_offsets.push(0);
    for w in contacts.key_offsets.windows(2) {
        sweep_key(
            w[0]..w[1],
            contacts.start,
            |row| contacts.end[row],
            transfer_gap,
            check_order,
            &mut out,
        )?;
        if w[1] > w[0] {
            out.member_offsets.push(w[1]);
        }
        out.key_offsets.push(out.start.len());
    }
    Ok(out)
}

/// What a sweep keeps of the stays it finds.
pub(crate) trait Recorder {
    /// Row `row` begins a stay from `start` to `end`; `first` says it is
    /// the first row of its key.
    fn begin(&mut self, row: usize, start: i64, end: Option<i64>, first: bool);
    /// Row `row` holds the latest discharge so far of the stay in progress.
    fn extend(&mut self, row: usize, end: Option<i64>);
    /// Row `row` belongs to the stay in progress, whether it began it or
    /// not.
    fn member(&mut self, row: usize);
}

impl Recorder for Stays {
    #[inline]
    fn begin(&mut self, row: usize, start: i64, end: Option<i64>, first: bool) {
        if !first {
            self.member_offsets.push(row);
        }
        self.start.push(start);
        self.end.push(end);
        self.last_row.push(row as u32);
    }

    #[inline]
    fn extend(&mut self, row: usize, end: Option<i64>) {
        let j = self.end.len() - 1;
        self.end[j] = end;
        self.last_row[j] = row as u32;
    }

    #[inline]
    fn member(&mut self, _row: usize) {
        self.stay_of_row.push((self.start.len() - 1) as u32);
    }
}

/// The rule of the [module documentation](self) over the rows `rows` of
/// sorted keys, as [`crate::spans::merge_sorted_spans`] uses it.
/// `begins_key(row)` says that `row` is the first of its key, and must hold
/// for the first of `rows`; `end(row)` is the discharge of `row`. The start
/// order within a key is checked only when `check_order` is set. Inlined
/// into each caller, so a caller whose discharges are all known and whose
/// recorder keeps little pays for nothing else.
#[inline(always)]
#[expect(
    clippy::inline_always,
    reason = "the sweep's loops are timed with it inlined"
)]
pub(crate) fn sweep_rows<R: Recorder>(
    rows: Range<usize>,
    begins_key: impl Fn(usize) -> bool,
    start: &[i64],
    end: impl Fn(usize) -> Option<i64>,
    transfer_gap: i64,
    check_order: bool,
    out: &mut R,
) -> Result<(), Error> {
    // `None` is a reach that is open to every later time.
    let mut reach: Option<i64> = Some(i64::MIN);
    for row in rows {
        let first = begins_key(row);
        step(
            row,
            first,
            start,
            end(row),
            transfer_gap,
            check_order,
            &mut reach,
            out,
        )?;
    }
    Ok(())
}

/// The rule of the [module documentation](self) over the rows `rows` of one
/// key, as [`stays`] uses it: the first row begins a stay, and the loop over
/// the others has no test of the key. `end(row)` is the discharge of `row`;
/// the start order is checked only when `check_order` is set.
#[inline(always)]
#[expect(
    clippy::inline_always,
    reason = "the sweep's loops are timed with it inlined"
)]
fn sweep_key<R: Recorder>(
    rows: Range<usize>,
    start: &[i64],
    end: impl Fn(usize) -> Option<i64>,
    transfer_gap: i64,
    check_order: bool,
    out: &mut R,
) -> Result<(), Error> {
    if rows.is_empty() {
        return Ok(());
    }
    let checked = |row: usize| {
        let (start_row, end_row) = (start[row], end(row));
        match end_row {
            Some(e) if e < start_row => Err(Error::EndBeforeStart { what: "end", row }),
            _ => Ok((start_row, end_row)),
        }
    };
    let (start_row, end_row) = checked(rows.start)?;
    out.begin(rows.start, start_row, end_row, true);
    out.member(rows.start);
    let mut reach = end_row;
    for row in rows.start + 1..rows.end {
        let (start_row, end_row) = checked(row)?;
        if check_order && start_row < start[row - 1] {
            return Err(InputError::Unsorted { what: "start", row }.into());
        }
        if begins_after(reach, start_row, transfer_gap) {
            out.begin(row, start_row, end_row, false);
            reach = end_row;
        } else if reaches_further(reach, end_row) {
            out.extend(row, end_row);
            reach = end_row;
        }
        out.member(row);
    }
    Ok(())
}

/// Row `row` of [`sweep_rows`], discharged at `end_row`; `first` says that
/// it begins its key.
#[inline(always)]
#[expect(
    clippy::inline_always,
    reason = "the sweep's loops are timed with it inlined"
)]
#[expect(clippy::too_many_arguments, reason = "the state of a sweep, inlined")]
fn step<R: Recorder>(
    row: usize,
    first: bool,
    start: &[i64],
    end_row: Option<i64>,
    transfer_gap: i64,
    check_order: bool,
    reach: &mut Option<i64>,
    out: &mut R,
) -> Result<(), Error> {
    let start_row = start[row];
    if let Some(e) = end_row
        && e < start_row
    {
        return Err(Error::EndBeforeStart { what: "end", row });
    }
    if check_order && !first && start_row < start[row - 1] {
        return Err(InputError::Unsorted { what: "start", row }.into());
    }
    if first || begins_after(*reach, start_row, transfer_gap) {
        out.begin(row, start_row, end_row, first);
        *reach = end_row;
    } else if reaches_further(*reach, end_row) {
        out.extend(row, end_row);
        *reach = end_row;
    }
    out.member(row);
    Ok(())
}

/// Whether a row of a key that starts at `start` begins a new stay, after
/// the stay in progress whose latest discharge is `reach`, `None` when it is
/// open to every later time.
#[inline(always)]
#[expect(
    clippy::inline_always,
    reason = "the sweep's loops are timed with it inlined"
)]
fn begins_after(reach: Option<i64>, start: i64, transfer_gap: i64) -> bool {
    reach.is_some_and(|r| start > r.saturating_add(transfer_gap))
}

/// Whether a row of the stay in progress, discharged at `end`, `None` when
/// not known, holds a later discharge than its latest so far, `reach`.
#[inline(always)]
#[expect(
    clippy::inline_always,
    reason = "the sweep's loops are timed with it inlined"
)]
fn reaches_further(reach: Option<i64>, end: Option<i64>) -> bool {
    reach.is_some_and(|r| end.is_none_or(|e| e > r))
}

#[cfg(test)]
mod tests {
    #[allow(unused_imports)]
    use crate::test_days::*;
    use super::*;
    use epistat_core::Classify;

    fn run(start: &[i64], end: &[Option<i64>], gap: i64) -> Stays {
        let offsets = [0, start.len()];
        stays(
            &Contacts {
                key_offsets: &offsets,
                start,
                end,
            },
            gap,
        )
        .unwrap()
    }

    fn bounds(s: &Stays) -> Vec<(i64, Option<i64>)> {
        s.start.iter().copied().zip(s.end.iter().copied()).collect()
    }

    #[test]
    fn overlapping_nested_and_touching_contacts() {
        // Overlap, nested inside, then touching on the next day, then a gap.
        let start = [1, 2, 3, 9, 20];
        let end = [Some(8), Some(4), Some(6), Some(12), Some(21)];
        let s0 = run(&start, &end, 0);
        assert_eq!(bounds(&s0), [(1, Some(8)), (9, Some(12)), (20, Some(21))]);
        assert_eq!(s0.member_offsets, [0, 3, 4, 5]);
        assert_eq!(s0.stay_of_row, [0, 0, 0, 1, 2]);
        assert_eq!(s0.last_row, [0, 3, 4]);
        let s1 = run(&start, &end, 1);
        assert_eq!(bounds(&s1), [(1, Some(12)), (20, Some(21))]);
        assert_eq!(s1.stay_of_row, [0, 0, 0, 0, 1]);
        assert_eq!(s1.size(), [4, 1]);
        assert_eq!(s1.length(), [Some(11), Some(1)]);
        assert_eq!(s1.members(0), 0..4);
    }

    #[test]
    fn same_day_contacts_are_stays_of_length_zero() {
        let s = run(&[5, 5, 7], &[Some(5), Some(5), Some(7)], 0);
        assert_eq!(bounds(&s), [(5, Some(5)), (7, Some(7))]);
        assert_eq!(s.length(), [Some(0), Some(0)]);
        assert_eq!(s.size(), [2, 1]);
        // The next day joins with a gap of one.
        let s = run(&[5, 6], &[Some(5), Some(6)], 1);
        assert_eq!(bounds(&s), [(5, Some(6))]);
    }

    #[test]
    fn a_missing_discharge_holds_the_stay_open() {
        let s = run(&[1, 3, 50, 90], &[Some(4), None, Some(60), Some(91)], 0);
        assert_eq!(bounds(&s), [(1, None)]);
        assert_eq!(s.last_row, [1]);
        assert_eq!(s.length(), [None]);
        // An open contact after a closed stay begins its own stay.
        let s = run(&[1, 10, 12], &[Some(4), None, Some(13)], 0);
        assert_eq!(bounds(&s), [(1, Some(4)), (10, None)]);
        assert_eq!(s.stay_of_row, [0, 1, 1]);
    }

    #[test]
    fn stays_follow_the_persons_and_aggregate_their_members() {
        let offsets = [0, 2, 2, 5];
        let start = [1, 3, 1, 2, 30];
        let end = [Some(2), Some(4), Some(5), Some(9), Some(31)];
        let s = stays(
            &Contacts {
                key_offsets: &offsets,
                start: &start,
                end: &end,
            },
            1,
        )
        .unwrap();
        assert_eq!(s.key_offsets, [0, 1, 1, 3]);
        assert_eq!(bounds(&s), [(1, Some(4)), (1, Some(9)), (30, Some(31))]);
        assert_eq!(s.member_offsets, [0, 2, 4, 5]);
        let acute = [false, true, false, false, true];
        assert_eq!(s.any(&acute).unwrap(), [true, false, true]);
        let department = [7_u32, 3, 4, 9, 1];
        assert_eq!(s.min(&department).unwrap(), [3, 4, 1]);
        assert_eq!(s.max(&department).unwrap(), [7, 9, 1]);
        assert_eq!(s.max(&end).unwrap(), s.end);
        assert!(s.any(&acute[..4]).is_err());
    }

    #[test]
    fn refusals() {
        let offsets = [0, 2];
        let call = |start: &[i64], end: &[Option<i64>], offsets: &[usize], gap| {
            stays(
                &Contacts {
                    key_offsets: offsets,
                    start,
                    end,
                },
                gap,
            )
        };
        let unsorted = call(&[5, 4], &[Some(6), Some(6)], &offsets, 0).unwrap_err();
        assert_eq!(unsorted.code(), epistat_core::Concept::Unsorted);
        let inverted = call(&[1, 4], &[Some(2), Some(3)], &offsets, 0).unwrap_err();
        assert_eq!(
            inverted,
            Error::EndBeforeStart {
                what: "end",
                row: 1
            }
        );
        let negative = call(&[1, 4], &[Some(2), Some(5)], &offsets, -1).unwrap_err();
        assert_eq!(negative.code(), epistat_core::Concept::Domain);
        assert!(call(&[1], &[Some(2), Some(5)], &offsets, 0).is_err());
        assert!(call(&[1, 4], &[Some(2), Some(5)], &[0, 1], 0).is_err());
        // An unsorted pair across two persons is fine.
        assert!(call(&[5, 4], &[Some(6), Some(6)], &[0, 1, 2], 0).is_ok());
        assert_eq!(
            call(&[], &[], &[0], 0).unwrap(),
            Stays {
                key_offsets: vec![0],
                member_offsets: vec![0],
                ..Stays::default()
            }
        );
    }

    #[test]
    fn a_gap_near_the_range_limit_saturates() {
        let s = run(&[0, i64::MAX], &[Some(i64::MAX - 1), Some(i64::MAX)], 10);
        assert_eq!(s.len(), 1);
    }
}
