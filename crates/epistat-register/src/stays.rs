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
//! contacts plus the transfer gap `g`, and begins a new stay otherwise. With
//! `reach` the latest discharge so far of the current stay, for contact `i`
//!
//! ```text
//! begins(i) = i is the person's first contact  or  start[i] > reach + g
//! ```
//!
//! A stay runs from the start of its first contact to the latest discharge of
//! its contacts, both included, so its length is `end - start` in the unit of
//! the columns. The members of a stay are consecutive rows, since a contact
//! that does not begin a stay belongs to the one in progress.
//!
//! The ends are closed, as in [`crate::spans::merge_sorted_spans`], whose
//! spans the stays are when every discharge is known. With `g = 0`, contacts
//! that overlap or share a day join, and contacts that touch with no day
//! between them, such as days 1 to 5 and 6 to 7, do not. Registers that date
//! contacts by day usually record a transfer as a discharge on one day and an
//! admission the same day or the next, so the transfer rule for dates is
//! `g = 1`. For times in seconds the gap is a clock time, such as
//! `4 * 3600`. The gap moves the number of admissions, so it is the caller's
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
//! One pass over the rows, `O(n)`, with the reach held as the latest discharge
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

    /// The length of each stay, `end - start` in the unit of the columns, or
    /// `None` for a stay that has not ended. A stay of one same-day contact
    /// has length 0.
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

    let mut out = Stays {
        key_offsets: Vec::with_capacity(contacts.key_offsets.len()),
        stay_of_row: Vec::with_capacity(n),
        ..Stays::default()
    };
    out.key_offsets.push(0);
    out.member_offsets.push(0);
    for w in contacts.key_offsets.windows(2) {
        // `None` is a reach that is open to every later time.
        let mut reach: Option<i64> = Some(i64::MIN);
        for row in w[0]..w[1] {
            let (start, end) = (contacts.start[row], contacts.end[row]);
            if let Some(end) = end
                && end < start
            {
                return Err(Error::EndBeforeStart { what: "end", row });
            }
            let first = row == w[0];
            if !first && start < contacts.start[row - 1] {
                return Err(InputError::Unsorted { what: "start", row }.into());
            }
            let begins = first || reach.is_some_and(|r| start > r.saturating_add(transfer_gap));
            if begins {
                if !first {
                    out.member_offsets.push(row);
                }
                out.start.push(start);
                out.end.push(end);
                out.last_row.push(row as u32);
                reach = end;
            } else if let Some(r) = reach {
                let later = end.is_none_or(|end| end > r);
                if later {
                    let j = out.end.len() - 1;
                    out.end[j] = end;
                    out.last_row[j] = row as u32;
                    reach = end;
                }
            }
            out.stay_of_row.push((out.start.len() - 1) as u32);
        }
        if w[1] > w[0] {
            out.member_offsets.push(w[1]);
        }
        out.key_offsets.push(out.start.len());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spans::merge_sorted_spans;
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
    fn closed_stays_are_the_spans_of_the_merge() {
        // A small exhaustive check over sorted contacts of three persons.
        let mut state = 7_u64;
        let mut next = |m: u64| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) % m
        };
        for gap in [0, 1, 3] {
            for _ in 0..200 {
                let mut offsets = vec![0];
                let (mut start, mut end, mut new_key) = (vec![], vec![], vec![]);
                for _ in 0..3 {
                    let k = next(6) as usize;
                    let mut s = next(5).cast_signed();
                    for i in 0..k {
                        s += next(6).cast_signed();
                        start.push(s);
                        end.push(s + next(7).cast_signed());
                        new_key.push(i == 0);
                    }
                    offsets.push(start.len());
                }
                let open: Vec<_> = end.iter().copied().map(Some).collect();
                let got = stays(
                    &Contacts {
                        key_offsets: &offsets,
                        start: &start,
                        end: &open,
                    },
                    gap,
                )
                .unwrap();
                let merged = merge_sorted_spans(&new_key, &start, &end, gap).unwrap();
                let (s, e) = merged.bounds(&start, &end).unwrap();
                assert_eq!(got.start, s);
                assert_eq!(got.end, e.into_iter().map(Some).collect::<Vec<_>>());
                assert_eq!(
                    got.member_offsets[..got.len()],
                    merged
                        .first_row
                        .iter()
                        .map(|&r| r as usize)
                        .collect::<Vec<_>>()
                );
                assert_eq!(got.last_row, merged.last_row);
            }
        }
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
        assert_eq!(unsorted.code(), "input.unsorted");
        let inverted = call(&[1, 4], &[Some(2), Some(3)], &offsets, 0).unwrap_err();
        assert_eq!(
            inverted,
            Error::EndBeforeStart {
                what: "end",
                row: 1
            }
        );
        let negative = call(&[1, 4], &[Some(2), Some(5)], &offsets, -1).unwrap_err();
        assert_eq!(negative.code(), "input.domain");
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
