//! Inpatient stays from attended contacts in LPR3.
//!
//! LPR3 has no patient type, so no single contact says whether the patient
//! was admitted. The Danish Health Data Authority's definition builds stays
//! from the physically attended contacts (`KONTAKTTYPE` ALCA00, see
//! [`super::lpr3::PHYSICAL_ATTENDANCE_CONTACT_TYPES`]) of each person: two
//! attended contacts join when the gap between the end of one and the start
//! of the next is at most [`super::lpr3::ATTENDANCE_GAP_HOURS`], and a joined
//! stay that lasts at least [`super::lpr3::ATTENDANCE_MINIMUM_HOURS`] is an
//! admission. [`attended_inpatient`] applies the rule through
//! [`crate::stays::stays`] with times in seconds:
//!
//! $$
//! \begin{aligned}
//! \text{gap} &= 4 \text{ h} = 14\thinspace 400 \text{ s}, \cr
//! \text{minimum} &= 12 \text{ h} = 43\thinspace 200 \text{ s}, \cr
//! \text{inpatient}(c) &= \text{attended}(c) \wedge \bigl(\operatorname{length}(\text{stay of } c \text{ among the attended}) \ge \text{minimum}\bigr).
//! \end{aligned}
//! $$
//!
//! A contact without attendance is never inpatient by this rule and does not
//! join or split the stays of the attended ones. An attended contact without
//! an end is in a stay that has not ended, whose length is unknown, so its
//! answer is `None`; so is that of every attended contact in the same stay.
//!
//! The rule measures clock time. The calendar-day proxy
//! [`super::inpatient_by_stay`] can disagree with it: a contact from 23:00 to
//! 01:00 the next day is inpatient by the proxy and not by this rule, and one
//! from 09:00 to 22:00 on one day is the reverse. How a missing time of day is
//! read is the caller's choice before the call.
//!
//! # References
//!
//! 1. Skjoth F, Nielsen H, Bodilsen J. Validity of algorithm for
//!    classification of in- and outpatient hospital contacts in the Danish
//!    National Patient Registry. Clin Epidemiol. 2022;14:1561-70.
//! 2. Buchardt AS, Madsen PV, Jensen A. Data-driven algorithms for
//!    classification of in- and outpatients in the Danish National Patient
//!    Register. Clin Epidemiol. 2025;17:147-63.

#![expect(
    clippy::cast_possible_truncation,
    reason = "the gap and the minimum are whole numbers of seconds"
)]

use super::lpr3::{ATTENDANCE_GAP_HOURS, ATTENDANCE_MINIMUM_HOURS};
use crate::Error;
use crate::error::{csr, length};
use crate::stays::{Contacts, stays};

/// The joining gap of [`attended_inpatient`], in seconds.
pub const ATTENDANCE_GAP_SECONDS: i64 = (ATTENDANCE_GAP_HOURS * 3600.0) as i64;
/// The shortest inpatient stay of [`attended_inpatient`], in seconds.
pub const ATTENDANCE_MINIMUM_SECONDS: i64 = (ATTENDANCE_MINIMUM_HOURS * 3600.0) as i64;

/// Whether each contact belongs to an attended stay of at least 12 hours.
///
/// `contacts` holds every contact of each person with times in seconds, and
/// `attended` marks the physically attended ones. `Some(false)` for a contact
/// that is not attended or whose attended stay is shorter, `Some(true)` for
/// one whose stay is long enough, and `None` for an attended contact in a stay
/// with a contact that has no end.
///
/// # Errors
///
/// [`Error::Input`] when the columns differ in length or the offsets are not
/// a layout over the contacts, and the errors of [`crate::stays::stays`] for
/// the attended contacts, at the caller's row.
pub fn attended_inpatient(
    contacts: &Contacts<'_>,
    attended: &[bool],
) -> Result<Vec<Option<bool>>, Error> {
    let n = contacts.start.len();
    length("attended", n, attended.len())?;
    length("end", n, contacts.end.len())?;
    csr("key offsets", contacts.key_offsets, n)?;
    let rows: Vec<usize> = (0..n).filter(|&row| attended[row]).collect();
    let start: Vec<i64> = rows.iter().map(|&row| contacts.start[row]).collect();
    let end: Vec<Option<i64>> = rows.iter().map(|&row| contacts.end[row]).collect();
    let mut offsets = Vec::with_capacity(contacts.key_offsets.len());
    let mut kept = 0;
    offsets.push(0);
    for w in contacts.key_offsets.windows(2) {
        kept += attended[w[0]..w[1]].iter().filter(|&&a| a).count();
        offsets.push(kept);
    }
    let joined = stays(
        &Contacts {
            key_offsets: &offsets,
            start: &start,
            end: &end,
        },
        ATTENDANCE_GAP_SECONDS,
    )
    .map_err(|error| match error {
        // Name the row of the caller's columns, not of the attended ones.
        Error::EndBeforeStart { what, row } => Error::EndBeforeStart {
            what,
            row: rows[row],
        },
        Error::Input(epistat_core::InputError::Unsorted { what, row }) => {
            epistat_core::InputError::Unsorted {
                what,
                row: rows[row],
            }
            .into()
        }
        other => other,
    })?;
    let long: Vec<Option<bool>> = joined
        .length()
        .into_iter()
        .map(|length| length.map(|l| l >= ATTENDANCE_MINIMUM_SECONDS))
        .collect();
    let mut out = vec![Some(false); n];
    for (i, &row) in rows.iter().enumerate() {
        out[row] = long[joined.stay_of_row[i] as usize];
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    #[allow(unused_imports)]
    use crate::test_days::*;
    use super::*;

    const H: i64 = 3600;

    #[test]
    fn attended_contacts_join_within_four_hours_and_count_from_twelve() {
        // Person 0: 08-14, a telephone contact at 15, 17-20 (a gap of 3 h):
        // one attended stay of 12 h. Person 1: 08-14 and 19-23 (a gap of 5 h):
        // two short stays. Person 2: an attended contact with no end.
        let offsets = [0, 3, 5, 7];
        let start = [8 * H, 15 * H, 17 * H, 8 * H, 19 * H, 8 * H, 9 * H];
        let end = [
            Some(14 * H),
            Some(15 * H),
            Some(20 * H),
            Some(14 * H),
            Some(23 * H),
            None,
            Some(10 * H),
        ];
        let attended = [true, false, true, true, true, true, false];
        let contacts = Contacts {
            key_offsets: &offsets,
            start: &start,
            end: &end,
        };
        assert_eq!(
            attended_inpatient(&contacts, &attended).unwrap(),
            [
                Some(true),
                Some(false),
                Some(true),
                Some(false),
                Some(false),
                None,
                Some(false)
            ]
        );
        assert_eq!(ATTENDANCE_GAP_SECONDS, 14_400);
        assert_eq!(ATTENDANCE_MINIMUM_SECONDS, 43_200);
    }

    #[test]
    fn the_twelve_hour_bound_is_included() {
        let offsets = [0, 1];
        let contacts = Contacts {
            key_offsets: &offsets,
            start: &[0],
            end: &[Some(12 * H)],
        };
        assert_eq!(
            attended_inpatient(&contacts, &[true]).unwrap(),
            [Some(true)]
        );
        let contacts = Contacts {
            end: &[Some(12 * H - 1)],
            ..contacts
        };
        assert_eq!(
            attended_inpatient(&contacts, &[true]).unwrap(),
            [Some(false)]
        );
    }

    #[test]
    fn refusals_name_the_callers_row() {
        let offsets = [0, 3];
        let contacts = Contacts {
            key_offsets: &offsets,
            start: &[0, 5, 9],
            end: &[Some(1), Some(6), Some(8)],
        };
        assert_eq!(
            attended_inpatient(&contacts, &[true, false, true]).unwrap_err(),
            Error::EndBeforeStart {
                what: "end",
                row: 2
            }
        );
        assert!(attended_inpatient(&contacts, &[true]).is_err());
    }
}
