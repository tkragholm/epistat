//! Reading date columns and returning them.
//!
//! Every date column the crate takes is a [`DateCol`], whose epoch was named
//! where it was made, and the functions compute on its days since
//! 1970-01-01. The dates the crate returns are [`Day`]s.

use epistat_core::{Col, DateCol, Day, InputError};

use crate::Error;

/// The Unix days of `col`, which must have no null: borrowed when the column
/// holds `i64` Unix days, converted once otherwise.
pub(crate) fn required<'a>(what: &'static str, col: &DateCol<'a>) -> Result<Col<'a, i64>, Error> {
    if let Some(row) = col.first_null() {
        return Err(InputError::Missing {
            role: what,
            name: what.to_owned(),
            row,
        }
        .into());
    }
    Ok(col.unix_days())
}

/// The Unix days of `col` with its nulls, read row by row with
/// [`Col::get`].
pub(crate) fn nullable<'a>(col: &DateCol<'a>) -> Col<'a, i64> {
    col.unix_days()
}

/// A day computed here as a [`Day`].
///
/// # Errors
///
/// [`Error::DayOverflow`] outside [`Day::MIN`] to [`Day::MAX`].
pub(crate) fn day(what: &'static str, row: usize, days: i64) -> Result<Day, Error> {
    Day::from_unix_days(days).ok_or(Error::DayOverflow { what, row })
}
