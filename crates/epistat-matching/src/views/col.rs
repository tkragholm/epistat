//! Date columns that name their epoch, and the labels of ids and
//! categories. Every column is an [`epistat_core::Col`].

use std::borrow::Cow;
use std::fmt;
use std::sync::Arc;

use chrono::{Datelike, NaiveDate};
use epistat_core::{Col, Day};

/// A date column, a [`Col`] of day counts or dates with the epoch they
/// count from.
///
/// The constructors are the only way to make one, and each names the epoch
/// of the numbers: [`DateCol::unix_days`] for days since 1970-01-01, as
/// registers, Arrow's `Date32` and polars hold them, [`DateCol::sas_days`]
/// for days since 1960-01-01, as SAS holds them, [`DateCol::dates`] for
/// chrono dates and [`DateCol::days`] for core's [`Day`]. A bare `&[i64]`
/// is never read as dates.
///
/// Each takes what converts into a [`Col`]: a slice or a vector of values,
/// which is borrowed, of `Option`s, which is copied once into values and a
/// validity bitmap, or a [`Col`] over an Arrow or polars column's buffers,
/// which is borrowed with its nulls.
///
/// ```
/// use epistat_matching::Day;
/// use epistat_matching::engine::{Col, DateCol};
///
/// // Days since 1970-01-01, as a register or Arrow's Date32 gives them.
/// let diagnosis = [Some(19_782_i32), None, Some(20_000)];
/// let days = DateCol::unix_days(&diagnosis[..]);
/// assert_eq!((days.len(), days.null_count()), (3, 1));
///
/// // Arrow's parts: the values and the null buffer, borrowed.
/// let birth = [7_305_i64, 0, 7_400];
/// let validity = [0b101_u8];
/// let col = Col::from_arrow(&birth, Some(&validity[..]), 0, 3)?;
/// assert_eq!(DateCol::unix_days(col).null_count(), 1);
///
/// // Days since 1960-01-01, as SAS stores them.
/// let sas = [Day::civil(2024, 2, 29).expect("a date").sas_days()];
/// assert_eq!(DateCol::sas_days(&sas[..]).len(), 1);
/// # Ok::<(), epistat_core::InputError>(())
/// ```
pub struct DateCol<'a> {
    repr: Days<'a>,
}

/// The column of a [`DateCol`] and its epoch.
enum Days<'a> {
    Unix(Col<'a, i64>),
    Unix32(Col<'a, i32>),
    Sas(Col<'a, i64>),
    Dates(Col<'a, NaiveDate>),
    Core(Col<'a, Day>),
}

/// The Unix day count of a chrono date.
fn unix_day_of(date: NaiveDate) -> i64 {
    i64::from(date.num_days_from_ce() - crate::UNIX_EPOCH_DAYS_FROM_CE)
}

/// A row of a date column whose day count is outside the range of [`Day`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct OutOfRange;

impl<'a> DateCol<'a> {
    /// Days since 1970-01-01, as registers, Arrow's `Date32` and polars hold
    /// them: `i64` or `i32` values, with or without nulls.
    #[must_use]
    pub fn unix_days(days: impl UnixDays<'a>) -> Self {
        days.into_date_col()
    }

    /// Days since 1960-01-01, as SAS holds them. Each is read as the Unix day
    /// 3653 days earlier.
    #[must_use]
    pub fn sas_days(days: impl Into<Col<'a, i64>>) -> Self {
        Self {
            repr: Days::Sas(days.into()),
        }
    }

    /// chrono dates, with or without nulls.
    #[must_use]
    pub fn dates(dates: impl Into<Col<'a, NaiveDate>>) -> Self {
        Self {
            repr: Days::Dates(dates.into()),
        }
    }

    /// Core's days, which carry their epoch.
    #[must_use]
    pub fn days(days: impl Into<Col<'a, Day>>) -> Self {
        Self {
            repr: Days::Core(days.into()),
        }
    }

    /// The number of rows.
    #[must_use]
    pub fn len(&self) -> usize {
        match &self.repr {
            Days::Unix(col) | Days::Sas(col) => col.len(),
            Days::Unix32(col) => col.len(),
            Days::Dates(col) => col.len(),
            Days::Core(col) => col.len(),
        }
    }

    /// Whether the column has no rows.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The number of null rows.
    #[must_use]
    pub fn null_count(&self) -> usize {
        match &self.repr {
            Days::Unix(col) | Days::Sas(col) => col.null_count(),
            Days::Unix32(col) => col.null_count(),
            Days::Dates(col) => col.null_count(),
            Days::Core(col) => col.null_count(),
        }
    }

    /// The day of `row`, `None` for a null.
    pub(crate) fn day(&self, row: usize) -> Result<Option<Day>, OutOfRange> {
        let unix = match &self.repr {
            Days::Unix(col) => col.get(row),
            Days::Unix32(col) => col.get(row).map(i64::from),
            // A SAS day too small for the shift is out of range: i64::MIN
            // is refused by `Day::from_unix_days` like any other.
            Days::Sas(col) => col.get(row).map(|day| {
                day.checked_sub(epistat_core::day::SAS_OFFSET_DAYS)
                    .unwrap_or(i64::MIN)
            }),
            Days::Dates(col) => col.get(row).map(unix_day_of),
            Days::Core(col) => return Ok(col.get(row)),
        };
        unix.map(|days| Day::from_unix_days(days).ok_or(OutOfRange))
            .transpose()
    }
}

impl fmt::Debug for DateCol<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DateCol")
            .field("len", &self.len())
            .field("null_count", &self.null_count())
            .finish_non_exhaustive()
    }
}

/// The supertraits that keep [`UnixDays`] and [`LabelColumn`] to the
/// column types of this module.
mod sealed {
    pub trait Days {}
    pub trait Labels {}
}

/// Columns of day counts since 1970-01-01, for [`DateCol::unix_days`]: a
/// [`Col`], slice or vector of `i64` or `i32`, or of their `Option`s. The
/// trait is sealed: those are the types it has.
pub trait UnixDays<'a>: sealed::Days {
    /// The date column of these days.
    fn into_date_col(self) -> DateCol<'a>;
}

macro_rules! unix_days {
    ($variant:ident, $t:ty) => {
        impl sealed::Days for Col<'_, $t> {}
        impl sealed::Days for &[$t] {}
        impl sealed::Days for &Vec<$t> {}
        impl sealed::Days for &[Option<$t>] {}
        impl sealed::Days for &Vec<Option<$t>> {}
        impl<'a> UnixDays<'a> for Col<'a, $t> {
            fn into_date_col(self) -> DateCol<'a> {
                DateCol {
                    repr: Days::$variant(self),
                }
            }
        }
        impl<'a> UnixDays<'a> for &'a [$t] {
            fn into_date_col(self) -> DateCol<'a> {
                Col::new(self).into_date_col()
            }
        }
        impl<'a> UnixDays<'a> for &'a Vec<$t> {
            fn into_date_col(self) -> DateCol<'a> {
                Col::new(self).into_date_col()
            }
        }
        impl<'a> UnixDays<'a> for &'a [Option<$t>] {
            fn into_date_col(self) -> DateCol<'a> {
                Col::from_options(self).into_date_col()
            }
        }
        impl<'a> UnixDays<'a> for &'a Vec<Option<$t>> {
            fn into_date_col(self) -> DateCol<'a> {
                Col::from_options(self).into_date_col()
            }
        }
    };
}

unix_days!(Unix, i64);
unix_days!(Unix32, i32);

/// A column of labels as the caller holds it, for the categorical columns
/// of a view: a [`Col`], slice or vector of labels, or a slice or vector of
/// `Option`s of labels where some rows have none. The trait is sealed:
/// those are the types it has.
pub trait LabelColumn<'a>: sealed::Labels {
    /// The type of the labels.
    type Label: Label + 'a;
    /// The rows of the column.
    #[doc(hidden)]
    fn into_labels(self) -> Labels<'a, Self::Label>;
}

/// The rows of a label column, borrowed where the caller's form allows.
#[doc(hidden)]
pub struct Labels<'a, L: Clone> {
    repr: LabelRows<'a, L>,
}

enum LabelRows<'a, L: Clone> {
    Col(Col<'a, L>),
    Owned(Vec<L>),
    Options(Cow<'a, [Option<L>]>),
}

impl<L: Clone> Labels<'_, L> {
    pub(crate) fn len(&self) -> usize {
        match &self.repr {
            LabelRows::Col(col) => col.len(),
            LabelRows::Owned(values) => values.len(),
            LabelRows::Options(values) => values.len(),
        }
    }

    /// The label of `row`, `None` for a null.
    pub(crate) fn get(&self, row: usize) -> Option<L> {
        match &self.repr {
            LabelRows::Col(col) => col.is_valid(row).then(|| col.values()[row].clone()),
            LabelRows::Owned(values) => Some(values[row].clone()),
            LabelRows::Options(values) => values[row].clone(),
        }
    }
}

impl<'a, L: Label + 'a> sealed::Labels for Col<'a, L> {}

impl<'a, L: Label + 'a> LabelColumn<'a> for Col<'a, L> {
    type Label = L;
    fn into_labels(self) -> Labels<'a, L> {
        Labels {
            repr: LabelRows::Col(self),
        }
    }
}

impl<'a, L: Label + 'a> sealed::Labels for &'a [L] {}

impl<'a, L: Label + 'a> LabelColumn<'a> for &'a [L] {
    type Label = L;
    fn into_labels(self) -> Labels<'a, L> {
        Col::new(self).into_labels()
    }
}

impl<'a, L: Label + 'a> sealed::Labels for &'a Vec<L> {}

impl<'a, L: Label + 'a> LabelColumn<'a> for &'a Vec<L> {
    type Label = L;
    fn into_labels(self) -> Labels<'a, L> {
        Col::new(self).into_labels()
    }
}

impl<L: Label> sealed::Labels for Vec<L> {}

impl<'a, L: Label + 'a> LabelColumn<'a> for Vec<L> {
    type Label = L;
    fn into_labels(self) -> Labels<'a, L> {
        Labels {
            repr: LabelRows::Owned(self),
        }
    }
}

impl<'a, L: Label + 'a> sealed::Labels for &'a [Option<L>] {}

impl<'a, L: Label + 'a> LabelColumn<'a> for &'a [Option<L>] {
    type Label = L;
    fn into_labels(self) -> Labels<'a, L> {
        Labels {
            repr: LabelRows::Options(Cow::Borrowed(self)),
        }
    }
}

impl<'a, L: Label + 'a> sealed::Labels for &'a Vec<Option<L>> {}

impl<'a, L: Label + 'a> LabelColumn<'a> for &'a Vec<Option<L>> {
    type Label = L;
    fn into_labels(self) -> Labels<'a, L> {
        self.as_slice().into_labels()
    }
}

impl<L: Label> sealed::Labels for Vec<Option<L>> {}

impl<'a, L: Label + 'a> LabelColumn<'a> for Vec<Option<L>> {
    type Label = L;
    fn into_labels(self) -> Labels<'a, L> {
        Labels {
            repr: LabelRows::Options(Cow::Owned(self)),
        }
    }
}

/// A type of ids and category values: strings and integers.
///
/// A view codes its ids once, in the text order of the labels: the order of
/// `str::cmp` on each label's `Display`, for integers too, so the integer
/// ids 10 and 9 are in that order, as their text is. Ties between equally
/// good controls break in that order. A label's `Display` is its text in
/// messages and in the engine's records, so distinct labels must display
/// differently; a view refuses a column where two do not.
pub trait Label: Ord + Clone + fmt::Debug + fmt::Display + Send + Sync {}

impl Label for String {}
impl Label for &str {}
impl Label for Box<str> {}
impl Label for Arc<str> {}
impl Label for char {}
impl Label for u8 {}
impl Label for u16 {}
impl Label for u32 {}
impl Label for u64 {}
impl Label for u128 {}
impl Label for usize {}
impl Label for i8 {}
impl Label for i16 {}
impl Label for i32 {}
impl Label for i64 {}
impl Label for i128 {}
impl Label for isize {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_form_of_a_label_column_reads_its_labels_and_nulls() {
        let labels = ["a", "b", "c"];
        let options = [Some("a"), None, Some("c")];
        for col in [
            options[..].into_labels(),
            options.to_vec().into_labels(),
            (&options.to_vec()).into_labels(),
        ] {
            assert_eq!(col.len(), 3);
            assert_eq!((0..3).map(|row| col.get(row)).collect::<Vec<_>>(), options);
        }
        let validity = [0b101_u8];
        let col = Col::from_arrow(&labels, Some(&validity[..]), 0, 3).expect("a column");
        let col = col.into_labels();
        assert_eq!((0..3).map(|row| col.get(row)).collect::<Vec<_>>(), options);
        for col in [
            labels[..].into_labels(),
            labels.to_vec().into_labels(),
            (&labels.to_vec()).into_labels(),
        ] {
            assert_eq!(col.get(1), Some("b"));
        }
    }

    #[test]
    fn day_columns_name_their_epoch() {
        let leap = Day::civil(2024, 2, 29).expect("a date");
        let unix = [leap.unix_days()];
        let unix32 = [i32::try_from(leap.unix_days()).expect("fits")];
        let sas = [leap.sas_days()];
        let date = [NaiveDate::from_ymd_opt(2024, 2, 29).expect("a date")];
        let days = [leap];
        for col in [
            DateCol::unix_days(&unix[..]),
            DateCol::unix_days(&unix32[..]),
            DateCol::unix_days(&unix.to_vec()),
            DateCol::unix_days(Col::new(&unix32)),
            DateCol::sas_days(&sas[..]),
            DateCol::dates(&date[..]),
            DateCol::days(&days[..]),
        ] {
            assert_eq!(col.day(0), Ok(Some(leap)));
        }
        let nulls = [None, Some(leap.unix_days())];
        let nulls32 = [None, Some(unix32[0])];
        let sas_nulls = [None, Some(leap.sas_days())];
        let date_nulls = [None, Some(date[0])];
        for col in [
            DateCol::unix_days(&nulls[..]),
            DateCol::unix_days(&nulls32[..]),
            DateCol::sas_days(&sas_nulls[..]),
            DateCol::dates(&date_nulls[..]),
        ] {
            assert_eq!((col.day(0), col.day(1)), (Ok(None), Ok(Some(leap))));
            assert_eq!(col.null_count(), 1);
        }
        assert_eq!(DateCol::unix_days(&[i64::MAX][..]).day(0), Err(OutOfRange));
        assert_eq!(DateCol::sas_days(&[i64::MIN][..]).day(0), Err(OutOfRange));
    }
}
