//! Reading a table's column for a role, one reader per kind of role.
//!
//! An estimator's specification names the column of each role, and reads
//! it here, so a role gets the same check and the same message in every
//! crate:
//!
//! | reader | role | accepts | gives |
//! |---|---|---|---|
//! | [`Role::numeric`] | time, outcome, offset, a covariate | `F64`, integers exact as `f64` | `Col<f64>`, finite |
//! | [`Role::binary`] | treatment, a binary outcome | `Bool`, integers or `F64` that are 0 or 1 | `Col<bool>` |
//! | [`Role::binary_f64`] | a binary outcome a model reads as a number | as `binary` | `Col<f64>` of 0 and 1 |
//! | [`Role::event`] | event status, competing causes | `Bool`, whole numbers from 0 | [`Events`]: 0 censored, 1 to k the cause |
//! | [`Role::code`] | cluster, stratum, id, group, unit | integers, whole `F64`, text, factor, `Bool` | [`Coded`], by a [`CodeOrder`] |
//! | [`Role::date`] | entry, exit, birth | `Date` only | `Col<i64>`, days since 1970-01-01 |
//! | [`Weights::read`] | case weights | as `numeric`, with the kind named | [`WeightColumn`] |
//!
//! Every reader refuses a missing column with the columns present
//! ([`InputError::NoColumn`]), a column of another kind with the kind found
//! ([`InputError::ColumnKind`]), and a null with the first null row
//! ([`InputError::Missing`]). A role whose documentation gives a null a
//! meaning, such as did's never-treated cohort, reads with
//! [`Role::keep_nulls`], and its column keeps its validity. A value the role
//! refuses is [`InputError::InColumn`], with the column's name around the
//! check's own error.
//!
//! A column is copied only when its type differs from what the role gives:
//! an `F64` column read as numeric, a `Bool` column of bytes read as binary,
//! a `u32` event column and a Unix `i64` date column are borrowed.
//!
//! ```
//! use epistat_core::role::{Role, Weights};
//! use epistat_core::{CodeOrder, Table};
//!
//! let time = [5.0, 8.0, 2.5];
//! let status = [1_i32, 0, 2];
//! let family = ["b", "a", "b"];
//! let ipw = [1.0, 2.5, 1.5];
//! let data = Table::builder()
//!     .col("time", &time)
//!     .col("status", &status)
//!     .col("family", &family)
//!     .col("ipw", &ipw)
//!     .build()?;
//!
//! let t = Role::new("time", "time").numeric(&data)?;
//! assert!(t.is_borrowed());
//! let events = Role::new("event", "status").event(&data)?;
//! assert_eq!(events.causes(), 2);
//! let clusters = Role::new("cluster", "family").code(&data, CodeOrder::Natural)?;
//! assert_eq!(clusters.codes().values(), [1, 0, 1]);
//! let w = Weights::sampling("ipw").read(&data)?;
//! assert_eq!(w.case_weights().total(), 5.0);
//!
//! let error = Role::new("time", "tme").numeric(&data).unwrap_err();
//! assert_eq!(
//!     error.to_string(),
//!     "time: the table has no column \"tme\"; its columns are time, status, family, ipw"
//! );
//! # Ok::<(), epistat_core::InputError>(())
//! ```

use std::collections::HashMap;

use crate::check::InputError;
use crate::codes::{self, CodeOrder, Coded, Labels};
use crate::col::Col;
use crate::column::{Column, ColumnKind, FactorCol, TextCol};
use crate::table::Table;
use crate::weights::{CaseWeights, WeightKind};

/// The largest integer every smaller one of which an `f64` holds exactly,
/// $2^{53}$.
const EXACT_F64: u64 = 1 << 53;

/// What a role does with a null row.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Nulls {
    /// A null is an error naming its row.
    #[default]
    Error,
    /// The column keeps its nulls, and the role's documentation says what
    /// they mean.
    Keep,
}

/// A role and the column a specification names for it.
///
/// `role` is the role's name as the specification's documentation writes
/// it, such as `"time"` or `"cluster"`; errors name it with the column.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Role<'n> {
    name: &'static str,
    column: &'n str,
    nulls: Nulls,
}

impl<'n> Role<'n> {
    /// The role `role` read from the column `column`; a null is refused.
    #[must_use]
    pub const fn new(role: &'static str, column: &'n str) -> Self {
        Self {
            name: role,
            column,
            nulls: Nulls::Error,
        }
    }

    /// The same role, keeping its column's nulls. For a role whose
    /// documentation says what a null means.
    #[must_use]
    pub const fn keep_nulls(self) -> Self {
        Self {
            nulls: Nulls::Keep,
            ..self
        }
    }

    /// The role's name.
    #[must_use]
    pub const fn role(&self) -> &'static str {
        self.name
    }

    /// The column's name.
    #[must_use]
    pub const fn column_name(&self) -> &'n str {
        self.column
    }

    /// What the role does with a null.
    #[must_use]
    pub const fn nulls(&self) -> Nulls {
        self.nulls
    }

    /// The role's column, with its nulls checked.
    ///
    /// # Errors
    ///
    /// [`InputError::NoColumn`] when the table has no such column, and
    /// [`InputError::Missing`] at its first null unless the role keeps
    /// nulls.
    pub fn column<'t, 'a>(&self, table: &'t Table<'a>) -> Result<&'t Column<'a>, InputError> {
        let column = table.column(self.name, self.column)?;
        if self.nulls == Nulls::Error
            && let Some(row) = column.first_null()
        {
            return Err(InputError::Missing {
                role: self.name,
                name: self.column.to_owned(),
                row,
            });
        }
        Ok(column)
    }

    fn wrong_kind(&self, found: ColumnKind, expected: &'static str) -> InputError {
        InputError::ColumnKind {
            role: self.name,
            name: self.column.to_owned(),
            found,
            expected,
        }
    }

    fn in_column(&self, error: InputError) -> InputError {
        InputError::InColumn {
            name: self.column.to_owned(),
            error: Box::new(error),
        }
    }

    fn domain(&self, value: f64, domain: &'static str, row: usize) -> InputError {
        self.in_column(InputError::Domain {
            what: self.name,
            value,
            domain,
            row: Some(row),
        })
    }

    /// A numeric role: an `F64` column as it is, an integer column
    /// converted exactly.
    ///
    /// # Errors
    ///
    /// Those of [`column`](Self::column); [`InputError::ColumnKind`] for a
    /// column that is not a number; and, inside
    /// [`InputError::InColumn`], [`InputError::NotFinite`] for NaN or an
    /// infinity and [`InputError::Domain`] for a 64-bit integer beyond
    /// $2^{53}$ in size, which an `f64` does not hold exactly.
    pub fn numeric<'a>(&self, table: &Table<'a>) -> Result<Col<'a, f64>, InputError> {
        const EXPECTED: &str = "numbers: f64 or an integer column";
        match self.column(table)? {
            Column::F64(col) => {
                if let Some(row) = col.find_valid(|value| !value.is_finite()) {
                    return Err(self.in_column(InputError::NotFinite {
                        what: self.name,
                        row,
                        column: None,
                    }));
                }
                Ok(col.clone())
            }
            Column::I32(col) => Ok(col.map_valid(f64::from)),
            Column::U32(col) => Ok(col.map_valid(f64::from)),
            Column::I64(col) => self.exact(col, |value| {
                (value.unsigned_abs() <= EXACT_F64).then_some(value as f64)
            }),
            Column::U64(col) => {
                self.exact(col, |value| (value <= EXACT_F64).then_some(value as f64))
            }
            other => Err(self.wrong_kind(other.kind(), EXPECTED)),
        }
    }

    fn exact<'a, T: Copy + Into<i128>>(
        &self,
        col: &Col<'a, T>,
        convert: impl Fn(T) -> Option<f64>,
    ) -> Result<Col<'a, f64>, InputError> {
        col.try_convert(|row, value| {
            convert(value).ok_or_else(|| {
                self.domain(
                    value.into() as f64,
                    "integers of at most 2^53 in size, exact as f64",
                    row,
                )
            })
        })
    }

    /// A binary role: a `Bool` column, or an integer or `F64` column whose
    /// values are 0 and 1.
    ///
    /// # Errors
    ///
    /// Those of [`column`](Self::column); [`InputError::ColumnKind`] for
    /// text, a factor or a date; and [`InputError::Domain`], inside
    /// [`InputError::InColumn`], for a value other than 0 or 1.
    #[expect(clippy::float_cmp, reason = "a binary value is exactly 0 or 1")]
    pub fn binary<'a>(&self, table: &Table<'a>) -> Result<Col<'a, bool>, InputError> {
        const EXPECTED: &str = "bool, or integers or f64 that are 0 or 1";
        let flag = |row: usize, value: f64| {
            if value == 0.0 {
                Ok(false)
            } else if value == 1.0 {
                Ok(true)
            } else {
                Err(self.domain(value, "0 or 1", row))
            }
        };
        match self.column(table)? {
            Column::Bool(col) => Ok(col.to_col()),
            Column::F64(col) => col.try_convert(flag),
            Column::I32(col) => col.try_convert(|row, value| flag(row, f64::from(value))),
            Column::U32(col) => col.try_convert(|row, value| flag(row, f64::from(value))),
            Column::I64(col) => col.try_convert(|row, value| flag(row, saturating_f64(value))),
            Column::U64(col) => {
                col.try_convert(|row, value| flag(row, saturating_f64(value.min(EXACT_F64))))
            }
            other => Err(self.wrong_kind(other.kind(), EXPECTED)),
        }
    }

    /// A binary role read as the numbers 0 and 1: an `F64` column of 0 and
    /// 1 is borrowed, any other column [`binary`](Self::binary) reads is
    /// converted.
    ///
    /// # Errors
    ///
    /// As [`binary`](Self::binary).
    #[expect(clippy::float_cmp, reason = "a binary value is exactly 0 or 1")]
    pub fn binary_f64<'a>(&self, table: &Table<'a>) -> Result<Col<'a, f64>, InputError> {
        if let Column::F64(col) = self.column(table)? {
            if let Some(row) = col.find_valid(|value| value != 0.0 && value != 1.0) {
                return Err(self.domain(col.values()[row], "0 or 1", row));
            }
            return Ok(col.clone());
        }
        Ok(self
            .binary(table)?
            .map_valid(|flag| f64::from(u8::from(flag))))
    }

    /// An event role: 0 for censored and 1 to k for the cause, from whole
    /// numbers in an integer or `F64` column, or `true` for an event from a
    /// `Bool` column. A `u32` column is borrowed.
    ///
    /// # Errors
    ///
    /// Those of [`column`](Self::column); [`InputError::ColumnKind`] for
    /// text, a factor or a date; and [`InputError::Domain`], inside
    /// [`InputError::InColumn`], for a negative or fractional value or one
    /// above `u32::MAX`.
    pub fn event<'a>(&self, table: &Table<'a>) -> Result<Events<'a>, InputError> {
        const EXPECTED: &str = "bool, or whole numbers from 0";
        const DOMAIN: &str = "0 for censored, or a cause from 1";
        let status = match self.column(table)? {
            Column::Bool(col) => col.to_col().map_valid(u32::from),
            Column::U32(col) => col.clone(),
            Column::I32(col) => col.try_convert(|row, value| {
                u32::try_from(value).map_err(|_| self.domain(f64::from(value), DOMAIN, row))
            })?,
            Column::I64(col) => col.try_convert(|row, value| {
                u32::try_from(value).map_err(|_| self.domain(saturating_f64(value), DOMAIN, row))
            })?,
            Column::U64(col) => col.try_convert(|row, value| {
                u32::try_from(value)
                    .map_err(|_| self.domain(saturating_f64(value.min(EXACT_F64)), DOMAIN, row))
            })?,
            Column::F64(col) => col.try_convert(|row, value| {
                whole_u32(value).ok_or_else(|| self.domain(value, DOMAIN, row))
            })?,
            other => return Err(self.wrong_kind(other.kind(), EXPECTED)),
        };
        let causes = status.iter().flatten().max().unwrap_or(0);
        Ok(Events { status, causes })
    }

    /// A date role: a `Date` column, as days since 1970-01-01. A column of
    /// `i64` Unix days is borrowed; SAS days and `Date32` are converted.
    ///
    /// # Errors
    ///
    /// Those of [`column`](Self::column), and [`InputError::ColumnKind`] for
    /// any column that is not a date, so that the epoch is always named
    /// where the table is built.
    pub fn date<'a>(&self, table: &Table<'a>) -> Result<Col<'a, i64>, InputError> {
        match self.column(table)? {
            Column::Date(col) => Ok(col.unix_days()),
            other => {
                Err(self.wrong_kind(other.kind(), "a date column, made by unix_days or sas_days"))
            }
        }
    }

    /// A code role: the column's labels as dense `u32` codes, numbered in
    /// `order` (see [`CodeOrder`]). Integer, whole `F64`, text, factor and
    /// `Bool` columns are read; a bool column is two labels, `false` before
    /// `true` in natural and text order. A factor's unused levels get no
    /// code, so the number of codes is the number of labels present.
    ///
    /// # Errors
    ///
    /// Those of [`column`](Self::column); [`InputError::ColumnKind`] for a
    /// date column; [`InputError::Domain`], inside
    /// [`InputError::InColumn`], for an `F64` that is not a whole number of
    /// at most $2^{53}$ in size; and [`InputError::TooLarge`] for more labels
    /// than `u32` codes number.
    pub fn code<'a>(&self, table: &Table<'a>, order: CodeOrder) -> Result<Coded<'a>, InputError> {
        const EXPECTED: &str = "integers, whole f64, text, a factor or bool";
        let column = self.column(table)?;
        let integers = |col: &Col<'a, i64>| -> Result<Coded<'a>, InputError> {
            let (codes, labels) = self.code_rows(col, order, |&label| label.to_string())?;
            Ok(Coded::new(codes, Labels::Integers(labels)))
        };
        match column {
            Column::U32(col) => {
                if let Some(coded) = borrowed_codes(col, order) {
                    return Ok(coded);
                }
                integers(&col.map_valid(i64::from))
            }
            Column::I32(col) => integers(&col.map_valid(i64::from)),
            Column::I64(col) => integers(col),
            Column::U64(col) => {
                let (codes, labels) = self.code_rows(col, order, |&label| label.to_string())?;
                Ok(Coded::new(codes, Labels::Unsigned(labels)))
            }
            Column::F64(col) => {
                let whole = col.try_convert(|row, value| {
                    whole_i64(value).ok_or_else(|| {
                        self.domain(value, "whole numbers of at most 2^53 in size", row)
                    })
                })?;
                integers(&whole)
            }
            Column::Text(col) => self.code_text(col, order),
            Column::Factor(col) => self.code_factor(col, order),
            Column::Bool(col) => {
                // false sorts before true, as text "false" before "true".
                let (codes, labels) = self.code_rows(&col.to_col(), order, |&label| label)?;
                Ok(Coded::new(codes, Labels::Bool(labels)))
            }
            other => Err(self.wrong_kind(other.kind(), EXPECTED)),
        }
    }

    fn code_rows<'a, K, T>(
        &self,
        col: &Col<'a, K>,
        order: CodeOrder,
        text_key: impl Fn(&K) -> T,
    ) -> Result<(Col<'a, u32>, Vec<K>), InputError>
    where
        K: Copy + Ord + core::hash::Hash,
        T: Ord,
    {
        let values = col.values();
        let (codes, labels) = codes::code_by(
            self.name,
            col.len(),
            |row| col.is_valid(row),
            |row| values[row],
            order,
            text_key,
        )?;
        Ok((with_validity_of(codes, col), labels))
    }

    fn code_text<'a>(&self, col: &TextCol<'a>, order: CodeOrder) -> Result<Coded<'a>, InputError> {
        // Text order is byte order for text, so Text and Natural agree.
        let order = if order == CodeOrder::Text {
            CodeOrder::Natural
        } else {
            order
        };
        let (codes, labels) = codes::code_by(
            self.name,
            col.len(),
            |row| col.is_valid(row),
            |row| col.raw_bytes(row),
            order,
            |label| *label,
        )?;
        let labels = labels
            .into_iter()
            .map(|label| String::from_utf8_lossy(label).into_owned())
            .collect();
        Ok(Coded::new(
            Col::owned_with(codes, col.validity_parts().clone()),
            Labels::Text(labels),
        ))
    }

    fn code_factor<'a>(
        &self,
        col: &FactorCol<'a>,
        order: CodeOrder,
    ) -> Result<Coded<'a>, InputError> {
        let levels = col.levels();
        let codes = col.codes();
        let k = levels.len();
        // The levels in use, in the order asked for.
        let mut used = vec![false; k];
        let mut first_seen = Vec::new();
        for code in codes.iter().flatten() {
            let level = &mut used[code as usize];
            if !*level {
                *level = true;
                first_seen.push(code as usize);
            }
        }
        let mut kept: Vec<usize> = match order {
            CodeOrder::Natural | CodeOrder::Text => (0..k).filter(|&level| used[level]).collect(),
            CodeOrder::FirstSeen => first_seen,
        };
        if order == CodeOrder::Text {
            kept.sort_by(|&a, &b| levels.raw_bytes(a).cmp(levels.raw_bytes(b)));
        }
        let labels = Labels::Text(
            kept.iter()
                .map(|&level| String::from_utf8_lossy(levels.raw_bytes(level)).into_owned())
                .collect(),
        );
        let identity = kept.len() == k && kept.iter().enumerate().all(|(at, &level)| at == level);
        if identity && codes.null_count() == 0 {
            return Ok(Coded::new(codes, labels));
        }
        codes::check_count(self.name, kept.len())?;
        let mut new_code = vec![0_u32; k];
        for (code, &level) in kept.iter().enumerate() {
            new_code[level] = u32::try_from(code).unwrap_or(u32::MAX);
        }
        Ok(Coded::new(
            codes.map_valid(|code| new_code[code as usize]),
            labels,
        ))
    }
}

/// One code for each combination of values that the rows of `columns` have,
/// such as the stratum of a matching on several variables. The codes are
/// numbered from 0 in the order the combinations are first seen, and without
/// columns every row has code 0. Under [`Nulls::Keep`] a row with a null in
/// any of the columns has none.
///
/// ```
/// use epistat_core::Table;
/// use epistat_core::role::{Nulls, joint_codes};
///
/// let table = Table::builder()
///     .col("sex", &["f", "m", "f", "f"][..])
///     .col("year", &[1990, 1990, 1991, 1990][..])
///     .build()?;
/// let strata = joint_codes("strata", &["sex", "year"], &table, Nulls::Error)?;
/// assert_eq!(strata, [Some(0), Some(1), Some(2), Some(0)]);
/// # Ok::<(), epistat_core::InputError>(())
/// ```
///
/// # Errors
///
/// Those of [`Role::code`] of the role `role` for each column.
pub fn joint_codes(
    role: &'static str,
    columns: &[impl AsRef<str>],
    table: &Table<'_>,
    nulls: Nulls,
) -> Result<Vec<Option<u32>>, InputError> {
    let mut joint = vec![Some(0_u32); table.n_rows()];
    for column in columns {
        let role = Role {
            nulls,
            ..Role::new(role, column.as_ref())
        };
        let coded = role.code(table, CodeOrder::FirstSeen)?;
        let mut pairs: HashMap<(u32, u32), u32> = HashMap::new();
        for (joint, code) in joint.iter_mut().zip(coded.codes().iter()) {
            let next = codes::check_count(role.name, pairs.len())?;
            *joint = joint
                .zip(code)
                .map(|pair| *pairs.entry(pair).or_insert(next));
        }
    }
    Ok(joint)
}

/// The codes of a `u32` column with no null that already holds `0..k` in
/// `order`, borrowed.
fn borrowed_codes<'a>(col: &Col<'a, u32>, order: CodeOrder) -> Option<Coded<'a>> {
    if col.null_count() > 0 {
        return None;
    }
    let values = col.values();
    let k = match order {
        CodeOrder::Natural | CodeOrder::Text => {
            let k = values.iter().max().map_or(0, |&max| max as usize + 1);
            if k > values.len() {
                return None;
            }
            let mut seen = vec![false; k];
            for &value in values {
                seen[value as usize] = true;
            }
            // Ten or more codes sort differently as text: 10 before 2.
            if !seen.iter().all(|&s| s) || (order == CodeOrder::Text && k > 10) {
                return None;
            }
            k
        }
        CodeOrder::FirstSeen => {
            let mut next = 0_u64;
            for &value in values {
                match u64::from(value).cmp(&next) {
                    core::cmp::Ordering::Less => {}
                    core::cmp::Ordering::Equal => next += 1,
                    core::cmp::Ordering::Greater => return None,
                }
            }
            usize::try_from(next).ok()?
        }
    };
    let labels = (0..k)
        .map(|code| i64::try_from(code).ok())
        .collect::<Option<_>>()?;
    Some(Coded::new(col.clone(), Labels::Integers(labels)))
}

/// Codes with the validity of the column they were made from.
fn with_validity_of<'a, T>(codes: Vec<u32>, col: &Col<'a, T>) -> Col<'a, u32> {
    Col::owned_with(codes, col.validity_parts().clone())
}

/// `value` as `f64`, exact for values of at most $2^{53}$ in size, as the
/// value an error reports.
fn saturating_f64<T: Into<i128>>(value: T) -> f64 {
    value.into() as f64
}

/// A whole `f64` from 0 to `u32::MAX` as `u32`.
fn whole_u32(value: f64) -> Option<u32> {
    if value.fract() == 0.0 && (0.0..=f64::from(u32::MAX)).contains(&value) {
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "a whole number checked to lie in the range of u32"
        )]
        let whole = value as u32;
        Some(whole)
    } else {
        None
    }
}

/// A whole `f64` of at most $2^{53}$ in size as `i64`.
fn whole_i64(value: f64) -> Option<i64> {
    let limit = EXACT_F64 as f64;
    if value.fract() == 0.0 && (-limit..=limit).contains(&value) {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "a whole number checked to lie within 2^53 in size"
        )]
        let whole = value as i64;
        Some(whole)
    } else {
        None
    }
}

/// An event column: each row's status, 0 for censored and 1 to k for the
/// cause, from [`Role::event`].
#[derive(Clone, Debug)]
pub struct Events<'a> {
    status: Col<'a, u32>,
    causes: u32,
}

impl<'a> Events<'a> {
    /// Each row's status, with the column's nulls.
    #[must_use]
    pub const fn status(&self) -> &Col<'a, u32> {
        &self.status
    }

    /// The largest cause present, 0 when every row is censored.
    #[must_use]
    pub const fn causes(&self) -> u32 {
        self.causes
    }

    /// The status column, consuming the events.
    #[must_use]
    pub fn into_status(self) -> Col<'a, u32> {
        self.status
    }
}

/// The weights role: a column of case weights and what they mean.
///
/// There is no default kind. A specification takes `Weights` from its
/// caller, who names the kind with the column, and reads it with
/// [`read`](Self::read).
///
/// ```
/// use epistat_core::role::Weights;
/// use epistat_core::{Table, WeightKind};
///
/// let n = [2_i32, 1, 3];
/// let data = Table::builder().col("n", &n).build()?;
/// let weights = Weights::frequency("n").read(&data)?;
/// assert_eq!(weights.kind(), WeightKind::Frequency);
/// assert_eq!(weights.case_weights().total(), 6.0);
/// # Ok::<(), epistat_core::InputError>(())
/// ```
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub struct Weights {
    column: String,
    kind: WeightKind,
}

impl Weights {
    /// Prior weights from the column `column`: the precision of each row,
    /// R's `weights` argument to `glm`.
    #[must_use]
    pub fn prior(column: impl Into<String>) -> Self {
        Self::of_kind(column, WeightKind::Prior)
    }

    /// Frequency weights from the column `column`: the number of times each
    /// row occurs, a whole number.
    #[must_use]
    pub fn frequency(column: impl Into<String>) -> Self {
        Self::of_kind(column, WeightKind::Frequency)
    }

    /// Sampling weights from the column `column`: the inverse probability
    /// that each row was sampled, as inverse probability weights are.
    #[must_use]
    pub fn sampling(column: impl Into<String>) -> Self {
        Self::of_kind(column, WeightKind::Sampling)
    }

    /// Weights of the kind `kind` from the column `column`.
    #[must_use]
    pub fn of_kind(column: impl Into<String>, kind: WeightKind) -> Self {
        Self {
            column: column.into(),
            kind,
        }
    }

    /// The column's name.
    #[must_use]
    pub fn column(&self) -> &str {
        &self.column
    }

    /// The kind of the weights.
    #[must_use]
    pub const fn kind(&self) -> WeightKind {
        self.kind
    }

    /// The weights, read as a numeric role named `"weights"` and checked as
    /// [`CaseWeights`] of the kind.
    ///
    /// # Errors
    ///
    /// Those of [`Role::numeric`], and the errors of
    /// [`CaseWeights::of_kind`] inside [`InputError::InColumn`].
    pub fn read<'a>(&self, table: &Table<'a>) -> Result<WeightColumn<'a>, InputError> {
        let role = Role::new("weights", &self.column);
        let values = role.numeric(table)?;
        CaseWeights::of_kind(values.values(), self.kind).map_err(|error| role.in_column(error))?;
        Ok(WeightColumn {
            values,
            kind: self.kind,
        })
    }
}

/// A checked column of case weights read from a table, from
/// [`Weights::read`].
#[derive(Clone, Debug)]
pub struct WeightColumn<'a> {
    values: Col<'a, f64>,
    kind: WeightKind,
}

impl<'a> WeightColumn<'a> {
    /// The weights, one per row.
    #[must_use]
    pub fn values(&self) -> &[f64] {
        self.values.values()
    }

    /// The kind of the weights.
    #[must_use]
    pub const fn kind(&self) -> WeightKind {
        self.kind
    }

    /// The weights as [`CaseWeights`], which they were checked to be when
    /// read.
    ///
    /// # Panics
    ///
    /// Never: the weights were checked as these when read.
    #[must_use]
    pub fn case_weights(&self) -> CaseWeights<'_> {
        CaseWeights::of_kind(self.values.values(), self.kind)
            .unwrap_or_else(|error| unreachable!("weights checked when read: {error}"))
    }

    /// The column, consuming the weights.
    #[must_use]
    pub fn into_col(self) -> Col<'a, f64> {
        self.values
    }
}
