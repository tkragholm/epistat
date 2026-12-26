//! The columns of a table read as the kinds a program works in.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::{Mutex, PoisonError};

use arrow_array::cast::AsArray;
use arrow_array::{Array, ArrayRef, new_null_array};
use epistat_core::{BoolCol, Col, Column, ColumnKind, Table, TextCol};

use crate::arrays;
use crate::convert::{convert, data_type};
use crate::error::{Error, Result};

/// The columns of a table, each read as the kind that is asked for.
///
/// A column that is of that kind is handed over as it is, sharing its memory,
/// and another is converted by the rules of [`Expr::cast`](crate::Expr::cast).
/// What becomes of a value that does not convert is chosen when the columns
/// are made: [`Columns::strict`] makes it an error, and [`Columns::lenient`]
/// a null that is counted.
///
/// ```
/// use epistat_core::Table;
/// use epistat_frame::{Columns, Losses};
///
/// let table = Table::builder().col("age", vec!["41", "unknown", ""]).build()?;
/// assert!(Columns::strict("people", &table).i32("age").is_err());
///
/// let losses = Losses::new();
/// let ages = Columns::lenient("people", &table, &losses).i32("age")?;
/// assert_eq!(ages.iter().collect::<Vec<_>>(), [Some(41), None, None]);
/// let lost = losses.take();
/// assert_eq!(
///     lost[0].to_string(),
///     "people: 1 of 3 values of age (text) do not convert to i32 and are null",
/// );
/// # Ok::<(), epistat_frame::Error>(())
/// ```
#[derive(Debug, Clone, Copy)]
pub struct Columns<'t> {
    table: &'t Table<'t>,
    what: &'t str,
    losses: Option<&'t Losses>,
    absent_as_null: bool,
}

impl<'t> Columns<'t> {
    /// The columns of `table`, which an error calls `what`. A value that does
    /// not convert is an error.
    #[must_use]
    pub const fn strict(what: &'t str, table: &'t Table<'t>) -> Self {
        Self {
            table,
            what,
            losses: None,
            absent_as_null: false,
        }
    }

    /// The columns of `table`, called `what`. A value that does not convert
    /// is null, and is counted in `losses` unless it is text that is empty or
    /// white space alone, which stands for no value.
    #[must_use]
    pub const fn lenient(what: &'t str, table: &'t Table<'t>, losses: &'t Losses) -> Self {
        Self {
            table,
            what,
            losses: Some(losses),
            absent_as_null: false,
        }
    }

    /// The same columns, where one the table does not have is read as nulls
    /// and is no error, for a table whose columns differ from file to file.
    ///
    /// ```
    /// use epistat_core::Table;
    /// use epistat_frame::Columns;
    ///
    /// let table = Table::builder().col("age", vec![41, 7]).build()?;
    /// let columns = Columns::strict("people", &table);
    /// assert!(columns.f64("height").is_err());
    /// let heights = columns.absent_as_null().f64("height")?;
    /// assert_eq!(heights.iter().collect::<Vec<_>>(), [None, None]);
    /// # Ok::<(), epistat_frame::Error>(())
    /// ```
    #[must_use]
    pub const fn absent_as_null(mut self) -> Self {
        self.absent_as_null = true;
        self
    }

    /// Whether the table has a column `name`.
    #[must_use]
    pub fn has(&self, name: &str) -> bool {
        self.table.contains(name)
    }

    /// The columns, or `None` when the table has no column `name`.
    #[must_use]
    pub fn optional(&self, name: &str) -> Option<Self> {
        self.has(name).then_some(*self)
    }

    /// What `read` gives of the column `name`, or `None` when the table has
    /// none: `columns.if_present("age", Columns::i32)`.
    ///
    /// # Errors
    ///
    /// As `read`.
    pub fn if_present<T>(
        &self,
        name: &str,
        read: impl FnOnce(&Self, &str) -> Result<T>,
    ) -> Result<Option<T>> {
        self.has(name).then(|| read(self, name)).transpose()
    }

    /// The column `name` as the table holds it.
    ///
    /// # Errors
    ///
    /// [`Error::NoColumn`] when the table has no such column.
    pub fn column(&self, name: &str) -> Result<&'t Column<'t>> {
        self.table.get(name).ok_or_else(|| Error::NoColumn {
            what: self.what.to_owned(),
            name: name.to_owned(),
            present: self.table.names().map(str::to_owned).collect(),
        })
    }

    /// The column `name` as a column of kind `to`.
    ///
    /// # Errors
    ///
    /// [`Error::NoColumn`] when the table has no such column, unless it is
    /// read [as nulls](Self::absent_as_null), [`Error::Undefined`] when its
    /// kind does not convert to `to`, and
    /// [`Error::OutOfRange`] for a value that does not under
    /// [`Columns::strict`].
    pub fn read(&self, name: &str, to: ColumnKind) -> Result<Column<'t>> {
        if self.absent_as_null && !self.has(name) {
            let nulls = new_null_array(&data_type(to)?, self.table.n_rows());
            return Ok(epistat_arrow::column(name, nulls.as_ref())?);
        }
        let column = self.column(name)?;
        if column.kind() == to {
            return Ok(column.clone());
        }
        let undefined = || {
            Error::Undefined(format!(
                "{}: the column {name} is of kind {}, which does not convert to {to}",
                self.what,
                column.kind()
            ))
        };
        let array = arrays::labels(name, column)?;
        let made = convert(&array, &data_type(to)?).map_err(|error| match error {
            Error::Undefined(_) => undefined(),
            error => error,
        })?;
        let lost = made.logical_null_count() - array.logical_null_count();
        let of_values = |values: usize| Loss {
            table: self.what.to_owned(),
            column: name.to_owned(),
            from: column.kind(),
            to,
            values,
            of: array.len() - array.logical_null_count(),
        };
        match self.losses {
            None if lost > 0 => return Err(Error::OutOfRange(of_values(lost).counted())),
            None => {}
            Some(losses) if lost > 0 => {
                losses.add(of_values(lost.saturating_sub(blanks(&array))));
            }
            Some(losses) => losses.add(of_values(0)),
        }
        Ok(epistat_arrow::column(name, made.as_ref())?)
    }

    /// The column `name` as 32-bit integers.
    ///
    /// # Errors
    ///
    /// As [`read`](Self::read).
    pub fn i32(&self, name: &str) -> Result<Col<'t, i32>> {
        match self.read(name, ColumnKind::I32)? {
            Column::I32(col) => Ok(col),
            other => Err(unread(name, &other)),
        }
    }

    /// The column `name` as 64-bit integers.
    ///
    /// # Errors
    ///
    /// As [`read`](Self::read).
    pub fn i64(&self, name: &str) -> Result<Col<'t, i64>> {
        match self.read(name, ColumnKind::I64)? {
            Column::I64(col) => Ok(col),
            other => Err(unread(name, &other)),
        }
    }

    /// The column `name` as 32-bit integers without a sign.
    ///
    /// # Errors
    ///
    /// As [`read`](Self::read).
    pub fn u32(&self, name: &str) -> Result<Col<'t, u32>> {
        match self.read(name, ColumnKind::U32)? {
            Column::U32(col) => Ok(col),
            other => Err(unread(name, &other)),
        }
    }

    /// The column `name` as floats.
    ///
    /// # Errors
    ///
    /// As [`read`](Self::read).
    pub fn f64(&self, name: &str) -> Result<Col<'t, f64>> {
        match self.read(name, ColumnKind::F64)? {
            Column::F64(col) => Ok(col),
            other => Err(unread(name, &other)),
        }
    }

    /// The column `name` as truth values.
    ///
    /// # Errors
    ///
    /// As [`read`](Self::read).
    pub fn bool(&self, name: &str) -> Result<BoolCol<'t>> {
        match self.read(name, ColumnKind::Bool)? {
            Column::Bool(col) => Ok(col),
            other => Err(unread(name, &other)),
        }
    }

    /// The column `name` as text, a factor as its labels.
    ///
    /// # Errors
    ///
    /// As [`read`](Self::read).
    pub fn text(&self, name: &str) -> Result<TextCol<'t>> {
        match self.read(name, ColumnKind::Text)? {
            Column::Text(col) => Ok(col),
            other => Err(unread(name, &other)),
        }
    }

    /// The column `name` of dates, as the days since 1970-01-01.
    ///
    /// # Errors
    ///
    /// As [`read`](Self::read).
    pub fn days(&self, name: &str) -> Result<Col<'t, i32>> {
        let column = self.read(name, ColumnKind::Date)?;
        if let Column::Date(days) = &column
            && let Some(days) = days.raw_i32()
        {
            return Ok(days.clone());
        }
        // The days since another epoch, or in 64 bits.
        let array = arrays::array(name, &column)?;
        match epistat_arrow::column(name, array.as_ref())? {
            Column::Date(days) => days.raw_i32().cloned().ok_or_else(|| unread(name, &column)),
            other => Err(unread(name, &other)),
        }
    }
}

fn unread(name: &str, found: &Column<'_>) -> Error {
    Error::Undefined(format!("the column {name} was read as a {}", found.kind()))
}

/// How many values are text that is empty or white space alone.
fn blanks(array: &ArrayRef) -> usize {
    fn blank<'t>(text: impl Iterator<Item = Option<&'t str>>) -> usize {
        text.flatten().filter(|text| text.trim().is_empty()).count()
    }
    if let Some(text) = array.as_string_opt::<i32>() {
        blank(text.iter())
    } else if let Some(text) = array.as_string_opt::<i64>() {
        blank(text.iter())
    } else {
        array
            .as_string_view_opt()
            .map_or(0, |text| blank(text.iter()))
    }
}

/// The values of one column that [`Columns::lenient`] read as null.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Loss {
    /// The table, as its reader names it.
    pub table: String,
    /// The column.
    pub column: String,
    /// The kind the table holds.
    pub from: ColumnKind,
    /// The kind it was read as.
    pub to: ColumnKind,
    /// How many values did not convert.
    pub values: usize,
    /// How many values were read as that kind, in all the reads counted.
    pub of: usize,
}

impl Loss {
    fn counted(&self) -> String {
        let Self {
            table,
            column,
            from,
            to,
            values,
            of,
        } = self;
        format!("{table}: {values} of {of} values of {column} ({from}) do not convert to {to}")
    }
}

impl fmt::Display for Loss {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} and are null", self.counted())
    }
}

/// The table and column of a loss, and the names of the kinds it was between.
type LossKey = (String, String, &'static str, &'static str);

/// The values read as null, by table, column and kinds, counted from any
/// number of threads. A program that reads everywhere can keep one in a
/// `static`.
#[derive(Debug, Default)]
pub struct Losses(Mutex<BTreeMap<LossKey, Loss>>);

impl Losses {
    /// No losses.
    #[must_use]
    pub const fn new() -> Self {
        Self(Mutex::new(BTreeMap::new()))
    }

    /// Counts `loss`, also one of no values, so that [`Loss::of`] is the same
    /// for a table read whole and one read in parts.
    fn add(&self, loss: Loss) {
        let key = (
            loss.table.clone(),
            loss.column.clone(),
            loss.from.as_str(),
            loss.to.as_str(),
        );
        let mut all = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(held) = all.get_mut(&key) {
            held.values += loss.values;
            held.of += loss.of;
        } else {
            all.insert(key, loss);
        }
    }

    /// What was lost since the last call, in the order of table, column and
    /// kinds.
    #[must_use]
    pub fn take(&self) -> Vec<Loss> {
        let mut all = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        std::mem::take(&mut *all)
            .into_values()
            .filter(|loss| loss.values > 0)
            .collect()
    }
}
