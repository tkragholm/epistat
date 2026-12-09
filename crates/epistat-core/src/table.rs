//! Named columns of one length, the row data every estimator reads.
//!
//! A [`Table`] holds [`Column`]s by name. It borrows the caller's buffers,
//! so building one copies nothing, and a clone or a table with one more
//! column copies no column. An estimator's specification names the column of
//! each role, and the readers of [`crate::role`] read it with the same checks
//! and messages in every crate.
//!
//! ```
//! use epistat_core::Table;
//!
//! let time = [5.0, 8.0, 2.5];
//! let status = [1_i32, 0, 1];
//! let sex = ["F", "M", "F"];
//! let entry = [19_000_i64, 19_100, 19_200];
//! let data = Table::builder()
//!     .f64("time", &time)
//!     .i32("status", &status)
//!     .text("sex", &sex)
//!     .unix_days("entry", &entry)
//!     .build()?;
//! assert_eq!(data.n_rows(), 3);
//! assert_eq!(data.names().collect::<Vec<_>>(), ["time", "status", "sex", "entry"]);
//!
//! // A counterfactual: everyone treated, the other columns still borrowed.
//! let treated = data.with_column("treated", vec![true; 3])?;
//! assert_eq!(treated.n_columns(), 5);
//! # Ok::<(), epistat_core::InputError>(())
//! ```

use core::fmt;
use std::sync::Arc;

use crate::check::InputError;
use crate::col::Col;
use crate::column::{BoolCol, Column, DateCol, FactorCol, TextCol};

/// Named columns of one length.
///
/// Column names are distinct and kept in the order given. A clone shares
/// every column's buffers.
#[derive(Clone)]
pub struct Table<'a> {
    columns: Vec<(Arc<str>, Column<'a>)>,
    n_rows: usize,
}

impl<'a> Table<'a> {
    /// A builder that takes the columns one by one.
    #[must_use]
    pub fn builder() -> TableBuilder<'a> {
        TableBuilder {
            columns: Vec::new(),
            error: None,
        }
    }

    /// A table of `columns`, in their order.
    ///
    /// # Errors
    ///
    /// [`InputError::DuplicateColumn`] for a name given twice, and
    /// [`InputError::ColumnLength`] for a column whose length differs from
    /// the first column's.
    pub fn new<N: Into<Arc<str>>>(
        columns: impl IntoIterator<Item = (N, Column<'a>)>,
    ) -> Result<Self, InputError> {
        let columns: Vec<(Arc<str>, Column<'a>)> = columns
            .into_iter()
            .map(|(name, column)| (name.into(), column))
            .collect();
        let n_rows = columns.first().map_or(0, |(_, column)| column.len());
        for (i, (name, column)) in columns.iter().enumerate() {
            if columns[..i].iter().any(|(earlier, _)| earlier == name) {
                return Err(InputError::DuplicateColumn {
                    name: name.to_string(),
                });
            }
            if column.len() != n_rows {
                return Err(InputError::ColumnLength {
                    name: name.to_string(),
                    expected: n_rows,
                    found: column.len(),
                });
            }
        }
        Ok(Self { columns, n_rows })
    }

    /// The number of rows; 0 for a table without columns.
    #[must_use]
    pub const fn n_rows(&self) -> usize {
        self.n_rows
    }

    /// The number of columns.
    #[must_use]
    pub fn n_columns(&self) -> usize {
        self.columns.len()
    }

    /// The column names, in order.
    pub fn names(&self) -> impl ExactSizeIterator<Item = &str> + '_ {
        self.columns.iter().map(|(name, _)| &**name)
    }

    /// The columns with their names, in order.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = (&str, &Column<'a>)> + '_ {
        self.columns.iter().map(|(name, column)| (&**name, column))
    }

    /// The column `name`, `None` when the table has none.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&Column<'a>> {
        self.columns
            .iter()
            .find(|(own, _)| &**own == name)
            .map(|(_, column)| column)
    }

    /// The column `name` that the role `role` reads.
    ///
    /// # Errors
    ///
    /// [`InputError::NoColumn`] when the table has no such column, with the
    /// names it has.
    pub fn column(&self, role: &'static str, name: &str) -> Result<&Column<'a>, InputError> {
        self.get(name).ok_or_else(|| InputError::NoColumn {
            role,
            name: name.to_owned(),
            present: self.names().map(str::to_owned).collect(),
        })
    }

    /// Whether the table has a column `name`.
    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        self.get(name).is_some()
    }

    /// This table with `column` added as `name`, last. The other columns are
    /// shared, not copied; an owned column, such as resample counts or a
    /// counterfactual treatment, is moved in.
    ///
    /// # Errors
    ///
    /// [`InputError::DuplicateColumn`] when the table has a column `name`,
    /// and [`InputError::ColumnLength`] when `column` has another number of
    /// rows.
    pub fn with_column(
        &self,
        name: impl Into<Arc<str>>,
        column: impl Into<Column<'a>>,
    ) -> Result<Self, InputError> {
        let name = name.into();
        let column = column.into();
        if self.contains(&name) {
            return Err(InputError::DuplicateColumn {
                name: name.to_string(),
            });
        }
        self.check_length(&name, &column)?;
        let n_rows = if self.columns.is_empty() {
            column.len()
        } else {
            self.n_rows
        };
        let mut columns = self.columns.clone();
        columns.push((name, column));
        Ok(Self { columns, n_rows })
    }

    /// This table with its column `name` replaced by `column`, in the same
    /// place: an intervention on one column, such as setting a treatment.
    ///
    /// # Errors
    ///
    /// [`InputError::NoColumn`] when the table has no column `name`, and
    /// [`InputError::ColumnLength`] when `column` has another number of rows.
    pub fn with_replaced(
        &self,
        name: &str,
        column: impl Into<Column<'a>>,
    ) -> Result<Self, InputError> {
        let column = column.into();
        let at = self
            .columns
            .iter()
            .position(|(own, _)| &**own == name)
            .ok_or_else(|| InputError::NoColumn {
                role: "replaced column",
                name: name.to_owned(),
                present: self.names().map(str::to_owned).collect(),
            })?;
        self.check_length(name, &column)?;
        let mut columns = self.columns.clone();
        columns[at].1 = column;
        Ok(Self {
            columns,
            n_rows: self.n_rows,
        })
    }

    /// The table without its column `name`; the same table when it has none.
    #[must_use]
    pub fn without(&self, name: &str) -> Self {
        let columns: Vec<_> = self
            .columns
            .iter()
            .filter(|(own, _)| &**own != name)
            .cloned()
            .collect();
        let n_rows = if columns.is_empty() { 0 } else { self.n_rows };
        Self { columns, n_rows }
    }

    /// The rows `rows` of every column, in the order given, as a table that
    /// owns them. Only the selected rows are copied; a factor's levels are
    /// shared. A row may be given more than once.
    ///
    /// With [`complete_rows`](Self::complete_rows), it leaves out the rows
    /// with a null, as [`Missing::DropRows`](crate::Missing::DropRows) asks:
    ///
    /// ```
    /// use epistat_core::Table;
    ///
    /// let age = [Some(40.0), None, Some(61.0)];
    /// let sex = [Some("F"), Some("M"), None];
    /// let data = Table::builder()
    ///     .f64("age", &age)
    ///     .text("sex", &sex)
    ///     .i32("id", &[1, 2, 3])
    ///     .build()?;
    /// let complete = data.complete_rows(&["age"])?;
    /// assert_eq!(complete, [0, 2]);
    /// let kept = data.select(&complete)?;
    /// assert_eq!(kept.n_rows(), 2);
    /// assert_eq!(data.complete_rows(&["age", "sex"])?, [0]);
    /// # Ok::<(), epistat_core::InputError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`InputError::Domain`] for a row that is not below
    /// [`n_rows`](Self::n_rows), with its position in `rows`.
    pub fn select(&self, rows: &[usize]) -> Result<Self, InputError> {
        if let Some(position) = rows.iter().position(|&row| row >= self.n_rows) {
            return Err(InputError::Domain {
                what: "selected row",
                value: rows[position] as f64,
                domain: "the rows of the table",
                row: Some(position),
            });
        }
        let columns = self
            .columns
            .iter()
            .map(|(name, column)| (Arc::clone(name), column.take(rows)))
            .collect();
        let n_rows = if self.columns.is_empty() { 0 } else { rows.len() };
        Ok(Self { columns, n_rows })
    }

    /// The rows at which every column of `names` has a value, in order.
    ///
    /// # Errors
    ///
    /// [`InputError::NoColumn`] for a name the table does not have.
    pub fn complete_rows(&self, names: &[&str]) -> Result<Vec<usize>, InputError> {
        let mut with_nulls = Vec::with_capacity(names.len());
        for name in names {
            let column = self.column("complete rows", name)?;
            if column.null_count() > 0 {
                with_nulls.push(column);
            }
        }
        Ok((0..self.n_rows)
            .filter(|&row| with_nulls.iter().all(|column| column.is_valid(row)))
            .collect())
    }

    /// The columns with their names, in order, consuming the table.
    pub fn into_columns(self) -> impl ExactSizeIterator<Item = (Arc<str>, Column<'a>)> {
        self.columns.into_iter()
    }

    fn check_length(&self, name: &str, column: &Column<'a>) -> Result<(), InputError> {
        if !self.columns.is_empty() && column.len() != self.n_rows {
            return Err(InputError::ColumnLength {
                name: name.to_owned(),
                expected: self.n_rows,
                found: column.len(),
            });
        }
        Ok(())
    }
}

impl fmt::Debug for Table<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut map = f.debug_map();
        for (name, column) in &self.columns {
            map.entry(&&**name, &format_args!("{} ({} null)", column.kind(), column.null_count()));
        }
        map.finish()?;
        write!(f, " with {} rows", self.n_rows)
    }
}

/// Builds a [`Table`] column by column; see [`Table::builder`].
///
/// Each method takes the column's name and its values, which it borrows.
/// The first column that cannot be made is the error of
/// [`build`](Self::build).
#[must_use = "a builder does nothing until it is built"]
pub struct TableBuilder<'a> {
    columns: Vec<(Arc<str>, Column<'a>)>,
    error: Option<InputError>,
}

impl<'a> TableBuilder<'a> {
    fn push(mut self, name: impl Into<Arc<str>>, column: Result<Column<'a>, InputError>) -> Self {
        if self.error.is_none() {
            match column {
                Ok(column) => self.columns.push((name.into(), column)),
                Err(error) => {
                    self.error = Some(InputError::InColumn {
                        name: name.into().to_string(),
                        error: Box::new(error),
                    });
                }
            }
        }
        self
    }

    /// A column of `f64`.
    pub fn f64(self, name: impl Into<Arc<str>>, values: impl Into<Col<'a, f64>>) -> Self {
        self.push(name, Ok(Column::F64(values.into())))
    }

    /// A column of `i32`.
    pub fn i32(self, name: impl Into<Arc<str>>, values: impl Into<Col<'a, i32>>) -> Self {
        self.push(name, Ok(Column::I32(values.into())))
    }

    /// A column of `i64`.
    pub fn i64(self, name: impl Into<Arc<str>>, values: impl Into<Col<'a, i64>>) -> Self {
        self.push(name, Ok(Column::I64(values.into())))
    }

    /// A column of `u32`.
    pub fn u32(self, name: impl Into<Arc<str>>, values: impl Into<Col<'a, u32>>) -> Self {
        self.push(name, Ok(Column::U32(values.into())))
    }

    /// A column of `u64`.
    pub fn u64(self, name: impl Into<Arc<str>>, values: impl Into<Col<'a, u64>>) -> Self {
        self.push(name, Ok(Column::U64(values.into())))
    }

    /// A column of booleans.
    pub fn bool(self, name: impl Into<Arc<str>>, values: impl Into<BoolCol<'a>>) -> Self {
        self.push(name, Ok(Column::Bool(values.into())))
    }

    /// A column of text.
    pub fn text(self, name: impl Into<Arc<str>>, values: impl Into<TextCol<'a>>) -> Self {
        self.push(name, Ok(Column::Text(values.into())))
    }

    /// A factor: codes into a list of levels, made by [`FactorCol::new`].
    pub fn factor(self, name: impl Into<Arc<str>>, factor: FactorCol<'a>) -> Self {
        self.push(name, Ok(Column::Factor(factor)))
    }

    /// A date column of days since 1970-01-01.
    pub fn unix_days(self, name: impl Into<Arc<str>>, days: impl Into<Col<'a, i64>>) -> Self {
        self.push(name, DateCol::unix(days).map(Column::Date))
    }

    /// A date column of SAS dates, days since 1960-01-01.
    pub fn sas_days(self, name: impl Into<Arc<str>>, days: impl Into<Col<'a, i64>>) -> Self {
        self.push(name, DateCol::sas(days).map(Column::Date))
    }

    /// A date column of [`Day`](crate::Day)s, borrowed as they are.
    pub fn days(self, name: impl Into<Arc<str>>, days: impl Into<Col<'a, crate::Day>>) -> Self {
        self.push(name, Ok(Column::Date(DateCol::of_days(days))))
    }

    /// A column of any kind.
    pub fn column(self, name: impl Into<Arc<str>>, column: impl Into<Column<'a>>) -> Self {
        self.push(name, Ok(column.into()))
    }

    /// The table.
    ///
    /// # Errors
    ///
    /// The first column that could not be made, as
    /// [`InputError::InColumn`]; then as [`Table::new`].
    pub fn build(self) -> Result<Table<'a>, InputError> {
        if let Some(error) = self.error {
            return Err(error);
        }
        Table::new(self.columns)
    }
}
