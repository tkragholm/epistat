//! Named columns of one length, the row data every estimator reads.
//!
//! A [`Table`] holds [`Column`]s by name. It borrows the caller's buffers,
//! so building one copies nothing, and a clone or a table with one more
//! column copies no column. An estimator's specification names the column of
//! each role, and the readers of [`crate::role`] read it with the same checks
//! and messages in every crate.
//!
//! A table that borrows nothing is a `Table<'static>`: it is kept in a struct,
//! sent to another thread and cloned at the cost of a reference count per
//! column. [`Table::into_static`] makes one of any table.
//!
//! ```
//! use epistat_core::{Day, Table};
//!
//! let time = vec![5.0, 8.0, 2.5];
//! let status = [1, 0, 1];
//! let entry = [19_000_i64, 19_100, 19_200];
//! let data = Table::builder()
//!     .col("time", &time)
//!     .col("status", &status)
//!     .col("sex", &["F", "M", "F"])
//!     .col("index", ["2022-01-12".parse::<Day>()?; 3])
//!     .unix_days("entry", &entry)
//!     .build()?;
//! assert_eq!(data.n_rows(), 3);
//! assert_eq!(data.names().collect::<Vec<_>>(), ["time", "status", "sex", "index", "entry"]);
//! assert_eq!(data.f64("time")?.values(), [5.0, 8.0, 2.5]);
//!
//! // A counterfactual: everyone treated, the other columns still borrowed.
//! let treated = data.with_column("treated", vec![true; 3])?;
//! assert_eq!(treated.n_columns(), 6);
//! # Ok::<(), epistat_core::InputError>(())
//! ```

use core::fmt;
use std::sync::{Arc, OnceLock};

use crate::check::InputError;
use crate::col::Col;
use crate::column::{BoolCol, Column, DateCol, FactorCol, IntoColumn, TextCol};

/// The column `$name` of `$table` as the variant `$pattern`, or an error
/// naming the reader `$role`.
macro_rules! read {
    ($table:expr, $name:expr, $role:literal, $expected:literal, $pattern:pat => $col:ident) => {
        match $table.column($role, $name)? {
            $pattern => Ok($col),
            other => Err(InputError::ColumnKind {
                role: $role,
                name: $name.to_owned(),
                found: other.kind(),
                expected: $expected,
            }),
        }
    };
}

/// Named columns of one length.
///
/// Column names are distinct and kept in the order given. A clone shares
/// every column's buffers.
///
/// Two tables are equal when they have the same columns, by name and by
/// value as [`Column`] says, in the same order.
#[derive(Clone, PartialEq)]
pub struct Table<'a> {
    columns: Vec<(Arc<str>, Held<'a>)>,
    n_rows: usize,
}

/// A column of a table, or the rows of one that are copied when it is read.
#[derive(Clone)]
enum Held<'a> {
    Column(Column<'a>),
    Rows(Arc<LaterRows<'a>>),
}

/// The rows `rows` of `source`, and the column they make once it is read.
struct LaterRows<'a> {
    source: Column<'a>,
    rows: Arc<[usize]>,
    /// Free of any borrow, so that a table of a longer borrow is also one of
    /// a shorter.
    column: OnceLock<Column<'static>>,
}

impl<'a> Held<'a> {
    fn column(&self) -> &Column<'a> {
        match self {
            Self::Column(column) => column,
            Self::Rows(later) => later
                .column
                .get_or_init(|| later.source.take(&later.rows).into_static()),
        }
    }

    fn into_column(self) -> Column<'a> {
        match self {
            Self::Column(column) => column,
            Self::Rows(_) => self.column().clone(),
        }
    }
}

impl PartialEq for Held<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.column() == other.column()
    }
}

impl<'a> Table<'a> {
    /// A builder that takes the columns one by one.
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
        let columns = columns
            .into_iter()
            .map(|(name, column)| (name, Held::Column(column)))
            .collect();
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
        self.columns
            .iter()
            .map(|(name, held)| (&**name, held.column()))
    }

    /// The column `name`, `None` when the table has none.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&Column<'a>> {
        self.columns
            .iter()
            .find(|(own, _)| &**own == name)
            .map(|(_, held)| held.column())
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
        self.names().any(|own| own == name)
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
        column: impl IntoColumn<'a>,
    ) -> Result<Self, InputError> {
        let name = name.into();
        let column = column.into_column();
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
        columns.push((name, Held::Column(column)));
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
        column: impl IntoColumn<'a>,
    ) -> Result<Self, InputError> {
        let column = column.into_column();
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
        columns[at].1 = Held::Column(column);
        Ok(Self {
            columns,
            n_rows: self.n_rows,
        })
    }

    /// The table with `column` as `name`: in the place of the column of that
    /// name, or last when there is none. Other columns are not copied.
    ///
    /// ```
    /// use epistat_core::Table;
    ///
    /// let data = Table::builder().col("id", &[1, 2]).col("x", &[0.5, 1.5]).build()?;
    /// let data = data.put("id", &[3, 4])?.put("y", &[true, false])?;
    /// assert_eq!(data.names().collect::<Vec<_>>(), ["id", "x", "y"]);
    /// assert_eq!(data.i32("id")?.values(), [3, 4]);
    /// # Ok::<(), epistat_core::InputError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`InputError::ColumnLength`] when `column` has another number of rows.
    pub fn put(
        &self,
        name: impl Into<Arc<str>>,
        column: impl IntoColumn<'a>,
    ) -> Result<Self, InputError> {
        let name = name.into();
        if self.contains(&name) {
            self.with_replaced(&name, column)
        } else {
            self.with_column(name, column)
        }
    }

    /// A table of the columns `names`, in that order. Nothing is copied.
    ///
    /// ```
    /// use epistat_core::Table;
    ///
    /// let data = Table::builder().col("a", &[1]).col("b", &[2]).col("c", &[3]).build()?;
    /// assert_eq!(data.project(&["c", "a"])?.names().collect::<Vec<_>>(), ["c", "a"]);
    /// # Ok::<(), epistat_core::InputError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`InputError::NoColumn`] for a name the table lacks, and
    /// [`InputError::DuplicateColumn`] for one given twice.
    pub fn project<S: AsRef<str>>(&self, names: &[S]) -> Result<Self, InputError> {
        let columns = names
            .iter()
            .map(|name| {
                let name = name.as_ref();
                let column = self.column("projected column", name)?;
                Ok((Arc::from(name), column.clone()))
            })
            .collect::<Result<Vec<(Arc<str>, Column<'a>)>, InputError>>()?;
        Self::new(columns)
    }

    /// The table with its column `from` named `to`, in its place.
    ///
    /// # Errors
    ///
    /// [`InputError::NoColumn`] when there is no column `from`, and
    /// [`InputError::DuplicateColumn`] when another column is named `to`.
    pub fn renamed(&self, from: &str, to: impl Into<Arc<str>>) -> Result<Self, InputError> {
        self.column("renamed column", from)?;
        let to = to.into();
        Self::new(self.columns.iter().map(|(name, held)| {
            let name = if &**name == from { &to } else { name };
            (Arc::clone(name), held.column().clone())
        }))
    }

    /// The same table free of any borrow: borrowed columns are copied, owned
    /// and shared columns kept.
    ///
    /// ```
    /// use epistat_core::Table;
    ///
    /// fn read() -> Result<Table<'static>, epistat_core::InputError> {
    ///     let age = vec![61.0, 54.0];
    ///     Ok(Table::builder().col("age", &age).build()?.into_static())
    /// }
    /// let data = read()?;
    /// let rows = std::thread::spawn(move || data.n_rows()).join().unwrap();
    /// assert_eq!(rows, 2);
    /// # Ok::<(), epistat_core::InputError>(())
    /// ```
    #[must_use]
    pub fn into_static(self) -> Table<'static> {
        Table {
            columns: self
                .columns
                .into_iter()
                .map(|(name, held)| (name, Held::Column(held.into_column().into_static())))
                .collect(),
            n_rows: self.n_rows,
        }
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
    ///     .col("age", &age)
    ///     .col("sex", &sex)
    ///     .col("id", &[1, 2, 3])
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
        self.check_rows(rows)?;
        Ok(self.taken(rows.len(), |held| Held::Column(held.column().take(rows))))
    }

    /// As [`select`](Self::select), with the rows of a column copied the
    /// first time the column is read. A column that is never read takes no
    /// time and no memory. Until the table is dropped it keeps the columns it
    /// was made from.
    ///
    /// ```
    /// use epistat_core::Table;
    ///
    /// let data = Table::builder().col("age", &[40.0, 61.0]).col("id", &[1, 2]).build()?;
    /// let kept = data.select_when_read(&[1])?;
    /// assert_eq!(kept.f64("age")?.values(), [61.0]);
    /// assert_eq!(kept, data.select(&[1])?);
    /// # Ok::<(), epistat_core::InputError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// As [`select`](Self::select).
    pub fn select_when_read(&self, rows: &[usize]) -> Result<Self, InputError> {
        self.check_rows(rows)?;
        let shared: Arc<[usize]> = rows.into();
        Ok(self.taken(rows.len(), |held| {
            Held::Rows(Arc::new(LaterRows {
                source: held.column().clone(),
                rows: Arc::clone(&shared),
                column: OnceLock::new(),
            }))
        }))
    }

    fn check_rows(&self, rows: &[usize]) -> Result<(), InputError> {
        if let Some(position) = rows.iter().position(|&row| row >= self.n_rows) {
            return Err(InputError::Domain {
                what: "selected row",
                value: rows[position] as f64,
                domain: "the rows of the table",
                row: Some(position),
            });
        }
        Ok(())
    }

    /// A table of what `take` makes of each column, of `n_rows` rows.
    fn taken(&self, n_rows: usize, take: impl Fn(&Held<'a>) -> Held<'a>) -> Self {
        Self {
            columns: self
                .columns
                .iter()
                .map(|(name, held)| (Arc::clone(name), take(held)))
                .collect(),
            n_rows: if self.columns.is_empty() { 0 } else { n_rows },
        }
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

    /// The `f64` column `name`.
    ///
    /// ```
    /// use epistat_core::Table;
    ///
    /// let data = Table::builder().col("age", &[40.0, 61.0]).col("id", &[1, 2]).build()?;
    /// assert_eq!(data.f64("age")?.values(), [40.0, 61.0]);
    /// assert_eq!(
    ///     data.f64("id").unwrap_err().to_string(),
    ///     "table.f64: column \"id\" is i32, and table.f64 reads an f64 column"
    /// );
    /// # Ok::<(), epistat_core::InputError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`InputError::NoColumn`] when the table has no such column, and
    /// [`InputError::ColumnKind`] for a column of another kind. A reader
    /// converts nothing; an estimator's role does.
    pub fn f64(&self, name: &str) -> Result<&Col<'a, f64>, InputError> {
        read!(self, name, "table.f64", "an f64 column", Column::F64(col) => col)
    }

    /// The `i32` column `name`.
    ///
    /// # Errors
    ///
    /// As [`f64`](Self::f64).
    pub fn i32(&self, name: &str) -> Result<&Col<'a, i32>, InputError> {
        read!(self, name, "table.i32", "an i32 column", Column::I32(col) => col)
    }

    /// The `i64` column `name`.
    ///
    /// # Errors
    ///
    /// As [`f64`](Self::f64).
    pub fn i64(&self, name: &str) -> Result<&Col<'a, i64>, InputError> {
        read!(self, name, "table.i64", "an i64 column", Column::I64(col) => col)
    }

    /// The `u32` column `name`.
    ///
    /// # Errors
    ///
    /// As [`f64`](Self::f64).
    pub fn u32(&self, name: &str) -> Result<&Col<'a, u32>, InputError> {
        read!(self, name, "table.u32", "a u32 column", Column::U32(col) => col)
    }

    /// The `u64` column `name`.
    ///
    /// # Errors
    ///
    /// As [`f64`](Self::f64).
    pub fn u64(&self, name: &str) -> Result<&Col<'a, u64>, InputError> {
        read!(self, name, "table.u64", "a u64 column", Column::U64(col) => col)
    }

    /// The bool column `name`.
    ///
    /// # Errors
    ///
    /// As [`f64`](Self::f64).
    pub fn bool(&self, name: &str) -> Result<&BoolCol<'a>, InputError> {
        read!(self, name, "table.bool", "a bool column", Column::Bool(col) => col)
    }

    /// The text column `name`.
    ///
    /// # Errors
    ///
    /// As [`f64`](Self::f64).
    pub fn text(&self, name: &str) -> Result<&TextCol<'a>, InputError> {
        read!(self, name, "table.text", "a text column", Column::Text(col) => col)
    }

    /// The factor `name`.
    ///
    /// # Errors
    ///
    /// As [`f64`](Self::f64).
    pub fn factor(&self, name: &str) -> Result<&FactorCol<'a>, InputError> {
        read!(self, name, "table.factor", "a factor", Column::Factor(col) => col)
    }

    /// The date column `name`.
    ///
    /// # Errors
    ///
    /// As [`f64`](Self::f64).
    pub fn date(&self, name: &str) -> Result<&DateCol<'a>, InputError> {
        read!(self, name, "table.date", "a date column", Column::Date(col) => col)
    }

    /// The columns with their names, in order, consuming the table.
    pub fn into_columns(self) -> impl ExactSizeIterator<Item = (Arc<str>, Column<'a>)> {
        self.columns
            .into_iter()
            .map(|(name, held)| (name, held.into_column()))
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
        for (name, column) in self.iter() {
            map.entry(
                &name,
                &format_args!("{} ({} null)", column.kind(), column.null_count()),
            );
        }
        map.finish()?;
        write!(f, " with {} rows", self.n_rows)
    }
}

/// The shape, the column names and kinds, and the rows, as polars prints a
/// data frame: every row of a table of up to ten, else the first five and
/// the last five. A precision, as in `{:.3}`, applies to `f64` values.
///
/// ```
/// use epistat_core::Table;
///
/// let data = Table::builder()
///     .col("time", &[5.0, 8.25])
///     .col("sex", &[Some("F"), None])
///     .build()?;
/// assert_eq!(
///     data.to_string(),
///     "shape: (2, 2)\n\
///      ┌──────┬──────┐\n\
///      │ time ┆ sex  │\n\
///      │ ---  ┆ ---  │\n\
///      │ f64  ┆ text │\n\
///      ╞══════╪══════╡\n\
///      │ 5.0  ┆ F    │\n\
///      │ 8.25 ┆ null │\n\
///      └──────┴──────┘"
/// );
/// # Ok::<(), epistat_core::InputError>(())
/// ```
impl fmt::Display for Table<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        const ALL: usize = 10;
        const EDGE: usize = 5;
        writeln!(f, "shape: ({}, {})", self.n_rows, self.columns.len())?;
        let rows: Vec<Option<usize>> = if self.n_rows <= ALL {
            (0..self.n_rows).map(Some).collect()
        } else {
            (0..EDGE)
                .map(Some)
                .chain(core::iter::once(None))
                .chain((self.n_rows - EDGE..self.n_rows).map(Some))
                .collect()
        };
        let precision = f.precision();
        let cells: Vec<Vec<String>> = self
            .iter()
            .map(|(name, column)| {
                let mut cells = vec![
                    name.to_string(),
                    String::from("---"),
                    column.kind().to_string(),
                ];
                cells.extend(rows.iter().map(|row| {
                    row.map_or_else(|| String::from("…"), |row| cell(column, row, precision))
                }));
                cells
            })
            .collect();
        let widths: Vec<usize> = cells
            .iter()
            .map(|column| {
                column
                    .iter()
                    .map(|cell| cell.chars().count())
                    .max()
                    .unwrap_or(0)
            })
            .collect();
        let rule =
            |f: &mut fmt::Formatter<'_>, left: &str, fill: &str, middle: &str, right: &str| {
                f.write_str(left)?;
                for (i, width) in widths.iter().enumerate() {
                    if i > 0 {
                        f.write_str(middle)?;
                    }
                    f.write_str(&fill.repeat(width + 2))?;
                }
                f.write_str(right)
            };
        let line = |f: &mut fmt::Formatter<'_>, at: usize| {
            f.write_str("│")?;
            for (i, (column, width)) in cells.iter().zip(&widths).enumerate() {
                if i > 0 {
                    f.write_str("┆")?;
                }
                let text = &column[at];
                let pad = width - text.chars().count();
                write!(f, " {text}{} ", " ".repeat(pad))?;
            }
            f.write_str("│")
        };
        if self.columns.is_empty() {
            return f.write_str("(no columns)");
        }
        rule(f, "┌", "─", "┬", "┐\n")?;
        for at in 0..3 {
            line(f, at)?;
            f.write_str("\n")?;
        }
        rule(f, "╞", "═", "╪", "╡\n")?;
        for at in 3..3 + rows.len() {
            line(f, at)?;
            f.write_str("\n")?;
        }
        rule(f, "└", "─", "┴", "┘")
    }
}

/// The value of row `row` of `column` as text, `null` for a null; text
/// longer than 32 characters is cut.
fn cell(column: &Column<'_>, row: usize, precision: Option<usize>) -> String {
    const LONGEST: usize = 32;
    if !column.is_valid(row) {
        return String::from("null");
    }
    let text = match column {
        Column::F64(col) => {
            let value = col.values()[row];
            match precision {
                Some(digits) => format!("{value:.digits$}"),
                None => format!("{value:?}"),
            }
        }
        Column::I32(col) => col.values()[row].to_string(),
        Column::I64(col) => col.values()[row].to_string(),
        Column::U32(col) => col.values()[row].to_string(),
        Column::U64(col) => col.values()[row].to_string(),
        Column::Bool(col) => col.get(row).map_or_else(String::new, |b| b.to_string()),
        Column::Text(col) => col.get(row).unwrap_or_default().to_owned(),
        Column::Factor(col) => col.label(row).unwrap_or_default().to_owned(),
        Column::Date(col) => col.day(row).map_or_else(String::new, |day| day.to_string()),
    };
    if text.chars().count() > LONGEST {
        let mut cut: String = text.chars().take(LONGEST - 1).collect();
        cut.push('…');
        cut
    } else {
        text
    }
}

/// Builds a [`Table`] column by column; see [`Table::builder`].
///
/// [`col`](Self::col) takes a column's name and its values; raw day
/// counts name their epoch with [`unix_days`](Self::unix_days) or
/// [`sas_days`](Self::sas_days). The first column that cannot be made is
/// the error of [`build`](Self::build).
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

    /// A column of `values`: numbers, bools, text, [`Day`](crate::Day)s,
    /// any of these as `Option`s with `None` for a null, or a column already
    /// made, such as a [`FactorCol`]; see [`IntoColumn`]. Slices and
    /// borrowed vectors are borrowed, owned vectors moved in.
    pub fn col(self, name: impl Into<Arc<str>>, values: impl IntoColumn<'a>) -> Self {
        self.push(name, Ok(values.into_column()))
    }

    /// A date column of days since 1970-01-01.
    pub fn unix_days(self, name: impl Into<Arc<str>>, days: impl Into<Col<'a, i64>>) -> Self {
        self.push(name, DateCol::unix(days).map(Column::Date))
    }

    /// A date column of SAS dates, days since 1960-01-01.
    pub fn sas_days(self, name: impl Into<Arc<str>>, days: impl Into<Col<'a, i64>>) -> Self {
        self.push(name, DateCol::sas(days).map(Column::Date))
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::column::{DateCol, FactorCol, IntoColumn, TextCol};

    fn of(column: impl IntoColumn<'static>) -> Table<'static> {
        Table::builder().col("x", column).build().unwrap()
    }

    #[test]
    fn tables_are_equal_by_value_and_not_by_how_a_column_is_held() {
        let offsets = TextCol::from_arrow(&[1, 2, 2, 3], b"zac", None, 0).unwrap();
        assert_eq!(of(vec!["a", "", "c"]), of(offsets));
        // The null row holds no text either, and is still not the empty text.
        let nulls = || TextCol::from_options(&[Some("a"), None, Some("c")]);
        assert_ne!(of(vec!["a", "", "c"]), of(nulls()));
        assert_eq!(of(nulls()), of(nulls()));

        let bits = BoolCol::from_arrow(&[0b0000_0101], 0, None, 0, 3).unwrap();
        assert_eq!(of(vec![true, false, true]), of(bits));

        let unix = DateCol::unix(&[0, 1]).unwrap();
        assert_eq!(of(unix), of(DateCol::sas(&[3_653, 3_654]).unwrap()));
    }

    #[test]
    fn factors_are_equal_with_their_levels_in_one_order() {
        let low_first = || of(FactorCol::new(&[0, 1], ["low", "high"]).unwrap());
        let high_first = of(FactorCol::new(&[1, 0], ["high", "low"]).unwrap());
        assert_eq!(low_first(), low_first());
        assert_ne!(low_first(), high_first);
        assert_ne!(low_first(), of(vec!["low", "high"]));
    }

    #[test]
    fn tables_differ_by_name_order_kind_and_a_nan() {
        let table = |names: [&str; 2], values: [f64; 2]| {
            let columns = names.into_iter().zip(values);
            let columns = columns.map(|(name, value)| (name, vec![value].into_column()));
            Table::new(columns.collect::<Vec<_>>()).unwrap()
        };
        let ab = table(["a", "b"], [1.0, 2.0]);
        assert_eq!(ab, table(["a", "b"], [1.0, 2.0]));
        assert_ne!(ab, table(["b", "a"], [2.0, 1.0]));
        assert_ne!(ab, table(["a", "c"], [1.0, 2.0]));
        assert_ne!(of(vec![1.0]), of(vec![1_i64]));
        assert_ne!(of(vec![1.0]), of(vec![1.0, 1.0]));
        assert_ne!(of(vec![f64::NAN]), of(vec![f64::NAN]));
    }
}
