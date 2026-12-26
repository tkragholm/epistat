//! A table from a slice of values, one row each.

use epistat_core::{Column, ColumnValue, Estimate, InputError, IntoColumn, Table};

/// A table built from a slice, a column at a time: each column is a function
/// of the row, and its values give it its kind, as
/// [`ColumnValue`] says.
///
/// ```
/// use epistat_frame::Rows;
///
/// let costs = [("a", 2, Some(1.5)), ("b", 1, None)];
/// let table = Rows::of(&costs)
///     .same("outcome", "total")
///     .col("arm", |row| row.0)
///     .count("children", |row| row.1)
///     .col("mean", |row| row.2)
///     .table()?;
/// assert_eq!(table.text("outcome")?.get(1), Some("total"));
/// assert_eq!(table.f64("mean")?.get(1), None);
/// # Ok::<(), epistat_core::InputError>(())
/// ```
#[derive(Debug, Clone)]
#[must_use]
pub struct Rows<'r, R> {
    rows: &'r [R],
    columns: Vec<(String, Column<'static>)>,
}

impl<'r, R> Rows<'r, R> {
    /// A table of `rows`, without columns yet.
    pub const fn of(rows: &'r [R]) -> Self {
        Self {
            rows,
            columns: Vec::new(),
        }
    }

    /// The column `name` of `value` of each row.
    pub fn col<V: ColumnValue>(self, name: impl Into<String>, value: impl Fn(&'r R) -> V) -> Self {
        let values: Vec<V> = self.rows.iter().map(value).collect();
        self.column(name, V::owned(values))
    }

    /// The column `name` of a number of things for each row, or of none where
    /// there is no number, as 64-bit integers.
    ///
    /// # Panics
    ///
    /// For a number over `i64::MAX`, more things than any memory holds.
    pub fn count<N: Into<Option<usize>>>(
        self,
        name: impl Into<String>,
        value: impl Fn(&'r R) -> N,
    ) -> Self {
        self.col(name, |row| {
            let count: Option<usize> = value(row).into();
            count.map(|count| i64::try_from(count).expect("a number of things in memory"))
        })
    }

    /// The columns `estimate`, `se`, `ci_low` and `ci_high` of an estimate for
    /// each row, null where there is none.
    ///
    /// ```
    /// use epistat_core::{Estimate, Interval, Level};
    /// use epistat_frame::Rows;
    ///
    /// let interval = Interval::new(Some(0.1), Some(0.5), Level::P95);
    /// let found = Estimate::point(0.3).with_interval(Some(interval));
    /// let table = Rows::of(&[Some(found), None])
    ///     .estimate(|row| *row)
    ///     .table()?;
    /// assert_eq!(table.f64("estimate")?.get(0), Some(0.3));
    /// assert_eq!(table.f64("ci_high")?.get(0), Some(0.5));
    /// assert_eq!(table.f64("ci_high")?.get(1), None);
    /// # Ok::<(), epistat_core::InputError>(())
    /// ```
    pub fn estimate<E: Into<Option<Estimate>>>(self, value: impl Fn(&'r R) -> E) -> Self {
        let found: Vec<Option<Estimate>> = self.rows.iter().map(|row| value(row).into()).collect();
        let column = |read: fn(&Estimate) -> Option<f64>| -> Column<'static> {
            let values = found.iter().map(|found| found.as_ref().and_then(read));
            Option::<f64>::owned(values.collect())
        };
        let columns = [
            column(|found| Some(found.estimate)),
            column(|found| found.se),
            column(Estimate::lower),
            column(Estimate::upper),
        ];
        let names = ["estimate", "se", "ci_low", "ci_high"];
        names
            .into_iter()
            .zip(columns)
            .fold(self, |rows, (name, column)| rows.column(name, column))
    }

    /// As [`col`](Self::col), for a value that may fail.
    ///
    /// # Errors
    ///
    /// The first failure.
    pub fn try_col<V: ColumnValue, E>(
        self,
        name: impl Into<String>,
        value: impl Fn(&'r R) -> Result<V, E>,
    ) -> Result<Self, E> {
        let values: Vec<V> = self.rows.iter().map(value).collect::<Result<_, E>>()?;
        Ok(self.column(name, V::owned(values)))
    }

    /// The column `name` with `value` on every row.
    pub fn same<V: ColumnValue + Clone>(self, name: impl Into<String>, value: V) -> Self {
        let values = vec![value; self.rows.len()];
        self.column(name, V::owned(values))
    }

    /// The column `name` as it is, one value for each row.
    pub fn column(mut self, name: impl Into<String>, column: impl IntoColumn<'static>) -> Self {
        self.columns.push((name.into(), column.into_column()));
        self
    }

    /// The table.
    ///
    /// # Errors
    ///
    /// [`InputError::DuplicateColumn`] for two columns of one name, and
    /// [`InputError::Length`] for one that is not as long as the others.
    pub fn table(self) -> Result<Table<'static>, InputError> {
        Table::new(self.columns)
    }
}
