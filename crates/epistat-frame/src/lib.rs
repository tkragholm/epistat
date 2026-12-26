//! Joins, grouping, sorting, expressions and files on epistat's
//! [`Table`], so that the table a file gives is the
//! table a method reads.
//!
//! ```
//! use epistat_core::Table;
//! use epistat_frame::{Agg, Frame, Join, SortKey, col, len};
//!
//! let people = Table::builder()
//!     .col("id", vec!["a", "b", "c"])
//!     .col("born", vec![1980, 1991, 1975])
//!     .build()?;
//! let visits = Table::builder()
//!     .col("id", vec!["b", "a", "b"])
//!     .col("cost", vec![100.0, 250.0, 40.0])
//!     .build()?;
//!
//! let costs = visits.group_by(&["id"], &[col("cost").agg(Agg::Sum), len().alias("visits")])?;
//! let table = people
//!     .join(&costs, &Join::lookup(&["id"]))?
//!     .with_columns(&[col("visits").fill_null(0)])?
//!     .sort(&[SortKey::desc("cost").nulls_last()])?;
//! assert_eq!(table.text("id")?, &["a", "b", "c"].into());
//! assert_eq!(table.u32("visits")?.values(), [1, 2, 0]);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! - [`Frame`] holds the operators on a table, and [`expr`] the expressions
//!   some of them take.
//! - [`read_parquet`] and [`write_parquet`] read and write files, and
//!   [`ParquetFile`] a file a part at a time.
//! - [`Columns`] reads columns as the kinds a program works in, and counts
//!   what does not convert.
//! - [`Rows`] makes a table of a slice of values, and [`stack`] and
//!   [`stack_union`] one table of several.
//! - A [`Domain`] is a list of ids that several tables share, each holding a
//!   number for an id.
//!
//! The kernels are Arrow's, on the memory of the columns: a column that an
//! operator leaves as it is is shared and not copied. The operators run on
//! the rayon pool they are called in. The rows, their order and every bit of
//! the values are the same at any number of threads, and a sum is exact, so
//! that it does not depend on the order of the rows.

mod agg;
mod arrays;
mod canon;
mod columns;
mod convert;
mod domain;
mod error;
pub mod expr;
pub mod files;
mod gather;
mod groups;
mod ints;
mod join;
mod join_map;
mod keys;
mod ops;
mod parallel;
mod rows;
mod stack;
#[cfg(test)]
mod tests;

pub use epistat_arrow::Error as ArrowError;
pub use epistat_core::{
    BoolCol, Col, Column, ColumnKind, ColumnValue, Concept, Day, FactorCol, InputError, IntoColumn,
    Table, TextCol,
};

pub use agg::{Agg, Interpolation};
pub use columns::{Columns, Loss, Losses};
pub use convert::float_text;
pub use domain::{Domain, DomainBuilder, Subset};
pub use error::{Error, Result};
pub use expr::{Expr, Literal, col, least, len, lit, null, when};
pub use files::csv::{csv, write_csv};
pub use files::parquet::{ParquetFile, ROW_GROUP_ROWS, ReadSpec, read_parquet, write_parquet};
pub use groups::{Groups, Members};
pub use join::Join;
pub use ops::SortKey;
pub use rows::Rows;
pub use stack::{stack, stack_union};

/// The operators on a table. Each gives a table of its own that shares the
/// memory of every column it does not change.
///
/// A table has at most `u32::MAX` rows.
pub trait Frame {
    /// The rows where `mask` is true, a null counting as false.
    ///
    /// # Errors
    ///
    /// [`InputError::Length`](epistat_core::InputError::Length) for a mask of
    /// another length than the table.
    fn filter(&self, mask: &BoolCol<'_>) -> Result<Table<'static>>;

    /// The rows where `condition` is true, a null counting as false.
    ///
    /// # Errors
    ///
    /// As [`evaluate`](Self::evaluate), and for a condition that is no truth
    /// value.
    fn filter_by(&self, condition: &Expr) -> Result<Table<'static>>;

    /// The rows at `rows`, in that order.
    ///
    /// # Errors
    ///
    /// [`InputError::NotBelow`](epistat_core::InputError::NotBelow) for a row
    /// the table does not have.
    fn take(&self, rows: &[u32]) -> Result<Table<'static>>;

    /// The table sorted by `keys`, the first before the next; rows with equal
    /// keys keep their order. In a float -0.0 equals 0.0, and NaN is greater
    /// than every other value.
    ///
    /// # Errors
    ///
    /// For a column the table does not have.
    fn sort(&self, keys: &[SortKey]) -> Result<Table<'static>>;

    /// This table with the columns of `right`, as `spec` matches the rows.
    ///
    /// # Errors
    ///
    /// [`Error::NotUnique`] for a key that repeats where `spec` says it does
    /// not, and for key columns of kinds that do not compare.
    fn join(&self, right: &Table<'_>, spec: &Join) -> Result<Table<'static>>;

    /// The groups of the rows by the columns `by`. A null is a key of its own,
    /// -0.0 equals 0.0 and NaN equals NaN.
    ///
    /// # Errors
    ///
    /// For no columns, or a column the table does not have.
    fn groups<S: AsRef<str>>(&self, by: &[S]) -> Result<Groups>;

    /// The first row of each distinct key of the columns `by`, in order.
    ///
    /// # Errors
    ///
    /// As [`groups`](Self::groups).
    fn unique<S: AsRef<str>>(&self, by: &[S]) -> Result<Table<'static>>;

    /// One row for each distinct key of the columns `by`, in order of first
    /// appearance: the key, and each expression of the rows of the group,
    /// which are read in their order.
    ///
    /// # Errors
    ///
    /// As [`groups`](Self::groups) and [`evaluate`](Self::evaluate), and for
    /// an expression that is not made of aggregates and constants alone.
    fn group_by<S: AsRef<str>>(&self, by: &[S], values: &[Expr]) -> Result<Table<'static>>;

    /// `expr` on every row.
    ///
    /// # Errors
    ///
    /// For a column the table does not have, kinds an operation is not
    /// defined for, and an integer its kind does not hold.
    fn evaluate(&self, expr: &Expr) -> Result<Column<'static>>;

    /// The table with a column for each expression, in place of the column of
    /// its name when there is one. Every expression reads this table, and not
    /// what another makes.
    ///
    /// # Errors
    ///
    /// As [`evaluate`](Self::evaluate).
    fn with_columns(&self, exprs: &[Expr]) -> Result<Table<'static>>;

    /// A table of a column for each expression. When every expression is made
    /// of aggregates and constants alone the table has one row.
    ///
    /// # Errors
    ///
    /// As [`evaluate`](Self::evaluate), and for two columns of one name.
    fn select_columns(&self, exprs: &[Expr]) -> Result<Table<'static>>;
}

impl Frame for Table<'_> {
    fn filter(&self, mask: &BoolCol<'_>) -> Result<Table<'static>> {
        ops::filter(self, mask)
    }

    fn filter_by(&self, condition: &Expr) -> Result<Table<'static>> {
        match expr::evaluate(self, condition, false)? {
            Column::Bool(mask) => ops::filter(self, &mask),
            other => Err(Error::Undefined(format!(
                "a condition is of kind bool, not {}",
                other.kind()
            ))),
        }
    }

    fn take(&self, rows: &[u32]) -> Result<Table<'static>> {
        ops::take(self, rows)
    }

    fn sort(&self, keys: &[SortKey]) -> Result<Table<'static>> {
        ops::sort(self, keys)
    }

    fn join(&self, right: &Table<'_>, spec: &Join) -> Result<Table<'static>> {
        join::join(self, right, spec)
    }

    fn groups<S: AsRef<str>>(&self, by: &[S]) -> Result<Groups> {
        ops::groups(self, by)
    }

    fn unique<S: AsRef<str>>(&self, by: &[S]) -> Result<Table<'static>> {
        ops::unique(self, by)
    }

    fn group_by<S: AsRef<str>>(&self, by: &[S], values: &[Expr]) -> Result<Table<'static>> {
        ops::group_by(self, by, values)
    }

    fn evaluate(&self, expr: &Expr) -> Result<Column<'static>> {
        expr::evaluate(self, expr, false)
    }

    fn with_columns(&self, exprs: &[Expr]) -> Result<Table<'static>> {
        ops::with_columns(self, exprs)
    }

    fn select_columns(&self, exprs: &[Expr]) -> Result<Table<'static>> {
        ops::select_columns(self, exprs)
    }
}
