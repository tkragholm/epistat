//! Joins, grouping, sorting and files on epistat's [`Table`](epistat_core::Table).

mod agg;
mod arrays;
mod canon;
mod error;
mod files;
mod gather;
mod groups;
mod ints;
mod join;
mod join_map;
mod keys;
mod ops;
mod parallel;

use epistat_core::{BoolCol, Column, Table};

pub use agg::{Agg, Interpolation};
pub use error::{Error, Result};
pub use files::parquet::{ParquetFile, ROW_GROUP_ROWS, ReadSpec, read_parquet, write_parquet};
pub use groups::{Groups, Members};
pub use join::Join;
pub use ops::SortKey;

/// The operators on a table.
pub trait Frame {
    /// The rows where `mask` is true.
    fn filter(&self, mask: &BoolCol<'_>) -> Result<Table<'static>>;
    /// The rows at `rows`, in that order.
    fn take(&self, rows: &[u32]) -> Result<Table<'static>>;
    /// The table sorted by `keys`, stably.
    fn sort(&self, keys: &[SortKey]) -> Result<Table<'static>>;
    /// This table with the columns of `right`.
    fn join(&self, right: &Table<'_>, spec: &Join) -> Result<Table<'static>>;
    /// The groups of the rows.
    fn groups<S: AsRef<str>>(&self, by: &[S]) -> Result<Groups>;
    /// The first row of each distinct key.
    fn unique<S: AsRef<str>>(&self, by: &[S]) -> Result<Table<'static>>;
    /// One row per group: its key, and each aggregate of a column under a
    /// name.
    fn group_by<S: AsRef<str>>(
        &self,
        by: &[S],
        aggs: &[(&str, &str, Agg)],
    ) -> Result<Table<'static>>;
}

impl Frame for Table<'_> {
    fn filter(&self, mask: &BoolCol<'_>) -> Result<Table<'static>> {
        ops::filter(self, mask)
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
    fn group_by<S: AsRef<str>>(
        &self,
        by: &[S],
        aggs: &[(&str, &str, Agg)],
    ) -> Result<Table<'static>> {
        let groups = ops::groups(self, by)?;
        let members = groups.members();
        let picks = gather::Picks::of(groups.first);
        let mut columns: Vec<(&str, Column<'static>)> = Vec::new();
        for name in by {
            let name = name.as_ref();
            columns.push((
                name,
                arrays::picked(name, arrays::column(self, name)?, &picks)?,
            ));
        }
        for &(name, input, agg) in aggs {
            columns.push((name, agg::aggregate(agg, input, self.get(input), &members)?));
        }
        Ok(Table::new(columns)?)
    }
}
