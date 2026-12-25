//! Operators on the rows of a table: filter, take, sort, stack and distinct.

use std::cmp::Ordering;

use arrow_array::{Array, ArrayRef};
use arrow_buffer::BooleanBuffer;
use arrow_ord::ord::{DynComparator, make_comparator};
use arrow_row::{RowConverter, SortField};
use arrow_schema::SortOptions;
use arrow_select::filter::FilterBuilder;
use epistat_core::{BoolCol, Column, InputError, Table};
use rayon::prelude::*;

use crate::arrays;
use crate::canon::canonical;
use crate::error::{Error, Result, check_rows};
use crate::gather::{Picks, kept_rows};
use crate::groups::Groups;
use crate::parallel::{map_rows, morsels, split};

/// One key of a sort.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SortKey {
    column: String,
    descending: bool,
    nulls_last: bool,
}

impl SortKey {
    /// `column` from the least to the greatest value, nulls first.
    #[must_use]
    pub fn asc(column: impl Into<String>) -> Self {
        Self {
            column: column.into(),
            descending: false,
            nulls_last: false,
        }
    }

    /// `column` from the greatest to the least value, nulls first.
    #[must_use]
    pub fn desc(column: impl Into<String>) -> Self {
        Self {
            descending: true,
            ..Self::asc(column)
        }
    }

    /// The same key with the nulls after every value.
    #[must_use]
    pub fn nulls_last(mut self) -> Self {
        self.nulls_last = true;
        self
    }

    fn options(&self) -> SortOptions {
        SortOptions {
            descending: self.descending,
            nulls_first: !self.nulls_last,
        }
    }
}

/// The rows where `mask` is true.
pub(crate) fn filter(table: &Table<'_>, mask: &BoolCol<'_>) -> Result<Table<'static>> {
    let rows = table.n_rows();
    if mask.len() != rows {
        return Err(Error::Input(InputError::Length {
            what: "the mask of a filter",
            expected: rows,
            found: mask.len(),
        }));
    }
    let keep = truths(mask)?;
    let kept = keep.count_set_bits();
    if kept == rows {
        return Ok(table.clone().into_static());
    }
    if split(rows).is_some() {
        return pick(table, &Picks::of(kept_rows(&keep)));
    }
    let predicate = FilterBuilder::new(&arrow_array::BooleanArray::new(keep, None))
        .optimize()
        .build();
    arrays::each_column(table, rows, |name, column| {
        let array = predicate.filter(&arrays::array(name, column)?)?;
        arrays::restored(name, column, &array)
    })
}

/// Where a mask is true, a null counting as false.
pub(crate) fn truths(mask: &BoolCol<'_>) -> Result<BooleanBuffer> {
    use arrow_array::cast::AsArray;
    let array = arrays::array("the mask", &Column::Bool(mask.clone()))?;
    let array = array.as_boolean();
    Ok(match array.nulls() {
        Some(nulls) => array.values() & nulls.inner(),
        None => array.values().clone(),
    })
}

/// The picked rows of every column.
pub(crate) fn pick(table: &Table<'_>, picks: &Picks) -> Result<Table<'static>> {
    if picks.all_of(table.n_rows()) {
        return Ok(table.clone().into_static());
    }
    arrays::each_column(table, picks.len(), |name, column| {
        arrays::picked(name, column, picks)
    })
}

/// The rows at `rows`, in that order.
pub(crate) fn take(table: &Table<'_>, rows: &[u32]) -> Result<Table<'static>> {
    let limit = table.n_rows();
    if let Some(&bad) = rows.iter().find(|&&row| row as usize >= limit) {
        return Err(Error::Input(InputError::NotBelow {
            what: "a row to take",
            value: f64::from(bad),
            limit: limit as f64,
        }));
    }
    pick(table, &Picks::of(rows.to_vec()))
}

/// The table sorted by `keys`, stably.
pub(crate) fn sort(table: &Table<'_>, keys: &[SortKey]) -> Result<Table<'static>> {
    let rows = table.n_rows();
    let columns: Vec<ArrayRef> = keys
        .iter()
        .map(|key| {
            let column = arrays::column(table, &key.column)?;
            Ok(canonical(&arrays::key(&key.column, column)?))
        })
        .collect::<Result<_>>()?;
    if keys.is_empty() || in_order(&columns, keys, rows)? {
        return Ok(table.clone().into_static());
    }
    pick(table, &Picks::of(sorted_rows(&columns, keys, rows)?))
}

/// Whether no row sorts before the one above it. A table that is not sorted
/// tells it within its first rows, as a rule.
fn in_order(columns: &[ArrayRef], keys: &[SortKey], rows: usize) -> Result<bool> {
    let compare: Vec<DynComparator> = columns
        .iter()
        .zip(keys)
        .map(|(column, key)| make_comparator(column, column, key.options()))
        .collect::<Result<_, _>>()?;
    let ordered = |mut range: std::ops::Range<usize>| {
        range.all(|row| {
            let order = compare
                .iter()
                .map(|compare| compare(row, row + 1))
                .find(|order| order.is_ne());
            order != Some(Ordering::Greater)
        })
    };
    let pairs = rows.saturating_sub(1);
    Ok(match split(pairs) {
        Some(morsel) => ordered(0..morsel) && morsels(pairs, morsel).into_par_iter().all(ordered),
        None => ordered(0..pairs),
    })
}

/// The rows in sorted order, rows with equal keys in the order they are in.
///
/// Each row's keys are encoded as bytes that compare as the keys do. The first
/// eight, as a number, decide most comparisons without leaving the vector
/// that is sorted, and the rest decides the others. The row number is the
/// last key, so that every key is distinct and an unstable sort gives the
/// stable order.
fn sorted_rows(columns: &[ArrayRef], keys: &[SortKey], rows: usize) -> Result<Vec<u32>> {
    let fields = columns
        .iter()
        .zip(keys)
        .map(|(column, key)| SortField::new_with_options(column.data_type().clone(), key.options()))
        .collect();
    let converter = RowConverter::new(fields)?;
    let morsel = split(rows).unwrap_or(rows.max(1));
    let parts: Vec<_> = morsels(rows, morsel)
        .into_par_iter()
        .map(|range| {
            let slices: Vec<ArrayRef> = columns
                .iter()
                .map(|column| column.slice(range.start, range.len()))
                .collect();
            converter.convert_columns(&slices)
        })
        .collect::<Result<_, _>>()?;
    let encoded = |row: u32| parts[row as usize / morsel].row(row as usize % morsel);
    let mut order: Vec<(u64, u32)> = map_rows(rows, |row| {
        let row = u32::try_from(row).unwrap_or(u32::MAX);
        let bytes = encoded(row);
        let bytes = bytes.as_ref();
        let mut head = [0u8; 8];
        let held = bytes.len().min(8);
        head[..held].copy_from_slice(&bytes[..held]);
        (u64::from_be_bytes(head), row)
    });
    let compare = |a: &(u64, u32), b: &(u64, u32)| {
        a.0.cmp(&b.0)
            .then_with(|| encoded(a.1).cmp(&encoded(b.1)))
            .then(a.1.cmp(&b.1))
    };
    if split(rows).is_some() {
        order.par_sort_unstable_by(compare);
    } else {
        order.sort_unstable_by(compare);
    }
    Ok(map_rows(rows, |at| order[at].1))
}

/// The groups of the rows by the columns `by`.
pub(crate) fn groups<S: AsRef<str>>(table: &Table<'_>, by: &[S]) -> Result<Groups> {
    let rows = table.n_rows();
    check_rows(rows)?;
    Groups::of(&arrays::keys(table, by)?, rows)
}

/// The first row of each distinct key.
pub(crate) fn unique<S: AsRef<str>>(table: &Table<'_>, by: &[S]) -> Result<Table<'static>> {
    pick(table, &Picks::of(groups(table, by)?.first))
}
