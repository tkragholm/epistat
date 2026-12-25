//! Table columns as the arrays the kernels read, and back.
//!
//! Going there and back shares the column's memory. A factor is read as its
//! codes and written with the levels it had, which are not looked at again.

use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::UInt32Type;
use arrow_array::{Array, ArrayRef, LargeStringArray, StringArray, UInt32Array};
use arrow_schema::DataType;
use epistat_core::{Column, InputError, Table};

use crate::error::{Error, Result};
use crate::gather::{Picks, gather};
use crate::parallel::map_all;

/// The column of `table` called `name`.
pub(crate) fn column<'t, 'a>(table: &'t Table<'a>, name: &str) -> Result<&'t Column<'a>> {
    Ok(table.column("an operator", name)?)
}

/// A column as an array: a factor as its codes.
pub(crate) fn array(name: &str, column: &Column<'_>) -> Result<ArrayRef> {
    Ok(match column {
        Column::Factor(factor) => epistat_arrow::array(name, &Column::U32(factor.codes()))?,
        column => epistat_arrow::array(name, column)?,
    })
}

/// An array of the kernels as a column of the kind of `like`, the column it
/// was made from.
pub(crate) fn restored(name: &str, like: &Column<'_>, array: &ArrayRef) -> Result<Column<'static>> {
    let column = epistat_arrow::column(name, array.as_ref())?;
    Ok(match (like, column) {
        (Column::Factor(factor), Column::U32(codes)) => {
            Column::Factor(factor.clone().into_static().with_codes(codes)?)
        }
        (_, column) => column,
    })
}

/// A column as an array that keys are made of: a factor as its codes, and a
/// truth value as 0 or 1.
pub(crate) fn key(name: &str, column: &Column<'_>) -> Result<ArrayRef> {
    let array = array(name, column)?;
    Ok(match array.data_type() {
        DataType::Boolean => {
            let flags = array.as_boolean();
            let numbers: Vec<u32> = flags.values().iter().map(u32::from).collect();
            Arc::new(UInt32Array::new(numbers.into(), flags.nulls().cloned()))
        }
        _ => offsets(&array),
    })
}

/// Text held as views in a layout of offsets.
pub(crate) fn offsets(array: &ArrayRef) -> ArrayRef {
    match array.data_type() {
        DataType::Utf8View => Arc::new(LargeStringArray::from_iter(array.as_string_view().iter())),
        _ => array.clone(),
    }
}

/// A factor's labels as a text array.
pub(crate) fn labels(name: &str, column: &Column<'_>) -> Result<ArrayRef> {
    let Column::Factor(factor) = column else {
        return array(name, column);
    };
    let levels = epistat_arrow::array(name, &Column::Text(factor.levels().clone()))?;
    let codes = array(name, column)?;
    gather(&levels, &Picks::codes(codes.as_primitive::<UInt32Type>()))
}

/// Text in the layout with 64-bit offsets.
pub(crate) fn large(array: &ArrayRef) -> ArrayRef {
    match array.data_type() {
        DataType::Utf8 => {
            let text: &StringArray = array.as_string();
            Arc::new(LargeStringArray::from_iter(text.iter()))
        }
        _ => array.clone(),
    }
}

/// `f` over the columns of a table, across the pool when it is worth it, with
/// the columns it gives under the same names.
pub(crate) fn each_column(
    table: &Table<'_>,
    rows: usize,
    f: impl Fn(&str, &Column<'_>) -> Result<Column<'static>> + Sync,
) -> Result<Table<'static>> {
    let columns: Vec<(&str, &Column<'_>)> = table.iter().collect();
    let made = map_all(&columns, rows, |&(name, column)| {
        Ok((name, f(name, column)?))
    });
    Ok(Table::new(made.into_iter().collect::<Result<Vec<_>>>()?)?)
}

/// The picked rows of a column.
pub(crate) fn picked(name: &str, column: &Column<'_>, picks: &Picks) -> Result<Column<'static>> {
    restored(name, column, &gather(&array(name, column)?, picks)?)
}

/// The columns of `table` called `names` as keys, at least one.
pub(crate) fn keys<S: AsRef<str>>(table: &Table<'_>, names: &[S]) -> Result<Vec<ArrayRef>> {
    if names.is_empty() {
        return Err(Error::Input(InputError::Empty {
            what: "the key columns",
        }));
    }
    names
        .iter()
        .map(|name| key(name.as_ref(), column(table, name.as_ref())?))
        .collect()
}
