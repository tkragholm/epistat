//! Tables put one under another.

use arrow_array::types::UInt32Type;
use arrow_array::{Array, ArrayRef, UInt32Array, cast::AsArray, new_null_array};
use arrow_schema::DataType;
use epistat_core::check::fits_u32;
use epistat_core::{Column, FactorCol, InputError, Table, TextCol};
use foldhash::fast::FixedState;
use hashbrown::HashMap;

use crate::arrays;
use crate::convert::{convert, kind_name};
use crate::error::{Error, Result, check_rows};
use crate::expr::met;
use crate::gather::{Picks, gather, stacked};

/// The rows of `tables`, one table after another. The tables have the same
/// columns in the same order.
///
/// Two factors are put together as a factor of the levels of both, those of
/// the first before what the next adds.
///
/// ```
/// use epistat_core::Table;
/// use epistat_frame::stack;
///
/// let one = Table::builder().col("x", vec![1, 2]).build()?;
/// let two = Table::builder().col("x", vec![3]).build()?;
/// assert_eq!(stack(&[one, two])?.i32("x")?.values(), [1, 2, 3]);
/// # Ok::<(), epistat_frame::Error>(())
/// ```
///
/// # Errors
///
/// [`InputError::Empty`] for no tables, and [`Error::Undefined`] for tables
/// whose columns differ in name, order or kind.
pub fn stack(tables: &[Table<'_>]) -> Result<Table<'static>> {
    let first = first_of(tables)?;
    for table in tables {
        if !table.names().eq(first.names()) {
            return Err(Error::Undefined(format!(
                "a table of the columns {} is not put under one of {}",
                table.names().collect::<Vec<_>>().join(", "),
                first.names().collect::<Vec<_>>().join(", "),
            )));
        }
    }
    put_together(tables, &first.names().collect::<Vec<_>>(), false)
}

/// As [`stack`], for tables of different columns: the columns of any of the
/// tables, in order of first appearance, null on the rows of a table that has
/// none, and each of the kind that holds the kinds it has, as the kinds of an
/// [expression](crate::expr) meet. A column without a value takes any kind.
///
/// # Errors
///
/// [`InputError::Empty`] for no tables, and [`Error::Undefined`] for a column
/// of two kinds that do not meet.
pub fn stack_union(tables: &[Table<'_>]) -> Result<Table<'static>> {
    first_of(tables)?;
    let mut names: Vec<&str> = Vec::new();
    for table in tables {
        for name in table.names() {
            if !names.contains(&name) {
                names.push(name);
            }
        }
    }
    put_together(tables, &names, true)
}

fn first_of<'t, 'a>(tables: &'t [Table<'a>]) -> Result<&'t Table<'a>> {
    tables.first().ok_or(Error::Input(InputError::Empty {
        what: "the tables to put together",
    }))
}

fn put_together(tables: &[Table<'_>], names: &[&str], widen: bool) -> Result<Table<'static>> {
    let rows = tables.iter().map(Table::n_rows).sum();
    check_rows(rows)?;
    if let [table] = tables {
        return Ok(table.clone().into_static());
    }
    let mut columns = Vec::with_capacity(names.len());
    for &name in names {
        let parts: Vec<(Option<&Column<'_>>, usize)> = tables
            .iter()
            .map(|table| (table.get(name), table.n_rows()))
            .collect();
        columns.push((name, one_column(name, &parts, widen)?));
    }
    Ok(Table::new(columns)?)
}

/// The parts of the column `name`, each with its rows, `None` where a table
/// has no such column.
fn one_column(
    name: &str,
    parts: &[(Option<&Column<'_>>, usize)],
    widen: bool,
) -> Result<Column<'static>> {
    let factors: Option<Vec<Option<&FactorCol<'_>>>> = parts
        .iter()
        .map(|(part, _)| match part {
            None => Some(None),
            Some(Column::Factor(factor)) => Some(Some(factor)),
            Some(_) => None,
        })
        .collect();
    if let Some(factors) = factors {
        return one_factor(name, parts, &factors);
    }
    let arrays: Vec<ArrayRef> = parts
        .iter()
        .map(|&(part, rows)| match part {
            Some(column) => arrays::labels(name, column),
            None => Ok(new_null_array(&DataType::Null, rows)),
        })
        .collect::<Result<_>>()?;
    let valued = arrays
        .iter()
        .filter(|array| !widen || array.logical_null_count() < array.len());
    let to = match common_kind(name, valued, widen)? {
        // No table has a value, and the first that has the column says.
        DataType::Null => {
            let mut held = arrays
                .iter()
                .filter(|array| array.data_type() != &DataType::Null);
            common_kind(name, held.next().into_iter(), widen)?
        }
        to => to,
    };
    let text = to == DataType::Utf8;
    let arrays: Vec<ArrayRef> = arrays
        .into_iter()
        .map(|array| {
            if array.logical_null_count() == array.len() {
                return Ok(new_null_array(&to, array.len()));
            }
            // Text of any layout is put together as it is.
            if text {
                return Ok(arrays::offsets(&array));
            }
            convert(&array, &to)
        })
        .collect::<Result<_>>()?;
    Ok(epistat_arrow::column(name, stacked(&arrays)?.as_ref())?)
}

/// The kind of a column whose parts are `arrays`: the one they all have, or
/// when `widen` the one that holds them all.
fn common_kind<'p>(
    name: &str,
    arrays: impl Iterator<Item = &'p ArrayRef>,
    widen: bool,
) -> Result<DataType> {
    let mut common = DataType::Null;
    for array in arrays {
        let kind = match array.data_type() {
            DataType::LargeUtf8 | DataType::Utf8View => &DataType::Utf8,
            kind => kind,
        };
        common = met(&common, kind)
            .filter(|met| widen || common == DataType::Null || *met == common && met == kind)
            .ok_or_else(|| {
                Error::Undefined(format!(
                    "the column {name} is of kinds that are not put together, {} and {}",
                    kind_name(&common),
                    kind_name(kind)
                ))
            })?;
    }
    Ok(common)
}

/// Factors put together: as their codes when they have the same levels, else
/// with the codes of each changed to the levels of all.
fn one_factor(
    name: &str,
    parts: &[(Option<&Column<'_>>, usize)],
    factors: &[Option<&FactorCol<'_>>],
) -> Result<Column<'static>> {
    let mut present = factors.iter().flatten();
    let Some(first) = present.next() else {
        return Err(Error::Undefined(format!("no table has the column {name}")));
    };
    let same = present.all(|factor| factor.same_levels(first));
    let mut levels: Vec<String> = Vec::new();
    let mut places: HashMap<String, u32, FixedState> = HashMap::default();
    let mut arrays = Vec::with_capacity(parts.len());
    for ((part, rows), factor) in parts.iter().zip(factors) {
        let (Some(column), Some(factor)) = (part, factor) else {
            arrays.push(new_null_array(&DataType::UInt32, *rows));
            continue;
        };
        let codes = arrays::array(name, column)?;
        if same {
            arrays.push(codes);
            continue;
        }
        let new_codes: Vec<u32> = factor
            .levels()
            .iter()
            .map(|level| {
                let level = level.unwrap_or_default();
                if let Some(&at) = places.get(level) {
                    return Ok(at);
                }
                let at = fits_u32("the levels of a factor", levels.len())?;
                levels.push(level.to_owned());
                places.insert(level.to_owned(), at);
                Ok(at)
            })
            .collect::<Result<_>>()?;
        let picks = Picks::codes(codes.as_primitive::<UInt32Type>());
        let new_codes: ArrayRef = std::sync::Arc::new(UInt32Array::from(new_codes));
        arrays.push(gather(&new_codes, &picks)?);
    }
    let Column::U32(codes) = epistat_arrow::column(name, stacked(&arrays)?.as_ref())? else {
        return Err(Error::Undefined(format!(
            "the codes of {name} are not numbers"
        )));
    };
    Ok(Column::Factor(if same {
        (*first).clone().into_static().with_codes(codes)?
    } else {
        FactorCol::new(codes, TextCol::from_vec(levels))?
    }))
}
