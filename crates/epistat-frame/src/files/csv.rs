//! Tables as CSV.

use std::fmt::Write as _;
use std::path::Path;

use epistat_core::{Column, Table};
use rayon::prelude::*;

use super::failed;
use crate::convert::write_float;
use crate::error::{Error, Result};
use crate::parallel::{morsels, split};

/// `table` as CSV: a line of the column names, then a line for each row, each
/// ended by `\n`, with commas between the fields.
///
/// A null is an empty field. Text that is empty or holds a comma, a double
/// quote or a line break is put in double quotes, with the quotes in it
/// doubled, so that empty text and a null differ. Floats are written as
/// [`float_text`](crate::float_text) writes them, dates as `YYYY-MM-DD`,
/// truth values as `true` and `false`, and a factor as its labels.
///
/// ```
/// use epistat_core::Table;
/// use epistat_frame::csv;
///
/// let table = Table::builder()
///     .col("arm", vec![Some("a,b"), Some(""), None])
///     .col("mean", vec![1.0, 0.25, 1e20])
///     .build()?;
/// assert_eq!(csv(&table)?, "arm,mean\n\"a,b\",1.0\n\"\",0.25\n,1e+20\n");
/// # Ok::<(), epistat_frame::Error>(())
/// ```
///
/// # Errors
///
/// [`Error::Undefined`] for a column of a kind that has no text.
pub fn csv(table: &Table<'_>) -> Result<String> {
    let columns: Vec<&Column<'_>> = table.iter().map(|(_, column)| column).collect();
    let mut out = String::new();
    for (at, (name, column)) in table.iter().enumerate() {
        if !writable(column) {
            return Err(Error::Undefined(format!(
                "the column {name} of kind {} is not written to CSV",
                column.kind()
            )));
        }
        if at > 0 {
            out.push(',');
        }
        write_text(&mut out, name);
    }
    out.push('\n');
    let lines = |rows: std::ops::Range<usize>| {
        let mut lines = String::new();
        for row in rows {
            for (at, column) in columns.iter().enumerate() {
                if at > 0 {
                    lines.push(',');
                }
                write_value(&mut lines, column, row);
            }
            lines.push('\n');
        }
        lines
    };
    let rows = table.n_rows();
    if let Some(morsel) = split(rows) {
        let parts: Vec<String> = morsels(rows, morsel).into_par_iter().map(lines).collect();
        out.reserve(parts.iter().map(String::len).sum());
        for part in parts {
            out.push_str(&part);
        }
    } else {
        out.push_str(&lines(0..rows));
    }
    Ok(out)
}

/// Writes `table` to `path` as [`csv`] gives it, in a folder that is made
/// when it is missing.
///
/// # Errors
///
/// As [`csv`], and [`Error::File`] when the file cannot be written.
pub fn write_csv(table: &Table<'_>, path: impl AsRef<Path>) -> Result<()> {
    let path = path.as_ref();
    let text = csv(table)?;
    if let Some(folder) = path.parent() {
        std::fs::create_dir_all(folder).map_err(|error| failed(path, error))?;
    }
    std::fs::write(path, text).map_err(|error| failed(path, error))
}

const fn writable(column: &Column<'_>) -> bool {
    matches!(
        column,
        Column::F64(_)
            | Column::I32(_)
            | Column::I64(_)
            | Column::U32(_)
            | Column::U64(_)
            | Column::Bool(_)
            | Column::Text(_)
            | Column::Factor(_)
            | Column::Date(_)
    )
}

fn write_value(out: &mut String, column: &Column<'_>, row: usize) {
    fn display(out: &mut String, value: Option<impl std::fmt::Display>) {
        if let Some(value) = value {
            // Writing to a String cannot fail.
            let _ = write!(out, "{value}");
        }
    }
    match column {
        Column::F64(col) => {
            if let Some(value) = col.get(row) {
                write_float(out, value);
            }
        }
        Column::I32(col) => display(out, col.get(row)),
        Column::I64(col) => display(out, col.get(row)),
        Column::U32(col) => display(out, col.get(row)),
        Column::U64(col) => display(out, col.get(row)),
        Column::Bool(col) => display(out, col.get(row)),
        Column::Date(col) => display(out, col.day(row)),
        Column::Text(col) => {
            if let Some(text) = col.get(row) {
                write_text(out, text);
            }
        }
        Column::Factor(col) => {
            if let Some(text) = col.label(row) {
                write_text(out, text);
            }
        }
        // Refused before any row is written.
        _ => {}
    }
}

/// Text as a field, in quotes where it needs them.
fn write_text(out: &mut String, text: &str) {
    if !text.is_empty() && !text.contains([',', '"', '\n', '\r']) {
        out.push_str(text);
        return;
    }
    out.push('"');
    for (at, piece) in text.split('"').enumerate() {
        if at > 0 {
            out.push_str("\"\"");
        }
        out.push_str(piece);
    }
    out.push('"');
}
