//! What an operator refuses.

use core::fmt;

use arrow_schema::ArrowError;
use epistat_core::{Classify, Concept, InputError};

/// Why an operator, a reader or a writer gave no table.
#[non_exhaustive]
#[derive(Debug)]
pub enum Error {
    /// A table or a column is not what the operator needs.
    Input(InputError),
    /// `input.no_column`: a table without a column its reader requires.
    NoColumn {
        /// The table, as its reader names it.
        what: String,
        /// The column.
        name: String,
        /// The columns the table has, in its order.
        present: Vec<String>,
    },
    /// `input.column_kind`: an operation that is not defined for the kinds
    /// of the columns it was given.
    Undefined(String),
    /// `input.domain`: an integer result, or a value to be converted, that
    /// its type does not hold.
    OutOfRange(String),
    /// `input.duplicate`: a join key that must be unique repeats.
    NotUnique {
        /// The side of the join, `"left"` or `"right"`.
        side: &'static str,
        /// The key columns.
        keys: Vec<String>,
        /// The first row whose key an earlier row has.
        row: usize,
    },
    /// `input.unsorted`, `input.length` or another refusal of a file: it
    /// cannot be read or written.
    File {
        /// The path, or what stands for it.
        path: String,
        /// What went wrong.
        message: String,
        /// The error behind it, when there is one.
        source: Option<Box<dyn std::error::Error + Send + Sync>>,
    },
    /// Arrow refused the arrays of an operator.
    Arrow(ArrowError),
}

/// The result of an operator.
pub type Result<T, E = Error> = core::result::Result<T, E>;

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Input(error) => error.fmt(f),
            Self::NoColumn {
                what,
                name,
                present,
            } => write!(
                f,
                "{what} has no column {name}; it has {}",
                present.join(", ")
            ),
            Self::Undefined(message) | Self::OutOfRange(message) => f.write_str(message),
            Self::NotUnique { side, keys, row } => write!(
                f,
                "the join needs unique keys on the {side}, and row {row} repeats an earlier \
                 {}",
                keys.join(", ")
            ),
            Self::File { path, message, .. } => write!(f, "{path}: {message}"),
            Self::Arrow(error) => write!(f, "Arrow refused the columns: {error}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Input(error) => Some(error),
            Self::Arrow(error) => Some(error),
            Self::File { source, .. } => source
                .as_ref()
                .map(|source| source.as_ref() as &(dyn std::error::Error + 'static)),
            _ => None,
        }
    }
}

impl Classify for Error {
    fn code(&self) -> Concept {
        match self {
            Self::Input(error) => error.code(),
            Self::NoColumn { .. } => Concept::NoColumn,
            Self::Undefined(_) => Concept::ColumnKind,
            Self::OutOfRange(_) | Self::File { .. } => Concept::Domain,
            Self::NotUnique { .. } => Concept::Duplicate,
            Self::Arrow(_) => Concept::Length,
        }
    }

    fn origin(&self) -> &'static str {
        match self {
            Self::Input(error) => error.origin(),
            _ => "epistat-frame",
        }
    }
}

impl From<InputError> for Error {
    fn from(error: InputError) -> Self {
        Self::Input(error)
    }
}

impl From<ArrowError> for Error {
    fn from(error: ArrowError) -> Self {
        Self::Arrow(error)
    }
}

impl From<epistat_arrow::Error> for Error {
    fn from(error: epistat_arrow::Error) -> Self {
        match error {
            epistat_arrow::Error::Input(error) => Self::Input(error),
            epistat_arrow::Error::Arrow(error) => Self::Arrow(error),
            other => Self::Undefined(other.to_string()),
        }
    }
}

/// `rows` as a row count, refused when a `u32` cannot number the rows.
pub(crate) fn check_rows(rows: usize) -> Result<()> {
    if u32::try_from(rows).is_ok() {
        return Ok(());
    }
    Err(Error::Input(InputError::TooLarge {
        what: "the rows of a table",
        limit: u64::from(u32::MAX),
        found: rows as u64,
    }))
}
