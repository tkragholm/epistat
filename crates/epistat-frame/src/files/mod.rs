//! Tables read from files and written to them.

pub(crate) mod chunked;
pub(crate) mod csv;
pub(crate) mod footer;
pub(crate) mod parquet;
pub(crate) mod sink;

use std::path::Path;

use crate::error::Error;

/// A file that cannot be read or written, with the error behind it.
pub(crate) fn failed(path: &Path, error: impl std::error::Error + Send + Sync + 'static) -> Error {
    Error::File {
        path: path.display().to_string(),
        message: error.to_string(),
        source: Some(Box::new(error)),
    }
}

/// A file refused for what it holds.
pub(crate) fn refused(path: &Path, message: impl Into<String>) -> Error {
    Error::File {
        path: path.display().to_string(),
        message: message.into(),
        source: None,
    }
}
