//! How this crate reads and writes the bytes of files.
//!
//! [`read_parquet`](crate::read_parquet) and
//! [`write_parquet`](crate::write_parquet) are what a program with tables
//! wants. This module is for one that reads or writes record batches with the
//! parquet crate itself: [`ChunkedFile`] is a source for its reader that
//! reads a file in a few large reads, and [`ParquetSink`] a writer that
//! encodes the columns across the pool. Both matter on a network share, where
//! every read and write is a round trip.

pub(crate) mod chunked;
mod column;
pub(crate) mod csv;
pub(crate) mod footer;
pub(crate) mod parquet;
pub(crate) mod sink;
#[cfg(test)]
mod tests;

pub use chunked::{ChunkedFile, HELD_BYTES, held_bytes};
pub use sink::{
    BufferedFile, ParquetSink, create_buffered, finish_buffered, finish_parquet, on_calling_thread,
};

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
