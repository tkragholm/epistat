//! Parquet files as tables.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow_array::{ArrayRef, new_empty_array};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use epistat_core::{Column, Table};
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::{
    ArrowReaderMetadata, ArrowReaderOptions, ParquetRecordBatchReaderBuilder,
};
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::WriterProperties;
use rayon::prelude::*;

use super::chunked::ChunkedFile;
use super::sink::{ParquetSink, create_buffered, finish_parquet};
use super::{failed, refused};
use crate::arrays;
use crate::error::{Error, Result, check_rows};
use crate::gather::stacked;
use crate::parallel::split;

/// The most rows of a row group decoded at a time.
const BATCH_ROWS: usize = 1 << 22;

/// The rows of a row group written, 2^18.
pub const ROW_GROUP_ROWS: usize = 1 << 18;

/// The type a column of `data_type` in a file is read as: text of any layout,
/// dictionaries of text among them, with 32-bit offsets.
fn read_type(data_type: &DataType) -> DataType {
    match data_type {
        DataType::Utf8View | DataType::LargeUtf8 => DataType::Utf8,
        DataType::Dictionary(_, values) => read_type(values),
        other => other.clone(),
    }
}

/// What a read takes from a file.
#[derive(Debug, Clone, Default)]
pub struct ReadSpec {
    columns: Option<Vec<String>>,
}

impl ReadSpec {
    /// Every column.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Only the columns named, in that order.
    #[must_use]
    pub fn columns<S: AsRef<str>>(mut self, names: &[S]) -> Self {
        self.columns = Some(names.iter().map(|name| name.as_ref().to_owned()).collect());
        self
    }
}

/// An open Parquet file.
#[derive(Debug, Clone)]
pub struct ParquetFile {
    path: PathBuf,
    metadata: ArrowReaderMetadata,
}

impl ParquetFile {
    /// Opens the file at `path` and reads its footer.
    ///
    /// # Errors
    ///
    /// [`Error::File`] when it cannot be opened or is not Parquet.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = ChunkedFile::open_for_reading(path).map_err(|error| failed(path, error))?;
        let metadata = ArrowReaderMetadata::load(&file, ArrowReaderOptions::new())
            .map_err(|error| failed(path, error))?;
        let held = metadata.schema();
        let fields: Vec<Field> = held
            .fields()
            .iter()
            .map(|field| {
                let read = read_type(field.data_type());
                field.as_ref().clone().with_data_type(read)
            })
            .collect();
        let read = Arc::new(Schema::new_with_metadata(fields, held.metadata().clone()));
        let metadata = if read.as_ref() == held.as_ref() {
            metadata
        } else {
            let options = ArrowReaderOptions::new().with_schema(read);
            ArrowReaderMetadata::try_new(metadata.metadata().clone(), options)
                .map_err(|error| failed(path, error))?
        };
        Ok(Self {
            path: path.to_owned(),
            metadata,
        })
    }

    /// The file's path.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The columns and their Arrow types, as they are read.
    #[must_use]
    pub fn schema(&self) -> &SchemaRef {
        self.metadata.schema()
    }

    /// The number of row groups.
    #[must_use]
    pub fn n_row_groups(&self) -> usize {
        self.metadata.metadata().num_row_groups()
    }

    /// The number of rows.
    #[must_use]
    pub fn n_rows(&self) -> usize {
        (0..self.n_row_groups())
            .map(|group| self.row_group_rows(group))
            .sum()
    }

    /// The number of rows of row group `group`.
    ///
    /// # Panics
    ///
    /// When the file has no row group `group`.
    #[must_use]
    pub fn row_group_rows(&self, group: usize) -> usize {
        usize::try_from(self.metadata.metadata().row_group(group).num_rows()).unwrap_or(0)
    }

    /// Reads the whole file as `spec` asks.
    ///
    /// # Errors
    ///
    /// As [`read_row_groups`](Self::read_row_groups).
    pub fn read(&self, spec: &ReadSpec) -> Result<Table<'static>> {
        let groups: Vec<usize> = (0..self.n_row_groups()).collect();
        self.read_row_groups(&groups, spec)
    }

    /// Reads the row groups `groups`, in that order, as `spec` asks.
    ///
    /// # Errors
    ///
    /// [`Error::NoColumn`] for a column the file lacks, and [`Error::File`]
    /// when the file cannot be read.
    pub fn read_row_groups(&self, groups: &[usize], spec: &ReadSpec) -> Result<Table<'static>> {
        let (names, at) = self.columns(spec)?;
        let rows = groups.iter().map(|&group| self.row_group_rows(group)).sum();
        check_rows(rows)?;
        let file = self.planned(&at)?;
        let decoded = |&group: &usize| -> Result<Vec<Vec<ArrayRef>>> {
            if split(rows).is_none() || at.len() < 2 {
                return self.decode(&file, group, &at);
            }
            // One read of the bytes, then a decoder for each column.
            file.load_row_group(group)
                .map_err(|error| failed(&self.path, error))?;
            let columns: Result<Vec<Vec<Vec<ArrayRef>>>> = at
                .par_iter()
                .map(|&column| self.decode(&file, group, &[column]))
                .collect();
            Ok(columns?.into_iter().flatten().collect())
        };
        let parts: Vec<Vec<Vec<ArrayRef>>> = if split(rows).is_some() && groups.len() > 1 {
            groups.par_iter().map(decoded).collect::<Result<_>>()?
        } else {
            groups.iter().map(decoded).collect::<Result<_>>()?
        };
        // The parts of each column, dropped once they are put together, so
        // that one column at a time is held twice.
        let mut by_column: Vec<Vec<ArrayRef>> = vec![Vec::new(); at.len()];
        for group in parts {
            for (parts, more) in by_column.iter_mut().zip(group) {
                parts.extend(more);
            }
        }
        let mut columns: Vec<(&str, Column<'static>)> = Vec::with_capacity(names.len());
        for ((name, &at), parts) in names.iter().zip(&at).zip(by_column) {
            let array = if parts.is_empty() {
                new_empty_array(self.schema().field(at).data_type())
            } else {
                stacked(&parts)?
            };
            columns.push((name, epistat_arrow::column(name, array.as_ref())?));
        }
        Ok(Table::new(columns)?)
    }

    /// The names of the columns `spec` reads and their places in the file.
    fn columns(&self, spec: &ReadSpec) -> Result<(Vec<String>, Vec<usize>)> {
        let schema = self.schema();
        let held = || schema.fields().iter().map(|field| field.name().clone());
        let names: Vec<String> = match &spec.columns {
            Some(names) => names.clone(),
            None => held().collect(),
        };
        let at = names
            .iter()
            .map(|name| {
                schema.index_of(name).map_err(|_| Error::NoColumn {
                    what: self.path.display().to_string(),
                    name: name.clone(),
                    present: held().collect(),
                })
            })
            .collect::<Result<_>>()?;
        Ok((names, at))
    }

    /// The file with its reads planned for the columns `at`.
    fn planned(&self, at: &[usize]) -> Result<ChunkedFile> {
        let mask = self.mask(at);
        Ok(ChunkedFile::open(&self.path)
            .map_err(|error| failed(&self.path, error))?
            .plan(self.metadata.metadata(), Some(&mask)))
    }

    fn mask(&self, at: &[usize]) -> ProjectionMask {
        ProjectionMask::roots(self.metadata.parquet_schema(), at.iter().copied())
    }

    /// The columns `at` of one row group, each in its batches.
    fn decode(&self, file: &ChunkedFile, group: usize, at: &[usize]) -> Result<Vec<Vec<ArrayRef>>> {
        let rows = self.row_group_rows(group).clamp(1, BATCH_ROWS);
        let reader =
            ParquetRecordBatchReaderBuilder::new_with_metadata(file.clone(), self.metadata.clone())
                .with_row_groups(vec![group])
                .with_projection(self.mask(at))
                .with_batch_size(rows)
                .build()
                .map_err(|error| failed(&self.path, error))?;
        let mut parts: Vec<Vec<ArrayRef>> = vec![Vec::new(); at.len()];
        // A batch has the columns in the file's order, each once.
        let mut order: Vec<usize> = at.to_vec();
        order.sort_unstable();
        order.dedup();
        for batch in reader {
            let batch = batch.map_err(|error| failed(&self.path, error))?;
            for (parts, column) in parts.iter_mut().zip(at) {
                let place = order.binary_search(column).unwrap_or(0);
                parts.push(batch.column(place).clone());
            }
        }
        Ok(parts)
    }
}

/// Reads the Parquet file at `path` as `spec` asks.
///
/// # Errors
///
/// As [`ParquetFile::open`] and [`ParquetFile::read_row_groups`].
pub fn read_parquet(path: impl AsRef<Path>, spec: &ReadSpec) -> Result<Table<'static>> {
    ParquetFile::open(path)?.read(spec)
}

/// A table column as a file holds it: a factor as text, handed over as its
/// codes and levels, so that the labels are not written out first.
fn written(name: &str, column: &Column<'_>) -> Result<(Field, ArrayRef)> {
    let array = epistat_arrow::array(name, column)?;
    Ok((Field::new(name, read_type(array.data_type()), true), array))
}

/// Writes `table` to a Parquet file at `path`, compressed with zstd, in row
/// groups of `row_group_rows` rows, as a rule [`ROW_GROUP_ROWS`].
///
/// # Errors
///
/// [`Error::File`] when the file cannot be written, and
/// [`InputError::Empty`](epistat_core::InputError::Empty) for row groups of
/// no rows.
pub fn write_parquet(
    table: &Table<'_>,
    path: impl AsRef<Path>,
    row_group_rows: usize,
) -> Result<()> {
    let path = path.as_ref();
    if row_group_rows == 0 {
        return Err(Error::Input(epistat_core::InputError::Empty {
            what: "a row group",
        }));
    }
    let columns: Vec<(Field, ArrayRef)> = table
        .iter()
        .map(|(name, column)| written(name, column))
        .collect::<Result<_>>()?;
    let (fields, arrays): (Vec<Field>, Vec<ArrayRef>) = columns.into_iter().unzip();
    let leaves = fields.len();
    let properties = WriterProperties::builder()
        .set_compression(Compression::ZSTD(ZstdLevel::default()))
        .set_max_row_group_row_count(None)
        .set_max_row_group_bytes(None)
        .build();
    let file = create_buffered(path).map_err(|error| failed(path, error))?;
    let mut sink = ParquetSink::try_new(file, Arc::new(Schema::new(fields)), properties)
        .map_err(|error| failed(path, error))?;
    let groups: Vec<Vec<ArrayRef>> = (0..table.n_rows())
        .step_by(row_group_rows)
        .map(|start| {
            let rows = row_group_rows.min(table.n_rows() - start);
            arrays
                .iter()
                .map(|array| array.slice(start, rows))
                .collect()
        })
        .collect();
    sink.write_row_groups(&groups)
        .map_err(|error| failed(path, error))?;
    let file = sink.into_inner().map_err(|error| failed(path, error))?;
    if finish_parquet(file, path, leaves).map_err(|error| failed(path, error))? {
        return Err(refused(
            path,
            "the footer declares the IEEE 754 total column order, which other readers refuse",
        ));
    }
    Ok(())
}
