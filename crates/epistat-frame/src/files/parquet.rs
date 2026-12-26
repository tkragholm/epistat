//! Parquet files as tables.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow_array::types::UInt32Type;
use arrow_array::{Array, ArrayRef, BooleanArray, DictionaryArray, RecordBatch, new_empty_array};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use arrow_select::filter::FilterBuilder;
use epistat_core::{BoolCol, Column, InputError, Table};
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::statistics::StatisticsConverter;
use parquet::arrow::arrow_reader::{
    ArrowReaderMetadata, ArrowReaderOptions, ParquetRecordBatchReaderBuilder, RowSelection,
    RowSelectionPolicy,
};
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::WriterProperties;
use rayon::prelude::*;

use super::chunked::ChunkedFile;
use super::sink::{BufferedFile, ParquetSink, create_buffered, finish_parquet};
use super::{failed, refused};
use crate::arrays;
use crate::domain::Domain;
use crate::error::{Error, Result, check_rows};
use crate::gather::{Picks, gather, stacked};
use crate::ops::truths;
use crate::parallel::split;
use crate::stack::stack;

/// The most rows of a row group decoded at a time.
const BATCH_ROWS: usize = 1 << 22;

/// The rows decoded at a time where some are dropped afterwards, so that those
/// dropped are held for a few batches only.
const FILTERED_ROWS: usize = 1 << 16;

/// The rows of a row group written, $2^{18}$.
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
///
/// ```
/// use epistat_core::Table;
/// use epistat_frame::{Domain, ReadSpec, read_parquet, write_parquet, ROW_GROUP_ROWS};
///
/// let folder = tempfile::tempdir()?;
/// let path = folder.path().join("visits.parquet");
/// let visits = Table::builder()
///     .col("person", vec!["b", "a", "b"])
///     .col("cost", vec![1.0, 2.0, 3.0])
///     .build()?;
/// write_parquet(&visits, &path, ROW_GROUP_ROWS)?;
///
/// let people = Domain::from_ids(["a", "b"])?;
/// let spec = ReadSpec::new().columns(&["person"]).ids("person", &people);
/// let read = read_parquet(&path, &spec)?;
/// assert_eq!(read.factor("person")?.codes().values(), [1, 0, 1]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, Default)]
pub struct ReadSpec<'a> {
    columns: Option<Vec<String>>,
    /// Whether a column named may be missing.
    present: bool,
    ids: Vec<(String, &'a Domain)>,
    repeated: Vec<String>,
}

impl<'a> ReadSpec<'a> {
    /// Every column.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Only the columns named, in that order.
    #[must_use]
    pub fn columns<S: AsRef<str>>(mut self, names: &[S]) -> Self {
        self.columns = Some(names.iter().map(|name| name.as_ref().to_owned()).collect());
        self.present = false;
        self
    }

    /// Those of the columns named that the file has, in that order, for files
    /// that do not all have the same columns.
    #[must_use]
    pub fn present<S: AsRef<str>>(self, names: &[S]) -> Self {
        Self {
            present: true,
            ..self.columns(names)
        }
    }

    /// The text column `column` as a factor of the ids of `domain`, encoded
    /// as each row group is read, so that the text of the whole column is
    /// never held. A column that is not read is passed over.
    #[must_use]
    pub fn ids(mut self, column: impl Into<String>, domain: &'a Domain) -> Self {
        self.ids.push((column.into(), domain));
        self
    }

    /// Text columns of few distinct values, which
    /// [`ParquetFile::read_row_group_where`] then reads by way of the
    /// dictionary the file stores them with. What is read is the same.
    #[must_use]
    pub fn repeated<S: AsRef<str>>(mut self, names: &[S]) -> Self {
        self.repeated = names.iter().map(|name| name.as_ref().to_owned()).collect();
        self
    }

    fn domain_of(&self, column: &str) -> Option<&'a Domain> {
        let mut ids = self.ids.iter();
        ids.find(|(name, _)| name == column)
            .map(|(_, domain)| *domain)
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
    pub fn read(&self, spec: &ReadSpec<'_>) -> Result<Table<'static>> {
        let groups: Vec<usize> = (0..self.n_row_groups()).collect();
        self.read_row_groups(&groups, spec)
    }

    /// Reads the row groups `groups`, in that order, as `spec` asks.
    ///
    /// The row groups are read side by side, each with one read of its bytes,
    /// and their columns decoded side by side.
    ///
    /// # Errors
    ///
    /// [`Error::NoColumn`] for a column the file lacks,
    /// [`Error::OutOfRange`] for an id that is not in its domain, and
    /// [`Error::File`] when the file cannot be read.
    ///
    /// # Panics
    ///
    /// When the file has no such row group.
    pub fn read_row_groups(&self, groups: &[usize], spec: &ReadSpec<'_>) -> Result<Table<'static>> {
        let (names, at) = self.columns(spec)?;
        let rows = groups.iter().map(|&group| self.row_group_rows(group)).sum();
        check_rows(rows)?;
        let domains: Vec<Option<&Domain>> = names.iter().map(|name| spec.domain_of(name)).collect();
        let file = self.planned(&at)?;
        let decoded = |&group: &usize| -> Result<Vec<ArrayRef>> {
            let columns = if split(rows).is_none() || at.len() < 2 {
                self.decode(&file, group, &at, &Rows::All, &[])?
            } else {
                file.load_row_group(group)
                    .map_err(|error| failed(&self.path, error))?;
                let columns: Vec<Vec<ArrayRef>> = at
                    .par_iter()
                    .map(|&column| self.decode(&file, group, &[column], &Rows::All, &[]))
                    .collect::<Result<_>>()?;
                columns.concat()
            };
            columns
                .into_iter()
                .zip(&domains)
                .zip(&names)
                .map(|((column, domain), name)| encoded(name, column, *domain))
                .collect()
        };
        let parts: Vec<Vec<ArrayRef>> = if split(rows).is_some() && groups.len() > 1 {
            groups.par_iter().map(decoded).collect::<Result<_>>()?
        } else {
            groups.iter().map(decoded).collect::<Result<_>>()?
        };
        // The parts of each column, dropped once they are put together, so
        // that one column at a time is held twice.
        let mut by_column: Vec<Vec<ArrayRef>> = vec![Vec::new(); at.len()];
        for group in parts {
            for (parts, column) in by_column.iter_mut().zip(group) {
                parts.push(column);
            }
        }
        let mut columns = Vec::with_capacity(names.len());
        for (((name, &at), parts), domain) in names.iter().zip(&at).zip(by_column).zip(domains) {
            let array = if parts.is_empty() {
                let held = new_empty_array(self.schema().field(at).data_type());
                encoded(name, held, domain)?
            } else {
                stacked(&parts)?
            };
            columns.push((name.as_str(), restored(name, &array, domain)?));
        }
        Ok(Table::new(columns)?)
    }

    /// Reads the rows of row group `group` that `keep` keeps, as `spec` asks.
    /// `keep` is given the columns `keys` of every row, and says of each row
    /// whether it is kept; a null drops it. The table is the row group read
    /// whole and then filtered.
    ///
    /// The other columns are not decoded when no row is kept, and by skipping
    /// what lies between the rows kept when they are few.
    ///
    /// # Errors
    ///
    /// As [`read_row_groups`](Self::read_row_groups); for a key that is not
    /// among the columns read, or an answer of another length than the row
    /// group; and what `keep` returns.
    ///
    /// # Panics
    ///
    /// When the file has no such row group.
    pub fn read_row_group_where<E: From<Error>>(
        &self,
        group: usize,
        spec: &ReadSpec<'_>,
        keys: &[&str],
        keep: impl FnOnce(&Table<'static>) -> Result<BoolCol<'static>, E>,
    ) -> Result<Table<'static>, E> {
        let (names, at) = self.columns(spec)?;
        let place = |key: &&str| {
            names
                .iter()
                .position(|name| name == key)
                .map(|place| at[place])
                .ok_or_else(|| Error::NoColumn {
                    what: "what is read".to_owned(),
                    name: (*key).to_owned(),
                    present: names.clone(),
                })
        };
        let key_at: Vec<usize> = keys.iter().map(place).collect::<Result<_>>()?;
        let repeated: Vec<usize> = names
            .iter()
            .zip(&at)
            .filter(|(name, _)| spec.repeated.contains(name))
            .map(|(_, &at)| at)
            .collect();
        let as_table = |names: &mut dyn Iterator<Item = &str>, arrays: &[ArrayRef]| {
            let columns: Vec<(&str, Column<'static>)> = names
                .zip(arrays)
                .map(|(name, array)| {
                    let domain = spec.domain_of(name);
                    let array = encoded(name, array.clone(), domain)?;
                    Ok((name, restored(name, &array, domain)?))
                })
                .collect::<Result<_>>()?;
            Ok::<_, Error>(Table::new(columns)?)
        };
        let arrays = self.kept_rows(group, &at, &key_at, &repeated, |found| {
            keep(&as_table(&mut keys.iter().copied(), found)?)
        })?;
        Ok(as_table(&mut names.iter().map(String::as_str), &arrays)?)
    }

    /// Reads the rows of the whole file that `keep` keeps, as `spec` asks: the
    /// tables of [`read_row_group_where`](Self::read_row_group_where) for
    /// every row group, read side by side, put one under another. `keep` is
    /// given one row group at a time, so it takes each row on its own.
    ///
    /// ```
    /// use epistat_core::Table;
    /// use epistat_frame::{Error, ParquetFile, ReadSpec, write_parquet};
    ///
    /// let dir = tempfile::tempdir()?;
    /// let path = dir.path().join("visits.parquet");
    /// let visits = Table::builder()
    ///     .col("person", ["a", "b", "a"])
    ///     .col("cost", [1.0, 2.0, 4.0])
    ///     .build()?;
    /// write_parquet(&visits, &path, 2)?;
    ///
    /// let file = ParquetFile::open(&path)?;
    /// let of_a = file.read_where(&ReadSpec::new(), &["person"], |found| {
    ///     let person = found.text("person")?;
    ///     Ok::<_, Error>(person.iter().map(|id| id == Some("a")).collect())
    /// })?;
    /// assert_eq!(of_a.f64("cost")?.values(), [1.0, 4.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// As [`read_row_group_where`](Self::read_row_group_where), the first in
    /// the order of the row groups.
    pub fn read_where<E: From<Error> + Send>(
        &self,
        spec: &ReadSpec<'_>,
        keys: &[&str],
        keep: impl Fn(&Table<'static>) -> Result<BoolCol<'static>, E> + Sync,
    ) -> Result<Table<'static>, E> {
        let parts: Vec<Result<Table<'static>, E>> = (0..self.n_row_groups())
            .into_par_iter()
            .map(|group| self.read_row_group_where(group, spec, keys, &keep))
            .collect();
        if parts.is_empty() {
            return Ok(self.read(spec)?);
        }
        Ok(stack(&parts.into_iter().collect::<Result<Vec<_>, E>>()?)?)
    }

    /// As [`read_row_group_where`](Self::read_row_group_where), with the
    /// columns as Arrow arrays of the types of the [`schema`](Self::schema),
    /// for a program that copies columns of any type from one file to another:
    /// the columns at the places `columns` of the schema, of the rows `keep`
    /// keeps by the columns at `keys`. `repeated` are the places of the
    /// columns of [`ReadSpec::repeated`].
    ///
    /// # Errors
    ///
    /// [`Error::File`] when the file cannot be read, and as
    /// [`read_row_group_where`](Self::read_row_group_where).
    ///
    /// # Panics
    ///
    /// When the file has no such row group or column.
    pub fn kept_rows<E: From<Error>>(
        &self,
        group: usize,
        columns: &[usize],
        keys: &[usize],
        repeated: &[usize],
        keep: impl FnOnce(&[ArrayRef]) -> Result<BoolCol<'static>, E>,
    ) -> Result<Vec<ArrayRef>, E> {
        let key_columns = self.decode(&self.planned(keys)?, group, keys, &Rows::All, &[])?;
        let rows = self.row_group_rows(group);
        let mask = keep(&key_columns)?;
        if mask.len() != rows {
            return Err(Error::Input(InputError::Length {
                what: "which rows of a row group are kept",
                expected: rows,
                found: mask.len(),
            })
            .into());
        }
        let mask = BooleanArray::new(truths(&mask)?, None);
        let kept = mask.true_count();
        // The keys of the rows dropped go before the other columns come.
        let filter = FilterBuilder::new(&mask).optimize().build();
        let key_columns: Vec<ArrayRef> = key_columns
            .into_iter()
            .map(|column| filter.filter(&column))
            .collect::<Result<_, _>>()
            .map_err(Error::from)?;
        let rest: Vec<usize> = columns
            .iter()
            .copied()
            .filter(|column| !keys.contains(column))
            .collect();
        let others = if kept == 0 || rest.is_empty() {
            let schema = self.schema();
            rest.iter()
                .map(|&column| new_empty_array(schema.field(column).data_type()))
                .collect()
        } else {
            let file = self.planned(&rest)?;
            if 2 * kept > rows {
                self.decode(&file, group, &rest, &Rows::Filtered(&mask), &[])?
            } else {
                let selected = Rows::Selected(RowSelection::from_filters(&[mask]));
                self.decode(&file, group, &rest, &selected, repeated)?
            }
        };
        let mut others = others.into_iter();
        let mut made = Vec::with_capacity(columns.len());
        for column in columns {
            let array = match keys.iter().position(|key| key == column) {
                Some(place) => Some(key_columns[place].clone()),
                None => others.next(),
            };
            made.extend(array);
        }
        Ok(made)
    }

    /// Whether the file has rows and the column `name` is null on every one,
    /// by the counts of its footer; a row group without a count is read.
    ///
    /// # Errors
    ///
    /// As [`read_row_groups`](Self::read_row_groups).
    pub fn all_null(&self, name: &str) -> Result<bool> {
        let spec = ReadSpec::new().columns(&[name]);
        self.columns(&spec)?;
        let groups = self.metadata.metadata().row_groups();
        let counts =
            StatisticsConverter::try_new(name, self.schema(), self.metadata.parquet_schema())
                .and_then(|converter| {
                    converter
                        .with_missing_null_counts_as_zero(false)
                        .row_group_null_counts(groups.iter())
                })
                .map_err(|error| failed(&self.path, error))?;
        for group in 0..groups.len() {
            let nulls = if counts.is_valid(group) {
                usize::try_from(counts.value(group)).unwrap_or(0)
            } else {
                let read = self.read_row_groups(&[group], &spec)?;
                read.get(name).map_or(0, Column::null_count)
            };
            if nulls < self.row_group_rows(group) {
                return Ok(false);
            }
        }
        Ok(self.n_rows() > 0)
    }

    /// The bytes the column at the place `column` of the schema takes in
    /// memory for row group `group`, estimated from the footer: the rows
    /// times the width of a value, and for text its offsets and the bytes of
    /// text the footer gives. A footer that does not give them leaves the
    /// size of the column as it is encoded, which is too low for one stored
    /// with a dictionary.
    ///
    /// # Panics
    ///
    /// When the file has no such row group or column.
    #[must_use]
    pub fn decoded_size(&self, group: usize, column: usize) -> usize {
        let metadata = self.metadata.metadata().row_group(group);
        let rows = self.row_group_rows(group);
        let data_type = self.schema().field(column).data_type();
        let values = match data_type.primitive_width() {
            Some(width) => rows * width,
            None if *data_type == DataType::Boolean => rows.div_ceil(8),
            None => {
                let schema = self.metadata.parquet_schema();
                let text: usize = (0..metadata.num_columns())
                    .filter(|&leaf| schema.get_column_root_idx(leaf) == column)
                    .map(|leaf| {
                        let leaf = metadata.column(leaf);
                        let bytes = leaf
                            .unencoded_byte_array_data_bytes()
                            .unwrap_or_else(|| leaf.uncompressed_size());
                        usize::try_from(bytes).unwrap_or(0)
                    })
                    .sum();
                rows * size_of::<i32>() + text
            }
        };
        values + rows.div_ceil(8)
    }

    /// The names of the columns `spec` reads and their places in the file.
    fn columns(&self, spec: &ReadSpec<'_>) -> Result<(Vec<String>, Vec<usize>)> {
        let schema = self.schema();
        let held = || schema.fields().iter().map(|field| field.name().clone());
        let names: Vec<String> = match &spec.columns {
            Some(names) => {
                let mut names = names.clone();
                names.retain(|name| !spec.present || schema.index_of(name).is_ok());
                names
            }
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

    /// The file with its reads planned for the columns `at`, on a handle of
    /// its own, so that reads on other threads do not wait for this one.
    fn planned(&self, at: &[usize]) -> Result<ChunkedFile> {
        let mask = self.mask(at);
        Ok(ChunkedFile::open(&self.path)
            .map_err(|error| failed(&self.path, error))?
            .plan(self.metadata.metadata(), Some(&mask)))
    }

    fn mask(&self, at: &[usize]) -> ProjectionMask {
        ProjectionMask::roots(self.metadata.parquet_schema(), at.iter().copied())
    }

    /// The columns `at` of the rows `rows` of one row group, those of
    /// `repeated` by way of a dictionary.
    fn decode(
        &self,
        file: &ChunkedFile,
        group: usize,
        at: &[usize],
        rows: &Rows<'_>,
        repeated: &[usize],
    ) -> Result<Vec<ArrayRef>> {
        // A reader sets memory aside for a whole batch, so a batch is no
        // larger than what comes of the row group.
        let batch = match rows {
            Rows::All => self.row_group_rows(group),
            Rows::Filtered(_) => FILTERED_ROWS,
            Rows::Selected(selection) => selection.row_count(),
        };
        let batch = batch.clamp(1, BATCH_ROWS);
        let metadata = self.through_dictionaries(at, repeated)?;
        let mut builder =
            ParquetRecordBatchReaderBuilder::new_with_metadata(file.clone(), metadata)
                .with_row_groups(vec![group])
                .with_projection(self.mask(at))
                .with_batch_size(batch);
        if let Rows::Selected(selection) = rows {
            builder = builder
                .with_row_selection(selection.clone())
                .with_row_selection_policy(SELECTION);
        }
        let reader = builder.build().map_err(|error| failed(&self.path, error))?;
        // A batch has the columns in the file's order, each once.
        let mut order: Vec<usize> = at.to_vec();
        order.sort_unstable();
        order.dedup();
        let mut parts: Vec<Vec<ArrayRef>> = vec![Vec::new(); order.len()];
        let mut from = 0;
        for batch in reader {
            let batch = batch.map_err(|error| failed(&self.path, error))?;
            let filter = match rows {
                Rows::Filtered(mask) => {
                    let mask = BooleanArray::slice(mask, from, batch.num_rows());
                    Some(FilterBuilder::new(&mask).optimize().build())
                }
                _ => None,
            };
            from += batch.num_rows();
            for (parts, column) in parts.iter_mut().zip(batch.columns()) {
                let column = match &filter {
                    Some(filter) => filter.filter(column)?,
                    None => column.clone(),
                };
                parts.push(undictionaried(&column)?);
            }
        }
        let columns: Vec<ArrayRef> = parts
            .into_iter()
            .zip(&order)
            .map(|(parts, &column)| {
                if parts.is_empty() {
                    return Ok(new_empty_array(self.schema().field(column).data_type()));
                }
                stacked(&parts)
            })
            .collect::<Result<_>>()?;
        let place = |column| order.binary_search(column).unwrap_or(0);
        Ok(at
            .iter()
            .map(|column| columns[place(column)].clone())
            .collect())
    }

    /// The metadata that has the text columns `at` that are among `repeated`
    /// decoded as dictionaries.
    fn through_dictionaries(
        &self,
        at: &[usize],
        repeated: &[usize],
    ) -> Result<ArrowReaderMetadata> {
        let schema = self.schema();
        let through = |place: usize| {
            at.contains(&place)
                && repeated.contains(&place)
                && schema.field(place).data_type() == &DataType::Utf8
        };
        if !repeated.iter().any(|&place| through(place)) {
            return Ok(self.metadata.clone());
        }
        let fields: Vec<Field> = schema
            .fields()
            .iter()
            .enumerate()
            .map(|(place, field)| {
                let field = field.as_ref().clone();
                if through(place) {
                    let (codes, text) = (DataType::UInt32, DataType::Utf8);
                    field.with_data_type(DataType::Dictionary(codes.into(), text.into()))
                } else {
                    field
                }
            })
            .collect();
        let schema = Schema::new_with_metadata(fields, schema.metadata().clone());
        let options = ArrowReaderOptions::new().with_schema(Arc::new(schema));
        ArrowReaderMetadata::try_new(self.metadata.metadata().clone(), options)
            .map_err(|error| failed(&self.path, error))
    }
}

/// Which rows of a row group are decoded.
enum Rows<'a> {
    All,
    /// Those of a mask: every row is decoded, and each batch filtered.
    Filtered(&'a BooleanArray),
    /// Those of a selection: the others are skipped as [`SELECTION`] says.
    Selected(RowSelection),
}

/// How the rows between the rows kept are passed over: skipped when the runs
/// kept and dropped average at least 8 rows, else decoded and filtered. With
/// 5 % of the people of a file kept, 8 took 12 % fewer instructions than the
/// default of 32, and as many with 1 and 20 %.
const SELECTION: RowSelectionPolicy = RowSelectionPolicy::Auto { threshold: 8 };

/// A dictionary of text as the text, and any other array as it is.
fn undictionaried(array: &ArrayRef) -> Result<ArrayRef> {
    match array.as_any().downcast_ref::<DictionaryArray<UInt32Type>>() {
        Some(coded) => gather(coded.values(), &Picks::codes(coded.keys())),
        None => Ok(array.clone()),
    }
}

/// A column of ids as its codes in `domain`, and any other as it is.
fn encoded(name: &str, array: ArrayRef, domain: Option<&Domain>) -> Result<ArrayRef> {
    let Some(domain) = domain else {
        return Ok(array);
    };
    if array.data_type() != &DataType::Utf8 {
        return Err(Error::Undefined(format!(
            "the column {name} is of {}, and ids are text",
            array.data_type()
        )));
    }
    let codes = domain.encode_array(&array).map_err(|error| match error {
        Error::OutOfRange(message) => Error::OutOfRange(format!("{name}: {message}")),
        error => error,
    })?;
    arrays::array(name, &Column::Factor(codes))
}

/// An array as a column, one of codes as a factor of the ids of `domain`.
fn restored(name: &str, array: &ArrayRef, domain: Option<&Domain>) -> Result<Column<'static>> {
    let column = epistat_arrow::column(name, array.as_ref())?;
    Ok(match (domain, column) {
        (Some(domain), Column::U32(codes)) => Column::Factor(domain.factor(codes)?),
        (_, column) => column,
    })
}

/// Reads the Parquet file at `path` as `spec` asks.
///
/// # Errors
///
/// As [`ParquetFile::open`] and [`ParquetFile::read_row_groups`].
pub fn read_parquet(path: impl AsRef<Path>, spec: &ReadSpec<'_>) -> Result<Table<'static>> {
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
/// [`InputError::Empty`] for row groups of
/// no rows.
pub fn write_parquet(
    table: &Table<'_>,
    path: impl AsRef<Path>,
    row_group_rows: usize,
) -> Result<()> {
    let path = path.as_ref();
    if row_group_rows == 0 {
        return Err(Error::Input(InputError::Empty {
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
    close(sink, path, leaves)
}

/// Writes the footer of the file at `path`.
fn close(sink: ParquetSink<BufferedFile>, path: &Path, leaves: usize) -> Result<()> {
    let file = sink.into_inner().map_err(|error| failed(path, error))?;
    if finish_parquet(file, path, leaves).map_err(|error| failed(path, error))? {
        return Err(refused(
            path,
            "the footer declares the IEEE 754 total column order, which other readers refuse",
        ));
    }
    Ok(())
}

/// A Parquet file written a table at a time, for rows that are not held at
/// once.
///
/// The first table gives the file its columns, and every other table must have
/// them too, by name, order and kind. A row group is cut where `row_group_rows`
/// rows are reached, wherever the tables end.
///
/// ```
/// use epistat_core::Table;
/// use epistat_frame::{ParquetWriter, ReadSpec, read_parquet};
///
/// let folder = tempfile::tempdir()?;
/// let path = folder.path().join("visits.parquet");
/// let mut file = ParquetWriter::create(&path, 1 << 20)?;
/// for year in [2019, 2020] {
///     file.write(&Table::builder().col("year", vec![year; 3]).build()?)?;
/// }
/// file.finish()?;
/// assert_eq!(read_parquet(&path, &ReadSpec::new())?.n_rows(), 6);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct ParquetWriter {
    path: PathBuf,
    state: State,
}

/// A file before and after its first table.
enum State {
    Created(BufferedFile, usize),
    Started(Box<ParquetSink<BufferedFile>>, Schema),
    Failed,
}

impl ParquetWriter {
    /// Creates the file at `path`, compressed with zstd, for row groups of
    /// `row_group_rows` rows.
    ///
    /// # Errors
    ///
    /// [`Error::File`] when the file cannot be created, and
    /// [`InputError::Empty`] for row groups of no rows.
    pub fn create(path: impl AsRef<Path>, row_group_rows: usize) -> Result<Self> {
        let path = path.as_ref();
        if row_group_rows == 0 {
            return Err(Error::Input(InputError::Empty {
                what: "a row group",
            }));
        }
        let file = create_buffered(path).map_err(|error| failed(path, error))?;
        Ok(Self {
            path: path.to_path_buf(),
            state: State::Created(file, row_group_rows),
        })
    }

    /// Appends the rows of `table`.
    ///
    /// # Errors
    ///
    /// [`Error::File`] when `table` does not have the columns of the first
    /// table, or the file cannot be written; it takes no more rows then.
    pub fn write(&mut self, table: &Table<'_>) -> Result<()> {
        let path = &self.path;
        let columns: Vec<(Field, ArrayRef)> = table
            .iter()
            .map(|(name, column)| written(name, column))
            .collect::<Result<_>>()?;
        let (fields, arrays): (Vec<Field>, Vec<ArrayRef>) = columns.into_iter().unzip();
        let own = Schema::new(fields);
        let (mut sink, schema) = match std::mem::replace(&mut self.state, State::Failed) {
            State::Created(file, row_group_rows) => {
                let properties = WriterProperties::builder()
                    .set_compression(Compression::ZSTD(ZstdLevel::default()))
                    .set_max_row_group_row_count(Some(row_group_rows))
                    .build();
                let sink = ParquetSink::try_new(file, Arc::new(own.clone()), properties)
                    .map_err(|error| failed(path, error))?;
                (Box::new(sink), own)
            }
            State::Started(_, schema) if schema != own => {
                return Err(refused(
                    path,
                    format!(
                        "a table of {} follows one of {}",
                        listed(&own),
                        listed(&schema)
                    ),
                ));
            }
            State::Started(sink, schema) => (sink, schema),
            State::Failed => return Err(refused(path, "an earlier write failed")),
        };
        if table.n_rows() > 0 {
            let batch = RecordBatch::try_from_iter(
                schema
                    .fields()
                    .iter()
                    .zip(arrays)
                    .map(|(field, array)| (field.name(), array)),
            )
            .map_err(|error| failed(path, error))?;
            sink.write(&batch).map_err(|error| failed(path, error))?;
        }
        self.state = State::Started(sink, schema);
        Ok(())
    }

    /// Closes the file.
    ///
    /// # Errors
    ///
    /// [`Error::File`] when the file cannot be written, an earlier write
    /// failed, or no table was given, so that the file has no columns.
    pub fn finish(self) -> Result<()> {
        match self.state {
            State::Started(sink, schema) => close(*sink, &self.path, schema.fields().len()),
            State::Created(..) => Err(refused(&self.path, "no table was written")),
            State::Failed => Err(refused(&self.path, "an earlier write failed")),
        }
    }
}

/// The columns of `schema`, for an error.
fn listed(schema: &Schema) -> String {
    let columns: Vec<String> = schema
        .fields()
        .iter()
        .map(|field| format!("{} ({})", field.name(), field.data_type()))
        .collect();
    columns.join(", ")
}
