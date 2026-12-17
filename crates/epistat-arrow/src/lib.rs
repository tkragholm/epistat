//! Apache Arrow record batches as epistat [`Table`]s, and back.
//!
//! [`table`] reads a [`RecordBatch`] into a table that borrows the arrays'
//! value, offset and validity buffers, so the batch must outlive the table
//! as a slice must outlive a borrow of it. [`record_batch`] writes a table,
//! such as a result turned into one, into a batch, moving the columns it
//! owns into Arrow buffers.
//!
//! This is the one epistat crate that depends on `arrow-array`, so that an
//! Arrow major release touches this crate and no other.
//!
//! # Types
//!
//! | Arrow type | column | copied |
//! |---|---|---|
//! | `Float64`, `Int32`, `Int64`, `UInt32`, `UInt64` | the same | no |
//! | `Float32` | `F64` | yes, exactly |
//! | `Int8`, `Int16` | `I32` | yes, exactly |
//! | `UInt8`, `UInt16` | `U32` | yes, exactly |
//! | `Boolean` | `Bool`, bit-packed | no |
//! | `Utf8`, `LargeUtf8`, `Utf8View` | `Text` | no |
//! | `Dictionary` of `Int32` or `UInt32` keys over text | `Factor` | no |
//! | `Dictionary` of other integer keys over text | `Factor` | the keys |
//! | `Date32` | `Date`, Unix days | no |
//!
//! Any other type is an error naming the column and its type; a caller who
//! does not need the column leaves it out with `RecordBatch::project`. A
//! `Date64` or a timestamp is refused rather than truncated to days.
//!
//! A null stays a null: the role that reads the column refuses it or says
//! what it means. Text and dictionaries are checked once, when read: offsets
//! in order and within their bytes, every value UTF-8, every key a level,
//! and the levels distinct and without nulls.
//!
//! ```
//! use std::sync::Arc;
//!
//! use arrow_array::{Float64Array, Int32Array, RecordBatch, StringArray};
//! use epistat_core::role::Role;
//! use epistat_core::CodeOrder;
//!
//! let batch = RecordBatch::try_from_iter([
//!     ("time", Arc::new(Float64Array::from(vec![5.0, 8.0, 2.5])) as _),
//!     ("status", Arc::new(Int32Array::from(vec![1, 0, 1])) as _),
//!     ("family", Arc::new(StringArray::from(vec!["b", "a", "b"])) as _),
//! ])?;
//! let data = epistat_arrow::table(&batch)?;
//! let time = Role::new("time", "time").numeric(&data)?;
//! assert!(time.is_borrowed());
//! let family = Role::new("cluster", "family").code(&data, CodeOrder::Natural)?;
//! assert_eq!(family.codes().values(), [1, 0, 1]);
//!
//! let back = epistat_arrow::record_batch(data)?;
//! assert_eq!(back.num_columns(), 3);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use core::fmt;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{
    ArrowDictionaryKeyType, ArrowPrimitiveType, Date32Type, Float32Type, Float64Type, Int8Type,
    Int16Type, Int32Type, Int64Type, UInt8Type, UInt16Type, UInt32Type, UInt64Type,
};
use arrow_array::{
    Array, ArrayRef, BooleanArray, Date32Array, DictionaryArray, Float64Array, Int32Array,
    Int64Array, PrimitiveArray, RecordBatch, RecordBatchOptions, StringArray, UInt32Array,
    UInt64Array,
};
use arrow_buffer::{BooleanBuffer, Buffer, NullBuffer, ScalarBuffer};
use arrow_schema::{ArrowError, DataType, Field, Schema};
// Types of other crates that the public signatures name, so that a caller
// needs no second dependency, and no second version of one, to use them.
pub use epistat_core::{Classify, Column, Concept, InputError, Table};

use epistat_core::{BoolCol, Col, DateCol, FactorCol, TextCol};

/// Why a record batch could not be read, or a table not written.
#[non_exhaustive]
#[derive(Debug)]
pub enum Error {
    /// A column's buffers or values are not what its type promises, or the
    /// table cannot be made; its concept is that of the [`InputError`].
    Input(InputError),
    /// `input.column_kind`: a column of an Arrow type no table column holds.
    ColumnType {
        /// The column.
        column: String,
        /// Its Arrow type, as Arrow prints it.
        data_type: String,
    },
    /// `input.length`: Arrow refused the arrays written from a table.
    Arrow(ArrowError),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Input(error) => error.fmt(f),
            Self::ColumnType { column, data_type } => write!(
                f,
                "column \"{column}\" is of the Arrow type {data_type}, which a table does not \
                 hold; cast it or leave it out of the batch"
            ),
            Self::Arrow(error) => write!(f, "Arrow refused the batch: {error}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Input(error) => Some(error),
            Self::Arrow(error) => Some(error),
            Self::ColumnType { .. } => None,
        }
    }
}

impl Classify for Error {
    fn code(&self) -> Concept {
        match self {
            Self::Input(error) => error.code(),
            Self::ColumnType { .. } => Concept::ColumnKind,
            Self::Arrow(_) => Concept::Length,
        }
    }

    fn origin(&self) -> &'static str {
        match self {
            Self::Input(error) => error.origin(),
            Self::ColumnType { .. } | Self::Arrow(_) => "epistat-arrow",
        }
    }
}

impl From<InputError> for Error {
    fn from(error: InputError) -> Self {
        Self::Input(error)
    }
}

/// The batch as a table of the same columns, in order, borrowing the
/// arrays' buffers.
///
/// # Errors
///
/// [`Error::ColumnType`] for a column of a type the module's table does not
/// list, and [`Error::Input`] with [`InputError::InColumn`] for a column
/// whose text or dictionary does not check, or with
/// [`InputError::DuplicateColumn`] for two columns of one name.
pub fn table(batch: &RecordBatch) -> Result<Table<'_>, Error> {
    let schema = batch.schema_ref();
    let mut columns = Vec::with_capacity(batch.num_columns());
    for (field, array) in schema.fields().iter().zip(batch.columns()) {
        columns.push((field.name().as_str(), column(field.name(), array.as_ref())?));
    }
    Ok(Table::new(columns)?)
}

/// One array as a table column, borrowing its buffers; `name` is the
/// column's name in errors.
///
/// # Errors
///
/// As [`table`].
pub fn column<'a>(name: &str, array: &'a dyn Array) -> Result<Column<'a>, Error> {
    read(array).map_err(|error| match error {
        Unread::Input(error) => Error::Input(InputError::InColumn {
            name: name.to_owned(),
            error: Box::new(error),
        }),
        Unread::Type(data_type) => Error::ColumnType {
            column: name.to_owned(),
            data_type: data_type.to_string(),
        },
    })
}

/// Why one array could not be read, before the column's name is known.
enum Unread {
    Input(InputError),
    Type(DataType),
}

impl From<InputError> for Unread {
    fn from(error: InputError) -> Self {
        Self::Input(error)
    }
}

fn read(array: &dyn Array) -> Result<Column<'_>, Unread> {
    Ok(match array.data_type() {
        DataType::Float64 => Column::F64(primitive::<Float64Type>(array)?),
        DataType::Int32 => Column::I32(primitive::<Int32Type>(array)?),
        DataType::Int64 => Column::I64(primitive::<Int64Type>(array)?),
        DataType::UInt32 => Column::U32(primitive::<UInt32Type>(array)?),
        DataType::UInt64 => Column::U64(primitive::<UInt64Type>(array)?),
        DataType::Float32 => Column::F64(widened::<Float32Type, f64>(array, f64::from)?),
        DataType::Int8 => Column::I32(widened::<Int8Type, i32>(array, i32::from)?),
        DataType::Int16 => Column::I32(widened::<Int16Type, i32>(array, i32::from)?),
        DataType::UInt8 => Column::U32(widened::<UInt8Type, u32>(array, u32::from)?),
        DataType::UInt16 => Column::U32(widened::<UInt16Type, u32>(array, u32::from)?),
        DataType::Boolean => Column::Bool(boolean(array.as_boolean())?),
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => Column::Text(text(array)?),
        DataType::Dictionary(key, _) => Column::Factor(match key.as_ref() {
            DataType::Int32 => {
                let dictionary = array.as_dictionary::<Int32Type>();
                FactorCol::from_i32(
                    primitive::<Int32Type>(dictionary.keys())?,
                    levels(dictionary.values().as_ref())?,
                )?
            }
            DataType::UInt32 => {
                let dictionary = array.as_dictionary::<UInt32Type>();
                FactorCol::new(
                    primitive::<UInt32Type>(dictionary.keys())?,
                    levels(dictionary.values().as_ref())?,
                )?
            }
            DataType::Int8 => widened_factor::<Int8Type>(array)?,
            DataType::Int16 => widened_factor::<Int16Type>(array)?,
            DataType::Int64 => widened_factor::<Int64Type>(array)?,
            DataType::UInt8 => widened_factor::<UInt8Type>(array)?,
            DataType::UInt16 => widened_factor::<UInt16Type>(array)?,
            DataType::UInt64 => widened_factor::<UInt64Type>(array)?,
            _ => return Err(Unread::Type(array.data_type().clone())),
        }),
        DataType::Date32 => Column::Date(DateCol::unix_i32(primitive::<Date32Type>(array)?)),
        other => return Err(Unread::Type(other.clone())),
    })
}

/// The values of a primitive array with its nulls, borrowed.
fn primitive<T: ArrowPrimitiveType>(array: &dyn Array) -> Result<Col<'_, T::Native>, InputError> {
    let array: &PrimitiveArray<T> = array.as_primitive::<T>();
    let values: &[T::Native] = array.values();
    match array.nulls() {
        None => Ok(Col::new(values)),
        Some(nulls) => {
            Col::from_arrow(values, Some(nulls.validity()), nulls.offset(), values.len())
        }
    }
}

/// The values of a primitive array converted to a wider type, with the
/// array's nulls borrowed.
fn widened<T: ArrowPrimitiveType, U>(
    array: &dyn Array,
    widen: impl Fn(T::Native) -> U,
) -> Result<Col<'_, U>, InputError> {
    let array: &PrimitiveArray<T> = array.as_primitive::<T>();
    let values: Vec<U> = array.values().iter().map(|&value| widen(value)).collect();
    match array.nulls() {
        None => Ok(Col::from_vec(values)),
        Some(nulls) => Col::from_vec_with_validity(values, Some(nulls.validity()), nulls.offset()),
    }
}

/// A dictionary whose keys are not 32-bit, with its keys copied to `u32`.
/// A key that does not fit becomes `u32::MAX`, which the factor refuses as
/// naming no level.
fn widened_factor<K: ArrowDictionaryKeyType>(array: &dyn Array) -> Result<FactorCol<'_>, Unread>
where
    K::Native: TryInto<u32>,
{
    let dictionary: &DictionaryArray<K> = array.as_dictionary::<K>();
    let keys = widened::<K, u32>(dictionary.keys(), |key| key.try_into().unwrap_or(u32::MAX))?;
    Ok(FactorCol::new(keys, levels(dictionary.values().as_ref())?)?)
}

fn boolean(array: &BooleanArray) -> Result<BoolCol<'_>, InputError> {
    let values = array.values();
    let (validity, validity_offset) = array
        .nulls()
        .map_or((None, 0), |nulls| (Some(nulls.validity()), nulls.offset()));
    BoolCol::from_arrow(
        values.values(),
        values.offset(),
        validity,
        validity_offset,
        array.len(),
    )
}

/// A dictionary's values as levels: text, or an error that keeps the
/// dictionary's type out of a table.
fn levels(values: &dyn Array) -> Result<TextCol<'_>, Unread> {
    match values.data_type() {
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => Ok(text(values)?),
        other => Err(Unread::Type(DataType::Dictionary(
            Box::new(DataType::Int32),
            Box::new(other.clone()),
        ))),
    }
}

/// A `Utf8`, `LargeUtf8` or `Utf8View` array as text, borrowed.
fn text(array: &dyn Array) -> Result<TextCol<'_>, InputError> {
    let (validity, offset) = array
        .nulls()
        .map_or((None, 0), |nulls| (Some(nulls.validity()), nulls.offset()));
    match array.data_type() {
        DataType::LargeUtf8 => {
            let array = array.as_string::<i64>();
            TextCol::from_arrow_large(
                array.value_offsets(),
                array.values().as_slice(),
                validity,
                offset,
            )
        }
        DataType::Utf8View => {
            let array = array.as_string_view();
            let buffers = array.data_buffers().iter().map(Buffer::as_slice).collect();
            TextCol::from_arrow_views(array.views().inner().as_slice(), buffers, validity, offset)
        }
        _ => {
            let array = array.as_string::<i32>();
            TextCol::from_arrow(
                array.value_offsets(),
                array.values().as_slice(),
                validity,
                offset,
            )
        }
    }
}

/// The table as a record batch of the same columns, in order.
///
/// A number column that the table owns and that no clone shares moves its
/// vector into the Arrow buffer; any other column is copied. Factors become
/// dictionaries with `UInt32` keys over `Utf8` levels, text becomes `Utf8`
/// and dates become `Date32` in Unix days.
///
/// # Errors
///
/// [`Error::Input`] with [`InputError::Domain`] for a date beyond the range
/// of `Date32`, about 5.8 million years from 1970, and [`Error::Arrow`] if
/// Arrow refuses the arrays.
pub fn record_batch(table: Table<'_>) -> Result<RecordBatch, Error> {
    let n_rows = table.n_rows();
    let mut fields = Vec::with_capacity(table.n_columns());
    let mut arrays: Vec<ArrayRef> = Vec::with_capacity(table.n_columns());
    for (name, column) in table.into_columns() {
        let nullable = column.null_count() > 0;
        let array = write(&name, column)?;
        fields.push(Field::new(&*name, array.data_type().clone(), nullable));
        arrays.push(array);
    }
    let options = RecordBatchOptions::new().with_row_count(Some(n_rows));
    RecordBatch::try_new_with_options(Arc::new(Schema::new(fields)), arrays, &options)
        .map_err(Error::Arrow)
}

fn write(name: &str, column: Column<'_>) -> Result<ArrayRef, Error> {
    Ok(match column {
        Column::F64(col) => {
            let nulls = nulls(&col);
            Arc::new(Float64Array::new(
                ScalarBuffer::from(col.into_values()),
                nulls,
            ))
        }
        Column::I32(col) => {
            let nulls = nulls(&col);
            Arc::new(Int32Array::new(
                ScalarBuffer::from(col.into_values()),
                nulls,
            ))
        }
        Column::I64(col) => {
            let nulls = nulls(&col);
            Arc::new(Int64Array::new(
                ScalarBuffer::from(col.into_values()),
                nulls,
            ))
        }
        Column::U32(col) => {
            let nulls = nulls(&col);
            Arc::new(UInt32Array::new(
                ScalarBuffer::from(col.into_values()),
                nulls,
            ))
        }
        Column::U64(col) => {
            let nulls = nulls(&col);
            Arc::new(UInt64Array::new(
                ScalarBuffer::from(col.into_values()),
                nulls,
            ))
        }
        Column::Bool(col) => Arc::new(col.iter().collect::<BooleanArray>()),
        Column::Text(col) => Arc::new(col.iter().collect::<StringArray>()),
        Column::Factor(col) => {
            let codes = col.codes();
            let nulls = nulls(&codes);
            let keys = UInt32Array::new(ScalarBuffer::from(codes.into_values()), nulls);
            let levels: StringArray = col.levels().iter().collect();
            Arc::new(DictionaryArray::try_new(keys, Arc::new(levels)).map_err(Error::Arrow)?)
        }
        Column::Date(col) => {
            let days = col.unix_days();
            let nulls = nulls(&days);
            let mut values = Vec::with_capacity(days.len());
            for (row, (&day, valid)) in days
                .values()
                .iter()
                .zip((0..days.len()).map(|row| days.is_valid(row)))
                .enumerate()
            {
                let day = if valid {
                    i32::try_from(day).map_err(|_| {
                        Error::Input(InputError::InColumn {
                            name: name.to_owned(),
                            error: Box::new(InputError::Domain {
                                what: "days",
                                value: day as f64,
                                domain: "the days an Arrow Date32 holds",
                                row: Some(row),
                            }),
                        })
                    })?
                } else {
                    0
                };
                values.push(day);
            }
            Arc::new(Date32Array::new(ScalarBuffer::from(values), nulls))
        }
        other => {
            return Err(Error::ColumnType {
                column: name.to_owned(),
                data_type: other.kind().to_string(),
            });
        }
    })
}

/// A column's nulls as an Arrow null buffer, its bits copied.
fn nulls<T>(col: &Col<'_, T>) -> Option<NullBuffer> {
    col.validity().map(|(bytes, offset)| {
        NullBuffer::new(BooleanBuffer::new(
            Buffer::from_slice_ref(bytes),
            offset,
            col.len(),
        ))
    })
}
