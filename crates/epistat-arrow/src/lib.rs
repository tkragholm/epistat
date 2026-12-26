//! Apache Arrow record batches as epistat [`Table`]s, and back, without
//! copying either way.
//!
//! [`table`] reads a [`RecordBatch`] into a table that shares the arrays'
//! value, offset and validity buffers by their reference counts. The table
//! borrows nothing: the batch may be dropped, and the table kept, cloned and
//! sent to another thread. [`record_batch`] writes a table, such as a result
//! turned into one, into a batch. A column read from Arrow gives its array
//! back, and one that a table owns lends its memory to the array. [`column()`]
//! and [`array()`] do the same for one column.
//!
//! Text is not checked again on the way: Arrow vouches for the arrays it
//! holds.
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
//! | `Time64`, `Duration` | `I64`, in the unit of the type | no |
//! | `Time32` | `I32`, in the unit of the type | no |
//!
//! Any other type is an error naming the column and its type; a caller who
//! does not need the column leaves it out with `RecordBatch::project`. A
//! `Date64` or a timestamp is refused rather than truncated to days.
//!
//! A null stays a null: the role that reads the column refuses it or says
//! what it means. Dictionaries are checked once, when read: every key a
//! level, and the levels distinct and without nulls.
//!
//! A time of day or a length of time is read as the number the array holds,
//! of seconds, milliseconds, microseconds or nanoseconds. Two such columns are
//! compared only when their Arrow types are of one unit.
//!
//! Written back, a column has the Arrow type of its kind, a time of day that
//! of its number, and text the layout it was read in. Copied are only columns that borrow a caller's slice,
//! booleans held one byte a row, dates that are not `i32` days since
//! 1970-01-01, and factor codes held as `i32`.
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
//! drop(batch);
//! let time = Role::new("time", "time").numeric(&data)?;
//! assert_eq!(time.values(), [5.0, 8.0, 2.5]);
//! let family = Role::new("cluster", "family").code(&data, CodeOrder::Natural)?;
//! assert_eq!(family.codes().values(), [1, 0, 1]);
//!
//! let back = epistat_arrow::record_batch(&data)?;
//! assert_eq!(back.num_columns(), 3);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use core::any::Any;
use core::fmt;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{
    ArrowDictionaryKeyType, ArrowPrimitiveType, Date32Type, DurationMicrosecondType,
    DurationMillisecondType, DurationNanosecondType, DurationSecondType, Float32Type, Float64Type,
    Int8Type, Int16Type, Int32Type, Int64Type, Time32MillisecondType, Time32SecondType,
    Time64MicrosecondType, Time64NanosecondType, UInt8Type, UInt16Type, UInt32Type, UInt64Type,
};
use arrow_array::{
    Array, ArrayRef, BooleanArray, Date32Array, DictionaryArray, GenericStringArray,
    OffsetSizeTrait, PrimitiveArray, RecordBatch, RecordBatchOptions, StringArray, StringViewArray,
};
use arrow_buffer::{
    ArrowNativeType, BooleanBuffer, Buffer, NullBuffer, OffsetBuffer, ScalarBuffer, ToByteSlice,
};
use arrow_schema::{ArrowError, DataType, Field, Schema, TimeUnit};
use bytes::Bytes;
// Types of other crates that the public signatures name, so that a caller
// needs no second dependency, and no second version of one, to use them.
pub use epistat_core::{Classify, Column, Concept, InputError, Table};

use epistat_core::{
    BoolCol, Col, DateCol, FactorCol, Memory, PackedOffsets, PackedText, SharedBits, SharedSlice,
    SharedText, TextCol, TextMemory,
};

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

/// The batch as a table of the same columns, in order, sharing the arrays'
/// buffers.
///
/// # Errors
///
/// [`Error::ColumnType`] for a column of a type the module's table does not
/// list, and [`Error::Input`] with [`InputError::InColumn`] for a column
/// whose text or dictionary does not check, or with
/// [`InputError::DuplicateColumn`] for two columns of one name.
pub fn table(batch: &RecordBatch) -> Result<Table<'static>, Error> {
    let schema = batch.schema_ref();
    let mut columns = Vec::with_capacity(batch.num_columns());
    for (field, array) in schema.fields().iter().zip(batch.columns()) {
        columns.push((field.name().as_str(), column(field.name(), array.as_ref())?));
    }
    Ok(Table::new(columns)?)
}

/// One array as a table column, sharing its buffers; `name` is the column's
/// name in errors.
///
/// # Errors
///
/// As [`table`].
pub fn column(name: &str, array: &dyn Array) -> Result<Column<'static>, Error> {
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

fn read(array: &dyn Array) -> Result<Column<'static>, Unread> {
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
        DataType::Time32(TimeUnit::Second) => Column::I32(primitive::<Time32SecondType>(array)?),
        DataType::Time32(TimeUnit::Millisecond) => {
            Column::I32(primitive::<Time32MillisecondType>(array)?)
        }
        DataType::Time64(TimeUnit::Microsecond) => {
            Column::I64(primitive::<Time64MicrosecondType>(array)?)
        }
        DataType::Time64(TimeUnit::Nanosecond) => {
            Column::I64(primitive::<Time64NanosecondType>(array)?)
        }
        DataType::Duration(unit) => Column::I64(match unit {
            TimeUnit::Second => primitive::<DurationSecondType>(array)?,
            TimeUnit::Millisecond => primitive::<DurationMillisecondType>(array)?,
            TimeUnit::Microsecond => primitive::<DurationMicrosecondType>(array)?,
            TimeUnit::Nanosecond => primitive::<DurationNanosecondType>(array)?,
        }),
        other => return Err(Unread::Type(other.clone())),
    })
}

/// The buffer of a primitive array, as the owner of a column's values.
struct Numbers<N: ArrowNativeType>(ScalarBuffer<N>);

impl<N: ArrowNativeType> SharedSlice<N> for Numbers<N> {
    fn as_slice(&self) -> &[N] {
        &self.0
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// An array's nulls, as the owner of a column's validity bitmap.
struct Nulls(NullBuffer);

impl SharedSlice<u8> for Nulls {
    fn as_slice(&self) -> &[u8] {
        self.0.validity()
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// The bits of a Boolean array, as the owner of a column's values.
struct Flags(BooleanBuffer);

impl SharedSlice<u8> for Flags {
    fn as_slice(&self) -> &[u8] {
        self.0.values()
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// A string array, as the owner of a column's text.
struct Strings<A>(A);

impl<O: OffsetSizeTrait> SharedText for Strings<GenericStringArray<O>> {
    fn len(&self) -> usize {
        Array::len(&self.0)
    }
    fn value(&self, row: usize) -> &str {
        self.0.value(row)
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl SharedText for Strings<StringViewArray> {
    fn len(&self) -> usize {
        Array::len(&self.0)
    }
    fn value(&self, row: usize) -> &str {
        self.0.value(row)
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// An array's nulls as a column takes them.
fn validity(array: &dyn Array) -> Option<SharedBits> {
    let nulls = array.nulls().filter(|nulls| nulls.null_count() > 0)?;
    Some((Arc::new(Nulls(nulls.clone())), nulls.offset()))
}

/// The values of a primitive array with its nulls, shared.
fn primitive<T: ArrowPrimitiveType>(
    array: &dyn Array,
) -> Result<Col<'static, T::Native>, InputError> {
    let values = array.as_primitive::<T>().values().clone();
    Col::shared(Arc::new(Numbers(values)), validity(array))
}

/// The values of a primitive array converted to a wider type, with the
/// array's nulls shared.
fn widened<T: ArrowPrimitiveType, U>(
    array: &dyn Array,
    widen: impl Fn(T::Native) -> U,
) -> Result<Col<'static, U>, InputError> {
    let values = array.as_primitive::<T>().values();
    let widened: Vec<U> = values.iter().map(|&value| widen(value)).collect();
    Col::from_vec(widened).with_shared_validity(validity(array))
}

/// A dictionary whose keys are not 32-bit, with its keys copied to `u32`.
/// A key that does not fit becomes `u32::MAX`, which the factor refuses as
/// naming no level.
fn widened_factor<K: ArrowDictionaryKeyType>(
    array: &dyn Array,
) -> Result<FactorCol<'static>, Unread>
where
    K::Native: TryInto<u32>,
{
    let dictionary: &DictionaryArray<K> = array.as_dictionary::<K>();
    let keys = widened::<K, u32>(dictionary.keys(), |key| key.try_into().unwrap_or(u32::MAX))?;
    Ok(FactorCol::new(keys, levels(dictionary.values().as_ref())?)?)
}

fn boolean(array: &BooleanArray) -> Result<BoolCol<'static>, InputError> {
    let values = array.values().clone();
    let offset = values.offset();
    BoolCol::shared(
        (Arc::new(Flags(values)), offset),
        validity(array),
        array.len(),
    )
}

/// A dictionary's values as levels: text, or an error that keeps the
/// dictionary's type out of a table.
fn levels(values: &dyn Array) -> Result<TextCol<'static>, Unread> {
    match values.data_type() {
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => Ok(text(values)?),
        other => Err(Unread::Type(DataType::Dictionary(
            Box::new(DataType::Int32),
            Box::new(other.clone()),
        ))),
    }
}

/// A `Utf8`, `LargeUtf8` or `Utf8View` array as text, shared.
fn text(array: &dyn Array) -> Result<TextCol<'static>, InputError> {
    let text: Arc<dyn SharedText> = match array.data_type() {
        DataType::LargeUtf8 => Arc::new(Strings(array.as_string::<i64>().clone())),
        DataType::Utf8View => Arc::new(Strings(array.as_string_view().clone())),
        _ => Arc::new(Strings(array.as_string::<i32>().clone())),
    };
    TextCol::shared(text, validity(array))
}

/// The table as a record batch of the same columns, in order, sharing the
/// memory of every column that does not borrow it; see [`array()`].
///
/// # Errors
///
/// As [`array()`].
pub fn record_batch(table: &Table<'_>) -> Result<RecordBatch, Error> {
    let mut fields = Vec::with_capacity(table.n_columns());
    let mut arrays: Vec<ArrayRef> = Vec::with_capacity(table.n_columns());
    for (name, column) in table.iter() {
        let array = array(name, column)?;
        fields.push(Field::new(
            name,
            array.data_type().clone(),
            column.null_count() > 0,
        ));
        arrays.push(array);
    }
    let options = RecordBatchOptions::new().with_row_count(Some(table.n_rows()));
    RecordBatch::try_new_with_options(Arc::new(Schema::new(fields)), arrays, &options)
        .map_err(Error::Arrow)
}

/// One table column as an Arrow array; `name` is the column's name in errors.
///
/// Numbers get the Arrow type of their kind, factors become dictionaries
/// with `UInt32` keys over their levels, dates `Date32` in Unix days, and
/// text `Utf8`, or the layout it was read in. Text a table owns that is
/// longer than `i32::MAX` bytes becomes `LargeUtf8`.
///
/// # Errors
///
/// [`Error::Input`] with [`InputError::Domain`] for a date beyond the range
/// of `Date32`, about 5.8 million years from 1970, and [`Error::Arrow`] if
/// Arrow refuses the array.
pub fn array(name: &str, column: &Column<'_>) -> Result<ArrayRef, Error> {
    Ok(match column {
        Column::F64(col) => numbers::<Float64Type>(col),
        Column::I32(col) => numbers::<Int32Type>(col),
        Column::I64(col) => numbers::<Int64Type>(col),
        Column::U32(col) => numbers::<UInt32Type>(col),
        Column::U64(col) => numbers::<UInt64Type>(col),
        Column::Bool(col) => Arc::new(BooleanArray::new(
            match col.bits_memory() {
                Some((bits, offset)) => boolean_buffer(bits, offset, col.len()),
                None => BooleanBuffer::from(col.to_col().values()),
            },
            nulls(col.validity_memory(), col.len()),
        )),
        Column::Text(col) => strings(col)?,
        Column::Factor(col) => {
            let codes = col.codes();
            let keys = PrimitiveArray::<UInt32Type>::new(
                scalars(codes.memory()),
                nulls(codes.validity_memory(), codes.len()),
            );
            Arc::new(DictionaryArray::try_new(keys, strings(col.levels())?).map_err(Error::Arrow)?)
        }
        Column::Date(col) => match col.raw_i32() {
            Some(days) => numbers::<Date32Type>(days),
            None => Arc::new(days(name, col)?),
        },
        other => {
            return Err(Error::ColumnType {
                column: name.to_owned(),
                data_type: other.kind().to_string(),
            });
        }
    })
}

/// A vector or a string that a column owns, lent to an Arrow buffer.
struct Lent<T>(T);

impl<N: ArrowNativeType> AsRef<[u8]> for Lent<Arc<Vec<N>>> {
    fn as_ref(&self) -> &[u8] {
        self.0.as_slice().to_byte_slice()
    }
}

impl<N: ArrowNativeType> AsRef<[u8]> for Lent<Arc<dyn SharedSlice<N>>> {
    fn as_ref(&self) -> &[u8] {
        self.0.as_slice().to_byte_slice()
    }
}

/// The text of a [`PackedText`].
struct LentText(Arc<PackedText>);

impl AsRef<[u8]> for LentText {
    fn as_ref(&self) -> &[u8] {
        self.0.as_str().as_bytes()
    }
}

/// The offsets of a [`PackedText`].
struct LentOffsets(Arc<PackedText>);

impl AsRef<[u8]> for LentOffsets {
    fn as_ref(&self) -> &[u8] {
        match self.0.offsets() {
            PackedOffsets::I32(offsets) => offsets.to_byte_slice(),
            PackedOffsets::I64(offsets) => offsets.to_byte_slice(),
        }
    }
}

fn lent(owner: impl AsRef<[u8]> + Send + Sync + 'static) -> Buffer {
    Buffer::from(Bytes::from_owner(owner))
}

/// A column's values as an Arrow buffer: Arrow's own given back, a vector
/// lent, a caller's slice copied.
fn scalars<N: ArrowNativeType>(memory: Memory<'_, N>) -> ScalarBuffer<N> {
    match memory {
        Memory::Borrowed(values) => ScalarBuffer::from(values.to_vec()),
        Memory::Owned(values) => ScalarBuffer::from(lent(Lent(values))),
        Memory::Shared(owner) => match owner.as_any().downcast_ref::<Numbers<N>>() {
            Some(numbers) => numbers.0.clone(),
            None => ScalarBuffer::from(lent(Lent(owner))),
        },
    }
}

/// A number column as an array of the Arrow type `T`.
fn numbers<T: ArrowPrimitiveType>(col: &Col<'_, T::Native>) -> ArrayRef {
    Arc::new(PrimitiveArray::<T>::new(
        scalars(col.memory()),
        nulls(col.validity_memory(), col.len()),
    ))
}

/// The `len` bits of `memory` from bit `offset` on.
fn boolean_buffer(memory: Memory<'_, u8>, offset: usize, len: usize) -> BooleanBuffer {
    let bytes = match memory {
        Memory::Borrowed(bytes) => Buffer::from_slice_ref(bytes),
        Memory::Owned(bytes) => lent(Lent(bytes)),
        Memory::Shared(owner) => match owner.as_any().downcast_ref::<Flags>() {
            Some(flags) => flags.0.inner().clone(),
            None => lent(Lent(owner)),
        },
    };
    BooleanBuffer::new(bytes, offset, len)
}

/// A column's validity as Arrow's nulls.
fn nulls(memory: Option<(Memory<'_, u8>, usize)>, len: usize) -> Option<NullBuffer> {
    let (memory, offset) = memory?;
    if let Memory::Shared(owner) = &memory
        && let Some(Nulls(nulls)) = owner.as_any().downcast_ref::<Nulls>()
        && (nulls.offset(), nulls.len()) == (offset, len)
    {
        return Some(nulls.clone());
    }
    Some(NullBuffer::new(boolean_buffer(memory, offset, len)))
}

/// A text column as a string array.
fn strings(col: &TextCol<'_>) -> Result<ArrayRef, Error> {
    let nulls = nulls(col.validity_memory(), col.len());
    match col.memory() {
        TextMemory::Shared(owner) => {
            let any = owner.as_any();
            let read = if let Some(Strings(array)) = any.downcast_ref::<Strings<StringArray>>() {
                same_nulls(array, nulls.as_ref())
            } else if let Some(Strings(array)) =
                any.downcast_ref::<Strings<GenericStringArray<i64>>>()
            {
                same_nulls(array, nulls.as_ref())
            } else if let Some(Strings(array)) = any.downcast_ref::<Strings<StringViewArray>>() {
                same_nulls(array, nulls.as_ref())
            } else {
                None
            };
            Ok(read.unwrap_or_else(|| Arc::new(col.iter().collect::<StringArray>())))
        }
        TextMemory::Owned(text) => {
            let bytes = lent(LentText(Arc::clone(&text)));
            let offsets = lent(LentOffsets(Arc::clone(&text)));
            Ok(match text.offsets() {
                PackedOffsets::I32(_) => Arc::new(packed::<i32>(offsets, bytes, nulls)?),
                PackedOffsets::I64(_) => Arc::new(packed::<i64>(offsets, bytes, nulls)?),
            })
        }
        TextMemory::Borrowed => Ok(Arc::new(col.iter().collect::<StringArray>())),
    }
}

/// `array` when its nulls are `nulls`, which they are unless the column was
/// given others after it was read.
fn same_nulls<A: Array + Clone + 'static>(
    array: &A,
    nulls: Option<&NullBuffer>,
) -> Option<ArrayRef> {
    let same = match (array.nulls(), nulls) {
        (Some(own), Some(nulls)) => {
            own.offset() == nulls.offset() && own.buffer().ptr_eq(nulls.buffer())
        }
        (own, None) => own.is_none_or(|own| own.null_count() == 0),
        (None, Some(_)) => false,
    };
    same.then(|| Arc::new(array.clone()) as ArrayRef)
}

/// The string array of a packed text's two buffers, which Arrow checks.
fn packed<O: OffsetSizeTrait>(
    offsets: Buffer,
    bytes: Buffer,
    nulls: Option<NullBuffer>,
) -> Result<GenericStringArray<O>, Error> {
    let offsets = OffsetBuffer::new(ScalarBuffer::from(offsets));
    GenericStringArray::try_new(offsets, bytes, nulls).map_err(Error::Arrow)
}

/// Dates that are not already `i32` Unix days, as `Date32`.
fn days(name: &str, col: &DateCol<'_>) -> Result<Date32Array, Error> {
    let days = col.unix_days();
    let mut values = Vec::with_capacity(days.len());
    for (row, day) in days.iter().enumerate() {
        values.push(i32::try_from(day.unwrap_or_default()).map_err(|_| {
            Error::Input(InputError::InColumn {
                name: name.to_owned(),
                error: Box::new(InputError::Domain {
                    what: "days",
                    value: day.unwrap_or_default() as f64,
                    domain: "the days an Arrow Date32 holds",
                    row: Some(row),
                }),
            })
        })?);
    }
    Ok(Date32Array::new(
        ScalarBuffer::from(values),
        nulls(days.validity_memory(), days.len()),
    ))
}
