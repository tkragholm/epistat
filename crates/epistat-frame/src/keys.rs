//! Key columns encoded for hashing and equality.
//!
//! One key column of numbers, codes or dates takes a direct path: its value's
//! bits are the key. One text column is read in place: its bytes are the key,
//! and nothing is copied. Anything else is row-encoded with `arrow-row`, so
//! that several columns compare and hash as one byte string; a long table is
//! encoded by morsel across the pool, which gives each row the bytes a single
//! encoding would. Floats are made canonical first (see [`crate::canon`]), so
//! -0.0 meets 0.0 and every NaN meets every other NaN. A null is a value of
//! its own: equal to null, unequal to everything else. Hashes use a fixed
//! seed, so they are the same on every run and platform.

use std::cmp::Ordering;
use std::hash::BuildHasher;

use arrow_array::cast::AsArray;
use arrow_array::types::{Date32Type, Float64Type, Int32Type, Int64Type, UInt32Type, UInt64Type};
use arrow_array::{Array, ArrayRef, ArrowPrimitiveType, OffsetSizeTrait};
use arrow_buffer::{Buffer, NullBuffer, OffsetBuffer, ScalarBuffer};
use arrow_row::{Row, RowConverter, Rows, SortField};
use arrow_schema::DataType;
use foldhash::fast::FixedState;
use rayon::prelude::*;

use crate::canon::canonical;
use crate::error::Result;
use crate::parallel::{morsels, split};

const SEED: u64 = 0x6672_616d_6573_2d31;
const NULL_HASH: u64 = 0x9e37_79b9_7f4a_7c15;

/// The fixed-seed hash of a key.
#[inline]
fn hash_of<K: std::hash::Hash>(key: K) -> u64 {
    FixedState::with_seed(SEED).hash_one(key)
}

/// Encoded key columns.
pub(crate) struct Keys {
    repr: Repr,
    /// Rows where any key column is null.
    nulls: Option<NullBuffer>,
    len: usize,
}

enum Repr {
    Direct(Native),
    /// The offsets and bytes of one text column.
    Text(OffsetBuffer<i32>, Buffer),
    LargeText(OffsetBuffer<i64>, Buffer),
    /// Row-encoded keys, in parts of `morsel` rows each.
    Rows(Vec<Rows>, usize),
}

/// The bytes of the value at `row` of a text column.
#[inline]
fn bytes_at<'a, O: OffsetSizeTrait>(
    offsets: &OffsetBuffer<O>,
    values: &'a Buffer,
    row: usize,
) -> &'a [u8] {
    &values[offsets[row].as_usize()..offsets[row + 1].as_usize()]
}

/// The key of one column read in place, `None` for a type that has to be
/// row-encoded.
fn in_place(column: &ArrayRef) -> Option<Repr> {
    if let Some(values) = Native::of(column) {
        return Some(Repr::Direct(values));
    }
    match column.data_type() {
        DataType::Utf8 => {
            let text = column.as_string::<i32>();
            Some(Repr::Text(text.offsets().clone(), text.values().clone()))
        }
        DataType::LargeUtf8 => {
            let text = column.as_string::<i64>();
            Some(Repr::LargeText(
                text.offsets().clone(),
                text.values().clone(),
            ))
        }
        _ => None,
    }
}

/// The values of one number, code or date column, read in place.
pub(crate) enum Native {
    I32(ScalarBuffer<i32>),
    I64(ScalarBuffer<i64>),
    U32(ScalarBuffer<u32>),
    U64(ScalarBuffer<u64>),
    F64(ScalarBuffer<f64>),
}

fn values_of<T: ArrowPrimitiveType>(array: &ArrayRef) -> ScalarBuffer<T::Native> {
    array.as_primitive::<T>().values().clone()
}

impl Native {
    /// The values of `array`, a date as its days; `None` for text and
    /// booleans.
    pub(crate) fn of(array: &ArrayRef) -> Option<Self> {
        Some(match array.data_type() {
            DataType::Int32 => Self::I32(values_of::<Int32Type>(array)),
            DataType::Date32 => Self::I32(values_of::<Date32Type>(array)),
            DataType::Int64 => Self::I64(values_of::<Int64Type>(array)),
            DataType::UInt32 => Self::U32(values_of::<UInt32Type>(array)),
            DataType::UInt64 => Self::U64(values_of::<UInt64Type>(array)),
            DataType::Float64 => Self::F64(values_of::<Float64Type>(array)),
            _ => return None,
        })
    }

    /// The value at `row` as a key's bits: an integer sign-extended to 64
    /// bits, a float its own bits.
    #[inline]
    pub(crate) fn bits(&self, row: usize) -> u64 {
        match self {
            Self::I32(values) => i64::from(values[row]).cast_unsigned(),
            Self::I64(values) => values[row].cast_unsigned(),
            Self::U32(values) => u64::from(values[row]),
            Self::U64(values) => values[row],
            Self::F64(values) => values[row].to_bits(),
        }
    }
}

/// The rows where any of `columns` is null.
pub(crate) fn null_union(columns: &[ArrayRef]) -> Option<NullBuffer> {
    columns.iter().fold(None, |nulls, column| {
        NullBuffer::union(nulls.as_ref(), column.nulls())
    })
}

/// `columns` row-encoded by `converter`, by morsel across the pool when the
/// table is worth splitting.
fn encoded(converter: &RowConverter, columns: &[ArrayRef], len: usize) -> Result<Repr> {
    let Some(morsel) = split(len) else {
        let rows = converter.convert_columns(columns)?;
        return Ok(Repr::Rows(vec![rows], len.max(1)));
    };
    let parts: Vec<_> = morsels(len, morsel)
        .into_par_iter()
        .map(|range| {
            let sliced: Vec<ArrayRef> = columns
                .iter()
                .map(|column| column.slice(range.start, range.len()))
                .collect();
            converter.convert_columns(&sliced)
        })
        .collect::<Result<_, _>>()?;
    Ok(Repr::Rows(parts, morsel))
}

impl Keys {
    /// Numbers as keys.
    pub(crate) fn direct(values: Native, nulls: Option<NullBuffer>, len: usize) -> Self {
        Self {
            repr: Repr::Direct(values),
            nulls,
            len,
        }
    }

    /// The key at `row` against the key at `other`, in an order of the keys
    /// that is one of the encoding and not of the values.
    #[inline]
    pub(crate) fn cmp(&self, row: usize, other: usize) -> Ordering {
        if let Repr::Rows(parts, morsel) = &self.repr {
            return Self::row(parts, *morsel, row).cmp(&Self::row(parts, *morsel, other));
        }
        match (self.is_null(row), self.is_null(other)) {
            (false, false) => match &self.repr {
                Repr::Direct(values) => values.bits(row).cmp(&values.bits(other)),
                Repr::Text(at, text) => bytes_at(at, text, row).cmp(bytes_at(at, text, other)),
                Repr::LargeText(at, text) => bytes_at(at, text, row).cmp(bytes_at(at, text, other)),
                Repr::Rows(..) => unreachable!("answered above"),
            },
            (null, other_null) => other_null.cmp(&null),
        }
    }

    /// Encodes `columns`, all of `len` rows, as keys.
    pub(crate) fn encode(columns: &[ArrayRef], len: usize) -> Result<Self> {
        let canon: Vec<ArrayRef> = columns.iter().map(canonical).collect();
        Self::with_converter(&canon, len, &mut None)
    }

    /// Encodes two sides whose columns have equal types pairwise, so that a key
    /// of one side can be compared with a key of the other.
    pub(crate) fn encode_pair(
        left: &[ArrayRef],
        left_len: usize,
        right: &[ArrayRef],
        right_len: usize,
    ) -> Result<(Self, Self)> {
        let left: Vec<ArrayRef> = left.iter().map(canonical).collect();
        let right: Vec<ArrayRef> = right.iter().map(canonical).collect();
        let mut converter = None;
        Ok((
            Self::with_converter(&left, left_len, &mut converter)?,
            Self::with_converter(&right, right_len, &mut converter)?,
        ))
    }

    /// Encodes canonical columns, with the converter of an earlier call when
    /// there is one.
    fn with_converter(
        columns: &[ArrayRef],
        len: usize,
        converter: &mut Option<RowConverter>,
    ) -> Result<Self> {
        let repr = match columns {
            [column] => in_place(column),
            _ => None,
        };
        let repr = match (repr, converter) {
            (Some(repr), _) => repr,
            (None, Some(converter)) => encoded(converter, columns, len)?,
            (None, converter) => {
                let fields = columns
                    .iter()
                    .map(|column| SortField::new(column.data_type().clone()))
                    .collect();
                encoded(converter.insert(RowConverter::new(fields)?), columns, len)?
            }
        };
        Ok(Self {
            repr,
            nulls: null_union(columns),
            len,
        })
    }

    /// The row-encoded key at `row`.
    #[inline]
    fn row(parts: &[Rows], morsel: usize, row: usize) -> Row<'_> {
        parts[row / morsel].row(row % morsel)
    }

    /// The number of keys.
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// Whether any key column is null at `row`.
    #[inline]
    pub(crate) fn is_null(&self, row: usize) -> bool {
        self.nulls.as_ref().is_some_and(|nulls| nulls.is_null(row))
    }

    /// Whether some key holds a null.
    pub(crate) fn has_nulls(&self) -> bool {
        self.nulls
            .as_ref()
            .is_some_and(|nulls| nulls.null_count() > 0)
    }

    /// The hash of the key at `row`.
    #[inline]
    pub(crate) fn hash(&self, row: usize) -> u64 {
        if let Repr::Rows(parts, morsel) = &self.repr {
            return hash_of(Self::row(parts, *morsel, row).as_ref());
        }
        if self.is_null(row) {
            return NULL_HASH;
        }
        match &self.repr {
            Repr::Direct(values) => hash_of(values.bits(row)),
            Repr::Text(offsets, values) => hash_of(bytes_at(offsets, values, row)),
            Repr::LargeText(offsets, values) => hash_of(bytes_at(offsets, values, row)),
            Repr::Rows(..) => unreachable!("answered above"),
        }
    }

    /// The hashes of every key, by morsel across the pool when the keys are
    /// worth splitting.
    pub(crate) fn hashes(&self) -> Vec<u64> {
        if split(self.len).is_some() {
            (0..self.len)
                .into_par_iter()
                .map(|row| self.hash(row))
                .collect()
        } else {
            (0..self.len).map(|row| self.hash(row)).collect()
        }
    }

    /// Whether the key at `row` equals the key at `other_row` of `other`.
    #[inline]
    pub(crate) fn eq(&self, row: usize, other: &Self, other_row: usize) -> bool {
        if let (Repr::Rows(left, left_morsel), Repr::Rows(right, right_morsel)) =
            (&self.repr, &other.repr)
        {
            return Self::row(left, *left_morsel, row)
                == Self::row(right, *right_morsel, other_row);
        }
        match (self.is_null(row), other.is_null(other_row)) {
            (true, true) => return true,
            (false, false) => {}
            _ => return false,
        }
        match (&self.repr, &other.repr) {
            (Repr::Direct(left), Repr::Direct(right)) => left.bits(row) == right.bits(other_row),
            (Repr::Text(at, left), Repr::Text(other_at, right)) => {
                bytes_at(at, left, row) == bytes_at(other_at, right, other_row)
            }
            (Repr::LargeText(at, left), Repr::LargeText(other_at, right)) => {
                bytes_at(at, left, row) == bytes_at(other_at, right, other_row)
            }
            _ => unreachable!("keys compared across encodings"),
        }
    }
}
