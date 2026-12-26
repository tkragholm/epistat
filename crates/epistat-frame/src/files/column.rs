//! A column of a row group, put together from its batches as they are decoded.
//!
//! What is held is the batch at hand and what is taken so far, in memory set
//! aside once for all the rows taken. A column of which every row is taken
//! has its text decoded as text, whose bytes are copied a batch at a time.
//! One of which some rows are taken has it decoded as Arrow's views, 16 bytes
//! a row that hold a text of up to [`INLINE`] bytes and point to a longer one
//! where its page was decompressed, so that only the text of a row taken is
//! copied.

use std::sync::Arc;

use arrow_array::builder::{ArrayBuilder, StringBuilder};
use arrow_array::cast::AsArray;
use arrow_array::types::{Date32Type, Float64Type, Int32Type, Int64Type, UInt32Type, UInt64Type};
use arrow_array::{
    Array, ArrayRef, ArrowPrimitiveType, PrimitiveArray, StringArray, StringViewArray, UInt32Array,
    new_empty_array,
};
use arrow_buffer::{
    ArrowNativeType, Buffer, NullBuffer, NullBufferBuilder, OffsetBuffer, ScalarBuffer,
};
use arrow_schema::DataType;
use epistat_core::InputError;

use crate::error::{Error, Result};
use crate::gather::stacked;

/// The most bytes of a text that a view holds itself.
const INLINE: usize = 12;

/// The most bytes of text with 32-bit offsets, fewer in the tests so that a
/// small column passes them.
const MOST_TEXT: usize = if cfg!(test) {
    1 << 15
} else {
    i32::MAX as usize
};

/// The rows taken of the batches of a column.
#[derive(Clone, Copy)]
pub(super) struct Taken<'a> {
    /// How many they are.
    pub(super) len: usize,
    /// Their places among the rows of the batches, in order, `None` when they
    /// are all of them.
    pub(super) places: Option<&'a [u32]>,
}

/// The rows `taken` of the column of `data_type` that `batches` give one after
/// another, its text as text when every row is taken and else as views.
pub(super) fn column(
    data_type: &DataType,
    batches: impl Iterator<Item = Result<ArrayRef>>,
    taken: Taken<'_>,
) -> Result<ArrayRef> {
    let mut batches = batches.peekable();
    if taken.places.is_none()
        && let Some(Ok(batch)) = batches.next_if(|batch| match batch {
            Ok(batch) => batch.len() == taken.len,
            Err(_) => false,
        })
    {
        return Ok(batch);
    }
    match data_type {
        DataType::Float64 => numbers::<Float64Type>(batches, taken),
        DataType::Int32 => numbers::<Int32Type>(batches, taken),
        DataType::Int64 => numbers::<Int64Type>(batches, taken),
        DataType::UInt32 => numbers::<UInt32Type>(batches, taken),
        DataType::UInt64 => numbers::<UInt64Type>(batches, taken),
        DataType::Date32 => numbers::<Date32Type>(batches, taken),
        DataType::Utf8 => match taken.places {
            Some(places) => text(batches, places),
            None => whole_text(batches, taken.len),
        },
        _ => {
            let mut parts = vec![new_empty_array(data_type)];
            each(batches, taken, |batch, places| {
                parts.push(match places {
                    Some(places) => {
                        let rows = UInt32Array::from_iter_values(places.iter());
                        arrow_select::take::take(batch, &rows, None)?
                    }
                    None => Arc::clone(batch),
                });
                Ok(())
            })?;
            stacked(&parts)
        }
    }
}

/// Some rows of one batch.
#[derive(Clone, Copy)]
struct Places<'a> {
    /// Their places among the rows of every batch.
    of_all: &'a [u32],
    /// The rows of the batches before.
    before: usize,
}

impl<'a> Places<'a> {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "a table has at most u32::MAX rows"
    )]
    fn iter(self) -> impl ExactSizeIterator<Item = u32> + 'a {
        let before = self.before as u32;
        self.of_all.iter().map(move |&row| row - before)
    }
}

/// Calls `take` with each batch and the rows taken of it, `None` for all of
/// them.
fn each<'a>(
    batches: impl Iterator<Item = Result<ArrayRef>>,
    taken: Taken<'a>,
    mut take: impl FnMut(&ArrayRef, Option<Places<'a>>) -> Result<()>,
) -> Result<()> {
    let mut places = taken.places;
    let mut before = 0;
    for batch in batches {
        let batch = batch?;
        let end = before + batch.len();
        let here = places
            .map(|places| places.split_at(places.partition_point(|&row| (row as usize) < end)));
        take(&batch, here.map(|(of_all, _)| Places { of_all, before }))?;
        places = here.map(|(_, after)| after);
        before = end;
    }
    Ok(())
}

/// Appends whether each row taken of a batch of `rows` rows has a value.
fn append_nulls(
    all: &mut NullBufferBuilder,
    nulls: Option<&NullBuffer>,
    rows: usize,
    places: Option<Places<'_>>,
) {
    match (nulls, places) {
        (Some(nulls), Some(places)) => places
            .iter()
            .for_each(|row| all.append(nulls.is_valid(row as usize))),
        (Some(nulls), None) => all.append_buffer(nulls),
        (None, places) => all.append_n_non_nulls(places.map_or(rows, |here| here.of_all.len())),
    }
}

fn numbers<T: ArrowPrimitiveType>(
    batches: impl Iterator<Item = Result<ArrayRef>>,
    taken: Taken<'_>,
) -> Result<ArrayRef> {
    let mut values: Vec<T::Native> = Vec::with_capacity(taken.len);
    let mut nulls = NullBufferBuilder::new(taken.len);
    each(batches, taken, |batch, places| {
        let batch = batch.as_primitive::<T>();
        let held = batch.values();
        match places {
            Some(places) => values.extend(places.iter().map(|row| held[row as usize])),
            None => values.extend_from_slice(held),
        }
        append_nulls(&mut nulls, batch.nulls(), batch.len(), places);
        Ok(())
    })?;
    let values = ScalarBuffer::from(values);
    Ok(Arc::new(PrimitiveArray::<T>::new(values, nulls.finish())))
}

/// The bytes to set aside for the text of `left` rows of which the first
/// `rows` have `bytes`: as many a row and 1/64 more, but room for the first.
fn room(bytes: usize, rows: usize, left: usize) -> usize {
    let of_all = bytes.saturating_mul(left) / rows.max(1);
    (of_all + of_all / 64).min(MOST_TEXT).max(bytes + INLINE)
}

/// Every row of batches of text. Text past 2 GiB is taken in parts, for
/// [`stacked`] to give it the offsets it needs.
fn whole_text(batches: impl Iterator<Item = Result<ArrayRef>>, len: usize) -> Result<ArrayRef> {
    let mut parts: Vec<ArrayRef> = Vec::new();
    let mut left = len;
    let mut under_way = StringBuilder::with_capacity(0, 0);
    for batch in batches {
        let batch = batch?;
        let batch = batch.as_string::<i32>();
        let ends = batch.value_offsets();
        let bytes = ends[batch.len()].as_usize() - ends[0].as_usize();
        let full = under_way.values_slice().len() + bytes > MOST_TEXT;
        if under_way.is_empty() || full {
            let next = StringBuilder::with_capacity(left, room(bytes, batch.len(), left));
            let mut before = std::mem::replace(&mut under_way, next);
            if full {
                parts.push(Arc::new(before.finish()));
            }
        }
        under_way.append_array(batch)?;
        left -= batch.len();
    }
    parts.push(Arc::new(under_way.finish()));
    stacked(&parts)
}

/// The rows at `places` of batches of views, past 2 GiB as [`whole_text`].
fn text(batches: impl Iterator<Item = Result<ArrayRef>>, places: &[u32]) -> Result<ArrayRef> {
    let mut parts = Vec::new();
    let mut left = places.len();
    let mut packed = Packed::of(left);
    let taken = Taken {
        len: left,
        places: Some(places),
    };
    each(batches, taken, |batch, places| {
        let Some(places) = places else { return Ok(()) };
        let views = batch.as_string_view();
        let (rows, held) = (places.of_all.len(), views.views());
        let bytes = places.iter().map(|row| length(held[row as usize])).sum();
        if bytes > MOST_TEXT - INLINE {
            return Err(Error::Input(InputError::TooLarge {
                what: "the text kept of one batch of rows, in bytes",
                limit: (MOST_TEXT - INLINE) as u64,
                found: bytes as u64,
            }));
        }
        if packed.text.len() + bytes + INLINE > MOST_TEXT {
            parts.push(std::mem::replace(&mut packed, Packed::of(left)).finish()?);
        }
        if packed.text.capacity() - packed.text.len() < bytes + INLINE {
            packed.text.reserve_exact(room(bytes, rows, left));
        }
        packed.append(views, places, bytes);
        append_nulls(&mut packed.nulls, batch.nulls(), rows, Some(places));
        left -= rows;
        Ok(())
    })?;
    parts.push(packed.finish()?);
    stacked(&parts)
}

/// Text of 32-bit offsets under way.
struct Packed {
    text: Vec<u8>,
    ends: Vec<i32>,
    nulls: NullBufferBuilder,
}

impl Packed {
    fn of(rows: usize) -> Self {
        let mut ends = Vec::with_capacity(rows + 1);
        ends.push(0);
        Self {
            text: Vec::new(),
            ends,
            nulls: NullBufferBuilder::new(rows),
        }
    }

    /// Appends the rows of `views` at `places`, of `bytes` bytes in all.
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "the text is at most i32::MAX bytes"
    )]
    fn append(&mut self, views: &StringViewArray, places: Places<'_>, bytes: usize) {
        let held = views.views();
        let mut at = self.text.len();
        // A short text is written with the whole of its view, whose bytes
        // after the text the next one overwrites.
        self.text.resize(at + bytes + INLINE, 0);
        let text = self.text.as_mut_slice();
        self.ends.extend(places.iter().map(|row| {
            let view = held[row as usize];
            let len = length(view);
            if len <= INLINE {
                text[at..at + INLINE].copy_from_slice(&view.to_le_bytes()[4..]);
            } else {
                text[at..at + len].copy_from_slice(views.value(row as usize).as_bytes());
            }
            at += len;
            at as i32
        }));
        self.text.truncate(at);
    }

    fn finish(mut self) -> Result<ArrayRef> {
        let ends = OffsetBuffer::new(ScalarBuffer::from(self.ends));
        let text = Buffer::from_vec(self.text);
        Ok(Arc::new(StringArray::try_new(
            ends,
            text,
            self.nulls.finish(),
        )?))
    }
}

/// The length of the text of a view: its lowest 32 bits.
const fn length(view: u128) -> usize {
    (view & 0xffff_ffff) as usize
}
