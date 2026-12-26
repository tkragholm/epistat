//! The rows of a column, picked by index or by a mask.
//!
//! Arrow's kernels pick rows on one thread. A long column is picked here by
//! morsel across the pool: numbers and bits straight into their places, and
//! text in two passes, the lengths first and then the bytes, each morsel into
//! its own part of the text. The arrays are those of one pass.

use std::ops::Range;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{Date32Type, Float64Type, Int32Type, Int64Type, UInt32Type, UInt64Type};
use arrow_array::{
    Array, ArrayRef, ArrowPrimitiveType, BooleanArray, GenericStringArray, LargeStringArray,
    OffsetSizeTrait, PrimitiveArray, StringArray, UInt32Array, new_null_array,
};
use arrow_buffer::{
    BooleanBuffer, Buffer, NullBuffer, NullBufferBuilder, OffsetBuffer, ScalarBuffer,
};
use arrow_schema::DataType;
use rayon::prelude::*;

use crate::error::Result;
use crate::parallel::{map_rows, split_copy};

/// The index of no row: a table has at most `u32::MAX` rows, so none has it.
pub(crate) const NO_ROW: u32 = u32::MAX;

/// Rows picked by index: a row each, and which picks are of no row at all.
pub(crate) struct Picks {
    pub(crate) rows: Vec<u32>,
    /// False where a pick gives a null; the row there is 0.
    pub(crate) valid: Option<NullBuffer>,
}

impl Picks {
    pub(crate) fn of(rows: Vec<u32>) -> Self {
        Self { rows, valid: None }
    }

    /// The picks of `rows`, [`NO_ROW`] giving a null.
    pub(crate) fn or_null(mut rows: Vec<u32>) -> Self {
        let valid = bits(rows.len(), |at| rows[at] != NO_ROW);
        if valid.count_set_bits() == rows.len() {
            return Self::of(rows);
        }
        let clear = |row: &mut u32| {
            if *row == NO_ROW {
                *row = 0;
            }
        };
        rows.iter_mut().for_each(clear);
        Self {
            rows,
            valid: Some(NullBuffer::new(valid)),
        }
    }

    /// The picks a factor's codes make of its levels.
    pub(crate) fn codes(codes: &UInt32Array) -> Self {
        let Some(nulls) = codes.nulls().filter(|nulls| nulls.null_count() > 0) else {
            return Self::of(codes.values().to_vec());
        };
        // The code of a null row is of no level.
        let code = |row: usize| {
            if nulls.is_valid(row) {
                codes.value(row)
            } else {
                0
            }
        };
        Self {
            rows: map_rows(codes.len(), code),
            valid: Some(nulls.clone()),
        }
    }

    /// The number of picks.
    pub(crate) fn len(&self) -> usize {
        self.rows.len()
    }

    /// Whether the picks are the rows of a table of `rows` rows as they are.
    pub(crate) fn all_of(&self, rows: usize) -> bool {
        let in_place = |(at, &row): (usize, &u32)| row as usize == at;
        self.rows.len() == rows
            && self.valid.is_none()
            && match split_copy(rows) {
                Some(morsel) => {
                    let rows = self.rows.par_iter().with_min_len(morsel);
                    rows.enumerate().all(in_place)
                }
                None => self.rows.iter().enumerate().all(in_place),
            }
    }
}

/// `len` bits, `bit(at)` each, across the pool when they are worth splitting.
pub(crate) fn bits(len: usize, bit: impl Fn(usize) -> bool + Sync) -> BooleanBuffer {
    if split_copy(len).is_none() {
        return BooleanBuffer::collect_bool(len, bit);
    }
    let word = |index: usize| {
        let start = index * 64;
        (start..(start + 64).min(len))
            .fold(0u64, |word, at| word | (u64::from(bit(at)) << (at - start)))
    };
    let words: Vec<u64> = (0..len.div_ceil(64))
        .into_par_iter()
        .with_min_len(1024)
        .map(word)
        .collect();
    BooleanBuffer::new(Buffer::from_vec(words), 0, len)
}

/// The bits of `values` at `rows`, across the pool.
fn picked_bits(values: &BooleanBuffer, rows: &[u32]) -> BooleanBuffer {
    let word = |rows: &[u32]| {
        rows.iter().enumerate().fold(0u64, |word, (at, &row)| {
            word | (u64::from(values.value(row as usize)) << at)
        })
    };
    let words: Vec<u64> = rows
        .par_chunks(64)
        .with_min_len(1024)
        .map(word)
        .collect();
    BooleanBuffer::new(Buffer::from_vec(words), 0, rows.len())
}

/// The nulls of the picked rows of an array with `nulls`.
fn picked_nulls(nulls: Option<&NullBuffer>, picks: &Picks) -> Option<NullBuffer> {
    let Some(nulls) = nulls.filter(|nulls| nulls.null_count() > 0) else {
        return picks.valid.clone();
    };
    let own = NullBuffer::new(picked_bits(nulls.inner(), &picks.rows));
    NullBuffer::union(Some(&own), picks.valid.as_ref())
}

/// The picked rows of `array`, null where a pick is of no row.
pub(crate) fn gather(array: &ArrayRef, picks: &Picks) -> Result<ArrayRef> {
    if array.is_empty() {
        return Ok(new_null_array(array.data_type(), picks.len()));
    }
    let Some(morsel) = split_copy(picks.len()) else {
        let rows = UInt32Array::new(ScalarBuffer::from(picks.rows.clone()), picks.valid.clone());
        return Ok(arrow_select::take::take(array, &rows, None)?);
    };
    Ok(match array.data_type() {
        DataType::Float64 => numbers::<Float64Type>(array, picks, morsel),
        DataType::Int32 => numbers::<Int32Type>(array, picks, morsel),
        DataType::Int64 => numbers::<Int64Type>(array, picks, morsel),
        DataType::UInt32 => numbers::<UInt32Type>(array, picks, morsel),
        DataType::UInt64 => numbers::<UInt64Type>(array, picks, morsel),
        DataType::Date32 => numbers::<Date32Type>(array, picks, morsel),
        DataType::Boolean => {
            let flags = array.as_boolean();
            Arc::new(BooleanArray::new(
                picked_bits(flags.values(), &picks.rows),
                picked_nulls(flags.nulls(), picks),
            ))
        }
        DataType::Utf8 => text::<i32>(array.as_string(), picks, morsel)?,
        DataType::LargeUtf8 => text::<i64>(array.as_string(), picks, morsel)?,
        _ => {
            let rows =
                UInt32Array::new(ScalarBuffer::from(picks.rows.clone()), picks.valid.clone());
            arrow_select::take::take(array, &rows, None)?
        }
    })
}

fn numbers<T: ArrowPrimitiveType>(array: &ArrayRef, picks: &Picks, morsel: usize) -> ArrayRef {
    let array = array.as_primitive::<T>();
    let values: &[T::Native] = array.values();
    let mut picked = vec![T::Native::default(); picks.len()];
    picked
        .par_chunks_mut(morsel)
        .zip(picks.rows.par_chunks(morsel))
        .for_each(|(slots, rows)| {
            for (slot, &row) in slots.iter_mut().zip(rows) {
                *slot = values[row as usize];
            }
        });
    Arc::new(PrimitiveArray::<T>::new(
        ScalarBuffer::from(picked),
        picked_nulls(array.nulls(), picks),
    ))
}

/// Picked text, with `i32` offsets while the picked text is under 2 GiB and
/// `i64` offsets beyond.
fn text<O: OffsetSizeTrait>(
    array: &GenericStringArray<O>,
    picks: &Picks,
    morsel: usize,
) -> Result<ArrayRef> {
    let nulls = picked_nulls(array.nulls(), picks);
    let (from, bytes) = (array.value_offsets(), array.value_data());
    let span = |at: usize, row: u32| {
        if nulls.as_ref().is_some_and(|nulls| nulls.is_null(at)) {
            return 0..0;
        }
        let row = row as usize;
        from[row].as_usize()..from[row + 1].as_usize()
    };
    let sizes: Vec<usize> = picks
        .rows
        .par_chunks(morsel)
        .enumerate()
        .map(|(index, rows)| {
            let start = index * morsel;
            let spans = (start..).zip(rows).map(|(at, &row)| span(at, row));
            spans.map(|span| span.len()).sum()
        })
        .collect();
    let mut picked = vec![0u8; sizes.iter().sum()];
    // Each morsel's place in the text, in morsel order.
    let mut parts = Vec::with_capacity(sizes.len());
    let mut rest = picked.as_mut_slice();
    let mut base = 0;
    for &size in &sizes {
        let (part, after) = rest.split_at_mut(size);
        parts.push((base, part));
        rest = after;
        base += size;
    }
    let rows = picks.rows.as_slice();
    Ok(if i32::try_from(base).is_ok() {
        let offsets = fill::<i32>(parts, rows, morsel, bytes, span);
        Arc::new(StringArray::try_new(
            offsets,
            Buffer::from_vec(picked),
            nulls,
        )?)
    } else {
        let offsets = fill::<i64>(parts, rows, morsel, bytes, span);
        Arc::new(LargeStringArray::try_new(
            offsets,
            Buffer::from_vec(picked),
            nulls,
        )?)
    })
}

/// Copies the values and writes where each ends.
fn fill<P: OffsetSizeTrait>(
    parts: Vec<(usize, &mut [u8])>,
    rows: &[u32],
    morsel: usize,
    bytes: &[u8],
    span: impl Fn(usize, u32) -> Range<usize> + Sync,
) -> OffsetBuffer<P> {
    let mut offsets = vec![P::zero(); rows.len() + 1];
    offsets[1..]
        .par_chunks_mut(morsel)
        .zip(rows.par_chunks(morsel))
        .zip(parts)
        .enumerate()
        .for_each(|(index, ((ends, rows), (base, mut part)))| {
            let mut end = base;
            for (at, (slot, &row)) in (index * morsel..).zip(ends.iter_mut().zip(rows)) {
                let value = &bytes[span(at, row)];
                let (place, after) = part.split_at_mut(value.len());
                place.copy_from_slice(value);
                part = after;
                end += value.len();
                *slot = P::usize_as(end);
            }
        });
    OffsetBuffer::new(ScalarBuffer::from(offsets))
}

/// The rows where `keep` is true, by morsel across the pool.
#[expect(
    clippy::cast_possible_truncation,
    reason = "a table has at most u32::MAX rows"
)]
pub(crate) fn kept_rows(keep: &BooleanBuffer) -> Vec<u32> {
    let Some(morsel) = split_copy(keep.len()) else {
        return keep.set_indices().map(|row| row as u32).collect();
    };
    let parts: Vec<Vec<u32>> = crate::parallel::morsels(keep.len(), morsel)
        .into_par_iter()
        .map(|range| {
            let part = keep.slice(range.start, range.len());
            let mut rows = Vec::with_capacity(part.count_set_bits());
            rows.extend(part.set_indices().map(|row| (range.start + row) as u32));
            rows
        })
        .collect();
    crate::parallel::joined(parts)
}

/// The arrays one after another, in the type of the first. Text in several
/// parts gets `i64` offsets once it passes 2 GiB.
pub(crate) fn stacked(parts: &[ArrayRef]) -> Result<ArrayRef> {
    let [first, ..] = parts else {
        return Ok(Arc::new(arrow_array::NullArray::new(0)));
    };
    if parts.len() == 1 {
        return Ok(first.clone());
    }
    Ok(match first.data_type() {
        DataType::Float64 => stacked_numbers::<Float64Type>(parts),
        DataType::Int32 => stacked_numbers::<Int32Type>(parts),
        DataType::Int64 => stacked_numbers::<Int64Type>(parts),
        DataType::UInt32 => stacked_numbers::<UInt32Type>(parts),
        DataType::UInt64 => stacked_numbers::<UInt64Type>(parts),
        DataType::Date32 => stacked_numbers::<Date32Type>(parts),
        DataType::Utf8 | DataType::LargeUtf8 => stacked_text(parts)?,
        _ => {
            let parts: Vec<&dyn Array> = parts.iter().map(AsRef::as_ref).collect();
            arrow_select::concat::concat(&parts)?
        }
    })
}

/// `copy` of each part into its own slots of a new vector.
fn placed<T: Copy + Default + Send>(
    parts: &[ArrayRef],
    len: impl Fn(&ArrayRef) -> usize,
    copy: impl Fn(&ArrayRef, &mut [T]) + Sync + Send,
) -> Vec<T> {
    let total = parts.iter().map(&len).sum();
    let mut all = vec![T::default(); total];
    let mut slots = Vec::with_capacity(parts.len());
    let mut rest = all.as_mut_slice();
    for part in parts {
        let (slot, after) = rest.split_at_mut(len(part));
        slots.push((part, slot));
        rest = after;
    }
    if split_copy(total).is_some() {
        slots
            .into_par_iter()
            .for_each(|(part, slot)| copy(part, slot));
    } else {
        for (part, slot) in slots {
            copy(part, slot);
        }
    }
    all
}

/// The nulls of the parts one after another.
fn stacked_nulls(parts: &[ArrayRef]) -> Option<NullBuffer> {
    if parts.iter().all(|part| part.null_count() == 0) {
        return None;
    }
    let mut all = NullBufferBuilder::new(parts.iter().map(Array::len).sum());
    for part in parts {
        match part.nulls() {
            Some(nulls) => all.append_buffer(nulls),
            None => all.append_n_non_nulls(part.len()),
        }
    }
    all.finish()
}

fn stacked_numbers<T: ArrowPrimitiveType>(parts: &[ArrayRef]) -> ArrayRef {
    let values: Vec<T::Native> = placed(parts, Array::len, |part, slot| {
        slot.copy_from_slice(part.as_primitive::<T>().values());
    });
    Arc::new(PrimitiveArray::<T>::new(
        ScalarBuffer::from(values),
        stacked_nulls(parts),
    ))
}

/// The ends of the values of a text array, from the start of its text.
fn text_of(part: &ArrayRef) -> (&[u8], Box<dyn Iterator<Item = usize> + '_>) {
    fn read<O: OffsetSizeTrait>(
        text: &GenericStringArray<O>,
    ) -> (&[u8], Box<dyn Iterator<Item = usize> + '_>) {
        let offsets = text.value_offsets();
        let (start, end) = (offsets[0].as_usize(), offsets[offsets.len() - 1].as_usize());
        let ends = offsets[1..].iter().map(move |end| end.as_usize() - start);
        (&text.value_data()[start..end], Box::new(ends))
    }
    match part.data_type() {
        DataType::Utf8 => read(part.as_string::<i32>()),
        _ => read(part.as_string::<i64>()),
    }
}

fn stacked_text(parts: &[ArrayRef]) -> Result<ArrayRef> {
    fn offsets<O: OffsetSizeTrait + Default>(parts: &[ArrayRef]) -> OffsetBuffer<O> {
        let mut starts = Vec::with_capacity(parts.len());
        let (mut rows, mut bytes) = (0, 0);
        for part in parts {
            starts.push((rows, bytes));
            rows += part.len();
            bytes += text_of(part).0.len();
        }
        let mut all = vec![O::usize_as(0); rows + 1];
        let mut rest = &mut all[1..];
        let mut slots = Vec::with_capacity(parts.len());
        for (part, (_, base)) in parts.iter().zip(starts) {
            let (slot, after) = rest.split_at_mut(part.len());
            slots.push((part, base, slot));
            rest = after;
        }
        slots.into_par_iter().for_each(|(part, base, slot)| {
            for (slot, end) in slot.iter_mut().zip(text_of(part).1) {
                *slot = O::usize_as(base + end);
            }
        });
        OffsetBuffer::new(ScalarBuffer::from(all))
    }
    let text: Vec<u8> = placed(
        parts,
        |part| text_of(part).0.len(),
        |part, slot| slot.copy_from_slice(text_of(part).0),
    );
    let nulls = stacked_nulls(parts);
    Ok(if i32::try_from(text.len()).is_ok() {
        let offsets = offsets::<i32>(parts);
        Arc::new(StringArray::try_new(
            offsets,
            Buffer::from_vec(text),
            nulls,
        )?)
    } else {
        let offsets = offsets::<i64>(parts);
        Arc::new(LargeStringArray::try_new(
            offsets,
            Buffer::from_vec(text),
            nulls,
        )?)
    })
}
