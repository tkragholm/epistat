//! Integer keys as offsets into a range.
//!
//! A person code, a family code or a calendar year spans a range not much
//! wider than the number of distinct values in it. Over such a key a grouping
//! is an array of group ids indexed by the key's offset from the least key,
//! and a join's right side is an array of rows indexed the same way. Neither
//! hashes a key nor compares two.
//!
//! Several integer keys become one. With $s_j$ the number of values from the
//! least to the greatest of key $j$, and one more for its null, the key
//! $(k_1, \dots, k_m)$ is the offset
//!
//! $$ c = \sum_j (k_j - \min k_j) \prod_{l > j} (s_l + 1) $$
//!
//! which is another code for each distinct key, as long as the product of all
//! $s_j + 1$ fits an `i64`. When it does not, the keys are row-encoded.
//!
//! The answers are those of hashing: groups in order of first appearance,
//! matches in row order, a null a key of its own to a grouping and a match
//! for nothing in a join.

use arrow_array::{Array, ArrayRef};
use arrow_buffer::NullBuffer;
use rayon::prelude::*;

use crate::gather::NO_ROW;
use crate::groups::Groups;
use crate::keys::{Native, null_union};
use crate::parallel::split;

/// The widest range indexed by offset, in slots per row, so that the slots
/// take at most 32 bytes a row; small tables may take [`MIN_SLOTS`].
const SLOTS_PER_ROW: u64 = 8;
/// See [`SLOTS_PER_ROW`]; 4 MiB.
const MIN_SLOTS: u64 = 1 << 20;

/// An integer as an `i64`. A `u64` over `i64::MAX` never gets here: a column
/// that holds one is not indexed.
pub(crate) trait Int: Copy + Send + Sync + Ord {
    /// The value.
    fn wide(self) -> i64;
    /// The value where every one is representable.
    fn exact(self) -> Option<i64> {
        Some(self.wide())
    }
}

impl Int for i32 {
    #[inline]
    fn wide(self) -> i64 {
        i64::from(self)
    }
}

impl Int for u32 {
    #[inline]
    fn wide(self) -> i64 {
        i64::from(self)
    }
}

impl Int for i64 {
    #[inline]
    fn wide(self) -> i64 {
        self
    }
}

impl Int for u64 {
    #[inline]
    fn wide(self) -> i64 {
        self.cast_signed()
    }
    fn exact(self) -> Option<i64> {
        i64::try_from(self).ok()
    }
}

/// Runs `$body` with `$slice` the values of an integer column.
macro_rules! with_integers {
    ($values:expr, $slice:ident => $body:expr) => {
        match $values {
            Native::I32(values) => {
                let $slice: &[i32] = values;
                $body
            }
            Native::I64(values) => {
                let $slice: &[i64] = values;
                $body
            }
            Native::U32(values) => {
                let $slice: &[u32] = values;
                $body
            }
            Native::U64(values) => {
                let $slice: &[u64] = values;
                $body
            }
            Native::F64(_) => unreachable!("integers only"),
        }
    };
}

/// The least and the greatest value where `nulls` leaves one.
fn bounds_of<T: Int>(values: &[T], nulls: Option<&NullBuffer>) -> Option<(T, T)> {
    let widen = |bounds: Option<(T, T)>, (low, high): (T, T)| {
        Some(match bounds {
            None => (low, high),
            Some((least, most)) => (least.min(low), most.max(high)),
        })
    };
    let of = |start: usize, values: &[T]| match nulls {
        None => values.iter().fold(None, |bounds, &v| widen(bounds, (v, v))),
        Some(nulls) => values
            .iter()
            .enumerate()
            .filter(|(at, _)| nulls.is_valid(start + at))
            .fold(None, |bounds, (_, &v)| widen(bounds, (v, v))),
    };
    let Some(morsel) = split(values.len()) else {
        return of(0, values);
    };
    let parts: Vec<Option<(T, T)>> = values
        .par_chunks(morsel)
        .enumerate()
        .map(|(index, part)| of(index * morsel, part))
        .collect();
    parts.into_iter().flatten().fold(None, widen)
}

/// The range of a column's values: the least, and how many there are from it
/// to the greatest. `Err` for a `u64` over `i64::MAX`.
fn range_of(values: &Native, nulls: Option<&NullBuffer>) -> Result<Option<(i64, i64)>, ()> {
    with_integers!(values, slice => match bounds_of(slice, nulls) {
        None => Ok(None),
        Some((low, high)) => match (low.exact(), high.exact()) {
            (Some(low), Some(high)) => Ok(Some((low, high))),
            _ => Err(()),
        },
    })
}

fn wider(a: Option<(i64, i64)>, b: Option<(i64, i64)>) -> Option<(i64, i64)> {
    match (a, b) {
        (Some((a, b)), Some((c, d))) => Some((a.min(c), b.max(d))),
        (a, b) => a.or(b),
    }
}

/// One integer key a row, and the range of the keys.
pub(crate) struct Ints {
    pub(crate) values: Native,
    pub(crate) nulls: Option<NullBuffer>,
    /// The least and the greatest key; `None` when there is none.
    range: Option<(i64, i64)>,
}

/// The columns' values when every one holds integers or dates.
fn integers(columns: &[ArrayRef]) -> Option<Vec<(Native, Option<NullBuffer>)>> {
    columns
        .iter()
        .map(|column| match Native::of(column)? {
            Native::F64(_) => None,
            values => {
                let nulls = column.nulls().filter(|nulls| nulls.null_count() > 0);
                Some((values, nulls.cloned()))
            }
        })
        .collect()
}

/// Several integer columns as one code a row, given each column's least value
/// and number of values; a null gets the number after the last.
fn packed(
    columns: &[(Native, Option<NullBuffer>)],
    ranges: &[(i64, u64)],
    rows: usize,
) -> Vec<i64> {
    let mut codes = vec![0i64; rows];
    let morsel = split(rows).unwrap_or(rows.max(1));
    let add = |start: usize, codes: &mut [i64]| {
        for ((values, nulls), &(low, count)) in columns.iter().zip(ranges) {
            let (scale, null) = ((count + 1).cast_signed(), count.cast_signed());
            with_integers!(values, slice => {
                let slice = &slice[start..start + codes.len()];
                match nulls {
                    None => {
                        for (code, value) in codes.iter_mut().zip(slice) {
                            *code = *code * scale + (value.wide() - low);
                        }
                    }
                    Some(nulls) => {
                        for (at, (code, value)) in codes.iter_mut().zip(slice).enumerate() {
                            let digit = if nulls.is_valid(start + at) {
                                value.wide() - low
                            } else {
                                null
                            };
                            *code = *code * scale + digit;
                        }
                    }
                }
            });
        }
    };
    codes
        .par_chunks_mut(morsel)
        .enumerate()
        .for_each(|(index, part)| add(index * morsel, part));
    codes
}

/// The number of values of each range, when all their codes fit an `i64`.
fn counts(ranges: &[Option<(i64, i64)>]) -> Option<(Vec<(i64, u64)>, i64)> {
    let mut codes: i64 = 1;
    let mut counted = Vec::with_capacity(ranges.len());
    for range in ranges {
        let (low, high) = range.unwrap_or((0, -1));
        let count = u64::try_from(i128::from(high) - i128::from(low) + 1).ok()?;
        codes = codes.checked_mul(i64::try_from(count.checked_add(1)?).ok()?)?;
        counted.push((low, count));
    }
    Some((counted, codes))
}

impl Ints {
    /// `columns`, all of `rows` rows, as one integer a row; `None` when a
    /// column holds something else, or the integers do not fit.
    pub(crate) fn encode(columns: &[ArrayRef], rows: usize) -> Option<Self> {
        let mut columns = integers(columns)?;
        let ranges: Vec<_> = columns
            .iter()
            .map(|(values, nulls)| range_of(values, nulls.as_ref()).ok())
            .collect::<Option<_>>()?;
        if columns.len() == 1 {
            let (values, nulls) = columns.pop()?;
            return Some(Self {
                values,
                nulls,
                range: ranges[0],
            });
        }
        let (counted, codes) = counts(&ranges)?;
        Some(Self {
            values: Native::I64(packed(&columns, &counted, rows).into()),
            nulls: None,
            range: Some((0, codes - 1)),
        })
    }

    /// Two sides of a join as one integer a row each, equal where the keys
    /// are. A key with a null is null.
    pub(crate) fn encode_pair(
        left: &[ArrayRef],
        left_rows: usize,
        right: &[ArrayRef],
        right_rows: usize,
    ) -> Option<(Self, Self)> {
        let (lefts, rights) = (integers(left)?, integers(right)?);
        let ranges: Vec<_> = lefts
            .iter()
            .chain(&rights)
            .map(|(values, nulls)| range_of(values, nulls.as_ref()).ok())
            .collect::<Option<_>>()?;
        let (left_ranges, right_ranges) = ranges.split_at(lefts.len());
        if left.len() == 1 {
            let one = |mut side: Vec<(Native, Option<NullBuffer>)>, range| {
                let (values, nulls) = side.pop()?;
                Some(Self {
                    values,
                    nulls,
                    range,
                })
            };
            return Some((one(lefts, left_ranges[0])?, one(rights, right_ranges[0])?));
        }
        let ranges: Vec<_> = left_ranges
            .iter()
            .zip(right_ranges)
            .map(|(&left, &right)| wider(left, right))
            .collect();
        let (counted, codes) = counts(&ranges)?;
        let side = |columns, arrays, rows| Self {
            values: Native::I64(packed(columns, &counted, rows).into()),
            nulls: null_union(arrays),
            range: Some((0, codes - 1)),
        };
        Some((
            side(&lefts, left, left_rows),
            side(&rights, right, right_rows),
        ))
    }

    /// The number of values from the least to the greatest key.
    fn span(&self) -> u64 {
        self.range.map_or(0, |(low, high)| {
            u64::try_from(i128::from(high) - i128::from(low) + 1).unwrap_or(u64::MAX)
        })
    }

    /// Whether the range is narrow enough to index by, for a table of `rows`
    /// rows.
    pub(crate) fn narrow(&self, rows: usize) -> bool {
        self.span() <= SLOTS_PER_ROW.saturating_mul(rows as u64).max(MIN_SLOTS)
    }

    /// The groups of the rows by the key's offset.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "a table has at most u32::MAX rows"
    )]
    pub(crate) fn groups(&self) -> Groups {
        let span = self.span() as usize;
        let low = self.range.map_or(0, |(low, _)| low);
        with_integers!(&self.values, slice => {
            // The last slot is the null's; a slot holds its group plus one.
            let mut slots = vec![0u32; span + 1];
            let mut first: Vec<u32> = Vec::new();
            let mut ids = Vec::with_capacity(slice.len());
            for (row, value) in slice.iter().enumerate() {
                let null = self.nulls.as_ref().is_some_and(|nulls| nulls.is_null(row));
                let slot = if null { span } else { value.wide().abs_diff(low) as usize };
                let slot = &mut slots[slot];
                if *slot == 0 {
                    first.push(row as u32);
                    *slot = first.len() as u32;
                }
                ids.push(*slot - 1);
            }
            Groups { ids, first }
        })
    }

    /// The right side of a join by the key's offset.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "a table has at most u32::MAX rows"
    )]
    pub(crate) fn index(&self) -> IntIndex {
        let mut heads = vec![NO_ROW; self.span() as usize];
        let mut next: Vec<u32> = Vec::new();
        let low = self.range.map_or(0, |(low, _)| low);
        with_integers!(&self.values, slice => {
            for (row, value) in slice.iter().enumerate().rev() {
                if self.nulls.as_ref().is_some_and(|nulls| nulls.is_null(row)) {
                    continue;
                }
                let head = &mut heads[value.wide().abs_diff(low) as usize];
                if *head != NO_ROW {
                    if next.is_empty() {
                        next = vec![NO_ROW; slice.len()];
                    }
                    next[row] = *head;
                }
                *head = row as u32;
            }
        });
        IntIndex { heads, next, low }
    }
}

/// The right side of a join by an integer key: per offset the first row with
/// that key, and per row the next row of the same key.
pub(crate) struct IntIndex {
    heads: Vec<u32>,
    /// Empty when no key repeats.
    pub(crate) next: Vec<u32>,
    low: i64,
}

impl IntIndex {
    /// The first row of the right side with `key`, or [`NO_ROW`].
    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "an offset past the slots is past them after truncation on 64-bit targets"
    )]
    pub(crate) fn first(&self, key: i64) -> u32 {
        // A key below the least wraps to an offset past every slot.
        let slot = key.wrapping_sub(self.low).cast_unsigned();
        if slot < self.heads.len() as u64 {
            self.heads[slot as usize]
        } else {
            NO_ROW
        }
    }
}

pub(crate) use with_integers;
