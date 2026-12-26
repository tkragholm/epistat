//! Morsels: how an operator splits its rows across the pool.
//!
//! The operators run in the rayon pool they are called from, so a caller
//! sizes the work by installing a pool of its share of the cores. Every
//! parallel operator gives the same bytes at every thread count: work is cut
//! into morsels or partitions that do not depend on the pool, their outputs
//! are put together in morsel or partition order, and a tie between them goes
//! to the least row. With one thread, or a table of one morsel, an operator
//! takes its sequential path, which gives the same answer.

use std::ops::Range;

use rayon::prelude::*;

/// Rows in a morsel, a multiple of 64 so that a morsel's bits fill whole
/// words.
const MORSEL: usize = 1 << 16;

#[cfg(test)]
thread_local! {
    /// The morsel of a test that wants small tables split.
    static SMALL: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// Runs `f` with morsels of `morsel` rows, for operators that `f` calls on
/// this thread.
#[cfg(test)]
pub(crate) fn with_morsel<R>(morsel: usize, f: impl FnOnce() -> R) -> R {
    let before = SMALL.replace(Some(morsel));
    let answer = f();
    SMALL.set(before);
    answer
}

fn morsel_rows() -> usize {
    #[cfg(test)]
    if let Some(small) = SMALL.get() {
        return small;
    }
    MORSEL
}

/// The morsel size when `rows` rows are worth splitting across the current
/// pool, else `None`.
pub(crate) fn split(rows: usize) -> Option<usize> {
    let morsel = morsel_rows();
    (rayon::current_num_threads() > 1 && rows > morsel).then_some(morsel)
}

/// Morsels a column must have before copying its rows is split. A row is
/// copied in a few nanoseconds, so a shorter column is done before the pool
/// has woken, and the columns of a table are tasks of their own.
const COPY_MORSELS: usize = if cfg!(test) { 1 } else { 4 };

/// As [`split`], for work of a few instructions a row.
pub(crate) fn split_copy(rows: usize) -> Option<usize> {
    split(rows).filter(|morsel| rows > COPY_MORSELS * morsel)
}

/// The ranges of `rows` rows cut into morsels of `morsel` rows.
pub(crate) fn morsels(rows: usize, morsel: usize) -> Vec<Range<usize>> {
    (0..rows)
        .step_by(morsel.max(1))
        .map(|start| start..(start + morsel).min(rows))
        .collect()
}

/// `f` over `items`, across the pool when `rows` rows are worth splitting.
pub(crate) fn map_all<T: Sync, U: Send>(
    items: &[T],
    rows: usize,
    f: impl Fn(&T) -> U + Sync + Send,
) -> Vec<U> {
    if split(rows).is_some() {
        items.par_iter().map(f).collect()
    } else {
        items.iter().map(f).collect()
    }
}

/// `0..len` mapped by `f`, across the pool when they are worth splitting.
pub(crate) fn map_rows<U: Send>(len: usize, f: impl Fn(usize) -> U + Sync + Send) -> Vec<U> {
    if let Some(morsel) = split(len) {
        (0..len)
            .into_par_iter()
            .with_min_len(morsel)
            .map(f)
            .collect()
    } else {
        (0..len).map(f).collect()
    }
}

/// The parts one after another.
pub(crate) fn joined(parts: Vec<Vec<u32>>) -> Vec<u32> {
    if parts.len() == 1 {
        return parts.into_iter().next().unwrap_or_default();
    }
    let total = parts.iter().map(Vec::len).sum();
    let mut all = vec![0u32; total];
    let mut slots = Vec::with_capacity(parts.len());
    let mut rest = all.as_mut_slice();
    for part in &parts {
        let (slot, after) = rest.split_at_mut(part.len());
        slots.push(slot);
        rest = after;
    }
    slots
        .into_par_iter()
        .zip(parts)
        .for_each(|(slot, part)| slot.copy_from_slice(&part));
    all
}

/// The number of partitions a parallel step uses, as a power of two: fixed by
/// the row count, never by the pool.
pub(crate) fn partition_bits(rows: usize, morsel: usize) -> u32 {
    let wanted = (rows / morsel.max(1)).clamp(1, 1024);
    wanted.next_power_of_two().trailing_zeros()
}

/// The partition of `hash` among `1 << bits`, by its high bits.
#[inline]
pub(crate) fn partition_of(hash: u64, bits: u32) -> usize {
    if bits == 0 {
        0
    } else {
        usize::try_from(hash >> (64 - bits)).unwrap_or(0)
    }
}

/// Rows put in partitions in one vector: each morsel's rows, in its own
/// range of the vector, ordered by partition and within one by row.
pub(crate) struct Scatter {
    rows: Vec<u32>,
    morsel: usize,
    /// Per morsel, where each partition's run starts in the morsel's range,
    /// and the morsel's end.
    starts: Vec<Vec<u32>>,
}

impl Scatter {
    /// The rows `0..rows`, by morsel of `morsel` rows, in the partitions
    /// `partition` gives them among `parts`, `None` leaving a row out.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "a table has at most u32::MAX rows"
    )]
    pub(crate) fn new(
        rows: usize,
        morsel: usize,
        parts: usize,
        partition: impl Fn(usize) -> Option<usize> + Sync,
    ) -> Self {
        let mut placed = vec![0u32; rows];
        let starts: Vec<Vec<u32>> = placed
            .par_chunks_mut(morsel)
            .enumerate()
            .map(|(index, chunk)| {
                let base = index * morsel;
                let mut starts = vec![0u32; parts + 1];
                for row in base..base + chunk.len() {
                    if let Some(part) = partition(row) {
                        starts[part + 1] += 1;
                    }
                }
                for part in 0..parts {
                    starts[part + 1] += starts[part];
                }
                let mut next = starts[..parts].to_vec();
                for row in base..base + chunk.len() {
                    if let Some(part) = partition(row) {
                        chunk[next[part] as usize] = row as u32;
                        next[part] += 1;
                    }
                }
                starts
            })
            .collect();
        Self {
            rows: placed,
            morsel,
            starts,
        }
    }

    /// The rows of partition `part` in the morsel `index`.
    fn run(&self, index: usize, part: usize) -> &[u32] {
        let (base, starts) = (index * self.morsel, &self.starts[index]);
        &self.rows[base + starts[part] as usize..base + starts[part + 1] as usize]
    }

    /// The number of rows in partition `part`.
    pub(crate) fn len_of(&self, part: usize) -> usize {
        (0..self.starts.len())
            .map(|index| self.run(index, part).len())
            .sum()
    }

    /// The rows of partition `part`, increasing.
    pub(crate) fn rows_of(&self, part: usize) -> impl DoubleEndedIterator<Item = u32> + '_ {
        (0..self.starts.len()).flat_map(move |index| self.run(index, part).iter().copied())
    }

    /// Per row what `values` holds for it, where `values[part]` has a value
    /// for each row of the partition, in its order. Every row must be in a
    /// partition.
    pub(crate) fn back_in_place(&self, values: &[Vec<u32>]) -> Vec<u32> {
        // How many rows of each partition the morsels before each one hold.
        let mut before = Vec::with_capacity(self.starts.len());
        let mut seen = vec![0usize; values.len()];
        for index in 0..self.starts.len() {
            before.push(seen.clone());
            for (part, seen) in seen.iter_mut().enumerate() {
                *seen += self.run(index, part).len();
            }
        }
        let mut placed = vec![0u32; self.rows.len()];
        placed
            .par_chunks_mut(self.morsel)
            .zip(before)
            .enumerate()
            .for_each(|(index, (chunk, before))| {
                for (part, from) in before.into_iter().enumerate() {
                    let rows = self.run(index, part);
                    for (&row, &value) in rows.iter().zip(&values[part][from..]) {
                        chunk[row as usize - index * self.morsel] = value;
                    }
                }
            });
        placed
    }
}
