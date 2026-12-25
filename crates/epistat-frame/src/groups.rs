//! Rows mapped to group numbers, in order of first appearance.
//!
//! A group's number is the rank of its first row among the groups' first
//! rows, so groups come out in order of first appearance and every group's
//! key is the value of its first row. Three ways find them, with the same
//! answer: runs of equal keys when the keys are in order, an array over the
//! range of an integer key when it is narrow (see [`crate::ints`]), and a hash
//! table otherwise.

use std::ops::Range;

use arrow_array::ArrayRef;
use arrow_buffer::BooleanBuffer;
use hashbrown::HashTable;
use hashbrown::hash_table::Entry;
use rayon::prelude::*;

use crate::error::{Result, check_rows};
use crate::gather::kept_rows;
use crate::ints::{Ints, with_integers};
use crate::keys::{Keys, Native};
use crate::parallel::{Scatter, joined, morsels, partition_bits, partition_of, split};

/// The groups of a table's rows, numbered from 0 in order of first
/// appearance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Groups {
    /// The group of each row.
    pub ids: Vec<u32>,
    /// The first row of each group, increasing.
    pub first: Vec<u32>,
}

/// The first rows of the runs of equal neighbours, when no row is less than
/// the row before it; `None` otherwise. `same` says whether a row equals the
/// one before it, and `None` that it is less.
fn runs(rows: usize, same: impl Fn(usize) -> Option<bool> + Sync) -> Option<Vec<u32>> {
    let starts = |range: Range<usize>| -> Option<Vec<u32>> {
        let mut first = Vec::new();
        for row in range {
            if row == 0 || !same(row)? {
                first.push(u32::try_from(row).ok()?);
            }
        }
        Some(first)
    };
    let Some(morsel) = split(rows) else {
        return starts(0..rows);
    };
    // The first rows tell most tables that are not in order.
    starts(0..morsel)?;
    let parts: Option<Vec<Vec<u32>>> = morsels(rows, morsel).into_par_iter().map(starts).collect();
    parts.map(joined)
}

/// The group of each row given the first rows of the runs.
#[expect(
    clippy::cast_possible_truncation,
    reason = "a table has at most u32::MAX rows"
)]
fn run_ids(rows: usize, first: &[u32]) -> Vec<u32> {
    let mut ids = vec![0u32; rows];
    let morsel = split(rows).unwrap_or(rows.max(1));
    ids.par_chunks_mut(morsel)
        .enumerate()
        .for_each(|(index, chunk)| {
            let start = index * morsel;
            // The group of the chunk's first row: the last run starting at or
            // before it.
            let mut id = first.partition_point(|&row| row as usize <= start) - 1;
            let mut at = 0;
            while at < chunk.len() {
                let end = first.get(id + 1).map_or(chunk.len(), |&next| {
                    (next as usize - start).min(chunk.len())
                });
                chunk[at..end].fill(id as u32);
                at = end;
                id += 1;
            }
        });
    ids
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "a table has at most u32::MAX rows"
)]
impl Groups {
    /// Groups `rows` rows by `columns`, at least one.
    pub(crate) fn of(columns: &[ArrayRef], rows: usize) -> Result<Self> {
        let keys = match Ints::encode(columns, rows) {
            Some(ints) => {
                if ints.nulls.is_none()
                    && let Some(first) = with_integers!(&ints.values, slice => runs(rows, |row| {
                        let (before, value) = (slice[row - 1], slice[row]);
                        (before <= value).then_some(before == value)
                    }))
                {
                    return Ok(Self {
                        ids: run_ids(rows, &first),
                        first,
                    });
                }
                if ints.narrow(rows) {
                    return Ok(ints.groups());
                }
                return Ok(Self::hash(&Keys::direct(ints.values, ints.nulls, rows)));
            }
            None => Keys::encode(columns, rows)?,
        };
        if let Some(first) = runs(rows, |row| {
            let order = keys.cmp(row - 1, row);
            order.is_le().then_some(order.is_eq())
        }) {
            return Ok(Self {
                ids: run_ids(rows, &first),
                first,
            });
        }
        Ok(Self::hash(&keys))
    }

    /// Groups the rows of `keys` by hashing.
    fn hash(keys: &Keys) -> Self {
        let rows = keys.len();
        if let Some(morsel) = split(rows) {
            return Self::hash_parallel(keys, morsel);
        }
        let mut found = Numbering::default();
        let ids = (0..rows)
            .map(|row| found.id(keys, row as u32, keys.hash(row)))
            .collect();
        Self {
            ids,
            first: found.first,
        }
    }

    /// The same grouping across the pool: the rows are partitioned by their
    /// hash's high bits, each partition is grouped on its own in row order,
    /// and the groups are numbered by their first rows.
    fn hash_parallel(keys: &Keys, morsel: usize) -> Self {
        let rows = keys.len();
        let bits = partition_bits(rows, morsel);
        let hashes = keys.hashes();
        let scatter = Scatter::new(rows, morsel, 1 << bits, |row| {
            Some(partition_of(hashes[row], bits))
        });
        // Each partition's rows' group numbers within it, in row order, and
        // its groups' first rows.
        let (mut ids, firsts): (Vec<Vec<u32>>, Vec<Vec<u32>>) = (0..1usize << bits)
            .into_par_iter()
            .map(|part| {
                let mut found = Numbering::default();
                let mut ids = Vec::with_capacity(scatter.len_of(part));
                for row in scatter.rows_of(part) {
                    ids.push(found.id(keys, row, hashes[row as usize]));
                }
                (ids, found.first)
            })
            .unzip();
        drop(hashes);
        let mut order: Vec<(u32, u32, u32)> = firsts
            .iter()
            .enumerate()
            .flat_map(|(part, first)| {
                let numbered = first.iter().enumerate();
                numbered.map(move |(local, &row)| (row, part as u32, local as u32))
            })
            .collect();
        order.par_sort_unstable();
        let mut global: Vec<Vec<u32>> = firsts.iter().map(|first| vec![0; first.len()]).collect();
        for (id, &(_, part, local)) in order.iter().enumerate() {
            global[part as usize][local as usize] = id as u32;
        }
        ids.par_iter_mut().zip(&global).for_each(|(ids, global)| {
            for id in ids {
                *id = global[*id as usize];
            }
        });
        Self {
            ids: scatter.back_in_place(&ids),
            first: order.into_iter().map(|(row, _, _)| row).collect(),
        }
    }

    /// The number of groups.
    #[must_use]
    pub fn len(&self) -> usize {
        self.first.len()
    }

    /// Whether there are no groups.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.first.is_empty()
    }

    /// The rows group by group, each group's in row order.
    #[must_use]
    pub fn members(&self) -> Members {
        Members::of(&self.ids, self.len())
    }
}

/// Groups found so far, by hash.
#[derive(Default)]
struct Numbering {
    /// Each group's hash and number.
    table: HashTable<(u64, u32)>,
    first: Vec<u32>,
}

impl Numbering {
    /// The group of `row`, a new one when no earlier row has its key.
    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "a table has at most u32::MAX rows"
    )]
    fn id(&mut self, keys: &Keys, row: u32, hash: u64) -> u32 {
        let first = &mut self.first;
        let entry = self.table.entry(
            hash,
            |&(h, group)| h == hash && keys.eq(first[group as usize] as usize, keys, row as usize),
            |&(h, _)| h,
        );
        match entry {
            Entry::Occupied(occupied) => occupied.get().1,
            Entry::Vacant(vacant) => {
                let id = first.len() as u32;
                vacant.insert((hash, id));
                first.push(row);
                id
            }
        }
    }
}

/// The rows of a table group by group.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Members {
    /// The rows in the order of their groups; `None` when that is the order
    /// they are in.
    order: Option<Vec<u32>>,
    /// Where each group starts, and the number of rows.
    starts: Vec<u32>,
}

impl Members {
    /// The rows with each of `groups` group numbers, by a stable counting sort
    /// of the numbers.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "a table has at most u32::MAX rows"
    )]
    pub(crate) fn of(ids: &[u32], groups: usize) -> Self {
        let mut starts = vec![0u32; groups + 1];
        for &id in ids {
            starts[id as usize + 1] += 1;
        }
        for group in 0..groups {
            starts[group + 1] += starts[group];
        }
        let in_order = |pair: &[u32]| pair[0] <= pair[1];
        if ids.windows(2).all(in_order) {
            return Self {
                order: None,
                starts,
            };
        }
        let mut order = vec![0u32; ids.len()];
        if let Some(morsel) = split(ids.len()) {
            // Blocks of neighbouring groups across the pool, each into its own
            // part of the order.
            let bits = partition_bits(ids.len(), morsel);
            let block = groups.div_ceil(1 << bits).max(1);
            let scatter = Scatter::new(ids.len(), morsel, groups.div_ceil(block), |row| {
                Some(ids[row] as usize / block)
            });
            let mut parts = Vec::new();
            let mut rest = order.as_mut_slice();
            for from in (0..groups).step_by(block) {
                let to = (from + block).min(groups);
                let (part, after) = rest.split_at_mut((starts[to] - starts[from]) as usize);
                parts.push((from, to, part));
                rest = after;
            }
            parts
                .into_par_iter()
                .enumerate()
                .for_each(|(index, (from, to, part))| {
                    let base = starts[from];
                    let mut next: Vec<u32> =
                        starts[from..to].iter().map(|start| start - base).collect();
                    for row in scatter.rows_of(index) {
                        let next = &mut next[ids[row as usize] as usize - from];
                        part[*next as usize] = row;
                        *next += 1;
                    }
                });
        } else {
            let mut next = starts[..groups].to_vec();
            for (row, &id) in ids.iter().enumerate() {
                let next = &mut next[id as usize];
                order[*next as usize] = row as u32;
                *next += 1;
            }
        }
        Self {
            order: Some(order),
            starts,
        }
    }

    /// Every one of `rows` rows in one group.
    pub(crate) fn whole(rows: usize) -> Result<Self> {
        check_rows(rows)?;
        let rows = u32::try_from(rows).unwrap_or(u32::MAX);
        Ok(Self {
            order: None,
            starts: vec![0, rows],
        })
    }

    /// The groups with the rows of `keep` alone; a group may be left with
    /// none.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "a table has at most u32::MAX rows"
    )]
    pub(crate) fn kept(&self, keep: &BooleanBuffer) -> Self {
        let sizes = self.map(
            || (),
            |(), group| self.rows(group).filter(|&row| keep.value(row)).count() as u32,
        );
        let mut starts = Vec::with_capacity(sizes.len() + 1);
        let mut total = 0;
        starts.push(total);
        for size in sizes {
            total += size;
            starts.push(total);
        }
        let order = match &self.order {
            None => kept_rows(keep),
            Some(order) => {
                let morsel = split(order.len()).unwrap_or(order.len().max(1));
                let parts = order
                    .par_chunks(morsel)
                    .map(|rows| {
                        let kept = rows.iter().copied();
                        kept.filter(|&row| keep.value(row as usize)).collect()
                    })
                    .collect();
                joined(parts)
            }
        };
        Self {
            order: Some(order),
            starts,
        }
    }

    /// The number of groups.
    #[must_use]
    pub fn len(&self) -> usize {
        self.starts.len() - 1
    }

    /// Whether there are no groups.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The number of rows in `group`.
    #[inline]
    #[must_use]
    pub fn size(&self, group: usize) -> usize {
        (self.starts[group + 1] - self.starts[group]) as usize
    }

    /// The rows of `group`, increasing.
    #[inline]
    pub fn rows(&self, group: usize) -> impl DoubleEndedIterator<Item = usize> + Clone + '_ {
        let (start, end) = (self.starts[group], self.starts[group + 1]);
        let (picked, range) = match &self.order {
            Some(order) => (&order[start as usize..end as usize], 0..0),
            None => (&[][..], start..end),
        };
        picked.iter().copied().chain(range).map(|row| row as usize)
    }

    /// `f` of each group, across the pool by blocks of groups holding about a
    /// morsel of rows. `f` is given a state that `state` makes once per block.
    pub(crate) fn map<S, U: Send>(
        &self,
        state: impl Fn() -> S + Sync,
        f: impl Fn(&mut S, usize) -> U + Sync,
    ) -> Vec<U> {
        let rows = *self.starts.last().unwrap_or(&0) as usize;
        let block = |range: Range<usize>| {
            let mut state = state();
            range.map(|group| f(&mut state, group)).collect::<Vec<U>>()
        };
        let Some(morsel) = split(rows.max(self.len())) else {
            return block(0..self.len());
        };
        let mut blocks = Vec::new();
        let mut from = 0;
        for group in 0..self.len() {
            let held = (self.starts[group + 1] - self.starts[from]) as usize;
            if held + (group - from) >= morsel {
                blocks.push(from..group + 1);
                from = group + 1;
            }
        }
        blocks.push(from..self.len());
        let parts: Vec<Vec<U>> = blocks.into_par_iter().map(block).collect();
        let mut all = Vec::with_capacity(self.len());
        for part in parts {
            all.extend(part);
        }
        all
    }
}
