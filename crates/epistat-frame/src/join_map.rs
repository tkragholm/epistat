// The chained hash map in this file is adapted from Apache DataFusion,
// `datafusion/physical-plan/src/joins/join_hash_map.rs`.
// Copyright The Apache Software Foundation.
// Licensed under the Apache License, Version 2.0; you may not use this file
// except in compliance with the License. You may obtain a copy of the License
// at http://www.apache.org/licenses/LICENSE-2.0. Unless required by
// applicable law or agreed to in writing, software distributed under the
// License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
// CONDITIONS OF ANY KIND, either express or implied.

//! The right side of a hash join: a chained hash map over rows.
//!
//! The table maps a hash to the first right row with that hash, and
//! `next[row]` holds the next row with the same hash. Rows are inserted in
//! reverse order, so each chain runs in increasing row order, and a left row
//! meets its matches in right-row order. Two keys can share a hash, so a probe
//! compares keys along the chain.

use hashbrown::HashTable;
use hashbrown::hash_table::Entry;
use rayon::prelude::*;

use crate::gather::NO_ROW;
use crate::keys::Keys;
use crate::parallel::{Scatter, partition_bits, partition_of, split};

/// Rows from which the map is built in partitions across the pool, fewer in the
/// tests so that they build it both ways.
const PARTITIONED_FROM: usize = if cfg!(test) { 12 } else { 1 << 18 };

/// A hash and the first row with it.
type Head = (u64, u32);

/// A chained hash map from key hashes to rows.
pub(crate) struct JoinMap {
    /// One table, or one per partition of the hash's high bits.
    tables: Vec<HashTable<Head>>,
    bits: u32,
    /// Empty when no hash repeats.
    next: Vec<u32>,
}

/// Puts `row` at the head of its hash's chain and gives the row it follows.
#[inline]
fn insert(table: &mut HashTable<Head>, hash: u64, row: u32) -> Option<u32> {
    match table.entry(hash, |&(h, _)| h == hash, |&(h, _)| h) {
        Entry::Occupied(mut occupied) => Some(core::mem::replace(&mut occupied.get_mut().1, row)),
        Entry::Vacant(vacant) => {
            vacant.insert((hash, row));
            None
        }
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "a table has at most u32::MAX rows"
)]
impl JoinMap {
    /// Builds the map over `keys`. Rows with a null key are left out.
    pub(crate) fn build(keys: &Keys) -> Self {
        let rows = keys.len();
        let nulls = keys.has_nulls();
        if rows >= PARTITIONED_FROM
            && let Some(morsel) = split(rows)
        {
            return Self::build_partitioned(keys, nulls, morsel);
        }
        let mut table: HashTable<Head> = HashTable::with_capacity(rows);
        let mut next = Vec::new();
        for row in (0..rows).rev() {
            if nulls && keys.is_null(row) {
                continue;
            }
            if let Some(after) = insert(&mut table, keys.hash(row), row as u32) {
                if next.is_empty() {
                    next = vec![NO_ROW; rows];
                }
                next[row] = after;
            }
        }
        Self {
            tables: vec![table],
            bits: 0,
            next,
        }
    }

    /// The map built across the pool, one table per partition of the hash's
    /// high bits. Rows of one hash share a partition, so each chain is the
    /// one a single table holds.
    fn build_partitioned(keys: &Keys, nulls: bool, morsel: usize) -> Self {
        let rows = keys.len();
        let bits = partition_bits(rows, morsel);
        let hashes = keys.hashes();
        let scatter = Scatter::new(rows, morsel, 1 << bits, |row| {
            (!(nulls && keys.is_null(row))).then(|| partition_of(hashes[row], bits))
        });
        let (tables, links): (Vec<_>, Vec<_>) = (0..1usize << bits)
            .into_par_iter()
            .map(|part| {
                let mut table = HashTable::with_capacity(scatter.len_of(part));
                let mut links = Vec::new();
                for row in scatter.rows_of(part).rev() {
                    if let Some(after) = insert(&mut table, hashes[row as usize], row) {
                        links.push((row, after));
                    }
                }
                (table, links)
            })
            .unzip();
        let mut next = Vec::new();
        if links.iter().any(|links| !links.is_empty()) {
            next = vec![NO_ROW; rows];
            for (row, after) in links.into_iter().flatten() {
                next[row as usize] = after;
            }
        }
        Self { tables, bits, next }
    }

    /// Whether no hash repeats, and so no key.
    pub(crate) fn unique(&self) -> bool {
        self.next.is_empty()
    }

    /// The first row whose key an earlier row has.
    pub(crate) fn first_repeat(&self, keys: &Keys) -> Option<usize> {
        let mut first: Option<usize> = None;
        for start in 0..self.next.len() {
            let mut later = self.next[start];
            while later != NO_ROW {
                if keys.eq(start, keys, later as usize) {
                    let later = later as usize;
                    first = Some(first.map_or(later, |first| first.min(later)));
                    break;
                }
                later = self.next[later as usize];
            }
        }
        first
    }

    /// The first row of `right` from `row` on in its chain whose key is that
    /// of `left` at `at`, or [`NO_ROW`].
    #[inline]
    fn matching(&self, right: &Keys, mut row: u32, left: &Keys, at: usize) -> u32 {
        while row != NO_ROW && !right.eq(row as usize, left, at) {
            row = self.after(row);
        }
        row
    }

    /// The row after `row` in its chain.
    #[inline]
    fn after(&self, row: u32) -> u32 {
        self.next.get(row as usize).copied().unwrap_or(NO_ROW)
    }

    /// The first row of `right`, the keys the map is over, whose key is that
    /// of `left` at `at`, or [`NO_ROW`].
    #[inline]
    pub(crate) fn first(&self, right: &Keys, left: &Keys, at: usize) -> u32 {
        let hash = left.hash(at);
        let table = &self.tables[partition_of(hash, self.bits)];
        match table.find(hash, |&(h, _)| h == hash) {
            Some(&(_, head)) => self.matching(right, head, left, at),
            None => NO_ROW,
        }
    }

    /// The row of `right` after `row` with the same key, or [`NO_ROW`].
    #[inline]
    pub(crate) fn following(&self, right: &Keys, row: u32) -> u32 {
        self.matching(right, self.after(row), right, row as usize)
    }
}
