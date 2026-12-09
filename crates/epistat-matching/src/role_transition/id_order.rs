//! The records of a cohort in the order of their codes, computed once per
//! job (once per panel for sequential trials) and read by every step that
//! orders records by code: the validation of the cohort, the order of the
//! cases, the pools of the scan and the strata of the sweep.
//!
//! # Algorithm
//!
//! Each record is keyed by its code in the high 32 bits and its index in the
//! low 32 bits, and the keys are sorted, so the order is that of
//! `(code, index)`. The rank of a record is its position in that order.
//! Comparing ranks therefore compares codes, and records with equal codes by
//! index, which is the order a stable sort by code leaves them in.
//!
//! The order of a subset of the records, listed in increasing index, is the
//! order of the whole restricted to the subset, read off in one pass over it.
//!
//! # Complexity
//!
//! One radix sort of `n` 64-bit keys for `n` records, `O(n)`, and `2 n`
//! words. A subset of `m` records of a cohort of `n` costs `O(n)` time and
//! `n + 2 m` words.

use crate::matching::MatchingRecord;

/// The records of a cohort in the order of `(code, index)`.
#[derive(Debug, Clone)]
pub(crate) struct IdRanks {
    /// Record indices in the order of `(code, index)`.
    by_id: Vec<u32>,
    /// `rank[idx]`: the position of record `idx` in `by_id`.
    rank: Vec<u32>,
    /// Whether every code occurs once.
    distinct: bool,
}

impl IdRanks {
    /// The order of `records`, or `None` when there are more than `u32::MAX`
    /// of them.
    pub(crate) fn of<R: MatchingRecord + Sync>(records: &[R]) -> Option<Self> {
        Self::of_ids(records.len(), |idx| records[idx].id())
    }

    /// The order of `n` records whose codes `id` gives, or `None` when there
    /// are more than `u32::MAX` of them.
    pub(crate) fn of_ids(n: usize, id: impl Fn(usize) -> u32) -> Option<Self> {
        let n = u32::try_from(n).ok()?;
        let mut keyed: Vec<(u64, u32)> = (0..n)
            .map(|idx| ((u64::from(id(idx as usize)) << 32) | u64::from(idx), idx))
            .collect();
        crate::sorting::sort_keyed(&mut keyed);
        let distinct = keyed
            .windows(2)
            .all(|pair| pair[0].0 >> 32 != pair[1].0 >> 32);
        let by_id: Vec<u32> = keyed.iter().map(|&(_, idx)| idx).collect();
        Some(Self::from_sorted(by_id, distinct))
    }

    /// The order of records whose codes are `ranks`, distinct and from 0, as
    /// `epistat_core::Codes` gives them: the record of code 0 comes first.
    pub(crate) fn from_ranks(ranks: &[u32]) -> Self {
        let mut by_id = vec![0_u32; ranks.len()];
        for (idx, &rank) in ranks.iter().enumerate() {
            by_id[rank as usize] = u32::try_from(idx).expect("at most u32::MAX records");
        }
        Self::from_sorted(by_id, true)
    }

    fn from_sorted(by_id: Vec<u32>, distinct: bool) -> Self {
        let mut rank = vec![0_u32; by_id.len()];
        for (position, &idx) in by_id.iter().enumerate() {
            rank[idx as usize] = u32::try_from(position).expect("at most u32::MAX records");
        }
        Self {
            by_id,
            rank,
            distinct,
        }
    }

    /// The order of the records `members[0], members[1], ...` of this
    /// cohort, which are distinct and in increasing order, as a cohort of
    /// their own in which `members[k]` is record `k`.
    pub(crate) fn subset(&self, members: &[u32]) -> Self {
        debug_assert!(members.windows(2).all(|pair| pair[0] < pair[1]));
        let mut position = vec![u32::MAX; self.by_id.len()];
        for (k, &member) in members.iter().enumerate() {
            position[member as usize] = u32::try_from(k).expect("at most u32::MAX records");
        }
        let by_id = self
            .by_id
            .iter()
            .map(|&idx| position[idx as usize])
            .filter(|&k| k != u32::MAX)
            .collect();
        // Distinct codes stay distinct in a subset. Otherwise the subset is
        // marked as possibly repeating, which [`Self::first_repeat`] settles.
        Self::from_sorted(by_id, self.distinct)
    }

    /// The number of records.
    pub(crate) fn len(&self) -> usize {
        self.by_id.len()
    }

    /// Record indices in the order of `(code, index)`.
    pub(crate) fn by_id(&self) -> &[u32] {
        &self.by_id
    }

    /// The position of record `idx` in [`Self::by_id`].
    pub(crate) fn rank(&self, idx: usize) -> u32 {
        self.rank[idx]
    }

    /// Whether every code occurs once.
    pub(crate) const fn distinct(&self) -> bool {
        self.distinct
    }

    /// The record with this code, or the first of them in index order when
    /// several have it. `records` are the records the order was made from.
    pub(crate) fn position_of<R: MatchingRecord>(&self, records: &[R], id: u32) -> Option<usize> {
        let at = self
            .by_id
            .partition_point(|&idx| records[idx as usize].id() < id);
        let idx = *self.by_id.get(at)? as usize;
        (records[idx].id() == id).then_some(idx)
    }

    /// Sort record indices into the order of `(code, index)`. The indices must
    /// be distinct.
    pub(crate) fn sort(&self, indices: &mut Vec<usize>) {
        let mut ranks: Vec<u32> = indices.iter().map(|&idx| self.rank[idx]).collect();
        ranks.sort_unstable();
        indices.clear();
        indices.extend(
            ranks
                .into_iter()
                .map(|rank| self.by_id[rank as usize] as usize),
        );
    }

    /// Merge runs of record indices that are each in the order of `(code, index)`
    /// into one run.
    pub(crate) fn merge(&self, mut runs: Vec<Vec<usize>>) -> Vec<usize> {
        while runs.len() > 1 {
            let mut next = Vec::with_capacity(runs.len().div_ceil(2));
            let mut pending = runs.into_iter();
            while let Some(first) = pending.next() {
                match pending.next() {
                    Some(second) => next.push(self.merge_two(&first, &second)),
                    None => next.push(first),
                }
            }
            runs = next;
        }
        runs.pop().unwrap_or_default()
    }

    fn merge_two(&self, left: &[usize], right: &[usize]) -> Vec<usize> {
        let mut out = Vec::with_capacity(left.len() + right.len());
        let (mut i, mut j) = (0, 0);
        while i < left.len() && j < right.len() {
            if self.rank[left[i]] <= self.rank[right[j]] {
                out.push(left[i]);
                i += 1;
            } else {
                out.push(right[j]);
                j += 1;
            }
        }
        out.extend_from_slice(&left[i..]);
        out.extend_from_slice(&right[j..]);
        out
    }

    /// The first record, in index order, whose code an earlier record has.
    pub(crate) fn first_repeat<R: MatchingRecord>(&self, records: &[R]) -> Option<usize> {
        if self.distinct {
            return None;
        }
        // Within a run of equal codes the indices increase, so the second entry
        // of a run is its first repeat.
        self.by_id
            .windows(2)
            .filter(|pair| records[pair[0] as usize].id() == records[pair[1] as usize].id())
            .map(|pair| pair[1] as usize)
            .min()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::BaseRecord;
    use epistat_core::Day;

    fn records(ids: &[u32]) -> Vec<BaseRecord> {
        let birth = Day::from_civil(2000, 1, 1).expect("valid date");
        ids.iter().map(|&id| BaseRecord::new(id, birth)).collect()
    }

    /// Codes from a small range, so that many repeat, and from the whole
    /// range of a `u32`.
    fn codes(seed: u64, n: usize) -> Vec<u32> {
        let mut state = seed;
        (0..n)
            .map(|k| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let word = u32::try_from(state >> 32).expect("32 bits");
                if k % 2 == 0 { word % 50 } else { word }
            })
            .collect()
    }

    /// The order is that of a stable sort by code, the ranks invert it, and
    /// the first repeat is the first record whose code was seen before.
    #[test]
    fn the_order_is_a_stable_sort_by_code() {
        for (seed, n) in [(1, 0), (2, 1), (3, 40), (4, 500), (5, 70_000)] {
            let ids = codes(seed, n);
            let people = records(&ids);
            let order = IdRanks::of(&people).expect("fits");
            let mut stable: Vec<usize> = (0..n).collect();
            stable.sort_by_key(|&a| ids[a]);
            let got: Vec<usize> = order.by_id().iter().map(|&idx| idx as usize).collect();
            assert_eq!(got, stable, "seed {seed}");
            for (position, &idx) in order.by_id().iter().enumerate() {
                assert_eq!(order.rank(idx as usize) as usize, position);
            }
            let mut seen = std::collections::HashSet::new();
            let repeat = ids.iter().position(|&id| !seen.insert(id));
            assert_eq!(order.first_repeat(&people), repeat, "seed {seed}");
            assert_eq!(order.distinct(), repeat.is_none());
        }
    }

    #[test]
    fn a_subset_is_ordered_as_its_own_cohort() {
        let ids: Vec<u32> = (0..300).map(|i| (i * 7919) % 1000).collect();
        let people = records(&ids);
        let order = IdRanks::of(&people).expect("fits");
        let members: Vec<u32> = (0..300).filter(|i| i % 3 != 1).collect();
        let sub: Vec<BaseRecord> = members
            .iter()
            .map(|&i| people[i as usize].clone())
            .collect();
        let direct = IdRanks::of(&sub).expect("fits");
        let derived = order.subset(&members);
        assert_eq!(derived.by_id(), direct.by_id());
        for idx in 0..sub.len() {
            assert_eq!(derived.rank(idx), direct.rank(idx));
        }
        assert_eq!(derived.len(), sub.len());
    }

    /// Sorting and merging index lists gives the order of a stable sort by
    /// code, repeated codes included, and a lookup finds the first record of
    /// a code.
    #[test]
    fn sort_merge_and_lookup_follow_code_then_index() {
        let ids = codes(7, 400);
        let people = records(&ids);
        let order = IdRanks::of(&people).expect("fits");
        let mut picked: Vec<usize> = (0..400).filter(|i| i % 3 != 0).rev().collect();
        let mut expected = picked.clone();
        expected.sort_by_key(|&a| (ids[a], a));
        order.sort(&mut picked);
        assert_eq!(picked, expected);
        let runs: Vec<Vec<usize>> = (0..5)
            .map(|r| {
                let mut run: Vec<usize> = (0..400).filter(|i| i % 5 == r).collect();
                order.sort(&mut run);
                run
            })
            .collect();
        let mut all: Vec<usize> = (0..400).collect();
        all.sort_by_key(|&a| (ids[a], a));
        assert_eq!(order.merge(runs), all);
        assert_eq!(order.merge(Vec::new()), Vec::<usize>::new());
        for (idx, &id) in ids.iter().enumerate() {
            let first = ids.iter().position(|&other| other == id);
            assert_eq!(order.position_of(&people, id), first, "record {idx}");
        }
        assert_eq!(order.position_of(&people, 50), None);
    }
}
