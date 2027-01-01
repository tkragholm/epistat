//! Hamming and dynamic Hamming distance: the distances that factorise, and
//! k-medoids and the silhouette over them without a distance matrix.
//!
//! Both compare position $t$ of one sequence with position $t$ of the other and
//! never shift a sequence in time, so they are defined on sequences of one
//! length. That is what lets the medoid update and the silhouette reduce to
//! per-position symbol-weight tables, so nothing here is superlinear in the
//! number of sequences.
//!
//! # Algorithm
//!
//! With a substitution cost $c_t(a, b)$ at position $t$, the distance of
//! sequences $x$ and $y$ of length $T$ is
//!
//! $$
//! d(x, y) = \sum_{t \thinspace : \thinspace x_t \ne y_t} c_t(x_t, y_t).
//! $$
//!
//! Hamming distance \[1\] is $c_t = 1$, the number of mismatched positions.
//! Dynamic Hamming distance \[2\] lets the cost depend on the position. Over
//! an alphabet of $A$ states the costs are a dense table of $T A^2$ values,
//! with $c_t(a, b)$ at index $(t A + a) A + b$, which
//! [`transition_costs`](crate::transition_costs) derives from the data. The
//! terms are added in position order.
//!
//! # Factorisation
//!
//! For a cluster $C$ with weights $w$, let $f_{C,t}(a)$ be the summed weight of
//! members of $C$ that carry symbol $a$ at position $t$. Then the weighted
//! distance sum from a sequence $i$ to the members of $C$ is
//!
//! $$
//! \sum_{j \in C} w_j \thinspace d(i, j) = \sum_t \sum_{a \ne i_t} f_{C,t}(a) \thinspace c_t(i_t, a).
//! $$
//!
//! Under Hamming distance this is $\sum_t \bigl(W_C - f_{C,t}(i_t)\bigr)$, with
//! $W_C$ the total weight of $C$. The two forms are equal in exact arithmetic and differ
//! in the last bit, so the code follows the shortcut when there is no cost
//! table and the full inner sum when there is one. The inner sum depends on the
//! sequence only through $i_t$, so it is formed once per cluster, position and
//! symbol, a subtotal whose symbols $a$ are added in the order they were first
//! met scanning the members in ascending index, and a sequence's sum is its
//! subtotals added in position order. A different order is a different float,
//! and the medoid is chosen by comparing these sums. Nothing is fused.
//!
//! The medoid update takes, for each cluster, the member with the least such
//! sum, the first in ascending index on a tie. The clusters are updated in
//! parallel and each is scanned serially, so the tie-break does not depend on
//! the thread count. The distance of every sequence to every cluster costs one
//! pass over the sequences and the tables, so the silhouette is linear too.
//!
//! # Edge cases
//!
//! - A panel needs a positive length and alphabet, a symbol count that divides
//!   into whole sequences, and no more than $2^{32}$ sequences.
//! - A cost table that is not exactly $T A^2$ values is refused, so a pair of symbols cannot take another pair's cost.
//! - A cluster with no member keeps its medoid.
//! - Distances to the nearest medoid are strict minima, so the earliest medoid
//!   wins a tie.
//!
//! # References
//!
//! 1. Hamming RW. Error detecting and error correcting codes. Bell Syst Tech
//!    J. 1950;29(2):147-60. doi:10.1002/j.1538-7305.1950.tb00463.x
//! 2. Lesnard L. Setting cost in optimal matching to uncover contemporaneous
//!    socio-temporal patterns. Sociol Methods Res. 2010;38(3):389-419.
//!    doi:10.1177/0049124110362526
//! 3. Kaufman L, Rousseeuw PJ. Finding groups in data: an introduction to
//!    cluster analysis. New York: Wiley; 1990. doi:10.1002/9780470316801

#![expect(
    clippy::cast_possible_truncation,
    reason = "sequence indices are bounded by the u32 limit checked when a panel or triangle is built, symbol ranks by the alphabet, and cluster ranks by the number of labels"
)]

use rayon::prelude::*;

use epistat_core::{FitError, FitPolicy, InputError};

use crate::error::{check_symbols, length as length_check, positive};
use crate::fit::{
    FitDistance, LANES, check_lengths, check_partition, check_types, check_weights, fit, refuse,
};
use crate::silhouette::{rank_labels, weighted_average};
use crate::{Error, KMedoidsFit, Restarts};

/// A set of equal-length rank-encoded sequences and the position-wise costs
/// over them.
///
/// The sequences are borrowed, one after another in one slice; each symbol is
/// a `u8` rank below the alphabet size, which [`Alphabet`](crate::Alphabet)
/// makes from state labels. TraMineR's `seqdef` builds the same object in R.
///
/// ```
/// use epistat_sequences::SequenceSet;
///
/// // Three sequences of four years in states 0, 1 and 2.
/// let encoded = [0, 0, 1, 1, 0, 1, 1, 1, 2, 2, 2, 2];
/// let set = SequenceSet::builder(&encoded).length(4).alphabet(3).build()?;
/// assert_eq!((set.count(), set.length(), set.alphabet()), (3, 4, 3));
/// assert_eq!(set.at(2), [2, 2, 2, 2]);
/// # Ok::<(), epistat_sequences::Error>(())
/// ```
pub struct SequenceSet<'a> {
    encoded: &'a [u8],
    pub(crate) count: usize,
    pub(crate) length: usize,
    pub(crate) alphabet: usize,
    /// Dense `length * alphabet * alphabet` substitution costs, or `None` for
    /// plain Hamming.
    ///
    /// `f64`, unlike the optimal-matching triangle: there are only
    /// `length * alphabet * alphabet` of them, so the size is irrelevant, and they are
    /// usually transition rates derived in double precision.
    costs: Option<&'a [f64]>,
}

/// The parts of a [`SequenceSet`] before they are checked, from
/// [`SequenceSet::builder`]. The length and the alphabet have no default.
#[must_use]
#[derive(Clone, Copy, Debug)]
pub struct SequenceSetBuilder<'a> {
    encoded: &'a [u8],
    length: Option<usize>,
    alphabet: Option<usize>,
    costs: Option<&'a [f64]>,
}

impl<'a> SequenceSetBuilder<'a> {
    /// The number of positions in each sequence.
    pub const fn length(mut self, length: usize) -> Self {
        self.length = Some(length);
        self
    }

    /// The number of states a symbol rank can take, the size of the
    /// alphabet.
    pub const fn alphabet(mut self, alphabet: usize) -> Self {
        self.alphabet = Some(alphabet);
        self
    }

    /// A dense `length * alphabet * alphabet` table of position-wise
    /// substitution costs, indexed `(position * alphabet + from) * alphabet +
    /// to`. Without one the distance is plain Hamming.
    pub const fn costs(mut self, costs: &'a [f64]) -> Self {
        self.costs = Some(costs);
        self
    }

    /// The set over the symbols, which hold sequences of `length` symbols one
    /// after another, each a rank below `alphabet`.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] when the length or alphabet is not set or is zero, a
    /// symbol is outside the alphabet, the cost table is not dense, or there
    /// are more than $2^{32}$ sequences; [`Error::Ragged`] when the symbols do
    /// not divide into sequences of `length`.
    pub fn build(self) -> Result<SequenceSet<'a>, Error> {
        let length = self
            .length
            .ok_or(InputError::RoleNotSet { role: "length" })?;
        let alphabet = self
            .alphabet
            .ok_or(InputError::RoleNotSet { role: "alphabet" })?;
        SequenceSet::checked(self.encoded, length, alphabet, self.costs)
    }
}

impl<'a> SequenceSet<'a> {
    /// A set over `encoded`, to be given its length, its alphabet and,
    /// for dynamic Hamming distance, its costs before
    /// [`build`](SequenceSetBuilder::build).
    pub const fn builder(encoded: &'a [u8]) -> SequenceSetBuilder<'a> {
        SequenceSetBuilder {
            encoded,
            length: None,
            alphabet: None,
            costs: None,
        }
    }

    /// The set over `encoded` with these parts, checked as
    /// [`build`](SequenceSetBuilder::build) checks them.
    pub(crate) fn checked(
        encoded: &'a [u8],
        length: usize,
        alphabet: usize,
        costs: Option<&'a [f64]>,
    ) -> Result<Self, Error> {
        if length == 0 {
            return Err(positive("length").into());
        }
        if alphabet == 0 {
            return Err(positive("alphabet").into());
        }
        // A position-wise distance is only defined on a common time axis.
        if !encoded.len().is_multiple_of(length) {
            return Err(Error::Ragged {
                what: "encoded",
                found: encoded.len(),
                width: length,
            });
        }
        check_symbols("encoded", encoded, alphabet)?;
        if let Some(table) = costs {
            // The table is dense, or a symbol pair would silently take another
            // pair's cost.
            length_check("costs", length * alphabet * alphabet, table.len())?;
        }
        // Sequence indices are carried as `u32`, because a fit holds several
        // arrays of them. This is the only place a panel is built, so it is the
        // only place the bound is established.
        if encoded.len() / length > u32::MAX as usize {
            return Err(InputError::TooLarge {
                what: "sequences",
                limit: u64::from(u32::MAX),
                found: (encoded.len() / length) as u64,
            }
            .into());
        }
        Ok(Self {
            encoded,
            count: encoded.len() / length,
            length,
            alphabet,
            costs,
        })
    }

    /// The number of sequences.
    #[must_use]
    pub fn count(&self) -> usize {
        self.count
    }

    /// Positions per sequence.
    #[must_use]
    pub fn length(&self) -> usize {
        self.length
    }

    /// The number of states a symbol rank can take.
    #[must_use]
    pub fn alphabet(&self) -> usize {
        self.alphabet
    }

    /// The position-wise cost table the set carries, `None` for plain
    /// Hamming distance.
    #[must_use]
    pub fn costs(&self) -> Option<&'a [f64]> {
        self.costs
    }

    /// Every symbol, sequence after sequence.
    pub(crate) fn encoded(&self) -> &'a [u8] {
        self.encoded
    }

    /// The sequence at `index`.
    #[must_use]
    pub fn at(&self, index: usize) -> &[u8] {
        &self.encoded[index * self.length..(index + 1) * self.length]
    }

    /// $c_t(a, b)$, the cost of `from` to `to` at `position`: one for every
    /// mismatch under plain Hamming.
    fn cost(&self, position: usize, from: u8, to: u8) -> f64 {
        self.costs.map_or(1.0, |table| {
            table[(position * self.alphabet + from as usize) * self.alphabet + to as usize]
        })
    }

    /// Accumulated over positions in order, so a plain Hamming distance is a sum
    /// of exact ones and lands on the integer count.
    fn distance(&self, left: &[u8], right: &[u8]) -> f64 {
        if self.costs.is_none() {
            return f64::from(mismatches(&left[..self.length], &right[..self.length]));
        }
        let mut total = 0.0;
        for position in 0..self.length {
            let (from, to) = (left[position], right[position]);
            if from != to {
                total += self.cost(position, from, to);
            }
        }
        total
    }

    /// Rank of the closest medoid and the distance to it. Strictly less, so the
    /// earliest medoid attaining the minimum wins.
    fn nearest(&self, index: usize, medoids: &[u32]) -> (usize, f64) {
        let sequence = self.at(index);
        let mut best = (0usize, f64::INFINITY);
        for (rank, &medoid) in medoids.iter().enumerate() {
            let distance = self.distance(sequence, self.at(medoid as usize));
            if distance < best.1 {
                best = (rank, distance);
            }
        }
        best
    }
}

/// The number of positions at which two equally long sequences differ, eight
/// bytes at a time. A byte of `left ^ right` is non-zero exactly when its high
/// bit survives `((t & 0x7f..) + 0x7f..) | t`, so one popcount counts eight
/// positions.
fn mismatches(left: &[u8], right: &[u8]) -> u32 {
    const LOW7: u64 = 0x7f7f_7f7f_7f7f_7f7f;
    let ((left_words, left_rest), (right_words, right_rest)) =
        (left.as_chunks::<8>(), right.as_chunks::<8>());
    let mut count = 0;
    for (a, b) in left_words.iter().zip(right_words) {
        let t = u64::from_le_bytes(*a) ^ u64::from_le_bytes(*b);
        count += (((t & LOW7).wrapping_add(LOW7) | t) & !LOW7).count_ones();
    }
    for (a, b) in left_rest.iter().zip(right_rest) {
        count += u32::from(a != b);
    }
    count
}

/// Per-position symbol weights for one set of members $C$: the $f_{C,t}$ of the
/// module documentation.
struct Frequencies {
    alphabet: usize,
    /// `length * alphabet`, indexed by position then symbol rank.
    weight: Vec<f64>,
    /// Under a cost table, `length * alphabet` subtotals indexed like
    /// `weight`: $\sum_{a \ne s} f_{C,t}(a) \thinspace c_t(s, a)$ for a sequence with
    /// symbol $s$ at position $t$, its terms added in the order the symbols were first
    /// seen scanning members in ascending index. Empty under Hamming.
    subtotal: Vec<f64>,
    total: f64,
}

impl Frequencies {
    fn build(panel: &SequenceSet, members: &[u32], weights: &[f64]) -> Self {
        let mut weight = vec![0.0f64; panel.length * panel.alphabet];
        let mut seen = vec![false; panel.length * panel.alphabet];
        let mut order: Vec<Vec<u8>> = (0..panel.length).map(|_| Vec::new()).collect();
        let mut total = 0.0;
        for &member in members {
            let index = member as usize;
            total += weights[index];
            for (position, &symbol) in panel.at(index).iter().enumerate() {
                let slot = position * panel.alphabet + symbol as usize;
                if !seen[slot] {
                    seen[slot] = true;
                    order[position].push(symbol);
                }
                weight[slot] += weights[index];
            }
        }
        let subtotal = panel.costs.map_or_else(Vec::new, |_| {
            let mut subtotal = vec![0.0f64; panel.length * panel.alphabet];
            for (position, present) in order.iter().enumerate() {
                let row = position * panel.alphabet;
                for symbol in 0..panel.alphabet {
                    let mut sum = 0.0;
                    for &other in present {
                        if other as usize != symbol {
                            sum += weight[row + other as usize]
                                * panel.cost(position, symbol as u8, other);
                        }
                    }
                    subtotal[row + symbol] = sum;
                }
            }
            subtotal
        });
        Self {
            alphabet: panel.alphabet,
            weight,
            subtotal,
            total,
        }
    }

    /// Total weighted distance from `candidate` to every member.
    ///
    /// Two formulas. For a candidate $i$, under Hamming it is
    /// $W_C - f_{C,t}(i_t)$ per position $t$; under a general cost it is the
    /// position's subtotal for the candidate's symbol.
    /// They agree in exact arithmetic and not in the last bit, so the choice
    /// follows whether a cost table is present. Either way the positions are
    /// added in order.
    // Not `mul_add`: the terms are a product then a sum, rounded twice.
    fn medoid_cost(&self, panel: &SequenceSet, candidate: &[u8]) -> f64 {
        let table = if panel.costs.is_none() {
            &self.weight
        } else {
            &self.subtotal
        };
        let mut cost = 0.0;
        for (position, &symbol) in candidate.iter().enumerate() {
            let value = table[position * self.alphabet + symbol as usize];
            cost += if panel.costs.is_none() {
                self.total - value
            } else {
                value
            };
        }
        cost
    }
}

/// Members of each cluster, in ascending index.
// `usize as u32` on a sequence index. `SequenceSet::builder` refuses a panel of more than
// `u32::MAX` sequences, so it cannot truncate.
fn members_by_cluster(labels: &[u32], k: usize) -> Vec<Vec<u32>> {
    let mut members: Vec<Vec<u32>> = (0..k).map(|_| Vec::new()).collect();
    for (index, &label) in labels.iter().enumerate() {
        members[label as usize].push(index as u32);
    }
    members
}

/// Every restart of the k-medoids fit, and the best of them.
///
/// Restart `i` seeds by weighted k-means++ from `Stream::seeded(restarts.seeds()[i])`
/// and then alternates assignment and medoid update, to convergence or
/// `max_iterations`. The restarts run in parallel,
/// each with its own stream.
///
/// The [`KMedoidsFit`] holds the final medoids, the labels, the total weighted
/// distance to the chosen medoids, which is what the restarts are chosen on,
/// and in its diagnostics the iterations run and whether it converged. The
/// best attempt is refused when its loop stopped at `max_iterations` with a
/// medoid still moving, unless `policy` accepts non-convergence.
///
/// # Errors
///
/// [`FitError::Refused`], with the attempt inside, when the best attempt did
/// not converge and `policy` does not accept that. [`FitError::Failed`] with
/// [`Error::Input`] when the weights do not match the panel one to
/// one or a weight is negative or not finite, [`Error::Types`] when `k` is
/// zero or more than the sequences, and [`Error::NoRestarts`] without a
/// restart.
pub fn kmedoids(
    panel: &SequenceSet<'_>,
    weights: &[f64],
    k: usize,
    restarts: &Restarts,
    max_iterations: usize,
    policy: FitPolicy,
) -> Result<KMedoidsFit, FitError<KMedoidsFit, Error>> {
    refuse(kmedoids_unrefused(
        panel,
        weights,
        k,
        restarts,
        max_iterations,
        policy,
    )?)
}

/// [`kmedoids`] with the best attempt returned whether or not it converged.
pub(crate) fn kmedoids_unrefused(
    panel: &SequenceSet<'_>,
    weights: &[f64],
    k: usize,
    restarts: &Restarts,
    max_iterations: usize,
    policy: FitPolicy,
) -> Result<KMedoidsFit, Error> {
    check_weights(panel.count, weights)?;
    check_types(panel.count, k)?;
    fit(
        panel,
        panel.count,
        weights,
        k,
        restarts,
        max_iterations,
        policy,
    )
}

/// The costs from every symbol at every position to a set of medoids, in
/// groups of `LANES` medoids: lane `r` of row `t * alphabet + a` of group
/// `g` is $c_t(a, m_t)$ for the medoid $m$ at `medoids[g * LANES + r]`, and
/// `+0.0` where $a$ is the medoid's own symbol or the lane has no medoid.
///
/// A sequence's distances to the medoids of a group are the sums of the rows
/// of its symbols, position after position. Each lane adds the terms of
/// [`SequenceSet::distance`] in the same order, with `+0.0` in place of the
/// terms it skips. A sum that starts at `+0.0` is never `-0.0`, so adding
/// `+0.0` changes no bit of it, and each lane is that distance exactly.
struct MedoidTable<const LANES: usize> {
    groups: Vec<Vec<[f64; LANES]>>,
    medoids: usize,
}

impl<const LANES: usize> MedoidTable<LANES> {
    fn new(panel: &SequenceSet<'_>, costs: &[f64], medoids: &[u32]) -> Self {
        let alphabet = panel.alphabet;
        let groups = medoids
            .chunks(LANES)
            .map(|group| {
                let mut rows = vec![[0.0; LANES]; panel.length * alphabet];
                for (lane, &medoid) in group.iter().enumerate() {
                    let target = panel.at(medoid as usize);
                    for (position, &to) in target.iter().enumerate() {
                        for from in 0..alphabet {
                            if from != usize::from(to) {
                                rows[position * alphabet + from][lane] = costs
                                    [(position * alphabet + from) * alphabet + usize::from(to)];
                            }
                        }
                    }
                }
                rows
            })
            .collect();
        Self {
            groups,
            medoids: medoids.len(),
        }
    }

    /// The distances of `sequence` to the medoids of `group`.
    fn sums(group: &[[f64; LANES]], alphabet: usize, sequence: &[u8]) -> [f64; LANES] {
        let mut sums = [0.0; LANES];
        for (position, &symbol) in sequence.iter().enumerate() {
            let row = &group[position * alphabet + usize::from(symbol)];
            for (sum, cost) in sums.iter_mut().zip(row) {
                *sum += cost;
            }
        }
        sums
    }

    /// As [`SequenceSet::nearest`]: the rank of the closest medoid, the
    /// earliest on a tie, and the distance to it.
    fn nearest(&self, alphabet: usize, sequence: &[u8]) -> (usize, f64) {
        let mut best = (0usize, f64::INFINITY);
        for (group, rows) in self.groups.iter().enumerate() {
            let sums = Self::sums(rows, alphabet, sequence);
            let first = group * LANES;
            for (lane, &distance) in sums[..LANES.min(self.medoids - first)].iter().enumerate() {
                if distance < best.1 {
                    best = (first + lane, distance);
                }
            }
        }
        best
    }

    /// `f` of every sequence `0..count` of `panel` and its nearest medoid.
    fn each_nearest<T: Send>(
        &self,
        panel: &SequenceSet<'_>,
        count: usize,
        f: impl Fn(usize, (usize, f64)) -> T + Sync,
    ) -> Vec<T> {
        (0..count)
            .into_par_iter()
            .map(|index| f(index, self.nearest(panel.alphabet, panel.at(index))))
            .collect()
    }
}

impl FitDistance for SequenceSet<'_> {
    fn nearest(&self, index: usize, medoids: &[u32]) -> (usize, f64) {
        Self::nearest(self, index, medoids)
    }

    // Under a cost table, the costs to the medoids are laid out once per call
    // as a `MedoidTable`, so a sequence's distances to eight medoids, or to
    // the one the seeding added, are one pass over its positions with no
    // branch. Plain Hamming counts mismatches eight bytes at a time and needs
    // no table.
    fn each_nearest<T: Send>(
        &self,
        count: usize,
        medoids: &[u32],
        f: impl Fn(usize, (usize, f64)) -> T + Sync,
    ) -> Vec<T> {
        let Some(costs) = self.costs else {
            return (0..count)
                .into_par_iter()
                .map(|index| f(index, Self::nearest(self, index, medoids)))
                .collect();
        };
        if medoids.len() == 1 {
            let table = MedoidTable::<1>::new(self, costs, medoids);
            table.each_nearest(self, count, f)
        } else {
            let table = MedoidTable::<8>::new(self, costs, medoids);
            table.each_nearest(self, count, f)
        }
    }

    fn each_distance(
        &self,
        count: usize,
        candidates: &[u32],
        mut visit: impl FnMut(usize, &[f64; LANES]),
    ) {
        let Some(costs) = self.costs else {
            let mut to = [0.0; LANES];
            for index in 0..count {
                let sequence = self.at(index);
                for (to, &candidate) in to.iter_mut().zip(candidates) {
                    *to = self.distance(sequence, self.at(candidate as usize));
                }
                visit(index, &to);
            }
            return;
        };
        let table = MedoidTable::<LANES>::new(self, costs, candidates);
        for rows in &table.groups {
            for index in 0..count {
                visit(
                    index,
                    &MedoidTable::sums(rows, self.alphabet, self.at(index)),
                );
            }
        }
    }

    // Parallel over clusters, serial within one. The candidate scan takes the
    // first member attaining the minimum, so splitting a cluster across
    // threads would need that tie-break reassembled.
    fn medoids_from(&self, weights: &[f64], labels: &[u32], k: usize) -> Vec<Option<u32>> {
        members_by_cluster(labels, k)
            .par_iter()
            .map(|members| {
                let first = *members.first()?;
                let frequencies = Frequencies::build(self, members, weights);
                let mut best = first;
                let mut best_cost: Option<f64> = None;
                for &candidate in members {
                    let cost = frequencies.medoid_cost(self, self.at(candidate as usize));
                    if best_cost.is_none_or(|previous| cost < previous) {
                        best = candidate;
                        best_cost = Some(cost);
                    }
                }
                Some(best)
            })
            .collect()
    }
}

/// $\sum_{j \in c} w_j \thinspace d(i, j)$ for every sequence $i$ and cluster $c$.
///
/// Row-major by sequence, $k$ columns. One symbol-weight table per cluster,
/// then one pass over the sequences, so the cost is linear in them.
fn cluster_sums(panel: &SequenceSet, weights: &[f64], labels: &[u32], k: usize) -> Vec<f64> {
    let tables: Vec<Frequencies> = members_by_cluster(labels, k)
        .iter()
        .map(|members| Frequencies::build(panel, members, weights))
        .collect();

    let mut flat = vec![0.0f64; panel.count * k];
    flat.par_chunks_mut(k).enumerate().for_each(|(index, row)| {
        let sequence = panel.at(index);
        for (cluster, slot) in row.iter_mut().enumerate() {
            *slot = tables[cluster].medoid_cost(panel, sequence);
        }
    });
    flat
}

/// $\sum_{j \in c} w_j \thinspace d(i, j)$ for every sequence $i$ and cluster $c$, checked.
///
/// The position-wise counterpart of
/// [`CondensedMatrix::cluster_distance_sums`](crate::CondensedMatrix::cluster_distance_sums),
/// with the same contract: $n k$ sums row-major by sequence, so the caller
/// picks the denominator. Linear rather than quadratic because the distance
/// factorises.
///
/// # Errors
///
/// [`Error::Input`] when the weights or labels do not match the panel
/// one to one, a weight is negative or not finite, or a label is not below
/// $k$.
pub fn cluster_distance_sums(
    panel: &SequenceSet<'_>,
    weights: &[f64],
    labels: &[u32],
    k: usize,
) -> Result<Vec<f64>, Error> {
    check_partition(panel.count, weights, labels, k)?;
    if k == 0 {
        return Ok(Vec::new());
    }
    Ok(cluster_sums(panel, weights, labels, k))
}

/// The weighted average silhouette width of a partition, under a position-wise
/// distance.
///
/// `labels` are the caller's cluster numbers; they are ranked in ascending
/// order. See [`crate::silhouette`] for the weighting. Returns [`None`] for
/// fewer than two distinct labels or when no sequence can be scored.
///
/// # Errors
///
/// [`Error::Input`] when the weights or labels do not match the panel
/// one to one, or a weight is negative or not finite.
pub fn silhouette(
    panel: &SequenceSet<'_>,
    weights: &[f64],
    labels: &[u32],
) -> Result<Option<f64>, Error> {
    check_lengths(panel.count, weights, labels.len())?;
    let (ranks, k) = rank_labels(labels);
    if k < 2 {
        return Ok(None);
    }
    let sums = cluster_sums(panel, weights, &ranks, k);
    Ok(weighted_average(&sums, k, |index| index, weights, &ranks))
}

#[cfg(test)]
mod tests {
    use super::{SequenceSet, kmedoids, silhouette};
    use crate::Restarts;
    use epistat_core::Seed;
    use epistat_core::{FitError, FitPolicy};

    #[test]
    fn plain_hamming_counts_the_bytes_that_differ() {
        let mut state = 12345u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) as u8
        };
        for length in [1usize, 2, 7, 8, 9, 15, 16, 17, 31, 64, 100, 121] {
            for alphabet in [2u8, 6, 200] {
                let encoded: Vec<u8> = (0..length * 6).map(|_| next() % alphabet).collect();
                let panel = SequenceSet::builder(&encoded)
                    .length(length)
                    .alphabet(usize::from(alphabet))
                    .build()
                    .unwrap();
                for a in 0..6 {
                    for b in 0..6 {
                        let (left, right) = (panel.at(a), panel.at(b));
                        let mut expected = 0.0_f64;
                        for p in 0..length {
                            if left[p] != right[p] {
                                expected += 1.0;
                            }
                        }
                        assert_eq!(panel.distance(left, right).to_bits(), expected.to_bits());
                    }
                }
            }
        }
    }

    fn one() -> Restarts {
        Restarts::from_seed(Seed(1), 1).unwrap()
    }

    #[test]
    fn the_cost_table_lanes_give_the_nearest_medoid_to_the_bit() {
        use crate::fit::FitDistance;
        let mut state = 99u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            state >> 33
        };
        for (count, length, alphabet) in [(40, 1, 2), (300, 7, 3), (500, 15, 6), (257, 33, 11)] {
            let encoded: Vec<u8> = (0..count * length)
                .map(|_| (next() % alphabet as u64) as u8)
                .collect();
            // Costs from a few values, so that sums tie, with zeros of both
            // signs and an infinity.
            let values = [0.25, 1.0, 1.5, 0.0, -0.0, 3.0, f64::INFINITY, 0.1];
            let costs: Vec<f64> = (0..length * alphabet * alphabet)
                .map(|_| {
                    let pick = next() % 64;
                    if pick < 60 {
                        values[(pick % 6) as usize]
                    } else {
                        values[(pick % 8) as usize]
                    }
                })
                .collect();
            let panel = SequenceSet::builder(&encoded)
                .length(length)
                .alphabet(alphabet)
                .costs(&costs)
                .build()
                .unwrap();
            for k in [1, 2, 7, 8, 9, 17] {
                let medoids: Vec<u32> = (0..k).map(|_| (next() % count as u64) as u32).collect();
                let expected: Vec<(usize, u64)> = (0..count)
                    .map(|index| {
                        let (rank, distance) = panel.nearest(index, &medoids);
                        (rank, distance.to_bits())
                    })
                    .collect();
                for got in epistat_testkit::on_threads(&[1, 4], || {
                    panel.each_nearest(count, &medoids, |_, (rank, distance)| {
                        (rank, distance.to_bits())
                    })
                }) {
                    assert_eq!(got, expected, "{count} sequences of {length}, k {k}");
                }
            }
        }
    }

    /// Twelve sequences with weights, and the partition `wcKMedoids` of
    /// WeightedCluster returned for them.
    const SEQUENCES: [&str; 12] = [
        "GGGEEEEE", "GGVVEEEE", "GGGGTTTE", "NNNNNNNN", "GGGNNNNN", "GGEEEEEE", "GGVVVEEE",
        "CGGGEEEE", "GNNNEEEE", "GGGGGTTT", "NNNGGGGG", "EEEEEEEE",
    ];
    const WEIGHTS: [f64; 12] = [
        4000.0, 3500.0, 40.0, 30.0, 8.0, 6.0, 5.0, 3.0, 2.0, 1.0, 1.0, 1.0,
    ];
    const PARTITION: [u32; 12] = [1, 2, 1, 4, 4, 1, 2, 1, 1, 1, 4, 1];

    /// Rank-encoded over the sorted alphabet.
    // `usize as u8` on a rank in an alphabet of five.
    fn encoded() -> (Vec<u8>, usize) {
        let mut alphabet: Vec<char> = SEQUENCES.iter().flat_map(|s| s.chars()).collect();
        alphabet.sort_unstable();
        alphabet.dedup();
        let bytes = SEQUENCES
            .iter()
            .flat_map(|s| s.chars())
            .map(|c| alphabet.iter().position(|&a| a == c).unwrap_or(0) as u8)
            .collect();
        (bytes, alphabet.len())
    }

    #[test]
    fn the_silhouette_is_weightedclusters_asww() {
        // `wcClusterQuality(d, cl, weights = w)$stats[["ASWw"]]`, WeightedCluster
        // 2.0, TraMineR 2.2.13, R 4.6.1, on Hamming distances.
        let (bytes, alphabet) = encoded();
        let panel = SequenceSet::builder(&bytes)
            .length(8)
            .alphabet(alphabet)
            .build()
            .expect("a valid panel");
        let value = silhouette(&panel, &WEIGHTS, &PARTITION).unwrap().unwrap();
        assert!((value - 0.981_074_279_353).abs() < 1e-9, "{value}");
    }

    #[test]
    fn fewer_than_two_labels_have_no_silhouette() {
        let (bytes, alphabet) = encoded();
        let panel = SequenceSet::builder(&bytes)
            .length(8)
            .alphabet(alphabet)
            .build()
            .expect("a valid panel");
        assert_eq!(silhouette(&panel, &WEIGHTS, &[3; 12]).unwrap(), None);
    }

    #[test]
    fn unit_costs_are_hamming() {
        // A dense cost table of ones is plain Hamming, through the general
        // branch of the medoid cost rather than the `W - f_p` shortcut.
        let (bytes, alphabet) = encoded();
        let ones = vec![1.0; 8 * alphabet * alphabet];
        let plain = SequenceSet::builder(&bytes)
            .length(8)
            .alphabet(alphabet)
            .build()
            .expect("a valid panel");
        let costed = SequenceSet::builder(&bytes)
            .length(8)
            .alphabet(alphabet)
            .costs(&ones)
            .build()
            .expect("a valid panel");
        let left = silhouette(&plain, &WEIGHTS, &PARTITION).unwrap().unwrap();
        let right = silhouette(&costed, &WEIGHTS, &PARTITION).unwrap().unwrap();
        assert!((left - right).abs() < 1e-12, "{left} against {right}");
    }

    #[test]
    fn two_clean_groups_are_found() {
        // Six sequences of 0 with one stray symbol each, six of 1, in a panel
        // of length 5, so the heaviest of each group is its medoid.
        let mut encoded = Vec::new();
        for group in 0..2u8 {
            for stray in 0..6usize {
                let mut sequence = [group; 5];
                sequence[stray % 5] = 2;
                encoded.extend_from_slice(&sequence);
            }
        }
        let panel = SequenceSet::builder(&encoded)
            .length(5)
            .alphabet(3)
            .build()
            .unwrap();
        let weights: Vec<f64> = (0..12).map(|i| 1.0 + f64::from(i % 6)).collect();
        let four = Restarts::from_seed(Seed(3), 4).unwrap();
        let fit = kmedoids(&panel, &weights, 2, &four, 20, FitPolicy::strict()).unwrap();
        assert!(fit.converged());
        assert_eq!(fit.labels.len(), 12);
        let first = fit.labels[0];
        assert!(fit.labels[..6].iter().all(|&label| label == first));
        assert!(fit.labels[6..].iter().all(|&label| label != first));
        let again = kmedoids(&panel, &weights, 2, &four, 20, FitPolicy::strict()).unwrap();
        assert_eq!(fit, again);
        assert!(silhouette(&panel, &weights, &fit.labels).unwrap().unwrap() > 0.5);
    }

    #[test]
    fn a_fit_stopped_before_convergence_is_refused_unless_accepted() {
        // Twelve sequences in three groups; one iteration from random
        // medoids leaves a medoid to move for at least one seed.
        let encoded: Vec<u8> = (0..60u8).map(|i| (i / 7 + i % 3) % 3).collect();
        let panel = SequenceSet::builder(&encoded)
            .length(5)
            .alphabet(3)
            .build()
            .unwrap();
        let weights: Vec<f64> = (0..12).map(|i| 1.0 + f64::from(i % 5)).collect();
        let unconverged = (0..64)
            .find_map(|seed| {
                let one = Restarts::from_seeds(vec![Seed(seed)]).unwrap();
                let accepted = FitPolicy::strict().accept_non_convergence();
                let fit = kmedoids(&panel, &weights, 3, &one, 1, accepted).unwrap();
                (!fit.converged()).then_some((one, fit))
            })
            .expect("a seed whose single iteration moves a medoid");
        let (one, fit) = unconverged;
        assert_eq!(fit.iterations(), 1);
        let refused = kmedoids(&panel, &weights, 3, &one, 1, FitPolicy::strict()).unwrap_err();
        assert!(matches!(refused, FitError::Refused(_)));
        // The same fit is inside the refusal; only the acceptance recorded in
        // its diagnostics differs.
        let inside = refused.fit().unwrap();
        assert_eq!(
            (&inside.medoids, &inside.labels, inside.objective.to_bits()),
            (&fit.medoids, &fit.labels, fit.objective.to_bits())
        );
        assert!(!inside.converged());
    }

    #[test]
    fn explicit_seeds_keep_the_best_single_restart_fit() {
        let encoded: Vec<u8> = (0..12u8)
            .flat_map(|i| [i % 3, (i / 2) % 3, i % 2])
            .collect();
        let panel = SequenceSet::builder(&encoded)
            .length(3)
            .alphabet(3)
            .build()
            .unwrap();
        let weights: Vec<f64> = (0..12).map(|i| 1.0 + f64::from(i % 4)).collect();
        let seeds: Vec<Seed> = [5, 5 + 7919, 5 + 2 * 7919, 5 + 3 * 7919].map(Seed).to_vec();
        let all = kmedoids(
            &panel,
            &weights,
            3,
            &Restarts::from_seeds(seeds.clone()).unwrap(),
            20,
            FitPolicy::strict(),
        )
        .unwrap();
        let best = seeds
            .iter()
            .map(|&seed| {
                kmedoids(
                    &panel,
                    &weights,
                    3,
                    &Restarts::from_seeds(vec![seed]).unwrap(),
                    20,
                    FitPolicy::strict(),
                )
                .unwrap()
            })
            .reduce(|best, next| {
                if next.objective < best.objective {
                    next
                } else {
                    best
                }
            })
            .unwrap();
        assert_eq!(all, best);
    }

    #[test]
    fn invalid_panels_and_fits_are_refused() {
        assert!(
            SequenceSet::builder(&[0, 1, 0])
                .length(0)
                .alphabet(2)
                .build()
                .is_err()
        );
        assert!(
            SequenceSet::builder(&[0, 1, 0])
                .length(2)
                .alphabet(2)
                .build()
                .is_err()
        );
        assert!(
            SequenceSet::builder(&[0, 3])
                .length(2)
                .alphabet(2)
                .build()
                .is_err()
        );
        assert!(
            SequenceSet::builder(&[0, 1])
                .length(2)
                .alphabet(2)
                .costs(&[1.0; 7])
                .build()
                .is_err()
        );
        let panel = SequenceSet::builder(&[0, 1, 1, 0])
            .length(2)
            .alphabet(2)
            .build()
            .unwrap();
        assert!(kmedoids(&panel, &[1.0, 1.0], 0, &one(), 5, FitPolicy::strict()).is_err());
        assert!(kmedoids(&panel, &[1.0, 1.0], 3, &one(), 5, FitPolicy::strict()).is_err());
        assert!(kmedoids(&panel, &[1.0], 1, &one(), 5, FitPolicy::strict()).is_err());
    }
}
