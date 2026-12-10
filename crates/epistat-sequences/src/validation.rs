//! Validation of a typology: agreement between partitions, the costs derived
//! from data, and the replicate loops that compare a fit with null data and
//! with refits.
//!
//! [`fit_typology`] fits one typology: it takes the distance's costs, derived
//! from the weights unless they are given, fits k-medoids with restarts and
//! scores the fit by its silhouette. [`null_silhouettes`] runs one (k, null model) batch of a parametric
//! bootstrap: draw null data, collapse it to distinct sequences, derive the
//! distance's costs from the null's own sequences unless they are given, fit
//! k-medoids and score the
//! fit by its silhouette. A typology whose silhouette is not above those of its
//! nulls has not found structure. [`refit_agreements`] runs one k of a
//! stability check: derive costs from each replicate's weights unless they are
//! given, refit, and
//! compare the refit with a reference partition by [`partition_agreement`].
//!
//! # Algorithm
//!
//! Partition agreement. With a contingency table of weights $n_{ab}$ between
//! the labels $a$ of the first partition and $b$ of the second, row totals
//! $n_{a+}$, column totals $n_{+b}$ and total $n$, and $P(x) = x (x - 1) / 2$
//! extended to real $x$, the weighted adjusted Rand index \[1\] is
//!
//! $$
//! \text{ARI} = \frac{I - E}{M - E}, \qquad
//! I = \sum_{a,b} P(n_{ab}), \qquad
//! E = \frac{\sum_a P(n_{a+}) \sum_b P(n_{+b})}{P(n)}, \qquad
//! M = \frac{1}{2} \Bigl( \sum_a P(n_{a+}) + \sum_b P(n_{+b}) \Bigr),
//! $$
//!
//! with $E = 0$ when $P(n) = 0$.
//!
//! The share agreeing matches types greedily: the cells of the table are taken
//! heaviest first, ties by the pair of labels, and a cell is kept when neither
//! of its labels is matched yet. The share is the weight of the kept cells over
//! $n$.
//!
//! Transition costs for dynamic Hamming distance \[2\]. Let $n_s(a, b)$ be the
//! weight of the sequences in state $a$ at position $s$ and in state $b$ at
//! position $s + 1$, and
//!
//! $$
//! p_s(a, b) = \frac{n_s(a, b)}{\sum_{b^{\prime}} n_s(a, b^{\prime})}
//! $$
//!
//! the weighted rate of moving from $a$ to $b$, staying in $a$ included, and
//! zero where no weight is in $a$ at position $s$. For sequences of length $T$
//! the cost of a pair $a \ne b$ at position $t$ is
//!
//! $$
//! c_t(a, b) = 2 - \frac{1}{\lvert S_t \rvert} \sum_{s \in S_t} \bigl( p_s(a, b) + p_s(b, a) \bigr),
//! \qquad S_t = \lbrace t - 1, t \rbrace \cap \lbrace 0, \dots, T - 2 \rbrace,
//! $$
//!
//! the mean over the steps into and out of the position, and $c_t(a, a) = 0$.
//! Position 0 has only the step out of it, the last position only the step
//! into it, and with $T = 1$, where $S_t$ is empty, every $c_t(a, b)$ is 2.
//! The pooled substitution costs for optimal matching are
//!
//! $$
//! s(a, b) = 2 - p(a, b) - p(b, a), \qquad a \ne b,
//! $$
//!
//! with the rates $p$ pooled over every step of every sequence, as in the
//! `TRATE` option of TraMineR \[3\]. The indel cost is
//! $g = \max_{a \ne b} s(a, b) / 2$, or 1 when the alphabet has a single
//! state.
//!
//! Each replicate is independent, and the position-wise replicates run in
//! parallel. Optimal-matching replicates run one at a time, because each holds
//! a quadratic triangle and its construction and the fit over it are already
//! parallel. Replicate $r$ draws and seeds its fit with
//! [`replicate_seed`]`(seed, r)` of its root seed, so the result does not
//! depend on the thread count.
//!
//! # Summation order
//!
//! Keyed totals, such as the contingency cells and the row totals of a
//! transition, are accumulated in the order their keys were first seen, and
//! the sums over them are taken in that order. Those sums use
//! [`epistat_stats::sum::compensated`], Neumaier's compensated sum, whose order
//! of operations is fixed.
//!
//! # Edge cases
//!
//! - Empty input, or a total weight that is not positive, gives `None` for
//!   both agreement measures. The ARI is also `None` when $M = E$, as when
//!   both partitions are a single cluster.
//! - A null with fewer than $k$ distinct sequences, or a refit with fewer than
//!   $k$ sequences of positive weight, gives `None` for that replicate. So does
//!   a null whose fit has no silhouette, with fewer than two types.
//! - Negative and NaN weights are refused, as are weights, symbols and cost
//!   tables that do not match the panel.
//!
//! # References
//!
//! 1. Hubert L, Arabie P. Comparing partitions. J Classif. 1985;2(1):193-218.
//!    doi:10.1007/BF01908075
//! 2. Lesnard L. Setting cost in optimal matching to uncover contemporaneous
//!    socio-temporal patterns. Sociol Methods Res. 2010;38(3):389-419.
//!    doi:10.1177/0049124110362526
//! 3. Gabadinho A, Ritschard G, Müller NS, Studer M. Analyzing and visualizing
//!    state sequences in R with TraMineR. J Stat Softw. 2011;40(4):1-37.
//!    doi:10.18637/jss.v040.i04
//! 4. Studer M. WeightedCluster library manual: a practical guide to creating
//!    typologies of trajectories in the social sciences with R. LIVES Working
//!    Papers 24. Lausanne: NCCR LIVES; 2013.

#![expect(
    clippy::cast_possible_truncation,
    reason = "sequence indices are bounded by the u32 limit checked when a panel or triangle is built, symbol ranks by the alphabet, cluster ranks by the number of labels, and costs are narrowed to the single precision of the triangle"
)]

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};

use rayon::prelude::*;

use epistat_core::{Bootstrap, FitError, FitPolicy, InputError, Seed};
use epistat_rng::replicate_seed;
use epistat_stats::sum::compensated;

use crate::costs::{Costs, OmCosts, check_position_costs, restrict_position_costs};
use crate::error::{ORIGIN, check_symbols, length, weights as check_weight_values};
use crate::nulls::{self, NullModel};
use crate::optimal_matching::CondensedMatrix;
use crate::positionwise::{self, SequenceSet};
use crate::{Error, KMedoidsFit, Restarts};

/// The distances a typology can be fitted with, each with its costs.
///
/// The costs belong to the distance, so a fit reads them from here and never
/// from a [`SequenceSet`]; the functions of this module refuse a set that
/// carries a cost table. With [`Costs::Derived`] each fit derives its costs
/// from the weights it fits, as described in the module documentation.
///
/// ```
/// use epistat_sequences::{ConstantCosts, Costs, Distance, OmCosts};
///
/// let derived = Distance::optimal_matching();
/// assert_eq!(derived, Distance::named("om")?);
/// let given = Distance::OptimalMatching {
///     costs: Costs::Given(OmCosts::constant(4, ConstantCosts { substitution: 2.0, indel: 1.0 })?),
/// };
/// assert_eq!(given.name(), "om");
/// # Ok::<(), epistat_sequences::Error>(())
/// ```
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Distance {
    /// One per mismatched position.
    Hamming,
    /// Hamming with position-specific costs, a dense
    /// `length * alphabet * alphabet` table indexed
    /// `(position * alphabet + first) * alphabet + second`; derived, they are
    /// those of [`transition_costs`].
    DynamicHamming {
        /// The position-wise costs.
        costs: Costs<Vec<f64>>,
    },
    /// Optimal matching; derived, its costs are [`OmCosts::trate`].
    OptimalMatching {
        /// The substitution and indel costs.
        costs: Costs<OmCosts>,
    },
}

impl Distance {
    /// Dynamic Hamming distance with costs derived in each fit.
    #[must_use]
    pub const fn dynamic_hamming() -> Self {
        Self::DynamicHamming {
            costs: Costs::Derived,
        }
    }

    /// Optimal matching with costs derived in each fit.
    #[must_use]
    pub const fn optimal_matching() -> Self {
        Self::OptimalMatching {
            costs: Costs::Derived,
        }
    }

    /// The distance named `name`, with costs derived in each fit: `"hamming"`,
    /// `"dhd"` (dynamic Hamming) or `"om"` (optimal matching).
    ///
    /// # Errors
    ///
    /// [`Error::UnknownDistance`] for any other name.
    pub fn named(name: &str) -> Result<Self, Error> {
        match name {
            "hamming" => Ok(Self::Hamming),
            "dhd" => Ok(Self::dynamic_hamming()),
            "om" => Ok(Self::optimal_matching()),
            other => Err(Error::UnknownDistance {
                name: other.to_owned(),
            }),
        }
    }

    /// The name [`named`](Self::named) reads: `"hamming"`, `"dhd"` or `"om"`.
    #[must_use]
    pub const fn name(&self) -> &'static str {
        match self {
            Self::Hamming => "hamming",
            Self::DynamicHamming { .. } => "dhd",
            Self::OptimalMatching { .. } => "om",
        }
    }

    /// Whether each fit holds a quadratic triangle of distances.
    const fn is_optimal_matching(&self) -> bool {
        matches!(self, Self::OptimalMatching { .. })
    }
}

epistat_core::spec! {
    /// The options every fit in a batch shares: the distance, the number of
    /// types, the restarts and the iterations of each, and what a fit
    /// accepts of its own convergence.
    ///
    /// The functions of this module fit once per null replicate or per refit,
    /// and each fit draws its restart seeds with
    /// [`Restarts::from_seed`]`(seed, restarts)` from its own seed:
    /// [`replicate_seed`]`(bootstrap.seed, r)` for null replicate $r$ of
    /// [`null_silhouettes`], which is also the seed of that replicate's null
    /// draw, and `seed` itself for every refit of [`refit_agreements`] and for
    /// [`fit_typology`]. A caller that needs other restart seeds calls
    /// [`positionwise::kmedoids`] or [`CondensedMatrix::kmedoids`] with
    /// [`Restarts::from_seeds`].
    ///
    /// ```
    /// use epistat_sequences::validation::{Distance, KMedoids};
    ///
    /// let options = KMedoids::new(Distance::Hamming, 3_usize).restarts(4_usize);
    /// assert_eq!((*options.get_k(), *options.get_max_iterations()), (3, 100));
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct KMedoids {
        required {
            /// The distance the fits use.
            distance / get_distance: Distance, r "method";
            /// The number of types.
            k / get_k: usize, r "k";
        }
        optional {
            /// The number of restarts of a fit, at least one.
            restarts / get_restarts: usize = 10, r _;
            /// The most iterations of each restart's alternating loop.
            max_iterations / get_max_iterations: usize = 100, r _;
            /// What a fit accepts when the best restart's loop stopped at
            /// `max_iterations` with a medoid still moving. Refused by
            /// default.
            policy / get_policy: FitPolicy = FitPolicy::strict(), r _;
        }
    }
}

/// A fitted typology: the best of the restarts and its silhouette.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct Typology {
    /// The best attempt: its medoids, the cluster of each sequence, and the
    /// objective.
    pub attempt: KMedoidsFit,
    /// The weighted average silhouette width, or [`None`] when it is undefined:
    /// fewer than two types, or no sequence that can be scored.
    pub silhouette: Option<f64>,
}

/// Agreement between two partitions of the same weighted sequences.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct Agreement {
    /// Weighted adjusted Rand index, or [`None`] when it is undefined: no
    /// sequences, no positive total weight, or a ceiling equal to the expected
    /// index, as when both partitions are a single type.
    pub adjusted_rand: Option<f64>,
    /// Weighted share of sequences whose types correspond after the greedy
    /// relabelling, or [`None`] when there are no sequences or no positive
    /// total weight.
    pub share_agreeing: Option<f64>,
    /// `(type in first, type in second)` in the order the greedy relabelling
    /// matched them.
    pub correspondence: Vec<(u32, u32)>,
    /// Distinct types in the first partition.
    pub k_first: usize,
    /// Distinct types in the second partition.
    pub k_second: usize,
}

/// Per-key totals that remember the order keys were first seen in.
///
/// The sums over them add in that order, so it is part of the result.
struct Ordered<K> {
    index: HashMap<K, usize>,
    keys: Vec<K>,
    totals: Vec<f64>,
}

impl<K: std::hash::Hash + Eq + Copy> Ordered<K> {
    fn new() -> Self {
        Self {
            index: HashMap::new(),
            keys: Vec::new(),
            totals: Vec::new(),
        }
    }

    fn add(&mut self, key: K, value: f64) {
        if let Some(&at) = self.index.get(&key) {
            self.totals[at] += value;
        } else {
            self.index.insert(key, self.keys.len());
            self.keys.push(key);
            self.totals.push(0.0 + value);
        }
    }
}

/// $x (x - 1) / 2$, the pair count of $x$ items extended to real $x$.
fn pairs(value: f64) -> f64 {
    value * (value - 1.0) / 2.0
}

/// Compare two labellings of the same weighted sequences.
///
/// The weighted adjusted Rand index and the greedy share agreeing, as defined in
/// the module documentation. Both are [`None`] when the inputs are empty or the
/// total weight is not positive. The adjusted Rand index alone is [`None`] when
/// the index is undefined, as when both partitions are a single type; the share
/// agreeing is defined there.
///
/// # Errors
///
/// [`Error::Input`] when the three inputs differ in length or a weight is
/// negative or NaN.
#[expect(
    clippy::float_cmp,
    reason = "a zero pair count and a ceiling equal to the expected value are the undefined cases"
)]
pub fn partition_agreement(
    first: &[u32],
    second: &[u32],
    weights: &[f64],
) -> Result<Agreement, Error> {
    length("second", first.len(), second.len())?;
    length("weights", first.len(), weights.len())?;
    check_weight_values("weights", weights)?;
    if first.is_empty() {
        return Ok(Agreement {
            adjusted_rand: None,
            share_agreeing: None,
            correspondence: Vec::new(),
            k_first: 0,
            k_second: 0,
        });
    }

    let mut contingency: Ordered<(u32, u32)> = Ordered::new();
    let mut rows: Ordered<u32> = Ordered::new();
    let mut columns: Ordered<u32> = Ordered::new();
    let mut total = 0.0;
    for ((&left, &right), &weight) in first.iter().zip(second).zip(weights) {
        contingency.add((left, right), weight);
        rows.add(left, weight);
        columns.add(right, weight);
        total += weight;
    }
    let (k_first, k_second) = (rows.keys.len(), columns.keys.len());
    if total <= 0.0 {
        return Ok(Agreement {
            adjusted_rand: None,
            share_agreeing: None,
            correspondence: Vec::new(),
            k_first,
            k_second,
        });
    }

    let agreements = compensated(contingency.totals.iter().map(|&v| pairs(v)));
    let row_pairs = compensated(rows.totals.iter().map(|&v| pairs(v)));
    let column_pairs = compensated(columns.totals.iter().map(|&v| pairs(v)));
    let all_pairs = pairs(total);
    let expected = if all_pairs == 0.0 {
        0.0
    } else {
        row_pairs * column_pairs / all_pairs
    };
    #[expect(
        clippy::manual_midpoint,
        reason = "the sum is halved in plain arithmetic, which `f64::midpoint` does not promise"
    )]
    let ceiling = (row_pairs + column_pairs) / 2.0;
    let adjusted_rand = if ceiling == expected {
        None
    } else {
        Some((agreements - expected) / (ceiling - expected))
    };

    // Heaviest cell first, ties by the pair of types, and a cell is kept when
    // neither of its types is matched yet.
    let mut cells: Vec<((u32, u32), f64)> = contingency
        .keys
        .iter()
        .copied()
        .zip(contingency.totals.iter().copied())
        .collect();
    cells.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(Ordering::Equal)
            .then(a.0.cmp(&b.0))
    });
    let mut correspondence: Vec<(u32, u32)> = Vec::new();
    let mut matched_first: HashSet<u32> = HashSet::new();
    let mut matched_second: HashSet<u32> = HashSet::new();
    let mut matched = 0.0;
    for ((left, right), weight) in cells {
        if matched_first.contains(&left) || matched_second.contains(&right) {
            continue;
        }
        matched_first.insert(left);
        matched_second.insert(right);
        correspondence.push((left, right));
        matched += weight;
    }

    Ok(Agreement {
        adjusted_rand,
        share_agreeing: Some(matched / total),
        correspondence,
        k_first,
        k_second,
    })
}

/// Weighted counts of moves between states, per group of steps, and the rates
/// they give.
///
/// A group is a step between two positions for [`transition_costs`] and the
/// whole sequence for [`substitution_costs`]. For each (group, state) the
/// targets are remembered in the order they were first seen, which is the order
/// the row total adds in.
struct Tally {
    alphabet: usize,
    counts: Vec<f64>,
    seen: Vec<bool>,
    order: Vec<Vec<u8>>,
}

impl Tally {
    fn new(groups: usize, alphabet: usize) -> Self {
        Self {
            alphabet,
            counts: vec![0.0; groups * alphabet * alphabet],
            seen: vec![false; groups * alphabet * alphabet],
            order: vec![Vec::new(); groups * alphabet],
        }
    }

    fn cell(&self, group: usize, from: usize, to: usize) -> usize {
        (group * self.alphabet + from) * self.alphabet + to
    }

    fn add(&mut self, group: usize, from: u8, to: u8, weight: f64) {
        let at = self.cell(group, usize::from(from), usize::from(to));
        if !self.seen[at] {
            self.seen[at] = true;
            self.order[group * self.alphabet + usize::from(from)].push(to);
        }
        self.counts[at] += weight;
    }

    /// The rate of each move, 0 where the state is never left in the group.
    fn rates(&self, groups: usize) -> Vec<f64> {
        let mut rates = vec![0.0f64; self.counts.len()];
        for group in 0..groups {
            for from in 0..self.alphabet {
                let targets = &self.order[group * self.alphabet + from];
                let total = compensated(
                    targets
                        .iter()
                        .map(|&to| self.counts[self.cell(group, from, usize::from(to))]),
                );
                if total > 0.0 {
                    for &to in targets {
                        let at = self.cell(group, from, usize::from(to));
                        rates[at] = self.counts[at] / total;
                    }
                }
            }
        }
        rates
    }
}

/// Position-specific substitution costs for dynamic Hamming distance.
///
/// Returns the dense `length * alphabet * alphabet` table the position-wise
/// fits read, `(position * alphabet + first) * alphabet + second`, with 0
/// on the diagonal. Every rank below `alphabet` is taken to occur. The cost of
/// a pair is 2 minus the mean, over the steps into and out of the position, of
/// the weighted transition rates in the two directions, as in the module
/// documentation.
///
/// # Errors
///
/// [`Error::Input`] when there is not one weight per sequence of the panel or
/// a weight is negative or not finite.
pub fn transition_costs(panel: &SequenceSet<'_>, weights: &[f64]) -> Result<Vec<f64>, Error> {
    length("weights", panel.count, weights.len())?;
    check_weight_values("weights", weights)?;
    let (length, alphabet) = (panel.length, panel.alphabet);
    let steps = length.saturating_sub(1);

    let mut tally = Tally::new(steps, alphabet);
    for (index, &weight) in weights.iter().enumerate() {
        let sequence = panel.at(index);
        for step in 0..steps {
            tally.add(step, sequence[step], sequence[step + 1], weight);
        }
    }
    let rates = tally.rates(steps);
    let cell = |step: usize, from: usize, to: usize| tally.cell(step, from, to);

    let mut costs = vec![0.0f64; length * alphabet * alphabet];
    for position in 0..length {
        let sides: Vec<usize> = [position.checked_sub(1), Some(position)]
            .into_iter()
            .flatten()
            .filter(|&step| step < steps)
            .collect();
        for first in 0..alphabet {
            for second in 0..alphabet {
                if first == second {
                    continue;
                }
                let mean = if sides.is_empty() {
                    0.0
                } else {
                    let observed = sides.iter().map(|&step| {
                        rates[cell(step, first, second)] + rates[cell(step, second, first)]
                    });
                    compensated(observed) / sides.len() as f64
                };
                costs[(position * alphabet + first) * alphabet + second] = 2.0 - mean;
            }
        }
    }
    Ok(costs)
}

/// The optimal-matching substitution matrix from transition rates pooled over
/// every step (the `"TRATE"` option of TraMineR).
///
/// `sequences` yields each rank-encoded sequence; they need not share a
/// length. Returns the dense `alphabet * alphabet` matrix, row-major, with 0
/// on the diagonal.
///
/// # Errors
///
/// [`Error::Input`] when there is not one weight per sequence, a weight is
/// negative or not finite, or a symbol is not below `alphabet`.
pub fn substitution_costs<'a>(
    sequences: impl Iterator<Item = &'a [u8]>,
    weights: &[f64],
    alphabet: usize,
) -> Result<Vec<f64>, Error> {
    check_weight_values("weights", weights)?;
    let mut tally = Tally::new(1, alphabet);
    let mut sequences = sequences;
    let mut seen = 0_usize;
    while let Some(sequence) = sequences.next() {
        let Some(&weight) = weights.get(seen) else {
            return Err(InputError::Length {
                what: "weights",
                expected: seen + 1 + sequences.count(),
                found: weights.len(),
            }
            .into());
        };
        check_symbols("sequences", sequence, alphabet)?;
        for pair in sequence.windows(2) {
            tally.add(0, pair[0], pair[1], weight);
        }
        seen += 1;
    }
    length("weights", seen, weights.len())?;
    let rates = tally.rates(1);
    let mut costs = vec![0.0f64; alphabet * alphabet];
    for first in 0..alphabet {
        for second in 0..alphabet {
            if first != second {
                costs[first * alphabet + second] =
                    2.0 - (rates[first * alphabet + second] + rates[second * alphabet + first]);
            }
        }
    }
    Ok(costs)
}

/// Half the largest off-diagonal substitution cost, or 1.0 without one.
///
/// # Errors
///
/// [`Error::Input`] when `substitution` is not a dense `alphabet * alphabet`
/// matrix.
pub fn indel_for(substitution: &[f64], alphabet: usize) -> Result<f64, Error> {
    length("substitution", alphabet * alphabet, substitution.len())?;
    let mut largest: Option<f64> = None;
    for first in 0..alphabet {
        for second in 0..alphabet {
            if first != second {
                let cost = substitution[first * alphabet + second];
                // Keeps the first of equal values and replaces only on a
                // strictly greater one.
                if largest.is_none_or(|current| cost > current) {
                    largest = Some(cost);
                }
            }
        }
    }
    Ok(largest.map_or(1.0, |cost| cost / 2.0))
}

/// Duplicate sequences merged with summed weights, heaviest first, ties by the
/// sequence; then re-ranked onto the symbols that occur.
///
/// Returns the merged sequences rank-encoded and concatenated, their weights,
/// and the symbols that occur in ascending order, whose positions are the new
/// ranks. The reduction matters: optimal matching's indel cost is half the
/// largest substitution cost over the alphabet present.
fn collapse(
    drawn: &[u8],
    length: usize,
    weights: &[f64],
    alphabet: usize,
) -> (Vec<u8>, Vec<f64>, Vec<u8>) {
    let mut totals: Ordered<&[u8]> = Ordered::new();
    for (sequence, &weight) in drawn.chunks_exact(length).zip(weights) {
        totals.add(sequence, weight);
    }
    let mut merged: Vec<(&[u8], f64)> = totals.keys.into_iter().zip(totals.totals).collect();
    merged.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(Ordering::Equal)
            .then(a.0.cmp(b.0))
    });

    let mut present = vec![false; alphabet];
    for &(sequence, _) in &merged {
        for &symbol in sequence {
            present[symbol as usize] = true;
        }
    }
    let mut rank = vec![0u8; alphabet];
    let mut kept: Vec<u8> = Vec::new();
    for (symbol, &occurs) in present.iter().enumerate() {
        if occurs {
            rank[symbol] = kept.len() as u8;
            kept.push(symbol as u8);
        }
    }
    let encoded = merged
        .iter()
        .flat_map(|&(sequence, _)| sequence.iter().map(|&symbol| rank[symbol as usize]))
        .collect();
    let weights = merged.iter().map(|&(_, weight)| weight).collect();
    (encoded, weights, kept)
}

/// Every sequence at `order`, gathered into one buffer in that order.
fn gather(panel: &SequenceSet<'_>, order: &[u32]) -> Vec<u8> {
    order
        .iter()
        .flat_map(|&index| panel.at(index as usize).iter().copied())
        .collect()
}

/// The costs of `distance` checked against `set`: a given position-wise table
/// is dense over the set and not negative, and given optimal-matching costs
/// cover its alphabet. A set that carries its own cost table is refused,
/// because the fits read the costs from the distance only.
fn check_costs(set: &SequenceSet<'_>, distance: &Distance) -> Result<(), Error> {
    if set.costs().is_some() {
        return Err(Error::CostsOnSet);
    }
    match distance {
        Distance::DynamicHamming {
            costs: Costs::Given(table),
        } => check_position_costs(table, set.length, set.alphabet),
        Distance::OptimalMatching {
            costs: Costs::Given(costs),
        } => length("costs", set.alphabet, costs.alphabet()),
        _ => Ok(()),
    }
}

/// `typology` as it is when its fit converged or the policy accepts that it
/// did not, and refused otherwise.
fn refuse(typology: Typology) -> Result<Typology, FitError<Typology, Error>> {
    let diagnostics = typology.attempt.diagnostics.clone();
    FitError::check_with(typology, ORIGIN, &diagnostics)
}

/// One fit over `set`, with derived costs taken from `weights` over the set
/// in the set's order.
///
/// `order` is the order the fit walks, a permutation of the set, and
/// `fit_weights` the weights in that order. Returns the best attempt, its
/// labels in `order`'s order, and, when asked, the silhouette of the fit,
/// refused when the fit did not converge and `settings.policy` does not
/// accept that. Given costs were checked against the set by
/// [`check_costs`].
fn fit(
    set: &SequenceSet<'_>,
    weights: &[f64],
    order: &[u32],
    fit_weights: &[f64],
    settings: &KMedoids,
    seed: Seed,
    score: bool,
) -> Result<Typology, FitError<Typology, Error>> {
    let (k, max_iterations, policy) = (settings.k, settings.max_iterations, settings.policy);
    let restarts = Restarts::from_seed(seed, settings.restarts)?;
    let costs = match &settings.distance {
        Distance::OptimalMatching { costs } => {
            let derived;
            let costs = match costs {
                Costs::Given(costs) => costs,
                Costs::Derived => {
                    derived = OmCosts::trate(set, weights)?;
                    &derived
                }
            };
            let matrix = CondensedMatrix::optimal_matching(set, costs)?;
            let attempt = matrix.kmedoids_unrefused(
                order,
                fit_weights,
                k,
                &restarts,
                max_iterations,
                policy,
            )?;
            let silhouette = if score {
                matrix.silhouette(order, fit_weights, &attempt.labels)?
            } else {
                None
            };
            return refuse(Typology {
                attempt,
                silhouette,
            });
        }
        Distance::DynamicHamming {
            costs: Costs::Derived,
        } => Some(transition_costs(set, weights)?),
        Distance::DynamicHamming {
            costs: Costs::Given(table),
        } => Some(table.clone()),
        Distance::Hamming => None,
    };
    let encoded = gather(set, order);
    let ordered = SequenceSet::checked(&encoded, set.length, set.alphabet, costs.as_deref())?;
    let attempt = positionwise::kmedoids_unrefused(
        &ordered,
        fit_weights,
        k,
        &restarts,
        max_iterations,
        policy,
    )?;
    let silhouette = if score {
        positionwise::silhouette(&ordered, fit_weights, &attempt.labels)?
    } else {
        None
    };
    refuse(Typology {
        attempt,
        silhouette,
    })
}

/// A typology of the set: the distance's costs, a k-medoids fit with
/// `settings.restarts` restarts, and the silhouette of the best.
///
/// The sequences are fitted in the set's order, which the seeding walks: the
/// first sequence is the first medoid, so a caller who wants the heaviest
/// sequence to seed the fit sorts the set heaviest first. Derived costs of
/// [`Distance::DynamicHamming`] and [`Distance::OptimalMatching`] come from
/// `weights` over the same sequences ([`transition_costs`] and
/// [`OmCosts::trate`]); given costs are used as they are. The restarts use the
/// seeds of [`Restarts::from_seed`]`(seed, settings.restarts)`.
///
/// Under optimal matching the costs are derived from every row, and then
/// identical sequences are merged, their weights summed in row order, as
/// WeightedCluster's `wcAggregateCases` does before a fit. The triangle then
/// holds one distance per pair of distinct sequences: 20,000 people with 800
/// distinct sequences need 1.3 MB rather than 800 MB. The fit walks the
/// distinct sequences in order of first appearance; its labels are mapped back
/// to every row, and each medoid is the first row of its sequence. A set
/// without repeated sequences is left as it is, so its fit is that over every
/// row to the bit.
///
/// ```
/// use epistat_core::Seed;
/// use epistat_sequences::{Distance, KMedoids, SequenceSet, fit_typology};
///
/// // Two groups of identical courses: always in state 0, always in state 1.
/// let encoded = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1];
/// let set = SequenceSet::builder(&encoded).length(3).alphabet(2).build()?;
/// let settings = KMedoids::new(Distance::dynamic_hamming(), 2_usize)
///     .restarts(5_usize)
///     .max_iterations(50_usize);
/// let typology = fit_typology(&set, &[1.0; 4], &settings, Seed(1))?;
/// let labels = &typology.attempt.labels;
/// assert_eq!(labels[0], labels[1]);
/// assert_ne!(labels[0], labels[2]);
/// # Ok::<(), epistat_sequences::Error>(())
/// ```
///
/// # Errors
///
/// [`FitError::Refused`], with the typology inside, when the best restart did
/// not converge and `settings.policy` does not accept that.
/// [`FitError::Failed`] with [`Error::Input`] when the weights do not match
/// the set, a weight is negative or NaN, or given costs do not fit the set;
/// [`Error::CostsOnSet`] when the set carries a cost table;
/// [`Error::NoRestarts`] when `settings.restarts` is zero, and
/// [`Error::Types`] when `settings.k` is zero or more than the sequences, the
/// distinct sequences under optimal matching.
pub fn fit_typology(
    set: &SequenceSet<'_>,
    weights: &[f64],
    settings: &KMedoids,
    seed: Seed,
) -> Result<Typology, FitError<Typology, Error>> {
    length("weights", set.count, weights.len())?;
    check_weight_values("weights", weights)?;
    check_costs(set, &settings.distance)?;
    if let Distance::OptimalMatching { costs } = &settings.distance {
        let derived;
        let costs = match costs {
            Costs::Given(costs) => costs,
            Costs::Derived => {
                derived = OmCosts::trate(set, weights)?;
                &derived
            }
        };
        return fit_distinct(set, weights, costs, settings, seed);
    }
    let order: Vec<u32> = (0..set.count as u32).collect();
    fit(set, weights, &order, weights, settings, seed, true)
}

/// The rows of `set` grouped by sequence: the first row of each distinct
/// sequence in order of first appearance, the distinct sequence of every row,
/// and the weights summed in row order, the first weight of a sequence as it
/// is.
fn distinct(set: &SequenceSet<'_>, weights: &[f64]) -> (Vec<u32>, Vec<u32>, Vec<f64>) {
    let mut index: HashMap<&[u8], u32> = HashMap::new();
    let mut first: Vec<u32> = Vec::new();
    let mut of_row: Vec<u32> = Vec::with_capacity(set.count);
    let mut summed: Vec<f64> = Vec::new();
    for (row, &weight) in weights.iter().enumerate() {
        let next = first.len() as u32;
        let at = *index.entry(set.at(row)).or_insert(next);
        if at == next {
            first.push(row as u32);
            summed.push(weight);
        } else {
            summed[at as usize] += weight;
        }
        of_row.push(at);
    }
    (first, of_row, summed)
}

/// The optimal-matching typology of [`fit_typology`], fitted to the distinct
/// sequences of `set` and mapped back to its rows.
fn fit_distinct(
    set: &SequenceSet<'_>,
    weights: &[f64],
    costs: &OmCosts,
    settings: &KMedoids,
    seed: Seed,
) -> Result<Typology, FitError<Typology, Error>> {
    let restarts = Restarts::from_seed(seed, settings.restarts)?;
    let (first, of_row, summed) = distinct(set, weights);
    let encoded = gather(set, &first);
    let sequences = SequenceSet::checked(&encoded, set.length, set.alphabet, None)?;
    let matrix = CondensedMatrix::optimal_matching(&sequences, costs)?;
    let order: Vec<u32> = (0..first.len() as u32).collect();
    let fitted = matrix.kmedoids_unrefused(
        &order,
        &summed,
        settings.k,
        &restarts,
        settings.max_iterations,
        settings.policy,
    )?;
    let silhouette = matrix.silhouette(&order, &summed, &fitted.labels)?;
    let attempt = KMedoidsFit {
        medoids: fitted
            .medoids
            .iter()
            .map(|&medoid| first[medoid as usize])
            .collect(),
        labels: of_row
            .iter()
            .map(|&at| fitted.labels[at as usize])
            .collect(),
        ..fitted
    };
    refuse(Typology {
        attempt,
        silhouette,
    })
}

/// That a fit has at least one restart, before any replicate is drawn.
fn check_restarts(settings: &KMedoids) -> Result<(), Error> {
    if settings.restarts == 0 {
        return Err(Error::NoRestarts);
    }
    Ok(())
}

/// Runs `replicate` for `0..replicates`, in parallel unless the distance holds
/// a quadratic triangle per replicate, and returns the results in order.
fn each_replicate<T: Send>(
    replicates: usize,
    distance: &Distance,
    replicate: impl Fn(usize) -> Result<T, Error> + Sync + Send,
) -> Result<Vec<T>, Error> {
    if distance.is_optimal_matching() {
        (0..replicates).map(replicate).collect()
    } else {
        (0..replicates).into_par_iter().map(replicate).collect()
    }
}

/// `distance` over a set re-ranked onto the states `kept` of a set of
/// `length` positions over `alphabet` states: given costs keep the entries of
/// the states kept, and derived costs stay derived.
fn restricted(distance: &Distance, length: usize, alphabet: usize, kept: &[u8]) -> Distance {
    match distance {
        Distance::DynamicHamming {
            costs: Costs::Given(table),
        } => Distance::DynamicHamming {
            costs: Costs::Given(restrict_position_costs(table, length, alphabet, kept)),
        },
        Distance::OptimalMatching {
            costs: Costs::Given(costs),
        } => Distance::OptimalMatching {
            costs: Costs::Given(costs.restricted(kept)),
        },
        other => other.clone(),
    }
}

/// The silhouettes of k-medoids fits to `bootstrap.replicates` null datasets.
///
/// Replicate $r$ draws null sequences from `panel` and `weights` under `model`
/// (see [`nulls::null_sequences`]) with seed
/// [`replicate_seed`]`(bootstrap.seed, r)`, collapses them to
/// distinct sequences with summed weights, derives the distance's costs from
/// them or keeps the given costs of the states the null holds, and fits
/// `settings.k` types with the same seed. Returns one entry per
/// replicate, in order: its silhouette, or `None` when the null had fewer than
/// $k$ distinct sequences.
///
/// # Errors
///
/// [`Error::Input`] when the weights do not match the panel, a weight is
/// negative or NaN, there is no positive weight, or given costs do not fit the
/// set; [`Error::CostsOnSet`] when the set carries a cost table;
/// [`Error::Types`] when $k$ is zero and [`Error::NoRestarts`] when
/// `settings.restarts` is.
pub fn null_silhouettes(
    panel: &SequenceSet<'_>,
    weights: &[f64],
    model: NullModel,
    settings: &KMedoids,
    bootstrap: Bootstrap,
) -> Result<Vec<Option<f64>>, Error> {
    length("weights", panel.count, weights.len())?;
    check_weight_values("weights", weights)?;
    check_costs(panel, &settings.distance)?;
    if settings.k == 0 {
        return Err(Error::Types {
            k: 0,
            sequences: panel.count,
        });
    }
    check_restarts(settings)?;
    each_replicate(bootstrap.replicates, &settings.distance, |replicate| {
        let seed = replicate_seed(bootstrap.seed, replicate as u64);
        let drawn = nulls::null_sequences(panel, weights, model, seed)?;
        let (encoded, merged, kept) = collapse(&drawn, panel.length, weights, panel.alphabet);
        if merged.len() < settings.k {
            return Ok(None);
        }
        let null = SequenceSet::checked(&encoded, panel.length, kept.len(), None)?;
        let null_settings = settings.clone().distance(restricted(
            &settings.distance,
            panel.length,
            panel.alphabet,
            &kept,
        ));
        let order: Vec<u32> = (0..null.count as u32).collect();
        let typology = fit(&null, &merged, &order, &merged, &null_settings, seed, true)?;
        Ok(typology.silhouette)
    })
}

/// The summary of the silhouettes of a typology's null replicates against
/// the observed silhouette, from [`null_summary`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct NullSummary {
    /// The replicates with a silhouette.
    pub replicates: usize,
    /// Their mean, [`None`] without a replicate.
    pub mean: Option<f64>,
    /// Their standard deviation with divisor $n - 1$, [`None`] with fewer
    /// than two replicates.
    pub sd: Option<f64>,
    /// The largest, [`None`] without a replicate.
    pub max: Option<f64>,
    /// $(1 + c) / (1 + n)$, with $c$ the replicates at or above the observed
    /// silhouette and $n$ the replicates; [`None`] without a replicate or an
    /// observed silhouette.
    pub p_value: Option<f64>,
    /// Whether the observed silhouette is above every replicate; [`None`]
    /// without a replicate or an observed silhouette.
    pub exceeds: Option<bool>,
}

/// The summary of null silhouettes, such as those [`null_silhouettes`]
/// returns, against `observed`. A replicate of [`None`] is left out.
///
/// # Algorithm
///
/// With the $n$ silhouettes $s_r$ that are defined and the observed
/// silhouette $s_{\text{obs}}$,
///
/// $$
/// \bar s = \frac{1}{n} \sum_r s_r, \qquad
/// \mathrm{sd} = \sqrt{\frac{1}{n - 1} \sum_r (s_r - \bar s)^2}, \qquad
/// p = \frac{1 + \sum_r \mathbf{1}(s_r \ge s_{\text{obs}})}{1 + n}.
/// $$
///
/// The p-value counts the observed fit as one more draw from the null, so it
/// is never 0, as for a Monte Carlo test \[1\]. Both sums are
/// [`epistat_stats::sum::compensated`] in replicate order, and each square
/// is the product of the deviation with itself.
///
/// # References
///
/// 1. Davison AC, Hinkley DV. Bootstrap methods and their application.
///    Cambridge: Cambridge University Press; 1997. Section 4.2.
#[must_use]
pub fn null_summary(drawn: &[Option<f64>], observed: Option<f64>) -> NullSummary {
    let values: Vec<f64> = drawn.iter().flatten().copied().collect();
    let n = values.len();
    if n == 0 {
        return NullSummary {
            replicates: 0,
            mean: None,
            sd: None,
            max: None,
            p_value: None,
            exceeds: None,
        };
    }
    let mean = compensated(values.iter().copied()) / n as f64;
    let sd = (n > 1).then(|| {
        let squares = compensated(values.iter().map(|&v| (v - mean) * (v - mean)));
        (squares / (n - 1) as f64).sqrt()
    });
    let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let at_least = |observed: f64| values.iter().filter(|&&v| v >= observed).count();
    NullSummary {
        replicates: n,
        mean: Some(mean),
        sd,
        max: Some(max),
        p_value: observed.map(|o| (1 + at_least(o)) as f64 / (1 + n) as f64),
        exceeds: observed.map(|o| o > max),
    }
}

/// One replicate of [`refit_agreements`]: the adjusted Rand index and the share
/// agreeing, or [`None`] when the replicate was not refitted.
pub type AgreementPair = Option<(Option<f64>, Option<f64>)>;

/// The two kinds of weight [`refit_agreements`] reads.
#[derive(Clone, Copy, Debug)]
pub struct RefitWeights<'a> {
    /// One weight per sequence, the weights of the reference partition and of
    /// every comparison with it.
    pub full: &'a [f64],
    /// One weight per sequence for each replicate, replicate by replicate.
    pub replicates: &'a [f64],
}

/// Agreement of refits under replicate weights with a reference partition.
///
/// `weights.replicates` holds one weight per sequence of `panel` for each
/// replicate, replicate by replicate. Each replicate with at least $k$
/// sequences of positive weight derives its costs from its weights, or takes
/// the given costs, refits
/// with `seed` in the order heaviest first, ties by the sequence, and is
/// compared with `reference` under the full-data `weights.full`. Returns one entry
/// per replicate, in order: the adjusted Rand index and the share agreeing, each
/// as in [`Agreement`] (`None` when undefined), or `None` for the whole entry
/// when the replicate had too few sequences of positive weight.
///
/// # Errors
///
/// [`Error::Input`] when the panel is empty, the weights or the reference do
/// not match the panel, or a weight or replicate weight is negative or not
/// finite, or given costs do not fit the set; [`Error::CostsOnSet`] when the
/// set carries a cost table; [`Error::Ragged`] when the replicate weights do
/// not divide into replicates of one weight per sequence; [`Error::Types`] when $k$ is zero or
/// more than the sequences and [`Error::NoRestarts`] without a restart.
pub fn refit_agreements(
    panel: &SequenceSet<'_>,
    weights: RefitWeights<'_>,
    reference: &[u32],
    settings: &KMedoids,
    seed: Seed,
) -> Result<Vec<AgreementPair>, Error> {
    let RefitWeights {
        full: weights,
        replicates: replicate_weights,
    } = weights;
    let count = panel.count;
    length("weights", count, weights.len())?;
    length("reference", count, reference.len())?;
    check_weight_values("weights", weights)?;
    if count == 0 {
        return Err(InputError::Empty { what: "panel" }.into());
    }
    check_costs(panel, &settings.distance)?;
    if !replicate_weights.len().is_multiple_of(count) {
        return Err(Error::Ragged {
            what: "replicate_weights",
            found: replicate_weights.len(),
            width: count,
        });
    }
    check_weight_values("replicate_weights", replicate_weights)?;
    if settings.k == 0 || settings.k > count {
        return Err(Error::Types {
            k: settings.k,
            sequences: count,
        });
    }
    check_restarts(settings)?;
    let replicates = replicate_weights.len() / count;
    each_replicate(replicates, &settings.distance, |replicate| {
        let drawn = &replicate_weights[replicate * count..(replicate + 1) * count];
        if drawn.iter().filter(|&&weight| weight > 0.0).count() < settings.k {
            return Ok(None);
        }
        let mut order: Vec<u32> = (0..count as u32).collect();
        order.sort_by(|&a, &b| {
            drawn[b as usize]
                .partial_cmp(&drawn[a as usize])
                .unwrap_or(Ordering::Equal)
                .then_with(|| panel.at(a as usize).cmp(panel.at(b as usize)))
        });
        let fit_weights: Vec<f64> = order.iter().map(|&index| drawn[index as usize]).collect();
        let labels = fit(panel, drawn, &order, &fit_weights, settings, seed, false)?
            .attempt
            .labels;
        let mut by_sequence = vec![0_u32; count];
        for (&index, &label) in order.iter().zip(&labels) {
            by_sequence[index as usize] = label;
        }
        let agreement = partition_agreement(reference, &by_sequence, weights)?;
        Ok(Some((agreement.adjusted_rand, agreement.share_agreeing)))
    })
}

#[cfg(test)]
mod tests {
    use super::{
        Costs, Distance, KMedoids, NullModel, OmCosts, Restarts, SequenceSet, collapse,
        fit_typology, indel_for, null_silhouettes, null_summary, partition_agreement,
        refit_agreements, substitution_costs, transition_costs,
    };
    use crate::{ConstantCosts, RefitWeights};
    use crate::{nulls, positionwise};
    use epistat_core::{Bootstrap, Seed};
    use epistat_core::{FitError, FitPolicy};
    use epistat_rng::replicate_seed;

    #[test]
    fn the_null_summary_counts_the_observed_fit_as_a_draw() {
        let drawn = [Some(0.1), None, Some(0.3), Some(0.2), Some(0.3)];
        let summary = null_summary(&drawn, Some(0.3));
        assert_eq!(summary.replicates, 4);
        assert_eq!(summary.mean, Some(0.225));
        // The squared deviations sum to 0.0275 and the variance is a third.
        let sd = summary.sd.unwrap();
        assert!((sd - (0.0275_f64 / 3.0).sqrt()).abs() < 1e-15, "{sd}");
        assert_eq!(summary.max, Some(0.3));
        // Two replicates reach 0.3, so (1 + 2) / (1 + 4).
        assert_eq!(summary.p_value, Some(0.6));
        assert_eq!(summary.exceeds, Some(false));
        assert_eq!(null_summary(&drawn, Some(0.31)).exceeds, Some(true));
        assert_eq!(null_summary(&drawn, Some(0.31)).p_value, Some(0.2));
    }

    #[test]
    fn a_null_summary_without_replicates_is_undefined() {
        let none = null_summary(&[None, None], Some(0.5));
        assert_eq!(none.replicates, 0);
        assert_eq!((none.mean, none.sd, none.max), (None, None, None));
        assert_eq!((none.p_value, none.exceeds), (None, None));
        let one = null_summary(&[Some(0.4)], None);
        assert_eq!((one.mean, one.sd, one.max), (Some(0.4), None, Some(0.4)));
        assert_eq!((one.p_value, one.exceeds), (None, None));
    }

    #[test]
    fn identical_partitions_agree_fully() {
        let agreement =
            partition_agreement(&[0, 0, 1, 1], &[5, 5, 7, 7], &[1.0, 2.0, 3.0, 4.0]).unwrap();
        assert!((agreement.adjusted_rand.unwrap() - 1.0).abs() < 1e-12);
        assert!((agreement.share_agreeing.unwrap() - 1.0).abs() < 1e-12);
        assert_eq!(agreement.correspondence, vec![(1, 7), (0, 5)]);
        assert_eq!((agreement.k_first, agreement.k_second), (2, 2));
    }

    #[test]
    fn empty_and_weightless_partitions_are_undefined() {
        let empty = partition_agreement(&[], &[], &[]).unwrap();
        assert_eq!((empty.adjusted_rand, empty.share_agreeing), (None, None));
        let weightless = partition_agreement(&[0, 1], &[1, 0], &[0.0, 0.0]).unwrap();
        assert_eq!(
            (weightless.adjusted_rand, weightless.share_agreeing),
            (None, None)
        );
        assert_eq!((weightless.k_first, weightless.k_second), (2, 2));
        assert!(partition_agreement(&[0], &[0, 1], &[1.0]).is_err());
    }

    #[test]
    fn a_single_type_in_both_partitions_leaves_only_the_rand_index_undefined() {
        let agreement = partition_agreement(&[3, 3, 3], &[9, 9, 9], &[1.0, 2.0, 3.0]).unwrap();
        assert_eq!(agreement.adjusted_rand, None);
        assert_eq!(agreement.share_agreeing, Some(1.0));
        assert_eq!(agreement.correspondence, vec![(3, 9)]);
    }

    #[test]
    fn negative_and_nan_weights_are_input_errors() {
        for bad in [-1.0, f64::NAN] {
            let result = partition_agreement(&[0, 1], &[0, 1], &[1.0, bad]);
            assert!(matches!(result, Err(crate::Error::Input(_))), "{bad}");
        }
    }

    #[test]
    fn states_that_always_follow_one_another_are_cheap() {
        // A always becomes B, so the pair costs 2 - 1 = 1 at every position,
        // and C never meets either, so its pairs cost 2.
        let encoded = [0u8, 1, 0, 1, 2, 2];
        let panel = SequenceSet::builder(&encoded)
            .length(2)
            .alphabet(3)
            .build()
            .unwrap();
        let costs = transition_costs(&panel, &[1.0, 2.0, 1.0]).unwrap();
        let at = |position: usize, first: usize, second: usize| {
            costs[(position * 3 + first) * 3 + second]
        };
        for position in 0..2 {
            assert!((at(position, 0, 1) - 1.0).abs() < 1e-15);
            assert!((at(position, 1, 0) - 1.0).abs() < 1e-15);
            assert!((at(position, 0, 2) - 2.0).abs() < 1e-15);
            assert!(at(position, 2, 2).abs() < 1e-15);
        }
        let pooled = substitution_costs(encoded.chunks(2), &[1.0, 2.0, 1.0], 3).unwrap();
        assert!((pooled[1] - 1.0).abs() < 1e-15);
        assert!((pooled[2] - 2.0).abs() < 1e-15);
    }

    fn settings(distance: Distance, k: usize) -> KMedoids {
        KMedoids::new(distance, k).restarts(2).max_iterations(10)
    }

    #[test]
    fn distances_are_named_and_unknown_names_refused() {
        assert_eq!(Distance::named("hamming").unwrap(), Distance::Hamming);
        assert_eq!(Distance::named("dhd").unwrap(), Distance::dynamic_hamming());
        assert_eq!(Distance::named("om").unwrap(), Distance::optimal_matching());
        assert!(Distance::named("lcs").is_err());
    }

    #[test]
    fn every_distance_gives_one_silhouette_per_null_replicate() {
        let encoded: Vec<u8> = (0..40u8).map(|i| (i / 3 + i % 2) % 3).collect();
        let panel = SequenceSet::builder(&encoded)
            .length(4)
            .alphabet(3)
            .build()
            .unwrap();
        let weights: Vec<f64> = (0..10).map(|i| 1.0 + f64::from(i)).collect();
        for distance in [
            Distance::Hamming,
            Distance::dynamic_hamming(),
            Distance::optimal_matching(),
        ] {
            let silhouettes = null_silhouettes(
                &panel,
                &weights,
                NullModel::FirstOrderMarkov,
                &settings(distance.clone(), 2),
                Bootstrap::new(3, Seed(7)),
            )
            .unwrap();
            assert_eq!(silhouettes.len(), 3);
            let again = null_silhouettes(
                &panel,
                &weights,
                NullModel::FirstOrderMarkov,
                &settings(distance.clone(), 2),
                Bootstrap::new(3, Seed(7)),
            )
            .unwrap();
            let bits = |values: &[Option<f64>]| -> Vec<Option<u64>> {
                values.iter().map(|value| value.map(f64::to_bits)).collect()
            };
            assert_eq!(bits(&silhouettes), bits(&again));
        }
        assert!(
            null_silhouettes(
                &panel,
                &weights,
                NullModel::StateIndependence,
                &settings(Distance::Hamming, 0),
                Bootstrap::new(1, Seed(1)),
            )
            .is_err()
        );
        let mut negative = weights.clone();
        negative[3] = -1.0;
        assert!(
            null_silhouettes(
                &panel,
                &negative,
                NullModel::StateIndependence,
                &settings(Distance::Hamming, 2),
                Bootstrap::new(1, Seed(1)),
            )
            .is_err()
        );
    }

    #[test]
    fn a_refit_of_the_same_weights_agrees_with_a_matching_reference() {
        // Two groups of five identical sequences, so any refit with k = 2
        // recovers them and the reference partition is the groups.
        let mut encoded = Vec::new();
        for group in 0..2u8 {
            for _ in 0..5 {
                encoded.extend_from_slice(&[group; 4]);
            }
        }
        let panel = SequenceSet::builder(&encoded)
            .length(4)
            .alphabet(2)
            .build()
            .unwrap();
        let weights = vec![1.0; 10];
        let reference: Vec<u32> = (0..10).map(|i| u32::from(i >= 5)).collect();
        let replicate_weights = vec![2.0; 20];
        let result = refit_agreements(
            &panel,
            RefitWeights {
                full: &weights,
                replicates: &replicate_weights,
            },
            &reference,
            &settings(Distance::Hamming, 2),
            Seed(3),
        )
        .unwrap();
        assert_eq!(result.len(), 2);
        for entry in result {
            let (rand, share) = entry.expect("enough sequences");
            assert!((rand.unwrap() - 1.0).abs() < 1e-12);
            assert!((share.unwrap() - 1.0).abs() < 1e-12);
        }
        // Fewer positive weights than types gives no entry.
        let sparse = [vec![1.0], vec![0.0; 9]].concat();
        let none = refit_agreements(
            &panel,
            RefitWeights {
                full: &weights,
                replicates: &sparse,
            },
            &reference,
            &settings(Distance::Hamming, 2),
            Seed(3),
        )
        .unwrap();
        assert_eq!(none, vec![None]);
        // Zero full-data weight leaves both measures undefined, not the entry.
        let weightless = refit_agreements(
            &panel,
            RefitWeights {
                full: &[0.0; 10],
                replicates: &replicate_weights,
            },
            &reference,
            &settings(Distance::Hamming, 2),
            Seed(3),
        )
        .unwrap();
        assert_eq!(weightless, vec![Some((None, None)); 2]);
    }

    /// The restart seeds of a null replicate are `Restarts::from_seed(seed, n)`
    /// of that replicate's seed, so a loop written out by hand over the same
    /// replicates gives the same silhouettes.
    #[test]
    fn the_null_loop_equals_a_hand_rolled_loop() {
        let encoded: Vec<u8> = (0..40u8).map(|i| (i / 3 + i % 2) % 3).collect();
        let panel = SequenceSet::builder(&encoded)
            .length(4)
            .alphabet(3)
            .build()
            .unwrap();
        let weights: Vec<f64> = (0..10).map(|i| 1.0 + f64::from(i)).collect();
        let model = NullModel::FirstOrderMarkov;
        let given = KMedoids::new(Distance::Hamming, 2)
            .restarts(3)
            .max_iterations(10);
        let got =
            null_silhouettes(&panel, &weights, model, &given, Bootstrap::new(4, Seed(7))).unwrap();
        let by_hand: Vec<Option<f64>> = (0..4u64)
            .map(|r| {
                let seed = replicate_seed(Seed(7), r);
                let drawn = nulls::null_sequences(&panel, &weights, model, seed).unwrap();
                let (encoded, merged, kept) = collapse(&drawn, 4, &weights, 3);
                if merged.len() < 2 {
                    return None;
                }
                let null = SequenceSet::builder(&encoded)
                    .length(4)
                    .alphabet(kept.len())
                    .build()
                    .unwrap();
                let restarts = Restarts::from_seed(seed, 3).unwrap();
                let fit =
                    positionwise::kmedoids(&null, &merged, 2, &restarts, 10, FitPolicy::strict())
                        .unwrap();
                positionwise::silhouette(&null, &merged, &fit.labels).unwrap()
            })
            .collect();
        let bits = |v: &[Option<f64>]| -> Vec<Option<u64>> {
            v.iter().map(|x| x.map(f64::to_bits)).collect()
        };
        assert_eq!(bits(&got), bits(&by_hand));
    }

    #[test]
    fn a_typology_is_the_chain_of_its_parts() {
        let encoded: Vec<u8> = (0..40u8).map(|i| (i / 3 + i % 2) % 3).collect();
        let panel = SequenceSet::builder(&encoded)
            .length(4)
            .alphabet(3)
            .build()
            .unwrap();
        let weights: Vec<f64> = (0..10).map(|i| 10.0 - f64::from(i)).collect();
        let costs = transition_costs(&panel, &weights).unwrap();
        let costed = SequenceSet::builder(&encoded)
            .length(4)
            .alphabet(3)
            .costs(&costs)
            .build()
            .unwrap();
        let restarts = Restarts::from_seed(Seed(5), 3).unwrap();
        let attempt =
            positionwise::kmedoids(&costed, &weights, 2, &restarts, 10, FitPolicy::strict())
                .unwrap();
        let silhouette = positionwise::silhouette(&costed, &weights, &attempt.labels).unwrap();
        let given = KMedoids::new(Distance::dynamic_hamming(), 2)
            .restarts(3)
            .max_iterations(10);
        let typology = fit_typology(&panel, &weights, &given, Seed(5)).unwrap();
        assert_eq!(typology.attempt, attempt);
        assert_eq!(
            typology.silhouette.map(f64::to_bits),
            silhouette.map(f64::to_bits)
        );
        for distance in [Distance::Hamming, Distance::optimal_matching()] {
            let settings = given.clone().distance(distance);
            assert_eq!(
                fit_typology(&panel, &weights, &settings, Seed(5))
                    .unwrap()
                    .attempt
                    .labels
                    .len(),
                10
            );
        }
    }

    #[test]
    fn a_fit_with_one_type_has_no_silhouette() {
        let encoded: Vec<u8> = (0..40u8).map(|i| (i / 3 + i % 2) % 3).collect();
        let panel = SequenceSet::builder(&encoded)
            .length(4)
            .alphabet(3)
            .build()
            .unwrap();
        let weights = vec![1.0; 10];
        let typology =
            fit_typology(&panel, &weights, &settings(Distance::Hamming, 1), Seed(5)).unwrap();
        assert_eq!(typology.silhouette, None);
    }

    #[test]
    fn cost_helpers_refuse_what_does_not_fit() {
        let encoded = [0u8, 1, 0, 1, 2, 2];
        let panel = SequenceSet::builder(&encoded)
            .length(2)
            .alphabet(3)
            .build()
            .unwrap();
        assert!(transition_costs(&panel, &[1.0, 1.0]).is_err());
        assert!(transition_costs(&panel, &[1.0; 4]).is_err());
        assert!(substitution_costs(encoded.chunks(2), &[1.0, 1.0], 3).is_err());
        assert!(substitution_costs(encoded.chunks(2), &[1.0; 4], 3).is_err());
        assert!(substitution_costs(encoded.chunks(2), &[1.0; 3], 2).is_err());
        assert!(indel_for(&[0.0, 1.0, 1.0], 2).is_err());
        assert_eq!(indel_for(&[0.0, 1.0, 1.0, 0.0], 2).unwrap(), 0.5);
        assert_eq!(indel_for(&[0.0], 1).unwrap(), 1.0);
    }

    #[test]
    fn given_costs_equal_to_the_derived_ones_give_the_same_typology() {
        let encoded: Vec<u8> = (0..40u8).map(|i| (i / 3 + i % 2) % 3).collect();
        let set = SequenceSet::builder(&encoded)
            .length(4)
            .alphabet(3)
            .build()
            .unwrap();
        let weights: Vec<f64> = (0..10).map(|i| 10.0 - f64::from(i)).collect();
        let pairs = [
            (
                Distance::dynamic_hamming(),
                Distance::DynamicHamming {
                    costs: Costs::Given(transition_costs(&set, &weights).unwrap()),
                },
            ),
            (
                Distance::optimal_matching(),
                Distance::OptimalMatching {
                    costs: Costs::Given(OmCosts::trate(&set, &weights).unwrap()),
                },
            ),
        ];
        for (derived, given) in pairs {
            let first = fit_typology(&set, &weights, &settings(derived, 2), Seed(5)).unwrap();
            let second = fit_typology(&set, &weights, &settings(given, 2), Seed(5)).unwrap();
            assert_eq!(first.attempt, second.attempt);
            assert_eq!(
                first.silhouette.map(f64::to_bits),
                second.silhouette.map(f64::to_bits)
            );
        }
    }

    #[test]
    fn a_set_that_carries_costs_is_refused_and_given_costs_are_checked() {
        let encoded: Vec<u8> = (0..40u8).map(|i| (i / 3 + i % 2) % 3).collect();
        let weights = vec![1.0; 10];
        let table = vec![1.0; 4 * 3 * 3];
        let costed = SequenceSet::builder(&encoded)
            .length(4)
            .alphabet(3)
            .costs(&table)
            .build()
            .unwrap();
        let hamming = settings(Distance::dynamic_hamming(), 2);
        assert_eq!(
            fit_typology(&costed, &weights, &hamming, Seed(1)),
            Err(FitError::Failed(crate::Error::CostsOnSet))
        );
        assert_eq!(
            null_silhouettes(
                &costed,
                &weights,
                NullModel::StateIndependence,
                &hamming,
                Bootstrap::new(1, Seed(1)),
            ),
            Err(crate::Error::CostsOnSet)
        );
        let reference = vec![0; 10];
        assert_eq!(
            refit_agreements(
                &costed,
                RefitWeights {
                    full: &weights,
                    replicates: &weights
                },
                &reference,
                &hamming,
                Seed(1)
            ),
            Err(crate::Error::CostsOnSet)
        );
        let set = SequenceSet::builder(&encoded)
            .length(4)
            .alphabet(3)
            .build()
            .unwrap();
        let short = Distance::DynamicHamming {
            costs: Costs::Given(vec![1.0; 9]),
        };
        assert!(fit_typology(&set, &weights, &settings(short, 2), Seed(1)).is_err());
        let narrow = Distance::OptimalMatching {
            costs: Costs::Given(
                OmCosts::constant(
                    2,
                    ConstantCosts {
                        substitution: 2.0,
                        indel: 1.0,
                    },
                )
                .unwrap(),
            ),
        };
        assert!(fit_typology(&set, &weights, &settings(narrow, 2), Seed(1)).is_err());
    }

    /// A null replicate keeps the given costs of the states it holds: with
    /// constant costs that is the constant over the states kept.
    #[test]
    fn a_null_keeps_the_given_costs_of_its_states() {
        // State 3 never occurs, so every null is re-ranked onto three states.
        let encoded: Vec<u8> = (0..40u8).map(|i| (i / 3 + i % 2) % 3).collect();
        let set = SequenceSet::builder(&encoded)
            .length(4)
            .alphabet(4)
            .build()
            .unwrap();
        let weights: Vec<f64> = (0..10).map(|i| 1.0 + f64::from(i)).collect();
        let model = NullModel::FirstOrderMarkov;
        let given = settings(
            Distance::OptimalMatching {
                costs: Costs::Given(
                    OmCosts::constant(
                        4,
                        ConstantCosts {
                            substitution: 2.0,
                            indel: 1.0,
                        },
                    )
                    .unwrap(),
                ),
            },
            2,
        );
        let got =
            null_silhouettes(&set, &weights, model, &given, Bootstrap::new(3, Seed(7))).unwrap();
        let by_hand: Vec<Option<f64>> = (0..3u64)
            .map(|r| {
                let seed = replicate_seed(Seed(7), r);
                let drawn = nulls::null_sequences(&set, &weights, model, seed).unwrap();
                let (encoded, merged, kept) = collapse(&drawn, 4, &weights, 4);
                if merged.len() < 2 {
                    return None;
                }
                let null = SequenceSet::builder(&encoded)
                    .length(4)
                    .alphabet(kept.len())
                    .build()
                    .unwrap();
                let costs = OmCosts::constant(
                    kept.len(),
                    ConstantCosts {
                        substitution: 2.0,
                        indel: 1.0,
                    },
                )
                .unwrap();
                let matrix = crate::CondensedMatrix::optimal_matching(&null, &costs).unwrap();
                let order: Vec<u32> = (0..null.count() as u32).collect();
                let restarts = Restarts::from_seed(seed, 2).unwrap();
                let fit = matrix
                    .kmedoids(&order, &merged, 2, &restarts, 10, FitPolicy::strict())
                    .unwrap();
                matrix.silhouette(&order, &merged, &fit.labels).unwrap()
            })
            .collect();
        let bits = |v: &[Option<f64>]| -> Vec<Option<u64>> {
            v.iter().map(|x| x.map(f64::to_bits)).collect()
        };
        assert_eq!(bits(&got), bits(&by_hand));
    }

    /// Repeated sequences are merged before the optimal-matching triangle:
    /// the fit equals that of the distinct sequences with summed weights,
    /// mapped back to the rows, and a set without repeats is unchanged.
    #[test]
    fn optimal_matching_fits_the_distinct_sequences() {
        let distinct: Vec<u8> = (0..40u8).map(|i| (i / 3 + i % 2) % 3).collect();
        let weights: Vec<f64> = (0..10).map(|i| 10.0 - f64::from(i)).collect();
        // Rows 10 to 14 repeat rows 0, 2, 4, 6 and 8.
        let mut encoded = distinct.clone();
        let mut repeated = weights.clone();
        for row in [0usize, 2, 4, 6, 8] {
            encoded.extend_from_slice(&distinct[row * 4..row * 4 + 4]);
            repeated.push(0.5);
        }
        let set = SequenceSet::builder(&encoded)
            .length(4)
            .alphabet(3)
            .build()
            .unwrap();
        let costs = OmCosts::trate(&set, &repeated).unwrap();
        let given = settings(
            Distance::OptimalMatching {
                costs: Costs::Given(costs.clone()),
            },
            2,
        );
        let typology = fit_typology(&set, &repeated, &given, Seed(5)).unwrap();

        let unique = SequenceSet::builder(&distinct)
            .length(4)
            .alphabet(3)
            .build()
            .unwrap();
        let mut summed = weights.clone();
        for row in [0usize, 2, 4, 6, 8] {
            summed[row] += 0.5;
        }
        let alone = fit_typology(&unique, &summed, &given, Seed(5)).unwrap();
        assert_eq!(
            &typology.attempt.labels[..10],
            alone.attempt.labels.as_slice()
        );
        for (offset, row) in [0usize, 2, 4, 6, 8].into_iter().enumerate() {
            assert_eq!(
                typology.attempt.labels[10 + offset],
                alone.attempt.labels[row]
            );
        }
        assert_eq!(typology.attempt.medoids, alone.attempt.medoids);
        assert_eq!(
            typology.attempt.objective.to_bits(),
            alone.attempt.objective.to_bits()
        );
        assert_eq!(
            typology.silhouette.map(f64::to_bits),
            alone.silhouette.map(f64::to_bits)
        );

        // Without repeats, the fit is the one over the full triangle.
        let matrix = crate::CondensedMatrix::optimal_matching(&unique, &costs).unwrap();
        let order: Vec<u32> = (0..10).collect();
        let restarts = Restarts::from_seed(Seed(5), 2).unwrap();
        let full = matrix
            .kmedoids(&order, &summed, 2, &restarts, 10, FitPolicy::strict())
            .unwrap();
        assert_eq!(alone.attempt, full);
    }
}
