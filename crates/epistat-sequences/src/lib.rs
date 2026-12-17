//! Distances between state sequences, weighted k-medoids over them, the
//! silhouette of the result and null-model validation of a typology.
//!
//! A sequence is a list of states, one per time step, for example the
//! labour-market state of a person in each year. A typology groups sequences
//! into types of similar course. This crate computes the distances, fits the
//! types, scores the fit and checks it against data that contain no types.
//!
//! Sequences arrive rank-encoded: each state is a `u8` rank in the alphabet,
//! and a [`SequenceSet`] is one flat slice. An [`Alphabet`] turns state labels
//! into those ranks and a fitted medoid back into labels. Every sequence
//! carries a weight, for example the number of people who share it. The
//! [`prelude`] holds the names a first program needs.
//!
//! A typology of four sequences, with its silhouette:
//!
//! ```
//! use epistat_sequences::prelude::*;
//!
//! // Two groups of identical courses: always in state 0, always in state 1.
//! let encoded = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1];
//! let set = SequenceSet::builder(&encoded).length(3).alphabet(2).build()?;
//! let settings = KMedoids::new(Distance::dynamic_hamming(), 2_usize);
//! let typology = fit_typology(&set, &[1.0; 4], &settings, Seed(1))?;
//! assert_eq!(typology.attempt.labels[0], typology.attempt.labels[1]);
//! assert_eq!(typology.silhouette, Some(1.0));
//! # Ok::<(), epistat_sequences::Error>(())
//! ```
//!
//! ## From R
//!
//! | R | epistat |
//! |---|---|
//! | `TraMineR::seqdef(data, alphabet = a)` | [`Alphabet::new`]`(a)`, [`Alphabet::encode`] for each sequence and [`SequenceSet::builder`] over the ranks |
//! | `seqdist(s, method = "HAM")` | [`Distance::Hamming`] |
//! | `seqdist(s, method = "DHD")` | [`Distance::dynamic_hamming`], with the costs of [`validation::transition_costs`] |
//! | `seqdist(s, method = "OM", sm = "TRATE", indel = i)` | [`Distance::optimal_matching`], or [`OmCosts::trate`] and [`optimal_matching::condensed`] for the matrix |
//! | `seqdist(s, method = "OM", sm = "CONSTANT", cval = c)` | [`OmCosts::constant`] |
//! | `WeightedCluster::wcKMedoids(diss, k, weights = w)` | [`fit_typology`]`(&set, &w, &`[`KMedoids`]`::new(distance, k), seed)`, or [`CondensedMatrix::kmedoids`] on a matrix |
//! | `wcAggregateCases(s)` | done inside [`fit_typology`] under optimal matching |
//! | `wcClusterQuality(diss, cl, weights = w)$stats[["ASWw"]]` | [`Typology::silhouette`], or [`CondensedMatrix::silhouette`] on a matrix |
//! | `seqdist` with simulated sequences for a null comparison | [`null_sequences`] with a [`NullModel`], [`null_silhouettes`] and [`null_summary`] |
//!
//! # Two families of distance
//!
//! The two families need opposite arrangements, and the crate keeps them apart.
//!
//! - [`optimal_matching`] does not factorise over positions. It is the
//!   Needleman-Wunsch cost of aligning two sequences with substitution and
//!   insertion-deletion costs \[1\] \[2\]. A fit has to read distances pair by
//!   pair, so they are computed once into a [`CondensedMatrix`], the strict
//!   upper triangle in single precision. Its size is quadratic in the number
//!   of distinct sequences.
//! - [`positionwise`] holds Hamming distance and dynamic Hamming distance \[3\],
//!   which compare position `t` with position `t` and never shift a sequence
//!   in time. They factorise, so there is no matrix. The medoid update and the
//!   silhouette reduce to per-position symbol-weight tables and are linear in
//!   the number of sequences.
//!
//! [`silhouette`] turns either family's weighted cluster distance sums into the
//! weighted average silhouette width, [`nulls`] draws sequences from four null
//! models, and [`validation`] runs the replicate loops that compare a fit with
//! those nulls and with refits under replicate weights. [`typology`] fits a
//! typology of people's sequences and reports the share of each type in two
//! arms, with the cluster bootstrap of the shares and the stability of the
//! typology, in one call.
//!
//! # Algorithm
//!
//! Weighted k-medoids with $k$ clusters and weights $w$ picks $k$ sequences as
//! medoids $m_1, \dots, m_k$ to minimise the objective
//!
//! $$
//! \sum_i w_i \thinspace d\bigl(i, m_{\ell(i)}\bigr),
//! $$
//!
//! where $\ell(i)$ is the cluster of the medoid nearest to $i$. Each restart
//! seeds by weighted k-means++ \[4\] and then alternates two steps until no
//! medoid moves or `max_iterations` is reached:
//!
//! $$
//! \begin{aligned}
//! &\text{assign:} && \ell(i) = \arg\min_c \thinspace d(i, m_c) \cr
//! &\text{update:} && m_c = \arg\min_{j \in c} \sum_{l \in c} w_l \thinspace d(j, l)
//! \end{aligned}
//! $$
//!
//! Both take the earliest on a tie: the medoid of least rank, and the member
//! that comes first in the input.
//!
//! The first medoid is the first sequence of the input, so a caller that sorts
//! heaviest first seeds the heaviest. Each further medoid is drawn with
//! probability proportional to $w_i \thinspace d(i, m_{\ell(i)})^2$, with
//! $m_{\ell(i)}$ the nearest of the medoids chosen so far. A step at which every
//! score is zero takes the first sequence not yet chosen and draws nothing.
//! Restart `i` uses the stream `Stream::seeded(seeds[i])` of `epistat-rng`, where the seeds are those of a [`Restarts`]. They are derived
//! from one seed as [`replicate_seed`](epistat_rng::replicate_seed)`(seed, i)`
//! or given one by one, for a caller that has to reproduce earlier seeds. The
//! restart with the least objective is kept, the earliest on a tie
//! (by [`fit_typology`] and the k-medoids functions). The restarts run in parallel. Each owns
//! its stream and the choice does not depend on which finishes first, so a fit
//! is the same on any number of threads.
//!
//! # Floating point
//!
//! Sums are taken in a fixed order, and no operation is fused. A medoid cost
//! is a sum over positions and symbols in the order the symbols were first met
//! scanning members in ascending index, which is not the order of the ranks.
//! Where a result is the same in exact arithmetic by two routes, such as the
//! Hamming cost $W_C - f_{C,t}(i_t)$ of [`positionwise`] against the sum over
//! the other symbols, the code follows the route stated in each function,
//! because the medoid is chosen by comparing these values and the two routes
//! differ in the last bit. Where a
//! sum is compensated it is [`epistat_stats::sum::compensated`].
//!
//! # Edge cases
//!
//! - Fewer than two distinct labels give no silhouette, `None`.
//! - A cluster of zero total weight is skipped in the silhouette, and so is a
//!   sequence whose own cluster has zero weight.
//! - $k$ greater than the number of sequences, or zero, is refused.
//! - A fit whose best restart stopped at `max_iterations` with a medoid still
//!   moving is refused as `fit.not_converged`, with the fit inside the
//!   [`FitError`], unless its [`FitPolicy`] accepts non-convergence.
//! - Optimal matching holds $n (n - 1) / 2$ single-precision values, 4 bytes
//!   each. At 10 000 sequences that is 200 MB, and at 100 000 it is 20 GB.
//!   [`fit_typology`] merges identical sequences first, so $n$ is the number
//!   of distinct sequences there.
//! - A negative or NaN weight is refused by the validation loops, because the
//!   seeding draws in proportion to it.
//!
//! # References
//!
//! 1. Abbott A, Tsay A. Sequence analysis and optimal matching methods in
//!    sociology: review and prospect. Sociol Methods Res. 2000;29(1):3-33.
//!    doi:10.1177/0049124100029001001
//! 2. Needleman SB, Wunsch CD. A general method applicable to the search for
//!    similarities in the amino acid sequence of two proteins. J Mol Biol.
//!    1970;48(3):443-53. doi:10.1016/0022-2836(70)90057-4
//! 3. Lesnard L. Setting cost in optimal matching to uncover contemporaneous
//!    socio-temporal patterns. Sociol Methods Res. 2010;38(3):389-419.
//!    doi:10.1177/0049124110362526
//! 4. Arthur D, Vassilvitskii S. k-means++: the advantages of careful seeding.
//!    In: Proceedings of the 18th Annual ACM-SIAM Symposium on Discrete
//!    Algorithms. Philadelphia: SIAM; 2007. p. 1027-35.
//! 5. Kaufman L, Rousseeuw PJ. Finding groups in data: an introduction to
//!    cluster analysis. New York: Wiley; 1990. doi:10.1002/9780470316801
//! 6. Studer M, Ritschard G. What matters in differences between life
//!    trajectories: a comparative review of sequence dissimilarity measures.
//!    J R Stat Soc Ser A. 2016;179(2):481-511. doi:10.1111/rssa.12125
#![warn(missing_docs)]

pub mod alphabet;
mod costs;
mod error;
mod fit;
pub mod nulls;
pub mod optimal_matching;
pub mod positionwise;
mod restarts;
pub mod silhouette;
pub mod typology;
pub mod validation;

pub use alphabet::Alphabet;
pub use costs::{ConstantCosts, Costs, OmCosts};
pub use error::Error;

pub use nulls::{NullModel, null_sequences};
pub use optimal_matching::{CondensedMatrix, condensed};
pub use positionwise::{SequenceSet, SequenceSetBuilder};
pub use restarts::Restarts;
pub use typology::{People, TypologyReport, ValidationOptions, typology_report};
pub use validation::{
    Agreement, AgreementPair, Distance, KMedoids, NullSummary, RefitWeights, Typology,
    fit_typology, indel_for, null_silhouettes, null_summary, partition_agreement, refit_agreements,
    substitution_costs, transition_costs,
};

// Types of other crates that the public signatures name, so that a caller
// needs no second dependency, and no second version of one, to use them.
pub use epistat_core::spec::Setter;
pub use epistat_core::{
    Classify, Concept, Diagnostics, ErrorKind, FitError, FitPolicy, InputError,
};
pub use epistat_stats::Error as StatsError;

/// What one seeding and its alternating loop settle.
///
/// Both fits return the best of several of these, and the selection between
/// restarts is the same comparison whichever distance produced them.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct KMedoidsFit {
    /// The medoids, as positions in the order the caller gave the sequences,
    /// one per cluster. The cluster number of a sequence is the index of its
    /// medoid here.
    pub medoids: Vec<u32>,
    /// The cluster of each sequence, the rank of its nearest medoid.
    pub labels: Vec<u32>,
    /// The weighted sum of distances to the nearest medoid.
    pub objective: f64,
    /// The iterations of the alternating loop that ran, whether it ended
    /// because no medoid moved, and the fit policy in force.
    pub diagnostics: Diagnostics,
}

impl KMedoidsFit {
    /// Whether the alternating loop ended because no medoid moved.
    #[must_use]
    pub fn converged(&self) -> bool {
        self.diagnostics.converged() != Some(false)
    }

    /// The iterations of the alternating loop that ran.
    #[must_use]
    pub fn iterations(&self) -> usize {
        self.diagnostics.convergence().map_or(0, |c| c.iterations)
    }
}

impl core::fmt::Display for KMedoidsFit {
    /// `k-medoids: 3 types, objective 12.5`, and the diagnostics below.
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        writeln!(
            f,
            "k-medoids: {} types, objective {}",
            self.medoids.len(),
            self.objective
        )?;
        write!(f, "{}", self.diagnostics)
    }
}

impl epistat_core::Fitted for KMedoidsFit {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> epistat_core::Glance {
        epistat_core::Glance::new(self.labels.len(), self.labels.len())
    }

    /// One row per sequence, in the caller's order: `sequence`, its
    /// position, and `type`, the cluster it is in.
    fn to_table(&self) -> epistat_core::Table<'static> {
        let sequence: Vec<u32> = (0..self.labels.len())
            .map(|i| u32::try_from(i).unwrap_or(u32::MAX))
            .collect();
        epistat_core::Table::builder()
            .col("sequence", sequence)
            .col("type", self.labels.clone())
            .build()
            .expect("two columns of one length")
    }
}

/// The attempt with the least objective, the earliest on a tie.
///
/// Strictly less, scanning in attempt order, so the choice does not depend on
/// which thread finished first. A NaN objective is never less than another, so
/// it wins only when it comes first and no later attempt is less than it.
/// `None` when `attempts` is empty.
#[must_use]
pub(crate) fn best_attempt(attempts: Vec<KMedoidsFit>) -> Option<KMedoidsFit> {
    epistat_optim::multistart::select(attempts.into_iter().map(Some), |candidate, incumbent| {
        candidate.objective < incumbent.objective
    })
    .map(|(_, attempt)| attempt)
}

/// The names a first program needs: the alphabet and the sequence set, the
/// distances and their costs, the fit and its result, the null models and the
/// validation loops.
///
/// ```
/// use epistat_sequences::prelude::*;
///
/// let states = Alphabet::new(["employed", "unemployed"])?;
/// let mut encoded = Vec::new();
/// for course in [["employed"; 3], ["employed"; 3], ["unemployed"; 3], ["unemployed"; 3]] {
///     encoded.extend(states.encode(&course)?);
/// }
/// let set = SequenceSet::builder(&encoded).length(3).alphabet(states.len()).build()?;
/// let settings = KMedoids::new(Distance::Hamming, 2_usize);
/// let typology = fit_typology(&set, &[1.0; 4], &settings, Seed(7))?;
/// assert_eq!(typology.attempt.medoids.len(), 2);
/// # Ok::<(), epistat_sequences::Error>(())
/// ```
pub mod prelude {
    pub use crate::{
        Agreement, Alphabet, CondensedMatrix, ConstantCosts, Costs, Distance, KMedoids,
        KMedoidsFit, NullModel, OmCosts, RefitWeights, Restarts, SequenceSet, Typology,
        fit_typology, null_sequences, null_silhouettes, partition_agreement, refit_agreements,
    };
    pub use epistat_core::prelude::*;
}

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

#[cfg(test)]
mod tests {
    use super::{KMedoidsFit, best_attempt};

    fn attempt(objective: f64, iterations: usize) -> KMedoidsFit {
        KMedoidsFit {
            medoids: vec![0],
            labels: vec![0],
            objective,
            diagnostics: epistat_core::Diagnostics::new(epistat_core::Acceptances::none())
                .with_convergence(true, iterations),
        }
    }

    #[test]
    fn the_least_objective_wins_and_the_earliest_takes_a_tie() {
        let picked = best_attempt(vec![attempt(3.0, 1), attempt(2.0, 2), attempt(2.0, 3)]).unwrap();
        assert_eq!(picked.iterations(), 2);
        assert_eq!(picked.objective.to_bits(), 2.0_f64.to_bits());
    }

    #[test]
    fn no_attempt_has_no_best() {
        assert_eq!(best_attempt(Vec::new()), None);
    }
}
