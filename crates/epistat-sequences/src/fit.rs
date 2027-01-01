//! The k-medoids fit shared by the position-wise panel and the
//! optimal-matching triangle, and the checks on its inputs.
//!
//! A distance supplies two things: the nearest medoid of a sequence, and the
//! most central member of each cluster. Everything else is common: k-means++
//! seeding, the alternating loop, the final assignment and the objective, the
//! choice between restarts, and the swaps that follow.
//!
//! # Algorithm
//!
//! The alternating loop moves a medoid only within its own cluster, so it can
//! stop where exchanging a medoid for a sequence of another cluster would
//! lower the objective. The best attempt is therefore followed by the swap
//! phase of PAM. For a candidate $x$ and a medoid $m$, with $d_1$ and $d_2$
//! the distances of a sequence to its nearest and second nearest medoid, the
//! objective changes by
//!
//! $$\Delta(m, x) = \sum_{i \in m} w_i [\min(d_2, d_x) - d_1]
//! + \sum_{i \notin m} w_i \min(d_x - d_1, 0).$$
//!
//! All $k$ medoids of one candidate are evaluated in one pass over the
//! sequences. The best exchange is made, the alternating loop runs again, and
//! this repeats until no exchange lowers the objective. The candidates are
//! the [`CANDIDATES`] sequences of most weight, which for a panel of no more
//! distinct sequences than that is every one of them.
//!
//! # References
//!
//! - Kaufman L, Rousseeuw PJ. Finding Groups in Data. Wiley; 1990. Chapter 2.
//! - Schubert E, Rousseeuw PJ. Fast and eager k-medoids clustering. Inf Syst.
//!   2021;101:101804.

use epistat_core::{Acceptances, Diagnostics, FitError, FitPolicy};
use epistat_rng::Stream;
use rayon::prelude::*;

use crate::error::{ORIGIN, below, length, weights as weight_values};
use crate::{Error, KMedoidsFit, Restarts, best_attempt};

/// The most sequences tried as a medoid in the swap phase.
const CANDIDATES: usize = 1000;
/// The candidates evaluated in one pass over the sequences.
pub(crate) const LANES: usize = 8;
/// The part of the objective an exchange has to gain, so that rounding in the
/// sums cannot make one.
const LEAST_GAIN: f64 = 1e-12;

/// What a fit needs to know about a distance. Positions are the caller's
/// order of the sequences, the order the seeding walks and a tie between two
/// equally central members resolves in.
pub(crate) trait FitDistance: Sync {
    /// Rank of the closest medoid of the sequence at `index` and the distance
    /// to it. Strictly less, so the earliest medoid attaining the minimum
    /// wins.
    fn nearest(&self, index: usize, medoids: &[u32]) -> (usize, f64);

    /// `f(index, nearest(index, medoids))` for every sequence `0..count`, in
    /// parallel, in the order of the sequences.
    fn each_nearest<T: Send>(
        &self,
        count: usize,
        medoids: &[u32],
        f: impl Fn(usize, (usize, f64)) -> T + Sync,
    ) -> Vec<T> {
        (0..count)
            .into_par_iter()
            .map(|index| f(index, self.nearest(index, medoids)))
            .collect()
    }

    /// `visit(index, distances)` for every sequence `0..count` in turn, with
    /// its distance to each of `candidates`. Lanes beyond them hold nothing
    /// of use.
    fn each_distance(
        &self,
        count: usize,
        candidates: &[u32],
        mut visit: impl FnMut(usize, &[f64; LANES]),
    ) {
        let mut to = [0.0; LANES];
        for index in 0..count {
            for (to, candidate) in to.iter_mut().zip(candidates) {
                (_, *to) = self.nearest(index, std::slice::from_ref(candidate));
            }
            visit(index, &to);
        }
    }

    /// The most central member of each cluster of `labels`, as positions, the
    /// earliest of two equally central members. A cluster with no member is
    /// `None`. Clusters beyond the highest label may be left out.
    fn medoids_from(&self, weights: &[f64], labels: &[u32], k: usize) -> Vec<Option<u32>>;
}

/// That there is one weight per sequence, `count` the number of sequences,
/// and that every weight is finite and not negative.
pub(crate) fn check_weights(count: usize, weights: &[f64]) -> Result<(), Error> {
    length("weights", count, weights.len())?;
    weight_values("weights", weights)
}

/// That `k` types can be drawn from `count` sequences.
pub(crate) fn check_types(count: usize, k: usize) -> Result<(), Error> {
    if k == 0 || k > count {
        return Err(Error::Types {
            k,
            sequences: count,
        });
    }
    Ok(())
}

/// That `weights` and `labels` both have one entry per sequence, and that
/// every weight is finite and not negative.
pub(crate) fn check_lengths(count: usize, weights: &[f64], labels: usize) -> Result<(), Error> {
    check_weights(count, weights)?;
    length("labels", count, labels)
}

/// That a partition of `count` sequences into `k` clusters is well formed:
/// one weight and one label per sequence, and every label below `k`.
pub(crate) fn check_partition(
    count: usize,
    weights: &[f64],
    labels: &[u32],
    k: usize,
) -> Result<(), Error> {
    check_lengths(count, weights, labels.len())?;
    for &label in labels {
        below("labels", label as usize, k, "below the number of clusters")?;
    }
    Ok(())
}

/// Every restart of the fit, in parallel, and the best of them. Restart `i`
/// seeds from `Stream::seeded(restarts.seeds()[i])`. The best attempt is
/// returned whether or not it converged, its diagnostics recording `policy`;
/// the caller refuses it.
pub(crate) fn fit<D: FitDistance>(
    distance: &D,
    count: usize,
    weights: &[f64],
    k: usize,
    restarts: &Restarts,
    max_iterations: usize,
    policy: FitPolicy,
) -> Result<KMedoidsFit, Error> {
    let problem = Problem {
        distance,
        count,
        weights,
        k,
        max_iterations,
        policy,
    };
    // The restarts are independent, and each owns a stream seeded from the
    // caller's, so the set is one deterministic fit.
    let attempts: Vec<KMedoidsFit> = epistat_optim::multistart::run(restarts.len(), |attempt| {
        let mut stream = Stream::seeded(restarts.seeds()[attempt]);
        problem.settle(seed_medoids(distance, count, weights, k, &mut stream), 0)
    });
    let best = best_attempt(attempts).ok_or(Error::NoRestarts)?;
    // The one medoid of a single cluster is already the best of them all.
    if k == 1 || !best.converged() {
        return Ok(best);
    }
    Ok(problem.with_swaps(best))
}

/// What the attempts of one fit share.
struct Problem<'a, D> {
    distance: &'a D,
    count: usize,
    weights: &'a [f64],
    k: usize,
    max_iterations: usize,
    policy: FitPolicy,
}

impl<D: FitDistance> Problem<'_, D> {
    /// `attempt` after the swap phase. Every exchange lowers the objective, so
    /// the phase ends.
    fn with_swaps(&self, mut attempt: KMedoidsFit) -> KMedoidsFit {
        let candidates = self.candidates();
        while let Some((rank, candidate)) = self.best_swap(&attempt, &candidates) {
            let mut medoids = attempt.medoids.clone();
            medoids[rank] = candidate;
            let next = self.settle(medoids, attempt.iterations());
            if !next.converged() || next.objective >= attempt.objective {
                break;
            }
            attempt = next;
        }
        attempt
    }

    /// The alternating loop from `medoids`, `earlier` iterations having run
    /// before it.
    #[expect(clippy::cast_possible_truncation, reason = "ranks are below 2^32")]
    fn settle(&self, mut medoids: Vec<u32>, earlier: usize) -> KMedoidsFit {
        let mut iterations = 0usize;
        let assign = |medoids: &[u32]| -> (Vec<u32>, Vec<f64>) {
            self.distance
                .each_nearest(self.count, medoids, |_, (rank, nearest)| {
                    (rank as u32, nearest)
                })
                .into_iter()
                .unzip()
        };
        // The assignment to the medoids the loop settled on. A run that stops at
        // `max_iterations` moved its medoids after its last assignment, so it has
        // none.
        let mut settled = None;

        for iteration in 1..=self.max_iterations {
            iterations = iteration;
            let (labels, nearest) = assign(&medoids);

            let mut moved = false;
            for (cluster, choice) in self
                .distance
                .medoids_from(self.weights, &labels, self.k)
                .iter()
                .enumerate()
            {
                if let Some(best) = choice.filter(|&best| best != medoids[cluster]) {
                    medoids[cluster] = best;
                    moved = true;
                }
            }
            if !moved {
                settled = Some((labels, nearest));
                break;
            }
        }

        let converged = settled.is_some();
        let (labels, nearest) = settled.unwrap_or_else(|| assign(&medoids));
        // Summed in index order.
        let objective = nearest
            .iter()
            .zip(self.weights)
            .fold(0.0f64, |total, (nearest, weight)| total + nearest * weight);
        KMedoidsFit {
            medoids,
            labels,
            objective,
            diagnostics: Diagnostics::new(Acceptances::none().with_policy(self.policy))
                .with_convergence(converged, earlier + iterations),
        }
    }

    /// The sequences of most weight, the earliest first on a tie.
    #[expect(clippy::cast_possible_truncation, reason = "indices are below 2^32")]
    fn candidates(&self) -> Vec<u32> {
        let mut order: Vec<u32> = (0..self.count as u32).collect();
        order.sort_by(|&a, &b| self.weights[b as usize].total_cmp(&self.weights[a as usize]));
        order.truncate(CANDIDATES);
        order
    }

    /// The exchange that lowers the objective most, the rank of the medoid
    /// that leaves and the sequence that takes its place.
    fn best_swap(&self, attempt: &KMedoidsFit, candidates: &[u32]) -> Option<(usize, u32)> {
        let medoids = &attempt.medoids;
        let nearest = self.two_nearest(medoids, &attempt.labels);
        // What each medoid's own sequences lose when it leaves and nothing
        // takes its place.
        let mut leaving = vec![0.0; self.k];
        for ((&label, &(first, second)), weight) in
            attempt.labels.iter().zip(&nearest).zip(self.weights)
        {
            leaving[label as usize] += weight * (second - first);
        }
        let found: Vec<(f64, usize, u32)> = candidates
            .par_chunks(LANES)
            .flat_map_iter(|group| {
                let change = self.changes(group, attempt, &nearest, &leaving);
                let better = move |(lane, &candidate): (usize, &u32)| {
                    let (rank, change) = (0..self.k)
                        .map(|rank| (rank, change[rank][lane]))
                        .min_by(|a, b| a.1.total_cmp(&b.1))?;
                    (change < -LEAST_GAIN * attempt.objective && !medoids.contains(&candidate))
                        .then_some((change, rank, candidate))
                };
                group.iter().enumerate().filter_map(better)
            })
            .collect();
        found
            .into_iter()
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, rank, candidate)| (rank, candidate))
    }

    /// The change of the objective when each medoid leaves, by rank, and each
    /// of `group` takes its place, by lane. With $d$ the distance to the
    /// candidate, $\min(d - d_1, 0)$ counts whichever medoid leaves, and a
    /// sequence of the medoid that leaves adds $d$ held between $d_1$ and
    /// $d_2$, less $d_2$.
    fn changes(
        &self,
        group: &[u32],
        attempt: &KMedoidsFit,
        nearest: &[(f64, f64)],
        leaving: &[f64],
    ) -> Vec<[f64; LANES]> {
        let mut change: Vec<[f64; LANES]> = leaving.iter().map(|&own| [own; LANES]).collect();
        let mut common = [0.0; LANES];
        self.distance.each_distance(self.count, group, |index, to| {
            let (first, second) = nearest[index];
            let weight = self.weights[index];
            let own = &mut change[attempt.labels[index] as usize];
            for lane in 0..LANES {
                common[lane] += weight * (to[lane].min(first) - first);
                own[lane] += weight * (to[lane].max(first).min(second) - second);
            }
        });
        for own in &mut change {
            for (own, common) in own.iter_mut().zip(common) {
                *own += common;
            }
        }
        change
    }

    /// The distance of each sequence to its own medoid and to the nearest of
    /// the others, which with one medoid is the largest distance there is.
    fn two_nearest(&self, medoids: &[u32], labels: &[u32]) -> Vec<(f64, f64)> {
        (0..self.count)
            .into_par_iter()
            .map_init(Vec::new, |others: &mut Vec<u32>, index| {
                let own = labels[index] as usize;
                others.clear();
                others.extend_from_slice(&medoids[..own]);
                others.extend_from_slice(&medoids[own + 1..]);
                let (_, first) = self.distance.nearest(index, &[medoids[own]]);
                let (_, second) = self.distance.nearest(index, others);
                (first, second)
            })
            .collect()
    }
}

/// `attempt` as it is when it converged or its policy accepts that it did
/// not, and refused otherwise.
pub(crate) fn refuse(attempt: KMedoidsFit) -> Result<KMedoidsFit, FitError<KMedoidsFit, Error>> {
    let diagnostics = attempt.diagnostics.clone();
    FitError::check_with(attempt, ORIGIN, &diagnostics)
}

/// k-means++ seeding: $k$ starting medoids, each drawn with probability
/// proportional to $w_i \thinspace d_i^2$, $d_i$ the distance of sequence $i$ to
/// its nearest medoid so far.
///
/// The first is the head of the panel, so it depends on no draw. Each of the
/// rest costs exactly one uniform, and only when the remaining scores are not
/// all zero. A degenerate step pads deterministically and takes no draw.
///
/// The running total is accumulated left to right and compared with `>=` at
/// the sequences of positive score, and the total is summed left to right
/// too, so the last of them is reached whatever the draw.
// `usize as u32` on sequence indices, which the callers bound by `u32::MAX`.
#[expect(clippy::cast_possible_truncation, reason = "indices are below 2^32")]
fn seed_medoids<D: FitDistance>(
    distance: &D,
    count: usize,
    weights: &[f64],
    k: usize,
    stream: &mut Stream,
) -> Vec<u32> {
    let mut medoids: Vec<u32> = vec![0];
    let mut chosen = vec![false; count];
    chosen[0] = true;
    // The distance of each sequence to its nearest medoid so far: the smaller
    // of the one held and the one to the medoid added last.
    let mut nearest = vec![f64::INFINITY; count];

    while medoids.len() < k {
        let added = &medoids[medoids.len() - 1..];
        nearest = distance.each_nearest(count, added, |index, (_, to)| to.min(nearest[index]));
        let scores: Vec<f64> = nearest
            .iter()
            .zip(weights)
            .map(|(nearest, weight)| nearest * nearest * weight)
            .collect();
        let total: f64 = scores.iter().sum();

        if total <= 0.0 {
            // Every remaining sequence is already a medoid, or is at distance
            // zero from one. Padded in index order, and no draw is taken.
            match chosen.iter().position(|taken| !taken) {
                Some(next) => {
                    medoids.push(next as u32);
                    chosen[next] = true;
                }
                None => break,
            }
            continue;
        }

        let target = stream.uniform() * total;
        let mut running = 0.0;
        for (index, contribution) in scores.iter().enumerate() {
            running += contribution;
            // A sequence of score 0, a medoid among them, is never drawn,
            // also when the uniform is exactly 0.
            if *contribution > 0.0 && running >= target {
                medoids.push(index as u32);
                chosen[index] = true;
                break;
            }
        }
    }
    medoids
}

#[cfg(test)]
mod tests {
    use epistat_core::Seed;

    use super::*;
    use crate::{SequenceSet, positionwise};

    /// The weighted distance to the nearest of `medoids`, summed one sequence
    /// at a time.
    fn objective(set: &SequenceSet<'_>, weights: &[f64], medoids: &[u32]) -> f64 {
        let to = |index: usize| FitDistance::nearest(set, index, medoids).1;
        (0..weights.len()).map(|i| weights[i] * to(i)).sum()
    }

    /// Small panels with unequal weights, some of them 0. Every exchange of a
    /// medoid for another sequence is tried by hand, and none is better. The
    /// alternating loop alone does not reach that on all of them.
    #[test]
    #[expect(clippy::cast_possible_truncation, reason = "small numbers")]
    fn no_exchange_of_one_medoid_is_better_than_the_fit() {
        const COUNT: usize = 40;
        const LENGTH: usize = 6;
        let mut stream = Stream::seeded(Seed(11));
        let mut improved = 0;
        for panel in 0..30 {
            let k = 2 + panel % 4;
            let encoded: Vec<u8> = (0..COUNT * LENGTH)
                .map(|_| (0..3).filter(|_| stream.uniform() < 0.4).count() as u8)
                .collect();
            let weights: Vec<f64> = (0..COUNT).map(|i| (i * 7 % 5) as f64).collect();
            let costs: Vec<f64> = (0..LENGTH * 16)
                .map(|cell| (cell / 4 % 4).abs_diff(cell % 4) as f64 * (1.0 + (cell / 16) as f64))
                .collect();
            let builder = SequenceSet::builder(&encoded).length(LENGTH).alphabet(4);
            let builder = if panel % 2 == 0 {
                builder.costs(&costs)
            } else {
                builder
            };
            let set = builder.build().unwrap();
            let restarts = Restarts::from_seed(Seed(panel as u64), 1).unwrap();
            let policy = FitPolicy::default();
            let fitted = positionwise::kmedoids(&set, &weights, k, &restarts, 100, policy).unwrap();
            let best = objective(&set, &weights, &fitted.medoids);
            assert!((best - fitted.objective).abs() < 1e-9);
            for rank in 0..k {
                for candidate in 0..COUNT as u32 {
                    let mut medoids = fitted.medoids.clone();
                    medoids[rank] = candidate;
                    assert!(objective(&set, &weights, &medoids) >= best - 1e-9);
                }
            }
            let mut stream = Stream::seeded(restarts.seeds()[0]);
            let problem = Problem {
                distance: &set,
                count: COUNT,
                weights: &weights,
                k,
                max_iterations: 100,
                policy,
            };
            let alone = problem.settle(seed_medoids(&set, COUNT, &weights, k, &mut stream), 0);
            assert!(alone.objective >= best - 1e-9);
            improved += usize::from(alone.objective > best + 1e-9);
        }
        assert!(improved > 5, "{improved} of 30 panels");
    }
}
