//! The k-medoids fit shared by the position-wise panel and the
//! optimal-matching triangle, and the checks on its inputs.
//!
//! A distance supplies two things: the nearest medoid of a sequence, and the
//! most central member of each cluster. Everything else is common: k-means++
//! seeding, the alternating loop, the final assignment and the objective, and
//! the choice between restarts.

use epistat_core::{Acceptances, Diagnostics, FitError, FitPolicy};
use epistat_rng::Stream;
use rayon::prelude::*;

use crate::error::{ORIGIN, below, length, weights as weight_values};
use crate::{Error, KMedoidsFit, Restarts, best_attempt};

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
    // The restarts are independent, and each owns a stream seeded from the
    // caller's, so the set is one deterministic fit.
    let attempts: Vec<KMedoidsFit> = epistat_optim::multistart::run(restarts.len(), |attempt| {
        let mut stream = Stream::seeded(restarts.seeds()[attempt]);
        one_fit(
            distance,
            count,
            weights,
            k,
            max_iterations,
            policy,
            &mut stream,
        )
    });
    best_attempt(attempts).ok_or(Error::NoRestarts)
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

/// One seeding and the alternating loop that follows it.
#[expect(clippy::cast_possible_truncation, reason = "ranks are below 2^32")]
fn one_fit<D: FitDistance>(
    distance: &D,
    count: usize,
    weights: &[f64],
    k: usize,
    max_iterations: usize,
    policy: FitPolicy,
    stream: &mut Stream,
) -> KMedoidsFit {
    let mut medoids = seed_medoids(distance, count, weights, k, stream);
    let mut iterations = 0usize;
    let assign = |medoids: &[u32]| -> (Vec<u32>, Vec<f64>) {
        distance
            .each_nearest(count, medoids, |_, (rank, nearest)| (rank as u32, nearest))
            .into_iter()
            .unzip()
    };
    // The assignment to the medoids the loop settled on. A run that stops at
    // `max_iterations` moved its medoids after its last assignment, so it has
    // none.
    let mut settled = None;

    for iteration in 1..=max_iterations {
        iterations = iteration;
        let (labels, nearest) = assign(&medoids);

        let mut moved = false;
        for (cluster, choice) in distance
            .medoids_from(weights, &labels, k)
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
        .zip(weights)
        .fold(0.0f64, |total, (nearest, weight)| total + nearest * weight);
    KMedoidsFit {
        medoids,
        labels,
        objective,
        diagnostics: Diagnostics::new(Acceptances::none().with_policy(policy))
            .with_convergence(converged, iterations),
    }
}
