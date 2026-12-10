//! The engine forms of [`bootstrap`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;

/// Apply `analysis` to `bootstrap.replicates` resamples of the persons of
/// `ids`.
///
/// A resample draws as many persons as there are, with replacement, and gives
/// each person a count ([`PersonCounts`]). The analysis turns the counts into
/// case weights of its rows ([`PersonCounts::case_weights`], or
/// [`Cloned::case_weights`](crate::weighting::clone::Cloned::case_weights)
/// for the clones of a clone-censor-weight analysis): of the rows of the
/// weight models through [`WeightRows::case_weight`](crate::engine::weighting::trials::WeightRows), of the
/// rows of the trials by multiplying their weights in [`fit_msm`](crate::engine::weighting::trials::fit_msm),
/// and of the population of the cumulative incidence by repeating or
/// weighting its rows. A logistic model fitted with the counts as case weights
/// has the coefficients of the model fitted to the resampled rows, so this is
/// the bootstrap that expands, weights and fits again, with the person as the
/// unit of resampling.
///
/// The persons are the distinct ids in increasing order. Replicate `r` draws
/// its counts with `epistat_inference::bootstrap::unit_counts_of`, that is
/// `resample_counts(n, replicate_seed(bootstrap.seed, r))`, one replicate at
/// a time so that the counts of every replicate are not held at once. The
/// replicates run in parallel and each depends on its seed only, so the
/// results do not depend on the number of threads; they are in replicate
/// order.
pub fn bootstrap_trials<T: Send>(
    ids: &[u32],
    bootstrap: Bootstrap,
    analysis: impl Fn(&PersonCounts) -> Result<T> + Sync,
) -> Vec<Result<T>> {
    let persons = distinct(ids);
    (0..bootstrap.replicates)
        .into_par_iter()
        .map(|r| {
            let counts = PersonCounts {
                persons: persons.clone(),
                counts: epistat_inference::bootstrap::unit_counts_of(persons.len(), bootstrap, r),
            };
            analysis(&counts)
        })
        .collect()
}
