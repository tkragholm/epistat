//! Cluster-robust variance in the convention of R's `did`.
//!
//! # Method
//!
//! For $n$ units with influence function values $\psi_i$ and $G$ clusters,
//! the cluster sum is the sum of the centred values in the cluster, divided
//! by $n$:
//!
//! $$
//! s_g = \frac{1}{n} \sum_{i \in g} (\psi_i - \bar\psi).
//! $$
//!
//! The variance is $\sum_g s_g^2$ and the covariance of two estimates $a$
//! and $b$ is $\sum_g s_{ga} s_{gb}$. There is no finite-cluster factor
//! $G / (G - 1)$, which is what `did::aggte` and `did::att_gt` do when
//! `clustervars` is set and `bstrap = FALSE`. [`did_standard_error`] and
//! [`did_covariance`] are [`epistat_inference::Influence::variance_with`]
//! under `ClusterRule::NoSmallSample`, the rule named at each call so that
//! the factor does not enter; under `ClusterRule::SmallSample` the same
//! variance has it. [`did_cluster_sums`] gives the $s_g$ themselves.
//!
//! R forms the same sums without centring. With every unit its own cluster
//! the two variances differ by $\bar\psi^2 / n$, which is zero to rounding
//! for an influence function evaluated at its own estimate.
//!
//! With every unit its own cluster, the standard error is the unclustered
//! one, $\sqrt{n^{-1} \sum_i (\psi_i - \bar\psi)^2 / n}$. With fewer than
//! two clusters there is no variance, and the standard error and every entry
//! of the covariance are `None`.
//!
//! # Determinism
//!
//! Observations are added in input order, clusters in the order of
//! [`Clusters`], and the cluster terms in eight fixed lanes. Nothing is
//! parallel, so the results do not depend on the number of threads. The
//! diagonal of [`did_covariance`] is the square of [`did_standard_error`] of
//! the same column up to the rounding of the square root.
//!
//! # References
//!
//! Callaway B, Sant'Anna PHC. Difference-in-differences with multiple time
//! periods. J Econom 2021;225(2):200-30. R package `did` 2.5.1, functions
//! `getSE` and `mboot`.

use epistat_core::{Covariance, check};
use epistat_inference::Clusters;
use epistat_stats::sum::lanes;

use crate::error::Error;
use crate::inference::{did_influence, did_variance};
use crate::util::usize_to_f64;

fn validate(influence: &[f64], clusters: &Clusters) -> Result<(), Error> {
    check::non_empty("influence", influence.len())?;
    check::same_length("influence", clusters.len(), influence.len())?;
    check::finite("influence", influence)?;
    Ok(())
}

/// The centred influence function summed within each cluster and divided by
/// the unit count, one value per cluster in cluster order.
///
/// The Euclidean norm of the result is the standard error of the estimate.
///
/// # Errors
/// [`Error::Input`] for an empty vector, a length that differs from the
/// clusters' or a value that is not finite.
pub fn did_cluster_sums(influence: &[f64], clusters: &Clusters) -> Result<Vec<f64>, Error> {
    validate(influence, clusters)?;
    let n_f = usize_to_f64(influence.len());
    let mean = lanes::sum(influence) / n_f;
    let mut sums = vec![0.0; clusters.count()];
    for (value, &group) in influence.iter().zip(clusters.of()) {
        sums[group as usize] += value - mean;
    }
    for sum in &mut sums {
        *sum /= n_f;
    }
    Ok(sums)
}

/// The standard error of an estimate from its influence function, clustered as
/// `did` does, `None` with fewer than two clusters. See the module
/// documentation for the convention.
///
/// # Errors
/// As [`did_cluster_sums`].
pub fn did_standard_error(influence: &[f64], clusters: &Clusters) -> Result<Option<f64>, Error> {
    validate(influence, clusters)?;
    Ok(clustered_standard_error(influence, clusters))
}

/// [`did_standard_error`] for checked input.
fn clustered_standard_error(influence: &[f64], clusters: &Clusters) -> Option<f64> {
    covariance_of(influence.to_vec(), 1, clusters)?
        .get(0, 0)
        .map(f64::sqrt)
}

/// [`did_standard_error`] for checked input, NaN where it is `None`.
pub(crate) fn standard_error(influence: &[f64], clusters: &Clusters) -> f64 {
    clustered_standard_error(influence, clusters).unwrap_or(f64::NAN)
}

/// The covariance matrix of several estimates from their influence functions,
/// clustered as `did` does. Every entry is `None` with fewer than two
/// clusters.
///
/// # Errors
/// As [`did_cluster_sums`], for every vector, and [`Error::Input`] for no
/// vectors.
pub fn did_covariance(influence: &[Vec<f64>], clusters: &Clusters) -> Result<Covariance, Error> {
    check::non_empty("influence vectors", influence.len())?;
    for vector in influence {
        validate(vector, clusters)?;
    }
    let dim = influence.len();
    match covariance_of(influence.concat(), dim, clusters) {
        Some(covariance) => Ok(covariance),
        None => Ok(Covariance::new(dim, vec![None; dim * dim])?),
    }
}

/// The covariance of `columns` influence functions laid out column after
/// column, `None` when they cannot form an influence function.
fn covariance_of(values: Vec<f64>, columns: usize, clusters: &Clusters) -> Option<Covariance> {
    let influence = did_influence(values, columns, Some(clusters))?;
    did_variance(&influence, Some(clusters))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn singleton_clusters_give_the_unclustered_standard_error() {
        let psi = [0.5, -1.25, 2.0, 0.75, -2.0, 0.0];
        let got = did_standard_error(&psi, &Clusters::singletons(psi.len()).unwrap())
            .unwrap()
            .unwrap();
        let want = crate::inference::standard_error_from_influence(&psi);
        assert_eq!(got.to_bits(), want.to_bits());
    }

    #[test]
    fn the_covariance_diagonal_is_the_squared_standard_error() {
        let a = vec![0.5, -1.25, 2.0, 0.75, -2.0, 0.0, 1.0, -1.0];
        let b = vec![1.5, 0.25, -0.5, 0.75, 1.0, -3.0, 0.0, 0.5];
        let clusters = Clusters::from_labels_first_seen(&[1_i64, 1, 2, 2, 3, 3, 3, 4]).unwrap();
        let cov = did_covariance(&[a.clone(), b.clone()], &clusters).unwrap();
        let se_a = did_standard_error(&a, &clusters).unwrap().unwrap();
        let se_b = did_standard_error(&b, &clusters).unwrap().unwrap();
        assert!((cov.get(0, 0).unwrap().sqrt() - se_a).abs() <= f64::EPSILON * se_a);
        assert!((cov.get(1, 1).unwrap().sqrt() - se_b).abs() <= f64::EPSILON * se_b);
        assert_eq!(cov.get(0, 1), cov.get(1, 0));
    }

    #[test]
    fn the_standard_error_is_the_norm_of_the_cluster_sums() {
        let mut stream = epistat_rng::Stream::seeded(epistat_core::Seed(17));
        let n: u32 = 301;
        let labels: Vec<u32> = (0..n).map(|i| (i * 7) % 41).collect();
        let psi: Vec<f64> = (0..n).map(|_| stream.uniform() - 0.4).collect();
        let clusters = Clusters::from_labels_first_seen(&labels).unwrap();
        let sums = did_cluster_sums(&psi, &clusters).unwrap();
        let norm = sums.iter().map(|s| s * s).sum::<f64>().sqrt();
        let se = did_standard_error(&psi, &clusters).unwrap().unwrap();
        assert!(
            (se - norm).abs() <= 8.0 * f64::EPSILON * norm,
            "{se} vs {norm}"
        );
    }

    #[test]
    fn there_is_no_finite_cluster_factor() {
        // Two clusters of equal size with sums +s and -s: the variance is
        // 2 (s / n)^2, not 2 times G / (G - 1) = 4 times that.
        let psi = [1.0, 1.0, -1.0, -1.0];
        let clusters = Clusters::from_labels_first_seen(&[0_i64, 0, 1, 1]).unwrap();
        let se = did_standard_error(&psi, &clusters).unwrap().unwrap();
        assert!((se - (2.0_f64 * 0.25).sqrt()).abs() < 1e-15);
    }

    #[test]
    fn one_cluster_gives_no_variance() {
        let psi = [1.0, 2.0, -3.0];
        let clusters = Clusters::from_codes(&[4, 4, 4]);
        assert_eq!(did_standard_error(&psi, &clusters), Ok(None));
        let cov = did_covariance(&[psi.to_vec()], &clusters).unwrap();
        assert_eq!(cov.get(0, 0), None);
    }

    #[test]
    fn clusters_with_unit_keys_are_matched_by_position() {
        let psi = [0.5, -1.25, 2.0, 0.75];
        let keyed = Clusters::per_unit(&[3, 5, 8, 9], &[1, 1, 2, 2]).unwrap();
        let plain = Clusters::from_codes(&[1, 1, 2, 2]);
        assert_eq!(
            did_standard_error(&psi, &keyed),
            did_standard_error(&psi, &plain)
        );
    }

    #[test]
    fn bad_influence_is_an_input_error() {
        use epistat_testkit::{BadInput, assert_rejects_bad_input_with_codes};
        let psi = [0.5, -1.25, 2.0, 0.75, -2.0, 0.0];
        let clusters = Clusters::from_codes(&[0, 0, 1, 1, 2, 2]);
        let code = |bad: BadInput| bad.code();
        assert_rejects_bad_input_with_codes("did_cluster_sums", code, |bad| {
            (bad != BadInput::Unsorted).then(|| did_cluster_sums(&bad.column(&psi), &clusters))
        });
        assert_rejects_bad_input_with_codes("did_covariance", code, |bad| {
            (bad != BadInput::Unsorted)
                .then(|| did_covariance(&[psi.to_vec(), bad.column(&psi)], &clusters))
        });
    }

    #[test]
    fn bad_input_is_an_error() {
        use epistat_core::InputError;
        let clusters = Clusters::singletons(3).unwrap();
        assert_eq!(
            did_standard_error(&[1.0, 2.0], &clusters),
            Err(Error::Input(InputError::Length {
                what: "influence",
                expected: 3,
                found: 2
            }))
        );
        assert_eq!(
            did_standard_error(&[1.0, f64::NAN, 2.0], &clusters),
            Err(Error::Input(InputError::NotFinite {
                what: "influence",
                row: 1,
                column: None
            }))
        );
        assert_eq!(
            did_standard_error(&[], &Clusters::singletons(0).unwrap()),
            Err(Error::Input(InputError::Empty { what: "influence" }))
        );
        assert_eq!(
            did_covariance(&[], &clusters),
            Err(Error::Input(InputError::Empty {
                what: "influence vectors"
            }))
        );
    }
}
