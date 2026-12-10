//! Shared inference utilities: influence-function standard errors, the
//! cluster sums of R's `did`, a multiplier bootstrap interval and normal
//! critical values.

pub mod did_clusters;

use epistat_core::{Covariance, Estimate, Interval, Level, Scale};
use epistat_inference::{ClusterRule, Clusters, Influence, InfluenceScale, KeyedBy, Keys};
use epistat_stats::quantile::type7_unsorted;

use crate::types::BootstrapConfig;

/// An estimate with its standard error, interval at `level` and normal
/// p-value; a part that is not finite is `None`.
pub(crate) fn estimate_from(
    att: f64,
    se: f64,
    (lower, upper): (f64, f64),
    level: Level,
) -> Estimate {
    estimate_from_parts(att, finite(se), (finite(lower), finite(upper)), level)
}

/// [`estimate_from`] with the parts already `None` where undefined; a part
/// that is not finite is `None` as well.
pub(crate) fn estimate_from_parts(
    att: f64,
    se: Option<f64>,
    (lower, upper): (Option<f64>, Option<f64>),
    level: Level,
) -> Estimate {
    let se = se.and_then(finite);
    let p_value = epistat_stats::wald(att, se, level).p_value;
    Estimate::new(
        att,
        se,
        Some(Interval::new(
            lower.and_then(finite),
            upper.and_then(finite),
            level,
        )),
        p_value,
        Scale::Identity,
    )
}

/// `Some(value)` when it is finite.
pub(crate) fn finite(value: f64) -> Option<f64> {
    value.is_finite().then_some(value)
}

/// Whether the confidence level is finite and strictly between 0 and 1.
#[must_use]
pub(crate) fn validate_confidence_level(confidence_level: f64) -> bool {
    confidence_level.is_finite() && confidence_level > 0.0 && confidence_level < 1.0
}

/// The Wald interval $\hat\theta \mp z \thinspace \mathrm{se}$ at the given
/// confidence level, `NaN` at both ends when the level is outside $(0, 1)$,
/// the estimate or the standard error is NaN, or the standard error is negative.
pub(crate) fn normal_interval(estimate: f64, se: f64, confidence_level: f64) -> (f64, f64) {
    let Ok(level) = epistat_core::Level::alpha(1.0 - confidence_level) else {
        return (f64::NAN, f64::NAN);
    };
    epistat_inference::interval::try_normal(estimate, se, level).map_or(
        (f64::NAN, f64::NAN),
        |interval| {
            (
                interval.lower.unwrap_or(f64::NAN),
                interval.upper.unwrap_or(f64::NAN),
            )
        },
    )
}

/// Two-sided normal critical value for a confidence level in $(0, 1)$:
/// $z = \Phi^{-1}(0.5 \thinspace \ell + 0.5)$ for level $\ell$.
#[must_use]
pub(crate) fn z_score_for_confidence(confidence_level: f64) -> f64 {
    epistat_stats::dist::normal::quantile(0.5 * confidence_level + 0.5)
}

/// The influence function of `columns` estimates over $n$ units, `values`
/// column after column, keyed as `clusters` are keyed, or by row when they
/// have no keys or are not given.
pub(crate) fn did_influence(
    values: Vec<f64>,
    columns: usize,
    clusters: Option<&Clusters>,
) -> Option<Influence> {
    let n = values.len().checked_div(columns)?;
    let keys = match clusters.and_then(|c| c.keyed_by().zip(c.keys())) {
        Some((KeyedBy::Units, keys)) => Keys::Units(keys.to_vec()),
        Some((_, keys)) => Keys::Rows(keys.to_vec()),
        None => Keys::Rows((0..u32::try_from(n).ok()?).collect()),
    };
    Influence::from_values(
        values,
        keys,
        columns,
        InfluenceScale::PerUnit,
        ClusterRule::NoSmallSample,
    )
    .ok()
}

/// The covariance of the estimates of `influence` as R's `did` forms it:
/// [`Influence::variance_with`] under [`ClusterRule::NoSmallSample`], named
/// here so the factor $G / (G - 1)$ cannot enter from the influence
/// function's own rule. `None` with fewer than two clusters or units, or for
/// an entry that is not finite.
pub(crate) fn did_variance(
    influence: &Influence,
    clusters: Option<&Clusters>,
) -> Option<Covariance> {
    influence
        .variance_with(clusters, ClusterRule::NoSmallSample)
        .ok()
}

/// Standard error of an estimate from its influence function:
/// $\sqrt{\sum_{i=1}^{n} (\psi_i - \bar\psi)^2} / n$, [`did_variance`] with
/// every unit its own cluster. NaN for fewer than two values or a value that is not
/// finite.
#[must_use]
pub(crate) fn standard_error_from_influence(influence_function: &[f64]) -> f64 {
    did_influence(influence_function.to_vec(), 1, None)
        .and_then(|influence| did_variance(&influence, None))
        .and_then(|covariance| covariance.get(0, 0))
        .map_or(f64::NAN, f64::sqrt)
}

/// Percentile interval of the Rademacher multiplier bootstrap of an estimate
/// with the given influence function: the $\alpha / 2$ and $1 - \alpha / 2$
/// quantiles of the replicates, with $\alpha = 1 -$ `confidence_level`.
/// Replicate $r$ is seeded with `replicate_seed(seed, r)`, so the interval does
/// not depend on the number of threads. An empty influence function gives
/// `(NaN, NaN)`.
#[must_use]
pub(crate) fn multiplier_bootstrap_ci(
    estimate: f64,
    influence_function: &[f64],
    confidence_level: f64,
    bootstrap: BootstrapConfig,
) -> (f64, f64) {
    let Ok(mut draws) = epistat_inference::bootstrap::multiplier(
        estimate,
        influence_function,
        epistat_core::Bootstrap::new(bootstrap.reps, epistat_core::Seed(bootstrap.seed)),
    ) else {
        return (f64::NAN, f64::NAN);
    };

    let alpha = (1.0 - confidence_level).clamp(0.0, 1.0);
    let mut at = |q: f64| type7_unsorted(&mut draws, q).unwrap_or(f64::NAN);
    (at(alpha / 2.0), at(1.0 - alpha / 2.0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::usize_to_f64;
    use epistat_rng::Stream;
    use epistat_stats::quantile::type7;

    fn multiplier_bootstrap_ci_sorted_reference(
        estimate: f64,
        influence_function: &[f64],
        confidence_level: f64,
        bootstrap: BootstrapConfig,
    ) -> (f64, f64) {
        let n_f = usize_to_f64(influence_function.len());
        let mut draws = Vec::with_capacity(bootstrap.reps);

        for replicate in 0..bootstrap.reps as u64 {
            let mut stream = epistat_rng::Stream::seeded(epistat_rng::replicate_seed(
                epistat_core::Seed(bootstrap.seed),
                replicate,
            ));
            let perturbation = epistat_rng::rademacher_sum(influence_function, &mut stream);
            draws.push(estimate + perturbation / n_f);
        }
        draws.sort_by(f64::total_cmp);

        let alpha = (1.0 - confidence_level).clamp(0.0, 1.0);
        let lower = type7(&draws, alpha / 2.0).unwrap();
        let upper = type7(&draws, 1.0 - alpha / 2.0).unwrap();
        (lower, upper)
    }

    fn rademacher_perturbation_scalar(influence_function: &[f64], rng: &mut Stream) -> f64 {
        use rand::RngExt;

        influence_function.iter().fold(0.0, |acc, value| {
            let sign = if rng.random_bool(0.5) { 1.0 } else { -1.0 };
            acc + sign * value
        })
    }

    use epistat_kernels::math;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn standard_error_is_invariant_to_permutation(mut values in prop::collection::vec(-100.0..100.0f64, 2..100)) {
            let se1 = standard_error_from_influence(&values);
            values.reverse();
            let se2 = standard_error_from_influence(&values);
            prop_assert!((se1 - se2).abs() < 1e-12);
        }
    }

    #[test]
    fn z_score_matches_known_95_percent_value() {
        let z = z_score_for_confidence(0.95);
        assert!((z - 1.959_963_984_540_05).abs() < 1e-8);
    }

    #[test]
    fn confidence_validation_rejects_bounds() {
        assert!(!validate_confidence_level(0.0));
        assert!(!validate_confidence_level(1.0));
        assert!(validate_confidence_level(0.95));
    }

    #[test]
    fn bootstrap_is_reproducible() {
        let influence = [1.0, -1.0, 2.0, -2.0];
        let bootstrap = BootstrapConfig {
            reps: 200,
            seed: 42,
        };
        let ci_a = multiplier_bootstrap_ci(1.0, &influence, 0.95, bootstrap);
        let ci_b = multiplier_bootstrap_ci(1.0, &influence, 0.95, bootstrap);
        assert_eq!(ci_a, ci_b);
    }

    #[test]
    fn multiplier_bootstrap_ci_matches_sorted_reference() {
        let influence = (0..257usize)
            .map(|index| {
                let index_f = usize_to_f64(index);
                0.4f64 * math::cos(0.13 * index_f) + math::sin(0.07 * index_f)
            })
            .collect::<Vec<_>>();
        for bootstrap in [
            BootstrapConfig { reps: 19, seed: 11 },
            BootstrapConfig {
                reps: 200,
                seed: 42,
            },
            BootstrapConfig {
                reps: 999,
                seed: 17_431,
            },
        ] {
            let expected =
                multiplier_bootstrap_ci_sorted_reference(0.7, &influence, 0.95, bootstrap);
            let actual = multiplier_bootstrap_ci(0.7, &influence, 0.95, bootstrap);
            assert_eq!(actual.0.to_bits(), expected.0.to_bits());
            assert_eq!(actual.1.to_bits(), expected.1.to_bits());
        }
    }

    #[test]
    fn multiplier_bootstrap_ci_does_not_depend_on_threads() {
        let influence = (0..5_000usize)
            .map(|index| usize_to_f64(index % 13) - 6.0)
            .collect::<Vec<_>>();
        let bootstrap = BootstrapConfig { reps: 300, seed: 5 };
        let on = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| multiplier_bootstrap_ci(0.2, &influence, 0.95, bootstrap))
        };
        let one = on(1);
        let four = on(4);
        assert_eq!(one.0.to_bits(), four.0.to_bits());
        assert_eq!(one.1.to_bits(), four.1.to_bits());
    }

    #[test]
    fn influence_standard_error_matches_reference() {
        let influence = [2.0, -1.0, 0.0, 1.0];
        let se = standard_error_from_influence(&influence);
        assert!((se - 0.559_016_994_374_947_5).abs() < 1e-12);
        // One unit carries no information about the variance.
        assert!(standard_error_from_influence(&[1.0]).is_nan());
    }

    #[test]
    fn bitpacked_signs_are_statistically_equivalent_to_scalar_signs() {
        let influence = (0..251usize)
            .map(|index| {
                let index_f = usize_to_f64(index);
                0.3f64 * math::cos(0.07 * index_f) + math::sin(0.11 * index_f)
            })
            .collect::<Vec<_>>();
        let reps = 20_000usize;
        let seed_scalar = 1_337u64;
        let seed_bitpacked = 7_331u64;

        let mut scalar_rng = Stream::seeded(epistat_core::Seed(seed_scalar));
        let scalar_draws = (0..reps)
            .map(|_| rademacher_perturbation_scalar(&influence, &mut scalar_rng))
            .collect::<Vec<_>>();
        let mut bitpacked_stream = epistat_rng::Stream::seeded(epistat_core::Seed(seed_bitpacked));
        let bitpacked_draws = (0..reps)
            .map(|_| epistat_rng::rademacher_sum(&influence, &mut bitpacked_stream))
            .collect::<Vec<_>>();

        let mean = |draws: &[f64]| draws.iter().sum::<f64>() / usize_to_f64(draws.len());
        let variance = |draws: &[f64], mean_val: f64| {
            draws
                .iter()
                .map(|value| {
                    let centered = *value - mean_val;
                    centered * centered
                })
                .sum::<f64>()
                / usize_to_f64(draws.len())
        };

        let scalar_mean = mean(&scalar_draws);
        let bitpacked_mean = mean(&bitpacked_draws);
        let scalar_var = variance(&scalar_draws, scalar_mean);
        let bitpacked_var = variance(&bitpacked_draws, bitpacked_mean);

        let mut scalar_sorted = scalar_draws;
        scalar_sorted.sort_by(f64::total_cmp);
        let mut bitpacked_sorted = bitpacked_draws;
        bitpacked_sorted.sort_by(f64::total_cmp);
        let scalar_q05 = type7(&scalar_sorted, 0.05).unwrap();
        let scalar_q50 = type7(&scalar_sorted, 0.50).unwrap();
        let scalar_q95 = type7(&scalar_sorted, 0.95).unwrap();
        let bitpacked_q05 = type7(&bitpacked_sorted, 0.05).unwrap();
        let bitpacked_q50 = type7(&bitpacked_sorted, 0.50).unwrap();
        let bitpacked_q95 = type7(&bitpacked_sorted, 0.95).unwrap();
        let quantile_tolerance = 0.1 * scalar_var.sqrt().max(1.0);

        let mean_diff = (scalar_mean - bitpacked_mean).abs();
        let mean_se = (scalar_var / usize_to_f64(reps) + bitpacked_var / usize_to_f64(reps)).sqrt();
        assert!(
            mean_diff <= 5.0f64 * mean_se + 0.05,
            "mean mismatch: scalar={scalar_mean}, bitpacked={bitpacked_mean}, se={mean_se}"
        );
        assert!(
            (scalar_var - bitpacked_var).abs() / scalar_var.max(1e-12) <= 0.08,
            "variance mismatch: scalar={scalar_var}, bitpacked={bitpacked_var}"
        );
        assert!(
            (scalar_q05 - bitpacked_q05).abs() <= quantile_tolerance,
            "q05 mismatch: scalar={scalar_q05}, bitpacked={bitpacked_q05}"
        );
        assert!(
            (scalar_q50 - bitpacked_q50).abs() <= quantile_tolerance,
            "q50 mismatch: scalar={scalar_q50}, bitpacked={bitpacked_q50}"
        );
        assert!(
            (scalar_q95 - bitpacked_q95).abs() <= quantile_tolerance,
            "q95 mismatch: scalar={scalar_q95}, bitpacked={bitpacked_q95}"
        );
    }
}
