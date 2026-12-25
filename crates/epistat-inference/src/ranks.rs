//! Confidence sets for the ranks of several estimates, and their empirical
//! Bayes shrinkage, from bootstrap replicates.
//!
//! Ordering groups by their point estimates presents a ranking the data may
//! not support. A rank confidence set says which ranks a group can hold with
//! a given confidence \[1\]. [`rank_sets`] gives the simultaneous sets of all
//! groups from replicates drawn jointly, so that the groups' draws are
//! dependent as their estimates are.
//!
//! # Method
//!
//! With $K$ estimates $\hat\theta_i$ and $R$ replicates $\theta_{ir}^{\ast}$, rank 1 is the
//! lowest estimate and the rank of $i$ is $1 + \sum_j \mathbf{1}(\hat\theta_j \lt \hat\theta_i)$.
//! With $\Delta_{ijr}^{\ast} = \theta_{ir}^{\ast} - \theta_{jr}^{\ast}$ and
//! $\hat\Delta_{ij} = \hat\theta_i - \hat\theta_j$,
//!
//! $$
//! \begin{aligned}
//! s_{ij} &= \sqrt{\frac{1}{R - 1} \sum_{r=1}^{R} \bigl(\Delta_{ijr}^{\ast} - \bar\Delta_{ij}^{\ast}\bigr)^2}, \cr
//! M_r &= \max_{i \lt j, \thinspace s_{ij} > 0} \frac{\lvert \Delta_{ijr}^{\ast} - \hat\Delta_{ij} \rvert}{s_{ij}}, \cr
//! c &= M_{(m)}, \qquad m = \min\bigl(R - 1, \thinspace \lfloor (1 - \alpha) R \rfloor\bigr),
//! \end{aligned}
//! $$
//!
//! with $M_{(0)} \le \dots \le M_{(R-1)}$ the sorted $M_r$, counted from 0,
//! and $1 - \alpha$ the confidence of the level. $M_r$ is 0 when no pair varies.
//! The pair $(i, j)$ is separated when $\lvert \hat\Delta_{ij} \rvert > c \thinspace s_{ij}$, and the
//! set of the rank of $i$ runs from 1 plus the number of estimates separated
//! below $i$ to $K$ minus the number separated above it. All pairs are covered together with the
//! confidence of the level, so the sets hold jointly. A pair whose
//! difference does not vary over the replicates, $s_{ij} = 0$ or undefined,
//! enters neither the maximum nor the separation. A constant series has
//! standard deviation exactly 0, which a summed variance can miss by a
//! rounding error.
//!
//! [`empirical_bayes`] shrinks each estimate towards their mean,
//!
//! $$
//! \begin{aligned}
//! \hat\theta_i^{\mathrm{EB}} &= \bar\theta + (1 - B_i)(\hat\theta_i - \bar\theta), \qquad B_i = \frac{s_i^2}{s_i^2 + \tau^2}, \cr
//! \tau^2 &= \max\Bigl(0, \thinspace \frac{1}{K - 1} \sum_{i=1}^{K} (\hat\theta_i - \bar\theta)^2 - \frac{1}{K} \sum_{i=1}^{K} s_i^2\Bigr),
//! \end{aligned}
//! $$
//!
//! with $\bar\theta$ the mean of the estimates, $s_i$ the standard error of
//! $\hat\theta_i$, and the sample variance taken as 0 for one estimate. Where
//! $s_i^2 + \tau^2$ is 0 the estimate is kept.
//!
//! [`ranking`] gives both with each estimate's percentile interval, R's type 7
//! quantiles of its replicates, in one row per estimate.
//!
//! # Summation
//!
//! Means and variances are those of `epistat_stats::moments`, summed over its
//! fixed lanes, so the results have the same bits on every target.
//!
//! # References
//!
//! 1. Mogstad M, Romano JP, Shaikh AM, Wilhelm D. Inference for ranks with
//!    applications to mobility across neighbourhoods and academic achievement
//!    across countries. Rev Econ Stud. 2024;91(1):476-518.

use epistat_core::{InputError, Level};
use epistat_stats::moments::{Divisor, mean, variance};

use crate::Error;
use crate::bootstrap::Replicated;
use crate::interval::{Percentile, percentile};

/// The rank of one estimate and its confidence set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RankSet {
    /// One plus the number of estimates below this one.
    pub rank: usize,
    /// The lowest rank the estimate can hold.
    pub low: usize,
    /// The highest rank the estimate can hold.
    pub high: usize,
}

/// The rank sets of [`rank_sets`].
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct RankSets {
    /// The joint critical value $c$.
    pub critical: f64,
    /// One set per estimate, in the order given.
    pub sets: Vec<RankSet>,
    /// The standard deviation of each estimate's replicates, `None` with
    /// fewer than two replicates or a value that is not finite.
    pub standard_errors: Vec<Option<f64>>,
}

/// The simultaneous rank confidence sets of `estimates` from `draws`, where
/// `draws[i][r]` is replicate $r$ of estimate $i$. See the
/// [module](self).
///
/// # Errors
///
/// [`Error::Input`] for fewer than two estimates, fewer than three
/// replicates, draws that are not one series per estimate of one length,
/// or an estimate or draw that is not finite.
pub fn rank_sets(estimates: &[f64], draws: &[&[f64]], level: Level) -> Result<RankSets, Error> {
    let k = estimates.len();
    if k < 2 {
        return Err(InputError::Domain {
            what: "number of estimates",
            value: k as f64,
            domain: "[2, inf)",
            row: None,
        }
        .into());
    }
    if draws.len() != k {
        return Err(InputError::Length {
            what: "draws",
            expected: k,
            found: draws.len(),
        }
        .into());
    }
    let n = draws[0].len();
    if n < 3 {
        return Err(InputError::Domain {
            what: "number of replicates",
            value: n as f64,
            domain: "[3, inf)",
            row: None,
        }
        .into());
    }
    for series in draws {
        if series.len() != n {
            return Err(InputError::Length {
                what: "replicates",
                expected: n,
                found: series.len(),
            }
            .into());
        }
        epistat_core::check::finite("draws", series)?;
    }
    epistat_core::check::finite("estimates", estimates)?;

    let mut spread = vec![None; k * k];
    let mut maxima = vec![0.0_f64; n];
    let mut gaps = vec![0.0; n];
    for i in 0..k {
        for j in i + 1..k {
            for (r, gap) in gaps.iter_mut().enumerate() {
                *gap = draws[i][r] - draws[j][r];
            }
            let Some(sd) = standard_deviation(&gaps).filter(|sd| *sd > 0.0) else {
                continue;
            };
            spread[i * k + j] = Some(sd);
            spread[j * k + i] = Some(sd);
            let centre = estimates[i] - estimates[j];
            for (maximum, gap) in maxima.iter_mut().zip(&gaps) {
                *maximum = maximum.max((gap - centre).abs() / sd);
            }
        }
    }
    maxima.sort_unstable_by(f64::total_cmp);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "the product lies in [0, n]"
    )]
    let index = ((level.confidence_value() * n as f64) as usize).min(n - 1);
    let critical = maxima[index];

    let sets = (0..k)
        .map(|i| {
            let (mut below, mut above) = (0, 0);
            for j in (0..k).filter(|&j| j != i) {
                let Some(sd) = spread[i * k + j] else {
                    continue;
                };
                let gap = estimates[i] - estimates[j];
                if gap.abs() > critical * sd {
                    if gap > 0.0 {
                        below += 1;
                    } else {
                        above += 1;
                    }
                }
            }
            RankSet {
                rank: 1 + estimates.iter().filter(|&&e| e < estimates[i]).count(),
                low: 1 + below,
                high: k - above,
            }
        })
        .collect();
    let standard_errors = draws
        .iter()
        .map(|series| standard_deviation(series))
        .collect();
    Ok(RankSets {
        critical,
        sets,
        standard_errors,
    })
}

/// The sample standard deviation of `values`, exactly 0 for a constant
/// series, where a summed variance can be left a rounding error above it.
/// `None` for fewer than two values.
fn standard_deviation(values: &[f64]) -> Option<f64> {
    if values.len() > 1 && values.iter().all(|v| v.to_bits() == values[0].to_bits()) {
        return Some(0.0);
    }
    variance(values, Divisor::NMinusOne).map(f64::sqrt)
}

/// The empirical Bayes estimates of `estimates` with standard errors
/// `standard_errors`, shrunk towards their mean. See the [module](self).
///
/// `None` for no estimates, lengths that differ, or a value that is not
/// finite.
#[must_use]
pub fn empirical_bayes(estimates: &[f64], standard_errors: &[f64]) -> Option<Vec<f64>> {
    if estimates.len() != standard_errors.len() || standard_errors.iter().any(|s| !s.is_finite()) {
        return None;
    }
    let centre = mean(estimates)?;
    let spread = if estimates.len() > 1 {
        variance(estimates, Divisor::NMinusOne)?
    } else {
        0.0
    };
    let squares: Vec<f64> = standard_errors.iter().map(|s| s * s).collect();
    let noise = mean(&squares)?;
    let tau2 = (spread - noise).max(0.0);
    Some(
        estimates
            .iter()
            .zip(&squares)
            .map(|(estimate, square)| {
                let denominator = square + tau2;
                let factor = if denominator == 0.0 {
                    1.0
                } else {
                    tau2 / denominator
                };
                centre + factor * (estimate - centre)
            })
            .collect(),
    )
}

/// One estimate of [`ranking`] with its set, interval and shrunk value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ranked {
    /// The rank and its joint confidence set.
    pub set: RankSet,
    /// The percentile interval of the estimate's replicates, R's type 7
    /// quantiles.
    pub interval: (f64, f64),
    /// The empirical Bayes estimate, `None` when any estimate's replicate
    /// standard deviation is undefined.
    pub shrunk: Option<f64>,
}

/// [`rank_sets`] with each estimate's percentile interval at `level` and its
/// empirical Bayes estimate, the replicates' standard deviations serving as
/// the standard errors. Returns the critical value and one row per estimate,
/// in the order given.
///
/// # Errors
///
/// As [`rank_sets`].
pub fn ranking(
    estimates: &[f64],
    draws: &[&[f64]],
    level: Level,
) -> Result<(f64, Vec<Ranked>), Error> {
    let sets = rank_sets(estimates, draws, level)?;
    let deviations: Option<Vec<f64>> = sets.standard_errors.iter().copied().collect();
    let shrunk = deviations.and_then(|sd| empirical_bayes(estimates, &sd));
    let rows = draws
        .iter()
        .zip(&sets.sets)
        .enumerate()
        .map(|(i, (series, &set))| {
            let bounds = percentile(&mut series.to_vec(), level, Percentile::Type7)?;
            let interval = bounds.lower.zip(bounds.upper).ok_or(Error::NotFinite)?;
            Ok(Ranked {
                set,
                interval,
                shrunk: shrunk.as_ref().map(|values| values[i]),
            })
        })
        .collect::<Result<_, Error>>()?;
    Ok((sets.critical, rows))
}

/// The ranks of those of several bootstrapped estimates that can be ranked,
/// from [`rank_replicated`].
#[derive(Clone, Debug, PartialEq)]
pub struct Ranking {
    /// The critical value of the joint sets.
    pub critical: f64,
    /// The place of each ranked estimate among those given, with its row.
    pub rows: Vec<(usize, Ranked)>,
}

/// [`ranking`] of the `estimates` with a point and a draw in every replicate.
/// The others have no rank and are left out. `None` when fewer than two can be
/// ranked or there are fewer than `min_draws` replicates.
///
/// The estimates must come from one bootstrap, so that a draw of each belongs
/// to the same replicate.
///
/// # Errors
///
/// As [`rank_sets`].
pub fn rank_replicated(
    estimates: &[&Replicated],
    level: Level,
    min_draws: usize,
) -> Result<Option<Ranking>, Error> {
    let mut places = Vec::new();
    let mut points = Vec::new();
    let mut draws: Vec<Vec<f64>> = Vec::new();
    for (place, estimate) in estimates.iter().enumerate() {
        let complete: Option<Vec<f64>> = estimate.draws().iter().copied().collect();
        if let Some((point, series)) = estimate.point().zip(complete)
            && series.len() >= min_draws.max(1)
        {
            places.push(place);
            points.push(point);
            draws.push(series);
        }
    }
    if places.len() < 2 {
        return Ok(None);
    }
    let series: Vec<&[f64]> = draws.iter().map(Vec::as_slice).collect();
    let (critical, rows) = ranking(&points, &series, level)?;
    Ok(Some(Ranking {
        critical,
        rows: places.into_iter().zip(rows).collect(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Draws of $k$ groups around `centres`, with noise of size `noise`, from
    /// a fixed sequence so that the test needs no generator.
    fn draws(centres: &[f64], noise: f64, n: usize) -> Vec<Vec<f64>> {
        centres
            .iter()
            .enumerate()
            .map(|(g, c)| {
                (0..n)
                    .map(|r| {
                        let u = ((r * 7919 + g * 104_729) % 1000) as f64 / 1000.0 - 0.5;
                        c + noise * u
                    })
                    .collect()
            })
            .collect()
    }

    #[test]
    fn groups_far_apart_have_their_own_ranks() {
        let centres = [3.0, 1.0, 2.0];
        let d = draws(&centres, 0.1, 200);
        let refs: Vec<&[f64]> = d.iter().map(Vec::as_slice).collect();
        let got = rank_sets(&centres, &refs, Level::P95).unwrap();
        let ranks: Vec<(usize, usize, usize)> =
            got.sets.iter().map(|s| (s.rank, s.low, s.high)).collect();
        assert_eq!(ranks, vec![(3, 3, 3), (1, 1, 1), (2, 2, 2)]);
    }

    #[test]
    fn an_estimate_without_every_draw_is_not_ranked() {
        let d = draws(&[3.0, 1.0, 2.0], 0.1, 50);
        let whole: Vec<Replicated> = [3.0, 1.0, 2.0]
            .iter()
            .zip(&d)
            .map(|(&point, series)| Replicated::with_draws(Some(point), series))
            .collect();
        let mut short = whole[1].draws().to_vec();
        short[4] = None;
        let short = Replicated::new(Some(1.0), short);
        let ranked = |estimates: [&Replicated; 3], min| {
            rank_replicated(&estimates, Level::P95, min).unwrap()
        };
        let got = ranked([&whole[0], &short, &whole[2]], 3).unwrap();
        let refs = [d[0].as_slice(), d[2].as_slice()];
        let (critical, rows) = ranking(&[3.0, 2.0], &refs, Level::P95).unwrap();
        assert_eq!(got.critical, critical);
        assert_eq!(got.rows, vec![(0, rows[0]), (2, rows[1])]);
        assert_eq!(ranked([&whole[0], &short, &short], 3), None);
        assert_eq!(ranked([&whole[0], &whole[1], &whole[2]], 51), None);
    }

    #[test]
    fn groups_within_the_noise_can_hold_every_rank() {
        let centres = [1.00, 1.01, 0.99];
        let d = draws(&centres, 5.0, 200);
        let refs: Vec<&[f64]> = d.iter().map(Vec::as_slice).collect();
        let got = rank_sets(&centres, &refs, Level::P95).unwrap();
        assert!(got.sets.iter().all(|s| s.low == 1 && s.high == 3));
    }

    /// A pair whose difference never varies is left out: here every group
    /// moves together, so no pair is separated and every set is full.
    #[test]
    fn pairs_without_spread_are_left_out() {
        let centres = [1.0, 2.0];
        let common: Vec<f64> = (0..10).map(f64::from).collect();
        let d = [
            common.iter().map(|c| c + 1.0).collect::<Vec<_>>(),
            common.iter().map(|c| c + 2.0).collect(),
        ];
        let refs: Vec<&[f64]> = d.iter().map(Vec::as_slice).collect();
        let got = rank_sets(&centres, &refs, Level::P95).unwrap();
        assert_eq!(got.critical, 0.0);
        assert!(got.sets.iter().all(|s| s.low == 1 && s.high == 2));
    }

    /// 0.1 summed fifty times is not 5 in floating point, so a summed
    /// variance of a constant series can come out a rounding error above 0.
    #[test]
    fn a_constant_series_has_no_spread() {
        let constant = vec![0.1; 50];
        let varying: Vec<f64> = (0..50).map(f64::from).collect();
        let got = rank_sets(&[0.1, 3.0], &[&constant, &varying], Level::P95).unwrap();
        assert_eq!(got.standard_errors[0], Some(0.0));
        // Kept, as mean + 1 (estimate - mean), rather than pulled to the mean.
        let shrunk = empirical_bayes(&[0.1, 3.0], &[0.0, 100.0]).unwrap();
        assert!((shrunk[0] - 0.1).abs() < 1e-15);
        assert_eq!(shrunk[1], 1.55);
    }

    #[test]
    fn bad_input_is_an_error() {
        let one = [[0.0; 5]];
        let refs: Vec<&[f64]> = one.iter().map(<[f64; 5]>::as_slice).collect();
        assert!(rank_sets(&[1.0], &refs, Level::P95).is_err());
        let two = [vec![0.0; 5], vec![0.0; 4]];
        let refs: Vec<&[f64]> = two.iter().map(Vec::as_slice).collect();
        assert!(rank_sets(&[1.0, 2.0], &refs, Level::P95).is_err());
    }

    #[test]
    fn shrinkage_pulls_noisy_estimates_further() {
        let estimates = [0.0, 2.0, 4.0, 10.0];
        let got = empirical_bayes(&estimates, &[1.0, 1.0, 1.0, 3.0]).unwrap();
        // mean 4, var = 56 / 3, mean s^2 = 3, tau^2 = 56/3 - 3.
        let tau2 = 56.0 / 3.0 - 3.0;
        assert_eq!(got[0], 4.0 + tau2 / (1.0 + tau2) * (0.0 - 4.0));
        assert_eq!(got[3], 4.0 + tau2 / (9.0 + tau2) * (10.0 - 4.0));
        // No spread beyond the noise: every estimate goes to the mean.
        let flat = empirical_bayes(&[1.0, 2.0], &[5.0, 5.0]).unwrap();
        assert_eq!(flat, vec![1.5, 1.5]);
        assert_eq!(empirical_bayes(&[1.0], &[f64::NAN]), None);
        assert_eq!(empirical_bayes(&[1.0], &[0.0]).unwrap(), vec![1.0]);
    }

    #[test]
    fn the_ranking_joins_sets_intervals_and_shrinkage() {
        let a: Vec<f64> = (0..50).map(|r| 1.0 + f64::from(r % 7) / 10.0).collect();
        let b: Vec<f64> = (0..50).map(|r| 3.0 + f64::from(r % 5) / 10.0).collect();
        let c: Vec<f64> = (0..50).map(|r| 1.1 + f64::from(r % 3) / 10.0).collect();
        let estimates = [1.3, 3.2, 1.2];
        let draws: [&[f64]; 3] = [&a, &b, &c];
        let (critical, rows) = ranking(&estimates, &draws, Level::P95).unwrap();
        let sets = rank_sets(&estimates, &draws, Level::P95).unwrap();
        assert_eq!(critical.to_bits(), sets.critical.to_bits());
        let sd: Vec<f64> = sets.standard_errors.iter().map(|s| s.unwrap()).collect();
        let shrunk = empirical_bayes(&estimates, &sd).unwrap();
        for (i, row) in rows.iter().enumerate() {
            assert_eq!(row.set, sets.sets[i]);
            assert_eq!(row.shrunk, Some(shrunk[i]));
            let bounds = percentile(&mut draws[i].to_vec(), Level::P95, Percentile::Type7).unwrap();
            assert_eq!(Some(row.interval), bounds.lower.zip(bounds.upper));
        }
        assert_eq!(rows[1].set.rank, 3);
    }
}
