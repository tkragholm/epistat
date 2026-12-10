//! MCMC and posterior predictive diagnostics for MTP.

use epistat_core::InputError;

use crate::Error;
use crate::data::LongitudinalData;
use crate::utils::{
    CalibrationBinSummary, EffectIntervalSummary, calibration_bins_summary, dot_row,
    summarize_draws_in_place, usize_to_f64,
};

use super::likelihood::logistic_stable;

use super::posterior::MtpPosteriorSamples;
use super::types::{MtpConvergenceSummary, validate_chain_count, validate_draw_dimensions};
use epistat_kernels::math;

/// Lag-$k$ autocorrelation for a scalar chain, `None` when the lag is not shorter than
/// the chain or the chain is constant.
#[must_use]
pub fn autocorrelation(series: &[f64], lag: usize) -> Option<f64> {
    epistat_stats::mcmc::autocorrelation(series, lag)
}

/// Heuristic effective sample size using positive autocorrelation truncation. `None`
/// for a chain of fewer than two draws and for a constant chain, which carries no
/// information about mixing.
///
/// The check for equal draws is exact. The variance test inside epistat does not catch
/// a constant chain whose mean rounds away from the draws, such as three copies of 0.1.
#[must_use]
#[expect(
    clippy::float_cmp,
    reason = "a chain is constant when its draws are exactly equal"
)]
pub fn effective_sample_size(series: &[f64]) -> Option<f64> {
    let first = *series.first()?;
    if series.len() < 2 || series.iter().all(|&value| value == first) {
        return None;
    }
    epistat_stats::mcmc::effective_sample_size(series)
}

/// Summarize split-R-hat convergence diagnostics across posterior chains.
///
/// This implementation:
/// - requires at least two chains,
/// - truncates all chains to the same minimum even draw count,
/// - computes split-R-hat for all scalar parameters in $\alpha$, $\beta$, $\kappa$ and $\omega^2$.
///
/// # Errors
///
/// Returns `Error` if chain counts/draw lengths are insufficient or dimensions mismatch.
pub fn convergence(chains: &[MtpPosteriorSamples]) -> Result<MtpConvergenceSummary, Error> {
    summarize_multi_chain_convergence_tracking(chains, true)
}

/// [`convergence`] with a choice of whether $\kappa$ is a sampled
/// parameter. A fixed $\kappa$ (the log-normal positive part) is left out of the maximum
/// and reported as `None`, since it is not a draw that could fail to converge.
///
/// # Errors
///
/// Returns `Error` if chain counts/draw lengths are insufficient or dimensions mismatch.
pub(crate) fn summarize_multi_chain_convergence_tracking(
    chains: &[MtpPosteriorSamples],
    track_kappa: bool,
) -> Result<MtpConvergenceSummary, Error> {
    validate_chain_count(chains.len(), 2)?;

    let min_draws = chains
        .iter()
        .map(MtpPosteriorSamples::len)
        .min()
        .unwrap_or(0);
    let draws_per_chain_used = min_draws - (min_draws % 2);
    if draws_per_chain_used < 4 {
        return Err(Error::TooFewDraws {
            minimum: 4,
            found: draws_per_chain_used,
        });
    }

    let first_draw =
        chains
            .first()
            .and_then(|chain| chain.draws.first())
            .ok_or(Error::TooFewDraws {
                minimum: 4,
                found: 0,
            })?;
    let alpha_len = first_draw.alpha.len();
    let beta_len = first_draw.beta.len();

    for chain in chains {
        if chain.len() < draws_per_chain_used {
            return Err(Error::TooFewDraws {
                minimum: draws_per_chain_used,
                found: chain.len(),
            });
        }
        for draw in chain.draws.iter().take(draws_per_chain_used) {
            validate_draw_dimensions(alpha_len, beta_len, draw.alpha.len(), draw.beta.len())
                .map_err(|_| Error::Invalid {
                    what: "the chains' draws have different dimensions",
                })?;
        }
    }

    let alpha_split_rhat = (0..alpha_len)
        .map(|index| split_rhat_from_chains(chains, draws_per_chain_used, |draw| draw.alpha[index]))
        .collect::<Result<Vec<_>, _>>()?;
    let beta_split_rhat = (0..beta_len)
        .map(|index| split_rhat_from_chains(chains, draws_per_chain_used, |draw| draw.beta[index]))
        .collect::<Result<Vec<_>, _>>()?;
    let kappa_split_rhat = if track_kappa {
        split_rhat_from_chains(chains, draws_per_chain_used, |draw| draw.kappa)?
    } else {
        None
    };
    let omega_sq_split_rhat =
        split_rhat_from_chains(chains, draws_per_chain_used, |draw| draw.omega_sq)?;

    let max_split_rhat = alpha_split_rhat
        .iter()
        .chain(&beta_split_rhat)
        .chain(track_kappa.then_some(&kappa_split_rhat))
        .chain([&omega_sq_split_rhat])
        .copied()
        .try_fold(f64::NEG_INFINITY, |largest, rhat| {
            rhat.map(|value| largest.max(value))
        });

    Ok(MtpConvergenceSummary {
        chain_count: chains.len(),
        draws_per_chain_used,
        alpha_split_rhat,
        beta_split_rhat,
        kappa_split_rhat,
        omega_sq_split_rhat,
        max_split_rhat,
    })
}

/// Posterior predictive diagnostics summary.
#[non_exhaustive]
#[derive(Debug, Clone, Default)]
pub struct PosteriorPredictiveSummary {
    /// The share of zero outcomes.
    pub observed_zero_rate: f64,
    /// The mean outcome.
    pub observed_mean: f64,
    /// The posterior of the mean predicted probability of a zero.
    pub predicted_zero_rate: EffectIntervalSummary,
    /// The posterior of the mean predicted outcome.
    pub predicted_mean: EffectIntervalSummary,
    /// The posterior of the Brier score of the predicted probability of a positive outcome.
    pub brier_score: EffectIntervalSummary,
    /// Observed against predicted rates of a positive outcome, by bins of the posterior-mean probability.
    pub calibration_bins: Vec<CalibrationBinSummary>,
}

/// Compute posterior predictive diagnostics from retained draws.
///
/// Diagnostics include:
/// - posterior interval for average zero-rate,
/// - posterior interval for average mean outcome,
/// - posterior interval for Brier score of positive-probability predictions,
/// - calibration bins comparing posterior-mean predicted probability against observed rates.
///
/// In each draw, at random effects of zero, over the $n$ rows with
/// $p_i = \operatorname{expit}(x_i^\top \alpha)$ and $\nu_i = \exp(v_i^\top \beta)$, the
/// three quantities are
///
/// $$
/// \frac{1}{n} \sum_i (1 - p_i), \qquad \frac{1}{n} \sum_i \nu_i, \qquad \frac{1}{n} \sum_i \left( p_i - \mathbf{1}(y_i > 0) \right)^2.
/// $$
///
/// # Errors
///
/// Returns `Error` if inputs/draws are invalid.
pub fn posterior_predictive_summary(
    samples: &MtpPosteriorSamples,
    data: &LongitudinalData<'_>,
    calibration_bins: usize,
) -> Result<PosteriorPredictiveSummary, Error> {
    if samples.is_empty() {
        return Err(Error::Input(InputError::Empty {
            what: "posterior draws",
        }));
    }
    if calibration_bins == 0 {
        return Err(crate::error::domain("calibration bins", 0.0, "at least 1"));
    }
    let owned = data.to_owned_input();
    let input = &owned;

    let alpha_len = samples.draws.first().map_or(0, |draw| draw.alpha.len());
    let beta_len = samples.draws.first().map_or(0, |draw| draw.beta.len());

    if input.x_binary.ncols() != alpha_len {
        return Err(Error::Input(InputError::Length {
            what: "coefficients",
            expected: input.x_binary.ncols(),
            found: alpha_len,
        }));
    }
    if input.x_mean.ncols() != beta_len {
        return Err(Error::Input(InputError::Length {
            what: "coefficients",
            expected: input.x_mean.ncols(),
            found: beta_len,
        }));
    }

    let nrows = input.outcome.nrows();
    let mut predicted_probability_sum = vec![0.0; nrows];
    let mut predicted_zero_rate_draws: Vec<f64> = Vec::with_capacity(samples.len());
    let mut predicted_mean_draws: Vec<f64> = Vec::with_capacity(samples.len());
    let mut brier_draws: Vec<f64> = Vec::with_capacity(samples.len());

    for draw in &samples.draws {
        validate_draw_dimensions(alpha_len, beta_len, draw.alpha.len(), draw.beta.len())?;

        let mut zero_sum = 0.0;
        let mut mean_sum = 0.0;
        let mut brier_sum = 0.0;

        for (row, probability_sum) in predicted_probability_sum.iter_mut().enumerate() {
            let p_positive = logistic_stable(dot_row(&input.x_binary, row, &draw.alpha));
            // MTP beta parameterizes the marginal mean directly.
            let expected = math::exp(dot_row(&input.x_mean, row, &draw.beta));
            let observed_positive = if input.outcome[(row, 0)] > 0.0 {
                1.0
            } else {
                0.0
            };

            *probability_sum += p_positive;
            zero_sum += 1.0 - p_positive;
            mean_sum += expected;
            brier_sum += (p_positive - observed_positive) * (p_positive - observed_positive);
        }

        predicted_zero_rate_draws.push(zero_sum / usize_to_f64(nrows));
        predicted_mean_draws.push(mean_sum / usize_to_f64(nrows));
        brier_draws.push(brier_sum / usize_to_f64(nrows));
    }

    let observed_zero_count = (0..nrows)
        .filter(|&row| input.outcome[(row, 0)] <= 0.0)
        .count();
    let observed_zero_rate = usize_to_f64(observed_zero_count) / usize_to_f64(nrows);
    let observed_mean =
        (0..nrows).map(|row| input.outcome[(row, 0)]).sum::<f64>() / usize_to_f64(nrows);

    let predicted_probability_mean = predicted_probability_sum
        .into_iter()
        .map(|value| value / usize_to_f64(samples.len()))
        .collect::<Vec<_>>();

    Ok(PosteriorPredictiveSummary {
        observed_zero_rate,
        observed_mean,
        predicted_zero_rate: summarize_draws_in_place(&mut predicted_zero_rate_draws),
        predicted_mean: summarize_draws_in_place(&mut predicted_mean_draws),
        brier_score: summarize_draws_in_place(&mut brier_draws),
        calibration_bins: calibration_bins_summary(
            &predicted_probability_mean,
            input,
            calibration_bins,
        ),
    })
}

fn split_rhat_from_chains<F>(
    chains: &[MtpPosteriorSamples],
    draws_per_chain_used: usize,
    extractor: F,
) -> Result<Option<f64>, Error>
where
    F: Fn(&super::posterior::MtpPosteriorDraw) -> f64,
{
    if chains.len() < 2 || draws_per_chain_used < 4 || !draws_per_chain_used.is_multiple_of(2) {
        return Err(Error::TooFewDraws {
            minimum: 4,
            found: draws_per_chain_used,
        });
    }

    let values: Vec<Vec<f64>> = chains
        .iter()
        .map(|chain| {
            chain
                .draws
                .iter()
                .take(draws_per_chain_used)
                .map(&extractor)
                .collect()
        })
        .collect();
    let slices: Vec<&[f64]> = values.iter().map(Vec::as_slice).collect();
    // Half-chains without variance leave the statistic undefined.
    Ok(epistat_stats::mcmc::split_rhat(&slices))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mtp::posterior::MtpPosteriorDraw;
    use epistat_linalg::Mat;

    #[test]
    fn autocorrelation_is_undefined_for_invalid_lag_and_constant_chain() {
        let values = [1.0, 2.0, 3.0];
        assert!(autocorrelation(&values, 3).is_none());
        assert!(autocorrelation(&[2.0; 8], 1).is_none());
        assert!(autocorrelation(&values, 1).is_some());
    }

    #[test]
    fn effective_sample_size_is_undefined_for_constant_chain() {
        assert!(effective_sample_size(&[0.5; 20]).is_none());
        assert!(effective_sample_size(&[0.5]).is_none());
        assert!(effective_sample_size(&[]).is_none());
    }

    #[test]
    fn ess_bounded_by_chain_length() {
        let values = [1.0, 1.5, 2.0, 2.5, 3.0];
        let ess = effective_sample_size(&values).expect("varying chain has an ess");
        assert!(ess <= 5.0);
        assert!(ess > 0.0);
    }

    fn chain_from_alphas(alphas: &[f64]) -> MtpPosteriorSamples {
        MtpPosteriorSamples {
            draws: alphas
                .iter()
                .map(|&a| MtpPosteriorDraw {
                    alpha: vec![a],
                    beta: vec![0.0],
                    kappa: 0.1,
                    omega_sq: 1.0,
                })
                .collect(),
        }
    }

    #[test]
    fn split_rhat_is_one_for_identical_chains() {
        let chain = chain_from_alphas(&[0.0, 1.0, 0.0, 1.0]);
        let summary =
            convergence(&[chain.clone(), chain]).expect("two valid chains should summarize");
        assert_eq!(summary.alpha_split_rhat.len(), 1);
        assert!((summary.alpha_split_rhat[0].expect("alpha varies") - 1.0).abs() < 1.0e-9);
        // beta is constant at 0 and kappa at 0.1 in these chains, so their R-hat is
        // undefined and the maximum is too.
        assert!(summary.beta_split_rhat[0].is_none());
        assert!(summary.kappa_split_rhat.is_none());
        assert!(summary.max_split_rhat.is_none());
    }

    #[test]
    fn split_rhat_is_finite_and_at_least_one_with_between_chain_variation() {
        let chain_a = chain_from_alphas(&[0.0, 1.0, 0.0, 1.0]);
        let chain_b = chain_from_alphas(&[5.0, 6.0, 5.0, 6.0]);
        let summary = convergence(&[chain_a, chain_b]).expect("two valid chains should summarize");
        let rhat = summary.alpha_split_rhat[0].expect("alpha varies");
        assert!(rhat.is_finite());
        assert!(rhat >= 1.0);
        // Means differ sharply between chains, so R-hat must exceed 1.
        assert!(rhat > 1.0);
    }

    #[test]
    fn ppc_requires_draws() {
        let x = Mat::from_fn(2, 1, |_i, _| 1.0);
        let input =
            LongitudinalData::builder(&[1.0, 1.0], x.as_ref(), x.as_ref(), &[1, 1], &[0.0, 1.0])
                .build()
                .expect("data");

        let result = posterior_predictive_summary(&MtpPosteriorSamples::default(), &input, 10);
        assert!(matches!(
            result,
            Err(Error::Input(InputError::Empty {
                what: "posterior draws",
            }))
        ));
    }

    #[test]
    fn ppc_returns_calibration_bins() {
        let x = Mat::from_fn(
            4,
            2,
            |row, col| {
                if col == 0 { 1.0 } else { usize_to_f64(row) }
            },
        );
        let y = [0.0, 2.0, 0.0, 2.0];
        let input = LongitudinalData::builder(
            &y,
            x.as_ref(),
            x.as_ref(),
            &[1, 1, 2, 2],
            &[0.0, 1.0, 0.0, 1.0],
        )
        .build()
        .expect("data");

        let samples = MtpPosteriorSamples {
            draws: vec![
                MtpPosteriorDraw {
                    alpha: vec![0.0, 0.2],
                    beta: vec![0.1, 0.05],
                    kappa: 0.0,
                    omega_sq: 1.0,
                },
                MtpPosteriorDraw {
                    alpha: vec![0.0, 0.1],
                    beta: vec![0.2, 0.03],
                    kappa: 0.1,
                    omega_sq: 1.2,
                },
            ],
        };

        let summary =
            posterior_predictive_summary(&samples, &input, 5).expect("ppc summary should run");
        assert_eq!(summary.calibration_bins.len(), 5);
        let total_count: usize = summary.calibration_bins.iter().map(|bin| bin.count).sum();
        assert_eq!(total_count, input.n_rows());
        assert!(summary.predicted_mean.mean.unwrap().is_finite());
        assert!(summary.brier_score.mean.unwrap() >= 0.0);
    }

    #[test]
    fn convergence_requires_two_chains() {
        let chains = vec![MtpPosteriorSamples {
            draws: vec![
                MtpPosteriorDraw {
                    alpha: vec![0.1],
                    beta: vec![0.2],
                    kappa: 0.0,
                    omega_sq: 1.0,
                };
                4
            ],
        }];
        let result = convergence(&chains);
        assert!(matches!(
            result,
            Err(Error::Input(InputError::Domain { what: "chains", .. }))
        ));
    }

    #[test]
    fn convergence_returns_split_rhat_summary() {
        let chain_a = MtpPosteriorSamples {
            draws: vec![
                MtpPosteriorDraw {
                    alpha: vec![0.0, 0.5],
                    beta: vec![1.0],
                    kappa: 0.1,
                    omega_sq: 1.0,
                },
                MtpPosteriorDraw {
                    alpha: vec![0.1, 0.6],
                    beta: vec![1.1],
                    kappa: 0.2,
                    omega_sq: 1.1,
                },
                MtpPosteriorDraw {
                    alpha: vec![0.2, 0.7],
                    beta: vec![1.2],
                    kappa: 0.3,
                    omega_sq: 1.2,
                },
                MtpPosteriorDraw {
                    alpha: vec![0.3, 0.8],
                    beta: vec![1.3],
                    kappa: 0.4,
                    omega_sq: 1.3,
                },
            ],
        };
        let chain_b = MtpPosteriorSamples {
            draws: vec![
                MtpPosteriorDraw {
                    alpha: vec![0.05, 0.45],
                    beta: vec![1.05],
                    kappa: 0.15,
                    omega_sq: 1.05,
                },
                MtpPosteriorDraw {
                    alpha: vec![0.15, 0.55],
                    beta: vec![1.15],
                    kappa: 0.25,
                    omega_sq: 1.15,
                },
                MtpPosteriorDraw {
                    alpha: vec![0.25, 0.65],
                    beta: vec![1.25],
                    kappa: 0.35,
                    omega_sq: 1.25,
                },
                MtpPosteriorDraw {
                    alpha: vec![0.35, 0.75],
                    beta: vec![1.35],
                    kappa: 0.45,
                    omega_sq: 1.35,
                },
            ],
        };

        let summary = convergence(&[chain_a, chain_b]).expect("summary should work");
        assert_eq!(summary.chain_count, 2);
        assert_eq!(summary.draws_per_chain_used, 4);
        assert_eq!(summary.alpha_split_rhat.len(), 2);
        assert_eq!(summary.beta_split_rhat.len(), 1);
        assert!(summary.max_split_rhat.is_some());
        assert!(summary.is_converged(10.0));
    }

    #[test]
    fn stuck_sampler_is_not_reported_as_converged() {
        // Two chains that never move, as a sampler that accepts no proposal produces.
        let stuck = MtpPosteriorSamples {
            draws: vec![
                MtpPosteriorDraw {
                    alpha: vec![0.3],
                    beta: vec![1.0],
                    kappa: 0.1,
                    omega_sq: 1.0,
                };
                8
            ],
        };
        let summary =
            convergence(&[stuck.clone(), stuck]).expect("constant chains still summarize");
        assert!(summary.alpha_split_rhat[0].is_none());
        assert!(summary.beta_split_rhat[0].is_none());
        assert!(summary.kappa_split_rhat.is_none());
        assert!(summary.omega_sq_split_rhat.is_none());
        assert!(summary.max_split_rhat.is_none());
        assert!(!summary.is_converged(1.05));
    }
}
