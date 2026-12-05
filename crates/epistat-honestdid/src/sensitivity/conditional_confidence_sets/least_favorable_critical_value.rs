//! Least-favorable critical values for `HonestDiD` conditional confidence sets.
//!
//! For ARP test inversion, the conditional critical value is approximated by
//! Monte Carlo draws from the least-favorable Gaussian process. This helper is
//! family-agnostic: it only depends on the ARP design matrix and covariance
//! surface, not on whether those came from `DeltaRM`, `DeltaSD`, or another
//! restriction class.
//!
//! The conditioning and least-favorable calibration logic follows the
//! conditional moment-inequality approach used by Rambachan and Roth's
//! `HonestDiD` implementation, which itself builds on the ARP framework:
//!
//! - Rambachan, A. and Roth, J. (2023). "A More Credible Approach to Parallel
//!   Trends". *Review of Economic Studies* 90(5), 2555-2591.
//! - Andrews, I., Roth, J., and Pakes, A. (2022). "Inference for Linear
//!   Conditional Moment Inequalities". *Econometrica* 90(5), 2345-2377.

use crate::sensitivity::EngineError;
use epistat_rng::{Stream, replicate_seed};
use rayon::prelude::*;

use super::super::linear_algebra::{cholesky_lower, lower_mat_vec_mul_into, lower_times_each};
use super::ConditionalMomentLpWorkspace;

/// Draw count above which the simulation splits across rayon.
///
/// The call sites ask for 1,000 draws, above this threshold. Nested inside an
/// outer parallel loop over functionals the split buys little, since rayon's
/// pool is already busy, but a caller assessing one functional would otherwise
/// leave every core but one idle for the whole simulation.
const LEAST_FAVORABLE_CV_PARALLEL_MIN_DRAWS: usize = 512;
const LEAST_FAVORABLE_CV_PARALLEL_MIN_DIM: usize = 16;
/// Fewest draws a rayon job takes. Without a floor, nested parallelism split a
/// thousand draws into about 128 jobs, each paying for its own workspace.
const LEAST_FAVORABLE_CV_MIN_DRAWS_PER_JOB: usize = 32;

/// Compute the least-favorable critical value for an ARP design.
///
/// There is no process-wide memo. Every analysis slice carries its own
/// covariance, so a key would only be reached again inside the slice that made
/// it, and a memo that nothing evicts grows with every slice: on a register
/// event study's shape it answered about one call in ten and kept 15 MB per
/// slice.
///
/// The 9.7% is real and is now paid. It is the cheaper side of the trade: the
/// key was two boxed bit-vectors built and hashed on every call including the
/// 90% that missed, and the free-column rewrite in
/// [`ConditionalMomentLpWorkspace`] took 2.5x off this simulation, which is
/// more than the memo ever returned.
///
/// # Errors
/// Returns an error if the covariance is not positive definite or too many
/// draws fail to solve.
pub(in crate::sensitivity) fn compute_least_favorable_cv(
    x_matrix: &[Vec<f64>],
    sigma: &[Vec<f64>],
    hybrid_kappa: f64,
    sims: usize,
    seed: u64,
) -> Result<f64, EngineError> {
    compute_least_favorable_cv_uncached(x_matrix, sigma, hybrid_kappa, sims, seed)
}

pub(in crate::sensitivity) fn compute_least_favorable_cv_uncached(
    x_matrix: &[Vec<f64>],
    sigma: &[Vec<f64>],
    hybrid_kappa: f64,
    sims: usize,
    seed: u64,
) -> Result<f64, EngineError> {
    let draws = simulation_draws(sigma, sims, seed)?;
    compute_least_favorable_cv_from_draws(x_matrix, sigma, hybrid_kappa, &draws)
}

/// Whether the draws split across rayon. The two arms seed their generators
/// differently, so this is part of what the draws are, not only how fast they
/// come.
const fn parallel_arm(sims: usize, dim: usize) -> bool {
    sims >= LEAST_FAVORABLE_CV_PARALLEL_MIN_DRAWS && dim >= LEAST_FAVORABLE_CV_PARALLEL_MIN_DIM
}

/// The `sims` draws of `-ξ`, `ξ ~ N(0, sigma)`, that the least-favorable
/// simulation solves against, laid out draw after draw.
///
/// They depend on the covariance alone, and twenty functionals of one branch
/// share the covariance, so a caller that computes them once and hands them to
/// [`compute_least_favorable_cv_from_draws`] for each functional gets the same
/// critical values for a twentieth of the generation. The parallel arm seeds a
/// generator per draw; the serial arm draws sequentially from one, as it always
/// has.
///
/// # Errors
/// Returns an error if the covariance is not positive definite.
pub(in crate::sensitivity) fn simulation_draws(
    sigma: &[Vec<f64>],
    sims: usize,
    seed: u64,
) -> Result<Vec<f64>, EngineError> {
    let chol = cholesky_lower(sigma)?;
    let dim = sigma.len();
    let mut draws = vec![0.0; sims * dim];
    if parallel_arm(sims, dim) {
        // Each draw seeds its own generator, so the draws can be made in any
        // order on any thread and come out the same.
        draws
            .par_chunks_exact_mut(dim)
            .with_min_len(LEAST_FAVORABLE_CV_MIN_DRAWS_PER_JOB)
            .enumerate()
            .for_each_init(
                || (vec![0.0; dim], vec![0.0; dim]),
                |(z, xi), (draw_idx, y)| {
                    let mut rng = Stream::seeded(replicate_seed(seed, draw_idx as u64));
                    rng.fill_normals(z);
                    lower_mat_vec_mul_into(&chol, z, xi);
                    y.iter_mut().zip(xi.iter()).for_each(|(y_value, xi_value)| {
                        *y_value = -*xi_value;
                    });
                },
            );
    } else {
        // One generator in draw order, then `L z` for all the draws at once.
        let mut rng = Stream::seeded(seed);
        for z in draws.chunks_exact_mut(dim) {
            rng.fill_normals(z);
        }
        lower_times_each(&chol, &mut draws);
        for value in &mut draws {
            *value = -*value;
        }
    }
    Ok(draws)
}

/// The least-favorable critical value from draws made by [`simulation_draws`].
///
/// # Errors
/// Returns an error if the draws do not tile the covariance's dimension, the
/// workspace cannot be built, or too many draws fail to solve.
pub(in crate::sensitivity) fn compute_least_favorable_cv_from_draws(
    x_matrix: &[Vec<f64>],
    sigma: &[Vec<f64>],
    hybrid_kappa: f64,
    draws: &[f64],
) -> Result<f64, EngineError> {
    let dim = sigma.len();
    if dim == 0 || !draws.len().is_multiple_of(dim) {
        return Err(EngineError::Internal(
            "least-favourable draws that do not tile their dimension",
        ));
    }
    let sims = draws.len() / dim;
    let draw_results = if parallel_arm(sims, dim) {
        // One workspace per rayon job, cloned from a template whose phase one
        // is already done. Rayon splits a thousand draws into well over a
        // hundred jobs under nested parallelism, so the job count is capped
        // too.
        let template = {
            let mut template = ConditionalMomentLpWorkspace::new(x_matrix, sigma);
            if let Ok(workspace) = template.as_mut() {
                workspace.prepare();
            }
            template
        };
        let make_workspace = || template.clone();
        draws
            .par_chunks_exact(dim)
            .with_min_len(LEAST_FAVORABLE_CV_MIN_DRAWS_PER_JOB)
            .map_init(make_workspace, |workspace_result, y| {
                if let Err(err) = workspace_result.as_ref() {
                    return Err(err.clone());
                }
                let workspace = workspace_result
                    .as_mut()
                    .expect("workspace result checked above");
                Ok(workspace.solve_eta_only(y).ok())
            })
            .collect::<Result<Vec<_>, EngineError>>()?
    } else {
        let mut workspace = ConditionalMomentLpWorkspace::new(x_matrix, sigma)?;
        draws
            .chunks_exact(dim)
            .map(|y| workspace.solve_eta_only(y).ok())
            .collect()
    };
    let mut etas = draw_results.into_iter().flatten().collect::<Vec<_>>();
    let min_successful = sims / 2;
    if etas.len() < min_successful {
        return Err(EngineError::CriticalValue(
            "least-favourable critical value",
        ));
    }
    let p = (1.0 - hybrid_kappa).clamp(0.0, 1.0);
    etas.sort_by(f64::total_cmp);
    epistat_stats::compat::rounded_rank(&etas, p).ok_or(EngineError::CriticalValue(
        "least-favourable critical value",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The serial arm one draw at a time, each entry of `L z` a chain of
    /// `f64::mul_add` over the columns in order, below dimension 16.
    fn draw_by_draw(sigma: &[Vec<f64>], sims: usize, seed: u64) -> Vec<f64> {
        let chol = cholesky_lower(sigma).expect("positive definite");
        let dim = sigma.len();
        let mut draws = vec![0.0; sims * dim];
        let mut z = vec![0.0; dim];
        let mut rng = Stream::seeded(seed);
        for y in draws.chunks_exact_mut(dim) {
            rng.fill_normals(&mut z);
            for (row, y_value) in y.iter_mut().enumerate() {
                let mut sum = 0.0_f64;
                for (col, &z_value) in z.iter().enumerate().take(row + 1) {
                    sum = chol[(row, col)].mul_add(z_value, sum);
                }
                *y_value = -sum;
            }
        }
        draws
    }

    fn covariance(dim: usize) -> Vec<Vec<f64>> {
        (0..dim)
            .map(|i| {
                (0..dim)
                    .map(|j| {
                        let (a, b) = (i as f64, j as f64);
                        0.6_f64.powf((a - b).abs()) * (1.0 + 0.1 * a) * (1.0 + 0.1 * b)
                    })
                    .collect()
            })
            .collect()
    }

    #[test]
    fn the_serial_draws_are_the_fused_chain_of_each_draw() {
        for dim in [1, 2, 3, 5, 8, 9, 15] {
            let sigma = covariance(dim);
            for sims in [0, 1, 7, 8, 9, 100, 511, 1_000] {
                let got = simulation_draws(&sigma, sims, 41).expect("draws");
                let want = draw_by_draw(&sigma, sims, 41);
                assert!(
                    got.iter()
                        .zip(&want)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                        && got.len() == want.len(),
                    "dim {dim}, {sims} draws"
                );
            }
        }
    }
}
