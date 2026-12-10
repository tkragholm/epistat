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
//! - Andrews, I., Roth, J., and Pakes, A. (2023). "Inference for Linear
//!   Conditional Moment Inequalities". *Review of Economic Studies* 90(6),
//!   2763-2791.

use crate::sensitivity::EngineError;
use epistat_core::Seed;
use epistat_linalg::Mat;
use epistat_rng::{Stream, replicate_seed};
use rayon::prelude::*;

use super::super::linear_algebra::{cholesky_lower, lower_times_each};
use super::ConditionalMomentLpWorkspace;
use super::paired_moments::Vertex;

/// Fewest draws and moments at which each draw has a generator of its own and
/// the simulation splits across rayon.
const LEAST_FAVORABLE_CV_PARALLEL_MIN_DRAWS: usize = 512;
const LEAST_FAVORABLE_CV_PARALLEL_MIN_DIM: usize = 16;
/// Fewest draws a rayon job takes, so that a job outweighs its workspace.
const LEAST_FAVORABLE_CV_MIN_DRAWS_PER_JOB: usize = 32;
/// Draws per block of [`NormalDraws`].
const LANES: usize = 16;

/// Whether the draws split across rayon. The two arms seed their generators
/// differently, so this is part of what the draws are, not only how fast they
/// come.
const fn parallel_arm(sims: usize, dim: usize) -> bool {
    sims >= LEAST_FAVORABLE_CV_PARALLEL_MIN_DRAWS && dim >= LEAST_FAVORABLE_CV_PARALLEL_MIN_DIM
}

/// The standard normals behind the least-favorable simulation: `sims` vectors
/// of `dim` values.
///
/// They depend on the seed, the number of draws and the number of moments
/// alone, so the covariances of one dimension, such as those of every branch
/// and every $\bar M$ of a relative-magnitude restriction, share them. With many
/// draws and moments each vector has a generator of its own; otherwise they
/// come one after another from one generator.
pub(in crate::sensitivity) struct NormalDraws {
    dim: usize,
    sims: usize,
    /// Blocks of 16 vectors, entry by entry: `blocks[b * dim + j]` has entry
    /// `j` of the vectors of block `b`. The last block is filled with zeros.
    blocks: Vec<[f64; LANES]>,
}

impl NormalDraws {
    pub(in crate::sensitivity) fn new(dim: usize, sims: usize, seed: u64) -> Self {
        let mut blocks = vec![[0.0; LANES]; dim * sims.div_ceil(LANES)];
        let fill = |block: &mut [[f64; LANES]], lane: usize, z: &[f64]| {
            for (entry, &value) in block.iter_mut().zip(z) {
                entry[lane] = value;
            }
        };
        if parallel_arm(sims, dim) {
            blocks
                .par_chunks_exact_mut(dim)
                .with_min_len(LEAST_FAVORABLE_CV_MIN_DRAWS_PER_JOB)
                .enumerate()
                .for_each_init(
                    || vec![0.0; dim],
                    |z, (index, block)| {
                        let start = index * LANES;
                        for draw in start..sims.min(start + LANES) {
                            Stream::seeded(replicate_seed(Seed(seed), draw as u64)).fill_normals(z);
                            fill(block, draw - start, z);
                        }
                    },
                );
        } else if dim > 0 {
            let mut z = vec![0.0; dim];
            let mut rng = Stream::seeded(Seed(seed));
            for draw in 0..sims {
                rng.fill_normals(&mut z);
                let start = draw / LANES * dim;
                fill(&mut blocks[start..start + dim], draw % LANES, &z);
            }
        }
        Self { dim, sims, blocks }
    }

    pub(in crate::sensitivity) const fn dim(&self) -> usize {
        self.dim
    }

    /// The draws $-\xi$, $\xi = L z \sim N(0, L L^\top)$, draw after draw.
    fn negated_errors(&self, lower: &Mat<f64>) -> Vec<f64> {
        let mut draws = vec![0.0; self.sims * self.dim];
        if self.dim == 0 {
            return draws;
        }
        draws
            .par_chunks_mut(self.dim * LANES)
            .zip(self.blocks.par_chunks_exact(self.dim))
            .for_each(|(draws, block)| {
                for (lane, draw) in draws.chunks_exact_mut(self.dim).enumerate() {
                    for (value, entry) in draw.iter_mut().zip(block) {
                        *value = entry[lane];
                    }
                }
                lower_times_each(lower, draws);
                for value in draws {
                    *value = -*value;
                }
            });
        draws
    }
}

/// The least-favorable critical value of an ARP design, from one program per
/// draw of `normals`.
///
/// # Errors
/// Returns an error if the covariance is not positive definite, the program
/// cannot be built, or more than half of the draws fail to solve.
pub(in crate::sensitivity) fn least_favorable_cv(
    x_matrix: &[Vec<f64>],
    sigma: &[Vec<f64>],
    hybrid_kappa: f64,
    normals: &NormalDraws,
) -> Result<f64, EngineError> {
    let dim = sigma.len();
    if dim == 0 || dim != normals.dim {
        return Err(EngineError::Internal(
            "least-favourable draws of another dimension than the moments",
        ));
    }
    let sims = normals.sims;
    let draws = normals.negated_errors(&cholesky_lower(sigma)?);
    let mut template = ConditionalMomentLpWorkspace::new(x_matrix, sigma)?;
    let solved: Vec<Option<f64>> = if parallel_arm(sims, dim) {
        // One workspace per rayon job, cloned from a template whose phase one
        // is already done.
        template.prepare();
        draws
            .par_chunks_exact(dim)
            .with_min_len(LEAST_FAVORABLE_CV_MIN_DRAWS_PER_JOB)
            .map_init(
                || template.clone(),
                |workspace, y| workspace.solve_eta_only(y).ok(),
            )
            .collect()
    } else {
        draws
            .chunks_exact(dim)
            .map(|y| template.solve_eta_only(y).ok())
            .collect()
    };
    let solved: Vec<f64> = solved.into_iter().flatten().collect();
    if solved.len() < sims / 2 {
        return Err(FAILED);
    }
    let mut statistic = UpperQuantile::new(solved.len(), hybrid_kappa)?;
    statistic.extend(&solved);
    statistic.value()
}

const FAILED: EngineError = EngineError::CriticalValue("least-favourable critical value");

/// The least-favorable critical value of each target on paired moments with
/// the covariance `sigma`, from the vertices of the dual set that the targets
/// share and the two of each target (see [`super::paired_moments`]). An entry
/// is an error if the covariance is not positive definite or the simulated
/// statistics have no quantile.
pub(in crate::sensitivity) fn least_favorable_cv_of_vertices(
    pairs: &[Vertex],
    targets: &[&[Vertex; 2]],
    sigma: &[Vec<f64>],
    hybrid_kappa: f64,
    normals: &NormalDraws,
) -> Vec<Result<f64, EngineError>> {
    simulate_vertices(
        epistat_kernels::level(),
        pairs,
        targets,
        sigma,
        hybrid_kappa,
        normals,
    )
    .unwrap_or_else(|error| vec![Err(error); targets.len()])
}

fn simulate_vertices(
    level: epistat_kernels::Level,
    pairs: &[Vertex],
    targets: &[&[Vertex; 2]],
    sigma: &[Vec<f64>],
    hybrid_kappa: f64,
    normals: &NormalDraws,
) -> Result<Vec<Result<f64, EngineError>>, EngineError> {
    let dim = sigma.len();
    if dim == 0 || dim != normals.dim {
        return Err(EngineError::Internal(
            "least-favourable draws of another dimension than the moments",
        ));
    }
    let lower = cholesky_lower(sigma)?;
    // v'(-L z) = -(L'v)'z, with no coefficient past the last moment of v.
    let coefficients = |vertex: &Vertex| -> Vec<f64> {
        let len = vertex.iter().map(|&(moment, _)| moment + 1).max();
        let mut out = vec![0.0; len.unwrap_or(0)];
        for &(moment, value) in vertex {
            for (column, total) in out[..=moment].iter_mut().enumerate() {
                *total -= value * lower[(moment, column)];
            }
        }
        out
    };
    let shared: Vec<Vec<f64>> = pairs.iter().map(coefficients).collect();
    let own: Vec<[Vec<f64>; 2]> = targets
        .iter()
        .map(|[plus, minus]| [coefficients(plus), coefficients(minus)])
        .collect();
    let mut statistics = targets
        .iter()
        .map(|_| UpperQuantile::new(normals.sims, hybrid_kappa))
        .collect::<Result<Vec<_>, _>>()?;
    for (index, block) in normals.blocks.chunks_exact(dim).enumerate() {
        let used = LANES.min(normals.sims - index * LANES);
        epistat_kernels::run(
            level,
            #[inline(always)]
            || {
                let mut pair_max = [f64::NEG_INFINITY; LANES];
                for coefficients in &shared {
                    raise(&mut pair_max, &products(coefficients, block));
                }
                for ([plus, minus], statistic) in own.iter().zip(&mut statistics) {
                    let mut largest = pair_max;
                    raise(&mut largest, &products(plus, block));
                    raise(&mut largest, &products(minus, block));
                    statistic.extend(&largest[..used]);
                }
            },
        );
    }
    Ok(statistics.iter_mut().map(UpperQuantile::value).collect())
}

/// $c^\top z$ for each of the vectors of a block.
#[expect(
    clippy::inline_always,
    reason = "compiled under the instruction set of its caller"
)]
#[inline(always)]
fn products(coefficients: &[f64], block: &[[f64; LANES]]) -> [f64; LANES] {
    let mut out = [0.0; LANES];
    for (&coefficient, entry) in coefficients.iter().zip(block) {
        for (total, value) in out.iter_mut().zip(entry) {
            *total += coefficient * value;
        }
    }
    out
}

#[expect(
    clippy::inline_always,
    reason = "compiled under the instruction set of its caller"
)]
#[inline(always)]
fn raise(largest: &mut [f64; LANES], values: &[f64; LANES]) {
    for (largest, &value) in largest.iter_mut().zip(values) {
        *largest = if value > *largest { value } else { *largest };
    }
}

/// The $1 - \kappa$ quantile of $n$ values, the order statistic nearest to
/// position $(1 - \kappa)(n - 1)$ with halves away from zero, from the values
/// above it.
///
/// With `rank` the position counted from the top, it keeps at most `2 rank`
/// values and drops the smaller half when they are full, after which no value
/// up to the largest one dropped is read again.
struct UpperQuantile {
    rank: usize,
    seen: usize,
    expected: usize,
    floor: f64,
    kept: Vec<f64>,
    undefined: bool,
}

impl UpperQuantile {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "the value is a non-negative position below the length"
    )]
    fn new(n: usize, hybrid_kappa: f64) -> Result<Self, EngineError> {
        if n == 0 {
            return Err(FAILED);
        }
        let p = (1.0 - hybrid_kappa).clamp(0.0, 1.0);
        let position = ((p * (n - 1) as f64).round() as usize).min(n - 1);
        let rank = n - position;
        Ok(Self {
            rank,
            seen: 0,
            expected: n,
            floor: f64::NEG_INFINITY,
            kept: Vec::with_capacity(2 * rank),
            undefined: false,
        })
    }

    #[inline]
    fn extend(&mut self, values: &[f64]) {
        self.seen += values.len();
        for &value in values {
            self.undefined |= value.is_nan();
            if value > self.floor {
                self.keep(value);
            }
        }
    }

    fn keep(&mut self, value: f64) {
        self.kept.push(value);
        if self.kept.len() == 2 * self.rank {
            self.floor = self.ranked();
            self.kept.truncate(self.rank);
        }
    }

    /// The `rank`-th largest of the kept values, which it moves to the front
    /// with the larger ones.
    fn ranked(&mut self) -> f64 {
        *self
            .kept
            .select_nth_unstable_by(self.rank - 1, |left, right| right.total_cmp(left))
            .1
    }

    fn value(&mut self) -> Result<f64, EngineError> {
        if self.undefined || self.seen != self.expected || self.kept.len() < self.rank {
            return Err(FAILED);
        }
        Ok(self.ranked())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use epistat_kernels::math;

    /// The serial arm one draw at a time, each entry of $L z$ a chain of
    /// `f64::mul_add` over the columns in order, below dimension 16.
    fn draw_by_draw(sigma: &[Vec<f64>], sims: usize, seed: u64) -> Vec<f64> {
        let chol = cholesky_lower(sigma).expect("positive definite");
        let dim = sigma.len();
        let mut draws = vec![0.0; sims * dim];
        let mut z = vec![0.0; dim];
        let mut rng = Stream::seeded(Seed(seed));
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
                        math::pow(0.6_f64, (a - b).abs()) * (1.0 + 0.1 * a) * (1.0 + 0.1 * b)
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
                let got = NormalDraws::new(dim, sims, 41)
                    .negated_errors(&cholesky_lower(&sigma).expect("positive definite"));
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

    #[test]
    fn every_level_gives_the_same_critical_values() {
        let dim = 18;
        let sigma = covariance(dim);
        let pairs: Vec<Vertex> = (0..dim / 2)
            .map(|t| vec![(2 * t, 0.4), (2 * t + 1, 0.4)])
            .collect();
        let target = |offset: usize| -> Vertex {
            (0..dim / 2)
                .map(|t| (2 * t + offset, 0.1 + 0.03 * t as f64))
                .collect()
        };
        let targets = [[target(0), target(1)], [target(1), target(0)]];
        let normals = NormalDraws::new(dim, 777, 4);
        let values = epistat_kernels::same_at_every_level(|level| {
            simulate_vertices(level, &pairs, &targets.each_ref(), &sigma, 0.05, &normals)
                .expect("positive definite")
                .into_iter()
                .map(|value| value.expect("critical value").to_bits())
                .collect::<Vec<u64>>()
        });
        assert_eq!(values[0], values[1]);
    }

    #[test]
    fn the_kept_values_hold_the_order_statistic() {
        let mut rng = Stream::seeded(epistat_core::Seed(5));
        for n in [1, 2, 3, 10, 999, 1_000] {
            let mut values = vec![0.0; n];
            rng.fill_normals(&mut values);
            // Ties.
            for value in values.iter_mut().skip(n / 2) {
                *value = value.mul_add(4.0, 0.0).round();
            }
            let mut sorted = values.clone();
            sorted.sort_by(f64::total_cmp);
            for kappa in [0.0, 0.005, 0.01, 0.3, 1.0] {
                let mut statistic = UpperQuantile::new(n, kappa).expect("values");
                for chunk in values.chunks(LANES) {
                    statistic.extend(chunk);
                }
                let position = ((1.0 - kappa) * (n - 1) as f64).round();
                let want = sorted
                    .iter()
                    .enumerate()
                    .find(|(at, _)| (*at as f64 - position).abs() < 0.5)
                    .expect("a position below the length");
                assert_eq!(
                    statistic.value().expect("quantile").to_bits(),
                    want.1.to_bits()
                );
            }
        }
    }

    #[test]
    fn a_statistic_that_is_not_a_number_has_no_quantile() {
        let mut statistic = UpperQuantile::new(3, 0.05).expect("values");
        statistic.extend(&[1.0, f64::NAN, 2.0]);
        assert!(statistic.value().is_err());
        assert!(UpperQuantile::new(0, 0.05).is_err());
    }
}
