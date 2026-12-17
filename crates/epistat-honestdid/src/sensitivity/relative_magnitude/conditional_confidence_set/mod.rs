//! Optimization-backed `DeltaRM` sensitivity calculations.
//!
//! This module implements the `HonestDiD` relative-magnitude (`DeltaRM`) path for
//! event-study linear functionals. The core objects are:
//!
//! - the identified set, obtained from branch-specific linear programs
//! - the conditional confidence set, obtained from ARP test inversion using the
//!   least-favorable critical value and dual geometry described by
//!   Rambachan and Roth (2023)
//!
//! A restriction at one $\bar M$ is a [`RelativeMagnitudeSystem`]: its branches,
//! one per pre-period step that may be the largest and its sign, and the
//! moments of each. The targets share it. [`prepare_targets`] adds to each
//! system what a target needs.
//!
//! References:
//! - Rambachan, A. and Roth, J. (2023), "A More Credible Approach to Parallel Trends"
//! - `HonestDiD` R package, `DeltaRM` path

mod identified_set_lp_workspace;

use crate::sensitivity::EngineError;
use clarabel::algebra::CscMatrix;
use epistat_stats::sum::lanes;
use rayon::prelude::*;

#[cfg(test)]
use super::super::adaptive_grid::compute_accepted_grid_range_full_grid;
use super::super::adaptive_grid::{
    AcceptedGridRange, compute_accepted_grid_range_adaptive_with_diagnostics, nearest_grid_index,
};
use super::super::conditional_confidence_sets::{
    MomentProgram, Moments, NormalDraws, TargetMoments,
};
use super::super::linear_algebra::{
    linear_grid, mat_vec_mul_into, sandwich_covariance, select_rows, subset_square_matrix,
    truncated_normal_quantile,
};
use super::super::{
    HonestConditionalConfidenceSet, HonestEventStudyInput, HonestIdentifiedSet,
    HonestOriginalConfidenceSet, RelativeMagnitudeConfidenceSetConfig, RelativeMagnitudeHybrid,
};
use super::RelativeMagnitudeFamily;
use super::geometry::{
    RelativeMagnitudePreparedBranch, prepare_relative_magnitude_branches,
    prepare_relative_magnitude_functional_transform, relative_magnitude_objective,
};
use crate::util::InferenceConfig;
use identified_set_lp_workspace::RelativeMagnitudeIdentifiedSetWorkspace;

/// Points of the grid the test is inverted on.
const GRID_POINTS: usize = 1_000;

/// A relative-magnitude restriction at one $\bar M$, for one event study.
pub(in crate::sensitivity) struct RelativeMagnitudeSystem {
    pub(in crate::sensitivity) mbar: f64,
    branches: Vec<RelativeMagnitudePreparedBranch>,
    /// The distinct moments of the branches, which a branch names by index.
    moments: Vec<Moments>,
}

/// What a target adds to a [`RelativeMagnitudeSystem`], per distinct moments:
/// its coefficients and its least-favorable critical value, infinite without
/// the least-favorable first stage.
pub(in crate::sensitivity) struct RelativeMagnitudeTarget {
    moments: Vec<(TargetMoments, Result<f64, EngineError>)>,
}

/// Where the search for the accepted values of a branch starts.
#[derive(Clone, Copy)]
pub(in crate::sensitivity) enum SearchStart<'a> {
    /// At the point estimate.
    Estimate,
    /// In the branch's own identified set, where it has one.
    IdentifiedSets(&'a [Option<HonestIdentifiedSet>]),
}

impl RelativeMagnitudeSystem {
    /// # Errors
    /// Returns an error if a branch's constraints cannot be built.
    pub(in crate::sensitivity) fn new(
        input: &HonestEventStudyInput,
        family: RelativeMagnitudeFamily,
        mbar: f64,
    ) -> Result<Self, EngineError> {
        let num_pre = input.num_pre_periods();
        let branches =
            prepare_relative_magnitude_branches(family, num_pre, input.num_post_periods(), mbar)?;
        let mut moments: Vec<Moments> = Vec::new();
        for branch in &branches {
            if branch.moments < moments.len() {
                continue;
            }
            let rows = &branch.rows_for_arp;
            let mut y = Vec::with_capacity(branch.constraint_rows.len());
            mat_vec_mul_into(&branch.constraint_rows, &input.betahat, &mut y);
            let sigma = sandwich_covariance(&branch.constraint_rows, &input.covariance);
            moments.push(Moments::new(
                select_rows(&branch.constraint_rows, rows)
                    .into_iter()
                    .map(|mut row| row.split_off(num_pre))
                    .collect(),
                rows.iter().map(|row| y[*row]).collect(),
                subset_square_matrix(&sigma, rows),
            ));
        }
        Ok(Self {
            mbar,
            branches,
            moments,
        })
    }

    /// The identified set of each branch, `None` for a branch that the
    /// pre-period coefficients rule out.
    ///
    /// # Errors
    /// Returns an error if a program fails.
    pub(in crate::sensitivity) fn branch_identified_sets(
        &self,
        input: &HonestEventStudyInput,
        post_weights: &[f64],
        counter: &crate::sensitivity::SolverCounter,
    ) -> Result<Vec<Option<HonestIdentifiedSet>>, EngineError> {
        let num_pre = input.num_pre_periods();
        let num_post = input.num_post_periods();
        let target_estimate = lanes::dot(post_weights, &input.betahat[num_pre..]);
        let objective = relative_magnitude_objective(num_pre, num_post, post_weights);
        let max_q: Vec<f64> = objective.iter().map(|value| -*value).collect();
        let quadratic = CscMatrix::<f64>::zeros((num_pre + num_post, num_pre + num_post));
        self.branches
            .iter()
            .map(|branch| {
                if pre_rows_infeasible(&branch.constraint_rows, num_pre, &input.betahat[..num_pre])
                {
                    return Ok(None);
                }
                let mut rhs = vec![0.0; branch.constraint_rows.len()];
                rhs.extend_from_slice(&input.betahat[..num_pre]);
                let mut workspace = RelativeMagnitudeIdentifiedSetWorkspace::new(
                    &quadratic,
                    &branch.solver_matrix,
                    &rhs,
                    &branch.cones,
                    &objective,
                )?;
                let max_solution = workspace.solve_with_q(&max_q, counter)?;
                let min_solution = workspace.solve_with_q(&objective, counter)?;
                Ok(match (max_solution, min_solution) {
                    (Some(maximum), Some(minimum)) => Some(HonestIdentifiedSet {
                        lb: target_estimate - maximum,
                        ub: target_estimate - minimum,
                    }),
                    _ => None,
                })
            })
            .collect()
    }

    /// The conditional confidence set: the range of the values that some
    /// branch accepts, on a grid of 1,000 points around the identified set.
    ///
    /// # Errors
    /// Returns an error if a program fails or no value is accepted.
    pub(in crate::sensitivity) fn confidence_set(
        &self,
        target: &RelativeMagnitudeTarget,
        inference: InferenceConfig,
        config: RelativeMagnitudeConfidenceSetConfig,
        original: &HonestOriginalConfidenceSet,
        identified: &HonestIdentifiedSet,
        start: SearchStart<'_>,
        counter: &crate::sensitivity::SolverCounter,
    ) -> Result<HonestConditionalConfidenceSet, EngineError> {
        let grid = theta_grid(original, identified);
        // The searches made, by moments and start: branches with the same
        // moments accept the same values.
        let mut searched: Vec<(usize, usize)> = Vec::with_capacity(self.branches.len());
        let mut accepted: Option<AcceptedGridRange> = None;
        for (index, branch) in self.branches.iter().enumerate() {
            // Every branch is searched, including one whose identified set came
            // back infeasible. See `branch_anchor_idx` for why that is not a
            // licence to skip it.
            let branch_set = match start {
                SearchStart::Estimate => None,
                SearchStart::IdentifiedSets(sets) => sets
                    .get(index)
                    .ok_or(EngineError::Internal(
                        "identified sets of another count than the branches",
                    ))?
                    .as_ref(),
            };
            let anchor_idx = branch_anchor_idx(&grid, original.estimate, branch_set);
            if searched.contains(&(branch.moments, anchor_idx)) {
                continue;
            }
            searched.push((branch.moments, anchor_idx));
            let mut test = self.branch_test(branch, target, inference, config)?;
            let Some(anchor_idx) = better_anchor_idx(&grid, anchor_idx, &mut test, counter)? else {
                continue;
            };
            let (range, _) = compute_accepted_grid_range_adaptive_with_diagnostics(
                &grid,
                anchor_idx,
                |theta| test.accepts(theta, counter),
            )?;
            if let Some(range) = range {
                merge_accepted_range(&mut accepted, range);
            }
            if accepted
                .is_some_and(|range| range.lower_idx == 0 && range.upper_idx + 1 == grid.len())
            {
                break;
            }
        }
        interval_of(&grid, accepted)
    }

    /// [`confidence_set`](Self::confidence_set) with every point of the grid
    /// tested in every branch.
    #[cfg(test)]
    pub(in crate::sensitivity) fn confidence_set_full_grid(
        &self,
        target: &RelativeMagnitudeTarget,
        inference: InferenceConfig,
        config: RelativeMagnitudeConfidenceSetConfig,
        original: &HonestOriginalConfidenceSet,
        identified: &HonestIdentifiedSet,
    ) -> Result<HonestConditionalConfidenceSet, EngineError> {
        let grid = theta_grid(original, identified);
        let counter = crate::sensitivity::SolverCounter::new();
        let mut accepted: Option<AcceptedGridRange> = None;
        for branch in &self.branches {
            let mut test = self.branch_test(branch, target, inference, config)?;
            if let Some(range) =
                compute_accepted_grid_range_full_grid(&grid, |theta| test.accepts(theta, &counter))?
            {
                merge_accepted_range(&mut accepted, range);
            }
        }
        interval_of(&grid, accepted)
    }

    fn branch_test<'a>(
        &'a self,
        branch: &RelativeMagnitudePreparedBranch,
        target: &'a RelativeMagnitudeTarget,
        inference: InferenceConfig,
        config: RelativeMagnitudeConfidenceSetConfig,
    ) -> Result<BranchTest<'a>, EngineError> {
        let (target, lf_cv) = &target.moments[branch.moments];
        let alpha = 1.0 - inference.confidence_level;
        Ok(BranchTest {
            lf_cv: lf_cv.clone()?,
            mod_size: (alpha - config.hybrid_kappa) / (1.0 - config.hybrid_kappa),
            program: self.moments[branch.moments].program(target)?,
        })
    }
}

/// What each target with the weights in `weight_sets` needs in each of
/// `systems`, as `[system][target]`.
///
/// The critical values that are simulated read the same normals.
///
/// # Errors
/// Returns an error if a target's weights are all zero. A simulation that
/// fails is kept in its target.
pub(in crate::sensitivity) fn prepare_targets<W: AsRef<[f64]> + Sync>(
    systems: &[RelativeMagnitudeSystem],
    weight_sets: &[W],
    config: RelativeMagnitudeConfidenceSetConfig,
) -> Result<Vec<Vec<RelativeMagnitudeTarget>>, EngineError> {
    let transforms = weight_sets
        .iter()
        .map(|weights| prepare_relative_magnitude_functional_transform(weights.as_ref()))
        .collect::<Result<Vec<_>, EngineError>>()?;
    let targets_of: Vec<(&Moments, Vec<TargetMoments>)> = systems
        .par_iter()
        .flat_map_iter(|system| &system.moments)
        .map(|moments| {
            let targets = weight_sets
                .iter()
                .zip(&transforms)
                .map(|(weights, transform)| moments.target(weights.as_ref(), transform))
                .collect();
            (moments, targets)
        })
        .collect();
    let least_favorable = matches!(config.hybrid, RelativeMagnitudeHybrid::LeastFavorable);
    let mut normals: Vec<NormalDraws> = Vec::new();
    for (moments, targets) in &targets_of {
        if least_favorable
            && Moments::simulates(targets)
            && normals.iter().all(|draws| draws.dim() != moments.len())
        {
            normals.push(NormalDraws::new(
                moments.len(),
                config.least_favorable_draws,
                config.least_favorable_seed,
            ));
        }
    }
    let mut prepared = targets_of
        .into_par_iter()
        .map(|(moments, targets)| {
            let draws = normals.iter().find(|draws| draws.dim() == moments.len());
            targets
                .into_iter()
                .map(|target| {
                    let critical_value = if least_favorable {
                        moments.least_favorable_cv(&target, config.hybrid_kappa, draws)
                    } else {
                        Ok(f64::INFINITY)
                    };
                    (target, critical_value)
                })
                .collect::<Vec<(TargetMoments, Result<f64, EngineError>)>>()
        })
        .collect::<Vec<_>>()
        .into_iter();
    Ok(systems
        .iter()
        .map(|system| {
            let mut targets: Vec<RelativeMagnitudeTarget> = weight_sets
                .iter()
                .map(|_| RelativeMagnitudeTarget {
                    moments: Vec::with_capacity(system.moments.len()),
                })
                .collect();
            for of_moments in prepared.by_ref().take(system.moments.len()) {
                for (target, of_target) in targets.iter_mut().zip(of_moments) {
                    target.moments.push(of_target);
                }
            }
            targets
        })
        .collect())
}

fn theta_grid(
    original: &HonestOriginalConfidenceSet,
    identified: &HonestIdentifiedSet,
) -> Vec<f64> {
    let (lower, upper) = super::grid_bounds_around_identified_set(original, identified);
    linear_grid(lower, upper, GRID_POINTS)
}

fn interval_of(
    grid: &[f64],
    accepted: Option<AcceptedGridRange>,
) -> Result<HonestConditionalConfidenceSet, EngineError> {
    let range = accepted.ok_or(EngineError::NoAcceptedValues)?;
    Ok(HonestConditionalConfidenceSet {
        lb: grid[range.lower_idx],
        ub: grid[range.upper_idx],
    })
}

fn merge_accepted_range(global_range: &mut Option<AcceptedGridRange>, range: AcceptedGridRange) {
    *global_range = Some(global_range.map_or(range, |existing| AcceptedGridRange {
        lower_idx: existing.lower_idx.min(range.lower_idx),
        upper_idx: existing.upper_idx.max(range.upper_idx),
    }));
}

/// The conditional test of one target in one branch.
struct BranchTest<'a> {
    program: MomentProgram<'a>,
    /// Size of the second stage, given that the first accepts.
    mod_size: f64,
    lf_cv: f64,
}

impl BranchTest<'_> {
    /// The grid index minimising the ARP statistic.
    ///
    /// For a convex sequence the forward differences are non-decreasing, so the
    /// first index whose forward difference is non-negative is a minimiser, and
    /// binary search finds it in $2 \log_2 n$ probes rather than $n$. A plateau
    /// is fine: the leftmost minimiser is returned, and any minimiser will do.
    fn argmin_eta(&mut self, grid: &[f64]) -> Result<(usize, f64), EngineError> {
        let (mut lo, mut hi) = (0usize, grid.len() - 1);
        while lo < hi {
            let mid = usize::midpoint(lo, hi);
            let here = self.program.statistic(grid[mid])?;
            let next = self.program.statistic(grid[mid + 1])?;
            if next >= here {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        let eta = self.program.statistic(grid[lo])?;
        Ok((lo, eta))
    }

    fn accepts(
        &mut self,
        theta: f64,
        counter: &crate::sensitivity::SolverCounter,
    ) -> Result<bool, EngineError> {
        self.rejects(theta, counter).map(|rejected| !rejected)
    }

    fn rejects(
        &mut self,
        theta: f64,
        counter: &crate::sensitivity::SolverCounter,
    ) -> Result<bool, EngineError> {
        // A value whose program does not solve is not accepted.
        let Ok(eta) = self.program.solve(theta) else {
            return Ok(true);
        };
        if eta > self.lf_cv {
            return Ok(true);
        }
        let Some(region) = self.program.acceptance_region(counter)? else {
            return Ok(eta > 0.0);
        };
        let zlo = region.vlo / region.sigma_b;
        let zup = region.vup.min(self.lf_cv) / region.sigma_b;
        if !(zlo <= region.maxstat && region.maxstat <= zup) {
            return Ok(false);
        }
        let cval = truncated_normal_quantile(1.0 - self.mod_size, zlo, zup)?;
        Ok(region.maxstat > cval.max(0.0))
    }
}

pub(in crate::sensitivity) fn global_identified_set_from_branch_identified_sets(
    branch_sets: &[Option<HonestIdentifiedSet>],
) -> HonestIdentifiedSet {
    let mut global_lower = f64::INFINITY;
    let mut global_upper = f64::NEG_INFINITY;
    let mut solved_any_branch = false;
    for branch in branch_sets.iter().flatten() {
        solved_any_branch = true;
        global_lower = global_lower.min(branch.lb);
        global_upper = global_upper.max(branch.ub);
    }
    // No feasible branch: the set is empty, which is undefined.
    if solved_any_branch {
        HonestIdentifiedSet {
            lb: global_lower,
            ub: global_upper,
        }
    } else {
        HonestIdentifiedSet {
            lb: f64::NAN,
            ub: f64::NAN,
        }
    }
}

/// Where to start this branch's acceptance search.
///
/// Only a starting point: the search below is exact wherever it starts, and a
/// bad anchor costs evaluations rather than accuracy.
///
/// `identified` is this branch's own identified set, and it is `None` when the
/// branch's identified-set LP was infeasible. **That is not a reason to skip
/// the branch.** The identified-set LP fixes
/// $\delta_{\text{pre}} = \hat\beta_{\text{pre}}$, and
/// under `DeltaRM` the branch index names which pre-period attains the largest
/// violation, so at any one realised $\hat\beta_{\text{pre}}$ exactly one branch can be
/// feasible: on a register event study's shape, one of eight. The CONFIDENCE
/// set is not conditioned on the realised pre-trend. The pre-period
/// coefficients are random, every branch's moment inequalities are tested
/// against their sampling covariance, and the confidence set is the union over
/// all of them. Dropping the branches that the realised pre-trend rules out is
/// conditioning on that pre-trend, which is the pre-testing distortion the
/// whole method exists to avoid, and it returns intervals that are too narrow.
///
/// This path did skip them until 4 September 2026. Against
/// `tests/data/honest_did_joint_path_ref.json`, generated by R's
/// `HonestDiD::createSensitivityResults_relativeMagnitudes`, skipping was
/// 0.005117 from R at worst and searching every branch is 0.002909;
/// `honest_joint_path_region_bonferroni_matches_r_fixture` did not catch it
/// because its tolerance was `1e-2`, wider than the 0.0046 the skip moved that
/// bound. On a register event study's shape it narrowed 160 of 180 intervals,
/// by up to 17.5% of their width.
fn branch_anchor_idx(
    grid: &[f64],
    original_estimate: f64,
    identified: Option<&HonestIdentifiedSet>,
) -> usize {
    let Some(identified) = identified else {
        // Nothing better to go on than the point estimate.
        return nearest_grid_index(grid, original_estimate);
    };
    let anchor_value = if (identified.lb..=identified.ub).contains(&original_estimate) {
        original_estimate
    } else {
        f64::midpoint(identified.lb, identified.ub)
    };
    nearest_grid_index(grid, anchor_value)
}

/// Where the acceptance search should start, and whether it is worth starting.
///
/// `Ok(None)` means the branch accepts nothing and the caller may move on.
///
/// The supplied anchor is tried first and kept when it is accepted, which is
/// the common case and costs one evaluation. It is the point estimate, or this
/// branch's own identified-set midpoint, and neither knows anything about the
/// branch's acceptance region -- so when it is rejected the adaptive search
/// walks outward from it one index at a time looking for a point that is not,
/// and then, having found one on a side, scans the whole other side to rule out
/// a second component. Both are linear. Measured on a register event study's
/// shape that is where the cost of the whole inversion sits: 20% of branch
/// searches ended in the 1,000-point fallback and they accounted for 91% of
/// every evaluation made.
///
/// So when the anchor is rejected, spend $2 \log_2 n$ cheap statistic-only
/// solves finding the minimiser of $\eta^\ast$ instead. It is the single best
/// candidate available -- the point that is hardest to reject -- and if the
/// least-favorable first stage rejects even there, convexity says it rejects
/// everywhere and the branch is empty without another solve. Same intervals,
/// 311,490 evaluations down to 171,446 on the regime that dominates production.
fn better_anchor_idx(
    grid: &[f64],
    anchor_idx: usize,
    test: &mut BranchTest<'_>,
    counter: &crate::sensitivity::SolverCounter,
) -> Result<Option<usize>, EngineError> {
    let anchor_idx = anchor_idx.min(grid.len() - 1);
    if test.accepts(grid[anchor_idx], counter)? {
        return Ok(Some(anchor_idx));
    }
    let (best_idx, best_eta) = test.argmin_eta(grid)?;
    if test.lf_cv.is_finite() && best_eta > test.lf_cv {
        return Ok(None);
    }
    Ok(Some(best_idx))
}

/// Whether a branch is infeasible on its pre-period rows alone.
///
/// The identified-set LP pins $\delta_{\text{pre}}$ to $\hat\beta_{\text{pre}}$, so a constraint row
/// with no post-period coefficient is a constant. When one is positive the
/// branch asks a pre-period step to be the largest while another is larger,
/// and the LP is infeasible. Deciding that here keeps a nearly tied pair of
/// steps away from the interior-point solver, which stalls on it.
fn pre_rows_infeasible(rows: &[Vec<f64>], num_pre: usize, beta_pre: &[f64]) -> bool {
    let scale = beta_pre
        .iter()
        .fold(1.0_f64, |acc, value| acc.max(value.abs()));
    rows.iter()
        .filter(|row| row[num_pre..].iter().all(|value| *value == 0.0))
        .any(|row| lanes::dot(&row[..num_pre], beta_pre) > 1e-9 * scale)
}

#[cfg(test)]
mod pre_rows_tests {
    use super::pre_rows_infeasible;

    const BETA_PRE: [f64; 3] = [0.4, 0.7, 1.0];

    #[test]
    fn a_violated_pre_only_row_makes_the_branch_infeasible() {
        // 0.7 - 0.4 - 0.299 = 1e-3 > 0, so the row cannot hold at betahat_pre.
        let rows = vec![vec![-1.0, 1.0, -0.299, 0.0, 0.0]];
        assert!(pre_rows_infeasible(&rows, 3, &BETA_PRE));
    }

    #[test]
    fn a_satisfied_pre_only_row_leaves_the_branch_to_the_solver() {
        // 0.7 - 0.4 - 0.301 = -1e-3 <= 0.
        let rows = vec![vec![-1.0, 1.0, -0.301, 0.0, 0.0]];
        assert!(!pre_rows_infeasible(&rows, 3, &BETA_PRE));
    }

    #[test]
    fn a_row_with_a_post_period_coefficient_is_not_decided_here() {
        // The same violated pre-period part, but delta_post can still satisfy it.
        let rows = vec![vec![-1.0, 1.0, -0.299, 0.0, -1e-12]];
        assert!(!pre_rows_infeasible(&rows, 3, &BETA_PRE));
    }
}
