//! Relative-magnitude (`DeltaRM`) sensitivity analysis for event-study `ATT(g,t)`.
//!
//! This module implements the $\Delta^{RM}(\bar M)$ restrictions of
//! Rambachan and Roth \[1\], where changes of the violation of parallel trends
//! between adjacent post-periods are bounded by $\bar M$ times the largest such
//! change between adjacent pre-periods. The linear-trend variants bound second
//! differences instead.
//!
//! The implementation is split into:
//! - public identified-set and conditional-CS entrypoints in this file
//! - branch geometry / constraint preparation in [`geometry`]
//! - Clarabel-backed confidence-set solver machinery in [`conditional_confidence_set`]
//!
//! # References
//!
//! 1. Rambachan A, Roth J. A more credible approach to parallel trends. Rev
//!    Econ Stud 2023;90(5):2555-91. doi:10.1093/restud/rdad018
//! 2. The `HonestDiD` R package, its `DeltaRM` functions.

pub(in crate::sensitivity) mod conditional_confidence_set;
pub(in crate::sensitivity) mod geometry;
pub mod least_favorable_intervals;

use crate::sensitivity::EngineError;
use epistat_stats::sum::lanes;

use crate::util::InferenceConfig;
use crate::util::normal_interval;

use super::{
    HonestBiasDirection, HonestConditionalConfidenceSet, HonestEventStudyInput,
    HonestIdentifiedSet, HonestMonotonicityDirection, HonestOriginalConfidenceSet,
    RelativeMagnitudeConfidenceSetConfig,
};
use crate::sensitivity::smoothness;
use conditional_confidence_set::{
    RelativeMagnitudeSystem, SearchStart, global_identified_set_from_branch_identified_sets,
    prepare_targets,
};

pub(in crate::sensitivity) fn grid_bounds_around_identified_set(
    original: &HonestOriginalConfidenceSet,
    identified: &HonestIdentifiedSet,
) -> (f64, f64) {
    let padding = (20.0 * original.se).max(1e-8);
    let lower = identified.lb.min(original.estimate) - padding;
    let upper = identified.ub.max(original.estimate) + padding;
    if upper > lower {
        (lower, upper)
    } else {
        (lower - padding, upper + padding)
    }
}

#[derive(Debug, Clone, Copy)]
pub(in crate::sensitivity) enum RelativeMagnitudeFamily {
    Base,
    SignedBase(HonestBiasDirection),
    MonotoneBase(HonestMonotonicityDirection),
    Linear,
    SignedLinear(HonestBiasDirection),
    MonotoneLinear(HonestMonotonicityDirection),
}

impl RelativeMagnitudeFamily {
    const fn requires_two_pre_periods(self) -> bool {
        matches!(
            self,
            Self::Linear | Self::SignedLinear(_) | Self::MonotoneLinear(_)
        )
    }

    fn min_s(self, num_pre: usize) -> Result<isize, EngineError> {
        let num_pre = isize::try_from(num_pre)
            .map_err(|_| EngineError::Internal("more periods than an isize holds"))?;
        Ok(match self {
            Self::Base | Self::SignedBase(_) | Self::MonotoneBase(_) => -(num_pre - 1),
            Self::Linear | Self::SignedLinear(_) | Self::MonotoneLinear(_) => -(num_pre - 2),
        })
    }

    fn build_constraint_matrix(
        self,
        num_pre: usize,
        num_post: usize,
        mbar: f64,
        s: isize,
        max_positive: bool,
    ) -> Result<Vec<Vec<f64>>, EngineError> {
        match self {
            Self::Base => geometry::build_relative_magnitude_constraint_matrix(
                num_pre,
                num_post,
                mbar,
                s,
                max_positive,
            ),
            Self::SignedBase(direction) => build_signed_parallel_trend_constraint_matrix(
                num_pre,
                num_post,
                mbar,
                s,
                max_positive,
                direction,
            ),
            Self::MonotoneBase(direction) => build_monotone_parallel_trend_constraint_matrix(
                num_pre,
                num_post,
                mbar,
                s,
                max_positive,
                direction,
            ),
            Self::Linear => build_linear_trend_relative_magnitude_constraint_matrix(
                num_pre,
                num_post,
                mbar,
                s,
                max_positive,
            ),
            Self::SignedLinear(direction) => build_signed_linear_trend_constraint_matrix(
                num_pre,
                num_post,
                mbar,
                s,
                max_positive,
                direction,
            ),
            Self::MonotoneLinear(direction) => build_monotone_linear_trend_constraint_matrix(
                num_pre,
                num_post,
                mbar,
                s,
                max_positive,
                direction,
            ),
        }
    }
}

fn validate_post_weights(
    input: &HonestEventStudyInput,
    post_weights: &[f64],
    require_nonzero: bool,
) -> Result<(), EngineError> {
    if post_weights.len() != input.num_post_periods() {
        return Err(EngineError::length(
            "target weights",
            input.num_post_periods(),
            post_weights.len(),
        ));
    }
    EngineError::check_finite("target weights", post_weights)?;
    if require_nonzero && post_weights.iter().all(|weight| weight.abs() <= 1e-12) {
        return Err(EngineError::all_zero("target weights"));
    }
    Ok(())
}

pub(in crate::sensitivity) fn validate_relative_magnitude_family_inputs(
    family: RelativeMagnitudeFamily,
    input: &HonestEventStudyInput,
    weight_sets: &[&[f64]],
    mbar: f64,
) -> Result<(), EngineError> {
    input.validate()?;
    if !mbar.is_finite() || mbar < 0.0 {
        return Err(EngineError::domain("Mbar", mbar, "finite and non-negative"));
    }
    if family.requires_two_pre_periods() && input.num_pre_periods() <= 1 {
        return Err(EngineError::length(
            "pre-treatment coefficients, at least",
            2,
            input.num_pre_periods(),
        ));
    }
    for post_weights in weight_sets {
        validate_post_weights(input, post_weights, true)?;
    }
    if input.num_pre_periods() == 0 {
        return Err(EngineError::empty("pre-treatment coefficients"));
    }
    Ok(())
}

fn build_signed_parallel_trend_constraint_matrix(
    num_pre: usize,
    num_post: usize,
    mbar: f64,
    s: isize,
    max_positive: bool,
    bias_direction: HonestBiasDirection,
) -> Result<Vec<Vec<f64>>, EngineError> {
    let mut a_matrix = geometry::build_relative_magnitude_constraint_matrix(
        num_pre,
        num_post,
        mbar,
        s,
        max_positive,
    )?;
    a_matrix.extend(smoothness::build_bias_sign_restriction_matrix(
        num_pre,
        num_post,
        bias_direction,
    ));
    Ok(a_matrix)
}

fn build_monotone_parallel_trend_constraint_matrix(
    num_pre: usize,
    num_post: usize,
    mbar: f64,
    s: isize,
    max_positive: bool,
    monotonicity_direction: HonestMonotonicityDirection,
) -> Result<Vec<Vec<f64>>, EngineError> {
    let mut a_matrix = geometry::build_relative_magnitude_constraint_matrix(
        num_pre,
        num_post,
        mbar,
        s,
        max_positive,
    )?;
    a_matrix.extend(smoothness::build_monotonicity_restriction_matrix(
        num_pre,
        num_post,
        monotonicity_direction,
        false,
    ));
    Ok(a_matrix)
}

fn build_linear_trend_relative_magnitude_constraint_matrix(
    num_pre: usize,
    num_post: usize,
    mbar: f64,
    s: isize,
    max_positive: bool,
) -> Result<Vec<Vec<f64>>, EngineError> {
    let total_diffs = num_pre + num_post - 1;
    let full_cols = num_pre + num_post + 1;
    let mut a_tilde = vec![vec![0.0; full_cols]; total_diffs];
    for (row_idx, row) in a_tilde.iter_mut().enumerate() {
        row[row_idx] = 1.0;
        row[row_idx + 1] = -2.0;
        row[row_idx + 2] = 1.0;
    }

    let start = isize::try_from(num_pre)
        .map_err(|_| EngineError::Internal("more periods than an isize holds"))?
        + s
        - 2;
    if start < 0
        || start + 2
            >= isize::try_from(full_cols)
                .map_err(|_| EngineError::Internal("more periods than an isize holds"))?
    {
        return Err(EngineError::Internal("a branch index outside the periods"));
    }
    let start = usize::try_from(start)
        .map_err(|_| EngineError::Internal("a branch index outside the periods"))?;
    let mut v_max = vec![0.0; full_cols];
    v_max[start] = 1.0;
    v_max[start + 1] = -2.0;
    v_max[start + 2] = 1.0;
    if !max_positive {
        for value in &mut v_max {
            *value = -*value;
        }
    }

    let mut a_ub = Vec::with_capacity(total_diffs);
    for _ in 0..num_pre.saturating_sub(1) {
        a_ub.push(v_max.clone());
    }
    for _ in 0..num_post {
        a_ub.push(v_max.iter().map(|value| mbar * value).collect());
    }

    let mut constraints = Vec::with_capacity(total_diffs * 2);
    for (tilde_row, ub_row) in a_tilde.iter().zip(&a_ub) {
        constraints.push(
            tilde_row
                .iter()
                .zip(ub_row)
                .map(|(left, right)| left - right)
                .collect::<Vec<_>>(),
        );
        constraints.push(
            tilde_row
                .iter()
                .zip(ub_row)
                .map(|(left, right)| -left - right)
                .collect::<Vec<_>>(),
        );
    }

    let zero_col = num_pre;
    let mut dropped = Vec::new();
    for row in constraints {
        let mut compact = Vec::with_capacity(num_pre + num_post);
        for (col_idx, value) in row.into_iter().enumerate() {
            if col_idx != zero_col {
                compact.push(value);
            }
        }
        if compact.iter().any(|value| value.abs() > 1e-10) {
            dropped.push(compact);
        }
    }
    Ok(dropped)
}

fn build_signed_linear_trend_constraint_matrix(
    num_pre: usize,
    num_post: usize,
    mbar: f64,
    s: isize,
    max_positive: bool,
    bias_direction: HonestBiasDirection,
) -> Result<Vec<Vec<f64>>, EngineError> {
    let mut a_matrix = build_linear_trend_relative_magnitude_constraint_matrix(
        num_pre,
        num_post,
        mbar,
        s,
        max_positive,
    )?;
    a_matrix.extend(smoothness::build_bias_sign_restriction_matrix(
        num_pre,
        num_post,
        bias_direction,
    ));
    Ok(a_matrix)
}

fn build_monotone_linear_trend_constraint_matrix(
    num_pre: usize,
    num_post: usize,
    mbar: f64,
    s: isize,
    max_positive: bool,
    monotonicity_direction: HonestMonotonicityDirection,
) -> Result<Vec<Vec<f64>>, EngineError> {
    let mut a_matrix = build_linear_trend_relative_magnitude_constraint_matrix(
        num_pre,
        num_post,
        mbar,
        s,
        max_positive,
    )?;
    a_matrix.extend(smoothness::build_monotonicity_restriction_matrix(
        num_pre,
        num_post,
        monotonicity_direction,
        false,
    ));
    Ok(a_matrix)
}

/// Two-sided Wald confidence set of $l^\top \tau_{\text{post}}$ (weights `post_weights`) under exact parallel
/// trends, at `inference.confidence_level`.
///
/// This matches `HonestDiD::constructOriginalCS`. The standard error comes from
/// the post-treatment block of the covariance matrix.
///
/// # Errors
/// Returns an error if `input` is invalid, or if `post_weights` does not have
/// one finite weight per post-treatment period.
pub fn compute_original_confidence_set(
    input: &HonestEventStudyInput,
    post_weights: &[f64],
    inference: InferenceConfig,
) -> Result<HonestOriginalConfidenceSet, EngineError> {
    input.validate()?;
    validate_post_weights(input, post_weights, false)?;
    let post_offset = input.num_pre_periods();
    let post_betahat = &input.betahat[post_offset..];
    let estimate = lanes::dot(post_weights, post_betahat);
    let mut variance = 0.0;
    for (i, left_weight) in post_weights.iter().enumerate() {
        for (j, right_weight) in post_weights.iter().enumerate() {
            variance = (left_weight * right_weight)
                .mul_add(input.covariance[post_offset + i][post_offset + j], variance);
        }
    }
    let se = variance.max(0.0).sqrt();
    Ok(HonestOriginalConfidenceSet {
        estimate,
        se,
        ci: normal_interval(estimate, se, inference.confidence_level),
    })
}

pub(in crate::sensitivity) fn compute_relative_magnitude_family_identified_set(
    input: &HonestEventStudyInput,
    post_weights: &[f64],
    mbar: f64,
    family: RelativeMagnitudeFamily,
    counter: &crate::sensitivity::SolverCounter,
) -> Result<HonestIdentifiedSet, EngineError> {
    validate_relative_magnitude_family_inputs(family, input, &[post_weights], mbar)?;
    let system = RelativeMagnitudeSystem::new(input, family, mbar)?;
    let branch_sets = system.branch_identified_sets(input, post_weights, counter)?;
    Ok(global_identified_set_from_branch_identified_sets(
        &branch_sets,
    ))
}

/// Identified set of the functional $l^\top \tau_{\text{post}}$ (weights `post_weights`) under $\Delta^{RM}(\bar M)$.
///
/// `post_weights` has one weight per post period, finite and not all zero.
/// `mbar` is finite and non-negative. The set is the union over the
/// restriction's branches of the range of the functional that satisfies the
/// constraints and the pre-period coefficients. If no branch is feasible the
/// set is empty and both bounds are NaN.
///
/// # Errors
/// Returns an error if the input is invalid, `post_weights` or `mbar` is
/// invalid, there are too few pre-periods, or a branch program fails.
#[cfg(test)]
pub fn compute_relative_magnitude_identified_set(
    input: &HonestEventStudyInput,
    post_weights: &[f64],
    mbar: f64,
) -> Result<HonestIdentifiedSet, EngineError> {
    compute_relative_magnitude_identified_set_counted(
        input,
        post_weights,
        mbar,
        &crate::sensitivity::SolverCounter::new(),
    )
}

pub(in crate::sensitivity) fn compute_relative_magnitude_identified_set_counted(
    input: &HonestEventStudyInput,
    post_weights: &[f64],
    mbar: f64,
    counter: &crate::sensitivity::SolverCounter,
) -> Result<HonestIdentifiedSet, EngineError> {
    compute_relative_magnitude_family_identified_set(
        input,
        post_weights,
        mbar,
        RelativeMagnitudeFamily::Base,
        counter,
    )
}

/// Conditional confidence set of the functional $l^\top \tau_{\text{post}}$ (weights `post_weights`) under
/// $\Delta^{RM}(\bar M)$, with the settings of
/// [`RelativeMagnitudeConfidenceSetConfig::from_inference`].
///
/// The set is the range of accepted values on a grid of 1,000 equally spaced
/// points, so its ends are grid points. The grid spans the identified set and
/// the original estimate, widened by 20 standard errors on each side.
///
/// # Errors
/// Returns an error if the input, `post_weights` or `mbar` is invalid, or if no
/// grid point is accepted.
#[cfg(test)]
pub fn compute_relative_magnitude_confidence_set(
    input: &HonestEventStudyInput,
    post_weights: &[f64],
    mbar: f64,
    inference: InferenceConfig,
) -> Result<HonestConditionalConfidenceSet, EngineError> {
    compute_relative_magnitude_confidence_set_counted(
        input,
        post_weights,
        mbar,
        inference,
        &crate::sensitivity::SolverCounter::new(),
    )
}

#[cfg(test)]
pub(in crate::sensitivity) fn compute_relative_magnitude_confidence_set_counted(
    input: &HonestEventStudyInput,
    post_weights: &[f64],
    mbar: f64,
    inference: InferenceConfig,
    counter: &crate::sensitivity::SolverCounter,
) -> Result<HonestConditionalConfidenceSet, EngineError> {
    compute_relative_magnitude_confidence_set_with_config_counted(
        input,
        post_weights,
        mbar,
        inference,
        RelativeMagnitudeConfidenceSetConfig::from_inference(
            inference,
            crate::sensitivity::LeastFavorableSimulation::new(1_000, 0),
        ),
        counter,
    )
}

/// [`compute_relative_magnitude_confidence_set`] with the hybrid settings given
/// in `config`.
///
/// `config.hybrid_kappa` must lie in $\lbrack 0, \alpha \rbrack$ and
/// `config.least_favorable_draws` must be positive.
///
/// # Errors
/// Returns an error if `config` fails validation, if the input, `post_weights`
/// or `mbar` is invalid, or if no grid point is accepted.
#[cfg(test)]
pub(crate) fn compute_relative_magnitude_confidence_set_with_config(
    input: &HonestEventStudyInput,
    post_weights: &[f64],
    mbar: f64,
    inference: InferenceConfig,
    config: RelativeMagnitudeConfidenceSetConfig,
) -> Result<HonestConditionalConfidenceSet, EngineError> {
    compute_relative_magnitude_confidence_set_with_config_counted(
        input,
        post_weights,
        mbar,
        inference,
        config,
        &crate::sensitivity::SolverCounter::new(),
    )
}

pub(in crate::sensitivity) fn compute_relative_magnitude_confidence_set_with_config_counted(
    input: &HonestEventStudyInput,
    post_weights: &[f64],
    mbar: f64,
    inference: InferenceConfig,
    config: RelativeMagnitudeConfidenceSetConfig,
    counter: &crate::sensitivity::SolverCounter,
) -> Result<HonestConditionalConfidenceSet, EngineError> {
    let original = compute_original_confidence_set(input, post_weights, inference)?;
    compute_relative_magnitude_sets(
        input,
        post_weights,
        mbar,
        inference,
        config,
        &original,
        counter,
    )
    .map(|(_, conditional)| conditional)
}

/// The identified set and the conditional confidence set of one functional
/// under $\Delta^{RM}(\bar M)$, around its confidence set `original` under exact
/// parallel trends.
pub(in crate::sensitivity) fn compute_relative_magnitude_sets(
    input: &HonestEventStudyInput,
    post_weights: &[f64],
    mbar: f64,
    inference: InferenceConfig,
    config: RelativeMagnitudeConfidenceSetConfig,
    original: &HonestOriginalConfidenceSet,
    counter: &crate::sensitivity::SolverCounter,
) -> Result<(HonestIdentifiedSet, HonestConditionalConfidenceSet), EngineError> {
    let family = RelativeMagnitudeFamily::Base;
    validate_relative_magnitude_family_inputs(family, input, &[post_weights], mbar)?;
    config.validate(inference)?;
    let system = RelativeMagnitudeSystem::new(input, family, mbar)?;
    let identified = global_identified_set_from_branch_identified_sets(
        &system.branch_identified_sets(input, post_weights, counter)?,
    );
    let targets = prepare_targets(std::slice::from_ref(&system), &[post_weights], config)?;
    let target = targets.first().and_then(|targets| targets.first());
    let conditional = system.confidence_set(
        target.ok_or(EngineError::Internal("a system without its target"))?,
        inference,
        config,
        original,
        &identified,
        SearchStart::Estimate,
        counter,
    )?;
    Ok((identified, conditional))
}

/// Identified set of the functional $l^\top \tau_{\text{post}}$ (weights `post_weights`) under $\Delta^{RM}(\bar M)$
/// with a monotonicity restriction given by `monotonicity_direction`.
///
/// `post_weights` has one weight per post period, finite and not all zero.
/// `mbar` is finite and non-negative. The set is the union over the
/// restriction's branches of the range of the functional that satisfies the
/// constraints and the pre-period coefficients. If no branch is feasible the
/// set is empty and both bounds are NaN.
///
/// # Errors
/// Returns an error if the input is invalid, `post_weights` or `mbar` is
/// invalid, there are too few pre-periods, or a branch program fails.
#[cfg(test)]
pub fn compute_monotone_relative_magnitude_identified_set(
    input: &HonestEventStudyInput,
    post_weights: &[f64],
    mbar: f64,
    monotonicity_direction: HonestMonotonicityDirection,
) -> Result<HonestIdentifiedSet, EngineError> {
    compute_monotone_relative_magnitude_identified_set_counted(
        input,
        post_weights,
        mbar,
        monotonicity_direction,
        &crate::sensitivity::SolverCounter::new(),
    )
}

#[cfg(test)]
pub(in crate::sensitivity) fn compute_monotone_relative_magnitude_identified_set_counted(
    input: &HonestEventStudyInput,
    post_weights: &[f64],
    mbar: f64,
    monotonicity_direction: HonestMonotonicityDirection,
    counter: &crate::sensitivity::SolverCounter,
) -> Result<HonestIdentifiedSet, EngineError> {
    compute_relative_magnitude_family_identified_set(
        input,
        post_weights,
        mbar,
        RelativeMagnitudeFamily::MonotoneBase(monotonicity_direction),
        counter,
    )
}

/// Identified set of the functional $l^\top \tau_{\text{post}}$ (weights `post_weights`) under $\Delta^{SDRM}(\bar M)$,
/// where the bound is on deviations from a linear trend.
///
/// `post_weights` has one weight per post period, finite and not all zero.
/// `mbar` is finite and non-negative. Needs at least two pre-periods. The set
/// is the union over the restriction's branches of the range of the functional
/// that satisfies the constraints and the pre-period coefficients. If no branch
/// is feasible the set is empty and both bounds are NaN.
///
/// # Errors
/// Returns an error if the input is invalid, `post_weights` or `mbar` is
/// invalid, there are too few pre-periods, or a branch program fails.
#[cfg(test)]
pub fn compute_linear_trend_relative_magnitude_identified_set(
    input: &HonestEventStudyInput,
    post_weights: &[f64],
    mbar: f64,
) -> Result<HonestIdentifiedSet, EngineError> {
    compute_linear_trend_relative_magnitude_identified_set_counted(
        input,
        post_weights,
        mbar,
        &crate::sensitivity::SolverCounter::new(),
    )
}

#[cfg(test)]
pub(in crate::sensitivity) fn compute_linear_trend_relative_magnitude_identified_set_counted(
    input: &HonestEventStudyInput,
    post_weights: &[f64],
    mbar: f64,
    counter: &crate::sensitivity::SolverCounter,
) -> Result<HonestIdentifiedSet, EngineError> {
    compute_relative_magnitude_family_identified_set(
        input,
        post_weights,
        mbar,
        RelativeMagnitudeFamily::Linear,
        counter,
    )
}

/// Identified set of the functional $l^\top \tau_{\text{post}}$ (weights `post_weights`) under $\Delta^{SDRM}(\bar M)$
/// with a sign restriction on the bias given by `bias_direction`.
///
/// `post_weights` has one weight per post period, finite and not all zero.
/// `mbar` is finite and non-negative. Needs at least two pre-periods. The set
/// is the union over the restriction's branches of the range of the functional
/// that satisfies the constraints and the pre-period coefficients. If no branch
/// is feasible the set is empty and both bounds are NaN.
///
/// # Errors
/// Returns an error if the input is invalid, `post_weights` or `mbar` is
/// invalid, there are too few pre-periods, or a branch program fails.
#[cfg(test)]
pub fn compute_signed_linear_trend_relative_magnitude_identified_set(
    input: &HonestEventStudyInput,
    post_weights: &[f64],
    mbar: f64,
    bias_direction: HonestBiasDirection,
) -> Result<HonestIdentifiedSet, EngineError> {
    compute_signed_linear_trend_relative_magnitude_identified_set_counted(
        input,
        post_weights,
        mbar,
        bias_direction,
        &crate::sensitivity::SolverCounter::new(),
    )
}

#[cfg(test)]
pub(in crate::sensitivity) fn compute_signed_linear_trend_relative_magnitude_identified_set_counted(
    input: &HonestEventStudyInput,
    post_weights: &[f64],
    mbar: f64,
    bias_direction: HonestBiasDirection,
    counter: &crate::sensitivity::SolverCounter,
) -> Result<HonestIdentifiedSet, EngineError> {
    compute_relative_magnitude_family_identified_set(
        input,
        post_weights,
        mbar,
        RelativeMagnitudeFamily::SignedLinear(bias_direction),
        counter,
    )
}

/// Identified set of the functional $l^\top \tau_{\text{post}}$ (weights `post_weights`) under $\Delta^{SDRM}(\bar M)$
/// with a monotonicity restriction given by `monotonicity_direction`.
///
/// `post_weights` has one weight per post period, finite and not all zero.
/// `mbar` is finite and non-negative. Needs at least two pre-periods. The set
/// is the union over the restriction's branches of the range of the functional
/// that satisfies the constraints and the pre-period coefficients. If no branch
/// is feasible the set is empty and both bounds are NaN.
///
/// # Errors
/// Returns an error if the input is invalid, `post_weights` or `mbar` is
/// invalid, there are too few pre-periods, or a branch program fails.
#[cfg(test)]
pub fn compute_monotone_linear_trend_relative_magnitude_identified_set(
    input: &HonestEventStudyInput,
    post_weights: &[f64],
    mbar: f64,
    monotonicity_direction: HonestMonotonicityDirection,
) -> Result<HonestIdentifiedSet, EngineError> {
    compute_monotone_linear_trend_relative_magnitude_identified_set_counted(
        input,
        post_weights,
        mbar,
        monotonicity_direction,
        &crate::sensitivity::SolverCounter::new(),
    )
}

#[cfg(test)]
pub(in crate::sensitivity) fn compute_monotone_linear_trend_relative_magnitude_identified_set_counted(
    input: &HonestEventStudyInput,
    post_weights: &[f64],
    mbar: f64,
    monotonicity_direction: HonestMonotonicityDirection,
    counter: &crate::sensitivity::SolverCounter,
) -> Result<HonestIdentifiedSet, EngineError> {
    compute_relative_magnitude_family_identified_set(
        input,
        post_weights,
        mbar,
        RelativeMagnitudeFamily::MonotoneLinear(monotonicity_direction),
        counter,
    )
}
