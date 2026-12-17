use crate::sensitivity::EngineError;
use epistat_stats::dist::normal;

use super::linear_algebra::{diag_sqrt, dot, linear_grid, mat_vec_mul_into, sandwich_covariance};
use super::relative_magnitude::conditional_confidence_set::{
    RelativeMagnitudeSystem, SearchStart, global_identified_set_from_branch_identified_sets,
    prepare_targets,
};
use super::relative_magnitude::{
    RelativeMagnitudeFamily, compute_original_confidence_set,
    compute_relative_magnitude_family_identified_set, validate_relative_magnitude_family_inputs,
};
use super::smoothness::build_smoothness_constraint_matrix;
use super::smoothness::least_favorable_intervals::{FlciFrontier, SmoothnessFlciConfig};
use super::solver_tally::SolverCounts;
use super::{
    HonestBiasDirection, HonestConditionalConfidenceSet, HonestEventStudyInput,
    HonestIdentifiedSet, HonestMonotonicityDirection, HonestRelativeMagnitudeBound,
    LeastFavorableSimulation, RelativeMagnitudeConfidenceSetConfig, RelativeMagnitudeHybrid,
    SmoothnessConfidenceSetConfig, SmoothnessHybrid,
};
use rayon::prelude::*;

use crate::util::InferenceConfig;
use crate::util::validate_confidence_level;

/// Method behind a sensitivity summary row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SensitivitySummaryMethod {
    /// Fixed-length confidence interval. Supported for smoothness restrictions
    /// only, and it does not apply a sign or monotonicity restriction.
    Flci,
    /// Conditional confidence set without a hybrid first stage (ARP only).
    Conditional,
    /// Conditional confidence set with a fixed-length-interval first stage
    /// (`SmoothnessHybrid::Flci`). Available only for smoothness restrictions.
    ConditionalFlci,
    /// Conditional confidence set with a least-favorable first stage. Available
    /// for smoothness and relative-magnitude restrictions.
    ConditionalLeastFavorable,
}

/// One interval of a sensitivity summary.
#[derive(Debug, Clone, PartialEq)]
pub struct SensitivitySummaryRow {
    /// Lower end of the confidence set.
    pub lb: f64,
    /// Upper end of the confidence set.
    pub ub: f64,
    /// Method that produced the interval.
    pub method: SensitivitySummaryMethod,
    /// Name of the restriction class in `HonestDiD` notation, such as `DeltaSD`,
    /// `DeltaSDPB` or `DeltaRMI`. The suffix letters give the bound
    /// (`SDRM` for a relative-magnitude bound on linear-trend deviations) and
    /// the sign (`PB`, `NB`) or monotonicity (`I`, `D`) restriction.
    pub delta: &'static str,
    /// Name of the sensitivity parameter: $M$ for smoothness, $\bar M$ for
    /// relative magnitude.
    pub sensitivity_name: &'static str,
    /// Value of the sensitivity parameter at which the row was computed.
    pub sensitivity_value: f64,
    /// Identified set at this row's sensitivity value, which the interval was
    /// built around. `Some` on relative-magnitude rows and `None` on
    /// smoothness rows, which do not compute it.
    pub identified: Option<HonestIdentifiedSet>,
    /// The programs the row's interval depends on that needed the retry or
    /// ended `AlmostSolved`, shared programs such as the fixed-length
    /// frontier included.
    pub solver: SolverCounts,
}

/// Robust intervals over a range of sensitivity values.
#[derive(Debug, Clone, PartialEq)]
pub struct SensitivitySummary {
    /// One row per sensitivity value, in the order of the values.
    pub rows: Vec<SensitivitySummaryRow>,
    /// Conic programs that needed the retry with looser tolerances, and programs
    /// that ended `AlmostSolved`, while the summary was computed. See
    /// [`SolverCounts`]. A summary from `summarize_relative_magnitude_sensitivity_many`
    /// carries the counts of the whole call.
    pub solver: SolverCounts,
}

/// The smoothness class: `DeltaSD` alone, or with a sign or a monotonicity
/// restriction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SmoothnessVariant {
    Base,
    Signed(HonestBiasDirection),
    Monotone(HonestMonotonicityDirection),
}

impl SmoothnessVariant {
    fn new(
        bias_direction: Option<HonestBiasDirection>,
        monotonicity_direction: Option<HonestMonotonicityDirection>,
    ) -> Result<Self, EngineError> {
        match (bias_direction, monotonicity_direction) {
            (Some(_), Some(_)) => Err(EngineError::Unsupported(
                "a sign and a monotonicity restriction together",
            )),
            (None, None) => Ok(Self::Base),
            (Some(direction), None) => Ok(Self::Signed(direction)),
            (None, Some(direction)) => Ok(Self::Monotone(direction)),
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::Base => "DeltaSD",
            Self::Signed(HonestBiasDirection::Positive) => "DeltaSDPB",
            Self::Signed(HonestBiasDirection::Negative) => "DeltaSDNB",
            Self::Monotone(HonestMonotonicityDirection::Increasing) => "DeltaSDI",
            Self::Monotone(HonestMonotonicityDirection::Decreasing) => "DeltaSDD",
        }
    }
}

const fn default_smoothness_method(
    bias_direction: Option<HonestBiasDirection>,
    monotonicity_direction: Option<HonestMonotonicityDirection>,
) -> SensitivitySummaryMethod {
    if bias_direction.is_some() || monotonicity_direction.is_some() {
        SensitivitySummaryMethod::ConditionalFlci
    } else {
        SensitivitySummaryMethod::Flci
    }
}

fn validate_api_inputs(
    input: &HonestEventStudyInput,
    post_weights: &[f64],
    inference: InferenceConfig,
) -> Result<(), EngineError> {
    input.validate()?;
    if !validate_confidence_level(inference.confidence_level) {
        return Err(EngineError::domain(
            "confidence level",
            inference.confidence_level,
            "(0, 1)",
        ));
    }
    if post_weights.len() != input.num_post_periods() {
        return Err(EngineError::length(
            "target weights",
            input.num_post_periods(),
            post_weights.len(),
        ));
    }
    EngineError::check_finite("target weights", post_weights)?;
    if post_weights.iter().all(|weight| weight.abs() <= 1e-12) {
        return Err(EngineError::all_zero("target weights"));
    }
    Ok(())
}

/// Upper end of the default grid of $M$ values: the largest over the
/// pre-treatment second differences $d_j$, the reference period's 0 among the
/// differenced values, of $\lvert d_j \rvert + z \thinspace \mathrm{se}(d_j)$,
/// with $z$ the $1 - \alpha$ quantile of the standard normal, floored at 0.
///
/// # Errors
/// Returns an error if the event-study input is invalid, has fewer than two
/// pre-periods, or `alpha` is outside $\lbrack 0, 1)$.
pub fn estimate_smoothness_upper_bound_from_pretrends(
    input: &HonestEventStudyInput,
    alpha: f64,
) -> Result<f64, EngineError> {
    input.validate()?;
    let num_pre = input.num_pre_periods();
    if num_pre <= 1 {
        return Err(EngineError::length(
            "pre-treatment coefficients, at least",
            2,
            num_pre,
        ));
    }
    if !(0.0..1.0).contains(&alpha) {
        return Err(EngineError::domain("alpha", alpha, "(0, 1)"));
    }
    let constraint_matrix = build_smoothness_constraint_matrix(num_pre, 0, false);
    let pre_coef = &input.betahat[..num_pre];
    let pre_sigma: Vec<Vec<f64>> = input.covariance[..num_pre]
        .iter()
        .map(|row| row[..num_pre].to_vec())
        .collect();
    let mut diffs = Vec::with_capacity(constraint_matrix.len());
    mat_vec_mul_into(&constraint_matrix, pre_coef, &mut diffs);
    let sigma_diffs = sandwich_covariance(&constraint_matrix, &pre_sigma);
    let se_diffs = diag_sqrt(&sigma_diffs);
    let z = normal::quantile(1.0 - alpha);
    Ok(diffs
        .iter()
        .zip(se_diffs.iter())
        .map(|(diff, se)| diff + z * se)
        .fold(0.0_f64, f64::max))
}

pub(crate) fn default_smoothness_m_values(
    input: &HonestEventStudyInput,
) -> Result<Vec<f64>, EngineError> {
    let num_pre = input.num_pre_periods();
    if num_pre == 0 {
        return Err(EngineError::empty("pre-treatment coefficients"));
    }
    let upper = if num_pre == 1 {
        input.covariance[0][0].max(0.0).sqrt()
    } else {
        estimate_smoothness_upper_bound_from_pretrends(input, 0.05)?
    };
    Ok(linear_grid(0.0, upper.max(0.0), 10))
}

pub(crate) fn default_relative_magnitude_mbar_values() -> Vec<f64> {
    linear_grid(0.0, 2.0, 10)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RelativeMagnitudeApiVariant {
    Base,
    SignedBase(HonestBiasDirection),
    MonotoneBase(HonestMonotonicityDirection),
    Linear,
    SignedLinear(HonestBiasDirection),
    MonotoneLinear(HonestMonotonicityDirection),
}

impl RelativeMagnitudeApiVariant {
    fn from_wrapper_options(
        bound: HonestRelativeMagnitudeBound,
        bias_direction: Option<HonestBiasDirection>,
        monotonicity_direction: Option<HonestMonotonicityDirection>,
    ) -> Result<Self, EngineError> {
        match (bound, bias_direction, monotonicity_direction) {
            (_, Some(_), Some(_)) => Err(EngineError::Unsupported(
                "a sign and a monotonicity restriction together",
            )),
            (HonestRelativeMagnitudeBound::ParallelTrendsDeviation, None, None) => Ok(Self::Base),
            (HonestRelativeMagnitudeBound::ParallelTrendsDeviation, Some(direction), None) => {
                Ok(Self::SignedBase(direction))
            }
            (HonestRelativeMagnitudeBound::ParallelTrendsDeviation, None, Some(direction)) => {
                Ok(Self::MonotoneBase(direction))
            }
            (HonestRelativeMagnitudeBound::LinearTrendDeviation, None, None) => Ok(Self::Linear),
            (HonestRelativeMagnitudeBound::LinearTrendDeviation, Some(direction), None) => {
                Ok(Self::SignedLinear(direction))
            }
            (HonestRelativeMagnitudeBound::LinearTrendDeviation, None, Some(direction)) => {
                Ok(Self::MonotoneLinear(direction))
            }
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::Base => "DeltaRM",
            Self::SignedBase(HonestBiasDirection::Positive) => "DeltaRMPB",
            Self::SignedBase(HonestBiasDirection::Negative) => "DeltaRMNB",
            Self::MonotoneBase(HonestMonotonicityDirection::Increasing) => "DeltaRMI",
            Self::MonotoneBase(HonestMonotonicityDirection::Decreasing) => "DeltaRMD",
            Self::Linear => "DeltaSDRM",
            Self::SignedLinear(HonestBiasDirection::Positive) => "DeltaSDRMPB",
            Self::SignedLinear(HonestBiasDirection::Negative) => "DeltaSDRMNB",
            Self::MonotoneLinear(HonestMonotonicityDirection::Increasing) => "DeltaSDRMI",
            Self::MonotoneLinear(HonestMonotonicityDirection::Decreasing) => "DeltaSDRMD",
        }
    }

    /// The internal family this wrapper variant names.
    const fn family(self) -> RelativeMagnitudeFamily {
        match self {
            Self::Base => RelativeMagnitudeFamily::Base,
            Self::SignedBase(direction) => RelativeMagnitudeFamily::SignedBase(direction),
            Self::MonotoneBase(direction) => RelativeMagnitudeFamily::MonotoneBase(direction),
            Self::Linear => RelativeMagnitudeFamily::Linear,
            Self::SignedLinear(direction) => RelativeMagnitudeFamily::SignedLinear(direction),
            Self::MonotoneLinear(direction) => RelativeMagnitudeFamily::MonotoneLinear(direction),
        }
    }
}

const fn collect_interval(
    conditional: &HonestConditionalConfidenceSet,
    method: SensitivitySummaryMethod,
    delta: &'static str,
    sensitivity_name: &'static str,
    sensitivity_value: f64,
    identified: Option<HonestIdentifiedSet>,
    solver: SolverCounts,
) -> SensitivitySummaryRow {
    SensitivitySummaryRow {
        lb: conditional.lb,
        ub: conditional.ub,
        method,
        delta,
        sensitivity_name,
        sensitivity_value,
        identified,
        solver,
    }
}

/// Summarize smoothness-based sensitivity intervals over an $M$ grid for one
/// post-treatment functional.
///
/// `post_weights` has one weight per post period. `method` defaults to
/// `Flci` without a sign or monotonicity restriction and to `ConditionalFlci`
/// with one. `m_values` defaults to ten equally spaced values from 0 to the
/// bound of [`estimate_smoothness_upper_bound_from_pretrends`] at `alpha =
/// 0.05` (the standard error of the pre-period coefficient with one pre
/// period). At most one of `bias_direction` and `monotonicity_direction` may be
/// given. The least-favorable simulation uses its default settings.
///
/// # Errors
/// Returns an error if the event-study input is invalid, the wrapper options
/// are inconsistent, or any underlying identified-set / confidence-set solve
/// fails.
#[cfg(test)]
pub fn summarize_smoothness_sensitivity(
    input: &HonestEventStudyInput,
    inference: InferenceConfig,
    post_weights: &[f64],
    method: Option<SensitivitySummaryMethod>,
    m_values: Option<&[f64]>,
    bias_direction: Option<HonestBiasDirection>,
    monotonicity_direction: Option<HonestMonotonicityDirection>,
) -> Result<SensitivitySummary, EngineError> {
    summarize_smoothness_sensitivity_counted(
        input,
        inference,
        post_weights,
        method,
        m_values,
        bias_direction,
        monotonicity_direction,
        crate::sensitivity::LeastFavorableSimulation::new(1_000, 0),
        &crate::sensitivity::SolverCounter::new(),
    )
}

/// Same as [`summarize_smoothness_sensitivity`], with explicit least-favorable simulation settings.
///
/// # Errors
/// Returns an error under the conditions of [`summarize_smoothness_sensitivity`], or if `simulation` is
/// invalid.
#[cfg(test)]
pub(crate) fn summarize_smoothness_sensitivity_with_simulation(
    input: &HonestEventStudyInput,
    inference: InferenceConfig,
    post_weights: &[f64],
    method: Option<SensitivitySummaryMethod>,
    m_values: Option<&[f64]>,
    bias_direction: Option<HonestBiasDirection>,
    monotonicity_direction: Option<HonestMonotonicityDirection>,
    simulation: LeastFavorableSimulation,
) -> Result<SensitivitySummary, EngineError> {
    simulation.validate()?;
    summarize_smoothness_sensitivity_counted(
        input,
        inference,
        post_weights,
        method,
        m_values,
        bias_direction,
        monotonicity_direction,
        simulation,
        &crate::sensitivity::SolverCounter::new(),
    )
}

pub(crate) fn summarize_smoothness_sensitivity_counted(
    input: &HonestEventStudyInput,
    inference: InferenceConfig,
    post_weights: &[f64],
    method: Option<SensitivitySummaryMethod>,
    m_values: Option<&[f64]>,
    bias_direction: Option<HonestBiasDirection>,
    monotonicity_direction: Option<HonestMonotonicityDirection>,
    simulation: LeastFavorableSimulation,
    counter: &crate::sensitivity::SolverCounter,
) -> Result<SensitivitySummary, EngineError> {
    validate_api_inputs(input, post_weights, inference)?;
    let variant = SmoothnessVariant::new(bias_direction, monotonicity_direction)?;
    let delta = variant.label();
    let method =
        method.unwrap_or_else(|| default_smoothness_method(bias_direction, monotonicity_direction));
    let hybrid = match method {
        SensitivitySummaryMethod::Flci => None,
        SensitivitySummaryMethod::Conditional => Some(SmoothnessHybrid::ArpOnly),
        SensitivitySummaryMethod::ConditionalFlci => Some(SmoothnessHybrid::Flci),
        SensitivitySummaryMethod::ConditionalLeastFavorable => {
            Some(SmoothnessHybrid::LeastFavorable)
        }
    };
    let m_values = match m_values {
        Some(values) => values.to_vec(),
        None => default_smoothness_m_values(input)?,
    };
    for &m in &m_values {
        if !m.is_finite() || m < 0.0 {
            return Err(EngineError::domain("M", m, "finite and non-negative"));
        }
    }
    // The programs of the fixed-length interval do not depend on M.
    let frontier_counter = counter.child();
    let frontier = match hybrid {
        None | Some(SmoothnessHybrid::Flci) => Some(FlciFrontier::new(
            input,
            post_weights,
            SmoothnessFlciConfig::default_for_production(),
            &frontier_counter,
        )?),
        Some(SmoothnessHybrid::ArpOnly | SmoothnessHybrid::LeastFavorable) => None,
    };
    let frontier_counts = frontier_counter.counts();
    let frontier = frontier.as_ref();
    let rows = m_values
        .into_par_iter()
        .map(|m| {
            let counter = &counter.child();
            let row = match hybrid {
                None => {
                    let (weights, half_length) = frontier
                        .ok_or(EngineError::Internal("a missing fixed-length frontier"))?
                        .shortest(m, inference.confidence_level)?;
                    let center = dot(&weights, &input.betahat);
                    SensitivitySummaryRow {
                        lb: center - half_length,
                        ub: center + half_length,
                        method,
                        delta,
                        sensitivity_name: "M",
                        sensitivity_value: m,
                        identified: None,
                        solver: frontier_counts,
                    }
                }
                Some(hybrid) => {
                    let config = SmoothnessConfidenceSetConfig {
                        hybrid,
                        ..SmoothnessConfidenceSetConfig::from_inference(inference)
                    };
                    let conditional = match variant {
                        SmoothnessVariant::Base => crate::sensitivity::smoothness::compute_smoothness_confidence_set_with_config_counted(
                            input,
                            post_weights,
                            m,
                            inference,
                            config, simulation, frontier, counter,
                        )?,
                        SmoothnessVariant::Signed(direction) => {
                            crate::sensitivity::smoothness::compute_signed_smoothness_confidence_set_with_config_counted(
                                input,
                                post_weights,
                                m,
                                direction,
                                inference,
                                config, simulation, frontier, counter,
                            )?
                        }
                        SmoothnessVariant::Monotone(direction) => {
                            crate::sensitivity::smoothness::compute_monotone_smoothness_confidence_set_with_config_counted(
                                input,
                                post_weights,
                                m,
                                direction,
                                inference,
                                config, simulation, frontier, counter,
                            )?
                        }
                    };
                    let solver = if frontier.is_some() {
                        counter.counts().plus(frontier_counts)
                    } else {
                        counter.counts()
                    };
                    collect_interval(&conditional, method, delta, "M", m, None, solver)
                }
            };
            Ok(row)
        })
        .collect::<Vec<Result<_, EngineError>>>()
        .into_iter()
        .collect::<Result<Vec<_>, EngineError>>()?;
    Ok(SensitivitySummary {
        rows,
        solver: counter.counts(),
    })
}

/// Summarize relative-magnitude sensitivity intervals over an $\bar M$ grid for
/// one post-treatment functional.
///
/// This is [`summarize_relative_magnitude_sensitivity_many`] with a single
/// functional. `post_weights` has one weight per post period. `method` defaults
/// to `ConditionalLeastFavorable` and may be only that or `Conditional`.
/// `mbar_values` defaults to ten equally spaced values from 0 to 2. `bound`
/// defaults to [`HonestRelativeMagnitudeBound::ParallelTrendsDeviation`]. At
/// most one of `bias_direction` and `monotonicity_direction` may be given.
///
/// # Errors
/// Returns an error if the event-study input is invalid, the wrapper options
/// are inconsistent, or any underlying identified-set / confidence-set solve
/// fails.
#[cfg(test)]
pub fn summarize_relative_magnitude_sensitivity(
    input: &HonestEventStudyInput,
    inference: InferenceConfig,
    post_weights: &[f64],
    method: Option<SensitivitySummaryMethod>,
    mbar_values: Option<&[f64]>,
    bound: Option<HonestRelativeMagnitudeBound>,
    bias_direction: Option<HonestBiasDirection>,
    monotonicity_direction: Option<HonestMonotonicityDirection>,
) -> Result<SensitivitySummary, EngineError> {
    summarize_relative_magnitude_sensitivity_counted(
        input,
        inference,
        post_weights,
        method,
        mbar_values,
        bound,
        bias_direction,
        monotonicity_direction,
        crate::sensitivity::LeastFavorableSimulation::new(1_000, 0),
        &crate::sensitivity::SolverCounter::new(),
    )
}

/// Same as [`summarize_relative_magnitude_sensitivity`], with explicit least-favorable simulation settings.
///
/// # Errors
/// Returns an error under the conditions of [`summarize_relative_magnitude_sensitivity`], or if `simulation` is
/// invalid.
#[cfg(test)]
pub(crate) fn summarize_relative_magnitude_sensitivity_with_simulation(
    input: &HonestEventStudyInput,
    inference: InferenceConfig,
    post_weights: &[f64],
    method: Option<SensitivitySummaryMethod>,
    mbar_values: Option<&[f64]>,
    bound: Option<HonestRelativeMagnitudeBound>,
    bias_direction: Option<HonestBiasDirection>,
    monotonicity_direction: Option<HonestMonotonicityDirection>,
    simulation: LeastFavorableSimulation,
) -> Result<SensitivitySummary, EngineError> {
    simulation.validate()?;
    summarize_relative_magnitude_sensitivity_counted(
        input,
        inference,
        post_weights,
        method,
        mbar_values,
        bound,
        bias_direction,
        monotonicity_direction,
        simulation,
        &crate::sensitivity::SolverCounter::new(),
    )
}

#[cfg(test)]
pub(in crate::sensitivity) fn summarize_relative_magnitude_sensitivity_counted(
    input: &HonestEventStudyInput,
    inference: InferenceConfig,
    post_weights: &[f64],
    method: Option<SensitivitySummaryMethod>,
    mbar_values: Option<&[f64]>,
    bound: Option<HonestRelativeMagnitudeBound>,
    bias_direction: Option<HonestBiasDirection>,
    monotonicity_direction: Option<HonestMonotonicityDirection>,
    simulation: LeastFavorableSimulation,
    counter: &crate::sensitivity::SolverCounter,
) -> Result<SensitivitySummary, EngineError> {
    let mut summaries = summarize_relative_magnitude_sensitivity_many_counted(
        input,
        inference,
        &[post_weights],
        method,
        mbar_values,
        bound,
        bias_direction,
        monotonicity_direction,
        simulation,
        counter,
    )?;
    Ok(summaries.remove(0))
}

/// Summarize relative-magnitude sensitivity intervals over an $\bar M$ grid for
/// several post-treatment functionals of one event study, in the order given.
///
/// Each entry of `functionals` has one weight per post period. The functionals
/// share the branch constraint matrices and the ARP covariances at each $\bar M$
/// and the draws of the least-favorable critical values that are simulated,
/// which are computed once. The functionals and the values of $\bar M$ run in parallel. The other arguments are as
/// in [`summarize_relative_magnitude_sensitivity`]. The `solver` counts of each
/// returned summary cover the whole call.
///
/// # Errors
/// Returns an error if the event-study input is invalid for any functional,
/// the wrapper options are inconsistent, or any underlying identified-set /
/// confidence-set solve fails.
#[cfg(test)]
pub fn summarize_relative_magnitude_sensitivity_many(
    input: &HonestEventStudyInput,
    inference: InferenceConfig,
    functionals: &[&[f64]],
    method: Option<SensitivitySummaryMethod>,
    mbar_values: Option<&[f64]>,
    bound: Option<HonestRelativeMagnitudeBound>,
    bias_direction: Option<HonestBiasDirection>,
    monotonicity_direction: Option<HonestMonotonicityDirection>,
) -> Result<Vec<SensitivitySummary>, EngineError> {
    summarize_relative_magnitude_sensitivity_many_counted(
        input,
        inference,
        functionals,
        method,
        mbar_values,
        bound,
        bias_direction,
        monotonicity_direction,
        crate::sensitivity::LeastFavorableSimulation::new(1_000, 0),
        &crate::sensitivity::SolverCounter::new(),
    )
}

/// Same as [`summarize_relative_magnitude_sensitivity_many`], with explicit least-favorable simulation settings.
///
/// # Errors
/// Returns an error under the conditions of [`summarize_relative_magnitude_sensitivity_many`], or if `simulation` is
/// invalid.
#[cfg(test)]
pub(crate) fn summarize_relative_magnitude_sensitivity_many_with_simulation(
    input: &HonestEventStudyInput,
    inference: InferenceConfig,
    functionals: &[&[f64]],
    method: Option<SensitivitySummaryMethod>,
    mbar_values: Option<&[f64]>,
    bound: Option<HonestRelativeMagnitudeBound>,
    bias_direction: Option<HonestBiasDirection>,
    monotonicity_direction: Option<HonestMonotonicityDirection>,
    simulation: LeastFavorableSimulation,
) -> Result<Vec<SensitivitySummary>, EngineError> {
    simulation.validate()?;
    summarize_relative_magnitude_sensitivity_many_counted(
        input,
        inference,
        functionals,
        method,
        mbar_values,
        bound,
        bias_direction,
        monotonicity_direction,
        simulation,
        &crate::sensitivity::SolverCounter::new(),
    )
}

pub(crate) fn summarize_relative_magnitude_sensitivity_many_counted(
    input: &HonestEventStudyInput,
    inference: InferenceConfig,
    functionals: &[&[f64]],
    method: Option<SensitivitySummaryMethod>,
    mbar_values: Option<&[f64]>,
    bound: Option<HonestRelativeMagnitudeBound>,
    bias_direction: Option<HonestBiasDirection>,
    monotonicity_direction: Option<HonestMonotonicityDirection>,
    simulation: LeastFavorableSimulation,
    counter: &crate::sensitivity::SolverCounter,
) -> Result<Vec<SensitivitySummary>, EngineError> {
    for post_weights in functionals {
        validate_api_inputs(input, post_weights, inference)?;
    }
    let bound = bound.unwrap_or(HonestRelativeMagnitudeBound::ParallelTrendsDeviation);
    let variant = RelativeMagnitudeApiVariant::from_wrapper_options(
        bound,
        bias_direction,
        monotonicity_direction,
    )?;
    let delta = variant.label();
    let method = method.unwrap_or(SensitivitySummaryMethod::ConditionalLeastFavorable);
    let hybrid = match method {
        SensitivitySummaryMethod::Conditional => RelativeMagnitudeHybrid::ArpOnly,
        SensitivitySummaryMethod::ConditionalLeastFavorable => {
            RelativeMagnitudeHybrid::LeastFavorable
        }
        SensitivitySummaryMethod::Flci | SensitivitySummaryMethod::ConditionalFlci => {
            return Err(EngineError::Unsupported(
                "the FLCI and C-F under the relative-magnitude restriction",
            ));
        }
    };
    let mbar_values = mbar_values.map_or_else(default_relative_magnitude_mbar_values, |values| {
        values.to_vec()
    });
    let config = RelativeMagnitudeConfidenceSetConfig {
        hybrid,
        ..RelativeMagnitudeConfidenceSetConfig::from_inference(inference, simulation)
    };
    config.validate(inference)?;
    let family = variant.family();
    // None of these depends on `Mbar`, so none belongs inside the loop.
    let originals = functionals
        .iter()
        .map(|post_weights| compute_original_confidence_set(input, post_weights, inference))
        .collect::<Result<Vec<_>, EngineError>>()?;
    let systems = mbar_values
        .par_iter()
        .map(|&mbar| {
            validate_relative_magnitude_family_inputs(family, input, functionals, mbar)?;
            RelativeMagnitudeSystem::new(input, family, mbar)
        })
        .collect::<Result<Vec<_>, EngineError>>()?;
    let targets = prepare_targets(&systems, functionals, config)?;
    let row = |(index, at): (usize, usize)| {
        let counter = &counter.child();
        let system = &systems[at];
        let identified = global_identified_set_from_branch_identified_sets(
            &system.branch_identified_sets(input, functionals[index], counter)?,
        );
        let conditional = system
            .confidence_set(
                &targets[at][index],
                inference,
                config,
                &originals[index],
                &identified,
                SearchStart::Estimate,
                counter,
            )
            .or_else(|err| {
                if identified.lb.is_finite() && identified.ub.is_finite() {
                    Err(err)
                } else {
                    Ok(HonestConditionalConfidenceSet {
                        lb: identified.lb,
                        ub: identified.ub,
                    })
                }
            })?;
        Ok(collect_interval(
            &conditional,
            method,
            delta,
            "Mbar",
            system.mbar,
            Some(identified),
            counter.counts(),
        ))
    };
    // One job per functional and Mbar, all on one level.
    let jobs: Vec<(usize, usize)> = (0..functionals.len())
        .flat_map(|index| (0..systems.len()).map(move |at| (index, at)))
        .collect();
    let mut cells = jobs
        .into_par_iter()
        .map(row)
        .collect::<Vec<Result<_, EngineError>>>()
        .into_iter()
        .collect::<Result<Vec<_>, EngineError>>()?
        .into_iter();
    let rows: Vec<Vec<SensitivitySummaryRow>> = functionals
        .iter()
        .map(|_| cells.by_ref().take(systems.len()).collect())
        .collect();
    let solver_counts = counter.counts();
    Ok(rows
        .into_iter()
        .map(|rows| SensitivitySummary {
            rows,
            solver: solver_counts,
        })
        .collect())
}

/// The identified set under the smoothness restriction at `m`, with a sign or
/// a monotonicity restriction, as the summaries compute it.
pub(crate) fn smoothness_identified_set(
    input: &HonestEventStudyInput,
    post_weights: &[f64],
    m: f64,
    bias_direction: Option<HonestBiasDirection>,
    monotonicity_direction: Option<HonestMonotonicityDirection>,
    counter: &crate::sensitivity::SolverCounter,
) -> Result<HonestIdentifiedSet, EngineError> {
    use crate::sensitivity::smoothness::{
        compute_monotone_smoothness_identified_set_counted,
        compute_signed_smoothness_identified_set_counted,
        compute_smoothness_identified_set_counted,
    };
    match SmoothnessVariant::new(bias_direction, monotonicity_direction)? {
        SmoothnessVariant::Signed(direction) => compute_signed_smoothness_identified_set_counted(
            input,
            post_weights,
            m,
            direction,
            counter,
        ),
        SmoothnessVariant::Monotone(direction) => {
            compute_monotone_smoothness_identified_set_counted(
                input,
                post_weights,
                m,
                direction,
                counter,
            )
        }
        SmoothnessVariant::Base => {
            compute_smoothness_identified_set_counted(input, post_weights, m, counter)
        }
    }
}

/// The identified set under the relative-magnitude restriction at `mbar`,
/// with its bound and a sign or a monotonicity restriction, as the summaries
/// compute it.
pub(crate) fn relative_magnitude_identified_set(
    input: &HonestEventStudyInput,
    post_weights: &[f64],
    mbar: f64,
    bound: HonestRelativeMagnitudeBound,
    bias_direction: Option<HonestBiasDirection>,
    monotonicity_direction: Option<HonestMonotonicityDirection>,
    counter: &crate::sensitivity::SolverCounter,
) -> Result<HonestIdentifiedSet, EngineError> {
    let variant = RelativeMagnitudeApiVariant::from_wrapper_options(
        bound,
        bias_direction,
        monotonicity_direction,
    )?;
    compute_relative_magnitude_family_identified_set(
        input,
        post_weights,
        mbar,
        variant.family(),
        counter,
    )
}
