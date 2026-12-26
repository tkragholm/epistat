//! `HonestDiD` sensitivity analysis helpers.
//!
//! This module implements the parts of the Rambachan and Roth sensitivity
//! framework that an event-study robustness analysis needs.
//!
//! Implemented scope:
//! - Original confidence sets for linear functionals of post-treatment
//!   event-study coefficients.
//! - Smoothness-based robustness ($\Delta^{SD}(M)$), with sign and
//!   monotonicity variants.
//! - Exact relative-magnitude identified sets ($\Delta^{RM}(\bar M)$).
//! - Relative-magnitude conditional confidence sets for arbitrary
//!   post-treatment linear functionals $l^\top \tau_{\text{post}}$.
//! - Event-study-facing API helpers that lift the scalar routines onto a typed
//!   event-study coefficient and covariance surface.
//! - Simultaneous joint post-treatment path regions constructed from scalar
//!   `HonestDiD` intervals, either with a conservative Bonferroni correction or
//!   a tighter covariance-aware simulated max-$\lvert t \rvert$ critical value.
//!
//! Limitation:
//! - Joint regions over several post-treatment functionals use a finite set of
//!   directions, optionally grown adaptively, with Bonferroni or simulated
//!   Gaussian calibration. They approximate, and do not reproduce, the full R
//!   `HonestDiD` optimization surface.
//!
//! Mathematical setup:
//! Let $\hat\beta = (\hat\beta_{\text{pre}}, \hat\beta_{\text{post}})$ denote
//! the event-study coefficient vector and $\Sigma$ its covariance matrix. For
//! a post-treatment linear functional $\theta = l^\top \tau_{\text{post}}$,
//! the original confidence set is formed from
//!
//! $$
//! \hat\theta = l^\top \hat\beta_{\text{post}}, \qquad
//! \operatorname{Var}(\hat\theta) = l^\top \Sigma_{\text{post}} l.
//! $$
//!
//! Under $\Delta^{RM}(\bar M)$, each change of the violation $\delta$
//! between adjacent post-treatment periods is bounded by $\bar M$ times the
//! largest such change between adjacent pre-treatment periods, with
//! $\delta_0 = 0$ at the reference period:
//!
//! $$
//! \lvert \delta_{t+1} - \delta_t \rvert \le \bar M \max_{s \lt 0} \lvert \delta_{s+1} - \delta_s \rvert \quad \text{for } t \ge 0.
//! $$
//!
//! The exact identified set implemented here follows the LP construction used
//! by the `HonestDiD` package. The conditional confidence-set path follows the
//! same branch-wise least-favorable hybrid test used there for scalar targets.
//!
//! # References
//!
//! 1. Rambachan A, Roth J. A more credible approach to parallel trends. Rev
//!    Econ Stud 2023;90(5):2555-91. doi:10.1093/restud/rdad018
//! 2. The `HonestDiD` R package, the reference for the implemented
//!    $\Delta^{RM}$ paths.

mod adaptive_grid;
mod api_types;
mod conditional_confidence_sets;
mod conic;
mod error;
mod event_study_assessment;
mod linear_algebra;
mod relative_magnitude;
mod smoothness;
mod solver_tally;
mod summary_api;

pub(crate) use api_types::*;
pub(crate) use error::EngineError;
pub(crate) use event_study_assessment::{
    assess_honest_event_study_directional_region_with_config,
    assess_honest_event_study_joint_path_region_with_config,
    assess_honest_event_study_optimization_surface_region_adaptive_with_config,
    assess_honest_event_study_optimization_surface_region_with_config,
    calibrate_directional_region,
};
#[cfg(test)]
pub(crate) use event_study_assessment::{
    assess_honest_event_study_functional, assess_honest_event_study_functional_with_config,
    assess_honest_event_study_joint_path_region, assess_honest_event_study_period,
    assess_honest_event_study_post_functional, assess_honest_event_study_post_functional_flci,
    assess_honest_event_study_post_functional_flci_with_config,
    assess_honest_event_study_post_functional_multi_flci_with_config,
    assess_honest_event_study_post_functional_with_config,
    compute_honest_event_study_scalar_for_input,
};
pub(crate) use relative_magnitude::compute_original_confidence_set;
#[cfg(test)]
pub(crate) use relative_magnitude::least_favorable_intervals::{
    build_relative_magnitude_flci_problem,
    build_relative_magnitude_multi_flci_problem_with_precomputed_sets,
    compute_relative_magnitude_flci, compute_relative_magnitude_flci_with_config,
    compute_relative_magnitude_multi_flci,
};
pub(crate) use relative_magnitude::least_favorable_intervals::{
    build_relative_magnitude_multi_flci_problem, compute_relative_magnitude_multi_flci_with_config,
};
#[cfg(test)]
pub(crate) use relative_magnitude::{
    compute_linear_trend_relative_magnitude_identified_set,
    compute_monotone_linear_trend_relative_magnitude_identified_set,
    compute_monotone_relative_magnitude_identified_set, compute_relative_magnitude_confidence_set,
    compute_relative_magnitude_confidence_set_with_config,
    compute_relative_magnitude_identified_set,
    compute_signed_linear_trend_relative_magnitude_identified_set,
};
pub(crate) use smoothness::least_favorable_intervals::{
    SmoothnessFlciConfig, build_smoothness_multi_flci_problem,
    compute_smoothness_multi_flci_with_config,
};
#[cfg(test)]
pub(crate) use smoothness::least_favorable_intervals::{
    SmoothnessFlciResult, build_smoothness_flci_problem, compute_smoothness_flci,
    compute_smoothness_flci_with_config, compute_smoothness_multi_flci,
};
#[cfg(test)]
pub(crate) use smoothness::{
    compute_monotone_smoothness_identified_set, compute_signed_smoothness_identified_set,
    compute_smoothness_confidence_set, compute_smoothness_confidence_set_with_config,
    compute_smoothness_confidence_set_with_simulation, compute_smoothness_identified_set,
};
pub(crate) use solver_tally::SolverCounter;
pub use solver_tally::SolverCounts;
#[cfg(test)]
pub(crate) use summary_api::{
    SensitivitySummary, summarize_relative_magnitude_sensitivity,
    summarize_relative_magnitude_sensitivity_many,
    summarize_relative_magnitude_sensitivity_many_with_simulation,
    summarize_relative_magnitude_sensitivity_with_simulation, summarize_smoothness_sensitivity,
    summarize_smoothness_sensitivity_with_simulation,
};
pub(crate) use summary_api::{
    SensitivitySummaryMethod, estimate_smoothness_upper_bound_from_pretrends,
    summarize_relative_magnitude_sensitivity_many_counted,
    summarize_smoothness_sensitivity_counted,
};
pub(crate) use summary_api::{
    default_relative_magnitude_mbar_values, default_smoothness_m_values,
    relative_magnitude_identified_set, smoothness_identified_set,
};

#[cfg(test)]
mod tests;
