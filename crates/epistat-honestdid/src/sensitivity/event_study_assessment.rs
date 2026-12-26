#[path = "event_study_regions.rs"]
mod regions;

use crate::sensitivity::EngineError;
use crate::util::InferenceConfig;
#[cfg(test)]
use rayon::prelude::*;

use super::relative_magnitude::conditional_confidence_set::{
    RelativeMagnitudeSystem, RelativeMagnitudeTarget, SearchStart,
    global_identified_set_from_branch_identified_sets, prepare_targets,
};
#[cfg(test)]
use super::relative_magnitude::geometry::basis_post_weights;
use super::relative_magnitude::{
    RelativeMagnitudeFamily, compute_original_confidence_set, compute_relative_magnitude_sets,
};
use super::{
    HonestAssessment, HonestEventStudyInput, HonestPostFunctional, HonestSensitivity,
    RelativeMagnitudeConfidenceSetConfig, SmoothnessConfidenceSetConfig,
};
#[cfg(test)]
use super::{HonestEventStudyPoint, HonestJointPathConfig, HonestMultiFlciResult, HonestResult};
use crate::util::usize_to_f64;

#[cfg(test)]
pub(crate) use regions::assess_honest_event_study_joint_path_region;
pub(crate) use regions::{
    assess_honest_event_study_directional_region_with_config,
    assess_honest_event_study_joint_path_region_with_config,
    assess_honest_event_study_optimization_surface_region_adaptive_with_config,
    assess_honest_event_study_optimization_surface_region_with_config,
    calibrate_directional_region,
};

/// Compute a scalar `HonestDiD` result for each post-treatment coefficient of
/// `input`, each period on its own, in the order of its post periods.
///
/// The robust interval is the conditional confidence set with the default
/// configuration for the restriction, and the post labels are returned in the
/// results.
///
/// # Errors
/// Returns an error if `input` is inconsistent or its covariance entries are
/// invalid.
#[cfg(test)]
pub fn compute_honest_event_study_scalar_for_input(
    input: &HonestEventStudyInput,
    sensitivity: HonestSensitivity,
    inference: InferenceConfig,
) -> Result<Vec<HonestEventStudyPoint>, EngineError> {
    compute_honest_event_study_scalar_for_input_counted(
        input,
        sensitivity,
        inference,
        &crate::sensitivity::SolverCounter::new(),
    )
}

#[cfg(test)]
pub(in crate::sensitivity) fn compute_honest_event_study_scalar_for_input_counted(
    input: &HonestEventStudyInput,
    sensitivity: HonestSensitivity,
    inference: InferenceConfig,
    counter: &crate::sensitivity::SolverCounter,
) -> Result<Vec<HonestEventStudyPoint>, EngineError> {
    input.validate()?;

    let config = RelativeMagnitudeConfidenceSetConfig::from_inference(
        inference,
        crate::sensitivity::LeastFavorableSimulation::new(1_000, 0),
    );
    let weight_sets: Vec<Vec<f64>> = (0..input.num_post_periods())
        .map(|post_idx| basis_post_weights(input.num_post_periods(), post_idx))
        .collect();
    let prepared = match sensitivity {
        HonestSensitivity::RelativeMagnitude(mbar) => Some(PreparedRelativeMagnitude::new(
            input,
            mbar,
            &weight_sets,
            config,
        )?),
        HonestSensitivity::Smoothness(_) => None,
    };

    input
        .post_periods
        .par_iter()
        .enumerate()
        .map(|(post_idx, period)| {
            let result = match sensitivity {
                HonestSensitivity::RelativeMagnitude(mbar) => {
                    let assessment = prepared
                        .as_ref()
                        .ok_or(EngineError::Internal("a missing relative-magnitude system"))?
                        .assess(input, post_idx, inference, 0.0, config, counter)?;
                    HonestResult {
                        original_estimate: assessment.estimate,
                        original_se: assessment.se,
                        robust_ci: assessment.robust_ci,
                        identified_set: assessment.identified_set,
                        m: mbar,
                    }
                }
                HonestSensitivity::Smoothness(m) => {
                    let post_weights = basis_post_weights(input.num_post_periods(), post_idx);
                    let original =
                        compute_original_confidence_set(input, &post_weights, inference)?;
                    let identified = crate::sensitivity::smoothness::compute_smoothness_identified_set_counted(input, &post_weights, m, counter)?;
                    let conditional = crate::sensitivity::smoothness::compute_smoothness_confidence_set_with_config_counted(
                        input,
                        &post_weights,
                        m,
                        inference,
                        SmoothnessConfidenceSetConfig::from_inference(inference), crate::sensitivity::LeastFavorableSimulation::new(1_000, 0), None, counter,
                    )?;
                    HonestResult {
                        original_estimate: original.estimate,
                        original_se: original.se,
                        robust_ci: (conditional.lb, conditional.ub),
                        identified_set: (identified.lb, identified.ub),
                        m,
                    }
                }
            };
            Ok(HonestEventStudyPoint {
                post_period: *period,
                result,
            })
        })
        .collect()
}

/// Assess whether a linear functional of the post-treatment coefficients
/// remains distinguishable from `null_value` under the `HonestDiD`
/// sensitivity restriction.
///
/// `post_weights` has one weight per post period, finite and not all zero. For
/// one period it is the unit vector $e_t$. For an average over five periods it
/// is $1/5$ on those periods and 0 elsewhere.
///
/// Under `RelativeMagnitude(Mbar)` the identified set and the conditional
/// confidence set are exact for any `post_weights`, with the settings of
/// [`RelativeMagnitudeConfidenceSetConfig::from_inference`]. Under
/// `Smoothness(M)` the conditional confidence set uses the settings of
/// [`SmoothnessConfidenceSetConfig::from_inference`]. Its identified set is
/// NaN where it is empty, as in
/// [`compute_smoothness_identified_set`](super::compute_smoothness_identified_set).
///
/// # Errors
/// Returns an error if the event-study input is inconsistent or if the chosen
/// sensitivity routine fails.
#[cfg(test)]
pub fn assess_honest_event_study_functional(
    input: &HonestEventStudyInput,
    post_weights: &[f64],
    sensitivity: HonestSensitivity,
    inference: InferenceConfig,
    null_value: f64,
) -> Result<HonestAssessment, EngineError> {
    assess_honest_event_study_functional_counted(
        input,
        post_weights,
        sensitivity,
        inference,
        null_value,
        &crate::sensitivity::SolverCounter::new(),
    )
}

#[cfg(test)]
pub(in crate::sensitivity) fn assess_honest_event_study_functional_counted(
    input: &HonestEventStudyInput,
    post_weights: &[f64],
    sensitivity: HonestSensitivity,
    inference: InferenceConfig,
    null_value: f64,
    counter: &crate::sensitivity::SolverCounter,
) -> Result<HonestAssessment, EngineError> {
    assess_honest_event_study_functional_with_config_counted(
        input,
        post_weights,
        sensitivity,
        inference,
        null_value,
        RelativeMagnitudeConfidenceSetConfig::from_inference(
            inference,
            crate::sensitivity::LeastFavorableSimulation::new(1_000, 0),
        ),
        counter,
    )
}

/// [`assess_honest_event_study_functional`] with the `DeltaRM` conditional
/// confidence-set settings given explicitly.
///
/// `relative_magnitude_config` applies only to
/// [`HonestSensitivity::RelativeMagnitude`]. A smoothness restriction ignores
/// it. The default of [`assess_honest_event_study_functional`] is
/// [`RelativeMagnitudeConfidenceSetConfig::from_inference`], the least-favorable
/// (`LF`) hybrid of the reference `HonestDiD` package.
///
/// # Errors
/// Returns an error if the event-study input is inconsistent or if the chosen
/// sensitivity routine fails.
#[cfg(test)]
pub(crate) fn assess_honest_event_study_functional_with_config(
    input: &HonestEventStudyInput,
    post_weights: &[f64],
    sensitivity: HonestSensitivity,
    inference: InferenceConfig,
    null_value: f64,
    relative_magnitude_config: RelativeMagnitudeConfidenceSetConfig,
) -> Result<HonestAssessment, EngineError> {
    assess_honest_event_study_functional_with_config_counted(
        input,
        post_weights,
        sensitivity,
        inference,
        null_value,
        relative_magnitude_config,
        &crate::sensitivity::SolverCounter::new(),
    )
}

pub(in crate::sensitivity) fn assess_honest_event_study_functional_with_config_counted(
    input: &HonestEventStudyInput,
    post_weights: &[f64],
    sensitivity: HonestSensitivity,
    inference: InferenceConfig,
    null_value: f64,
    relative_magnitude_config: RelativeMagnitudeConfidenceSetConfig,
    counter: &crate::sensitivity::SolverCounter,
) -> Result<HonestAssessment, EngineError> {
    let original = compute_original_confidence_set(input, post_weights, inference)?;
    let (robust_ci, identified_set, sensitivity_value) = match sensitivity {
        HonestSensitivity::RelativeMagnitude(mbar) => {
            let (identified, conditional) = compute_relative_magnitude_sets(
                input,
                post_weights,
                mbar,
                inference,
                relative_magnitude_config,
                &original,
                counter,
            )?;
            (
                (conditional.lb, conditional.ub),
                (identified.lb, identified.ub),
                mbar,
            )
        }
        HonestSensitivity::Smoothness(m) => {
            if post_weights.len() != input.num_post_periods() {
                return Err(EngineError::length(
                    "target weights",
                    input.num_post_periods(),
                    post_weights.len(),
                ));
            }
            if post_weights.iter().all(|weight| weight.abs() <= 1e-12) {
                return Err(EngineError::all_zero("target weights"));
            }
            let identified =
                crate::sensitivity::smoothness::compute_smoothness_identified_set_counted(
                    input,
                    post_weights,
                    m,
                    counter,
                )?;
            let conditional = crate::sensitivity::smoothness::compute_smoothness_confidence_set_with_config_counted(
                input,
                post_weights,
                m,
                inference,
                SmoothnessConfidenceSetConfig::from_inference(inference), relative_magnitude_config.simulation(), None, counter,
            )?;
            (
                (conditional.lb, conditional.ub),
                (identified.lb, identified.ub),
                m,
            )
        }
    };
    Ok(HonestAssessment {
        original_ci: original.ci,
        robust_ci,
        identified_set,
        estimate: original.estimate,
        se: original.se,
        null_value,
        sensitivity_value,
        robustly_significant: robust_ci.0 > null_value || robust_ci.1 < null_value,
    })
}

/// [`assess_honest_event_study_functional`] for the coefficient of the post
/// period with the label `post_period`.
///
/// # Errors
/// Returns an error if `post_period` is not present in the event-study input or
/// if the underlying `HonestDiD` calculation fails.
#[cfg(test)]
pub fn assess_honest_event_study_period(
    input: &HonestEventStudyInput,
    post_period: i32,
    sensitivity: HonestSensitivity,
    inference: InferenceConfig,
    null_value: f64,
) -> Result<HonestAssessment, EngineError> {
    assess_honest_event_study_period_counted(
        input,
        post_period,
        sensitivity,
        inference,
        null_value,
        &crate::sensitivity::SolverCounter::new(),
    )
}

#[cfg(test)]
pub(in crate::sensitivity) fn assess_honest_event_study_period_counted(
    input: &HonestEventStudyInput,
    post_period: i32,
    sensitivity: HonestSensitivity,
    inference: InferenceConfig,
    null_value: f64,
    counter: &crate::sensitivity::SolverCounter,
) -> Result<HonestAssessment, EngineError> {
    let Some(post_idx) = input
        .post_periods
        .iter()
        .position(|period| *period == post_period)
    else {
        return Err(EngineError::domain(
            "target period",
            f64::from(post_period),
            "a post-treatment period of the event study",
        ));
    };
    let mut post_weights = vec![0.0; input.num_post_periods()];
    post_weights[post_idx] = 1.0;
    assess_honest_event_study_functional_counted(
        input,
        &post_weights,
        sensitivity,
        inference,
        null_value,
        counter,
    )
}

fn post_weights_for_functional(
    input: &HonestEventStudyInput,
    functional: &HonestPostFunctional,
) -> Result<Vec<f64>, EngineError> {
    let mut post_weights = vec![0.0; input.num_post_periods()];
    match functional {
        HonestPostFunctional::Period(post_period) => {
            let Some(post_idx) = input
                .post_periods
                .iter()
                .position(|period| period == post_period)
            else {
                return Err(EngineError::domain(
                    "target period",
                    f64::from(*post_period),
                    "a post-treatment period of the event study",
                ));
            };
            post_weights[post_idx] = 1.0;
        }
        HonestPostFunctional::AverageWindow {
            start_period,
            end_period,
        } => {
            if start_period > end_period {
                return Err(EngineError::domain(
                    "target window start",
                    f64::from(*start_period),
                    "at most the window end",
                ));
            }
            let covered: Vec<usize> = input
                .post_periods
                .iter()
                .enumerate()
                .filter_map(|(idx, period)| {
                    (*period >= *start_period && *period <= *end_period).then_some(idx)
                })
                .collect();
            if covered.is_empty() {
                return Err(EngineError::domain(
                    "target period",
                    f64::from(*start_period),
                    "a post-treatment period of the event study",
                ));
            }
            let weight = 1.0 / usize_to_f64(covered.len());
            for idx in covered {
                post_weights[idx] = weight;
            }
        }
    }
    Ok(post_weights)
}

/// [`assess_honest_event_study_functional`] for a functional given by period
/// labels instead of weights, such as one period, an average over a window of
/// periods or a weighted sum. See [`HonestPostFunctional`] for how the labels
/// become weights.
///
/// # Errors
/// Returns an error if the requested functional cannot be represented on the
/// supplied post-period support or if the underlying `HonestDiD` calculation
/// fails.
#[cfg(test)]
pub fn assess_honest_event_study_post_functional(
    input: &HonestEventStudyInput,
    functional: &HonestPostFunctional,
    sensitivity: HonestSensitivity,
    inference: InferenceConfig,
    null_value: f64,
) -> Result<HonestAssessment, EngineError> {
    assess_honest_event_study_post_functional_counted(
        input,
        functional,
        sensitivity,
        inference,
        null_value,
        &crate::sensitivity::SolverCounter::new(),
    )
}

#[cfg(test)]
pub(in crate::sensitivity) fn assess_honest_event_study_post_functional_counted(
    input: &HonestEventStudyInput,
    functional: &HonestPostFunctional,
    sensitivity: HonestSensitivity,
    inference: InferenceConfig,
    null_value: f64,
    counter: &crate::sensitivity::SolverCounter,
) -> Result<HonestAssessment, EngineError> {
    let post_weights = post_weights_for_functional(input, functional)?;
    assess_honest_event_study_functional_counted(
        input,
        &post_weights,
        sensitivity,
        inference,
        null_value,
        counter,
    )
}

/// [`assess_honest_event_study_post_functional`] with the `DeltaRM` conditional
/// confidence-set settings given explicitly. A smoothness restriction ignores
/// them.
///
/// # Errors
/// Returns an error if the requested functional cannot be represented on the
/// supplied post-period support or if the underlying `HonestDiD` calculation
/// fails.
#[cfg(test)]
pub(crate) fn assess_honest_event_study_post_functional_with_config(
    input: &HonestEventStudyInput,
    functional: &HonestPostFunctional,
    sensitivity: HonestSensitivity,
    inference: InferenceConfig,
    null_value: f64,
    relative_magnitude_config: RelativeMagnitudeConfidenceSetConfig,
) -> Result<HonestAssessment, EngineError> {
    assess_honest_event_study_post_functional_with_config_counted(
        input,
        functional,
        sensitivity,
        inference,
        null_value,
        relative_magnitude_config,
        &crate::sensitivity::SolverCounter::new(),
    )
}

pub(in crate::sensitivity) fn assess_honest_event_study_post_functional_with_config_counted(
    input: &HonestEventStudyInput,
    functional: &HonestPostFunctional,
    sensitivity: HonestSensitivity,
    inference: InferenceConfig,
    null_value: f64,
    relative_magnitude_config: RelativeMagnitudeConfidenceSetConfig,
    counter: &crate::sensitivity::SolverCounter,
) -> Result<HonestAssessment, EngineError> {
    let post_weights = post_weights_for_functional(input, functional)?;
    assess_honest_event_study_functional_with_config_counted(
        input,
        &post_weights,
        sensitivity,
        inference,
        null_value,
        relative_magnitude_config,
        counter,
    )
}

/// $\Delta^{RM}(\bar M)$ for one event study, with the functionals to assess under it.
struct PreparedRelativeMagnitude<'a> {
    system: RelativeMagnitudeSystem,
    weight_sets: &'a [Vec<f64>],
    targets: Vec<RelativeMagnitudeTarget>,
}

impl<'a> PreparedRelativeMagnitude<'a> {
    fn new(
        input: &HonestEventStudyInput,
        mbar: f64,
        weight_sets: &'a [Vec<f64>],
        config: RelativeMagnitudeConfidenceSetConfig,
    ) -> Result<Self, EngineError> {
        let system = RelativeMagnitudeSystem::new(input, RelativeMagnitudeFamily::Base, mbar)?;
        let targets = prepare_targets(std::slice::from_ref(&system), weight_sets, config)?
            .pop()
            .ok_or(EngineError::Internal("a system without its targets"))?;
        Ok(Self {
            system,
            weight_sets,
            targets,
        })
    }

    /// The assessment of functional `index`. The search for the accepted
    /// values of a branch starts in the branch's own identified set.
    fn assess(
        &self,
        input: &HonestEventStudyInput,
        index: usize,
        inference: InferenceConfig,
        null_value: f64,
        config: RelativeMagnitudeConfidenceSetConfig,
        counter: &crate::sensitivity::SolverCounter,
    ) -> Result<HonestAssessment, EngineError> {
        let post_weights = &self.weight_sets[index];
        let original = compute_original_confidence_set(input, post_weights, inference)?;
        let branch_sets = self
            .system
            .branch_identified_sets(input, post_weights, counter)?;
        let identified = global_identified_set_from_branch_identified_sets(&branch_sets);
        let conditional = self.system.confidence_set(
            &self.targets[index],
            inference,
            config,
            &original,
            &identified,
            SearchStart::IdentifiedSets(&branch_sets),
            counter,
        )?;
        let robust_ci = (conditional.lb, conditional.ub);
        Ok(HonestAssessment {
            original_ci: original.ci,
            robust_ci,
            identified_set: (identified.lb, identified.ub),
            estimate: original.estimate,
            se: original.se,
            null_value,
            sensitivity_value: self.system.mbar,
            robustly_significant: robust_ci.0 > null_value || robust_ci.1 < null_value,
        })
    }
}

/// Least-favorable interval of a post-treatment functional under
/// $\Delta^{RM}(\bar M)$, returned as an [`HonestAssessment`] whose `robust_ci` is that
/// interval.
///
/// The hybrid settings are those of
/// [`RelativeMagnitudeConfidenceSetConfig::from_inference`].
///
/// # Errors
/// Returns an error if the functional is invalid for the supplied event-study
/// input or if the underlying `DeltaRM` least-favorable interval path fails.
#[cfg(test)]
pub fn assess_honest_event_study_post_functional_flci(
    input: &HonestEventStudyInput,
    functional: &HonestPostFunctional,
    mbar: f64,
    inference: InferenceConfig,
    null_value: f64,
) -> Result<HonestAssessment, EngineError> {
    assess_honest_event_study_post_functional_flci_counted(
        input,
        functional,
        mbar,
        inference,
        null_value,
        &crate::sensitivity::SolverCounter::new(),
    )
}

#[cfg(test)]
pub(in crate::sensitivity) fn assess_honest_event_study_post_functional_flci_counted(
    input: &HonestEventStudyInput,
    functional: &HonestPostFunctional,
    mbar: f64,
    inference: InferenceConfig,
    null_value: f64,
    counter: &crate::sensitivity::SolverCounter,
) -> Result<HonestAssessment, EngineError> {
    assess_honest_event_study_post_functional_flci_with_config_counted(
        input,
        functional,
        mbar,
        inference,
        null_value,
        RelativeMagnitudeConfidenceSetConfig::from_inference(
            inference,
            crate::sensitivity::LeastFavorableSimulation::new(1_000, 0),
        ),
        counter,
    )
}

/// [`assess_honest_event_study_post_functional_flci`] with the hybrid settings
/// given explicitly.
///
/// # Errors
/// Returns an error if the functional is invalid for the supplied event-study
/// input or if the underlying `DeltaRM` least-favorable interval path fails.
#[cfg(test)]
pub(crate) fn assess_honest_event_study_post_functional_flci_with_config(
    input: &HonestEventStudyInput,
    functional: &HonestPostFunctional,
    mbar: f64,
    inference: InferenceConfig,
    null_value: f64,
    relative_magnitude_config: RelativeMagnitudeConfidenceSetConfig,
) -> Result<HonestAssessment, EngineError> {
    assess_honest_event_study_post_functional_flci_with_config_counted(
        input,
        functional,
        mbar,
        inference,
        null_value,
        relative_magnitude_config,
        &crate::sensitivity::SolverCounter::new(),
    )
}

#[cfg(test)]
pub(in crate::sensitivity) fn assess_honest_event_study_post_functional_flci_with_config_counted(
    input: &HonestEventStudyInput,
    functional: &HonestPostFunctional,
    mbar: f64,
    inference: InferenceConfig,
    null_value: f64,
    relative_magnitude_config: RelativeMagnitudeConfidenceSetConfig,
    counter: &crate::sensitivity::SolverCounter,
) -> Result<HonestAssessment, EngineError> {
    let post_weights = post_weights_for_functional(input, functional)?;
    let problem = crate::sensitivity::relative_magnitude::least_favorable_intervals::build_relative_magnitude_flci_problem_counted(input, &post_weights, mbar, inference, counter)?;
    let flci = crate::sensitivity::relative_magnitude::least_favorable_intervals::compute_relative_magnitude_flci_with_config_counted(&problem, relative_magnitude_config, counter)?;
    Ok(HonestAssessment {
        original_ci: flci.original_ci,
        robust_ci: flci.flci,
        identified_set: flci.identified_set,
        estimate: problem.original.estimate,
        se: problem.original.se,
        null_value,
        sensitivity_value: mbar,
        robustly_significant: flci.flci.0 > null_value || flci.flci.1 < null_value,
    })
}

/// [`assess_honest_event_study_post_functional_multi_flci`] with the hybrid
/// settings and the joint calibration given explicitly.
///
/// # Errors
/// Returns an error if any functional is invalid for the supplied input or if
/// the underlying joint multi-functional FLCI solve fails.
#[cfg(test)]
pub(crate) fn assess_honest_event_study_post_functional_multi_flci_with_config(
    input: &HonestEventStudyInput,
    functionals: &[HonestPostFunctional],
    mbar: f64,
    inference: InferenceConfig,
    relative_magnitude_config: RelativeMagnitudeConfidenceSetConfig,
    joint_config: HonestJointPathConfig,
) -> Result<HonestMultiFlciResult, EngineError> {
    assess_honest_event_study_post_functional_multi_flci_with_config_counted(
        input,
        functionals,
        mbar,
        inference,
        relative_magnitude_config,
        joint_config,
        &crate::sensitivity::SolverCounter::new(),
    )
}

#[cfg(test)]
pub(in crate::sensitivity) fn assess_honest_event_study_post_functional_multi_flci_with_config_counted(
    input: &HonestEventStudyInput,
    functionals: &[HonestPostFunctional],
    mbar: f64,
    inference: InferenceConfig,
    relative_magnitude_config: RelativeMagnitudeConfidenceSetConfig,
    joint_config: HonestJointPathConfig,
    counter: &crate::sensitivity::SolverCounter,
) -> Result<HonestMultiFlciResult, EngineError> {
    if functionals.is_empty() {
        return Err(EngineError::empty("targets"));
    }
    let post_weight_sets = functionals
        .iter()
        .map(|functional| post_weights_for_functional(input, functional))
        .collect::<Result<Vec<_>, EngineError>>()?;
    let problem =
        crate::sensitivity::relative_magnitude::least_favorable_intervals::build_relative_magnitude_multi_flci_problem_counted(input, &post_weight_sets, mbar, inference, counter)?;
    crate::sensitivity::relative_magnitude::least_favorable_intervals::compute_relative_magnitude_multi_flci_with_config_counted(
        &problem,
        relative_magnitude_config,
        joint_config, counter,
    )
}
