//! The sensitivity analyses as the tests write them: options with a field
//! for each choice, read into the `Sensitivity` and `JointPath`
//! specifications. A program that ends almost solved is accepted and
//! counted, and the summaries and regions are those of the specifications.

use epistat_core::{Bootstrap, EventStudy, Level, Solver};
use epistat_honestdid::Error;
use epistat_honestdid::honest::{
    BiasDirection, Directions, FirstStage, JointCalibration, JointMethod, JointPath,
    JointPathRegion, Monotonicity, Restriction, Sensitivity, SensitivityMethod, SensitivitySummary,
    Shape, Target,
};

/// A method of a sensitivity summary that draws nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    IdentifiedSet,
    Flci,
}

/// The choices of a sensitivity summary.
#[derive(Clone, Debug, Default)]
pub struct HonestOptions {
    /// The method; the restriction's default when `None`.
    pub method: Option<Method>,
    pub level: Level,
    /// The sign restriction; `monotonicity` replaces it when both are set.
    pub bias: Option<BiasDirection>,
    pub monotonicity: Option<Monotonicity>,
    /// The draws of the least-favourable critical value, for `C-LF`.
    pub least_favorable: Option<Bootstrap>,
}

/// The choices of a joint region.
#[derive(Clone, Debug)]
pub struct JointPathOptions {
    pub level: Level,
    pub null: f64,
    pub directions: Directions,
    pub method: JointMethod,
    pub calibration: JointCalibration,
    /// The draws of the least-favourable first stage.
    pub least_favorable: Option<Bootstrap>,
    /// The least-favourable first stage under the relative-magnitude
    /// restriction; without it the conditional test alone.
    pub hybrid: bool,
}

impl Default for JointPathOptions {
    fn default() -> Self {
        Self {
            level: Level::default(),
            null: 0.0,
            directions: Directions::Periods,
            method: JointMethod::Conditional,
            calibration: JointCalibration::Bonferroni,
            least_favorable: None,
            hybrid: true,
        }
    }
}

/// The `Sensitivity` specification of `options` under `restriction`.
pub fn sensitivity(restriction: &Restriction, options: &HonestOptions) -> Sensitivity {
    let mut spec = Sensitivity::new(restriction.clone())
        .level(options.level)
        .solver(Solver::AcceptAlmostSolved);
    if let Some(direction) = options.bias {
        spec = spec.shape(Shape::Sign(direction));
    }
    if let Some(direction) = options.monotonicity {
        spec = spec.shape(Shape::Monotone(direction));
    }
    let least_favourable = options.least_favorable;
    let method = match options.method {
        Some(Method::IdentifiedSet) => Some(SensitivityMethod::IdentifiedSet),
        Some(Method::Flci) => Some(SensitivityMethod::Flci),
        None => match restriction {
            Restriction::RelativeMagnitude { .. } => {
                least_favourable.map(SensitivityMethod::ConditionalLeastFavourable)
            }
            _ => None,
        },
    };
    match method {
        Some(method) => spec.method(method),
        None => spec,
    }
}

/// The summary of `target` under `restriction`.
pub fn summarize(
    study: &EventStudy,
    target: &Target,
    restriction: &Restriction,
    options: &HonestOptions,
) -> Result<SensitivitySummary, Error> {
    Ok(sensitivity(restriction, options).fit(study, target)?)
}

/// The summaries of `targets` under `restriction`.
pub fn summarize_many(
    study: &EventStudy,
    targets: &[Target],
    restriction: &Restriction,
    options: &HonestOptions,
) -> Result<Vec<SensitivitySummary>, Error> {
    Ok(sensitivity(restriction, options).fit_many(study, targets)?)
}

/// The `JointPath` specification of `options` under `restriction`.
pub fn joint(restriction: &Restriction, options: &JointPathOptions) -> JointPath {
    let spec = JointPath::new(restriction.clone())
        .level(options.level)
        .null(options.null)
        .directions(options.directions.clone())
        .method(options.method)
        .calibration(options.calibration)
        .solver(Solver::AcceptAlmostSolved);
    match (restriction, options.hybrid, options.least_favorable) {
        (Restriction::RelativeMagnitude { .. }, true, Some(draws)) => {
            spec.first_stage(FirstStage::LeastFavourable(draws))
        }
        (Restriction::RelativeMagnitude { .. }, false, _) => spec.first_stage(FirstStage::None),
        _ => spec,
    }
}

/// The joint region of `study` under `restriction`.
pub fn joint_path(
    study: &EventStudy,
    restriction: &Restriction,
    options: &JointPathOptions,
) -> Result<JointPathRegion, Error> {
    Ok(joint(restriction, options).fit(study)?)
}
