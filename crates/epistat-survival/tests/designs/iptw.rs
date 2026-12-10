//! The propensity weights of a treatment on a design with an intercept, from
//! `epistat_glm`'s `Propensity` on bound data, for the estimators of this
//! crate that take estimated weights.
//!
//! The propensity model stops by R's deviance rule unless the options say
//! otherwise, as `WeightIt`'s `glm` does, so that the weights are those the
//! R references and the recorded digests hold.

use epistat_core::{Estimand, Stabilisation};
use epistat_glm::ConvergenceRule;
use epistat_glm::engine::GlmData;
use epistat_glm::propensity::Propensity;
pub use epistat_glm::propensity::{OptimalSubset, PropensityWeights};
use epistat_linalg::MatRef;

/// The estimand, the stabilisation of the ATE weights, the optimal subset
/// and the stopping rule of the propensity model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IptwOptions {
    pub estimand: Estimand,
    pub stabilisation: Stabilisation,
    pub optimal_subset: Option<OptimalSubset>,
    pub convergence: ConvergenceRule,
}

impl Default for IptwOptions {
    fn default() -> Self {
        Self {
            estimand: Estimand::Ate,
            stabilisation: Stabilisation::None,
            optimal_subset: None,
            convergence: ConvergenceRule::Deviance,
        }
    }
}

/// The weights of `treatment` from a logistic model on `design`.
pub fn fit(
    treatment: &[bool],
    design: MatRef<'_, f64>,
    opts: &IptwOptions,
) -> Result<PropensityWeights, epistat_glm::Error> {
    let y: Vec<f64> = treatment.iter().map(|&t| f64::from(u8::from(t))).collect();
    let data = GlmData::builder(design, &y).build()?;
    let mut spec = Propensity::new()
        .estimand(opts.estimand)
        .stabilisation(opts.stabilisation)
        .convergence(opts.convergence);
    if let Some(subset) = opts.optimal_subset {
        spec = spec.optimal_subset(subset);
    }
    spec.fit_data(&data)
        .map_err(epistat_core::FitError::into_error)
}
