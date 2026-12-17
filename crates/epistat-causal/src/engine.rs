//! The estimators on data the caller has bound, for crates that fit causal
//! models inside their own methods and for predictions made elsewhere.
//!
//! A specification's `fit` reads its roles from a table and builds its
//! designs. A caller that already has the designs and the role columns, or
//! the predictions of models fitted elsewhere such as cross-fitted
//! learners, binds them into one of the views here and calls the engine
//! form of the specification, which takes the options from the
//! specification and ignores its roles and terms:
//!
//! | view | engine fit |
//! |---|---|
//! | [`GlmInput`] | [`Aipw::fit_data`](crate::aipw::Aipw::fit_data), [`Tmle::fit_data`](crate::tmle::Tmle::fit_data) |
//! | [`AipwInput`] | [`Aipw::fit_predictions`](crate::aipw::Aipw::fit_predictions), [`Tmle::fit_predictions`](crate::tmle::Tmle::fit_predictions), [`Tmle::fit_cross_validated`](crate::tmle::Tmle::fit_cross_validated) |
//! | [`GcomputationInput`] | [`Gcomputation::fit_data`](crate::gcomputation::Gcomputation::fit_data), [`Gcomputation::fit_doubly_robust_data`](crate::gcomputation::Gcomputation::fit_doubly_robust_data) |
//! | [`CbpsInput`] | [`Cbps::fit_data`](crate::balancing::Cbps::fit_data) |
//! | [`EntropyInput`] | [`EntropyBalance::fit_data`](crate::balancing::EntropyBalance::fit_data) |
//! | [`GpsInput`] | [`Gps::fit_data`](crate::gps::Gps::fit_data) |
//! | [`IpwInput`] | [`Ipw::fit_data`](crate::ipw::Ipw::fit_data) |
//! | [`IvInput`] | [`TwoSls::fit_data`](crate::iv::TwoSls::fit_data), [`Tsri::fit_data`](crate::iv::Tsri::fit_data) |
//! | [`WaldInput`] | [`WaldIv::fit_data`](crate::iv::WaldIv::fit_data) |
//! | [`MediationInput`] | [`MediateRegression::fit_data`](crate::mediation::MediateRegression::fit_data), [`MediateWeighting::fit_data`](crate::mediation::MediateWeighting::fit_data) |
//! | [`InterventionalInput`] | [`MediateInterventional::fit_data`](crate::mediation::MediateInterventional::fit_data) |
//! | [`GestInput`], [`GestStage`] | [`GEstimation::fit_data`](crate::snm::GEstimation::fit_data) |
//! | [`PeriodInput`] | [`MsmWeights::fit_data`](crate::msm::MsmWeights::fit_data) |
//! | [`MsmInput`] | [`MsmOutcome::fit_data`](crate::msm::MsmOutcome::fit_data) |
//! | [`SurvivalGlmInput`], [`IntervalDesign`] | [`TmleSurvival::fit_data`](crate::tmle::survival::TmleSurvival::fit_data) |
//! | [`SurvivalInput`] | [`TmleSurvival::fit_predictions`](crate::tmle::survival::TmleSurvival::fit_predictions) |
//!
//! Each view is checked when it is fitted. The engine has no promise beyond
//! that of the crate's version.

pub use crate::aipw::{AipwInput, ArmPredictions, GlmInput};
pub use crate::balancing::{CbpsInput, EntropyInput};
pub use crate::crossfit::{CrossFitInput, CrossFitOptions, CrossFitted, cross_fit};
pub use crate::gcomputation::GcomputationInput;
pub use crate::gformula::closures::{
    Action, Censoring, Competing, Condition, Covariate, DynamicRule, GFormulaOptions, Intervention,
    Outcome, PersonPeriods, Restriction, Rule, gformula,
};
pub use crate::gformula::mediation::{
    GFormulaMediation, Mediator, NaturalEffects, gformula_mediation,
};
pub use crate::gformula::{History, Term};
pub use crate::gps::{GpsInput, GpsOutcomeInput, GpsTreatment};
pub use crate::ipw::IpwInput;
pub use crate::iv::{IvInput, WaldInput};
pub use crate::mediation::efficient::{
    EfficientEstimator, EfficientInput, EfficientLearners, EfficientOptions, mediate_efficient,
};
pub use crate::mediation::{InterventionalInput, MediationInput};
pub use crate::missing_data::forms::{ResponseInput, ResponseOptions, response_weights};
pub use crate::msm::{MsmInput, PeriodInput};
pub use crate::positivity::forms::{
    CellInput, OverlapInput, OverlapOptions, empty_cells, propensity_overlap,
};
pub use crate::snm::{GestInput, GestStage};
pub use crate::tmle::survival::{IntervalDesign, IntervalFill, SurvivalGlmInput, SurvivalInput};
pub use epistat_glm::engine::GlmData;
