mod algorithm;
mod id_order;
mod order_statistics;
mod sweep;
mod unmatched;

pub(crate) use id_order::IdRanks;

pub(crate) use algorithm::TransitionMatchRequest;
pub(crate) use algorithm::is_case_before_age_limit;
#[cfg(test)]
pub(crate) use algorithm::match_transition_ordered;
pub use algorithm::{AtRiskSpan, DefaultAtRiskRule, DefaultRiskSetPolicy, RiskSetPolicy};
pub(crate) use algorithm::{RecordedOutcome, match_transition_recorded};
mod exposure_density;

#[expect(
    deprecated,
    reason = "the deprecated items stay at their paths for one release"
)]
pub use exposure_density::{
    ExposedPerson, ExposureDensityControl, ExposureDensityOutcome, exposure_density_sets,
};
