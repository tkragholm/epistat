mod diagnostics;
mod door;
mod input;
mod report;
mod stats;

#[expect(
    deprecated,
    reason = "the deprecated items stay at their paths for one release"
)]
pub use diagnostics::balance_diagnostics;
pub(crate) use door::view_parts;
pub use door::{
    Balance, BalanceInput, BalanceOptions, BalanceRow, BinaryDifference, MaxImbalance, Statistic,
    Stats, TermKind, ThresholdCheck, Thresholds, TidyBalance,
};
#[expect(
    deprecated,
    reason = "the deprecated items stay at their paths for one release"
)]
pub use input::BalanceWeights;
#[expect(
    deprecated,
    reason = "the deprecated items stay at their paths for one release"
)]
pub use report::{balance_improvement, balance_report, balance_summary, balance_threshold_summary};

#[cfg(feature = "bench-internals")]
#[must_use]
pub fn benchmark_ecdf_distance_stats(
    case_values: &[f64],
    control_values: &[f64],
) -> Option<(f64, f64)> {
    epistat_epi::balance::ecdf_distance(case_values, control_values)
}

#[cfg(feature = "bench-internals")]
#[must_use]
pub fn benchmark_eqq_distance_stats(
    case_values: &[f64],
    control_values: &[f64],
) -> Option<(f64, f64)> {
    epistat_epi::balance::eqq_distance(case_values, control_values)
}
