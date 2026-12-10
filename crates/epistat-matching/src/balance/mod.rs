mod door;
mod input;
mod report;
mod stats;

pub(crate) use door::view_parts;
pub use door::{
    Balance, BalanceInput, BalanceOptions, BalanceRow, BinaryDifference, MaxImbalance, Statistic,
    Stats, TermKind, ThresholdCheck, Thresholds, TidyBalance,
};
pub(crate) use input::BalanceWeights;
#[cfg(test)]
pub(crate) use report::balance_report;
pub(crate) use report::balance_summary;

#[cfg(feature = "bench-internals")]
#[must_use]
pub fn benchmark_ecdf_distance_stats(
    case_values: &[f64],
    control_values: &[f64],
) -> Option<(f64, f64)> {
    epistat_epi::engine::balance::ecdf_distance(case_values, control_values).ok()
}

#[cfg(feature = "bench-internals")]
#[must_use]
pub fn benchmark_eqq_distance_stats(
    case_values: &[f64],
    control_values: &[f64],
) -> Option<(f64, f64)> {
    epistat_epi::engine::balance::eqq_distance(case_values, control_values).ok()
}
