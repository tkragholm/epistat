//! Constructors for records, dates and outcomes that tests and examples use.

use crate::types::{BaseRecord, MatchDiagnostics, MatchOutcome, MatchedPair};
use epistat_core::Day;

/// Helper for creating a `Day` in tests.
///
/// # Panics
/// Panics if the provided date components are invalid.
#[must_use]
pub const fn date(y: i64, m: i64, d: i64) -> Day {
    Day::from_civil(y, m, d).expect("valid fixed test date")
}

/// The day `days` after `day`, before it for a negative count.
///
/// # Panics
/// Panics for a count that does not fit an `i64` or a day outside the range of
/// [`Day`].
#[must_use]
pub fn days_after(day: Day, days: impl TryInto<i64>) -> Day {
    let days = days.try_into().ok().expect("a day count that fits an i64");
    day.checked_add_days(days).expect("a day in range")
}

/// Helper for creating a `BaseRecord` in tests.
#[must_use]
pub fn record(id: &str, birth_date: Day) -> BaseRecord {
    BaseRecord::new(id, birth_date)
}

/// Helper for creating a `MatchOutcome` in tests.
///
/// # Panics
/// Panics if `pairs.len()` or `matched_cases` cannot be represented as `u32`.
#[must_use]
pub fn test_outcome(
    pairs: Vec<MatchedPair>,
    matched_cases: usize,
    unmatched_cases: usize,
) -> MatchOutcome {
    MatchOutcome {
        avg_controls_per_case: (matched_cases != 0).then(|| {
            f64::from(u32::try_from(pairs.len()).expect("small test vector length"))
                / f64::from(u32::try_from(matched_cases).expect("small matched case count"))
        }),
        used_controls: pairs.len(),
        pairs,
        matched_cases,
        unmatched_cases,
        diagnostics: MatchDiagnostics::default(),
    }
}
