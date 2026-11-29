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

/// The code of a test label of at most four bytes: its bytes as a big-endian
/// integer, padded with zeros. Codes order as the labels do under `str::cmp`,
/// so a test written with labels matches as the labels would.
///
/// # Panics
/// Panics for a label longer than four bytes.
#[must_use]
pub const fn code(label: &str) -> u32 {
    let bytes = label.as_bytes();
    assert!(bytes.len() <= 4, "a test label is at most four bytes");
    let mut word = [0_u8; 4];
    let mut at = 0;
    while at < bytes.len() {
        word[at] = bytes[at];
        at += 1;
    }
    u32::from_be_bytes(word)
}

/// The code of a generated test label `{prefix}{n}`: the prefix byte in the
/// high eight bits and `n` below, so the labels of one prefix order by `n` and
/// the prefixes in their byte order.
///
/// # Panics
/// Panics for an `n` of 2^24 or more.
#[must_use]
pub fn numbered(prefix: u8, n: impl TryInto<u32>) -> u32 {
    let n = n.try_into().ok().filter(|&n| n < 1 << 24);
    (u32::from(prefix) << 24) | n.expect("a number below 2^24")
}

/// The label of a code that [`code`] made.
///
/// # Panics
/// Panics for a code that is not of a label.
#[must_use]
pub fn label(code: u32) -> String {
    let bytes = code.to_be_bytes();
    let len = bytes.iter().position(|&byte| byte == 0).unwrap_or(4);
    String::from_utf8(bytes[..len].to_vec()).expect("the code of a label")
}

/// Helper for creating a `BaseRecord` in tests, coded with [`code`].
#[must_use]
pub fn record(label: &str, birth_date: Day) -> BaseRecord {
    BaseRecord::new(code(label), birth_date)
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
