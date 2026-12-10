//! The engine forms of [`protocol`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;

/// The panel of a sequential trial emulation in columns: one row per person and
/// period, ordered by person and then period.
#[derive(Debug, Clone, Copy)]
pub struct ProtocolPanel<'a> {
    /// The person (the unit) and the period of each row, sorted by person and
    /// then period, each pair once.
    pub panel: Panel<'a>,
    /// The treatment in the period.
    pub treatment: &'a [bool],
    /// Whether the person is eligible for a trial that starts in the period.
    pub eligible: &'a [bool],
    /// Whether the outcome happens in the period.
    pub outcome: &'a [bool],
}

/// The rows that `TrialEmulation` (version 0.0.5) fits the models of the
/// switch weights on in a per-protocol analysis.
///
/// # The rule
///
/// For each person the rows before the first eligible row and after the first
/// outcome are not used. On the rows that remain, with $a_t$ the treatment of a
/// row, $a_{t-1}$ that of the row before (0 in the first) and a switch where the
/// two differ, a row is in the fits while the person follows a regime that
/// started at an eligible row and has not stopped:
///
/// * at an eligible row a person who follows no regime starts the regime of
///   the row's treatment;
/// * a switch at an eligible row starts the regime of the new treatment;
/// * a switch at a row that is not eligible stops the regime. The row of the
///   switch is still in the fits, and the rows after it are not, until the
///   next eligible row starts a regime again.
///
/// This is `TrialEmulation:::data_manipulation` with its C++ `censor_func`.
/// Every row of the per-protocol follow-up of every trial lies in these rows,
/// since a trial starts at an eligible row and its follow-up ends before the
/// first switch.
///
/// # Errors
///
/// An input error for columns of another length than the panel.
pub fn protocol_rows(panel: &ProtocolPanel<'_>) -> Result<ProtocolRows> {
    let n = panel.panel.len();
    let unit = panel.panel.unit();
    check_lengths(&[
        ("panel", n),
        ("treatment", panel.treatment.len()),
        ("eligible", panel.eligible.len()),
        ("outcome", panel.outcome.len()),
    ])?;
    let mut fitted = vec![false; n];
    let mut previous = vec![false; n];
    let mut start = 0;
    while start < n {
        let end = (start..n).find(|&i| unit[i] != unit[start]).unwrap_or(n);
        previous[start + 1..end].copy_from_slice(&panel.treatment[start..end - 1]);
        if let Some(first) = (start..end).find(|&i| panel.eligible[i]) {
            previous[first] = false;
            let last = (first..end).find(|&i| panel.outcome[i]).unwrap_or(end - 1);
            follow(panel, first, last, &mut fitted);
        }
        start = end;
    }
    Ok(ProtocolRows { fitted, previous })
}
