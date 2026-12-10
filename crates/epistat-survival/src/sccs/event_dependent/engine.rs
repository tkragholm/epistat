//! The engine forms of [`event_dependent`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;

/// The cases, their first events and doses for [`fit_event_dependent`].
///
/// Doses are ragged: case `i` has `doses[dose_offsets[i]..dose_offsets[i +
/// 1]]`, in increasing order.
#[derive(Debug, Clone, Copy)]
pub struct EventDependentSpec<'a> {
    /// The start of observation of each case.
    pub start: &'a [f64],
    /// The end of observation of each case, exclusive.
    pub end: &'a [f64],
    /// The time of the first event of each case, in `[start, end)`.
    pub event: &'a [f64],
    /// The offsets of each case's doses, one more entry than cases.
    pub dose_offsets: &'a [usize],
    /// The dose dates, increasing within a case.
    pub doses: &'a [f64],
    /// The risk windows of a dose, contiguous, the first starting at or after
    /// the dose date and the last ending at a finite time.
    pub windows: &'a [WindowSpec],
    /// The strictly increasing age cut points.
    pub age_cuts: &'a [f64],
    /// Whether all doses share the coefficients of the windows.
    pub same_dose_parameters: bool,
}

/// What [`fit_event_dependent`] takes besides the data.
#[derive(Debug, Clone, PartialEq)]
pub struct EventDependentOptions {
    /// The outer iteration stops when the Euclidean change of the exposure
    /// coefficients is at most this times their number, as `tolerance` of
    /// `eventdepenexp`.
    pub tolerance: f64,
    /// The most outer iterations.
    pub max_iterations: usize,
    /// The controls of each fit and the policy of the whole; its roles and
    /// terms are not read.
    pub fit: Sccs,
}

/// Fits the self-controlled case series for exposures that the event
/// censors or stops. See the module documentation for the stacked
/// pseudo-likelihood and its sandwich variance.
///
/// # Errors
///
/// An input error when the columns and offsets disagree in length, an
/// observation period is empty, an event lies outside it, the doses of a case
/// are not increasing, the windows are not contiguous, start before the dose
/// or end at an infinite time, the age cuts are not strictly increasing, the
/// tolerance is not positive, or a fit fails.
pub fn fit_event_dependent(
    spec: &EventDependentSpec<'_>,
    opts: &EventDependentOptions,
) -> core::result::Result<EventDependentFit, FitError<EventDependentFit, Error>> {
    let mut fit = event_dependent_unchecked(spec, opts)?;
    let estimated = fit.coefficients.iter().any(Option::is_some);
    fit.diagnostics =
        Diagnostics::default().with_convergence(fit.converged && estimated, fit.iterations);
    crate::bind::settle(fit, |fit| &mut fit.diagnostics, *opts.fit.get_policy())
}
