//! The engine forms of [`msreg`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;

/// What [`fit`] takes besides the data and the covariates.
#[derive(Debug, Clone, PartialEq)]
pub struct MsOptions {
    /// How tied events enter the partial likelihood, as in [`Cox`].
    /// `Efron`, as in `coxph`.
    pub ties: CoxTies,
    /// The rule that makes times equal when they differ by rounding error,
    /// applied before the follow-up is checked. The default is the rule of
    /// `survival::aeqSurv`, which `coxph` applies.
    pub timefix: TimeFix,
    /// The transitions of the model, from state and to state, in any order. The
    /// default is those the data has, [`observed_transitions`].
    pub transitions: Option<Vec<(u32, u32)>>,
    /// The coefficients.
    pub terms: MsTerms,
    /// The baseline hazards.
    pub baseline: MsBaseline,
    /// The covariance of the coefficients: [`Vcov::Cluster`], the
    /// cluster-robust one with the subject (or the cluster column of the
    /// data) as the cluster, as `coxph` does with an `id`, or
    /// [`Vcov::ModelBased`]. [`Vcov::Robust`] is the sandwich with the
    /// subject as the cluster too, since a subject's rows are not
    /// independent.
    pub vcov: Vcov,
    /// The starting values of the coefficients, one per term, as in
    /// [`Cox`].
    pub start: Option<Vec<f64>>,
    /// The largest number of trial points, as in [`Cox`].
    pub max_iterations: usize,
    /// The relative change of the log partial likelihood at which the iteration
    /// stops, as in [`Cox`].
    pub tolerance: f64,
}

/// The transitions the data has among the rows of positive weight: the pairs of
/// the state a row starts in and the state it ends in, in the order of the
/// state they leave and the state they enter.
///
/// The times go through `timefix` and the follow-up is checked as in [`fit`].
///
/// # Errors
///
/// An input error as for [`fit`], for the data and the follow-up.
pub fn observed_transitions(data: &SurvData<'_>, timefix: TimeFix) -> Result<Vec<(u32, u32)>> {
    let (data, istate) = resolve(data, timefix)?;
    stack::observed(&data, &istate)
}

/// Fit the transition-specific Cox models of a multi-state process.
///
/// `data` has an id, `n_codes` states and, usually, a start column and an
/// `istate`. `x` has one row for each row of `data` and the covariates in its
/// columns. See the [module documentation](crate::msreg) for the model, the rows and
/// the terms.
///
/// Without covariates and without terms, which is `x` with no column and
/// [`MsTerms::Separate`] or [`MsTerms::Common`], the model is the baseline
/// hazards only, and the predictions are the Nelson-Aalen type estimates of
/// each transition. [`MsModel::estimates`] is then empty, and `fit` is the
/// [`Cox::fit`](crate::cox::Cox::fit) of a design without columns.
///
/// # Errors
///
/// An input error when `data` has no id column, one status code, or
/// interval-censored times, when the follow-up of a subject has an overlap, a
/// jump or a teleport, when a row of positive weight starts in an unknown state
/// or ends in the state it starts in, when `x` has another number of rows than
/// `data` or a value that is not finite, when a transition is out of range, a
/// duplicate or leaves and enters one state, when a term names a column or a
/// transition that does not exist or two terms give one covariate in one
/// transition two coefficients, when `baseline` or `start` have the
/// wrong length, and as [`Cox::fit`](crate::cox::Cox::fit) for its options.
pub fn fit(data: &SurvData<'_>, x: MatRef<'_, f64>, opts: &MsOptions) -> Result<MsModel> {
    stack::fit(data, x, opts)
}
