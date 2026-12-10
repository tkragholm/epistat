//! The engine forms of [`informative`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;

/// Counts the informative matched sets of a conditional logistic model with the
/// design `x`, one row per entry of `case` and `set`. Rows with `weight` 0 are
/// left out.
///
/// # Errors
///
/// An input error when the columns differ in length, `x` has no column or a
/// value that is not finite, or a weight is negative or not finite.
pub fn informative_sets(
    case: &[bool],
    set: &[u32],
    x: MatRef<'_, f64>,
    weight: Option<&[f64]>,
) -> Result<InformativeSets> {
    check_lengths(&[("case", case.len()), ("set", set.len()), ("x", x.nrows())])?;
    if let Some(w) = weight {
        check_lengths(&[("case", case.len()), ("weight", w.len())])?;
        check::weights("weight", w)?;
    }
    count(case, set, x, weight)
}

/// Counts the strata of a stratified Cox model that can carry information
/// about the columns of `x`: those with at least one event and one row without
/// an event, in which a column varies. A row has the event when its status is
/// not 0. Without strata the data are one stratum. See the module documentation
/// for what the count means for a Cox model.
///
/// # Errors
///
/// An input error when `x` does not have one row per row of the data, has no
/// column or has a value that is not finite, and for interval-censored data.
pub fn informative_strata(data: &SurvData<'_>, x: MatRef<'_, f64>) -> Result<InformativeSets> {
    let status = data.followup().status();
    check_lengths(&[("status", status.len()), ("x", x.nrows())])?;
    let case: Vec<bool> = status.iter().map(|&s| s != 0).collect();
    match data.stratum() {
        Some(stratum) => count(&case, stratum, x, data.weight()),
        None => count(&case, &vec![0; case.len()], x, data.weight()),
    }
}
