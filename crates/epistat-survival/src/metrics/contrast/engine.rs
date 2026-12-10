//! The engine forms of [`contrast`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;

/// What the contrasts take.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ContrastOptions {
    /// The confidence level of the limits, `conf.int` of `Score`.
    pub level: Level,
}

/// The Brier score of `model` minus that of `reference`.
///
/// Both scores must have been made with
/// [`RowInfluence::Keep`](crate::concordance::RowInfluence::Keep) and
/// standard errors, on the same data and times.
///
/// # Errors
///
/// An input error when a score has no influence function, when the two are
/// at different times or from data of different numbers of rows, when their
/// influence functions are of other rows, or when a score or influence
/// function does not have one value or column per time.
pub fn brier_difference(
    model: &ScoreBrier,
    reference: &ScoreBrier,
    opts: &ContrastOptions,
) -> Result<ScoreContrast> {
    if model.times != reference.times
        || model.n_rows != reference.n_rows
        || model.n_used != reference.n_used
    {
        return Err(Error::fit(
            "the two scores must be on the same data and times",
        ));
    }
    let values = |s: &ScoreBrier| s.brier.iter().map(|&b| Some(b)).collect::<Vec<_>>();
    contrast(
        &model.times,
        model.n_used,
        &values(model),
        &values(reference),
        model.influence.as_ref(),
        reference.influence.as_ref(),
        *opts,
    )
}

/// The area under the curve of `model` minus that of `reference`.
///
/// # Errors
///
/// As [`brier_difference`].
pub fn auc_difference(
    model: &Auc,
    reference: &Auc,
    opts: &ContrastOptions,
) -> Result<ScoreContrast> {
    if model.times != reference.times
        || model.n_rows != reference.n_rows
        || model.n_used != reference.n_used
    {
        return Err(Error::fit(
            "the two areas must be on the same data and times",
        ));
    }
    contrast(
        &model.times,
        model.n_used,
        &model.auc,
        &reference.auc,
        model.influence.as_ref(),
        reference.influence.as_ref(),
        *opts,
    )
}
