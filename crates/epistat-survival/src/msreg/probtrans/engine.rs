//! The engine forms of [`probtrans`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;

/// The options of [`probtrans`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProbTransOptions {
    /// Whether to give the standard errors, `variance` of `probtrans`. They
    /// need the covariances of the cumulative hazards.
    pub se: StandardErrors,
    /// The form of the variance.
    pub method: ProbTransMethod,
    /// The direction of the product.
    pub direction: ProbTransDirection,
    /// Whether to give the covariance matrix of all the transition
    /// probabilities at each time, `covariance` of `probtrans`. As there,
    /// [`TransitionCovariance::Keep`] implies the standard errors.
    pub covariance: TransitionCovariance,
}

/// The transition probabilities of the cumulative hazards by the product
/// integral, with the standard errors of `mstate`.
///
/// The probabilities are those of `probtrans(msfit, predt)` of `mstate`, for
/// every state at `predt` for the forward direction and at the earlier times
/// for the fixed horizon. See [`Probtrans`](crate::Probtrans) for the
/// formulas.
///
/// # Errors
///
/// An input error when `predt` is not finite, when the standard errors or
/// the covariance are asked for and the cumulative hazards have no covariances,
/// when a transition of `h` is not between its states or its hazards and
/// covariances are not one for each transition and time,
/// when no time is after `predt` (forward) or at or before it (fixed horizon),
/// and when the diagonal of `I + dA` is negative at an event time, which is where
/// `probtrans` warns that the estimate may not be meaningful: the hazards of
/// the profile are too large for one step of the product integral.
pub fn probtrans(h: &CumulativeHazards, predt: f64, opts: &ProbTransOptions) -> Result<ProbTrans> {
    if !predt.is_finite() {
        return Err(Error::from(InputError::Domain {
            what: "predt",
            value: predt,
            domain: "(-inf, inf)",
            row: None,
        }));
    }
    let variance = opts.se.computed() || opts.covariance.kept();
    if variance && h.covariance.is_none() {
        return Err(Error::fit(
            "se: the cumulative hazards have no covariances; ask `msfit` for them or set `se` false",
        ));
    }
    check_hazards(h)?;
    let s = h.n_states as usize;
    match opts.direction {
        ProbTransDirection::Forward => forward(h, predt, *opts, s, variance),
        ProbTransDirection::FixedHorizon => fixed_horizon(h, predt, *opts, s, variance),
    }
}

/// [`probtrans`] for each of several sets of cumulative hazards, in the order
/// given, evaluated in parallel with a result that does not depend on the
/// number of threads.
///
/// # Errors
///
/// As [`probtrans`], for the first set in the order given that fails.
pub fn probtrans_many(
    hazards: &[CumulativeHazards],
    predt: f64,
    opts: &ProbTransOptions,
) -> Result<Vec<ProbTrans>> {
    let results: Vec<Result<ProbTrans>> = hazards
        .par_iter()
        .map(|h| probtrans(h, predt, opts))
        .collect();
    results.into_iter().collect()
}
