//! Conditional logistic regression for matched sets, as `survival::clogit`.
//!
//! [`fit`] takes the case indicator, the matched set of each row and a design
//! matrix, and fits the conditional likelihood of the cases given the sets.
//! Like `clogit`, it does so as a stratified Cox model: every row has the time
//! 1, a case is an event and a control is censored, the matched sets are the
//! strata, and the cases of a set are tied events at one time. The
//! entry point builds that data itself, so no one has to invent the times.
//!
//! # Likelihood
//!
//! A set with `n` rows of which `d` are cases contributes the probability
//! that the cases are the `d` that they are, out of all the sets of `d` rows
//! from the `n`, each set weighted by the product of its risk scores
//! `exp(beta' x_j + o_j)`. That is the exact partial likelihood of
//! [`Ties::Exact`], whose algorithm, cost and references are in the
//! [`cox::design`](crate::cox::design) module. With one case and `n - 1`
//! controls it is the multinomial logit of the case among the `n`, and with
//! one control and one case the logistic regression of the difference of
//! their covariates. A set without a case or without a control adds nothing to
//! the likelihood, the score or the information.
//!
//! The other methods replace the exact likelihood by an approximation for tied
//! events. `Breslow`, which `clogit` also calls `approximate`, gives every case
//! the whole set as its denominator, and `Efron` removes `k / d` of the cases
//! from the denominator of the `k`-th. They are faster for sets with many
//! cases and give a different estimate.
//!
//! # What is returned
//!
//! The fit is the [`CoxModelFit`] of the Cox fit, with the conventions of
//! `clogit`: `n_rows` counts every row, as `n` of a `clogit` fit does, whether
//! its set has a case or not, `n_events` is the number of cases (or their
//! weight), `log_partial_likelihood` is the conditional log likelihood at the
//! estimate and `null_log_partial_likelihood` the same at zero, which are the
//! two numbers of `loglik` of the fit. The tests, aliased columns and the
//! meaning of `None` are those of [`cox::fit`](crate::cox::fit). Its
//! [`model`](CoxModelFit::model) is [`CoxModel::ConditionalLogit`], so that
//! its coefficient table is of log odds ratios and labels their exponents
//! OR.
//!
//! # Where it differs from clogit
//!
//! With `Exact`, `clogit` ignores case weights with a warning and refuses a
//! cluster-robust variance. Both are an error here. With another method the
//! weights and clusters are passed on to the Cox fit as in `coxph`. The
//! iteration is that of `coxph`: of `coxexact.fit` for the exact method and of
//! `coxph.fit` for the others, since the data have no entry times.
//!
//! # Agreement with R
//!
//! The tests compare coefficients, standard errors, both log likelihoods and
//! the iteration count with `survival::clogit` on the `infert` data and on a
//! simulated set of matched case-control data, for the four methods.

use epistat_linalg::MatRef;

use crate::check::check_lengths;
use crate::cox::{CoxModel, CoxModelFit, CoxOptions, Ties, fit as cox_fit};
use crate::error::Result;
use crate::surv::SurvData;

/// How the cases of a matched set enter the likelihood.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ClogitMethod {
    /// The exact conditional likelihood, `method = "exact"`.
    Exact,
    /// Breslow's approximation, `method = "approximate"`.
    Approximate,
    /// Efron's approximation, `method = "efron"`.
    Efron,
    /// Breslow's approximation, `method = "breslow"`.
    Breslow,
}

/// The rows of matched sets: whether each row is a case, its set, and the
/// optional columns of an offset, case weights and clusters, one value per
/// row. [`fit`] checks them.
#[derive(Debug, Clone, Copy)]
pub struct MatchedSets<'a> {
    /// Whether the row is a case.
    pub case: &'a [bool],
    /// The matched set of the row. The codes may be any `u32` values.
    pub set: &'a [u32],
    /// A term added to the linear predictor of every row.
    pub offset: Option<&'a [f64]>,
    /// Case weights. An error with [`ClogitMethod::Exact`], which has no
    /// weights.
    pub weight: Option<&'a [f64]>,
    /// Cluster codes for a robust variance. An error with
    /// [`ClogitMethod::Exact`].
    pub cluster: Option<&'a [u32]>,
}

impl<'a> MatchedSets<'a> {
    /// The rows of `case` in the sets `set`, without offset, weights or
    /// clusters.
    #[must_use]
    pub const fn new(case: &'a [bool], set: &'a [u32]) -> Self {
        Self {
            case,
            set,
            offset: None,
            weight: None,
            cluster: None,
        }
    }

    /// These rows with an offset.
    #[must_use]
    pub const fn offset(self, offset: &'a [f64]) -> Self {
        Self {
            offset: Some(offset),
            ..self
        }
    }

    /// These rows with case weights.
    #[must_use]
    pub const fn weight(self, weight: &'a [f64]) -> Self {
        Self {
            weight: Some(weight),
            ..self
        }
    }

    /// These rows with clusters.
    #[must_use]
    pub const fn cluster(self, cluster: &'a [u32]) -> Self {
        Self {
            cluster: Some(cluster),
            ..self
        }
    }
}

/// What [`fit`] takes besides the data.
#[derive(Debug, Clone, PartialEq)]
pub struct ClogitOptions {
    /// The treatment of sets with more than one case. `Exact`, as in `clogit`.
    pub method: ClogitMethod,
    /// Starting coefficients, as `init` of `coxph`.
    pub start: Option<Vec<f64>>,
    /// The largest number of trial points, `iter.max` of `coxph.control`.
    pub max_iterations: usize,
    /// The relative change of the log likelihood at convergence, `eps` of
    /// `coxph.control`.
    pub tolerance: f64,
    #[doc(hidden)]
    pub _extensible: epistat_core::Extensible,
}

impl Default for ClogitOptions {
    fn default() -> Self {
        let base = CoxOptions::default();
        Self {
            method: ClogitMethod::Exact,
            start: None,
            max_iterations: base.max_iterations,
            tolerance: base.tolerance,
            _extensible: epistat_core::Extensible::NEW,
        }
    }
}

/// Conditional logistic regression of the cases of `sets` on the columns of
/// `x` within their matched sets, as `survival::clogit`.
///
/// The columns of `sets` and the rows of `x` have one entry per row of the
/// data. Rows with a weight of 0 are left
/// out of the fit, and counted in `n_rows`. See the module documentation for
/// the likelihood and for what the result holds.
///
/// # Errors
///
/// An input error when the columns differ in length,
/// when `x` has no column or a value that is not finite, for the invalid
/// weights, offset, starting values and `tolerance` that [`cox::fit`](crate::cox::fit)
/// refuses, and with the exact method when case weights or clusters are given.
pub fn fit(
    sets: &MatchedSets<'_>,
    x: MatRef<'_, f64>,
    opts: &ClogitOptions,
) -> Result<CoxModelFit> {
    let (case, set) = (sets.case, sets.set);
    check_lengths(&[("case", case.len()), ("set", set.len()), ("x", x.nrows())])?;
    let time = vec![1.0f64; case.len()];
    let status: Vec<i32> = case.iter().map(|&c| i32::from(c)).collect();
    let mut builder = SurvData::builder(&time, &status).stratum(set);
    if let Some(weight) = sets.weight {
        builder = builder.prior_weight(weight);
    }
    if let Some(cluster) = sets.cluster {
        builder = builder.cluster(cluster);
    }
    if let Some(offset) = sets.offset {
        builder = builder.offset(offset);
    }
    let data = builder.build()?;
    let cox = CoxOptions {
        ties: match opts.method {
            ClogitMethod::Exact => Ties::Exact,
            ClogitMethod::Approximate | ClogitMethod::Breslow => Ties::Breslow,
            ClogitMethod::Efron => Ties::Efron,
        },
        start: opts.start.clone(),
        max_iterations: opts.max_iterations,
        tolerance: opts.tolerance,
        ..CoxOptions::default()
    };
    let mut fit = cox_fit(&data, x, &cox)?;
    fit.record.model = CoxModel::ConditionalLogit;
    Ok(fit)
}

/// The 0.3 name of [`fit`].
#[doc(hidden)]
#[deprecated(since = "0.4.0", note = "use clogit::fit; removed in 0.5.0")]
pub fn clogit(
    sets: &MatchedSets<'_>,
    x: MatRef<'_, f64>,
    opts: &ClogitOptions,
) -> Result<CoxModelFit> {
    fit(sets, x, opts)
}
