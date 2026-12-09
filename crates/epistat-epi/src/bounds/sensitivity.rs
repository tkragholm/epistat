//! Bounds on the risk difference under a limited departure from
//! exchangeability within strata, and the tipping point at which they reach
//! no effect.
//!
//! # The definition
//!
//! Within each stratum $s$ of the measured covariates, exchangeability says
//! that the persons who did not get a treatment would have had the same risk
//! under it as those who did. The sensitivity parameter $\delta$ allows them
//! to differ by at most $\delta$, for both potential outcomes:
//!
//! $$
//! \begin{aligned}
//! \bigl\lvert \mathbb{E}[Y(1) \mid A = 0, s] - \mathbb{E}[Y(1) \mid A = 1, s] \bigr\rvert &\le \delta, \cr
//! \bigl\lvert \mathbb{E}[Y(0) \mid A = 1, s] - \mathbb{E}[Y(0) \mid A = 0, s] \bigr\rvert &\le \delta.
//! \end{aligned}
//! $$
//!
//! With $p$ the treated share of a stratum and $r_1$, $r_0$ its observed
//! risks, the risks then lie in
//!
//! $$
//! \begin{aligned}
//! \mathbb{E}[Y(1) \mid s] &\in p r_1 + (1 - p) \bigl[\max(0, r_1 - \delta), \min(1, r_1 + \delta)\bigr], \cr
//! \mathbb{E}[Y(0) \mid s] &\in (1 - p) r_0 + p \bigl[\max(0, r_0 - \delta), \min(1, r_0 + \delta)\bigr],
//! \end{aligned}
//! $$
//!
//! and the risk difference between the opposite ends, averaged over the
//! strata with their weights. At $\delta = 0$ both ends are the standardised
//! risk difference, the g-formula over the strata; at $\delta = 1$ nothing is
//! assumed and they are Manski's bounds of [`ate_bounds`](crate::bounds::ate_bounds).
//! A stratum with persons in one arm only has no observed risk to compare
//! with, and its unobserved mean lies anywhere in $[0, 1]$ for every $\delta$.
//! The standard errors of the ends are the delta method's, as in
//! [`crate::bounds`], with a kink, and no standard error, where $r \pm \delta$
//! meets 0 or 1 exactly.
//!
//! # The tipping point
//!
//! The interval widens as $\delta$ grows, its lower end falling and its upper
//! end rising, and it always holds 0 at $\delta = 1$. The tipping point is the
//! smallest $\delta$ at which it holds 0: the departure from exchangeability,
//! in risk within strata, that the conclusion about the sign of the effect
//! can bear. It is 0 when the interval holds 0 already at $\delta = 0$. Each
//! end is piecewise linear in $\delta$, with its breaks where $r_1 - \delta$ or
//! $r_0 - \delta$ reaches 0 or $r_1 + \delta$ or $r_0 + \delta$ reaches 1.
//! [`tipping_point`] finds the
//! segment between two breaks where the end crosses 0 by bisection over the
//! sorted breaks and solves the line there, so the result is exact but for
//! rounding.
//!
//! The parameter is on the risk-difference scale and in units of risk, where
//! the E-value of [`crate::evalue`] measures confounding on the risk-ratio
//! scale by the strength of an unmeasured confounder's associations.
//!
//! # References
//!
//! 1. Manski CF. Nonparametric bounds on treatment effects. Am Econ Rev.
//!    1990;80(2):319-23.
//! 2. Díaz I, van der Laan MJ. Sensitivity analysis for causal inference
//!    under unmeasured confounding and measurement error problems. Int J
//!    Biostat. 2013;9(2):149-60.

use epistat_core::InputError;

use crate::bounds::stratum::{self, Rule};
use crate::bounds::{Bounds, StratumShares, stratum_weights};
use crate::{Counts2x2, Error};

/// The bounds on the average effect of the treatment of the tables
/// `strata`, one [`Counts2x2`] per stratum with the treated as the exposed,
/// when within each stratum each unobserved mean of a potential outcome is
/// within `delta` of its observed mean; see the [module](self).
///
/// ```
/// use epistat_epi::Counts2x2;
/// use epistat_epi::bounds::StratumShares;
/// use epistat_epi::bounds::sensitivity::sensitivity_bounds;
///
/// let table = Counts2x2 {
///     exposed_cases: 30.0,
///     exposed_noncases: 70.0,
///     unexposed_cases: 40.0,
///     unexposed_noncases: 260.0,
/// };
/// let exchangeable = sensitivity_bounds(&[table], 0.0, StratumShares::Observed)?;
/// let crude = 0.3 - 40.0 / 300.0;
/// assert!((exchangeable.effect().lower.value - crude).abs() < 1e-12);
/// let wider = sensitivity_bounds(&[table], 0.05, StratumShares::Observed)?;
/// assert!((wider.effect().lower.value - (crude - 0.05)).abs() < 1e-12);
/// # Ok::<(), epistat_epi::Error>(())
/// ```
///
/// # Errors
///
/// [`Error::Input`] when `delta` is negative or not finite, and for the
/// tables and weights as [`ate_bounds`](crate::bounds::ate_bounds).
pub fn sensitivity_bounds(
    strata: &[Counts2x2],
    delta: f64,
    weights: StratumShares<'_>,
) -> Result<Bounds, Error> {
    if !delta.is_finite() {
        return Err(Error::Input(InputError::NotFinite {
            what: "delta",
            row: 0,
            column: None,
        }));
    }
    if delta < 0.0 {
        return Err(Error::Input(InputError::Domain {
            what: "delta",
            value: delta,
            domain: "[0, inf)",
            row: None,
        }));
    }
    let bounds = stratum::bounds(strata, weights, Rule::Delta(delta))?;
    Ok(always(bounds))
}

/// The bounds of a rule whose intervals always hold the observed risk.
fn always(bounds: Option<(Bounds, Vec<usize>)>) -> Bounds {
    bounds
        .expect("the interval of each unobserved mean holds the observed mean")
        .0
}

/// A stratum's terms of the two ends as functions of $\delta$.
struct Line {
    weight: f64,
    /// $q_{11} - q_{01}$, the share of the stratum that is a treated case
    /// less the share that is an untreated case: the observed parts.
    observed: f64,
    /// The untreated share and the treated risk, if there are treated.
    untreated: f64,
    risk1: Option<f64>,
    /// The treated share and the untreated risk, if there are untreated.
    treated: f64,
    risk0: Option<f64>,
}

impl Line {
    /// The stratum's lower end at `delta`.
    fn lower(&self, delta: f64) -> f64 {
        let low1 = self.risk1.map_or(0.0, |r| (r - delta).max(0.0));
        let high0 = self.risk0.map_or(1.0, |r| (r + delta).min(1.0));
        self.observed + self.untreated * low1 - self.treated * high0
    }

    /// The stratum's upper end at `delta`.
    fn upper(&self, delta: f64) -> f64 {
        let high1 = self.risk1.map_or(1.0, |r| (r + delta).min(1.0));
        let low0 = self.risk0.map_or(0.0, |r| (r - delta).max(0.0));
        self.observed + self.untreated * high1 - self.treated * low0
    }
}

/// The smallest $\delta$ at which the bounds of [`sensitivity_bounds`] hold 0,
/// in $[0, 1]$; see the [module](self).
///
/// ```
/// use epistat_epi::Counts2x2;
/// use epistat_epi::bounds::StratumShares;
/// use epistat_epi::bounds::sensitivity::{sensitivity_bounds, tipping_point};
///
/// let table = Counts2x2 {
///     exposed_cases: 30.0,
///     exposed_noncases: 70.0,
///     unexposed_cases: 40.0,
///     unexposed_noncases: 260.0,
/// };
/// let delta = tipping_point(&[table], StratumShares::Observed)?;
/// // The crude difference, 1/6, over the unit by which the lower end falls.
/// assert!((delta - 1.0 / 6.0).abs() < 1e-12);
/// let at = sensitivity_bounds(&[table], delta, StratumShares::Observed)?;
/// assert!(at.effect().lower.value.abs() < 1e-12);
/// # Ok::<(), epistat_epi::Error>(())
/// ```
///
/// # Errors
///
/// As [`sensitivity_bounds`].
pub fn tipping_point(strata: &[Counts2x2], weights: StratumShares<'_>) -> Result<f64, Error> {
    let (w, persons) = stratum_weights(strata, weights)?;
    let mut lines = Vec::new();
    let mut breaks = vec![1.0];
    for ((t, &weight), &n) in strata.iter().zip(&w).zip(&persons) {
        if weight == 0.0 {
            continue;
        }
        let arm1 = t.exposed_cases + t.exposed_noncases;
        let arm0 = t.unexposed_cases + t.unexposed_noncases;
        let risk1 = (arm1 > 0.0).then(|| t.exposed_cases / arm1);
        let risk0 = (arm0 > 0.0).then(|| t.unexposed_cases / arm0);
        for r in risk1.into_iter().chain(risk0) {
            breaks.extend([r, 1.0 - r]);
        }
        lines.push(Line {
            weight,
            observed: t.exposed_cases / n - t.unexposed_cases / n,
            untreated: arm0 / n,
            risk1,
            treated: arm1 / n,
            risk0,
        });
    }
    let lower = |d: f64| lines.iter().map(|l| l.weight * l.lower(d)).sum::<f64>();
    let upper = |d: f64| lines.iter().map(|l| l.weight * l.upper(d)).sum::<f64>();
    // The end that excludes 0 at δ = 0, as a function that falls to at most
    // 0 by δ = 1.
    let above = if lower(0.0) > 0.0 {
        true
    } else if upper(0.0) < 0.0 {
        false
    } else {
        return Ok(0.0);
    };
    let end = |d: f64| if above { lower(d) } else { -upper(d) };
    breaks.retain(|&b| b > 0.0 && b <= 1.0);
    breaks.sort_by(f64::total_cmp);
    breaks.dedup();
    // The first break at which the end is at most 0; it falls with δ and is
    // at most 0 at δ = 1, the last break.
    let k = breaks.partition_point(|&b| end(b) > 0.0);
    let Some(&b) = breaks.get(k) else {
        return Ok(1.0);
    };
    let a = if k == 0 { 0.0 } else { breaks[k - 1] };
    let (fa, fb) = (end(a), end(b));
    Ok(a + (b - a) * fa / (fa - fb))
}
