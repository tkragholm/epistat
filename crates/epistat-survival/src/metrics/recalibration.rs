//! Calibration from pseudo-values of the risk: the nearest-neighbour curve of
//! `riskRegression::plotCalibration` and a calibration slope and intercept.
//!
//! The pseudo-value of the event by `t` of row `i` is the leave-one-out
//! jackknife `n F(t) - (n - 1) F_(-i)(t)` of the Kaplan-Meier or Aalen-Johansen
//! estimate `F` of the whole sample. It is a value whose mean given the
//! covariates is the risk by `t` whatever the censoring, so it can be compared
//! with a predicted risk by averaging or by regression, without weights. These
//! are the pseudo-values `Score` makes with `cens.method = "pseudo"` from
//! `prodlim::jackknife`.
//!
//! # What `riskRegression` offers
//!
//! `plotCalibration` has two methods. `method = "quantile"` groups the rows by
//! the predictions and estimates the risk of each group by product limit
//! ([`calibration::estimate`](super::calibration::estimate)); `pseudo = TRUE`
//! only draws the pseudo-values as points and leaves the curve unchanged.
//! `method = "nne"` smooths: with `cens.method = "local"` by a product-limit
//! estimate in a neighbourhood, and with another value by averaging the
//! pseudo-values in the neighbourhood. [`smoothed_curve`] is that average.
//! Neither `plotCalibration` nor `Score` computes a calibration slope or
//! intercept, or confidence limits of the observed risk, and none are computed
//! for the curve here.
//!
//! # Smoothed curve
//!
//! The predictions are rounded to `rounding` decimals (2 in `plotCalibration`)
//! unless the bandwidth is at least 1, with R's rule for `round`. Let `u_1 < ...
//! < u_m` be the distinct values and `c_k` the number of rows with a value up
//! to `u_k`. With `r = floor(bandwidth N)` the neighbourhood of `u_k` is the
//! rows at sorted positions `c_k - r` to `c_k + r`, clipped to `1..N`, and
//! widened or cut so that it holds whole groups of tied values: its first
//! position moves back to the first of its tie group, and its last moves back
//! to the end of the previous group when it would cut a group. The point of the
//! curve is `u_k` and the mean of the pseudo-values of the rows of the
//! neighbourhood, the sum taken in the order of the rows. With a bandwidth of 1
//! or more the curve is the one point, the mean prediction and the mean
//! pseudo-value. `prodlim::neighborhood` with a box kernel.
//!
//! The bandwidth is the caller's: `plotCalibration` chooses it by the direct
//! plug-in rule of `KernSmooth::dpik`, which is not implemented, and its
//! `"smooth"` value `N^(-1/4)` is [`Bandwidth::Smooth`].
//!
//! # Slope and intercept
//!
//! The pseudo-values `y_i` of the risk by `t` are regressed on the predictions
//! by a generalised estimating equation with independence, a Gaussian variance
//! and a link, as `geepack::geese.fit(mean.link = "logit"` or `"cloglog",
//! family = gaussian())` with one row per subject:
//!
//! ```text
//! E y_i = g^-1(a + b g(R_i)),     g = logit or complementary log-log.
//! ```
//!
//! A prediction that is right on average at every level has `a = 0` and `b =
//! 1`. The slope below 1 means predictions that are too extreme, above 1 too
//! cautious, on the scale of `g`. The complementary log-log scale is the scale
//! of a proportional-hazards model, on which the slope of a Cox model's linear
//! predictor is read. The covariance is the sandwich, `A^-1 M A^-1` with the
//! information `A = sum d_i^2 x_i x_i'` and `M = sum d_i^2 (y_i - mu_i)^2 x_i
//! x_i'`, `d_i = d mu_i / d eta_i` and one row per subject, which is `geese`'s
//! robust variance. This is the logistic recalibration of a risk prediction on
//! pseudo-values, not an estimate that `riskRegression` has a counterpart of; it
//! is checked against `geese.fit` on the pseudo-values of `prodlim`.
//!
//! The predictions must lie strictly between 0 and 1, since the link is
//! infinite at the ends.
//!
//! # Errors of the computed numbers
//!
//! The pseudo-values are sums over the risk sets of at most `n` terms. The
//! regression is solved to a relative step of `1e-8`, which the options can
//! tighten, and its coefficients are as accurate as the information's
//! condition number times the rounding unit allows. The tests state the
//! bounds.
//!
//! # References
//!
//! 1. Andersen PK, Perme MP. Pseudo-observations in survival analysis. Stat
//!    Methods Med Res 2010;19(1):71-99. doi:10.1177/0962280209105020
//! 2. Gerds TA, Andersen PK, Kattan MW. Calibration plots for risk prediction
//!    models in the presence of competing risks. Stat Med 2014;33(18):3191-203.
//!    doi:10.1002/sim.6152
//! 3. Austin PC, Harrell FE, van Klaveren D. Graphical calibration curves and
//!    the integrated calibration index (ICI) for survival models. Stat Med
//!    2020;39(21):2714-42. doi:10.1002/sim.8570
//! 4. Liang KY, Zeger SL. Longitudinal data analysis using generalized linear
//!    models. Biometrika 1986;73(1):13-22.

#![expect(
    clippy::float_cmp,
    reason = "tied predictions are equal values, which is the definition of a tie"
)]

use epistat_core::{Covariance, Horizon, InputError};
use epistat_linalg::Mat;

use super::prepare::{check_times, sort_rows};
use crate::error::{Error, Result};
use crate::pseudo::regression::{self, Settings};
use crate::pseudo::{PseudoMethod, PseudoOptions, Target};
use crate::surv::SurvData;
use crate::timefix::TimeFix;

pub(crate) mod engine;
pub(crate) use engine::*;

/// The size of the neighbourhoods of the smoothed curve, as a fraction of the
/// number of rows.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum Bandwidth {
    /// This fraction, `bandwidth = ` a number of `neighborhood`. At least 1
    /// gives one point.
    Fixed(f64),
    /// `N^(-1/4)`, the `"smooth"` bandwidth of `prodlim`.
    Smooth,
}


impl SmoothOptions {
    /// The options with the given bandwidth and the defaults of `Score` and
    /// `plotCalibration` for the others.
    #[must_use]
    pub fn new(bandwidth: Bandwidth) -> Self {
        Self {
            timefix: TimeFix::Exact,
            cause: None,
            bandwidth,
            rounding: Some(2),
        }
    }
}

/// One point of the smoothed curve.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct SmoothedPoint {
    /// The distinct predicted risk, after rounding.
    pub predicted: f64,
    /// The mean pseudo-value of the rows of the neighbourhood.
    pub observed: f64,
    /// The number of rows of the neighbourhood.
    pub n_neighbours: usize,
}

/// The smoothed calibration curve at one time.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct SmoothedCurve {
    /// The time the risks are for.
    pub time: f64,
    /// The fraction of rows in a neighbourhood that was used.
    pub bandwidth: f64,
    /// One point for each distinct predicted risk, ascending.
    pub points: Vec<SmoothedPoint>,
    /// The number of rows given.
    pub n_rows: usize,
    /// The number of rows of positive weight.
    pub n_used: usize,
}

/// The pseudo-values of the risk by `time` of the used rows, in the order of the
/// data, with the rows they belong to.
fn pseudo_risk(
    data: &SurvData<'_>,
    time: f64,
    timefix: TimeFix,
    cause: Option<u32>,
) -> Result<(Vec<u32>, Vec<f64>)> {
    let cause = super::prepare::event_code(data, cause)?;
    if data.cluster().is_some() || data.id().is_some() || data.stratum().is_some() {
        return Err(Error::not_applicable(
            "pseudo-values of the risk are of the whole sample: the data must have no \
             cluster, id or stratum column",
        ));
    }
    let sorted = sort_rows(data, timefix, Some(cause))?;
    check_times(&[time], sorted.max_time)?;
    let options = PseudoOptions {
        method: PseudoMethod::Jackknife,
        timefix,
        ..PseudoOptions::new(Target::CumulativeIncidence { cause })
    };
    let made = crate::pseudo::estimate(data, &[time], &options)?;
    // Without a cluster or id column the subjects are the used rows, ascending.
    if made.subject.windows(2).any(|w| w[1] <= w[0]) {
        return Err(Error::internal("pseudo-value subjects are not rows"));
    }
    Ok((made.subject, made.values))
}

/// `floor(x)` of a value that is at least 0 and below the number of rows.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "x is a non-negative fraction of the number of rows, which fits a usize"
)]
fn floor_to_usize(x: f64) -> usize {
    x.floor() as usize
}

/// R's `round(x, digits)` of R 4.0.0 and later: of the two decimals either side
/// of `x` the nearer, and the one with the even last digit when they are
/// equally near.
fn round_like_r(x: f64, digits: i32) -> f64 {
    if !x.is_finite() || digits > 15 {
        return x;
    }
    let negative = x < 0.0;
    let x = x.abs();
    let p10 = 10f64.powi(digits);
    let scaled = x * p10;
    let lower = scaled.floor();
    let (xd, xu) = (lower / p10, scaled.ceil() / p10);
    let (dd, du) = (x - xd, xu - x);
    let even = (lower % 2.0) == 0.0;
    let r = if dd < du || (even && dd == du) {
        xd
    } else {
        xu
    };
    if negative { -r } else { r }
}


fn check_risk(risk: &[f64], n_rows: usize, open: bool) -> Result<()> {
    if risk.len() != n_rows {
        if risk.is_empty() {
            return Err(Error::from(InputError::Empty { what: "risk" }));
        }
        return Err(Error::from(InputError::Length {
            what: "risk",
            expected: n_rows,
            found: risk.len(),
        }));
    }
    for (position, &p) in risk.iter().enumerate() {
        let ok = if open {
            p > 0.0 && p < 1.0
        } else {
            (0.0..=1.0).contains(&p)
        };
        if !ok {
            if !p.is_finite() {
                return Err(Error::from(InputError::NotFinite {
                    what: "risk",
                    row: position,
                    column: None,
                }));
            }
            return Err(Error::value(format!(
                "risk: row {position} is {p}, which is not a probability{}",
                if open {
                    " strictly between 0 and 1"
                } else {
                    ""
                }
            )));
        }
    }
    Ok(())
}

/// The scale on which the slope and the intercept are read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum RecalibrationScale {
    /// The log odds, `log(R / (1 - R))`.
    Logit,
    /// The log cumulative hazard, `log(-log(1 - R))`.
    Cloglog,
}

impl RecalibrationScale {
    const fn link(self) -> epistat_glm::Link {
        match self {
            Self::Logit => epistat_glm::Link::Logit,
            Self::Cloglog => epistat_glm::Link::Cloglog,
        }
    }
}


impl RecalibrationOptions {
    /// The options for a scale with the defaults of `glm.control`.
    #[must_use]
    pub fn new(scale: RecalibrationScale) -> Self {
        Self {
            timefix: TimeFix::Exact,
            cause: None,
            scale,
            tolerance: 1e-8,
            max_iterations: 25,
        }
    }
}

/// The calibration intercept and slope at one time.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Recalibration {
    /// The time the risks are for.
    pub time: f64,
    /// The intercept `a`: 0 for predictions that are right on average.
    pub intercept: f64,
    /// The slope `b`: 1 for predictions that are right at every level.
    pub slope: f64,
    /// The sandwich covariance of `(a, b)`, 2 by 2.
    pub covariance: Covariance,
    /// The information matrix `A` of the fit, row-major.
    pub information: [f64; 4],
    /// The condition number of `A` in the 1-norm. The coefficients lose about
    /// this many times the rounding unit to the solve.
    pub information_condition: f64,
    /// The scale.
    pub scale: RecalibrationScale,
    /// The number of rows given.
    pub n_rows: usize,
    /// The number of rows of positive weight.
    pub n_used: usize,
    /// Whether the iteration stopped on its tolerance.
    pub converged: bool,
    /// The number of steps taken.
    pub iterations: usize,
}

impl Recalibration {
    /// The standard error of the intercept, `None` where its variance is
    /// undefined.
    #[must_use]
    pub fn se_intercept(&self) -> Option<f64> {
        self.covariance.get(0, 0).map(|v| v.max(0.0).sqrt())
    }

    /// The standard error of the slope, `None` where its variance is
    /// undefined.
    #[must_use]
    pub fn se_slope(&self) -> Option<f64> {
        self.covariance.get(1, 1).map(|v| v.max(0.0).sqrt())
    }
}


struct Gee {
    beta: [f64; 2],
    covariance: Covariance,
    information: [f64; 4],
    condition: f64,
    converged: bool,
    iterations: usize,
}

/// The regression of the pseudo-values on the predictions on the scale of
/// `link`, one row per subject, by the estimating equations of
/// [`PseudoGlm`](crate::pseudo::PseudoGlm) with every row its own
/// cluster and the sandwich of Liang and Zeger.
fn gee(
    x: &Mat<f64>,
    y: &[f64],
    link: epistat_glm::Link,
    opts: &RecalibrationOptions,
) -> Result<Gee> {
    let n = x.nrows();
    #[expect(clippy::float_cmp, reason = "equal predictions are equal values")]
    if (1..n).all(|i| x[(i, 1)] == x[(0, 1)]) {
        return Err(Error::no_information(
            "the predictions are all equal on the scale of the link: the slope is not \
             estimable",
        ));
    }
    let cluster: Vec<u32> = (0..n)
        .map(|i| {
            u32::try_from(i).map_err(|_| {
                Error::from(InputError::TooLarge {
                    what: "rows",
                    limit: u64::from(u32::MAX),
                    found: n as u64,
                })
            })
        })
        .collect::<Result<_>>()?;
    let options = Settings {
        tolerance: opts.tolerance,
        max_iterations: opts.max_iterations,
        ..Settings::new(link)
    };
    let fit = regression::fit(
        &regression::PseudoData::builder(x.as_ref(), y, &cluster).build()?,
        None,
        &options,
    )?;
    let convergence = fit
        .diagnostics
        .convergence()
        .ok_or_else(|| Error::internal("the estimating equations record their convergence"))?;
    let a = &fit.information;
    Ok(Gee {
        beta: [fit.coefficients[0], fit.coefficients[1]],
        covariance: fit.covariance,
        information: [a[0], a[1], a[2], a[3]],
        condition: fit.information_condition,
        converged: convergence.converged,
        iterations: convergence.iterations,
    })
}

#[cfg(test)]
mod tests {
    use serde::Deserialize;

    use super::round_like_r;

    #[derive(Deserialize)]
    struct Rounding {
        x: Vec<f64>,
        d0: Vec<f64>,
        d1: Vec<f64>,
        d2: Vec<f64>,
        d3: Vec<f64>,
    }

    #[derive(Deserialize)]
    struct Reference {
        rounding: Rounding,
    }

    /// `round(x, digits)` of R 4.6.2 on values that include exact halves
    /// (0.125) and values just either side of one (0.005, 0.015).
    #[test]
    fn rounding_is_that_of_r() {
        let r: Reference = epistat_testkit::load_json(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/metrics_recalibration.json"
        ));
        for (digits, want) in [
            (0, &r.rounding.d0),
            (1, &r.rounding.d1),
            (2, &r.rounding.d2),
            (3, &r.rounding.d3),
        ] {
            for (x, w) in r.rounding.x.iter().zip(want) {
                assert_eq!(
                    round_like_r(*x, digits).to_bits(),
                    w.to_bits(),
                    "round({x}, {digits})"
                );
            }
        }
    }
}
