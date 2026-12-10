//! The delta method: the standard error of a smooth function of estimates.
//!
//! For estimates $\hat\theta$ with covariance $V$ and a function $g$ that is
//! differentiable at $\hat\theta$, the delta method takes $g(\hat\theta)$ as
//! the estimate of $g(\theta)$ and its variance as
//!
//! $$
//! \widehat{\operatorname{Var}} \thinspace g(\hat\theta) = \nabla g(\hat\theta)^\top V \thinspace \nabla g(\hat\theta)
//! $$
//!
//! \[1\]. [`delta_method()`] takes $g$ as a closure and finds its gradient
//! numerically, by [`gradient`]; [`with_gradient`] takes a gradient the
//! caller has worked out. Both return an [`Estimate`] with the normal
//! interval $g(\hat\theta) \pm z_{1 - \alpha/2} \thinspace \widehat{\mathrm{se}}$ at the
//! level asked for and the two-sided p-value of $g(\theta) = 0$.
//!
//! The ratio of two coefficients and its 95% interval:
//!
//! ```
//! use epistat_core::{Covariance, Level};
//! use epistat_inference::delta_method;
//!
//! let b = [0.8, 0.4];
//! let v = Covariance::from_values(2, &[0.04, 0.01, 0.01, 0.02])?;
//! let ratio = delta_method(&b, &v, Level::P95, |b| b[0] / b[1])?;
//! assert!((ratio.estimate - 2.0).abs() < 1e-12);
//! // The gradient is (1 / b1, -b0 / b1^2) = (2.5, -5).
//! let exact = (2.5_f64 * 2.5 * 0.04 - 2.0 * 2.5 * 5.0 * 0.01 + 5.0 * 5.0 * 0.02).sqrt();
//! assert!((ratio.se.unwrap() - exact).abs() < 1e-9);
//! # Ok::<(), epistat_inference::Error>(())
//! ```
//!
//! # Gradient
//!
//! [`gradient`] is the Richardson extrapolation of central differences of R's
//! `numDeriv::grad` with its default settings \[2\]. Coordinate $j$ is
//! stepped by
//!
//! $$
//! h_j = 10^{-4} \lvert\theta_j\rvert + 10^{-4} \thinspace \mathbf{1}\bigl(\lvert\theta_j\rvert \lt \sqrt{\epsilon / (7 \cdot 10^{-7})}\bigr),
//! $$
//!
//! with $\epsilon$ the machine epsilon, so a coordinate near zero is stepped
//! by at least $10^{-4}$. With the central differences
//!
//! $$
//! A_{k,j} = \frac{g(\theta + h_j 2^{-k} e_j) - g(\theta - h_j 2^{-k} e_j)}{2 h_j 2^{-k}},
//! \qquad k = 0, \dots, 3,
//! $$
//!
//! each round $m = 1, 2, 3$ replaces $A_{k,j}$ by
//! $(4^m A_{k+1,j} - A_{k,j}) / (4^m - 1)$, and the gradient is the one value
//! left. A difference whose previous value is below $10^{-20}$ in absolute
//! value is set to 0, as in `numDeriv`. The error is of order $h^8$ for a
//! function that is smooth enough, far below the sampling error the delta
//! method describes.
//!
//! # Edge cases
//!
//! - Estimates and covariance of different dimensions are
//!   [`InputError::Length`], and an estimate that is not finite is
//!   [`InputError::NotFinite`].
//! - A function that is not finite at the estimates, or near them where the
//!   gradient evaluates it, is [`Error::Numerical`].
//! - An undefined covariance entry that a non-zero pair of gradient entries
//!   multiplies, or a negative quadratic form from a covariance that is not
//!   positive semidefinite, leaves the standard error, the limits and the
//!   p-value `None`.
//!
//! # References
//!
//! 1. Oehlert GW. A note on the delta method. Am Stat. 1992;46(1):27-9.
//! 2. Gilbert P, Varadhan R. numDeriv: accurate numerical derivatives. R
//!    package version 2016.8-1.1. 2019.

#[cfg(doc)]
use epistat_core::InputError;
use epistat_core::{Covariance, Estimate, Interval, Level, Scale, check};
use epistat_stats::dist::normal;

use crate::interval::normal_limits;
use crate::{Error, check_length, empty};

/// Relative step of the first central difference, `numDeriv`'s `d`.
const STEP: f64 = 1e-4;
/// Step for a coordinate near zero, `numDeriv`'s `eps`.
const NEAR_ZERO_STEP: f64 = 1e-4;
/// Number of central differences per coordinate, `numDeriv`'s `r`.
const ROUNDS: usize = 4;
/// Factor by which each difference's step shrinks, `numDeriv`'s `v`.
const SHRINK: f64 = 2.0;
/// Below this, a previous difference makes the next one 0, as in `numDeriv`.
const UNSTABLE: f64 = 1e-20;

/// $g(\hat\theta)$ with its delta-method standard error, normal interval at
/// `level` and two-sided p-value of $g(\theta) = 0$, from the estimates
/// `estimates`, their covariance and the gradient of `g` found by
/// [`gradient`]. See the module for the method.
///
/// # Errors
///
/// [`InputError::Empty`] for no estimates, [`InputError::Length`] when the
/// covariance has another dimension, [`InputError::NotFinite`] for an
/// estimate that is not finite, and [`Error::Numerical`] when `g` is not
/// finite at the estimates or near them.
pub fn delta_method(
    estimates: &[f64],
    covariance: &Covariance,
    level: Level,
    g: impl Fn(&[f64]) -> f64,
) -> Result<Estimate, Error> {
    check_length("covariance", estimates.len(), covariance.dim())?;
    let gradient = gradient(estimates, &g)?;
    let value = g(estimates);
    with_gradient(value, &gradient, covariance, level)
}

/// The estimate `value` of $g(\theta)$ with the delta-method standard error
/// $\sqrt{\nabla^\top V \nabla}$ from the gradient `gradient` of $g$ at the
/// estimates and their covariance $V$, the normal interval at `level` and the
/// two-sided p-value of $g(\theta) = 0$.
///
/// ```
/// use epistat_core::{Covariance, Level};
/// use epistat_inference::delta::with_gradient;
/// use epistat_kernels::math;
///
/// // exp(b) for b = 0.5 with variance 0.01: the gradient is exp(0.5).
/// let v = Covariance::from_values(1, &[0.01])?;
/// let ratio = with_gradient(math::exp(0.5), &[math::exp(0.5)], &v, Level::P95)?;
/// assert!((ratio.se.unwrap() - 0.1 * math::exp(0.5)).abs() < 1e-15);
/// # Ok::<(), epistat_inference::Error>(())
/// ```
///
/// # Errors
///
/// [`InputError::Empty`] for an empty gradient, [`InputError::Length`] when
/// the covariance has another dimension, and [`InputError::NotFinite`] for a
/// value or gradient entry that is not finite.
pub fn with_gradient(
    value: f64,
    gradient: &[f64],
    covariance: &Covariance,
    level: Level,
) -> Result<Estimate, Error> {
    if gradient.is_empty() {
        return Err(empty("gradient"));
    }
    check_length("covariance", gradient.len(), covariance.dim())?;
    check::finite("value", &[value])?;
    check::finite("gradient", gradient)?;
    let se = covariance
        .quadratic(gradient)
        .filter(|variance| *variance >= 0.0)
        .map(f64::sqrt);
    let interval = se.map_or_else(
        || Interval::new(None, None, level),
        |se| normal_limits(value, se, level),
    );
    let p_value = se
        .map(|se| normal::two_sided_p((value / se).abs()))
        .filter(|p| p.is_finite());
    Ok(Estimate::new(
        value,
        se,
        Some(interval),
        p_value,
        Scale::Identity,
    ))
}

/// The gradient of `g` at `at`, by the Richardson extrapolation of central
/// differences of R's `numDeriv::grad` with its default settings. See the
/// module for the steps.
///
/// ```
/// use epistat_inference::delta::gradient;
///
/// let grad = gradient(&[1.0, 2.0], |x| x[0] * x[0] * x[1])?;
/// assert!((grad[0] - 4.0).abs() < 1e-10 && (grad[1] - 1.0).abs() < 1e-10);
/// # Ok::<(), epistat_inference::Error>(())
/// ```
///
/// # Errors
///
/// [`InputError::Empty`] for no coordinates, [`InputError::NotFinite`] for a
/// coordinate that is not finite, and [`Error::Numerical`] when `g` is not
/// finite at `at` or at a point a difference evaluates.
pub fn gradient(at: &[f64], g: impl Fn(&[f64]) -> f64) -> Result<Vec<f64>, Error> {
    if at.is_empty() {
        return Err(empty("estimates"));
    }
    check::finite("estimates", at)?;
    if !g(at).is_finite() {
        return Err(Error::Numerical {
            what: "the delta method",
            reason: "the function is not finite at the estimates",
        });
    }
    let zero = (f64::EPSILON / 7e-7).sqrt();
    let mut point = at.to_vec();
    let mut out = Vec::with_capacity(at.len());
    for (j, &x) in at.iter().enumerate() {
        let mut h = STEP * x.abs() + if x.abs() < zero { NEAR_ZERO_STEP } else { 0.0 };
        let mut a = [0.0_f64; ROUNDS];
        for k in 0..ROUNDS {
            a[k] = if k > 0 && a[k - 1].abs() < UNSTABLE {
                0.0
            } else {
                point[j] = x + h;
                let up = g(&point);
                point[j] = x - h;
                let down = g(&point);
                point[j] = x;
                let difference = (up - down) / (2.0 * h);
                if !difference.is_finite() {
                    return Err(Error::Numerical {
                        what: "the gradient",
                        reason: "the function is not finite near the estimates",
                    });
                }
                difference
            };
            h /= SHRINK;
        }
        let mut power = 1.0;
        for m in 1..ROUNDS {
            power *= 4.0;
            for k in 0..ROUNDS - m {
                a[k] = (a[k + 1] * power - a[k]) / (power - 1.0);
            }
        }
        out.push(a[0]);
    }
    Ok(out)
}
