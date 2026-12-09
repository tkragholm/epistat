//! A confidence interval for a parameter that is identified only up to an
//! interval, from the two estimated ends and their standard errors, as
//! Imbens and Manski (2004) give it.
//!
//! # The interval
//!
//! A parameter $\theta$ lies in $[\theta_l, \theta_u]$, and the ends are
//! estimated with standard errors $\sigma_l$ and $\sigma_u$ by estimators that
//! are asymptotically normal. An interval that covers the whole identified
//! set at level $1 - \alpha$ widens each end by the two-sided
//! $z_{1 - \alpha/2}$; one that covers the parameter needs less, since the
//! parameter is near at most one end when the set is wide. Imbens and Manski
//! take
//!
//! $$
//! [\hat\theta_l - c \sigma_l, \hat\theta_u + c \sigma_u], \qquad
//! \Phi\Bigl(c + \frac{\Delta}{\max(\sigma_l, \sigma_u)}\Bigr) - \Phi(-c) = 1 - \alpha, \qquad
//! \Delta = \hat\theta_u - \hat\theta_l,
//! $$
//!
//! whose $c$ moves from $z_{1 - \alpha/2}$ for a point, $\Delta = 0$, to the
//! one-sided $z_{1 - \alpha}$ for a set many standard errors wide. The left
//! side increases in $c$, so the root is unique in
//! $[z_{1 - \alpha}, z_{1 - \alpha/2}]$, and it is found there by the ITP
//! method of `epistat_optim::root::itp` to a bracket of $4 \epsilon$. The
//! value of $c$ is then fixed to about `1e-14` by the rounding of the normal
//! distribution function, whose slope at the root is at least
//! $\varphi(z_{1 - \alpha/2})$.
//!
//! The coverage is uniform over the width of the set when the estimate of
//! the width is superefficient near 0, an assumption of Imbens and Manski
//! that Stoye (2009) examines and relaxes with a modified interval, which is
//! not provided here. For a set many standard errors wide, as Manski's
//! bounds are, the assumption does not matter.
//!
//! # When it does not apply
//!
//! The interval needs each end to be asymptotically normal around its
//! true value. An end that is the largest or smallest of several estimated
//! quantities is not, near a tie: its estimate is biased towards the inside
//! of the set and its distribution is that of a maximum. This is the case of
//! the ends that are minima or maxima over cells, levels of an instrument or
//! candidates in [`crate::bounds`], such as $\min(0, r_1 - r_0)$ under a
//! decreasing response and an increasing selection, the natural bounds over
//! the levels of an instrument and the Balke-Pearl bounds. Where two of the
//! candidates are within a few standard errors of each other, the
//! intersection-bounds inference of Chernozhukov, Lee and Rosen (2013) is
//! needed: it corrects the estimated end for the bias of the maximum and
//! takes a critical value from the distribution of the maximum of the
//! normalised candidates. That method is in [`super::intersection`]. Away from ties
//! the active candidate is selected with probability tending to 1, and the
//! interval here applies.
//!
//! # References
//!
//! 1. Imbens GW, Manski CF. Confidence intervals for partially identified
//!    parameters. Econometrica. 2004;72(6):1845-57.
//! 2. Stoye J. More on confidence intervals for partially identified
//!    parameters. Econometrica. 2009;77(4):1299-315.
//! 3. Chernozhukov V, Lee S, Rosen AM. Intersection bounds: estimation and
//!    inference. Econometrica. 2013;81(2):667-737.
//! 4. Oliveira IFD, Takahashi RHC. An enhancement of the bisection method
//!    average performance preserving minmax optimality. ACM Trans Math Softw.
//!    2020;47(1):5.

use epistat_core::{FitPolicy, InputError, Interval, Level, check};
use epistat_optim::root::Itp;
use epistat_stats::dist::normal;

use crate::Error;
use crate::bounds::Ends;

/// The Imbens-Manski interval at `level` for a parameter between `lower`
/// and `upper`, ends estimated with standard errors `se_lower` and
/// `se_upper`; see the [module](self).
///
/// ```
/// use epistat_core::Level;
/// use epistat_epi::bounds::interval::imbens_manski;
///
/// // A point: the two-sided interval.
/// let point = imbens_manski(0.1, 0.1, 0.02, 0.02, Level::P95)?;
/// assert!((point.lower.unwrap() - (0.1 - 1.959964 * 0.02)).abs() < 1e-6);
/// // A set 20 standard errors wide: each end moves by the one-sided quantile.
/// let wide = imbens_manski(0.1, 0.5, 0.02, 0.02, Level::P95)?;
/// assert!((wide.upper.unwrap() - (0.5 + 1.644854 * 0.02)).abs() < 1e-6);
/// # Ok::<(), epistat_epi::Error>(())
/// ```
///
/// # Errors
///
/// [`Error::Input`] when an end or a standard error is not finite, a
/// standard error is negative, or the level's confidence is not above 0.5;
/// [`Error::Invalid`] when `lower` is above `upper`.
pub fn imbens_manski(
    lower: f64,
    upper: f64,
    se_lower: f64,
    se_upper: f64,
    level: Level,
) -> Result<Interval, Error> {
    check::finite("ends", &[lower, upper])?;
    check::finite("standard errors", &[se_lower, se_upper])?;
    for se in [se_lower, se_upper] {
        if se < 0.0 {
            return Err(Error::Input(InputError::Domain {
                what: "standard errors",
                value: se,
                domain: "[0, inf)",
                row: None,
            }));
        }
    }
    let confidence = level.confidence_value();
    if confidence <= 0.5 {
        return Err(Error::Input(InputError::Domain {
            what: "level",
            value: confidence,
            domain: "a confidence in (0.5, 1)",
            row: None,
        }));
    }
    if lower > upper {
        return Err(crate::error::invalid(
            "ends",
            "the lower is above the upper",
        ));
    }
    let scale = se_lower.max(se_upper);
    let c = if scale == 0.0 {
        0.0
    } else {
        critical(
            confidence,
            level.upper_probability(),
            (upper - lower) / scale,
        )
    };
    Ok(Interval::new(
        Some(lower - c * se_lower),
        Some(upper + c * se_upper),
        level,
    ))
}

/// The $c$ with $\Phi(c + d) - \Phi(-c)$ = `confidence`, between the one-sided
/// and the two-sided quantile.
fn critical(confidence: f64, two_sided: f64, d: f64) -> f64 {
    let f = |c: f64| normal::cdf(c + d) - normal::cdf(-c) - confidence;
    let (low, high) = (normal::quantile(confidence), normal::quantile(two_sided));
    // At `low` the function is `Φ(low + d) - 1 <= 0`, at `high` it is
    // `Φ(high + d) - 1 + α / 2 >= 0`; either may round to the wrong side
    // of 0 when the root is at that end.
    if f(low) >= 0.0 {
        return low;
    }
    if f(high) <= 0.0 {
        return high;
    }
    // The search has no iteration limit, so it ends converged; the policy
    // only states that the root is used however the search ended.
    Itp::new()
        .tolerance(4.0 * f64::EPSILON)
        .policy(FitPolicy::strict().accept_non_convergence())
        .solve(f, low, high)
        .expect("the values at the two ends of the bracket differ in sign and are finite")
        .x
}

impl Ends {
    /// The Imbens-Manski interval at `level` from these ends and their
    /// standard errors, [`imbens_manski`].
    ///
    /// # Errors
    ///
    /// [`Error::Input`] when the level's confidence is not above 0.5, and
    /// [`Error::Undefined`] when an end has no standard error.
    pub fn imbens_manski(&self, level: Level) -> Result<Interval, Error> {
        let (Some(se_lower), Some(se_upper)) = (self.lower.se, self.upper.se) else {
            return Err(crate::error::undefined(
                "the Imbens-Manski interval",
                "an end has no standard error",
            ));
        };
        imbens_manski(
            self.lower.value,
            self.upper.value,
            se_lower,
            se_upper,
            level,
        )
    }
}
