//! The Student t distribution.
//!
//! The tail is a regularised incomplete beta function. With $t$ the variable,
//! $\nu$ the degrees of freedom and $x = \nu / (\nu + t^2)$,
//!
//! $$
//! \Pr(T > \lvert t \rvert) = \tfrac{1}{2} I_x(\nu / 2, 1 / 2),
//! $$
//!
//! with $I_x$ from [`super::beta::regularised`], whose method the module
//! documentation of [`super::beta`] gives. The tail is therefore computed
//! directly and keeps its relative precision far out. The density is
//!
//! $$
//! \log f(t) = \log \Gamma\Bigl(\frac{\nu + 1}{2}\Bigr) - \log \Gamma\Bigl(\frac{\nu}{2}\Bigr) -{}
//! \frac{\log(\nu \pi)}{2} - \frac{\nu + 1}{2} \log\Bigl(1 + \frac{t^2}{\nu}\Bigr).
//! $$
//!
//! Where $t^2$ overflows or $x$ falls below the smallest normal double, which
//! happens only at a small $\nu$ far in the tail, the tail is the leading term
//! of the series of $I_x$ at small $x$,
//!
//! $$
//! I_x(a, 1/2) = \frac{x^a}{a B(a, 1/2)} \bigl(1 + O(x)\bigr),
//! $$
//!
//! formed on the log scale with $\log x = \log \nu - 2 \log \lvert t \rvert$, and the density
//! takes $\log(1 + t^2 / \nu)$ as $2 \log \lvert t \rvert - \log \nu$. The omitted terms are
//! below $10^{-290}$ of the result there.
//!
//! The quantile is found by Newton's method on the tail inside a bracket that
//! is doubled until it holds the root and halved whenever a step leaves it.
//! When even the tail at the largest double is above the target, as for
//! `qt(1e-300, 0.3)`, the quantile is infinite, as R's is.
//!
//! The functions agree with R's `dt`, `pt` and `qt` to about $10^{-13}$
//! relative, not bit for bit.
//!
//! # References
//!
//! 1. Johnson NL, Kotz S, Balakrishnan N. Continuous Univariate
//!    Distributions, volume 2, 2nd edition. Wiley 1995, chapter 28.

#![expect(
    clippy::float_cmp,
    reason = "the probabilities 0, 1/2 and 1 are compared exactly"
)]

use std::f64::consts::PI;

use epistat_kernels::math;

use super::beta::regularised;

/// $\log f(z)$ of the t density with $\nu$ = `nu` degrees of freedom, R's
/// `dt(z, nu, log = TRUE)`: the log of [`pdf`], from the same terms. NaN as
/// for [`pdf`].
#[must_use]
pub fn ln_pdf(z: f64, nu: f64) -> f64 {
    ln_density(z, nu)
}

/// The t density at $z$ with `nu` degrees of freedom, R's `dt(z, nu)`. NaN
/// when $z$ is NaN or `nu` is not positive.
///
/// The constant $\log \Gamma((\nu + 1) / 2) - \log \Gamma(\nu / 2)$ is formed without
/// the cancellation of two large log-gamma values from $\nu = 2000$ (see
/// [`super::beta`]), so the density keeps its precision at the large degrees
/// of freedom, where the difference of the two log-gamma values would lose
/// about $\epsilon \thinspace \nu \log \nu$ absolute.
#[must_use]
pub fn pdf(z: f64, nu: f64) -> f64 {
    math::exp(ln_density(z, nu))
}

/// The log of [`pdf`], from the same terms.
pub(crate) fn ln_density(z: f64, nu: f64) -> f64 {
    if z.is_nan() || nu.is_nan() || nu <= 0.0 {
        return f64::NAN;
    }
    if nu.is_infinite() {
        return super::normal::ln_pdf(z);
    }
    let constant = super::beta::ln_gamma_ratio(0.5 * nu, 0.5) - 0.5 * math::ln(nu * PI);
    let ratio = z * z / nu;
    let ln_kernel = if ratio.is_finite() {
        math::ln_1p(ratio)
    } else {
        2.0 * math::ln(z.abs()) - math::ln(nu)
    };
    constant - f64::midpoint(nu, 1.0) * ln_kernel
}

/// $\Pr(T > z)$ for $z \ge 0$, half the two-sided tail.
fn upper_tail(z: f64, nu: f64) -> f64 {
    if z.is_infinite() {
        return 0.0;
    }
    let q = nu + z * z;
    let x = nu / q;
    if q.is_finite() && x >= f64::MIN_POSITIVE {
        return 0.5 * regularised(0.5 * nu, 0.5, x, z * z / q);
    }
    // The leading term of I_x(a, 1/2) at small x, with B(a, 1/2) =
    // Gamma(a) Gamma(1/2) / Gamma(a + 1/2).
    let a = 0.5 * nu;
    let ln_x = math::ln(nu) - 2.0 * math::ln(z);
    let ln_beta = 0.5 * math::ln(PI) - super::beta::ln_gamma_ratio(a, 0.5);
    0.5 * math::exp(a * ln_x - math::ln(a) - ln_beta)
}

/// $\Pr(T \le z)$ for $T$ t-distributed with `nu` degrees of freedom, R's
/// `pt(z, nu)`. Below zero the tail is computed directly, so it keeps its
/// relative precision far out. NaN when $z$ is NaN, `nu` is not positive or
/// the incomplete beta function does not converge.
#[must_use]
pub fn cdf(z: f64, nu: f64) -> f64 {
    cdf_sf(z, nu).0
}

/// $\Pr(T > z)$, R's `pt(z, nu, lower.tail = FALSE)`, computed directly above
/// zero. NaN as for [`cdf`].
#[must_use]
pub fn sf(z: f64, nu: f64) -> f64 {
    cdf_sf(z, nu).1
}

/// The distribution function and the survival function at $z$. The smaller
/// of the two is computed directly.
pub(crate) fn cdf_sf(z: f64, nu: f64) -> (f64, f64) {
    if z.is_nan() || nu.is_nan() || nu <= 0.0 {
        return (f64::NAN, f64::NAN);
    }
    cdf_sf_unchecked(z, nu)
}

/// [`cdf_sf`] without the checks of its arguments.
pub(crate) fn cdf_sf_unchecked(z: f64, nu: f64) -> (f64, f64) {
    let tail = upper_tail(z.abs(), nu);
    if z > 0.0 {
        (1.0 - tail, tail)
    } else {
        (tail, 1.0 - tail)
    }
}

/// The quantile function of the t distribution, R's `qt(p, nu)`: the root of
/// the tail probability by Newton's method inside a bracket, which is halved
/// whenever a step leaves it. It stops when the step is below $4 \epsilon \lvert t \rvert$.
/// `-inf` at 0 and `inf` at 1, and infinite where the quantile lies beyond
/// the largest double, as R's `qt(1e-300, 0.3)` is; NaN for $p$ outside
/// $[0, 1]$ or `nu` not positive.
#[must_use]
pub fn quantile(p: f64, nu: f64) -> f64 {
    if !(0.0..=1.0).contains(&p) || nu.is_nan() || nu <= 0.0 {
        return f64::NAN;
    }
    if p == 0.0 {
        return f64::NEG_INFINITY;
    }
    if p == 1.0 {
        return f64::INFINITY;
    }
    search(p, nu)
}

/// The upper-tail quantile, the $z$ with $\Pr(T > z) = p$, R's
/// `qt(p, nu, lower.tail = FALSE)`: `-quantile(p, nu)`, by symmetry, so a
/// small $p$ keeps its precision. NaN as for [`quantile`].
#[must_use]
pub fn isf(p: f64, nu: f64) -> f64 {
    -quantile(p, nu)
}

/// $\Pr(\lvert T \rvert > \lvert z \rvert)$, the two-sided p-value of a t statistic, computed directly.
/// NaN as for [`cdf`].
#[must_use]
pub fn two_sided_p(z: f64, nu: f64) -> f64 {
    2.0 * sf(z.abs(), nu)
}

/// The Newton search of [`quantile`], for $p$ in $(0, 1)$.
pub(crate) fn search(p: f64, nu: f64) -> f64 {
    if p.to_bits() == 0.5_f64.to_bits() {
        return 0.0;
    }
    let lower = p < 0.5;
    let target = if lower { p } else { 1.0 - p };
    let signed = |t: f64| if lower { -t } else { t };
    // P(T > t) = target, t > 0.
    let (mut lo, mut hi) = (0.0_f64, 1.0_f64);
    while upper_tail(hi, nu) > target {
        lo = hi;
        if hi > 0.5 * f64::MAX {
            if upper_tail(f64::MAX, nu) > target {
                return signed(f64::INFINITY);
            }
            hi = f64::MAX;
            break;
        }
        hi *= 2.0;
    }
    let mut t = f64::midpoint(lo, hi);
    for _ in 0..200 {
        let tail = upper_tail(t, nu);
        if tail > target {
            lo = t;
        } else {
            hi = t;
        }
        let density = math::exp(ln_density(t, nu));
        let newton = t + (tail - target) / density;
        let next = if newton > lo && newton < hi {
            newton
        } else {
            f64::midpoint(lo, hi)
        };
        let done = (next - t).abs() <= 4.0 * f64::EPSILON * next.abs();
        t = next;
        if done {
            break;
        }
    }
    signed(t)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One degree of freedom is the Cauchy distribution, $1/2 + \arctan(z) / \pi$.
    /// The error of the evaluation is a few $\epsilon$ in the tail it computes, and
    /// the check allows $64 \epsilon$ relative to the smaller of the two tails.
    #[test]
    fn one_degree_of_freedom_is_the_cauchy_distribution() {
        for z in [-30.0, -3.0, -0.4, 0.0, 0.7, 2.0, 25.0] {
            let (cdf, sf) = cdf_sf(z, 1.0);
            let (want_cdf, want_sf) = (0.5 + math::atan(z) / PI, 0.5 - math::atan(z) / PI);
            let (small, want) = if z > 0.0 {
                (sf, want_sf)
            } else {
                (cdf, want_cdf)
            };
            assert!((small - want).abs() <= 64.0 * f64::EPSILON * want, "{z}");
            assert!((cdf + sf - 1.0).abs() <= 4.0 * f64::EPSILON);
        }
    }

    #[test]
    fn the_quantile_inverts_the_distribution_function() {
        for nu in [0.5, 1.0, 2.5, 4.0, 30.0, 400.0] {
            for p in [1e-10, 0.001, 0.1, 0.5, 0.9, 0.999, 1.0 - 1e-10] {
                let z = quantile(p, nu);
                let (cdf, sf) = cdf_sf(z, nu);
                let (got, want) = if p < 0.5 { (cdf, p) } else { (sf, 1.0 - p) };
                assert!((got - want).abs() <= 1e-13 * want, "{nu} {p}: {z}");
            }
        }
    }

    #[test]
    fn the_quantile_is_infinite_at_the_ends_and_nan_outside() {
        assert_eq!(quantile(0.0, 3.0), f64::NEG_INFINITY);
        assert_eq!(quantile(1.0, 3.0), f64::INFINITY);
        assert_eq!(quantile(0.5, 3.0), 0.0);
        assert!(quantile(1.5, 3.0).is_nan());
        assert!(quantile(0.5, -1.0).is_nan());
        assert!(quantile(f64::NAN, 3.0).is_nan());
        assert!(cdf(1.0, 0.0).is_nan());
        assert!(sf(f64::NAN, 3.0).is_nan());
    }
}
