//! The F distribution.
//!
//! With $\nu_1$ = `df1` and $\nu_2$ = `df2` degrees of freedom, the upper
//! tail is a regularised incomplete beta function,
//!
//! $$
//! \Pr(F > f) = I_x(\nu_2 / 2, \nu_1 / 2), \qquad x = \frac{\nu_2}{\nu_2 + \nu_1 f},
//! $$
//!
//! with $I_x$ from [`super::beta`], and the quantile is formed from the beta
//! quantile as R forms it. Both functions say below how they treat very large
//! degrees of freedom, where the distribution of $\nu_1 F$ tends to the
//! chi-square distribution on $\nu_1$ degrees of freedom.
//!
//! The functions agree with R's `pf` and `qf` to about $10^{-13}$ relative, not
//! bit for bit.

use epistat_kernels::math;

use super::beta::{ln_power_factor, power_factor, regularised};
use super::gamma::ln_gamma;

/// The upper tail $\Pr(F > f)$ of the F distribution on $\nu_1$ = `df1` and
/// $\nu_2$ = `df2` degrees of freedom, R's `pf(f, df1, df2, lower.tail = FALSE)`,
/// from the incomplete beta function $I_x(\nu_2 / 2, \nu_1 / 2)$ with
/// $x = \nu_2 / (\nu_2 + \nu_1 f)$, and from the chi-square distribution of
/// $\nu_1 f$ when $\nu_2$ is infinite. It is 1 for $f \le 0$. NaN when a
/// degree of freedom is not positive or the continued fraction does not
/// converge.
///
/// Both $x$ and $y = 1 - x$ are passed to the incomplete beta function, which
/// forms its factor $x^a y^b / B(a, b)$ from the smaller of them, so that the
/// tail keeps its accuracy for the very large $\nu_2$ that multiple imputation
/// gives. For two-sided t tails, $\Pr(\lvert T \rvert > z)$ on $\nu$ degrees
/// of freedom is `sf(z * z, 1.0, nu)`.
///
/// From $\nu_2 = 10^7$ the incomplete beta function is evaluated at an $x$ within
/// $\epsilon$ of 1, whose rounding gives a relative error of $\epsilon / y$, with
/// $y = \nu_1 f / (\nu_2 + \nu_1 f)$. There the tail is the chi-square tail of
/// $c = \nu_1 f / 2$ with the first term of its expansion in $1 / \nu_2$, from
/// $W / \nu_2$ having mean 1 and variance $2 / \nu_2$ for $W$ chi-square on $\nu_2$
/// degrees of freedom:
///
/// $$
/// \Pr(F > f) \approx Q(\nu_1 / 2, c) + \frac{g(c) \thinspace c \thinspace (c - \nu_1 / 2 + 1)}{\nu_2},
/// $$
///
/// with $g$ the gamma density of shape $\nu_1 / 2$.
/// The next term is of order $c^4 / \nu_2^2$.
#[must_use]
pub fn sf(f: f64, df1: f64, df2: f64) -> f64 {
    if !(df1 > 0.0 && df2 > 0.0) || f.is_nan() {
        return f64::NAN;
    }
    if f <= 0.0 {
        return 1.0;
    }
    if df2.is_infinite() {
        return super::chi_square::sf(df1 * f, df1);
    }
    let (a, b) = (0.5 * df2, 0.5 * df1);
    if df2 >= 1e7 {
        let c = 0.5 * df1 * f;
        let density = math::exp((b - 1.0) * math::ln(c) - c - ln_gamma(b));
        return super::chi_square::sf(df1 * f, df1) + density * c * (c - b + 1.0) / df2;
    }
    let denominator = df2 + df1 * f;
    regularised(a, b, df2 / denominator, df1 * f / denominator)
}

/// The lower tail $\Pr(F \le f)$, R's `pf(f, df1, df2)`: the incomplete beta
/// function $I_y(\nu_1 / 2, \nu_2 / 2)$ with $y = \nu_1 f / (\nu_2 + \nu_1 f)$, computed
/// directly so that a small lower tail keeps its precision, and the
/// chi-square distribution of $\nu_1 f$ when $\nu_2$ is infinite. 0 for
/// $f \le 0$; NaN as for [`sf`].
#[must_use]
pub fn cdf(f: f64, df1: f64, df2: f64) -> f64 {
    if !(df1 > 0.0 && df2 > 0.0) || f.is_nan() {
        return f64::NAN;
    }
    if f <= 0.0 {
        return 0.0;
    }
    if df2.is_infinite() {
        return super::chi_square::cdf(df1 * f, df1);
    }
    let denominator = df2 + df1 * f;
    regularised(
        0.5 * df1,
        0.5 * df2,
        df1 * f / denominator,
        df2 / denominator,
    )
}

/// The F density at $f$, R's `df(f, df1, df2)`. With
/// $y = \nu_1 f / (\nu_2 + \nu_1 f)$, which is beta with shapes $\nu_1 / 2$ and
/// $\nu_2 / 2$, the density is
///
/// $$
/// \frac{y^{\nu_1 / 2} (1 - y)^{\nu_2 / 2}}{B(\nu_1 / 2, \nu_2 / 2) \thinspace f},
/// $$
///
/// from the factor of the incomplete beta function, and $\nu_1$ times the
/// chi-square density of $\nu_1 f$ when $\nu_2$ is infinite. At $f = 0$ it is
/// infinite for $\nu_1 \lt 2$, 1 for $\nu_1 = 2$ and 0 above; 0 for $f \lt 0$. NaN
/// when a degree of freedom is not positive, $\nu_1$ is infinite or $f$ is
/// NaN.
#[must_use]
pub fn pdf(f: f64, df1: f64, df2: f64) -> f64 {
    if !(df1 > 0.0 && df2 > 0.0 && df1.is_finite()) || f.is_nan() {
        return f64::NAN;
    }
    if f < 0.0 || f.is_infinite() {
        return 0.0;
    }
    if f == 0.0 {
        return at_zero(df1);
    }
    if df2.is_infinite() {
        return df1 * super::chi_square::pdf(df1 * f, df1);
    }
    let denominator = df2 + df1 * f;
    power_factor(
        0.5 * df1,
        0.5 * df2,
        df1 * f / denominator,
        df2 / denominator,
        None,
    ) / f
}

/// The log of [`pdf`], from the same terms.
#[must_use]
pub fn ln_pdf(f: f64, df1: f64, df2: f64) -> f64 {
    if !(df1 > 0.0 && df2 > 0.0 && df1.is_finite()) || f.is_nan() {
        return f64::NAN;
    }
    if f < 0.0 || f.is_infinite() {
        return f64::NEG_INFINITY;
    }
    if f == 0.0 {
        return math::ln(at_zero(df1));
    }
    if df2.is_infinite() {
        return math::ln(df1) + super::chi_square::ln_pdf(df1 * f, df1);
    }
    let denominator = df2 + df1 * f;
    ln_power_factor(
        0.5 * df1,
        0.5 * df2,
        df1 * f / denominator,
        df2 / denominator,
    ) - math::ln(f)
}

/// The density at 0, which $f^{\nu_1 / 2 - 1}$ sets.
fn at_zero(df1: f64) -> f64 {
    match df1.partial_cmp(&2.0) {
        Some(core::cmp::Ordering::Less) => f64::INFINITY,
        Some(core::cmp::Ordering::Equal) => 1.0,
        _ => 0.0,
    }
}

/// The upper-tail quantile, the $f$ with $\Pr(F > f) = p$, R's
/// `qf(p, df1, df2, lower.tail = FALSE)`: [`quantile`] at $1 - p$ without
/// forming $1 - p$, so a small $p$ keeps its precision. With $y$ the $p$
/// quantile of the beta distribution with shapes $\nu_2 / 2$ and $\nu_1 / 2$, it
/// is $(1 / y - 1) \thinspace \nu_2 / \nu_1$, and above $4 \times 10^5$ degrees of freedom the
/// chi-square forms of [`quantile`] at the other tail. Infinity at $p = 0$
/// and 0 at $p = 1$; NaN as for [`quantile`].
#[must_use]
pub fn isf(p: f64, df1: f64, df2: f64) -> f64 {
    isf_or_none(p, df1, df2).unwrap_or(f64::NAN)
}

/// [`isf`], `None` where it is NaN.
fn isf_or_none(p: f64, df1: f64, df2: f64) -> Option<f64> {
    if !(df1 > 0.0 && df2 > 0.0 && df1.is_finite() && df2.is_finite() && (0.0..=1.0).contains(&p)) {
        return None;
    }
    if p == 0.0 {
        return Some(f64::INFINITY);
    }
    if p >= 1.0 {
        return Some(0.0);
    }
    if df1 <= df2 && df2 > 4e5 {
        return super::gamma::isf_or_none(p, df1 / 2.0).map(|q| 2.0 * q / df1);
    }
    if df1 > 4e5 {
        return super::chi_square::quantile_or_none(p, df2).map(|q| df2 / q);
    }
    let y = super::beta::quantile_or_none(p, df2 / 2.0, df1 / 2.0)?;
    Some((1.0 / y - 1.0) * (df2 / df1))
}

/// The $p$ quantile of the F distribution with $\nu_1$ = `df1` and $\nu_2$ = `df2` degrees of
/// freedom, R's `qf(p, df1, df2)`, formed as R forms it: with $y$ the upper
/// $p$ quantile of the beta distribution with shapes $\nu_2 / 2$ and
/// $\nu_1 / 2$ ([`super::beta::isf`], which takes $p$ itself rather than
/// $1 - p$), $F = (1 / y - 1) \thinspace \nu_2 / \nu_1$. Above $4 \times 10^5$ degrees of freedom the
/// F quantile is a chi-square one, `qchisq(p, df1) / df1` when $\nu_2$ is the
/// larger and `df2 / qchisq(p, df2, lower.tail = FALSE)` when $\nu_1$ is above
/// $4 \times 10^5$, as in R.
/// NaN when a degree of freedom is not positive and finite, $p$ is
/// outside $[0, 1]$, or the beta quantile is NaN. The quantile of $p = 0$
/// is 0 and of $p = 1$ is infinity.
#[must_use]
pub fn quantile(p: f64, df1: f64, df2: f64) -> f64 {
    quantile_or_none(p, df1, df2).unwrap_or(f64::NAN)
}

/// [`quantile`], `None` where it is NaN.
pub(crate) fn quantile_or_none(p: f64, df1: f64, df2: f64) -> Option<f64> {
    if !(df1 > 0.0 && df2 > 0.0 && df1.is_finite() && df2.is_finite() && (0.0..=1.0).contains(&p)) {
        return None;
    }
    if p == 0.0 {
        return Some(0.0);
    }
    if p >= 1.0 {
        return Some(f64::INFINITY);
    }
    if df1 <= df2 && df2 > 4e5 {
        return super::chi_square::quantile_or_none(p, df1).map(|q| q / df1);
    }
    if df1 > 4e5 {
        return super::gamma::isf_or_none(p, df2 / 2.0).map(|q| df2 / (2.0 * q));
    }
    let y = super::beta::isf_or_none(p, df2 / 2.0, df1 / 2.0)?;
    Some((1.0 / y - 1.0) * (df2 / df1))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_quantile_inverts_the_tail() {
        for (df1, df2) in [(1.0, 5.0), (3.0, 12.0), (10.0, 2.5)] {
            for p in [0.05, 0.5, 0.95] {
                let f = quantile(p, df1, df2);
                assert!(
                    (sf(f, df1, df2) - (1.0 - p)).abs() < 1e-13,
                    "{df1} {df2} {p}"
                );
            }
        }
        assert!(quantile(1.5, 1.0, 1.0).is_nan());
        assert!(quantile(0.5, 0.0, 1.0).is_nan());
        assert_eq!(quantile(0.0, 1.0, 1.0), 0.0);
        assert_eq!(quantile(1.0, 1.0, 1.0), f64::INFINITY);
        assert!(sf(1.0, -1.0, 1.0).is_nan());
        assert_eq!(sf(-1.0, 1.0, 1.0), 1.0);
    }
}
