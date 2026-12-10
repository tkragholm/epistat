//! The functions of one value that wrap the `libm` crate, and `powi`.

/// $x^y$, with the special values of the C library's `pow`: 1 for
/// $y = \pm 0$ and for $x = 1$, even with a NaN, and NaN for a negative
/// finite $x$ and a $y$ that is not an integer. Within 1 ulp, except for
/// $\lvert y \rvert \gt 2^{31}$ with $x$ close to 1, where errors of
/// several hundred ulp occur.
#[must_use]
#[inline]
pub fn pow(x: f64, y: f64) -> f64 {
    libm::pow(x, y)
}

/// The sine of $x$ in radians.
#[must_use]
#[inline]
pub fn sin(x: f64) -> f64 {
    libm::sin(x)
}

/// The cosine of $x$ in radians.
#[must_use]
#[inline]
pub fn cos(x: f64) -> f64 {
    libm::cos(x)
}

/// The tangent of $x$ in radians.
#[must_use]
#[inline]
pub fn tan(x: f64) -> f64 {
    libm::tan(x)
}

/// The arctangent, in $[-\pi/2, \pi/2]$.
#[must_use]
#[inline]
pub fn atan(x: f64) -> f64 {
    libm::atan(x)
}

/// The angle of the point $(x, y)$, in $[-\pi, \pi]$, with the argument
/// order of `f64::atan2`: `atan2(y, x)`.
#[must_use]
#[inline]
pub fn atan2(y: f64, x: f64) -> f64 {
    libm::atan2(y, x)
}

/// The arcsine, in $[-\pi/2, \pi/2]$; NaN for $\lvert x \rvert \gt 1$.
#[must_use]
#[inline]
pub fn asin(x: f64) -> f64 {
    libm::asin(x)
}

/// The arccosine, in $[0, \pi]$; NaN for $\lvert x \rvert \gt 1$.
#[must_use]
#[inline]
pub fn acos(x: f64) -> f64 {
    libm::acos(x)
}

/// $\sqrt{x^2 + y^2}$ without overflow or underflow on the way.
#[must_use]
#[inline]
pub fn hypot(x: f64, y: f64) -> f64 {
    libm::hypot(x, y)
}

/// The logarithm to base 2, exact at the powers of 2.
#[must_use]
#[inline]
pub fn log2(x: f64) -> f64 {
    libm::log2(x)
}

/// The logarithm to base 10, exact at the powers of 10 that are `f64`.
#[must_use]
#[inline]
pub fn log10(x: f64) -> f64 {
    libm::log10(x)
}

/// The hyperbolic sine.
#[must_use]
#[inline]
pub fn sinh(x: f64) -> f64 {
    libm::sinh(x)
}

/// The hyperbolic cosine.
#[must_use]
#[inline]
pub fn cosh(x: f64) -> f64 {
    libm::cosh(x)
}

/// The hyperbolic tangent.
#[must_use]
#[inline]
pub fn tanh(x: f64) -> f64 {
    libm::tanh(x)
}

/// The inverse hyperbolic tangent: $\pm\infty$ at $\pm 1$ and NaN beyond.
/// `f64::atanh` is $\tfrac{1}{2} \operatorname{log1p}\bigl(2x/(1 - x)\bigr)$,
/// which loses precision near $-1$; this is musl's `atanh`.
#[must_use]
#[inline]
pub fn atanh(x: f64) -> f64 {
    libm::atanh(x)
}

/// $x^n$ by repeated squaring: with $\lvert n \rvert = \sum_j b_j 2^j$, the
/// squares $x^{2^j}$ are formed in turn and multiplied into the result from
/// $j = 0$ up wherever $b_j = 1$, and for $n \lt 0$ the result is
/// $1/x^{\lvert n \rvert}$. This is the order of LLVM's `__powidf2`, which
/// `f64::powi` calls when the exponent is not a constant; for a constant
/// exponent `f64::powi` may multiply in another order, and its precision is
/// not specified. $x^0 = 1$ for every $x$, NaN included.
///
/// The error grows with the number of multiplications, about $2 \log_2 n$
/// roundings; for a large $n$, [`pow`] is more accurate. For $n \lt 0$, an
/// $x^{\lvert n \rvert}$ that overflows gives 0 where the exact result may be
/// subnormal.
#[must_use]
#[inline]
pub fn powi(x: f64, n: i32) -> f64 {
    let mut base = x;
    let mut e = n.unsigned_abs();
    let mut r = 1.0;
    loop {
        if e & 1 == 1 {
            r *= base;
        }
        e >>= 1;
        if e == 0 {
            break;
        }
        base *= base;
    }
    if n < 0 { 1.0 / r } else { r }
}
