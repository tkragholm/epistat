//! `exp`, `ln`, `ln_1p`, `exp_m1`, `log1p_exp`, `expit`, `pow` and the sine
//! and cosine of an angle in turns with the same bits on every CPU, over a
//! slice eight values at a time or one value at a time; the other elementary
//! functions, one value at a time, from a pinned `libm`.
//!
//! The C library's `exp` and `log` differ between platforms in the last bit,
//! and a loop that calls them once per value cannot use the vector registers.
//! These functions are written once in plain IEEE operations (additions,
//! multiplications, one division, comparisons, selects and bit moves, never a
//! fused multiply-add) and evaluated either on one `f64` or on eight lanes of
//! a vector, so the result of a value does not depend on the level, on the
//! position of the value in a slice, or on whether the slice or the scalar
//! form computed it.
//!
//! # Algorithms
//!
//! The exponential, `exp(x)`. With $x$ clamped to $[-746, 710]$, beyond which
//! the result is 0 or infinite,
//!
//! $$
//! k = \operatorname{round}(x \log_2 e), \qquad
//! r = (x - k L_{\text{hi}}) - k L_{\text{lo}},
//! $$
//!
//! with $\log 2 \approx L_{\text{hi}} + L_{\text{lo}}$ split as in fdlibm
//! (`LN2_HI` and `LN2_LO`) so that $k L_{\text{hi}}$ is exact, which leaves
//! $\lvert r \rvert \le (\log 2)/2$; the rounding error $c$ of the subtraction
//! is kept. Then
//!
//! $$
//! e^r - 1 = r + q, \qquad q = r^2 P(r) + c (1 + r), \qquad
//! P(r) = \frac{1}{2!} + \frac{r}{3!} + \dots + \frac{r^{11}}{13!},
//! $$
//!
//! with $P$ evaluated by Estrin's scheme, and $e^x = 2^k (1 + r + q)$, where
//! $1 + r$ is formed with its rounding error, which is added to $q$ before
//! the last addition. The power of two is applied as two factors
//! $2^{k_1} 2^{k_2}$ with $k_1 = \operatorname{round}(k/2)$ and
//! $k_2 = k - k_1$, so that results near overflow and the subnormal results
//! below $e^{-708}$ are formed without a separate path.
//!
//! `exp_m1(x)`, $e^x - 1$, from the same $k$, $r$ and $q$, in the forms of
//! fdlibm's `expm1` that keep the rounding of the subtraction of 1 small:
//!
//! $$
//! e^x - 1 = \begin{cases}
//! r + q, & k = 0, \cr
//! 2^k \bigl((1 - 2^{-k}) + r + q\bigr), & 0 \lt k \le 53, \cr
//! 2^k \bigl(1 + r + (q - 2^{-k})\bigr), & k \ge 54, \cr
//! 2^k (r + q) + (2^k - 1), & -53 \le k \lt 0, \cr
//! 2^k (1 + r + q) - 1, & k \lt -53,
//! \end{cases}
//! $$
//!
//! again with the rounding error of the first sum added to $q$. From
//! $k = 54$ on, $1 - 2^{-k}$ is not an `f64`, so $2^{-k}$ is moved into $q$,
//! with $k$ capped at 1022 there. A zero $x$ is returned as it is.
//!
//! `ln(x)`, $\log x$, is fdlibm's `log`: $x = 2^k m$ with
//! $m \in [\sqrt{2}/2, \sqrt{2})$, $f = m - 1$, $s = f/(2 + f)$, and
//!
//! $$
//! \log x = k L_{\text{hi}} - \Bigl(\bigl(f^2/2 - (s (f^2/2 + R(s^2)) + k L_{\text{lo}})\bigr) - f\Bigr),
//! \qquad R(z) = \sum_{j=1}^{7} g_j z^j,
//! $$
//!
//! with fdlibm's seven coefficients $g_1$ to $g_7$ (`Lg1` to `Lg7`). A
//! subnormal $x$ is first scaled by $2^{54}$, and 54 taken off $k$.
//!
//! `ln_1p(x)`, $\log(1 + x)$, is fdlibm's `log1p`: the same polynomial at
//! $u = \operatorname{fl}(1 + x)$, with $f = x$ itself when $u$ lies in
//! $[\sqrt{2}/2, \sqrt{2})$, and otherwise the rounding error $(1 + x) - u$,
//! divided by $u$, added to $k L_{\text{lo}}$.
//!
//! `log1p_exp(x)`, $\log(1 + e^x)$, is `ln_1p` of $e^x$ for $x \le 0$ and $x$
//! plus `ln_1p` of $e^{-x}$ above, and
//! `expit(x)` is $1/(1 + e^{-x})$ for $x \ge 0$ and $e^x/(1 + e^x)$ below,
//! the forms of `epistat_stats::logistic`, so that the exponential never
//! overflows.
//!
//! `sin_cos_turns(t)` is $(\sin 2\pi t, \cos 2\pi t)$:
//! $n = \operatorname{round}(4t)$ and $r = t - n/4$, both exact for
//! $\lvert t \rvert \lt 2^{49}$, then $2\pi r = x + y$ to about 100 bits by
//! Dekker's product, the Taylor polynomials of $\sin$ and $\cos$ to degree 17
//! and 18 at $x$ with the first-order terms of $y$, and the quarter turn
//! $n \bmod 4$ by swapping and negating the two.
//!
//! `pow(x, y)` is $e^{y \log \lvert x \rvert}$, with the logarithm and the
//! product carried as double-doubles, unevaluated sums $h + l$ of two `f64`
//! that hold about 106 bits; sums and products keep their rounding errors by
//! Knuth's two-sum and Dekker's product, whose factors are split into halves
//! of 26 bits by Veltkamp's constant rather than by a fused multiply-add. The
//! logarithm is Tang's table-driven one: with $x = 2^k m$ as in `ln`,
//! $i = \operatorname{round}(128 (m - 1))$ and $c_i$ about $1/m$ with 10 bits
//! after the point,
//!
//! $$
//! \log x = k \log 2 - \log c_i + \log(1 + r), \qquad r = m c_i - 1,
//! \qquad \lvert r \rvert \le 2^{-7.4},
//! $$
//!
//! with $-\log c_i$ from a table of 91 double-doubles, $r$ and $r^2/2$ exact
//! as double-doubles, and the Taylor series of $\log(1 + r)$ to $r^{12}$,
//! to within about $2^{-70}$ of $\log x$. Then $y (h + l) = z_h + z_l$ by
//! Dekker's product, and $e^{z_h + z_l}$ is `exp` at $z_h$ with $z_l$ added
//! to its reduced argument by two-sum. An error $\delta$ in $z$ moves the
//! result by the factor $e^{\delta}$; with $\lvert z \rvert \le 746$ in the
//! range of `f64`, the logarithm's $2^{-70}$ costs at most about $2^{-60}$,
//! for any $y$. Where $y$ is an integer is read from $y$ plus and minus
//! $2^{52}$, and its parity from the last bit of that sum.
//!
//! # Accuracy and special values
//!
//! Against a double-double reference, over about seven million arguments of
//! each function spread over its whole range, subnormal arguments and
//! results included, the largest errors were 0.75 ulp for `exp` (a subnormal
//! result; 0.62 for normal ones), 0.94 for `exp_m1`, 0.80 for `ln` and for
//! `ln_1p`, 1.47 for `log1p_exp` and 2.32 for `expit`; the last two round an
//! exponential and then a logarithm or a quotient. glibc's functions differ
//! from these in the last bit for between 0.1 and 9 percent of arguments,
//! depending on the function and the range. Over six million turns in
//! $[0, 1)$, $[-10^6, 10^6]$ and down to $10^{-301}$, the largest errors of
//! `sin_cos_turns` were 0.85 ulp for the sine and 0.83 for the cosine. Over
//! five million pairs, among them any $x$ with a $y$ that keeps the result
//! in range, a negative $x$ with an integer $y$, and $x$ within $2^{-20}$ of
//! 1 with $\lvert y \rvert$ from $2^{31}$ to $2^{64}$, the largest error of
//! `pow` was 0.77 ulp; it is exact where $x^y$ is an `f64`, such as
//! $x^1$, $2^k$ and $10^k$. The tests hold `exp`, `exp_m1`, `ln`, `ln_1p`,
//! `pow` and the sine and cosine to 1 ulp, `log1p_exp` to 2 and `expit` to
//! 2.5.
//!
//! The special values are those of the C library: `exp` is `inf` above
//! about 709.78 and 0 below about -745.13, `ln` of 0 is `-inf` and of a
//! negative value NaN, `ln_1p(-1)` is `-inf`, the infinities map as the
//! limits do, signed zeros are kept where the C library keeps them
//! (`exp_m1(-0.0)` and `ln_1p(-0.0)` are `-0.0`), and NaN gives NaN.
//! `sin_cos_turns` is NaN for an infinite or NaN angle and from $2^{49}$
//! turns on, keeps the sign of a zero in the sine, and gives exact 0 and
//! $\pm 1$ at the quarter turns. `pow` is 1 for $y = \pm 0$ and for $x = 1$,
//! even with a NaN, NaN for a negative finite $x$ and a $y$ that is not an
//! integer, keeps the sign of $x$ for an odd integer $y$, and takes the C
//! library's limits at zeros and infinities.
//!
//! # The functions from `libm`
//!
//! `sin`, `cos`, `tan`, `atan`, `atan2`, `asin`, `acos`, `hypot`, `log2`,
//! `log10`, `sinh`, `cosh`, `tanh` and `atanh` take one value and
//! call the `libm` crate, Rust's port of musl's maths library, whose
//! algorithms are mostly fdlibm's. Its only platform-specific code is for
//! operations that IEEE 754 rounds exactly and for x87 without SSE, and it is
//! built without its `arch` feature, so these functions give the same bits
//! on every CPU. They are used where a value is needed now and then, not in
//! the hot loops, so they have no vector forms. The version of `libm` is
//! pinned exactly, because its bits are part of epistat's results: an update
//! is a numerical change.
//!
//! Against the double-double reference, over two to three million arguments
//! of each spread over its range, the largest errors were between 0.70 and
//! 0.90 ulp for `sin`, `cos`, `tan`, `atan`, `asin`, `acos`, `log2` and
//! `log10`, 1.02 for `hypot`, 1.48 for `atan2`, 1.25 for `cosh`, 1.57 for
//! `atanh`, 1.75 for `sinh` and 2.16 for `tanh`. `log2` and `log10` are exact
//! at the powers of their base, and the reduction of `sin`, `cos` and `tan`
//! is exact at any size. The special values are those of the C library.
//! `libm`'s own `pow` is not used: it is about three times slower than
//! glibc's, and for $\lvert y \rvert \gt 2^{31}$ with $x$ within $2^{-20}$
//! of 1 it takes a short series for $\log x$ that is off by up to 680 ulp.
//!
//! `powi(x, n)` is this crate's own: repeated squaring in the order of
//! LLVM's `__powidf2`, the squares $x^{2^j}$ multiplied into the result from
//! $j = 0$ up where bit $j$ of $\lvert n \rvert$ is set, and
//! $1/x^{\lvert n \rvert}$ for a negative $n$.
//!
//! # Slices
//!
//! `exp_into(x, out)` writes `exp(x[i])` to `out[i]`, and `exp_in_place`
//! replaces each value by its exponential; likewise for each function. They
//! choose the CPU's level and run eight values at a time: with AVX2 they take
//! between a third and a half of the time of the C library per value, and
//! at the lower levels about as long or less. The scalar forms have the same
//! bits but a loop of them is not vectorised and runs slower than the C
//! library, so a row loop that needs one of these functions forms its
//! arguments for a block of rows and calls a slice form on the block.
//! `pow_into(x, y, out)` writes `pow(x[i], y[i])` to `out[i]`.
//!
//! # References
//!
//! - T. J. Dekker, A floating-point technique for extending the available
//!   precision, *Numerische Mathematik* 18 (1971), 224–242.
//! - D. E. Knuth, *The Art of Computer Programming*, vol. 2, 3rd ed.,
//!   Addison-Wesley, 1997, section 4.2.2.
//! - P. T. P. Tang, Table-driven implementation of the logarithm function in
//!   IEEE floating-point arithmetic, *ACM Transactions on Mathematical
//!   Software* 16 (1990), 378–400.

#[cfg(test)]
mod reference;
#[cfg(test)]
mod tests;
mod wrapped;

pub use wrapped::*;

use core::ops::{Add, Div, Mul, Neg, Sub};

use fearless_simd::{Simd, f64x8, mask64x8, prelude::*, u64x8};

use crate::Level;

/// The arithmetic the functions are written in: once on a single `f64` and
/// once on a vector, so that both run the same operations in the same order.
trait Arith: Copy {
    type F: Copy
        + Add<Output = Self::F>
        + Sub<Output = Self::F>
        + Mul<Output = Self::F>
        + Div<Output = Self::F>
        + Neg<Output = Self::F>;
    type U: Copy;
    type M: Copy;

    fn f(self, value: f64) -> Self::F;
    fn abs(self, x: Self::F) -> Self::F;
    fn bits(self, x: Self::F) -> Self::U;
    fn float(self, u: Self::U) -> Self::F;
    /// `u + c`, wrapping.
    fn add_u(self, u: Self::U, c: u64) -> Self::U;
    fn and_u(self, u: Self::U, c: u64) -> Self::U;
    fn or_u(self, u: Self::U, c: u64) -> Self::U;
    /// `u << n`, dropping the bits shifted out.
    fn shl(self, u: Self::U, n: u32) -> Self::U;
    fn shr(self, u: Self::U, n: u32) -> Self::U;
    fn lt(self, a: Self::F, b: Self::F) -> Self::M;
    fn gt(self, a: Self::F, b: Self::F) -> Self::M;
    fn ge(self, a: Self::F, b: Self::F) -> Self::M;
    fn eq(self, a: Self::F, b: Self::F) -> Self::M;
    fn and(self, a: Self::M, b: Self::M) -> Self::M;
    fn or(self, a: Self::M, b: Self::M) -> Self::M;
    fn not(self, a: Self::M) -> Self::M;
    /// `a` where `m` holds, else `b`.
    fn select(self, m: Self::M, a: Self::F, b: Self::F) -> Self::F;
    /// `table[i]`, with `i` a non-negative integer held as a float.
    fn lookup(self, i: Self::F, table: &[f64]) -> Self::F;
}

/// One `f64`.
#[derive(Clone, Copy)]
struct Scalar;

impl Arith for Scalar {
    type F = f64;
    type U = u64;
    type M = bool;

    #[inline(always)]
    fn f(self, value: f64) -> f64 {
        value
    }
    #[inline(always)]
    fn abs(self, x: f64) -> f64 {
        x.abs()
    }
    #[inline(always)]
    fn bits(self, x: f64) -> u64 {
        x.to_bits()
    }
    #[inline(always)]
    fn float(self, u: u64) -> f64 {
        f64::from_bits(u)
    }
    #[inline(always)]
    fn add_u(self, u: u64, c: u64) -> u64 {
        u.wrapping_add(c)
    }
    #[inline(always)]
    fn and_u(self, u: u64, c: u64) -> u64 {
        u & c
    }
    #[inline(always)]
    fn or_u(self, u: u64, c: u64) -> u64 {
        u | c
    }
    #[inline(always)]
    fn shl(self, u: u64, n: u32) -> u64 {
        u.wrapping_shl(n)
    }
    #[inline(always)]
    fn shr(self, u: u64, n: u32) -> u64 {
        u.wrapping_shr(n)
    }
    #[inline(always)]
    fn lt(self, a: f64, b: f64) -> bool {
        a < b
    }
    #[inline(always)]
    fn gt(self, a: f64, b: f64) -> bool {
        a > b
    }
    #[inline(always)]
    fn ge(self, a: f64, b: f64) -> bool {
        a >= b
    }
    #[inline(always)]
    fn eq(self, a: f64, b: f64) -> bool {
        a == b
    }
    #[inline(always)]
    fn and(self, a: bool, b: bool) -> bool {
        a & b
    }
    #[inline(always)]
    fn or(self, a: bool, b: bool) -> bool {
        a | b
    }
    #[inline(always)]
    fn not(self, a: bool) -> bool {
        !a
    }
    #[inline(always)]
    fn select(self, m: bool, a: f64, b: f64) -> f64 {
        if m { a } else { b }
    }
    #[inline(always)]
    fn lookup(self, i: f64, table: &[f64]) -> f64 {
        table[index(i)]
    }
}

/// A small non-negative integer held as a float, as an index.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the callers pass small non-negative integers"
)]
#[inline(always)]
fn index(i: f64) -> usize {
    i as usize
}

/// Eight lanes of `f64`.
#[derive(Clone, Copy)]
struct Lanes<S: Simd>(S);

impl<S: Simd> Arith for Lanes<S> {
    type F = f64x8<S>;
    type U = u64x8<S>;
    type M = mask64x8<S>;

    #[inline(always)]
    fn f(self, value: f64) -> f64x8<S> {
        f64x8::splat(self.0, value)
    }
    #[inline(always)]
    fn abs(self, x: f64x8<S>) -> f64x8<S> {
        x.abs()
    }
    #[inline(always)]
    fn bits(self, x: f64x8<S>) -> u64x8<S> {
        x.bitcast()
    }
    #[inline(always)]
    fn float(self, u: u64x8<S>) -> f64x8<S> {
        u.bitcast()
    }
    #[inline(always)]
    fn add_u(self, u: u64x8<S>, c: u64) -> u64x8<S> {
        u + c
    }
    #[inline(always)]
    fn and_u(self, u: u64x8<S>, c: u64) -> u64x8<S> {
        u & c
    }
    #[inline(always)]
    fn or_u(self, u: u64x8<S>, c: u64) -> u64x8<S> {
        u | c
    }
    #[inline(always)]
    fn shl(self, u: u64x8<S>, n: u32) -> u64x8<S> {
        u << n
    }
    #[inline(always)]
    fn shr(self, u: u64x8<S>, n: u32) -> u64x8<S> {
        u >> n
    }
    #[inline(always)]
    fn lt(self, a: f64x8<S>, b: f64x8<S>) -> mask64x8<S> {
        a.simd_lt(b)
    }
    #[inline(always)]
    fn gt(self, a: f64x8<S>, b: f64x8<S>) -> mask64x8<S> {
        a.simd_gt(b)
    }
    #[inline(always)]
    fn ge(self, a: f64x8<S>, b: f64x8<S>) -> mask64x8<S> {
        a.simd_ge(b)
    }
    #[inline(always)]
    fn eq(self, a: f64x8<S>, b: f64x8<S>) -> mask64x8<S> {
        a.simd_eq(b)
    }
    #[inline(always)]
    fn and(self, a: mask64x8<S>, b: mask64x8<S>) -> mask64x8<S> {
        a & b
    }
    #[inline(always)]
    fn or(self, a: mask64x8<S>, b: mask64x8<S>) -> mask64x8<S> {
        a | b
    }
    #[inline(always)]
    fn not(self, a: mask64x8<S>) -> mask64x8<S> {
        !a
    }
    #[inline(always)]
    fn select(self, m: mask64x8<S>, a: f64x8<S>, b: f64x8<S>) -> f64x8<S> {
        m.select(a, b)
    }
    #[inline(always)]
    fn lookup(self, i: f64x8<S>, table: &[f64]) -> f64x8<S> {
        let i = i.as_slice();
        f64x8::from_fn(self.0, |j| table[index(i[j])])
    }
}

/// The lanes of a vector.
const W: usize = 8;

const LOG2_E: f64 = core::f64::consts::LOG2_E;
/// $L_{\text{hi}}$, the high part of $\log 2$ in fdlibm, with 32 significant
/// bits, so that $k L_{\text{hi}}$ is exact for every $k$ used here.
const LN2_HI: f64 = f64::from_bits(0x3fe6_2e42_fee0_0000);
/// $L_{\text{lo}}$, the `f64` nearest to $\log 2 - L_{\text{hi}}$.
const LN2_LO: f64 = f64::from_bits(0x3dea_39ef_3579_3c76);
/// $1.5 \cdot 2^{52}$: `(v + ROUND) - ROUND` is $v$ rounded to the nearest
/// integer, ties to even, for $\lvert v \rvert \lt 2^{51}$.
const ROUND: f64 = 6_755_399_441_055_744.0;
/// $2^{52}$.
const TWO_52: f64 = 4_503_599_627_370_496.0;
/// The arguments of `exp` are clamped to `[EXP_LO, EXP_HI]`, beyond which
/// the result is 0 or infinite.
const EXP_LO: f64 = -746.0;
const EXP_HI: f64 = 710.0;

/// $1/n!$ for $n$ from 2 to 13, the coefficients of $P$ in `exp`.
const EXP_COEFFICIENTS: [f64; 12] = [
    1.0 / 2.0,
    1.0 / 6.0,
    1.0 / 24.0,
    1.0 / 120.0,
    1.0 / 720.0,
    1.0 / 5_040.0,
    1.0 / 40_320.0,
    1.0 / 362_880.0,
    1.0 / 3_628_800.0,
    1.0 / 39_916_800.0,
    1.0 / 479_001_600.0,
    1.0 / 6_227_020_800.0,
];

/// fdlibm's `Lg1` to `Lg7`, the coefficients $g_1$ to $g_7$ of $R$ in `ln`.
const LG: [f64; 7] = [
    f64::from_bits(0x3fe5_5555_5555_5593),
    f64::from_bits(0x3fd9_9999_9997_fa04),
    f64::from_bits(0x3fd2_4924_9422_9359),
    f64::from_bits(0x3fcc_71c5_1d8e_78af),
    f64::from_bits(0x3fc7_4664_96cb_03de),
    f64::from_bits(0x3fc3_9a09_d078_c69f),
    f64::from_bits(0x3fc2_f112_df3e_5244),
];

/// Added to the bits of a positive $x$ so that the exponent field carries
/// once the mantissa reaches $\sqrt{2}$: `0x3ff0_0000 - 0x3fe6_a09e`, which is
/// `0x95f62`, in the high word. fdlibm's `log` adds `0x95f64` at this step.
const SQRT2_CARRY: u64 = 0x0009_5f62_0000_0000;
/// The high word of $\sqrt{2}/2$, added back to the mantissa bits.
const SQRT2_HALF_BITS: u64 = 0x3fe6_a09e_0000_0000;
const MANTISSA: u64 = 0x000f_ffff_ffff_ffff;
/// The bits of $2^{52}$, under which a small non-negative integer $i$ in the
/// mantissa field gives the value $2^{52} + i$.
const TWO_52_BITS: u64 = 0x4330_0000_0000_0000;

/// $2^k$ for an integer $k$ in $[-1022, 1023]$, held as an `f64`.
#[inline(always)]
fn pow2<A: Arith>(a: A, k: A::F) -> A::F {
    // The bits of 2^52 + (k + 1023) shifted left by 52 drop the exponent of
    // 2^52 and leave k + 1023 in the exponent field.
    a.float(a.shl(a.bits(k + a.f(TWO_52 + 1023.0)), 52))
}

/// $v \cdot 2^k$ for an integer $k$ in $[-1077, 1025]$, rounded once: $v$ is
/// multiplied by $2^{k_1}$, exactly, and then by $2^{k_2}$, with
/// $k_1 = \operatorname{round}(k/2)$, ties to even, $k_2 = k - k_1$, and both
/// factors normal.
#[inline(always)]
fn scale<A: Arith>(a: A, v: A::F, k: A::F) -> A::F {
    let k1 = (k * a.f(0.5) + a.f(ROUND)) - a.f(ROUND);
    let k2 = k - k1;
    (v * pow2(a, k1)) * pow2(a, k2)
}

/// $k$, $r$ and $q$ with $x = k \log 2 + r$ and $e^r - 1 = r + q$, $x$
/// clamped to `[EXP_LO, EXP_HI]`; NaN stays NaN. With $h = x - k L_{\text{hi}}$
/// and $l = k L_{\text{lo}}$, $r = h - l$ and its rounding error is
/// $c = (h - r) - l$, which $q$ carries to first order:
///
/// $$
/// q = r^2 P(r) + c (1 + r), \qquad
/// P(r) = \bigl((p_0 + p_2 r^2) + (p_4 + p_6 r^2) r^4\bigr) + (p_8 + p_{10} r^2) r^8,
/// $$
///
/// with $p_i = a_i + a_{i+1} r$ and $a_i = 1/(i + 2)!$, the entries of
/// [`EXP_COEFFICIENTS`].
#[inline(always)]
fn exp_parts<A: Arith>(a: A, x: A::F) -> (A::F, A::F, A::F) {
    let (k, r, c) = exp_reduce(a, x, EXP_LO, EXP_HI);
    (k, r, exp_q(a, r, c))
}

/// $k$, $r$ and $c$ of [`exp_parts`], with $x$ clamped to `[lo, hi]`.
#[inline(always)]
fn exp_reduce<A: Arith>(a: A, x: A::F, lo: f64, hi: f64) -> (A::F, A::F, A::F) {
    let x = a.select(a.lt(x, a.f(lo)), a.f(lo), x);
    let x = a.select(a.gt(x, a.f(hi)), a.f(hi), x);
    let k = (x * a.f(LOG2_E) + a.f(ROUND)) - a.f(ROUND);
    let hi = x - k * a.f(LN2_HI);
    let lo = k * a.f(LN2_LO);
    let r = hi - lo;
    let c = (hi - r) - lo;
    (k, r, c)
}

/// $q = r^2 P(r) + c (1 + r)$ of [`exp_parts`].
#[inline(always)]
fn exp_q<A: Arith>(a: A, r: A::F, c: A::F) -> A::F {
    // P(r) by Estrin's scheme: pairs, then pairs of pairs, with r^2, r^4 and
    // r^8, which shortens the chain of dependent operations against Horner's.
    let cf = |i: usize| a.f(EXP_COEFFICIENTS[i]);
    let r2 = r * r;
    let r4 = r2 * r2;
    let r8 = r4 * r4;
    let pair = |i: usize| cf(i) + cf(i + 1) * r;
    let low = pair(0) + pair(2) * r2;
    let middle = pair(4) + pair(6) * r2;
    let high = pair(8) + pair(10) * r2;
    let p = (low + middle * r4) + high * r8;
    r2 * p + c * (a.f(1.0) + r)
}

/// $h + r + q$ with one rounding of the larger part: $h + r$ is split into
/// its rounded sum $s$ and the error $e = (h - s) + r$ of that sum, exact
/// when $\lvert h \rvert \ge \lvert r \rvert$ or $h = 0$, and the result is
/// $s + (e + q)$.
#[inline(always)]
fn sum3<A: Arith>(h: A::F, r: A::F, q: A::F) -> A::F {
    let s = h + r;
    let error = (h - s) + r;
    s + (error + q)
}

#[inline(always)]
fn exp_core<A: Arith>(a: A, x: A::F) -> A::F {
    let (k, r, q) = exp_parts(a, x);
    scale(a, sum3::<A>(a.f(1.0), r, q), k)
}

#[inline(always)]
fn exp_m1_core<A: Arith>(a: A, x: A::F) -> A::F {
    let (k, r, q) = exp_parts(a, x);
    let negative = a.lt(k, a.f(0.0));
    let deep = a.lt(k, a.f(-53.0));
    // 1 - 2^-k for k >= 0, exact up to k = 53; above, 1 and -2^-k added to
    // q, with k capped at 1022, beyond which 2^-k is far below an ulp.
    let capped = a.select(negative, a.f(0.0), k);
    let beyond = a.gt(capped, a.f(53.0));
    let exact = a.select(beyond, a.f(53.0), capped);
    let above = a.select(beyond, a.f(1.0), a.f(1.0) - pow2(a, -exact));
    let far = a.select(a.gt(capped, a.f(1022.0)), a.f(1022.0), capped);
    let q = q - a.select(beyond, pow2(a, -far), a.f(0.0));
    let head = a.select(negative, a.select(deep, a.f(1.0), a.f(0.0)), above);
    // 2^k - 1 for -53 <= k < 0, exact there.
    let below = pow2(a, a.select(negative, k, a.f(0.0))) - a.f(1.0);
    let tail = a.select(negative, a.select(deep, a.f(-1.0), below), a.f(0.0));
    let y = scale(a, sum3::<A>(head, r, q), k) + tail;
    a.select(a.eq(x, a.f(0.0)), x, y)
}

/// The exponent $k$ and $f = m - 1$ of a positive normal $u = 2^k m$, with
/// $m \in [\sqrt{2}/2, \sqrt{2})$.
#[inline(always)]
fn reduce<A: Arith>(a: A, u: A::F) -> (A::F, A::F) {
    let bits = a.add_u(a.bits(u), SQRT2_CARRY);
    let biased = a.shr(bits, 52);
    let k = a.float(a.or_u(biased, TWO_52_BITS)) - a.f(TWO_52 + 1023.0);
    let m = a.float(a.add_u(a.and_u(bits, MANTISSA), SQRT2_HALF_BITS));
    (k, m - a.f(1.0))
}

/// $\mathrm{hi} - \bigl((h - (s (h + R) + \mathrm{lo})) - f\bigr)$, with
/// $\mathrm{hi}$ and $\mathrm{lo}$ the arguments `hi` and `lo`, $k L_{\text{hi}}$
/// and $k L_{\text{lo}}$ plus any correction, and
///
/// $$
/// s = \frac{f}{2 + f}, \quad h = \frac{f^2}{2}, \quad
/// R = z \bigl(g_1 + w (g_3 + w (g_5 + w g_7))\bigr) + w \bigl(g_2 + w (g_4 + w g_6)\bigr),
/// $$
///
/// for $z = s^2$, $w = z^2$ and $g_1$ to $g_7$ the entries of [`LG`].
#[inline(always)]
fn log_core<A: Arith>(a: A, f: A::F, hi: A::F, lo: A::F) -> A::F {
    let s = f / (a.f(2.0) + f);
    let z = s * s;
    let w = z * z;
    let t1 = w * (a.f(LG[1]) + w * (a.f(LG[3]) + w * a.f(LG[5])));
    let t2 = z * (a.f(LG[0]) + w * (a.f(LG[2]) + w * (a.f(LG[4]) + w * a.f(LG[6]))));
    let r = t2 + t1;
    let hfsq = a.f(0.5) * f * f;
    hi - ((hfsq - (s * (hfsq + r) + lo)) - f)
}

#[inline(always)]
fn ln_core<A: Arith>(a: A, x: A::F) -> A::F {
    let subnormal = a.lt(x, a.f(f64::MIN_POSITIVE));
    let u = a.select(subnormal, x * a.f(18_014_398_509_481_984.0), x);
    let (k, f) = reduce(a, u);
    let k = k - a.select(subnormal, a.f(54.0), a.f(0.0));
    let y = log_core(a, f, k * a.f(LN2_HI), k * a.f(LN2_LO));
    let ordinary = a.and(a.gt(x, a.f(0.0)), a.lt(x, a.f(f64::INFINITY)));
    let special = a.select(
        a.eq(x, a.f(0.0)),
        a.f(f64::NEG_INFINITY),
        a.select(a.lt(x, a.f(0.0)), a.f(f64::NAN), x),
    );
    a.select(ordinary, y, special)
}

/// $\log(1 + x)$ for $x$ that is not NaN, above $-1$ and finite.
#[inline(always)]
fn ln_1p_finite<A: Arith>(a: A, x: A::F) -> A::F {
    let one = a.f(1.0);
    let u = one + x;
    let (k, f) = reduce(a, u);
    // The rounding error of 1 + x: u - 1 is exact below 2 and u - x from 2 on.
    let error = a.select(a.lt(u, a.f(2.0)), x - (u - one), one - (u - x));
    let unit = a.eq(k, a.f(0.0));
    let f = a.select(unit, x, f);
    let c = a.select(unit, a.f(0.0), error / u);
    log_core(a, f, k * a.f(LN2_HI), k * a.f(LN2_LO) + c)
}

#[inline(always)]
fn ln_1p_core<A: Arith>(a: A, x: A::F) -> A::F {
    let y = ln_1p_finite(a, x);
    let ordinary = a.and(
        a.and(a.gt(x, a.f(-1.0)), a.lt(x, a.f(f64::INFINITY))),
        a.not(a.eq(x, a.f(0.0))),
    );
    let special = a.select(
        a.eq(x, a.f(-1.0)),
        a.f(f64::NEG_INFINITY),
        a.select(a.lt(x, a.f(-1.0)), a.f(f64::NAN), x),
    );
    a.select(ordinary, y, special)
}

#[inline(always)]
fn log1p_exp_core<A: Arith>(a: A, x: A::F) -> A::F {
    // exp(-|x|) is in [0, 1], where ln_1p needs no special value; NaN passes
    // through both.
    let l = ln_1p_finite(a, exp_core(a, -a.abs(x)));
    a.select(a.gt(x, a.f(0.0)), x + l, l)
}

#[inline(always)]
fn expit_core<A: Arith>(a: A, x: A::F) -> A::F {
    let e = exp_core(a, -a.abs(x));
    let one = a.f(1.0);
    a.select(a.ge(x, a.f(0.0)), one, e) / (one + e)
}

/// The fewer than [`W`] values of a tail in a vector, padded with zeros,
/// value by value: a slice of a few values is common in callers that work
/// on short runs, where a copy through the C library's `memcpy` costs more
/// than the values.
#[inline(always)]
fn padded<S: Simd>(simd: S, rest: &[f64]) -> f64x8<S> {
    f64x8::from_fn(simd, |i| if i < rest.len() { rest[i] } else { 0.0 })
}

#[inline(always)]
fn map_into_body<S: Simd>(
    simd: S,
    x: &[f64],
    out: &mut [f64],
    f: impl Fn(Lanes<S>, f64x8<S>) -> f64x8<S>,
) {
    let (xs, x_rest) = x.as_chunks::<W>();
    let (outs, out_rest) = out.as_chunks_mut::<W>();
    for (v, o) in xs.iter().zip(outs) {
        f(Lanes(simd), f64x8::from_slice(simd, v)).store_slice(o);
    }
    if !x_rest.is_empty() {
        let v = f(Lanes(simd), padded(simd, x_rest));
        for (o, &r) in out_rest.iter_mut().zip(v.as_slice()) {
            *o = r;
        }
    }
}

#[inline(always)]
fn map_in_place_body<S: Simd>(
    simd: S,
    values: &mut [f64],
    f: impl Fn(Lanes<S>, f64x8<S>) -> f64x8<S>,
) {
    let (chunks, rest) = values.as_chunks_mut::<W>();
    for v in chunks {
        f(Lanes(simd), f64x8::from_slice(simd, v)).store_slice(v);
    }
    if !rest.is_empty() {
        let v = f(Lanes(simd), padded(simd, rest));
        for (o, &r) in rest.iter_mut().zip(v.as_slice()) {
            *o = r;
        }
    }
}

macro_rules! function {
    (
        $core:ident,
        $(#[$doc:meta])*
        $scalar:ident, $into:ident, $into_at:ident, $in_place:ident, $in_place_at:ident
    ) => {
        $(#[$doc])*
        ///
        /// The scalar form, with the bits of the slice forms, for single values;
        /// many values go faster through the slice forms.
        #[must_use]
        #[inline(always)]
        pub fn $scalar(x: f64) -> f64 {
            $core(Scalar, x)
        }

        #[doc = concat!("`out[i] = ", stringify!($scalar), "(x[i])` for every `i`, eight values at a time.")]
        ///
        /// # Panics
        ///
        /// When the slices differ in length.
        #[inline]
        pub fn $into(x: &[f64], out: &mut [f64]) {
            $into_at(crate::level(), x, out);
        }

        #[doc(hidden)]
        #[inline]
        pub fn $into_at(level: Level, x: &[f64], out: &mut [f64]) {
            assert_eq!(x.len(), out.len(), "slices of different lengths");
            fearless_simd::dispatch!(level, simd => map_into_body(simd, x, out, #[inline(always)] |a, v| $core(a, v)));
        }

        #[doc = concat!("Each value replaced by its `", stringify!($scalar), "`, eight values at a time.")]
        #[inline]
        pub fn $in_place(values: &mut [f64]) {
            $in_place_at(crate::level(), values);
        }

        #[doc(hidden)]
        #[inline]
        pub fn $in_place_at(level: Level, values: &mut [f64]) {
            fearless_simd::dispatch!(level, simd => map_in_place_body(simd, values, #[inline(always)] |a, v| $core(a, v)));
        }
    };
}

/// `out[i] = f(x[i], y[i])` over two slices, eight values at a time.
#[inline(always)]
fn map2_into_body<S: Simd>(
    simd: S,
    x: &[f64],
    y: &[f64],
    out: &mut [f64],
    f: impl Fn(Lanes<S>, f64x8<S>, f64x8<S>) -> f64x8<S>,
) {
    let (xs, x_rest) = x.as_chunks::<W>();
    let (ys, y_rest) = y.as_chunks::<W>();
    let (outs, out_rest) = out.as_chunks_mut::<W>();
    for ((u, v), o) in xs.iter().zip(ys).zip(outs) {
        f(
            Lanes(simd),
            f64x8::from_slice(simd, u),
            f64x8::from_slice(simd, v),
        )
        .store_slice(o);
    }
    if !x_rest.is_empty() {
        let v = f(Lanes(simd), padded(simd, x_rest), padded(simd, y_rest));
        for (o, &r) in out_rest.iter_mut().zip(v.as_slice()) {
            *o = r;
        }
    }
}

/// A function of two arguments: its scalar form and its form over two
/// slices.
macro_rules! function2 {
    (
        $core:ident,
        $(#[$doc:meta])*
        $scalar:ident, $into:ident, $into_at:ident
    ) => {
        $(#[$doc])*
        ///
        /// The scalar form, with the bits of the slice form, for single values;
        /// many values go faster through the slice form.
        #[must_use]
        #[inline(always)]
        pub fn $scalar(x: f64, y: f64) -> f64 {
            $core(Scalar, x, y)
        }

        #[doc = concat!("`out[i] = ", stringify!($scalar), "(x[i], y[i])` for every `i`, eight values at a time.")]
        ///
        /// # Panics
        ///
        /// When the slices differ in length.
        #[inline]
        pub fn $into(x: &[f64], y: &[f64], out: &mut [f64]) {
            $into_at(crate::level(), x, y, out);
        }

        #[doc(hidden)]
        #[inline]
        pub fn $into_at(level: Level, x: &[f64], y: &[f64], out: &mut [f64]) {
            assert!(
                x.len() == out.len() && y.len() == out.len(),
                "slices of different lengths"
            );
            fearless_simd::dispatch!(level, simd => map2_into_body(simd, x, y, out, #[inline(always)] |a, u, v| $core(a, u, v)));
        }
    };
}

function!(
    exp_core,
    /// $e^x$.
    exp,
    exp_into,
    exp_into_at,
    exp_in_place,
    exp_in_place_at
);
function!(
    exp_m1_core,
    /// $e^x - 1$, accurate for small $x$.
    exp_m1,
    exp_m1_into,
    exp_m1_into_at,
    exp_m1_in_place,
    exp_m1_in_place_at
);
function!(
    ln_core,
    /// The natural logarithm.
    ln,
    ln_into,
    ln_into_at,
    ln_in_place,
    ln_in_place_at
);
function!(
    ln_1p_core,
    /// $\log(1 + x)$, accurate for small $x$.
    ln_1p,
    ln_1p_into,
    ln_1p_into_at,
    ln_1p_in_place,
    ln_1p_in_place_at
);
function!(
    log1p_exp_core,
    /// $\log(1 + e^x)$, the softplus, without overflow for large $x$ and
    /// keeping $e^x$ for very negative $x$.
    log1p_exp,
    log1p_exp_into,
    log1p_exp_into_at,
    log1p_exp_in_place,
    log1p_exp_in_place_at
);
function!(
    expit_core,
    /// The logistic function $1/(1 + e^{-x})$, with the exponential of a
    /// non-positive argument, so that it neither overflows nor loses the small
    /// tail.
    expit,
    expit_into,
    expit_into_at,
    expit_in_place,
    expit_in_place_at
);

/// $2^{49}$: below it $\operatorname{round}(4t)$ is formed exactly by adding
/// and subtracting [`ROUND`], and $t - \operatorname{round}(4t)/4$ is exact.
const TURNS_LIMIT: f64 = 562_949_953_421_312.0;

/// $2\pi$ rounded, its leading 26 bits, and the part of $2\pi$ beyond it.
const TAU: f64 = core::f64::consts::TAU;
const TAU_HI: f64 = f64::from_bits(0x4019_21fb_5000_0000);
const TAU_TAIL: f64 = f64::from_bits(0x3cb1_a626_3314_5c07);

/// $2^{27} + 1$, Veltkamp's constant that splits an `f64` into two halves of
/// 26 bits whose products are exact.
const SPLIT: f64 = 134_217_729.0;

/// $(-1)^n/(2n + 1)!$ for $n$ from 1 to 8, the Taylor coefficients of
/// $(\sin x - x)/x^3$ in powers of $x^2$.
const SIN_COEFFICIENTS: [f64; 8] = [
    -1.0 / 6.0,
    1.0 / 120.0,
    -1.0 / 5_040.0,
    1.0 / 362_880.0,
    -1.0 / 39_916_800.0,
    1.0 / 6_227_020_800.0,
    -1.0 / 1_307_674_368_000.0,
    1.0 / 355_687_428_096_000.0,
];

/// $(-1)^n/(2n)!$ for $n$ from 2 to 9, the Taylor coefficients of
/// $(\cos x - 1 + x^2/2)/x^4$ in powers of $x^2$.
const COS_COEFFICIENTS: [f64; 8] = [
    1.0 / 24.0,
    -1.0 / 720.0,
    1.0 / 40_320.0,
    -1.0 / 3_628_800.0,
    1.0 / 479_001_600.0,
    -1.0 / 87_178_291_200.0,
    1.0 / 20_922_789_888_000.0,
    -1.0 / 6_402_373_705_728_000.0,
];

/// $c_0 + c_1 z + \dots + c_7 z^7$ by Estrin's scheme,
/// $\bigl((c_0 + c_1 z) + (c_2 + c_3 z) z^2\bigr) + \bigl((c_4 + c_5 z) + (c_6 + c_7 z) z^2\bigr) z^4$.
#[inline(always)]
fn estrin8<A: Arith>(a: A, c: &[f64; 8], z: A::F) -> A::F {
    let z2 = z * z;
    let z4 = z2 * z2;
    let pair = |i: usize| a.f(c[i]) + a.f(c[i + 1]) * z;
    (pair(0) + pair(2) * z2) + (pair(4) + pair(6) * z2) * z4
}

/// $(\sin 2\pi t, \cos 2\pi t)$: $t = n/4 + r$ with $n = \operatorname{round}(4t)$
/// and $\lvert r \rvert \le 1/8$, exact below $2^{49}$, then the Taylor
/// polynomials of $\sin$ and $\cos$ at $2\pi r$, $\lvert 2\pi r \rvert \le \pi/4$,
/// and the quadrant $n \bmod 4$.
///
/// The angle is $2\pi r = x + y$, with $x = \operatorname{fl}(r \tau)$ for
/// $\tau$ the rounded $2\pi$ (`TAU`), and $y$ the error of that product by
/// Dekker's product of halves plus $r$ times the part of $2\pi$ beyond
/// $\tau$ (`TAU_TAIL`):
///
/// $$
/// y = \Bigl(\bigl(((r_h \tau_h - x) + r_h \tau_l) + r_l \tau_h\bigr) + r_l \tau_l\Bigr) + r \tau_t,
/// $$
///
/// with $r = r_h + r_l$ split by Veltkamp's constant, $\tau_h$ the leading
/// 26 bits of $\tau$ (`TAU_HI`), $\tau_l = \tau - \tau_h$ and $\tau_t$ the
/// value of `TAU_TAIL`. With $z = x^2$, $S$ and $C$ the polynomials of
/// [`SIN_COEFFICIENTS`] and [`COS_COEFFICIENTS`] by [`estrin8`], and
/// $w = \operatorname{fl}(1 - z/2)$,
///
/// $$
/// \begin{aligned}
/// \sin(x + y) &\approx x + \bigl(y (1 - z/2) + (x z) S(z)\bigr), \cr
/// \cos(x + y) &\approx w + \Bigl(\bigl((1 - w) - z/2\bigr) + \bigl(z^2 C(z) - x y\bigr)\Bigr),
/// \end{aligned}
/// $$
///
/// where $(1 - w) - z/2$ is the rounding error of $w$, which is exact. With
/// these two as $\sigma$ and $\gamma$, the quadrant $n \bmod 4 = 0, 1, 2, 3$
/// gives $(\sigma, \gamma)$, $(\gamma, -\sigma)$, $(-\sigma, -\gamma)$ and
/// $(-\gamma, \sigma)$.
#[inline(always)]
fn sin_cos_turns_core<A: Arith>(a: A, t: A::F) -> (A::F, A::F) {
    let one = a.f(1.0);
    let n = (t * a.f(4.0) + a.f(ROUND)) - a.f(ROUND);
    let r = t - n * a.f(0.25);
    // x + y = 2πr to about 2^-100: r 2π as a rounded product and its error
    // by Dekker's product of halves, plus r times the part of 2π beyond
    // TAU.
    let x = r * a.f(TAU);
    let split = r * a.f(SPLIT);
    let r_hi = split - (split - r);
    let r_lo = r - r_hi;
    let (tau_hi, tau_lo) = (a.f(TAU_HI), a.f(TAU - TAU_HI));
    let error = (((r_hi * tau_hi - x) + r_hi * tau_lo) + r_lo * tau_hi) + r_lo * tau_lo;
    let y = error + r * a.f(TAU_TAIL);
    let z = x * x;
    let half = a.f(0.5) * z;
    // sin(x + y) = sin x + y cos x, with cos x as 1 - x^2/2 for the small y.
    let sin = x + (y * (one - half) + (x * z) * estrin8(a, &SIN_COEFFICIENTS, z));
    // cos(x + y) = cos x - y sin x: 1 - x^2/2 with its rounding error, which
    // is exact, added to the small part.
    let w = one - half;
    let cos = w + (((one - w) - half) + ((z * z) * estrin8(a, &COS_COEFFICIENTS, z) - x * y));
    // n mod 4 from the low bits of n + ROUND, as a float in 0..=3.
    let q = a.float(a.or_u(a.and_u(a.bits(n + a.f(ROUND)), 3), TWO_52_BITS)) - a.f(TWO_52);
    let odd = a.not(a.and(a.not(a.eq(q, one)), a.not(a.eq(q, a.f(3.0)))));
    let (s, c) = (a.select(odd, cos, sin), a.select(odd, sin, cos));
    let s = a.select(a.ge(q, a.f(2.0)), -s, s);
    let c = a.select(a.and(a.ge(q, one), a.not(a.gt(q, a.f(2.0)))), -c, c);
    // A signed zero keeps its sign in the sine; beyond the limit, and for an
    // infinite or NaN t, both are NaN.
    let s = a.select(a.eq(t, a.f(0.0)), t, s);
    let inside = a.lt(a.abs(t), a.f(TURNS_LIMIT));
    (
        a.select(inside, s, a.f(f64::NAN)),
        a.select(inside, c, a.f(f64::NAN)),
    )
}

/// The sine and cosine of $2\pi t$, the angle $t$ in turns, for $\lvert t \rvert$
/// below $2^{49}$, where the reduction to the nearest quarter turn is exact;
/// NaN for larger, infinite or NaN $t$. Taking the angle in turns spares the
/// rounding of $2\pi t$ before the reduction, which is where most of the
/// error of `(TAU * t).sin()` comes from.
///
/// The scalar form, with the bits of the slice form, for single values; many
/// values go faster through [`sin_cos_turns_into`].
#[must_use]
#[inline(always)]
pub fn sin_cos_turns(t: f64) -> (f64, f64) {
    sin_cos_turns_core(Scalar, t)
}

/// `(sin[i], cos[i]) = sin_cos_turns(t[i])` for every `i`, eight values at a
/// time.
///
/// # Panics
///
/// When the slices differ in length.
#[inline]
pub fn sin_cos_turns_into(t: &[f64], sin: &mut [f64], cos: &mut [f64]) {
    sin_cos_turns_into_at(crate::level(), t, sin, cos);
}

#[doc(hidden)]
#[inline]
pub fn sin_cos_turns_into_at(level: Level, t: &[f64], sin: &mut [f64], cos: &mut [f64]) {
    assert!(
        sin.len() == t.len() && cos.len() == t.len(),
        "slices of different lengths"
    );
    fearless_simd::dispatch!(level, simd => sin_cos_body(simd, t, sin, cos));
}

#[inline(always)]
fn sin_cos_body<S: Simd>(simd: S, t: &[f64], sin: &mut [f64], cos: &mut [f64]) {
    let (ts, t_rest) = t.as_chunks::<W>();
    let (sins, sin_rest) = sin.as_chunks_mut::<W>();
    let (coss, cos_rest) = cos.as_chunks_mut::<W>();
    for ((v, s), c) in ts.iter().zip(sins).zip(coss) {
        let (sv, cv) = sin_cos_turns_core(Lanes(simd), f64x8::from_slice(simd, v));
        sv.store_slice(s);
        cv.store_slice(c);
    }
    if !t_rest.is_empty() {
        let (sv, cv) = sin_cos_turns_core(Lanes(simd), padded(simd, t_rest));
        for (o, &r) in sin_rest.iter_mut().zip(sv.as_slice()) {
            *o = r;
        }
        for (o, &r) in cos_rest.iter_mut().zip(cv.as_slice()) {
            *o = r;
        }
    }
}

mod dd;
mod pow;

pub use pow::*;
