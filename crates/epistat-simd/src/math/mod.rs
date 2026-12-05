//! `exp`, `ln`, `ln_1p`, `exp_m1`, `log1p_exp` and `expit` with the same bits
//! on every CPU, over a slice eight values at a time or one value at a time.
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
//! `exp(x)`: `k = round(x / ln 2)` and `r = (x - k ln2_hi) - k ln2_lo`, with
//! `ln 2` split as in fdlibm so that `k ln2_hi` is exact, which leaves
//! `|r| <= ln 2 / 2`; the rounding error `c` of the subtraction is kept.
//! Then `exp(r) - 1 = r + q` with `q = r^2 P(r) + c (1 + r)`, `P` the Taylor
//! polynomial `1/2! + r/3! + ... + r^11/13!` by Estrin's scheme, and
//! `exp(x) = 2^k (1 + r + q)`, where `1 + r` is formed with its rounding
//! error, which is added to `q` before the last addition. The power of two is
//! applied as two factors `2^k1 2^k2` with `k1 + k2 = k`, so that results
//! near overflow and the subnormal results below `exp(-708)` are formed
//! without a separate path.
//!
//! `exp_m1(x)` from the same `k`, `r` and `q`: `r + q` when `k = 0`,
//! `2^k ((1 - 2^-k) + r + q)` when `k > 0` (again with the rounding error of
//! the first sum, and with `2^-k` moved into `q` from `k = 54` on, where
//! `1 - 2^-k` is not an `f64`), `2^k (r + q) + (2^k - 1)` when `-53 <= k < 0`, and
//! `2^k (1 + r + q) - 1` below, the forms of fdlibm's `expm1` that keep the
//! rounding of the subtraction of 1 small.
//!
//! `ln(x)` is fdlibm's `log`: `x = 2^k m` with `m` in `[sqrt(2)/2, sqrt(2))`,
//! `f = m - 1`, `s = f / (2 + f)`, and
//! `ln x = k ln2_hi - ((f^2/2 - (s (f^2/2 + R(s^2)) + k ln2_lo)) - f)`, with
//! fdlibm's seven coefficients of `R`. Subnormal `x` is first scaled by
//! `2^54`.
//!
//! `ln_1p(x)` is fdlibm's `log1p`: the same polynomial at `u = 1 + x`, with
//! `f = x` itself when `u` lies in `[sqrt(2)/2, sqrt(2))`, and otherwise the
//! rounding error of `1 + x`, divided by `u`, added to the small term.
//!
//! `log1p_exp(x) = ln(1 + exp(x))` is `ln_1p(exp(x))` for `x <= 0` and
//! `x + ln_1p(exp(-x))` above, and `expit(x)` is `1 / (1 + exp(-x))` for
//! `x >= 0` and `exp(x) / (1 + exp(x))` below, the forms of
//! `epistat_stats::logistic`, so that the exponential never overflows.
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
//! depending on the function and the range.
//!
//! The special values are those of the C library: `exp` is `inf` above
//! about 709.78 and 0 below about -745.13, `ln` of 0 is `-inf` and of a
//! negative value NaN, `ln_1p(-1)` is `-inf`, the infinities map as the
//! limits do, signed zeros are kept where the C library keeps them
//! (`exp_m1(-0.0)` and `ln_1p(-0.0)` are `-0.0`), and NaN gives NaN.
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

#[cfg(test)]
mod reference;
#[cfg(test)]
mod tests;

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
    fn not(self, a: Self::M) -> Self::M;
    /// `a` where `m` holds, else `b`.
    fn select(self, m: Self::M, a: Self::F, b: Self::F) -> Self::F;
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
    fn not(self, a: bool) -> bool {
        !a
    }
    #[inline(always)]
    fn select(self, m: bool, a: f64, b: f64) -> f64 {
        if m { a } else { b }
    }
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
    fn not(self, a: mask64x8<S>) -> mask64x8<S> {
        !a
    }
    #[inline(always)]
    fn select(self, m: mask64x8<S>, a: f64x8<S>, b: f64x8<S>) -> f64x8<S> {
        m.select(a, b)
    }
}

/// The lanes of a vector.
const W: usize = 8;

const LOG2_E: f64 = core::f64::consts::LOG2_E;
/// The high part of `ln 2` in fdlibm, with 32 significant bits, so that
/// `k LN2_HI` is exact for every `k` used here.
const LN2_HI: f64 = f64::from_bits(0x3fe6_2e42_fee0_0000);
/// `ln 2 - LN2_HI`.
const LN2_LO: f64 = f64::from_bits(0x3dea_39ef_3579_3c76);
/// `1.5 * 2^52`: `(v + ROUND) - ROUND` is `v` rounded to the nearest integer,
/// ties to even, for `|v| < 2^51`.
const ROUND: f64 = 6_755_399_441_055_744.0;
/// `2^52`.
const TWO_52: f64 = 4_503_599_627_370_496.0;
/// The arguments of `exp` are clamped to `[EXP_LO, EXP_HI]`, beyond which
/// the result is 0 or infinite.
const EXP_LO: f64 = -746.0;
const EXP_HI: f64 = 710.0;

/// `1/n!` for `n` from 2 to 13.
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

/// fdlibm's `Lg1` to `Lg7`.
const LG: [f64; 7] = [
    f64::from_bits(0x3fe5_5555_5555_5593),
    f64::from_bits(0x3fd9_9999_9997_fa04),
    f64::from_bits(0x3fd2_4924_9422_9359),
    f64::from_bits(0x3fcc_71c5_1d8e_78af),
    f64::from_bits(0x3fc7_4664_96cb_03de),
    f64::from_bits(0x3fc3_9a09_d078_c69f),
    f64::from_bits(0x3fc2_f112_df3e_5244),
];

/// Added to the bits of a positive `x` so that the exponent field carries
/// once the mantissa reaches `sqrt(2)`: `0x3ff0_0000 - 0x3fe6_a09e` in the
/// high word, fdlibm's `0x95f64` shifted.
const SQRT2_CARRY: u64 = 0x0009_5f62_0000_0000;
/// The high word of `sqrt(2)/2`, added back to the mantissa bits.
const SQRT2_HALF_BITS: u64 = 0x3fe6_a09e_0000_0000;
const MANTISSA: u64 = 0x000f_ffff_ffff_ffff;
/// The bits of `2^52`, under which a small non-negative integer `i` in the
/// mantissa field gives the value `2^52 + i`.
const TWO_52_BITS: u64 = 0x4330_0000_0000_0000;

/// `2^k` for an integer `k` in `[-1022, 1023]`, held as an `f64`.
#[inline(always)]
fn pow2<A: Arith>(a: A, k: A::F) -> A::F {
    // The bits of 2^52 + (k + 1023) shifted left by 52 drop the exponent of
    // 2^52 and leave k + 1023 in the exponent field.
    a.float(a.shl(a.bits(k + a.f(TWO_52 + 1023.0)), 52))
}

/// `v 2^k` for an integer `k` in `[-1077, 1025]`, rounded once: `v` is
/// multiplied by `2^k1`, exactly, and then by `2^k2`, with `k1 + k2 = k` and
/// both factors normal.
#[inline(always)]
fn scale<A: Arith>(a: A, v: A::F, k: A::F) -> A::F {
    let k1 = (k * a.f(0.5) + a.f(ROUND)) - a.f(ROUND);
    let k2 = k - k1;
    (v * pow2(a, k1)) * pow2(a, k2)
}

/// `k`, `r` and `q` with `x = k ln 2 + r` and `exp(r) - 1 = r + q`, `x`
/// clamped to `[EXP_LO, EXP_HI]`; NaN stays NaN. `q` carries the rounding
/// error of `r` to first order, as `c (1 + r)`.
#[inline(always)]
fn exp_parts<A: Arith>(a: A, x: A::F) -> (A::F, A::F, A::F) {
    let x = a.select(a.lt(x, a.f(EXP_LO)), a.f(EXP_LO), x);
    let x = a.select(a.gt(x, a.f(EXP_HI)), a.f(EXP_HI), x);
    let k = (x * a.f(LOG2_E) + a.f(ROUND)) - a.f(ROUND);
    let hi = x - k * a.f(LN2_HI);
    let lo = k * a.f(LN2_LO);
    let r = hi - lo;
    let c = (hi - r) - lo;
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
    (k, r, r2 * p + c * (a.f(1.0) + r))
}

/// `h + r + q` with one rounding of the larger part: `h + r` is split into
/// its rounded sum and the error of that sum, exact when `|h| >= |r|` or
/// `h = 0`, and the error is added to `q` first.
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

/// The exponent `k` and `f = m - 1` of a positive normal `u = 2^k m`, `m` in
/// `[sqrt(2)/2, sqrt(2))`.
#[inline(always)]
fn reduce<A: Arith>(a: A, u: A::F) -> (A::F, A::F) {
    let bits = a.add_u(a.bits(u), SQRT2_CARRY);
    let biased = a.shr(bits, 52);
    let k = a.float(a.or_u(biased, TWO_52_BITS)) - a.f(TWO_52 + 1023.0);
    let m = a.float(a.add_u(a.and_u(bits, MANTISSA), SQRT2_HALF_BITS));
    (k, m - a.f(1.0))
}

/// `k ln2_hi - ((f^2/2 - (s (f^2/2 + R) + lo)) - f)`, `lo` being `k ln2_lo`
/// plus any correction.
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

/// `ln(1 + x)` for `x` that is not NaN, above -1 and finite.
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

function!(
    exp_core,
    /// `e^x`.
    exp,
    exp_into,
    exp_into_at,
    exp_in_place,
    exp_in_place_at
);
function!(
    exp_m1_core,
    /// `e^x - 1`, accurate for small `x`.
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
    /// `ln(1 + x)`, accurate for small `x`.
    ln_1p,
    ln_1p_into,
    ln_1p_into_at,
    ln_1p_in_place,
    ln_1p_in_place_at
);
function!(
    log1p_exp_core,
    /// `ln(1 + e^x)`, the softplus, without overflow for large `x` and
    /// keeping `e^x` for very negative `x`.
    log1p_exp,
    log1p_exp_into,
    log1p_exp_into_at,
    log1p_exp_in_place,
    log1p_exp_in_place_at
);
function!(
    expit_core,
    /// The logistic function `1 / (1 + e^-x)`, with the exponential of a
    /// non-positive argument, so that it neither overflows nor loses the small
    /// tail.
    expit,
    expit_into,
    expit_into_at,
    expit_in_place,
    expit_in_place_at
);
