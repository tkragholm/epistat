//! Double-double steps: sums and products with their rounding errors, which
//! carry about 106 bits through the reductions of the functions that need
//! more than an `f64` holds.

use super::{Arith, SPLIT};

/// $s + e = a + b$ exactly, with $s = \operatorname{fl}(a + b)$: Knuth's
/// two-sum, for any $a$ and $b$ whose sum does not overflow.
#[inline(always)]
pub(super) fn two_sum<A: Arith>(_: A, a: A::F, b: A::F) -> (A::F, A::F) {
    let s = a + b;
    let bb = s - a;
    (s, (a - (s - bb)) + (b - bb))
}

/// [`two_sum`] in three operations for $\lvert a \rvert \ge \lvert b \rvert$
/// or $a = 0$: Dekker's fast two-sum.
#[inline(always)]
pub(super) fn fast_two_sum<A: Arith>(_: A, a: A::F, b: A::F) -> (A::F, A::F) {
    let s = a + b;
    (s, b - (s - a))
}

/// $p + e = x y$ exactly, with $p = \operatorname{fl}(x y)$: Dekker's
/// product of the halves that Veltkamp's constant splits each factor into,
/// for factors below $2^{995}$ in magnitude and a product whose error is not
/// subnormal.
#[inline(always)]
pub(super) fn two_prod<A: Arith>(a: A, x: A::F, y: A::F) -> (A::F, A::F) {
    let p = x * y;
    let (xh, xl) = split(a, x);
    let (yh, yl) = split(a, y);
    (p, (((xh * yh - p) + xh * yl) + xl * yh) + xl * yl)
}

/// $x = h + l$ with $h$ the leading 26 bits of $x$.
#[inline(always)]
fn split<A: Arith>(a: A, x: A::F) -> (A::F, A::F) {
    let t = x * a.f(SPLIT);
    let h = t - (t - x);
    (h, x - h)
}
