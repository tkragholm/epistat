//! Polynomials with positive coefficients in extended-range arithmetic: each
//! coefficient a mantissa in $[1, 2)$ with an integer exponent of its own,
//! $m 2^e$, so that neither the far tails of a distribution underflow nor
//! its mode overflows, whatever the number of factors.
//!
//! # Arithmetic
//!
//! A product of two coefficients multiplies the mantissas, one rounding, and
//! adds the exponents. A coefficient of a product of polynomials,
//! $c_k = \sum_i a_i b_{k-i}$, is formed against the largest exponent $E$ of
//! its terms: each term is $(m_a m_b) 2^{e_a + e_b - E}$, the power of two
//! exact, and the terms are summed in the order of $i$. Every term is
//! positive, so with $n$ terms the computed sum is within
//! $\gamma_n = n u / (1 - n u)$ of the sum of the exact products, relative,
//! $u = 2^{-53}$ \[1\]. A term more than a factor $2^{1022}$ below the largest is
//! dropped, which moves the sum by less than $n 2^{-1020}$ of it. The sum is
//! then split into a mantissa and an exponent exactly. Relative errors of
//! the factors add, so a product of factors with relative errors
//! $\delta_a$ and $\delta_b$ has relative error at most
//! $\delta_a + \delta_b + \gamma_n$ to first order.
//!
//! No product is fused with an addition, and the order of every sum is fixed
//! by the indices, so the result has the same bits on every target.
//!
//! # References
//!
//! 1. Higham NJ. Accuracy and Stability of Numerical Algorithms. 2nd ed.
//!    Philadelphia: SIAM; 2002. Chapter 4.

use epistat_kernels::math;

/// The exponent of a zero coefficient: so far below any other that a term
/// with it is dropped, and so far above `i64::MIN` that sums of two do not
/// overflow.
const ZERO: i64 = -(1 << 40);

/// The bits of the fraction of an `f64`.
const FRACTION: u64 = (1 << 52) - 1;

/// $2^d$ for $d \le 0$, and 0 below the smallest normal number: the bits
/// of the power with the exponent field taken down to 0, which is the bit
/// pattern of 0, with no branch.
fn pow2(d: i64) -> f64 {
    #[expect(
        clippy::cast_sign_loss,
        reason = "d + 1023 is between 0 and 1023 once d is taken to at least -1023"
    )]
    f64::from_bits(((d.max(-1023) + 1023) as u64) << 52)
}

/// $v 2^e$ as a mantissa in $[1, 2)$ and its exponent, for a $v$ that is 0
/// or a normal number; zero as `(0, ZERO)`.
fn split(v: f64, e: i64) -> (f64, i64) {
    if v == 0.0 {
        return (0.0, ZERO);
    }
    let bits = v.to_bits();
    #[expect(clippy::cast_possible_wrap, reason = "an 11-bit exponent field")]
    let exponent = ((bits >> 52) & 0x7ff) as i64 - 1023;
    (
        f64::from_bits((bits & FRACTION) | (1023 << 52)),
        e + exponent,
    )
}

/// A polynomial with coefficients $m_i 2^{e_i}$ on the powers $0, 1, \dots$.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Polynomial {
    /// The mantissa and the exponent of each coefficient.
    c: Vec<(f64, i64)>,
}

impl Polynomial {
    /// The polynomial `1`.
    pub(super) fn one() -> Self {
        Self { c: vec![(1.0, 0)] }
    }

    /// The polynomial with coefficients `exp(ln_coefficients[i])`, `-inf`
    /// for 0. Each is split into its power of two and the rest, so its
    /// relative error is that of `exp` on an argument below $\log 2$ plus the
    /// rounding of $l - e \log 2$, about $(\lvert l \rvert + 2) u$.
    pub(super) fn from_logs(ln_coefficients: &[f64]) -> Self {
        let mut c = Vec::with_capacity(ln_coefficients.len());
        for &l in ln_coefficients {
            if l == f64::NEG_INFINITY {
                c.push((0.0, ZERO));
            } else {
                let power = (l / core::f64::consts::LN_2).floor();
                c.push(split(
                    math::exp(l - power * core::f64::consts::LN_2),
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "a whole number far inside the i64 range for any finite weight"
                    )]
                    {
                        power as i64
                    },
                ));
            }
        }
        Self { c }
    }

    /// The number of coefficients.
    pub(super) fn len(&self) -> usize {
        self.c.len()
    }

    /// `ln` of each coefficient, `-inf` for 0.
    pub(super) fn ln_coefficients(&self) -> Vec<f64> {
        self.c
            .iter()
            .map(|&(m, e)| {
                if m == 0.0 {
                    f64::NEG_INFINITY
                } else {
                    #[expect(clippy::cast_precision_loss, reason = "an exponent far below 2^53")]
                    let e = e as f64;
                    math::ln(m) + e * core::f64::consts::LN_2
                }
            })
            .collect()
    }

    /// The product of `self` and `other`, and the number of terms of its
    /// largest coefficient, `n` in the error bound of the module.
    pub(super) fn times(&self, other: &Self) -> (Self, usize) {
        let (la, lb) = (self.len(), other.len());
        let size = la + lb - 1;
        // The mantissas and exponents apart, `other`'s reversed, so that the
        // terms of a coefficient are read forward in all four.
        let (am, ae): (Vec<f64>, Vec<i64>) = self.c.iter().copied().unzip();
        let (bm, be): (Vec<f64>, Vec<i64>) = other.c.iter().rev().copied().unzip();
        let mut c = Vec::with_capacity(size);
        let mut most = 0;
        for k in 0..size {
            let from = (k + 1).saturating_sub(lb);
            let to = k.min(la - 1) + 1;
            // Term i pairs self's i with other's k - i, which is at
            // lb - 1 - (k - i) in the reversed copy.
            let at = lb - 1 + from - k;
            let n = to - from;
            let (ma, ea) = (&am[from..to], &ae[from..to]);
            let (mb, eb) = (&bm[at..at + n], &be[at..at + n]);
            let top = ea
                .iter()
                .zip(eb)
                .map(|(&x, &y)| x + y)
                .fold(2 * ZERO, i64::max);
            let mut sum = 0.0;
            for (((&xa, &xb), &ya), &yb) in ma.iter().zip(mb).zip(ea).zip(eb) {
                sum += (xa * xb) * pow2(ya + yb - top);
            }
            c.push(split(sum, top));
            most = most.max(n);
        }
        (Self { c }, most)
    }

    /// `self` to the power `k` by repeated squaring, and the sum of the
    /// numbers of terms of the products taken, the $\sum n$ of their error bounds.
    pub(super) fn power(&self, mut k: u64) -> (Self, usize) {
        let mut result = Self::one();
        let mut base = self.clone();
        let mut terms = 0;
        loop {
            if k & 1 == 1 {
                let (product, n) = result.times(&base);
                result = product;
                terms += n;
            }
            k >>= 1;
            if k == 0 {
                return (result, terms);
            }
            let (square, n) = base.times(&base);
            base = square;
            terms += n;
        }
    }

    /// $(w_0 + w_1 x^g)^k$ for coefficients $w_0$ and $w_1$ of `self`'s first
    /// and last powers, $g$ = `len - 1`, whose other coefficients are 0:
    /// $\binom{k}{j} w_0^{k - j} w_1^j$ at power $j g$, by the ratio of each
    /// coefficient to the one before, $\frac{k - j}{j + 1} \cdot \frac{w_1}{w_0}$,
    /// from $w_0^k$. Coefficient $j$ has relative error at most
    /// $(3 j + 2 \lceil \log_2 k \rceil + 2) u$ beyond those of $w_0$ and $w_1$.
    pub(super) fn binomial_power(&self, k: u64) -> Self {
        let g = self.len() - 1;
        let (w0, w1) = (self.c[0], self.c[g]);
        let ratio = split(w1.0 / w0.0, w1.1 - w0.1);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "k is a count of strata, far below the usize range"
        )]
        let size = k as usize * g + 1;
        let mut c = vec![(0.0, ZERO); size];
        let (mut cm, mut ce) = scalar_power(w0, k);
        for j in 0..=k {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "j is at most k, a count of strata"
            )]
            let at = j as usize * g;
            c[at] = (cm, ce);
            if j < k {
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "counts of strata, far below 2^53"
                )]
                let factor = (k - j) as f64 / (j + 1) as f64;
                let (fm, fe) = split(factor, 0);
                let (pm, pe) = split(cm * fm, ce + fe);
                (cm, ce) = split(pm * ratio.0, pe + ratio.1);
            }
        }
        Self { c }
    }
}

/// $(m 2^e)^k$ by repeated squaring, $2 \lceil \log_2 k \rceil$ roundings at most.
fn scalar_power((m, e): (f64, i64), mut k: u64) -> (f64, i64) {
    let (mut rm, mut re) = (1.0, 0);
    let (mut bm, mut be) = (m, e);
    while k > 0 {
        if k & 1 == 1 {
            (rm, re) = split(rm * bm, re + be);
        }
        k >>= 1;
        if k > 0 {
            (bm, be) = split(bm * bm, 2 * be);
        }
    }
    (rm, re)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn values(p: &Polynomial) -> Vec<f64> {
        p.ln_coefficients().iter().map(|&l| math::exp(l)).collect()
    }

    #[test]
    fn products_and_powers_of_small_polynomials() {
        let p = Polynomial::from_logs(&[0.0, math::ln(3f64), f64::NEG_INFINITY, math::ln(2f64)]);
        let (q, n) = p.times(&p);
        assert_eq!(n, 4);
        let want = [1.0, 6.0, 9.0, 4.0, 12.0, 0.0, 4.0];
        for (got, want) in values(&q).iter().zip(want) {
            assert!((got - want).abs() <= 1e-14 * want, "{got} {want}");
        }
        let (cube, _) = p.power(3);
        let (again, _) = q.times(&p);
        for (a, b) in values(&cube).iter().zip(values(&again)) {
            assert!((a - b).abs() <= 1e-14 * b);
        }
        // (2 + 3 x)^5 by its binomial expansion and by squaring.
        let two = Polynomial::from_logs(&[math::ln(2f64), math::ln(3f64)]);
        let (squared, _) = two.power(5);
        let expanded = two.binomial_power(5);
        for (a, b) in values(&expanded).iter().zip(values(&squared)) {
            assert!((a - b).abs() <= 1e-14 * b);
        }
        assert!((values(&expanded)[2] - 10.0 * 8.0 * 9.0).abs() < 1e-11);
    }

    #[test]
    fn coefficients_far_beyond_the_range_of_a_double_keep_their_precision() {
        // (1 + 1e-300 x)^10 has coefficients C(10, j) 1e-300j, down to
        // 1e-3000, and (1e300 + x)^10 up to 1e3000.
        let small = Polynomial::from_logs(&[0.0, -300.0 * math::ln(10f64)]).binomial_power(10);
        let ln = small.ln_coefficients();
        let choose = [
            1.0, 10.0, 45.0, 120.0, 210.0, 252.0, 210.0, 120.0, 45.0, 10.0, 1.0,
        ];
        for (j, (&l, c)) in ln.iter().zip(choose).enumerate() {
            #[expect(clippy::cast_precision_loss, reason = "a small index")]
            let want = math::ln(c) - 300.0 * j as f64 * math::ln(10f64);
            assert!(
                (l - want).abs() <= 1e-12 * want.abs().max(1.0),
                "{j} {l} {want}"
            );
        }
        let (squared, _) = Polynomial::from_logs(&[0.0, -300.0 * math::ln(10f64)]).power(10);
        for (a, b) in squared.ln_coefficients().iter().zip(&ln) {
            assert!((a - b).abs() <= 1e-12 * b.abs().max(1.0));
        }
    }
}
