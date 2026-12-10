//! A double-double reference for the accuracy tests: each function to about
//! 100 bits, returned as $m \cdot 2^k$ with $m$ a double-double, so that
//! results near overflow and in the subnormal range are compared in their own
//! ulps.

#[derive(Clone, Copy, Debug)]
pub struct Dd {
    pub hi: f64,
    pub lo: f64,
}

const LN2: Dd = Dd {
    hi: f64::from_bits(0x3fe6_2e42_fefa_39ef),
    lo: f64::from_bits(0x3c7a_bc9e_3b39_803f),
};

fn two_sum(a: f64, b: f64) -> Dd {
    let s = a + b;
    let bb = s - a;
    Dd {
        hi: s,
        lo: (a - (s - bb)) + (b - bb),
    }
}

fn quick_two_sum(a: f64, b: f64) -> Dd {
    let s = a + b;
    Dd {
        hi: s,
        lo: b - (s - a),
    }
}

fn two_prod(a: f64, b: f64) -> Dd {
    let p = a * b;
    Dd {
        hi: p,
        lo: a.mul_add(b, -p),
    }
}

impl Dd {
    pub fn new(v: f64) -> Self {
        Self { hi: v, lo: 0.0 }
    }

    pub fn add(self, o: Self) -> Self {
        let s = two_sum(self.hi, o.hi);
        let t = two_sum(self.lo, o.lo);
        let r = quick_two_sum(s.hi, s.lo + t.hi);
        quick_two_sum(r.hi, r.lo + t.lo)
    }

    pub fn neg(self) -> Self {
        Self {
            hi: -self.hi,
            lo: -self.lo,
        }
    }

    pub fn sub(self, o: Self) -> Self {
        self.add(o.neg())
    }

    pub fn mul(self, o: Self) -> Self {
        let p = two_prod(self.hi, o.hi);
        quick_two_sum(p.hi, p.lo + (self.hi * o.lo + self.lo * o.hi))
    }

    pub fn div(self, o: Self) -> Self {
        let q1 = self.hi / o.hi;
        let r = self.sub(o.mul(Self::new(q1)));
        let q2 = r.hi / o.hi;
        let r = r.sub(o.mul(Self::new(q2)));
        let q3 = r.hi / o.hi;
        quick_two_sum(q1, q2).add(Self::new(q3))
    }

    /// `self` times $2^k$, exact while no part becomes subnormal.
    pub fn ldexp(self, k: i32) -> Self {
        Self {
            hi: ldexp(self.hi, k),
            lo: ldexp(self.lo, k),
        }
    }
}

/// The unbiased exponent of a normal `v`.
fn exponent(v: f64) -> i32 {
    i32::try_from((v.to_bits() >> 52) & 0x7ff).expect("an 11-bit field") - 1023
}

/// $v \cdot 2^k$, in two steps so that $2^k$ itself need not be an `f64`.
pub fn ldexp(v: f64, k: i32) -> f64 {
    let half = k / 2;
    v * 2.0_f64.powi(half) * 2.0_f64.powi(k - half)
}

/// $e^r$ for $\lvert r \rvert$ up to about 0.5, by its Taylor series.
fn exp_small(r: Dd) -> Dd {
    let mut term = Dd::new(1.0);
    let mut sum = Dd::new(1.0);
    for n in 1..40 {
        term = term.mul(r).div(Dd::new(f64::from(n)));
        sum = sum.add(term);
        if term.hi.abs() < 1e-40 {
            break;
        }
    }
    sum
}

/// $e^x = m \cdot 2^k$.
#[expect(
    clippy::cast_possible_truncation,
    reason = "k is an integer below 2,000 in magnitude"
)]
pub fn exp(x: f64) -> (Dd, i32) {
    // Far beyond the range of f64 the result is 0 or infinite either way.
    let x = x.clamp(-1200.0, 1200.0);
    let k = (x / LN2.hi).round();
    let r = Dd::new(x).sub(Dd::new(k).mul(LN2));
    (exp_small(r), k as i32)
}

/// $e^x - 1 = m \cdot 2^k$.
pub fn exp_m1(x: f64) -> (Dd, i32) {
    if x.abs() < 0.5 {
        let mut term = Dd::new(x);
        let mut sum = term;
        for n in 2..60 {
            term = term.mul(Dd::new(x)).div(Dd::new(f64::from(n)));
            sum = sum.add(term);
            if term.hi.abs() < sum.hi.abs() * 1e-40 {
                break;
            }
        }
        return (sum, 0);
    }
    let (m, k) = exp(x);
    if x > 0.0 {
        (m.sub(Dd::new(ldexp(1.0, -k))), k)
    } else {
        (m.ldexp(k).sub(Dd::new(1.0)), 0)
    }
}

/// $\log v$ for a positive finite double-double $v$.
pub fn ln_dd(v: Dd) -> Dd {
    // Bring hi into the normal range and read its exponent.
    let (v, extra) = if v.hi < 1e-290 {
        (v.ldexp(600), -600)
    } else {
        (v, 0)
    };
    let mut k = exponent(v.hi);
    let mut m = v.ldexp(-k);
    if m.hi >= core::f64::consts::SQRT_2 {
        k += 1;
        m = m.ldexp(-1);
    }
    let s = m.sub(Dd::new(1.0)).div(m.add(Dd::new(1.0)));
    let s2 = s.mul(s);
    let mut power = s;
    let mut sum = s;
    for n in (3..200).step_by(2) {
        power = power.mul(s2);
        let term = power.div(Dd::new(f64::from(n)));
        sum = sum.add(term);
        if term.hi.abs() <= sum.hi.abs() * 1e-40 {
            break;
        }
    }
    Dd::new(f64::from(k + extra)).mul(LN2).add(sum.add(sum))
}

pub fn ln(x: f64) -> (Dd, i32) {
    (ln_dd(Dd::new(x)), 0)
}

pub fn ln_1p(x: f64) -> (Dd, i32) {
    if x.abs() < 1e-200 {
        // x - x^2/2, and x^2/2 is far below an ulp: x itself, scaled so that a
        // subnormal x keeps its bits.
        return (Dd::new(ldexp(x, 600)), -600);
    }
    (ln_dd(two_sum(1.0, x)), 0)
}

pub fn log1p_exp(x: f64) -> (Dd, i32) {
    let (m, k) = exp(-x.abs());
    let e = m.ldexp(k);
    let l = ln_dd(Dd::new(1.0).add(e));
    // For very negative x, ln(1 + e) is e to well below an ulp, kept in the
    // scaled form so that a subnormal result keeps its bits.
    if x > 0.0 {
        (Dd::new(x).add(l), 0)
    } else if e.hi < 1e-30 {
        (m, k)
    } else {
        (l, 0)
    }
}

pub fn expit(x: f64) -> (Dd, i32) {
    let (m, k) = exp(-x.abs());
    let e = m.ldexp(k);
    let d = Dd::new(1.0).add(e);
    if x >= 0.0 {
        (Dd::new(1.0).div(d), 0)
    } else if e.hi < 1e-290 {
        // e itself, in the scaled form so that its subnormal result is kept.
        (m.div(d), k)
    } else {
        (e.div(d), 0)
    }
}

/// The error of $y$ against the reference $m \cdot 2^k$, in ulps of the
/// reference, with the ulp of the subnormal range below $2^{-1022}$.
pub fn ulps(y: f64, (m, k): (Dd, i32)) -> f64 {
    if m.hi == 0.0 {
        return if y == 0.0 { 0.0 } else { f64::INFINITY };
    }
    let scaled = Dd::new(ldexp(y, -k)).sub(m);
    let exponent = exponent(m.hi);
    let ulp_exponent = (exponent + k - 52).max(-1074) - k;
    (scaled.hi + scaled.lo).abs() / ldexp(1.0, ulp_exponent)
}

const TAU: Dd = Dd {
    hi: f64::from_bits(0x4019_21fb_5444_2d18),
    lo: f64::from_bits(0x3cb1_a626_3314_5c07),
};

/// $(\sin 2\pi t, \cos 2\pi t)$ for $\lvert t \rvert$ below $2^{50}$.
pub fn sin_cos_turns(t: f64) -> ((Dd, i32), (Dd, i32)) {
    let n = (4.0 * t).round();
    let r = t - n / 4.0;
    let x = Dd::new(r).mul(TAU);
    let x2 = x.mul(x);
    let (mut sin, mut cos) = (x, Dd::new(1.0));
    let (mut s_term, mut c_term) = (x, Dd::new(1.0));
    for k in 1..30 {
        let k = f64::from(k);
        s_term = s_term.mul(x2).div(Dd::new(-(2.0 * k) * (2.0 * k + 1.0)));
        c_term = c_term.mul(x2).div(Dd::new(-(2.0 * k - 1.0) * (2.0 * k)));
        sin = sin.add(s_term);
        cos = cos.add(c_term);
    }
    let (s, c) = match n.rem_euclid(4.0) {
        0.0 => (sin, cos),
        1.0 => (cos, sin.neg()),
        2.0 => (sin.neg(), cos.neg()),
        _ => (cos.neg(), sin),
    };
    ((s, 0), (c, 0))
}
