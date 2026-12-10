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

pub fn two_sum(a: f64, b: f64) -> Dd {
    let s = a + b;
    let bb = s - a;
    Dd {
        hi: s,
        lo: (a - (s - bb)) + (b - bb),
    }
}

pub fn quick_two_sum(a: f64, b: f64) -> Dd {
    let s = a + b;
    Dd {
        hi: s,
        lo: b - (s - a),
    }
}

pub fn two_prod(a: f64, b: f64) -> Dd {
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

/// $2^k$ for a normal power, $-1022 \le k \le 1023$, built from its bits.
fn pow2(k: i32) -> f64 {
    assert!((-1022..=1023).contains(&k), "2^{k} is not a normal f64");
    f64::from_bits(u64::try_from(k + 1023).expect("a biased exponent") << 52)
}

/// $v \cdot 2^k$, in two steps so that $2^k$ itself need not be an `f64`.
pub fn ldexp(v: f64, k: i32) -> f64 {
    let half = k / 2;
    v * pow2(half) * pow2(k - half)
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

/// $(\sin x, \cos x)$ for $\lvert x \rvert$ up to about 1, by their Taylor
/// series.
fn sin_cos_dd(x: Dd) -> (Dd, Dd) {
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
    (sin, cos)
}

/// The sine and cosine of $n \pi/2 + \theta$ from those of $\theta$.
fn quadrant(n: i64, (sin, cos): (Dd, Dd)) -> (Dd, Dd) {
    match n.rem_euclid(4) {
        0 => (sin, cos),
        1 => (cos, sin.neg()),
        2 => (sin.neg(), cos.neg()),
        _ => (cos.neg(), sin),
    }
}

/// $(\sin 2\pi t, \cos 2\pi t)$ for $\lvert t \rvert$ below $2^{50}$.
#[expect(
    clippy::cast_possible_truncation,
    reason = "n is an integer below 2^52 in magnitude"
)]
pub fn sin_cos_turns(t: f64) -> ((Dd, i32), (Dd, i32)) {
    let n = (4.0 * t).round();
    let r = t - n / 4.0;
    let (s, c) = quadrant(n as i64, sin_cos_dd(Dd::new(r).mul(TAU)));
    ((s, 0), (c, 0))
}

/// $2/\pi$ in chunks of 53 bits, $2/\pi = \sum_j M_j 2^{-53 (j + 1)}$.
const TWO_OVER_PI_CHUNKS: [u64; 28] = [
    0x14_5f30_6dc9_c882,
    0x14_a7f0_9d5f_47d4,
    0x1a_6ee0_6db1_4acc,
    0x13_c439_041f_e516,
    0x7_57bd_778a_c36e,
    0x9_1b8e_9093_74b8,
    0x3249_7750_4e8c,
    0x12_1cfe_1deb_1cb1,
    0x5_34e7_dd10_46be,
    0x14_baed_1213_a671,
    0x18_135a_2fbf_209c,
    0x19_1d63_9835_339f,
    0x9_3908_bf17_7bf2,
    0xa_0ec7_fe25_fff7,
    0x10_2cc0_7f79_788c,
    0xb_5a0a_6d1f_6d36,
    0xf_d9e4_f961_36e9,
    0x1d_18fd_9a79_7fa8,
    0x16_ba93_dd63_f5f2,
    0x1f_17b3_d073_9f78,
    0x14_a525_d4d7_f6bf,
    0xc_47e3_5742_1580,
    0x19_8237_e3db_5d5f,
    0x10_cfbc_209a_f436,
    0x3_b53c_722c_2bdc,
    0x18_6c21_9666_157c,
    0xa_5034_2046_ffec,
    0x8_04d7_3273_1060,
];

/// $\pi/2$ to about 107 bits.
const PIO2: Dd = Dd {
    hi: f64::from_bits(0x3ff9_21fb_5444_2d18),
    lo: f64::from_bits(0x3c91_a626_3314_5c07),
};

/// The fixed point of the reduction: 400 bits after the binary point and two
/// before it, in seven words.
const FRACTION_BITS: i64 = 400;
type Wide = [u64; 7];

/// Adds $t \cdot 2^s$ to `acc`, keeping the bits from $2^0$ to $2^{447}$.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "a shift of known range and the words of a u128"
)]
fn add_shifted(acc: &mut Wide, t: u128, s: i64) {
    if s <= -128 {
        return;
    }
    let (t, s) = if s < 0 { (t >> -s, 0) } else { (t, s) };
    let (limb, off) = ((s / 64) as usize, (s % 64) as u32);
    let (w0, w1) = (t as u64, (t >> 64) as u64);
    let words = if off == 0 {
        [w0, w1, 0]
    } else {
        [
            w0 << off,
            (w1 << off) | (w0 >> (64 - off)),
            w1 >> (64 - off),
        ]
    };
    let mut carry = 0u64;
    for (i, &w) in words.iter().enumerate() {
        if limb + i >= acc.len() {
            return;
        }
        let (v, c1) = acc[limb + i].overflowing_add(w);
        let (v, c2) = v.overflowing_add(carry);
        acc[limb + i] = v;
        carry = u64::from(c1) + u64::from(c2);
    }
    for slot in acc.iter_mut().skip(limb + 3) {
        let (v, c) = slot.overflowing_add(carry);
        *slot = v;
        carry = u64::from(c);
    }
}

/// $x = n \pi/2 + r$ with $\lvert r \rvert \le \pi/4$, by multiplying the
/// integer mantissa of $x$ by every chunk of $2/\pi$ into a fixed point
/// modulo 4.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "integers of known range"
)]
pub fn reduce_pio2(x: f64) -> (i64, Dd) {
    if x.abs() <= 0.78 {
        return (0, Dd::new(x));
    }
    let bits = x.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as i64;
    let m = u128::from(bits & 0x000f_ffff_ffff_ffff | 1 << 52);
    let e = exponent - 1075;
    let mut acc: Wide = [0; 7];
    for (j, &chunk) in TWO_OVER_PI_CHUNKS.iter().enumerate() {
        add_shifted(
            &mut acc,
            m * u128::from(chunk),
            e - 53 * (j as i64 + 1) + FRACTION_BITS,
        );
    }
    // Bits 400 and 401 are the integer part modulo 4.
    acc[6] &= (1 << 18) - 1;
    let mut n = (acc[6] >> 16) as i64;
    acc[6] &= (1 << 16) - 1;
    let upper = acc[6] >> 15 & 1 == 1;
    if upper {
        n += 1;
        // 2^400 - fraction.
        let mut borrow = 0u64;
        for (i, slot) in acc.iter_mut().enumerate() {
            let k: u64 = if i == 6 { 1 << 16 } else { 0 };
            let (v, b1) = k.overflowing_sub(*slot);
            let (v, b2) = v.overflowing_sub(borrow);
            *slot = v;
            borrow = u64::from(b1 || b2);
        }
    }
    let top = acc
        .iter()
        .rposition(|&w| w != 0)
        .expect("a nonzero fraction");
    let lead = 64 * top as i64 + 63 - i64::from(acc[top].leading_zeros());
    // The 127 bits from the leading one down, worth u 2^(lead - 126 - 400).
    let mut u = 0u128;
    for i in 0..127 {
        let p = lead - i;
        let bit = if p < 0 {
            0
        } else {
            (acc[(p / 64) as usize] >> (p % 64)) & 1
        };
        u = (u << 1) | u128::from(bit);
    }
    let hi = u as f64;
    let lo = (u as i128 - hi as u128 as i128) as f64;
    let fraction = quick_two_sum(hi, lo).ldexp((lead - 126 - FRACTION_BITS) as i32);
    let r = fraction.mul(PIO2);
    let (n, r) = if upper { (n, r.neg()) } else { (n, r) };
    if x < 0.0 { (-n, r.neg()) } else { (n, r) }
}

pub fn sin(x: f64) -> (Dd, i32) {
    let (n, r) = reduce_pio2(x);
    (quadrant(n, sin_cos_dd(r)).0, 0)
}

pub fn cos(x: f64) -> (Dd, i32) {
    let (n, r) = reduce_pio2(x);
    (quadrant(n, sin_cos_dd(r)).1, 0)
}

pub fn tan(x: f64) -> (Dd, i32) {
    let (n, r) = reduce_pio2(x);
    let (s, c) = quadrant(n, sin_cos_dd(r));
    (s.div(c), 0)
}

/// $\sqrt{v}$ for a positive double-double, by one Newton step.
pub fn sqrt_dd(v: Dd) -> Dd {
    let s = v.hi.sqrt();
    let r = v.sub(two_prod(s, s));
    Dd::new(s).add(Dd::new(r.hi / (2.0 * s)))
}

/// $\arctan v$ for $0 \le v \le 1$: halved twice by
/// $\arctan v = 2 \arctan\bigl(v/(1 + \sqrt{1 + v^2})\bigr)$, then the
/// Taylor series.
fn atan_unit(v: Dd) -> Dd {
    let one = Dd::new(1.0);
    let mut t = v;
    for _ in 0..2 {
        t = t.div(one.add(sqrt_dd(one.add(t.mul(t)))));
    }
    let t2 = t.mul(t);
    let (mut power, mut sum) = (t, t);
    for n in 1..80 {
        power = power.mul(t2).neg();
        sum = sum.add(power.div(Dd::new(f64::from(2 * n + 1))));
    }
    sum.add(sum).add(sum.add(sum))
}

/// $\arctan v$ for a double-double $v \ge 0$.
fn atan_dd(v: Dd) -> Dd {
    if v.hi <= 1.0 {
        atan_unit(v)
    } else {
        PIO2.sub(atan_unit(Dd::new(1.0).div(v)))
    }
}

/// $\arccos x = 2 \arctan \sqrt{(1 - x)/(1 + x)}$ for $-1 \lt x \le 1$.
pub fn acos(x: f64) -> (Dd, i32) {
    let v = two_sum(1.0, -x).div(two_sum(1.0, x));
    let h = atan_dd(if v.hi == 0.0 { v } else { sqrt_dd(v) });
    (h.add(h), 0)
}

/// The angle of $(x, y)$ for finite $x$ and $y$ whose ratio is normal.
pub fn atan2(y: f64, x: f64) -> (Dd, i32) {
    let r = atan_dd(Dd::new(y.abs()).div(Dd::new(x.abs())));
    let r = if x < 0.0 { PIO2.add(PIO2).sub(r) } else { r };
    (if y < 0.0 { r.neg() } else { r }, 0)
}

pub fn atan(x: f64) -> (Dd, i32) {
    if x.abs() < 1e-150 {
        // x - x^3/3, where x^3/3 is far below an ulp: x, scaled so that a
        // subnormal x keeps its bits.
        return (Dd::new(ldexp(x, 600)), -600);
    }
    let a = x.abs();
    let y = if a <= 1.0 {
        atan_unit(Dd::new(a))
    } else {
        PIO2.sub(atan_unit(Dd::new(1.0).div(Dd::new(a))))
    };
    (if x < 0.0 { y.neg() } else { y }, 0)
}

pub fn asin(x: f64) -> (Dd, i32) {
    if x.abs() < 1e-150 {
        return (Dd::new(ldexp(x, 600)), -600);
    }
    let a = Dd::new(x.abs());
    let one = Dd::new(1.0);
    // 1 - x^2 = (1 - x)(1 + x), each factor exact.
    let d = two_sum(1.0, -x.abs()).mul(two_sum(1.0, x.abs()));
    let c = if d.hi == 0.0 {
        Dd::new(0.0)
    } else {
        sqrt_dd(d)
    };
    // arcsin a = 2 arctan(a/(1 + sqrt(1 - a^2))), whose argument is in [0, 1].
    let h = atan_unit(a.div(one.add(c)));
    let y = h.add(h);
    (if x < 0.0 { y.neg() } else { y }, 0)
}

pub fn log2(x: f64) -> (Dd, i32) {
    (ln_dd(Dd::new(x)).div(ln_dd(Dd::new(2.0))), 0)
}

pub fn log10(x: f64) -> (Dd, i32) {
    (ln_dd(Dd::new(x)).div(ln_dd(Dd::new(10.0))), 0)
}

/// The Taylor series $\sum_n x^{2n + 1}/(2n + 1)!$ and
/// $\sum_n x^{2n}/(2n)!$ of $\sinh$ and $\cosh$, for $\lvert x \rvert \le 1$.
fn sinh_cosh_series(x: f64) -> (Dd, Dd) {
    let x = Dd::new(x);
    let x2 = x.mul(x);
    let (mut s, mut c) = (x, Dd::new(1.0));
    let (mut s_term, mut c_term) = (x, Dd::new(1.0));
    for k in 1..30 {
        let k = f64::from(k);
        s_term = s_term.mul(x2).div(Dd::new((2.0 * k) * (2.0 * k + 1.0)));
        c_term = c_term.mul(x2).div(Dd::new((2.0 * k - 1.0) * (2.0 * k)));
        s = s.add(s_term);
        c = c.add(c_term);
    }
    (s, c)
}

/// $(e^{a} \pm e^{-a})/2 = m 2^k$ for $a \ge 1$.
fn exp_pair(a: f64, sign: f64) -> (Dd, i32) {
    let (m, k) = exp(a);
    let back = if 2 * k > 1000 {
        Dd::new(0.0)
    } else {
        Dd::new(ldexp(1.0, -2 * k)).div(m)
    };
    (m.add(Dd::new(sign).mul(back)), k - 1)
}

pub fn sinh(x: f64) -> (Dd, i32) {
    let (m, k) = if x.abs() <= 1.0 {
        (sinh_cosh_series(x.abs()).0, 0)
    } else {
        exp_pair(x.abs(), -1.0)
    };
    (if x < 0.0 { m.neg() } else { m }, k)
}

pub fn cosh(x: f64) -> (Dd, i32) {
    if x.abs() <= 1.0 {
        (sinh_cosh_series(x).1, 0)
    } else {
        exp_pair(x.abs(), 1.0)
    }
}

pub fn tanh(x: f64) -> (Dd, i32) {
    let a = x.abs();
    let y = if a <= 1.0 {
        let (s, c) = sinh_cosh_series(a);
        s.div(c)
    } else {
        // (1 - e^-2a)/(1 + e^-2a).
        let (m, k) = exp(-2.0 * a);
        let e = if k < -1000 { Dd::new(0.0) } else { m.ldexp(k) };
        Dd::new(1.0).sub(e).div(Dd::new(1.0).add(e))
    };
    (if x < 0.0 { y.neg() } else { y }, 0)
}

pub fn atanh(x: f64) -> (Dd, i32) {
    let a = x.abs();
    let y = if a < 0.5 {
        let t = Dd::new(a);
        let t2 = t.mul(t);
        let (mut power, mut sum) = (t, t);
        for n in 1..60 {
            power = power.mul(t2);
            sum = sum.add(power.div(Dd::new(f64::from(2 * n + 1))));
        }
        sum
    } else {
        let v = two_sum(1.0, a).div(two_sum(1.0, -a));
        ln_dd(v).mul(Dd::new(0.5))
    };
    (if x < 0.0 { y.neg() } else { y }, 0)
}

/// $e^z = m 2^k$ for a double-double $z$.
#[expect(
    clippy::cast_possible_truncation,
    reason = "k is an integer below 2,000 in magnitude"
)]
fn exp_dd(z: Dd) -> (Dd, i32) {
    let k = (z.hi.clamp(-1200.0, 1200.0) / LN2.hi).round();
    let r = z.sub(Dd::new(k).mul(LN2));
    (exp_small(r), k as i32)
}

/// $\lvert x \rvert^y = m 2^k$ for a finite nonzero $x$ and a finite $y$,
/// whose result the caller signs.
pub fn pow(x: f64, y: f64) -> (Dd, i32) {
    let z = ln_dd(Dd::new(x.abs())).mul(Dd::new(y));
    if z.hi > 1000.0 {
        return (Dd::new(f64::INFINITY), 0);
    }
    if z.hi < -1000.0 {
        return (Dd::new(0.0), 0);
    }
    exp_dd(z)
}

/// $\sqrt{x^2 + y^2} = m 2^k$, the arguments scaled by the power of two of
/// the larger.
pub fn hypot(x: f64, y: f64) -> (Dd, i32) {
    let big = x.abs().max(y.abs());
    if big == 0.0 {
        return (Dd::new(0.0), 0);
    }
    // The exponent of the larger, read from its normal multiple when it is
    // subnormal.
    let k = if big < f64::MIN_POSITIVE {
        exponent(big * pow2(52)) - 52
    } else {
        exponent(big)
    };
    let (a, b) = (Dd::new(x.abs()).ldexp(-k), Dd::new(y.abs()).ldexp(-k));
    (sqrt_dd(a.mul(a).add(b.mul(b))), k)
}
