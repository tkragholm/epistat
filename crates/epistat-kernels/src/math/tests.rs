use super::reference::{self, Dd};
use super::*;
use crate::same_at_every_level;

type Scalar = fn(f64) -> f64;
type Into = fn(Level, &[f64], &mut [f64]);
type InPlace = fn(Level, &mut [f64]);
type Reference = fn(f64) -> (Dd, i32);

struct Function {
    name: &'static str,
    scalar: Scalar,
    into: Into,
    in_place: InPlace,
    reference: Reference,
    /// The C library's function, for the special values.
    libm: Scalar,
}

fn libm_log1p_exp(x: f64) -> f64 {
    if x > 0.0 {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    }
}

fn libm_expit(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

const FUNCTIONS: [Function; 6] = [
    Function {
        name: "exp",
        scalar: exp,
        into: exp_into_at,
        in_place: exp_in_place_at,
        reference: reference::exp,
        libm: f64::exp,
    },
    Function {
        name: "exp_m1",
        scalar: exp_m1,
        into: exp_m1_into_at,
        in_place: exp_m1_in_place_at,
        reference: reference::exp_m1,
        libm: f64::exp_m1,
    },
    Function {
        name: "ln",
        scalar: ln,
        into: ln_into_at,
        in_place: ln_in_place_at,
        reference: reference::ln,
        libm: f64::ln,
    },
    Function {
        name: "ln_1p",
        scalar: ln_1p,
        into: ln_1p_into_at,
        in_place: ln_1p_in_place_at,
        reference: reference::ln_1p,
        libm: f64::ln_1p,
    },
    Function {
        name: "log1p_exp",
        scalar: log1p_exp,
        into: log1p_exp_into_at,
        in_place: log1p_exp_in_place_at,
        reference: reference::log1p_exp,
        libm: libm_log1p_exp,
    },
    Function {
        name: "expit",
        scalar: expit,
        into: expit_into_at,
        in_place: expit_in_place_at,
        reference: reference::expit,
        libm: libm_expit,
    },
];

/// SplitMix64.
struct Bits(u64);

impl Bits {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in `[lo, hi)`.
    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * ((self.next() >> 11) as f64 / 9_007_199_254_740_992.0)
    }

    /// $\pm 2^e$ times a uniform mantissa in $[1, 2)$, $e$ an integer uniform
    /// in `lo..hi`.
    fn log_uniform(&mut self, lo: i32, hi: i32) -> f64 {
        let span = u64::try_from(hi - lo).expect("lo below hi");
        let e = lo + i32::try_from(self.next() % span).expect("below the span");
        let v = reference::ldexp(self.uniform(1.0, 2.0), e);
        if self.next() & 1 == 0 { v } else { -v }
    }

    /// A positive finite `f64` of uniformly random bits: every binade,
    /// subnormals included, equally often.
    fn positive(&mut self) -> f64 {
        f64::from_bits(1 + self.next() % 0x7fef_ffff_ffff_ffff)
    }
}

const SPECIAL: [f64; 22] = [
    0.0,
    -0.0,
    f64::INFINITY,
    f64::NEG_INFINITY,
    f64::NAN,
    -f64::NAN,
    f64::MIN_POSITIVE,
    -f64::MIN_POSITIVE,
    5e-324,
    -5e-324,
    2.225_073_858_507_201e-308,
    f64::MAX,
    f64::MIN,
    1.0,
    -1.0,
    709.782_712_893_384,
    709.782_712_893_384_1,
    -745.133_219_101_941_1,
    -745.133_219_101_941_2,
    -708.396_418_532_264_1,
    1e-300,
    -1e-300,
];

/// Every special value, a spread over each function's range and random
/// values, in an order that puts specials in every lane position.
fn arguments() -> Vec<f64> {
    let mut bits = Bits(0x5eed);
    let mut x: Vec<f64> = SPECIAL.to_vec();
    for i in -800..=800 {
        x.push(f64::from(i));
        x.push(f64::from(i) + 0.5);
        x.push(f64::from(i) * core::f64::consts::LN_2);
    }
    for _ in 0..4_000 {
        x.push(bits.uniform(-760.0, 760.0));
        x.push(bits.log_uniform(-1080, 1024));
        x.push(-1.0 + bits.log_uniform(-60, 0).abs());
        x.push(1.0 + bits.log_uniform(-60, 0));
    }
    for &s in &SPECIAL {
        for at in 0..5 {
            x.insert((x.len() / 7) * at + at, s);
        }
    }
    x
}

#[test]
fn every_level_the_scalar_form_and_both_slice_forms_give_the_same_bits() {
    let x = arguments();
    for function in &FUNCTIONS {
        for n in [0, 1, 3, 4, 5, 7, 8, 9, 63, x.len()] {
            let x = &x[..n];
            let want: Vec<u64> = x.iter().map(|&v| (function.scalar)(v).to_bits()).collect();
            let into = same_at_every_level(|level| {
                let mut out = vec![0.0; n];
                (function.into)(level, x, &mut out);
                out.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            });
            let in_place = same_at_every_level(|level| {
                let mut values = x.to_vec();
                (function.in_place)(level, &mut values);
                values.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            });
            assert_eq!(into, want, "{} into, n = {n}", function.name);
            assert_eq!(in_place, want, "{} in place, n = {n}", function.name);
        }
    }
}

#[test]
fn the_special_values_are_those_of_the_c_library() {
    for function in &FUNCTIONS {
        let mut checked = SPECIAL.to_vec();
        checked.extend([
            -2.0, -1.5, -0.5, 0.5, 2.0, 1e10, -1e10, 800.0, -800.0, 40.0, -40.0,
        ]);
        for &x in &checked {
            let got = (function.scalar)(x);
            let want = (function.libm)(x);
            let agree = if want.is_nan() {
                got.is_nan()
            } else if want == 0.0 || want.is_infinite() {
                got.to_bits() == want.to_bits()
            } else {
                // A finite value: checked by the accuracy test; here only that
                // it is finite and of the same sign.
                got.is_finite() && got.signum() == want.signum()
            };
            assert!(
                agree,
                "{}({x:e}) = {got:e}, C library {want:e}",
                function.name
            );
        }
    }
    assert_eq!(exp(f64::NEG_INFINITY).to_bits(), 0);
    assert_eq!(exp_m1(-0.0).to_bits(), (-0.0_f64).to_bits());
    assert_eq!(ln_1p(-0.0).to_bits(), (-0.0_f64).to_bits());
    assert_eq!(ln(1.0).to_bits(), 0);
    assert_eq!(exp(0.0), 1.0);
    assert_eq!(exp_m1(f64::NEG_INFINITY), -1.0);
    assert_eq!(expit(0.0), 0.5);
    assert_eq!(log1p_exp(0.0), core::f64::consts::LN_2);
    assert_eq!(exp(-745.133_219_101_941_1), 5e-324);
    assert_eq!(exp(-745.133_219_101_941_2), 0.0);
    assert!(exp(709.782_712_893_384).is_finite());
    assert!(exp(709.782_712_893_384_1).is_infinite());
}

/// Arguments over the whole range of `name`, `n` of each kind.
fn sweep(name: &str, n: usize, bits: &mut Bits) -> Vec<f64> {
    let mut x = Vec::with_capacity(4 * n);
    for _ in 0..n {
        match name {
            "exp" | "exp_m1" => {
                x.push(bits.uniform(-745.1, 709.7));
                x.push(bits.log_uniform(-1074, 9));
                x.push(bits.uniform(-40.0, 40.0));
            }
            "ln" => {
                x.push(bits.positive());
                x.push(1.0 + bits.log_uniform(-60, -1));
                x.push(bits.uniform(0.0, 4.0));
            }
            "ln_1p" => {
                x.push(bits.positive());
                x.push(bits.log_uniform(-1074, 0));
                x.push(-1.0 + bits.log_uniform(-53, 0).abs());
                x.push(bits.uniform(-1.0, 3.0));
            }
            _ => {
                x.push(bits.uniform(-745.0, 745.0));
                x.push(bits.log_uniform(-1074, 1000));
                x.push(bits.uniform(-40.0, 40.0));
            }
        }
    }
    x.retain(|v| match name {
        "ln" => *v > 0.0,
        "ln_1p" => *v > -1.0,
        _ => true,
    });
    x
}

/// The largest error in ulps of each function over `n` arguments of each
/// kind, with the argument where it occurs.
fn largest_errors(n: usize) -> Vec<(&'static str, f64, f64)> {
    let mut bits = Bits(0xacc0_4a7e);
    FUNCTIONS
        .iter()
        .map(|function| {
            let x = sweep(function.name, n, &mut bits);
            let mut y = vec![0.0; x.len()];
            (function.into)(crate::level(), &x, &mut y);
            let mut worst = (0.0, f64::NAN);
            for (&x, &y) in x.iter().zip(&y) {
                let want = (function.reference)(x);
                if !(reference::ldexp(want.0.hi, want.1)).is_finite() {
                    assert!(y.is_infinite(), "{}({x:e}) = {y:e}", function.name);
                    continue;
                }
                let e = reference::ulps(y, want);
                assert!(!e.is_nan(), "{}({x:e}) = {y:e}", function.name);
                if e > worst.0 {
                    worst = (e, x);
                }
            }
            (function.name, worst.0, worst.1)
        })
        .collect()
}

/// The bounds the module documentation states, which the long run below
/// measures over many more arguments.
const BOUNDS: [(&str, f64); 6] = [
    ("exp", 1.0),
    ("exp_m1", 1.0),
    ("ln", 1.0),
    ("ln_1p", 1.0),
    ("log1p_exp", 2.0),
    ("expit", 2.5),
];

#[test]
fn the_error_against_a_double_double_reference_is_within_the_stated_bounds() {
    for ((name, error, at), (bound_name, bound)) in largest_errors(20_000).into_iter().zip(BOUNDS) {
        assert_eq!(name, bound_name);
        assert!(error <= bound, "{name}: {error} ulp at {at:e}");
    }
}

#[test]
#[ignore = "the long run behind the stated accuracy: cargo test --release -- --ignored --nocapture"]
fn largest_errors_over_many_arguments() {
    for (name, error, at) in largest_errors(2_000_000) {
        println!("{name}: {error:.3} ulp at {at:e}");
    }
}

/// The reference against values whose logarithms and exponentials are known.
#[test]
fn the_reference_is_exact_where_the_answer_is_known() {
    let close = |(m, k): (Dd, i32), want: f64| {
        let v = reference::ldexp(m.hi, k);
        assert!(
            (v - want).abs() <= want.abs() * 1e-16,
            "{v:e} against {want:e}"
        );
    };
    close(reference::ln(core::f64::consts::E), 1.0);
    close(reference::ln(1024.0), 10.0 * core::f64::consts::LN_2);
    close(reference::exp(1.0), core::f64::consts::E);
    close(reference::exp(-1.0), 1.0 / core::f64::consts::E);
    close(reference::exp_m1(1e-20), 1e-20);
    close(reference::ln_1p(1e-20), 1e-20);
    close(reference::expit(0.0), 0.5);
    close(reference::log1p_exp(0.0), core::f64::consts::LN_2);
}

/// Turns over the range of `sin_cos_turns`, with specials in every lane.
fn turns() -> Vec<f64> {
    let mut bits = Bits(0x7a11);
    let mut t: Vec<f64> = vec![
        0.0,
        -0.0,
        0.125,
        0.25,
        0.5,
        0.75,
        1.0,
        -0.25,
        1e-300,
        5e-324,
        -5e-324,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        562_949_953_421_311.75,
        562_949_953_421_312.0,
        -562_949_953_421_312.0,
        1e300,
    ];
    for i in 0..=64 {
        t.push(f64::from(i) / 64.0);
    }
    for _ in 0..4_000 {
        t.push(bits.uniform(0.0, 1.0));
        t.push(bits.uniform(-3.0, 3.0));
        t.push(bits.log_uniform(-1074, 50));
    }
    t
}

#[test]
fn every_level_and_the_scalar_form_give_the_same_bits_for_sine_and_cosine() {
    let t = turns();
    for n in [0, 1, 3, 7, 8, 9, 63, t.len()] {
        let t = &t[..n];
        let want: Vec<(u64, u64)> = t
            .iter()
            .map(|&v| {
                let (s, c) = sin_cos_turns(v);
                (s.to_bits(), c.to_bits())
            })
            .collect();
        let got = same_at_every_level(|level| {
            let (mut s, mut c) = (vec![0.0; n], vec![0.0; n]);
            sin_cos_turns_into_at(level, t, &mut s, &mut c);
            s.iter()
                .zip(&c)
                .map(|(s, c)| (s.to_bits(), c.to_bits()))
                .collect::<Vec<_>>()
        });
        assert_eq!(got, want, "n = {n}");
    }
}

#[test]
fn the_sine_and_cosine_of_the_quarter_turns_and_of_what_is_out_of_range() {
    let bits = |t: f64| {
        let (s, c) = sin_cos_turns(t);
        (s.to_bits(), c.to_bits())
    };
    let pair = |s: f64, c: f64| (s.to_bits(), c.to_bits());
    assert_eq!(bits(0.0), pair(0.0, 1.0));
    assert_eq!(bits(-0.0), pair(-0.0, 1.0));
    assert_eq!(bits(0.25), pair(1.0, -0.0));
    assert_eq!(bits(0.5), pair(-0.0, -1.0));
    assert_eq!(bits(0.75), pair(-1.0, 0.0));
    assert_eq!(bits(-0.25), pair(-1.0, 0.0));
    assert_eq!(sin_cos_turns(5e-324).0, 5e-324 * core::f64::consts::TAU);
    for t in [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        562_949_953_421_312.0,
        1e300,
    ] {
        let (s, c) = sin_cos_turns(t);
        assert!(s.is_nan() && c.is_nan(), "{t:e}");
    }
    let (s, c) = sin_cos_turns(562_949_953_421_311.75);
    assert_eq!((s, c), (-1.0, 0.0));
}

/// The largest errors in ulps of the sine and of the cosine over `n`
/// arguments of each kind.
fn largest_turn_errors(n: usize) -> [(f64, f64); 2] {
    let mut bits = Bits(0x51c0);
    let mut t = Vec::with_capacity(3 * n);
    for _ in 0..n {
        t.push(bits.uniform(0.0, 1.0));
        t.push(bits.uniform(-1e6, 1e6));
        t.push(bits.log_uniform(-1000, 0));
    }
    let (mut s, mut c) = (vec![0.0; t.len()], vec![0.0; t.len()]);
    sin_cos_turns_into(&t, &mut s, &mut c);
    let mut worst = [(0.0, f64::NAN); 2];
    for ((&t, &s), &c) in t.iter().zip(&s).zip(&c) {
        let (want_s, want_c) = reference::sin_cos_turns(t);
        for (slot, (y, want)) in [(s, want_s), (c, want_c)].into_iter().enumerate() {
            let e = reference::ulps(y, want);
            assert!(!e.is_nan(), "sin_cos_turns({t:e}) = {y:e}");
            if e > worst[slot].0 {
                worst[slot] = (e, t);
            }
        }
    }
    worst
}

#[test]
fn the_sine_and_cosine_are_within_the_stated_bounds() {
    let [(sin, at_sin), (cos, at_cos)] = largest_turn_errors(20_000);
    assert!(sin <= TURN_BOUNDS.0, "sine: {sin} ulp at {at_sin:e}");
    assert!(cos <= TURN_BOUNDS.1, "cosine: {cos} ulp at {at_cos:e}");
}

/// The bounds of the sine and the cosine the module documentation states.
const TURN_BOUNDS: (f64, f64) = (1.0, 1.0);

#[test]
#[ignore = "the long run behind the stated accuracy: cargo test --release -- --ignored --nocapture"]
fn largest_sine_and_cosine_errors_over_many_arguments() {
    let [(sin, at_sin), (cos, at_cos)] = largest_turn_errors(2_000_000);
    println!("sin: {sin:.3} ulp at {at_sin:e}\ncos: {cos:.3} ulp at {at_cos:e}");
}
