#![expect(
    clippy::disallowed_methods,
    reason = "the tests compare the kernels with the platform's functions on special values and with f64::powi"
)]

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

/// A function of one value from `libm`, `f64`'s own, and the reference.
struct Wrapped {
    name: &'static str,
    ours: Scalar,
    std: Scalar,
    reference: Reference,
}

const WRAPPED: [Wrapped; 13] = [
    Wrapped {
        name: "sin",
        ours: sin,
        std: f64::sin,
        reference: reference::sin,
    },
    Wrapped {
        name: "cos",
        ours: cos,
        std: f64::cos,
        reference: reference::cos,
    },
    Wrapped {
        name: "tan",
        ours: tan,
        std: f64::tan,
        reference: reference::tan,
    },
    Wrapped {
        name: "atan",
        ours: atan,
        std: f64::atan,
        reference: reference::atan,
    },
    Wrapped {
        name: "asin",
        ours: asin,
        std: f64::asin,
        reference: reference::asin,
    },
    Wrapped {
        name: "acos",
        ours: acos,
        std: f64::acos,
        reference: reference::acos,
    },
    Wrapped {
        name: "log2",
        ours: log2,
        std: f64::log2,
        reference: reference::log2,
    },
    Wrapped {
        name: "log10",
        ours: log10,
        std: f64::log10,
        reference: reference::log10,
    },
    Wrapped {
        name: "sinh",
        ours: sinh,
        std: f64::sinh,
        reference: reference::sinh,
    },
    Wrapped {
        name: "cosh",
        ours: cosh,
        std: f64::cosh,
        reference: reference::cosh,
    },
    Wrapped {
        name: "tanh",
        ours: tanh,
        std: f64::tanh,
        reference: reference::tanh,
    },
    Wrapped {
        name: "atanh",
        ours: atanh,
        std: f64::atanh,
        reference: reference::atanh,
    },
    Wrapped {
        name: "exp",
        ours: exp,
        std: f64::exp,
        reference: reference::exp,
    },
];

/// `got` and `want` agree as special values: both NaN, or the same bits
/// where `want` is zero, infinite or $\pm 1$, or else finite with the same
/// sign.
fn same_special(got: f64, want: f64) -> bool {
    if want.is_nan() {
        got.is_nan()
    } else if want == 0.0 || want.is_infinite() || want.abs().to_bits() == 1.0_f64.to_bits() {
        got.to_bits() == want.to_bits()
    } else {
        got.is_finite() && got.signum() == want.signum()
    }
}

#[test]
fn the_wrapped_functions_have_the_special_values_of_std() {
    let mut checked = SPECIAL.to_vec();
    checked.extend([
        -2.0, -1.5, -0.5, 0.5, 2.0, 1e10, -1e10, 800.0, -800.0, 40.0, -40.0, 1e22, 1e300,
    ]);
    for function in &WRAPPED {
        for &x in &checked {
            let (got, want) = ((function.ours)(x), (function.std)(x));
            assert!(
                same_special(got, want),
                "{}({x:e}) = {got:e}, std {want:e}",
                function.name
            );
        }
    }
    let two: [(&str, Scalar2, Scalar2); 3] = [
        ("pow", pow, f64::powf),
        ("hypot", hypot, f64::hypot),
        ("atan2", atan2, f64::atan2),
    ];
    for (name, ours, std) in two {
        for &x in &SPECIAL2 {
            for &y in &SPECIAL2 {
                let (got, want) = (ours(x, y), std(x, y));
                assert!(
                    same_special(got, want),
                    "{name}({x:e}, {y:e}) = {got:e}, std {want:e}"
                );
            }
        }
    }
}

type Scalar2 = fn(f64, f64) -> f64;

/// The special values of both arguments of `pow`, `hypot` and `atan2`.
const SPECIAL2: [f64; 26] = [
    0.0,
    -0.0,
    f64::INFINITY,
    f64::NEG_INFINITY,
    f64::NAN,
    1.0,
    -1.0,
    0.5,
    -0.5,
    2.0,
    -2.0,
    3.0,
    -3.0,
    2.5,
    -2.5,
    f64::MIN_POSITIVE,
    5e-324,
    f64::MAX,
    f64::MIN,
    1e300,
    -1e300,
    1e-300,
    9_007_199_254_740_993.0,
    9_007_199_254_740_992.0,
    -4_503_599_627_370_497.0,
    1.000_000_000_000_000_2,
];

/// Arguments over the range of a wrapped function, `n` of each kind.
fn wrapped_sweep(name: &str, n: usize, bits: &mut Bits) -> Vec<f64> {
    let mut x = Vec::with_capacity(3 * n);
    for _ in 0..n {
        match name {
            "sin" | "cos" | "tan" => {
                x.push(bits.uniform(-10.0, 10.0));
                x.push(bits.log_uniform(-1074, 1024));
                // Close to a multiple of pi/2, where the reduction cancels.
                x.push((bits.next() % 2_000_000) as f64 * core::f64::consts::FRAC_PI_2);
            }
            "asin" | "acos" | "atanh" => {
                x.push(bits.uniform(-1.0, 1.0));
                x.push(1.0 - bits.log_uniform(-53, 0).abs());
                x.push(bits.log_uniform(-1074, 0));
            }
            "log2" | "log10" => {
                x.push(bits.positive());
                x.push(1.0 + bits.log_uniform(-60, -1));
                x.push(bits.uniform(0.0, 4.0));
            }
            "sinh" | "cosh" => {
                x.push(bits.uniform(-711.0, 711.0));
                x.push(bits.log_uniform(-1074, 9));
                x.push(bits.uniform(-2.0, 2.0));
            }
            "tanh" => {
                x.push(bits.uniform(-25.0, 25.0));
                x.push(bits.log_uniform(-1074, 5));
                x.push(bits.uniform(-1.0, 1.0));
            }
            _ => {
                x.push(bits.log_uniform(-1074, 1024));
                x.push(bits.uniform(-4.0, 4.0));
                x.push(bits.uniform(-745.0, 709.0));
            }
        }
    }
    x.retain(|v| match name {
        "log2" | "log10" => *v > 0.0,
        "asin" => v.abs() <= 1.0,
        "acos" | "atanh" => v.abs() < 1.0 && *v > -1.0,
        _ => true,
    });
    x
}

/// The largest error in ulps of each wrapped function over `n` arguments of
/// each kind, with the argument where it occurs.
fn largest_wrapped_errors(n: usize) -> Vec<(&'static str, f64, f64)> {
    let mut bits = Bits(0x11b3);
    WRAPPED
        .iter()
        .map(|function| {
            let mut worst = (0.0, f64::NAN);
            for x in wrapped_sweep(function.name, n, &mut bits) {
                let y = (function.ours)(x);
                let want = (function.reference)(x);
                if !reference::ldexp(want.0.hi, want.1).is_finite() {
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

/// The largest errors in ulps of `pow` (this crate's own), `hypot` and
/// `atan2` over `n`
/// arguments of each kind, with the arguments where they occur.
fn largest_wrapped_errors2(n: usize) -> [(&'static str, f64, f64, f64); 4] {
    let mut bits = Bits(0x90a7);
    let mut worst = [
        ("pow", 0.0, f64::NAN, f64::NAN),
        ("hypot", 0.0, f64::NAN, f64::NAN),
        ("atan2", 0.0, f64::NAN, f64::NAN),
        ("pow, |y| above 2^31", 0.0, f64::NAN, f64::NAN),
    ];
    let mut note = |slot: usize, got: f64, want: (Dd, i32), x: f64, y: f64| {
        if !reference::ldexp(want.0.hi, want.1).is_finite() {
            assert!(
                got.is_infinite(),
                "{}({x:e}, {y:e}) = {got:e}",
                worst[slot].0
            );
            return;
        }
        let e = reference::ulps(got, want);
        assert!(!e.is_nan(), "{}({x:e}, {y:e}) = {got:e}", worst[slot].0);
        if e > worst[slot].1 {
            worst[slot] = (worst[slot].0, e, x, y);
        }
    };
    for _ in 0..n {
        // Any x with a y that keeps |y log x| within the range of f64, x
        // near 1 with a large y, and a negative x with an integer y.
        let a = bits.positive();
        let pairs = [
            (
                a,
                bits.uniform(-1.0, 1.0) * 760.0 / a.ln().abs().max(1e-300),
            ),
            (1.0 + bits.log_uniform(-50, -1), bits.log_uniform(-10, 31)),
            (bits.uniform(0.0, 10.0), bits.uniform(-30.0, 30.0)),
            (-bits.uniform(0.0, 3.0), (bits.next() % 200) as f64 - 100.0),
        ];
        for (x, y) in pairs {
            if x == 0.0 {
                continue;
            }
            let odd = x < 0.0 && y.rem_euclid(2.0).to_bits() == 1.0_f64.to_bits();
            let got = pow(x, y);
            note(0, if odd { -got } else { got }, reference::pow(x, y), x, y);
        }
        // |y| above 2^31 with x close to 1, where a short series for log x,
        // as in fdlibm, loses hundreds of ulps.
        let (x, y) = (1.0 + bits.log_uniform(-60, -20), bits.log_uniform(31, 64));
        note(3, pow(x, y), reference::pow(x, y), x, y);
        let a = bits.log_uniform(-1074, 1024);
        for (x, y) in [
            (bits.log_uniform(-1074, 1024), bits.log_uniform(-1074, 1024)),
            (a, a * bits.uniform(0.5, 2.0)),
        ] {
            note(1, hypot(x, y), reference::hypot(x, y), x, y);
        }
        for (y, x) in [
            (bits.log_uniform(-300, 300), bits.log_uniform(-300, 300)),
            (bits.uniform(-2.0, 2.0), bits.uniform(-2.0, 2.0)),
        ] {
            note(2, atan2(y, x), reference::atan2(y, x), y, x);
        }
    }
    worst
}

/// The bounds in ulps that the module documentation states for the wrapped
/// functions, a little above the largest errors of the long run below.
const WRAPPED_BOUNDS: [(&str, f64); 17] = [
    ("sin", 1.0),
    ("cos", 1.0),
    ("tan", 1.0),
    ("atan", 1.0),
    ("asin", 1.0),
    ("acos", 1.0),
    ("log2", 1.0),
    ("log10", 1.0),
    ("sinh", 2.0),
    ("cosh", 1.5),
    ("tanh", 2.5),
    ("atanh", 2.0),
    ("exp", 1.0),
    ("pow", 1.0),
    ("hypot", 1.1),
    ("atan2", 1.5),
    ("pow, |y| above 2^31", 1.0),
];

fn wrapped_bound(name: &str) -> f64 {
    WRAPPED_BOUNDS
        .iter()
        .find(|(n, _)| *n == name)
        .expect("a bound for every function")
        .1
}

#[test]
fn the_wrapped_functions_are_within_the_stated_bounds() {
    for (name, error, at) in largest_wrapped_errors(100_000) {
        assert!(
            error <= wrapped_bound(name),
            "{name}: {error} ulp at {at:e}"
        );
    }
    for (name, error, x, y) in largest_wrapped_errors2(80_000) {
        assert!(
            error <= wrapped_bound(name),
            "{name}: {error} ulp at ({x:e}, {y:e})"
        );
    }
}

#[test]
#[ignore = "the largest errors of the wrapped functions: cargo test --release -- --ignored --nocapture"]
fn largest_wrapped_errors_over_many_arguments() {
    for (name, error, at) in largest_wrapped_errors(1_000_000) {
        println!("{name}: {error:.3} ulp at {at:e}");
    }
    for (name, error, x, y) in largest_wrapped_errors2(1_000_000) {
        println!("{name}: {error:.3} ulp at ({x:e}, {y:e})");
    }
}

#[test]
fn the_reduction_of_large_angles_is_exact() {
    // The f64 closest to a multiple of pi/2 (Muller, Elementary Functions),
    // and angles far beyond the range of Cody and Waite's reduction. The
    // reference reduces by chunks of 2/pi in integer arithmetic.
    let mut bits = Bits(0x1a29e);
    let mut angles = vec![
        reference::ldexp(6_381_956_970_095_103.0, 797),
        1e22,
        f64::MAX,
    ];
    for _ in 0..20_000 {
        angles.push(bits.log_uniform(20, 1024));
    }
    for &x in &angles {
        for (name, got, want) in [
            ("sin", sin(x), reference::sin(x)),
            ("cos", cos(x), reference::cos(x)),
            ("tan", tan(x), reference::tan(x)),
        ] {
            let e = reference::ulps(got, want);
            assert!(e <= 1.0, "{name}({x:e}) = {got:e}: {e} ulp");
        }
    }
}

#[test]
fn the_logarithms_are_exact_at_the_powers_of_their_base() {
    for k in -1074..1024 {
        let x = if k < -1022 {
            f64::from_bits(1 << (k + 1074))
        } else {
            f64::from_bits(u64::try_from(k + 1023).expect("normal") << 52)
        };
        assert_eq!(log2(x), f64::from(k), "log2 2^{k}");
        assert_eq!(pow(2.0, f64::from(k)), x, "2^{k}");
    }
    let mut p = 1.0;
    for k in 0..=22 {
        assert_eq!(log10(p), f64::from(k), "log10 10^{k}");
        assert_eq!(pow(10.0, f64::from(k)), p, "10^{k}");
        p *= 10.0;
    }
}

#[test]
fn powi_multiplies_in_the_stated_order() {
    let mut bits = Bits(0x9041);
    for _ in 0..2_000 {
        let x = bits.uniform(-3.0, 3.0);
        let mut squares = [x; 7];
        for j in 1..7 {
            squares[j] = squares[j - 1] * squares[j - 1];
        }
        for n in 0..100_i32 {
            let mut want = 1.0;
            for (j, &s) in squares.iter().enumerate() {
                if n >> j & 1 == 1 {
                    want *= s;
                }
            }
            assert_eq!(powi(x, n).to_bits(), want.to_bits(), "{x:e}^{n}");
            assert_eq!(powi(x, -n).to_bits(), (1.0 / want).to_bits(), "{x:e}^-{n}");
            // f64::powi with an exponent known only at run time is
            // __powidf2, except on Windows, where it is the C library's pow.
            if cfg!(not(windows)) {
                let std = x.powi(core::hint::black_box(n));
                assert_eq!(powi(x, n).to_bits(), std.to_bits(), "std {x:e}^{n}");
            }
        }
    }
    assert_eq!(powi(f64::NAN, 0), 1.0);
    assert_eq!(powi(0.0, -1), f64::INFINITY);
    assert_eq!(powi(-0.0, -1), f64::NEG_INFINITY);
    assert_eq!(powi(2.0, i32::MIN), 0.0);
    assert_eq!(powi(-2.0, 3), -8.0);
}

#[test]
fn pow_gives_the_same_bits_at_every_level_and_in_the_scalar_form() {
    let mut x = Vec::new();
    let mut y = Vec::new();
    for &a in &SPECIAL2 {
        for &b in &SPECIAL2 {
            x.push(a);
            y.push(b);
        }
    }
    let mut bits = Bits(0x9a12);
    for _ in 0..2_000 {
        x.push(bits.log_uniform(-1074, 1024));
        y.push(bits.uniform(-60.0, 60.0));
        x.push(bits.uniform(-4.0, 4.0));
        y.push(bits.log_uniform(-60, 40));
    }
    for n in [0, 1, 3, 7, 8, 9, 63, x.len()] {
        let (x, y) = (&x[..n], &y[..n]);
        let want: Vec<u64> = x
            .iter()
            .zip(y)
            .map(|(&a, &b)| pow(a, b).to_bits())
            .collect();
        let got = same_at_every_level(|level| {
            let mut out = vec![0.0; n];
            pow_into_at(level, x, y, &mut out);
            out.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        });
        assert_eq!(got, want, "n = {n}");
    }
}

#[test]
fn pow_is_exact_where_the_power_is_an_f64() {
    let mut bits = Bits(0xe8ac);
    for _ in 0..20_000 {
        let x = bits.log_uniform(-1074, 1024);
        assert_eq!(pow(x, 1.0).to_bits(), x.to_bits(), "{x:e}");
        // A mantissa of 26 bits squares exactly.
        let short = f64::from_bits(x.to_bits() & !((1 << 27) - 1));
        if short.abs() < 1e150 && short.abs() > 1e-150 {
            assert_eq!(pow(short, 2.0), short * short, "{short:e}");
        }
    }
    for k in -1074..1024 {
        let x = if k < -1022 {
            f64::from_bits(1 << (k + 1074))
        } else {
            f64::from_bits(u64::try_from(k + 1023).expect("normal") << 52)
        };
        assert_eq!(pow(x, 0.5), x.sqrt(), "sqrt 2^{k}");
    }
    assert_eq!(pow(-3.0, 3.0), -27.0);
    assert_eq!(pow(-2.0, -1.0), -0.5);
}
