//! The rules of `bounds::intersection` that the R reference does not cover:
//! the stream a seed gives, the critical value as an order statistic,
//! functions known exactly, the order of the limits by level and by
//! selection, independence of the thread count, the bias of the plug-in end
//! that the estimate removes, and the refusal of bad input.

use epistat_core::{Classify, Level, Matrix, Seed};
use epistat_epi::Counts2x2;
use epistat_epi::bounds::intersection::{
    BoundingFunctions, ClrBounds, ClrOptions, IntersectionBounds, IvModel, Normals,
    ate_intersection, intersection_bounds, iv_intersection,
};
use epistat_epi::bounds::{Assumptions, BoundsOptions, Monotone, StratumWeights};
use epistat_rng::Stream;

const TABLE: Counts2x2 = Counts2x2 {
    exposed_cases: 24.0,
    exposed_noncases: 76.0,
    unexposed_cases: 50.0,
    unexposed_noncases: 150.0,
};

fn mixed() -> BoundsOptions<'static> {
    BoundsOptions {
        assumptions: Assumptions {
            response: Some(Monotone::Increasing),
            selection: Some(Monotone::Decreasing),
        },
        ..BoundsOptions::default()
    }
}

fn identity(k: usize) -> Matrix {
    Matrix::from_fn(k, k, |i, j| if i == j { 1.0 } else { 0.0 }).unwrap()
}

/// Every number of `b`, NaN for an absent one.
fn flatten(b: &IntersectionBounds, out: &mut Vec<f64>) {
    for end in [&b.lower, &b.upper] {
        match end {
            Some(e) => out.extend([e.analog, e.estimate, e.limit]),
            None => out.extend([f64::NAN; 3]),
        }
    }
    for interval in [b.interval, b.set_interval] {
        out.extend(interval.map_or([f64::NAN; 2], |i| {
            [i.lower.unwrap_or(f64::NAN), i.upper.unwrap_or(f64::NAN)]
        }));
    }
}

pub(crate) fn flatten_all(b: &ClrBounds) -> Vec<f64> {
    let mut out = Vec::new();
    for part in [&b.effect, &b.risk1, &b.risk0] {
        flatten(part, &mut out);
    }
    out
}

#[test]
fn a_seed_gives_its_stream_one_vector_at_a_time() {
    let draws = 500;
    // A stratum has four coordinates; an odd count would show a fill of
    // the whole matrix at once to differ.
    let mut stream = Stream::seeded(41);
    let mut values = Vec::new();
    for _ in 0..draws {
        let mut row = [0.0; 4];
        stream.fill_normals(&mut row);
        values.extend(row);
    }
    let given = Matrix::new(draws, 4, values).unwrap();
    let seeded = ClrOptions {
        normals: Normals::Seeded {
            draws,
            seed: Seed(41),
        },
        ..ClrOptions::new(Seed(0))
    };
    let from_matrix = ClrOptions {
        normals: Normals::Given(&given),
        ..seeded
    };
    let a = ate_intersection(&[TABLE], &mixed(), &seeded).unwrap();
    let b = ate_intersection(&[TABLE], &mixed(), &from_matrix).unwrap();
    assert_eq!(a, b);
}

#[test]
fn the_critical_value_is_an_order_statistic() {
    // One function with standard error 0.5 and ten draws -4.5, ..., 4.5 of
    // its standardised error: k(p) is the ceil(10 p)-th smallest draw.
    let z: Vec<f64> = (1..=10).map(|r| f64::from(r) - 5.5).collect();
    let normals = Matrix::new(10, 1, z).unwrap();
    let covariance = Matrix::new(1, 1, vec![0.25]).unwrap();
    let options = ClrOptions {
        level: Level::P90,
        normals: Normals::Given(&normals),
        ..ClrOptions::new(Seed(0))
    };
    let lower = BoundingFunctions {
        lower: &[3.0],
        upper: &[],
        gradients: &identity(1),
        covariance: &covariance,
        sample_size: 100.0,
    };
    let got = intersection_bounds(&lower, &options).unwrap();
    let end = got.lower.unwrap();
    assert_eq!(end.analog, 3.0);
    assert_eq!(end.estimate, 3.0 - -0.5 * 0.5);
    assert_eq!(end.limit, 3.0 - 3.5 * 0.5);
    assert!(got.upper.is_none());
    let interval = got.interval.unwrap();
    assert_eq!((interval.lower, interval.upper), (Some(end.limit), None));
    assert_eq!(got.set_interval, Some(interval));
    // An upper function's standardised error is minus the draw, here the
    // same ten values.
    let upper = BoundingFunctions {
        lower: &[],
        upper: &[3.0],
        ..lower
    };
    let got = intersection_bounds(&upper, &options)
        .unwrap()
        .upper
        .unwrap();
    assert_eq!(got.estimate, 3.0 + -0.5 * 0.5);
    assert_eq!(got.limit, 3.0 + 3.5 * 0.5);
}

#[test]
fn a_function_known_exactly_has_no_draws() {
    // The first function has variance 0: its own term is its estimate, and
    // the critical value is that of the second alone.
    let covariance = Matrix::new(2, 2, vec![0.0, 0.0, 0.0, 0.0004]).unwrap();
    let functions = BoundingFunctions {
        lower: &[0.30, 0.31],
        upper: &[],
        gradients: &identity(2),
        covariance: &covariance,
        sample_size: 500.0,
    };
    let got = intersection_bounds(&functions, &ClrOptions::new(Seed(5)))
        .unwrap()
        .lower
        .unwrap();
    assert_eq!(got.limit, 0.30);
    assert!((got.estimate - 0.31).abs() < 0.002);
    // Without any draws every critical value is 0.
    let zero = Matrix::new(2, 2, vec![0.0; 4]).unwrap();
    let known = BoundingFunctions {
        covariance: &zero,
        ..functions
    };
    let got = intersection_bounds(&known, &ClrOptions::new(Seed(5)))
        .unwrap()
        .lower
        .unwrap();
    assert_eq!([got.analog, got.estimate, got.limit], [0.31; 3]);
}

#[test]
fn the_limits_widen_with_the_level_and_without_the_selection() {
    let cases = || {
        let strata = [
            TABLE,
            Counts2x2 {
                exposed_cases: 14.0,
                exposed_noncases: 66.0,
                unexposed_cases: 21.0,
                unexposed_noncases: 159.0,
            },
        ];
        let iv = [
            Counts2x2 {
                exposed_cases: 30.0,
                exposed_noncases: 70.0,
                unexposed_cases: 50.0,
                unexposed_noncases: 150.0,
            },
            Counts2x2 {
                exposed_cases: 60.0,
                exposed_noncases: 140.0,
                unexposed_cases: 20.0,
                unexposed_noncases: 80.0,
            },
        ];
        move |options: &ClrOptions<'_>| -> Vec<IntersectionBounds> {
            let mut out = Vec::new();
            for got in [
                ate_intersection(&strata, &mixed(), options).unwrap(),
                iv_intersection(&iv, IvModel::Natural, options).unwrap(),
                iv_intersection(&iv, IvModel::BalkePearl, options).unwrap(),
            ] {
                out.extend([got.effect, got.risk1, got.risk0]);
            }
            out
        }
    };
    let run = cases();
    let base = ClrOptions::new(Seed(19));
    let narrow = run(&ClrOptions {
        level: Level::P90,
        ..base
    });
    let wide = run(&ClrOptions {
        level: Level::P99,
        ..base
    });
    let plain = run(&ClrOptions {
        adaptive: false,
        ..base
    });
    let adaptive = run(&base);
    for (((n, w), p), a) in narrow.iter().zip(&wide).zip(&plain).zip(&adaptive) {
        let (n, w) = (n.interval.unwrap(), w.interval.unwrap());
        assert!(w.lower.unwrap() <= n.lower.unwrap() && w.upper.unwrap() >= n.upper.unwrap());
        let (al, pl) = (a.lower.as_ref().unwrap(), p.lower.as_ref().unwrap());
        let (au, pu) = (a.upper.as_ref().unwrap(), p.upper.as_ref().unwrap());
        assert!(al.limit >= pl.limit && au.limit <= pu.limit);
        assert!(al.estimate >= pl.estimate && au.estimate <= pu.estimate);
        assert!(al.limit <= al.estimate && au.limit >= au.estimate);
        assert!(pl.selected.len() >= al.selected.len());
    }
}

#[test]
fn threads_do_not_change_the_bounds() {
    epistat_testkit::assert_same_on_threads(|| {
        let options = ClrOptions::new(Seed(23));
        let mut out = flatten_all(&ate_intersection(&[TABLE], &mixed(), &options).unwrap());
        out.extend(flatten_all(
            &iv_intersection(&[TABLE, TABLE], IvModel::BalkePearl, &options).unwrap(),
        ));
        out
    });
}

/// Over simulated estimates of two functions with the same true value, the
/// plug-in end lies above it three times in four, the half-median-unbiased
/// estimate at most half the time and the 95% limit at most one time in
/// twenty, each up to four binomial standard errors of 600 repetitions.
#[test]
fn the_estimate_removes_the_bias_of_the_maximum() {
    const REPS: u64 = 600;
    let se = 0.02;
    let covariance = Matrix::new(2, 2, vec![se * se, 0.0, 0.0, se * se]).unwrap();
    let gradients = identity(2);
    let mut stream = Stream::seeded(2_026);
    let mut above = [0_u32; 3];
    for r in 0..REPS {
        let mut e = [0.0; 2];
        stream.fill_normals(&mut e);
        let lower = [0.5 + se * e[0], 0.5 + se * e[1]];
        let functions = BoundingFunctions {
            lower: &lower,
            upper: &[],
            gradients: &gradients,
            covariance: &covariance,
            sample_size: 1_000.0,
        };
        let options = ClrOptions {
            normals: Normals::Seeded {
                draws: 2_000,
                seed: Seed(r),
            },
            ..ClrOptions::new(Seed(0))
        };
        let got = intersection_bounds(&functions, &options)
            .unwrap()
            .lower
            .unwrap();
        for (count, value) in above.iter_mut().zip([got.analog, got.estimate, got.limit]) {
            *count += u32::from(value > 0.5);
        }
    }
    let share = above.map(|c| f64::from(c) / 600.0);
    let slack = |p: f64| 4.0 * (p * (1.0 - p) / 600.0).sqrt();
    assert!(
        (share[0] - 0.75).abs() <= slack(0.75),
        "plug-in {}",
        share[0]
    );
    assert!(share[1] <= 0.5 + slack(0.5), "estimate {}", share[1]);
    assert!(share[2] <= 0.05 + slack(0.05), "limit {}", share[2]);
    println!("above the end: {share:?}");
}

#[test]
fn ate_intersection_refuses_more_than_256_functions_for_an_end() {
    // Four strata under mixed assumptions give 4^4 = 256 functions for each
    // end of the effect; five give 1024.
    let four = [TABLE; 4];
    assert!(ate_intersection(&four, &mixed(), &ClrOptions::new(Seed(1))).is_ok());
    let five = [TABLE; 5];
    let error = ate_intersection(&five, &mixed(), &ClrOptions::new(Seed(1))).unwrap_err();
    assert_eq!(error.code(), "epi.invalid");
    // Strata of weight 0 do not count.
    let weights = [1.0, 1.0, 1.0, 1.0, 0.0];
    let options = BoundsOptions {
        weights: StratumWeights::Given(&weights),
        ..mixed()
    };
    assert!(ate_intersection(&five, &options, &ClrOptions::new(Seed(1))).is_ok());
}

#[test]
fn intersection_bounds_refuses_bad_input() {
    let covariance = Matrix::new(2, 2, vec![1.0, 0.2, 0.2, 1.0]).unwrap();
    let gradients = identity(2);
    let good = BoundingFunctions {
        lower: &[0.1],
        upper: &[0.5],
        gradients: &gradients,
        covariance: &covariance,
        sample_size: 100.0,
    };
    let options = ClrOptions::new(Seed(3));
    let code = |functions: &BoundingFunctions<'_>, options: &ClrOptions<'_>| {
        intersection_bounds(functions, options).unwrap_err().code()
    };
    assert!(intersection_bounds(&good, &options).is_ok());
    let none = BoundingFunctions {
        lower: &[],
        upper: &[],
        ..good
    };
    assert_eq!(code(&none, &options), "input.empty");
    let nan = BoundingFunctions {
        lower: &[f64::NAN],
        ..good
    };
    assert_eq!(code(&nan, &options), "input.not_finite");
    let extra = BoundingFunctions {
        lower: &[0.1, 0.2],
        ..good
    };
    assert_eq!(code(&extra, &options), "input.length");
    let wide = identity(3);
    let wrong = BoundingFunctions {
        gradients: &wide,
        ..good
    };
    assert_eq!(code(&wrong, &options), "input.length");
    let rectangle = Matrix::new(2, 3, vec![0.0; 6]).unwrap();
    let not_square = BoundingFunctions {
        covariance: &rectangle,
        ..good
    };
    assert_eq!(code(&not_square, &options), "input.length");
    let small = BoundingFunctions {
        sample_size: 1.5,
        ..good
    };
    assert_eq!(code(&small, &options), "input.domain");
    let infinite = BoundingFunctions {
        sample_size: f64::INFINITY,
        ..good
    };
    assert_eq!(code(&infinite, &options), "input.not_finite");
    let asymmetric = Matrix::new(2, 2, vec![1.0, 0.2, 0.3, 1.0]).unwrap();
    let skew = BoundingFunctions {
        covariance: &asymmetric,
        ..good
    };
    assert_eq!(code(&skew, &options), "epi.invalid");
    let indefinite = Matrix::new(2, 2, vec![1.0, 2.0, 2.0, 1.0]).unwrap();
    let negative = BoundingFunctions {
        covariance: &indefinite,
        ..good
    };
    assert_eq!(code(&negative, &options), "epi.invalid");
    let half = ClrOptions {
        level: Level::confidence(0.5).unwrap(),
        ..options
    };
    assert_eq!(code(&good, &half), "input.domain");
    let no_draws = ClrOptions {
        normals: Normals::Seeded {
            draws: 0,
            seed: Seed(3),
        },
        ..options
    };
    assert_eq!(code(&good, &no_draws), "input.empty");
    let narrow = Matrix::new(4, 1, vec![0.0; 4]).unwrap();
    let given = ClrOptions {
        normals: Normals::Given(&narrow),
        ..options
    };
    assert_eq!(code(&good, &given), "input.length");
    // The tables are checked as by the bounds themselves.
    let negative = Counts2x2 {
        exposed_cases: -1.0,
        ..TABLE
    };
    let error = ate_intersection(&[negative], &mixed(), &options).unwrap_err();
    assert_eq!(error.code(), "input.domain");
    let empty = Counts2x2 {
        exposed_cases: 0.0,
        exposed_noncases: 0.0,
        unexposed_cases: 0.0,
        unexposed_noncases: 0.0,
    };
    let error = iv_intersection(&[TABLE, empty], IvModel::Natural, &options).unwrap_err();
    assert_eq!(error.code(), "epi.invalid");
}
