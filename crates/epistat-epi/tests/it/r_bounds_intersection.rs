//! The intersection bounds of `bounds::intersection` against the method
//! written out in R from Chernozhukov, Lee and Rosen (2013) (R 4.6.1, with
//! `bpbounds` 0.1.8 to check the lists of functions of an instrument), by
//! `tests/data/bounds_intersection.R`, with the same normal draws.
//!
//! The draws are `qnorm(frac(r a_j))` for draw `r` and coordinate `j`, with
//! `a_j` the fractional part of the square root of the `j`-th prime; the
//! products and the floor are exact operations on the same doubles in both
//! languages, and the normal quantile agrees to a few units in the last
//! place.
//!
//! Tolerances. With the same draws the critical values are the same order
//! statistics, so the outputs differ only by the rounding of the loadings.
//! For functions given with a covariance, R's LAPACK and the Jacobi
//! rotations give the symmetric square root to about `1e-15` relative, and
//! with an instrument the loadings are the same formula; both move an end by
//! far less than `1e-12`. For the bounds on a treatment effect, R takes the
//! derivatives of the functions by central differences of step `1e-6`,
//! whose error, about `ε / h = 2e-10` relative, moves the standardised draws
//! and so the critical values by about `1e-9` and an end, a critical value
//! times a standard error of a few hundredths, by about `1e-10`;
//! `ATE_TOLERANCE` is `1e-8`. The interval for the parameter is found in R
//! by bisection on the test to the last bit of the boundary, and is held to
//! the same tolerances.

use epistat_core::{Level, Matrix};
use epistat_epi::Counts2x2;
use epistat_epi::bounds::intersection::{
    BoundingFunctions, ClrBounds, ClrOptions, IntersectionBounds, IvModel, Normals,
    ate_intersection, intersection_bounds, iv_intersection,
};
use epistat_epi::bounds::{Assumptions, BoundsOptions, Monotone, StratumWeights};
use epistat_stats::dist::normal;
use epistat_testkit::load_json;
use serde::Deserialize;

const TOLERANCE: f64 = 1e-12;
const ATE_TOLERANCE: f64 = 1e-8;

const PRIMES: [f64; 16] = [
    2.0, 3.0, 5.0, 7.0, 11.0, 13.0, 17.0, 19.0, 23.0, 29.0, 31.0, 37.0, 41.0, 43.0, 47.0, 53.0,
];

/// The draws of the R reference: `draws` rows of `d` normals.
pub(crate) fn lattice_normals(draws: usize, d: usize) -> Matrix {
    Matrix::from_fn(draws, d, |r, j| {
        let a = PRIMES[j].sqrt();
        let a = a - a.floor();
        let x = (r + 1) as f64 * a;
        normal::quantile(x - x.floor())
    })
    .unwrap()
}

#[derive(Deserialize)]
struct Reference {
    general: Vec<General>,
    ate: Vec<Ate>,
    iv: Vec<Iv>,
}

#[derive(Deserialize)]
struct End {
    analog: f64,
    estimate: f64,
    limit: f64,
    selected: Vec<usize>,
}

#[derive(Deserialize)]
struct Want {
    lower: Option<End>,
    upper: Option<End>,
    set_interval: Option<[Option<f64>; 2]>,
    interval: Option<[Option<f64>; 2]>,
}

#[derive(Deserialize)]
struct General {
    name: String,
    lower: Vec<f64>,
    upper: Vec<f64>,
    gradients: Vec<Vec<f64>>,
    covariance: Vec<Vec<f64>>,
    sample_size: f64,
    level: f64,
    adaptive: bool,
    draws: usize,
    result: Want,
}

#[derive(Deserialize)]
pub(crate) struct Ate {
    pub(crate) name: String,
    pub(crate) cells: Vec<[f64; 4]>,
    pub(crate) weights: Option<Vec<f64>>,
    pub(crate) response: String,
    pub(crate) selection: String,
    draws: usize,
    effect: Want,
    risk1: Want,
    risk0: Want,
}

#[derive(Deserialize)]
pub(crate) struct Iv {
    pub(crate) name: String,
    pub(crate) counts: [[f64; 4]; 2],
    pub(crate) model: String,
    draws: usize,
    effect: Want,
    risk1: Want,
    risk0: Want,
}

fn reference() -> Reference {
    load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/bounds_intersection.json"
    ))
}

fn direction(name: &str) -> Option<Monotone> {
    match name {
        "increasing" => Some(Monotone::Increasing),
        "decreasing" => Some(Monotone::Decreasing),
        _ => None,
    }
}

impl Ate {
    pub(crate) fn tables(&self) -> Vec<Counts2x2> {
        crate::r_bounds::tables(&self.cells)
    }

    pub(crate) fn assumptions(&self) -> Assumptions {
        Assumptions {
            response: direction(&self.response),
            selection: direction(&self.selection),
        }
    }
}

impl Iv {
    pub(crate) fn tables(&self) -> [Counts2x2; 2] {
        self.counts.map(|c| Counts2x2 {
            exposed_cases: c[0],
            exposed_noncases: c[1],
            unexposed_cases: c[2],
            unexposed_noncases: c[3],
        })
    }

    pub(crate) fn model(&self) -> IvModel {
        match self.model.as_str() {
            "natural" => IvModel::Natural,
            "no_defiers" => IvModel::NoDefiers,
            _ => IvModel::BalkePearl,
        }
    }
}

/// The worst absolute deviation of `got` from `want`.
fn compare(label: &str, got: &IntersectionBounds, want: &Want, tolerance: f64) -> f64 {
    let mut worst = 0.0_f64;
    let mut close = |what: &str, g: Option<f64>, w: Option<f64>| match (g, w) {
        (Some(g), Some(w)) => {
            let d = (g - w).abs();
            assert!(d <= tolerance, "{label} {what}: {g} against {w}");
            worst = worst.max(d);
        }
        (None, None) => {}
        (g, w) => panic!("{label} {what}: {g:?} against {w:?}"),
    };
    for (side, g, w) in [
        ("lower", &got.lower, &want.lower),
        ("upper", &got.upper, &want.upper),
    ] {
        assert_eq!(g.is_some(), w.is_some(), "{label} {side}");
        let (Some(g), Some(w)) = (g, w) else {
            continue;
        };
        close(&format!("{side} analog"), Some(g.analog), Some(w.analog));
        close(
            &format!("{side} estimate"),
            Some(g.estimate),
            Some(w.estimate),
        );
        close(&format!("{side} limit"), Some(g.limit), Some(w.limit));
        assert_eq!(g.selected, w.selected, "{label} {side} selected");
    }
    for (what, g, w) in [
        ("set interval", &got.set_interval, &want.set_interval),
        ("interval", &got.interval, &want.interval),
    ] {
        assert_eq!(g.is_some(), w.is_some(), "{label} {what}");
        if let (Some(g), Some(w)) = (g, w) {
            close(&format!("{what} lower"), g.lower, w[0]);
            close(&format!("{what} upper"), g.upper, w[1]);
        }
    }
    worst
}

fn compare_all(label: &str, got: &ClrBounds, want: [&Want; 3], tolerance: f64) -> f64 {
    [
        compare(&format!("{label} effect"), &got.effect, want[0], tolerance),
        compare(&format!("{label} risk1"), &got.risk1, want[1], tolerance),
        compare(&format!("{label} risk0"), &got.risk0, want[2], tolerance),
    ]
    .into_iter()
    .fold(0.0, f64::max)
}

#[test]
fn intersection_bounds_match_r() {
    let mut worst = 0.0_f64;
    for case in reference().general {
        let gradients = Matrix::from_rows(&case.gradients).unwrap();
        let covariance = Matrix::from_rows(&case.covariance).unwrap();
        let normals = lattice_normals(case.draws, covariance.n_rows());
        let options = ClrOptions {
            level: Level::confidence(case.level).unwrap(),
            normals: Normals::Given(&normals),
            adaptive: case.adaptive,
            ..ClrOptions::new(epistat_core::Seed(0))
        };
        let functions = BoundingFunctions {
            lower: &case.lower,
            upper: &case.upper,
            gradients: &gradients,
            covariance: &covariance,
            sample_size: case.sample_size,
        };
        let got = intersection_bounds(&functions, &options).unwrap();
        worst = worst.max(compare(&case.name, &got, &case.result, TOLERANCE));
    }
    println!("worst deviation {worst:.1e}");
}

#[test]
fn ate_intersection_matches_r() {
    let mut worst = 0.0_f64;
    for case in reference().ate {
        let tables = case.tables();
        let normals = lattice_normals(case.draws, 4 * tables.len());
        let options = ClrOptions {
            normals: Normals::Given(&normals),
            ..ClrOptions::new(epistat_core::Seed(0))
        };
        let bounds = BoundsOptions {
            assumptions: case.assumptions(),
            weights: case
                .weights
                .as_deref()
                .map_or(StratumWeights::Shares, StratumWeights::Given),
            ..BoundsOptions::default()
        };
        let got = ate_intersection(&tables, &bounds, &options).unwrap();
        let want = [&case.effect, &case.risk1, &case.risk0];
        worst = worst.max(compare_all(&case.name, &got, want, ATE_TOLERANCE));
    }
    println!("worst deviation {worst:.1e}");
}

#[test]
fn iv_intersection_matches_r() {
    let mut worst = 0.0_f64;
    for case in reference().iv {
        let normals = lattice_normals(case.draws, 8);
        let options = ClrOptions {
            normals: Normals::Given(&normals),
            ..ClrOptions::new(epistat_core::Seed(0))
        };
        let got = iv_intersection(&case.tables(), case.model(), &options).unwrap();
        let want = [&case.effect, &case.risk1, &case.risk0];
        worst = worst.max(compare_all(&case.name, &got, want, TOLERANCE));
    }
    println!("worst deviation {worst:.1e}");
}
