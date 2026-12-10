//! The hypergeometric distribution against R 4.6.1's `dhyper`, `phyper` and
//! `qhyper`, from `tests/data/hypergeometric.json`.

#![expect(
    clippy::float_cmp,
    clippy::cast_precision_loss,
    reason = "counts and infinite logarithms are compared exactly"
)]

use epistat_kernels::math;
use epistat_stats::dist::Hypergeometric;
use epistat_stats::dist::hypergeometric::{cdf, isf, ln_pmf, pmf, quantile, sf};
use epistat_testkit::load_json;
use serde::Deserialize;

#[derive(Deserialize)]
struct Reference {
    urns: Vec<Urn>,
}

/// A number or R's `"inf"` and `"-inf"`.
#[derive(Deserialize)]
#[serde(untagged)]
enum Number {
    Finite(f64),
    Named(String),
}

impl Number {
    fn value(&self) -> f64 {
        match self {
            Self::Finite(v) => *v,
            Self::Named(s) if s == "-inf" => f64::NEG_INFINITY,
            Self::Named(s) if s == "inf" => f64::INFINITY,
            Self::Named(s) => panic!("unknown number {s}"),
        }
    }
}

#[derive(Deserialize)]
struct Urn {
    m: f64,
    n: f64,
    k: f64,
    x: Vec<f64>,
    pmf: Vec<f64>,
    ln_pmf: Vec<Number>,
    cdf: Vec<f64>,
    sf: Vec<f64>,
    q: Vec<f64>,
    quantile: Vec<f64>,
    isf: Vec<f64>,
}

/// Each point probability is the product and quotient of three binomial
/// point probabilities, each within about `1e-14` relative of R's, which
/// forms the same product; each tail is the point probability times a sum of
/// at most a few thousand ratios, rounded once each, and the other tail its
/// complement, which rounds to within one unit of 1. `1e-12` relative plus
/// `2 eps` absolute covers both with a wide margin.
fn close(got: f64, want: f64) -> bool {
    (got - want).abs() <= 1e-12 * want.abs() + 2.0 * f64::EPSILON
}

#[test]
fn distribution_matches_r() {
    let reference: Reference = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/hypergeometric.json"
    ));
    for urn in &reference.urns {
        let (m, n, k) = (urn.m, urn.n, urn.k);
        for (i, &x) in urn.x.iter().enumerate() {
            let tag = format!("x = {x}, m = {m}, n = {n}, k = {k}");
            assert!(close(pmf(x, m, n, k), urn.pmf[i]), "pmf {tag}");
            let want = urn.ln_pmf[i].value();
            let got = ln_pmf(x, m, n, k);
            assert!(
                got == want || (got - want).abs() <= 1e-12 * want.abs().max(1.0),
                "ln_pmf {tag}: {got} against {want}"
            );
            let got = cdf(x, m, n, k);
            assert!(
                close(got, urn.cdf[i]),
                "cdf {tag}: {got} against {}",
                urn.cdf[i]
            );
            let got = sf(x, m, n, k);
            assert!(
                close(got, urn.sf[i]),
                "sf {tag}: {got} against {}",
                urn.sf[i]
            );
        }
        // The quantiles are counts and agree exactly. R's upper-tail
        // quantile works from the lower tail `1 - q`, which loses an upper
        // tail below about `1e-13`; where the two differ, R's own `phyper`
        // upper tail shows that the count found here is the smallest with
        // `P(X > x) <= q`.
        let r_sf = |x: f64| {
            let i = urn.x.iter().position(|&v| v == x).unwrap();
            urn.sf[i]
        };
        for (i, &q) in urn.q.iter().enumerate() {
            assert_eq!(
                quantile(q, m, n, k),
                urn.quantile[i],
                "quantile {q} of {m} {n} {k}"
            );
            let got = isf(q, m, n, k);
            if got != urn.isf[i] {
                assert!(
                    r_sf(got) <= q && r_sf(got - 1.0) > q,
                    "isf {q} of {m} {n} {k}"
                );
            }
        }
    }
}

#[test]
fn the_object_checks_its_parameters_and_gives_the_same_bits() {
    let urn = Hypergeometric::new(30, 70, 25).unwrap();
    assert_eq!(urn.cdf(7.0).to_bits(), cdf(7.0, 30.0, 70.0, 25.0).to_bits());
    assert_eq!(urn.support(), (0.0, 25.0));
    assert!((urn.mean() - 7.5).abs() < 1e-15);
    assert!(Hypergeometric::new(2, 3, 6).is_err());
    assert!(Hypergeometric::new(1 << 54, 3, 6).is_err());
    assert!(pmf(1.0, 2.0, 3.0, 6.0).is_nan());
    assert!(cdf(1.0, 2.5, 3.0, 2.0).is_nan());
    assert!(quantile(1.5, 2.0, 3.0, 2.0).is_nan());
    assert!(urn.noncentral(-1.0).is_err());
    assert!(urn.noncentral(f64::NAN).is_err());
}

#[test]
fn noncentral_matches_its_definition() {
    // P(X = x; psi) is proportional to dhyper(x) psi^x; at psi = 1 it is
    // the central distribution, and at 0 and infinity a point mass.
    let urn = Hypergeometric::new(12, 9, 10).unwrap();
    let psi = 2.7_f64;
    let shifted = urn.noncentral(psi).unwrap();
    let (lo, hi) = urn.support();
    let mut weights = Vec::new();
    let mut x = lo;
    while x <= hi {
        weights.push(urn.pmf(x) * math::pow(psi, x));
        x += 1.0;
    }
    let total: f64 = weights.iter().sum();
    for (i, w) in weights.iter().enumerate() {
        let x = lo + i as f64;
        // Both sides are formed from the same terms by a different route,
        // exp of logs against a product, each within a few eps relative.
        assert!(
            (shifted.pmf(x) - w / total).abs() <= 1e-13 * (w / total),
            "{x}"
        );
    }
    assert!((shifted.cdf(5.0) + shifted.sf(5.0) - 1.0).abs() < 1e-15);
    let central = urn.noncentral(1.0).unwrap();
    for x in [1.0, 4.0, 8.0] {
        assert!((central.pmf(x) - urn.pmf(x)).abs() <= 1e-14 * urn.pmf(x));
    }
    assert_eq!(urn.noncentral(0.0).unwrap().pmf(lo), 1.0);
    assert_eq!(urn.noncentral(f64::INFINITY).unwrap().pmf(hi), 1.0);
    let by_log = central.with_log_odds_ratio(math::ln(psi)).unwrap();
    assert_eq!(by_log.probabilities(), shifted.probabilities());
}
