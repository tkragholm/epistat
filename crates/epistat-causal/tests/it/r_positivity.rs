//! The positivity diagnostics checked against R 4.6: `quantile` (type 7),
//! counts below and above bounds, `MatchIt::matchit(discard = "both")` for the
//! common support and `table()` for the covariate cells. See
//! `data/positivity.R`.
//!
//! # The tolerances
//!
//! Both sides take R's propensities, so the counts, the extremes and the
//! common support are equal. A quantile interpolates between two order
//! statistics, `lo + h (hi - lo)` here and `(1 - h) lo + h hi` in R, which
//! differ by a few roundings of the larger value, `4 eps max|q|`. The weights
//! are sums of at most `n` case weights, which R adds in extended precision
//! and the crate with compensation, so they differ by `4 n eps` relative.

use epistat_causal::CaseWeights;
use epistat_causal::ProbabilityBounds;
use epistat_causal::engine::{
    CellInput, OverlapInput, OverlapOptions, empty_cells, propensity_overlap,
};
use epistat_causal::positivity::ArmOverlap;
use epistat_core::Probability;
use epistat_testkit::load_json;
use serde::Deserialize;

use crate::point_data;

const EPS: f64 = f64::EPSILON;

#[derive(Deserialize)]
struct Versions {
    r: String,
}

#[derive(Deserialize)]
struct Arm {
    n: usize,
    weight: f64,
    min: f64,
    max: f64,
    quantiles: Vec<f64>,
    n_below: usize,
    weight_below: f64,
    n_above: usize,
    weight_above: f64,
    n_outside_support: usize,
    weight_outside_support: f64,
}

#[derive(Deserialize)]
struct Codes {
    x2: Vec<u32>,
    x1: Vec<u32>,
}

#[derive(Deserialize)]
struct EmptyCell {
    codes: Vec<u32>,
    n_treated: usize,
    n_controls: usize,
    weight_treated: f64,
    weight_controls: f64,
}

#[derive(Deserialize)]
struct Reference {
    versions: Versions,
    weight: Vec<f64>,
    propensity: Vec<f64>,
    probabilities: Vec<f64>,
    bounds: Vec<f64>,
    treated: Arm,
    controls: Arm,
    common_support: Vec<f64>,
    cell_codes: Codes,
    n_cells: usize,
    empty_cells: Vec<EmptyCell>,
}

fn close_weight(what: &str, got: f64, want: f64, n: usize) {
    let tol = 4.0 * n as f64 * EPS * want.abs();
    assert!((got - want).abs() <= tol, "{what}: {got} against {want}");
}

fn check_arm(name: &str, got: &ArmOverlap, want: &Arm, n: usize) {
    assert_eq!(got.n(), want.n, "{name} n");
    assert_eq!((got.min(), got.max()), (want.min, want.max), "{name} range");
    for (p, (g, w)) in got.quantiles().iter().zip(&want.quantiles).enumerate() {
        let tol = 4.0 * EPS * w.abs();
        assert!((g - w).abs() <= tol, "{name} quantile {p}: {g} against {w}");
    }
    assert_eq!(got.quantiles().len(), want.quantiles.len());
    assert_eq!(
        (got.n_below(), got.n_above(), got.n_outside_support()),
        (want.n_below, want.n_above, want.n_outside_support),
        "{name} counts"
    );
    close_weight(name, got.weight(), want.weight, n);
    close_weight(name, got.weight_below(), want.weight_below, n);
    close_weight(name, got.weight_above(), want.weight_above, n);
    close_weight(
        name,
        got.weight_outside_support(),
        want.weight_outside_support,
        n,
    );
}

#[test]
fn overlap_and_cells_match_r() {
    let r: Reference = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/positivity.json"
    ));
    assert!(r.versions.r.starts_with("R version 4.6"));
    let d = point_data::load();
    let weight = Some(CaseWeights::new(&r.weight).unwrap());
    let got = propensity_overlap(
        &OverlapInput {
            treatment: &d.treatment,
            propensity: &r.propensity,
            weight,
        },
        &OverlapOptions {
            bounds: ProbabilityBounds::new(
                Probability::new(r.bounds[0]).unwrap(),
                Probability::new(r.bounds[1]).unwrap(),
            )
            .unwrap(),
            probabilities: r.probabilities.clone(),
        },
    )
    .unwrap();
    check_arm("treated", got.treated(), &r.treated, d.n);
    check_arm("controls", got.controls(), &r.controls, d.n);
    assert_eq!(
        got.common_support().copied(),
        Some((r.common_support[0], r.common_support[1]))
    );

    let cells = empty_cells(&CellInput {
        treatment: &d.treatment,
        covariates: &[&r.cell_codes.x2, &r.cell_codes.x1],
        weight,
    })
    .unwrap();
    assert_eq!(cells.n_cells(), r.n_cells);
    let mut want: Vec<&EmptyCell> = r.empty_cells.iter().collect();
    want.sort_by(|a, b| a.codes.cmp(&b.codes));
    assert_eq!(cells.empty().len(), want.len());
    for (g, w) in cells.empty().iter().zip(want) {
        assert_eq!(g.codes(), w.codes);
        assert_eq!((g.n_treated(), g.n_controls()), (w.n_treated, w.n_controls));
        close_weight("cell treated", g.weight_treated(), w.weight_treated, d.n);
        close_weight("cell controls", g.weight_controls(), w.weight_controls, d.n);
    }
}
