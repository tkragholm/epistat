//! The crude risk difference and risk ratio from one record per person,
//! checked against R 4.6.1's `prop.test(correct = FALSE)` and `epiR::epi.2by2`
//! 3.0.1 with `method = "cohort.count"`, written by `tests/data/crude.R`.
//!
//! Tolerance. Each limit is a risk or a log risk ratio, formed from four counts
//! in a few divisions, plus or minus the normal quantile times the root of a
//! sum of two or four terms: some ten roundings of numbers below 3 in size,
//! with the quantile's own error of a few ε. `1e-14` of the larger of 1 and the
//! value is a few times that.

use epistat_core::{Estimate, Level};
use epistat_epi::Counts2x2;
use epistat_epi::crude::{crude_risks, crude_risks_from_records};
use epistat_testkit::load_json;
use serde::Deserialize;

const TOLERANCE: f64 = 1e-14;

#[derive(Deserialize)]
struct Reference {
    cases: Vec<Example>,
}

#[derive(Deserialize)]
struct Limits {
    estimate: Option<f64>,
    lower: Option<f64>,
    upper: Option<f64>,
}

#[derive(Deserialize)]
struct Example {
    name: String,
    level: f64,
    treated: Vec<u8>,
    case: Vec<u8>,
    cells: [f64; 4],
    prop_test: Limits,
    epi_rd: Limits,
    epi_rr: Limits,
}

/// The largest deviation of `got` from `want`, in units of the tolerance.
fn deviation(got: Option<&Estimate>, want: &Limits, label: &str) -> f64 {
    let Some(estimate) = want.estimate else {
        return 0.0;
    };
    let got = got.unwrap_or_else(|| panic!("{label}: no estimate"));
    let interval = got.interval.expect("an interval");
    let mut worst = 0.0_f64;
    for (g, w) in [
        (Some(got.estimate), Some(estimate)),
        (interval.lower, want.lower),
        (interval.upper, want.upper),
    ] {
        let (g, w) = (g.expect("a limit"), w.expect("a reference limit"));
        let d = (g - w).abs() / (TOLERANCE * w.abs().max(1.0));
        assert!(d <= 1.0, "{label}: {g} against {w}");
        worst = worst.max(d);
    }
    worst
}

#[test]
fn crude_risks_match_prop_test_and_epi_2by2() {
    let reference: Reference = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/crude.json"
    ));
    let mut worst = 0.0_f64;
    for case in &reference.cases {
        let exposed: Vec<bool> = case.treated.iter().map(|&t| t == 1).collect();
        let outcome: Vec<bool> = case.case.iter().map(|&c| c == 1).collect();
        let level = Level::confidence(case.level).unwrap();
        let risks = crude_risks_from_records(&exposed, &outcome, level).unwrap();
        let t = risks.table;
        assert_eq!(
            [
                t.exposed_cases,
                t.exposed_noncases,
                t.unexposed_cases,
                t.unexposed_noncases
            ],
            case.cells,
            "{}",
            case.name
        );
        let name = &case.name;
        worst = worst.max(deviation(
            risks.difference.as_ref(),
            &case.prop_test,
            &format!("{name} prop.test"),
        ));
        worst = worst.max(deviation(
            risks.difference.as_ref(),
            &case.epi_rd,
            &format!("{name} epi.2by2 RD"),
        ));
        worst = worst.max(deviation(
            risks.ratio.as_ref(),
            &case.epi_rr,
            &format!("{name} epi.2by2 RR"),
        ));
        if case.epi_rr.estimate.is_none() && t.unexposed_cases == 0.0 {
            assert_eq!(risks.ratio, None, "{name}");
        }
        // The table of the two groups' outcomes is the same table.
        let treated: Vec<bool> = (0..exposed.len())
            .filter(|&i| exposed[i])
            .map(|i| outcome[i])
            .collect();
        let untreated: Vec<bool> = (0..exposed.len())
            .filter(|&i| !exposed[i])
            .map(|i| outcome[i])
            .collect();
        let from_groups = Counts2x2::from_groups(&treated, &untreated).unwrap();
        assert_eq!(crude_risks(&from_groups, level).unwrap(), risks, "{name}");
    }
    eprintln!("largest deviation: {worst:.3} of the tolerance");
}
