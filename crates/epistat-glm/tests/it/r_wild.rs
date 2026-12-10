//! The wild cluster bootstrap against refits in R of every pattern of
//! cluster weights, with fixed effects as dummies, and the interval search
//! over the refitted p-values (see the R script).

use epistat_core::{Bootstrap, CaseWeights, Seed};
use epistat_glm::engine::FeolsData;
use epistat_glm::engine::GlmData;
use epistat_glm::wild::{Hypothesis, Tails, WildBootstrap, WildTest, WildWeights};
use epistat_glm::{Family, Feols, FixedEffects, Glm, Link, Singletons};
use epistat_linalg::Mat;
use epistat_testkit::{POOLS, assert_same_on_pools, load_json};
use serde::Deserialize;

#[derive(Deserialize)]
struct Reference {
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    x: Vec<Vec<f64>>,
    y: Vec<f64>,
    weights: Option<Vec<f64>>,
    cluster: Vec<u32>,
    firm: Option<Vec<u32>>,
    variants: Vec<Variant>,
}

#[derive(Deserialize)]
struct Variant {
    weights: String,
    tails: String,
    impose_null: bool,
    a: Vec<f64>,
    value: f64,
    estimate: f64,
    std_error: f64,
    statistic: f64,
    p_value: f64,
    lower: Option<f64>,
    upper: Option<f64>,
    statistics: Vec<f64>,
}

fn reference() -> Reference {
    load_json(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/wild.json"))
}

fn options(variant: &Variant) -> WildBootstrap {
    WildBootstrap {
        weights: match variant.weights.as_str() {
            "webb" => WildWeights::Webb,
            _ => WildWeights::Rademacher,
        },
        tails: match variant.tails.as_str() {
            "equal" => Tails::Equal,
            _ => Tails::Symmetric,
        },
        impose_null: variant.impose_null,
        ..WildBootstrap::new(Bootstrap::new(9_999, Seed(1)))
    }
}

fn test(case: &Case, variant: &Variant) -> WildTest {
    let x = Mat::from_fn(case.y.len(), case.x[0].len(), |i, j| case.x[i][j]);
    let hypothesis = Hypothesis::Combination {
        weights: variant.a.clone(),
        value: variant.value,
    };
    if let Some(firm) = &case.firm {
        let fe = FixedEffects::new(&[firm], case.weights.as_deref(), Singletons::Keep).unwrap();
        let fit = Feols::default()
            .fit_data(
                &FeolsData::builder(x.as_ref(), &case.y, &fe)
                    .build()
                    .unwrap(),
            )
            .unwrap();
        fit.wild_bootstrap(&fe, &case.cluster, &hypothesis, &options(variant))
            .unwrap()
    } else {
        let mut builder = GlmData::builder(x.as_ref(), &case.y);
        if let Some(w) = &case.weights {
            builder = builder.weights(CaseWeights::new(w).unwrap());
        }
        let data = builder.build().unwrap();
        let fit = Glm::new(Family::Gaussian, Link::Identity)
            .fit_data(&data)
            .unwrap();
        fit.wild_bootstrap_data(&data, &case.cluster, &hypothesis, &options(variant))
            .unwrap()
    }
}

fn close(got: f64, want: f64, tolerance: f64, label: &str) {
    let d = (got - want).abs() / want.abs().max(1.0);
    assert!(d <= tolerance, "{label}: {got} against {want}, {d:e}");
}

#[test]
fn every_pattern_matches_refits_in_r() {
    for case in &reference().cases {
        for (v, variant) in case.variants.iter().enumerate() {
            let label = format!("{} variant {v}", case.name);
            let got = test(case, variant);
            assert!(got.is_enumerated(), "{label}");
            // The fixed effects are demeaned to a relative 1e-10 here and
            // solved as dummies in R; without them both are least squares to
            // the conditioning of a small Gram matrix.
            let tolerance = if case.firm.is_some() { 1e-8 } else { 1e-11 };
            close(got.estimate(), variant.estimate, tolerance, &label);
            close(got.std_error(), variant.std_error, tolerance, &label);
            close(
                got.test().statistic().unwrap(),
                variant.statistic,
                tolerance,
                &label,
            );
            assert_eq!(got.statistics().len(), variant.statistics.len(), "{label}");
            for (b, (g, w)) in got.statistics().iter().zip(&variant.statistics).enumerate() {
                close(*g, *w, tolerance * 10.0, &format!("{label} pattern {b}"));
            }
            // The JSON holds 15 significant digits; one pattern is at
            // least 1/1296.
            assert!(
                (got.test().p_value().unwrap() - variant.p_value).abs() <= 1e-12,
                "{label} p-value {} against {}",
                got.test().p_value().unwrap(),
                variant.p_value
            );
            // A limit is where one pattern's statistic crosses the observed
            // one; both searches end on adjacent floating-point numbers
            // around it, as computed by each.
            let limits = [
                (got.interval().lower, variant.lower),
                (got.interval().upper, variant.upper),
            ];
            for (g, w) in limits {
                match (g, w) {
                    (Some(g), Some(w)) => {
                        assert!(
                            (g - w).abs() <= 1e-7 * variant.std_error,
                            "{label} limit {g} against {w}"
                        );
                    }
                    (None, None) => {}
                    _ => panic!("{label} limit {g:?} against {w:?}"),
                }
            }
        }
    }
}

#[test]
fn drawn_replicates_do_not_depend_on_the_number_of_threads() {
    let reference = reference();
    let case = reference
        .cases
        .iter()
        .find(|c| c.name == "crossed")
        .unwrap();
    let x = Mat::from_fn(case.y.len(), case.x[0].len(), |i, j| case.x[i][j]);
    let firm = case.firm.as_ref().unwrap();
    let fe = FixedEffects::new(&[firm], None, Singletons::Keep).unwrap();
    let fit = Feols::default()
        .fit_data(
            &FeolsData::builder(x.as_ref(), &case.y, &fe)
                .build()
                .unwrap(),
        )
        .unwrap();
    let hypothesis = Hypothesis::Coefficient {
        column: 0,
        value: 0.0,
    };
    for weights in [WildWeights::Webb, WildWeights::Mammen, WildWeights::Normal] {
        let options = WildBootstrap {
            weights,
            ..WildBootstrap::new(Bootstrap::new(2_000, Seed(17)))
        };
        assert_same_on_pools(&POOLS, || {
            let test = fit
                .wild_bootstrap(&fe, &case.cluster, &hypothesis, &options)
                .unwrap();
            assert!(!test.is_enumerated());
            let mut out = test.statistics().to_vec();
            out.extend([
                test.test().p_value().unwrap(),
                test.interval().lower.unwrap(),
                test.interval().upper.unwrap(),
            ]);
            out
        });
    }
}

#[derive(Deserialize)]
struct Boottest {
    results: Vec<BoottestResult>,
}

#[derive(Deserialize)]
struct BoottestResult {
    case: String,
    variant: usize,
    statistic: f64,
    p_value: f64,
    statistics: Vec<f64>,
}

#[test]
fn every_pattern_matches_fwildclusterboot() {
    let boottest: Boottest = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/wild_fwildclusterboot.json"
    ));
    let reference = reference();
    for result in &boottest.results {
        let case = reference
            .cases
            .iter()
            .find(|c| c.name == result.case)
            .unwrap();
        let variant = &case.variants[result.variant];
        let label = format!("{} variant {}", case.name, result.variant);
        let got = test(case, variant);
        let tolerance = if case.firm.is_some() { 1e-8 } else { 1e-11 };
        close(
            got.test().statistic().unwrap(),
            result.statistic,
            tolerance,
            &label,
        );
        let mut sorted = got.statistics().to_vec();
        sorted.sort_by(f64::total_cmp);
        assert_eq!(sorted.len(), result.statistics.len(), "{label}");
        for (g, w) in sorted.iter().zip(&result.statistics) {
            close(*g, *w, tolerance * 10.0, &label);
        }
        // boottest counts only replicates beyond the observed statistic.
        // With the null imposed the pattern of ones and its negative give
        // |t| again, which the module counts and boottest does not: 2/2^G
        // more, in either kind of p-value. Without the null no replicate
        // ties.
        let ties = if variant.impose_null { 2.0 } else { 0.0 };
        let extra = ties / got.statistics().len() as f64;
        assert!(
            (got.test().p_value().unwrap() - result.p_value - extra).abs() <= 1e-12,
            "{label} p-value {} against fwildclusterboot's {}",
            got.test().p_value().unwrap(),
            result.p_value
        );
    }
}
