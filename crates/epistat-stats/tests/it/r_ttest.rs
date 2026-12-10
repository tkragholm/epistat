//! The t-tests checked against R 4.6's `t.test` (`tests/data/ttest.R`):
//! one-sample, paired, and two-sample with Welch's and the pooled variance,
//! under each alternative at two confidence levels, on samples of 15 to 23
//! values, and a pooled test with a group of one value.
//!
//! R sums a mean in extended precision and here it is summed over eight
//! lanes in double precision, so the means and variances of a few dozen
//! values of order 1 to 100 agree to some `10 ε` relative. The estimate, its
//! standard error, the statistic and the Welch degrees of freedom are
//! ratios and products of them, and the statistic, whose numerator can be a
//! difference of means 20 times smaller than either, loses up to that factor
//! again; they are checked to `1e-12` relative. The p-values and the t
//! quantiles of the intervals come from distribution functions checked
//! against R to `1e-12` (tails) and `1e-11` (quantiles) relative in
//! `r_distributions.rs`. A p-value moves with the statistic by the factor
//! `|t f(t) / p|`, below 10 here, so it is checked to `1e-11` relative, and
//! a limit `d ± q se` to `1e-11` of `|d| + q se`, the scale of its two
//! terms.

use epistat_core::{Level, NullDistribution};
use epistat_stats::engine::ttest::{one_sample, paired, two_sample};
use epistat_stats::ttest::{Alternative, TTest, TTestVariance as Variance};
use epistat_testkit::load_json;
use serde::Deserialize;

#[derive(Deserialize)]
struct Cases {
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    kind: String,
    variance: String,
    x: Vec<f64>,
    y: Option<Vec<f64>>,
    mu: f64,
    alternative: String,
    level: f64,
    statistic: f64,
    df: f64,
    p: f64,
    estimate: f64,
    means: Option<Vec<f64>>,
    se: f64,
    lower: Option<f64>,
    upper: Option<f64>,
}

#[track_caller]
fn relative(got: f64, want: f64, tolerance: f64, label: &str) -> f64 {
    let deviation = (got - want).abs() / want.abs();
    assert!(
        deviation <= tolerance,
        "{label}: {got} against {want}, {deviation:e}"
    );
    deviation
}

#[test]
fn t_tests_match_t_test() {
    let reference: Cases = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/ttest.json"
    ));
    let mut largest = 0.0_f64;
    for case in &reference.cases {
        let label = format!(
            "{} {} {} {}",
            case.kind, case.variance, case.alternative, case.level
        );
        let options = TTest::new()
            .mu(case.mu)
            .alternative(match case.alternative.as_str() {
                "less" => Alternative::Less,
                "greater" => Alternative::Greater,
                _ => Alternative::TwoSided,
            })
            .level(Level::confidence(case.level).unwrap());
        let y = case.y.as_deref().unwrap_or(&[]);
        let result = match (case.kind.as_str(), case.variance.as_str()) {
            ("one", _) => one_sample(&options, &case.x),
            ("paired", _) => paired(&options, &case.x, y),
            (_, "pooled") => two_sample(&options.clone().variance(Variance::Pooled), &case.x, y),
            _ => two_sample(&options.clone().variance(Variance::Welch), &case.x, y),
        }
        .unwrap();
        assert_eq!(result.test().distribution(), NullDistribution::StudentT);
        let e = result.estimate();
        for (got, want, tolerance, what) in [
            (e.estimate, case.estimate, 1e-12, "estimate"),
            (e.se.unwrap(), case.se, 1e-12, "se"),
            (
                result.test().statistic().unwrap(),
                case.statistic,
                1e-12,
                "t",
            ),
            (result.test().df().unwrap(), case.df, 1e-12, "df"),
            (result.test().p_value().unwrap(), case.p, 1e-11, "p"),
        ] {
            largest = largest.max(relative(got, want, tolerance, &format!("{label} {what}")));
        }
        assert_eq!(e.p_value, result.test().p_value());
        match (&result.means(), &case.means) {
            (Some((mx, my)), Some(want)) => {
                relative(*mx, want[0], 1e-13, &label);
                relative(*my, want[1], 1e-13, &label);
            }
            (None, None) => {}
            other => panic!("{label}: means {other:?}"),
        }
        let interval = e.interval.unwrap();
        for (got, want, what) in [
            (interval.lower, case.lower, "lower"),
            (interval.upper, case.upper, "upper"),
        ] {
            match (got, want) {
                (Some(got), Some(want)) => {
                    let scale = e.estimate.abs() + (want - e.estimate).abs();
                    let deviation = (got - want).abs() / scale;
                    assert!(deviation < 1e-11, "{label} {what}: {got} against {want}");
                    largest = largest.max(deviation);
                }
                (None, None) => {}
                other => panic!("{label} {what}: {other:?}"),
            }
        }
    }
    println!("largest relative deviation from t.test: {largest:e}");
}
