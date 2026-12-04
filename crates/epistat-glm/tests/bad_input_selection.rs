//! The scores and bread of a fit, the calibration of a binary prediction and
//! the stepwise selections refuse bad input with an error, not a panic.

use epistat_core::{Bootstrap, Classify, Level, Seed};
use epistat_glm::calibration::{Grouping, calibration_line, hosmer_lemeshow};
use epistat_glm::nested::NestedTest;
use epistat_glm::selection_bootstrap::{Draw, bootstrap_selection};
use epistat_glm::stepwise::{Criterion, Elimination, Step, eliminate, step};
use epistat_glm::{Error, Family, Glm, GlmData, Link};
use epistat_linalg::Mat;

const N: usize = 30;

fn design() -> Mat<f64> {
    Mat::from_fn(N, 3, |i, j| match j {
        0 => 1.0,
        1 => (i % 7) as f64 / 3.0,
        _ => f64::from(u8::from(i % 3 == 0)),
    })
}

fn binary() -> Vec<f64> {
    (0..N)
        .map(|i| f64::from(u8::from((i * 7) % 5 < 2)))
        .collect()
}

fn code(error: &Error) -> &'static str {
    error.code()
}

#[test]
fn scores_and_bread_refuse_other_data() {
    let x = design();
    let y = binary();
    let data = GlmData::builder(x.as_ref(), &y).build().unwrap();
    let fit = Glm::new(Family::Binomial, Link::Logit).fit(&data).unwrap();
    let mut other = y.clone();
    other[0] = 1.0 - other[0];
    let other = GlmData::builder(x.as_ref(), &other).build().unwrap();
    assert_eq!(code(&fit.scores(&other).unwrap_err()), "glm.other_data");
    assert_eq!(code(&fit.bread(&other).unwrap_err()), "glm.other_data");
}

#[test]
fn calibration_refuses_bad_outcomes_risks_and_groups() {
    let y = binary();
    let risk: Vec<f64> = (0..N).map(|i| 0.1 + 0.8 * (i % 9) as f64 / 8.0).collect();
    let g = Grouping::default();
    let mut bad_y = y.clone();
    bad_y[3] = 0.5;
    assert_eq!(
        code(&hosmer_lemeshow(&bad_y, &risk, g).unwrap_err()),
        "glm.response"
    );
    let mut bad = risk.clone();
    bad[4] = 1.5;
    assert_eq!(
        code(&hosmer_lemeshow(&y, &bad, g).unwrap_err()),
        "input.domain"
    );
    bad[4] = f64::NAN;
    assert_eq!(
        code(&hosmer_lemeshow(&y, &bad, g).unwrap_err()),
        "input.not_finite"
    );
    assert_eq!(
        code(&hosmer_lemeshow(&y, &risk[1..], g).unwrap_err()),
        "input.length"
    );
    assert_eq!(
        code(&hosmer_lemeshow(&[], &[], g).unwrap_err()),
        "input.empty"
    );
    for g in [Grouping::Quantiles(0), Grouping::EqualSize(0)] {
        assert_eq!(
            code(&hosmer_lemeshow(&y, &risk, g).unwrap_err()),
            "input.domain"
        );
    }
    // A risk of exactly 0 or 1 has no logit.
    let mut edge = risk.clone();
    edge[0] = 0.0;
    assert_eq!(
        code(&calibration_line(&y, &edge, Level::P95).unwrap_err()),
        "input.domain"
    );
    assert!(hosmer_lemeshow(&y, &edge, g).is_ok());
}

#[test]
fn hosmer_lemeshow_of_a_fit_takes_a_binomial_fit_without_weights() {
    let x = design();
    let y = binary();
    let data = GlmData::builder(x.as_ref(), &y).build().unwrap();
    let poisson = Glm::new(Family::Poisson, Link::Log).fit(&data).unwrap();
    let g = Grouping::default();
    assert_eq!(
        code(&poisson.hosmer_lemeshow(&data, g).unwrap_err()),
        "glm.unsupported"
    );
    let w = vec![2.0; N];
    let weighted = GlmData::builder(x.as_ref(), &y)
        .case_weights(epistat_core::CaseWeights::new(&w).unwrap())
        .build()
        .unwrap();
    let fit = Glm::new(Family::Binomial, Link::Logit)
        .fit(&weighted)
        .unwrap();
    assert_eq!(
        code(&fit.hosmer_lemeshow(&weighted, g).unwrap_err()),
        "glm.unsupported"
    );
    let fit = Glm::new(Family::Binomial, Link::Logit).fit(&data).unwrap();
    let own = fit.hosmer_lemeshow(&data, g).unwrap();
    assert_eq!(own, hosmer_lemeshow(&y, &fit.fitted, g).unwrap());
}

#[test]
fn selection_refuses_unknown_terms_bad_penalties_and_quasi_families() {
    let x = design();
    let y = binary();
    let names = ["(Intercept)", "a", "b"];
    let data = GlmData::builder(x.as_ref(), &y)
        .names(&names)
        .build()
        .unwrap();
    let glm = Glm::new(Family::Binomial, Link::Logit);
    let run = |options: &Step<'_>| code(&step(&glm, &data, options).unwrap_err());
    assert_eq!(
        run(&Step {
            lower: &["c"],
            ..Step::default()
        }),
        "glm.invalid"
    );
    assert_eq!(
        run(&Step {
            lower: &["a"],
            start: Some(&["b"]),
            ..Step::default()
        }),
        "glm.invalid"
    );
    for k in [-1.0, f64::NAN, f64::INFINITY] {
        assert_eq!(
            run(&Step {
                criterion: Criterion::Penalty(k),
                ..Step::default()
            }),
            "input.domain"
        );
    }
    let quasi = Glm::new(Family::QuasiBinomial, Link::Logit);
    assert_eq!(
        code(&step(&quasi, &data, &Step::default()).unwrap_err()),
        "glm.unsupported"
    );
    for alpha in [0.0, 1.0, f64::NAN] {
        assert_eq!(
            code(&eliminate(&glm, &data, &Elimination::new(alpha)).unwrap_err()),
            "input.domain"
        );
    }
    let sampled = vec![1.5; N];
    let sampled = GlmData::builder(x.as_ref(), &y)
        .case_weights(epistat_core::CaseWeights::sampling(&sampled).unwrap())
        .build()
        .unwrap();
    assert_eq!(
        code(&step(&glm, &sampled, &Step::default()).unwrap_err()),
        "glm.unsupported"
    );
}

#[test]
fn add1_refuses_a_larger_design_of_other_rows_or_columns() {
    let x = design();
    let y = binary();
    let upper = GlmData::builder(x.as_ref(), &y)
        .terms(&["(Intercept)", "a", "b"])
        .build()
        .unwrap();
    let small = Mat::from_fn(N, 2, |i, j| x[(i, j)]);
    let data = GlmData::builder(small.as_ref(), &y)
        .terms(&["(Intercept)", "a"])
        .build()
        .unwrap();
    let fit = Glm::new(Family::Binomial, Link::Logit).fit(&data).unwrap();
    let mut other = y.clone();
    other[1] = 1.0 - other[1];
    let other = GlmData::builder(x.as_ref(), &other)
        .terms(&["(Intercept)", "a", "b"])
        .build()
        .unwrap();
    let test = NestedTest::ChiSquare;
    assert_eq!(
        code(&fit.add1(&data, &other, test).unwrap_err()),
        "glm.other_data"
    );
    // The fit's column `a` is the larger design's `b`.
    let renamed = GlmData::builder(x.as_ref(), &y)
        .terms(&["(Intercept)", "b", "a"])
        .build()
        .unwrap();
    assert_eq!(
        code(&fit.add1(&data, &renamed, test).unwrap_err()),
        "glm.invalid"
    );
    assert_eq!(
        code(&fit.add1(&data, &upper, NestedTest::F).unwrap_err()),
        "glm.unsupported"
    );
}

#[test]
fn a_selection_bootstrap_reports_failed_replicates_and_absent_terms() {
    let x = design();
    let y = binary();
    let names = ["(Intercept)", "a", "b"];
    let data = GlmData::builder(x.as_ref(), &y)
        .names(&names)
        .build()
        .unwrap();
    let glm = Glm::new(Family::Binomial, Link::Logit);
    let bootstrap = Bootstrap::new(8, Seed(3));
    // A procedure that fails on the data is an error.
    let failing = bootstrap_selection(&data, bootstrap, "a", |_| {
        Err(Error::Undefined("a selection"))
    });
    assert_eq!(code(&failing.unwrap_err()), "glm.undefined");
    // One that fails on every resample, but not on the data, counts them.
    let result = bootstrap_selection(&data, bootstrap, "a", |d| {
        if d.y() == data.y() {
            Ok(step(&glm, d, &Step::default())?.into())
        } else {
            Err(Error::Undefined("a selection"))
        }
    })
    .unwrap();
    assert_eq!(result.failed, 8);
    assert!(result.draws.iter().all(|d| *d == Draw::Undefined));
    assert!(result.inclusion.iter().all(|i| i.frequency.is_none()));
    // A coefficient no model has is never selected.
    let result = bootstrap_selection(&data, bootstrap, "c", |d| {
        Ok(step(&glm, d, &Step::default())?.into())
    })
    .unwrap();
    assert!(result.draws.iter().all(|d| *d == Draw::NotSelected));
    assert_eq!(result.when_selected().defined().count(), 0);
    assert_eq!(result.absent_as_zero().defined().count(), 8);
}

#[test]
fn a_design_refuses_bad_factors_columns_and_labels() {
    use epistat_glm::design::{Baseline, Design, indicators};
    let empty: [u32; 0] = [];
    assert_eq!(
        code(&indicators(&empty, Baseline::First).unwrap_err()),
        "input.empty"
    );
    assert_eq!(
        code(&indicators(&[1, 2, 1], Baseline::Level(3)).unwrap_err()),
        "glm.invalid"
    );
    assert_eq!(
        code(&indicators(&[4, 4], Baseline::First).unwrap_err()),
        "glm.invalid"
    );
    assert!(indicators(&[4, 4], Baseline::None).is_ok());
    let build = |b: epistat_glm::design::DesignBuilder| code(&b.build().unwrap_err());
    let a = [1.0, 2.0, 3.0];
    assert_eq!(
        build(Design::builder(3).numeric("a", &[1.0, 2.0])),
        "input.length"
    );
    assert_eq!(
        build(Design::builder(3).numeric("a", &[1.0, f64::NAN, 2.0])),
        "input.not_finite"
    );
    assert_eq!(
        build(Design::builder(3).factor("f", &["x", "y"], Baseline::First)),
        "input.length"
    );
    assert_eq!(
        build(Design::builder(3).numeric("a", &a).numeric("a", &a)),
        "glm.invalid"
    );
    assert_eq!(
        build(Design::builder(3).numeric("a", &a).interaction(&["a", "b"])),
        "glm.invalid"
    );
    assert_eq!(
        build(Design::builder(3).numeric("a", &a).interaction(&["a"])),
        "glm.invalid"
    );
    assert_eq!(build(Design::builder(3)), "input.empty");
    assert_eq!(build(Design::builder(0).intercept()), "input.empty");
    // The first error is the one reported.
    assert_eq!(
        build(
            Design::builder(3)
                .numeric("a", &[1.0])
                .factor("f", &[1, 1, 1], Baseline::First)
        ),
        "input.length"
    );
}
