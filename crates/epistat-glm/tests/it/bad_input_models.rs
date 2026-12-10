//! The count, risk-ratio and quantile models refuse bad input with an error,
//! not a panic: responses outside the model's support, parts that do not
//! belong together, controls out of range and new rows of the wrong shape.

use epistat_core::{CaseWeights, Classify, ErrorKind, OpenProbability};
use epistat_glm::engine::{ConditionalPoissonData, GlmData};
use epistat_glm::{
    Clusters, ConditionalPoisson, CountDist, Error, Hurdle, LogBinomial, QuantReg, ZeroInfl,
};
use epistat_linalg::Mat;
use epistat_testkit::{BadInput, assert_input_error, assert_rejects_bad_input_with_codes};

const N: usize = 40;

fn design() -> Mat<f64> {
    Mat::from_fn(N, 2, |i, j| if j == 0 { 1.0 } else { (i % 7) as f64 / 3.0 })
}

fn counts() -> Vec<f64> {
    (0..N)
        .map(|i| [0.0, 0.0, 1.0, 3.0, 0.0, 2.0][i % 6])
        .collect()
}

#[test]
fn zero_count_models_refuse_bad_input() {
    let x = design();
    let y = counts();
    let data = GlmData::builder(x.as_ref(), &y).build().unwrap();
    for model in [0, 1] {
        let fit = |count: &GlmData<'_>, zero: &GlmData<'_>, tolerance: f64, iterations: usize| {
            let fit = if model == 0 {
                Hurdle::new(CountDist::NegBin)
                    .tolerance(tolerance)
                    .max_iterations(iterations)
                    .fit_data(count, zero)
            } else {
                ZeroInfl::new(CountDist::NegBin)
                    .tolerance(tolerance)
                    .max_iterations(iterations)
                    .fit_data(count, zero)
            };
            fit.map_err(Error::from)
        };
        for (label, bad) in [("negative", -1.0), ("fraction", 1.5)] {
            let mut y_bad = y.clone();
            y_bad[3] = bad;
            let d = GlmData::builder(x.as_ref(), &y_bad).build().unwrap();
            assert_input_error(label, || fit(&d, &d, 1e-10, 100));
            assert!(matches!(
                fit(&d, &d, 1e-10, 100),
                Err(Error::Response { row: 3, .. })
            ));
        }
        let other_y: Vec<f64> = y.iter().map(|v| v + 1.0).collect();
        let other = GlmData::builder(x.as_ref(), &other_y).build().unwrap();
        assert_input_error("different responses", || fit(&data, &other, 1e-10, 100));
        let w = vec![2.0; N];
        let weighted = GlmData::builder(x.as_ref(), &y)
            .weights(CaseWeights::new(&w).unwrap())
            .build()
            .unwrap();
        assert_input_error("different weights", || fit(&data, &weighted, 1e-10, 100));
        let short = Mat::from_fn(N - 1, 2, |i, j| x[(i, j)]);
        let short_data = GlmData::builder(short.as_ref(), &y[..N - 1])
            .build()
            .unwrap();
        assert_input_error("different rows", || fit(&data, &short_data, 1e-10, 100));
        for (tolerance, iterations) in [(0.0, 100), (f64::NAN, 100), (1e-10, 0)] {
            assert_input_error("controls", || fit(&data, &data, tolerance, iterations));
        }
        let freq = GlmData::builder(x.as_ref(), &y)
            .weights(CaseWeights::frequency(&w).unwrap())
            .build()
            .unwrap();
        assert!(matches!(
            fit(&freq, &freq, 1e-10, 100),
            Err(Error::Unsupported { .. })
        ));
        // A zero design column that is 1 exactly on the zero counts
        // separates them from the positive counts.
        let separating = Mat::from_fn(N, 2, |i, j| {
            if j == 0 {
                1.0
            } else {
                f64::from(u8::from(y[i] == 0.0))
            }
        });
        let zero_part = GlmData::builder(separating.as_ref(), &y).build().unwrap();
        assert!(matches!(
            fit(&data, &zero_part, 1e-10, 100),
            Err(Error::Refused(refusal)) if refusal.code() == epistat_core::Concept::Separation
        ));
        let positive = vec![2.0; N];
        let all_positive = GlmData::builder(x.as_ref(), &positive).build().unwrap();
        let error = fit(&all_positive, &all_positive, 1e-10, 100).unwrap_err();
        assert!(matches!(error, Error::Undefined(_)), "{error:?}");
        assert_eq!(error.kind(), ErrorKind::Undefined);
    }
}

#[test]
fn zero_count_predictions_refuse_bad_rows() {
    let x = design();
    let y = counts();
    let data = GlmData::builder(x.as_ref(), &y).build().unwrap();
    let fit = ZeroInfl::new(CountDist::Poisson)
        .fit_data(&data, &data)
        .unwrap();
    assert_rejects_bad_input_with_codes("zero-count predictions", BadInput::code, |bad| {
        if matches!(bad, BadInput::Unsorted | BadInput::Empty) {
            return None;
        }
        let good: Vec<f64> = (0..N).map(|i| x[(i, 1)]).collect();
        let column = bad.column(&good);
        let new = Mat::from_fn(column.len(), 2, |i, j| if j == 0 { 1.0 } else { column[i] });
        Some(fit.predict(new.as_ref(), x.as_ref(), None, None))
    });
    let three = Mat::from_fn(N, 3, |_, _| 1.0);
    assert_input_error("columns", || {
        fit.predict(three.as_ref(), x.as_ref(), None, None)
    });
    assert_input_error("offset", || {
        fit.predict(x.as_ref(), x.as_ref(), Some(&[0.0; 3]), None)
    });
}

#[test]
fn log_binomial_refuses_bad_input() {
    let x = design();
    let y: Vec<f64> = (0..N).map(|i| f64::from(u8::from(i % 3 == 0))).collect();
    for bad in [-0.5, 1.5] {
        let mut y_bad = y.clone();
        y_bad[2] = bad;
        let data = GlmData::builder(x.as_ref(), &y_bad).build().unwrap();
        assert!(matches!(
            LogBinomial::new().fit_data(&data).map_err(Error::from),
            Err(Error::Response { row: 2, .. })
        ));
    }
    let data = GlmData::builder(x.as_ref(), &y).build().unwrap();
    for (tolerance, iterations) in [(0.0, 100), (f64::INFINITY, 100), (1e-10, 0)] {
        assert_input_error("controls", || {
            LogBinomial::new()
                .tolerance(tolerance)
                .max_iterations(iterations)
                .fit_data(&data)
        });
    }
    for value in [0.0, 1.0] {
        let constant = vec![value; N];
        let data = GlmData::builder(x.as_ref(), &constant).build().unwrap();
        assert!(matches!(
            LogBinomial::new().fit_data(&data).map_err(Error::from),
            Err(Error::Undefined(_))
        ));
    }
    // No constant column to place a start inside the space, and none given.
    let slope = Mat::from_fn(N, 1, |i, _| 1.0 + (i % 7) as f64);
    let data = GlmData::builder(slope.as_ref(), &y).build().unwrap();
    assert!(matches!(
        LogBinomial::new().fit_data(&data).map_err(Error::from),
        Err(Error::NoValidStart)
    ));
    let start = [-0.5];
    let data = GlmData::builder(slope.as_ref(), &y)
        .start(&start)
        .build()
        .unwrap();
    assert!(LogBinomial::new().fit_data(&data).is_ok());
}

#[test]
fn quantile_regression_refuses_bad_input() {
    let x = design();
    let y: Vec<f64> = (0..N)
        .map(|i| (i % 7) as f64 * 0.3 + (i % 3) as f64)
        .collect();
    let data = GlmData::builder(x.as_ref(), &y).build().unwrap();
    for tau in [0.0, 1.0, -0.2, f64::NAN] {
        assert_input_error("tau", || OpenProbability::new(tau));
    }
    for (tolerance, iterations) in [(0.0, 100), (f64::NAN, 100), (1e-12, 0)] {
        assert_input_error("controls", || {
            QuantReg::new()
                .tolerance(tolerance)
                .max_iterations(iterations)
                .fit_data(&data)
        });
    }
    let offset = vec![0.1; N];
    let with_offset = GlmData::builder(x.as_ref(), &y)
        .offset(&offset)
        .build()
        .unwrap();
    assert!(matches!(
        QuantReg::new().fit_data(&with_offset).map_err(Error::from),
        Err(Error::Unsupported { .. })
    ));
    let few = Mat::from_fn(2, 2, |i, j| if j == 0 { 1.0 } else { i as f64 });
    let few_data = GlmData::builder(few.as_ref(), &[1.0, 2.0]).build().unwrap();
    assert!(matches!(
        QuantReg::new().fit_data(&few_data).map_err(Error::from),
        Err(Error::Undefined(_))
    ));
}

#[test]
fn conditional_poisson_refuses_bad_input() {
    let x = design();
    let y = counts();
    let codes: Vec<u32> = (0..u32::try_from(N).unwrap()).map(|i| i / 4).collect();
    let groups = Clusters::from_codes(&codes);
    let glm = GlmData::builder(x.as_ref(), &y).build().unwrap();
    let data = ConditionalPoissonData::new(glm, &groups).unwrap();
    assert!(ConditionalPoisson::new().fit_data(&data).is_ok());
    let short = Clusters::from_codes(&codes[..N - 1]);
    assert_input_error("groups", || ConditionalPoissonData::new(glm, &short));
    let mut y_bad = y.clone();
    y_bad[5] = -1.0;
    let bad = GlmData::builder(x.as_ref(), &y_bad).build().unwrap();
    let bad = ConditionalPoissonData::new(bad, &groups).unwrap();
    assert!(matches!(
        ConditionalPoisson::new()
            .fit_data(&bad)
            .map_err(Error::from),
        Err(Error::Response { row: 5, .. })
    ));
    for (tolerance, iterations) in [(0.0, 100), (f64::NAN, 100), (1e-10, 0)] {
        assert_input_error("controls", || {
            ConditionalPoisson::new()
                .tolerance(tolerance)
                .max_iterations(iterations)
                .fit_data(&data)
        });
    }
    // Every group a single row: nothing is left to condition on.
    let singletons = Clusters::from_codes(&(0..u32::try_from(N).unwrap()).collect::<Vec<_>>());
    let data = ConditionalPoissonData::new(glm, &singletons).unwrap();
    assert!(matches!(
        ConditionalPoisson::new()
            .fit_data(&data)
            .map_err(Error::from),
        Err(Error::Undefined(_))
    ));
}
