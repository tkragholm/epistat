//! The diagnostics, predictions, tests and contrasts of a fit refuse bad
//! input with an error, not a panic: new rows with a NaN or an infinity, an
//! offset of the wrong length, data other than the fit's, and requests the
//! fit cannot answer.

use epistat_core::{CaseWeights, Classify, Level};
use epistat_glm::diagnostics::{GoodnessOfFit, Residual};
use epistat_glm::{Error, Family, Fit, Glm, GlmData, Link};
use epistat_linalg::Mat;
use epistat_testkit::{BadInput, assert_rejects_bad_input_with_codes};

const N: usize = 30;

fn design() -> Mat<f64> {
    Mat::from_fn(N, 3, |i, j| match j {
        0 => 1.0,
        1 => (i % 7) as f64 / 3.0,
        _ => f64::from(u8::from(i % 3 == 0)),
    })
}

fn counts() -> Vec<f64> {
    (0..N)
        .map(|i| f64::from(u8::try_from((i * 7) % 5).unwrap()))
        .collect()
}

fn poisson(data: &GlmData<'_>) -> Fit {
    Glm::new(Family::Poisson, Link::Log).fit(data).unwrap()
}

fn code(error: &Error) -> &'static str {
    error.code()
}

#[test]
fn predictions_refuse_bad_rows_and_offsets() {
    let x = design();
    let y = counts();
    let data = GlmData::builder(x.as_ref(), &y).build().unwrap();
    let fit = poisson(&data);
    assert_rejects_bad_input_with_codes("predictions x", BadInput::code, |bad| {
        // No rows, or one row fewer, is a smaller set of new rows.
        if matches!(
            bad,
            BadInput::Empty | BadInput::Mismatched | BadInput::Unsorted
        ) {
            return None;
        }
        let column = bad.column(&(0..N).map(|i| x[(i, 1)]).collect::<Vec<_>>());
        let new = Mat::from_fn(N, 3, |i, j| if j == 1 { column[i] } else { x[(i, j)] });
        Some(fit.predictions(new.as_ref(), None, Level::P95))
    });
    let offset = vec![0.5; N];
    assert_rejects_bad_input_with_codes(
        "predictions offset",
        |bad| match bad {
            BadInput::Empty => "input.length",
            other => other.code(),
        },
        |bad| {
            if bad == BadInput::Unsorted {
                return None;
            }
            Some(fit.predictions(x.as_ref(), Some(&bad.column(&offset)), Level::P95))
        },
    );
    let narrow = Mat::from_fn(4, 2, |_, _| 1.0);
    assert_eq!(
        code(
            &fit.predictions(narrow.as_ref(), None, Level::P95)
                .unwrap_err()
        ),
        "input.length"
    );
    let small = epistat_core::Covariance::from_values(2, &[1.0, 0.0, 0.0, 1.0]).unwrap();
    assert_eq!(
        code(
            &fit.predictions_with(x.as_ref(), None, &small, Level::P95)
                .unwrap_err()
        ),
        "input.length"
    );
}

#[test]
fn diagnostics_refuse_other_data_and_requests_they_cannot_answer() {
    let x = design();
    let y = counts();
    let data = GlmData::builder(x.as_ref(), &y).build().unwrap();
    let fit = poisson(&data);
    let mut other_y = y.clone();
    other_y[3] += 1.0;
    let other = GlmData::builder(x.as_ref(), &other_y).build().unwrap();
    assert!(matches!(
        fit.residuals(&other, Residual::Pearson),
        Err(Error::OtherData)
    ));
    assert!(matches!(fit.leverages(&other), Err(Error::OtherData)));
    assert!(matches!(fit.influence(&other), Err(Error::OtherData)));
    assert!(matches!(
        fit.goodness_of_fit(&other, GoodnessOfFit::Pearson),
        Err(Error::OtherData)
    ));
    let short = Mat::from_fn(N - 1, 3, |i, j| x[(i, j)]);
    let short = GlmData::builder(short.as_ref(), &y[..N - 1])
        .build()
        .unwrap();
    assert_eq!(
        code(&fit.pearson_chi_square(&short).unwrap_err()),
        "input.length"
    );

    // A quasi family has no chi-square reference; the negative binomial no
    // closed-form Anscombe residual.
    let quasi = Glm::new(Family::QuasiPoisson, Link::Log)
        .fit(&data)
        .unwrap();
    assert!(matches!(
        quasi.goodness_of_fit(&data, GoodnessOfFit::Deviance),
        Err(Error::Unsupported { .. })
    ));
    let nb = Glm::new(Family::NegativeBinomial { theta: 2.0 }, Link::Log)
        .fit(&data)
        .unwrap();
    assert!(matches!(
        nb.residuals(&data, Residual::Anscombe),
        Err(Error::Unsupported { .. })
    ));

    // R's influence measures treat weights as prior weights.
    let count = vec![2.0; N];
    let frequency = GlmData::builder(x.as_ref(), &y)
        .case_weights(CaseWeights::frequency(&count).unwrap())
        .build()
        .unwrap();
    let fit = poisson(&frequency);
    assert!(matches!(
        fit.influence(&frequency),
        Err(Error::Unsupported { .. })
    ));
    assert!(fit.leverages(&frequency).is_ok());
}

#[test]
fn a_row_of_weight_zero_has_no_leverage_and_an_exact_fit_no_influence() {
    let x = design();
    let y = counts();
    let mut w = vec![1.0; N];
    w[4] = 0.0;
    let data = GlmData::builder(x.as_ref(), &y)
        .case_weights(CaseWeights::new(&w).unwrap())
        .build()
        .unwrap();
    let fit = poisson(&data);
    let influence = fit.influence(&data).unwrap();
    assert_eq!(influence.leverage[4], None);
    assert_eq!(influence.cooks_distance[4], None);
    assert_eq!(fit.residuals(&data, Residual::Deviance).unwrap()[4], 0.0);
    let sum: f64 = influence.leverage.iter().flatten().sum();
    assert!((sum - 3.0).abs() < 1e-12, "the leverages add to the rank");

    // A Gaussian model with as many rows as columns fits exactly: no
    // dispersion, so no leverage can be formed from the covariance.
    let x = Mat::from_fn(3, 3, |i, j| if i == j { 1.0 } else { 0.0 });
    let y = [1.0, 2.0, 3.0];
    let data = GlmData::builder(x.as_ref(), &y).build().unwrap();
    let fit = Glm::new(Family::Gaussian, Link::Identity)
        .fit(&data)
        .unwrap();
    assert!(matches!(fit.influence(&data), Err(Error::Undefined(_))));
}

#[test]
fn nested_tests_refuse_fits_that_are_not_nested_or_not_of_the_same_rows() {
    use epistat_glm::nested::{NestedTest, compare};
    let x = design();
    let y = counts();
    let x0 = Mat::from_fn(N, 2, |i, j| x[(i, j)]);
    let d0 = GlmData::builder(x0.as_ref(), &y).build().unwrap();
    let d1 = GlmData::builder(x.as_ref(), &y).build().unwrap();
    let (m0, m1) = (poisson(&d0), poisson(&d1));
    assert!(compare(&m0, &d0, &m1, &d1, NestedTest::ChiSquare).is_ok());
    // The wrong order, and a family the other fit does not have.
    assert!(matches!(
        compare(&m1, &d1, &m0, &d0, NestedTest::ChiSquare),
        Err(Error::Invalid(_))
    ));
    let quasi = Glm::new(Family::QuasiPoisson, Link::Log).fit(&d1).unwrap();
    assert!(matches!(
        compare(&m0, &d0, &quasi, &d1, NestedTest::ChiSquare),
        Err(Error::Invalid(_))
    ));
    // A smaller column that is not in the larger design.
    let other = Mat::from_fn(N, 2, |i, j| if j == 0 { 1.0 } else { (i % 4) as f64 });
    let d_other = GlmData::builder(other.as_ref(), &y).build().unwrap();
    let m_other = poisson(&d_other);
    assert!(matches!(
        compare(&m_other, &d_other, &m1, &d1, NestedTest::ChiSquare),
        Err(Error::Invalid(_))
    ));
    // Another response, and other weights.
    let mut y2 = y.clone();
    y2[0] += 1.0;
    let d2 = GlmData::builder(x0.as_ref(), &y2).build().unwrap();
    let m2 = poisson(&d2);
    assert!(matches!(
        compare(&m2, &d2, &m1, &d1, NestedTest::ChiSquare),
        Err(Error::OtherData)
    ));
    let w = vec![2.0; N];
    let dw = GlmData::builder(x0.as_ref(), &y)
        .case_weights(CaseWeights::new(&w).unwrap())
        .build()
        .unwrap();
    let mw = poisson(&dw);
    assert!(matches!(
        compare(&mw, &dw, &m1, &d1, NestedTest::ChiSquare),
        Err(Error::OtherData)
    ));
    // A fit with its data swapped, and F with a fixed dispersion.
    assert!(matches!(
        compare(&m0, &d1, &m1, &d1, NestedTest::ChiSquare),
        Err(Error::Input(_))
    ));
    assert!(matches!(
        compare(&m0, &d0, &m1, &d1, NestedTest::F),
        Err(Error::Unsupported { .. })
    ));
    assert!(matches!(
        m1.drop1(&d1, NestedTest::F),
        Err(Error::Unsupported { .. })
    ));

    // Term labels, one per column.
    assert_eq!(
        code(
            &GlmData::builder(x.as_ref(), &y)
                .terms(&["(Intercept)", "a"])
                .build()
                .unwrap_err()
        ),
        "input.length"
    );
    let sampling = GlmData::builder(x.as_ref(), &y)
        .case_weights(CaseWeights::sampling(&w).unwrap())
        .build()
        .unwrap();
    let ms = poisson(&sampling);
    assert!(matches!(
        ms.drop1(&sampling, NestedTest::ChiSquare),
        Err(Error::Unsupported { .. })
    ));
}

#[test]
fn the_dispersion_test_takes_poisson_fits_of_their_own_data_only() {
    use epistat_glm::overdispersion::{Alternative, Trafo, dispersion_test};
    let x = design();
    let y = counts();
    let data = GlmData::builder(x.as_ref(), &y).build().unwrap();
    let fit = poisson(&data);
    assert!(dispersion_test(&fit, &data, Trafo::Quadratic, Alternative::Greater).is_ok());
    let quasi = Glm::new(Family::QuasiPoisson, Link::Log)
        .fit(&data)
        .unwrap();
    assert!(matches!(
        dispersion_test(&quasi, &data, Trafo::None, Alternative::Greater),
        Err(Error::Unsupported { .. })
    ));
    let mut other_y = y.clone();
    other_y[0] += 2.0;
    let other = GlmData::builder(x.as_ref(), &other_y).build().unwrap();
    assert!(matches!(
        dispersion_test(&fit, &other, Trafo::Linear, Alternative::TwoSided),
        Err(Error::OtherData)
    ));
    let count = vec![2.0; N];
    let frequency = GlmData::builder(x.as_ref(), &y)
        .case_weights(CaseWeights::frequency(&count).unwrap())
        .build()
        .unwrap();
    let fit = poisson(&frequency);
    assert!(matches!(
        dispersion_test(&fit, &frequency, Trafo::Linear, Alternative::Less),
        Err(Error::Unsupported { .. })
    ));
}

#[test]
fn tests_and_combinations_refuse_unknown_repeated_and_aliased_names() {
    use epistat_glm::hypotheses::{Variance, WaldReference};
    let x = Mat::from_fn(N, 4, |i, j| match j {
        3 => 2.0 * ((i % 7) as f64 / 3.0),
        _ => design()[(i, j)],
    });
    let y = counts();
    let names = ["(Intercept)", "a", "b", "twice a"];
    let data = GlmData::builder(x.as_ref(), &y)
        .names(&names)
        .build()
        .unwrap();
    let fit = poisson(&data);
    assert_eq!(fit.coefficients[3], None);
    let model = Variance::Model;
    let chi = WaldReference::ChiSquare;
    assert!(fit.wald_test(&data, &["a", "b"], model, chi).is_ok());
    assert_eq!(
        code(&fit.wald_test(&data, &["a", "c"], model, chi).unwrap_err()),
        "input.domain"
    );
    assert_eq!(
        code(&fit.wald_test(&data, &["a", "a"], model, chi).unwrap_err()),
        "input.duplicate"
    );
    assert!(matches!(
        fit.wald_test(&data, &["twice a"], model, chi),
        Err(Error::Aliased { column: 3 })
    ));
    assert_eq!(
        code(&fit.linear_hypothesis(&data, &[], model, chi).unwrap_err()),
        "input.empty"
    );
    let combination: [&[(&str, f64)]; 1] = [&[("a", f64::NAN)]];
    assert_eq!(
        code(
            &fit.linear_combinations(&data, &combination, model, Level::P95)
                .unwrap_err()
        ),
        "input.not_finite"
    );
    let mut other_y = y.clone();
    other_y[1] += 1.0;
    let other = GlmData::builder(x.as_ref(), &other_y)
        .names(&names)
        .build()
        .unwrap();
    assert!(matches!(
        fit.wald_test(&other, &["a"], model, chi),
        Err(Error::OtherData)
    ));
    // Two combinations that are the same make L V L' singular.
    let same: [&[(&str, f64)]; 2] = [&[("a", 1.0)], &[("a", 2.0)]];
    assert!(matches!(
        fit.linear_hypothesis(&data, &same, model, chi),
        Err(Error::Inference(_))
    ));
}
