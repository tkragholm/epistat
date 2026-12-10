//! The functions of the crate that can refuse their input refuse an empty,
//! short, NaN or infinite column with an `Input` error and the code of the
//! shared check, through `epistat_testkit::assert_rejects_bad_input_with_codes`.
//! Order does not matter to any of them, so `Unsorted` is not tried. The
//! other functions return `None` where their value is undefined, NaN input
//! included, and the distribution functions of `dist` return NaN for a
//! parameter outside the domain, as R's do; neither is checked here. The
//! distribution objects of `dist` refuse a parameter that is NaN or infinite
//! with a domain error.

use epistat_core::Classify;
use epistat_core::Concept;
use epistat_core::{CaseWeights, Probability};
use epistat_stats::Error;
use epistat_stats::cluster::{KMeansAlgorithm, kmeans};
use epistat_stats::dist::{Beta, ChiSquared, FisherF, Gamma, Normal, Poisson, StudentT};
use epistat_stats::engine::ttest::{one_sample, paired, two_sample};
use epistat_stats::ttest::{TTest, TTestVariance as Variance};
use epistat_stats::weighted::{WeightLimits, effective_sample_size, try_mean, try_variance};
use epistat_testkit::{BadInput, assert_rejects_bad_input_with_codes};

const WEIGHTS: [f64; 6] = [1.0, 0.5, 2.0, 1.5, 0.25, 1.0];

/// The code of a bad column that stands alone.
fn single(bad: BadInput) -> Concept {
    bad.code()
}

/// The code of a bad column among several: an empty column differs in length
/// from the others, so it is a length error.
fn several(bad: BadInput) -> Concept {
    match bad {
        BadInput::Empty => Concept::Length,
        other => other.code(),
    }
}

/// The kinds that spoil one of several columns; order does not matter.
fn columns(bad: BadInput) -> bool {
    !matches!(bad, BadInput::Unsorted)
}

/// The kinds that spoil the one column an entry point takes.
fn one(bad: BadInput) -> bool {
    matches!(bad, BadInput::Empty | BadInput::Nan | BadInput::Infinite)
}

#[test]
fn weights_are_refused_when_empty_or_not_finite() {
    // No weights have no effective sample size, which is `None`.
    assert_rejects_bad_input_with_codes("effective_sample_size", single, |bad| {
        matches!(bad, BadInput::Nan | BadInput::Infinite)
            .then(|| effective_sample_size(&bad.column(&WEIGHTS)))
    });
    // An empty column is weights for no rows, which the estimator refuses.
    assert_rejects_bad_input_with_codes("CaseWeights", single, |bad| {
        matches!(bad, BadInput::Nan | BadInput::Infinite)
            .then(|| CaseWeights::new(&bad.column(&WEIGHTS)).map(|_| ()))
    });
    assert!(CaseWeights::new(&[]).is_ok());
    let weights = CaseWeights::new(&WEIGHTS).unwrap();
    assert_rejects_bad_input_with_codes("try_mean values", single, |bad| {
        one(bad).then(|| try_mean(&bad.column(&WEIGHTS), None))
    });
    assert_rejects_bad_input_with_codes("try_mean weighted values", several, |bad| {
        columns(bad).then(|| try_mean(&bad.column(&WEIGHTS), Some(weights)))
    });
    assert_rejects_bad_input_with_codes("try_variance values", several, |bad| {
        columns(bad).then(|| try_variance(&bad.column(&WEIGHTS), Some(weights)))
    });
    assert_rejects_bad_input_with_codes("WeightLimits::apply", single, |bad| {
        one(bad).then(|| WeightLimits::p99().apply(&bad.column(&WEIGHTS)))
    });
    // A bound outside [0, 1], NaN and an infinity included, is a domain error.
    assert_rejects_bad_input_with_codes(
        "Probability::new, the bounds' type",
        |_| Concept::Domain,
        |bad| {
            matches!(bad, BadInput::Nan | BadInput::Infinite)
                .then(|| Probability::new(bad.column(&[0.05])[0]))
        },
    );
}

#[test]
fn kmeans_refuses_bad_points_and_starts() {
    // Six points in one dimension and two starting centres.
    let points = [0.1, 0.2, 0.15, 3.0, 3.2, 2.9];
    let start = [0.0, 3.0];
    assert_rejects_bad_input_with_codes("kmeans points", single, |bad| {
        one(bad).then(|| kmeans(&bad.column(&points), 1, &start, KMeansAlgorithm::Lloyd, 10))
    });
    assert_rejects_bad_input_with_codes(
        "kmeans start",
        |bad| match bad {
            BadInput::Nan | BadInput::Infinite => Concept::NotFinite,
            // No starting centres ask for no clusters, outside 1 to the
            // number of points.
            _ => Concept::Domain,
        },
        |bad| one(bad).then(|| kmeans(&points, 1, &bad.column(&start), KMeansAlgorithm::Lloyd, 10)),
    );
}

#[test]
fn distribution_objects_refuse_parameters_that_are_not_finite() {
    let spoiled = |bad: BadInput| {
        matches!(bad, BadInput::Nan | BadInput::Infinite).then(|| bad.column(&[2.0])[0])
    };
    let domain = |_| Concept::Domain;
    assert_rejects_bad_input_with_codes("Normal::new mean", domain, |bad| {
        spoiled(bad).map(|v| Normal::new(v, 1.0))
    });
    assert_rejects_bad_input_with_codes("Normal::new sd", domain, |bad| {
        spoiled(bad).map(|v| Normal::new(0.0, v))
    });
    assert_rejects_bad_input_with_codes("StudentT::new", domain, |bad| {
        spoiled(bad).map(StudentT::new)
    });
    assert_rejects_bad_input_with_codes("ChiSquared::new", domain, |bad| {
        spoiled(bad).map(ChiSquared::new)
    });
    assert_rejects_bad_input_with_codes("FisherF::new", domain, |bad| {
        spoiled(bad).map(|v| FisherF::new(3.0, v))
    });
    assert_rejects_bad_input_with_codes("Gamma::with_rate", domain, |bad| {
        spoiled(bad).map(|v| Gamma::with_rate(v, 1.0))
    });
    assert_rejects_bad_input_with_codes("Gamma::with_scale", domain, |bad| {
        spoiled(bad).map(|v| Gamma::with_scale(1.0, v))
    });
    assert_rejects_bad_input_with_codes("Beta::new", domain, |bad| {
        spoiled(bad).map(|v| Beta::new(v, 1.0))
    });
    assert_rejects_bad_input_with_codes("Poisson::new", domain, |bad| {
        spoiled(bad).map(Poisson::new)
    });
}

#[test]
fn t_tests_refuse_short_or_non_finite_samples_and_constant_data() {
    const X: [f64; 6] = [5.1, 4.9, 5.6, 5.8, 6.0, 5.3];
    const Y: [f64; 5] = [4.2, 4.8, 4.4, 5.0, 4.1];
    let options = TTest::new();
    // An empty sample is shorter than the two values a variance needs.
    assert_rejects_bad_input_with_codes("one_sample", several, |bad| {
        one(bad).then(|| one_sample(&options, &bad.column(&X)))
    });
    assert_rejects_bad_input_with_codes("paired", several, |bad| {
        columns(bad).then(|| paired(&options, &bad.column(&X), &X))
    });
    // The two samples may differ in length.
    for variance in [Variance::Welch, Variance::Pooled] {
        assert_rejects_bad_input_with_codes("two_sample", several, |bad| {
            one(bad).then(|| two_sample(&options.clone().variance(variance), &X, &bad.column(&Y)))
        });
    }
    let code = |r: Result<_, Error>| r.unwrap_err().code();
    assert_eq!(code(one_sample(&options, &[1.0])), Concept::Length);
    assert_eq!(
        code(two_sample(
            &options.clone().variance(Variance::Welch),
            &X,
            &[1.0]
        )),
        Concept::Length
    );
    assert!(two_sample(&options.clone().variance(Variance::Pooled), &X, &[1.0]).is_ok());
    assert_eq!(
        code(two_sample(
            &options.clone().variance(Variance::Pooled),
            &[1.0],
            &[2.0]
        )),
        Concept::Length
    );
    let constant = |r: Result<_, Error>| matches!(r, Err(Error::Constant { .. }));
    assert_eq!(code(one_sample(&options, &[3.0; 4])), Concept::Undefined);
    assert!(constant(one_sample(&options, &[3.0; 4])));
    assert!(constant(paired(&options, &X, &X)));
    assert!(constant(two_sample(
        &options.clone().variance(Variance::Welch),
        &[2.0; 3],
        &[1.0; 4]
    )));
    for null in [f64::NAN, f64::INFINITY] {
        let options = TTest::new().mu(null);
        assert_eq!(code(one_sample(&options, &X)), Concept::Domain);
        assert_eq!(
            code(two_sample(
                &options.clone().variance(Variance::Pooled),
                &X,
                &Y
            )),
            Concept::Domain
        );
    }
}
