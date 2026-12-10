//! Each method of a fit that reads its table gives the bits of its engine
//! form on the view of the same design.

use epistat_core::covariance::Vcov;
use epistat_core::{Bootstrap, Level, Seed, Table};
use epistat_glm::calibration::Grouping;
use epistat_glm::engine::GlmData;
use epistat_glm::nested::NestedTest;
use epistat_glm::profile::Profile;
use epistat_glm::wild::{Hypothesis, WildBootstrap};
use epistat_glm::{Error, Family, Glm, GoodnessOfFit, Link, Residual, WaldReference, WaldVcov};
use epistat_inference::Clusters;
use epistat_kernels::math;
use epistat_linalg::Mat;
use epistat_linalg::design::Terms;
use epistat_testkit::SplitMix64;

const NAMES: [&str; 3] = ["(Intercept)", "x1", "x2"];

struct Sample {
    x1: Vec<f64>,
    x2: Vec<f64>,
    count: Vec<f64>,
    event: Vec<f64>,
    level: Vec<f64>,
    school: Vec<u32>,
}

fn sample() -> Sample {
    let n = 240;
    let mut rng = SplitMix64::new(11);
    let x1: Vec<f64> = (0..n).map(|_| rng.unit() * 2.0 - 1.0).collect();
    let x2: Vec<f64> = (0..n).map(|_| rng.unit()).collect();
    let count = (0..n)
        .map(|i| (math::exp(0.4 + 0.5 * x1[i] - 0.3 * x2[i]) * 2.0 * rng.unit()).floor())
        .collect();
    let event = (0..n)
        .map(|i| f64::from(u8::from(rng.unit() < math::expit(0.6 * x1[i]))))
        .collect();
    let level = (0..n)
        .map(|i| 1.0 + 0.3 * x1[i] + 0.2 * x2[i] + rng.unit())
        .collect();
    let school = (0..n).map(|i| u32::try_from(i / 20).unwrap()).collect();
    Sample {
        x1,
        x2,
        count,
        event,
        level,
        school,
    }
}

fn same<T: core::fmt::Debug>(table: T, engine: T, label: &str) {
    assert_eq!(format!("{table:?}"), format!("{engine:?}"), "{label}");
}

#[test]
fn every_table_door_is_its_engine_form() {
    let s = sample();
    let table = Table::builder()
        .col("x1", &s.x1)
        .col("x2", &s.x2)
        .col("count", &s.count)
        .col("event", &s.event)
        .col("level", &s.level)
        .col("school", &s.school)
        .build()
        .unwrap();
    let terms = Terms::new().numeric("x1").numeric("x2");
    let x = Mat::from_fn(s.x1.len(), 3, |i, j| match j {
        0 => 1.0,
        1 => s.x1[i],
        _ => s.x2[i],
    });
    let clusters = Clusters::from_codes(&s.school);

    let spec = Glm::poisson(Link::Log)
        .outcome("count")
        .terms(terms.clone())
        .cluster("school");
    let fit = spec.fit(&table).unwrap();
    let data = GlmData::builder(x.as_ref(), &s.count)
        .names(&NAMES)
        .terms(&NAMES)
        .build()
        .unwrap();
    let engine = Glm::new(Family::Poisson, Link::Log)
        .fit_data(&data)
        .unwrap();
    same(fit.estimates(), engine.estimates(), "estimates");
    let form = *spec.get_sandwich();

    assert!(matches!(
        fit.sandwich(&table, Vcov::ModelBased),
        Err(Error::Unsupported { .. })
    ));
    same(
        fit.sandwich(&table, Vcov::Robust).unwrap(),
        engine.sandwich_data(&data, None, form).unwrap(),
        "sandwich",
    );
    same(
        fit.sandwich(&table, Vcov::Cluster).unwrap(),
        engine.sandwich_data(&data, Some(&clusters), form).unwrap(),
        "clustered sandwich",
    );
    // The table form also carries the design's term groups.
    let robust = fit
        .robust_coefficients(&table, Vcov::Cluster, Level::P95)
        .unwrap();
    let robust_data = engine
        .robust_coefficients_data(&data, Some(&clusters), form, Level::P95)
        .unwrap();
    same(robust.terms(), robust_data.terms(), "robust coefficients");
    same(
        robust.covariance(),
        robust_data.covariance(),
        "robust coefficients",
    );
    assert_eq!(robust.groups().len(), 3);
    for (vcov, wald) in [
        (Vcov::ModelBased, WaldVcov::ModelBased),
        (Vcov::Robust, WaldVcov::Robust(form)),
        (Vcov::Cluster, WaldVcov::Cluster(&clusters, form)),
    ] {
        let label = format!("{vcov:?}");
        same(
            fit.wald_test(&table, &["x1", "x2"], vcov, WaldReference::ChiSquare)
                .unwrap(),
            engine
                .wald_test_data(&data, &["x1", "x2"], wald, WaldReference::ChiSquare)
                .unwrap(),
            &label,
        );
        let combinations: [&[(&str, f64)]; 1] = [&[("x1", 1.0), ("x2", -1.0)]];
        same(
            fit.linear_hypothesis(&table, &combinations, vcov, WaldReference::F)
                .unwrap(),
            engine
                .linear_hypothesis_data(&data, &combinations, wald, WaldReference::F)
                .unwrap(),
            &label,
        );
        same(
            fit.linear_combinations(&table, &combinations, vcov, Level::P95)
                .unwrap(),
            engine
                .linear_combinations_data(&data, &combinations, wald, Level::P95)
                .unwrap(),
            &label,
        );
    }
    same(
        fit.glance_with(&table).unwrap(),
        engine.glance_with_data(&data).unwrap(),
        "glance",
    );
    same(
        fit.pearson_chi_square(&table).unwrap(),
        engine.pearson_chi_square_data(&data).unwrap(),
        "pearson",
    );
    same(
        fit.goodness_of_fit(&table, GoodnessOfFit::Deviance)
            .unwrap(),
        engine
            .goodness_of_fit_data(&data, GoodnessOfFit::Deviance)
            .unwrap(),
        "goodness of fit",
    );
    same(
        fit.residuals(&table, Residual::Deviance).unwrap(),
        engine.residuals_data(&data, Residual::Deviance).unwrap(),
        "residuals",
    );
    same(
        fit.leverages(&table).unwrap(),
        engine.leverages_data(&data).unwrap(),
        "leverages",
    );
    same(
        fit.influence(&table).unwrap(),
        engine.influence_data(&data).unwrap(),
        "influence",
    );
    same(
        fit.drop1(&table, NestedTest::ChiSquare).unwrap().terms,
        engine
            .drop1_data(&data, NestedTest::ChiSquare)
            .unwrap()
            .terms,
        "drop1",
    );
    let profile = Profile::default();
    same(
        fit.profile_interval(&table, "x1", &profile).unwrap(),
        engine.profile_interval_data(&data, 1, &profile).unwrap(),
        "profile interval",
    );
    assert!(fit.profile_interval(&table, "x3", &profile).is_err());
    same(
        fit.profile_intervals(&table, &profile).unwrap(),
        engine.profile_intervals_data(&data, &profile).unwrap(),
        "profile intervals",
    );
    same(
        fit.scores(&table).unwrap(),
        engine.scores_data(&data).unwrap(),
        "scores",
    );
    same(
        fit.bread(&table).unwrap(),
        engine.bread_data(&data).unwrap(),
        "bread",
    );
    same(
        fit.influence_functions(&table).unwrap(),
        engine.influence_functions_data(&data).unwrap(),
        "influence functions",
    );
    same(
        fit.coefficient_influence(&table)
            .unwrap()
            .variance(None)
            .unwrap(),
        engine
            .coefficient_influence_data(&data)
            .unwrap()
            .variance(None)
            .unwrap(),
        "coefficient influence",
    );

    // Hosmer and Lemeshow's test of a logistic fit.
    let spec = Glm::binomial(Link::Logit)
        .outcome("event")
        .terms(terms.clone());
    let fit = spec.fit(&table).unwrap();
    let data = GlmData::builder(x.as_ref(), &s.event)
        .names(&NAMES)
        .build()
        .unwrap();
    let engine = Glm::new(Family::Binomial, Link::Logit)
        .fit_data(&data)
        .unwrap();
    same(
        fit.hosmer_lemeshow(&table, Grouping::Quantiles(10))
            .unwrap(),
        engine
            .hosmer_lemeshow_data(&data, Grouping::Quantiles(10))
            .unwrap(),
        "hosmer lemeshow",
    );

    // The wild cluster bootstrap of least squares, over the cluster role.
    let spec = Glm::gaussian(Link::Identity)
        .outcome("level")
        .terms(terms.clone());
    let fit = spec.fit(&table).unwrap();
    let hypothesis = Hypothesis::Coefficient {
        column: 1,
        value: 0.0,
    };
    let options = WildBootstrap::new(Bootstrap::new(999, Seed(3)));
    assert!(matches!(
        fit.wild_bootstrap(&table, &hypothesis, &options),
        Err(Error::Input(_))
    ));
    let fit = spec.cluster("school").fit(&table).unwrap();
    let data = GlmData::builder(x.as_ref(), &s.level)
        .names(&NAMES)
        .build()
        .unwrap();
    let engine = Glm::new(Family::Gaussian, Link::Identity)
        .fit_data(&data)
        .unwrap();
    same(
        fit.wild_bootstrap(&table, &hypothesis, &options).unwrap(),
        engine
            .wild_bootstrap_data(&data, &s.school, &hypothesis, &options)
            .unwrap(),
        "wild bootstrap",
    );
}
