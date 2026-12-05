//! Properties and refusals of the point-treatment estimators.

use crate::point_data;

use epistat_causal::gcomputation::{GcomputationInput, GcomputationOptions, gcomputation_glm};
use epistat_causal::{Error, Estimand};
use epistat_core::{Classify, Level, Tidy, VarianceKind};
use epistat_glm::{Family, Glm, GlmData, Link};
use epistat_linalg::Mat;

fn input<'a>(
    d: &'a point_data::Data,
    designs: &'a (Mat<f64>, Mat<f64>),
    outcome: &'a [f64],
) -> GcomputationInput<'a> {
    GcomputationInput {
        outcome,
        treatment: &d.treatment,
        treated_design: designs.0.as_ref(),
        control_design: designs.1.as_ref(),
        weight: None,
        cluster: None,
    }
}

#[test]
fn a_linear_model_without_interaction_gives_its_treatment_coefficient() {
    // With an identity link and no product of the treatment, every person's
    // two predictions differ by the treatment's coefficient.
    let d = point_data::load();
    let design = |a: f64| Mat::from_fn(d.n, 4, |i, j| [1.0, a, d.x1[i], d.x2[i]][j]);
    let designs = (design(1.0), design(0.0));
    for estimand in [Estimand::Ate, Estimand::Att, Estimand::Atc] {
        let r = gcomputation_glm(
            &input(&d, &designs, &d.gaussian),
            Family::Gaussian,
            &GcomputationOptions {
                estimand,
                ..GcomputationOptions::default()
            },
        )
        .unwrap();
        let b = r.coefficients[1];
        let got = r.contrast.difference.estimate;
        // The means are compensated sums of n predictions each.
        let tol = 32.0 * d.n as f64 * f64::EPSILON * r.contrast.mean1.estimate.abs();
        assert!((got - b).abs() <= tol, "{estimand}: {got} against {b}");
    }
}

#[test]
fn the_coefficients_are_those_of_the_glm_on_the_observed_design() {
    let d = point_data::load();
    let designs = (d.interaction_design(1.0), d.interaction_design(0.0));
    let r = gcomputation_glm(
        &input(&d, &designs, &d.binary),
        Family::Binomial,
        &GcomputationOptions::default(),
    )
    .unwrap();
    let x = Mat::from_fn(d.n, 5, |i, j| {
        if d.treatment[i] {
            designs.0[(i, j)]
        } else {
            designs.1[(i, j)]
        }
    });
    let data = GlmData::builder(x.as_ref(), &d.binary).build().unwrap();
    let fit = Glm::new(Family::Binomial, Link::Logit).fit(&data).unwrap();
    for (g, w) in r.coefficients.iter().zip(fit.coefficients.iter().flatten()) {
        // R's rule stops a step before the root; the step is below 1e-6
        // relative on these data.
        assert!((g - w).abs() <= 1e-6 * w.abs().max(1.0), "{g} against {w}");
    }
}

#[test]
fn the_table_of_the_two_means_reproduces_the_contrast() {
    let d = point_data::load();
    let designs = (d.interaction_design(1.0), d.interaction_design(0.0));
    let r = gcomputation_glm(
        &input(&d, &designs, &d.binary),
        Family::Binomial,
        &GcomputationOptions::default(),
    )
    .unwrap();
    let table = r.tidy().expect("table");
    assert_eq!(table.variance(), VarianceKind::Robust);
    let mean1 = table.get("mean1").and_then(|t| t.estimate).expect("mean1");
    let mean0 = table.get("mean0").and_then(|t| t.estimate).expect("mean0");
    assert_eq!(mean1, r.contrast.mean1);
    assert_eq!(mean0, r.contrast.mean0);
    assert!(
        r.coefficients(Level::default(), VarianceKind::ModelBased)
            .is_err()
    );
}

#[test]
fn gcomputation_refuses_what_it_cannot_estimate() {
    let d = point_data::load();
    let designs = (d.interaction_design(1.0), d.interaction_design(0.0));
    let good = input(&d, &designs, &d.binary);
    let run = |input: &GcomputationInput<'_>, family: Family, estimand: Estimand| {
        gcomputation_glm(
            input,
            family,
            &GcomputationOptions {
                estimand,
                ..GcomputationOptions::default()
            },
        )
        .unwrap_err()
    };
    assert_eq!(
        run(&good, Family::Gamma, Estimand::Ate).code(),
        "causal.invalid"
    );
    assert_eq!(
        run(&good, Family::Binomial, Estimand::Ato).code(),
        "causal.invalid"
    );
    let narrow = Mat::from_fn(d.n, 4, |i, j| designs.1[(i, j)]);
    let other = GcomputationInput {
        control_design: narrow.as_ref(),
        ..good
    };
    assert_eq!(
        run(&other, Family::Binomial, Estimand::Ate).code(),
        "input.length"
    );
    let everyone = vec![true; d.n];
    let one_arm = GcomputationInput {
        treatment: &everyone,
        ..good
    };
    assert!(matches!(
        run(&one_arm, Family::Binomial, Estimand::Ate),
        Error::Invalid {
            what: "treatment",
            ..
        }
    ));
    let mut bad = d.binary.clone();
    bad[3] = f64::NAN;
    let nan = GcomputationInput {
        outcome: &bad,
        ..good
    };
    assert_eq!(
        run(&nan, Family::Binomial, Estimand::Ate).code(),
        "input.not_finite"
    );
    let empty = Mat::<f64>::zeros(0, 5);
    let none = GcomputationInput {
        outcome: &[],
        treatment: &[],
        treated_design: empty.as_ref(),
        control_design: empty.as_ref(),
        weight: None,
        cluster: None,
    };
    assert_eq!(
        run(&none, Family::Binomial, Estimand::Ate).code(),
        "input.empty"
    );
    // The product column of the treatment and x1 repeated makes the design
    // aliased.
    let aliased = |a: f64| {
        Mat::from_fn(d.n, 6, |i, j| {
            if j < 5 {
                designs.0[(i, j)] * if j == 1 || j == 4 { a } else { 1.0 }
            } else {
                a * d.x1[i]
            }
        })
    };
    let pair = (aliased(1.0), aliased(0.0));
    assert_eq!(
        run(
            &input(&d, &pair, &d.binary),
            Family::Binomial,
            Estimand::Ate
        )
        .code(),
        "causal.aliased"
    );
}
