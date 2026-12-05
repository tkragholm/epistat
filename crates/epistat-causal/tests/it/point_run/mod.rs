//! The point-treatment estimators on the simulated data of `sim`, flattened
//! for the thread and golden tests.

use crate::sim;

use epistat_causal::balance::{OutcomeOptions, WeightVariance};
use epistat_causal::gcomputation::{
    GcomputationInput, GcomputationOptions, RegressionForm, gcomputation_glm, regression_dr_glm,
};
use epistat_causal::ipw::{PropensityInput, PropensityOptions, propensity_weights};
use epistat_causal::{CaseWeights, Contrast, Estimand, Influence};
use epistat_glm::Family;
use epistat_linalg::Mat;

/// The designs with the treatment set to 1 and 0: intercept, treatment, the
/// two covariates and the product of the treatment and the first.
pub fn designs(s: &sim::Simulated) -> (Mat<f64>, Mat<f64>) {
    let design = |a: f64| {
        Mat::from_fn(s.y.len(), 5, |i, j| {
            [1.0, a, s.x[(i, 1)], s.x[(i, 2)], a * s.x[(i, 1)]][j]
        })
    };
    (design(1.0), design(0.0))
}

/// The estimates of a contrast and the influences of its means.
pub fn flatten(contrast: &Contrast, influence: &Influence) -> Vec<f64> {
    let mut out = Vec::new();
    for e in [contrast.mean1, contrast.mean0, contrast.difference]
        .into_iter()
        .chain(contrast.ratio)
    {
        sim::push_estimate(&mut out, &e);
    }
    out.extend(influence.column(0));
    out.extend(influence.column(1));
    out
}

/// G-computation for each estimand, with case weights and clusters.
pub fn gcomputation(s: &sim::Simulated) -> Vec<f64> {
    let (x1, x0) = designs(s);
    let input = GcomputationInput {
        outcome: &s.y,
        treatment: &s.a,
        treated_design: x1.as_ref(),
        control_design: x0.as_ref(),
        weight: Some(CaseWeights::new(&s.weight).expect("weights")),
        cluster: Some(&s.cluster),
    };
    let mut out = Vec::new();
    for estimand in [Estimand::Ate, Estimand::Att, Estimand::Atc] {
        let r = gcomputation_glm(
            &input,
            Family::Binomial,
            &GcomputationOptions {
                estimand,
                ..GcomputationOptions::default()
            },
        )
        .unwrap();
        out.extend(&r.coefficients);
        out.extend(flatten(&r.contrast, &r.influence));
    }
    out
}

/// The Hájek means for each estimand, with both variances.
pub fn ipw(s: &sim::Simulated) -> Vec<f64> {
    let mut out = Vec::new();
    for estimand in [Estimand::Ate, Estimand::Att, Estimand::Atc, Estimand::Ato] {
        let w = propensity_weights(
            &PropensityInput {
                treatment: &s.a,
                design: s.x.as_ref(),
                weight: Some(CaseWeights::new(&s.weight).expect("weights")),
            },
            &PropensityOptions {
                estimand,
                ..PropensityOptions::default()
            },
        )
        .unwrap();
        out.extend(w.weights());
        for variance in [WeightVariance::Estimated, WeightVariance::Fixed] {
            let r = w
                .mean_difference(
                    &s.y,
                    Some(&s.cluster),
                    &OutcomeOptions {
                        variance,
                        ..OutcomeOptions::default()
                    },
                )
                .unwrap();
            out.extend(flatten(&r.contrast, &r.influence));
        }
    }
    out
}

/// The two regression forms of the doubly robust estimator for each estimand,
/// with case weights and clusters.
pub fn regression_dr(s: &sim::Simulated) -> Vec<f64> {
    let (x1, x0) = designs(s);
    let input = GcomputationInput {
        outcome: &s.y,
        treatment: &s.a,
        treated_design: x1.as_ref(),
        control_design: x0.as_ref(),
        weight: Some(CaseWeights::new(&s.weight).expect("weights")),
        cluster: Some(&s.cluster),
    };
    let mut out = Vec::new();
    for form in [RegressionForm::Weighted, RegressionForm::CleverCovariates] {
        for estimand in [Estimand::Ate, Estimand::Att, Estimand::Atc] {
            let r = regression_dr_glm(
                &input,
                s.x.as_ref(),
                Family::Binomial,
                form,
                &GcomputationOptions {
                    estimand,
                    ..GcomputationOptions::default()
                },
            )
            .unwrap();
            out.extend(&r.coefficients);
            out.extend(flatten(&r.contrast, &r.influence));
        }
    }
    out
}
