//! Properties and refusals of the point-treatment estimators.

use crate::point_data;

use epistat_causal::aipw::{AipwInput, AipwOptions, GlmInput, aipw, aipw_glm};
use epistat_causal::balancing::{OutcomeOptions, WeightVariance};
use epistat_causal::gcomputation::{
    GcomputationInput, GcomputationOptions, RegressionForm, gcomputation_glm, regression_dr_glm,
};
use epistat_causal::ipw::{PropensityInput, PropensityOptions, propensity_weights};
use epistat_causal::positivity::{
    CellInput, OverlapInput, OverlapOptions, empty_cells, propensity_overlap,
};
use epistat_causal::{CaseWeights, Error, Estimand, ProbabilityBounds};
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

fn covariates(d: &point_data::Data) -> Mat<f64> {
    Mat::from_fn(d.n, 3, |i, j| [1.0, d.x1[i], d.x2[i]][j])
}

#[test]
fn overlap_weights_balance_the_covariates_of_the_propensity_model() {
    // The logistic score equations with an intercept give sum s A (1 - e) z =
    // sum s (1 - A) e z for every column z.
    let d = point_data::load();
    let z = covariates(&d);
    let w = propensity_weights(
        &PropensityInput {
            treatment: &d.treatment,
            design: z.as_ref(),
            weight: Some(CaseWeights::new(&d.weight).unwrap()),
        },
        &PropensityOptions {
            estimand: Estimand::Ato,
            ..PropensityOptions::default()
        },
    )
    .unwrap();
    for j in 0..3 {
        let arm = |treated: bool| -> f64 {
            (0..d.n)
                .filter(|&i| d.treatment[i] == treated)
                .map(|i| w.sample_weight()[i] * w.weights()[i] * z[(i, j)])
                .sum()
        };
        let (t, c) = (arm(true), arm(false));
        // The root is found to 1e-10 relative in each column's part of the
        // linear predictor, and the sums have 300 terms.
        assert!(
            (t - c).abs() <= 1e-9 * t.abs().max(1.0),
            "column {j}: {t} against {c}"
        );
    }
    assert!(w.treated().weighted && w.controls().weighted);
    assert!(w.treated().max <= 1.0 && w.controls().max <= 1.0);
}

#[test]
fn known_weights_give_another_variance_of_the_same_means() {
    let d = point_data::load();
    let z = covariates(&d);
    for estimand in [Estimand::Ate, Estimand::Att] {
        let w = propensity_weights(
            &PropensityInput {
                treatment: &d.treatment,
                design: z.as_ref(),
                weight: None,
            },
            &PropensityOptions {
                estimand,
                ..PropensityOptions::default()
            },
        )
        .unwrap();
        let run = |variance| {
            w.mean_difference(
                &d.gaussian,
                None,
                &OutcomeOptions {
                    variance,
                    ..OutcomeOptions::default()
                },
            )
            .unwrap()
        };
        let (estimated, fixed) = (run(WeightVariance::Estimated), run(WeightVariance::Fixed));
        assert_eq!(
            estimated.contrast.difference.estimate,
            fixed.contrast.difference.estimate
        );
        assert_ne!(
            estimated.contrast.difference.se,
            fixed.contrast.difference.se
        );
        // The ATT leaves the treated unweighted.
        assert_eq!(w.treated().weighted, estimand != Estimand::Att);
        // A Gaussian glm on the arm indicators is the least squares fit.
        let arms = Mat::from_fn(d.n, 2, |i, j| {
            f64::from(u8::from(d.treatment[i] == (j == 1)))
        });
        let ls = w
            .weighted_regression(&d.gaussian, arms.as_ref(), None, WeightVariance::Estimated)
            .unwrap();
        let glm = w
            .weighted_glm(
                &d.gaussian,
                arms.as_ref(),
                Family::Gaussian,
                None,
                WeightVariance::Estimated,
            )
            .unwrap();
        for j in 0..2 {
            let (a, b) = (ls.coefficients[j], glm.coefficients[j]);
            assert!((a - b).abs() <= 1e-10 * a.abs(), "{a} against {b}");
            let (sa, sb) = (ls.se(j).unwrap(), glm.se(j).unwrap());
            assert!((sa - sb).abs() <= 1e-8 * sa, "{sa} against {sb}");
        }
        assert_eq!(ls.coefficients[1], estimated.contrast.mean1.estimate);
    }
}

#[test]
fn propensity_weights_refuse_what_they_cannot_estimate() {
    let d = point_data::load();
    let z = covariates(&d);
    let good = PropensityInput {
        treatment: &d.treatment,
        design: z.as_ref(),
        weight: None,
    };
    let run = |input: &PropensityInput<'_>, estimand| {
        propensity_weights(
            input,
            &PropensityOptions {
                estimand,
                ..PropensityOptions::default()
            },
        )
        .unwrap_err()
    };
    assert!(matches!(
        run(&good, Estimand::Atm),
        Error::Invalid {
            what: "estimand",
            ..
        }
    ));
    let slopes = Mat::from_fn(d.n, 2, |i, j| [d.x1[i], d.x2[i]][j]);
    assert!(matches!(
        run(
            &PropensityInput {
                design: slopes.as_ref(),
                ..good
            },
            Estimand::Ate
        ),
        Error::Invalid { what: "design", .. }
    ));
    let everyone = vec![false; d.n];
    assert!(matches!(
        run(
            &PropensityInput {
                treatment: &everyone,
                ..good
            },
            Estimand::Ate
        ),
        Error::Invalid {
            what: "treatment",
            ..
        }
    ));
    // A covariate that is the treatment separates the model.
    let separated = Mat::from_fn(d.n, 2, |i, j| {
        if j == 0 {
            1.0
        } else {
            f64::from(u8::from(d.treatment[i]))
        }
    });
    let error = run(
        &PropensityInput {
            design: separated.as_ref(),
            ..good
        },
        Estimand::Ate,
    );
    assert!(
        matches!(error, Error::Separation { .. } | Error::NotConverged { .. }),
        "{error:?}"
    );
    assert_eq!(
        run(
            &PropensityInput {
                treatment: &[],
                design: Mat::<f64>::zeros(0, 3).as_ref(),
                weight: None
            },
            Estimand::Ate
        )
        .code(),
        "input.empty"
    );
}

#[test]
fn the_weighted_form_with_arm_means_is_the_hajek_estimator() {
    // An outcome model of the arm indicators alone, fitted with the inverse
    // probability weights, predicts each arm's Hájek mean: the two estimators
    // solve the same estimating equations, so their variances agree too.
    let d = point_data::load();
    let z = covariates(&d);
    let design = |a: f64| Mat::from_fn(d.n, 2, |_, j| [1.0, a][j]);
    let designs = (design(1.0), design(0.0));
    for estimand in [Estimand::Ate, Estimand::Att, Estimand::Atc] {
        let dr = regression_dr_glm(
            &GcomputationInput {
                weight: Some(CaseWeights::new(&d.weight).unwrap()),
                cluster: Some(&d.cluster),
                ..input(&d, &designs, &d.gaussian)
            },
            z.as_ref(),
            Family::Gaussian,
            RegressionForm::Weighted,
            &GcomputationOptions {
                estimand,
                ..GcomputationOptions::default()
            },
        )
        .unwrap();
        let hajek = propensity_weights(
            &PropensityInput {
                treatment: &d.treatment,
                design: z.as_ref(),
                weight: Some(CaseWeights::new(&d.weight).unwrap()),
            },
            &PropensityOptions {
                estimand,
                ..PropensityOptions::default()
            },
        )
        .unwrap()
        .mean_difference(&d.gaussian, Some(&d.cluster), &OutcomeOptions::default())
        .unwrap();
        let (a, b) = (&dr.contrast, &hajek.contrast);
        // A glm and a least squares fit of the same weighted means, each
        // solved to rounding with sums of 300 terms.
        let tol = 1e-12;
        for (g, w) in [
            (a.mean1.estimate, b.mean1.estimate),
            (a.mean0.estimate, b.mean0.estimate),
            (a.difference.se.unwrap(), b.difference.se.unwrap()),
            (a.mean1.se.unwrap(), b.mean1.se.unwrap()),
        ] {
            assert!(
                (g - w).abs() <= tol * w.abs(),
                "{estimand}: {g} against {w}"
            );
        }
    }
}

#[test]
fn the_clever_covariates_solve_the_augmented_estimating_equation() {
    // With the clever covariates of the ATE in the model, the augmentation
    // terms of the augmented estimator sum to 0, so the standardised means
    // are the augmented estimator on the model's predictions.
    let d = point_data::load();
    let z = covariates(&d);
    let designs = (d.interaction_design(1.0), d.interaction_design(0.0));
    let dr = regression_dr_glm(
        &input(&d, &designs, &d.binary),
        z.as_ref(),
        Family::Binomial,
        RegressionForm::CleverCovariates,
        &GcomputationOptions::default(),
    )
    .unwrap();
    let e = dr.propensity.as_ref().unwrap();
    let k = 5;
    let beta = &dr.coefficients;
    assert_eq!(beta.len(), k + 2);
    let predict = |i: usize, treated: bool| {
        let a = f64::from(u8::from(treated));
        let x = [1.0, a, d.x1[i], d.x2[i], a * d.x1[i]];
        let mut eta: f64 = (0..k).map(|j| x[j] * beta[j]).sum();
        eta += if treated {
            beta[k] / e[i]
        } else {
            beta[k + 1] / (1.0 - e[i])
        };
        1.0 / (1.0 + (-eta).exp())
    };
    let mu1: Vec<f64> = (0..d.n).map(|i| predict(i, true)).collect();
    let mu0: Vec<f64> = (0..d.n).map(|i| predict(i, false)).collect();
    let augmented = aipw(
        &AipwInput {
            outcome: &d.binary,
            treatment: &d.treatment,
            mu1: &mu1,
            mu0: &mu0,
            propensity: e,
            weight: None,
            cluster: None,
        },
        &AipwOptions::default(),
    )
    .unwrap();
    // The score equations hold to the root's tolerance, 1e-10 relative.
    for (g, w) in [
        (
            dr.contrast.mean1.estimate,
            augmented.contrast.mean1.estimate,
        ),
        (
            dr.contrast.mean0.estimate,
            augmented.contrast.mean0.estimate,
        ),
    ] {
        assert!((g - w).abs() <= 1e-9, "{g} against {w}");
    }
}

#[test]
fn the_regression_forms_refuse_what_they_cannot_estimate() {
    let d = point_data::load();
    let designs = (d.interaction_design(1.0), d.interaction_design(0.0));
    let good = input(&d, &designs, &d.binary);
    let z = covariates(&d);
    let run = |z: &Mat<f64>, estimand| {
        regression_dr_glm(
            &good,
            z.as_ref(),
            Family::Binomial,
            RegressionForm::CleverCovariates,
            &GcomputationOptions {
                estimand,
                ..GcomputationOptions::default()
            },
        )
        .unwrap_err()
    };
    assert!(matches!(
        run(&z, Estimand::Ato),
        Error::Invalid {
            what: "estimand",
            ..
        }
    ));
    let slopes = Mat::from_fn(d.n, 2, |i, j| [d.x1[i], d.x2[i]][j]);
    assert!(matches!(
        run(&slopes, Estimand::Ate),
        Error::Invalid {
            what: "propensity_design",
            ..
        }
    ));
    let short = Mat::from_fn(d.n - 1, 3, |i, j| z[(i, j)]);
    assert_eq!(run(&short, Estimand::Ate).code(), "input.length");
    // An intercept-only propensity model makes the clever covariate of the ATE
    // a multiple of the treatment column.
    let constant = Mat::from_fn(d.n, 1, |_, _| 1.0);
    assert!(matches!(
        run(&constant, Estimand::Ate),
        Error::Aliased {
            model: epistat_causal::Model::Outcome,
            ..
        }
    ));
}

#[test]
fn trimming_is_the_estimate_on_the_persons_kept() {
    // aipw_glm with trimming fits all three models to the persons kept, so it
    // is aipw_glm on them, bit for bit, with its influence on their rows.
    let d = point_data::load();
    let x = covariates(&d);
    let bounds = ProbabilityBounds::new(0.3, 0.6).unwrap();
    let run = |rows: &[usize], trim: Option<ProbabilityBounds>| {
        let pick = |v: &[f64]| rows.iter().map(|&i| v[i]).collect::<Vec<_>>();
        let (y, w) = (pick(&d.gaussian), pick(&d.weight));
        let a: Vec<bool> = rows.iter().map(|&i| d.treatment[i]).collect();
        let c: Vec<u32> = rows.iter().map(|&i| d.cluster[i]).collect();
        let z = Mat::from_fn(rows.len(), x.ncols(), |t, j| x[(rows[t], j)]);
        aipw_glm(
            &GlmInput {
                outcome: &y,
                treatment: &a,
                outcome_design: z.as_ref(),
                propensity_design: z.as_ref(),
                weight: Some(CaseWeights::new(&w).unwrap()),
                cluster: Some(&c),
            },
            Family::Gaussian,
            &AipwOptions {
                estimand: Estimand::Att,
                trim,
                ..AipwOptions::default()
            },
        )
        .unwrap()
    };
    let everyone: Vec<usize> = (0..d.n).collect();
    let trimmed = run(&everyone, Some(bounds));
    let t = trimmed.trimmed.as_ref().unwrap();
    let kept: Vec<usize> = (0..d.n).filter(|&i| t.kept[i]).collect();
    assert!(t.n_removed > 0 && t.n_removed == d.n - kept.len());
    let subset = run(&kept, None);
    assert!(subset.trimmed.is_none());
    assert_eq!(trimmed.contrast, subset.contrast);
    let rows: Vec<u32> = kept.iter().map(|&i| u32::try_from(i).unwrap()).collect();
    assert_eq!(trimmed.influence.rows(), Some(rows.as_slice()));
    for j in 0..2 {
        assert_eq!(trimmed.influence.column(j), subset.influence.column(j));
    }
}

#[test]
fn trimming_refuses_truncation_beside_it() {
    let d = point_data::load();
    let e = vec![0.5; d.n];
    let bounds = ProbabilityBounds::new(0.1, 0.9).unwrap();
    let err = aipw(
        &AipwInput {
            outcome: &d.gaussian,
            treatment: &d.treatment,
            mu1: &d.gaussian,
            mu0: &d.gaussian,
            propensity: &e,
            weight: None,
            cluster: None,
        },
        &AipwOptions {
            trim: Some(bounds),
            truncation: Some(bounds),
            ..AipwOptions::default()
        },
    )
    .unwrap_err();
    assert!(matches!(err, Error::Invalid { what: "trim", .. }));
}

#[test]
fn arms_that_do_not_meet_have_no_common_support() {
    let treatment = [true, true, false, false];
    let propensity = [0.7, 0.9, 0.1, 0.3];
    let o = propensity_overlap(
        &OverlapInput {
            treatment: &treatment,
            propensity: &propensity,
            weight: None,
        },
        &OverlapOptions::default(),
    )
    .unwrap();
    assert_eq!(o.common_support, None);
    assert_eq!(o.treated.n_outside_support, 2);
    assert_eq!(o.controls.n_outside_support, 2);
    assert_eq!((o.treated.n_below, o.treated.n_above), (0, 0));
    // 0.1 and 0.9 are at the default bounds, so neither is beyond them.
    assert_eq!((o.controls.n_below, o.controls.n_above), (0, 0));
}

#[test]
fn positivity_diagnostics_refuse_what_they_cannot_describe() {
    let treatment = [true, false, true];
    let overlap = |propensity: &[f64], probabilities: Vec<f64>, treatment: &[bool]| {
        propensity_overlap(
            &OverlapInput {
                treatment,
                propensity,
                weight: None,
            },
            &OverlapOptions {
                probabilities,
                ..OverlapOptions::default()
            },
        )
        .unwrap_err()
    };
    assert_eq!(
        overlap(&[0.5, 1.5, 0.2], vec![0.5], &treatment).code(),
        "input.domain"
    );
    assert_eq!(
        overlap(&[0.5, 0.5], vec![0.5], &treatment).code(),
        "input.length"
    );
    assert!(matches!(
        overlap(&[0.5, 0.5, 0.2], vec![1.5], &treatment),
        Error::Invalid {
            what: "probabilities",
            index: Some(0),
            ..
        }
    ));
    assert!(matches!(
        overlap(&[0.5, 0.5], vec![0.5], &[true, true]),
        Error::Invalid {
            what: "treatment",
            ..
        }
    ));
    let codes = [0, 1, 1];
    let cells = |covariates: &[&[u32]]| {
        empty_cells(&CellInput {
            treatment: &treatment,
            covariates,
            weight: None,
        })
    };
    assert!(matches!(
        cells(&[]).unwrap_err(),
        Error::Invalid {
            what: "covariates",
            ..
        }
    ));
    assert_eq!(cells(&[&codes[..2]]).unwrap_err().code(), "input.length");
    let c = cells(&[&codes]).unwrap();
    assert_eq!(c.n_cells, 2);
    assert_eq!(c.empty.len(), 1);
    assert_eq!(c.empty[0].codes, vec![0]);
}
