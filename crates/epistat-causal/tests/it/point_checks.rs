//! Properties and refusals of the point-treatment estimators.

use crate::point_data;

use epistat_causal::aipw::Aipw;
use epistat_causal::balancing::WeightVariance;
use epistat_causal::engine::{
    AipwInput, ArmPredictions, CellInput, GcomputationInput, GlmInput, IpwInput, OverlapInput,
    OverlapOptions, empty_cells, propensity_overlap,
};
use epistat_causal::gcomputation::{Gcomputation, RegressionForm};
use epistat_causal::ipw::{Ipw, IpwFit};
use epistat_causal::{CaseWeights, Concept, Error, Estimand, FitError, PropensityRule};
use epistat_core::{Classify, Level, OpenProbability, Table, Tidy, VarianceKind};
use epistat_glm::engine::GlmData;
use epistat_glm::{Family, Glm, Link};
use epistat_kernels::math;
use epistat_linalg::Mat;
use epistat_linalg::design::Terms;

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

fn trim(lower: f64, upper: f64) -> PropensityRule {
    PropensityRule::Trim {
        lower: OpenProbability::new(lower).unwrap(),
        upper: OpenProbability::new(upper).unwrap(),
    }
}

/// The inverse probability weights of `treatment` on the design `z`, with the
/// outcome `outcome`.
fn weigh(
    estimand: Estimand,
    treatment: &[bool],
    z: &Mat<f64>,
    weight: Option<&[f64]>,
    outcome: &[f64],
    variance: WeightVariance,
    cluster: Option<&[u32]>,
) -> Result<IpwFit, FitError<IpwFit, Error>> {
    let y: Vec<f64> = treatment.iter().map(|&a| f64::from(u8::from(a))).collect();
    let mut builder = GlmData::builder(z.as_ref(), &y);
    if let Some(w) = weight {
        builder = builder.weights(CaseWeights::new(w).unwrap());
    }
    let propensity = builder.build().unwrap();
    Ipw::new(estimand)
        .outcome("y")
        .variance(variance)
        .fit_data(&IpwInput {
            propensity: &propensity,
            outcome,
            cluster,
        })
}

#[test]
fn a_linear_model_without_interaction_gives_its_treatment_coefficient() {
    // With an identity link and no product of the treatment, every person's
    // two predictions differ by the treatment's coefficient.
    let d = point_data::load();
    let design = |a: f64| Mat::from_fn(d.n, 4, |i, j| [1.0, a, d.x1[i], d.x2[i]][j]);
    let designs = (design(1.0), design(0.0));
    for estimand in [Estimand::Ate, Estimand::Att, Estimand::Atc] {
        let r = Gcomputation::new(estimand, Family::Gaussian)
            .fit_data(&input(&d, &designs, &d.gaussian))
            .unwrap();
        let b = r.estimates()[1];
        let got = r.contrast().difference.estimate;
        // The means are compensated sums of n predictions each.
        let tol = 32.0 * d.n as f64 * f64::EPSILON * r.contrast().mean1.estimate.abs();
        assert!((got - b).abs() <= tol, "{estimand}: {got} against {b}");
    }
}

#[test]
fn the_coefficients_are_those_of_the_glm_on_the_observed_design() {
    let d = point_data::load();
    let designs = (d.interaction_design(1.0), d.interaction_design(0.0));
    let r = Gcomputation::new(Estimand::Ate, Family::Binomial)
        .fit_data(&input(&d, &designs, &d.binary))
        .unwrap();
    let x = Mat::from_fn(d.n, 5, |i, j| {
        if d.treatment[i] {
            designs.0[(i, j)]
        } else {
            designs.1[(i, j)]
        }
    });
    let data = GlmData::builder(x.as_ref(), &d.binary).build().unwrap();
    let fit = Glm::new(Family::Binomial, Link::Logit)
        .fit_data(&data)
        .unwrap();
    for (g, w) in r.estimates().iter().zip(fit.estimates().iter().flatten()) {
        // R's rule stops a step before the root; the step is below 1e-6
        // relative on these data.
        assert!((g - w).abs() <= 1e-6 * w.abs().max(1.0), "{g} against {w}");
    }
}

#[test]
fn the_table_of_the_two_means_reproduces_the_contrast() {
    let d = point_data::load();
    let designs = (d.interaction_design(1.0), d.interaction_design(0.0));
    let r = Gcomputation::new(Estimand::Ate, Family::Binomial)
        .fit_data(&input(&d, &designs, &d.binary))
        .unwrap();
    let table = r.tidy().expect("table");
    assert_eq!(table.variance(), VarianceKind::Robust);
    let mean1 = table.get("mean1").and_then(|t| t.estimate).expect("mean1");
    let mean0 = table.get("mean0").and_then(|t| t.estimate).expect("mean0");
    assert_eq!(mean1, r.contrast().mean1);
    assert_eq!(mean0, r.contrast().mean0);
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
        Gcomputation::new(estimand, family)
            .fit_data(input)
            .unwrap_err()
            .into_error()
    };
    assert_eq!(
        run(&good, Family::Gamma, Estimand::Ate).code(),
        Concept::Domain
    );
    assert_eq!(
        run(&good, Family::Binomial, Estimand::Ato).code(),
        Concept::Domain
    );
    let narrow = Mat::from_fn(d.n, 4, |i, j| designs.1[(i, j)]);
    let other = GcomputationInput {
        control_design: narrow.as_ref(),
        ..good
    };
    assert_eq!(
        run(&other, Family::Binomial, Estimand::Ate).code(),
        Concept::Length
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
        Concept::NotFinite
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
        Concept::Empty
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
        Concept::Singular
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
    let w = weigh(
        Estimand::Ato,
        &d.treatment,
        &z,
        Some(&d.weight),
        &d.gaussian,
        WeightVariance::Estimated,
        None,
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
    assert!(w.treated().weighted() && w.controls().weighted());
    assert!(w.treated().max() <= 1.0 && w.controls().max() <= 1.0);
}

#[test]
fn known_weights_give_another_variance_of_the_same_means() {
    let d = point_data::load();
    let z = covariates(&d);
    for estimand in [Estimand::Ate, Estimand::Att] {
        let run = |variance| {
            weigh(
                estimand,
                &d.treatment,
                &z,
                None,
                &d.gaussian,
                variance,
                None,
            )
            .unwrap()
        };
        let (estimated, fixed) = (run(WeightVariance::Estimated), run(WeightVariance::Fixed));
        assert_eq!(
            estimated.contrast().difference.estimate,
            fixed.contrast().difference.estimate
        );
        assert_ne!(
            estimated.contrast().difference.se,
            fixed.contrast().difference.se
        );
        // The ATT leaves the treated unweighted.
        assert_eq!(estimated.treated().weighted(), estimand != Estimand::Att);
        // A Gaussian glm on the treatment indicator is the least squares fit
        // of the means: its coefficients are the control mean and the
        // difference, and its standard errors those of the contrast.
        let arms = Table::builder()
            .col("treated", &d.treatment)
            .col("y", &d.gaussian)
            .build()
            .unwrap();
        let glm = estimated
            .weighted_glm(&arms, Terms::new().numeric("treated"), Family::Gaussian)
            .unwrap();
        let got = glm.estimates();
        assert_eq!(got.len(), 2);
        let c = estimated.contrast();
        for (a, b) in [(got[0], c.mean0.estimate), (got[1], c.difference.estimate)] {
            assert!((a - b).abs() <= 1e-10 * b.abs(), "{a} against {b}");
        }
        for (j, se) in [(0, c.mean0.se.unwrap()), (1, c.difference.se.unwrap())] {
            let sa = glm.se(j).unwrap();
            assert!((sa - se).abs() <= 1e-8 * se, "{sa} against {se}");
        }
    }
}

#[test]
fn propensity_weights_refuse_what_they_cannot_estimate() {
    let d = point_data::load();
    let z = covariates(&d);
    let run = |treatment: &[bool], design: &Mat<f64>, estimand| {
        weigh(
            estimand,
            treatment,
            design,
            None,
            &d.gaussian,
            WeightVariance::Estimated,
            None,
        )
        .unwrap_err()
        .into_error()
    };
    assert!(matches!(
        run(&d.treatment, &z, Estimand::Atm),
        Error::Invalid {
            what: "estimand",
            ..
        }
    ));
    let slopes = Mat::from_fn(d.n, 2, |i, j| [d.x1[i], d.x2[i]][j]);
    assert!(matches!(
        run(&d.treatment, &slopes, Estimand::Ate),
        Error::Invalid { what: "design", .. }
    ));
    let everyone = vec![false; d.n];
    let error = run(&everyone, &z, Estimand::Ate);
    assert!(
        matches!(
            error.code(),
            Concept::Domain | Concept::Separation | Concept::NotConverged
        ),
        "{error:?}"
    );
    // A covariate that is the treatment separates the model.
    let separated = Mat::from_fn(d.n, 2, |i, j| {
        if j == 0 {
            1.0
        } else {
            f64::from(u8::from(d.treatment[i]))
        }
    });
    let error = run(&d.treatment, &separated, Estimand::Ate);
    assert!(
        matches!(error.code(), Concept::Separation | Concept::NotConverged),
        "{error:?}"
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
        let dr = Gcomputation::new(estimand, Family::Gaussian)
            .doubly_robust(RegressionForm::Weighted)
            .fit_doubly_robust_data(
                &GcomputationInput {
                    weight: Some(CaseWeights::new(&d.weight).unwrap()),
                    cluster: Some(&d.cluster),
                    ..input(&d, &designs, &d.gaussian)
                },
                z.as_ref(),
            )
            .unwrap();
        let hajek = weigh(
            estimand,
            &d.treatment,
            &z,
            Some(&d.weight),
            &d.gaussian,
            WeightVariance::Estimated,
            Some(&d.cluster),
        )
        .unwrap();
        let (a, b) = (dr.contrast(), hajek.contrast());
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
    let dr = Gcomputation::new(Estimand::Ate, Family::Binomial)
        .doubly_robust(RegressionForm::CleverCovariates)
        .fit_doubly_robust_data(&input(&d, &designs, &d.binary), z.as_ref())
        .unwrap();
    let e = dr.propensity().unwrap();
    let k = 5;
    let beta = dr.estimates();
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
        math::expit(eta)
    };
    let mu1: Vec<f64> = (0..d.n).map(|i| predict(i, true)).collect();
    let mu0: Vec<f64> = (0..d.n).map(|i| predict(i, false)).collect();
    let augmented = Aipw::new(Estimand::Ate, Family::Binomial)
        .fit_predictions(&AipwInput {
            outcome: &d.binary,
            treatment: &d.treatment,
            predictions: ArmPredictions {
                treated: &mu1,
                control: &mu0,
            },
            propensity: e,
            weight: None,
            cluster: None,
        })
        .unwrap();
    // The score equations hold to the root's tolerance, 1e-10 relative.
    for (g, w) in [
        (
            dr.contrast().mean1.estimate,
            augmented.contrast().mean1.estimate,
        ),
        (
            dr.contrast().mean0.estimate,
            augmented.contrast().mean0.estimate,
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
        Gcomputation::new(estimand, Family::Binomial)
            .doubly_robust(RegressionForm::CleverCovariates)
            .fit_doubly_robust_data(&good, z.as_ref())
            .unwrap_err()
            .into_error()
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
    assert_eq!(run(&short, Estimand::Ate).code(), Concept::Length);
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
    // The augmented estimator with trimming fits all three models to the
    // persons kept, so it is the estimator on them, bit for bit, with its
    // influence on their rows.
    let d = point_data::load();
    let x = covariates(&d);
    let bounds = trim(0.3, 0.6);
    let run = |rows: &[usize], rule: PropensityRule| {
        let pick = |v: &[f64]| rows.iter().map(|&i| v[i]).collect::<Vec<_>>();
        let (y, w) = (pick(&d.gaussian), pick(&d.weight));
        let a: Vec<bool> = rows.iter().map(|&i| d.treatment[i]).collect();
        let c: Vec<u32> = rows.iter().map(|&i| d.cluster[i]).collect();
        let z = Mat::from_fn(rows.len(), x.ncols(), |t, j| x[(rows[t], j)]);
        Aipw::new(Estimand::Att, Family::Gaussian)
            .propensity_rule(rule)
            .fit_data(&GlmInput {
                outcome: &y,
                treatment: &a,
                outcome_design: z.as_ref(),
                propensity_design: z.as_ref(),
                weight: Some(CaseWeights::new(&w).unwrap()),
                cluster: Some(&c),
            })
            .unwrap()
    };
    let everyone: Vec<usize> = (0..d.n).collect();
    let trimmed = run(&everyone, bounds);
    let t = trimmed.trimmed().unwrap();
    let kept: Vec<usize> = (0..d.n).filter(|&i| t.kept()[i]).collect();
    assert!(t.n_removed() > 0 && t.n_removed() == d.n - kept.len());
    let subset = run(&kept, PropensityRule::None);
    assert!(subset.trimmed().is_none());
    assert_eq!(trimmed.contrast(), subset.contrast());
    let rows: Vec<u32> = kept.iter().map(|&i| u32::try_from(i).unwrap()).collect();
    assert_eq!(trimmed.influence().rows(), Some(rows.as_slice()));
    for j in 0..2 {
        assert_eq!(trimmed.influence().column(j), subset.influence().column(j));
    }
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
    assert_eq!(o.common_support(), None);
    assert_eq!(o.treated().n_outside_support(), 2);
    assert_eq!(o.controls().n_outside_support(), 2);
    assert_eq!((o.treated().n_below(), o.treated().n_above()), (0, 0));
    // 0.1 and 0.9 are at the default bounds, so neither is beyond them.
    assert_eq!((o.controls().n_below(), o.controls().n_above()), (0, 0));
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
        Concept::Domain
    );
    assert_eq!(
        overlap(&[0.5, 0.5], vec![0.5], &treatment).code(),
        Concept::Length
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
    assert_eq!(cells(&[&codes[..2]]).unwrap_err().code(), Concept::Length);
    let c = cells(&[&codes]).unwrap();
    assert_eq!(c.n_cells(), 2);
    assert_eq!(c.empty().len(), 1);
    assert_eq!(c.empty()[0].codes(), [0]);
}
