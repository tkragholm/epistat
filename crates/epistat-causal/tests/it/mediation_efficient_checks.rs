//! The efficient mediation estimators' refusals and properties: bad columns
//! and rules, a learner that fails, agreement with g-computation where both
//! are consistent, and integer case weights against repeated persons.

use crate::mediation_sim::{Confounded, simulate_confounded};

use epistat_causal::engine::{
    EfficientEstimator, EfficientInput, EfficientLearners, EfficientOptions, InterventionalInput,
    mediate_efficient,
};
use epistat_causal::mediation::{
    ExposureLevels, MarginalMediation, MediateInterventional, Regression,
};
use epistat_causal::superlearner::{FoldAssignment, GlmLearner, Learner, LearnerData, Predictor};
use epistat_causal::{CaseWeights, Concept, Error, Model, Result, Seed};
use epistat_core::Classify;
use epistat_glm::Family;
use epistat_linalg::Mat;
use epistat_testkit::{BadInput, assert_rejects_bad_input_with_codes};

struct Columns {
    exposure: Vec<bool>,
    m: Mat<f64>,
}

fn columns(d: &Confounded) -> Columns {
    Columns {
        exposure: d.a.iter().map(|&a| a > 0.5).collect(),
        m: Mat::from_fn(d.y.len(), 1, |i, _| d.m[i]),
    }
}

fn input<'a>(d: &'a Confounded, c: &'a Columns) -> EfficientInput<'a> {
    EfficientInput {
        outcome: &d.yl,
        exposure: &c.exposure,
        mediator: c.m.as_ref(),
        confounder: Some(&d.l),
        covariates: d.c.as_ref(),
        weight: None,
        cluster: None,
    }
}

/// Binomial for an outcome of 0 and 1, Gaussian otherwise.
fn family_of(outcome: &[f64]) -> Family {
    if outcome.iter().all(|&y| matches!(y, 0.0 | 1.0)) {
        Family::Binomial
    } else {
        Family::Gaussian
    }
}

fn options(
    family: Family,
    estimator: EfficientEstimator,
    folds: Option<FoldAssignment>,
) -> EfficientOptions {
    EfficientOptions {
        estimator,
        ..EfficientOptions::new(family, folds)
    }
}

fn one_step(family: Family, folds: Option<FoldAssignment>) -> EfficientOptions {
    options(family, EfficientEstimator::OneStep, folds)
}

fn run(i: &EfficientInput<'_>, options: &EfficientOptions) -> Result<MarginalMediation> {
    mediate_efficient(i, &EfficientLearners::all(&GlmLearner::default()), options)
}

fn family(d: &Confounded) -> Family {
    family_of(&d.yl)
}

#[test]
fn bad_columns_are_refused() {
    let d = simulate_confounded();
    let c = columns(&d);
    let base = input(&d, &c);
    let ones = vec![1.0; d.y.len()];
    let options = one_step(family(&d), None);
    for (name, good) in [("outcome", &d.yl), ("confounder", &d.l), ("weight", &ones)] {
        let code = |bad: BadInput| match bad {
            BadInput::Empty => Concept::Length,
            other => other.code(),
        };
        assert_rejects_bad_input_with_codes(&format!("efficient {name}"), code, |bad| {
            (bad != BadInput::Unsorted).then(|| {
                let column = bad.column(good);
                let i = match name {
                    "outcome" => EfficientInput {
                        outcome: &column,
                        ..base
                    },
                    "confounder" => EfficientInput {
                        confounder: Some(&column),
                        ..base
                    },
                    _ => {
                        return CaseWeights::new(&column)
                            .map_err(Error::from)
                            .and_then(|w| {
                                let i = EfficientInput {
                                    weight: Some(w),
                                    ..base
                                };
                                run(&i, &options).map(|_| ())
                            });
                    }
                };
                run(&i, &options).map(|_| ())
            })
        });
    }
}

/// A learner that always fails.
#[derive(Debug)]
struct Failing;

impl Learner for Failing {
    fn name(&self) -> String {
        "failing".to_owned()
    }

    fn fit(&self, data: &LearnerData<'_>) -> Result<Box<dyn Predictor>> {
        Err(Error::SearchFailed {
            model: data.model,
            iterations: None,
        })
    }
}

#[test]
fn rules_of_the_method_are_refused() {
    let d = simulate_confounded();
    let c = columns(&d);
    let base = input(&d, &c);
    let fam = family(&d);
    let options = one_step(fam, None);
    let n = d.y.len();
    let code = |r: Result<MarginalMediation>| r.expect_err("refused").code();
    let half: Vec<f64> = d.l.iter().map(|l| l / 2.0).collect();
    assert_eq!(
        code(run(
            &EfficientInput {
                confounder: Some(&half),
                ..base
            },
            &options
        )),
        Concept::Domain
    );
    let constant = vec![2.0; n];
    assert_eq!(
        code(run(
            &EfficientInput {
                outcome: &constant,
                ..base
            },
            &one_step(Family::Gaussian, None)
        )),
        Concept::Domain
    );
    let treated = vec![true; n];
    assert_eq!(
        code(run(
            &EfficientInput {
                exposure: &treated,
                ..base
            },
            &options
        )),
        Concept::Domain
    );
    let none = Mat::<f64>::zeros(n, 0);
    assert!(
        run(
            &EfficientInput {
                mediator: none.as_ref(),
                ..base
            },
            &options
        )
        .is_err()
    );
    for bad in [
        EfficientOptions {
            outcome_bound: 0.0,
            ..one_step(fam, None)
        },
        EfficientOptions {
            max_iterations: 0,
            ..one_step(fam, None)
        },
    ] {
        assert_eq!(code(run(&base, &bad)), Concept::Domain);
    }
    // Folds of another length, and a fold without a person.
    assert!(
        run(
            &base,
            &one_step(fam, Some(FoldAssignment::Given(vec![0; n - 1])))
        )
        .is_err()
    );
    let gap: Vec<usize> = (0..n).map(|i| 2 * (i % 2)).collect();
    assert_eq!(
        code(run(&base, &one_step(fam, Some(FoldAssignment::Given(gap))))),
        Concept::Domain
    );
    // A learner that fails names its fold and its model.
    let glm = GlmLearner::default();
    let learners = EfficientLearners {
        confounder_given_mediator: &Failing,
        ..EfficientLearners::all(&glm)
    };
    let error = mediate_efficient(
        &base,
        &learners,
        &one_step(fam, Some(FoldAssignment::seeded(3, Seed(1)))),
    )
    .expect_err("refused");
    match error {
        Error::Learner { fold, source, .. } => {
            assert!(fold.is_some());
            assert!(matches!(
                *source,
                Error::SearchFailed {
                    model: Model::ConfounderGivenMediator,
                    ..
                }
            ));
        }
        other => panic!("{other:?}"),
    }
}

/// With glm learners, no cross-fitting and data from the models of
/// g-computation, a logistic confounder, a normal mediator and a linear
/// outcome without the product of the exposure and the mediator, both
/// estimators are consistent for the same means, and their difference is of
/// the order of their standard errors.
#[test]
fn agrees_with_g_computation_where_both_are_consistent() {
    let d = simulate_confounded();
    let c = columns(&d);
    let g = MediateInterventional::new(ExposureLevels {
        exposed: 1.0,
        reference: 0.0,
    })
    .confounder_model(Regression::Logistic)
    .interaction(false)
    .fit_data(&InterventionalInput {
        outcome: &d.yl,
        exposure: &d.a,
        mediator: &d.m,
        confounder: &d.l,
        covariates: d.c.as_ref(),
        weight: None,
        cluster: None,
    })
    .expect("mediate_interventional");
    for estimator in [EfficientEstimator::OneStep, EfficientEstimator::Tmle] {
        let fit =
            run(&input(&d, &c), &options(family(&d), estimator, None)).expect("mediate_efficient");
        let pairs = [
            (*fit.pure_direct(), *g.pure_direct()),
            (*fit.total_indirect(), *g.total_indirect()),
            (*fit.total(), *g.total()),
            (fit.nested()[1][0], g.nested()[1][0]),
        ];
        for (e, p) in pairs {
            let (se, sp) = (e.se.expect("se"), p.se.expect("se"));
            // The efficient estimator's variance is the larger, as the
            // parametric one is efficient within its correct models.
            assert!(se >= sp * 0.99, "{estimator:?}: {se} against {sp}");
            assert!(
                (e.estimate - p.estimate).abs() <= 3.0 * (se + sp),
                "{estimator:?}: {} against {}",
                e.estimate,
                p.estimate
            );
        }
    }
}

/// Integer case weights give the estimates of the persons repeated, on the
/// same folds; with each person its own cluster, and the repeats in the
/// cluster of their person, the standard errors are the same too.
#[test]
fn integer_weights_are_repeated_persons() {
    let d = simulate_confounded();
    let c = columns(&d);
    let n = d.y.len();
    let weight: Vec<f64> = (0..n).map(|i| (1 + i % 3) as f64).collect();
    let cluster: Vec<u32> = (0..n).map(|i| u32::try_from(i).unwrap()).collect();
    let fold: Vec<usize> = (0..n).map(|i| (i * 7) % 4).collect();
    let rows: Vec<usize> = (0..n).flat_map(|i| vec![i; 1 + i % 3]).collect();
    let pick = |v: &[f64]| -> Vec<f64> { rows.iter().map(|&i| v[i]).collect() };
    let (y, l) = (pick(&d.yl), pick(&d.l));
    let exposure: Vec<bool> = rows.iter().map(|&i| c.exposure[i]).collect();
    let m = Mat::from_fn(rows.len(), 1, |r, _| d.m[rows[r]]);
    let x = Mat::from_fn(rows.len(), 2, |r, j| d.c[(rows[r], j)]);
    let repeated_cluster: Vec<u32> = rows.iter().map(|&i| cluster[i]).collect();
    let repeated_fold: Vec<usize> = rows.iter().map(|&i| fold[i]).collect();
    for estimator in [EfficientEstimator::OneStep, EfficientEstimator::Tmle] {
        let weighted = run(
            &EfficientInput {
                weight: Some(CaseWeights::new(&weight).unwrap()),
                cluster: Some(&cluster),
                ..input(&d, &c)
            },
            &options(
                family(&d),
                estimator,
                Some(FoldAssignment::Given(fold.clone())),
            ),
        )
        .expect("weighted");
        let repeated = run(
            &EfficientInput {
                outcome: &y,
                exposure: &exposure,
                mediator: m.as_ref(),
                confounder: Some(&l),
                covariates: x.as_ref(),
                weight: None,
                cluster: Some(&repeated_cluster),
            },
            &options(
                family(&d),
                estimator,
                Some(FoldAssignment::Given(repeated_fold.clone())),
            ),
        )
        .expect("repeated");
        // A logistic glm starts IRLS from R's `mustart = (w y + 0.5) / (w +
        // 1)`, which differs between a weight of 2 and two persons, so the
        // two fits take different paths to R's rule, a relative change of the
        // deviance below 1e-8. Near the maximum the deviance is quadratic in
        // the coefficients, so the last step is below about 1e-4 relative and
        // what remains after it, of the order of its square, about 1e-8. The
        // estimates and standard errors are smooth functions of the
        // coefficients with derivatives of order 1 relative.
        let tolerance = 1e-7;
        for (a, b) in [
            (*weighted.pure_direct(), *repeated.pure_direct()),
            (*weighted.total_indirect(), *repeated.total_indirect()),
            (weighted.nested()[0][1], repeated.nested()[0][1]),
        ] {
            assert!(
                (a.estimate - b.estimate).abs() <= tolerance * b.estimate.abs().max(1.0),
                "{estimator:?}: {} against {}",
                a.estimate,
                b.estimate
            );
            let (sa, sb) = (a.se.unwrap(), b.se.unwrap());
            assert!(
                (sa - sb).abs() <= tolerance * sb,
                "{estimator:?} se: {sa} against {sb}"
            );
        }
    }
}
