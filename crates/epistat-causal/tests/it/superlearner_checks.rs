//! Properties of the super learner, cross-fitting and CV-TMLE that the R
//! comparison does not reach, and their refusals.

use epistat_causal::aipw::ArmPredictions;
use epistat_causal::engine::{AipwInput, CrossFitInput, CrossFitOptions, cross_fit};
use epistat_causal::superlearner::{
    Combination, FoldAssignment, GlmLearner, Learner, LearnerData, MeanLearner, Predictor,
    SuperLearner, combine, draw_folds,
};
use epistat_causal::tmle::Tmle;
use epistat_causal::{Error, Estimand, FitError, Model, Result, Seed};
use epistat_glm::Family;
use epistat_linalg::{Mat, MatRef};

use crate::sim::{self, Simulated};
use crate::superlearner_sim::{covariates, library};

/// A learner that fails on fewer rows than the 3000 simulated persons, that
/// is in every fold of a cross-validation.
#[derive(Debug)]
struct FailsOnFolds;

impl Learner for FailsOnFolds {
    fn name(&self) -> String {
        "fails".to_owned()
    }

    fn fit(&self, data: &LearnerData<'_>) -> Result<Box<dyn Predictor>> {
        if data.y.len() < 3000 {
            Err(Error::SearchFailed {
                model: data.model,
                iterations: Some(1),
            })
        } else {
            MeanLearner.fit(data)
        }
    }
}

fn data<'a>(s: &'a Simulated, x: MatRef<'a, f64>) -> LearnerData<'a> {
    LearnerData {
        x,
        y: &s.y,
        weight: None,
        cluster: None,
        family: Family::Binomial,
        model: Model::Outcome,
    }
}

#[test]
fn one_learner_is_its_own_super_learner_and_the_discrete_choice_has_the_least_risk() {
    let s = sim::simulate();
    let x = covariates(&s);
    let d = data(&s, x.as_ref());
    let single = SuperLearner::new(vec![Box::new(GlmLearner::default())], Seed(3))
        .train(&d)
        .unwrap();
    assert_eq!(single.estimates(), [1.0]);
    let direct = GlmLearner::default()
        .fit(&d)
        .unwrap()
        .predict(x.as_ref())
        .unwrap();
    let least_squares = SuperLearner {
        combination: Some(Combination::LeastSquares),
        ..SuperLearner::new(vec![Box::new(GlmLearner::default())], Seed(3))
    }
    .train(&d)
    .unwrap();
    assert_eq!(least_squares.predict(x.as_ref()).unwrap(), direct);
    let full = SuperLearner::new(library(), Seed(3)).train(&d).unwrap();
    let best = (0..full.risk().len())
        .min_by(|&i, &j| full.risk()[i].total_cmp(&full.risk()[j]))
        .unwrap();
    assert_eq!(full.discrete(), best);
    assert!((full.estimates().iter().sum::<f64>() - 1.0).abs() < 1e-15);
    // The folds are stratified by the outcome: each of the 10 holds a tenth
    // of the events, to one.
    let events = s.y.iter().filter(|&&y| y > 0.5).count();
    for f in 0..10 {
        let held = (0..s.y.len())
            .filter(|&i| full.fold()[i] == f && s.y[i] > 0.5)
            .count();
        assert!(held.abs_diff(events / 10) <= 1, "{held} of {events}");
    }
}

#[test]
fn cross_fitting_keeps_clusters_together_and_cv_tmle_with_equal_folds_is_tmle() {
    let s = sim::simulate();
    let x = covariates(&s);
    let input = CrossFitInput {
        outcome: &s.y,
        treatment: &s.a,
        covariates: x.as_ref(),
        weight: None,
        cluster: Some(&s.cluster),
    };
    let glm = GlmLearner::default();
    let fitted = cross_fit(
        &input,
        &glm,
        &glm,
        &CrossFitOptions::new(FoldAssignment::seeded(4, Seed(1)), Family::Binomial),
    )
    .unwrap();
    for i in 0..s.y.len() {
        let first = s.cluster.iter().position(|&c| c == s.cluster[i]).unwrap();
        assert_eq!(fitted.fold()[i], fitted.fold()[first]);
    }
    // 3000 persons in 5 folds of 600, dealt without clusters, and no weights:
    // the fold means average to the pooled mean, so CV-TMLE has the estimate
    // of tmle on the same predictions.
    let unclustered = CrossFitInput {
        cluster: None,
        ..input
    };
    let fitted = cross_fit(
        &unclustered,
        &glm,
        &glm,
        &CrossFitOptions::new(FoldAssignment::seeded(5, Seed(2)), Family::Binomial),
    )
    .unwrap();
    let given = fitted.input(&unclustered);
    let spec = Tmle::new(Estimand::Ate, Family::Binomial);
    let cv = spec.fit_cross_validated(&given, fitted.fold()).unwrap();
    let pooled = spec.fit_predictions(&given).unwrap();
    for (a, b) in [
        (
            cv.contrast().mean1.estimate,
            pooled.contrast().mean1.estimate,
        ),
        (
            cv.contrast().mean0.estimate,
            pooled.contrast().mean0.estimate,
        ),
    ] {
        // Sums of 3000 terms in two orders.
        assert!((a - b).abs() <= 3000.0 * f64::EPSILON, "{a} against {b}");
    }
}

#[test]
fn refusals() {
    let s = sim::simulate();
    let x = covariates(&s);
    let d = data(&s, x.as_ref());
    let empty = SuperLearner::new(Vec::new(), Seed(1)).train(&d);
    assert!(matches!(empty, Err(Error::Input(_))));
    let wide_trim = SuperLearner {
        trim: 0.6,
        ..SuperLearner::new(library(), Seed(1))
    }
    .train(&d);
    assert!(matches!(wide_trim, Err(Error::Input(_))));
    let one_fold = SuperLearner {
        folds: FoldAssignment::seeded(1, Seed(1)),
        ..SuperLearner::new(library(), Seed(1))
    }
    .train(&d);
    assert!(matches!(
        one_fold,
        Err(Error::Invalid { what: "folds", .. })
    ));
    let failing =
        SuperLearner::new(vec![Box::new(MeanLearner), Box::new(FailsOnFolds)], Seed(1)).train(&d);
    assert!(
        matches!(
            failing,
            Err(Error::Learner {
                learner: 1,
                fold: Some(_),
                ..
            })
        ),
        "{failing:?}"
    );
    let poisson = MeanLearner.fit(&LearnerData {
        family: Family::Poisson,
        ..d
    });
    assert!(matches!(
        poisson,
        Err(Error::Invalid { what: "family", .. })
    ));
    // A super learner with given folds cannot be cross-fitted: its folds do
    // not fit a training set.
    let input = CrossFitInput {
        outcome: &s.y,
        treatment: &s.a,
        covariates: x.as_ref(),
        weight: None,
        cluster: None,
    };
    let given = SuperLearner {
        folds: FoldAssignment::Given(draw_folds(3000, 5, Seed(1), None, None).unwrap()),
        ..SuperLearner::new(library(), Seed(1))
    };
    let refused = cross_fit(
        &input,
        &given,
        &GlmLearner::default(),
        &CrossFitOptions::new(FoldAssignment::seeded(5, Seed(1)), Family::Binomial),
    );
    assert!(
        matches!(refused, Err(Error::Learner { fold: Some(_), .. })),
        "{refused:?}"
    );
    // Every learner predicts a positive outcome where it is negative.
    let z = Mat::from_fn(6, 2, |i, j| (6 - i) as f64 + j as f64);
    let y: Vec<f64> = (0..6_i32).map(|i| -1.0 - f64::from(i)).collect();
    let none = combine(z.as_ref(), &y, None, Combination::LeastSquares, 0.001);
    assert!(matches!(none, Err(Error::Infeasible { .. })), "{none:?}");
    // CV-TMLE is for the effect in the population, on folds that hold
    // persons.
    let (mu1, mu0, g) = s.models();
    let tmle_input = AipwInput {
        outcome: &s.y,
        treatment: &s.a,
        predictions: ArmPredictions {
            treated: &mu1,
            control: &mu0,
        },
        propensity: &g,
        weight: None,
        cluster: None,
    };
    let fold: Vec<usize> = (0..3000).map(|i| i % 3).collect();
    let att = Tmle::new(Estimand::Att, Family::Binomial)
        .fit_cross_validated(&tmle_input, &fold)
        .map_err(FitError::into_error);
    assert!(matches!(
        att,
        Err(Error::Invalid {
            what: "estimand",
            ..
        })
    ));
    let gap: Vec<usize> = (0..3000).map(|i| 2 * (i % 2)).collect();
    let ate = Tmle::new(Estimand::Ate, Family::Binomial);
    let gapped = ate
        .fit_cross_validated(&tmle_input, &gap)
        .map_err(FitError::into_error);
    assert!(matches!(gapped, Err(Error::Invalid { what: "fold", .. })));
    let short = ate
        .fit_cross_validated(&tmle_input, &fold[1..])
        .map_err(FitError::into_error);
    assert!(matches!(short, Err(Error::Input(_))));
}
