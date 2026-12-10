//! The cases of the thread and golden tests of the super learner, cross-fitting
//! and CV-TMLE, on the simulated data of `sim`.

use epistat_causal::engine::{CrossFitInput, CrossFitOptions, cross_fit};
use epistat_causal::superlearner::{
    ElasticNetLearner, FoldAssignment, GlmLearner, Learner, LearnerData, MeanLearner, Predictor,
    SplineLearner, SuperLearner,
};
use epistat_causal::tmle::Tmle;
use epistat_causal::{CaseWeights, Estimand, Model, Seed};
use epistat_glm::Family;
use epistat_linalg::Mat;

use crate::sim::Simulated;
use crate::tmle_sim;

/// The covariates of the simulation without its constant column.
pub fn covariates(s: &Simulated) -> Mat<f64> {
    Mat::from_fn(s.y.len(), 2, |i, j| s.x[(i, j + 1)])
}

pub fn library() -> Vec<Box<dyn Learner>> {
    vec![
        Box::new(MeanLearner),
        Box::new(GlmLearner::default()),
        Box::new(SplineLearner::default()),
        Box::new(ElasticNetLearner {
            mixing: 0.5,
            ..ElasticNetLearner::default()
        }),
    ]
}

/// A super learner of the outcome on the covariates and the treatment, with
/// weights and clusters: the weights, risks, cross-validated predictions and
/// predictions.
pub fn super_learner(s: &Simulated) -> Vec<f64> {
    let x = covariates(s);
    let n = s.y.len();
    let xa = Mat::from_fn(n, 3, |i, j| {
        if j < 2 {
            x[(i, j)]
        } else {
            f64::from(u8::from(s.a[i]))
        }
    });
    let data = LearnerData {
        x: xa.as_ref(),
        y: &s.y,
        weight: Some(CaseWeights::new(&s.weight).unwrap()),
        cluster: Some(&s.cluster),
        family: Family::Binomial,
        model: Model::Outcome,
    };
    let fit = SuperLearner::new(library(), Seed(5)).train(&data).unwrap();
    let mut out = fit.estimates().to_vec();
    out.extend(fit.risk());
    out.extend(fit.fold().iter().map(|&f| f as f64));
    out.extend(fit.out_of_fold().as_slice());
    out.extend(fit.predict(xa.as_ref()).unwrap());
    out
}

/// Cross-fitted predictions from a super learner of each model and CV-TMLE on
/// them: the predictions and the estimator's outputs.
pub fn cross_fitted(s: &Simulated) -> Vec<f64> {
    let x = covariates(s);
    let data = CrossFitInput {
        outcome: &s.y,
        treatment: &s.a,
        covariates: x.as_ref(),
        weight: Some(CaseWeights::new(&s.weight).unwrap()),
        cluster: Some(&s.cluster),
    };
    let learner = SuperLearner {
        folds: FoldAssignment::seeded(5, Seed(8)),
        ..SuperLearner::new(library(), Seed(8))
    };
    let fitted = cross_fit(
        &data,
        &learner,
        &learner,
        &CrossFitOptions::new(FoldAssignment::seeded(5, Seed(9)), Family::Binomial),
    )
    .unwrap();
    let r = Tmle::new(Estimand::Ate, Family::Binomial)
        .fit_cross_validated(&fitted.input(&data), fitted.fold())
        .unwrap();
    let mut out = fitted.mu1().to_vec();
    out.extend(fitted.mu0());
    out.extend(fitted.propensity());
    out.extend(fitted.fold().iter().map(|&f| f as f64));
    out.extend(tmle_sim::flatten(&r));
    out
}
