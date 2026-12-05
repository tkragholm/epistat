//! The estimators that fit their own models refuse data without persons
//! before fitting, with the same error as the estimators on given
//! predictions.

use epistat_causal::aipw::{AipwOptions, GlmInput, aipw_glm};
use epistat_causal::tmle::survival::{
    IntervalDesign, SurvivalGlmInput, SurvivalOptions, tmle_survival_glm,
};
use epistat_core::{Classify, InputError};
use epistat_glm::Family;
use epistat_linalg::Mat;

#[test]
fn the_fitted_estimators_refuse_no_persons() {
    let design = Mat::<f64>::zeros(0, 1);
    let glm = GlmInput {
        outcome: &[],
        treatment: &[],
        outcome_design: design.as_ref(),
        propensity_design: design.as_ref(),
        weight: None,
        cluster: None,
    };
    let error = aipw_glm(&glm, Family::Binomial, &AipwOptions::default()).unwrap_err();
    assert_eq!(error.code(), "input.empty");
    assert_eq!(
        error,
        epistat_causal::Error::from(InputError::Empty { what: "treatment" })
    );

    let fill = |_: usize, _: usize, _: bool, out: &mut [f64]| out[0] = 1.0;
    let survival = SurvivalGlmInput {
        time: &[],
        event: &[],
        treatment: &[],
        hazard: IntervalDesign {
            columns: 1,
            fill: &fill,
        },
        censoring: None,
        propensity: design.as_ref(),
        weight: None,
        cluster: None,
    };
    let error = tmle_survival_glm(&survival, &SurvivalOptions::new(3)).unwrap_err();
    assert_eq!(
        error,
        epistat_causal::Error::from(InputError::Empty { what: "treatment" })
    );
}
