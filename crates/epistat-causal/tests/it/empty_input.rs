//! The estimators that fit their own models refuse data without persons
//! before fitting, with the same error as the estimators on given
//! predictions.

use epistat_causal::aipw::{Aipw, GlmInput};
use epistat_causal::engine::{IntervalDesign, SurvivalGlmInput};
use epistat_causal::tmle::survival::TmleSurvival;
use epistat_causal::{Concept, Estimand};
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
    let error = Aipw::new(Estimand::Ate, Family::Binomial)
        .fit_data(&glm)
        .unwrap_err();
    assert_eq!(error.code(), Concept::Empty);
    assert_eq!(
        error.into_error(),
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
    let error = TmleSurvival::new(3).fit_data(&survival).unwrap_err();
    assert_eq!(
        error.into_error(),
        epistat_causal::Error::from(InputError::Empty { what: "treatment" })
    );
}
