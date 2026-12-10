//! Refusals of the generalised propensity score weights (bad columns, a single
//! level, a level without persons, a design without an intercept, the ATT
//! with a focal level that is no level or for a continuous treatment) and of the weights for
//! missing covariates (no incomplete person, no intercept), and that the
//! covariates of incomplete persons do not enter; bad columns and the rules of
//! g-estimation (a treatment that is not 0 and 1, no intercept, no stages,
//! and what the log and logit blips take), that the log blip does not move
//! when the outcome is scaled, and that the logit blip with the treatment-free
//! and blip terms as its association model is that model's coefficients.

use epistat_causal::balancing::WeightVariance;
use epistat_causal::engine::{
    GestInput, GestStage, GpsInput, GpsTreatment, ResponseInput, ResponseOptions, response_weights,
};
use epistat_causal::gps::{Gps, GpsEstimand};
use epistat_causal::snm::{BlipScale, GEstimation, StageTerms};
use epistat_causal::{Concept, Error, FitError};
use epistat_core::Classify;
use epistat_glm::Family;
use epistat_kernels::math;
use epistat_linalg::Mat;
use epistat_testkit::{BadInput, assert_rejects_bad_input_with_codes};

const N: usize = 80;

fn x(i: usize) -> f64 {
    ((i * 7 % 13) as f64 - 6.0) / 6.5
}

fn design() -> Mat<f64> {
    Mat::from_fn(N, 2, |i, j| if j == 0 { 1.0 } else { x(i) })
}

fn levels() -> Vec<usize> {
    (0..N)
        .map(|i| (i * 5 + usize::from(x(i) > 0.0)) % 3)
        .collect()
}

fn dose() -> Vec<f64> {
    (0..N)
        .map(|i| 0.5 * x(i) + ((i * 11 % 9) as f64 - 4.0) / 9.0)
        .collect()
}

fn beside(bad: BadInput) -> Concept {
    match bad {
        BadInput::Empty => Concept::Length,
        other => other.code(),
    }
}

#[test]
fn bad_columns_are_refused() {
    let d = design();
    let good = dose();
    assert_rejects_bad_input_with_codes("gps continuous", beside, |bad| {
        (bad != BadInput::Unsorted).then(|| {
            let c = bad.column(&good);
            Gps::new(GpsEstimand::Ate)
                .fit_data(&GpsInput {
                    treatment: GpsTreatment::Continuous(&c),
                    design: d.as_ref(),
                    weight: None,
                })
                .map(|_| ())
        })
    });
}

#[test]
fn rules_of_the_method_are_refused() {
    let d = design();
    let a = levels();
    let dose = dose();
    let one = vec![0; N];
    let gap: Vec<usize> = a.iter().map(|&l| if l == 1 { 2 } else { l }).collect();
    let no_intercept = Mat::from_fn(N, 1, |i, _| x(i));
    let att = |focal: &str| GpsEstimand::Att(focal.to_string());
    let cases: [(&str, GpsTreatment<'_>, &Mat<f64>, GpsEstimand); 6] = [
        (
            "one level",
            GpsTreatment::Levels(&one),
            &d,
            GpsEstimand::Ate,
        ),
        (
            "a level without persons",
            GpsTreatment::Levels(&gap),
            &d,
            GpsEstimand::Ate,
        ),
        (
            "no intercept",
            GpsTreatment::Levels(&a),
            &no_intercept,
            GpsEstimand::Ate,
        ),
        (
            "ATT with a focal level that is not a level's number",
            GpsTreatment::Levels(&a),
            &d,
            att("none"),
        ),
        (
            "a focal level outside",
            GpsTreatment::Levels(&a),
            &d,
            att("3"),
        ),
        (
            "ATT of a continuous treatment",
            GpsTreatment::Continuous(&dose),
            &d,
            att("0"),
        ),
    ];
    for (what, treatment, design, estimand) in cases {
        let error = Gps::new(estimand)
            .fit_data(&GpsInput {
                treatment,
                design: design.as_ref(),
                weight: None,
            })
            .unwrap_err();
        assert_eq!(error.code(), Concept::Domain, "{what}: {error}");
    }
}

#[test]
fn response_weights_refuse_and_ignore_incomplete_rows() {
    let d = design();
    let all = vec![true; N];
    let no_intercept = Mat::from_fn(N, 1, |i, _| x(i));
    let complete: Vec<bool> = (0..N)
        .map(|i| (i * 7 + usize::from(x(i) > 0.0)) % 4 != 0)
        .collect();
    for (what, c, z) in [
        ("all complete", &all, &d),
        ("no intercept", &complete, &no_intercept),
    ] {
        let error = response_weights(
            &ResponseInput {
                complete: c,
                design: z.as_ref(),
                weight: None,
            },
            &ResponseOptions::default(),
        )
        .unwrap_err();
        assert_eq!(error.code(), Concept::Domain, "{what}: {error}");
    }
    let w = response_weights(
        &ResponseInput {
            complete: &complete,
            design: d.as_ref(),
            weight: None,
        },
        &ResponseOptions::default(),
    )
    .expect("response_weights");
    let y: Vec<f64> = (0..N)
        .map(|i| f64::from(u8::from((i * 3 + 1) % 5 < 2)))
        .collect();
    let fit = |filler: f64| {
        let x = Mat::from_fn(N, 2, |i, j| match j {
            0 => 1.0,
            _ if complete[i] => dose()[i],
            _ => filler,
        });
        let r = w
            .weighted_glm_data(
                &y,
                x.as_ref(),
                Family::Binomial,
                None,
                WeightVariance::Estimated,
            )
            .expect("glm");
        (r.estimates().to_vec(), r.covariance().clone())
    };
    assert_eq!(fit(0.0), fit(1e6));
}

fn treated() -> Vec<f64> {
    (0..N)
        .map(|i| f64::from(u8::from((i * 7 + usize::from(x(i) > 0.0) * 3) % 5 < 2)))
        .collect()
}

fn gest(
    outcome: &[f64],
    treatment: &[f64],
    propensity: &Mat<f64>,
    stages: usize,
) -> Result<(), FitError<epistat_causal::snm::Gest, Error>> {
    let d = design();
    let stage = GestStage {
        treatment,
        propensity: propensity.as_ref(),
        blip: d.as_ref(),
        treatment_free: d.as_ref(),
    };
    GEstimation::new(Vec::<StageTerms>::new())
        .fit_data(&GestInput {
            outcome,
            stages: &[stage; 2][..stages],
            weight: None,
            cluster: None,
            association: None,
        })
        .map(|_| ())
}

#[test]
fn g_estimation_refuses_bad_columns_and_rules() {
    let d = design();
    let a = treated();
    let y = dose();
    assert_rejects_bad_input_with_codes("g-estimation outcome", BadInput::code, |bad| {
        (bad != BadInput::Unsorted).then(|| gest(&bad.column(&y), &a, &d, 1))
    });
    let two: Vec<f64> = a.iter().map(|v| 2.0 * v).collect();
    let no_intercept = Mat::from_fn(N, 1, |i, _| x(i));
    for (what, error) in [
        ("a treatment of 0 and 2", gest(&y, &two, &d, 1)),
        ("no intercept", gest(&y, &a, &no_intercept, 1)),
    ] {
        assert_eq!(error.unwrap_err().code(), Concept::Domain, "{what}");
    }
    assert!(gest(&y, &a, &d, 0).is_err(), "no stages");
}

/// G-estimation at one stage with the design `(1, x)` throughout and the
/// blip on `scale`.
fn gest_scale(
    outcome: &[f64],
    association: Option<&Mat<f64>>,
    scale: BlipScale,
    stages: usize,
) -> Result<epistat_causal::snm::Gest, FitError<epistat_causal::snm::Gest, Error>> {
    let d = design();
    let a = treated();
    let stage = GestStage {
        treatment: &a,
        propensity: d.as_ref(),
        blip: d.as_ref(),
        treatment_free: d.as_ref(),
    };
    GEstimation::new(Vec::<StageTerms>::new())
        .scale(scale)
        .fit_data(&GestInput {
            outcome,
            stages: &[stage; 2][..stages],
            weight: None,
            cluster: None,
            association: association.map(Mat::as_ref),
        })
}

fn binary_outcome() -> Vec<f64> {
    dose()
        .iter()
        .map(|&y| f64::from(u8::from(y > 0.0)))
        .collect()
}

/// The association design `(1, x, A, A x)`.
fn saturated() -> Mat<f64> {
    let a = treated();
    Mat::from_fn(N, 4, |i, j| [1.0, x(i), a[i], a[i] * x(i)][j])
}

#[test]
fn the_log_and_logit_blips_refuse_what_they_do_not_take() {
    let positive: Vec<f64> = dose().iter().map(|y| math::exp(*y)).collect();
    let binary = binary_outcome();
    let association = saturated();
    let short = Mat::from_fn(N - 1, 2, |i, j| [1.0, x(i)][j]);
    let invalid = [
        (
            "a negative outcome with the log blip",
            gest_scale(&dose(), None, BlipScale::Log, 1),
        ),
        (
            "an outcome of zeros with the log blip",
            gest_scale(&[0.0; N], None, BlipScale::Log, 1),
        ),
        (
            "an outcome not 0 or 1 with the logit blip",
            gest_scale(&positive, Some(&association), BlipScale::Logit, 1),
        ),
        (
            "the logit blip without an association model",
            gest_scale(&binary, None, BlipScale::Logit, 1),
        ),
        (
            "the logit blip at two stages",
            gest_scale(&binary, Some(&association), BlipScale::Logit, 2),
        ),
        (
            "an association model with the log blip",
            gest_scale(&positive, Some(&association), BlipScale::Log, 1),
        ),
        (
            "an association model with the linear blip",
            gest_scale(&positive, Some(&association), BlipScale::Linear, 1),
        ),
    ];
    for (what, result) in invalid {
        assert_eq!(result.unwrap_err().code(), Concept::Domain, "{what}");
    }
    // The refusal of several stages names what to use instead.
    let error = gest_scale(&binary, Some(&association), BlipScale::Logit, 2).unwrap_err();
    let message = error.to_string();
    for alternative in ["log blip", "g-formula", "marginal structural model"] {
        assert!(message.contains(alternative), "{message}");
    }
    let error = gest_scale(&binary, Some(&short), BlipScale::Logit, 1).unwrap_err();
    assert_eq!(
        error.code(),
        Concept::Length,
        "an association model of other rows"
    );
    assert!(gest_scale(&positive, None, BlipScale::Log, 2).is_ok());
}

#[test]
fn the_log_blip_does_not_move_when_the_outcome_is_scaled() {
    let positive: Vec<f64> = dose().iter().map(|y| math::exp(*y)).collect();
    let scaled: Vec<f64> = positive.iter().map(|y| 8.0 * y).collect();
    let fit = gest_scale(&positive, None, BlipScale::Log, 1).expect("g_estimation");
    let times = gest_scale(&scaled, None, BlipScale::Log, 1).expect("g_estimation");
    // Both solve to a step of `1e-10` and then take it, so they agree far
    // below that; the intercept moves by `ln 8`.
    for (a, b) in fit.blip().iter().zip(&times.blip()) {
        assert!((a - b).abs() < 1e-12, "{a} against {b}");
    }
    let shift = times.stages()[0].treatment_free()[0] - fit.stages()[0].treatment_free()[0];
    assert!((shift - math::ln(8.0_f64)).abs() < 1e-12, "{shift}");
    assert_eq!(fit.covariance().dim(), times.covariance().dim());
    for i in 0..2 {
        let (a, b) = (
            fit.covariance().get(i, i).unwrap(),
            times.covariance().get(i, i).unwrap(),
        );
        assert!((a - b).abs() < 1e-10 * a, "{a} against {b}");
    }
}

#[test]
fn the_logit_blip_with_the_saturated_association_is_its_coefficients() {
    // With the association model `(1, x, A, A x)` the blipped-down outcome
    // `expit(m - A h' psi)` at the model's own `psi` does not depend on the
    // treatment, and the treatment-free model `(1, x)` fits it exactly, so
    // the estimating equations hold there whatever the treatment model.
    let binary = binary_outcome();
    let association = saturated();
    let fit = gest_scale(&binary, Some(&association), BlipScale::Logit, 1).expect("g_estimation");
    let gamma = fit.stages()[0].association();
    for (psi, want) in fit.blip().iter().zip(&gamma[2..]) {
        assert!((psi - want).abs() < 1e-10, "{psi} against {want}");
    }
    for (beta, want) in fit.stages()[0].treatment_free().iter().zip(&gamma[..2]) {
        assert!((beta - want).abs() < 1e-10, "{beta} against {want}");
    }
}
