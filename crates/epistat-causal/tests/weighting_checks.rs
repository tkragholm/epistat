//! Refusals of the generalised propensity score weights (bad columns, a single
//! level, a level without persons, a design without an intercept, the ATT
//! without a focal level or for a continuous treatment) and of the weights for
//! missing covariates (no incomplete person, no intercept), and that the
//! covariates of incomplete persons do not enter; bad columns and the rules of
//! g-estimation (a treatment that is not 0 and 1, no intercept, no stages).

use epistat_causal::balance::WeightVariance;
use epistat_causal::gps::{GpsInput, GpsOptions, GpsTreatment, gps_weights};
use epistat_causal::missing::{ResponseInput, ResponseOptions, response_weights};
use epistat_causal::snm::{GestInput, GestOptions, GestStage, g_estimation};
use epistat_causal::{Error, Estimand};
use epistat_core::Classify;
use epistat_glm::Family;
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

fn beside(bad: BadInput) -> &'static str {
    match bad {
        BadInput::Empty => "input.length",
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
            gps_weights(
                &GpsInput {
                    treatment: GpsTreatment::Continuous(&c),
                    design: d.as_ref(),
                    weight: None,
                },
                &GpsOptions::default(),
            )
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
    let att = |focal| GpsOptions {
        estimand: Estimand::Att,
        focal,
        ..GpsOptions::default()
    };
    let cases: [(&str, GpsTreatment<'_>, &Mat<f64>, GpsOptions); 6] = [
        (
            "one level",
            GpsTreatment::Levels(&one),
            &d,
            GpsOptions::default(),
        ),
        (
            "a level without persons",
            GpsTreatment::Levels(&gap),
            &d,
            GpsOptions::default(),
        ),
        (
            "no intercept",
            GpsTreatment::Levels(&a),
            &no_intercept,
            GpsOptions::default(),
        ),
        (
            "ATT without a focal level",
            GpsTreatment::Levels(&a),
            &d,
            att(None),
        ),
        (
            "a focal level outside",
            GpsTreatment::Levels(&a),
            &d,
            att(Some(3)),
        ),
        (
            "ATT of a continuous treatment",
            GpsTreatment::Continuous(&dose),
            &d,
            att(Some(0)),
        ),
    ];
    for (what, treatment, design, opts) in cases {
        let error: Error = gps_weights(
            &GpsInput {
                treatment,
                design: design.as_ref(),
                weight: None,
            },
            &opts,
        )
        .unwrap_err();
        assert_eq!(error.code(), "causal.invalid", "{what}: {error}");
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
        assert_eq!(error.code(), "causal.invalid", "{what}: {error}");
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
            .weighted_glm(
                &y,
                x.as_ref(),
                Family::Binomial,
                None,
                WeightVariance::Estimated,
            )
            .expect("glm");
        (r.coefficients, r.covariance)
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
) -> Result<(), Error> {
    let d = design();
    let stage = GestStage {
        treatment,
        propensity: propensity.as_ref(),
        blip: d.as_ref(),
        treatment_free: d.as_ref(),
    };
    g_estimation(
        &GestInput {
            outcome,
            stages: &[stage; 2][..stages],
            weight: None,
            cluster: None,
        },
        &GestOptions::default(),
    )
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
        assert_eq!(error.unwrap_err().code(), "causal.invalid", "{what}");
    }
    assert!(gest(&y, &a, &d, 0).is_err(), "no stages");
}
