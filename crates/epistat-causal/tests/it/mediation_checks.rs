//! Regression-based mediation's refusals and properties: bad columns, a
//! logistic model of a variable that is not binary, clusters with the
//! model-based variance, equal exposure levels, the identity `TE = PNDE + TNIE
//! = TNDE + PNIE`, and the effects without interaction.

use epistat_causal::mediation::{
    MediationInput, MediationOptions, MediationVariance, Regression, mediate_regression,
};
use epistat_causal::{CaseWeights, Error};
use epistat_core::Classify;
use epistat_linalg::Mat;
use epistat_testkit::{BadInput, assert_rejects_bad_input_with_codes};

const N: usize = 80;

fn x(i: usize) -> f64 {
    ((i * 7 % 13) as f64 - 6.0) / 6.5
}

struct Data {
    y: Vec<f64>,
    yb: Vec<f64>,
    a: Vec<f64>,
    m: Vec<f64>,
    c: Mat<f64>,
}

fn data() -> Data {
    let a: Vec<f64> = (0..N)
        .map(|i| f64::from(u8::from((i * 5 + 3) % 7 < 3)))
        .collect();
    let m: Vec<f64> = (0..N)
        .map(|i| 0.5 * a[i] + 0.3 * x(i) + ((i * 11 % 9) as f64 - 4.0) / 9.0)
        .collect();
    let y = (0..N)
        .map(|i| 0.2 + 0.4 * a[i] + 0.7 * m[i] + ((i * 3 % 11) as f64 - 5.0) / 11.0)
        .collect();
    let yb = (0..N)
        .map(|i| f64::from(u8::from((i * 3 + 1) % 5 < 2)))
        .collect();
    Data {
        y,
        yb,
        a,
        m,
        c: Mat::from_fn(N, 1, |i, _| x(i)),
    }
}

fn input(d: &Data) -> MediationInput<'_> {
    MediationInput {
        outcome: &d.y,
        exposure: &d.a,
        mediator: &d.m,
        covariates: d.c.as_ref(),
        covariates_at: None,
        weight: None,
        cluster: None,
    }
}

fn beside(bad: BadInput) -> &'static str {
    match bad {
        BadInput::Empty => "input.length",
        other => other.code(),
    }
}

#[test]
fn bad_columns_are_refused() {
    let d = data();
    let base = input(&d);
    for (name, good) in [
        ("exposure", &d.a),
        ("mediator", &d.m),
        ("weight", &vec![1.0; N]),
    ] {
        assert_rejects_bad_input_with_codes(&format!("mediate {name}"), beside, |bad| {
            (bad != BadInput::Unsorted).then(|| {
                let c = bad.column(good);
                let i = match name {
                    "exposure" => MediationInput {
                        exposure: &c,
                        ..base
                    },
                    "mediator" => MediationInput {
                        mediator: &c,
                        ..base
                    },
                    _ => {
                        return CaseWeights::new(&c).map_err(Error::from).and_then(|w| {
                            let i = MediationInput {
                                weight: Some(w),
                                ..base
                            };
                            mediate_regression(&i, &MediationOptions::default()).map(|_| ())
                        });
                    }
                };
                mediate_regression(&i, &MediationOptions::default()).map(|_| ())
            })
        });
    }
    let short = [0.0];
    let i = MediationInput {
        covariates_at: Some(&short[..0]),
        ..base
    };
    let error = mediate_regression(&i, &MediationOptions::default()).unwrap_err();
    assert_eq!(error.code(), "input.length");
}

#[test]
fn rules_of_the_method_are_refused() {
    let d = data();
    let base = input(&d);
    let logistic_mediator = MediationOptions {
        mediator_model: Regression::Logistic,
        ..MediationOptions::default()
    };
    let cases: [(&str, MediationInput<'_>, MediationOptions); 3] = [
        (
            "a logistic mediator that is not binary",
            base,
            logistic_mediator,
        ),
        (
            "clusters with the model-based variance",
            MediationInput {
                cluster: Some(&[0; N]),
                ..base
            },
            MediationOptions::default(),
        ),
        (
            "equal levels",
            base,
            MediationOptions {
                exposed: 0.0,
                ..MediationOptions::default()
            },
        ),
    ];
    for (what, i, o) in cases {
        let error = mediate_regression(&i, &o).unwrap_err();
        assert_eq!(error.code(), "causal.invalid", "{what}: {error}");
    }
    // One cluster leaves no robust variance.
    let one = MediationInput {
        cluster: Some(&[0; N]),
        ..base
    };
    let error = mediate_regression(
        &one,
        &MediationOptions {
            variance: MediationVariance::Robust,
            ..MediationOptions::default()
        },
    )
    .unwrap_err();
    assert_eq!(error.code(), "causal.invalid");
}

#[test]
fn the_effects_add_up() {
    let d = data();
    for (outcome, model) in [(&d.y, Regression::Linear), (&d.yb, Regression::Logistic)] {
        for interaction in [true, false] {
            let i = MediationInput {
                outcome,
                ..input(&d)
            };
            let fit = mediate_regression(
                &i,
                &MediationOptions {
                    outcome_model: model,
                    interaction,
                    ..MediationOptions::default()
                },
            )
            .expect("mediate_regression");
            let v = |e: epistat_core::Estimate| {
                if fit.scale.is_log() {
                    e.estimate.ln()
                } else {
                    e.estimate
                }
            };
            let te = v(fit.total);
            let tolerance = 1e-13 * te.abs().max(1.0);
            assert!((v(fit.pure_direct) + v(fit.total_indirect) - te).abs() <= tolerance);
            assert!((v(fit.total_direct) + v(fit.pure_indirect) - te).abs() <= tolerance);
            if !interaction && model == Regression::Linear {
                // Without interaction the direct effects are one, and the
                // indirect effect is the product of the coefficients.
                assert_eq!(fit.pure_direct.estimate, fit.total_direct.estimate);
                let product = fit.mediator_coefficients[1] * fit.outcome_coefficients[2];
                assert!((fit.total_indirect.estimate - product).abs() <= 1e-14);
            }
        }
    }
}
