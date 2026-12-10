//! Regression-based mediation's refusals and properties: bad columns, a
//! logistic model of a variable that is not binary, clusters with the
//! model-based variance, equal exposure levels, the identity `TE = PNDE + TNIE
//! = TNDE + PNIE`, and the effects without interaction.

use epistat_causal::engine::MediationInput;
use epistat_causal::mediation::{
    ExposureLevels, MediateRegression, Mediation, MediationModels, MediationVariance, Regression,
};
use epistat_causal::{CaseWeights, Concept, Error, FitError};
use epistat_core::Classify;
use epistat_kernels::math;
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

const LEVELS: ExposureLevels = ExposureLevels {
    exposed: 1.0,
    reference: 0.0,
};

/// The specification of linear models, the defaults of the estimator.
fn linear() -> MediateRegression {
    MediateRegression::new(
        MediationModels {
            mediator: Regression::Linear,
            outcome: Regression::Linear,
        },
        LEVELS,
    )
}

fn mediate(spec: &MediateRegression, input: &MediationInput<'_>) -> Result<Mediation, Error> {
    spec.fit_data(input).map_err(FitError::into_error)
}

fn beside(bad: BadInput) -> Concept {
    match bad {
        BadInput::Empty => Concept::Length,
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
                            mediate(&linear(), &i).map(|_| ())
                        });
                    }
                };
                mediate(&linear(), &i).map(|_| ())
            })
        });
    }
    let short = [0.0];
    let i = MediationInput {
        covariates_at: Some(&short[..0]),
        ..base
    };
    let error = mediate(&linear(), &i).unwrap_err();
    assert_eq!(error.code(), Concept::Length);
}

#[test]
fn rules_of_the_method_are_refused() {
    let d = data();
    let base = input(&d);
    let logistic_mediator = MediateRegression::new(
        MediationModels {
            mediator: Regression::Logistic,
            outcome: Regression::Linear,
        },
        LEVELS,
    );
    let cases: [(&str, MediationInput<'_>, MediateRegression); 3] = [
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
            linear(),
        ),
        (
            "equal levels",
            base,
            MediateRegression::new(
                MediationModels {
                    mediator: Regression::Linear,
                    outcome: Regression::Linear,
                },
                ExposureLevels {
                    exposed: 0.0,
                    reference: 0.0,
                },
            ),
        ),
    ];
    for (what, i, spec) in cases {
        let error = mediate(&spec, &i).unwrap_err();
        assert_eq!(error.code(), Concept::Domain, "{what}: {error}");
    }
    // One cluster leaves no robust variance.
    let one = MediationInput {
        cluster: Some(&[0; N]),
        ..base
    };
    let error = mediate(&linear().variance(MediationVariance::Robust), &one).unwrap_err();
    assert_eq!(error.code(), Concept::Domain);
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
            let spec = MediateRegression::new(
                MediationModels {
                    mediator: Regression::Linear,
                    outcome: model,
                },
                LEVELS,
            )
            .interaction(interaction);
            let fit = mediate(&spec, &i).expect("mediate_regression");
            let v = |e: epistat_core::Estimate| {
                if fit.scale().is_log() {
                    math::ln(e.estimate)
                } else {
                    e.estimate
                }
            };
            let te = v(*fit.total());
            let tolerance = 1e-13 * te.abs().max(1.0);
            assert!((v(*fit.pure_direct()) + v(*fit.total_indirect()) - te).abs() <= tolerance);
            assert!((v(*fit.total_direct()) + v(*fit.pure_indirect()) - te).abs() <= tolerance);
            if !interaction && model == Regression::Linear {
                // Without interaction the direct effects are one, and the
                // indirect effect is the product of the coefficients.
                assert_eq!(fit.pure_direct().estimate, fit.total_direct().estimate);
                let product = fit.mediator_coefficients()[1] * fit.outcome_coefficients()[2];
                assert!((fit.total_indirect().estimate - product).abs() <= 1e-14);
            }
        }
    }
}
