//! The weighting and interventional mediation estimators' refusals and
//! properties: bad columns, the rules of each method, the means with the
//! exposure and the mediator at the same level against inverse probability
//! weighting, and the effects as differences of the means.

use crate::mediation_sim::{Confounded, simulate_confounded};

use epistat_causal::engine::{InterventionalInput, MediationInput};
use epistat_causal::Estimand;
use epistat_causal::ipw::{Ipw, IpwInput};
use epistat_causal::mediation::{
    ExposureLevels, MarginalMediation, MediateInterventional, MediateWeighting, Regression,
    WeightingForm,
};
use epistat_causal::{CaseWeights, Concept, Error, FitError};
use epistat_core::Classify;
use epistat_glm::engine::GlmData;
use epistat_linalg::Mat;
use epistat_testkit::{BadInput, assert_rejects_bad_input_with_codes};

fn weighting_input(d: &Confounded) -> MediationInput<'_> {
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

fn interventional_input(d: &Confounded) -> InterventionalInput<'_> {
    InterventionalInput {
        outcome: &d.yl,
        exposure: &d.a,
        mediator: &d.m,
        confounder: &d.l,
        covariates: d.c.as_ref(),
        weight: None,
        cluster: None,
    }
}

const LEVELS: ExposureLevels = ExposureLevels {
    exposed: 1.0,
    reference: 0.0,
};

fn weighting() -> MediateWeighting {
    MediateWeighting::new(LEVELS)
}

fn interventional() -> MediateInterventional {
    MediateInterventional::new(LEVELS)
}

fn mediate_weighting(
    spec: &MediateWeighting,
    input: &MediationInput<'_>,
) -> Result<MarginalMediation, Error> {
    spec.fit_data(input).map_err(FitError::into_error)
}

fn mediate_interventional(
    spec: &MediateInterventional,
    input: &InterventionalInput<'_>,
) -> Result<MarginalMediation, Error> {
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
    let d = simulate_confounded();
    let base = weighting_input(&d);
    let inter = interventional_input(&d);
    let ones = vec![1.0; d.y.len()];
    for (name, good) in [("outcome", &d.y), ("mediator", &d.m), ("weight", &ones)] {
        // An empty first column is an empty input; a later one is a length.
        let code = |bad: BadInput| {
            if name == "outcome" {
                bad.code()
            } else {
                beside(bad)
            }
        };
        assert_rejects_bad_input_with_codes(&format!("weighting {name}"), code, |bad| {
            (bad != BadInput::Unsorted).then(|| {
                let c = bad.column(good);
                let i = match name {
                    "outcome" => MediationInput {
                        outcome: &c,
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
                            mediate_weighting(&weighting(), &i).map(|_| ())
                        });
                    }
                };
                mediate_weighting(&weighting(), &i).map(|_| ())
            })
        });
    }
    for (name, good) in [("outcome", &d.yl), ("confounder", &d.l), ("mediator", &d.m)] {
        let code = |bad: BadInput| {
            if name == "outcome" {
                bad.code()
            } else {
                beside(bad)
            }
        };
        assert_rejects_bad_input_with_codes(&format!("interventional {name}"), code, |bad| {
            (bad != BadInput::Unsorted).then(|| {
                let c = bad.column(good);
                let i = match name {
                    "outcome" => InterventionalInput {
                        outcome: &c,
                        ..inter
                    },
                    "confounder" => InterventionalInput {
                        confounder: &c,
                        ..inter
                    },
                    _ => InterventionalInput {
                        mediator: &c,
                        ..inter
                    },
                };
                mediate_interventional(&interventional(), &i).map(|_| ())
            })
        });
    }
}

#[test]
fn rules_of_the_methods_are_refused() {
    let d = simulate_confounded();
    let base = weighting_input(&d);
    let continuous: Vec<f64> = d.a.iter().map(|a| a + 0.5).collect();
    let at = [0.0, 0.0];
    let logistic = weighting().mediator_model(Regression::Logistic);
    let cases: [(&str, MediationInput<'_>, MediateWeighting); 5] = [
        (
            "an exposure at a third level",
            MediationInput {
                exposure: &continuous,
                ..base
            },
            weighting(),
        ),
        (
            "covariate values",
            MediationInput {
                covariates_at: Some(&at),
                ..base
            },
            weighting(),
        ),
        (
            "a logistic mediator that is not binary",
            base,
            logistic.clone(),
        ),
        (
            "a controlled level of a binary mediator other than 0 and 1",
            MediationInput {
                mediator: &d.mb,
                ..base
            },
            logistic.mediator_level(0.5),
        ),
        (
            "equal levels",
            base,
            MediateWeighting::new(ExposureLevels {
                exposed: 0.0,
                reference: 0.0,
            }),
        ),
    ];
    for (what, i, spec) in cases {
        let error = mediate_weighting(&spec, &i).unwrap_err();
        assert_eq!(error.code(), Concept::Domain, "{what}: {error}");
    }
    let inter = interventional_input(&d);
    let cases: [(&str, MediateInterventional); 3] = [
        (
            "a logistic confounder model of a continuous mediator",
            interventional().mediator_model(Regression::Logistic),
        ),
        (
            "a logistic model of a continuous outcome",
            interventional().outcome_model(Regression::Logistic),
        ),
        (
            "equal levels",
            MediateInterventional::new(ExposureLevels {
                exposed: 1.0,
                reference: 1.0,
            }),
        ),
    ];
    for (what, spec) in cases {
        let error = mediate_interventional(&spec, &inter).unwrap_err();
        assert_eq!(error.code(), Concept::Domain, "{what}: {error}");
    }
    for nodes in [0, 101] {
        let error = mediate_interventional(&interventional().quadrature_nodes(nodes), &inter)
            .unwrap_err();
        assert_eq!(error.code(), Concept::Domain, "nodes {nodes}: {error}");
    }
}

/// The effects are the differences of the means, and their table rows the
/// estimates.
fn assert_effects_add_up(fit: &MarginalMediation) {
    let [[y00, y01], [y10, y11]] = fit.nested().map(|r| r.map(|e| e.estimate));
    let tolerance = 1e-15 * 4.0;
    for (got, want) in [
        (fit.pure_direct().estimate, y10 - y00),
        (fit.total_indirect().estimate, y11 - y10),
        (fit.total_direct().estimate, y11 - y01),
        (fit.pure_indirect().estimate, y01 - y00),
        (fit.total().estimate, y11 - y00),
    ] {
        assert!((got - want).abs() <= tolerance * want.abs().max(1.0));
    }
}

#[test]
fn equal_levels_are_inverse_probability_weighting() {
    let d = simulate_confounded();
    let n = d.y.len();
    let treated: Vec<bool> = d.a.iter().map(|&a| a > 0.5).collect();
    let z = Mat::from_fn(n, 3, |i, j| if j == 0 { 1.0 } else { d.c[(i, j - 1)] });
    let y: Vec<f64> = treated.iter().map(|&a| f64::from(u8::from(a))).collect();
    let propensity = GlmData::builder(z.as_ref(), &y).build().expect("data");
    let ipw = Ipw::new(Estimand::Ate)
        .outcome("y")
        .fit_data(&IpwInput {
            propensity: &propensity,
            outcome: &d.y,
            cluster: None,
        })
        .expect("ipw");
    for form in [WeightingForm::MediatorRatio, WeightingForm::ExposureModels] {
        let fit = mediate_weighting(&weighting().form(form), &weighting_input(&d))
            .expect("weighting");
        assert_effects_add_up(&fit);
        // The same Hájek means with the propensity model in the variance;
        // the propensity models are fitted to different rules of
        // convergence, which moves the means at 1e-10.
        for (got, want) in [
            (fit.nested()[1][1], ipw.contrast().mean1),
            (fit.nested()[0][0], ipw.contrast().mean0),
        ] {
            assert!((got.estimate - want.estimate).abs() <= 1e-9, "{form:?}");
            let (g, w) = (got.se.expect("se"), want.se.expect("se"));
            assert!((g - w).abs() <= 1e-8 * w, "{form:?}: {g} against {w}");
        }
    }
    for (mediator, model) in [(&d.mb, Regression::Logistic), (&d.m, Regression::Linear)] {
        let spec = interventional()
            .confounder_model(Regression::Logistic)
            .mediator_model(model)
            .outcome_model(Regression::Logistic);
        let fit = mediate_interventional(
            &spec,
            &InterventionalInput {
                outcome: &d.y,
                mediator,
                ..interventional_input(&d)
            },
        )
        .expect("interventional");
        assert_effects_add_up(&fit);
    }
}
