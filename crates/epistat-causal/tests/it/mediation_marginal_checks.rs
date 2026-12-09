//! The weighting and interventional mediation estimators' refusals and
//! properties: bad columns, the rules of each method, the means with the
//! exposure and the mediator at the same level against inverse probability
//! weighting, and the effects as differences of the means.

use crate::mediation_sim::{Confounded, simulate_confounded};

use epistat_causal::balancing::OutcomeOptions;
use epistat_causal::ipw::{PropensityInput, PropensityOptions, propensity_weights};
use epistat_causal::mediation::{
    InterventionalInput, InterventionalOptions, MarginalMediation, MediationInput, Regression,
    WeightingForm, WeightingOptions, mediate_interventional, mediate_weighting,
};
use epistat_causal::{CaseWeights, Error};
use epistat_core::Classify;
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

fn beside(bad: BadInput) -> &'static str {
    match bad {
        BadInput::Empty => "input.length",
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
                            mediate_weighting(&i, &WeightingOptions::default()).map(|_| ())
                        });
                    }
                };
                mediate_weighting(&i, &WeightingOptions::default()).map(|_| ())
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
                mediate_interventional(&i, &InterventionalOptions::default()).map(|_| ())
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
    let logistic = WeightingOptions {
        mediator_model: Regression::Logistic,
        ..WeightingOptions::default()
    };
    let cases: [(&str, MediationInput<'_>, WeightingOptions); 5] = [
        (
            "an exposure at a third level",
            MediationInput {
                exposure: &continuous,
                ..base
            },
            WeightingOptions::default(),
        ),
        (
            "covariate values",
            MediationInput {
                covariates_at: Some(&at),
                ..base
            },
            WeightingOptions::default(),
        ),
        ("a logistic mediator that is not binary", base, logistic),
        (
            "a controlled level of a binary mediator other than 0 and 1",
            MediationInput {
                mediator: &d.mb,
                ..base
            },
            WeightingOptions {
                mediator_level: 0.5,
                ..logistic
            },
        ),
        (
            "equal levels",
            base,
            WeightingOptions {
                exposed: 0.0,
                ..WeightingOptions::default()
            },
        ),
    ];
    for (what, i, o) in cases {
        let error = mediate_weighting(&i, &o).unwrap_err();
        assert_eq!(error.code(), "causal.invalid", "{what}: {error}");
    }
    let inter = interventional_input(&d);
    let cases: [(&str, InterventionalOptions); 3] = [
        (
            "a logistic confounder model of a continuous mediator",
            InterventionalOptions {
                mediator_model: Regression::Logistic,
                ..InterventionalOptions::default()
            },
        ),
        (
            "a logistic model of a continuous outcome",
            InterventionalOptions {
                outcome_model: Regression::Logistic,
                ..InterventionalOptions::default()
            },
        ),
        (
            "equal levels",
            InterventionalOptions {
                reference: 1.0,
                ..InterventionalOptions::default()
            },
        ),
    ];
    for (what, o) in cases {
        let error = mediate_interventional(&inter, &o).unwrap_err();
        assert_eq!(error.code(), "causal.invalid", "{what}: {error}");
    }
    for nodes in [0, 101] {
        let error = mediate_interventional(
            &inter,
            &InterventionalOptions {
                nodes,
                ..InterventionalOptions::default()
            },
        )
        .unwrap_err();
        assert_eq!(error.code(), "input.domain", "nodes {nodes}: {error}");
    }
}

/// The effects are the differences of the means, and their table rows the
/// estimates.
fn assert_effects_add_up(fit: &MarginalMediation) {
    let [[y00, y01], [y10, y11]] = fit.nested.map(|r| r.map(|e| e.estimate));
    let tolerance = 1e-15 * 4.0;
    for (got, want) in [
        (fit.pure_direct.estimate, y10 - y00),
        (fit.total_indirect.estimate, y11 - y10),
        (fit.total_direct.estimate, y11 - y01),
        (fit.pure_indirect.estimate, y01 - y00),
        (fit.total.estimate, y11 - y00),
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
    let ipw = propensity_weights(
        &PropensityInput {
            treatment: &treated,
            design: z.as_ref(),
            weight: None,
        },
        &PropensityOptions::default(),
    )
    .expect("ipw")
    .mean_difference(&d.y, None, &OutcomeOptions::default())
    .expect("means");
    for form in [WeightingForm::MediatorRatio, WeightingForm::ExposureModels] {
        let fit = mediate_weighting(
            &weighting_input(&d),
            &WeightingOptions {
                form,
                ..WeightingOptions::default()
            },
        )
        .expect("weighting");
        assert_effects_add_up(&fit);
        // The same Hájek means with the propensity model in the variance;
        // the propensity models are fitted to different rules of
        // convergence, which moves the means at 1e-10.
        for (got, want) in [
            (fit.nested[1][1], ipw.contrast.mean1),
            (fit.nested[0][0], ipw.contrast.mean0),
        ] {
            assert!((got.estimate - want.estimate).abs() <= 1e-9, "{form:?}");
            let (g, w) = (got.se.expect("se"), want.se.expect("se"));
            assert!((g - w).abs() <= 1e-8 * w, "{form:?}: {g} against {w}");
        }
    }
    for (mediator, model) in [(&d.mb, Regression::Logistic), (&d.m, Regression::Linear)] {
        let fit = mediate_interventional(
            &InterventionalInput {
                outcome: &d.y,
                mediator,
                ..interventional_input(&d)
            },
            &InterventionalOptions {
                confounder_model: Regression::Logistic,
                mediator_model: model,
                outcome_model: Regression::Logistic,
                ..InterventionalOptions::default()
            },
        )
        .expect("interventional");
        assert_effects_add_up(&fit);
    }
}
