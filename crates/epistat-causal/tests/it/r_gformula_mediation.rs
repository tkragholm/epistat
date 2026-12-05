//! Natural and interventional effects by the parametric g-formula, checked
//! against the exact value of the g-formula written out in R 4.6 and against
//! the other estimators of the crate. See `data/gformula_mediation.R`.
//!
//! # The tolerances
//!
//! The models are fitted by `epistat_glm`, whose normal equations agree with
//! R's QR to about `1e-11` relative on designs this well conditioned, as in
//! `r_gformula.rs`, so the coefficients are compared at `1e-11` relative and
//! `1e-13` absolute. The simulated means draw `m = 200000` persons with
//! replacement, so their Monte Carlo standard errors, which the result
//! reports, are those of the simulation given the fitted models, and the
//! exact values of R lie within four of them. The controlled direct effect
//! is simulated from the same draws as `gformula` simulates the two
//! strategies, so it is their difference up to the order of the sums,
//! `1e-13`.

use crate::mediation_sim::Layout;

use epistat_causal::Panel;
use epistat_causal::Seed;
use epistat_causal::gformula::{
    Action, Covariate, CovariateKind, GFormulaMediation, GFormulaOptions, Intervention, Mediator,
    NaturalEffects, Outcome, PersonPeriods, Reference as Strategy, Rule, SimulatedEstimate, Term,
    gformula_mediation,
};
use epistat_causal::mediation::{
    InterventionalInput, InterventionalOptions, Regression, mediate_interventional,
};
use epistat_linalg::Mat;
use epistat_testkit::load_json;
use serde::Deserialize;

#[derive(Deserialize)]
struct Versions {
    r: String,
}

#[derive(Deserialize)]
struct Confounded {
    a: Vec<f64>,
    l: Vec<f64>,
    m: Vec<f64>,
    y: Vec<f64>,
    coef: Vec<Vec<f64>>,
    nested: Vec<f64>,
    cde: f64,
}

#[derive(Deserialize)]
struct Point {
    m: Vec<f64>,
    y: Vec<f64>,
    coef: Vec<Vec<f64>>,
    rmse: f64,
    nested: Vec<f64>,
}

#[derive(Deserialize)]
struct Reference {
    versions: Versions,
    x: Vec<f64>,
    g: Vec<f64>,
    confounded: Confounded,
    point: Point,
}

fn reference() -> Reference {
    let r: Reference = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/gformula_mediation.json"
    ));
    assert!(r.versions.r.starts_with("R version 4."));
    r
}

fn options() -> GFormulaOptions {
    GFormulaOptions {
        simulated: Some(200_000),
        ..GFormulaOptions::new(Seed(20_261_208))
    }
}

fn assert_coefficients(got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len());
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() <= 1e-11 * w.abs() + 1e-13, "{g} against {w}");
    }
}

/// The nested means in the order of the reference, with their Monte Carlo
/// standard errors.
fn nested(fit: &GFormulaMediation) -> [(f64, f64); 4] {
    let [[y00, y01], [y10, y11]] = &fit.nested;
    [y11, y10, y01, y00].map(|q| {
        let e = q[0];
        (e.estimate.expect("estimate"), e.monte_carlo_se.expect("se"))
    })
}

#[test]
fn nested_means_match_the_exact_g_formula() {
    let r = reference();
    let c = &r.confounded;
    let layout = Layout::new(&c.a, &c.l, &c.m, &c.y, &r.x, &r.g);
    let fit = layout.run(&options());
    assert_eq!(fit.periods, vec![1]);
    let covariates = &fit.models.covariates;
    assert_coefficients(&covariates[0].as_ref().expect("L").coefficients, &c.coef[0]);
    assert_coefficients(&covariates[1].as_ref().expect("M").coefficients, &c.coef[1]);
    assert_coefficients(&fit.models.outcome.coefficients, &c.coef[2]);
    for ((got, se), want) in nested(&fit).into_iter().zip(&c.nested) {
        assert!(
            (got - want).abs() <= 4.0 * se,
            "{got} against {want}, se {se}"
        );
    }
    let cde = fit.controlled_direct.as_ref().expect("cde")[0];
    let (got, se) = (cde.estimate.expect("cde"), cde.monte_carlo_se.expect("se"));
    assert!(
        (got - c.cde).abs() <= 4.0 * se,
        "cde {got} against {}",
        c.cde
    );
    // The effects are the differences of the means, the proportion their
    // ratio.
    let [y11, y10, _, y00] = nested(&fit).map(|e| e.0);
    let effect = |q: &[SimulatedEstimate]| q[0].estimate.expect("e");
    assert!((effect(&fit.pure_direct) - (y10 - y00)).abs() <= 1e-13);
    assert!((effect(&fit.total_indirect) - (y11 - y10)).abs() <= 1e-13);
    let pm = effect(&fit.proportion_mediated);
    assert!((pm - effect(&fit.total_indirect) / effect(&fit.total)).abs() <= 1e-15);
}

#[test]
fn a_normal_mediator_matches_the_mediation_formula() {
    let r = reference();
    let p = &r.point;
    let n = p.m.len();
    let unit: Vec<u32> = (0..u32::try_from(n).unwrap())
        .flat_map(|i| [i, i])
        .collect();
    let period: Vec<i64> = (0..n).flat_map(|_| [0, 1]).collect();
    let twice = |f: &dyn Fn(usize) -> [f64; 2]| -> Vec<f64> { (0..n).flat_map(f).collect() };
    let (x, g) = (twice(&|i| [r.x[i]; 2]), twice(&|i| [r.g[i]; 2]));
    let v = twice(&|i| [r.confounded.a[i], p.m[i]]);
    let y = twice(&|i| [f64::NAN, p.y[i]]);
    let data = PersonPeriods {
        key: Panel::new(&unit, &period).expect("panel"),
        baseline: &[&x, &g],
        time_varying: &[&v],
    };
    let with = |terms: &[Term]| -> Vec<Term> {
        let mut t = terms.to_vec();
        t.extend([Term::Baseline(0), Term::Baseline(1)]);
        t
    };
    let models = [Covariate {
        kind: CovariateKind::Normal,
        terms: with(&[Term::Intercept, Term::Lag(0, 1)]),
        restriction: None,
    }];
    let outcome = Outcome::ContinuousEnd {
        value: &y,
        terms: with(&[
            Term::Intercept,
            Term::Lag(0, 1),
            Term::Current(0),
            Term::product(Term::Lag(0, 1), Term::Current(0)),
        ]),
    };
    let exposure = |a: f64| Intervention {
        rules: vec![Rule {
            variable: 0,
            action: Action::Set(a),
            periods: Some(vec![0]),
        }],
    };
    let effects = NaturalEffects {
        exposed: 0,
        reference: 1,
        mediators: vec![Mediator {
            variable: 0,
            periods: Some(vec![1]),
        }],
        controlled: None,
    };
    // Without the cut to the observed range the normal draws are those of
    // the model, whose mean the exact formula takes.
    let options = GFormulaOptions {
        truncate: false,
        ..options()
    };
    let fit = gformula_mediation(
        &data,
        &models,
        &outcome,
        &[exposure(1.0), exposure(0.0)],
        &effects,
        &options,
    )
    .expect("gformula_mediation");
    let model = fit.models.covariates[0].as_ref().expect("M");
    assert_coefficients(&model.coefficients, &p.coef[0]);
    assert!((model.rmse.expect("rmse") - p.rmse).abs() <= 1e-11 * p.rmse);
    assert_coefficients(&fit.models.outcome.coefficients, &p.coef[1]);
    assert!(fit.controlled_direct.is_none());
    for ((got, se), want) in nested(&fit).into_iter().zip(&p.nested) {
        assert!(
            (got - want).abs() <= 4.0 * se,
            "{got} against {want}, se {se}"
        );
    }
}

#[test]
fn the_controlled_direct_effect_is_that_of_gformula() {
    let r = reference();
    let c = &r.confounded;
    let layout = Layout::new(&c.a, &c.l, &c.m, &c.y, &r.x, &r.g);
    let options = GFormulaOptions {
        simulated: Some(20_000),
        ..options()
    };
    let fit = layout.run(&options);
    // The strategies of the controlled direct effect, run by gformula with
    // the same models, seed and persons.
    let plain = layout.controlled(&GFormulaOptions {
        reference: Strategy::Intervention(1),
        ..options
    });
    let want = plain.strategies[1].difference[0]
        .estimate
        .expect("difference");
    let got = fit.controlled_direct.as_ref().expect("cde")[0]
        .estimate
        .expect("cde");
    assert!((got - want).abs() <= 1e-13, "{got} against {want}");
}

#[test]
fn the_nested_means_match_the_interventional_estimator() {
    // The g-formula's models are those of the interventional g-computation,
    // so the two estimate the same nested means, the one by simulation and
    // the other exactly.
    let r = reference();
    let c = &r.confounded;
    let layout = Layout::new(&c.a, &c.l, &c.m, &c.y, &r.x, &r.g);
    let fit = layout.run(&options());
    let n = c.y.len();
    let cov = Mat::from_fn(n, 2, |i, j| if j == 0 { r.x[i] } else { r.g[i] });
    let interventional = mediate_interventional(
        &InterventionalInput {
            outcome: &c.y,
            exposure: &c.a,
            mediator: &c.m,
            confounder: &c.l,
            covariates: cov.as_ref(),
            weight: None,
            cluster: None,
        },
        &InterventionalOptions {
            confounder_model: Regression::Logistic,
            mediator_model: Regression::Logistic,
            outcome_model: Regression::Logistic,
            mediator_level: 1.0,
            ..InterventionalOptions::default()
        },
    )
    .expect("interventional");
    let [[y00, y01], [y10, y11]] = interventional.nested;
    for ((got, se), want) in nested(&fit).into_iter().zip([y11, y10, y01, y00]) {
        let want = want.estimate;
        assert!(
            (got - want).abs() <= 4.0 * se,
            "{got} against {want}, se {se}"
        );
    }
}

#[test]
fn natural_effects_are_refused_without_a_valid_plan() {
    let r = reference();
    let c = &r.confounded;
    let layout = Layout::new(&c.a, &c.l, &c.m, &c.y, &r.x, &r.g);
    for (what, effects) in Layout::bad_plans() {
        let error = layout.run_with(&effects, &options()).unwrap_err();
        assert_eq!(
            epistat_core::Classify::code(&error),
            "causal.invalid",
            "{what}: {error}"
        );
    }
}
