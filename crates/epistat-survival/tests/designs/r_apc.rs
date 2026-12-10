//! Age-period-cohort models against `Epi::apc.fit` (`tests/data/apc.R`):
//! `Epi::testisDK` by single years under the four parametrisations, with and
//! without reference points, drift weights by person-time and events, and
//! testisDK in five-year cells with the weights `y^2 / d`.
//!
//! Tolerances. The knots and the reference points are order statistics and
//! one interpolation, so they agree to `1e-14` relative. Both sides stop the
//! Poisson fits when the relative change of the deviance is below `1e-11`.
//! An error of `e` standard errors in a linear predictor adds about `e^2` to
//! the deviance, so near the optimum, with deviances of about 5000, a change
//! below `5e-8` leaves `e` below `2e-4` before the last Newton step and about
//! `e^2 = 5e-8` after it. With standard errors of the log rates below 0.5,
//! the effects and their limits agree to `5e-8` relative, and the bound is
//! `1e-7`. The deviances are at the optimum, where the error is second order,
//! and agree to `1e-10` relative. The p-values of the tests are upper tails
//! at deviance differences of up to 1200; an absolute error of `1e-6` in a
//! difference moves the logarithm of the tail by about `5e-7`, so they are
//! compared to `1e-6` relative. The test prints the largest deviation of
//! each kind.
//!
//! The test also hashes a few outputs with `Fingerprint`. The hash is asserted
//! only on aarch64 macOS, where it is recorded; until it is, `EXPECTED` is
//! empty and nothing is asserted. Everywhere it is appended to the file named
//! by `EPISTAT_HASH_OUT` when that is set.

use epistat_core::Level;
use epistat_survival::apc::{ApcCurve, DriftWeights, Parametrisation};
use epistat_survival::engine::apc::{ApcOptions, apc_fit};
use epistat_survival::engine::lexis::RateOptions;
use epistat_testkit::{Fingerprint, load_json};
use serde::Deserialize;
use std::collections::HashMap;

/// The recorded hash of the outputs.
const EXPECTED: &[u64] = &[0x5803_8435_6016_3449];

#[derive(Deserialize)]
struct Cells {
    #[serde(rename = "A")]
    a: Vec<f64>,
    #[serde(rename = "P")]
    p: Vec<f64>,
    #[serde(rename = "D")]
    d: Vec<f64>,
    #[serde(rename = "Y")]
    y: Vec<f64>,
}

#[derive(Deserialize)]
struct RCurve {
    at: Vec<f64>,
    estimate: Vec<f64>,
    lower: Vec<f64>,
    upper: Vec<f64>,
}

#[derive(Deserialize)]
struct Knots {
    age: Vec<f64>,
    per: Vec<f64>,
    coh: Vec<f64>,
}

#[derive(Deserialize)]
struct Case {
    data: String,
    parm: String,
    dr: String,
    npar: [usize; 3],
    level: f64,
    ref_p: Option<f64>,
    ref_c: Option<f64>,
    age: RCurve,
    per: RCurve,
    coh: RCurve,
    drift: Vec<Vec<f64>>,
    #[serde(rename = "ref")]
    reference: Vec<Option<f64>>,
    knots: Knots,
    model_df: Vec<f64>,
    model_deviance: Vec<f64>,
    test_df: Vec<Option<f64>>,
    test_deviance: Vec<Option<f64>>,
    test_p: Vec<Option<f64>>,
}

#[derive(Deserialize)]
struct Reference {
    data: HashMap<String, Cells>,
    cases: Vec<Case>,
}

#[derive(Default)]
struct Worst(HashMap<&'static str, f64>);

impl Worst {
    fn check(&mut self, what: &'static str, got: f64, want: f64, bound: f64) {
        let deviation = (got - want).abs() / want.abs();
        assert!(deviation <= bound, "{what}: {got} against {want}");
        let worst = self.0.entry(what).or_default();
        *worst = worst.max(deviation);
    }
}

fn curve(worst: &mut Worst, what: &'static str, got: &ApcCurve, want: &RCurve) {
    assert_eq!(got.at(), want.at, "{what} values");
    for (i, value) in got.values().iter().enumerate() {
        let value = value.as_ref().expect("estimable");
        worst.check(what, value.estimate, want.estimate[i], 1e-7);
        worst.check(what, value.lower().unwrap(), want.lower[i], 1e-7);
        worst.check(what, value.upper().unwrap(), want.upper[i], 1e-7);
    }
}

#[test]
fn agrees_with_apc_fit() {
    let r: Reference = load_json(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/apc.json"));
    let mut worst = Worst::default();
    let mut fp = Fingerprint::new();
    for case in &r.cases {
        let cells = &r.data[&case.data];
        let options = ApcOptions {
            knots: case.npar,
            reference_period: case.ref_p,
            reference_cohort: case.ref_c,
            drift_weights: match case.dr.as_str() {
                "Y" => DriftWeights::PersonTime,
                "D" => DriftWeights::Events,
                "R" => DriftWeights::InverseVariance,
                other => panic!("weights {other}"),
            },
            parametrisation: match case.parm.as_str() {
                "ACP" => Parametrisation::Acp,
                "APC" => Parametrisation::Apc,
                "AdCP" => Parametrisation::AdCp,
                "AdPC" => Parametrisation::AdPc,
                other => panic!("parametrisation {other}"),
            },
            fit: RateOptions {
                tolerance: 1e-11,
                max_iterations: 100,
            },
        };
        let level = Level::confidence(case.level).unwrap();
        let fit = apc_fit(&cells.a, &cells.p, &cells.d, &cells.y, &options, level).unwrap();
        for (got, want) in
            fit.knots()
                .iter()
                .zip([&case.knots.age, &case.knots.per, &case.knots.coh])
        {
            assert_eq!(got.len(), want.len());
            for (g, w) in got.iter().zip(want) {
                worst.check("knots", *g, *w, 1e-14);
            }
        }
        // R reports the reference of the scale that carries the age effect.
        if let Some(p0) = case.reference[0] {
            assert_eq!(fit.reference_period(), p0);
        }
        if let Some(c0) = case.reference[1] {
            assert_eq!(fit.reference_cohort(), c0);
        }
        curve(&mut worst, "age", fit.age(), &case.age);
        curve(&mut worst, "period", fit.period(), &case.per);
        curve(&mut worst, "cohort", fit.cohort(), &case.coh);
        for (got, want) in [fit.drift(), fit.age_drift()].iter().zip(&case.drift) {
            let got = got.as_ref().unwrap();
            worst.check("drift", got.estimate, want[0], 1e-7);
            worst.check("drift", got.lower().unwrap(), want[1], 1e-7);
            worst.check("drift", got.upper().unwrap(), want[2], 1e-7);
        }
        // The rows of R's table: A, Ad, AC, APC, AP, Ad.
        let d = &fit.deviances();
        let models = [
            d.age(),
            d.age_drift(),
            d.age_cohort(),
            d.age_period_cohort(),
            d.age_period(),
        ];
        for (model, (df, dev)) in models
            .iter()
            .zip(case.model_df.iter().zip(&case.model_deviance))
        {
            assert_eq!(model.residual_df() as f64, *df);
            worst.check("deviance", model.deviance(), *dev, 1e-10);
        }
        let tests = [
            d.drift(),
            d.cohort_given_drift(),
            d.period_given_cohort(),
            d.cohort_given_period(),
            d.period_given_drift(),
        ];
        for (k, t) in tests.iter().enumerate() {
            assert_eq!(Some(t.df() as f64), case.test_df[k + 1]);
            worst.check(
                "test deviance",
                t.deviance(),
                case.test_deviance[k + 1].unwrap(),
                1e-9,
            );
            worst.check("test p", t.p_value(), case.test_p[k + 1].unwrap(), 1e-6);
        }
        fp = fp
            .f64(fit.reference_cohort())
            .u64(fit.deviances().age_period_cohort().residual_df() as u64)
            .f64s(&fit.knots()[2]);
    }
    let mut kinds: Vec<_> = worst.0.into_iter().collect();
    kinds.sort_by(|a, b| a.0.cmp(b.0));
    for (what, deviation) in kinds {
        println!("{what}: largest relative deviation {deviation:.2e}");
    }
    let hash = fp.finish();
    epistat_testkit::hash_out("apc", hash);
    if epistat_testkit::RECORDED_PLATFORM && !EXPECTED.is_empty() {
        assert_eq!(hash, EXPECTED[0], "golden hash {hash:#018x}");
    }
}

/// The five Poisson fits run at once; their numbers do not depend on the
/// threads of the pool.
#[test]
fn the_fits_do_not_depend_on_the_threads() {
    let r: Reference = load_json(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/apc.json"));
    let cells = &r.data[&r.cases[0].data];
    epistat_testkit::assert_same_on_threads(|| {
        let fit = apc_fit(
            &cells.a,
            &cells.p,
            &cells.d,
            &cells.y,
            &ApcOptions::default(),
            Level::P95,
        )
        .unwrap();
        let d = &fit.deviances();
        let mut out: Vec<f64> = [
            d.age(),
            d.age_drift(),
            d.age_cohort(),
            d.age_period(),
            d.age_period_cohort(),
        ]
        .iter()
        .map(epistat_survival::apc::ModelDeviance::deviance)
        .collect();
        for curve in [&fit.age(), &fit.period(), &fit.cohort()] {
            out.extend(curve.values().iter().flatten().map(|e| e.estimate));
        }
        out.extend(fit.drift().map(|e| e.estimate));
        out
    });
}
