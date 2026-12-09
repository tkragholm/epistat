//! G-estimation with a log or logit blip checked against `gesttools` 1.3 and
//! the estimating equations written out in R 4.6 (`data/snm_scale.R`): the
//! log blip of a binary outcome at one stage and at two, the latter against
//! `gesttools::gestSingle`, the log blip of a positive outcome at two stages
//! with sample weights and clusters, and the logit blip of a binary outcome
//! with an association model, without and with weights and clusters. R
//! writes the estimates, the sandwich of each stage alone and that of the
//! stacked estimating equations of every stage, treatment model and
//! association model.
//!
//! # The tolerances
//!
//! Both sides fit the treatment and association models by IRLS to the root
//! and each stage's equations by Newton's method to a step far below the
//! rounding of the solution, so the estimates agree to the rounding of the
//! weighted solves, `16 p kappa eps` relative to `max(|b|, 1)` (Higham 2002,
//! 19.3), with `kappa` the largest condition number of the models'
//! information and the stages' Jacobians, recorded by R, `p` the number of
//! parameters and the factor 16 for the sums over the rows. Against
//! `gesttools` that bound is added to the difference between `gesttools`
//! and R's own solution, which R records (`geem` stops at a relative change
//! of `1e-5`). The sandwich of each stage alone moves by `4` times the bound
//! relative to its largest entry, the stacked sandwich by that plus four
//! times the relative difference between R's numerical Jacobians at steps
//! `1e-4` and `1e-3`.

use epistat_causal::CaseWeights;
use epistat_causal::balancing::WeightVariance;
use epistat_causal::snm::{BlipScale, Gest, GestInput, GestOptions, GestStage, g_estimation};
use epistat_linalg::Mat;
use epistat_testkit::load_json;
use serde::Deserialize;

const EPS: f64 = f64::EPSILON;

#[derive(Deserialize)]
struct Versions {
    gesttools: String,
}

#[derive(Deserialize)]
struct Scenario {
    name: String,
    scale: String,
    weighted: bool,
    clustered: bool,
    stages: usize,
    outcome: Vec<f64>,
    blip: Vec<Vec<f64>>,
    treatment_free: Vec<Vec<f64>>,
    propensity: Vec<Vec<f64>>,
    association: Vec<f64>,
    fixed: Vec<Vec<f64>>,
    estimated: Vec<Vec<f64>>,
    estimated_alt: Vec<Vec<f64>>,
    kappa: f64,
}

#[derive(Deserialize)]
struct Reference {
    versions: Versions,
    l1: Vec<f64>,
    a1: Vec<f64>,
    l2: Vec<f64>,
    a2: Vec<f64>,
    sw: Vec<f64>,
    cl: Vec<u32>,
    p1: Vec<f64>,
    p2: Vec<f64>,
    gesttools: Vec<f64>,
    gesttools_difference: f64,
    scenarios: Vec<Scenario>,
}

fn close(got: &[f64], want: &[f64], tolerance: f64, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (g, w) in got.iter().zip(want) {
        assert!(
            (g - w).abs() <= tolerance * w.abs().max(1.0),
            "{what}: {g} against {w}, tolerance {tolerance}"
        );
    }
}

fn largest(m: &[Vec<f64>]) -> f64 {
    m.iter().flatten().fold(0.0_f64, |a, b| a.max(b.abs()))
}

fn covariance(fit: &Gest, want: &[Vec<f64>], tolerance: f64, what: &str) {
    let scale = largest(want);
    for (a, row) in want.iter().enumerate() {
        for (b, &w) in row.iter().enumerate() {
            let got = fit.covariance.get(a, b).expect("covariance");
            assert!(
                (got - w).abs() <= tolerance * scale,
                "{what} ({a}, {b}): {got} against {w}, tolerance {tolerance}"
            );
        }
    }
}

/// A stage whose treatment model and blip have the design `z`.
fn stage<'a>(a: &'a [f64], z: &'a Mat<f64>, x: &'a Mat<f64>) -> GestStage<'a> {
    GestStage {
        treatment: a,
        propensity: z.as_ref(),
        blip: z.as_ref(),
        treatment_free: x.as_ref(),
    }
}

#[test]
fn log_and_logit_blips_match_gesttools_and_the_stacked_sandwich() {
    let r: Reference = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/snm_scale.json"
    ));
    assert!(
        r.versions.gesttools.starts_with("1."),
        "{}",
        r.versions.gesttools
    );
    let n = r.l1.len();
    let one_l1 = Mat::from_fn(n, 2, |i, j| [1.0, r.l1[i]][j]);
    let one_l2 = Mat::from_fn(n, 2, |i, j| [1.0, r.l2[i]][j]);
    let one_l1_l2 = Mat::from_fn(n, 3, |i, j| [1.0, r.l1[i], r.l2[i]][j]);
    let g1 = Mat::from_fn(n, 4, |i, j| [1.0, r.l1[i], r.p1[i], r.p1[i] * r.l1[i]][j]);
    let g2 = Mat::from_fn(n, 4, |i, j| [1.0, r.l2[i], r.p2[i], r.p2[i] * r.l2[i]][j]);
    let association = Mat::from_fn(n, 5, |i, j| {
        let (l, a) = (r.l1[i], r.a1[i]);
        [1.0, l, l * l, a, a * l][j]
    });
    let plain = [
        stage(&r.a1, &one_l1, &one_l1),
        stage(&r.a2, &one_l2, &one_l1_l2),
    ];
    let gesttools = [stage(&r.a1, &one_l1, &g1), stage(&r.a2, &one_l2, &g2)];
    for s in &r.scenarios {
        let name = &s.name;
        let (scale, association) = match s.scale.as_str() {
            "log" => (BlipScale::Log, None),
            "logit" => (BlipScale::Logit, Some(association.as_ref())),
            other => panic!("scale {other}"),
        };
        let stages = if name.contains("gesttools") {
            &gesttools[..]
        } else {
            &plain[..s.stages]
        };
        let input = GestInput {
            outcome: &s.outcome,
            stages,
            weight: s
                .weighted
                .then(|| CaseWeights::new(&r.sw).expect("weights")),
            cluster: s.clustered.then_some(r.cl.as_slice()),
            association,
        };
        let p = (s.association.len()
            + stages
                .iter()
                .map(|st| st.propensity.ncols() + st.treatment_free.ncols() + st.blip.ncols())
                .sum::<usize>()) as f64;
        let bound = 16.0 * p * s.kappa * EPS;
        let opts = GestOptions {
            scale,
            ..GestOptions::default()
        };
        let estimated = g_estimation(&input, &opts).expect("g_estimation");
        assert_eq!(estimated.scale, scale);
        for (k, stage) in estimated.stages.iter().enumerate() {
            close(&stage.blip, &s.blip[k], bound, &format!("{name} psi {k}"));
            close(
                &stage.treatment_free,
                &s.treatment_free[k],
                bound,
                &format!("{name} beta {k}"),
            );
            close(
                &stage.propensity,
                &s.propensity[k],
                bound,
                &format!("{name} alpha {k}"),
            );
        }
        close(
            &estimated.stages[0].association,
            &s.association,
            bound,
            &format!("{name} gamma"),
        );
        if name.contains("gesttools") {
            close(
                &estimated.blip(),
                &r.gesttools,
                bound + r.gesttools_difference,
                &format!("{name} against gesttools"),
            );
        }
        let fd = s
            .estimated
            .iter()
            .flatten()
            .zip(s.estimated_alt.iter().flatten())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max)
            / largest(&s.estimated);
        covariance(
            &estimated,
            &s.estimated,
            4.0 * bound + 4.0 * fd,
            &format!("{name} estimated"),
        );
        let fixed = g_estimation(
            &input,
            &GestOptions {
                variance: WeightVariance::Fixed,
                ..opts
            },
        )
        .expect("g_estimation");
        assert_eq!(fixed.blip(), estimated.blip(), "{name}");
        covariance(&fixed, &s.fixed, 4.0 * bound, &format!("{name} fixed"));
    }
}
