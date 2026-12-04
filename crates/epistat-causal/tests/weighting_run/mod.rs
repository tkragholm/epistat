//! The outputs of the thread and golden tests of the generalised propensity
//! score, the weights for missing covariates and g-estimation, on the
//! simulated data of the balance tests.

use epistat_causal::CaseWeights;
use epistat_causal::balance::{WeightVariance, WeightedRegression};
use epistat_causal::gps::{GpsInput, GpsOptions, GpsTreatment, gps_weights};
use epistat_causal::missing::{ResponseInput, ResponseOptions, response_weights};
use epistat_causal::snm::{GestInput, GestOptions, GestStage, g_estimation};
use epistat_glm::Family;
use epistat_linalg::Mat;

use crate::balance_sim::Simulated;

fn regression(r: &WeightedRegression, out: &mut Vec<f64>) {
    out.extend(&r.coefficients);
    out.extend(
        r.covariance
            .as_slice()
            .iter()
            .map(|v| v.unwrap_or(f64::NAN)),
    );
}

/// The weights, the means of the levels and a marginal structural model of a
/// continuous treatment, with sample weights and clusters.
pub fn gps(s: &Simulated) -> Vec<f64> {
    let n = s.y.len();
    let levels: Vec<usize> = (0..n)
        .map(|i| usize::from(s.a[i]) + usize::from(s.c[(i, 0)] > 0.8))
        .collect();
    let design = Mat::from_fn(n, 3, |i, j| s.x[(i, j)]);
    let dose: Vec<f64> = (0..n).map(|i| s.c[(i, 2)]).collect();
    let mut out = Vec::new();
    for treatment in [
        GpsTreatment::Levels(&levels),
        GpsTreatment::Continuous(&dose),
    ] {
        let w = gps_weights(
            &GpsInput {
                treatment,
                design: design.as_ref(),
                weight: Some(CaseWeights::new(&s.s).expect("weights")),
            },
            &GpsOptions::default(),
        )
        .expect("gps_weights");
        out.extend(w.weights());
        let z = match treatment {
            GpsTreatment::Levels(_) => {
                Mat::from_fn(n, 3, |i, j| f64::from(u8::from(levels[i] == j)))
            }
            _ => Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { dose[i] }),
        };
        let r = w
            .weighted_regression(
                &s.y,
                z.as_ref(),
                Some(&s.cluster),
                WeightVariance::Estimated,
            )
            .expect("regression");
        regression(&r, &mut out);
        for b in w.balance(s.c.as_ref()).expect("balance") {
            out.extend([b.before.unwrap_or(f64::NAN), b.after.unwrap_or(f64::NAN)]);
        }
    }
    out
}

/// The weights of complete persons, a linear and a generalised linear model on
/// them, stabilised and not, with sample weights and clusters. A person is
/// complete with a probability that depends on the outcome, drawn from the
/// uniform part of the base weights of the simulation.
pub fn missing(s: &Simulated) -> Vec<f64> {
    let n = s.y.len();
    let complete: Vec<bool> = (0..n)
        .map(|i| {
            let eta = 0.8 + 0.5 * s.c[(i, 0)] - 0.4 * s.c[(i, 1)] + 0.2 * s.y[i];
            s.q[i] - 0.5 < 1.0 / (1.0 + (-eta).exp())
        })
        .collect();
    let z = Mat::from_fn(n, 4, |i, j| if j < 3 { s.x[(i, j)] } else { s.y[i] });
    let x = Mat::from_fn(n, 3, |i, j| match j {
        0 => 1.0,
        1 => f64::from(u8::from(s.a[i])),
        _ if complete[i] => s.c[(i, 2)],
        _ => 0.0,
    });
    let mut out = Vec::new();
    for stabilise in [false, true] {
        let w = response_weights(
            &ResponseInput {
                complete: &complete,
                design: z.as_ref(),
                weight: Some(CaseWeights::new(&s.s).expect("weights")),
            },
            &ResponseOptions {
                stabilise,
                ..ResponseOptions::default()
            },
        )
        .expect("response_weights");
        out.extend(w.weights());
        let r = w
            .weighted_regression(
                &s.y,
                x.as_ref(),
                Some(&s.cluster),
                WeightVariance::Estimated,
            )
            .expect("regression");
        regression(&r, &mut out);
        let g = w
            .weighted_glm(
                &s.y,
                x.as_ref(),
                Family::Gaussian,
                None,
                WeightVariance::Estimated,
            )
            .expect("glm");
        regression(&g, &mut out);
    }
    out
}

/// G-estimation at two stages, the first treatment that of the simulation and
/// the second drawn from the uniform part of the base weights given the first
/// and a covariate, with both variances, sample weights and clusters.
pub fn snm(s: &Simulated) -> Vec<f64> {
    let n = s.y.len();
    let a1: Vec<f64> = s.a.iter().map(|&t| f64::from(u8::from(t))).collect();
    let a2: Vec<f64> = (0..n)
        .map(|i| {
            let eta = -0.2 + 0.5 * s.c[(i, 2)] + 0.4 * a1[i];
            f64::from(u8::from(s.q[i] - 0.5 < 1.0 / (1.0 + (-eta).exp())))
        })
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| s.y[i] + a2[i] * (0.3 + 0.2 * s.c[(i, 2)]))
        .collect();
    let x = Mat::from_fn(n, 4, |i, j| s.x[(i, j)]);
    let h1 = Mat::from_fn(n, 2, |i, j| s.x[(i, j)]);
    let h2 = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { s.c[(i, 2)] });
    let x2 = Mat::from_fn(n, 5, |i, j| if j < 4 { s.x[(i, j)] } else { a1[i] });
    let stages = [
        GestStage {
            treatment: &a1,
            propensity: x.as_ref(),
            blip: h1.as_ref(),
            treatment_free: x.as_ref(),
        },
        GestStage {
            treatment: &a2,
            propensity: x2.as_ref(),
            blip: h2.as_ref(),
            treatment_free: x2.as_ref(),
        },
    ];
    let input = GestInput {
        outcome: &y,
        stages: &stages,
        weight: Some(CaseWeights::new(&s.s).expect("weights")),
        cluster: Some(&s.cluster),
    };
    let mut out = Vec::new();
    for variance in [WeightVariance::Estimated, WeightVariance::Fixed] {
        let fit = g_estimation(
            &input,
            &GestOptions {
                variance,
                ..GestOptions::default()
            },
        )
        .expect("g_estimation");
        for stage in &fit.stages {
            out.extend(&stage.blip);
            out.extend(&stage.treatment_free);
            out.extend(&stage.propensity);
        }
        out.extend(
            fit.covariance
                .as_slice()
                .iter()
                .map(|v| v.unwrap_or(f64::NAN)),
        );
    }
    out
}
