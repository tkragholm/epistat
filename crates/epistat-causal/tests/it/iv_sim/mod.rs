//! The simulated data of the instrumental variable thread and golden tests:
//! two endogenous regressors, three instruments, a covariate, case weights and
//! clusters, a continuous and a binary outcome.

use epistat_causal::CaseWeights;
use epistat_causal::iv::{
    IvInput, IvOptions, TsriOptions, WaldInput, WaldOptions, tsri, two_sls, wald_iv,
};
use epistat_causal::weak_iv::{
    AndersonRubinOptions, ClrOptions, ConfidenceSet, anderson_rubin, conditional_lr,
};
use epistat_core::Covariance;
use epistat_core::{Test, VarianceKind};
use epistat_inference::sandwich::SandwichAdjustment;
use epistat_linalg::Mat;
use epistat_rng::Stream;

pub struct Simulated {
    pub y: Vec<f64>,
    pub yb: Vec<f64>,
    pub endogenous: Mat<f64>,
    pub exogenous: Mat<f64>,
    pub instruments: Mat<f64>,
    pub zb: Vec<bool>,
    pub weight: Vec<f64>,
    pub cluster: Vec<u32>,
}

pub fn simulate() -> Simulated {
    simulate_n(3000)
}

/// The simulated data with `n` persons, clusters of `n / 300` and more.
pub fn simulate_n(n: usize) -> Simulated {
    let mut rng = Stream::seeded(41);
    let (mut y, mut yb, mut weight, mut cluster, mut zb) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut a, mut x, mut z) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..n {
        let (xi, u) = (rng.normal(), rng.normal());
        let zi = [
            rng.normal(),
            rng.normal(),
            f64::from(u8::from(rng.uniform() < 0.4)),
        ];
        let a1 = 0.8 * zi[0] + 0.4 * zi[2] + 0.3 * xi + u + rng.normal();
        let a2 = 0.6 * zi[1] - 0.5 * zi[0] + 0.5 * u + rng.normal();
        y.push(1.0 + 0.7 * a1 - 0.4 * a2 + 0.5 * xi + 1.5 * u + rng.normal());
        let p = 1.0 / (1.0 + (-(-0.5 + 0.6 * a1 + 0.4 * xi + 0.8 * u)).exp());
        yb.push(f64::from(u8::from(rng.uniform() < p)));
        weight.push(0.5 + 1.5 * rng.uniform());
        cluster.push(u32::try_from(i % 300).unwrap());
        zb.push(zi[2] > 0.5);
        a.push([a1, a2]);
        x.push(xi);
        z.push(zi);
    }
    Simulated {
        y,
        yb,
        endogenous: Mat::from_fn(n, 2, |i, j| a[i][j]),
        exogenous: Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { x[i] }),
        instruments: Mat::from_fn(n, 3, |i, j| z[i][j]),
        zb,
        weight,
        cluster,
    }
}

fn covariance(c: &Covariance) -> Vec<f64> {
    c.as_slice().iter().map(|v| v.unwrap_or(f64::NAN)).collect()
}

/// Every number of a two-stage least squares fit, a residual inclusion fit
/// and a Wald estimate on the simulated data, weighted and clustered.
pub fn run(s: &Simulated) -> Vec<f64> {
    let input = IvInput {
        outcome: &s.y,
        endogenous: s.endogenous.as_ref(),
        exogenous: s.exogenous.as_ref(),
        instruments: s.instruments.as_ref(),
        weight: Some(CaseWeights::new(&s.weight).expect("weights")),
        cluster: Some(&s.cluster),
    };
    let fit = two_sls(&input, &IvOptions::default()).expect("two_sls");
    let mut out = fit.coefficients.clone();
    out.extend(covariance(&fit.model_covariance));
    out.extend(covariance(&fit.robust_covariance));
    for first in &fit.first_stage {
        out.push(first.f.statistic.unwrap_or(f64::NAN));
        out.extend(&first.coefficients);
    }
    for test in [fit.wu_hausman, fit.sargan].into_iter().flatten() {
        out.push(test.statistic.unwrap_or(f64::NAN));
        out.push(test.p_value.unwrap_or(f64::NAN));
    }
    let endogenous = Mat::from_fn(s.y.len(), 1, |i, _| s.endogenous[(i, 0)]);
    let input = IvInput {
        outcome: &s.yb,
        endogenous: endogenous.as_ref(),
        ..input
    };
    let fit = tsri(&input, &TsriOptions::default()).expect("tsri");
    out.extend(&fit.coefficients);
    out.extend(covariance(&fit.covariance));
    let exposure: Vec<f64> = (0..s.y.len()).map(|i| s.endogenous[(i, 0)]).collect();
    let wald = wald_iv(
        &WaldInput {
            outcome: &s.y,
            exposure: &exposure,
            instrument: &s.zb,
            weight: Some(CaseWeights::new(&s.weight).expect("weights")),
            cluster: Some(&s.cluster),
        },
        &WaldOptions::default(),
    )
    .expect("wald_iv");
    let effect = wald.effect.expect("an effect");
    out.extend([effect.estimate, effect.se.unwrap_or(f64::NAN)]);
    out
}

/// A set as numbers: a code of its shape and its ends, NaN where it has none.
fn set_numbers(set: Option<ConfidenceSet>) -> [f64; 3] {
    match set {
        Some(ConfidenceSet::Interval { lower, upper }) => [1.0, lower, upper],
        Some(ConfidenceSet::Above(v)) => [2.0, v, f64::NAN],
        Some(ConfidenceSet::Below(v)) => [3.0, f64::NAN, v],
        Some(ConfidenceSet::TwoRays { lower, upper }) => [4.0, lower, upper],
        Some(ConfidenceSet::WholeLine) => [5.0, f64::NAN, f64::NAN],
        Some(ConfidenceSet::Empty) => [6.0, f64::NAN, f64::NAN],
        _ => [0.0, f64::NAN, f64::NAN],
    }
}

fn test_numbers(t: &Test) -> [f64; 2] {
    [
        t.statistic.unwrap_or(f64::NAN),
        t.p_value.unwrap_or(f64::NAN),
    ]
}

/// Every number of the weak-instrument tests on the simulated data with the
/// first endogenous regressor, weighted: Anderson-Rubin homoskedastic and
/// robust with clusters, with three instruments and with one, the
/// conditional likelihood ratio test, and the Fieller set of the Wald
/// estimator.
pub fn run_weak(s: &Simulated) -> Vec<f64> {
    let n = s.y.len();
    let a = Mat::from_fn(n, 1, |i, _| s.endogenous[(i, 0)]);
    let one = Mat::from_fn(n, 1, |i, _| s.instruments[(i, 0)]);
    let weight = Some(CaseWeights::new(&s.weight).expect("weights"));
    let input = IvInput {
        outcome: &s.y,
        endogenous: a.as_ref(),
        exogenous: s.exogenous.as_ref(),
        instruments: s.instruments.as_ref(),
        weight,
        cluster: Some(&s.cluster),
    };
    let mut out = Vec::new();
    for instruments in [s.instruments.as_ref(), one.as_ref()] {
        let input = IvInput {
            instruments,
            ..input
        };
        for variance in [VarianceKind::ModelBased, VarianceKind::Robust] {
            let ar = anderson_rubin(
                &input,
                &AndersonRubinOptions {
                    null: 0.5,
                    variance,
                    adjustment: SandwichAdjustment::Hc1,
                    ..AndersonRubinOptions::default()
                },
            )
            .expect("anderson_rubin");
            out.extend(test_numbers(&ar.test));
            out.extend(set_numbers(ar.set));
        }
        let clr = conditional_lr(
            &IvInput {
                cluster: None,
                ..input
            },
            &ClrOptions {
                null: 0.5,
                ..ClrOptions::default()
            },
        )
        .expect("conditional_lr");
        out.extend(test_numbers(&clr.test));
        out.push(clr.qt.unwrap_or(f64::NAN));
        out.extend(set_numbers(clr.set));
    }
    let exposure: Vec<f64> = (0..n).map(|i| s.endogenous[(i, 0)]).collect();
    let wald = wald_iv(
        &WaldInput {
            outcome: &s.y,
            exposure: &exposure,
            instrument: &s.zb,
            weight,
            cluster: Some(&s.cluster),
        },
        &WaldOptions::default(),
    )
    .expect("wald_iv");
    out.extend(set_numbers(wald.fieller));
    out
}
