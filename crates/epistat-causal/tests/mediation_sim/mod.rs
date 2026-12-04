//! The simulated data of the mediation thread and golden tests: a binary
//! exposure, a continuous and a binary mediator, a binary outcome, two
//! covariates, case weights and clusters.

use epistat_causal::mediation::{
    MediationInput, MediationOptions, MediationVariance, Regression, mediate_regression,
};
use epistat_causal::{Bootstrap, CaseWeights, Seed};
use epistat_linalg::Mat;
use epistat_rng::Stream;

pub struct Simulated {
    pub y: Vec<f64>,
    pub a: Vec<f64>,
    pub m: Vec<f64>,
    pub mb: Vec<f64>,
    pub c: Mat<f64>,
    pub weight: Vec<f64>,
    pub cluster: Vec<u32>,
}

fn expit(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}

pub fn simulate() -> Simulated {
    let n = 1500;
    let mut rng = Stream::seeded(57);
    let (mut y, mut a, mut m, mut mb) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut x, mut weight, mut cluster) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..n {
        let (x1, x2) = (rng.normal(), f64::from(u8::from(rng.uniform() < 0.4)));
        let ai = f64::from(u8::from(rng.uniform() < expit(0.3 * x1 - 0.2 * x2)));
        let mi = 0.6 * ai + 0.4 * x1 - 0.3 * x2 + rng.normal();
        let bi = f64::from(u8::from(rng.uniform() < expit(-0.4 + 0.9 * ai + 0.4 * x1)));
        let p = expit(-1.0 + 0.4 * ai + 0.5 * mi + 0.3 * ai * mi + 0.4 * x1 - 0.2 * x2);
        y.push(f64::from(u8::from(rng.uniform() < p)));
        a.push(ai);
        m.push(mi);
        mb.push(bi);
        x.push([x1, x2]);
        weight.push(0.5 + 1.5 * rng.uniform());
        cluster.push(u32::try_from(i % 150).unwrap());
    }
    Simulated {
        y,
        a,
        m,
        mb,
        c: Mat::from_fn(n, 2, |i, j| x[i][j]),
        weight,
        cluster,
    }
}

/// Every estimate, standard error and limit of three fits: model-based with a
/// linear mediator, robust and clustered with a binary mediator, and a
/// clustered bootstrap of 50 replicates.
pub fn run(s: &Simulated) -> Vec<f64> {
    let input = MediationInput {
        outcome: &s.y,
        exposure: &s.a,
        mediator: &s.m,
        covariates: s.c.as_ref(),
        covariates_at: None,
        weight: Some(CaseWeights::new(&s.weight).expect("weights")),
        cluster: None,
    };
    let logistic = MediationOptions {
        outcome_model: Regression::Logistic,
        ..MediationOptions::default()
    };
    let clustered = MediationInput {
        mediator: &s.mb,
        cluster: Some(&s.cluster),
        ..input
    };
    let fits = [
        mediate_regression(&input, &logistic),
        mediate_regression(
            &clustered,
            &MediationOptions {
                mediator_model: Regression::Logistic,
                variance: MediationVariance::Robust,
                ..logistic
            },
        ),
        mediate_regression(
            &clustered,
            &MediationOptions {
                mediator_model: Regression::Logistic,
                variance: MediationVariance::Bootstrap(Bootstrap::new(50, Seed(3))),
                ..logistic
            },
        ),
    ];
    let mut out = Vec::new();
    for fit in fits {
        let fit = fit.expect("mediate_regression");
        for e in [
            fit.controlled_direct,
            fit.pure_direct,
            fit.total_indirect,
            fit.total_direct,
            fit.pure_indirect,
            fit.total,
        ]
        .into_iter()
        .chain(fit.proportion_mediated)
        {
            out.extend([
                e.estimate,
                e.se.unwrap_or(f64::NAN),
                e.lower().unwrap_or(f64::NAN),
                e.upper().unwrap_or(f64::NAN),
            ]);
        }
    }
    out
}
