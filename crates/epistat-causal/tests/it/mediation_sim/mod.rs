//! The simulated data of the mediation thread and golden tests: a binary
//! exposure, a continuous and a binary mediator, a binary outcome, two
//! covariates, case weights and clusters; and a second with a confounder of
//! the mediator and the outcome that the exposure affects, for the
//! estimators of the nested means.

use epistat_causal::mediation::{
    InterventionalInput, InterventionalOptions, MarginalMediation, MediationInput,
    MediationOptions, MediationVariance, Regression, WeightingForm, WeightingOptions,
    mediate_interventional, mediate_regression, mediate_weighting,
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

/// A data set with a binary confounder `l` of the mediator and the outcome
/// that the exposure affects: a binary exposure, a binary and a continuous
/// mediator, a binary and a continuous outcome, two covariates, case
/// weights and clusters.
pub struct Confounded {
    pub y: Vec<f64>,
    pub yl: Vec<f64>,
    pub a: Vec<f64>,
    pub l: Vec<f64>,
    pub m: Vec<f64>,
    pub mb: Vec<f64>,
    pub c: Mat<f64>,
    pub weight: Vec<f64>,
    pub cluster: Vec<u32>,
}

pub fn simulate_confounded() -> Confounded {
    let n = 1200;
    let mut rng = Stream::seeded(58);
    let mut d = Confounded {
        y: Vec::new(),
        yl: Vec::new(),
        a: Vec::new(),
        l: Vec::new(),
        m: Vec::new(),
        mb: Vec::new(),
        c: Mat::zeros(n, 2),
        weight: Vec::new(),
        cluster: Vec::new(),
    };
    let bit = |b: bool| f64::from(u8::from(b));
    for i in 0..n {
        let (x1, x2) = (rng.normal(), bit(rng.uniform() < 0.4));
        let a = bit(rng.uniform() < expit(0.3 * x1 - 0.2 * x2));
        let l = bit(rng.uniform() < expit(-0.5 + 0.8 * a + 0.3 * x1));
        let m = 0.6 * a + 0.5 * l + 0.4 * x1 - 0.3 * x2 + rng.normal();
        let mb = bit(rng.uniform() < expit(-0.3 + 0.9 * a + 0.6 * l + 0.4 * x1));
        let p = expit(-1.0 + 0.4 * a + 0.5 * mb + 0.3 * a * mb + 0.5 * l + 0.4 * x1);
        d.y.push(bit(rng.uniform() < p));
        d.yl.push(0.5 + 0.4 * a + 0.7 * m + 0.6 * l + 0.5 * x1 + rng.normal());
        d.a.push(a);
        d.l.push(l);
        d.m.push(m);
        d.mb.push(mb);
        d.c[(i, 0)] = x1;
        d.c[(i, 1)] = x2;
        d.weight.push(0.5 + 1.5 * rng.uniform());
        d.cluster.push(u32::try_from(i % 120).unwrap());
    }
    d
}

/// Every estimate, standard error and limit of an estimator of the nested
/// means, the proportion mediated as NaN where it is undefined.
pub fn marginal_values(fit: &MarginalMediation, out: &mut Vec<f64>) {
    let [[y00, y01], [y10, y11]] = fit.nested;
    for e in [
        Some(y11),
        Some(y10),
        Some(y01),
        Some(y00),
        fit.controlled_direct,
        Some(fit.pure_direct),
        Some(fit.total_indirect),
        Some(fit.total_direct),
        Some(fit.pure_indirect),
        Some(fit.total),
        fit.proportion_mediated,
    ] {
        match e {
            Some(e) => out.extend([
                e.estimate,
                e.se.unwrap_or(f64::NAN),
                e.lower().unwrap_or(f64::NAN),
                e.upper().unwrap_or(f64::NAN),
            ]),
            None => out.extend([f64::NAN; 4]),
        }
    }
}

/// Weighting by the ratio of mediator probabilities with a continuous
/// mediator and with a binary one under case weights and clusters, by the
/// exposure models, and the interventional effects with a binary confounder
/// and mediator and with a normal mediator and linear outcome.
pub fn run_marginal(d: &Confounded) -> Vec<f64> {
    let weights = CaseWeights::new(&d.weight).expect("weights");
    let input = MediationInput {
        outcome: &d.y,
        exposure: &d.a,
        mediator: &d.m,
        covariates: d.c.as_ref(),
        covariates_at: None,
        weight: None,
        cluster: None,
    };
    let binary = MediationInput {
        mediator: &d.mb,
        weight: Some(weights),
        cluster: Some(&d.cluster),
        ..input
    };
    let fits = [
        mediate_weighting(&input, &WeightingOptions::default()),
        mediate_weighting(
            &binary,
            &WeightingOptions {
                mediator_model: Regression::Logistic,
                mediator_level: 1.0,
                ..WeightingOptions::default()
            },
        ),
        mediate_weighting(
            &input,
            &WeightingOptions {
                form: WeightingForm::ExposureModels,
                ..WeightingOptions::default()
            },
        ),
    ];
    let confounded = InterventionalInput {
        outcome: &d.y,
        exposure: &d.a,
        mediator: &d.mb,
        confounder: &d.l,
        covariates: d.c.as_ref(),
        weight: Some(weights),
        cluster: Some(&d.cluster),
    };
    let interventional = [
        mediate_interventional(
            &confounded,
            &InterventionalOptions {
                confounder_model: Regression::Logistic,
                mediator_model: Regression::Logistic,
                outcome_model: Regression::Logistic,
                ..InterventionalOptions::default()
            },
        ),
        mediate_interventional(
            &InterventionalInput {
                outcome: &d.y,
                mediator: &d.m,
                weight: None,
                cluster: None,
                ..confounded
            },
            &InterventionalOptions {
                confounder_model: Regression::Logistic,
                outcome_model: Regression::Logistic,
                ..InterventionalOptions::default()
            },
        ),
    ];
    let mut out = Vec::new();
    for fit in fits.into_iter().chain(interventional) {
        marginal_values(&fit.expect("estimate"), &mut out);
    }
    out
}
