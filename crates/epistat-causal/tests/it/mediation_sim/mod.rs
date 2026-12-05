//! The simulated data of the mediation thread and golden tests: a binary
//! exposure, a continuous and a binary mediator, a binary outcome, two
//! covariates, case weights and clusters; and a second with a confounder of
//! the mediator and the outcome that the exposure affects, for the
//! estimators of the nested means.

use epistat_causal::gformula::{
    Action, Covariate, CovariateKind, GFormula, GFormulaMediation, GFormulaOptions, Intervention,
    Mediator, NaturalEffects, Outcome, PersonPeriods, Rule, Term, gformula, gformula_mediation,
};
use epistat_causal::mediation::{
    EfficientEstimator, EfficientInput, EfficientLearners, EfficientOptions, InterventionalInput,
    InterventionalOptions, MarginalMediation, MediationInput, MediationOptions, MediationVariance,
    Regression, WeightingForm, WeightingOptions, mediate_efficient, mediate_interventional,
    mediate_regression, mediate_weighting,
};
use epistat_causal::superlearner::{Folds, GlmLearner};
use epistat_causal::{Bootstrap, CaseWeights, Error, Interval, Level, Panel, Seed};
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

/// The efficient estimators with glm learners: the targeted one of the
/// interventional effects of the binary mediator on the binary outcome,
/// cross-fitted on five folds with case weights and clusters, and the
/// one-step one of the natural effects of the normal mediator on the linear
/// outcome, without cross-fitting.
pub fn run_efficient(d: &Confounded) -> Vec<f64> {
    let exposure: Vec<bool> = d.a.iter().map(|&a| a > 0.5).collect();
    let mb = Mat::from_fn(d.y.len(), 1, |i, _| d.mb[i]);
    let m = Mat::from_fn(d.y.len(), 1, |i, _| d.m[i]);
    let glm = GlmLearner::default();
    let learners = EfficientLearners::all(&glm);
    let interventional = EfficientInput {
        outcome: &d.y,
        exposure: &exposure,
        mediator: mb.as_ref(),
        confounder: Some(&d.l),
        covariates: d.c.as_ref(),
        weight: Some(CaseWeights::new(&d.weight).expect("weights")),
        cluster: Some(&d.cluster),
    };
    let natural = EfficientInput {
        outcome: &d.yl,
        mediator: m.as_ref(),
        confounder: None,
        weight: None,
        cluster: None,
        ..interventional
    };
    let fits = [
        mediate_efficient(
            &interventional,
            &learners,
            &EfficientOptions::new(Some(Folds::drawn(5, Seed(4)))),
        ),
        mediate_efficient(
            &natural,
            &learners,
            &EfficientOptions {
                estimator: EfficientEstimator::OneStep,
                ..EfficientOptions::new(None)
            },
        ),
    ];
    let mut out = Vec::new();
    for fit in fits {
        marginal_values(&fit.expect("mediate_efficient"), &mut out);
    }
    out
}

/// The person-period layout of a point exposure `a`, a binary confounder
/// `l` and a binary mediator `m` for the g-formula: two periods of the
/// variables `(L, X)`, `(0, a)` at period 0 and `(l, m)` at period 1, the
/// outcome `y` at period 1 and the baseline covariates `x` and `g`.
pub struct Layout {
    unit: Vec<u32>,
    period: Vec<i64>,
    x: Vec<f64>,
    g: Vec<f64>,
    l: Vec<f64>,
    v: Vec<f64>,
    y: Vec<f64>,
}

impl Layout {
    pub fn new(a: &[f64], l: &[f64], m: &[f64], y: &[f64], x: &[f64], g: &[f64]) -> Self {
        let n = a.len();
        let twice = |f: &dyn Fn(usize) -> [f64; 2]| -> Vec<f64> { (0..n).flat_map(f).collect() };
        Self {
            unit: (0..u32::try_from(n).unwrap())
                .flat_map(|i| [i, i])
                .collect(),
            period: (0..n).flat_map(|_| [0, 1]).collect(),
            x: twice(&|i| [x[i], x[i]]),
            g: twice(&|i| [g[i], g[i]]),
            l: twice(&|i| [0.0, l[i]]),
            v: twice(&|i| [a[i], m[i]]),
            y: twice(&|i| [f64::NAN, y[i]]),
        }
    }

    /// Calls `f` with the data, the models and the strategies: logistic
    /// models of the confounder on the exposure, of the mediator on the
    /// exposure and the confounder, and of the outcome on the exposure, the
    /// mediator, their product and the confounder, each with the
    /// covariates; the exposure set to 1 and 0 at period 0, and the two
    /// strategies of the controlled direct effect at a mediator of 1.
    fn with<T>(
        &self,
        f: impl FnOnce(&PersonPeriods<'_>, &[Covariate], &Outcome<'_>, &[Intervention]) -> T,
    ) -> T {
        let baseline = [&self.x[..], &self.g[..]];
        let time_varying = [&self.l[..], &self.v[..]];
        let data = PersonPeriods {
            key: Panel::new(&self.unit, &self.period).expect("panel"),
            baseline: &baseline,
            time_varying: &time_varying,
        };
        let with = |terms: &[Term]| -> Vec<Term> {
            let mut t = terms.to_vec();
            t.extend([Term::Baseline(0), Term::Baseline(1)]);
            t
        };
        let models = [
            Covariate {
                kind: CovariateKind::Binary,
                terms: with(&[Term::Intercept, Term::Lag(1, 1)]),
                restriction: None,
            },
            Covariate {
                kind: CovariateKind::Binary,
                terms: with(&[Term::Intercept, Term::Lag(1, 1), Term::Current(0)]),
                restriction: None,
            },
        ];
        let outcome = Outcome::BinaryEnd {
            value: &self.y,
            terms: with(&[
                Term::Intercept,
                Term::Lag(1, 1),
                Term::Current(1),
                Term::product(Term::Lag(1, 1), Term::Current(1)),
                Term::Current(0),
            ]),
        };
        let exposure = |a: f64| Intervention {
            rules: vec![Rule {
                variable: 1,
                action: Action::Set(a),
                periods: Some(vec![0]),
            }],
        };
        let controlled = |a: f64| Intervention {
            rules: vec![Rule {
                variable: 1,
                action: Action::Schedule(vec![a, 1.0]),
                periods: None,
            }],
        };
        let strategies = [
            exposure(1.0),
            exposure(0.0),
            controlled(1.0),
            controlled(0.0),
        ];
        f(&data, &models, &outcome, &strategies)
    }

    /// The effects of the exposure through the mediator at period 1, with
    /// the controlled direct effect.
    pub fn effects() -> NaturalEffects {
        NaturalEffects {
            exposed: 0,
            reference: 1,
            mediators: vec![Mediator {
                variable: 1,
                periods: Some(vec![1]),
            }],
            controlled: Some([2, 3]),
        }
    }

    /// [`gformula_mediation`] with the effects given.
    pub fn run_with(
        &self,
        effects: &NaturalEffects,
        options: &GFormulaOptions,
    ) -> Result<GFormulaMediation, Error> {
        self.with(|data, models, outcome, strategies| {
            gformula_mediation(data, models, outcome, strategies, effects, options)
        })
    }

    /// The natural effects of [`Layout::effects`].
    pub fn run(&self, options: &GFormulaOptions) -> GFormulaMediation {
        self.run_with(&Self::effects(), options)
            .expect("gformula_mediation")
    }

    /// `gformula` on the two strategies of the controlled direct effect.
    pub fn controlled(&self, options: &GFormulaOptions) -> GFormula {
        self.with(|data, models, outcome, strategies| {
            gformula(data, models, outcome, &strategies[2..], options)
        })
        .expect("gformula")
    }

    /// Plans that name no intervention, one strategy twice, no mediator, a
    /// variable that does not exist and periods not simulated.
    pub fn bad_plans() -> Vec<(&'static str, NaturalEffects)> {
        let good = Self::effects();
        let mediator = |variable: usize, periods: Vec<u32>| Mediator {
            variable,
            periods: Some(periods),
        };
        vec![
            (
                "no such intervention",
                NaturalEffects {
                    exposed: 4,
                    ..good.clone()
                },
            ),
            (
                "one strategy twice",
                NaturalEffects {
                    reference: 0,
                    ..good.clone()
                },
            ),
            (
                "no controlled strategy",
                NaturalEffects {
                    controlled: Some([2, 9]),
                    ..good.clone()
                },
            ),
            (
                "no mediator",
                NaturalEffects {
                    mediators: Vec::new(),
                    ..good.clone()
                },
            ),
            (
                "no such variable",
                NaturalEffects {
                    mediators: vec![mediator(2, vec![1])],
                    ..good.clone()
                },
            ),
            (
                "no period simulated",
                NaturalEffects {
                    mediators: vec![mediator(1, vec![5])],
                    ..good
                },
            ),
        ]
    }
}

/// Every estimate and error of a g-formula mediation, NaN where undefined.
pub fn gformula_values(fit: &GFormulaMediation) -> Vec<f64> {
    let mut out = Vec::new();
    let [[y00, y01], [y10, y11]] = &fit.nested;
    for q in [
        y11,
        y10,
        y01,
        y00,
        fit.controlled_direct.as_ref().expect("cde"),
        &fit.pure_direct,
        &fit.total_indirect,
        &fit.total_direct,
        &fit.pure_indirect,
        &fit.total,
        &fit.proportion_mediated,
    ] {
        for e in q {
            let interval = e
                .interval
                .unwrap_or(Interval::new(None, None, Level::default()));
            out.extend([
                e.estimate.unwrap_or(f64::NAN),
                e.monte_carlo_se.unwrap_or(f64::NAN),
                e.se.unwrap_or(f64::NAN),
                interval.lower.unwrap_or(f64::NAN),
                interval.upper.unwrap_or(f64::NAN),
            ]);
        }
    }
    out
}

/// The g-formula mediation of the confounded data with 20 bootstrap
/// replicates.
pub fn run_gformula(d: &Confounded) -> Vec<f64> {
    let (x, g): (Vec<f64>, Vec<f64>) = (0..d.y.len()).map(|i| (d.c[(i, 0)], d.c[(i, 1)])).unzip();
    let layout = Layout::new(&d.a, &d.l, &d.mb, &d.y, &x, &g);
    let options = GFormulaOptions {
        bootstrap: Some(Bootstrap::new(20, Seed(9))),
        ..GFormulaOptions::new(Seed(8))
    };
    gformula_values(&layout.run(&options))
}
