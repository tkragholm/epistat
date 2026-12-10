//! Wall time of regression-based mediation, set against `regmedint::regmedint`
//! on the same data (`bench/tier3/mediation.R`). The driver and the
//! environment are described in `bench/tier1/common.rs`.
//!
//! The data (`med`) have a binary exposure, a continuous mediator, a binary
//! outcome and two covariates. Method `med_linear_logistic`: a linear mediator
//! model and a logistic outcome model with the exposure-mediator product, the
//! covariates at their means, the model-based delta-method variance. The
//! numbers compared are the six effects on the log odds ratio scale and their
//! standard errors. Method `med_bootstrap`, Rust alone: the same models with
//! the bootstrap variance of 200 replicates of persons.
//!
//! The data (`medl`) add a binary confounder of the mediator and the outcome
//! that the exposure affects, and a binary mediator, with the outcome binary.
//! These methods are Rust alone. Method `med_weighting`: the nested means by
//! the ratio of mediator probabilities, with a logistic mediator model and
//! the stacked variance. Method `med_interventional`: the interventional
//! effects by g-computation with logistic models of the confounder, the
//! mediator and the outcome, and the stacked variance. Method
//! `gf_mediation`: the natural effects by the parametric g-formula on two
//! periods of the same data, the exposure at period 0 and the confounder and
//! mediator at period 1, with the controlled direct effect. Method
//! `med_efficient`: the interventional effects by the targeted estimator of
//! Díaz et al. with glm learners cross-fitted on 10 folds.

#[path = "../../../bench/tier1/common.rs"]
mod common;

use common::{Lines, Rng, Table, Writer};
use epistat_causal::Panel;
use epistat_causal::engine::{
    Action, Covariate, EfficientInput, EfficientLearners, EfficientOptions, GFormulaOptions,
    Intervention, InterventionalInput, MediationInput, Mediator, NaturalEffects, Outcome,
    PersonPeriods, Rule, Term, gformula_mediation, mediate_efficient,
};
use epistat_causal::gformula::CovariateKind;
use epistat_causal::mediation::{
    ExposureLevels, MarginalMediation, MediateInterventional, MediateRegression, MediateWeighting,
    MediationModels, MediationVariance, Regression,
};
use epistat_causal::superlearner::{FoldAssignment, GlmLearner};
use epistat_causal::{Bootstrap, Seed};
use epistat_glm::Family;
use epistat_kernels::math;
use epistat_linalg::Mat;

const LEVELS: ExposureLevels = ExposureLevels {
    exposed: 1.0,
    reference: 0.0,
};

const SEED: u64 = 20_261_205;

fn expit(z: f64) -> f64 {
    math::expit(z)
}

fn generate(n: usize) {
    let mut rng = Rng(SEED);
    let mut out = Writer::create(&common::data_path("med", n), "x,g,a,m,y");
    for _ in 0..n {
        let x = rng.normal();
        let g = f64::from(u8::from(rng.bernoulli(0.4)));
        let a = f64::from(u8::from(rng.bernoulli(expit(0.3 * x - 0.2 * g))));
        let m = 0.6 * a + 0.4 * x - 0.3 * g + rng.normal();
        let p = expit(-1.0 + 0.4 * a + 0.5 * m + 0.3 * a * m + 0.4 * x - 0.2 * g);
        let y = f64::from(u8::from(rng.bernoulli(p)));
        out.row(&[x, g, a, m, y]);
    }
}

fn generate_confounded(n: usize) {
    let mut rng = Rng(SEED + 1);
    let mut out = Writer::create(&common::data_path("medl", n), "x,g,a,l,m,y");
    let bit = |b: bool| f64::from(u8::from(b));
    for _ in 0..n {
        let x = rng.normal();
        let g = bit(rng.bernoulli(0.4));
        let a = bit(rng.bernoulli(expit(0.3 * x - 0.2 * g)));
        let l = bit(rng.bernoulli(expit(-0.5 + 0.8 * a + 0.3 * x)));
        let m = bit(rng.bernoulli(expit(-0.3 + 0.9 * a + 0.6 * l + 0.4 * x - 0.3 * g)));
        let p = expit(-1.0 + 0.4 * a + 0.5 * m + 0.3 * a * m + 0.5 * l + 0.4 * x);
        out.row(&[x, g, a, l, m, bit(rng.bernoulli(p))]);
    }
}

fn push_marginal(lines: &mut Lines, fit: &MarginalMediation) {
    for (name, e) in [
        ("pnde", fit.pure_direct()),
        ("tnie", fit.total_indirect()),
        ("te", fit.total()),
    ] {
        lines.push(name, e.estimate);
        lines.push_opt(&format!("se_{name}"), e.se);
    }
}

fn confounded(method: &str, n: usize) {
    let t = Table::read(&common::data_path("medl", n));
    let (x, g) = (t.col("x"), t.col("g"));
    let c = Mat::from_fn(n, 2, |i, j| if j == 0 { x[i] } else { g[i] });
    let (a, l, m, y) = (t.col("a"), t.col("l"), t.col("m"), t.col("y"));
    let mut lines = Lines::default();
    let times = match method {
        "med_weighting" => {
            let input = MediationInput {
                outcome: y,
                exposure: a,
                mediator: m,
                covariates: c.as_ref(),
                covariates_at: None,
                weight: None,
                cluster: None,
            };
            let spec = MediateWeighting::new(LEVELS).mediator_model(Regression::Logistic);
            let (times, fit) = common::timed(common::reps(), || {
                spec.fit_data(&input).expect("mediate_weighting")
            });
            push_marginal(&mut lines, &fit);
            times
        }
        "med_interventional" => {
            let input = InterventionalInput {
                outcome: y,
                exposure: a,
                mediator: m,
                confounder: l,
                covariates: c.as_ref(),
                weight: None,
                cluster: None,
            };
            let spec = MediateInterventional::new(LEVELS)
                .confounder_model(Regression::Logistic)
                .mediator_model(Regression::Logistic)
                .outcome_model(Regression::Logistic);
            let (times, fit) = common::timed(common::reps(), || {
                spec.fit_data(&input).expect("mediate_interventional")
            });
            push_marginal(&mut lines, &fit);
            times
        }
        "med_efficient" => {
            let exposure: Vec<bool> = a.iter().map(|&v| v > 0.5).collect();
            let mediator = Mat::from_fn(n, 1, |i, _| m[i]);
            let input = EfficientInput {
                outcome: y,
                exposure: &exposure,
                mediator: mediator.as_ref(),
                confounder: Some(l),
                covariates: c.as_ref(),
                weight: None,
                cluster: None,
            };
            let glm = GlmLearner::default();
            let learners = EfficientLearners::all(&glm);
            let opts =
                EfficientOptions::new(Family::Binomial, Some(FoldAssignment::seeded(10, Seed(1))));
            let (times, fit) = common::timed(common::reps(), || {
                mediate_efficient(&input, &learners, &opts).expect("mediate_efficient")
            });
            push_marginal(&mut lines, &fit);
            times
        }
        "gf_mediation" => {
            let unit: Vec<u32> = (0..u32::try_from(n).expect("n"))
                .flat_map(|i| [i, i])
                .collect();
            let period: Vec<i64> = (0..n).flat_map(|_| [0, 1]).collect();
            let twice =
                |f: &dyn Fn(usize) -> [f64; 2]| -> Vec<f64> { (0..n).flat_map(f).collect() };
            let (xs, gs) = (twice(&|i| [x[i]; 2]), twice(&|i| [g[i]; 2]));
            let ls = twice(&|i| [0.0, l[i]]);
            let vs = twice(&|i| [a[i], m[i]]);
            let ys = twice(&|i| [f64::NAN, y[i]]);
            let data = PersonPeriods {
                key: Panel::new(&unit, &period).expect("panel"),
                baseline: &[&xs, &gs],
                time_varying: &[&ls, &vs],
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
                value: &ys,
                terms: with(&[
                    Term::Intercept,
                    Term::Lag(1, 1),
                    Term::Current(1),
                    Term::product(Term::Lag(1, 1), Term::Current(1)),
                    Term::Current(0),
                ]),
            };
            let rule = |action: Action, periods: Option<Vec<u32>>| Intervention {
                rules: vec![Rule {
                    variable: 1,
                    action,
                    periods,
                }],
            };
            let strategies = [
                rule(Action::Set(1.0), Some(vec![0])),
                rule(Action::Set(0.0), Some(vec![0])),
                rule(Action::Schedule(vec![1.0, 1.0]), None),
                rule(Action::Schedule(vec![0.0, 1.0]), None),
            ];
            let effects = NaturalEffects::new(
                0,
                1,
                vec![Mediator {
                    variable: 1,
                    periods: Some(vec![1]),
                }],
                Some([2, 3]),
            );
            let options = GFormulaOptions::new(Seed(1));
            let (times, fit) = common::timed(common::reps(), || {
                gformula_mediation(&data, &models, &outcome, &strategies, &effects, &options)
                    .expect("gformula_mediation")
            });
            for (name, q) in [
                ("pnde", fit.pure_direct()),
                ("tnie", fit.total_indirect()),
                ("te", fit.total()),
            ] {
                lines.push_opt(name, q[0].estimate());
                lines.push_opt(&format!("mcse_{name}"), q[0].monte_carlo_se());
            }
            times
        }
        _ => panic!("unknown method {method}"),
    };
    common::finish(method, n, &times, &lines);
}

fn main() {
    let (method, n) = (common::method(), common::size());
    match method.as_str() {
        "gen_med" => return generate(n),
        "gen_medl" => return generate_confounded(n),
        "med_weighting" | "med_interventional" | "med_efficient" | "gf_mediation" => {
            return confounded(&method, n);
        }
        _ => {}
    }
    let variance = match method.as_str() {
        "med_linear_logistic" => MediationVariance::ModelBased,
        "med_bootstrap" => MediationVariance::Bootstrap(Bootstrap::new(200, Seed(1))),
        _ => panic!("unknown method {method}"),
    };
    let t = Table::read(&common::data_path("med", n));
    let (x, g) = (t.col("x"), t.col("g"));
    let c = Mat::from_fn(n, 2, |i, j| if j == 0 { x[i] } else { g[i] });
    let input = MediationInput {
        outcome: t.col("y"),
        exposure: t.col("a"),
        mediator: t.col("m"),
        covariates: c.as_ref(),
        covariates_at: None,
        weight: None,
        cluster: None,
    };
    let spec = MediateRegression::new(
        MediationModels {
            mediator: Regression::Linear,
            outcome: Regression::Logistic,
        },
        LEVELS,
    )
    .variance(variance);
    let (times, fit) = common::timed(common::reps(), || {
        spec.fit_data(&input).expect("mediate_regression")
    });
    let mut lines = Lines::default();
    for (name, e) in [
        ("cde", *fit.controlled_direct()),
        ("pnde", *fit.pure_direct()),
        ("tnie", *fit.total_indirect()),
        ("tnde", *fit.total_direct()),
        ("pnie", *fit.pure_indirect()),
        ("te", *fit.total()),
    ] {
        lines.push(name, math::ln(e.estimate));
        lines.push_opt(&format!("se_{name}"), e.se);
    }
    common::finish(&method, n, &times, &lines);
}
