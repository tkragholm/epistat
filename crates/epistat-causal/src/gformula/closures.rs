//! The closure form of the g-formula: person-period slices, models with
//! closures for restrictions and dynamic rules, and the simulation.

use epistat_core::{Acceptances, Bootstrap, Diagnostics, FitPolicy, Interval, Level, Panel, Seed};
use epistat_inference::interval::{self, Percentile};
use epistat_rng::replicate_seed;
use rayon::prelude::*;

use super::{
    Comparison, CovariateKind, GFormulaFit, IntervalMethod, Otherwise, SimulatedEstimate, Strategy,
    WeightCutoff, fit, history::History, history::Term, prepare, simulate,
};
use crate::error::Result;

/// The person-period table, one row per person and period.
#[derive(Debug, Clone, Copy)]
pub struct PersonPeriods<'a> {
    /// The person (unit code) and period of each row, sorted by person and
    /// period. Each person's periods are `0, 1, 2, ...`, and persons are
    /// simulated in the order of their codes.
    pub key: Panel<'a>,
    /// Variables that do not change within a person, one slice of rows each.
    pub baseline: &'a [&'a [f64]],
    /// The time-varying variables, one slice of rows each, in the order in
    /// which they are simulated within a period: confounders before the
    /// treatments they affect.
    pub time_varying: &'a [&'a [f64]],
}

/// A condition on the history under which a covariate is drawn from its
/// model, as gfoRmula's `restrictions`.
pub type Condition = Box<dyn Fn(&History<'_>) -> bool + Send + Sync>;

/// Where a covariate's model applies; elsewhere it is set without a draw from
/// the model, and the model is fitted only to the rows where it applies.
pub enum Restriction {
    /// A binary covariate that stays 1 once it is 1: modelled while its value
    /// at the previous period is 0, carried forward otherwise (gfoRmula's
    /// `absorbing`).
    Absorbing,
    /// Modelled where `applies` is true; `otherwise` gives the value elsewhere.
    When {
        /// Reads the history of the person at the period, with the current
        /// values of the variables before this one visible.
        applies: Condition,
        /// The value where the model does not apply.
        otherwise: Otherwise,
    },
}

/// A time-varying covariate's model.
pub struct Covariate {
    /// Binary or normal.
    pub kind: CovariateKind,
    /// The terms of the linear predictor. They may read the current period
    /// only of variables before this one.
    pub terms: Vec<Term>,
    /// Where the model applies; everywhere when `None`.
    pub restriction: Option<Restriction>,
}

/// The competing event of a survival outcome.
#[derive(Debug, Clone)]
pub struct Competing<'a> {
    /// Whether the competing event happened in the row's period.
    pub event: &'a [bool],
    /// The terms of its logistic model.
    pub terms: Vec<Term>,
}

/// Censoring of a survival outcome, observed as a row of its own (gfoRmula's
/// `censor_name` and `censor_model`).
#[derive(Debug, Clone)]
pub struct Censoring<'a> {
    /// Whether the person is censored in the row's period, before the outcome
    /// of the period. A censored row is the person's last, has neither the
    /// event nor the competing event, and does not enter the outcome and
    /// competing-event models; its covariates do enter their models.
    pub censored: &'a [bool],
    /// The terms of the logistic model of censoring, fitted on every row with
    /// the whole history of the period visible.
    pub terms: Vec<Term>,
    /// Where the weights of the observed risk are cut.
    pub cutoff: WeightCutoff,
}

/// The outcome and its model.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub enum Outcome<'a> {
    /// An event in discrete time: the risk by each period.
    Survival {
        /// Whether the event happened in the row's period. A row with the
        /// competing event does not enter the outcome model.
        event: &'a [bool],
        /// The terms of the logistic model of the event.
        terms: Vec<Term>,
        /// A competing event, which ends follow-up without the event.
        competing: Option<Competing<'a>>,
        /// Censoring with its model, for the observed risk weighted by the
        /// inverse probability of remaining uncensored. `None` treats a
        /// person's rows as ending at censoring after the last of them.
        censoring: Option<Censoring<'a>>,
    },
    /// A binary outcome measured at the last period: its probability. Values at
    /// other periods are not read; NaN marks a missing outcome.
    BinaryEnd {
        /// The outcome of each row.
        value: &'a [f64],
        /// The terms of its logistic model.
        terms: Vec<Term>,
    },
    /// A continuous outcome measured at the last period: its mean. Values at
    /// other periods are not read; NaN marks a missing outcome.
    ContinuousEnd {
        /// The outcome of each row.
        value: &'a [f64],
        /// The terms of its linear model.
        terms: Vec<Term>,
    },
}

/// A function of the history and the natural value of the variable, giving
/// its value under a dynamic strategy.
pub type DynamicRule = Box<dyn Fn(&History<'_>, f64) -> f64 + Send + Sync>;

/// How a rule sets its variable.
#[non_exhaustive]
pub enum Action {
    /// The same value at every period (gfoRmula's `static` with one value).
    Set(f64),
    /// The value at each period, at least as many as there are periods.
    Schedule(Vec<f64>),
    /// The natural value cut to `[lower, upper]` (gfoRmula's `threshold`).
    Threshold {
        /// The smallest value allowed.
        lower: f64,
        /// The largest value allowed.
        upper: f64,
    },
    /// A function of the history, with the current values of the variables
    /// before this one visible, and of the natural value.
    Dynamic(DynamicRule),
}

/// How one variable is set under a strategy.
pub struct Rule {
    /// The time-varying variable.
    pub variable: usize,
    /// How it is set.
    pub action: Action,
    /// The periods at which the rule applies, from 0, every period when
    /// `None`; at the others the variable keeps its natural value. Periods
    /// after the last one simulated have no effect.
    pub periods: Option<Vec<u32>>,
}

/// A strategy: rules for one or more variables.
pub struct Intervention {
    /// At most one rule per variable.
    pub rules: Vec<Rule>,
}

impl std::fmt::Debug for Restriction {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Absorbing => f.write_str("Absorbing"),
            Self::When { otherwise, .. } => f
                .debug_struct("When")
                .field("otherwise", otherwise)
                .finish_non_exhaustive(),
        }
    }
}

impl std::fmt::Debug for Covariate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Covariate")
            .field("kind", &self.kind)
            .field("terms", &self.terms)
            .field("restriction", &self.restriction)
            .finish()
    }
}

impl std::fmt::Debug for Action {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Set(v) => f.debug_tuple("Set").field(v).finish(),
            Self::Schedule(v) => f.debug_tuple("Schedule").field(v).finish(),
            Self::Threshold { lower, upper } => f
                .debug_struct("Threshold")
                .field("lower", lower)
                .field("upper", upper)
                .finish(),
            Self::Dynamic(_) => f.debug_tuple("Dynamic").finish_non_exhaustive(),
        }
    }
}

impl std::fmt::Debug for Rule {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Rule")
            .field("variable", &self.variable)
            .field("action", &self.action)
            .field("periods", &self.periods)
            .finish()
    }
}

impl std::fmt::Debug for Intervention {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Intervention")
            .field("rules", &self.rules)
            .finish()
    }
}

impl Intervention {
    /// The strategy that sets `variable` to `value` at every period.
    #[must_use]
    pub fn set(variable: usize, value: f64) -> Self {
        Self {
            rules: vec![Rule {
                variable,
                action: Action::Set(value),
                periods: None,
            }],
        }
    }
}

/// What the g-formula does besides the data and the models.
///
/// There is no default: the seed of the simulation is the caller's, so the
/// options start from [`GFormulaOptions::new`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GFormulaOptions {
    /// The number of persons simulated, drawn with replacement from the
    /// observed (or resampled) persons; each person once when `None`, the
    /// default, as gfoRmula's default `nsimul`.
    pub simulated: Option<usize>,
    /// The number of periods simulated; the number observed when `None`.
    pub periods: Option<usize>,
    /// The bootstrap replicates and their root seed, gfoRmula's `nsamples`
    /// and `seed`; none by default.
    pub bootstrap: Option<Bootstrap>,
    /// The root seed of the simulation of the point estimate, gfoRmula's
    /// `seed`.
    pub seed: Seed,
    /// The level of the bootstrap limits, by default 95%.
    pub level: Level,
    /// How the bootstrap limits are formed.
    pub interval: IntervalMethod,
    /// The strategy that ratios and differences are taken against, by
    /// default the natural course.
    pub comparison: Comparison,
    /// Whether lags before period 0 take the value at period 0 (gfoRmula's
    /// `baselags`); 0 when false, the default.
    pub baseline_lags: bool,
    /// Whether simulated normal covariates are cut to the range observed in
    /// the data (gfoRmula's `sim_trunc`). The default is true.
    pub truncate: bool,
    /// Whether the simulated courses of the point estimate are returned in
    /// [`GFormulaFit::courses`] (gfoRmula's `sim_data`), one row per simulated
    /// person and period for each strategy. The default is false: the memory
    /// is `strategies * simulated * periods * (variables + 6)` values.
    pub keep_simulated: bool,
    /// What the covariate, competing-event, censoring and outcome models
    /// accept of a fit they flag: non-convergence and separation are
    /// refused by default.
    pub nuisance_policy: FitPolicy,
}

impl GFormulaOptions {
    /// The options of gfoRmula's defaults with the simulation's root seed
    /// `seed` and no bootstrap.
    #[must_use]
    pub fn new(seed: Seed) -> Self {
        Self {
            simulated: None,
            periods: None,
            bootstrap: None,
            seed,
            level: Level::default(),
            interval: IntervalMethod::Percentile,
            comparison: Comparison::NaturalCourse,
            baseline_lags: false,
            truncate: true,
            keep_simulated: false,
            nuisance_policy: FitPolicy::strict(),
        }
    }
}

/// The parametric g-formula: fits the models of `covariates` (one per
/// time-varying variable of `data`) and of `outcome`, simulates the natural
/// course and each of `interventions`, and gives the risks or means with their
/// ratios and differences, Monte Carlo errors and, with
/// [`GFormulaOptions::bootstrap`], bootstrap limits.
///
/// # Errors
///
/// [`Input`], [`Invalid`] and [`Term`] for data, models or interventions that
/// cannot be used (see the module documentation), [`NoRows`] for a model the
/// data leave no rows to fit, and [`SearchFailed`], [`Aliased`] or [`Fit`] for
/// a model that cannot be fitted to the data.
///
/// [`Input`]: crate::Error::Input
/// [`Invalid`]: crate::Error::Invalid
/// [`Term`]: crate::Error::Term
/// [`NoRows`]: crate::Error::NoRows
/// [`SearchFailed`]: crate::Error::SearchFailed
/// [`Aliased`]: crate::Error::Aliased
/// [`Fit`]: crate::Error::Fit
pub fn gformula(
    data: &PersonPeriods<'_>,
    covariates: &[Covariate],
    outcome: &Outcome<'_>,
    interventions: &[Intervention],
    options: &GFormulaOptions,
) -> Result<GFormulaFit> {
    let prepared = prepare::prepare(data, covariates, outcome, interventions, options)?;
    let n = prepared.persons();
    let ones = vec![1.0; n];
    let fitted = fit::fit_all(
        &prepared,
        covariates,
        outcome,
        &ones,
        options.nuisance_policy,
    )?;
    let point_seed = replicate_seed(options.seed, 0);
    let sources = simulate::sources(&ones, options.simulated, point_seed);
    let mut point = simulate::run(
        &prepared,
        covariates,
        outcome,
        &fitted,
        &sources,
        point_seed,
        options.keep_simulated,
    )?;

    let bootstrap = options.bootstrap.unwrap_or(Bootstrap::new(0, options.seed));
    let (replicates, failed) = replicate_means(
        &prepared,
        covariates,
        outcome,
        options,
        |fitted, sources, seed| {
            let run = simulate::run(&prepared, covariates, outcome, fitted, sources, seed, false)?;
            Ok(run.means())
        },
    )?;

    let strategies = summarise(&point, &replicates, prepared.reference, options)?;
    let mut models = fitted.report();
    let mut observed = prepared.observed.clone();
    if let Outcome::Survival {
        event,
        competing,
        censoring: Some(censoring),
        ..
    } = outcome
    {
        let model = fit::fit_censoring(&prepared, censoring, &ones, options.nuisance_policy)?;
        observed = prepare::weighted_observed_risk(
            &prepared,
            event,
            competing.as_ref().map(|c| c.event),
            censoring,
            &model,
        );
        models.censoring = Some(model.model);
    }
    Ok(GFormulaFit {
        periods: prepared
            .reported_periods()
            .into_iter()
            .map(|k| i64::try_from(k).unwrap_or(i64::MAX))
            .collect(),
        observed,
        strategies,
        models,
        simulated: sources.len(),
        replicates: bootstrap.replicates,
        failed_replicates: failed,
        courses: point.courses.take(),
        diagnostics: Diagnostics::new(Acceptances::none().with_policy(options.nuisance_policy)),
        spec: None,
    })
}

/// The means of each bootstrap replicate whose models fit, from `simulate`
/// on the replicate's models, simulated persons and seed, and the number of
/// replicates whose models did not fit.
pub(super) fn replicate_means<F>(
    prepared: &prepare::Prepared<'_>,
    covariates: &[Covariate],
    outcome: &Outcome<'_>,
    options: &GFormulaOptions,
    simulate: F,
) -> Result<(Vec<Vec<Vec<f64>>>, usize)>
where
    F: Fn(&fit::Fitted, &[usize], Seed) -> Result<Vec<Vec<f64>>> + Sync,
{
    let n = prepared.persons();
    let bootstrap = options.bootstrap.unwrap_or(Bootstrap::new(0, options.seed));
    let replicates: Vec<Option<Vec<Vec<f64>>>> = (0..bootstrap.replicates)
        .into_par_iter()
        .map(|b| -> Result<Option<Vec<Vec<f64>>>> {
            let seed = replicate_seed(bootstrap.seed, b as u64 + 1);
            let counts: Vec<f64> = epistat_rng::resample_counts(n, replicate_seed(seed, 0))
                .into_iter()
                .map(f64::from)
                .collect();
            let Ok(fitted) = fit::fit_all(
                prepared,
                covariates,
                outcome,
                &counts,
                options.nuisance_policy,
            ) else {
                return Ok(None);
            };
            let sources = simulate::sources(&counts, options.simulated, seed);
            Ok(Some(simulate(&fitted, &sources, seed)?))
        })
        .collect::<Result<_>>()?;
    let failed = replicates.iter().filter(|r| r.is_none()).count();
    Ok((replicates.into_iter().flatten().collect(), failed))
}

/// A simulated estimate with the standard deviation of its bootstrap
/// `values` and their interval, when there are at least two.
pub(super) fn with_limits(
    estimate: f64,
    values: Option<Vec<f64>>,
    options: &GFormulaOptions,
) -> Result<SimulatedEstimate> {
    let mut e = SimulatedEstimate {
        estimate: Some(estimate),
        ..SimulatedEstimate::default()
    };
    let Some(mut values) = values else {
        return Ok(e);
    };
    if values.len() < 2 {
        return Ok(e);
    }
    let b = values.len() as f64;
    let mean = values.iter().sum::<f64>() / b;
    let se = (values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (b - 1.0)).sqrt();
    e.se = Some(se);
    let level = options.level;
    let limits = match options.interval {
        IntervalMethod::Percentile => interval::percentile(&mut values, level, Percentile::Type7)?,
        IntervalMethod::Normal => interval::try_normal(estimate, se, level)
            .unwrap_or_else(|_| Interval::new(None, None, level)),
    };
    e.interval = Some(limits);
    Ok(e)
}

/// The estimates of each strategy with their Monte Carlo errors and bootstrap
/// limits. `replicates[b][s][t]` is the mean of strategy `s` at reported
/// period `t` in replicate `b`.
fn summarise(
    point: &simulate::Run,
    replicates: &[Vec<Vec<f64>>],
    reference: usize,
    options: &GFormulaOptions,
) -> Result<Vec<Strategy>> {
    let strategies = point.value.len();
    let periods = point.value[0].len();
    let limits = |estimate: f64, values: Option<Vec<f64>>| with_limits(estimate, values, options);
    let mut out = Vec::with_capacity(strategies);
    for s in 0..strategies {
        let mut value = Vec::with_capacity(periods);
        let mut ratio = Vec::with_capacity(periods);
        let mut difference = Vec::with_capacity(periods);
        for t in 0..periods {
            let m = &point.value[s][t];
            let r = &point.value[reference][t];
            let d = &point.difference[s][t];
            let reps = |f: &dyn Fn(&[Vec<f64>]) -> Option<f64>| -> Option<Vec<f64>> {
                if replicates.is_empty() {
                    return None;
                }
                replicates.iter().map(|rep| f(rep)).collect()
            };
            let mut v = limits(m.mean, reps(&|rep| Some(rep[s][t])))?;
            v.monte_carlo_se = m.standard_error();
            value.push(v);
            let mut dd = limits(
                m.mean - r.mean,
                reps(&|rep| Some(rep[s][t] - rep[reference][t])),
            )?;
            dd.monte_carlo_se = d.standard_error();
            difference.push(dd);
            if r.mean == 0.0 {
                ratio.push(SimulatedEstimate::default());
            } else {
                let q = m.mean / r.mean;
                let mut rr = limits(
                    q,
                    reps(&|rep| (rep[reference][t] != 0.0).then(|| rep[s][t] / rep[reference][t])),
                )?;
                rr.monte_carlo_se = simulate::ratio_standard_error(m, r, d);
                ratio.push(rr);
            }
        }
        out.push(Strategy {
            value,
            ratio,
            difference,
            intervened_persons: point.intervened_persons[s],
            intervened_person_periods: point.intervened_person_periods[s],
        });
    }
    Ok(out)
}
