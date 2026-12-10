//! The parametric g-formula for time-varying treatments and confounders on
//! person-period data.
//!
//! [`GFormula`] reads a person-period table from a [`Table`] by the names
//! of its columns, simulates each strategy and gives its risks or means.
//! [`engine::gformula`](crate::engine::gformula) takes the table as slices,
//! [`engine::PersonPeriods`](crate::engine::PersonPeriods), with the
//! variables by position and closures for restrictions and rules.
//! [`engine::gformula_mediation`](crate::engine::gformula_mediation) simulates the mediators under one strategy and the
//! outcome under another for natural direct and indirect effects; its own
//! documentation describes them.
//!
//! # Algorithm
//!
//! The data are one row per person and period $k = 0, 1, \dots, K - 1$, with
//! baseline variables $V$, time-varying variables
//! $L_k = (L_{k1}, \dots, L_{kp})$ in a fixed order (covariates and treatments
//! alike), and for a survival outcome an event indicator $Y_k$ and optionally
//! a competing event $D_k$. A person's rows end at the first event or at
//! censoring. Write $H_{kj}$ for the history that variable $j$ of period $k$
//! may depend on: $V$, every variable of earlier periods and variables
//! $1, \dots, j - 1$ of period $k$, through the terms of [`ModelTerm`] (lags,
//! cumulative averages, lagged cumulative averages, products).
//!
//! Models, fitted by [`epistat_glm`] as gfoRmula fits them with `glm`:
//!
//! | Variable | Model | Rows |
//! | --- | --- | --- |
//! | binary $L_{kj}$ | $\operatorname{logit} \Pr(L_{kj} = 1 \mid H_{kj}) = x(H_{kj})^\top \beta_j$ | $k \ge 1$ |
//! | normal $L_{kj}$ | $L_{kj} = x(H_{kj})^\top \beta_j + e$, $e \sim N(0, s_j^2)$ | $k \ge 1$ |
//! | categorical $L_{kj}$ | $\log \Pr(L_{kj} = c) / \Pr(L_{kj} = 0) = x(H_{kj})^\top \beta_{jc}$ | $k \ge 1$ |
//! | competing $D$ | $\operatorname{logit} \Pr(D_k = 1 \mid H_k) = x(H_k)^\top \gamma$ | all |
//! | outcome $Y$ | $\operatorname{logit} \Pr(Y_k = 1 \mid H_k, D_k = 0) = x(H_k)^\top \alpha$ | $D_k = 0$ |
//!
//! with $s_j^2 = \sum (L - \text{fitted})^2 / n$ (the residual mean square over
//! the number of rows, gfoRmula's `rmse`) and $H_k$ the whole history of
//! period $k$. A [`Restriction`] fits a covariate's model only to the rows where it
//! applies. For an outcome at the end of follow-up the outcome model is fitted
//! to the rows of the last period, logistic for [`Outcome::BinaryEnd`] and
//! linear for [`Outcome::ContinuousEnd`].
//!
//! Simulation. Each simulated person starts from the period-0 row of an
//! observed person: every person once by default, or $m$ persons drawn with
//! replacement. For each strategy, and $k = 0, \dots, K - 1$, the variables of
//! period $k$ are taken in order. At $k = 0$ a variable keeps its observed
//! value; at $k \ge 1$ it is drawn from its model given the simulated history (a binary
//! variable is 1 when a uniform falls below its probability, a categorical one
//! is the first class whose cumulative probability exceeds a uniform, a normal
//! one is its
//! mean plus $s_j$ times a standard normal, cut to the range observed in the
//! data unless [`GFormulaOptions::truncate`] is off), or set as its
//! restriction says where the restriction does not apply. The intervention's
//! rule for the variable, if any at period `k`, then replaces the value: a set
//! value, a schedule, a threshold $\min(\max(x, \text{lower}), \text{upper})$ or
//! a function of the history and the natural value. For a survival outcome,
//! with $p_d$ and $p_y$ the probabilities of the two models on the history of
//! period $k$,
//!
//! $$
//! \mathrm{risk}_ k = \mathrm{risk}_ {k-1} + p_{y,k} (1 - p_{d,k}) S_{k-1},
//! \qquad S_k = S_{k-1} (1 - p_{y,k})(1 - p_{d,k})
//! $$
//!
//! with $\mathrm{risk}_ {-1} = 0$ and $S_{-1} = 1$, and every simulated person
//! is followed through all $K$ periods; this is the risk of the event in the
//! presence of the competing event (the total effect). For an end-of-follow-up
//! outcome the person's value is the outcome model's mean at period $K - 1$. The estimate of
//! a strategy is the mean of its persons' values, and ratios and differences are
//! taken against a reference strategy, the natural course (no intervention) by
//! default.
//!
//! Every strategy is simulated from the same draws: simulated person `j` of a
//! run with seed `s` draws from the stream seeded with `replicate_seed(s, j + 2)`
//! of `epistat_rng`, which every strategy restarts, and every variable takes one
//! draw at every period $k \ge 1$ whether or not it is restricted or intervened
//! on (a uniform for a binary or categorical variable, a Box-Muller normal for
//! a normal one).
//! The draws of a person therefore do not depend on the order in which persons
//! are simulated, and the results do not depend on the number of threads.
//!
//! # Monte Carlo error and the bootstrap
//!
//! The Monte Carlo standard error of an estimate is the standard deviation of
//! the persons' values over the square root of the number simulated, of the
//! persons' differences for a difference (the strategies share their draws), and
//! for a ratio $R = \bar a / \bar b$ that of $a_i - R b_i$ over $\bar b$. When $m$ persons are
//! drawn with replacement this is the standard error of the simulation given the
//! fitted models; when every person is simulated once it is an upper bound, since
//! the persons' baseline differences are part of the estimand and not of the
//! simulation error. Means and variances are accumulated per block of 512
//! persons by Welford's update and merged in block order by the formula of Chan,
//! Golub and LeVeque.
//!
//! The nonparametric bootstrap resamples persons with replacement
//! (`epistat_rng::resample_counts` with the seed that `replicate_seed` gives
//! for $r_b$ and 0, where $r_b$ is `replicate_seed(bootstrap.seed, b + 1)` for
//! replicate $b$), refits every model with the counts as prior weights, which
//! equals fitting to the resampled rows, and simulates again from the
//! resampled persons with the seed $r_b$. The point
//! estimate simulates with the seed `replicate_seed(seed, 0)` of
//! [`GFormulaOptions::seed`], so the bootstrap may share the root seed of the
//! simulation, and gfoRmula's single `seed` is the same number in both. The cut to the observed range keeps the range of
//! the original data, as gfoRmula does. The standard error is the standard
//! deviation of the replicates, and the interval is the percentile interval
//! (type 7 quantiles, gfoRmula's default) or
//! $\hat\theta \mp z \thinspace \mathrm{se}$. A replicate in
//! which a model cannot be fitted is left out and counted in
//! [`GFormulaFit::failed_replicates`].
//!
//! The nonparametric observed risk, against which the natural course is
//! checked, is $\mathrm{risk}_ k = \mathrm{risk}_ {k-1} + h_k (1 - d_k) S_{k-1}$
//! with $h_k$ the proportion of events among the rows of period $k$ without a
//! competing event and $d_k$ the proportion of competing events among all rows
//! of period $k$;
//! for an end-of-follow-up outcome it is the mean of the observed outcomes at
//! the last period.
//!
//! With a [`Censoring`] model the observed risk is weighted by the inverse
//! probability of remaining uncensored, as gfoRmula's "IP weighted risk": a
//! logistic model of censoring $p_c$ is fitted on every row, a row that is not
//! censored has the weight $w_r = \prod_{s \le r} 1 / (1 - p_c(s))$ over the
//! person's rows $s$, a censored row the weight 0, and $h_k$ and $d_k$ are the
//! weighted proportions among the same rows. A [`WeightCutoff`] cuts the
//! weights from above at a value or at a quantile of the weights of all rows,
//! as gfoRmula does. The censored rows leave the
//! outcome and competing-event models, as rows without an observed outcome.
//!
//! # Departures from gfoRmula
//!
//! gfoRmula applies the interventions of a period after all its covariates are
//! drawn, so a covariate after an intervened variable in the order is drawn from
//! the variable's natural value. Here a rule is applied as soon as its variable is
//! drawn, so later variables see the intervened value. The two agree when the
//! intervened variables are the last of each period, the usual layout. A person
//! counts as intervened on in a period when a rule changed a value at all, where
//! gfoRmula needs a change above `1e-6`. A model may read the current period only
//! of variables before it in the order (gfoRmula would read the previous period's
//! value of a later one); anything else is an error. A lag before period 0 is 0
//! (without `baseline_lags`), which for a categorical variable is its reference
//! class, as gfoRmula sets it.
//!
//! Not built: zero-inflated, bounded and truncated normal covariates,
//! categorical covariates with time as their only term (gfoRmula's
//! `categorical time`); restrictions on the outcome and competing-event models;
//! censoring weights for an outcome at the end of follow-up; the hazard ratio of a pair
//! of strategies; continuous outcomes over time.
//!
//! # Edge cases
//!
//! Every person's rows must be contiguous, at periods `0, 1, 2, ...` in order,
//! with baseline values that do not change, finite time-varying values, binary
//! variables of 0 or 1, and no rows after an event. A model that does not
//! converge or has an aliased column is an error (in a bootstrap replicate, a
//! failed replicate), as is a function of a restriction or an intervention that
//! gives a value that is not finite. The ratio is `None` where the reference is
//! 0, and its bootstrap limits are `None` when a replicate has a reference of 0.
//! The Monte Carlo standard errors are `None` for one simulated person, and the
//! bootstrap's for fewer than two successful replicates. The observed risk is
//! `None` from the first period without rows.
//!
//! # References
//!
//! 1. Robins J. A new approach to causal inference in mortality studies with a
//!    sustained exposure period: application to control of the healthy worker
//!    survivor effect. Math Model. 1986;7(9-12):1393-512.
//! 2. Taubman SL, Robins JM, Mittleman MA, Hernán MA. Intervening on risk
//!    factors for coronary heart disease: an application of the parametric
//!    g-formula. Int J Epidemiol. 2009;38(6):1599-611.
//! 3. Young JG, Cain LE, Robins JM, O'Reilly EJ, Hernán MA. Comparative
//!    effectiveness of dynamic treatment regimes: an application of the
//!    parametric g-formula. Stat Biosci. 2011;3(1):119-43.
//! 4. Daniel RM, De Stavola BL, Cousens SN. gformula: estimating causal effects
//!    in the presence of time-varying confounding or mediation using the
//!    g-computation formula. Stata J. 2011;11(4):479-517.
//! 5. Keil AP, Edwards JK, Richardson DB, Naimi AI, Cole SR. The parametric
//!    g-formula for time-to-event data: intuition and a worked example.
//!    Epidemiology. 2014;25(6):889-97.
//! 6. McGrath S, Lin V, Zhang Z, Petito LC, Logan RW, Hernán MA, Young JG.
//!    gfoRmula: an R package for estimating the effects of sustained treatment
//!    strategies via the parametric g-formula. Patterns. 2020;1(3):100008.
//! 7. Young JG, Stensrud MJ, Tchetgen Tchetgen EJ, Hernán MA. A causal framework
//!    for classical statistical estimands in failure-time settings with
//!    competing events. Stat Med. 2020;39(8):1199-236.
//! 8. Chan TF, Golub GH, LeVeque RJ. Algorithms for computing the sample
//!    variance: analysis and recommendations. Am Stat. 1983;37(3):242-7.

mod fit;
mod history;
pub(crate) mod mediation;
mod prepare;
mod simulate;
mod spec;
pub(crate) mod closures;
pub(crate) mod table;

use epistat_core::{Col, Diagnostics, Fitted, Glance, Interval, Table};

pub(crate) use closures::{
    Action, Censoring, Covariate, GFormulaOptions, Intervention, Outcome, PersonPeriods,
    Restriction,
};
pub use history::{History, Term};
pub use spec::*;

/// The distribution of a time-varying covariate given its history.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum CovariateKind {
    /// 0 or 1, by logistic regression.
    Binary,
    /// Normal around a linear regression, with the residual root mean square
    /// as its standard deviation.
    Normal,
    /// One of `levels` classes coded `0, 1, ..., levels - 1`, by multinomial
    /// logistic regression with class 0 the reference (gfoRmula's
    /// `categorical`, fitted by `nnet::multinom`). Terms read its classes
    /// through [`ModelTerm::Is`].
    Categorical(usize),
}

/// What a restricted covariate takes where its model does not apply.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Otherwise {
    /// A fixed value.
    Value(f64),
    /// Its value at the previous period.
    CarryForward,
}

/// Where the inverse probability of censoring weights of the observed risk
/// are cut, as gfoRmula's `ipw_cutoff_quantile` and `ipw_cutoff_value`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum WeightCutoff {
    /// The weights are not cut.
    #[default]
    None,
    /// At the quantile of this probability of the weights of every row, the
    /// censored rows' 0 among them (R's type 7 quantile). The probability
    /// must lie in `[0, 1]`.
    Quantile(f64),
    /// At this value, which must be positive and finite.
    Value(f64),
}

/// How the bootstrap interval is formed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum IntervalMethod {
    /// The percentile interval of the replicates, with type 7 quantiles.
    #[default]
    Percentile,
    /// `estimate -/+ z se` with the bootstrap standard error.
    Normal,
}

/// The strategy that ratios and differences are taken against, gfoRmula's
/// `ref_int`.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Comparison {
    /// The natural course, without intervention, gfoRmula's `ref_int = 0`.
    #[default]
    NaturalCourse,
    /// The intervention at this position of the interventions given, from 0;
    /// gfoRmula's `ref_int` is one more.
    Intervention(usize),
}

impl Comparison {
    /// The strategy's position among the simulated strategies, the natural
    /// course first.
    pub(crate) const fn strategy(self) -> usize {
        match self {
            Self::NaturalCourse => 0,
            Self::Intervention(i) => i + 1,
        }
    }
}

/// A simulated estimate with its Monte Carlo error and its bootstrap limits.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SimulatedEstimate {
    estimate: Option<f64>,
    monte_carlo_se: Option<f64>,
    se: Option<f64>,
    interval: Option<Interval>,
}

impl SimulatedEstimate {
    /// The simulated estimate, `None` where it is undefined.
    #[must_use]
    pub const fn estimate(&self) -> Option<f64> {
        self.estimate
    }

    /// The standard error of the simulation (see the module documentation).
    #[must_use]
    pub const fn monte_carlo_se(&self) -> Option<f64> {
        self.monte_carlo_se
    }

    /// The bootstrap standard error.
    #[must_use]
    pub const fn se(&self) -> Option<f64> {
        self.se
    }

    /// The bootstrap interval at the options' level, `None` without at least
    /// two replicates.
    #[must_use]
    pub fn interval(&self) -> Option<&Interval> {
        self.interval.as_ref()
    }
}

/// The results of one strategy.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct Strategy {
    value: Vec<SimulatedEstimate>,
    ratio: Vec<SimulatedEstimate>,
    difference: Vec<SimulatedEstimate>,
    intervened_persons: f64,
    intervened_person_periods: f64,
}

impl Strategy {
    /// The risk by each period, or the mean at the end of follow-up.
    #[must_use]
    pub fn value(&self) -> &[SimulatedEstimate] {
        &self.value
    }

    /// The ratio to the reference strategy, `None` in a period where the
    /// reference value is 0.
    #[must_use]
    pub fn ratio(&self) -> &[SimulatedEstimate] {
        &self.ratio
    }

    /// The difference from the reference strategy.
    #[must_use]
    pub fn difference(&self) -> &[SimulatedEstimate] {
        &self.difference
    }

    /// The proportion of simulated persons whose value of some variable a rule
    /// changed at some period.
    #[must_use]
    pub const fn intervened_persons(&self) -> f64 {
        self.intervened_persons
    }

    /// The proportion of simulated person-periods in which a rule changed a
    /// value.
    #[must_use]
    pub const fn intervened_person_periods(&self) -> f64 {
        self.intervened_person_periods
    }
}

/// A fitted model.
///
/// It has no [`Tidy`](epistat_core::Tidy) table: the g-formula keeps no
/// covariance of the coefficients, whose uncertainty enters through the
/// bootstrap of [`GFormula`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct FittedModel {
    coefficients: Vec<f64>,
    rmse: Option<f64>,
    rows: usize,
}

impl FittedModel {
    /// The coefficients, in the order of the terms.
    #[must_use]
    pub fn estimates(&self) -> &[f64] {
        &self.coefficients
    }

    /// The residual root mean square $\sqrt{\sum (y - \text{fitted})^2 / n}$, for normal
    /// covariates and a continuous outcome.
    #[must_use]
    pub const fn rmse(&self) -> Option<f64> {
        self.rmse
    }

    /// The number of rows the model was fitted to.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }
}

/// The fitted models.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct Models {
    covariates: Vec<Option<FittedModel>>,
    outcome: FittedModel,
    competing: Option<FittedModel>,
    censoring: Option<FittedModel>,
}

impl Models {
    /// One per time-varying covariate, `None` when only one period is
    /// simulated and no covariate is drawn.
    #[must_use]
    pub fn covariates(&self) -> &[Option<FittedModel>] {
        &self.covariates
    }

    /// The outcome model.
    #[must_use]
    pub const fn outcome(&self) -> &FittedModel {
        &self.outcome
    }

    /// The competing-event model.
    #[must_use]
    pub fn competing(&self) -> Option<&FittedModel> {
        self.competing.as_ref()
    }

    /// The censoring model, fitted once to the data for the observed risk.
    #[must_use]
    pub fn censoring(&self) -> Option<&FittedModel> {
        self.censoring.as_ref()
    }
}

/// The simulated course of one strategy: one row per simulated person and
/// period, in the order of the persons and then of the periods.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SimulatedCourse {
    person: Vec<usize>,
    source: Vec<usize>,
    period: Vec<i64>,
    values: Vec<Vec<f64>>,
    outcome_probability: Vec<Option<f64>>,
    competing_probability: Vec<Option<f64>>,
    value: Vec<Option<f64>>,
}

impl SimulatedCourse {
    /// The simulated person, from 0.
    #[must_use]
    pub fn person(&self) -> &[usize] {
        &self.person
    }

    /// The observed person (its position in the order of the data) whose
    /// period-0 row the simulated person starts from.
    #[must_use]
    pub fn source(&self) -> &[usize] {
        &self.source
    }

    /// The period.
    #[must_use]
    pub fn period(&self) -> &[i64] {
        &self.period
    }

    /// The value of each time-varying variable, one column per variable in
    /// the order of [`PersonPeriods::time_varying`], after the strategy's rules.
    #[must_use]
    pub fn values(&self) -> &[Vec<f64>] {
        &self.values
    }

    /// The probability of the event in the period given the history and no
    /// competing event, for a survival outcome; the outcome model's mean at the
    /// last period for an outcome at the end of follow-up, `None` at the
    /// others.
    #[must_use]
    pub fn outcome_probability(&self) -> &[Option<f64>] {
        &self.outcome_probability
    }

    /// The probability of the competing event in the period, 0 without one and
    /// `None` for an outcome at the end of follow-up.
    #[must_use]
    pub fn competing_probability(&self) -> &[Option<f64>] {
        &self.competing_probability
    }

    /// The person's risk by the end of the period (gfoRmula's `poprisk`), or
    /// the mean at the last period for an outcome at the end of follow-up,
    /// `None` at the others. The estimate of the strategy is its mean over the
    /// persons.
    #[must_use]
    pub fn value(&self) -> &[Option<f64>] {
        &self.value
    }
}

impl SimulatedCourse {
    fn new(variables: usize) -> Self {
        Self {
            values: vec![Vec::new(); variables],
            ..Self::default()
        }
    }

    fn extend(&mut self, other: &Self) {
        self.person.extend_from_slice(&other.person);
        self.source.extend_from_slice(&other.source);
        self.period.extend_from_slice(&other.period);
        for (a, b) in self.values.iter_mut().zip(&other.values) {
            a.extend_from_slice(b);
        }
        self.outcome_probability
            .extend_from_slice(&other.outcome_probability);
        self.competing_probability
            .extend_from_slice(&other.competing_probability);
        self.value.extend_from_slice(&other.value);
    }
}

/// The result of [`GFormula::fit`].
///
/// It has no [`Tidy`](epistat_core::Tidy) table: its estimates are simulated,
/// with Monte Carlo and bootstrap errors in [`SimulatedEstimate`] rather than
/// a covariance.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct GFormulaFit {
    periods: Vec<i64>,
    observed: Vec<Option<f64>>,
    strategies: Vec<Strategy>,
    models: Models,
    simulated: usize,
    replicates: usize,
    failed_replicates: usize,
    courses: Option<Vec<SimulatedCourse>>,
    pub(crate) diagnostics: Diagnostics,
    pub(crate) spec: Option<GFormula>,
}

impl GFormulaFit {
    /// The periods the values refer to: $0, \dots, K - 1$ for a survival
    /// outcome, $K - 1$ for an outcome at the end of follow-up.
    #[must_use]
    pub fn periods(&self) -> &[i64] {
        &self.periods
    }

    /// The nonparametric observed risk (or mean) at each of those periods.
    #[must_use]
    pub fn observed(&self) -> &[Option<f64>] {
        &self.observed
    }

    /// The natural course first, then the interventions in the order given.
    #[must_use]
    pub fn strategies(&self) -> &[Strategy] {
        &self.strategies
    }

    /// The fitted models.
    #[must_use]
    pub const fn models(&self) -> &Models {
        &self.models
    }

    /// The number of persons simulated for each strategy.
    #[must_use]
    pub const fn simulated(&self) -> usize {
        self.simulated
    }

    /// The bootstrap replicates asked for.
    #[must_use]
    pub const fn replicates(&self) -> usize {
        self.replicates
    }

    /// The replicates left out because a model could not be fitted.
    #[must_use]
    pub const fn failed_replicates(&self) -> usize {
        self.failed_replicates
    }

    /// The simulated courses of the point estimate, the natural course first,
    /// when [`GFormulaOptions::keep_simulated`] asks for them.
    #[must_use]
    pub fn courses(&self) -> Option<&[SimulatedCourse]> {
        self.courses.as_deref()
    }
}

impl GFormulaFit {
    /// The specification that was fitted, `None` for a fit through the
    /// engine alone.
    #[must_use]
    pub const fn spec(&self) -> Option<&GFormula> {
        self.spec.as_ref()
    }
}

impl Fitted for GFormulaFit {
    type Error = crate::Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        Glance::new(self.simulated, self.simulated)
    }

    /// One row per strategy and period: `strategy` (0 the natural course),
    /// `period`, `value`, `ratio` and `difference` with their bootstrap
    /// standard errors, and the observed value of the period.
    fn to_table(&self) -> Table<'static> {
        let rows = self.strategies.len() * self.periods.len();
        let mut strategy = Vec::with_capacity(rows);
        let mut period = Vec::with_capacity(rows);
        let mut columns: [Vec<Option<f64>>; 6] = core::array::from_fn(|_| Vec::with_capacity(rows));
        for (s, result) in self.strategies.iter().enumerate() {
            for (t, &k) in self.periods.iter().enumerate() {
                strategy.push(i64::try_from(s).unwrap_or(i64::MAX));
                period.push(k);
                let (v, r, d) = (&result.value[t], &result.ratio[t], &result.difference[t]);
                let values = [
                    v.estimate,
                    v.se,
                    r.estimate,
                    d.estimate,
                    d.se,
                    self.observed.get(t).copied().flatten(),
                ];
                for (column, value) in columns.iter_mut().zip(values) {
                    column.push(value);
                }
            }
        }
        let [value, value_se, ratio, difference, difference_se, observed] = columns;
        Table::builder()
            .col("strategy", Col::from_vec(strategy))
            .col("period", Col::from_vec(period))
            .col("value", Col::from_options(&value))
            .col("value_se", Col::from_options(&value_se))
            .col("ratio", Col::from_options(&ratio))
            .col("difference", Col::from_options(&difference))
            .col("difference_se", Col::from_options(&difference_se))
            .col("observed", Col::from_options(&observed))
            .build()
            .expect("the columns have one length and distinct names")
    }
}

impl core::fmt::Display for GFormulaFit {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        writeln!(
            f,
            "Parametric g-formula: {} strategies, {} simulated persons, {} bootstrap replicates",
            self.strategies.len(),
            self.simulated,
            self.replicates
        )?;
        if let (Some(last), Some(period)) = (self.periods.len().checked_sub(1), self.periods.last())
        {
            for (s, result) in self.strategies.iter().enumerate() {
                match result.value[last].estimate {
                    Some(v) => writeln!(f, "strategy {s}, period {period}: {v:.4}")?,
                    None => writeln!(f, "strategy {s}, period {period}: undefined")?,
                }
            }
        }
        let lines = self.diagnostics.to_string();
        if !lines.is_empty() {
            write!(f, "{lines}")?;
        }
        Ok(())
    }
}

