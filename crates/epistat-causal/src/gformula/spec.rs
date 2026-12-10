//! The specification of the g-formula on a person-period table.
//!
//! The models and the strategies are named: a model is a family, a list of
//! [`ModelTerm`]s that name the columns they read, and where it applies; a
//! strategy is a [`Regime`] of rules that set a column to a value, a
//! schedule or a range. These serialise, so a binding can build them from
//! data. A restriction or a rule that needs a function of the history is a
//! closure and goes through [`engine::gformula`](crate::engine::gformula).

use epistat_core::{Bootstrap, Estimator, FitError, FitPolicy, Level, Missing, Seed, Table};

use super::closures::{
    Action, Censoring, Competing, Covariate, GFormulaOptions, Intervention, Outcome, Restriction,
    Rule, gformula,
};
use super::table::GFormulaData;
use super::{
    Comparison, CovariateKind, GFormulaFit, History, IntervalMethod, Otherwise, Term, WeightCutoff,
};
use crate::bind::Kept;
use crate::error::{Error, Result};

/// One term of a model's linear predictor, naming the columns it reads.
///
/// A baseline variable does not change within a person; a time-varying one is
/// a column the covariate models simulate, and a model may read the current
/// period only of the variables before it in the list of models.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum ModelTerm {
    /// The constant 1.
    Intercept,
    /// The period as a number.
    Period,
    /// 1 at this period, 0 at the others.
    PeriodIs(u32),
    /// A baseline variable.
    Baseline(String),
    /// A time-varying variable at the current period.
    Current(String),
    /// A time-varying variable `lag` periods earlier, `lag` at least 1.
    Lag(String, u32),
    /// The mean of a time-varying variable over the periods up to the
    /// current one.
    CumulativeAverage(String),
    /// The mean over the periods up to `lag` periods earlier.
    LaggedCumulativeAverage(String, u32),
    /// The product of two terms.
    Product(Box<ModelTerm>, Box<ModelTerm>),
    /// 1 when the term equals the value and 0 otherwise.
    Is(Box<ModelTerm>, f64),
}

impl ModelTerm {
    /// The baseline variable `name`.
    #[must_use]
    pub fn baseline(name: impl Into<String>) -> Self {
        Self::Baseline(name.into())
    }

    /// The time-varying variable `name` at the current period.
    #[must_use]
    pub fn current(name: impl Into<String>) -> Self {
        Self::Current(name.into())
    }

    /// The time-varying variable `name`, `lag` periods earlier.
    #[must_use]
    pub fn lag(name: impl Into<String>, lag: u32) -> Self {
        Self::Lag(name.into(), lag)
    }

    /// The product of `a` and `b`.
    #[must_use]
    pub fn product(a: Self, b: Self) -> Self {
        Self::Product(Box::new(a), Box::new(b))
    }

    /// The indicator that `term` equals `value`.
    #[must_use]
    pub fn is(term: Self, value: f64) -> Self {
        Self::Is(Box::new(term), value)
    }

    /// The term by position, from the positions `data` gives.
    fn resolve(&self, data: &GFormulaData<'_, '_>) -> Result<Term> {
        Ok(match self {
            Self::Intercept => Term::Intercept,
            Self::Period => Term::Period,
            Self::PeriodIs(j) => Term::PeriodIs(*j),
            Self::Baseline(name) => Term::Baseline(data.baseline(name)?),
            Self::Current(name) => Term::Current(data.time_varying(name)?),
            Self::Lag(name, lag) => Term::Lag(data.time_varying(name)?, *lag),
            Self::CumulativeAverage(name) => Term::CumulativeAverage(data.time_varying(name)?),
            Self::LaggedCumulativeAverage(name, lag) => {
                Term::LaggedCumulativeAverage(data.time_varying(name)?, *lag)
            }
            Self::Product(a, b) => Term::product(a.resolve(data)?, b.resolve(data)?),
            Self::Is(a, value) => Term::is(a.resolve(data)?, *value),
        })
    }
}

fn resolve_terms(terms: &[ModelTerm], data: &GFormulaData<'_, '_>) -> Result<Vec<Term>> {
    terms.iter().map(|t| t.resolve(data)).collect()
}

/// A comparison of a value with a constant.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Compare {
    /// Equal to the constant.
    Equals(f64),
    /// Above the constant.
    Above(f64),
    /// At least the constant.
    AtLeast(f64),
    /// Below the constant.
    Below(f64),
    /// At most the constant.
    AtMost(f64),
}

impl Compare {
    #[expect(
        clippy::float_cmp,
        reason = "a class or a coded value is compared exactly"
    )]
    fn holds(self, x: f64) -> bool {
        match self {
            Self::Equals(c) => x == c,
            Self::Above(c) => x > c,
            Self::AtLeast(c) => x >= c,
            Self::Below(c) => x < c,
            Self::AtMost(c) => x <= c,
        }
    }
}

/// Where a covariate's model applies, as gfoRmula's `restrictions`.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Applies {
    /// A binary covariate that stays 1 once it is 1: modelled while its value
    /// at the previous period is 0, carried forward otherwise.
    Absorbing,
    /// Modelled where the time-varying variable `variable`, `lag` periods
    /// earlier (`lag` 0 is the current period, of a variable before this one
    /// in the list of models), meets `test`; elsewhere the covariate takes
    /// `otherwise`.
    Where {
        /// The time-varying variable the condition reads.
        variable: String,
        /// How many periods earlier, 0 for the current one.
        lag: u32,
        /// The comparison the value meets where the model applies.
        test: Compare,
        /// The value where the model does not apply.
        otherwise: Otherwise,
    },
}

/// A time-varying covariate and its model.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CovariateModel {
    /// The column of the covariate. The models, in the order of the list,
    /// are the order in which the variables are simulated within a period.
    pub name: String,
    /// Binary, normal or categorical.
    pub kind: CovariateKind,
    /// The terms of the linear predictor.
    pub terms: Vec<ModelTerm>,
    /// Where the model applies; everywhere when `None`.
    pub restriction: Option<Applies>,
}

impl CovariateModel {
    /// The model of the covariate `name` of the given kind and terms.
    #[must_use]
    pub fn new(name: impl Into<String>, kind: CovariateKind, terms: Vec<ModelTerm>) -> Self {
        Self {
            name: name.into(),
            kind,
            terms,
            restriction: None,
        }
    }

    /// The model restricted to where `applies` holds.
    #[must_use]
    pub fn restricted(mut self, applies: Applies) -> Self {
        self.restriction = Some(applies);
        self
    }

    fn resolve(&self, position: usize, data: &GFormulaData<'_, '_>) -> Result<Covariate> {
        let restriction = match &self.restriction {
            None => None,
            Some(Applies::Absorbing) => Some(Restriction::Absorbing),
            Some(Applies::Where {
                variable,
                lag,
                test,
                otherwise,
            }) => {
                let v = data.time_varying(variable)?;
                if *lag == 0 && v >= position {
                    return Err(Error::Term {
                        model: crate::error::Model::Variable(position),
                        variable: Some(v),
                        rule: "a restriction reads the current period only of variables before this one",
                    });
                }
                let (lag, test) = (*lag, *test);
                Some(Restriction::When {
                    applies: Box::new(move |h: &History<'_>| {
                        let value = if lag == 0 {
                            h.current(v)
                        } else {
                            h.lag(v, lag)
                        };
                        value.is_some_and(|x| test.holds(x))
                    }),
                    otherwise: *otherwise,
                })
            }
        };
        Ok(Covariate {
            kind: self.kind,
            terms: resolve_terms(&self.terms, data)?,
            restriction,
        })
    }
}

/// The competing event of a survival outcome.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CompetingModel {
    /// The column that is true when the competing event happened in the
    /// row's period.
    pub event: String,
    /// The terms of its logistic model.
    pub terms: Vec<ModelTerm>,
}

impl CompetingModel {
    /// The competing event in the column `event`.
    #[must_use]
    pub fn new(event: impl Into<String>, terms: Vec<ModelTerm>) -> Self {
        Self {
            event: event.into(),
            terms,
        }
    }
}

/// Censoring of a survival outcome, observed as a row of its own.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CensoringModel {
    /// The column that is true when the person is censored in the row's
    /// period, before the outcome of the period.
    pub censored: String,
    /// The terms of its logistic model.
    pub terms: Vec<ModelTerm>,
    /// Where the weights of the observed risk are cut.
    pub cutoff: WeightCutoff,
}

impl CensoringModel {
    /// Censoring in the column `censored`, with the weights not cut.
    #[must_use]
    pub fn new(censored: impl Into<String>, terms: Vec<ModelTerm>) -> Self {
        Self {
            censored: censored.into(),
            terms,
            cutoff: WeightCutoff::None,
        }
    }

    /// The weights cut at `cutoff`.
    #[must_use]
    pub fn cutoff(mut self, cutoff: WeightCutoff) -> Self {
        self.cutoff = cutoff;
        self
    }
}

/// The outcome and its model.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum GFormulaOutcome {
    /// An event in discrete time: the risk by each period.
    Survival {
        /// The column that is true when the event happened in the row's
        /// period.
        event: String,
        /// The terms of the logistic model of the event.
        terms: Vec<ModelTerm>,
        /// A competing event, which ends follow-up without the event.
        competing: Option<CompetingModel>,
        /// Censoring, for the observed risk weighted by the inverse
        /// probability of remaining uncensored.
        censoring: Option<CensoringModel>,
    },
    /// A binary outcome measured at the last period: its probability. A null
    /// is a missing outcome.
    BinaryEnd {
        /// The column of the outcome.
        value: String,
        /// The terms of its logistic model.
        terms: Vec<ModelTerm>,
    },
    /// A continuous outcome measured at the last period: its mean. A null is
    /// a missing outcome.
    ContinuousEnd {
        /// The column of the outcome.
        value: String,
        /// The terms of its linear model.
        terms: Vec<ModelTerm>,
    },
}

impl GFormulaOutcome {
    /// An event in the column `event`, with no competing event or
    /// censoring.
    #[must_use]
    pub fn survival(event: impl Into<String>, terms: Vec<ModelTerm>) -> Self {
        Self::Survival {
            event: event.into(),
            terms,
            competing: None,
            censoring: None,
        }
    }

    /// A binary outcome at the end of follow-up.
    #[must_use]
    pub fn binary_end(value: impl Into<String>, terms: Vec<ModelTerm>) -> Self {
        Self::BinaryEnd {
            value: value.into(),
            terms,
        }
    }

    /// A continuous outcome at the end of follow-up.
    #[must_use]
    pub fn continuous_end(value: impl Into<String>, terms: Vec<ModelTerm>) -> Self {
        Self::ContinuousEnd {
            value: value.into(),
            terms,
        }
    }

    /// The survival outcome with this competing event; other outcomes are
    /// unchanged.
    #[must_use]
    pub fn competing(mut self, model: CompetingModel) -> Self {
        if let Self::Survival { competing, .. } = &mut self {
            *competing = Some(model);
        }
        self
    }

    /// The survival outcome with this censoring; other outcomes are
    /// unchanged.
    #[must_use]
    pub fn censoring(mut self, model: CensoringModel) -> Self {
        if let Self::Survival { censoring, .. } = &mut self {
            *censoring = Some(model);
        }
        self
    }
}

/// How a rule sets its variable.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum RegimeAction {
    /// The same value at every period.
    Set(f64),
    /// The value at each period, at least as many as there are periods.
    Schedule(Vec<f64>),
    /// The natural value cut to `[lower, upper]`.
    Threshold {
        /// The smallest value allowed.
        lower: f64,
        /// The largest value allowed.
        upper: f64,
    },
    /// A dynamic strategy, as gfoRmula's `dynamic` interventions: where the
    /// time-varying variable `variable`, `lag` periods earlier, meets
    /// `test`, the variable takes `then`; elsewhere it takes `otherwise`.
    /// `lag` 0 reads the current period, of a variable before this one in
    /// the list of models; a value not yet simulated does not meet the
    /// test.
    ///
    /// Treatment from the first flare on, kept once started:
    ///
    /// ```
    /// use epistat_causal::gformula::{Compare, Regime, RegimeAction, RegimeValue};
    ///
    /// let first_flare = Regime::new().with(
    ///     "drug",
    ///     RegimeAction::Dynamic {
    ///         variable: "flare".into(),
    ///         lag: 0,
    ///         test: Compare::Above(0.5),
    ///         then: RegimeValue::Value(1.0),
    ///         otherwise: RegimeValue::CarryForward,
    ///     },
    /// );
    /// assert_eq!(first_flare.rules.len(), 1);
    /// ```
    Dynamic {
        /// The time-varying variable the condition reads.
        variable: String,
        /// How many periods earlier, 0 for the current one.
        lag: u32,
        /// The comparison the value meets where `then` applies.
        test: Compare,
        /// The value where the test is met.
        then: RegimeValue,
        /// The value elsewhere.
        otherwise: RegimeValue,
    },
}

/// The value a dynamic rule of [`RegimeAction::Dynamic`] gives its
/// variable.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum RegimeValue {
    /// A fixed value.
    Value(f64),
    /// The value the variable takes without the rule: its model's draw, or
    /// at period 0 the observed value.
    Natural,
    /// The variable's own value at the previous period under the strategy.
    /// Before period 0 it is 0, or with `baseline_lags` the natural value
    /// at period 0, as lags read.
    CarryForward,
}

impl RegimeValue {
    /// The value at history `h` for variable `v`, whose natural value is
    /// `natural`.
    fn at(self, h: &History<'_>, v: usize, natural: f64) -> f64 {
        match self {
            Self::Value(c) => c,
            Self::Natural => natural,
            Self::CarryForward => h.lag(v, 1).unwrap_or(natural),
        }
    }
}

/// How one time-varying variable is set under a strategy.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RegimeRule {
    /// The time-varying variable.
    pub variable: String,
    /// How it is set.
    pub action: RegimeAction,
    /// The periods the rule applies at, from 0; every period when `None`.
    pub periods: Option<Vec<u32>>,
}

/// A strategy: rules for one or more variables, at most one per variable.
#[derive(Debug, Clone, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Regime {
    /// The rules.
    pub rules: Vec<RegimeRule>,
}

impl Regime {
    /// A strategy with no rules, the natural course.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The strategy that sets `variable` to `value` at every period.
    #[must_use]
    pub fn set(variable: impl Into<String>, value: f64) -> Self {
        Self::new().with(variable, RegimeAction::Set(value))
    }

    /// This strategy with a rule that applies `action` to `variable` at
    /// every period.
    #[must_use]
    pub fn with(mut self, variable: impl Into<String>, action: RegimeAction) -> Self {
        self.rules.push(RegimeRule {
            variable: variable.into(),
            action,
            periods: None,
        });
        self
    }

    /// This strategy with a rule that applies `action` to `variable` at the
    /// given periods only.
    #[must_use]
    pub fn with_at(
        mut self,
        variable: impl Into<String>,
        action: RegimeAction,
        periods: impl IntoIterator<Item = u32>,
    ) -> Self {
        self.rules.push(RegimeRule {
            variable: variable.into(),
            action,
            periods: Some(periods.into_iter().collect()),
        });
        self
    }

    fn resolve(&self, data: &GFormulaData<'_, '_>) -> Result<Intervention> {
        let rules = self
            .rules
            .iter()
            .map(|rule| {
                let own = data.time_varying(&rule.variable)?;
                Ok(Rule {
                    variable: own,
                    action: match &rule.action {
                        RegimeAction::Set(v) => Action::Set(*v),
                        RegimeAction::Schedule(v) => Action::Schedule(v.clone()),
                        RegimeAction::Threshold { lower, upper } => Action::Threshold {
                            lower: *lower,
                            upper: *upper,
                        },
                        RegimeAction::Dynamic {
                            variable,
                            lag,
                            test,
                            then,
                            otherwise,
                        } => dynamic(data, own, variable, *lag, *test, *then, *otherwise)?,
                    },
                    periods: rule.periods.clone(),
                })
            })
            .collect::<Result<_>>()?;
        Ok(Intervention { rules })
    }
}

/// The engine action of a dynamic rule that sets variable `own`.
fn dynamic(
    data: &GFormulaData<'_, '_>,
    own: usize,
    variable: &str,
    lag: u32,
    test: Compare,
    then: RegimeValue,
    otherwise: RegimeValue,
) -> Result<Action> {
    let v = data.time_varying(variable)?;
    if lag == 0 && v >= own {
        return Err(Error::invalid(
            "regimes",
            "a dynamic rule reads the current period only of variables before the one it sets",
        ));
    }
    let finite = |value: RegimeValue| !matches!(value, RegimeValue::Value(c) if !c.is_finite());
    if !finite(then) || !finite(otherwise) {
        return Err(Error::invalid(
            "regimes",
            "a dynamic rule's value is not finite",
        ));
    }
    Ok(Action::Dynamic(Box::new(
        move |h: &History<'_>, natural: f64| {
            let value = if lag == 0 {
                h.current(v)
            } else {
                h.lag(v, lag)
            };
            let chosen = if value.is_some_and(|x| test.holds(x)) {
                then
            } else {
                otherwise
            };
            chosen.at(h, own, natural)
        },
    )))
}

epistat_core::spec! {
    /// The parametric g-formula for time-varying treatments and confounders
    /// on a person-period table, as `gfoRmula::gformula`: the person, the
    /// period and the variables by name, a model for each time-varying
    /// covariate and for the outcome, and the strategies to simulate.
    ///
    /// The table has a row per person and period, each person's rows
    /// together and at the periods 0, 1, 2, and so on. The covariate models
    /// are in the order the variables are simulated within a period,
    /// confounders before the treatments they affect. Each strategy is
    /// simulated from the same draws as the natural course, and the result
    /// holds the risk or mean of each with its ratio and difference to the
    /// comparison strategy.
    ///
    /// ```
    /// use epistat_causal::gformula::{
    ///     CovariateKind, CovariateModel, GFormula, GFormulaOutcome, ModelTerm, Regime,
    /// };
    /// use epistat_core::{Seed, Table};
    ///
    /// let (persons, periods) = (200, 3);
    /// let n = persons * periods;
    /// let id: Vec<u32> = (0..n).map(|r| (r / periods) as u32).collect();
    /// let t: Vec<i64> = (0..n).map(|r| (r % periods) as i64).collect();
    /// let l: Vec<f64> = (0..n).map(|r| ((r * 7) % 11) as f64 / 10.0).collect();
    /// let a: Vec<f64> = (0..n).map(|r| f64::from(u8::from((r * 13) % 10 < 4))).collect();
    /// let y: Vec<bool> = (0..n)
    ///     .map(|r| r % periods == periods - 1 && (r * 17) % 5 < 2)
    ///     .collect();
    /// let table = Table::builder()
    ///     .col("id", &id).col("t", &t).col("l", &l).col("a", &a).col("y", &y)
    ///     .build()?;
    /// let fit = GFormula::new(
    ///     "id",
    ///     "t",
    ///     [
    ///         CovariateModel::new(
    ///             "l",
    ///             CovariateKind::Normal,
    ///             vec![ModelTerm::Intercept, ModelTerm::lag("l", 1)],
    ///         ),
    ///         CovariateModel::new(
    ///             "a",
    ///             CovariateKind::Binary,
    ///             vec![ModelTerm::Intercept, ModelTerm::current("l")],
    ///         ),
    ///     ],
    ///     GFormulaOutcome::survival(
    ///         "y",
    ///         vec![ModelTerm::Intercept, ModelTerm::current("l"), ModelTerm::current("a")],
    ///     ),
    ///     Seed(1),
    /// )
    /// .regimes([Regime::set("a", 1.0)])
    /// .fit(&table)?;
    /// assert_eq!(fit.strategies().len(), 2);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct GFormula {
        required {
            /// The column of the person.
            id / get_id: String as into, r "id";
            /// The column of the period: an integer column, or whole numbers.
            period / get_period: String as into, r "time_name";
            /// The models of the time-varying covariates, treatments among
            /// them, in the order they are simulated within a period.
            covariate_models / get_covariate_models: Vec<CovariateModel> as list, r "covtypes";
            /// The outcome and its model.
            outcome_type / get_outcome_type: GFormulaOutcome, r "outcome_type";
            /// The root seed of the simulation.
            seed / get_seed: Seed, r "seed";
        }
        optional {
            /// The baseline variables, which do not change within a person.
            baseline / get_baseline: Vec<String> as list = Vec::new(), r "basecovs";
            /// The strategies to simulate besides the natural course.
            regimes / get_regimes: Vec<Regime> as list = Vec::new(), r "intvars";
            /// The strategy that ratios and differences are taken against:
            /// the natural course by default.
            comparison / get_comparison: Comparison = Comparison::NaturalCourse, r "ref_int";
            /// The level of the bootstrap limits.
            level / get_level: Level = Level::P95, r "conf.level";
            /// How the bootstrap limits are formed.
            interval / get_interval: IntervalMethod = IntervalMethod::Percentile, r "int_method";
            /// Whether lags before the first period take the value at the
            /// first period; 0 when false.
            baseline_lags / get_baseline_lags: bool = false, r "baselags";
            /// Whether simulated normal covariates are cut to the range
            /// observed in the data.
            truncate / get_truncate: bool = true, r "sim_trunc";
            /// Whether the simulated courses of the point estimate are
            /// returned: one row per simulated person and period for each
            /// strategy.
            keep_simulated / get_keep_simulated: bool = false, r "sim_data";
            /// What the covariate, competing-event, censoring and outcome
            /// models accept of a fit they flag: non-convergence and
            /// separation are refused unless accepted here.
            nuisance_policy / get_nuisance_policy: FitPolicy = FitPolicy::strict(), r _;
            /// What a null in the person, period, baseline or covariate
            /// columns does: refused by default, or with
            /// [`Missing::DropRows`] its row left out and counted in the
            /// diagnostics. A null in an outcome column is a missing
            /// outcome either way.
            missing / get_missing: Missing = Missing::Error, r _;
        }
        maybe {
            /// The number of persons simulated, drawn with replacement from
            /// the observed persons; each person once when unset.
            simulated / get_simulated: usize, r "nsimul";
            /// The number of periods simulated; the number observed when
            /// unset.
            periods / get_periods: usize, r "time_points";
            /// The bootstrap replicates and their root seed; none when unset.
            bootstrap / get_bootstrap: Bootstrap, r "nsamples";
        }
    }
}

impl Estimator for GFormula {
    type Fit = GFormulaFit;
    type Error = Error;

    fn fit(
        &self,
        data: &Table<'_>,
    ) -> core::result::Result<GFormulaFit, FitError<GFormulaFit, Error>> {
        Self::fit(self, data)
    }

    fn fit_resampled(
        &self,
        _data: &Table<'_>,
        _counts: &[u32],
    ) -> core::result::Result<GFormulaFit, FitError<GFormulaFit, Error>> {
        Err(FitError::Failed(Error::Unsupported {
            what: "refitting the g-formula on a resample: the bootstrap setter resamples persons",
        }))
    }
}

impl GFormula {
    /// Fits the models to `data`, simulates the natural course and each
    /// regime, and gives the risks or means with their ratios and
    /// differences, Monte Carlo errors and, with a bootstrap, limits.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with [`Error::Input`] for a column missing or
    /// of a kind its role cannot read, a period that is not a whole number
    /// and rows not together by person and in increasing period;
    /// [`Error::Invalid`] for a name that is not one of the covariates or
    /// baseline variables; and the errors of the simulation, which
    /// [`engine::gformula`](crate::engine::gformula) lists.
    pub fn fit(
        &self,
        data: &Table<'_>,
    ) -> core::result::Result<GFormulaFit, FitError<GFormulaFit, Error>> {
        Ok(self.run(data)?)
    }

    fn run(&self, input: &Table<'_>) -> Result<GFormulaFit> {
        let baseline: Vec<&str> = self.baseline.iter().map(String::as_str).collect();
        let names: Vec<&str> = self
            .covariate_models
            .iter()
            .map(|c| c.name.as_str())
            .collect();
        let mut read: Vec<&str> = vec![self.id.as_str(), self.period.as_str()];
        read.extend(&baseline);
        read.extend(&names);
        let kept = Kept::of(input, &read, self.missing, None)?;
        let table = kept.table(input);
        let data = GFormulaData::read(table, &self.id, &self.period, &baseline, &names)?;
        let covariates = self
            .covariate_models
            .iter()
            .enumerate()
            .map(|(i, c)| c.resolve(i, &data))
            .collect::<Result<Vec<_>>>()?;
        let interventions = self
            .regimes
            .iter()
            .map(|r| r.resolve(&data))
            .collect::<Result<Vec<_>>>()?;
        let options = GFormulaOptions {
            simulated: self.simulated,
            periods: self.periods,
            bootstrap: self.bootstrap,
            seed: self.seed,
            level: self.level,
            interval: self.interval,
            comparison: self.comparison,
            baseline_lags: self.baseline_lags,
            truncate: self.truncate,
            keep_simulated: self.keep_simulated,
            nuisance_policy: self.nuisance_policy,
        };
        // The columns the outcome reads, held for the length of the call.
        let (event, competing, censored, values) = self.outcome_columns(&data)?;
        let outcome = match &self.outcome_type {
            GFormulaOutcome::Survival {
                terms,
                competing: competing_model,
                censoring: censoring_model,
                ..
            } => Outcome::Survival {
                event: event.as_deref().unwrap_or(&[]),
                terms: resolve_terms(terms, &data)?,
                competing: match (competing_model, competing.as_deref()) {
                    (Some(model), Some(event)) => Some(Competing {
                        event,
                        terms: resolve_terms(&model.terms, &data)?,
                    }),
                    _ => None,
                },
                censoring: match (censoring_model, censored.as_deref()) {
                    (Some(model), Some(censored)) => Some(Censoring {
                        censored,
                        terms: resolve_terms(&model.terms, &data)?,
                        cutoff: model.cutoff,
                    }),
                    _ => None,
                },
            },
            GFormulaOutcome::BinaryEnd { terms, .. } => Outcome::BinaryEnd {
                value: values.as_deref().unwrap_or(&[]),
                terms: resolve_terms(terms, &data)?,
            },
            GFormulaOutcome::ContinuousEnd { terms, .. } => Outcome::ContinuousEnd {
                value: values.as_deref().unwrap_or(&[]),
                terms: resolve_terms(terms, &data)?,
            },
        };
        let mut fit = data.with_periods(|periods| {
            gformula(periods, &covariates, &outcome, &interventions, &options)
        })?;
        fit.diagnostics = kept.record(fit.diagnostics);
        fit.spec = Some(self.clone());
        Ok(fit)
    }

    /// The event, competing event, censoring and end-of-follow-up outcome
    /// columns the outcome names.
    #[expect(clippy::type_complexity, reason = "four columns, each read or not")]
    fn outcome_columns(
        &self,
        data: &GFormulaData<'_, '_>,
    ) -> Result<(
        Option<Vec<bool>>,
        Option<Vec<bool>>,
        Option<Vec<bool>>,
        Option<Vec<f64>>,
    )> {
        Ok(match &self.outcome_type {
            GFormulaOutcome::Survival {
                event,
                competing,
                censoring,
                ..
            } => (
                Some(data.events(event)?),
                competing
                    .as_ref()
                    .map(|c| data.events(&c.event))
                    .transpose()?,
                censoring
                    .as_ref()
                    .map(|c| data.events(&c.censored))
                    .transpose()?,
                None,
            ),
            GFormulaOutcome::BinaryEnd { value, .. }
            | GFormulaOutcome::ContinuousEnd { value, .. } => {
                (None, None, None, Some(data.values(value)?))
            }
        })
    }
}
