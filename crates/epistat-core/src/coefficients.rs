//! The coefficient table of a fitted model and the summary of the fit.
//!
//! Every regression fit reports the same things: named coefficients with
//! their standard errors, test statistics, p-values and intervals, the
//! covariance they came from, and a few numbers about the fit as a whole.
//! [`Coefficients`] is that table, as R's `summary(fit)$coefficients` and
//! broom's `tidy(fit, conf.int = TRUE)`; [`Glance`] is the one-row summary,
//! as broom's `glance(fit)`. A fit implements [`Tidy`](crate::Tidy) to hand out
//! the table, and [`Fitted`](crate::Fitted) the summary.
//!
//! # Scales
//!
//! The table is built on the scale of the linear predictor: a log hazard
//! ratio for a Cox model, a log odds ratio for a logistic regression. The
//! [`EffectScale`] says which. [`Coefficients::exp`] gives the ratios, with
//! each estimate and interval exponentiated and the standard error kept on
//! the log scale, as [`Scale::Log`] defines it. An
//! identity-scale table has no `exp`, so a difference in means cannot be
//! exponentiated by accident.
//!
//! # Names and terms
//!
//! A coefficient is read by its name: [`Coefficients::estimate`] on the
//! coefficient scale and [`Coefficients::ratio`] exponentiated, each an
//! error that says why when the name is unknown, the coefficient was not
//! estimated or the scale has no ratio. Names follow the design that wrote
//! the columns: `age`, `sex[M]`, `ns(bmi)[2]`, `exposed:sex[M]`. A
//! [`TermGroup`] gathers the coefficients of one term, with a factor's
//! reference level, as the design recorded them.
//!
//! # Variance
//!
//! The standard errors come from one covariance, model-based or robust, as
//! the caller asked through [`VarianceKind`] and the table records.
//!
//! ```
//! use epistat_core::{
//!     Coefficients, Covariance, EffectScale, Estimate, Interval, Level, Scale, Term,
//!     VarianceKind,
//! };
//!
//! // A Cox fit's log hazard ratio for one covariate, as a fit's crate builds it.
//! let b = -0.673;
//! let se = 0.0893;
//! let z = 1.959_963_984_540_054;
//! let term = Term::new(
//!     "treated",
//!     Some(
//!         Estimate::point(b)
//!             .with_se(Some(se))
//!             .with_interval(Some(Interval::new(Some(b - z * se), Some(b + z * se), Level::P95)))
//!             .with_p_value(Some(4.9e-14)),
//!     ),
//!     Some(b / se),
//! );
//! let table = Coefficients::new(
//!     vec![term],
//!     Covariance::from_values(1, &[se * se])?,
//!     Level::P95,
//!     VarianceKind::ModelBased,
//!     EffectScale::LogHazardRatio,
//! )?;
//! let hr = table.exp().expect("a log scale");
//! let treated = hr.get("treated").and_then(|t| t.estimate).expect("defined");
//! assert_eq!(treated.scale, Scale::Log);
//! assert_eq!(treated.to_string(), "0.510 (95% CI 0.428 to 0.608), p = 4.9e-14");
//! # Ok::<(), epistat_core::InputError>(())
//! ```

use core::fmt;

use epistat_kernels::math;

use crate::check::{self, InputError};
use crate::covariance::Covariance;
use crate::estimate::{Estimate, Interval, Scale};
use crate::format;
use crate::hypothesis::NullDistribution;
use crate::level::Level;
use crate::{Col, Table};

/// Which covariance a table's standard errors come from.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum VarianceKind {
    /// The inverse information of the model, R's `vcov(fit)` for `glm` and
    /// the naive variance of `coxph`.
    ModelBased,
    /// The sandwich, clustered where the fit has clusters, as `coxph`'s
    /// `robust` variance or `sandwich::vcovCL`.
    Robust,
    /// The variance of the estimates over bootstrap, jackknife or placebo
    /// replicates, as `synthdid`'s `vcov`.
    Replicate,
}

impl VarianceKind {
    /// `"model-based"`, `"robust"` or `"replicate"`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ModelBased => "model-based",
            Self::Robust => "robust",
            Self::Replicate => "replicate",
        }
    }
}

impl fmt::Display for VarianceKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// The scale of a model's coefficients, which decides what `exp` of one is.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum EffectScale {
    /// The scale of the outcome itself, as for a linear model; there is no
    /// ratio.
    Identity,
    /// Log hazard ratios, as a Cox model's.
    LogHazardRatio,
    /// Log subdistribution hazard ratios, as a Fine-Gray model's.
    LogSubdistributionHazardRatio,
    /// Log odds ratios, as a logistic regression's.
    LogOddsRatio,
    /// Log risk ratios, as a binomial regression with log link.
    LogRiskRatio,
    /// Log rate ratios, as a Poisson regression's.
    LogRateRatio,
    /// Log ratios of means, as a gamma or log-link Gaussian regression's.
    LogMeanRatio,
    /// Log time ratios, as an accelerated failure time model's.
    LogTimeRatio,
}

impl EffectScale {
    /// Whether the coefficients are logs of ratios, so that
    /// [`Coefficients::exp`] applies.
    #[must_use]
    pub const fn is_log(self) -> bool {
        !matches!(self, Self::Identity)
    }

    /// The short name of `exp` of a coefficient, `None` on the identity
    /// scale: `HR`, `SHR`, `OR`, `RR`, `IRR`, `MR` or `TR`.
    #[must_use]
    pub const fn ratio_label(self) -> Option<&'static str> {
        match self {
            Self::Identity => None,
            Self::LogHazardRatio => Some("HR"),
            Self::LogSubdistributionHazardRatio => Some("SHR"),
            Self::LogOddsRatio => Some("OR"),
            Self::LogRiskRatio => Some("RR"),
            Self::LogRateRatio => Some("IRR"),
            Self::LogMeanRatio => Some("MR"),
            Self::LogTimeRatio => Some("TR"),
        }
    }
}

/// One row of a coefficient table: a name, its estimate and its test
/// statistic.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Term {
    /// The name of the term: the column name the data view was given, or
    /// `x0`, `x1`, ... by position.
    pub name: String,
    /// The coefficient with its standard error, interval and p-value, `None`
    /// for a term the fit could not estimate, such as an aliased column.
    pub estimate: Option<Estimate>,
    /// The Wald statistic `b / se` on the coefficient scale, a z or t value
    /// as the table's [`NullDistribution`] says, `None` where undefined.
    pub statistic: Option<f64>,
    /// The degrees of freedom of this term's own t reference, as the
    /// Barnard-Rubin degrees of freedom of a pooled coefficient or the
    /// Satterthwaite ones of a mixed model; `None` for a term referred to the
    /// table's reference. Set through [`Coefficients::with_term_df`].
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub df: Option<f64>,
}

impl Term {
    /// The term `name` with its estimate and statistic.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        estimate: Option<Estimate>,
        statistic: Option<f64>,
    ) -> Self {
        Self {
            name: name.into(),
            estimate,
            statistic,
            df: None,
        }
    }
}

/// The coefficients of one term of a model: the columns a design wrote for
/// a variable, a spline or an interaction, as R's `assign` attribute groups
/// them.
///
/// A factor coded against a reference level names it, so a table can print
/// the reference row and a joint test can take the term as one.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TermGroup {
    /// The term's label, such as `sex`, `ns(bmi)` or `exposed:sex`.
    pub label: String,
    /// The names of its coefficients, in the order of the design's columns,
    /// such as `sex[M]`.
    pub names: Vec<String>,
    /// The reference level of a factor term coded against one, `None` for
    /// any other term.
    pub reference: Option<String>,
}

impl TermGroup {
    /// The term `label` with the coefficients `names` and the factor's
    /// `reference` level.
    #[must_use]
    pub fn new(label: impl Into<String>, names: Vec<String>, reference: Option<String>) -> Self {
        Self {
            label: label.into(),
            names,
            reference,
        }
    }
}

/// Why a coefficient asked for by name cannot be given.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CoefficientError {
    /// `input.no_column`: the table has no coefficient of this name.
    NoTerm {
        /// The name asked for.
        name: String,
        /// The names the table has, in order.
        names: Vec<String>,
    },
    /// `fit.singular`: the fit gave the coefficient no estimate, as for a
    /// column aliased with others.
    NotEstimated {
        /// The coefficient's name.
        name: String,
    },
    /// `unsupported.option`: a ratio was asked of a table on the identity
    /// scale, which has none.
    NoRatio {
        /// The coefficient's name.
        name: String,
    },
    /// `unsupported.option`: a coefficient was asked of a table whose
    /// estimates are already ratios; the table it came from has them.
    Exponentiated {
        /// The coefficient's name.
        name: String,
    },
}

impl fmt::Display for CoefficientError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoTerm { name, names } => {
                write!(f, "no coefficient is named \"{name}\"; the names are ")?;
                for (at, known) in names.iter().enumerate() {
                    if at > 0 {
                        f.write_str(", ")?;
                    }
                    f.write_str(known)?;
                }
                if names.is_empty() {
                    f.write_str("none")?;
                }
                Ok(())
            }
            Self::NotEstimated { name } => write!(
                f,
                "the fit gave {name} no estimate: the column is aliased with others or could \
                 not be estimated"
            ),
            Self::NoRatio { name } => write!(
                f,
                "{name} is on the identity scale, where a coefficient is a difference and has \
                 no ratio; use estimate"
            ),
            Self::Exponentiated { name } => write!(
                f,
                "{name} is a ratio in this table; ask the table before exp for the coefficient"
            ),
        }
    }
}

impl std::error::Error for CoefficientError {}

impl crate::error::Classify for CoefficientError {
    fn code(&self) -> crate::error::Concept {
        use crate::error::Concept;
        match self {
            Self::NoTerm { .. } => Concept::NoColumn,
            Self::NotEstimated { .. } => Concept::Singular,
            Self::NoRatio { .. } | Self::Exponentiated { .. } => Concept::UnsupportedOption,
        }
    }

    fn origin(&self) -> &'static str {
        "epistat-core"
    }
}

/// `exp` of a coefficient: the estimate and interval exponentiated, the
/// standard error kept on the log scale.
fn exponentiate(e: Estimate) -> Estimate {
    Estimate::new(
        math::exp(e.estimate),
        e.se,
        e.interval.map(|i| {
            Interval::new(i.lower.map(math::exp), i.upper.map(math::exp), i.level)
                .with_coverage(i.coverage)
        }),
        e.p_value,
        Scale::Log,
    )
}

/// A coefficient table: named estimates with standard errors on one
/// covariance, at one level, on one effect scale.
///
/// Built once by the fit's crate and checked when built, so its fields are
/// private and read through methods.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(try_from = "CoefficientsParts", into = "CoefficientsParts")
)]
pub struct Coefficients {
    terms: Vec<Term>,
    covariance: Covariance,
    level: Level,
    variance: VarianceKind,
    effect: EffectScale,
    distribution: NullDistribution,
    df: Option<f64>,
    exponentiated: bool,
    groups: Vec<TermGroup>,
    form: Option<String>,
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct CoefficientsParts {
    terms: Vec<Term>,
    covariance: Covariance,
    level: Level,
    variance: VarianceKind,
    effect: EffectScale,
    distribution: NullDistribution,
    df: Option<f64>,
    exponentiated: bool,
    #[cfg_attr(feature = "serde", serde(default))]
    groups: Vec<TermGroup>,
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    form: Option<String>,
}

impl TryFrom<CoefficientsParts> for Coefficients {
    type Error = InputError;

    fn try_from(parts: CoefficientsParts) -> Result<Self, InputError> {
        if parts.exponentiated && !parts.effect.is_log() {
            return Err(InputError::Domain {
                what: "exponentiated",
                value: 1.0,
                domain: "a table on a log effect scale",
                row: None,
            });
        }
        let scale = if parts.exponentiated {
            Scale::Log
        } else {
            Scale::Identity
        };
        validate(&parts.terms, &parts.covariance, parts.level, scale)?;
        let term_df: Vec<Option<f64>> = parts.terms.iter().map(|term| term.df).collect();
        let table = Self {
            terms: parts.terms,
            covariance: parts.covariance,
            level: parts.level,
            variance: parts.variance,
            effect: parts.effect,
            distribution: NullDistribution::Normal,
            df: None,
            exponentiated: parts.exponentiated,
            groups: Vec::new(),
            form: parts.form,
        };
        let table = if term_df.iter().any(Option::is_some) {
            if parts.distribution != NullDistribution::StudentT || parts.df.is_some() {
                return Err(InputError::Domain {
                    what: "df",
                    value: parts.df.unwrap_or(0.0),
                    domain: "a t reference without a table-wide df beside per-term df",
                    row: None,
                });
            }
            table.with_term_df(term_df)?
        } else {
            table.with_distribution(parts.distribution, parts.df)?
        };
        table.with_groups(parts.groups)
    }
}

/// The checks of [`Coefficients::new`], with the scale every estimate must
/// be on: the identity for coefficients, the log for an exponentiated table.
fn validate(
    terms: &[Term],
    covariance: &Covariance,
    level: Level,
    scale: Scale,
) -> Result<(), InputError> {
    check::same_length("covariance", terms.len(), covariance.dim())?;
    for (row, term) in terms.iter().enumerate() {
        if let Some(first) = terms[..row]
            .iter()
            .position(|earlier| earlier.name == term.name)
        {
            return Err(InputError::DuplicateOf {
                what: "term names",
                row,
                first,
            });
        }
        if let Some(df) = term.df {
            check_term_df(df, row)?;
        }
        let Some(estimate) = term.estimate else {
            continue;
        };
        let refuse = |value: f64, domain: &'static str| {
            Err(InputError::Domain {
                what: "coefficient",
                value,
                domain,
                row: Some(row),
            })
        };
        if !estimate.estimate.is_finite() {
            return refuse(estimate.estimate, "finite numbers");
        }
        if estimate.scale != scale {
            return refuse(
                estimate.estimate,
                "the coefficient scale, Scale::Identity; exp gives the ratios",
            );
        }
        if let Some(interval) = estimate.interval {
            if !interval.level.same_coverage(level) {
                return refuse(
                    interval.level.confidence_value(),
                    "intervals at the table's level",
                );
            }
            if interval.coverage.is_simultaneous() && estimate.p_value.is_some() {
                return refuse(
                    estimate.estimate,
                    "no p-value beside a simultaneous interval",
                );
            }
        }
    }
    Ok(())
}

/// Refuses per-term degrees of freedom that are not finite and above 0.
fn check_term_df(df: f64, row: usize) -> Result<(), InputError> {
    if df.is_finite() && df > 0.0 {
        Ok(())
    } else {
        Err(InputError::Domain {
            what: "df",
            value: df,
            domain: "(0, inf); a term on infinite degrees of freedom has None",
            row: Some(row),
        })
    }
}

impl From<Coefficients> for CoefficientsParts {
    fn from(table: Coefficients) -> Self {
        Self {
            terms: table.terms,
            covariance: table.covariance,
            level: table.level,
            variance: table.variance,
            effect: table.effect,
            distribution: table.distribution,
            df: table.df,
            exponentiated: table.exponentiated,
            groups: table.groups,
            form: table.form,
        }
    }
}

impl Coefficients {
    /// The table of `terms` on the coefficient scale, their `covariance`,
    /// intervals at `level`, standard errors from the `variance` asked for,
    /// on the scale `effect`. The statistics are referred to the standard
    /// normal; [`with_distribution`](Self::with_distribution) sets a t reference.
    ///
    /// # Errors
    ///
    /// [`InputError::Length`] when the covariance's dimension differs from
    /// the number of terms, [`InputError::DuplicateOf`] for a name that an
    /// earlier term has, with both terms' positions, and
    /// [`InputError::Domain`] for a term whose estimate is not finite, is on
    /// the log scale (the table holds coefficients, `exp` gives the ratios),
    /// has an interval at another level than `level`, has a p-value beside
    /// a simultaneous interval, or carries degrees of freedom of its own,
    /// which [`with_term_df`](Self::with_term_df) sets.
    pub fn new(
        terms: Vec<Term>,
        covariance: Covariance,
        level: Level,
        variance: VarianceKind,
        effect: EffectScale,
    ) -> Result<Self, InputError> {
        validate(&terms, &covariance, level, Scale::Identity)?;
        if let Some((row, df)) = terms
            .iter()
            .enumerate()
            .find_map(|(row, term)| term.df.map(|df| (row, df)))
        {
            return Err(InputError::Domain {
                what: "df",
                value: df,
                domain: "terms without degrees of freedom of their own; with_term_df sets them",
                row: Some(row),
            });
        }
        Ok(Self {
            terms,
            covariance,
            level,
            variance,
            effect,
            distribution: NullDistribution::Normal,
            df: None,
            exponentiated: false,
            groups: Vec::new(),
            form: None,
        })
    }

    /// The same table with its statistics referred to `distribution` on `df`
    /// degrees of freedom, as a t reference on the residual degrees of
    /// freedom for a Gaussian or quasi model. Degrees of freedom the terms
    /// carried of their own are dropped.
    ///
    /// # Errors
    ///
    /// [`InputError::Domain`] for a reference other than
    /// [`NullDistribution::Normal`] and [`NullDistribution::StudentT`], for degrees of
    /// freedom with a normal reference, and for a t reference without
    /// degrees of freedom that are finite and above 0.
    pub fn with_distribution(
        mut self,
        distribution: NullDistribution,
        df: Option<f64>,
    ) -> Result<Self, InputError> {
        match (distribution, df) {
            (NullDistribution::Normal, None) => {}
            (NullDistribution::StudentT, Some(df)) => check::positive("df", df)?,
            (NullDistribution::Normal, Some(df)) => {
                return Err(InputError::Domain {
                    what: "df",
                    value: df,
                    domain: "no degrees of freedom with a normal reference",
                    row: None,
                });
            }
            _ => {
                return Err(InputError::Domain {
                    what: "distribution",
                    value: df.unwrap_or(0.0),
                    domain: "the normal or a t distribution",
                    row: None,
                });
            }
        }
        self.distribution = distribution;
        self.df = df;
        for term in &mut self.terms {
            term.df = None;
        }
        Ok(self)
    }

    /// The same table with each term referred to Student's t on degrees of
    /// freedom of its own, `df` in the order of the terms: the Barnard-Rubin
    /// degrees of freedom of coefficients pooled over imputed data sets, or
    /// the Satterthwaite ones of a mixed model. A term whose entry is `None`
    /// is referred to the standard normal, as on infinite degrees of freedom.
    /// With every entry `None` the table is referred to the normal.
    ///
    /// The terms' intervals and p-values are those the fit's crate formed on
    /// these degrees of freedom; the table records them, prints a `df`
    /// column, and gives them in [`rows`](Self::rows) and
    /// [`to_table`](Self::to_table).
    ///
    /// # Errors
    ///
    /// [`InputError::Length`] unless `df` has one entry per term, and
    /// [`InputError::Domain`] for an entry that is not finite and above 0.
    pub fn with_term_df(mut self, df: Vec<Option<f64>>) -> Result<Self, InputError> {
        check::same_length("df", self.terms.len(), df.len())?;
        for (row, value) in df.iter().enumerate() {
            if let Some(value) = *value {
                check_term_df(value, row)?;
            }
        }
        let any = df.iter().any(Option::is_some);
        for (term, value) in self.terms.iter_mut().zip(df) {
            term.df = value;
        }
        self.distribution = if any {
            NullDistribution::StudentT
        } else {
            NullDistribution::Normal
        };
        self.df = None;
        Ok(self)
    }

    /// Whether the terms carry degrees of freedom of their own, set by
    /// [`with_term_df`](Self::with_term_df).
    #[must_use]
    pub fn has_term_df(&self) -> bool {
        self.terms.iter().any(|term| term.df.is_some())
    }

    /// The names `x0`, `x1`, ... of `k` terms, for a fit whose data view was
    /// given no column names.
    #[must_use]
    pub fn positional_names(k: usize) -> Vec<String> {
        (0..k).map(|j| format!("x{j}")).collect()
    }

    /// The table with each estimate and interval exponentiated: hazard
    /// ratios, odds ratios and the like, on [`Scale::Log`], whose standard
    /// errors are those of the logs. `None` for a table on the identity scale
    /// or one already exponentiated. The covariance stays that of the
    /// coefficients.
    #[must_use]
    pub fn exp(&self) -> Option<Self> {
        if !self.effect.is_log() || self.exponentiated {
            return None;
        }
        let terms = self
            .terms
            .iter()
            .map(|term| Term {
                name: term.name.clone(),
                estimate: term.estimate.map(exponentiate),
                statistic: term.statistic,
                df: term.df,
            })
            .collect();
        Some(Self {
            terms,
            exponentiated: true,
            ..self.clone()
        })
    }

    /// The terms in the order of the design's columns.
    #[must_use]
    pub fn terms(&self) -> &[Term] {
        &self.terms
    }

    /// The term named `name`.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&Term> {
        self.terms.iter().find(|term| term.name == name)
    }

    /// The term at position `index`.
    #[must_use]
    pub fn term(&self, index: usize) -> Option<&Term> {
        self.terms.get(index)
    }

    /// The position of the term named `name`.
    #[must_use]
    pub fn position(&self, name: &str) -> Option<usize> {
        self.terms.iter().position(|term| term.name == name)
    }

    /// The names of the terms, in order.
    pub fn names(&self) -> impl ExactSizeIterator<Item = &str> + '_ {
        self.terms.iter().map(|term| term.name.as_str())
    }

    /// The number of terms.
    #[must_use]
    pub fn len(&self) -> usize {
        self.terms.len()
    }

    /// Whether the table has no terms.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.terms.is_empty()
    }

    /// The same table with the terms its design wrote, so that each
    /// coefficient is known by the term it belongs to.
    ///
    /// # Errors
    ///
    /// [`InputError::Domain`] for a group that names a coefficient the
    /// table does not have, [`InputError::DuplicateOf`] for a label used
    /// twice, with both groups' positions, and [`InputError::Duplicate`] for
    /// a coefficient in two groups, with the later group's position.
    pub fn with_groups(mut self, groups: Vec<TermGroup>) -> Result<Self, InputError> {
        let mut seen = vec![false; self.terms.len()];
        for (row, group) in groups.iter().enumerate() {
            if let Some(first) = groups[..row]
                .iter()
                .position(|earlier| earlier.label == group.label)
            {
                return Err(InputError::DuplicateOf {
                    what: "term group labels",
                    row,
                    first,
                });
            }
            for name in &group.names {
                let Some(at) = self.position(name) else {
                    return Err(InputError::Domain {
                        what: "term group",
                        value: f64::from(u32::try_from(row).unwrap_or(u32::MAX)),
                        domain: "groups of the table's own coefficient names",
                        row: Some(row),
                    });
                };
                if seen[at] {
                    return Err(InputError::Duplicate {
                        what: "coefficients in term groups",
                        row,
                    });
                }
                seen[at] = true;
            }
        }
        self.groups = groups;
        Ok(self)
    }

    /// The terms of the design the coefficients came from, empty when the
    /// fit's crate gave none.
    #[must_use]
    pub fn groups(&self) -> &[TermGroup] {
        &self.groups
    }

    /// The term labelled `label`, such as `sex` or `ns(bmi)`.
    #[must_use]
    pub fn group(&self, label: &str) -> Option<&TermGroup> {
        self.groups.iter().find(|group| group.label == label)
    }

    /// The term a coefficient belongs to.
    #[must_use]
    pub fn group_of(&self, name: &str) -> Option<&TermGroup> {
        self.groups
            .iter()
            .find(|group| group.names.iter().any(|known| known == name))
    }

    fn defined(&self, name: &str) -> Result<Estimate, CoefficientError> {
        let term = self.get(name).ok_or_else(|| CoefficientError::NoTerm {
            name: name.to_owned(),
            names: self.names().map(str::to_owned).collect(),
        })?;
        term.estimate.ok_or_else(|| CoefficientError::NotEstimated {
            name: name.to_owned(),
        })
    }

    /// The coefficient named `name` on the coefficient scale: a log hazard
    /// ratio, a log odds ratio, or a difference on the identity scale, with
    /// its standard error, interval and p-value.
    ///
    /// # Errors
    ///
    /// [`CoefficientError::NoTerm`] with the names the table has,
    /// [`CoefficientError::NotEstimated`] for a coefficient the fit could not
    /// estimate, and [`CoefficientError::Exponentiated`] on a table that
    /// [`exp`](Self::exp) made.
    pub fn estimate(&self, name: &str) -> Result<Estimate, CoefficientError> {
        let estimate = self.defined(name)?;
        if self.exponentiated {
            return Err(CoefficientError::Exponentiated {
                name: name.to_owned(),
            });
        }
        Ok(estimate)
    }

    /// The coefficient named `name` exponentiated: a hazard, odds, risk or
    /// rate ratio, with its interval, on [`Scale::Log`], as
    /// [`exp`](Self::exp) gives it.
    ///
    /// # Errors
    ///
    /// [`CoefficientError::NoTerm`] and [`CoefficientError::NotEstimated`]
    /// as [`estimate`](Self::estimate), and [`CoefficientError::NoRatio`] on
    /// the identity scale.
    pub fn ratio(&self, name: &str) -> Result<Estimate, CoefficientError> {
        let estimate = self.defined(name)?;
        if !self.effect.is_log() {
            return Err(CoefficientError::NoRatio {
                name: name.to_owned(),
            });
        }
        Ok(if self.exponentiated {
            estimate
        } else {
            exponentiate(estimate)
        })
    }

    /// The covariance of the coefficients, on the coefficient scale.
    #[must_use]
    pub const fn covariance(&self) -> &Covariance {
        &self.covariance
    }

    /// The covariance of the terms at `positions`, in that order, for a joint
    /// test of them; `None` for a position outside the table.
    #[must_use]
    pub fn sub_covariance(&self, positions: &[usize]) -> Option<Covariance> {
        if positions.iter().any(|&p| p >= self.terms.len()) {
            return None;
        }
        let values = positions
            .iter()
            .flat_map(|&i| positions.iter().map(move |&j| (i, j)))
            .map(|(i, j)| self.covariance.get(i, j))
            .collect();
        Covariance::new(positions.len(), values).ok()
    }

    /// The level of the intervals.
    #[must_use]
    pub const fn level(&self) -> Level {
        self.level
    }

    /// The covariance the standard errors come from.
    #[must_use]
    pub const fn variance(&self) -> VarianceKind {
        self.variance
    }

    /// The same table with the form of its covariance named, such as `HC3`
    /// for a robust covariance, printed after the kind of variance.
    #[must_use]
    pub fn with_variance_form(mut self, form: impl Into<String>) -> Self {
        self.form = Some(form.into());
        self
    }

    /// The form of the covariance, where the table names one.
    #[must_use]
    pub fn variance_form(&self) -> Option<&str> {
        self.form.as_deref()
    }

    /// The scale of the coefficients.
    #[must_use]
    pub const fn effect(&self) -> EffectScale {
        self.effect
    }

    /// The distribution the statistics are referred to.
    #[must_use]
    pub const fn distribution(&self) -> NullDistribution {
        self.distribution
    }

    /// The degrees of freedom of a t reference shared by every term; `None`
    /// for a normal reference and for terms with degrees of freedom of
    /// their own, which [`Term::df`] holds.
    #[must_use]
    pub const fn df(&self) -> Option<f64> {
        self.df
    }

    /// Whether [`exp`](Self::exp) made this table, so its estimates are
    /// ratios.
    #[must_use]
    pub const fn is_exponentiated(&self) -> bool {
        self.exponentiated
    }

    /// The table as broom's tidy rows, one per term.
    #[must_use]
    pub fn rows(&self) -> Vec<TidyRow> {
        self.terms
            .iter()
            .map(|term| {
                let e = term.estimate;
                TidyRow {
                    term: term.name.clone(),
                    estimate: e.map(|e| e.estimate),
                    std_error: e.and_then(|e| e.se),
                    statistic: term.statistic,
                    df: term.df.or(self.df),
                    p_value: e.and_then(|e| e.p_value),
                    conf_low: e.and_then(|e| e.lower()),
                    conf_high: e.and_then(|e| e.upper()),
                }
            })
            .collect()
    }

    /// The table as one long, owned table, the form the bindings export: one
    /// row per term, with the columns `term`, `estimate`, `se`, `statistic`,
    /// `p_value`, `lower` and `upper`, and `df` after `statistic` when the
    /// table has a t reference. An undefined number is a null.
    ///
    /// ```
    /// use epistat_core::{Coefficients, Covariance, EffectScale, Level, Term, VarianceKind};
    ///
    /// let table = Coefficients::new(
    ///     vec![Term::new("aliased", None, None)],
    ///     Covariance::new(1, vec![None])?,
    ///     Level::P95,
    ///     VarianceKind::ModelBased,
    ///     EffectScale::Identity,
    /// )?;
    /// let long = table.to_table();
    /// assert_eq!(
    ///     long.names().collect::<Vec<_>>(),
    ///     ["term", "estimate", "se", "statistic", "p_value", "lower", "upper"]
    /// );
    /// # Ok::<(), epistat_core::InputError>(())
    /// ```
    #[must_use]
    pub fn to_table(&self) -> Table<'static> {
        rows_table(
            None,
            &self.rows(),
            self.distribution == NullDistribution::StudentT,
        )
    }

    /// The long table of [`to_table`](Self::to_table) with no rows, for a
    /// fit that has no coefficient table.
    #[must_use]
    pub fn empty_table() -> Table<'static> {
        rows_table(None, &[], false)
    }

    /// The long tables of several coefficient tables stacked, with a first
    /// column named `by` holding the label of the table each row comes
    /// from: `part` for the two parts of a hurdle or two-part model, `level`
    /// for the outcome levels of a multinomial model. The `df` column is
    /// there when any table has a t reference, null in the rows of the
    /// others.
    ///
    /// # Panics
    ///
    /// When `by` is the name of one of the table's own columns, such as
    /// `term` or `estimate`.
    #[must_use]
    pub fn stacked_table(by: &str, parts: &[(&str, &Self)]) -> Table<'static> {
        let mut labels = Vec::new();
        let mut rows = Vec::new();
        for (label, table) in parts {
            let part = table.rows();
            labels.extend(std::iter::repeat_n((*label).to_owned(), part.len()));
            rows.extend(part);
        }
        let with_df = parts
            .iter()
            .any(|(_, table)| table.distribution == NullDistribution::StudentT);
        rows_table(Some((by, labels)), &rows, with_df)
    }
}

/// The long table of `rows`, with a first column holding the labels of
/// `parts` under its name when given, and a `df` column when `with_df`.
fn rows_table(
    parts: Option<(&str, Vec<String>)>,
    rows: &[TidyRow],
    with_df: bool,
) -> Table<'static> {
    let column = |f: fn(&TidyRow) -> Option<f64>| -> Col<'static, f64> {
        let values: Vec<Option<f64>> = rows.iter().map(f).collect();
        Col::from_options(&values)
    };
    let mut builder = Table::builder();
    if let Some((by, labels)) = parts {
        builder = builder.col(by, labels);
    }
    let mut builder = builder
        .col(
            "term",
            rows.iter().map(|r| r.term.clone()).collect::<Vec<String>>(),
        )
        .col("estimate", column(|r| r.estimate))
        .col("se", column(|r| r.std_error))
        .col("statistic", column(|r| r.statistic));
    if with_df {
        builder = builder.col("df", column(|r| r.df));
    }
    builder
        .col("p_value", column(|r| r.p_value))
        .col("lower", column(|r| r.conf_low))
        .col("upper", column(|r| r.conf_high))
        .build()
        .expect("the columns of a coefficient table have one length and distinct names")
}

/// One row of [`Coefficients::rows`], broom's columns.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TidyRow {
    /// The term's name.
    pub term: String,
    /// The coefficient, or its `exp` in an exponentiated table.
    pub estimate: Option<f64>,
    /// The standard error, of the coefficient on the coefficient scale.
    pub std_error: Option<f64>,
    /// The z or t value.
    pub statistic: Option<f64>,
    /// The degrees of freedom of the term's t reference, its own or the
    /// table's; `None` for a normal reference.
    pub df: Option<f64>,
    /// The p-value.
    pub p_value: Option<f64>,
    /// The lower limit of the interval.
    pub conf_low: Option<f64>,
    /// The upper limit of the interval.
    pub conf_high: Option<f64>,
}

impl fmt::Display for Coefficients {
    /// The table as R's `printCoefmat` prints it, with the interval beside
    /// each row and a line saying the variance and level:
    ///
    /// ```text
    ///          Estimate  Std. Error  z value  Pr(>|z|)    2.5 %   97.5 %
    /// treated   -0.6730     0.08930   -7.536   4.8e-14  -0.8480  -0.4980
    ///
    /// Variance: model-based; 95% pointwise intervals.
    /// ```
    ///
    /// An exponentiated table heads its first column with the ratio, such as
    /// `HR`, and its second `SE (log)`. A table whose terms have degrees of
    /// freedom of their own prints them in a `df` column after the statistic.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let decimals = f.precision();
        let (stat, p) = match self.distribution {
            NullDistribution::StudentT => ("t value", "Pr(>|t|)"),
            _ => ("z value", "Pr(>|z|)"),
        };
        let first = if self.exponentiated {
            self.effect.ratio_label().unwrap_or("exp(coef)")
        } else {
            "Estimate"
        };
        let second = if self.exponentiated {
            "SE (log)"
        } else {
            "Std. Error"
        };
        let lower = format!(
            "{} %",
            format::Trimmed(self.level.lower_probability() * 100.0, 12)
        );
        let upper = format!(
            "{} %",
            format::Trimmed(self.level.upper_probability() * 100.0, 12)
        );
        let per_term = self.has_term_df();
        let mut header = vec![first, second, stat];
        if per_term {
            header.push("df");
        }
        header.extend([p, lower.as_str(), upper.as_str()]);
        let rows: Vec<(String, Vec<String>)> = self
            .rows()
            .into_iter()
            .map(|row| {
                let cell = |value| format::optional(value, 4, decimals);
                let mut cells = vec![cell(row.estimate), cell(row.std_error), cell(row.statistic)];
                if per_term {
                    cells.push(match (row.df, row.statistic) {
                        (Some(df), _) => format::Trimmed(df, 4).to_string(),
                        (None, Some(_)) => "Inf".to_owned(),
                        (None, None) => "NA".to_owned(),
                    });
                }
                cells.extend([
                    format::p_value(row.p_value),
                    cell(row.conf_low),
                    cell(row.conf_high),
                ]);
                (row.term, cells)
            })
            .collect();
        format::table(f, &header, &rows)?;
        let coverage = self
            .terms
            .iter()
            .filter_map(|t| t.estimate?.interval)
            .any(|i| i.coverage.is_simultaneous());
        let coverage = if coverage {
            "simultaneous"
        } else {
            "pointwise"
        };
        write!(f, "\n\nVariance: {}", self.variance)?;
        if let Some(form) = &self.form {
            write!(f, " ({form})")?;
        }
        write!(f, "; {} {coverage} intervals", self.level)?;
        if let (NullDistribution::StudentT, Some(df)) = (self.distribution, self.df) {
            write!(f, "; t on {} df", format::Trimmed(df, 6))?;
        } else if per_term {
            f.write_str("; t on each term's df")?;
        }
        f.write_str(".")
    }
}

/// The one-row summary of a fit, as broom's `glance`.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Glance {
    /// The rows the data view held.
    pub n: usize,
    /// The rows that entered the fit, after rows with a weight of 0 or an
    /// undefined value were left out.
    pub n_used: usize,
    /// The number of events, for a survival or count model.
    pub n_events: Option<usize>,
    /// The log likelihood, or log partial likelihood, at the estimate.
    pub log_likelihood: Option<f64>,
    /// The log likelihood of the model without covariates.
    pub null_log_likelihood: Option<f64>,
    /// Akaike's information criterion.
    pub aic: Option<f64>,
    /// The Bayesian information criterion.
    pub bic: Option<f64>,
    /// The deviance.
    pub deviance: Option<f64>,
    /// The residual degrees of freedom.
    pub df_residual: Option<f64>,
    /// The iterations the fit took, `None` for a fit in closed form.
    /// Whether they converged is in the fit's
    /// [`Diagnostics`](crate::Diagnostics).
    pub iterations: Option<usize>,
}

impl Glance {
    /// The summary of a fit on `n` rows, `n_used` of them used; every other
    /// number undefined until set.
    #[must_use]
    pub const fn new(n: usize, n_used: usize) -> Self {
        Self {
            n,
            n_used,
            n_events: None,
            log_likelihood: None,
            null_log_likelihood: None,
            aic: None,
            bic: None,
            deviance: None,
            df_residual: None,
            iterations: None,
        }
    }

    /// The same summary with `n_events` events.
    #[must_use]
    pub const fn with_events(mut self, n_events: Option<usize>) -> Self {
        self.n_events = n_events;
        self
    }

    /// The same summary with the log likelihoods of the fit and of the null
    /// model.
    #[must_use]
    pub const fn with_log_likelihood(mut self, fit: Option<f64>, null: Option<f64>) -> Self {
        self.log_likelihood = fit;
        self.null_log_likelihood = null;
        self
    }

    /// The same summary with the information criteria.
    #[must_use]
    pub const fn with_information(mut self, aic: Option<f64>, bic: Option<f64>) -> Self {
        self.aic = aic;
        self.bic = bic;
        self
    }

    /// The same summary with the deviance and residual degrees of freedom.
    #[must_use]
    pub const fn with_deviance(mut self, deviance: Option<f64>, df_residual: Option<f64>) -> Self {
        self.deviance = deviance;
        self.df_residual = df_residual;
        self
    }

    /// The same summary with the number of iterations.
    #[must_use]
    pub const fn with_iterations(mut self, iterations: Option<usize>) -> Self {
        self.iterations = iterations;
        self
    }
}

impl fmt::Display for Glance {
    /// `n = 100 (98 used), 40 events; log-likelihood -123.4 (null -130.2);
    /// AIC 250.8; 5 iterations`, leaving out what is undefined.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "n = {}", self.n)?;
        if self.n_used != self.n {
            write!(f, " ({} used)", self.n_used)?;
        }
        if let Some(events) = self.n_events {
            write!(f, ", {events} events")?;
        }
        let number = |x| format::Significant(x, 5);
        if let Some(ll) = self.log_likelihood {
            write!(f, "; log-likelihood {}", number(ll))?;
            if let Some(null) = self.null_log_likelihood {
                write!(f, " (null {})", number(null))?;
            }
        }
        if let Some(aic) = self.aic {
            write!(f, "; AIC {}", number(aic))?;
        }
        if let Some(bic) = self.bic {
            write!(f, "; BIC {}", number(bic))?;
        }
        if let Some(deviance) = self.deviance {
            write!(f, "; deviance {}", number(deviance))?;
            if let Some(df) = self.df_residual {
                write!(f, " on {} df", format::Trimmed(df, 6))?;
            }
        }
        if let Some(iterations) = self.iterations {
            let noun = if iterations == 1 {
                "iteration"
            } else {
                "iterations"
            };
            write!(f, "; {iterations} {noun}")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Classify, Concept};

    const Z: f64 = 1.959_963_984_540_054;

    fn wald(b: f64, se: f64, p: f64) -> (Option<Estimate>, Option<f64>) {
        let interval = Interval::new(Some(b - Z * se), Some(b + Z * se), Level::P95);
        (
            Some(
                Estimate::point(b)
                    .with_se(Some(se))
                    .with_interval(Some(interval))
                    .with_p_value(Some(p)),
            ),
            Some(b / se),
        )
    }

    fn table() -> Coefficients {
        let (a, za) = wald(-0.673, 0.0893, 4.8e-14);
        let (b, zb) = wald(0.02, 0.01, 0.0455);
        Coefficients::new(
            vec![
                Term::new("treated", a, za),
                Term::new("age", b, zb),
                Term::new("aliased", None, None),
            ],
            Covariance::new(
                3,
                vec![
                    Some(0.0893 * 0.0893),
                    Some(0.0001),
                    None,
                    Some(0.0001),
                    Some(0.0001),
                    None,
                    None,
                    None,
                    None,
                ],
            )
            .unwrap(),
            Level::P95,
            VarianceKind::Robust,
            EffectScale::LogHazardRatio,
        )
        .unwrap()
    }

    #[test]
    fn a_table_reads_by_name_and_position() {
        let t = table();
        assert_eq!(t.len(), 3);
        assert!(!t.is_empty());
        assert_eq!(t.names().collect::<Vec<_>>(), ["treated", "age", "aliased"]);
        assert_eq!(t.position("age"), Some(1));
        assert_eq!(
            t.get("age").and_then(|t| t.estimate).map(|e| e.estimate),
            Some(0.02)
        );
        assert_eq!(t.term(2).map(|t| t.estimate), Some(None));
        assert_eq!(t.get("missing"), None);
        assert_eq!(t.variance(), VarianceKind::Robust);
        assert_eq!(t.effect(), EffectScale::LogHazardRatio);
        assert_eq!(t.distribution(), NullDistribution::Normal);
        assert_eq!(t.level(), Level::P95);
        assert_eq!(t.df(), None);
        assert!(!t.is_exponentiated());
        let joint = t.sub_covariance(&[1, 0]).unwrap();
        assert_eq!(joint.get(0, 0), Some(0.0001));
        assert_eq!(joint.get(1, 1), Some(0.0893 * 0.0893));
        assert_eq!(t.sub_covariance(&[3]), None);
        assert_eq!(Coefficients::positional_names(3), ["x0", "x1", "x2"]);
    }

    #[test]
    fn exp_gives_ratios_with_the_log_standard_error() {
        let t = table();
        let hr = t.exp().unwrap();
        assert!(hr.is_exponentiated());
        assert_eq!(hr.exp(), None);
        let treated = hr.get("treated").unwrap().estimate.unwrap();
        assert_eq!(treated.estimate.to_bits(), math::exp(-0.673_f64).to_bits());
        assert_eq!(treated.se, Some(0.0893));
        assert_eq!(treated.se_log(), Some(0.0893));
        assert_eq!(
            treated.lower().map(f64::to_bits),
            Some(math::exp(-0.673 - Z * 0.0893_f64).to_bits())
        );
        assert_eq!(treated.scale, Scale::Log);
        assert_eq!(hr.covariance(), t.covariance());
        let identity = Coefficients::new(
            Vec::new(),
            Covariance::new(0, Vec::new()).unwrap(),
            Level::P95,
            VarianceKind::ModelBased,
            EffectScale::Identity,
        )
        .unwrap();
        assert_eq!(identity.exp(), None);
    }

    #[test]
    fn tidy_rows_have_broom_columns() {
        let rows = table().rows();
        assert_eq!(rows[0].term, "treated");
        assert_eq!(rows[0].std_error, Some(0.0893));
        assert_eq!(rows[0].statistic, Some(-0.673 / 0.0893));
        assert_eq!(rows[1].p_value, Some(0.0455));
        assert_eq!(rows[2].estimate, None);
        assert_eq!(rows[2].conf_low, None);
    }

    #[test]
    fn a_table_prints_as_r_prints_one() {
        let text = table().to_string();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(
            lines[0],
            "         Estimate  Std. Error  z value  Pr(>|z|)      2.5 %   97.5 %"
        );
        assert_eq!(
            lines[1],
            "treated   -0.6730     0.08930   -7.536   4.8e-14    -0.8480  -0.4980"
        );
        assert_eq!(
            lines[3],
            "aliased        NA          NA       NA        NA         NA       NA"
        );
        assert_eq!(lines[5], "Variance: robust; 95% pointwise intervals.");
        let hr = table().exp().unwrap().to_string();
        assert!(hr.starts_with("             HR  SE (log)"), "{hr}");
    }

    #[test]
    fn inconsistent_tables_are_refused() {
        let (a, za) = wald(0.1, 0.1, 0.3);
        let cov = |k| Covariance::new(k, vec![Some(1.0); k * k]).unwrap();
        let build = |terms, k| {
            Coefficients::new(
                terms,
                cov(k),
                Level::P95,
                VarianceKind::ModelBased,
                EffectScale::LogOddsRatio,
            )
        };
        assert_eq!(
            build(vec![Term::new("a", a, za)], 2).unwrap_err().code(),
            Concept::Length
        );
        assert_eq!(
            build(vec![Term::new("a", a, za), Term::new("a", a, za)], 2),
            Err(InputError::DuplicateOf {
                what: "term names",
                row: 1,
                first: 0
            })
        );
        let log = a.map(|e| e.with_scale(Scale::Log));
        assert!(build(vec![Term::new("a", log, za)], 1).is_err());
        let other_level =
            a.map(|e| e.with_interval(Some(Interval::new(Some(0.0), Some(0.2), Level::P90))));
        assert!(build(vec![Term::new("a", other_level, za)], 1).is_err());
        let band = a.map(|e| {
            e.with_interval(Some(
                Interval::simultaneous(Some(0.0), Some(0.2), Level::P95, 2.5).unwrap(),
            ))
        });
        assert!(build(vec![Term::new("a", band, za)], 1).is_err());
        let nan = Some(Estimate::point(f64::NAN));
        assert!(build(vec![Term::new("a", nan, None)], 1).is_err());
        let alpha = a.map(|e| {
            e.with_interval(Some(Interval::new(
                Some(0.0),
                Some(0.2),
                Level::alpha(0.05).unwrap(),
            )))
        });
        assert!(build(vec![Term::new("a", alpha, za)], 1).is_ok());
    }

    #[test]
    fn a_t_reference_needs_degrees_of_freedom() {
        let t = table();
        let with_t = t
            .clone()
            .with_distribution(NullDistribution::StudentT, Some(30.0))
            .unwrap();
        assert_eq!(with_t.df(), Some(30.0));
        assert!(with_t.to_string().contains("t value"));
        assert!(with_t.to_string().ends_with("; t on 30 df."));
        assert!(
            t.clone()
                .with_distribution(NullDistribution::StudentT, None)
                .is_err()
        );
        assert!(
            t.clone()
                .with_distribution(NullDistribution::Normal, Some(3.0))
                .is_err()
        );
        assert!(
            t.with_distribution(NullDistribution::ChiSquare, Some(3.0))
                .is_err()
        );
    }

    #[test]
    fn a_glance_prints_what_is_defined() {
        let g = Glance::new(100, 98)
            .with_events(Some(40))
            .with_log_likelihood(Some(-123.4), Some(-130.2))
            .with_information(Some(250.8), None)
            .with_iterations(Some(5));
        assert_eq!(
            g.to_string(),
            "n = 100 (98 used), 40 events; log-likelihood -123.40 (null -130.20); AIC 250.80; 5 iterations"
        );
        let stuck = Glance::new(10, 10)
            .with_deviance(Some(12.5), Some(8.0))
            .with_iterations(Some(1));
        assert_eq!(
            stuck.to_string(),
            "n = 10; deviance 12.500 on 8 df; 1 iteration"
        );
    }

    #[cfg(feature = "serde")]
    #[test]
    fn a_table_round_trips_and_is_validated() {
        let t = table()
            .with_distribution(NullDistribution::StudentT, Some(12.0))
            .unwrap();
        let text = serde_json::to_string(&t).unwrap();
        assert_eq!(serde_json::from_str::<Coefficients>(&text).unwrap(), t);
        let duplicated = text.replace(r#""name":"age""#, r#""name":"treated""#);
        assert!(serde_json::from_str::<Coefficients>(&duplicated).is_err());
        let hr = t.exp().unwrap();
        let exponentiated = serde_json::to_string(&hr).unwrap();
        assert_eq!(
            serde_json::from_str::<Coefficients>(&exponentiated).unwrap(),
            hr
        );
        let mislabelled =
            exponentiated.replace(r#""exponentiated":true"#, r#""exponentiated":false"#);
        assert!(serde_json::from_str::<Coefficients>(&mislabelled).is_err());
        let g = Glance::new(3, 3);
        let back: Glance = serde_json::from_str(&serde_json::to_string(&g).unwrap()).unwrap();
        assert_eq!(back, g);
        let row = &t.rows()[0];
        let back: TidyRow = serde_json::from_str(&serde_json::to_string(row).unwrap()).unwrap();
        assert_eq!(&back, row);
    }
}
