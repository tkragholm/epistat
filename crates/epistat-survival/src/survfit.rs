//! Survival curves for single-event data: the Kaplan-Meier product limit, the
//! Nelson-Aalen and Fleming-Harrington cumulative hazards and the survival
//! curve $\exp(-H)$, with standard errors, confidence limits, quantiles and
//! restricted means, as `survival::survfit` computes them.
//!
//! # Algorithm
//!
//! A group is a level of the column given to [`Survfit::strata`], or all rows
//! when there are no groups. The groups are an argument and not the stratum
//! column of the data, which holds the baseline strata of a regression, so
//! data built for a stratified Cox model cannot silently give curves by its
//! strata. Row $i$ is at risk on $(\text{start} _i, \text{stop} _i]$, with $\text{start} _i$ absent
//! meaning from the beginning of follow-up, and has weight $w_i$ and status 0
//! or 1. At each time $t$ in the group's reporting times, with $Y(t)$ the weight
//! at risk, $d(t)$ the weight of events and $m(t)$ their number, the estimates
//! are
//!
//! $$
//! \begin{aligned}
//! \text{Kaplan-Meier (stype 1):} \quad & S(t) = \prod_{s \le t} \Bigl(1 - \frac{d(s)}{Y(s)}\Bigr), \cr
//! \text{Nelson-Aalen (ctype 1):} \quad & H(t) = \sum_{s \le t} \frac{d(s)}{Y(s)}, \cr
//! \text{Fleming-Harrington (ctype 2):} \quad & H(t) = \sum_{s \le t} \sum_{j=0}^{m(s)-1} \frac{d(s) / m(s)}{Y(s) - j d(s) / m(s)}, \cr
//! \exp(-H) \text{ (stype 2):} \quad & S(t) = \exp(-H(t)).
//! \end{aligned}
//! $$
//!
//! The reporting times are the times at which an event happens or a chain of
//! intervals of one subject ends, so that a subject with several rows, given
//! through the id column, is censored once and not at each row's end. Only rows
//! of positive weight are used. The tie rule of [`TimeFix`] is applied first.
//!
//! `survfit` calls the combinations by the number $2 \cdot \text{stype} + \text{ctype} - 2$. The
//! default, stype 1 with ctype 1, is the Kaplan-Meier curve with the
//! Nelson-Aalen hazard. Stype 2 with ctype 1 is what `survfit` calls
//! `fleming-harrington` and stype 2 with ctype 2 `fh2`. Stype 1 with ctype 2 is
//! a Kaplan-Meier curve with the Fleming-Harrington hazard.
//!
//! # Variance
//!
//! `survfit` chooses between two variances. The default rule, which `robust:
//! None` follows, is the infinitesimal jackknife when there is a cluster
//! column, or a case weight that is not a whole number, or a subject with more
//! than one event row, and the model-based variance otherwise.
//!
//! - Greenwood \[1\] for the product limit,
//!   $\operatorname{Var} \log S(t) = \sum_{s \le t} d / (Y (Y - d))$.
//!   For the hazard $\operatorname{Var} H(t) = \sum_{s \le t} d / Y^2$, and for ctype 2 the sum of
//!   $(d/m) / (Y - j d/m)^2$ over the events. With stype 2 the variance of
//!   $\log S$ is that of $H$. With case weights the weights are used as they are,
//!   so whole-number weights act as counts of identical subjects.
//! - The infinitesimal jackknife, in `jackknife`'s notation: the sum over
//!   clusters of the squared derivative of the curve with respect to the weight
//!   of the cluster. The clusters are the cluster column, else the id column,
//!   else each row. It is computed in a sort and one pass.
//!
//! The standard error reported is that of $S$, which is what
//! `summary.survfit` prints. `survfit` stores that of $\log S$ for the
//! Greenwood variance, and for the jackknife that of $S$.
//!
//! The confidence limits follow `survfit`'s rules at the edges: an undefined
//! limit is `None`, and a zero standard error gives the point estimate itself.
//! With $z$ the normal quantile and $\mathrm{se}$ the standard error of $\log S$,
//! the limits of type `Log` are $S \exp(\mp z \mathrm{se})$, of type `LogLog`
//! $\exp(-\exp(\log(-\log S) \mp z \mathrm{se} / \log S))$, `Plain` $S \mp z \mathrm{se} S$, `Logit` and
//! `Arcsin` the usual transformations \[2\]\[3\]. The lower limit of the Peto and
//! modified variants uses another standard error \[4\]\[5\].
//!
//! # Quantiles and restricted means
//!
//! [`GroupCurve::quantiles`] gives the smallest time at which the curve is at
//! or below $1 - p$, the midpoint of a flat part of the curve that lies exactly
//! at the level, `None` when the curve does not reach it, and the same for the
//! limits \[6\]. [`GroupCurve::rmean`] integrates the curve from its origin to
//! a horizon $\tau$, holding the last value beyond the last time, with the
//! variance $\sum_i A_i^2 d_i / (Y_i (Y_i - d_i))$, where $A_i$ is the area under
//! the curve from the $i$-th time to $\tau$ \[7\]. That variance is Greenwood's
//! whatever variance the curve itself uses, as in `survfit`.
//!
//! # Differences from survfit
//!
//! - Rows of weight 0 are not used, so they appear in no count. `survfit`
//!   counts them in `n.risk` and lists their times.
//! - Under the jackknife variance `survfit` records the scale of its standard
//!   error wrongly when stype and ctype differ. For stype 1 with ctype 2 it
//!   treats the standard error of `S` as that of `log S`, and for stype 2 with
//!   ctype 1 the standard error of `log S` as that of `S`. Its summary standard
//!   error and its limits are wrong in those two cases. The standard errors and
//!   limits here are formed on the right scale, and so differ from `survfit`'s
//!   there. The value `survfit` stores in `std.err` is the right one.
//! - A restricted mean up to a horizon before the first time is computed,
//!   `survfit`'s print method refuses it.
//! - A `robust` setting of `Some(false)` with a cluster column is an error,
//!   where `survfit` warns and ignores the cluster.
//! - The median of `print.survfit` is not computed. It differs from
//!   `quantile` only where the curve ends exactly at one half.
//!
//! # Reading a curve at chosen times
//!
//! [`GroupCurve::at`] and [`SurvfitFit::at`] read the curves at chosen times as
//! `summary.survfit(times = )` does, and [`GroupCurve::with_start`] adds the
//! starting point as `survfit0`. [`CurveIndex`] does the same for any step curve
//! held in slices, such as those of the Aalen-Johansen and multi-state
//! estimators. //!
//!
//! ## Rules
//!
//! These are the rules of `summary.survfit(times = )` and `survfit0`. A step
//! curve has the times $t_1 < \dots < t_m$, and its value at $t_j$ is the value
//! just after the step at $t_j$.
//!
//! - The value at a chosen time $t$ is the value at the last curve time $\le t$.
//!   Before the first time of the curve it is the value of the first row, which
//!   is the starting point when the curve has one.
//! - The number at risk at `t` is the number at risk at the first curve time
//!   $\ge t$, since that is who is still being followed. After the last curve
//!   time nobody is, so it is 0.
//! - Events and censorings are summed over the curve times in $(t_{\text{prev}}, t]$,
//!   where `t_prev` is the previous chosen time, and from the start of the
//!   curve for the first chosen time. This needs strictly increasing times, and
//!   `survfit` does it exactly then. Otherwise the chosen times are lookups
//!   and the counts are those of the one curve time at or before `t`, again the
//!   first row before the first time.
//! - A chosen time after the last curve time is dropped, unless `extend` is
//!   set, in which case the last value is carried forward, no one is at risk
//!   and the counts are sums to the end of the curve.
//! - A curve starts at its origin, the smaller of 0 and the times of the data.
//!   When its first time is not the origin, [`GroupCurve::with_start`] adds a
//!   row there, with survival 1, cumulative hazard 0, standard error 0, limits
//!   1, no events or censorings and the number at risk of the first time.
//!
//! ## Differences from survfit (reading)
//!
//! - `survfit0` takes the origin as the smaller of 0 and the reporting times
//!   of the curves. The origin here also includes the entry times, so that the
//!   starting row is before every interval. The two differ only for negative
//!   entry times.
//! - A group none of whose chosen times is kept gives empty columns. `survfit`
//!   gives an error for a single curve and empty columns for several.
//! - The sums of weights are formed directly over the interval between two
//!   chosen times. `summary.survfit` takes differences of a running sum, which
//!   differ in rounding only. Counts of rows are the same.
//! - Chosen times are checked: a missing value is an error, as in `survfit`.
//!
//! # References
//!
//! 1. Greenwood M. (1926) The natural duration of cancer, Reports on Public
//!    Health and Medical Subjects 33.
//! 2. Klein J. P., Moeschberger M. L. (2003) Survival Analysis, 2nd ed.,
//!    sections 4.2 to 4.3.
//! 3. Borgan Ø., Liestøl K. (1990) A note on confidence intervals and bands for
//!    the survival function based on transformations, Scand J Stat 17: 35-41.
//! 4. Peto R. et al. (1977) Design and analysis of randomized clinical trials
//!    requiring prolonged observation of each patient II, Br J Cancer 35: 1-39.
//! 5. Dorey F. J., Korn E. L. (1987) Effective sample sizes for confidence
//!    intervals for survival probabilities, Stat Med 6: 679-87.
//! 6. Brookmeyer R., Crowley J. (1982) A confidence interval for the median
//!    survival time, Biometrics 38: 29-41.
//! 7. Miller R. G. (1981) Survival Analysis, Wiley, pp. 195-6.
//! 8. Nelson W. (1972) Theory and applications of hazard plotting, Technometrics
//!    14: 945-66. Aalen O. O. (1978) Nonparametric inference for a family of
//!    counting processes, Ann Stat 6: 701-26. Fleming T. R., Harrington D. P.
//!    (1984) Nonparametric estimation of the survival distribution in censored
//!    data, Commun Stat A 13: 2469-86.
//! 9. Therneau T. M., Grambsch P. M. (2000) Modeling Survival Data, Springer.

pub(crate) mod confint;
mod group;
mod jackknife;
mod quantile;
mod rmean;
pub(crate) mod times;

use core::fmt;

use epistat_core::role::Weights;
use epistat_core::{
    CodeOrder, Coded, Curve, CurveRow, Diagnostics, Estimate, Estimator, FitError, Fitted, Glance,
    Horizon, InputError, Interval, Level, Measure, Missing, Point, Table, TimeUnit, Vcov,
};

use crate::bind::{self, Kept, Roles};
use crate::error::{Error, Result};
use crate::surv::{Surv, SurvData};
use crate::timefix::TimeFix;

pub use rmean::RestrictedMean;
pub(crate) use rmean::restricted_mean;
#[allow(unused_imports)]
pub(crate) use times::ReadOptions;
pub use times::{CurveAt, CurveIndex};

/// The estimator of the survival curve, `stype` in `survfit`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum SurvivalType {
    /// The Kaplan-Meier product limit, `stype = 1`.
    #[default]
    KaplanMeier,
    /// $\exp(-H)$ of the cumulative hazard, `stype = 2`.
    ExpCumulativeHazard,
}

/// The estimator of the cumulative hazard, `ctype` in `survfit`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum HazardType {
    /// Nelson-Aalen, `ctype = 1`.
    #[default]
    NelsonAalen,
    /// Fleming-Harrington, which spreads tied events over the risk set,
    /// `ctype = 2`.
    FlemingHarrington,
}

/// The transformation of the confidence limits, `conf.type` in `survfit`. The
/// same type is the one of [`cox::survfit`](crate::cox::survfit).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum ConfType {
    /// Limits on the log scale, $S \exp(\mp z \mathrm{se})$, the upper limit at most 1.
    #[default]
    Log,
    /// Limits on the log-log scale, $\exp(-\exp(\log(-\log S) \mp z \mathrm{se} / \log S))$.
    LogLog,
    /// Limits on the probability scale, $S \mp z \mathrm{se} S$, clipped to the unit
    /// interval.
    Plain,
    /// Limits on the logit scale.
    Logit,
    /// Limits on the arcsine square-root scale.
    Arcsin,
    /// No limits.
    None,
}

/// The standard error of the lower limit, `conf.lower` in `survfit`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum ConfLower {
    /// The curve's own standard error.
    #[default]
    Usual,
    /// Peto's, $\sqrt{(1 - S) / Y}$ on the log scale.
    Peto,
    /// The curve's standard error scaled by $\sqrt{Y_{\text{last}} / Y}$, where $Y_{\text{last}}$
    /// is the weight at risk at the last time with an event.
    Modified,
}

/// Which variance a curve's standard errors come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum SurvfitVariance {
    /// Greenwood's formula and the variances of the hazard estimators.
    Greenwood,
    /// The infinitesimal jackknife over clusters.
    InfinitesimalJackknife,
}

epistat_core::spec! {
    /// Survival curves by Kaplan-Meier, R's `survfit(Surv(time, status) ~
    /// group)`: the outcome, the groups, weights, clusters and ids by column
    /// name, the estimators and the confidence limits.
    ///
    /// [`fit`](Self::fit) reads the roles from a [`Table`] and gives a
    /// [`SurvfitFit`]: one [`Curve`] of survival with a series per group,
    /// read at a time with [`at`](SurvfitFit::at), and each group's median
    /// and quantiles. The event column has one event code, or several with
    /// [`cause`](Self::cause) naming the event; use
    /// [`AalenJohansen`](crate::aalen_johansen::AalenJohansen) for the
    /// incidence of competing events. [`fit_data`](Self::fit_data) is the
    /// engine path on bound data, with every count and the cumulative
    /// hazard.
    ///
    /// ```
    /// use epistat_core::Table;
    /// use epistat_survival::{Surv, Survfit};
    ///
    /// let time = [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
    /// let status = [1, 0, 1, 2, 0, 1, 0, 1];
    /// let arm = ["a", "b", "a", "b", "a", "b", "a", "b"];
    /// let data = Table::builder()
    ///     .col("time", &time)
    ///     .col("status", &status)
    ///     .col("arm", &arm)
    ///     .build()?;
    /// // survfit(Surv(time, status == 1) ~ arm): code 2 censored.
    /// let km = Survfit::new(Surv::right("time", "status"))
    ///     .cause(1)
    ///     .strata("arm")
    ///     .fit(&data)?;
    /// assert_eq!(km.at(5.0)?.len(), 2);
    /// let medians = km.median()?;
    /// assert_eq!(medians[0].0, "a");
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct Survfit {
        required {
            /// The outcome: the exit time, the entry time for delayed entry,
            /// and the event status with one event code.
            surv / get_surv: Surv, r "formula";
        }
        optional {
            /// The survival estimator.
            survival / get_survival: SurvivalType = SurvivalType::KaplanMeier, r "stype";
            /// The cumulative hazard estimator.
            hazard / get_hazard: HazardType = HazardType::NelsonAalen, r "ctype";
            /// The transformation of the confidence limits.
            conf_type / get_conf_type: ConfType = ConfType::Log, r "conf.type";
            /// The standard error of the lower limit.
            conf_lower / get_conf_lower: ConfLower = ConfLower::Usual, r "conf.lower";
            /// The level of the confidence limits.
            level / get_level: Level = Level::P95, r "conf.int";
            /// The rule that makes times equal when they differ by rounding
            /// error; `survival::aeqSurv`'s by default.
            timefix / get_timefix: TimeFix = TimeFix::default(), r "timefix";
            /// What a null in a column a role reads does.
            missing / get_missing: Missing = Missing::Error, r "na.action";
            /// The order in which the strata, clusters and ids are numbered;
            /// the series of the curve follow the strata order.
            code_order / get_code_order: CodeOrder = CodeOrder::Natural, r _;
        }
        maybe {
            /// The column of the strata, one curve each, R's `strata`
            /// of the fit.
            strata / get_strata: String as into, r "formula";
            /// The event code to model, the rows with another code censored,
            /// as R's `Surv(time, status == cause)`. Required when the event
            /// column has several codes; with one code it may be left unset.
            /// One minus the curve of a cause with competing events is not its
            /// cumulative incidence: that is
            /// [`AalenJohansen`](crate::aalen_johansen::AalenJohansen).
            cause / get_cause: u32, r _;
            /// The column of the case weights and what they mean.
            weights / get_weights: Weights as into, r "weights";
            /// The column of the clusters of the infinitesimal jackknife
            /// variance, which a cluster role makes the variance.
            cluster / get_cluster: String as into, r "cluster";
            /// The column of the subject ids of counting-process data.
            id / get_id: String as into, r "id";
            /// The variance of the standard errors: [`Vcov::ModelBased`]
            /// for Greenwood's, [`Vcov::Robust`] for the infinitesimal
            /// jackknife over ids or rows, and [`Vcov::Cluster`] for the
            /// jackknife over the [`cluster`](Self::cluster) role. Unset,
            /// `survfit`'s rule chooses, see the [module documentation](self).
            vcov / get_vcov: Vcov, r "robust";
        }
    }
}

impl Survfit {
    /// The specification for curves on data already bound, for the steps
    /// of other estimators: every choice at its default.
    pub(crate) fn engine() -> Self {
        Self::new(Surv::engine())
    }

    /// The curves of `data`, one series of survival per group, labelled by
    /// the group column's labels. A series starts at the origin of follow-up,
    /// the smaller of 0 and every time, with survival 1, and ends at the
    /// group's last time; its rows are the reporting times of
    /// [`GroupCurve`], with the number at risk weighted where the data are.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with [`Error::Input`] for a role that is not
    /// set, a column that is missing, of the wrong kind or null, a cause
    /// that is not a code of the event column, a status with several codes
    /// and no cause, and the errors of [`fit_data`](Self::fit_data). A
    /// curve is never refused.
    pub fn fit(
        &self,
        data: &Table<'_>,
    ) -> core::result::Result<SurvfitFit, FitError<SurvfitFit, Error>> {
        Ok(self.fit_counted(data, None)?)
    }

    /// [`fit`](Self::fit) with row `i` counted `counts[i]` times when given.
    fn fit_counted(&self, data: &Table<'_>, counts: Option<&[u32]>) -> Result<SurvfitFit> {
        let roles = Roles {
            surv: Some(self.get_surv()),
            cause: self.get_cause().copied(),
            weights: self.get_weights(),
            strata: self.get_strata().map(String::as_str),
            cluster: self.get_cluster().map(String::as_str),
            id: self.get_id().map(String::as_str),
            order: *self.get_code_order(),
            ..Roles::default()
        };
        let kept = Kept::rows(data, &roles.columns(), *self.get_missing(), counts)?;
        let bound = bind::bind(&roles, kept.table(data), kept.counts(counts))?;
        let curves = by_strata(&bound.data()?, self)?;
        let strata = bound.strata();
        let labels = curves
            .groups
            .iter()
            .map(|group| group_label(strata, group.group))
            .collect();
        let curve = curves.curve(|group| group_label(strata, group), bound.unit())?;
        let mut diagnostics = Diagnostics::default();
        kept.record(&mut diagnostics);
        Ok(SurvfitFit {
            curve,
            curves,
            labels,
            diagnostics,
        })
    }

    /// The curves of `data`, one per group, the engine of
    /// [`fit`](Self::fit), giving the same [`SurvfitFit`] with every count,
    /// the cumulative hazard and the variance in
    /// [`SurvfitFit::curves`]. `groups` holds one code per row of `data`,
    /// any `u32` values, and the curves are labelled by them; without
    /// groups there is one curve, labelled `all`. Rows of
    /// weight 0 are not used. They count in `n_rows` and not in `n_used`.
    ///
    /// The id column gives the subjects of a counting-process data set. It
    /// decides which times are reported and the censoring counts, and it is
    /// the cluster of the jackknife variance when there is no cluster
    /// column. The specification's column names and cause are not read:
    /// `data` holds one event code.
    ///
    /// # Errors
    ///
    /// An input error when `data` has a stratum column (pass the groups as
    /// `groups`), `groups` has another length than `data`, `data` has more
    /// than one event code, no row has positive weight, the tie rule fails
    /// (see [`SurvData::with_timefix`]), [`vcov`](Self::vcov) is model
    /// based with a cluster column, or robust for counting-process data
    /// with neither a cluster nor an id column.
    pub fn fit_data(&self, data: &SurvData<'_>, groups: Option<&[u32]>) -> Result<SurvfitFit> {
        let curves = by_strata(&data.with_groups(groups, "survfit", "groups")?, self)?;
        let label = |group: u32| {
            if groups.is_some() {
                group.to_string()
            } else {
                "all".to_owned()
            }
        };
        let labels = curves
            .groups
            .iter()
            .map(|group| label(group.group))
            .collect();
        let curve = curves.curve(label, None)?;
        Ok(SurvfitFit {
            curve,
            curves,
            labels,
            diagnostics: Diagnostics::default(),
        })
    }
}

impl SurvfitCurves {
    /// The curves as one [`Curve`] of survival, each group's series
    /// labelled by `label` of its code, in the time unit `unit` when known.
    ///
    /// # Errors
    ///
    /// [`Error::Curve`] for a curve the core type refuses, which the
    /// estimates of [`Survfit`] never are.
    pub fn to_curve(&self, unit: Option<TimeUnit>) -> Result<Curve> {
        self.curve(|group| group.to_string(), unit)
    }

    fn curve(&self, label: impl Fn(u32) -> String, unit: Option<TimeUnit>) -> Result<Curve> {
        let mut curve = Curve::builder(Measure::Survival, self.level);
        if let Some(unit) = unit {
            curve.unit(unit);
        }
        let limits = self.conf_type != ConfType::None;
        for group in &self.groups {
            let end = group.time.last().copied().unwrap_or(group.origin);
            curve.series(&label(group.group), "event-free", group.origin, end)?;
            let starts_later = group.time.first().is_none_or(|&t| t > group.origin);
            if starts_later {
                curve.row(
                    CurveRow::new(group.origin, 1.0)
                        .with_se(Some(0.0))
                        .with_interval(limits.then_some(1.0), limits.then_some(1.0))
                        .with_n_at_risk(group.n_risk.first().copied()),
                )?;
            }
            for (i, &time) in group.time.iter().enumerate() {
                let (lower, upper) = if limits {
                    (group.lower[i], group.upper[i])
                } else {
                    (None, None)
                };
                curve.row(
                    CurveRow::new(time, group.surv[i])
                        .with_se(group.se[i])
                        .with_interval(lower, upper)
                        .with_n_at_risk(Some(group.n_risk[i])),
                )?;
            }
        }
        Ok(curve.build()?)
    }
}

/// The curves of a [`Survfit`] fitted to a table, as R's `survfit` object:
/// one [`Curve`] of survival with a series per group, and each group's
/// counts, quantiles and restricted mean.
///
/// It prints as `print.survfit` does: per group the rows, the events and
/// the median with its interval.
#[derive(Clone, Debug, PartialEq)]
pub struct SurvfitFit {
    curve: Curve,
    curves: SurvfitCurves,
    labels: Vec<String>,
    diagnostics: Diagnostics,
}

impl SurvfitFit {
    /// The curves as one [`Curve`], a series per group.
    #[must_use]
    pub const fn curve(&self) -> &Curve {
        &self.curve
    }

    /// The curves as one [`Curve`], taken out of the fit.
    #[must_use]
    pub fn into_curve(self) -> Curve {
        self.curve
    }

    /// Every group's curve read at `horizon`, as `summary(fit, times = )`:
    /// one point per group, in the order of [`groups`](Self::groups), with
    /// the survival, standard error and limits in force at that time and
    /// `n_at_risk` the `n.risk` that `summary` gives, the weight at risk at
    /// the first time of the curve at or after the horizon. Before a group's
    /// first time that is everyone who starts at its origin.
    ///
    /// A horizon after a group's last time, which `summary` drops, is
    /// refused; [`at_extended`](Self::at_extended) reads there.
    ///
    /// # Errors
    ///
    /// [`Error::Value`] for a horizon before a group's origin or after its
    /// last time, and an input error for one that is not finite or is in a
    /// named unit when the outcome stated none.
    pub fn at(&self, horizon: impl Into<Horizon>) -> Result<Vec<Point<'_>>> {
        self.read_at(horizon.into(), false)
    }

    /// As [`at`](Self::at), and after a group's last time as `summary(fit,
    /// times = , extend = TRUE)`: the last survival, standard error and
    /// limits, with no one at risk.
    ///
    /// # Errors
    ///
    /// As [`at`](Self::at), without the refusal after the last time.
    pub fn at_extended(&self, horizon: impl Into<Horizon>) -> Result<Vec<Point<'_>>> {
        self.read_at(horizon.into(), true)
    }

    fn read_at(&self, horizon: Horizon, extend: bool) -> Result<Vec<Point<'_>>> {
        let time = crate::check::horizon_time(horizon, self.curve.unit())?;
        let Some(template) = self.point_template()? else {
            return Ok(Vec::new());
        };
        let options = ReadOptions {
            extend,
            ..ReadOptions::default()
        };
        self.groups()
            .map(|(label, group)| {
                let end = group.time.last().copied().unwrap_or(group.origin);
                if time < group.origin {
                    return Err(Error::value(format!(
                        "at: the time {time} is before the origin of group {label}, {}",
                        group.origin
                    )));
                }
                let read = group.at(&[time], &options)?;
                let (Some(&surv), Some(&n_risk)) = (read.surv.first(), read.n_risk.first())
                else {
                    return Err(Error::value(format!(
                        "at: the time {time} is after the last time of group {label}, {end}; \
                         at_extended reads past it as summary(fit, times =, extend = TRUE) does"
                    )));
                };
                let interval = match (read.lower.first(), read.upper.first()) {
                    (Some(&lower), Some(&upper)) if lower.is_some() || upper.is_some() => {
                        Some(Interval::new(lower, upper, self.curve.level()))
                    }
                    _ => None,
                };
                let mut point = template.clone();
                point.group = label;
                point.time = time;
                point.estimate = Estimate::point(surv)
                    .with_se(read.se.first().copied().flatten())
                    .with_interval(interval);
                point.n_at_risk = Some(n_risk);
                Ok(point)
            })
            .collect()
    }

    /// A point of the curve, whose fields [`read_at`](Self::read_at) sets:
    /// core's `Point` is made by reading a curve. Every series starts at
    /// its group's origin, so the latest origin lies in each series unless
    /// a group ends before another starts. `None` for a curve without
    /// series.
    fn point_template(&self) -> Result<Option<Point<'_>>> {
        let Some(start) = self.curve.follow_up().map(|(_, _, start, _)| start).reduce(f64::max)
        else {
            return Ok(None);
        };
        Ok(self.curve.at(Horizon::new(start))?.into_iter().next())
    }

    /// The group labels and their curves with every count, in the order of
    /// the curve's series.
    pub fn groups(&self) -> impl ExactSizeIterator<Item = (&str, &GroupCurve)> + '_ {
        self.labels
            .iter()
            .map(String::as_str)
            .zip(&self.curves.groups)
    }

    /// The curve of the group labelled `label`, `"all"` without groups.
    #[must_use]
    pub fn group(&self, label: &str) -> Option<&GroupCurve> {
        self.groups()
            .find(|&(name, _)| name == label)
            .map(|(_, curve)| curve)
    }

    /// Each group's median survival time with the limits of its interval,
    /// as `print.survfit` and `quantile(fit, 0.5)`, by group label.
    ///
    /// # Errors
    ///
    /// Never, in practice; the signature follows
    /// [`GroupCurve::quantiles`].
    pub fn median(&self) -> Result<Vec<(&str, Quantile)>> {
        self.groups()
            .map(|(label, curve)| Ok((label, curve.median()?)))
            .collect()
    }

    /// Each group's quantiles at the probabilities `probs`, as
    /// `quantile(fit, probs)`, by group label.
    ///
    /// # Errors
    ///
    /// An input error when a probability is outside `[0, 1]` or NaN.
    pub fn quantiles(&self, probs: &[f64]) -> Result<Vec<(&str, Vec<Quantile>)>> {
        self.groups()
            .map(|(label, curve)| Ok((label, curve.quantiles(probs)?)))
            .collect()
    }

    /// Each group's restricted mean survival time up to `horizon`, as
    /// `print(fit, rmean = )`, by group label.
    ///
    /// # Errors
    ///
    /// An input error when the horizon is not a finite time, lies before a
    /// curve's origin, or is in a named unit other than the outcome's.
    pub fn rmean(&self, horizon: impl Into<Horizon>) -> Result<Vec<(&str, RestrictedMean)>> {
        let time = crate::check::horizon_time(horizon.into(), self.curve.unit())?;
        self.groups()
            .map(|(label, curve)| Ok((label, restricted_mean(curve, time)?)))
            .collect()
    }

    /// The variance the standard errors come from.
    #[must_use]
    pub const fn variance(&self) -> SurvfitVariance {
        self.curves.variance
    }

    /// The curves of the engine, with every count and the cumulative hazard
    /// of each group.
    #[must_use]
    pub const fn curves(&self) -> &SurvfitCurves {
        &self.curves
    }
}

impl AsRef<Curve> for SurvfitFit {
    fn as_ref(&self) -> &Curve {
        &self.curve
    }
}


impl fmt::Display for SurvfitFit {
    /// The variance and level, then per group the rows, the events, and
    /// the median with its interval, `NA` where the curve does not reach
    /// one half.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Survival curves, {}, {} intervals",
            self.curves.variance_name(),
            self.curves.level
        )?;
        if let Some(unit) = self.curve.unit() {
            write!(f, ", time in {unit}")?;
        }
        let time = |t: Option<f64>| t.map_or_else(|| "NA".to_owned(), |t| t.to_string());
        for (label, curve) in self.groups() {
            let events: u64 = curve.count_event.iter().map(|&n| u64::from(n)).sum();
            write!(f, "\n{label}: n {}, events {events}", curve.n)?;
            if let Ok(median) = curve.median() {
                write!(
                    f,
                    ", median {} ({} to {})",
                    time(median.time),
                    time(median.lower),
                    time(median.upper)
                )?;
            }
        }
        if !self.diagnostics.is_clean() {
            write!(f, "\n{}", self.diagnostics)?;
        }
        Ok(())
    }
}

impl Fitted for SurvfitFit {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        let mut glance = Glance::new(self.curves.n_rows, self.curves.n_used);
        glance.n_events = Some(
            self.curves
                .groups
                .iter()
                .flat_map(|group| &group.count_event)
                .map(|&n| n as usize)
                .sum(),
        );
        glance
    }

    fn to_table(&self) -> Table<'static> {
        self.curve.to_table()
    }
}

impl Estimator for Survfit {
    type Fit = SurvfitFit;
    type Error = Error;

    fn fit(
        &self,
        data: &Table<'_>,
    ) -> core::result::Result<SurvfitFit, FitError<SurvfitFit, Error>> {
        Ok(self.fit_counted(data, None)?)
    }

    fn fit_resampled(
        &self,
        data: &Table<'_>,
        counts: &[u32],
    ) -> core::result::Result<SurvfitFit, FitError<SurvfitFit, Error>> {
        Ok(self.fit_counted(data, Some(counts))?)
    }
}

impl SurvfitCurves {
    /// The name of the variance, for the printed form.
    const fn variance_name(&self) -> &'static str {
        match self.variance {
            SurvfitVariance::Greenwood => "Greenwood variance",
            SurvfitVariance::InfinitesimalJackknife => "infinitesimal jackknife variance",
        }
    }
}

/// The label of group `group` of the groups `strata`, `"all"` without
/// groups.
pub(crate) fn group_label(strata: Option<&Coded<'_>>, group: u32) -> String {
    match strata {
        None => "all".to_owned(),
        Some(strata) => strata
            .label(group)
            .map_or_else(|| group.to_string(), |label| label.to_string()),
    }
}

/// The curve of one group, one entry per reporting time in each vector.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct GroupCurve {
    pub(crate) group: u32,
    pub(crate) n: usize,
    pub(crate) n_id: Option<usize>,
    pub(crate) origin: f64,
    pub(crate) time: Vec<f64>,
    pub(crate) n_risk: Vec<f64>,
    pub(crate) n_event: Vec<f64>,
    pub(crate) n_censor: Vec<f64>,
    pub(crate) count_risk: Vec<u32>,
    pub(crate) count_event: Vec<u32>,
    pub(crate) count_censor: Vec<u32>,
    pub(crate) surv: Vec<f64>,
    pub(crate) se: Vec<Option<f64>>,
    pub(crate) lower: Vec<Option<f64>>,
    pub(crate) upper: Vec<Option<f64>>,
    pub(crate) cumhaz: Vec<f64>,
    pub(crate) se_cumhaz: Vec<Option<f64>>,
}

impl GroupCurve {
    /// The caller's group code, 0 without groups.
    #[must_use]
    pub const fn group(&self) -> u32 {
        self.group
    }

    /// The number of rows used in the group.
    #[must_use]
    pub const fn n(&self) -> usize {
        self.n
    }

    /// The number of subjects, when there is an id column.
    #[must_use]
    pub const fn n_id(&self) -> Option<usize> {
        self.n_id
    }

    /// Where the curve starts, the smaller of 0 and every time.
    #[must_use]
    pub const fn origin(&self) -> f64 {
        self.origin
    }

    /// The reporting times, ascending.
    #[must_use]
    pub fn time(&self) -> &[f64] {
        &self.time
    }

    /// The weight at risk at each time, `n.risk` in `survfit`.
    #[must_use]
    pub fn n_risk(&self) -> &[f64] {
        &self.n_risk
    }

    /// The weight of events at each time, `n.event`.
    #[must_use]
    pub fn n_event(&self) -> &[f64] {
        &self.n_event
    }

    /// The weight censored at each time, `n.censor`.
    #[must_use]
    pub fn n_censor(&self) -> &[f64] {
        &self.n_censor
    }

    /// The number of rows at risk, `counts[, "nrisk"]`.
    #[must_use]
    pub fn count_risk(&self) -> &[u32] {
        &self.count_risk
    }

    /// The number of events, `counts[, "nevent"]`.
    #[must_use]
    pub fn count_event(&self) -> &[u32] {
        &self.count_event
    }

    /// The number of censorings, `counts[, "ncensor"]`.
    #[must_use]
    pub fn count_censor(&self) -> &[u32] {
        &self.count_censor
    }

    /// The survival probability.
    #[must_use]
    pub fn surv(&self) -> &[f64] {
        &self.surv
    }

    /// The standard error of the survival probability, `None` where it is
    /// infinite, which is where Greenwood's variance meets a curve at zero.
    #[must_use]
    pub fn se(&self) -> &[Option<f64>] {
        &self.se
    }

    /// The lower confidence limit, `None` where undefined. Empty with
    /// [`ConfType::None`].
    #[must_use]
    pub fn lower(&self) -> &[Option<f64>] {
        &self.lower
    }

    /// The upper confidence limit, `None` where undefined. Empty with
    /// [`ConfType::None`].
    #[must_use]
    pub fn upper(&self) -> &[Option<f64>] {
        &self.upper
    }

    /// The cumulative hazard, of the estimator chosen as the hazard.
    #[must_use]
    pub fn cumhaz(&self) -> &[f64] {
        &self.cumhaz
    }

    /// The standard error of the cumulative hazard, `None` where it is not
    /// finite, as when everyone at risk at a time has the event.
    #[must_use]
    pub fn se_cumhaz(&self) -> &[Option<f64>] {
        &self.se_cumhaz
    }
}

/// The estimate of every group, and how it was made.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct SurvfitCurves {
    pub(crate) n_rows: usize,
    pub(crate) n_used: usize,
    pub(crate) variance: SurvfitVariance,
    pub(crate) level: Level,
    pub(crate) conf_type: ConfType,
    pub(crate) groups: Vec<GroupCurve>,
}

impl SurvfitCurves {
    /// The number of rows given.
    #[must_use]
    pub const fn n_rows(&self) -> usize {
        self.n_rows
    }

    /// The number of rows of positive weight, which are the rows used.
    #[must_use]
    pub const fn n_used(&self) -> usize {
        self.n_used
    }

    /// The variance the standard errors come from.
    #[must_use]
    pub const fn variance(&self) -> SurvfitVariance {
        self.variance
    }

    /// The confidence level of the limits.
    #[must_use]
    pub const fn level(&self) -> Level {
        self.level
    }

    /// The transformation of the limits.
    #[must_use]
    pub const fn conf_type(&self) -> ConfType {
        self.conf_type
    }

    /// One curve per group that has rows, in the order of the group codes.
    #[must_use]
    pub fn groups(&self) -> &[GroupCurve] {
        &self.groups
    }
}

/// One quantile of a curve, with the limits of its confidence interval.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct Quantile {
    pub(crate) prob: f64,
    pub(crate) time: Option<f64>,
    pub(crate) lower: Option<f64>,
    pub(crate) upper: Option<f64>,
}

impl Quantile {
    /// The probability asked for.
    #[must_use]
    pub const fn prob(&self) -> f64 {
        self.prob
    }

    /// The time at which the curve reaches `1 - prob`, `None` when it does
    /// not.
    #[must_use]
    pub const fn time(&self) -> Option<f64> {
        self.time
    }

    /// The time at which the lower confidence limit of the curve does. `None`
    /// when it does not, and without confidence limits.
    #[must_use]
    pub const fn lower(&self) -> Option<f64> {
        self.lower
    }

    /// The time at which the upper confidence limit of the curve does.
    #[must_use]
    pub const fn upper(&self) -> Option<f64> {
        self.upper
    }
}

impl GroupCurve {
    /// The quantiles of the curve at the probabilities `probs`, each with the
    /// confidence interval that the curve's limits give.
    ///
    /// Time `t` is the quantile of `p` where the distribution function
    /// $1 - S$ first reaches $p$. Where it is flat at $p$, within $\sqrt{\text{eps}}$,
    /// it is the midpoint of the flat part, and at a flat part that ends the
    /// curve, the midpoint to the last time. As `survfit`'s `quantile`, a
    /// probability of 0 gives 0, and one that is positive but below $\sqrt{\text{eps}}$
    /// gives `None`.
    ///
    /// # Errors
    ///
    /// An input error when a probability is outside `[0, 1]` or NaN.
    pub fn quantiles(&self, probs: &[f64]) -> Result<Vec<Quantile>> {
        if let Some(row) = probs.iter().position(|p| !(0.0..=1.0).contains(p)) {
            return Err(InputError::Domain {
                what: "probs",
                value: probs[row],
                domain: "[0, 1]",
                row: Some(row),
            }
            .into());
        }
        let mut x = Vec::with_capacity(self.time.len() + 1);
        x.push(0.0);
        x.extend_from_slice(&self.time);
        let complement = |values: &mut dyn Iterator<Item = f64>| -> Vec<f64> {
            std::iter::once(0.0)
                .chain(values.map(|v| 1.0 - v))
                .collect()
        };
        let centre = quantile::find(&x, &complement(&mut self.surv.iter().copied()), probs);
        let (lower, upper) = if self.lower.is_empty() {
            (vec![None; probs.len()], vec![None; probs.len()])
        } else {
            let nan = |v: &Option<f64>| v.unwrap_or(f64::NAN);
            (
                quantile::find(&x, &complement(&mut self.lower.iter().map(nan)), probs),
                quantile::find(&x, &complement(&mut self.upper.iter().map(nan)), probs),
            )
        };
        Ok(probs
            .iter()
            .enumerate()
            .map(|(i, &prob)| Quantile {
                prob,
                time: centre[i],
                lower: lower[i],
                upper: upper[i],
            })
            .collect())
    }

    /// The median and the limits of its confidence interval, which is
    /// `quantiles(&[0.5])`.
    ///
    /// # Errors
    ///
    /// Never, in practice. The signature follows [`quantiles`](Self::quantiles).
    pub fn median(&self) -> Result<Quantile> {
        Ok(self.quantiles(&[0.5])?[0])
    }

    /// The restricted mean survival time up to `horizon` and its standard
    /// error, R's `print(fit, rmean = )`.
    ///
    /// See the [module documentation](self) for the formulas.
    ///
    /// # Errors
    ///
    /// An input error when the horizon is before the origin of the curve,
    /// or is given in a unit, which a curve of the engine does not record.
    pub fn rmean(&self, horizon: impl Into<Horizon>) -> Result<RestrictedMean> {
        rmean::restricted_mean(self, crate::check::horizon_time(horizon.into(), None)?)
    }
}

impl SurvfitCurves {
    /// The curve of the group with the caller's code `group`.
    #[must_use]
    pub fn group(&self, group: u32) -> Option<&GroupCurve> {
        self.groups.iter().find(|g| g.group == group)
    }
}

/// The curves of [`Survfit::fit_data`] with the stratum column of `data` as the
/// groups, for the steps of other estimators that build their own groups.
#[expect(
    clippy::float_cmp,
    reason = "a weight is whole when it equals its floor"
)]
pub(crate) fn by_strata(data: &SurvData<'_>, opts: &Survfit) -> Result<SurvfitCurves> {
    let data = data.clone().with_timefix(*opts.get_timefix())?;
    let surv = data.followup();
    if surv.n_codes() != 1 {
        return Err(Error::not_applicable(format!(
            "survfit takes one event code and the data has {}; set cause for the curve of \
             one code, the others censored, or use AalenJohansen for the incidence of \
             competing events",
            surv.n_codes()
        )));
    }
    if data.n_used() == 0 {
        return Err(Error::no_information("no row has positive weight"));
    }
    let counting = surv.start().is_some();
    let has_cluster = data.cluster().is_some();
    let has_id = data.id().is_some();
    if opts.get_vcov() == Some(&Vcov::Cluster) && !has_cluster {
        return Err(InputError::RoleNotSet { role: "cluster" }.into());
    }
    let robust = match opts.get_vcov().map(|&vcov| vcov != Vcov::ModelBased) {
        Some(true) => {
            if counting && !has_cluster && !has_id {
                return Err(Error::missing(
                    "the jackknife variance of counting-process data needs a cluster or an id column",
                ));
            }
            true
        }
        Some(false) => {
            if has_cluster {
                return Err(Error::options(
                    "a cluster column needs the jackknife variance, but vcov is model based",
                ));
            }
            false
        }
        None => {
            has_cluster
                || data
                    .weight()
                    .is_some_and(|w| w.iter().any(|&w| w != w.floor()))
                || (has_id && has_repeated_events(&data))
        }
    };
    let variance = if robust {
        SurvfitVariance::InfinitesimalJackknife
    } else {
        SurvfitVariance::Greenwood
    };
    let z = if *opts.get_conf_type() == ConfType::None {
        f64::NAN
    } else {
        epistat_stats::dist::normal::quantile(opts.get_level().upper_probability())
    };
    let settings = group::Settings {
        survival: *opts.get_survival(),
        hazard: *opts.get_hazard(),
        conf_type: *opts.get_conf_type(),
        conf_lower: *opts.get_conf_lower(),
        z,
        variance,
    };

    let origin = used_origin(&data, surv);
    let n_groups = data.n_strata().max(1);
    let mut members: Vec<Vec<u32>> = vec![Vec::new(); n_groups];
    for row in data.used_rows() {
        let g = data.stratum().map_or(0, |s| s[row as usize] as usize);
        members[g].push(row);
    }
    let cluster_codes = data.cluster().or_else(|| data.id());
    let n_levels = if data.cluster().is_some() {
        data.n_clusters()
    } else {
        data.n_ids()
    };
    let mut lookup = vec![u32::MAX; if robust { n_levels } else { 0 }];
    let weight = data.weight();
    let mut groups = Vec::new();
    for (g, rows) in members.iter().enumerate() {
        if rows.is_empty() {
            continue;
        }
        let pick = |column: &[f64]| rows.iter().map(|&r| column[r as usize] + 0.0).collect();
        let cluster: Vec<u32>;
        let n_clusters;
        if robust {
            if let Some(codes) = cluster_codes {
                let mut next = 0u32;
                cluster = rows
                    .iter()
                    .map(|&r| {
                        let slot = &mut lookup[codes[r as usize] as usize];
                        if *slot == u32::MAX {
                            *slot = next;
                            next += 1;
                        }
                        *slot
                    })
                    .collect();
                for &r in rows {
                    lookup[codes[r as usize] as usize] = u32::MAX;
                }
                n_clusters = next as usize;
            } else {
                cluster = (0..u32::try_from(rows.len()).expect("rows fit u32")).collect();
                n_clusters = rows.len();
            }
        } else {
            cluster = Vec::new();
            n_clusters = 0;
        }
        let input = group::GroupRows {
            start: surv.start().map(&pick),
            stop: pick(surv.stop()),
            event: rows
                .iter()
                .map(|&r| surv.status()[r as usize] == 1)
                .collect(),
            weight: rows
                .iter()
                .map(|&r| weight.map_or(1.0, |w| w[r as usize]))
                .collect(),
            id: data
                .id()
                .map(|id| rows.iter().map(|&r| id[r as usize]).collect()),
            cluster,
            n_clusters,
        };
        let mut curve = group::fit(&input, &settings, origin);
        curve.group = match data.stratum_levels() {
            Some(levels) => levels.code(g).expect("a group is a level of the stratum"),
            None => 0,
        };
        groups.push(curve);
    }
    Ok(SurvfitCurves {
        n_rows: data.n_rows(),
        n_used: data.n_used(),
        variance,
        level: *opts.get_level(),
        conf_type: *opts.get_conf_type(),
        groups,
    })
}

/// Whether some subject has more than one event row, which `survfit` takes as
/// a reason for the jackknife variance.
fn has_repeated_events(data: &SurvData<'_>) -> bool {
    let (Some(id), surv) = (data.id(), data.followup()) else {
        return false;
    };
    let mut seen = vec![false; data.n_ids()];
    for row in data.used_rows() {
        let r = row as usize;
        if surv.status()[r] == 1 {
            if seen[id[r] as usize] {
                return true;
            }
            seen[id[r] as usize] = true;
        }
    }
    false
}

/// The origin of the curves: the smaller of 0 and every start and stop time.
pub(crate) fn used_origin(data: &SurvData<'_>, surv: &crate::surv::FollowupSurv<'_>) -> f64 {
    let mut origin = 0.0_f64;
    for row in data.used_rows() {
        let r = row as usize;
        origin = origin.min(surv.stop()[r]);
        if let Some(start) = surv.start() {
            origin = origin.min(start[r]);
        }
    }
    origin
}

#[cfg(test)]
mod tests;
