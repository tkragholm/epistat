//! Pseudo-observations of survival, cumulative incidence, restricted means and
//! cumulative hazards, from the infinitesimal jackknife as `survival::pseudo`
//! makes them or from the exact leave-one-out jackknife as the `pseudo` package
//! does, and regression on them.
//!
//! # Algorithm
//!
//! A pseudo-observation turns a censored subject into a value of the target
//! $\theta$ that a regression can use, without a model for the censoring \[1\].
//! The estimand is the target $\theta$ itself, and the regression on the
//! pseudo-observations models its dependence on covariates. For
//! the targets
//!
//! $$
//! \begin{aligned}
//! \text{Survival} &: S(t), \text{ the event-free probability} \cr
//! \text{CumulativeIncidence}(k) &: F_k(t), \text{ the incidence of cause } k \cr
//! \text{RestrictedMean} &: \int_{o}^{t} S(u)\thinspace du, \text{ from the origin } o \cr
//! \text{RestrictedTimeLost}(k) &: \int_{o}^{t} F_k(u)\thinspace du, \text{ from the origin } o \cr
//! \text{CumulativeHazard} &: H(t) = \sum_{t_l \le t} d_l / Y_l, \text{ every event counted} \cr
//! \text{CauseHazard}(k) &: H_k(t), \text{ the same with the events of cause } k
//! \end{aligned}
//! $$
//!
//! at the times $t$ asked for, within each group (stratum) of the data, with
//! $\hat\theta$ the estimate of the group from its $n$ subjects, the
//! pseudo-observation of subject $i$ is
//!
//! $$
//! \begin{aligned}
//! \text{exact jackknife} &: n\hat\theta - (n - 1)\hat\theta_{(-i)} \cr
//! \text{infinitesimal jackknife} &: \hat\theta + n U_i, \qquad
//!   U_i = \sum_{\text{rows of } i} w\thinspace \frac{\partial \hat\theta}{\partial w}
//! \end{aligned}
//! $$
//!
//! where $\hat\theta_{(-i)}$ is the estimate without subject $i$, and $U_i$ is the
//! influence of the subject, the derivative of the estimate with respect to the
//! case weight of the rows times the weight, summed over the subject's rows \[2\].
//! The infinitesimal one is what `survival::pseudo` computes, with its
//! `collapse = TRUE`. The estimate is the Kaplan-Meier curve of the group for the
//! survival probability and the restricted mean, which for competing causes treat
//! every cause as the event, the Nelson-Aalen estimate for the hazards, and the
//! Aalen-Johansen estimate for the incidence and the time lost. The estimates are those of [`survfit`](crate::survfit) and
//! [`aalen_johansen`](crate::aalen_johansen), read at the times as
//! `summary.survfit(times = , extend = TRUE)` reads them, and the restricted
//! mean as `summary(, rmean = )`.
//!
//! A subject is the cluster column, else the id column, else the row. Rows of
//! weight 0 are not used. The number of subjects of a group is $n$.
//!
//! # Which jackknife
//!
//! The two are the same to first order, and differ in the second: the exact
//! jackknife is $n$ times the estimate less $n - 1$ times the one with the
//! subject deleted, and the infinitesimal one is $n$ times the derivative. The
//! exact jackknife is the one of the theory of the regression \[3\], and the
//! infinitesimal one the one `survival` offers. `eventglm`'s default,
//! `model.censoring = "independent"`, is the exact jackknife of the whole sample,
//! and `"stratified"` is the exact jackknife within strata, which a stratum column
//! gives here. Its weighted constructions, with a Cox model of the censoring, are
//! [`pseudo_ipcw`].
//!
//! *Cost.* The infinitesimal jackknife of the survival probability, the
//! restricted mean and the hazards is in closed form, $O(\text{rows} \cdot \log \text{events} + \text{rows} \cdot
//! \text{times})$ for the times asked for. The incidence and the time lost come from the
//! recursion of [`aalen_johansen::variance`](crate::aalen_johansen::variance),
//! which costs $O(\text{subjects} \cdot \text{exit times} \cdot \text{states})$. The time lost is the integral of
//! the influence of the incidence, which needs it at every exit time before the
//! largest horizon. The integral is a running sum, so the recursion is asked for
//! a chunk of exit times at a time and the sums take each chunk in as it comes.
//! [`PseudoOptions::max_influence_values`] sets how many values of influence
//! (subjects times exit times times states) may be held at once, and the
//! recursion runs once for each chunk, so a smaller bound costs a longer run and
//! not another answer: the values are the same bits for any bound. With no bound
//! it is one run. The exact jackknife costs
//! $O(\text{subjects} \cdot \text{exit times})$ for every target. It does not refit the curve for
//! each subject, nor does it take the direct $O(n^2)$ route. It edits the table
//! of risk sets and events that the estimate is read from, needs no memory beyond
//! that table and a few columns for each thread, and runs the subjects in
//! parallel. It has no size guard, since its cost is that of the influence.
//!
//! # Tie rule, weights and scale
//!
//! The tie rule of [`TimeFix`] is applied to the times first, `survival`'s by
//! default. Case weights enter as in the estimate. Under the infinitesimal
//! jackknife the influence of a row is its weight times the derivative, which is
//! the scale of the variance of the curve, the influence of a subject is the sum
//! over its rows, and the multiplier $n$ is the number of subjects, as in
//! `survival::pseudo`. That function returns one value per row when subjects
//! are given by a cluster column and no id column, and multiplies by the number of rows. Here
//! the rows of a cluster are collapsed, with the number of clusters as the
//! multiplier, whichever column gives the subject.
//!
//! # Times beyond the data
//!
//! A time after the last exit time of a group is carried forward as the curve's
//! last value. [`GroupEstimate::beyond`] says which times that applies to, as
//! `pseudo` warns.
//!
//! # Multi-state processes
//!
//! [`pseudo_states`] makes pseudo-observations for a multi-state process read as
//! [`multistate`](crate::multistate) reads it, with intervals $(\text{start}, \text{stop}]$ in a
//! state, an id for each subject and a stratum column for one curve for each
//! stratum, as `survival::pseudo` does on a multi-state `survfit`. The targets
//! are the occupation probability of each state, the expected time in each
//! state from the origin of the curves and the cumulative hazard of each
//! transition. The occupation and the time in state take the influence of every
//! cluster from [`multistate::variance`](crate::multistate::variance), including
//! that of the initial distribution when it is formed from the opening rows, and
//! the time in state integrates it in chunks as above. The hazard of a transition
//! is in closed form, the Nelson-Aalen estimate with the weight at risk in the
//! state the transition leaves. The origin, `fit$t0` of `survfit`, is an argument,
//! since `survfit` takes it from the data in ways that depend on the initial
//! states. Only the infinitesimal jackknife is offered. The initial distribution
//! is the weighted one of the opening rows of all subjects, so with delayed entry
//! it differs from the one `survfit` forms from the subjects at risk at its
//! starting time, and a distribution can be given instead.
//!
//! # Inverse probability of censoring weighting
//!
//! [`pseudo_ipcw`] makes the pseudo-observations of `eventglm` with
//! `model.censoring = "coxph"` \[4\]. For a subject with time $T$, status $D$
//! (0 for censored) and censoring covariates $z$, and a time $t$, the outcome
//! $V$ is 1 less the indicator of an event before $t$ for the survival, that
//! indicator for the incidence of a cause, $\min(T, t)$ for the restricted mean and
//! $t - \min(T, t)$ for the time lost to a cause, and it is observed when
//! $I = \mathbf{1}(T \ge t \text{ or } D > 0)$. With $G = G(\min(T, t) \mid z)$ the probability of not
//! being censored from the Cox model of the censoring, fitted to $(T, \mathbf{1}(D = 0))$
//! on $z$ as [`cox::predict::survfit`](crate::cox::predict::survfit) gives its survival function,
//! and $X = I V / G$, the pseudo-observation is
//!
//! $$
//! \begin{aligned}
//! \text{Binder, the default of eventglm} &: X, \text{ the weighted outcome, whose mean is the estimate} \cr
//! \text{Hajek} &: n\hat\theta - (n - 1)\hat\theta_{(-i)}, \qquad \hat\theta = \frac{\sum X}{\sum I / G}
//! \end{aligned}
//! $$
//!
//! Every row is a subject. `eventglm`'s default `"independent"` is the exact
//! jackknife of the whole sample, and `"stratified"` the exact jackknife within the
//! strata of the censoring covariates: both are [`PseudoMethod::Jackknife`], the second
//! with a stratum column. They are checked against `eventglm`. `"aareg"` is not
//! provided. For a time before every exit time `eventglm` takes `G` at the first
//! exit time, below 1 where someone is censored there, and the survival
//! pseudo-observation then differs from 1 with no one at risk of censoring; here
//! `G` is 1 before the first censoring.
//!
//! # Regression
//!
//! [`PseudoValues::regress`] fits the regression of the pseudo-values on covariates
//! and the time, see [`regression`]. Compute the pseudo-values on the whole
//! sample, without a stratum column, for a regression on a covariate that
//! defines groups.
//!
//! # References
//!
//! 1. Andersen P. K., Klein J. P., Rosthoj S. (2003) Generalised linear models
//!    for correlated pseudo-observations, with applications to multi-state
//!    models, Biometrika 90: 15-27.
//! 2. Therneau T. M., Grambsch P. M. (2000) Modeling Survival Data, Springer,
//!    section 2.9, and the vignette `methods` of the survival package.
//! 3. Overgaard M., Parner E. T., Pedersen J. (2017) Asymptotic theory of
//!    generalized estimating equations based on jack-knife pseudo-observations,
//!    Ann Stat 45: 1988-2015.
//! 4. Sachs M. C., Gabriel E. E. (2022) Event history regression with
//!    pseudo-observations: computation and an implementation in R, J Stat Softw
//!    102(9).

mod chunked;
mod hazard;
mod infinitesimal;
pub(crate) mod ipcw;
mod jackknife;
pub mod regression;
pub(crate) mod states;
mod steps;
mod table;

use core::fmt;

use epistat_core::{CodeOrder, Horizon, InputError, Missing, Table, check};
use epistat_linalg::{Mat, MatRef};

use crate::bind::{self, Kept, Roles};
use crate::surv::Surv;

use crate::check::check_ascending;
use crate::error::{Error, Result};
use crate::surv::SurvData;
use crate::timefix::TimeFix;

pub use ipcw::IpcwMethod;
#[allow(unused_imports)]
pub(crate) use ipcw::{PseudoIpcwOptions, pseudo_ipcw};
pub use regression::{PseudoData, PseudoDataBuilder, PseudoGlm, PseudoRegression, TimeEffects};

pub use states::{StateEstimate, StatePseudo, StateTarget};
#[allow(unused_imports)]
pub(crate) use states::{StateOptions, pseudo_states};

pub(crate) mod engine;
pub(crate) use engine::*;

epistat_core::spec! {
    /// Pseudo-observations of a survival, competing-risks or restricted
    /// mean target at a set of times, R's `survival::pseudo(survfit(...),
    /// times, type)` and the `pseudo` package: the outcome, the groups and
    /// the subjects by column name.
    ///
    /// [`apply`](Self::apply) gives the [`PseudoValues`], one per subject
    /// and time, the subject labelled by the cluster column, else the id
    /// column, else the row of the table. See the [module
    /// documentation](self).
    ///
    /// ```
    /// use epistat_core::Table;
    /// use epistat_survival::Surv;
    /// use epistat_survival::pseudo::{Pseudo, Target};
    ///
    /// let data = Table::builder()
    ///     .col("time", [1.0, 2.0, 3.0, 4.0])
    ///     .col("status", [1, 0, 1, 0])
    ///     .build()?;
    /// let values = Pseudo::new(Surv::right("time", "status"), Target::Survival, [2.5])
    ///     .apply(&data)?;
    /// assert_eq!(values.values().len(), 4);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct Pseudo {
        required {
            /// The outcome: the exit time, the entry time and the status.
            surv / get_surv: Surv, r "fit";
            /// What is estimated at each time.
            quantity / get_quantity: Target, r "type";
            /// The times, ascending.
            horizons / get_horizons: Vec<Horizon> as list, r "times";
        }
        optional {
            /// How the pseudo-values are made.
            method / get_method: PseudoMethod = PseudoMethod::InfinitesimalJackknife, r _;
            /// How near-equal times are treated; `survival`'s rule by
            /// default.
            timefix / get_timefix: TimeFix = TimeFix::default(), r _;
            /// What a null in a column a role reads does.
            missing / get_missing: Missing = Missing::Error, r _;
            /// The order in which the groups are numbered.
            code_order / get_code_order: CodeOrder = CodeOrder::Natural, r _;
        }
        maybe {
            /// The column of the groups, each with a curve of its own.
            strata / get_strata: String as into, r "formula";
            /// The column of the subject of rows in counting-process form.
            id / get_id: String as into, r "id";
            /// The column of the clusters, whose rows give one
            /// pseudo-value.
            cluster / get_cluster: String as into, r "cluster";
            /// The most values of influence held at once, see
            /// [`PseudoOptions::max_influence_values`].
            max_influence_values / get_max_influence_values: usize, r _;
        }
    }
}

impl Pseudo {
    /// The pseudo-observations of the rows of `data`.
    ///
    /// # Errors
    ///
    /// An input error for a column that is missing, of the wrong kind or
    /// null, a horizon in a unit the outcome does not state, and the errors
    /// of [`engine::pseudo::estimate`](crate::engine::pseudo::estimate).
    pub fn apply(&self, data: &Table<'_>) -> Result<PseudoValues> {
        let roles = Roles {
            surv: Some(self.get_surv()),
            strata: self.get_strata().map(String::as_str),
            cluster: self.get_cluster().map(String::as_str),
            id: self.get_id().map(String::as_str),
            order: *self.get_code_order(),
            ..Roles::default()
        };
        let kept = Kept::rows(data, &roles.columns(), *self.get_missing(), None)?;
        let table = kept.table(data);
        let bound = bind::bind(&roles, table, None)?;
        let times = bind::horizon_times(self.get_horizons(), bound.unit())?;
        let mut values = self.fit_data(&bound.data()?, &times)?;
        let labels = bound.cluster().or_else(|| bound.id());
        values.labels = Some(match labels {
            Some(coded) => values
                .subject
                .iter()
                .map(|&code| {
                    coded
                        .label(code)
                        .map_or_else(String::new, |l| l.to_string())
                })
                .collect(),
            None => values
                .subject
                .iter()
                .map(|&row| kept.source_row(row as usize).to_string())
                .collect(),
        });
        Ok(values)
    }

    /// The pseudo-observations of bound data at `times` in the data's unit,
    /// the engine of [`apply`](Self::apply). The specification's columns
    /// and horizons are not read.
    ///
    /// # Errors
    ///
    /// As [`engine::pseudo::estimate`](crate::engine::pseudo::estimate).
    pub fn fit_data(&self, data: &SurvData<'_>, times: &[f64]) -> Result<PseudoValues> {
        estimate(
            data,
            times,
            &PseudoOptions {
                target: *self.get_quantity(),
                method: *self.get_method(),
                timefix: *self.get_timefix(),
                max_influence_values: self.get_max_influence_values().copied(),
            },
        )
    }
}

impl PseudoValues {
    /// One row per subject and time: `subject`, the label of the subject,
    /// `group`, `time` and `value`.
    ///
    /// # Panics
    ///
    /// Never: the columns have one length and distinct names.
    #[must_use]
    pub fn to_table(&self) -> Table<'static> {
        let width = self.times.len();
        let n = self.subject.len();
        let label = |i: usize| {
            self.labels
                .as_ref()
                .map_or_else(|| self.subject[i].to_string(), |l| l[i].clone())
        };
        Table::builder()
            .col(
                "subject",
                (0..n * width)
                    .map(|k| label(k / width))
                    .collect::<Vec<String>>(),
            )
            .col(
                "group",
                (0..n * width)
                    .map(|k| u64::from(self.group[k / width]))
                    .collect::<Vec<u64>>(),
            )
            .col(
                "time",
                (0..n * width)
                    .map(|k| self.times[k % width])
                    .collect::<Vec<f64>>(),
            )
            .col("value", self.values.clone())
            .build()
            .expect("the columns have one length and distinct names")
    }
}

impl fmt::Display for PseudoValues {
    /// The size and the estimate of each group at the times.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Pseudo-observations of {} subjects at {} times, n = {} ({} used)",
            self.subject.len(),
            self.times.len(),
            self.n_rows,
            self.n_used
        )?;
        for g in &self.groups {
            write!(
                f,
                "\n  group {}: {} subjects, estimate",
                g.group, g.n_subjects
            )?;
            for e in &g.estimate {
                write!(f, " {e:.4}")?;
            }
        }
        Ok(())
    }
}

/// What is estimated at each time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum Target {
    /// The event-free probability, `pstate` of `survival::pseudo`. Every cause
    /// is the event.
    Survival,
    /// The cumulative incidence of a cause.
    CumulativeIncidence {
        /// The cause, from 1 to `n_codes`.
        cause: u32,
    },
    /// The restricted mean survival time up to the time, `auc` of
    /// `survival::pseudo`.
    RestrictedMean,
    /// The restricted mean time lost to a cause up to the time, the area under
    /// the cumulative incidence.
    RestrictedTimeLost {
        /// The cause, from 1 to `n_codes`.
        cause: u32,
    },
    /// The cumulative hazard of any event, the Nelson-Aalen estimate, `cumhaz`
    /// of `survival::pseudo` on a single-event fit.
    CumulativeHazard,
    /// The cumulative hazard of a cause, the transition from the event-free
    /// state to it, `cumhaz` of `survival::pseudo` on a competing-risks fit.
    CauseHazard {
        /// The cause, from 1 to `n_codes`.
        cause: u32,
    },
}

impl Target {
    pub(crate) fn cause(self) -> Option<u32> {
        match self {
            Self::CumulativeIncidence { cause }
            | Self::RestrictedTimeLost { cause }
            | Self::CauseHazard { cause } => Some(cause),
            _ => None,
        }
    }
}

/// How the pseudo-values are made.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum PseudoMethod {
    /// The infinitesimal jackknife, as `survival::pseudo`.
    #[default]
    InfinitesimalJackknife,
    /// The leave-one-out jackknife, as the `pseudo` package.
    Jackknife,
}

impl PseudoOptions {
    /// Options for a target, with the infinitesimal jackknife, `survival`'s tie
    /// rule and no bound on memory.
    #[must_use]
    pub fn new(target: Target) -> Self {
        Self {
            target,
            method: PseudoMethod::default(),
            timefix: TimeFix::default(),
            max_influence_values: None,
        }
    }
}

/// The estimate of one group at the times.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct GroupEstimate {
    pub(crate) group: u32,
    pub(crate) n_subjects: usize,
    pub(crate) estimate: Vec<f64>,
    pub(crate) beyond: Vec<bool>,
}

impl GroupEstimate {
    /// The caller's stratum code, 0 without a stratum column.
    #[must_use]
    pub const fn group(&self) -> u32 {
        self.group
    }

    /// The number of subjects.
    #[must_use]
    pub const fn n_subjects(&self) -> usize {
        self.n_subjects
    }

    /// The estimate at each time.
    #[must_use]
    pub fn estimate(&self) -> &[f64] {
        &self.estimate
    }

    /// Whether the time is after the last exit time of the group, so that the
    /// estimate is the curve's last value carried forward.
    #[must_use]
    pub fn beyond(&self) -> &[bool] {
        &self.beyond
    }
}

/// Pseudo-observations at a set of times.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct PseudoValues {
    pub(crate) times: Vec<f64>,
    pub(crate) group: Vec<u32>,
    pub(crate) subject: Vec<u32>,
    pub(crate) values: Vec<f64>,
    pub(crate) groups: Vec<GroupEstimate>,
    pub(crate) n_rows: usize,
    pub(crate) n_used: usize,
    /// The label of each subject, when the values come from a table.
    pub(crate) labels: Option<Vec<String>>,
}

impl PseudoValues {
    /// The times, ascending.
    #[must_use]
    pub fn times(&self) -> &[f64] {
        &self.times
    }

    /// The group of each subject, as in [`GroupEstimate::group`].
    #[must_use]
    pub fn group(&self) -> &[u32] {
        &self.group
    }

    /// The caller's label of each subject: the cluster column, else the id
    /// column, else the row number of the data. Subjects are in order of group,
    /// and in a group of label for the columns, and of row for rows.
    #[must_use]
    pub fn subject(&self) -> &[u32] {
        &self.subject
    }

    /// The pseudo-observations, row-major by subject and then time.
    #[must_use]
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// The estimate of each group.
    #[must_use]
    pub fn groups(&self) -> &[GroupEstimate] {
        &self.groups
    }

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
}

/// The rows of a regression on pseudo-observations: one row for each subject
/// and time.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Stacked {
    pub(crate) y: Vec<f64>,
    pub(crate) x: epistat_core::Matrix,
    pub(crate) cluster: Vec<u32>,
}

impl Stacked {
    /// The response, the pseudo-observations by subject and then time.
    #[must_use]
    pub fn y(&self) -> &[f64] {
        &self.y
    }

    /// The design: an intercept, then an indicator of each time after the
    /// first when the time is a factor, then the covariates.
    #[must_use]
    pub const fn x(&self) -> &epistat_core::Matrix {
        &self.x
    }

    /// The subject of each row, the cluster of the covariance.
    #[must_use]
    pub fn cluster(&self) -> &[u32] {
        &self.cluster
    }
}

impl PseudoValues {
    /// The number of subjects.
    #[must_use]
    pub fn n_subjects(&self) -> usize {
        self.subject.len()
    }

    /// The stacked rows for a regression on `covariates`, one row per subject
    /// in the order of [`subject`](Self::subject), without an intercept column.
    ///
    /// With `time_effects` and more than one time the design has an indicator
    /// for each time after the first, as `eventglm`'s `factor(time)`. Without
    /// it the times share the intercept.
    ///
    /// # Errors
    ///
    /// An input error when `covariates` does not have one row per subject or
    /// there are no times.
    pub fn stacked(
        &self,
        covariates: Option<MatRef<'_, f64>>,
        time_effects: bool,
    ) -> Result<Stacked> {
        let n = self.n_subjects();
        let k = self.times.len();
        check::non_empty("times", k)?;
        let q = covariates.map_or(0, |c| c.ncols());
        if let Some(c) = covariates
            && c.nrows() != n
        {
            if c.nrows() == 0 {
                return Err(Error::from(InputError::Empty { what: "covariates" }));
            }
            return Err(Error::from(InputError::Length {
                what: "covariates",
                expected: n,
                found: c.nrows(),
            }));
        }
        let t = if time_effects { k - 1 } else { 0 };
        let x = Mat::from_fn(n * k, 1 + t + q, |row, col| {
            let (subject, time) = (row / k, row % k);
            if col == 0 {
                1.0
            } else if col <= t {
                f64::from(u8::from(time == col))
            } else {
                covariates.map_or(0.0, |c| c[(subject, col - 1 - t)])
            }
        });
        Ok(Stacked {
            y: self.values.clone(),
            x: epistat_linalg::convert::to_matrix(x.as_ref())?,
            cluster: (0..n * k)
                .map(|row| {
                    u32::try_from(row / k).map_err(|_| {
                        Error::from(InputError::TooLarge {
                            what: "subjects",
                            limit: u64::from(u32::MAX),
                            found: n as u64,
                        })
                    })
                })
                .collect::<Result<_>>()?,
        })
    }

    /// The regression of the pseudo-observations on `covariates`, an
    /// intercept and, for several times, an effect of each time, by the
    /// estimating equations of `spec`, whose roles, terms and times are not
    /// read. See [`stacked`](Self::stacked) for the design and
    /// [`PseudoGlm::fit_data`] for the fit.
    ///
    /// # Errors
    ///
    /// As [`stacked`](Self::stacked) and [`PseudoGlm::fit_data`].
    pub fn regress(
        &self,
        covariates: Option<MatRef<'_, f64>>,
        time_effects: TimeEffects,
        spec: &PseudoGlm,
    ) -> core::result::Result<PseudoRegression, epistat_core::FitError<PseudoRegression, Error>>
    {
        let s = self.stacked(covariates, time_effects == TimeEffects::Factor)?;
        let x = epistat_linalg::convert::to_mat(&s.x);
        spec.fit_data(&regression::PseudoData::builder(x.as_ref(), &s.y, &s.cluster).build()?)
    }
}
