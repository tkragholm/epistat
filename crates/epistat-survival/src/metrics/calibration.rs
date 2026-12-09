//! Observed against predicted risk in groups of the predictions, as the
//! quantile groups of `riskRegression::plotCalibration`.
//!
//! [`estimate`] takes the predicted risk of the event by one time $t$ for every
//! row, sorts the rows into groups by the predicted risk, and for each group
//! returns the mean predicted risk and the observed risk by $t$: one minus the
//! Kaplan-Meier estimate in the group for single-event data, and the
//! Aalen-Johansen cumulative incidence of the cause when there is a competing
//! event. A well-calibrated prediction has the two equal in every group. The
//! observed risk of a group is the estimate of that group's own follow-up, so
//! censoring is allowed for by the estimator within the group and no weights
//! are needed. It is the same as weighting by the inverse probability of
//! censoring when the censoring distribution is estimated separately in each
//! group.
//!
//! The estimand in group $g$ is the risk $\Pr(T \le t \mid \text{row in } g)$, estimated by
//! $1 - \hat S_g(t)$ with $\hat S_g$ the Kaplan-Meier estimate of the group.
//!
//! # Groups
//!
//! [`Groups::Quantiles`] with $q$ groups cuts at the type 7 quantiles of the
//! predicted risks of the used rows at $0, 1/q, \dots, 1$, as `quantile(p, seq(0,
//! 1, 1/q))` does, drops repeated cut points, and puts a row with risk $r$ in
//! the group $(b_{k-1}, b_k]$, the first group also containing $b_0$, as
//! `cut(include.lowest = TRUE)` does. [`Groups::Breaks`] takes the cut points
//! from the caller. When the predictions take no more distinct values than
//! there are cut points, each distinct value is a group of its own. The
//! groups are those of [`epistat_stats::cut::Cut`], which the calibration of
//! a binary outcome in `epistat_glm::calibration` shares.
//!
//! # What is left out
//!
//! The confidence limits of the observed risk are not computed: neither
//! `plotCalibration` nor `Score` gives them. The calibration by pseudo-values, the
//! smoothed curve by nearest neighbours and the calibration slope and intercept
//! are in [`recalibration`](super::recalibration).
//!
//! # Differences from `riskRegression`
//!
//! - `plotCalibration` with few distinct predictions builds its groups from
//!   `factor(sort(p))`, which orders the predictions separately from the rows, so
//!   the observed risks are those of the wrong rows. The groups here are
//!   assigned to the rows they belong to. The R script of the test shows the
//!   misassignment.
//! - A group with no row is left out. `plotCalibration` returns a row of
//!   missing values.
//! - The predicted risks must lie in $[0, 1]$.
//! - `prodlim` returns a missing value for the observed risk of a group when
//!   the time is after the last time in the group, and so does this function,
//!   as `None`.
//!
//! # Errors of the computed numbers
//!
//! The mean predicted risk is a sum of at most $n$ terms in $[0, 1]$, so it has
//! the relative error $n\varepsilon$ in each implementation. The observed risk is a
//! product-limit estimate of at most $n$ factors, each with the relative error
//! of a division of two counts, so its absolute error is at most
//! $(n + 2)\varepsilon$ in each. Quantile cut points interpolate between two risks
//! with an error of a few $\varepsilon$, and a row exactly on a cut point is therefore
//! the one place where two implementations may disagree on the group: the test
//! data has none.
//!
//! # References
//!
//! 1. Gerds TA, Kattan MW. Medical Risk Prediction Models: With Ties to
//!    Machine Learning. Chapman and Hall/CRC, 2021. Chapter on calibration.
//! 2. Ozenne B, Sorensen AL, Scheike T, Torp-Pedersen C, Gerds TA.
//!    riskRegression: predicting the risk of an event using Cox regression
//!    models. R J 2017;9(2):440-60. doi:10.32614/RJ-2017-062
//! 3. Austin PC, Harrell FE, van Klaveren D. Graphical calibration curves and
//!    the integrated calibration index (ICI) for survival models. Stat Med
//!    2020;39(21):2714-42. doi:10.1002/sim.8570

use super::marginal::marginal_risk;
use super::prepare::sort_rows;
use crate::error::{Error, Result};
use crate::surv::SurvData;
use crate::timefix::TimeFix;
use core::fmt;

use epistat_core::{Diagnostics, Fitted, Glance, Horizon, InputError, Missing, Table};
use epistat_stats::cut::Cut;

use crate::bind::{self, Kept, Roles};
use crate::surv::Surv;

pub(crate) mod engine;
pub(crate) use engine::*;

epistat_core::spec! {
    /// Observed against predicted risk in groups of the predictions, as
    /// `riskRegression::plotCalibration`: the outcome and the column of
    /// predicted risk by name, the horizon and how the groups are formed.
    ///
    /// [`fit`](Self::fit) gives the [`CalibrationGroups`]. The groups have
    /// no default, since their number has no principled value. See the
    /// [module documentation](self).
    ///
    /// ```
    /// use epistat_core::Table;
    /// use epistat_survival::Surv;
    /// use epistat_survival::metrics::calibration::{Calibration, Groups};
    ///
    /// let data = Table::builder()
    ///     .col("time", [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    ///     .col("status", [1, 0, 1, 1, 0, 0])
    ///     .col("risk", [0.6, 0.5, 0.4, 0.3, 0.2, 0.1])
    ///     .build()?;
    /// let groups = Calibration::new(Surv::right("time", "status"), "risk", 4.0, Groups::Quantiles(2))
    ///     .fit(&data)?;
    /// assert_eq!(groups.groups().len(), 2);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct Calibration {
        required {
            /// The outcome: the exit time and the status.
            surv / get_surv: Surv, r _;
            /// The column of the predicted risk of the event by the horizon.
            predictions / get_predictions: String as into, r _;
            /// The time the risks are for.
            horizon / get_horizon: Horizon as into, r "times";
            /// How the rows are divided into groups.
            bins / get_bins: Groups, r "q";
        }
        optional {
            /// The rule that makes times equal when they differ by rounding
            /// error; exact by default, as `plotCalibration`.
            timefix / get_timefix: TimeFix = TimeFix::Exact, r _;
            /// What a null in a column a role reads does.
            missing / get_missing: Missing = Missing::Error, r _;
        }
        maybe {
            /// The event of interest when the status has several codes.
            cause / get_cause: u32, r "cause";
        }
    }
}

impl Calibration {
    /// The calibration groups of the predictions in `data`.
    ///
    /// # Errors
    ///
    /// An input error for a column that is missing, of the wrong kind or
    /// null, a horizon in a unit the outcome does not state, and the
    /// errors of [`fit_data`](Self::fit_data).
    pub fn fit(&self, data: &Table<'_>) -> Result<CalibrationGroups> {
        let roles = Roles {
            surv: Some(self.get_surv()),
            ..Roles::default()
        };
        let mut columns = roles.columns();
        columns.push(self.get_predictions());
        let kept = Kept::rows(data, &columns, *self.get_missing(), None)?;
        let table = kept.table(data);
        let bound = bind::bind(&roles, table, None)?;
        let risk =
            epistat_core::role::Role::new("predictions", self.get_predictions()).numeric(table)?;
        let time = crate::check::horizon_time(*self.get_horizon(), bound.unit())?;
        let mut groups = estimate(&bound.data()?, risk.values(), time, &self.options())?;
        kept.record(&mut groups.diagnostics);
        Ok(groups)
    }

    /// The calibration groups on bound data, the engine of
    /// [`fit`](Self::fit): `risk` has one value per row of `data`. The
    /// specification's columns are not read.
    ///
    /// # Errors
    ///
    /// As [`engine::metrics::calibration::estimate`](crate::engine::metrics::calibration::estimate).
    pub fn fit_data(&self, data: &SurvData<'_>, risk: &[f64]) -> Result<CalibrationGroups> {
        estimate(data, risk, *self.get_horizon(), &self.options())
    }

    fn options(&self) -> CalibrationOptions {
        CalibrationOptions {
            timefix: *self.get_timefix(),
            cause: self.get_cause().copied(),
            groups: self.get_bins().clone(),
        }
    }
}

impl Fitted for CalibrationGroups {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        Glance::new(self.n_rows, self.n_used)
    }

    /// One row per group: `lower`, `upper`, `n`, `predicted` and
    /// `observed`.
    fn to_table(&self) -> Table<'static> {
        let g = &self.groups;
        Table::builder()
            .col("lower", g.iter().map(|g| g.lower).collect::<Vec<f64>>())
            .col("upper", g.iter().map(|g| g.upper).collect::<Vec<f64>>())
            .col("n", g.iter().map(|g| g.n as u64).collect::<Vec<u64>>())
            .col(
                "predicted",
                g.iter().map(|g| g.predicted).collect::<Vec<f64>>(),
            )
            .col(
                "observed",
                epistat_core::Col::from_options(&g.iter().map(|g| g.observed).collect::<Vec<_>>()),
            )
            .build()
            .expect("the columns have one length and distinct names")
    }
}

impl fmt::Display for CalibrationGroups {
    /// The predicted and observed risk of each group.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Calibration at time {}, n = {} ({} used)",
            self.time, self.n_rows, self.n_used
        )?;
        for g in &self.groups {
            let observed = g
                .observed
                .map_or_else(|| "NA".to_owned(), |o| format!("{o:.4}"));
            write!(
                f,
                "\n[{}, {}]: n {}, predicted {:.4}, observed {observed}",
                g.lower, g.upper, g.n, g.predicted
            )?;
        }
        if !self.diagnostics.is_clean() {
            write!(f, "\n{}", self.diagnostics)?;
        }
        Ok(())
    }
}

/// How the rows are divided into groups.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum Groups {
    /// This many groups of about equal size, from the quantiles of the
    /// predictions. At least 1.
    Quantiles(usize),
    /// The cut points, which must cover every prediction.
    Breaks(Vec<f64>),
}

impl CalibrationOptions {
    /// The options with the given groups and the defaults of the others.
    #[must_use]
    pub fn new(groups: Groups) -> Self {
        Self {
            timefix: TimeFix::Exact,
            cause: None,
            groups,
        }
    }
}

/// One group of the predictions.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct RiskGroup {
    pub(crate) lower: f64,
    pub(crate) upper: f64,
    pub(crate) n: usize,
    pub(crate) predicted: f64,
    pub(crate) observed: Option<f64>,
}

impl RiskGroup {
    /// The lower cut point: the group holds risks above it, or at it for the
    /// first group. For a group of one distinct value, that value.
    #[must_use]
    pub const fn lower(&self) -> f64 {
        self.lower
    }

    /// The upper cut point, included. For a group of one distinct value, that
    /// value.
    #[must_use]
    pub const fn upper(&self) -> f64 {
        self.upper
    }

    /// The number of rows.
    #[must_use]
    pub const fn n(&self) -> usize {
        self.n
    }

    /// The mean predicted risk.
    #[must_use]
    pub const fn predicted(&self) -> f64 {
        self.predicted
    }

    /// The observed risk by the time, `None` when the time is after the last
    /// time in the group.
    #[must_use]
    pub const fn observed(&self) -> Option<f64> {
        self.observed
    }
}

/// The result of [`estimate`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct CalibrationGroups {
    pub(crate) time: f64,
    pub(crate) breaks: Vec<f64>,
    pub(crate) groups: Vec<RiskGroup>,
    pub(crate) n_rows: usize,
    pub(crate) n_used: usize,
    /// The rows left out and the acceptances in force.
    diagnostics: Diagnostics,
}

impl CalibrationGroups {
    /// The time the risks are for.
    #[must_use]
    pub const fn time(&self) -> f64 {
        self.time
    }

    /// The cut points, ascending. Empty when each distinct prediction is a
    /// group.
    #[must_use]
    pub fn breaks(&self) -> &[f64] {
        &self.breaks
    }

    /// The groups with at least one row, by ascending risk.
    #[must_use]
    pub fn groups(&self) -> &[RiskGroup] {
        &self.groups
    }

    /// The number of rows given.
    #[must_use]
    pub const fn n_rows(&self) -> usize {
        self.n_rows
    }

    /// The number of rows of positive weight.
    #[must_use]
    pub const fn n_used(&self) -> usize {
        self.n_used
    }
}
