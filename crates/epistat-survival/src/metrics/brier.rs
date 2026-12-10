//! The Brier score and its R-squared at chosen times, as `survival::brier`.
//!
//! [`estimate`] takes the predicted probability of the event by each time, for
//! every row, and returns the censoring-weighted mean squared difference
//! between that probability and the outcome, with the same for a model that
//! predicts the Kaplan-Meier estimate to everyone, and the ratio of the two.
//! The predictions are supplied: for a Cox model they are one minus the
//! survival curves of [`cox::predict::survfit`](crate::cox::predict::survfit)
//! read at the times.
//!
//! # Method
//!
//! Let $T_i$ be the time of row $i$, $d_i$ its status (1 for the event, 0 for
//! censored), $w_i$ its case weight divided by the total weight, $p_i(t)$ its
//! predicted probability of the event by $t$ and $p_0(t)$ one minus the
//! Kaplan-Meier estimate of survival. $G$ is the Kaplan-Meier estimate of the
//! censoring distribution, weighted by $w$. At time $t$ a row is given the
//! weight $v_i$ and the squared error $e_i$,
//!
//! $$
//! v_i = \begin{cases}
//! 0 & T_i < t \text{ and } d_i = 0 \cr
//! w_i / G\bigl(\min(T_i, t)\bigr) & \text{otherwise}
//! \end{cases}
//! \qquad
//! e_i = \begin{cases}
//! p_i(t)^2 & T_i > t \cr
//! \bigl(d_i - p_i(t)\bigr)^2 & T_i \le t
//! \end{cases}
//! $$
//!
//! and the score is $B(t) = \sum_i v_i e_i / \sum_i v_i$. The score of the
//! Kaplan-Meier model, $B_0(t)$, is the same with $p_0$ in place of $p_i$,
//! $R^2 = 1 - B(t) / B_0(t)$ (`rsquared`), and
//! $n_{\mathrm{eff}} = 1 / \sum_i v_i^2$ (`eff_n`) is the number of
//! rows that equal weights would have to carry for the same variance of the
//! weighted mean. `survival` calls this the effective sample size.
//!
//! The estimand is the expected squared difference between the event
//! indicator by $t$ and the predicted probability, $\mathbb{E}\bigl[(\mathbf{1}(T \le t) - p(t))^2\bigr]$,
//! with inverse probability of censoring weights $v_i$ for the censored
//! rows. No variance of $B(t)$ is estimated.
//!
//! With `ties`, every censoring time is moved right by half the smallest gap
//! between distinct times before the censoring distribution is estimated, and
//! everything above uses the moved times. A death and a censoring at one time
//! are then ordered with the death first, and a row censored at exactly `t` is
//! counted as still at risk beyond `t`. Without it the times are used as they
//! are, a row censored at `t` counts at `t` with outcome 0, and the censoring
//! distribution is the plain Kaplan-Meier estimate.
//!
//! # What is supported
//!
//! Right-censored data with one event code and case weights. A start column
//! is accepted with an id column, one row per subject and one common start
//! time: the start then only says when follow-up began, and the score is that of
//! the follow-up to the stop. `survival::brier` also accepts a subject on
//! several rows, with an id, but takes every row for a subject, so a subject
//! split into two rows is counted twice and the censoring distribution sees
//! the split as a censoring. That is wrong whatever the model, the R script
//! shows it, and such data is an error here. Strata are not part of the score:
//! the censoring distribution is estimated over all rows, as in `brier`.
//! `brier` can also use the Efron approximation for the baseline of a Cox
//! model fitted with it (`efron = TRUE`), which is not offered here since the
//! predictions are the caller's.
//!
//! # Errors of the computed numbers
//!
//! $G$ is a product of at most $m$ rounded factors, so a weight has a relative
//! error of at most $(m + 3)\varepsilon$. The score is a ratio of two sums of $n$
//! non-negative terms, each with that error, so $B$ has a relative error of at
//! most $\bigl(2(m + 3) + 2n\bigr)\varepsilon$ including a second implementation's, and
//! `rsquared` inherits it multiplied by $(B / B_0) / (1 - B / B_0)$.
//!
//! # References
//!
//! 1. Therneau TM. A Package for Survival Analysis in R. R package `survival`
//!    3.8: `brier` and its help page.
//! 2. Graf E, Schmoor C, Sauerbrei W, Schumacher M. Assessment and comparison
//!    of prognostic classification schemes for survival data. Stat Med
//!    1999;18(17-18):2529-45.
//!    doi:10.1002/(SICI)1097-0258(19990915/30)18:17/18<2529::AID-SIM274>3.0.CO;2-5
//! 3. Gerds TA, Schumacher M. Consistent estimation of the expected BrierScore
//!    score in general survival models with right-censored event times.
//!    Biom J 2006;48(6):1029-40. doi:10.1002/bimj.200610301

use core::fmt;

use epistat_core::role::Weights;
use epistat_core::{Diagnostics, Fitted, Glance, Horizon, InputError, Missing, Table};
use epistat_linalg::MatRef;
use rayon::prelude::*;

use crate::bind::{self, Kept, Roles};
use crate::surv::Surv;

use super::censoring::CensoringKm;
use super::prepare::{check_common_start, check_shape};
use crate::error::{Error, Result};
use crate::order::sort_by_key;
use crate::surv::SurvData;
use crate::timefix::TimeFix;

pub(crate) mod engine;
pub(crate) use engine::*;

epistat_core::spec! {
    /// The Brier score of predicted risks at chosen times, with the score
    /// of the Kaplan-Meier model and the explained share, R's
    /// `brier(fit, times, ties)`: the outcome and one column of predicted
    /// risk per time by name.
    ///
    /// [`fit`](Self::fit) gives a [`BrierScore`]. Column `k` of
    /// [`predictions`](Self::predictions) holds each row's probability of
    /// the event by horizon `k`. See the [module documentation](self).
    ///
    /// ```
    /// use epistat_core::Table;
    /// use epistat_survival::Surv;
    /// use epistat_survival::metrics::brier::Brier;
    ///
    /// let data = Table::builder()
    ///     .col("time", [1.0, 2.0, 3.0, 4.0, 5.0])
    ///     .col("status", [1, 0, 1, 1, 0])
    ///     .col("risk3", [0.6, 0.5, 0.4, 0.3, 0.2])
    ///     .build()?;
    /// let score = Brier::new(Surv::right("time", "status"), [3.0], ["risk3"]).fit(&data)?;
    /// assert_eq!(score.brier().len(), 1);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct Brier {
        required {
            /// The outcome: the exit time, the entry time when every
            /// subject starts at one time, and the status.
            surv / get_surv: Surv, r "fit";
            /// The times the score is read at.
            horizons / get_horizons: Vec<Horizon> as list, r "times";
            /// The columns of predicted risk, one per horizon, in order.
            predictions / get_predictions: Vec<String> as list, r "fit";
        }
        optional {
            /// How a censoring time tied with an event time is ordered.
            ties / get_ties: CensoringTies = CensoringTies::Shift, r "ties";
            /// The rule that makes times equal when they differ by rounding
            /// error; `survival::aeqSurv`'s by default.
            timefix / get_timefix: TimeFix = TimeFix::default(), r _;
            /// What a null in a column a role reads does.
            missing / get_missing: Missing = Missing::Error, r _;
        }
        maybe {
            /// The event code scored when the status has several, the other
            /// codes censored.
            cause / get_cause: u32, r _;
            /// The column of the case weights and what they mean.
            weights / get_weights: Weights as into, r _;
            /// The column of the subject, for an outcome with an entry
            /// column.
            id / get_id: String as into, r _;
        }
    }
}

impl Brier {
    /// The Brier score of the predictions in `data`.
    ///
    /// # Errors
    ///
    /// An input error for a column that is missing, of the wrong kind or
    /// null, a horizon in a unit the outcome does not state, a number of
    /// prediction columns other than of horizons, and the errors of
    /// [`fit_data`](Self::fit_data).
    pub fn fit(&self, data: &Table<'_>) -> Result<BrierScore> {
        let roles = Roles {
            surv: Some(self.get_surv()),
            cause: self.get_cause().copied(),
            weights: self.get_weights(),
            id: self.get_id().map(String::as_str),
            ..Roles::default()
        };
        if self.get_predictions().len() != self.get_horizons().len() {
            return Err(InputError::Length {
                what: "predictions",
                expected: self.get_horizons().len(),
                found: self.get_predictions().len(),
            }
            .into());
        }
        let mut columns = roles.columns();
        columns.extend(self.get_predictions().iter().map(String::as_str));
        let kept = Kept::rows(data, &columns, *self.get_missing(), None)?;
        let table = kept.table(data);
        let bound = bind::bind(&roles, table, None)?;
        let predicted = bind::matrix(table, "predictions", self.get_predictions())?;
        let times = bind::horizon_times(self.get_horizons(), bound.unit())?;
        let mut score = estimate(&bound.data()?, predicted.as_ref(), &times, &self.options())?;
        kept.record(&mut score.diagnostics);
        Ok(score)
    }

    /// The Brier score on bound data, the engine of [`fit`](Self::fit):
    /// `predicted` has one row per row of `data` and one column per
    /// horizon, each a time in the unit of the data. The specification's
    /// columns are not read.
    ///
    /// # Errors
    ///
    /// As [`engine::metrics::brier::estimate`](crate::engine::metrics::brier::estimate).
    pub fn fit_data(&self, data: &SurvData<'_>, predicted: MatRef<'_, f64>) -> Result<BrierScore> {
        let times = bind::horizon_times(self.get_horizons(), None)?;
        estimate(data, predicted, &times, &self.options())
    }

    fn options(&self) -> BrierOptions {
        BrierOptions {
            timefix: *self.get_timefix(),
            ties: *self.get_ties(),
        }
    }
}

impl Fitted for BrierScore {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        Glance::new(self.n_rows, self.n_used)
    }

    /// One row per time: `time`, `brier`, `null_brier`, `rsquared`, `p0`
    /// and `eff_n`.
    fn to_table(&self) -> Table<'static> {
        Table::builder()
            .col("time", self.times.clone())
            .col("brier", self.brier.clone())
            .col("null_brier", self.null_brier.clone())
            .col("rsquared", epistat_core::Col::from_options(&self.rsquared))
            .col("p0", self.p0.clone())
            .col("eff_n", self.eff_n.clone())
            .build()
            .expect("the columns have one length and distinct names")
    }
}

impl fmt::Display for BrierScore {
    /// The score of the predictions and of the Kaplan-Meier model at each
    /// time.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Brier score, n = {} ({} used)", self.n_rows, self.n_used)?;
        for k in 0..self.times.len() {
            write!(
                f,
                "\ntime {}: {:.4} (Kaplan-Meier {:.4})",
                self.times[k], self.brier[k], self.null_brier[k]
            )?;
        }
        if !self.diagnostics.is_clean() {
            write!(f, "\n{}", self.diagnostics)?;
        }
        Ok(())
    }
}

/// How a censoring time tied with an event time is ordered, `ties` of
/// `brier`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum CensoringTies {
    /// The censoring times move right by half the smallest gap between
    /// times, so a row censored at an event time is at risk at it, as
    /// `ties = TRUE`.
    #[default]
    Shift,
    /// The times stay as they are, as `ties = FALSE`.
    Keep,
}

impl Default for BrierOptions {
    fn default() -> Self {
        Self {
            timefix: TimeFix::default(),
            ties: CensoringTies::Shift,
        }
    }
}

/// The result of [`estimate`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct BrierScore {
    pub(crate) times: Vec<f64>,
    pub(crate) brier: Vec<f64>,
    pub(crate) null_brier: Vec<f64>,
    pub(crate) rsquared: Vec<Option<f64>>,
    pub(crate) p0: Vec<f64>,
    pub(crate) eff_n: Vec<f64>,
    pub(crate) n_rows: usize,
    pub(crate) n_used: usize,
    /// The rows left out and the acceptances in force.
    diagnostics: Diagnostics,
}

impl BrierScore {
    /// The times, as given.
    #[must_use]
    pub fn times(&self) -> &[f64] {
        &self.times
    }

    /// The Brier score of the predictions at each time.
    #[must_use]
    pub fn brier(&self) -> &[f64] {
        &self.brier
    }

    /// The Brier score of the Kaplan-Meier model at each time.
    #[must_use]
    pub fn null_brier(&self) -> &[f64] {
        &self.null_brier
    }

    /// `1 - brier / null_brier`, `None` where the Kaplan-Meier model has score 0.
    #[must_use]
    pub fn rsquared(&self) -> &[Option<f64>] {
        &self.rsquared
    }

    /// One minus the Kaplan-Meier estimate of survival at each time,
    /// `detail = TRUE` of `brier`.
    #[must_use]
    pub fn p0(&self) -> &[f64] {
        &self.p0
    }

    /// The effective sample size at each time.
    #[must_use]
    pub fn eff_n(&self) -> &[f64] {
        &self.eff_n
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

/// One minus the weighted Kaplan-Meier estimate at each of `times`, with
/// events before censorings at a tied time. `time` is ascending. The estimate
/// is the product limit of the events, which [`CensoringKm`] computes for the
/// flag it is given, here the event.
fn km_risk(time: &[f64], event: &[bool], weight: &[f64], times: &[f64]) -> Vec<f64> {
    let km = CensoringKm::new(time, event, weight, false);
    times.iter().map(|&t| 1.0 - km.at(t)).collect()
}
