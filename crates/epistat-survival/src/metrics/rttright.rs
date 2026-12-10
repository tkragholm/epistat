//! Redistribute-to-the-right weights, as `survival::rttright`.
//!
//! [`estimate`] gives every row a weight at each chosen time such that the
//! weighted mean of any function of the status at that time is the
//! Kaplan-Meier estimate (or, with several event codes, the Aalen-Johansen
//! estimate) of its expectation. A row that is censored before the time has
//! weight 0, and its weight has gone to the rows to its right, in proportion
//! to their own weights. The weights turn a censored sample into a complete
//! one: a regression, a mean or a score computed with them needs no further
//! allowance for censoring.
//!
//! # Method
//!
//! Let $G$ be the Kaplan-Meier estimate of the censoring distribution of a
//! stratum, $G(t-)$ its value just before $t$, and $w_i$ the case weight of
//! row $i$, divided by the total weight of its stratum when
//! [`RttrightOptions::renorm`] is set. For a row with time $T_i$ and a
//! reporting time $t$ the weight is
//!
//! $$
//! \begin{cases}
//! w_i / G(\min(T_i, t)-) & \text{if row } i \text{ had an event, or } T_i \ge t \cr
//! 0 & \text{if row } i \text{ was censored before } t.
//! \end{cases}
//! $$
//!
//! Without a reporting time the weights are those of the end of follow-up:
//! $w_i / G(T_i-)$ for a row with an event and 0 for a row without. The
//! weights of a stratum sum to the stratum's total at every time, so a
//! weighted mean over the stratum is a mean of a complete sample. The
//! weights estimate nothing by themselves and carry no variance: the
//! estimand and the variance are those of the estimator they are used in.
//!
//! A death and a censoring at one time are ordered with the death first: the
//! censoring is in the risk set of nobody who died at that time, and it does
//! not count in $G(t-)$ for that time. `survival` makes this so by moving
//! every censoring time right by half the smallest gap between times.
//!
//! # What is supported
//!
//! Right-censored data with one or several event codes, case weights and
//! strata. Rows of weight 0 have weight 0 in the result, and do not enter the
//! censoring distribution.
//!
//! # Counting-process data
//!
//! With a start column the data must have an id column, the rows of a subject
//! must follow each other without gap or overlap, every subject must start at
//! the same time $s$, and a subject's rows must have one case weight. Only a
//! subject's last row may end in an event, and the last row says whether the
//! subject was censored. `rttright` accepts the same data, and `survcheck`
//! finds none of its flags. The subject is the unit: it is what is divided by
//! in `renorm`, and the censoring distribution is that of the subjects' last
//! rows. The weight of a subject at a reporting time $t$ goes to one of its
//! rows, the one with $\text{start} < t \le \text{stop}$ when the subject was still under
//! follow-up at `t`, and the last row when it had an event before `t`. The
//! other rows have weight 0. Without a reporting time, only the last row of a
//! subject with an event has a weight. A reporting time must be after $s$.
//!
//! `rttright` in `survival` 3.8-12 is wrong for these data with reporting times:
//! its branch for counting-process data selects the last row of each subject
//! with `Y[, 2] > 0`, which is the stop time, where the status `Y[, 3]` is
//! meant. Every last row then has a weight, and the weights of a column sum to
//! more than 1 whenever a subject is censored before the time, or has a last
//! row that starts at or after the time but stops later. The weights without
//! reporting times use the status and are right. The R script reproduces both
//! defects, and the test asserts them.
//!
//! # Errors of the computed numbers
//!
//! $G$ is a product of at most $m$ factors, each rounded once, and the
//! reciprocal of a value of $G$ is formed once, so a weight differs from the
//! exact value by a relative error of at most $(m + 3)\varepsilon$, where $m$ is the
//! number of distinct censoring times of its stratum. Dividing by the total
//! weight adds $n\varepsilon$ for a sum of $n$ weights.
//!
//! # References
//!
//! 1. Therneau TM. A Package for Survival Analysis in R. R package `survival`
//!    3.8: `rttright` and its help page.
//! 2. Efron B. The two sample problem with censored data. In: Proceedings of
//!    the Fifth Berkeley Symposium on Mathematical Statistics and
//!    Probability, vol. 4, 1967, p. 831-853. The redistribution to the right.
//! 3. Gerds TA, Kattan MW, Schumacher M, Yu C. Estimating a time-dependent
//!    concordance index for survival prediction models with covariate
//!    dependent censoring. Stat Med 2013;32(13):2173-84.
//!    doi:10.1002/sim.5681

#![expect(
    clippy::float_cmp,
    reason = "a common start and a case weight are equal when they are the same value"
)]

use core::fmt;

use epistat_core::role::Weights;
use epistat_core::{CodeOrder, Horizon, InputError, Missing, Table};
use epistat_linalg::Mat;

use crate::bind::{self, Kept, Roles};
use crate::surv::Surv;

use super::censoring::CensoringKm;
use crate::error::{Error, Result};
use crate::surv::SurvData;
use crate::timefix::TimeFix;

pub(crate) mod engine;
pub(crate) use engine::*;

epistat_core::spec! {
    /// Redistribute-to-the-right weights, R's `rttright(Surv(time, status)
    /// ~ strata, data, weights, times, renorm, id)`: the outcome, the
    /// strata, the weights and the subject by column name, and the times.
    ///
    /// [`apply`](Self::apply) gives the [`RttrightWeights`], one row per
    /// row of the table. See the [module documentation](self).
    ///
    /// ```
    /// use epistat_core::Table;
    /// use epistat_survival::Surv;
    /// use epistat_survival::metrics::rttright::Rttright;
    ///
    /// let data = Table::builder()
    ///     .col("time", [1.0, 2.0, 3.0, 4.0])
    ///     .col("status", [1, 0, 1, 0])
    ///     .build()?;
    /// let w = Rttright::new(Surv::right("time", "status")).apply(&data)?;
    /// assert_eq!(w.weights().n_rows(), 4);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct Rttright {
        required {
            /// The outcome: the exit time, the entry time for
            /// counting-process data, and the status.
            surv / get_surv: Surv, r "formula";
        }
        optional {
            /// Whether the case weights of each stratum are divided by
            /// their total.
            renorm / get_renorm: bool = true, r "renorm";
            /// The rule that makes times equal when they differ by rounding
            /// error; `survival::aeqSurv`'s by default.
            timefix / get_timefix: TimeFix = TimeFix::default(), r "timefix";
            /// What a null in a column a role reads does. A row left out
            /// has weight 0.
            missing / get_missing: Missing = Missing::Error, r "na.action";
            /// The order in which the strata and subjects are numbered.
            code_order / get_code_order: CodeOrder = CodeOrder::Natural, r _;
        }
        maybe {
            /// The times the weights are for; the end of follow-up without
            /// them.
            horizons / get_horizons: Vec<Horizon> as list, r "times";
            /// The event code when the status has several.
            cause / get_cause: u32, r _;
            /// The column of the strata.
            strata / get_strata: String as into, r "formula";
            /// The column of the case weights and what they mean.
            weights / get_weights: Weights as into, r "weights";
            /// The column of the subject, for counting-process data.
            id / get_id: String as into, r "id";
        }
    }
}

impl Rttright {
    /// The weights of every row of `data`.
    ///
    /// # Errors
    ///
    /// An input error for a column that is missing, of the wrong kind or
    /// null, a horizon in a unit the outcome does not state, and the errors
    /// of [`fit_data`](Self::fit_data).
    pub fn apply(&self, data: &Table<'_>) -> Result<RttrightWeights> {
        let roles = Roles {
            surv: Some(self.get_surv()),
            cause: self.get_cause().copied(),
            weights: self.get_weights(),
            strata: self.get_strata().map(String::as_str),
            id: self.get_id().map(String::as_str),
            order: *self.get_code_order(),
            ..Roles::default()
        };
        let kept = Kept::rows(data, &roles.columns(), *self.get_missing(), None)?;
        let bound = bind::bind(&roles, kept.table(data), None)?;
        let times = self
            .get_horizons()
            .map(|h| bind::horizon_times(h, bound.unit()))
            .transpose()?;
        let kept_weights = estimate(&bound.data()?, times.as_deref(), &self.options())?;
        if kept.dropped() == 0 {
            return Ok(kept_weights);
        }
        let mut position = vec![None; data.n_rows()];
        for i in 0..kept_weights.weights.n_rows() {
            position[kept.source_row(i)] = Some(i);
        }
        let weights = epistat_core::Matrix::from_fn(
            data.n_rows(),
            kept_weights.weights.n_columns(),
            |i, j| {
                position[i]
                    .and_then(|k| kept_weights.weights.get(k, j))
                    .unwrap_or(0.0)
            },
        )?;
        Ok(RttrightWeights {
            weights,
            n_rows: data.n_rows(),
            n_used: kept_weights.n_used,
        })
    }

    /// The weights on bound data, the engine of [`apply`](Self::apply).
    /// The specification's columns are not read, and its horizons are
    /// times in the unit of the data.
    ///
    /// # Errors
    ///
    /// As [`engine::metrics::rttright::estimate`](crate::engine::metrics::rttright::estimate).
    pub fn fit_data(&self, data: &SurvData<'_>) -> Result<RttrightWeights> {
        let times = self
            .get_horizons()
            .map(|h| bind::horizon_times(h, None))
            .transpose()?;
        estimate(data, times.as_deref(), &self.options())
    }

    fn options(&self) -> RttrightOptions {
        RttrightOptions {
            timefix: *self.get_timefix(),
            renorm: *self.get_renorm(),
        }
    }
}

impl fmt::Display for RttrightWeights {
    /// The shape of the weights.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Redistribute-to-the-right weights: {} rows ({} used), {} times",
            self.n_rows,
            self.n_used,
            self.weights.n_columns()
        )
    }
}

impl RttrightWeights {
    /// One row per row of the data: `row`, then `weight_1`, `weight_2` and
    /// so on, one per time.
    ///
    /// # Panics
    ///
    /// Never: the columns have one length and distinct names.
    #[must_use]
    pub fn to_table(&self) -> Table<'static> {
        let n = self.weights.n_rows();
        let mut builder = Table::builder().col("row", (0..n as u64).collect::<Vec<u64>>());
        for (j, column) in self.weights.columns().enumerate() {
            builder = builder.col(format!("weight_{}", j + 1), column.collect::<Vec<f64>>());
        }
        builder
            .build()
            .expect("the columns have one length and distinct names")
    }
}

impl Default for RttrightOptions {
    fn default() -> Self {
        Self {
            timefix: TimeFix::default(),
            renorm: true,
        }
    }
}

/// The result of [`estimate`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct RttrightWeights {
    pub(crate) weights: epistat_core::Matrix,
    pub(crate) n_rows: usize,
    pub(crate) n_used: usize,
}

impl RttrightWeights {
    /// The weights, one row per row of the data and one column per reporting
    /// time, or one column when no time was given. Rows of weight 0 have
    /// weight 0.
    #[must_use]
    pub const fn weights(&self) -> &epistat_core::Matrix {
        &self.weights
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

/// The rows of one subject, in time order, and what its last row says.
struct Subject {
    /// The rows, ascending by stop and then start.
    rows: Vec<u32>,
    stratum: usize,
    weight: f64,
}

/// The weights of counting-process data, see the module documentation.
fn counting(
    data: &SurvData<'_>,
    times: Option<&[f64]>,
    opts: &RttrightOptions,
) -> Result<RttrightWeights> {
    let surv = data.followup();
    let (start, stop, status) = (
        surv.start().expect("counting data has a start column"),
        surv.stop(),
        surv.status(),
    );
    let ids = data.id().ok_or_else(|| {
        Error::missing("data with delayed entry needs an id column, as rttright does")
    })?;
    if data.istate().is_some() {
        return Err(Error::not_applicable(
            "rttright is for one starting state: the data has an istate column",
        ));
    }
    let check = crate::survcheck::check(data)?;
    check.enforce(crate::survcheck::Policy::Strict)?;
    if !check.gap.rows.is_empty() {
        return Err(Error::order(format!(
            "a subject has a gap between rows, first at row {}; rttright refuses data that              survcheck flags",
            check.gap.rows[0]
        )));
    }
    let n = data.n_rows();
    let n_ids = data.n_ids();
    let mut by_id: Vec<Subject> = (0..n_ids)
        .map(|_| Subject {
            rows: Vec::new(),
            stratum: 0,
            weight: 0.0,
        })
        .collect();
    for row in 0..n {
        by_id[ids[row] as usize]
            .rows
            .push(u32::try_from(row).expect("the builder limits rows to u32::MAX"));
    }
    let case_weight = |r: u32| data.weight().map_or(1.0, |c| c[r as usize]);
    let stratum_of = |r: u32| data.stratum().map_or(0, |s| s[r as usize] as usize);
    let mut common_start: Option<f64> = None;
    for subject in &mut by_id {
        subject.rows.sort_unstable_by(|&a, &b| {
            stop[a as usize]
                .total_cmp(&stop[b as usize])
                .then(start[a as usize].total_cmp(&start[b as usize]))
                .then(a.cmp(&b))
        });
        let first = subject.rows[0];
        let s = start[first as usize];
        if *common_start.get_or_insert(s) != s {
            return Err(Error::not_applicable(
                "subjects start at different times; rttright needs one common start",
            ));
        }
        if subject.rows[..subject.rows.len() - 1]
            .iter()
            .any(|&r| status[r as usize] != 0)
        {
            return Err(Error::order(format!(
                "a row that is not the last of its subject ends in an event, near row {};                  only the last row of a subject may",
                subject.rows[0]
            )));
        }
        subject.weight = case_weight(first);
        subject.stratum = stratum_of(first);
        if subject
            .rows
            .iter()
            .any(|&r| case_weight(r) != subject.weight || stratum_of(r) != subject.stratum)
        {
            return Err(Error::inconsistent(format!(
                "a subject has several case weights or strata, near row {}",
                subject.rows[0]
            )));
        }
    }
    let origin = common_start.expect("there is at least one row");
    if let Some(times) = times
        && let Some(t) = times.iter().find(|&&t| t <= origin)
    {
        return Err(Error::value(format!(
            "the reporting time {t} is not after the common start {origin}"
        )));
    }
    let n_columns = times.map_or(1, <[f64]>::len);
    let mut weights = Mat::<f64>::zeros(n, n_columns);
    let n_strata = data.n_strata().max(1);
    let mut members: Vec<Vec<usize>> = vec![Vec::new(); n_strata];
    for (id, subject) in by_id.iter().enumerate() {
        if subject.weight > 0.0 {
            members[subject.stratum].push(id);
        }
    }
    for subjects in &mut members {
        if subjects.is_empty() {
            continue;
        }
        let end_of = |id: usize| {
            *by_id[id]
                .rows
                .last()
                .expect("a subject has at least one row") as usize
        };
        subjects.sort_unstable_by(|&a, &b| {
            stop[end_of(a)]
                .total_cmp(&stop[end_of(b)])
                .then(end_of(a).cmp(&end_of(b)))
        });
        let time: Vec<f64> = subjects.iter().map(|&id| stop[end_of(id)]).collect();
        let censored: Vec<bool> = subjects.iter().map(|&id| status[end_of(id)] == 0).collect();
        let mut w: Vec<f64> = subjects.iter().map(|&id| by_id[id].weight).collect();
        if opts.renorm {
            let total: f64 = w.iter().sum();
            if !total.is_finite() {
                return Err(Error::value(
                    "the case weights of a stratum sum to more than a double can hold",
                ));
            }
            for value in &mut w {
                *value /= total;
            }
        }
        let g = CensoringKm::new(&time, &censored, &w, true);
        for (k, &id) in subjects.iter().enumerate() {
            let rows = &by_id[id].rows;
            let last = *rows.last().expect("a subject has at least one row") as usize;
            let event = !censored[k];
            let g_end = g.before(time[k]);
            match times {
                None => {
                    if event {
                        weights[(last, 0)] = w[k] / g_end;
                    }
                }
                Some(times) => {
                    for (j, &t) in times.iter().enumerate() {
                        let g_t = g.before(t);
                        if time[k] >= t {
                            // Under follow-up at t: the row that covers t.
                            let covering = rows
                                .iter()
                                .copied()
                                .find(|&r| start[r as usize] < t && stop[r as usize] >= t)
                                .expect("chained rows cover every time after the start");
                            weights[(covering as usize, j)] = if event {
                                w[k] / g_end.max(g_t)
                            } else {
                                w[k] / g_t
                            };
                        } else if event {
                            weights[(last, j)] = w[k] / g_end.max(g_t);
                        }
                    }
                }
            }
        }
    }
    Ok(RttrightWeights {
        weights: epistat_linalg::convert::to_matrix(weights.as_ref())?,
        n_rows: n,
        n_used: data.n_used(),
    })
}
