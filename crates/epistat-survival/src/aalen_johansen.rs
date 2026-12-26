//! The Aalen-Johansen estimator of cumulative incidence under competing risks,
//! with weights, groups and delayed entry, its infinitesimal jackknife standard
//! errors, and a clustered bootstrap of the incidence in two arms over many
//! cells.
//!
//! # Algorithm
//!
//! Within a group, let $t_1 < t_2 < \dots$ be the distinct exit times. At $t$ let
//! $Y(t)$ be the weight at risk just before $t$, $d_k(t)$ the weight of events
//! of cause $k$ at $t$ and $d(t) = \sum_k d_k(t)$. The estimand is the
//! cumulative incidence $F_k(t) = \Pr(T \le t, \text{cause} = k)$ of each cause
//! $k$, with $T$ the time to the first event of any cause. The event-free
//! probability $S$ and the cumulative incidence $F_k$ advance by
//!
//! $$
//! \begin{aligned}
//! F_k(t) &= F_k(t^-) + S(t^-)\thinspace\frac{d_k(t)}{Y(t)} \cr
//! S(t) &= S(t^-)\left(1 - \frac{d(t)}{Y(t)}\right)
//! \end{aligned}
//! $$
//!
//! starting from $S = 1$ and $F_k = 0$ \[1\]\[2\]. Each cause increment is weighted by
//! the event-free probability just before the time, not at it, which is what
//! separates the estimator from one minus the Kaplan-Meier estimate when
//! competing causes are present. A time with nobody at risk moves nothing.
//! Times that carry only censoring appear in the output and leave the
//! probabilities unchanged.
//!
//! Without delayed entry the weight at risk is the weight of everyone who has
//! not yet left, a reverse cumulative sum over the distinct times. With entry
//! times a row is at risk on $(\text{entry}, \text{time}]$, so at $t$ the risk set is
//! everyone who entered strictly before $t$ less everyone who left strictly
//! before it. A running balance over the merged entry and exit times gives both
//! terms: the changes at each distinct time are summed, and the balance is read
//! before they are added, which makes the entry inequality strict and the exit
//! inequality inclusive.
//!
//! Rows are ordered by group and time with a stable sort, so rows tied on both
//! are summed in input order and the result does not depend on the number of
//! threads. Times are compared for exact equality once the tie rule below has
//! been applied.
//!
//! # Input
//!
//! [`AalenJohansen::fit_data`] and [`bootstrap`] take a [`SurvData`]. It supplies the exit
//! time (`stop`), the status, the optional entry time (`start`) and the
//! weight. The groups of [`AalenJohansen::fit_data`] and [`variance`] are an argument, with
//! the caller's group codes carried into the output, and not the stratum
//! column of the data, which holds the baseline strata of a regression and is
//! refused here. Status 0 is censoring and a code from 1 to `n_codes` is a
//! cause. The estimate has a column for every code, observed or not, as
//! `survfit` has a level for every level of a factor status. The tie rule of
//! `survival::aeqSurv` is applied to the times first and is the default, as in
//! `survfit`. [`AalenJohansenOptions::timefix`] and [`BootstrapOptions::timefix`]
//! change it, and `TimeFix::Exact` compares times exactly.
//!
//! Rows of weight 0 are not used. [`Curves::n_rows`] counts every row,
//! as `n` of `survfit` does, and [`Curves::n_used`] those of positive weight. A
//! time carried only by rows of weight 0 does not appear in the output.
//!
//! # Agreement with R
//!
//! The estimate, the weight at risk, the number at risk and the number of events
//! at each distinct exit time are those of `survival::survfit` on a factor
//! status (`pstate`, `n.risk`, `n.event`), with case weights, groups and
//! `Surv(entry, time, status)` where a row is at risk on $(\text{entry}, \text{time}]$, so an
//! entry that equals another row's exit time does not put it at risk at that
//! time. `survfit` lists the same times, censoring-only times included. The
//! unweighted estimate also agrees with `etm::etm`, `cmprsk::cuminc` and
//! `prodlim::prodlim`. `prodlim` reads a case weight as a count, so it is
//! compared only without weights.
//!
//! # The variance
//!
//! [`variance`] gives the standard errors that `survfit` reports for a fit with
//! a factor status: of the event-free probability and the incidence of each
//! cause (`std.err`), of the cumulative cause-specific hazards (`std.chaz`) and of
//! the restricted time in each state (`std.auc`), by the infinitesimal jackknife
//! \[4\]\[5\]. Each row has an influence on each of them, the derivative of the
//! estimate with respect to its case weight times the weight. The influences are
//! summed within a cluster, the cluster column, else the id column, else the row
//! itself as `survfit` does without an id, and the variance is the sum of squares
//! over the clusters. For an estimate $\hat\theta(t)$, row $i$ with case weight
//! $w_i$ and cluster $c$,
//!
//! $$
//! \widehat{\operatorname{Var}}\bigl(\hat\theta(t)\bigr) = \sum_{c}
//! \Bigl(\sum_{i \in c} w_i \frac{\partial \hat\theta(t)}{\partial w_i}\Bigr)^2 .
//! $$ The recursion is that of `multistate::influence`, which
//! the multi-state estimate shares, with the event-free state and one state per
//! cause. The result lines up with the rows of [`AalenJohansen::fit_data`], and can carry the
//! influence of every cluster at chosen times, as pseudo-values need. It does
//! not keep the influence at all times, which would be clusters by times by
//! states values: each block of 256 clusters runs the whole recursion alone.
//!
//! # The bootstrap
//!
//! [`bootstrap`] repeats the estimate for the exposed and the
//! comparator arm of many cells, each a subset of the rows, under random
//! cluster weights. A replicate draws one $\mathrm{Exp}(1)$ variate per cluster, scales
//! the variates to sum to the number of clusters, which is the Bayesian
//! bootstrap with a $\mathrm{Dirichlet}(1, \dots, 1)$ weight vector scaled to mean 1 \[3\],
//! and multiplies each row's weight by the weight of its cluster. The incidence
//! of one cause is read at the requested ages. Two properties make this cheaper
//! than repeating the point estimate:
//!
//! * A replicate changes only the weights, never which rows exist or when their
//!   events happen, so the sort, the distinct times and the block boundaries of
//!   a cell are computed once and reused by every replicate.
//! * Cells and replicates are independent and run on all cores. The weights of
//!   replicate `r` of a cell come from the seed `replicate_seed(cell_seed, r)`,
//!   so the output does not depend on the number of threads.
//!
//! The clusters are the cluster column of the [`SurvData`], and the arm of each
//! row is a separate argument, since it is not part of the survival data. The
//! cells stay a [`RowWindows`] over the rows of the data.
//!
//! One root seed, that of the [`Bootstrap`], gives every cell its own seed,
//! `replicate_seed(seed, c)` for cell `c`, so a cell's draws do not depend on
//! which other cells are asked for. The output holds the incidence of each arm, not their difference, so a
//! caller can form a difference, a ratio or per-arm bands from the same draws.
//!
//! [`stratum_weight_bootstrap`](crate::engine::aalen_johansen::stratum_weight_bootstrap) bootstraps the risk difference between two
//! arms over the whole frame, once with the design weights fixed and once
//! with stratum weights recomputed from each replicate's draw, which is not a
//! reweighting of fixed rows: the weight of a comparator depends on the draw
//! of every cluster in its stratum.
//!
//! # Edge cases
//!
//! A cell with an empty arm has no estimate, is flagged not estimable, and its
//! block of the output is zero. An age before the first event time takes the
//! incidence so far, which is zero. An age after the last takes the final
//! incidence. Everyone is at risk from a common origin in the bootstrap, which
//! takes no entry times, so data with a start column is refused.
//!
//! # References
//!
//! 1. Aalen OO, Johansen S. An empirical transition matrix for non-homogeneous
//!    Markov chains based on censored observations. Scand J Stat
//!    1978;5(3):141-50.
//! 2. Andersen PK, Borgan O, Gill RD, Keiding N. Statistical models based on
//!    counting processes. New York: Springer; 1993.
//! 3. Rubin DB. The Bayesian bootstrap. Ann Stat 1981;9(1):130-4.
//!    doi:10.1214/aos/1176345338
//! 4. Therneau TM, Grambsch PM. Modeling survival data: extending the Cox
//!    model. New York: Springer; 2000.
//! 5. Therneau TM. Methods of the survfit function, vignette `methods` of the
//!    survival package, on the infinitesimal jackknife for the Aalen-Johansen
//!    estimate.

#![expect(
    clippy::cast_possible_truncation,
    reason = "the entry points check that the row count fits in u32"
)]

use std::borrow::Cow;
use std::collections::HashMap;

use core::fmt;
use epistat_core::role::Weights;

use epistat_core::{
    Bootstrap, CaseWeights, CodeOrder, Curve, CurveRow, Diagnostics, Estimator, FitError, Fitted,
    Glance, Horizon, Level, Measure, Missing, Point, Seed, StandardErrors, Table, TimeUnit,
};
use epistat_inference::Influence;
use epistat_rng::{dirichlet_weights, replicate_seed};
use rayon::prelude::*;

use crate::bind::{self, Kept, Roles};
use crate::check::{check_ascending, check_lengths};
use crate::error::{Error, Result};
use crate::multistate::{influence, snapshot_positions};
use crate::order::{ascending_key, dense_index, dense_of_present, pick_used};
use crate::surv::{Surv, SurvData};
use crate::survfit::ConfType;
use crate::survfit::confint::{Scale, limits};
use crate::timefix::TimeFix;

mod arms;
pub(crate) mod engine;
pub use arms::{ArmIncidence, ArmIncidenceFit, IncidenceArm, IncidenceContrast};
pub(crate) use engine::*;

const CENSORED: i32 = 0;

pub(crate) mod case_mix;
pub(crate) mod stratum_weights;
pub use case_mix::{CaseMix, CaseMixContrast, CaseMixFit, CaseMixRow, Group, Standardisation};
pub use stratum_weights::{StratumWeightContrast, StratumWeightDraws, StratumWeightRow};

/// Advances the estimator over one distinct time.
///
/// `survival` is $S(t^-)$ on entry and $S(t)$ on return. With $Y$ the weight at
/// risk just before the time, $d_{\text{any}}$ the weighted events of every cause and
/// `d_causes[k]` those of cause $k$,
///
/// $$
/// \begin{aligned}
/// F_k &\leftarrow F_k + S(t^-)\thinspace\frac{d_k}{Y} \cr
/// S(t) &= S(t^-)\left(1 - \frac{d_{\text{any}}}{Y}\right)
/// \end{aligned}
/// $$
///
/// `incidence[k]` is $F_k$ and gains the increment of cause $k$. The
/// increment is $S(t^-) \cdot d_k / Y$, formed in that order, and the survival is
/// $S(t^-) \cdot (1 - d_{\text{any}} / Y)$. A time with nobody at risk, `at_risk` at most 0 or NaN,
/// moves nothing. That can arise only with zero weights, where every `d` is zero
/// too. The shorter of `incidence` and `d_causes` decides how many causes
/// are advanced.
///
/// This is the step [`AalenJohansen::fit_data`] and the bootstrap use;
/// [`lowlevel::advance`](crate::engine::lowlevel::advance) is its checked public form.
#[inline]
pub(crate) fn advance_step(
    survival: &mut f64,
    at_risk: f64,
    d_any: f64,
    d_causes: &[f64],
    incidence: &mut [f64],
) {
    if at_risk > 0.0 {
        let before = *survival;
        for (cif, &d) in incidence.iter_mut().zip(d_causes) {
            *cif += before * d / at_risk;
        }
        *survival = before * (1.0 - d_any / at_risk);
    }
}

/// The estimate for every group, one row per group and distinct exit time.
///
/// `cif` holds one column per cause, in the order of `causes`.
#[derive(Debug, Default, Clone, PartialEq)]
#[non_exhaustive]
pub struct Curves {
    pub(crate) causes: Vec<u32>,
    pub(crate) group: Vec<u32>,
    pub(crate) time: Vec<f64>,
    pub(crate) n_risk: Vec<f64>,
    pub(crate) n_at_risk: Vec<f64>,
    pub(crate) n_event: Vec<f64>,
    pub(crate) n_event_cause: Vec<Vec<f64>>,
    pub(crate) event_free: Vec<f64>,
    pub(crate) cif: Vec<Vec<f64>>,
    pub(crate) n_rows: usize,
    pub(crate) n_used: usize,
}

impl Curves {
    /// Keep the causes for which `keep` is true of their code, with their
    /// cumulative incidence and event counts, in the same order. The rows and
    /// the counts over all causes are unchanged.
    pub fn retain_causes(&mut self, mut keep: impl FnMut(u32) -> bool) {
        let kept: Vec<bool> = self.causes.iter().map(|&code| keep(code)).collect();
        let mut flags = kept.iter();
        self.causes.retain(|_| *flags.next().unwrap_or(&false));
        let mut flags = kept.iter();
        self.cif.retain(|_| *flags.next().unwrap_or(&false));
        let mut flags = kept.iter();
        self.n_event_cause
            .retain(|_| *flags.next().unwrap_or(&false));
    }

    /// The causes, ascending, as the status codes them and as the `cause` of
    /// the options and [`bootstrap`] names them. [`AalenJohansen::fit_data`] lists every
    /// code from 1 to `n_codes`, observed or not.
    #[must_use]
    pub fn causes(&self) -> &[u32] {
        &self.causes
    }

    /// The group of each row, the caller's stratum codes.
    #[must_use]
    pub fn group(&self) -> &[u32] {
        &self.group
    }

    /// The distinct exit time of each row.
    #[must_use]
    pub fn time(&self) -> &[f64] {
        &self.time
    }

    /// Weighted at risk just before `time`.
    #[must_use]
    pub fn n_risk(&self) -> &[f64] {
        &self.n_risk
    }

    /// The same in individuals.
    #[must_use]
    pub fn n_at_risk(&self) -> &[f64] {
        &self.n_at_risk
    }

    /// Weighted events of every cause.
    #[must_use]
    pub fn n_event(&self) -> &[f64] {
        &self.n_event
    }

    /// Weighted events of each cause, one column per cause in the order of
    /// `causes`. The columns sum to `n_event` at each time, added in cause
    /// order.
    #[must_use]
    pub fn n_event_cause(&self) -> &[Vec<f64>] {
        &self.n_event_cause
    }

    /// $S(t)$.
    #[must_use]
    pub fn event_free(&self) -> &[f64] {
        &self.event_free
    }

    /// $F_k(t)$, one column per cause in the order of `causes`.
    #[must_use]
    pub fn cif(&self) -> &[Vec<f64>] {
        &self.cif
    }

    /// The number of rows given.
    #[must_use]
    pub const fn n_rows(&self) -> usize {
        self.n_rows
    }

    /// The number of rows the estimate is built from. The rows of weight 0 are
    /// left out, so this is [`SurvData::n_used`].
    #[must_use]
    pub const fn n_used(&self) -> usize {
        self.n_used
    }
}

/// One group's rows at one distinct exit time. Its weight of each cause is
/// kept beside the blocks, one row of causes per block.
struct Block {
    time: f64,
    leaving: f64,
    people: f64,
}

/// One group's blocks with the weight and the people at risk at each, and the
/// weight of each cause in each block, one row of causes per block.
type GroupBlocks = (Vec<(Block, f64, f64)>, Vec<f64>);

/// The weighted Aalen-Johansen estimate per group, on checked input.
///
/// Rows are ordered by group and time with a stable sort. `causes` is the
/// ascending list of codes that get a column, and every nonzero event is in it.
/// `entry`, when given, is the delayed-entry time: a row is at risk on
/// $(\text{entry}, \text{time}]$. Every exit
/// time appears, including times with censoring only, which leave the
/// probabilities unchanged.
// `==` on times is exact on purpose, as in `Arm::build`: rows share a time or
// they do not.
#[expect(clippy::float_cmp, reason = "rows share a time or they do not")]
fn curves_checked(
    time: &[f64],
    event: &[i32],
    weight: &[f64],
    group: &[u32],
    entry: Option<&[f64]>,
    causes: Vec<u32>,
) -> Curves {
    let k = causes.len();

    // By group and time, ties in row order, as a stable sort gives.
    let mut keyed: Vec<(u32, u64, u32)> = (0..time.len())
        .into_par_iter()
        .map(|i| (group[i], ascending_key(time[i]), i as u32))
        .collect();
    keyed.par_sort_unstable();
    let order: Vec<u32> = keyed.into_par_iter().map(|(_, _, i)| i).collect();
    let mut ranges = Vec::new();
    let mut start = 0usize;
    while start < order.len() {
        let g = group[order[start] as usize];
        let mut end = start + 1;
        while end < order.len() && group[order[end] as usize] == g {
            end += 1;
        }
        ranges.push((start, end));
        start = end;
    }

    let per_group: Vec<GroupBlocks> = ranges
        .par_iter()
        .map(|&(lo, hi)| {
            let rows = &order[lo..hi];
            let mut blocks: Vec<Block> = Vec::new();
            let mut d: Vec<f64> = Vec::new();
            for &row in rows {
                let i = row as usize;
                if blocks.last().is_none_or(|b| b.time != time[i]) {
                    blocks.push(Block {
                        time: time[i],
                        leaving: 0.0,
                        people: 0.0,
                    });
                    d.resize(d.len() + k, 0.0);
                }
                let block = blocks.last_mut().expect("pushed above");
                block.leaving += weight[i];
                block.people += 1.0;
                if event[i] != CENSORED {
                    let c = causes
                        .binary_search(&event[i].unsigned_abs())
                        .expect("collected above");
                    let at = d.len() - k + c;
                    d[at] += weight[i];
                }
            }
            let (risk, people) = match entry {
                None => risk_without_entry(&blocks),
                Some(entry) => risk_with_entry(&blocks, rows, entry, time, weight),
            };
            let blocks = blocks
                .into_iter()
                .zip(risk.into_iter().zip(people))
                .map(|(block, (risk, people))| (block, risk, people))
                .collect();
            (blocks, d)
        })
        .collect();

    let mut out = Curves {
        cif: vec![Vec::new(); k],
        n_event_cause: vec![Vec::new(); k],
        causes,
        ..Curves::default()
    };
    let mut incidence = vec![0.0f64; k];
    for (&(lo, _), (blocks, d)) in ranges.iter().zip(per_group) {
        let g = group[order[lo] as usize];
        let mut survival = 1.0f64;
        incidence.fill(0.0);
        for (b, (block, at_risk, people)) in blocks.into_iter().enumerate() {
            let d = &d[b * k..(b + 1) * k];
            // Summed over causes in cause order, which is `n_event`.
            let d_any = d.iter().fold(0.0, |total, &d| total + d);
            advance_step(&mut survival, at_risk, d_any, d, &mut incidence);
            out.group.push(g);
            out.time.push(block.time);
            out.n_risk.push(at_risk);
            out.n_at_risk.push(people);
            out.n_event.push(d_any);
            for (column, &d) in out.n_event_cause.iter_mut().zip(d) {
                column.push(d);
            }
            out.event_free.push(survival);
            for (column, &value) in out.cif.iter_mut().zip(&incidence) {
                column.push(value);
            }
        }
    }
    out
}

/// At risk just before each time without delayed entry: everyone who has not
/// yet left, a reverse cumulative sum over the blocks in time order.
fn risk_without_entry(blocks: &[Block]) -> (Vec<f64>, Vec<f64>) {
    let mut risk = vec![0.0; blocks.len()];
    let mut people = vec![0.0; blocks.len()];
    let (mut w, mut p) = (0.0f64, 0.0f64);
    for (b, block) in blocks.iter().enumerate().rev() {
        w += block.leaving;
        p += block.people;
        risk[b] = w;
        people[b] = p;
    }
    (risk, people)
}

/// At risk just before each exit time under delayed entry.
///
/// A row is at risk on $(\text{entry}, \text{time}]$, so at $t$ the risk set is everyone who
/// entered strictly before $t$ less everyone who left strictly before it. One
/// running balance over the merged entry and exit times gives both terms: the
/// changes at each distinct time are summed, and the balance is read before
/// they are added, which makes both inequalities strict.
#[expect(clippy::float_cmp, reason = "changes at one time are summed together")]
fn risk_with_entry(
    blocks: &[Block],
    rows: &[u32],
    entry: &[f64],
    time: &[f64],
    weight: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    // (time, weight change, people change), entries before exits at a tie so the
    // stable sort below keeps the order fixed.
    let mut changes: Vec<(f64, f64, f64)> = Vec::with_capacity(2 * rows.len());
    for &row in rows {
        let i = row as usize;
        changes.push((entry[i], weight[i], 1.0));
    }
    for &row in rows {
        let i = row as usize;
        changes.push((time[i], -weight[i], -1.0));
    }
    changes.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut risk = Vec::with_capacity(blocks.len());
    let mut people = Vec::with_capacity(blocks.len());
    let (mut w, mut p) = (0.0f64, 0.0f64);
    let mut next = 0usize;
    let mut start = 0usize;
    while start < changes.len() {
        let t = changes[start].0;
        let mut end = start;
        let (mut dw, mut dp) = (0.0f64, 0.0f64);
        while end < changes.len() && changes[end].0 == t {
            dw += changes[end].1;
            dp += changes[end].2;
            end += 1;
        }
        if next < blocks.len() && blocks[next].time == t {
            risk.push(w);
            people.push(p);
            next += 1;
        }
        w += dw;
        p += dp;
        start = end;
    }
    (risk, people)
}

/// The cumulative incidence curves of an [`AalenJohansen`] fitted to a
/// table: one [`Curve`] with a series per group and cause.
#[derive(Clone, Debug, PartialEq)]
pub struct AalenJohansenFit {
    curve: Curve,
    curves: Curves,
    n_rows: usize,
    n_used: usize,
    n_events: usize,
    diagnostics: Diagnostics,
}

impl AalenJohansenFit {
    /// The curves as one [`Curve`], a series per group and cause.
    #[must_use]
    pub const fn curve(&self) -> &Curve {
        &self.curve
    }

    /// The curves as one [`Curve`], taken out of the fit.
    #[must_use]
    pub fn into_curve(self) -> Curve {
        self.curve
    }

    /// Every group's incidence of every cause read at `horizon`, the value
    /// in force at that time.
    ///
    /// # Errors
    ///
    /// [`Error::Curve`] for a time outside a group's follow-up, or in a
    /// named unit when the outcome stated none.
    pub fn at(&self, horizon: impl Into<Horizon>) -> Result<Vec<Point<'_>>> {
        Ok(self.curve.at(horizon.into())?)
    }

    /// The labels of the causes, `"1"` to the largest code.
    #[must_use]
    pub fn states(&self) -> &[String] {
        self.curve.states()
    }

    /// The labels of the groups, `"all"` without strata.
    #[must_use]
    pub fn groups(&self) -> &[String] {
        self.curve.groups()
    }

    /// The curves of the engine: every exit time, cause and group with
    /// its counts.
    #[must_use]
    pub const fn curves(&self) -> &Curves {
        &self.curves
    }

    /// The curves of the engine, taken out of the fit.
    #[must_use]
    pub fn into_curves(self) -> Curves {
        self.curves
    }
}

impl AsRef<Curve> for AalenJohansenFit {
    fn as_ref(&self) -> &Curve {
        &self.curve
    }
}

impl fmt::Display for AalenJohansenFit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.curve)?;
        if !self.diagnostics.is_clean() {
            write!(f, "\n{}", self.diagnostics)?;
        }
        Ok(())
    }
}

impl Fitted for AalenJohansenFit {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        let mut glance = Glance::new(self.n_rows, self.n_used);
        glance.n_events = Some(self.n_events);
        glance
    }

    fn to_table(&self) -> Table<'static> {
        self.curve.to_table()
    }
}

impl Estimator for AalenJohansen {
    type Fit = AalenJohansenFit;
    type Error = Error;

    fn fit(
        &self,
        data: &Table<'_>,
    ) -> core::result::Result<AalenJohansenFit, FitError<AalenJohansenFit, Error>> {
        Ok(self.fit_counted(data, None)?)
    }

    fn fit_resampled(
        &self,
        data: &Table<'_>,
        counts: &[u32],
    ) -> core::result::Result<AalenJohansenFit, FitError<AalenJohansenFit, Error>> {
        Ok(self.fit_counted(data, Some(counts))?)
    }
}

epistat_core::spec! {
    /// Cumulative incidence curves of competing events by Aalen-Johansen,
    /// R's `survfit(Surv(time, cause) ~ group)` with a factor status: the
    /// outcome, the groups, weights, clusters and ids by column name, and
    /// whether the standard errors are computed.
    ///
    /// The event column holds 0 for censoring and a code from 1 for each
    /// cause; every cause from 1 to the largest code has a series, observed
    /// or not, as `survfit` reports every level of a factor status. An entry
    /// time is delayed entry. [`fit`](Self::fit) gives an
    /// [`AalenJohansenFit`], one [`Curve`] of cumulative incidence with a
    /// series per group and cause; [`fit_data`](Self::fit_data) is the
    /// engine path on bound data.
    ///
    /// ```
    /// use epistat_core::Table;
    /// use epistat_survival::{AalenJohansen, Surv};
    ///
    /// let time = [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
    /// let status = [1, 2, 0, 1, 2, 1, 0, 1];
    /// let data = Table::builder()
    ///     .col("time", &time)
    ///     .col("status", &status)
    ///     .build()?;
    /// let incidence = AalenJohansen::new(Surv::right("time", "status")).fit(&data)?;
    /// let at_five = incidence.at(5.0)?;
    /// assert_eq!(at_five.len(), 2);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct AalenJohansen {
        required {
            /// The outcome: the exit time, the entry time for delayed entry,
            /// and the event column, 0 for censoring and a code from 1 for
            /// each cause.
            surv / get_surv: Surv, r "formula";
        }
        optional {
            /// Whether the curve has standard errors and intervals, by the
            /// infinitesimal jackknife over the clusters that `survfit`
            /// reports.
            se / get_se: StandardErrors = StandardErrors::Compute, r "se.fit";
            /// The transformation of the confidence limits.
            conf_type / get_conf_type: ConfType = ConfType::Log, r "conf.type";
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
            /// The column of the strata, one set of curves each.
            strata / get_strata: String as into, r "formula";
            /// The column of the case weights and what they mean.
            weights / get_weights: Weights as into, r "weights";
            /// The column of the clusters of the variance; each row is its
            /// own cluster without it or an id column.
            cluster / get_cluster: String as into, r "cluster";
            /// The column of the subject ids, the clusters of the variance
            /// without a cluster column.
            id / get_id: String as into, r "id";
        }
    }
}

impl AalenJohansen {
    /// The options of the engine functions, which take the tie rule only.
    fn options(&self) -> AalenJohansenOptions {
        AalenJohansenOptions {
            timefix: *self.get_timefix(),
        }
    }

    /// The cumulative incidence of every cause in every stratum of `data`,
    /// as one curve. A series starts at the origin of follow-up, the smaller
    /// of 0 and every time, with incidence 0, and ends at the group's last
    /// exit time. Its rows are the distinct exit times of the group, with
    /// the weighted number at risk. Each series is labelled by its group's
    /// label and its cause code.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with [`Error::Input`] for a role that is not
    /// set, a column that is missing, of the wrong kind or null, and the
    /// errors of [`fit_data`](Self::fit_data) and of [`variance`]. A curve
    /// is never refused.
    pub fn fit(
        &self,
        data: &Table<'_>,
    ) -> core::result::Result<AalenJohansenFit, FitError<AalenJohansenFit, Error>> {
        Ok(self.fit_counted(data, None)?)
    }

    /// [`fit`](Self::fit) with row `i` counted `counts[i]` times when given.
    fn fit_counted(&self, data: &Table<'_>, counts: Option<&[u32]>) -> Result<AalenJohansenFit> {
        let roles = Roles {
            surv: Some(self.get_surv()),
            weights: self.get_weights(),
            strata: self.get_strata().map(String::as_str),
            cluster: self.get_cluster().map(String::as_str),
            id: self.get_id().map(String::as_str),
            order: *self.get_code_order(),
            ..Roles::default()
        };
        let kept = Kept::rows(data, &roles.columns(), *self.get_missing(), counts)?;
        let bound = bind::bind(&roles, kept.table(data), kept.counts(counts))?;
        let surv = bound.data()?;
        let strata = bound.strata();
        let label = |group: u32| crate::survfit::group_label(strata, group);
        let mut fit = self.fit_bound(&surv, &label, bound.unit())?;
        kept.record(&mut fit.diagnostics);
        Ok(fit)
    }

    /// The fit on bound data whose stratum column holds the strata, each
    /// series labelled by `label` of its stratum's code.
    fn fit_bound(
        &self,
        surv: &SurvData<'_>,
        label: &dyn Fn(u32) -> String,
        unit: Option<TimeUnit>,
    ) -> Result<AalenJohansenFit> {
        let options = self.options();
        let curves = by_strata(surv, &options)?;
        let se = if self.get_se().computed() {
            let (variance, _) =
                variance_dfbeta(surv, &options, &AalenJohansenVarianceOptions::default())?;
            Some(variance.se_cif)
        } else {
            None
        };
        let fixed = surv.clone().with_timefix(*self.get_timefix())?;
        let origin = crate::survfit::used_origin(&fixed, fixed.followup());
        let z = epistat_stats::dist::normal::quantile(self.get_level().upper_probability());
        let mut curve = Curve::builder(Measure::CumulativeIncidence, *self.get_level());
        if let Some(unit) = unit {
            curve.unit(unit);
        }
        let n = curves.time.len();
        let mut first = 0;
        while first < n {
            let group = curves.group[first];
            let last = (first..n)
                .take_while(|&i| curves.group[i] == group)
                .last()
                .unwrap_or(first);
            let label = label(group);
            for (c, cause) in curves.causes.iter().enumerate() {
                curve.series(&label, &cause.to_string(), origin, curves.time[last])?;
                if curves.time[first] > origin {
                    let zero = se.as_ref().map(|_| 0.0);
                    curve.row(
                        CurveRow::new(origin, 0.0)
                            .with_se(zero)
                            .with_interval(zero, zero)
                            .with_n_at_risk(Some(curves.n_risk[first])),
                    )?;
                }
                for i in first..=last {
                    let p = curves.cif[c][i];
                    let standard_error = se
                        .as_ref()
                        .map(|se| se[c][i])
                        .filter(|value| value.is_finite());
                    let (lower, upper) = match standard_error {
                        Some(s) if *self.get_conf_type() != ConfType::None => {
                            let (lower, upper) =
                                limits(*self.get_conf_type(), z, p, s, Scale::Surv, None);
                            (
                                Some(lower).filter(|v| v.is_finite()),
                                Some(upper).filter(|v| v.is_finite()),
                            )
                        }
                        _ => (None, None),
                    };
                    curve.row(
                        CurveRow::new(curves.time[i], p)
                            .with_se(standard_error)
                            .with_interval(lower, upper)
                            .with_n_at_risk(Some(curves.n_risk[i])),
                    )?;
                }
            }
            first = last + 1;
        }
        Ok(AalenJohansenFit {
            curve: curve.build()?,
            curves,
            n_rows: surv.n_rows(),
            n_used: surv.n_used(),
            n_events: surv
                .used_rows()
                .filter(|&row| surv.followup().status()[row as usize] != 0)
                .count(),
            diagnostics: Diagnostics::default(),
        })
    }

    /// The weighted Aalen-Johansen estimate of `data` for every group, as
    /// `survfit(Surv(time, cause) ~ group)` with a factor status, the engine
    /// of [`fit`](Self::fit), giving the same [`AalenJohansenFit`].
    ///
    /// Status 0 is censoring and a code `k` in `1..=n_codes` is an event of
    /// cause `k`. `groups` holds one code per row of `data`, any `u32`
    /// values, and the series are labelled by them. Without groups there is
    /// one group, labelled `all`. A start time is the delayed-entry time: a row is at
    /// risk on $(\text{start}, \text{stop}]$. The tie rule is applied to the times first.
    /// Rows of weight 0 are not used. They are counted in `n_rows` and not
    /// in `n_used`, and a time that only they carry does not appear. The
    /// specification's column names are not read.
    ///
    /// Every cause from 1 to `n_codes` has a series, and a column in
    /// [`Curves::cif`] of [`AalenJohansenFit::curves`],
    /// whether it is observed or not. A cause that is never observed has an
    /// incidence of 0.
    ///
    /// # Errors
    ///
    /// An input error when `data` has a stratum column (pass the groups as
    /// `groups`), `groups` has another length than `data`, the tie rule
    /// fails, see [`SurvData::with_timefix`], or `n_codes` does not fit an
    /// `i32`.
    pub fn fit_data(
        &self,
        data: &SurvData<'_>,
        groups: Option<&[u32]>,
    ) -> Result<AalenJohansenFit> {
        let data = data.with_groups(groups, "aalen_johansen", "groups")?;
        let label = |group: u32| {
            if groups.is_some() {
                group.to_string()
            } else {
                "all".to_owned()
            }
        };
        self.fit_bound(&data, &label, None)
    }
}

/// [`AalenJohansen::fit_data`] with the stratum column of `data` as the groups.
pub(crate) fn by_strata(data: &SurvData<'_>, opts: &AalenJohansenOptions) -> Result<Curves> {
    let data = data.clone().with_timefix(opts.timefix)?;
    let surv = data.followup();
    let n_codes = i32::try_from(surv.n_codes())
        .map_err(|_| Error::out_of_range("n_codes must fit an i32 status"))?;
    let used = data.used_index();
    let index = used.as_deref();
    let time = pick_used(surv.stop(), index);
    let event = pick_used(surv.status(), index);
    let entry = surv.start().map(|start| pick_used(start, index));
    let weight = data.weight().map_or_else(
        || Cow::Owned(vec![1.0; data.n_used()]),
        |weight| pick_used(weight, index),
    );
    let group = data.stratum().map_or_else(
        || Cow::Owned(vec![0u32; data.n_used()]),
        |stratum| pick_used(stratum, index),
    );
    let mut out = curves_checked(
        &time,
        &event,
        &weight,
        &group,
        entry.as_deref(),
        (1..=n_codes.unsigned_abs()).collect(),
    );
    if let Some(levels) = data.stratum_levels() {
        let codes = levels.to_vec();
        for g in &mut out.group {
            *g = codes[*g as usize];
        }
    }
    out.n_rows = data.n_rows();
    out.n_used = data.n_used();
    Ok(out)
}

/// The influence part of [`AalenJohansenVariance`] that is not one row per time: one entry
/// for each group.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct GroupInfluence {
    pub(crate) group: u32,
    pub(crate) clusters: Vec<u32>,
    pub(crate) se_rmean: Vec<f64>,
    pub(crate) influence: Option<Influence>,
}

impl GroupInfluence {
    /// The group, as in [`Curves::group`].
    #[must_use]
    pub const fn group(&self) -> u32 {
        self.group
    }

    /// The caller's code of each cluster of the group, ascending: the cluster
    /// column, else the id column, else the row number of the data.
    #[must_use]
    pub fn clusters(&self) -> &[u32] {
        &self.clusters
    }

    /// `horizon * state`, row-major, the states being the event-free state and
    /// then each cause: the standard error of the restricted time in the state
    /// from the origin to each horizon.
    #[must_use]
    pub fn se_rmean(&self) -> &[f64] {
        &self.se_rmean
    }

    /// The influence function of each cluster on the event-free probability
    /// and the incidence of each cause at the influence times, per cluster,
    /// with the codes of `clusters` as units: column `t * states + s` is
    /// state `s` at influence time `t`, the states being the event-free state
    /// and then each cause. Its rule has no small-sample factor, as the
    /// standard errors, which its variance gives up to rounding. `None`
    /// without influence times.
    #[must_use]
    pub const fn influence(&self) -> Option<&Influence> {
        self.influence.as_ref()
    }
}

/// The standard errors of the Aalen-Johansen estimate by the infinitesimal
/// jackknife, one row per group and exit time as in [`Curves`].
///
/// A state is the event-free state, `0` in the vectors that say `state`, and then
/// each cause in the order of `causes`.
#[derive(Debug, Clone, PartialEq, Default)]
#[non_exhaustive]
pub struct AalenJohansenVariance {
    pub(crate) causes: Vec<u32>,
    pub(crate) group: Vec<u32>,
    pub(crate) time: Vec<f64>,
    pub(crate) event_free: Vec<f64>,
    pub(crate) cif: Vec<Vec<f64>>,
    pub(crate) se_event_free: Vec<f64>,
    pub(crate) se_cif: Vec<Vec<f64>>,
    pub(crate) cumhaz: Vec<Vec<f64>>,
    pub(crate) se_cumhaz: Vec<Vec<f64>>,
    pub(crate) se_time_event_free: Vec<f64>,
    pub(crate) se_time: Vec<Vec<f64>>,
    pub(crate) origin: f64,
    pub(crate) horizons: Vec<f64>,
    pub(crate) influence_times: Vec<f64>,
    pub(crate) groups: Vec<GroupInfluence>,
    pub(crate) n_rows: usize,
    pub(crate) n_used: usize,
}

impl AalenJohansenVariance {
    /// The causes, as in [`Curves::causes`].
    #[must_use]
    pub fn causes(&self) -> &[u32] {
        &self.causes
    }

    /// The group of each row, as in [`Curves::group`].
    #[must_use]
    pub fn group(&self) -> &[u32] {
        &self.group
    }

    /// The distinct exit time of each row, as in [`Curves::time`].
    #[must_use]
    pub fn time(&self) -> &[f64] {
        &self.time
    }

    /// $S(t)$ from the recursion the errors come from, equal to
    /// [`Curves::event_free`] up to rounding.
    #[must_use]
    pub fn event_free(&self) -> &[f64] {
        &self.event_free
    }

    /// $F_k(t)$, one column per cause, equal to [`Curves::cif`] up to rounding.
    #[must_use]
    pub fn cif(&self) -> &[Vec<f64>] {
        &self.cif
    }

    /// The standard error of $S(t)$, `fit$std.err` of `survfit` in the column of
    /// the event-free state.
    #[must_use]
    pub fn se_event_free(&self) -> &[f64] {
        &self.se_event_free
    }

    /// The standard error of $F_k(t)$, one column per cause.
    #[must_use]
    pub fn se_cif(&self) -> &[Vec<f64>] {
        &self.se_cif
    }

    /// The cumulative hazard of each cause from the event-free state, one column
    /// per cause, 0 for a cause that is not observed.
    #[must_use]
    pub fn cumhaz(&self) -> &[Vec<f64>] {
        &self.cumhaz
    }

    /// The standard error of each cumulative hazard, `fit$std.chaz`.
    #[must_use]
    pub fn se_cumhaz(&self) -> &[Vec<f64>] {
        &self.se_cumhaz
    }

    /// The standard error of the restricted time event-free from the origin to
    /// each time, `fit$std.auc` of the event-free state.
    #[must_use]
    pub fn se_time_event_free(&self) -> &[f64] {
        &self.se_time_event_free
    }

    /// The same for the restricted time lost to each cause, one column per
    /// cause.
    #[must_use]
    pub fn se_time(&self) -> &[Vec<f64>] {
        &self.se_time
    }

    /// The origin of the restricted times: the earliest start time, or without
    /// start times the smaller of 0 and the earliest exit time, over every row
    /// used, as `survfit` takes its `t0`.
    #[must_use]
    pub const fn origin(&self) -> f64 {
        self.origin
    }

    /// The horizons of [`AalenJohansenVarianceOptions::horizons`].
    #[must_use]
    pub fn horizons(&self) -> &[f64] {
        &self.horizons
    }

    /// The times of [`AalenJohansenVarianceOptions::influence_times`].
    #[must_use]
    pub fn influence_times(&self) -> &[f64] {
        &self.influence_times
    }

    /// What is not one value per row, for each group in ascending order.
    #[must_use]
    pub fn groups(&self) -> &[GroupInfluence] {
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

/// [`variance`] with the influence of each group as the recursion writes it,
/// cluster by influence time by state on the dfbeta scale, beside a result
/// whose `influence` is `None`.
pub(crate) fn variance_dfbeta(
    data: &SurvData<'_>,
    opts: &AalenJohansenOptions,
    v: &AalenJohansenVarianceOptions,
) -> Result<(AalenJohansenVariance, Vec<Vec<f64>>)> {
    let horizons = v
        .horizons
        .iter()
        .map(|&h| crate::check::horizon_time(h, None))
        .collect::<Result<Vec<f64>>>()?;
    check_ascending(&horizons, "horizons", false)?;
    check_ascending(&v.influence_times, "influence_times", false)?;
    let data = data.clone().with_timefix(opts.timefix)?;
    let surv = data.followup();
    let n_codes = i32::try_from(surv.n_codes())
        .map_err(|_| Error::out_of_range("n_codes must fit an i32 status"))?;
    let causes: Vec<u32> = (1..=n_codes.unsigned_abs()).collect();
    let k = causes.len();
    let states = k + 1;
    let used = data.used_index();
    let index = used.as_deref();
    let time = pick_used(surv.stop(), index);
    let event = pick_used(surv.status(), index);
    let entry = surv.start().map(|start| pick_used(start, index));
    let weight = data.weight().map_or_else(
        || Cow::Owned(vec![1.0; data.n_used()]),
        |weight| pick_used(weight, index),
    );
    let group = data.stratum().map_or_else(
        || Cow::Owned(vec![0u32; data.n_used()]),
        |stratum| pick_used(stratum, index),
    );
    let cluster = data
        .cluster()
        .or_else(|| data.id())
        .map(|c| pick_used(c, index));
    let cluster_levels = if data.cluster().is_some() {
        data.cluster_levels()
    } else {
        data.id_levels()
    };
    let origin = entry.as_deref().map_or_else(
        || time.iter().fold(0.0f64, |m, &t| m.min(t)),
        |entry| entry.iter().fold(f64::INFINITY, |m, &t| m.min(t)),
    );
    let n_used = data.n_used();
    let row_number = |position: usize| index.map_or(position as u32, |rows| rows[position]);

    let mut members: Vec<Vec<u32>> = vec![Vec::new(); data.n_strata().max(1)];
    for (position, &g) in group.iter().enumerate() {
        members[g as usize].push(position as u32);
    }

    let mut out = AalenJohansenVariance {
        cif: vec![Vec::new(); k],
        se_cif: vec![Vec::new(); k],
        cumhaz: vec![Vec::new(); k],
        se_cumhaz: vec![Vec::new(); k],
        se_time: vec![Vec::new(); k],
        causes,
        origin,
        horizons: horizons.clone(),
        influence_times: v.influence_times.clone(),
        n_rows: data.n_rows(),
        n_used,
        ..AalenJohansenVariance::default()
    };
    let mut p0 = vec![0.0f64; states];
    p0[0] = 1.0;
    let mut dfbeta = Vec::new();
    for (dense, rows) in members.iter().enumerate() {
        if rows.is_empty() {
            continue;
        }
        let g_code = data
            .stratum_levels()
            .map_or(dense as u32, |l| l.code(dense).unwrap_or(dense as u32));
        let mut times: Vec<f64> = rows.iter().map(|&r| time[r as usize]).collect();
        times.sort_by(f64::total_cmp);
        #[expect(clippy::float_cmp, reason = "rows share an exit time or they do not")]
        times.dedup_by(|a, b| *a == *b);

        let (labels, local): (Vec<u32>, Vec<u32>) = match &cluster {
            Some(codes) => {
                let present = dense_of_present(rows.iter().map(|&r| codes[r as usize]));
                let local = rows
                    .iter()
                    .map(|&r| dense_index(&present, codes[r as usize]) as u32)
                    .collect();
                let labels = present
                    .iter()
                    .map(|&c| cluster_levels.map_or(c, |l| l.code(c as usize).unwrap_or(c)))
                    .collect();
                (labels, local)
            }
            None => (
                rows.iter().map(|&r| row_number(r as usize)).collect(),
                (0..rows.len() as u32).collect(),
            ),
        };
        let pick_rows =
            |values: &[f64]| -> Vec<f64> { rows.iter().map(|&r| values[r as usize]).collect() };
        let start = entry
            .as_deref()
            .map_or_else(|| vec![f64::NEG_INFINITY; rows.len()], &pick_rows);
        let stop = pick_rows(&time);
        let weights = pick_rows(&weight);
        let from = vec![0u32; rows.len()];
        let to: Vec<u32> = rows
            .iter()
            .map(|&r| match event[r as usize] {
                CENSORED => u32::MAX,
                code => u32::try_from(code).unwrap_or(u32::MAX),
            })
            .collect();
        let snapshots = snapshot_positions(&times, &v.influence_times);
        let result = influence::run(
            &influence::Process {
                start: &start,
                stop: &stop,
                from: &from,
                to: &to,
                weight: &weights,
                cluster: &local,
            },
            &influence::Request {
                states,
                n_clusters: labels.len(),
                times: &times,
                p0: &p0,
                u0: None,
                origin,
                horizons: &horizons,
                snapshots: &snapshots,
            },
        );
        let h = result.transitions.len();
        for (t, &time) in times.iter().enumerate() {
            out.group.push(g_code);
            out.time.push(time);
            out.event_free.push(result.p[t * states]);
            out.se_event_free.push(result.std_p[t * states]);
            out.se_time_event_free.push(result.std_a[t * states]);
            for c in 0..k {
                out.cif[c].push(result.p[t * states + 1 + c]);
                out.se_cif[c].push(result.std_p[t * states + 1 + c]);
                out.se_time[c].push(result.std_a[t * states + 1 + c]);
                out.cumhaz[c].push(0.0);
                out.se_cumhaz[c].push(0.0);
            }
            for (jk, &(_, to)) in result.transitions.iter().enumerate() {
                let c = to as usize - 1;
                let last = out.cumhaz[c].len() - 1;
                out.cumhaz[c][last] = result.cumhaz[t * h + jk];
                out.se_cumhaz[c][last] = result.std_c[t * h + jk];
            }
        }
        out.groups.push(GroupInfluence {
            group: g_code,
            clusters: labels,
            se_rmean: result.std_h,
            influence: None,
        });
        dfbeta.push(result.influence);
    }
    Ok((out, dfbeta))
}

/// How the cluster weights of a replicate are drawn for the cells of a
/// bootstrap.
///
/// `PerCell` treats each cell as its own analysis. The weights are drawn over
/// the clusters present in the cell, numbered from zero within it, and
/// normalised to sum to the number of those clusters. The seed of the cell
/// drives the draw, so the same seed in two cells gives one weight to two
/// different clusters, a coincidence rather than a shared draw.
///
/// `Shared` draws one weight vector over every cluster of the frame, numbered
/// by their codes, normalises it over the whole frame, with the seed of cell 0,
/// and then reads it in each cell. Cells then share the weight of
/// a cluster they have in common, which is what an interaction between two
/// cells needs. The two modes give different draws, not the same draws at a
/// different cost.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum Draw {
    /// Weights over the clusters of each cell, drawn from that cell's seed.
    PerCell,
    /// One weight vector over the clusters of the whole frame.
    Shared,
}

/// One cell's rows, gathered compactly.
///
/// Clusters are re-indexed to the cell under [`Draw::PerCell`] and keep their
/// codes under [`Draw::Shared`]. The difference is part of the estimator.
struct Cell {
    n_families: usize,
    exposed: Arm,
    comparator: Arm,
}

impl Cell {
    fn gather(
        rows: &[u32],
        time: &[f64],
        event: &[i32],
        weight: &[f64],
        family: &[u32],
        exposed: &[bool],
        draw: Draw,
    ) -> Option<Self> {
        let mut cell_time = Vec::with_capacity(rows.len());
        let mut cell_event = Vec::with_capacity(rows.len());
        let mut cell_weight = Vec::with_capacity(rows.len());
        let mut cell_family = Vec::with_capacity(rows.len());
        let mut local: HashMap<u32, u32> = HashMap::new();
        let mut yes: Vec<u32> = Vec::new();
        let mut no: Vec<u32> = Vec::new();

        for &row in rows {
            let i = row as usize;
            // A row of weight 0 is not used, and a cluster it alone belongs to
            // is not a cluster of the cell.
            if weight[i] <= 0.0 {
                continue;
            }
            let position = cell_time.len() as u32;
            cell_time.push(time[i]);
            cell_event.push(event[i]);
            cell_weight.push(weight[i]);
            match draw {
                Draw::PerCell => {
                    let next = local.len() as u32;
                    cell_family.push(*local.entry(family[i]).or_insert(next));
                }
                Draw::Shared => cell_family.push(family[i]),
            }
            if exposed[i] { &mut yes } else { &mut no }.push(position);
        }
        if yes.is_empty() || no.is_empty() {
            // One arm empty is not an estimate.
            return None;
        }
        Some(Self {
            exposed: Arm::build(&yes, &cell_time, &cell_event, &cell_weight, &cell_family),
            comparator: Arm::build(&no, &cell_time, &cell_event, &cell_weight, &cell_family),
            n_families: local.len(), // meaningful only under `Draw::PerCell`
        })
    }
}

/// One arm of one cell: positions ordered by time, grouped into distinct times.
struct Arm {
    /// The arm's rows in time order, laid out contiguously so a replicate reads
    /// them in sequence.
    rows: Vec<ArmRow>,
    blocks: Vec<(u32, u32)>,
    times: Vec<f64>,
}

#[derive(Clone, Copy)]
struct ArmRow {
    weight: f64,
    family: u32,
    event: i32,
}

impl Arm {
    // `time[..] == t` is an exact comparison on purpose: this groups rows that
    // share an event time into blocks, and two rows are at the same time or they
    // are not. A tolerance would merge distinct event times into one block and
    // the risk sets would then be wrong at both of them.
    #[expect(clippy::float_cmp, reason = "rows share an event time or they do not")]
    fn build(
        positions: &[u32],
        time: &[f64],
        event: &[i32],
        weight: &[f64],
        family: &[u32],
    ) -> Self {
        let mut order: Vec<u32> = positions.to_vec();
        order.sort_unstable_by(|&a, &b| time[a as usize].total_cmp(&time[b as usize]));
        let mut blocks = Vec::new();
        let mut times = Vec::new();
        let mut start = 0usize;
        while start < order.len() {
            let t = time[order[start] as usize];
            let mut end = start + 1;
            while end < order.len() && time[order[end] as usize] == t {
                end += 1;
            }
            blocks.push((start as u32, end as u32));
            times.push(t);
            start = end;
        }
        let rows = order
            .iter()
            .map(|&position| ArmRow {
                weight: weight[position as usize],
                family: family[position as usize],
                event: event[position as usize],
            })
            .collect();
        Self {
            rows,
            blocks,
            times,
        }
    }

    /// Cumulative incidence of `cause` at each age under `L` sets of weights
    /// at once, one replicate per lane. `weights[L * f + r]` is the weight of
    /// family `f` in lane `r`, and `out[age][r]` the incidence of lane `r`.
    ///
    /// Each lane sees the operations of one replicate in the order of one
    /// replicate: the rows of a block are read once for all lanes, and the
    /// lanes' weights of a family are adjacent, one read instead of `L`
    /// scattered ones.
    fn cif_at_ages_lanes<const L: usize>(
        &self,
        weights: &[f64],
        ages: &[f64],
        cause: i32,
        lanes: &mut Lanes<L>,
        out: &mut [[f64; L]],
    ) {
        let n = self.blocks.len();
        lanes.reset(n);

        for (b, &(lo, hi)) in self.blocks.iter().enumerate() {
            let (mut leaving, mut d_any, mut d_cause) = ([0.0; L], [0.0; L], [0.0; L]);
            for row in &self.rows[lo as usize..hi as usize] {
                let family = row.family as usize;
                let own = &weights[L * family..L * family + L];
                let w: [f64; L] = std::array::from_fn(|r| row.weight * own[r]);
                for r in 0..L {
                    leaving[r] += w[r];
                }
                if row.event != CENSORED {
                    for r in 0..L {
                        d_any[r] += w[r];
                    }
                    if row.event == cause {
                        for r in 0..L {
                            d_cause[r] += w[r];
                        }
                    }
                }
            }
            lanes.leaving[b] = leaving;
            lanes.d_any[b] = d_any;
            lanes.d_cause[b] = d_cause;
        }

        // At risk just before t: everyone who has not yet left, a reverse
        // cumulative sum, which is why the blocks are ordered by time.
        let mut running = [0.0; L];
        for b in (0..n).rev() {
            for r in 0..L {
                running[r] += lanes.leaving[b][r];
            }
            lanes.at_risk[b] = running;
        }

        // Forward pass. Survival just BEFORE the time is the factor on each
        // increment, and is 1 before the first event time by definition.
        let mut survival = [1.0f64; L];
        let mut cif = [0.0f64; L];
        let mut age_at = 0usize;
        for b in 0..n {
            // Ages falling before this block take the incidence so far, which
            // for ages before the first event is zero. The estimator documents
            // that as an estimate rather than an absence of one: everyone is at
            // risk from a common origin.
            while age_at < ages.len() && ages[age_at] < self.times[b] {
                out[age_at] = cif;
                age_at += 1;
            }
            for r in 0..L {
                advance_step(
                    &mut survival[r],
                    lanes.at_risk[b][r],
                    lanes.d_any[b][r],
                    &[lanes.d_cause[b][r]],
                    std::slice::from_mut(&mut cif[r]),
                );
            }
        }
        for slot in out.iter_mut().skip(age_at) {
            *slot = cif;
        }
    }

    /// Cumulative incidence of `cause` at each age, under one set of weights:
    /// the reference the lanes are checked against.
    #[cfg(test)]
    fn cif_at_ages(
        &self,
        weights: &[f64],
        ages: &[f64],
        cause: i32,
        scratch: &mut Scratch,
        out: &mut [f64],
    ) {
        let n = self.blocks.len();
        scratch.reset(n);

        for (b, &(lo, hi)) in self.blocks.iter().enumerate() {
            let (mut leaving, mut d_any, mut d_cause) = (0.0, 0.0, 0.0);
            for row in &self.rows[lo as usize..hi as usize] {
                let w = row.weight * weights[row.family as usize];
                leaving += w;
                if row.event != CENSORED {
                    d_any += w;
                    if row.event == cause {
                        d_cause += w;
                    }
                }
            }
            scratch.leaving[b] = leaving;
            scratch.d_any[b] = d_any;
            scratch.d_cause[b] = d_cause;
        }

        // At risk just before t: everyone who has not yet left, a reverse
        // cumulative sum, which is why the blocks are ordered by time.
        let mut running = 0.0;
        for b in (0..n).rev() {
            running += scratch.leaving[b];
            scratch.at_risk[b] = running;
        }

        // Forward pass. Survival just BEFORE the time is the factor on each
        // increment, and is 1 before the first event time by definition.
        let mut survival = 1.0f64;
        let mut cif = 0.0f64;
        let mut age_at = 0usize;
        for b in 0..n {
            // Ages falling before this block take the incidence so far, which
            // for ages before the first event is zero. The estimator documents
            // that as an estimate rather than an absence of one: everyone is at
            // risk from a common origin.
            while age_at < ages.len() && ages[age_at] < self.times[b] {
                out[age_at] = cif;
                age_at += 1;
            }
            advance_step(
                &mut survival,
                scratch.at_risk[b],
                scratch.d_any[b],
                &[scratch.d_cause[b]],
                std::slice::from_mut(&mut cif),
            );
        }
        for slot in out.iter_mut().skip(age_at) {
            *slot = cif;
        }
    }
}

/// The replicates a task of the shared-weight bootstrap runs at once, each
/// in its own lane of the working vectors.
const LANES: usize = 4;

/// Working vectors of [`Arm::cif_at_ages_lanes`], one entry per block and
/// lane.
#[derive(Default)]
struct Lanes<const L: usize> {
    leaving: Vec<[f64; L]>,
    d_any: Vec<[f64; L]>,
    d_cause: Vec<[f64; L]>,
    at_risk: Vec<[f64; L]>,
}

impl<const L: usize> Lanes<L> {
    fn reset(&mut self, n: usize) {
        for buffer in [
            &mut self.leaving,
            &mut self.d_any,
            &mut self.d_cause,
            &mut self.at_risk,
        ] {
            buffer.clear();
            buffer.resize(n, [0.0; L]);
        }
    }
}

/// What a bootstrap task reuses across its replicates: the working vectors
/// of one lane and of [`LANES`], one replicate's weights, and the weights of
/// a group of replicates interleaved by family.
#[derive(Default)]
struct Work {
    one: Lanes<1>,
    group: Lanes<LANES>,
    weights: Vec<f64>,
    interleaved: Vec<f64>,
}

/// The replicates of a bootstrap in groups: `(first, count)` with `count`
/// [`LANES`] for as many full groups as there are, then one replicate at a
/// time.
fn replicate_groups(n_replicates: usize) -> Vec<(usize, usize)> {
    let full = n_replicates / LANES;
    (0..full)
        .map(|g| (g * LANES, LANES))
        .chain((full * LANES..n_replicates).map(|r| (r, 1)))
        .collect()
}

/// Draws the weights of the replicates `first..first + LANES` over
/// `n_families`, each as [`dirichlet_weights`] draws it from
/// `replicate_seed(seed, replicate)`, into `interleaved` with the weight of
/// family `f` in replicate `first + r` at `LANES * f + r`.
fn draw_group(
    n_families: usize,
    seed: Seed,
    first: usize,
    weights: &mut Vec<f64>,
    interleaved: &mut Vec<f64>,
) {
    interleaved.clear();
    interleaved.resize(LANES * n_families, 0.0);
    for r in 0..LANES {
        dirichlet_weights(
            n_families,
            replicate_seed(seed, (first + r) as u64),
            weights,
        );
        for (family, &w) in weights.iter().enumerate() {
            interleaved[LANES * family + r] = w;
        }
    }
}

/// Per-replicate working vectors of [`Arm::cif_at_ages`].
#[cfg(test)]
#[derive(Default)]
struct Scratch {
    leaving: Vec<f64>,
    d_any: Vec<f64>,
    d_cause: Vec<f64>,
    at_risk: Vec<f64>,
}

#[cfg(test)]
impl Scratch {
    fn reset(&mut self, n: usize) {
        for buffer in [
            &mut self.leaving,
            &mut self.d_any,
            &mut self.d_cause,
            &mut self.at_risk,
        ] {
            buffer.clear();
            buffer.resize(n, 0.0);
        }
    }
}

impl RowWindows {
    /// `label` names the arguments in an error, as `{label}_rows` and
    /// `{label}_offsets`. `n_rows` is the number of rows of the frame the
    /// windows index.
    ///
    /// # Errors
    ///
    /// An input error when the offsets are empty, decrease or run past
    /// `rows`, or a row indexes past `n_rows`.
    pub fn new(rows: Vec<u32>, offsets: Vec<u32>, n_rows: usize, label: &str) -> Result<Self> {
        let Some(&last) = offsets.last() else {
            return Err(Error::order(format!("{label}_offsets must not be empty")));
        };
        if offsets.windows(2).any(|pair| pair[0] > pair[1]) || last as usize > rows.len() {
            return Err(Error::order(format!(
                "{label}_offsets must be non-decreasing and within {label}_rows"
            )));
        }
        if rows.iter().any(|&row| row as usize >= n_rows) {
            return Err(Error::out_of_range(format!(
                "{label}_rows indexes past the frame"
            )));
        }
        Ok(Self {
            rows,
            offsets,
            n_rows,
        })
    }

    /// The rows of each window of a frame of `n_rows` rows.
    pub(crate) fn of(windows: &[Vec<u32>], n_rows: usize) -> Result<Self> {
        let mut offsets = Vec::with_capacity(windows.len() + 1);
        offsets.push(0);
        let mut end = 0;
        for window in windows {
            end += window.len();
            offsets.push(
                u32::try_from(end)
                    .map_err(|_| Error::out_of_range("the windows hold over u32::MAX rows"))?,
            );
        }
        Self::new(windows.concat(), offsets, n_rows, "window")
    }

    /// The number of windows.
    #[must_use]
    pub fn len(&self) -> usize {
        self.offsets.len() - 1
    }

    /// Whether there are no windows.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The rows of window `window`.
    ///
    /// # Errors
    ///
    /// An input error when `window` is not below [`len`](Self::len).
    pub fn get(&self, window: usize) -> Result<&[u32]> {
        if window >= self.len() {
            return Err(Error::out_of_range(format!(
                "window {window} is not below the {} windows",
                self.len()
            )));
        }
        Ok(self.window(window))
    }

    /// The rows of window `window`, which is below [`len`](Self::len).
    fn window(&self, window: usize) -> &[u32] {
        &self.rows[self.offsets[window] as usize..self.offsets[window + 1] as usize]
    }

    /// The number of rows of the frame the windows index.
    #[must_use]
    pub const fn frame_rows(&self) -> usize {
        self.n_rows
    }
}

/// `(exposed, comparator, estimable)`, as [`bootstrap`] returns them.
pub type ArmDraws = (Vec<f64>, Vec<f64>, Vec<bool>);

impl BootstrapOptions {
    /// Options with the given draw and `survival`'s tie rule. The draw has no
    /// default: it decides what is resampled, so the caller states it.
    #[must_use]
    pub fn new(draw: Draw) -> Self {
        Self {
            draw,
            timefix: TimeFix::default(),
        }
    }
}

/// The columns of a frame, one value per row.
struct Frame<'a> {
    time: &'a [f64],
    event: &'a [i32],
    weight: &'a [f64],
    family: &'a [u32],
    exposed: &'a [bool],
}

/// The bootstrap of [`bootstrap`]. `n_families` is the size of the weight
/// vector under [`Draw::Shared`].
fn bootstrap_core(
    frame: &Frame<'_>,
    n_families: usize,
    cells: &RowWindows,
    seeds: &[Seed],
    ages: Vec<f64>,
    cause: i32,
    n_replicates: usize,
    draw: Draw,
) -> Result<ArmDraws> {
    let Frame {
        time,
        event,
        weight,
        family,
        exposed,
    } = *frame;
    let n_cells = cells.len();
    if cells.frame_rows() != time.len() {
        return Err(Error::mismatch(
            "the cell windows were built for a frame of another size than the columns",
        ));
    }
    if n_cells == 0 {
        return Ok((Vec::new(), Vec::new(), Vec::new()));
    }
    let mut ages_sorted = ages;
    ages_sorted.sort_by(f64::total_cmp);

    let n_ages = ages_sorted.len();
    // One cell's draws: age-major, `n_replicates` values per age.
    let block = n_ages * n_replicates;

    let gathered: Vec<Option<Cell>> = (0..n_cells)
        .into_par_iter()
        .map(|c| Cell::gather(cells.window(c), time, event, weight, family, exposed, draw))
        .collect();
    let estimable: Vec<bool> = gathered.iter().map(Option::is_some).collect();
    let mut exposed_out = vec![0.0f64; n_cells * block];
    let mut comparator_out = vec![0.0f64; n_cells * block];
    if block == 0 {
        return Ok((exposed_out, comparator_out, estimable));
    }

    match draw {
        // Parallel over cells and then replicates, which lets rayon balance a
        // handful of huge cells (`sex`) against a long tail of small ones
        // (`diagnosis_group`).
        Draw::PerCell => exposed_out
            .par_chunks_mut(block)
            .zip(comparator_out.par_chunks_mut(block))
            .zip(gathered.par_iter())
            .enumerate()
            .for_each(|(c, ((exposed_block, comparator_block), cell))| {
                let Some(cell) = cell else {
                    return;
                };
                let seed = seeds[c];
                // One replicate per task: the draws of a cell's weights cost
                // about as much as the pass over its rows, so replicates in
                // lanes would leave fewer tasks than threads to draw them.
                let per_replicate: Vec<ArmLevels> = (0..n_replicates)
                    .into_par_iter()
                    .map_init(Work::default, |work, replicate| {
                        dirichlet_weights(
                            cell.n_families,
                            replicate_seed(seed, replicate as u64),
                            &mut work.weights,
                        );
                        let mut arms =
                            both_arms(cell, &work.weights, &ages_sorted, cause, &mut work.one);
                        arms.pop().expect("one lane, one replicate")
                    })
                    .collect();
                for (replicate, (a, b)) in per_replicate.iter().enumerate() {
                    scatter(a, replicate, n_replicates, exposed_block);
                    scatter(b, replicate, n_replicates, comparator_block);
                }
            }),

        // Parallel over replicates, because the weights are what is shared:
        // one draw over the frame's families, then every cell measured
        // against it. Cells cannot be the outer loop here without either
        // redrawing per cell, which is the bug this mode exists to avoid, or
        // holding one weight vector per replicate, which is `G` by
        // replicates and gigabytes at cohort scale. A task runs `LANES`
        // replicates at once and holds their weights interleaved by family,
        // which reads the rows of every cell once for the group; it holds
        // `LANES + 1` weight vectors over the families while it runs.
        Draw::Shared => {
            let seed = seeds[0];
            // Per group, per cell, the arms of each replicate of the group.
            let groups = replicate_groups(n_replicates);
            let per_group: Vec<Vec<Option<Vec<ArmLevels>>>> = groups
                .par_iter()
                .map_init(Work::default, |work, &(first, count)| {
                    if count == LANES {
                        draw_group(
                            n_families,
                            seed,
                            first,
                            &mut work.weights,
                            &mut work.interleaved,
                        );
                    } else {
                        dirichlet_weights(
                            n_families,
                            replicate_seed(seed, first as u64),
                            &mut work.weights,
                        );
                    }
                    gathered
                        .iter()
                        .map(|cell| {
                            cell.as_ref().map(|cell| {
                                if count == LANES {
                                    both_arms(
                                        cell,
                                        &work.interleaved,
                                        &ages_sorted,
                                        cause,
                                        &mut work.group,
                                    )
                                } else {
                                    both_arms(
                                        cell,
                                        &work.weights,
                                        &ages_sorted,
                                        cause,
                                        &mut work.one,
                                    )
                                }
                            })
                        })
                        .collect()
                })
                .collect();
            // Replicate by cell, in replicate order.
            let per_replicate = groups
                .iter()
                .zip(&per_group)
                .flat_map(|(&(_, count), cells)| {
                    (0..count).map(move |r| {
                        cells
                            .iter()
                            .map(|arms| arms.as_ref().map(|arms| &arms[r]))
                            .collect::<Vec<_>>()
                    })
                });
            for (replicate, row) in per_replicate.enumerate() {
                for (c, arms) in row.iter().enumerate() {
                    let Some((a, b)) = arms else {
                        continue;
                    };
                    let range = c * block..(c + 1) * block;
                    scatter(a, replicate, n_replicates, &mut exposed_out[range.clone()]);
                    scatter(b, replicate, n_replicates, &mut comparator_out[range]);
                }
            }
        }
    }
    Ok((exposed_out, comparator_out, estimable))
}

/// One cell's exposed and comparator incidence at each age, in one replicate.
type ArmLevels = (Vec<f64>, Vec<f64>);

/// Both arms of one cell under `L` sets of cluster weights interleaved by
/// family, as [`Arm::cif_at_ages_lanes`] reads them, one entry per lane.
fn both_arms<const L: usize>(
    cell: &Cell,
    weights: &[f64],
    ages: &[f64],
    cause: i32,
    lanes: &mut Lanes<L>,
) -> Vec<ArmLevels> {
    let mut a = vec![[0.0f64; L]; ages.len()];
    let mut b = vec![[0.0f64; L]; ages.len()];
    cell.exposed
        .cif_at_ages_lanes(weights, ages, cause, lanes, &mut a);
    cell.comparator
        .cif_at_ages_lanes(weights, ages, cause, lanes, &mut b);
    (0..L)
        .map(|r| {
            (
                a.iter().map(|lane| lane[r]).collect(),
                b.iter().map(|lane| lane[r]).collect(),
            )
        })
        .collect()
}

/// Writes one replicate's value at each age into an age-major block.
///
/// `block` holds `n_replicates` values per age, so the value at age `a` of
/// replicate `r` goes to `block[a * n_replicates + r]`.
fn scatter(by_age: &[f64], replicate: usize, n_replicates: usize, block: &mut [f64]) {
    for (age, &value) in by_age.iter().enumerate() {
        block[age * n_replicates + replicate] = value;
    }
}

/// The risk difference of one cell at each age, from
/// [`cell_risk_differences`].
#[derive(Debug, Clone, PartialEq)]
pub struct CellRiskDifference {
    pub(crate) estimates: Vec<Option<f64>>,
    pub(crate) horizon: Option<f64>,
    pub(crate) draws: Vec<Vec<f64>>,
}

impl CellRiskDifference {
    /// The exposed arm's cumulative incidence of the cause minus the
    /// comparator arm's, at each age in the order given: the last step at or
    /// before the age, 0 before the first. `None` past the cell's horizon, and
    /// at every age when an arm has no row or no row of the cell has the cause
    /// as its status.
    #[must_use]
    pub fn estimates(&self) -> &[Option<f64>] {
        &self.estimates
    }

    /// The last time both arms are observed. An arm whose last exit is a
    /// censoring is observed up to that time, and one whose last exit is an
    /// event without limit. The smaller of the two arms', `None` when an arm
    /// has no row.
    #[must_use]
    pub const fn horizon(&self) -> Option<f64> {
        self.horizon
    }

    /// The bootstrap differences at each age in the order given, one per
    /// replicate. Empty when the cell is not estimable in the bootstrap, see
    /// [`bootstrap`].
    #[must_use]
    pub fn draws(&self) -> &[Vec<f64>] {
        &self.draws
    }
}

/// Each arm's cumulative incidence of one cell at each age, with its
/// horizon and bootstrap draws, from [`cell_incidences`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct CellIncidence {
    pub(crate) arms: Vec<Option<[f64; 2]>>,
    pub(crate) horizon: Option<f64>,
    pub(crate) draws: [Vec<Vec<f64>>; 2],
}

impl CellIncidence {
    /// The exposed and the comparator arm's cumulative incidence of the cause
    /// at each age in the order given: the last step at or before the age, 0
    /// before the first. `None` at every age when an arm has no row or no row
    /// of the cell has the cause as its status. The horizon is not applied.
    #[must_use]
    pub fn arms(&self) -> &[Option<[f64; 2]>] {
        &self.arms
    }

    /// The last time both arms are observed, as in [`CellRiskDifference`].
    #[must_use]
    pub const fn horizon(&self) -> Option<f64> {
        self.horizon
    }

    /// The bootstrap incidence of the exposed arm and of the comparator arm
    /// at each age in the order given, one per replicate. Empty when the cell
    /// is not estimable in the bootstrap, see [`bootstrap`].
    #[must_use]
    pub const fn draws(&self) -> &[Vec<Vec<f64>>; 2] {
        &self.draws
    }
}

/// The horizon of one arm of a cell: `None` without rows, its last exit when
/// a censoring falls then, and unbounded otherwise.
fn arm_horizon(data: &SurvData<'_>, exposed: &[bool], rows: &[u32], arm: bool) -> Option<f64> {
    let (stop, status) = (data.followup().stop(), data.followup().status());
    let mut last: Option<f64> = None;
    let mut last_censored: Option<f64> = None;
    for &row in rows {
        let r = row as usize;
        if exposed[r] != arm {
            continue;
        }
        last = Some(last.map_or(stop[r], |t| t.max(stop[r])));
        if status[r] == 0 {
            last_censored = Some(last_censored.map_or(stop[r], |t| t.max(stop[r])));
        }
    }
    let last = last?;
    Some(match last_censored {
        Some(censored) if censored >= last => last,
        _ => f64::INFINITY,
    })
}

/// The exposed and the comparator incidence of one cell at `ages`, before the
/// horizon is applied.
fn cell_arms(
    data: &SurvData<'_>,
    exposed: &[bool],
    rows: &[u32],
    ages: &[f64],
    cause: u32,
    opts: &AalenJohansenOptions,
) -> Result<Vec<Option<[f64; 2]>>> {
    let code = i32::try_from(cause)
        .map_err(|_| Error::out_of_range("the cause must fit an i32 status"))?;
    let status = data.followup().status();
    if !rows.iter().any(|&r| status[r as usize] == code) {
        return Ok(vec![None; ages.len()]);
    }
    let pick = |column: &[f64]| -> Vec<f64> { rows.iter().map(|&r| column[r as usize]).collect() };
    let stop = pick(data.followup().stop());
    let cell_status: Vec<i32> = rows.iter().map(|&r| status[r as usize]).collect();
    let group: Vec<u32> = rows
        .iter()
        .map(|&r| u32::from(exposed[r as usize]))
        .collect();
    let weight = data.weight().map(pick);
    let mut builder = SurvData::builder(&stop, &cell_status).n_codes(data.followup().n_codes());
    if let Some(weight) = &weight {
        builder = builder.weights(CaseWeights::new(weight)?);
    }
    let curves = estimate(&builder.build()?, Some(&group), opts)?;
    let column = curves
        .causes
        .binary_search(&cause)
        .map_err(|_| Error::out_of_range("the cause is outside the status codes"))?;
    let cif = &curves.cif[column];
    Ok(ages
        .iter()
        .map(|&age| {
            Some([
                incidence_at(&curves, cif, 1, age)?,
                incidence_at(&curves, cif, 0, age)?,
            ])
        })
        .collect())
}

/// The incidence `cif` of group `group` at `age`: the last step at or before
/// it, 0 before the first, `None` for a group without rows in the curves.
fn incidence_at(curves: &Curves, cif: &[f64], group: u32, age: f64) -> Option<f64> {
    let mut seen = false;
    let mut last: Option<(f64, f64)> = None;
    for ((&g, &time), &value) in curves.group.iter().zip(&curves.time).zip(cif) {
        if g != group {
            continue;
        }
        seen = true;
        if time <= age && last.is_none_or(|(at, _)| time >= at) {
            last = Some((time, value));
        }
    }
    seen.then(|| last.map_or(0.0, |(_, value)| value))
}

#[cfg(test)]
mod curve_tests {
    use super::{AalenJohansenOptions, Curves, by_strata};
    use crate::error::Result;
    use crate::surv::SurvData;
    use crate::timefix::TimeFix;
    use epistat_testkit::Tolerance;

    /// The curves of the rows, with times compared as they are.
    fn curves(
        time: &[f64],
        event: &[i32],
        weight: &[f64],
        group: &[u32],
        entry: Option<&[f64]>,
    ) -> Result<Curves> {
        let n_codes = event
            .iter()
            .copied()
            .max()
            .unwrap_or(1)
            .max(1)
            .unsigned_abs();
        let mut builder = SurvData::builder(time, event)
            .n_codes(n_codes)
            .prior_weight(weight)
            .strata(group);
        if let Some(entry) = entry {
            builder = builder.entry(entry);
        }
        by_strata(
            &builder.build()?,
            &AalenJohansenOptions {
                timefix: TimeFix::Exact,
            },
        )
    }

    const CLOSE: Tolerance = Tolerance::exact().abs(1e-12);

    /// `survival::survfit(Surv(time, state) ~ 1, weights = wt)`, R 4.6.1,
    /// survival 3.8.6. Rows are
    /// `(time, n_risk, event_free, cause 1, cause 2)`.
    #[test]
    fn matches_r_survfit_with_weights() {
        let time = [1.0, 2.0, 2.0, 4.0, 5.0, 6.0, 6.0, 8.0, 9.0, 10.0];
        let event = [1, 2, 1, 0, 1, 2, 1, 0, 2, 1];
        let weight = [1.0, 1.0, 1.0, 1.0, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25];
        let reference = [
            (1.0, 5.5, 0.818_181_818_181_818, 0.181_818_181_818_182, 0.0),
            (
                2.0,
                4.5,
                0.454_545_454_545_455,
                0.363_636_363_636_364,
                0.181_818_181_818_182,
            ),
            (
                4.0,
                2.5,
                0.454_545_454_545_455,
                0.363_636_363_636_364,
                0.181_818_181_818_182,
            ),
            (
                5.0,
                1.5,
                0.378_787_878_787_879,
                0.439_393_939_393_939,
                0.181_818_181_818_182,
            ),
            (
                6.0,
                1.25,
                0.227_272_727_272_727,
                0.515_151_515_151_515,
                0.257_575_757_575_758,
            ),
            (
                8.0,
                0.75,
                0.227_272_727_272_727,
                0.515_151_515_151_515,
                0.257_575_757_575_758,
            ),
            (
                9.0,
                0.5,
                0.113_636_363_636_364,
                0.515_151_515_151_515,
                0.371_212_121_212_121,
            ),
            (
                10.0,
                0.25,
                0.0,
                0.628_787_878_787_879,
                0.371_212_121_212_121,
            ),
        ];
        let out = curves(&time, &event, &weight, &[0; 10], None).unwrap();
        assert_eq!(out.causes, vec![1, 2]);
        assert_eq!(out.time.len(), reference.len());
        for (row, &(t, risk, free, c1, c2)) in reference.iter().enumerate() {
            assert!(CLOSE.accepts(out.time[row], t));
            assert!(CLOSE.accepts(out.n_risk[row], risk), "n_risk at {t}");
            assert!(CLOSE.accepts(out.event_free[row], free), "S at {t}");
            assert!(CLOSE.accepts(out.cif[0][row], c1), "F_1 at {t}");
            assert!(CLOSE.accepts(out.cif[1][row], c2), "F_2 at {t}");
        }
    }

    /// Groups are estimated separately and come back in code order, whatever
    /// the row order.
    #[test]
    fn groups_are_estimated_separately() {
        let time = [2.0, 1.0, 1.0, 3.0];
        let event = [1, 1, 0, 0];
        let out = curves(&time, &event, &[1.0; 4], &[1, 1, 0, 0], None).unwrap();
        assert_eq!(out.group, vec![0, 0, 1, 1]);
        assert_eq!(out.time, vec![1.0, 3.0, 1.0, 2.0]);
        assert_eq!(out.cif[0], vec![0.0, 0.0, 0.5, 1.0]);
        assert_eq!(out.n_at_risk, vec![2.0, 1.0, 2.0, 1.0]);
    }

    /// Hand-computed: two people from 0, a third only from 2.5, so at $t = 1$ the
    /// risk set is 2 and the hazard $1/2$. At $t = 3$ the late entrant and the
    /// person leaving at 4 are at risk.
    #[test]
    fn a_late_entrant_is_not_at_risk_before_they_enter() {
        let entry = [0.0, 0.0, 2.5];
        let time = [1.0, 4.0, 3.0];
        let event = [1, 0, 1];
        let out = curves(&time, &event, &[1.0; 3], &[0; 3], Some(&entry)).unwrap();
        assert_eq!(out.time, vec![1.0, 3.0, 4.0]);
        assert_eq!(out.n_risk, vec![2.0, 2.0, 1.0]);
        assert!(CLOSE.accepts(out.cif[0][0], 0.5));
        assert!(CLOSE.accepts(out.cif[0][1], 0.75));
        assert!(CLOSE.accepts(out.event_free[1], 0.25));
    }

    /// Someone entering exactly at an exit time is not at risk at it.
    #[test]
    fn the_risk_set_is_strict_on_entry_and_inclusive_on_exit() {
        let entry = [0.0, 0.0, 2.0];
        let time = [2.0, 5.0, 6.0];
        let out = curves(&time, &[1, 0, 0], &[1.0; 3], &[0; 3], Some(&entry)).unwrap();
        assert_eq!(out.n_risk, vec![2.0, 2.0, 1.0]);
    }

    #[test]
    fn everyone_censored_has_no_incidence_and_stays_event_free() {
        let out = curves(&[1.0, 2.0], &[0, 0], &[1.0; 2], &[0; 2], None).unwrap();
        assert!(out.cif[0].iter().all(|&v| v == 0.0));
        assert_eq!(out.event_free, vec![1.0, 1.0]);
        assert_eq!(out.n_event, vec![0.0, 0.0]);
    }
}

#[cfg(test)]
mod tests {
    use super::{
        BootstrapOptions, Cell, Draw, Error, RowWindows, Scratch, advance_step, bootstrap, scatter,
    };
    use crate::surv::SurvData;
    use epistat_core::{Bootstrap, Seed};
    use epistat_rng::{dirichlet_weights, replicate_seed};

    #[test]
    fn advance_steps_the_survival_and_each_incidence() {
        // Four at risk, one event of cause 0: S = 3/4, F = (1/4, 0).
        let mut survival = 1.0;
        let mut incidence = [0.0, 0.0];
        advance_step(&mut survival, 4.0, 1.0, &[1.0, 0.0], &mut incidence);
        assert_eq!(survival.to_bits(), 0.75_f64.to_bits());
        assert_eq!(
            incidence.map(f64::to_bits),
            [0.25_f64, 0.0].map(f64::to_bits)
        );
        // Three at risk, one event of each cause: S = 3/4 * 1/3 = 1/4, and each
        // incidence gains (3/4) (1/3) = 1/4.
        advance_step(&mut survival, 3.0, 2.0, &[1.0, 1.0], &mut incidence);
        assert_eq!(survival.to_bits(), (0.75_f64 * (1.0 - 2.0 / 3.0)).to_bits());
        assert_eq!(
            incidence[0].to_bits(),
            (0.25_f64 + 0.75 * 1.0 / 3.0).to_bits()
        );
        assert_eq!(incidence[1].to_bits(), (0.75_f64 * 1.0 / 3.0).to_bits());
        // Nobody at risk moves nothing.
        let before = (survival, incidence);
        advance_step(&mut survival, 0.0, 0.0, &[0.0, 0.0], &mut incidence);
        assert_eq!((survival, incidence), before);
    }

    fn cell(time: &[f64], event: &[i32], exposed: &[bool], family: &[u32]) -> Cell {
        let weight = vec![1.0; time.len()];
        let rows: Vec<u32> = (0..time.len() as u32).collect();
        Cell::gather(&rows, time, event, &weight, family, exposed, Draw::PerCell)
            .expect("both arms present")
    }

    /// Worked by hand.
    ///
    /// The exposed arm is two people. At time 1 one has the outcome: 1 of 2 at
    /// risk, so the increment is `S(1-) * 1/2 = 1 * 0.5`. At time 2 the other is
    /// censored, which moves the number at risk and not the incidence.
    #[test]
    fn cumulative_incidence_matches_a_hand_computed_curve() {
        let c = cell(
            &[1.0, 2.0, 5.0],
            &[1, 0, 0],
            &[true, true, false],
            &[0, 1, 2],
        );
        let ages = [0.5, 1.0, 2.0, 3.0];
        let mut out = [0.0; 4];
        let mut scratch = Scratch::default();
        c.exposed
            .cif_at_ages(&[1.0, 1.0, 1.0], &ages, 1, &mut scratch, &mut out);

        assert!((out[0] - 0.0).abs() < 1e-12, "before any event: {out:?}");
        assert!((out[1] - 0.5).abs() < 1e-12, "at the event: {out:?}");
        assert!(
            (out[2] - 0.5).abs() < 1e-12,
            "censoring moves nothing: {out:?}"
        );
        assert!(
            (out[3] - 0.5).abs() < 1e-12,
            "flat past the last time: {out:?}"
        );
    }

    /// A competing event must hold the other cause's incidence below what
    /// one-minus-Kaplan-Meier would give.
    #[test]
    fn a_competing_event_holds_the_incidence_below_naive_survival() {
        let c = cell(
            &[1.0, 2.0, 3.0, 9.0],
            &[2, 1, 0, 0],
            &[true, true, true, false],
            &[0, 1, 2, 3],
        );
        let mut out = [0.0; 1];
        let mut scratch = Scratch::default();
        c.exposed
            .cif_at_ages(&[1.0; 4], &[3.0], 1, &mut scratch, &mut out);

        // S(2-) = 1 - 1/3 = 2/3, and the cause-1 event has 2 at risk:
        // F_1(3) = (2/3)(1/2) = 1/3, below the 1/2 that ignoring the competing
        // cause would give.
        assert!((out[0] - 1.0 / 3.0).abs() < 1e-12, "{out:?}");
        assert!(out[0] < 0.5);
    }

    /// The re-indexing a code shared across cells would get wrong.
    #[test]
    fn families_are_numbered_within_the_cell_not_the_cohort() {
        let time = [1.0, 2.0, 3.0, 4.0];
        let event = [1, 0, 1, 0];
        let weight = [1.0; 4];
        let family = [10, 20, 30, 40];
        let exposed = [true, false, true, false];
        let c = Cell::gather(
            &[0, 3],
            &time,
            &event,
            &weight,
            &family,
            &exposed,
            Draw::PerCell,
        )
        .expect("both arms present");

        assert_eq!(c.n_families, 2, "two families in the cell, not forty-one");
        let families = |arm: &super::Arm| arm.rows.iter().map(|row| row.family).collect::<Vec<_>>();
        assert_eq!(families(&c.exposed), vec![0], "renumbered from zero");
        assert_eq!(families(&c.comparator), vec![1], "renumbered from zero");
    }

    #[test]
    fn a_cell_with_one_arm_empty_is_not_an_estimate() {
        let time = [1.0, 2.0];
        let event = [1, 0];
        let weight = [1.0; 2];
        let family = [0, 1];
        let exposed = [true, true];
        assert!(
            Cell::gather(
                &[0, 1],
                &time,
                &event,
                &weight,
                &family,
                &exposed,
                Draw::PerCell
            )
            .is_none()
        );
    }

    /// The block the caller reads as `[age][replicate]`.
    #[test]
    fn a_replicate_lands_in_its_column_of_the_age_major_block() {
        let mut block = vec![0.0; 6];
        scatter(&[1.0, 2.0], 0, 3, &mut block);
        scatter(&[10.0, 20.0], 2, 3, &mut block);
        assert_eq!(block, vec![1.0, 0.0, 10.0, 2.0, 0.0, 20.0]);
    }

    #[test]
    fn a_malformed_row_list_is_refused_rather_than_read() {
        let refused = |rows: Vec<u32>, offsets: Vec<u32>, n_rows: usize| {
            RowWindows::new(rows, offsets, n_rows, "cell").err()
        };
        assert_eq!(
            refused(vec![0], vec![], 1),
            Some(Error::order("cell_offsets must not be empty"))
        );
        assert!(
            refused(vec![0, 1], vec![0, 2, 1], 2).is_some(),
            "decreasing"
        );
        assert!(refused(vec![0], vec![0, 2], 1).is_some(), "past the rows");
        assert_eq!(
            refused(vec![0, 5], vec![0, 2], 3),
            Some(Error::out_of_range("cell_rows indexes past the frame"))
        );
    }

    #[test]
    fn a_window_reads_its_own_slice_of_the_row_list() {
        let windows = RowWindows::new(vec![0, 2, 1, 2], vec![0, 2, 2, 4], 3, "cell").unwrap();
        assert_eq!(windows.len(), 3);
        assert_eq!(windows.get(0), Ok(&[0_u32, 2][..]));
        assert_eq!(windows.get(1), Ok(&[] as &[u32]));
        assert_eq!(windows.get(2), Ok(&[1_u32, 2][..]));
    }

    #[test]
    fn the_bootstrap_is_reproducible_and_flags_a_cell_with_one_arm() {
        let (time, event) = ([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [1, 0, 2, 1, 0, 1]);
        let data = SurvData::builder(&time, &event)
            .n_codes(2)
            .cluster(&[0, 1, 2, 3, 4, 5])
            .build()
            .unwrap();
        let exposed = [true, true, true, false, false, false];
        let cells =
            RowWindows::new(vec![0, 1, 2, 3, 4, 5, 0, 1], vec![0, 6, 8], 6, "cell").unwrap();
        let run = || {
            bootstrap(
                &data,
                &exposed,
                &cells,
                Bootstrap::new(5, Seed(7)),
                &[4.0, 2.0],
                1,
                &BootstrapOptions::new(Draw::PerCell),
            )
            .unwrap()
        };
        let (exposed, comparator, estimable) = run();
        assert_eq!(estimable, vec![true, false]);
        assert_eq!(exposed.len(), 2 * 2 * 5);
        assert!(exposed[..10].iter().all(|v| (0.0..=1.0).contains(v)));
        assert!(exposed[10..].iter().all(|&v| v.to_bits() == 0));
        assert!(comparator[10..].iter().all(|&v| v.to_bits() == 0));
        let again = run();
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&exposed), bits(&again.0));
        assert_eq!(bits(&comparator), bits(&again.1));
    }

    /// The draws of the replicates run four at a time have the bits of each
    /// replicate run alone through the one-replicate reference, under both
    /// draws, with a group of four and a remainder, on 1 and 4 threads.
    #[test]
    fn replicates_in_lanes_have_the_bits_of_one_replicate_at_a_time() {
        let n = 301;
        let mut stream = epistat_rng::Stream::seeded(Seed(3));
        let time: Vec<f64> = (0..n).map(|_| (stream.uniform() * 40.0).ceil()).collect();
        let event: Vec<i32> = (0..n)
            .map(|_| {
                let u = stream.uniform();
                i32::from(u < 0.3) + i32::from(u < 0.1)
            })
            .collect();
        let weight: Vec<f64> = (0..n)
            .map(|_| {
                if stream.uniform() < 0.05 {
                    0.0
                } else {
                    0.5 + stream.uniform()
                }
            })
            .collect();
        let family: Vec<u32> = (0..n as u32).map(|i| 1000 + i / 3).collect();
        let exposed: Vec<bool> = (0..n).map(|i| i % 2 == 0).collect();
        let data = SurvData::builder(&time, &event)
            .n_codes(2)
            .weights(epistat_core::CaseWeights::new(&weight).unwrap())
            .cluster(&family)
            .build()
            .unwrap();
        let mut rows: Vec<u32> = (0..n as u32).collect();
        rows.extend((0..n as u32).filter(|i| i % 5 != 0));
        let cells = RowWindows::new(
            rows.clone(),
            vec![0, n as u32, rows.len() as u32],
            n,
            "cell",
        )
        .unwrap();
        let ages = [0.5, 3.0, 10.0, 25.5, 40.0, 41.0];
        let replicates = 7;
        for draw in [Draw::PerCell, Draw::Shared] {
            let runs = epistat_testkit::on_threads(&[1, 4], || {
                bootstrap(
                    &data,
                    &exposed,
                    &cells,
                    Bootstrap::new(replicates, Seed(19)),
                    &ages,
                    1,
                    &BootstrapOptions::new(draw),
                )
                .unwrap()
            });
            let root = replicate_seed(Seed(19), 0);
            let n_shared = data.n_clusters();
            for c in 0..cells.len() {
                let cell = Cell::gather(
                    cells.window(c),
                    &time,
                    &event,
                    &weight,
                    data.cluster().unwrap(),
                    &exposed,
                    draw,
                )
                .unwrap();
                let (seed, n_families) = match draw {
                    Draw::PerCell => (replicate_seed(Seed(19), c as u64), cell.n_families),
                    Draw::Shared => (root, n_shared),
                };
                for r in 0..replicates {
                    let mut weights = Vec::new();
                    dirichlet_weights(n_families, replicate_seed(seed, r as u64), &mut weights);
                    let mut scratch = Scratch::default();
                    let (mut a, mut b) = ([0.0; 6], [0.0; 6]);
                    cell.exposed
                        .cif_at_ages(&weights, &ages, 1, &mut scratch, &mut a);
                    cell.comparator
                        .cif_at_ages(&weights, &ages, 1, &mut scratch, &mut b);
                    for (yes, no, _) in &runs {
                        for age in 0..ages.len() {
                            let at = (c * ages.len() + age) * replicates + r;
                            assert_eq!(yes[at].to_bits(), a[age].to_bits());
                            assert_eq!(no[at].to_bits(), b[age].to_bits());
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn windows_that_do_not_fit_are_refused() {
        let data = SurvData::builder(&[1.0], &[1])
            .cluster(&[0])
            .build()
            .unwrap();
        let exposed = [true];
        let opts = BootstrapOptions::new(Draw::PerCell);
        let wide = RowWindows::new(vec![0], vec![0, 1], 2, "cell").unwrap();
        assert!(
            bootstrap(
                &data,
                &exposed,
                &wide,
                Bootstrap::new(2, Seed(1)),
                &[1.0],
                1,
                &opts
            )
            .is_err()
        );
        let none = RowWindows::new(vec![], vec![0], 1, "cell").unwrap();
        let (exposed, _, estimable) = bootstrap(
            &data,
            &exposed,
            &none,
            Bootstrap::new(2, Seed(1)),
            &[1.0],
            1,
            &BootstrapOptions::new(Draw::Shared),
        )
        .unwrap();
        assert!(exposed.is_empty() && estimable.is_empty());
    }
}

#[cfg(test)]
mod estimate_tests {
    use super::{
        AalenJohansenOptions, BootstrapOptions, Curves, Draw, RowWindows, bootstrap, by_strata,
    };
    use crate::surv::SurvData;
    use crate::timefix::TimeFix;
    use epistat_core::{Bootstrap, Seed};

    const EXACT: AalenJohansenOptions = AalenJohansenOptions {
        timefix: TimeFix::Exact,
    };

    fn bits(values: &[f64]) -> Vec<u64> {
        values.iter().map(|v| v.to_bits()).collect()
    }

    fn same(a: &Curves, b: &Curves) {
        assert_eq!(a.causes, b.causes);
        assert_eq!(a.group, b.group);
        for (x, y) in [
            (&a.time, &b.time),
            (&a.n_risk, &b.n_risk),
            (&a.n_at_risk, &b.n_at_risk),
            (&a.n_event, &b.n_event),
            (&a.event_free, &b.event_free),
        ] {
            assert_eq!(bits(x), bits(y));
        }
        for (x, y) in a.cif.iter().zip(&b.cif) {
            assert_eq!(bits(x), bits(y));
        }
    }

    const TIME: [f64; 8] = [1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 5.0, 6.0];
    const EVENT: [i32; 8] = [1, 2, 0, 1, 1, 2, 0, 1];
    const WEIGHT: [f64; 8] = [1.0, 0.5, 2.0, 1.5, 0.25, 1.0, 1.0, 3.0];
    const START: [f64; 8] = [0.0, 0.5, 0.0, 1.0, 0.0, 2.0, 0.0, 3.0];
    const GROUP: [u32; 8] = [0, 1, 0, 1, 0, 1, 0, 1];

    #[test]
    fn the_estimate_counts_its_rows_and_adds_up() {
        let data = SurvData::builder(&TIME, &EVENT)
            .entry(&START)
            .n_codes(2)
            .prior_weight(&WEIGHT)
            .strata(&GROUP)
            .build()
            .unwrap();
        let new = by_strata(&data, &EXACT).unwrap();
        assert_eq!((new.n_rows, new.n_used), (8, 8));
        // Each group's event-free probability and incidences add up to 1.
        for group in [0, 1] {
            let last = new.group.iter().rposition(|&g| g == group).unwrap();
            let total = new.event_free[last] + new.cif[0][last] + new.cif[1][last];
            assert!((total - 1.0).abs() < 1e-12, "{total}");
        }
    }

    #[test]
    fn strata_come_back_as_the_callers_codes() {
        let strata: Vec<u32> = GROUP.iter().map(|&g| 10 + 20 * g).collect();
        let data = SurvData::builder(&TIME, &EVENT)
            .n_codes(2)
            .strata(&strata)
            .build()
            .unwrap();
        let new = by_strata(&data, &EXACT).unwrap();
        let coded = SurvData::builder(&TIME, &EVENT)
            .n_codes(2)
            .strata(&GROUP)
            .build()
            .unwrap();
        let old = by_strata(&coded, &EXACT).unwrap();
        assert!(new.group.iter().all(|g| [10, 30].contains(g)));
        let relabelled: Vec<u32> = old.group.iter().map(|&g| 10 + 20 * g).collect();
        assert_eq!(new.group, relabelled);
        assert_eq!(bits(&new.event_free), bits(&old.event_free));
    }

    #[test]
    fn rows_of_weight_zero_are_not_used_and_are_counted() {
        let weight = [1.0, 0.0, 2.0, 1.5, 0.0, 1.0, 1.0, 3.0];
        let data = SurvData::builder(&TIME, &EVENT)
            .n_codes(2)
            .prior_weight(&weight)
            .strata(&GROUP)
            .build()
            .unwrap();
        let new = by_strata(&data, &EXACT).unwrap();
        let keep = [0usize, 2, 3, 5, 6, 7];
        let pick = |c: &[f64]| keep.iter().map(|&i| c[i]).collect::<Vec<_>>();
        let kept_event: Vec<i32> = keep.iter().map(|&i| EVENT[i]).collect();
        let kept_group: Vec<u32> = keep.iter().map(|&i| GROUP[i]).collect();
        let (kept_time, kept_weight) = (pick(&TIME), pick(&weight));
        let kept = SurvData::builder(&kept_time, &kept_event)
            .n_codes(2)
            .prior_weight(&kept_weight)
            .strata(&kept_group)
            .build()
            .unwrap();
        let old = by_strata(&kept, &EXACT).unwrap();
        same(&new, &old);
        assert_eq!((new.n_rows, new.n_used), (8, 6));
    }

    #[test]
    fn every_code_is_a_cause_whether_observed_or_not() {
        let data = SurvData::builder(&TIME, &EVENT).n_codes(4).build().unwrap();
        let new = by_strata(&data, &EXACT).unwrap();
        assert_eq!(new.causes, vec![1, 2, 3, 4]);
        assert_eq!(new.cif.len(), 4);
        assert!(new.cif[2].iter().chain(&new.cif[3]).all(|&v| v == 0.0));
    }

    #[test]
    fn the_default_tie_rule_merges_times_that_differ_by_rounding() {
        let time = [1.0, 1.0 + 1e-12, 2.0];
        let status = [1, 0, 1];
        let data = SurvData::builder(&time, &status).build().unwrap();
        let fixed = by_strata(&data, &AalenJohansenOptions::default()).unwrap();
        assert_eq!(fixed.time, vec![1.0, 2.0]);
        assert_eq!(fixed.n_at_risk, vec![3.0, 1.0]);
        let exact = by_strata(&data, &EXACT).unwrap();
        assert_eq!(exact.time.len(), 3);
    }

    #[test]
    fn nothing_used_gives_no_rows() {
        let data = SurvData::builder(&TIME, &EVENT)
            .prior_weight(&[0.0; 8])
            .n_codes(2)
            .build()
            .unwrap();
        let new = by_strata(&data, &EXACT).unwrap();
        assert!(new.time.is_empty() && new.group.is_empty());
        assert_eq!((new.n_rows, new.n_used), (8, 0));
        assert_eq!(new.cif.len(), 2);
    }

    struct Fixture {
        time: Vec<f64>,
        event: Vec<i32>,
        weight: Vec<f64>,
        family: Vec<u32>,
        exposed: Vec<bool>,
        cells: RowWindows,
    }

    fn frame() -> Fixture {
        let n = 60;
        let mut rows = Vec::new();
        let mut offsets = vec![0u32];
        for (start, len) in [(0usize, 40usize), (10, 30), (20, 40)] {
            rows.extend((start..start + len).map(|i| i as u32));
            offsets.push(rows.len() as u32);
        }
        Fixture {
            time: (0..n).map(|i| 1.0 + ((i * 7) % 11) as f64).collect(),
            event: (0..n).map(|i| [0, 1, 2, 1][i % 4]).collect(),
            weight: (0..n).map(|i| 0.5 + (i % 3) as f64).collect(),
            family: (0..n).map(|i| ((i * 5) % 9) as u32).collect(),
            exposed: (0..n).map(|i| i % 3 != 0).collect(),
            cells: RowWindows::new(rows, offsets, n, "cell").unwrap(),
        }
    }

    #[test]
    fn the_bootstrap_is_reproducible_and_the_draw_modes_differ() {
        let Fixture {
            time,
            event,
            weight,
            family,
            exposed,
            cells,
        } = frame();
        let seeds = Bootstrap::new(7, Seed(3));
        let ages = [0.5, 6.0, 3.0, 30.0];
        let data = SurvData::builder(&time, &event)
            .n_codes(2)
            .prior_weight(&weight)
            .cluster(&family)
            .build()
            .unwrap();
        let mut results = Vec::new();
        for draw in [Draw::PerCell, Draw::Shared] {
            let opts = BootstrapOptions {
                draw,
                timefix: TimeFix::Exact,
            };
            let first = bootstrap(&data, &exposed, &cells, seeds, &ages, 1, &opts).unwrap();
            let second = bootstrap(&data, &exposed, &cells, seeds, &ages, 1, &opts).unwrap();
            assert_eq!(bits(&first.0), bits(&second.0));
            assert_eq!(bits(&first.1), bits(&second.1));
            assert_eq!(first.2, second.2);
            results.push(first);
        }
        assert_ne!(bits(&results[0].0), bits(&results[1].0));
    }

    /// A row of weight 0 and the cluster it alone belongs to are not in the cell.
    #[test]
    fn the_bootstrap_leaves_out_rows_of_weight_zero() {
        let time = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let event = [1, 0, 2, 1, 0, 1];
        let weight = [1.0, 1.0, 2.0, 1.0, 0.5, 0.0];
        let family = [0, 1, 2, 0, 1, 3];
        let exposed = [true, true, true, false, false, false];
        let data = SurvData::builder(&time, &event)
            .n_codes(2)
            .prior_weight(&weight)
            .cluster(&family)
            .build()
            .unwrap();
        let all = RowWindows::new((0..6).collect(), vec![0, 6], 6, "cell").unwrap();
        let opts = BootstrapOptions {
            draw: Draw::PerCell,
            timefix: TimeFix::Exact,
        };
        let new = bootstrap(
            &data,
            &exposed,
            &all,
            Bootstrap::new(5, Seed(9)),
            &[2.0, 6.0],
            1,
            &opts,
        )
        .unwrap();
        let first_five = SurvData::builder(&time[..5], &event[..5])
            .n_codes(2)
            .prior_weight(&weight[..5])
            .cluster(&family[..5])
            .build()
            .unwrap();
        let first = RowWindows::new((0..5).collect(), vec![0, 5], 5, "cell").unwrap();
        let old = bootstrap(
            &first_five,
            &exposed[..5],
            &first,
            Bootstrap::new(5, Seed(9)),
            &[2.0, 6.0],
            1,
            &opts,
        )
        .unwrap();
        assert_eq!(bits(&new.0), bits(&old.0));
        assert_eq!(bits(&new.1), bits(&old.1));
    }

    #[test]
    fn the_bootstrap_refuses_what_it_cannot_read() {
        let Fixture {
            time,
            event,
            family,
            exposed,
            cells,
            ..
        } = frame();
        let run = |data: &SurvData<'_>, exposed: &[bool], cause: u32| {
            bootstrap(
                data,
                exposed,
                &cells,
                Bootstrap::new(10, Seed(1)),
                &[1.0],
                cause,
                &BootstrapOptions::new(Draw::PerCell),
            )
        };
        let build = || SurvData::builder(&time, &event).n_codes(2);
        let with = build().cluster(&family).build().unwrap();
        assert!(run(&with, &exposed, 1).is_ok());
        assert!(run(&with, &exposed[1..], 1).is_err(), "exposed length");
        assert!(run(&with, &exposed, 0).is_err(), "censoring is no cause");
        assert!(run(&with, &exposed, 3).is_err(), "cause above n_codes");
        let without = build().build().unwrap();
        assert!(run(&without, &exposed, 1).is_err(), "no cluster column");
        let start = vec![0.0; time.len()];
        let entry = build().cluster(&family).entry(&start).build().unwrap();
        assert!(run(&entry, &exposed, 1).is_err(), "delayed entry");
    }
}

#[cfg(test)]
#[expect(
    clippy::cast_possible_wrap,
    reason = "the sizes in these tests are small"
)]
mod variance_tests {
    use super::{AalenJohansenOptions, AalenJohansenVarianceOptions, Error, variance};
    use crate::surv::SurvData;

    /// With no censoring and one cause the estimate is the empirical
    /// distribution function, and the influence of a subject is
    /// `(1[T <= t] - F(t)) / n`, so the variance is `F (1 - F) / n`. Worked by
    /// hand at four exit times for `n = 8`, with ties.
    #[test]
    fn without_censoring_the_variance_is_binomial() {
        let stop = [1.0, 2.0, 2.0, 3.0, 4.0, 5.0, 5.0, 6.0];
        let status = [1; 8];
        let data = SurvData::builder(&stop, &status)
            .n_codes(1)
            .build()
            .unwrap();
        let got = variance(
            &data,
            None,
            &AalenJohansenOptions::default(),
            &AalenJohansenVarianceOptions::default(),
        )
        .unwrap();
        let cumulative = [1.0, 3.0, 4.0, 5.0, 7.0, 8.0];
        for (t, &count) in cumulative.iter().enumerate() {
            let f = count / 8.0;
            let expected = (f * (1.0 - f) / 8.0_f64).sqrt();
            assert!((got.se_cif[0][t] - expected).abs() < 1e-15, "cif at {t}");
            assert!(
                (got.se_event_free[t] - expected).abs() < 1e-15,
                "event free at {t}"
            );
            assert!((got.cif[0][t] - f).abs() < 1e-15);
        }
    }

    /// Two rows of one id are one cluster: their influences are added before
    /// they are squared, so a subject followed in two pieces has the variance of
    /// the subject, which is not that of two independent rows.
    #[test]
    fn rows_of_one_id_are_one_cluster() {
        // Subject 0 is at risk on (0, 2] and has an event of cause 1 on (2, 3].
        let start = [0.0, 2.0, 0.0, 0.0];
        let stop = [2.0, 3.0, 2.0, 3.0];
        let status = [0, 1, 1, 0];
        let id = [0, 0, 1, 2];
        let whole = SurvData::builder(&stop, &status)
            .entry(&start)
            .id(&id)
            .n_codes(1)
            .build()
            .unwrap();
        let rows = SurvData::builder(&stop, &status)
            .entry(&start)
            .n_codes(1)
            .build()
            .unwrap();
        let opts = AalenJohansenOptions::default();
        let by_id = variance(
            &whole,
            None,
            &opts,
            &AalenJohansenVarianceOptions::default(),
        )
        .unwrap();
        let by_row =
            variance(&rows, None, &opts, &AalenJohansenVarianceOptions::default()).unwrap();
        assert_eq!(by_id.groups[0].clusters, vec![0, 1, 2]);
        assert_eq!(by_row.groups[0].clusters, vec![0, 1, 2, 3]);
        // the estimates are the same, the errors are not
        assert_eq!(by_id.cif, by_row.cif);
        assert!(
            by_id.se_cif[0]
                .iter()
                .zip(&by_row.se_cif[0])
                .any(|(a, b)| (a - b).abs() > 1e-6)
        );
    }

    /// The variance of the influence function at the times asked for is the
    /// reported variance, for more clusters than one block holds and a last
    /// block that is not full.
    #[test]
    fn the_influence_values_sum_to_the_variance_across_blocks() {
        let n = 3 * super::influence::BLOCK + 17;
        let stop: Vec<f64> = (0..n).map(|i| 1.0 + ((i * 7919) % 23) as f64).collect();
        let outcome: Vec<i32> = (0..n).map(|i| ((i * 31) % 4) as i32).collect();
        let weight: Vec<f64> = (0..n).map(|i| 0.5 + ((i * 13) % 5) as f64 * 0.25).collect();
        let data = SurvData::builder(&stop, &outcome)
            .n_codes(3)
            .prior_weight(&weight)
            .build()
            .unwrap();
        let times: Vec<f64> = (1..=24).map(f64::from).collect();
        let v = AalenJohansenVarianceOptions {
            horizons: vec![],
            influence_times: times.clone(),
        };
        let got = variance(&data, None, &AalenJohansenOptions::default(), &v).unwrap();
        let g = &got.groups[0];
        assert_eq!(g.clusters.len(), n);
        let width = 4;
        let influence = g.influence.as_ref().unwrap();
        assert_eq!(influence.n_columns(), times.len() * width);
        let covariance = influence.variance(None).unwrap();
        // The recursion sums the squares of the `n` values uncentred and in
        // blocks, the influence function centres them and sums in lanes: each
        // sum of `n` squares carries a relative error of at most `n eps / 2`,
        // the mean is zero up to rounding, and the square root halves the
        // relative error, so the two standard errors differ by at most
        // `n eps` relative.
        let tolerance = n as f64 * f64::EPSILON;
        for (t, &time) in got.time.iter().enumerate() {
            let k = times
                .iter()
                .position(|&x| (x - time).abs() < 1e-12)
                .unwrap();
            for s in 0..width {
                let j = k * width + s;
                let se = covariance.get(j, j).unwrap().sqrt();
                let reported = if s == 0 {
                    got.se_event_free[t]
                } else {
                    got.se_cif[s - 1][t]
                };
                assert!(
                    (se - reported).abs() <= tolerance * reported.max(1e-3),
                    "t={time} s={s}: {se} against {reported}"
                );
            }
        }
    }

    #[test]
    fn unsorted_requests_are_refused() {
        let stop = [1.0, 2.0];
        let status = [1, 0];
        let data = SurvData::builder(&stop, &status)
            .n_codes(1)
            .build()
            .unwrap();
        let opts = AalenJohansenOptions::default();
        for v in [
            AalenJohansenVarianceOptions {
                horizons: vec![2.0.into(), 1.0.into()],
                influence_times: vec![],
            },
            AalenJohansenVarianceOptions {
                horizons: vec![],
                influence_times: vec![f64::NAN],
            },
        ] {
            assert!(matches!(
                variance(&data, None, &opts, &v),
                Err(Error::Input(_))
            ));
        }
    }
}

#[cfg(test)]
mod risk_difference_tests {
    use super::{
        AalenJohansenOptions, BootstrapOptions, Draw, RowWindows, bootstrap, cell_incidences,
        cell_risk_differences, estimate,
    };
    use crate::surv::SurvData;
    use epistat_core::{Bootstrap, CaseWeights, Seed};

    /// Twelve rows in four families, two causes and censoring.
    const TIME: [f64; 12] = [2.0, 5.0, 3.0, 7.0, 1.0, 6.0, 4.0, 8.0, 2.5, 6.5, 3.5, 9.0];
    const STATUS: [i32; 12] = [1, 0, 2, 1, 0, 1, 1, 0, 2, 1, 0, 1];
    const FAMILY: [u32; 12] = [0, 0, 1, 1, 2, 2, 3, 3, 0, 1, 2, 3];
    const EXPOSED: [bool; 12] = [
        true, false, true, false, true, false, true, false, false, true, false, true,
    ];
    const WEIGHT: [f64; 12] = [1.0, 2.0, 1.0, 1.0, 0.5, 1.0, 1.0, 1.0, 1.5, 1.0, 1.0, 0.0];

    fn data() -> SurvData<'static> {
        SurvData::builder(&TIME, &STATUS)
            .n_codes(2)
            .weights(CaseWeights::new(&WEIGHT).unwrap())
            .cluster(&FAMILY)
            .build()
            .unwrap()
    }

    #[test]
    fn the_cells_read_their_own_curves_and_the_shared_draws() {
        let cells = RowWindows::new(
            vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6, 7],
            vec![0, 12, 20],
            12,
            "cells",
        )
        .unwrap();
        let ages = [6.0, 2.0, 4.5];
        let opts = BootstrapOptions::new(Draw::Shared);
        let boot = Bootstrap::new(25, Seed(11));
        let got = cell_risk_differences(&data(), &EXPOSED, &cells, boot, &ages, 1, &opts).unwrap();

        let mut sorted = ages.to_vec();
        sorted.sort_by(f64::total_cmp);
        let (on, off, estimable) =
            bootstrap(&data(), &EXPOSED, &cells, boot, &sorted, 1, &opts).unwrap();
        for (cell, result) in got.iter().enumerate() {
            assert!(estimable[cell]);
            for (a, &age) in ages.iter().enumerate() {
                let at = sorted
                    .iter()
                    .position(|s| s.to_bits() == age.to_bits())
                    .unwrap();
                let start = (cell * sorted.len() + at) * 25;
                let expected: Vec<f64> = (start..start + 25).map(|i| on[i] - off[i]).collect();
                assert_eq!(result.draws[a], expected);
            }
        }

        // Cell 1: rows 0..8, by hand from its own curves.
        let rows = 0..8;
        let group: Vec<u32> = rows.clone().map(|r| u32::from(EXPOSED[r])).collect();
        let own = SurvData::builder(&TIME[..8], &STATUS[..8])
            .n_codes(2)
            .weights(CaseWeights::new(&WEIGHT[..8]).unwrap())
            .build()
            .unwrap();
        let curves = estimate(&own, Some(&group), &AalenJohansenOptions::default()).unwrap();
        let read = |g: u32, age: f64| {
            curves
                .group
                .iter()
                .zip(&curves.time)
                .zip(&curves.cif[0])
                .rfind(|((gg, t), _)| **gg == g && **t <= age)
                .map_or(0.0, |(_, &v)| v)
        };
        // The comparator arm of cell 1 ends with a censoring at 8, the
        // exposed arm with an event at 4, so the horizon is 8.
        assert_eq!(got[1].horizon, Some(8.0));
        for (a, &age) in ages.iter().enumerate() {
            assert_eq!(got[1].estimates[a], Some(read(1, age) - read(0, age)));
        }
    }

    #[test]
    fn past_the_horizon_and_without_the_cause_there_is_no_estimate() {
        // Rows 4 and 5: exposed censored at 1, comparator event of cause 1 at 6.
        let cells = RowWindows::new(vec![4, 5, 2, 3], vec![0, 2, 4], 12, "cells").unwrap();
        let opts = BootstrapOptions::new(Draw::Shared);
        let got = cell_risk_differences(
            &data(),
            &EXPOSED,
            &cells,
            Bootstrap::new(5, Seed(1)),
            &[0.5, 3.0],
            2,
            &opts,
        )
        .unwrap();
        assert_eq!(got[0].horizon, Some(1.0));
        assert_eq!(got[0].estimates, vec![None, None]);
        // Rows 2 and 3 carry cause 2 at 3 and cause 1 at 7: the horizon is
        // unbounded and the incidence of cause 2 is read at both ages.
        assert_eq!(got[1].horizon, Some(f64::INFINITY));
        assert_eq!(got[1].estimates[0], Some(0.0));
        assert!(got[1].estimates[1].is_some_and(|v| v > 0.0));
    }

    #[test]
    fn the_incidences_are_the_arms_of_the_differences() {
        let cells = RowWindows::new(
            vec![
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6, 7, 4, 5,
            ],
            vec![0, 12, 20, 22],
            12,
            "cells",
        )
        .unwrap();
        let ages = [6.0, 2.0, 4.5, 8.5];
        for draw in [Draw::Shared, Draw::PerCell] {
            let opts = BootstrapOptions::new(draw);
            let boot = Bootstrap::new(25, Seed(11));
            let arms = cell_incidences(&data(), &EXPOSED, &cells, boot, &ages, 1, &opts).unwrap();
            let differences =
                cell_risk_differences(&data(), &EXPOSED, &cells, boot, &ages, 1, &opts).unwrap();
            for (cell, difference) in arms.iter().zip(&differences) {
                assert_eq!(cell.horizon, difference.horizon);
                for (a, &age) in ages.iter().enumerate() {
                    let within = cell.horizon.is_some_and(|horizon| age <= horizon);
                    let expected = cell.arms[a].filter(|_| within).map(|[e, c]| e - c);
                    assert_eq!(
                        expected.map(f64::to_bits),
                        difference.estimates[a].map(f64::to_bits)
                    );
                }
                let [on, off] = &cell.draws;
                assert_eq!(on.len(), difference.draws.len());
                for ((on, off), draws) in on.iter().zip(off).zip(&difference.draws) {
                    let expected: Vec<u64> =
                        on.iter().zip(off).map(|(e, c)| (e - c).to_bits()).collect();
                    let got: Vec<u64> = draws.iter().map(|d| d.to_bits()).collect();
                    assert_eq!(expected, got);
                }
            }
            // Cell 2 holds one exposed row censored at 1 and a comparator
            // with the cause at 6: the arms are read before the horizon.
            assert_eq!(arms[2].horizon, Some(1.0));
            assert_eq!(arms[2].arms[0], Some([0.0, 1.0]));
        }
    }
}
