//! Clone-censor-weight analysis of sustained treatment strategies with grace
//! periods, with a bootstrap over persons.
//!
//! # Design
//!
//! A strategy such as "start treatment within 6 months of diagnosis and stay on
//! it" cannot be assigned to a person at time zero from the data of time zero,
//! since whether the person follows it depends on what happens in the next
//! months. Assigning it by what happens later gives immortal time bias: a person
//! who starts treatment in month 5 has lived to month 5. The way round this is
//! to give every person a copy for each strategy at time zero (a clone), to
//! follow every clone until its person's observed treatment first departs from
//! the strategy, to censor it there, and to weight the clones that remain by
//! the inverse probability of not having been censored (Cain et al. 2010,
//! Hernan 2016, Maringe et al. 2020).
//!
//! # Cloning and censoring
//!
//! The data has one row for each person and period, the periods numbered from 0
//! at time zero. The treatment $a_j$ of a period is the treatment at its start
//! and the outcome $y_j$ happens during it. A clone of a strategy takes the rows
//! of its person in order. A row is the first deviation of the clone, and the
//! clone is censored at the start of it, when
//!
//! - for [`Strategy::InitiateBetween`] with `first` $= f$ and `last` $= m$: the
//!   person has not started treatment before the row and either $a_j = 1$ and
//!   $j < f$ (started too early) or $a_j = 0$ and $j = m$ (the period $m$ is
//!   the last in which starting is allowed); or the person started in period
//!   $s$ and the adherence forbids stopping in the row while $a_j = 0$:
//!   [`Adherence::Continuous`] in every row after the start,
//!   [`Adherence::For`] with $d$ in the rows $s < j < s + d$, and
//!   [`Adherence::None`] in none. [`Strategy::InitiateWithin`] with `grace` $= m$
//!   is $f = 0$;
//! - for [`Strategy::InitiateWhen`] with `grace` $= g$: as `InitiateBetween` with
//!   $f = k$ and $m = k + g$, where $k$ is the first period in which the
//!   trigger holds on the covariate of the row. Before $k$ every period is one
//!   in which starting deviates, and a person in whom the trigger never holds
//!   follows the strategy untreated;
//! - for [`Strategy::NeverInitiate`] with `until` $= u$: $a_j = 1$ and $j \le u$, or
//!   at any period without `until`.
//!
//! A clone ends at the row of its first outcome. The row of a deviation is kept
//! in the output, marked as a deviation, since the model of the weights is
//! fitted on it, and it carries no outcome. A person with a deviation in period
//! 0 for every strategy has no clone row with an outcome and is counted in
//! [`Cloned::n_without_follow_up`].
//!
//! # Weights
//!
//! A clone is at risk of deviating in a row when a deviation can happen there:
//! in the periods before the first allowed start and in the last allowed one
//! before treatment is started, in the periods after the start that the
//! adherence constrains, and for `NeverInitiate` in every period it covers. The
//! deviation in a row at risk is a binary variable $d_j$. For
//! each strategy a pooled logistic model of $d_j$ is fitted on the rows at risk of
//! the clones of the strategy, with a denominator design $z$ of the covariates
//! and the time, and optionally a numerator design that stabilises the weights.
//! The weight of a row is the product over the rows of the clone up to and
//! including it of
//!
//! $$
//! \frac{1 - p_n(j)}{1 - p_d(j)} \text{ in a row at risk}, \qquad 1 \text{ otherwise},
//! $$
//!
//! with $p_d(j)$ the probability of deviation in row $j$ from the denominator model
//! and the numerator probability $p_n(j)$ equal to 0 without stabilisation. This is
//! the inverse of the probability of remaining uncensored through the row given
//! the history in the model. In a strategy with a grace period the clones that
//! start treatment within the period are not at risk of the deviation of period
//! $m$, so they carry the weight of their adherence only, and the persons who
//! have not started at $m$ are the clones whose censoring the weights account
//! for through their covariates before $m$. For this to be valid the covariates
//! of the denominator model must contain everything that predicts both the
//! starting of treatment and the outcome; for a dynamic strategy that includes
//! the covariate of its trigger, which decides the rows at risk.
//!
//! # The outcome
//!
//! The estimand is the cumulative incidence of the outcome under each strategy,
//! $1 - \underset{r}{\operatorname{mean}} \prod_{s \le t} (1 - p_r(s))$ over the persons, with $p_r(s)$ the fitted
//! probability of the outcome in period $s$ for person $r$ under the strategy, and the
//! contrast between strategies. The outcome model is the weighted pooled logistic model of
//! [`trials::fit_msm`](super::trials::fit_msm) on the rows of the clones that are
//! not a deviation, with a design that holds the strategy and the time, and the
//! cumulative incidence of each strategy comes from
//! [`trials::cumulative_incidence`](super::trials::cumulative_incidence). The
//! two clones of a person are two rows at each period, so the covariance is
//! clustered by person. It treats the weights as known. A [`CloneDesign`] fits
//! the same model without building its design, from the clones and a function
//! that forms the design of a clone row. The person bootstrap that refits
//! everything, which is the variance to report, is
//! [`trials::bootstrap_trials`](crate::engine::weighting::trials::bootstrap_trials) on the ids of
//! the input, with [`Cloned::case_weights`] turning a resample into weights of
//! the clone rows.
//!
//! # References
//!
//! 1. Cain LE, Robins JM, Lanoy E, Logan R, Costagliola D, Hernan MA. When to
//!    start treatment? A systematic approach to the comparison of dynamic
//!    regimes using observational data. Int J Biostat 2010;6(2):Article 18.
//! 2. Hernan MA, Sauer BC, Hernandez-Diaz S, Platt R, Shrier I. Specifying a
//!    target trial prevents immortal time bias and other self-inflicted injuries
//!    in observational analyses. J Clin Epidemiol 2016;79:70-5.
//! 3. Maringe C, Benitez Majano S, Exarchakou A, et al. Reflection on modern
//!    methods: trial emulation in the presence of immortal-time bias. Int J
//!    Epidemiol 2020;49(5):1719-29.
//! 4. Young JG, Cain LE, Robins JM, O'Reilly EJ, Hernan MA. Comparative
//!    effectiveness of dynamic treatment regimes: an application of the
//!    parametric g-formula. Stat Biosci 2011;3(1):119-43.

use epistat_core::{FitPolicy, InputError, Panel, check};
use epistat_glm::rows::{Block, Rows};
use epistat_glm::{Family, Glm, Link};
use epistat_linalg::{MatRef, ROW_BLOCK};
use rayon::prelude::*;

use super::trials::PersonCounts;
use crate::check::check_lengths;
use crate::error::{Error, Result};

pub(crate) mod engine;
pub(crate) use engine::*;
mod spec;
pub use spec::{CloneCensorWeight, CloneCensorWeightFit};

/// Whether a person who has started treatment must stay on it.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Adherence {
    /// Stopping treatment is a deviation.
    Continuous,
    /// Treatment after the start is not constrained.
    None,
    /// Treatment must go on for this many periods from the start, the period
    /// of the start included; stopping in them is a deviation, and treatment
    /// after them is not constrained. `For(1)` is `None`.
    For(u32),
}

/// When a covariate sets off a dynamic strategy.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum Trigger {
    /// The covariate is below the threshold.
    Below {
        /// The position of the covariate in [`CloneInput::covariates`].
        covariate: usize,
        /// The threshold.
        threshold: f64,
    },
    /// The covariate is at or above the threshold. A 0 or 1 indicator, such as
    /// a flare in the period, sets it off with a threshold of 1.
    AtLeast {
        /// The position of the covariate in [`CloneInput::covariates`].
        covariate: usize,
        /// The threshold.
        threshold: f64,
    },
}

impl Trigger {
    const fn covariate(self) -> usize {
        match self {
            Self::Below { covariate, .. } | Self::AtLeast { covariate, .. } => covariate,
        }
    }

    fn holds(self, value: f64) -> bool {
        match self {
            Self::Below { threshold, .. } => value < threshold,
            Self::AtLeast { threshold, .. } => value >= threshold,
        }
    }
}

/// A treatment strategy.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum Strategy {
    /// Start treatment in one of the periods `0..=grace`, and then follow
    /// `adherence`.
    InitiateWithin {
        /// The last period in which treatment may be started.
        grace: u32,
        /// The adherence after the start.
        adherence: Adherence,
    },
    /// Start treatment in one of the periods `first..=last`, not before, and
    /// then follow `adherence`. `InitiateWithin { grace }` is `first = 0` and
    /// `last = grace`.
    InitiateBetween {
        /// The first period in which treatment may be started.
        first: u32,
        /// The last period in which treatment may be started.
        last: u32,
        /// The adherence after the start.
        adherence: Adherence,
    },
    /// Do not start treatment, in any period or up to and including `until`.
    NeverInitiate {
        /// The last period in which treatment must not be given, `None` for all.
        until: Option<u32>,
    },
    /// Start treatment in one of the `grace + 1` periods from the first period
    /// in which `trigger` holds, not before it, and then follow `adherence`; a
    /// person in whom it never holds follows the strategy untreated. This is
    /// the dynamic strategy "start within `grace` periods of the first flare"
    /// or "of the covariate first falling below a threshold" (Cain et al.
    /// 2010).
    InitiateWhen {
        /// What sets the strategy off.
        trigger: Trigger,
        /// The periods after the first one in which the trigger holds in which
        /// treatment may still be started.
        grace: u32,
        /// The adherence after the start.
        adherence: Adherence,
    },
}

/// The clones of all persons under all strategies.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Cloned {
    pub(crate) row: Vec<u32>,
    pub(crate) arm: Vec<usize>,
    pub(crate) person: Vec<u32>,
    pub(crate) ids: Vec<u32>,
    pub(crate) deviation: Vec<bool>,
    pub(crate) at_risk: Vec<bool>,
    pub(crate) outcome: Vec<bool>,
    pub(crate) n_persons: usize,
    pub(crate) n_without_follow_up: usize,
}

impl Cloned {
    /// The row of the input each clone row is made from, for building the
    /// designs of the models.
    #[must_use]
    pub fn row(&self) -> &[u32] {
        &self.row
    }

    /// The strategy of each clone row, an index into the strategies.
    #[must_use]
    pub fn arm(&self) -> &[usize] {
        &self.arm
    }

    /// The person of each clone row, numbered from 0 in the order of the input,
    /// which is increasing unit order.
    #[must_use]
    pub fn person(&self) -> &[u32] {
        &self.person
    }

    /// The unit code of each person, in increasing order: `ids[person[k]]` is
    /// the unit of clone row `k`.
    #[must_use]
    pub fn ids(&self) -> &[u32] {
        &self.ids
    }

    /// Whether the row is the first deviation of its clone.
    #[must_use]
    pub fn deviation(&self) -> &[bool] {
        &self.deviation
    }

    /// Whether the row is in the model of the weights of its strategy.
    #[must_use]
    pub fn at_risk(&self) -> &[bool] {
        &self.at_risk
    }

    /// Whether the outcome happens in the row. False in a deviation row.
    #[must_use]
    pub fn outcome(&self) -> &[bool] {
        &self.outcome
    }

    /// The number of persons.
    #[must_use]
    pub const fn n_persons(&self) -> usize {
        self.n_persons
    }

    /// The persons with no clone row that carries an outcome observation, for
    /// any strategy.
    #[must_use]
    pub const fn n_without_follow_up(&self) -> usize {
        self.n_without_follow_up
    }
}

impl Cloned {
    /// The value of `column`, one value per row of the input, at the input row
    /// of each clone row.
    ///
    /// # Errors
    ///
    /// An input error when `column` has no value at some input row.
    pub fn gather<T: Copy>(&self, column: &[T]) -> Result<Vec<T>> {
        crate::expanded::gather(&self.row, column, "column")
    }

    /// The number of clone rows.
    #[must_use]
    pub fn len(&self) -> usize {
        self.row.len()
    }

    /// Whether there are no clone rows.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.row.is_empty()
    }

    /// The case weight of each clone row in a resample of the persons: the
    /// count of its person in `counts`, from
    /// [`trials::bootstrap_trials`](crate::engine::weighting::trials::bootstrap_trials) or
    /// [`PersonCounts::draw`] on the ids of the input.
    ///
    /// # Errors
    ///
    /// An input error for a person whose id was not among the ids resampled,
    /// or a clone row whose person is not one of `ids`.
    pub fn case_weights(&self, counts: &PersonCounts) -> Result<Vec<f64>> {
        let by_person = counts.case_weights(&self.ids)?;
        if let Some(row) = self
            .person
            .iter()
            .position(|&p| p as usize >= self.ids.len())
        {
            return Err(Error::out_of_range(format!(
                "person: clone row {row} names person {} of {}",
                self.person[row],
                self.ids.len()
            )));
        }
        Ok(self.person.iter().map(|&p| by_person[p as usize]).collect())
    }
}

/// Whether the row of period `j`, with treatment `a`, deviates from a
/// strategy that starts treatment in one of the periods `first..=last` and
/// then follows `adherence`, and whether a deviation can happen in it (the row
/// is at risk). `started` is the period of the start before the row.
fn initiation(
    started: Option<i64>,
    j: i64,
    first: i64,
    last: i64,
    adherence: Adherence,
    a: bool,
) -> (bool, bool) {
    match started {
        Some(s) => {
            let risk = match adherence {
                Adherence::Continuous => true,
                Adherence::None => false,
                Adherence::For(d) => j - s < i64::from(d),
            };
            (risk && !a, risk)
        }
        None if j < first => (a, true),
        None if j == last => (!a, true),
        None => (false, false),
    }
}

/// One clone row as [`clone_censor`] forms it.
struct CloneRow {
    row: usize,
    arm: usize,
    person: u32,
    deviation: bool,
    at_risk: bool,
    outcome: bool,
}

/// Calls `row` for each clone row in order, and `unobserved` for each person
/// without a clone row that carries an outcome observation.
fn for_each_clone_row(
    input: &CloneInput<'_>,
    strategies: &[Strategy],
    starts: &[usize],
    row: &mut impl FnMut(CloneRow),
    unobserved: &mut impl FnMut(),
) {
    for (p, w) in starts.windows(2).enumerate() {
        let mut observed = false;
        for (k, strategy) in strategies.iter().enumerate() {
            // The period in which treatment was started, and the first period
            // in which the trigger held, before the row.
            let mut started: Option<i64> = None;
            let mut triggered: Option<i64> = None;
            for r in w[0]..w[1] {
                let j = input.panel.period()[r];
                let a = input.treatment[r];
                let (deviates, risk) = match *strategy {
                    Strategy::InitiateWithin { grace, adherence } => {
                        initiation(started, j, 0, i64::from(grace), adherence, a)
                    }
                    Strategy::InitiateBetween {
                        first,
                        last,
                        adherence,
                    } => initiation(started, j, i64::from(first), i64::from(last), adherence, a),
                    Strategy::NeverInitiate { until } => {
                        let risk = until.is_none_or(|u| j <= i64::from(u));
                        (risk && a, risk)
                    }
                    Strategy::InitiateWhen {
                        trigger,
                        grace,
                        adherence,
                    } => {
                        if triggered.is_none()
                            && trigger.holds(input.covariates[trigger.covariate()][r])
                        {
                            triggered = Some(j);
                        }
                        match triggered {
                            Some(t) => {
                                initiation(started, j, t, t + i64::from(grace), adherence, a)
                            }
                            // Before the trigger every period is one in which
                            // starting deviates; once started, the adherence
                            // applies as in the other strategies.
                            None => initiation(started, j, i64::MAX, i64::MAX, adherence, a),
                        }
                    }
                };
                let event = !deviates && input.outcome[r];
                row(CloneRow {
                    row: r,
                    arm: k,
                    person: p as u32,
                    deviation: deviates,
                    at_risk: risk,
                    outcome: event,
                });
                if deviates {
                    break;
                }
                observed = true;
                if a && started.is_none() {
                    started = Some(j);
                }
                if event {
                    break;
                }
            }
        }
        if !observed {
            unobserved();
        }
    }
}

/// The design of one model of the deviation, one row for each clone row of
/// every strategy: held as a matrix, or formed for a clone row when it is
/// needed.
#[derive(Clone, Copy)]
#[non_exhaustive]
pub enum DeviationDesign<'a> {
    /// The design of every clone row, with an intercept.
    Matrix(MatRef<'a, f64>),
    /// The design formed row by row, without the matrix.
    Rows {
        /// The number of columns, with the intercept.
        columns: usize,
        /// Writes the design of clone row `row` into `out`, `columns` values.
        fill: &'a (dyn Fn(usize, &mut [f64]) + Sync),
    },
}

impl std::fmt::Debug for DeviationDesign<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Matrix(m) => f.debug_tuple("Matrix").field(m).finish(),
            Self::Rows { columns, .. } => f
                .debug_struct("Rows")
                .field("columns", columns)
                .finish_non_exhaustive(),
        }
    }
}

impl<'a> From<MatRef<'a, f64>> for DeviationDesign<'a> {
    fn from(m: MatRef<'a, f64>) -> Self {
        Self::Matrix(m)
    }
}

impl DeviationDesign<'_> {
    /// The number of columns.
    fn columns(&self) -> usize {
        match self {
            Self::Matrix(m) => m.ncols(),
            Self::Rows { columns, .. } => *columns,
        }
    }

    /// Writes the design of clone row `row` into `out`.
    fn fill(&self, row: usize, out: &mut [f64]) {
        match self {
            Self::Matrix(m) => {
                for (j, v) in out.iter_mut().enumerate() {
                    *v = m[(row, j)];
                }
            }
            Self::Rows { fill, .. } => fill(row, out),
        }
    }

    /// Refuses a design of no columns or, for a matrix, of another number of
    /// rows than the $n$ clone rows, and a value that is not finite.
    fn check(&self, n: usize, what: &str) -> Result<()> {
        if let Self::Matrix(m) = self
            && m.nrows() != n
        {
            return Err(Error::mismatch(format!(
                "{what}: {} rows and {} columns for {n} clone rows",
                m.nrows(),
                m.ncols()
            )));
        }
        if self.columns() == 0 {
            return Err(Error::mismatch(format!(
                "{what}: {n} rows and 0 columns for {n} clone rows"
            )));
        }
        let finite = match self {
            Self::Matrix(m) => epistat_linalg::is_finite(*m),
            Self::Rows { .. } => finite_design(self, n),
        };
        if finite {
            Ok(())
        } else {
            Err(Error::value(format!("{what}: a value is not finite")))
        }
    }
}

/// The designs of the models of the deviation of one strategy.
#[derive(Debug, Clone, Copy)]
pub struct DeviationModel<'a> {
    /// The denominator design, with an intercept.
    pub denominator: DeviationDesign<'a>,
    /// The numerator design, with an intercept, for stabilised weights.
    pub numerator: Option<DeviationDesign<'a>>,
}

/// The weights of the clones of one fit of the deviation models.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct DeviationWeights {
    pub(crate) weight: Vec<f64>,
    pub(crate) probability: Vec<f64>,
    pub(crate) coefficients: Vec<Vec<f64>>,
}

impl DeviationWeights {
    /// The weight of each clone row through the row.
    #[must_use]
    pub fn weight(&self) -> &[f64] {
        &self.weight
    }

    /// The fitted probability of deviating, under the denominator model, in each
    /// clone row (also those not at risk).
    #[must_use]
    pub fn probability(&self) -> &[f64] {
        &self.probability
    }

    /// The coefficients of the denominator model of each strategy.
    #[must_use]
    pub fn estimates(&self) -> &[Vec<f64>] {
        &self.coefficients
    }
}

/// Refuse clones whose columns differ in length from `row`.
fn check_columns(cloned: &Cloned) -> Result<()> {
    check_lengths(&[
        ("row", cloned.row.len()),
        ("arm", cloned.arm.len()),
        ("person", cloned.person.len()),
        ("deviation", cloned.deviation.len()),
        ("at_risk", cloned.at_risk.len()),
    ])
}

/// Whether `design` gives finite values in every one of $n$ clone rows.
fn finite_design(design: &DeviationDesign<'_>, n: usize) -> bool {
    (0..n.div_ceil(ROW_BLOCK)).into_par_iter().all(|b| {
        let mut values = vec![0.0; design.columns()];
        (b * ROW_BLOCK..((b + 1) * ROW_BLOCK).min(n)).all(|r| {
            design.fill(r, &mut values);
            values.iter().all(|v| v.is_finite())
        })
    })
}

/// The probability of the logistic model with coefficients `coef` for the
/// design row `x`.
fn probability_of(x: &[f64], coef: &[f64]) -> f64 {
    let eta: f64 = (0..coef.len()).map(|j| x[j] * coef[j]).sum();
    Link::Logit.inverse(eta)
}

/// The denominator probability of every clone row of strategy `k`.
fn fill_probabilities(
    cloned: &Cloned,
    k: usize,
    design: DeviationDesign<'_>,
    coef: &[f64],
    p_d: &mut [f64],
) {
    p_d.par_chunks_mut(ROW_BLOCK)
        .enumerate()
        .for_each(|(b, chunk)| {
            let mut values = vec![0.0; design.columns()];
            for (i, p) in chunk.iter_mut().enumerate() {
                let r = b * ROW_BLOCK + i;
                if cloned.arm[r] == k {
                    design.fill(r, &mut values);
                    *p = probability_of(&values, coef);
                }
            }
        });
}

/// The rows at risk of one strategy, in order, with the clone row at which
/// each block of them starts and the number of deviations among them.
struct AtRisk<'a> {
    cloned: &'a Cloned,
    arm: usize,
    case: Option<&'a [f64]>,
    blocks: Vec<usize>,
    rows: usize,
    deviations: usize,
}

impl<'a> AtRisk<'a> {
    fn new(cloned: &'a Cloned, arm: usize, case: Option<&'a [f64]>) -> Self {
        let (mut blocks, mut rows, mut deviations) = (Vec::new(), 0, 0);
        for r in 0..cloned.len() {
            if cloned.arm[r] == arm && cloned.at_risk[r] {
                if rows % ROW_BLOCK == 0 {
                    blocks.push(r);
                }
                rows += 1;
                deviations += usize::from(cloned.deviation[r]);
            }
        }
        Self {
            cloned,
            arm,
            case,
            blocks,
            rows,
            deviations,
        }
    }
}

/// The rows at risk of one strategy with the design of one of its models.
struct AtRiskRows<'a> {
    at_risk: &'a AtRisk<'a>,
    design: DeviationDesign<'a>,
}

impl Rows for AtRiskRows<'_> {
    fn n_rows(&self) -> usize {
        self.at_risk.rows
    }

    fn n_columns(&self) -> usize {
        self.design.columns()
    }

    fn fill(&self, start: usize, mut block: Block<'_>) {
        assert_eq!(
            start % ROW_BLOCK,
            0,
            "a block starts at a multiple of ROW_BLOCK"
        );
        let a = self.at_risk;
        let c = a.cloned;
        let mut r = a.blocks[start / ROW_BLOCK];
        let mut values = vec![0.0; self.design.columns()];
        for i in 0..block.y.len() {
            while !(c.arm[r] == a.arm && c.at_risk[r]) {
                r += 1;
            }
            self.design.fill(r, &mut values);
            for (j, &v) in values.iter().enumerate() {
                block.x[(i, j)] = v;
            }
            block.y[i] = f64::from(u8::from(c.deviation[r]));
            block.weight[i] = a.case.map_or(1.0, |w| w[r]);
            block.cluster[i] = 0;
            r += 1;
        }
    }
}

/// `fit_deviation` on the rows at risk formed by `design`.
fn fit_deviation_rows(
    at_risk: &AtRisk<'_>,
    design: DeviationDesign<'_>,
    what: &str,
    policy: FitPolicy,
) -> Result<Vec<f64>> {
    if at_risk.deviations == 0 || at_risk.deviations == at_risk.rows {
        return Err(Error::no_information(format!(
            "{what}: the rows at risk need both deviations and rows that are not"
        )));
    }
    let fit = Glm::new(Family::Binomial, Link::Logit)
        .policy(policy)
        .fit_rows(&AtRiskRows { at_risk, design })
        .map_err(Error::model(what))?;
    crate::logistic::estimates(&fit, what)
}

/// The clone rows that are not a deviation as the rows of
/// [`MsmRows::Clones`](super::trials::MsmRows::Clones), without building their
/// design: the rows in order, with the design that `design(row, out)` writes
/// into `out` for clone row `row`, the outcome of the row, its `weight` (one
/// per clone row, such as [`DeviationWeights::weight`]) and its person as its
/// cluster.
///
/// [`fit_msm`](super::trials::fit_msm) gives the bits of building the design,
/// outcomes, weights and persons of those rows and fitting them as a
/// [`MsmRows::Design`](super::trials::MsmRows::Design), and the memory is
/// that of the clones. It refuses a `weight` of another length than the clone
/// rows, clone rows whose persons are not in order, and `columns` of 0.
#[derive(Clone, Copy)]
pub struct CloneDesign<'a> {
    /// The clones.
    pub cloned: &'a Cloned,
    /// The weight of each clone row.
    pub weight: &'a [f64],
    /// The number of columns of the design.
    pub columns: usize,
    /// Writes the design of a clone row into its second argument.
    pub design: &'a (dyn Fn(usize, &mut [f64]) + Sync),
}

impl std::fmt::Debug for CloneDesign<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CloneDesign")
            .field("rows", &self.cloned.len())
            .field("columns", &self.columns)
            .finish_non_exhaustive()
    }
}

/// [`fit_msm`](super::trials::fit_msm) on the clone rows of `spec`.
pub(super) fn fit_clones(spec: &CloneDesign<'_>, policy: FitPolicy) -> super::trials::MsmResult {
    let (cloned, weight, columns, design) = (spec.cloned, spec.weight, spec.columns, spec.design);
    let n = cloned.len();
    check::same_length("weight", n, weight.len()).map_err(Error::from)?;
    check_lengths(&[
        ("row", n),
        ("arm", cloned.arm.len()),
        ("person", cloned.person.len()),
        ("deviation", cloned.deviation.len()),
        ("outcome", cloned.outcome.len()),
    ])?;
    let mut blocks = Vec::new();
    let (mut kept, mut clusters) = (0_usize, 0_usize);
    let mut last: Option<u32> = None;
    for r in 0..n {
        if cloned.deviation[r] {
            continue;
        }
        let person = cloned.person[r];
        if let Some(l) = last
            && person < l
        {
            return Err(Error::order(format!(
                "person: clone row {r} is before the rows of an earlier person"
            ))
            .into());
        }
        if last != Some(person) {
            clusters += 1;
            last = Some(person);
        }
        if kept % ROW_BLOCK == 0 {
            blocks.push((r, clusters - 1));
        }
        kept += 1;
    }
    let rows = CloneRows {
        cloned,
        weight,
        columns,
        design,
        blocks,
        rows: kept,
        clusters,
    };
    super::trials::fit_msm_rows(&rows, columns, policy)
}

/// The clone rows that are not a deviation, formed from the clones.
struct CloneRows<'a> {
    cloned: &'a Cloned,
    weight: &'a [f64],
    columns: usize,
    design: &'a (dyn Fn(usize, &mut [f64]) + Sync),
    /// The clone row and the cluster of the first row of each block.
    blocks: Vec<(usize, usize)>,
    rows: usize,
    clusters: usize,
}

impl Rows for CloneRows<'_> {
    fn n_rows(&self) -> usize {
        self.rows
    }

    fn n_columns(&self) -> usize {
        self.columns
    }

    fn fill(&self, start: usize, mut block: Block<'_>) {
        assert_eq!(
            start % ROW_BLOCK,
            0,
            "a block starts at a multiple of ROW_BLOCK"
        );
        let (mut r, mut cluster) = self.blocks[start / ROW_BLOCK];
        let c = self.cloned;
        let mut values = vec![0.0; self.columns];
        let mut person = c.person[r];
        for i in 0..block.y.len() {
            while c.deviation[r] {
                r += 1;
            }
            if c.person[r] != person {
                cluster += 1;
                person = c.person[r];
            }
            (self.design)(r, &mut values);
            for (j, &v) in values.iter().enumerate() {
                block.x[(i, j)] = v;
            }
            block.y[i] = f64::from(u8::from(c.outcome[r]));
            block.weight[i] = self.weight[r];
            block.cluster[i] = u32::try_from(cluster).expect("one cluster per person code");
            r += 1;
        }
    }
}

impl super::trials::Clustered for CloneRows<'_> {
    fn n_clusters(&self) -> usize {
        self.clusters
    }
}
