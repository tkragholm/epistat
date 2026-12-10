//! Per-protocol weights and a marginal structural model for sequential trials,
//! as `TrialEmulation::initiators(estimand_type = "PP")`.
//!
//! # Design
//!
//! A sequential trial emulation starts a trial at every period at which a person
//! is eligible and follows the person in it until the treatment differs from the
//! treatment assigned at the start of the trial (the rows of the trials are made
//! by `epistat_matching::trials::expand_trials`). The analysis of the stacked
//! trials by protocol adherence censors a person at the deviation and weights the
//! persons who remain, so that they stand for everyone who would have followed
//! the protocol. This module holds the weights and the outcome model. The
//! expansion into trials is not done here.
//!
//! # Weights
//!
//! The data has one row for each person and period, ordered by period within the
//! person, with the treatment $a_t$ of the period, the treatment $a_{t-1}$ of the
//! one before it (0 in the first row) and the covariates of the period. For each
//! value $g$ of the previous treatment a logistic model of the treatment is
//! fitted among the rows with $a_{t-1} = g$, once on the covariates $x_t$ of a
//! denominator model and once on those of a numerator model, giving $p_d(g, x_t)$ and
//! $p_n(g, x_t)$ of the treatment being 1. The weight of the row is
//!
//! $$
//! w_t = \begin{cases}
//! p_n / p_d & \text{if } a_t = 1, \cr
//! (1 - p_n) / (1 - p_d) & \text{if } a_t = 0,
//! \end{cases}
//! $$
//!
//! [`switch_weights`]. The weights of censoring have the same form with the
//! probability of remaining uncensored, $w_t = p_n / p_d$ whatever the status of
//! the row, from models fitted either by the previous treatment or on all rows
//! ([`censoring_weights`]). The weight of a row in a trial is the product of the
//! weights of the periods after the start of the trial up to the row,
//!
//! $$
//! W_{s,t} = \frac{\prod_{k \le t} w_k}{\prod_{k \le s} w_k},
//! $$
//!
//! for the trial that started in period $s$ ([`trial_weights`]), formed as a
//! ratio of the two cumulative products as `TrialEmulation` does.
//!
//! # The outcome model
//!
//! The estimand is the marginal cumulative incidence of the outcome up to
//! follow-up time $t$ had everyone followed the protocol of the assigned treatment (the
//! per-protocol effect), and the contrast between the two arms.
//! The outcome model is a logistic regression of the event on the design $x$ of the
//! rows of the trials (the assigned treatment, the follow-up time, the trial
//! period and the covariates at the start), weighted by $W$ ([`fit_msm`]). Its
//! covariance is the sandwich covariance clustered by person, multiplied by
//! $G / (G - 1)$ for $G$ persons, which is `sandwich::vcovCL(type = NULL)` as
//! `TrialEmulation` calls it. The cumulative
//! incidence of a treatment is the mean over the persons of a population of
//!
//! $$
//! 1 - S_t, \qquad S_t = \prod_{s \le t} (1 - p_s),
//! $$
//!
//! with $p_s$ the fitted probability at follow-up time $s$ ([`cumulative_incidence`]).
//! Its standard error is the delta-method one. With
//! $\partial \log S_t / \partial b = - \sum_{s \le t} p_s x_s$, the derivative of the mean
//! risk is
//!
//! $$
//! \frac{\partial}{\partial b} \Bigl( 1 - \operatorname{mean}(S_t) \Bigr)
//! = \operatorname{mean} \Bigl( S_t \sum_{s \le t} p_s x_s \Bigr),
//! $$
//!
//! and the variance is $g^\top \widehat{V} g$ for that derivative $g$ and the robust
//! covariance $\widehat{V}$ of the coefficients.
//! `TrialEmulation` gives limits by drawing coefficients from the same
//! covariance.
//!
//! # Memory
//!
//! The stacked trials have about $T (T + 1) / 2$ rows for each person followed
//! for $T$ periods, so a design built for them is several times the data.
//! [`fit_msm`] on a [`TrialDesign`] takes the trials as spans of the rows of
//! the data and forms their rows block by block while it fits, with the bits
//! of the built rows, so that the memory is that of the
//! person-period data and its weights. The models of the weights read their
//! rows from the design given, without a copy of the rows of each fit.
//!
//! # What the variance leaves out
//!
//! The covariance of the outcome model treats the weights as known, as
//! `TrialEmulation` does, so it does not account for their estimation. A
//! bootstrap over persons that refits the weights does.
//!
//! # References
//!
//! 1. Maringe C, Benitez Majano S, Exarchakou A, et al. Reflection on modern
//!    methods: trial emulation in the presence of immortal-time bias. Int J
//!    Epidemiol 2020;49(5):1719-29.
//! 2. Danaei G, Rodriguez LAG, Cantero OF, Logan R, Hernan MA. Observational data
//!    for comparative effectiveness research: an emulation of randomised trials
//!    of statins and primary prevention of coronary heart disease. Stat Methods
//!    Med Res 2013;22(1):70-96.
//! 3. TrialEmulation: Causal Analysis of Observational Time-to-Event Data. R
//!    package version 0.0.5.
//! 4. Zeileis A, Koll S, Graham N. Various versatile variances: an
//!    object-oriented implementation of clustered covariances in R. J Stat Softw
//!    2020;95(1):1-36.

use epistat_core::{Covariance, Diagnostics, FitError, FitPolicy, InputError, Panel, check};
use epistat_glm::robust::SandwichType;
use epistat_glm::rows::{Block, Rows};
use epistat_glm::{Family, Glm, Link};
use epistat_inference::Clusters;
use epistat_linalg::{Mat, MatRef, ROW_BLOCK};
use rayon::prelude::*;

use super::clone::CloneDesign;
use crate::check::{check_lengths, refuse_non_finite_matrix};
use crate::error::{Error, Result};

pub(crate) mod bootstrap;
pub(crate) mod competing;
mod initiators;
mod limits;
pub(crate) mod protocol;

pub use bootstrap::PersonCounts;
#[allow(unused_imports)]
pub(crate) use bootstrap::bootstrap_trials;
pub use competing::{CompetingIncidence, MsmCompeting};
#[allow(unused_imports)]
pub(crate) use competing::{cumulative_incidence_competing, fit_msm_competing};
pub use initiators::{Initiators, InitiatorsFit, TimeTrend, TrialEstimand};
pub use limits::WeightLimits;
pub use protocol::ProtocolRows;
#[allow(unused_imports)]
pub(crate) use protocol::{ProtocolPanel, protocol_rows};

pub(crate) mod engine;
pub(crate) use engine::*;

impl PersonPeriod<'_> {
    fn check(&self) -> Result<usize> {
        let n = self.panel.len();
        check_lengths(&[
            ("panel", n),
            ("treatment", self.treatment.len()),
            ("previous", self.previous.len()),
        ])?;
        Ok(n)
    }
}

/// How the models of a weight are fitted over the values of the previous
/// treatment, R's `pool_cense` for the censoring models.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum TrialWeightFit {
    /// One model for each value of the previous treatment, R's `"none"`.
    ByPreviousTreatment,
    /// One model on all rows, R's `"both"`.
    Pooled,
}

/// The weights of each row and the fitted models.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct RowWeights {
    pub(crate) weight: Vec<f64>,
    pub(crate) numerator_probability: Vec<f64>,
    pub(crate) denominator_probability: Vec<f64>,
    pub(crate) numerator_coefficients: Vec<Vec<f64>>,
    pub(crate) denominator_coefficients: Vec<Vec<f64>>,
}

impl RowWeights {
    /// The weight of each row.
    #[must_use]
    pub fn weight(&self) -> &[f64] {
        &self.weight
    }

    /// The probability of the numerator model of each row, of the value 1 of the
    /// response.
    #[must_use]
    pub fn numerator_probability(&self) -> &[f64] {
        &self.numerator_probability
    }

    /// The probability of the denominator model of each row.
    #[must_use]
    pub fn denominator_probability(&self) -> &[f64] {
        &self.denominator_probability
    }

    /// The coefficients of the numerator models, for the previous treatment 0 and
    /// 1, or one model when pooled.
    #[must_use]
    pub fn numerator_coefficients(&self) -> &[Vec<f64>] {
        &self.numerator_coefficients
    }

    /// The coefficients of the denominator models, as `numerator_coefficients`.
    #[must_use]
    pub fn denominator_coefficients(&self) -> &[Vec<f64>] {
        &self.denominator_coefficients
    }
}

fn check_design(name: &'static str, x: MatRef<'_, f64>, n: usize) -> Result<()> {
    check::same_length(name, n, x.nrows())?;
    if x.ncols() == 0 {
        return Err(Error::no_information(format!("{name}: no columns")));
    }
    refuse_non_finite_matrix(x, name)
}

/// Fit a logistic model of `y` on `x` over `rows`, with the case weights
/// `case` when given, and give the coefficients and the fitted probability of
/// each of the rows. A fit that did not converge is refused as the failure of
/// the model named unless `policy` accepts it.
fn fit_logistic(
    x: MatRef<'_, f64>,
    y: &[bool],
    rows: &[usize],
    case: Option<&[f64]>,
    what: &str,
    policy: FitPolicy,
) -> Result<(Vec<f64>, Vec<f64>)> {
    // A row of case weight 0 is not in the fit, as it is not in a resample.
    let counted = |r: usize| case.is_none_or(|c| c[r] > 0.0);
    let total = rows.iter().filter(|&&r| counted(r)).count();
    let positives = rows.iter().filter(|&&r| counted(r) && y[r]).count();
    if positives == 0 || positives == total {
        return Err(Error::no_information(format!(
            "{what}: the rows of the fit need both values of the response"
        )));
    }
    let subset = Subset { x, y, rows, case };
    let fit = Glm::new(Family::Binomial, Link::Logit)
        .policy(policy)
        .fit_rows(&subset)
        .map_err(Error::model(what))?;
    let coefficients = crate::logistic::estimates(&fit, what)?;
    Ok((coefficients, fit.fitted(&subset)))
}

/// The rows `rows` of a design and a binary response as the rows of a fit,
/// in place of a copy of them.
struct Subset<'a> {
    x: MatRef<'a, f64>,
    y: &'a [bool],
    rows: &'a [usize],
    case: Option<&'a [f64]>,
}

impl Rows for Subset<'_> {
    fn n_rows(&self) -> usize {
        self.rows.len()
    }

    fn n_columns(&self) -> usize {
        self.x.ncols()
    }

    fn fill(&self, start: usize, mut block: Block<'_>) {
        for k in 0..block.y.len() {
            let r = self.rows[start + k];
            for j in 0..self.x.ncols() {
                block.x[(k, j)] = self.x[(r, j)];
            }
            block.y[k] = f64::from(u8::from(self.y[r]));
            block.weight[k] = self.case.map_or(1.0, |c| c[r]);
            block.cluster[k] = 0;
        }
    }
}

impl WeightRows<'_> {
    fn check(&self, n: usize) -> Result<()> {
        if let Some(f) = self.fitted
            && f.len() != n
        {
            return Err(Error::from(InputError::Length {
                what: "fitted",
                expected: n,
                found: f.len(),
            }));
        }
        if let Some(c) = self.case_weight {
            check::same_length("case_weight", n, c.len())?;
            check::weights("case_weight", c)?;
        }
        Ok(())
    }
}

/// The weights $p_n / p_d$ of the value observed (`observed = true`) or of the
/// value 1 of the response.
fn ratio_weights(
    previous: &[bool],
    y: &[bool],
    model: &WeightModel<'_>,
    fit: TrialWeightFit,
    observed_value: bool,
    rows: &WeightRows<'_>,
    what: &str,
) -> Result<RowWeights> {
    let n = y.len();
    check_design("numerator", model.numerator, n)?;
    check_design("denominator", model.denominator, n)?;
    rows.check(n)?;
    let fitted = |r: usize| rows.fitted.is_none_or(|f| f[r]);
    let groups: Vec<Vec<usize>> = match fit {
        TrialWeightFit::Pooled => vec![(0..n).filter(|&r| fitted(r)).collect()],
        TrialWeightFit::ByPreviousTreatment => (0..2)
            .map(|g| {
                (0..n)
                    .filter(|&r| fitted(r) && previous[r] == (g == 1))
                    .collect()
            })
            .collect(),
    };
    let mut p_n = vec![f64::NAN; n];
    let mut p_d = vec![f64::NAN; n];
    let mut numerator_coefficients = Vec::new();
    let mut denominator_coefficients = Vec::new();
    for (g, group) in groups.iter().enumerate() {
        if group.is_empty() {
            return Err(Error::no_information(format!(
                "{what}: no rows with previous treatment {g}"
            )));
        }
        let (cn, pn) = fit_logistic(
            model.numerator,
            y,
            group,
            rows.case_weight,
            &format!("{what} numerator {g}"),
            rows.policy,
        )?;
        let (cd, pd) = fit_logistic(
            model.denominator,
            y,
            group,
            rows.case_weight,
            &format!("{what} denominator {g}"),
            rows.policy,
        )?;
        for (k, &r) in group.iter().enumerate() {
            p_n[r] = pn[k];
            p_d[r] = pd[k];
        }
        numerator_coefficients.push(cn);
        denominator_coefficients.push(cd);
    }
    let weight = (0..n)
        .map(|r| {
            if !fitted(r) {
                1.0
            } else if !observed_value || y[r] {
                p_n[r] / p_d[r]
            } else {
                (1.0 - p_n[r]) / (1.0 - p_d[r])
            }
        })
        .collect();
    Ok(RowWeights {
        weight,
        numerator_probability: p_n,
        denominator_probability: p_d,
        numerator_coefficients,
        denominator_coefficients,
    })
}

/// The outcome model of the stacked trials.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Msm {
    pub(crate) coefficients: Vec<f64>,
    pub(crate) covariance: Covariance,
    pub(crate) n_rows: usize,
    pub(crate) n_persons: usize,
    pub(crate) diagnostics: Diagnostics,
}

impl Msm {
    /// The coefficients.
    #[must_use]
    pub fn estimates(&self) -> &[f64] {
        &self.coefficients
    }

    /// The covariance of the coefficients clustered by person, $p$ by $p$.
    #[must_use]
    pub const fn covariance(&self) -> &Covariance {
        &self.covariance
    }

    /// The number of rows.
    #[must_use]
    pub const fn n_rows(&self) -> usize {
        self.n_rows
    }

    /// The number of persons.
    #[must_use]
    pub const fn n_persons(&self) -> usize {
        self.n_persons
    }

    /// How the fit was reached and what its policy accepted.
    #[must_use]
    pub const fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }
}

impl Msm {
    /// The robust standard errors of the coefficients, `None` where a
    /// variance is undefined.
    #[must_use]
    pub fn se(&self) -> Vec<Option<f64>> {
        self.covariance
            .variances()
            .into_iter()
            .map(|v| v.map(|v| v.max(0.0).sqrt()))
            .collect()
    }

    /// The same model with the coefficients `estimates`, for reading what
    /// follows from an estimate, such as the cumulative incidence, apart
    /// from the fit that found it. The covariance, the counts and the
    /// diagnostics are kept.
    ///
    /// # Errors
    ///
    /// An input error when there is not one coefficient per column.
    pub fn with_estimates(mut self, estimates: Vec<f64>) -> Result<Self> {
        check_lengths(&[
            ("columns", self.coefficients.len()),
            ("estimates", estimates.len()),
        ])?;
        self.coefficients = estimates;
        Ok(self)
    }
}

impl<'a> From<MsmInput<'a>> for MsmRows<'a> {
    fn from(input: MsmInput<'a>) -> Self {
        Self::Design(input)
    }
}

impl<'a> From<TrialDesign<'a>> for MsmRows<'a> {
    fn from(trials: TrialDesign<'a>) -> Self {
        Self::Trials(trials)
    }
}

impl<'a> From<CloneDesign<'a>> for MsmRows<'a> {
    fn from(clones: CloneDesign<'a>) -> Self {
        Self::Clones(clones)
    }
}

/// [`fit_msm`] on a design built in full.
fn fit_design(input: &MsmInput<'_>, policy: FitPolicy) -> MsmResult {
    let n = input.outcome.len();
    check_design("design", input.design, n)?;
    check_lengths(&[
        ("outcome", n),
        ("weight", input.weight.len()),
        ("unit", input.unit.len()),
    ])?;
    let clusters = Clusters::from_labels_first_seen(input.unit).map_err(Error::from)?;
    let rows = DesignRows {
        input,
        cluster: clusters.of(),
        n_clusters: clusters.count(),
    };
    fit_msm_rows(&rows, input.design.ncols(), policy)
}

/// The rows of a design built in full, each clustered by its person in the
/// order in which the persons first appear.
struct DesignRows<'a> {
    input: &'a MsmInput<'a>,
    cluster: &'a [u32],
    n_clusters: usize,
}

impl Rows for DesignRows<'_> {
    fn n_rows(&self) -> usize {
        self.input.outcome.len()
    }

    fn n_columns(&self) -> usize {
        self.input.design.ncols()
    }

    fn fill(&self, start: usize, mut block: Block<'_>) {
        let x = self.input.design;
        for i in 0..block.y.len() {
            let r = start + i;
            for j in 0..x.ncols() {
                block.x[(i, j)] = x[(r, j)];
            }
            block.y[i] = f64::from(u8::from(self.input.outcome[r]));
            block.weight[i] = self.input.weight[r];
            block.cluster[i] = self.cluster[r];
        }
    }
}

impl Clustered for DesignRows<'_> {
    fn n_clusters(&self) -> usize {
        self.n_clusters
    }
}

/// The trials of a stacked analysis as spans of the rows of the person-period
/// data: trial `k` starts at row `start[k]` and follows its person through the
/// rows before `end[k]`.
///
/// The trials are ordered by their first row, so that the rows of a person are
/// next to each other in the stack. A trial that runs to the last row of its
/// person and one censored at a deviation are both a span.
#[derive(Debug, Clone, Copy)]
pub struct TrialSpans<'a> {
    /// The row of the data at which each trial starts.
    pub start: &'a [usize],
    /// The row after the last row of each trial.
    pub end: &'a [usize],
}

/// The stacked trials of [`MsmRows::Trials`], without building them: the
/// rows of the trials in order, trial by trial and in each from its first row,
/// with the design that `design(start, row, out)` writes into `out` for the
/// trial that starts at row `start` of the data and its row `row`, the outcome
/// `outcome[row]`, the weight [`trial_weights`] gives the row and the person of
/// the row as its cluster.
///
/// [`fit_msm`] gives the bits of building the rows of the trials with
/// [`TrialRows`], weighting them with [`trial_weights`] and fitting them as a
/// [`MsmRows::Design`], and the memory is that of the data.
///
/// [`fit_msm`] refuses a
/// `row_weight` or `outcome` of another length than the rows, spans of
/// different lengths, a trial that is empty, ends beyond the data or leaves
/// its person, trials not ordered by their first row, and `columns` of 0.
#[derive(Clone, Copy)]
pub struct TrialDesign<'a> {
    /// The person-period data the trials are spans of.
    pub data: PersonPeriod<'a>,
    /// The weight of each row of the data, such as [`RowWeights::weight`].
    pub row_weight: &'a [f64],
    /// The trials.
    pub trials: TrialSpans<'a>,
    /// Whether the event happens in each row of the data.
    pub outcome: &'a [bool],
    /// The number of columns of the design.
    pub columns: usize,
    /// Writes the design of a row of a trial into its third argument.
    pub design: &'a (dyn Fn(usize, usize, &mut [f64]) + Sync),
}

impl std::fmt::Debug for TrialDesign<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TrialDesign")
            .field("data", &self.data)
            .field("trials", &self.trials)
            .field("columns", &self.columns)
            .finish_non_exhaustive()
    }
}

/// [`fit_msm`] on the trials of `t`.
fn fit_trials(t: &TrialDesign<'_>, policy: FitPolicy) -> MsmResult {
    let (data, row_weight, trials, outcome, columns, design) = (
        &t.data,
        t.row_weight,
        &t.trials,
        t.outcome,
        t.columns,
        t.design,
    );
    let n = data.check()?;
    if row_weight.len() != n {
        return Err(Error::from(InputError::Length {
            what: "row_weight",
            expected: n,
            found: row_weight.len(),
        })
        .into());
    }
    if outcome.len() != n {
        return Err(Error::from(InputError::Length {
            what: "outcome",
            expected: n,
            found: outcome.len(),
        })
        .into());
    }
    check_lengths(&[("start", trials.start.len()), ("end", trials.end.len())])?;
    for (k, (&a, &b)) in trials.start.iter().zip(trials.end).enumerate() {
        if !(a < b && b <= n) {
            return Err(Error::out_of_range(format!(
                "trial {k}: the rows {a} to {b} are not a span of the {n} rows"
            ))
            .into());
        }
        if data.panel.unit()[a] != data.panel.unit()[b - 1] {
            return Err(Error::order(format!(
                "trial {k}: the rows {a} to {b} have more than one person"
            ))
            .into());
        }
        if k > 0 && a < trials.start[k - 1] {
            return Err(Error::order(format!(
                "trial {k}: the trials must be ordered by their first row"
            ))
            .into());
        }
    }
    let mut cumulative = vec![0.0; n];
    for i in 0..n {
        cumulative[i] = if i > 0 && data.panel.unit()[i] == data.panel.unit()[i - 1] {
            cumulative[i - 1] * row_weight[i]
        } else {
            row_weight[i]
        };
    }
    let stack = Stack::new(
        trials.start.len(),
        |k| trials.end[k] - trials.start[k],
        |k| data.panel.unit()[trials.start[k]],
    );
    let rows = TrialStack {
        trials: *trials,
        outcome,
        cumulative,
        person: data.panel.unit(),
        columns,
        design,
        stack,
    };
    fit_msm_rows(&rows, columns, policy)
}

/// Where each block of rows of a stack of spans starts: the span, the row in
/// it and the cluster of that row, with the number of rows and of clusters.
struct Stack {
    blocks: Vec<(usize, usize, usize)>,
    rows: usize,
    clusters: usize,
}

impl Stack {
    /// The stack of `spans` spans of `length(k)` rows each, with the clusters
    /// numbered in the order in which the `label` of a span first appears, the
    /// labels of a cluster being next to each other.
    fn new(spans: usize, length: impl Fn(usize) -> usize, label: impl Fn(usize) -> u32) -> Self {
        let mut blocks = Vec::new();
        let (mut rows, mut clusters) = (0_usize, 0_usize);
        let mut next = 0_usize;
        let mut last: Option<u32> = None;
        for k in 0..spans {
            let len = length(k);
            if len == 0 {
                continue;
            }
            if last != Some(label(k)) {
                clusters += 1;
                last = Some(label(k));
            }
            while next < rows + len {
                blocks.push((k, next - rows, clusters - 1));
                next += ROW_BLOCK;
            }
            rows += len;
        }
        Self {
            blocks,
            rows,
            clusters,
        }
    }

    /// The span, row in it and cluster of the first row of the block that
    /// starts at `start`, a multiple of [`ROW_BLOCK`].
    fn at(&self, start: usize) -> (usize, usize, usize) {
        assert_eq!(
            start % ROW_BLOCK,
            0,
            "a block starts at a multiple of ROW_BLOCK"
        );
        self.blocks[start / ROW_BLOCK]
    }
}

/// The rows of the trials, formed from the data.
struct TrialStack<'a> {
    trials: TrialSpans<'a>,
    outcome: &'a [bool],
    cumulative: Vec<f64>,
    person: &'a [u32],
    columns: usize,
    design: &'a (dyn Fn(usize, usize, &mut [f64]) + Sync),
    stack: Stack,
}

impl Rows for TrialStack<'_> {
    fn n_rows(&self) -> usize {
        self.stack.rows
    }

    fn n_columns(&self) -> usize {
        self.columns
    }

    fn fill(&self, start: usize, mut block: Block<'_>) {
        let (mut k, mut offset, mut cluster) = self.stack.at(start);
        let mut values = vec![0.0; self.columns];
        for i in 0..block.y.len() {
            while offset == self.trials.end[k] - self.trials.start[k] {
                let next = k + 1;
                if self.person[self.trials.start[next]] != self.person[self.trials.start[k]] {
                    cluster += 1;
                }
                (k, offset) = (next, 0);
            }
            let first = self.trials.start[k];
            let row = first + offset;
            (self.design)(first, row, &mut values);
            for (j, &v) in values.iter().enumerate() {
                block.x[(i, j)] = v;
            }
            block.y[i] = f64::from(u8::from(self.outcome[row]));
            block.weight[i] = self.cumulative[row] / self.cumulative[first];
            block.cluster[i] = u32::try_from(cluster).expect("one cluster per person code");
            offset += 1;
        }
    }
}

/// The outcome model, or the model refused with the fit inside.
pub(crate) type MsmResult = core::result::Result<Msm, FitError<Msm, Error>>;

/// [`fit_msm`] on rows formed by `rows`, each clustered by the person its
/// cluster numbers, with the number of persons `rows` has.
pub(crate) fn fit_msm_rows(
    rows: &(impl Rows + Clustered),
    columns: usize,
    policy: FitPolicy,
) -> MsmResult {
    if columns == 0 {
        return Err(Error::no_information("design has no columns").into());
    }
    let n = rows.n_rows();
    let finite = (0..n.div_ceil(ROW_BLOCK)).into_par_iter().all(|b| {
        let start = b * ROW_BLOCK;
        let len = ROW_BLOCK.min(n - start);
        let mut x = Mat::<f64>::zeros(len, columns);
        let (mut y, mut w, mut c) = (vec![0.0; len], vec![0.0; len], vec![0; len]);
        rows.fill(
            start,
            Block {
                x: x.as_mut(),
                y: &mut y,
                weight: &mut w,
                cluster: &mut c,
            },
        );
        epistat_linalg::is_finite(x.as_ref())
    });
    if !finite {
        return Err(Error::value("design: a value is not finite").into());
    }
    let model = Glm::new(Family::Binomial, Link::Logit).policy(policy);
    let (fit, refusal) = match model.fit_rows(rows) {
        Ok(fit) => (fit, None),
        Err(FitError::Refused(refused)) => {
            let (fit, refusal) = refused.into_parts();
            (fit, Some(refusal))
        }
        Err(FitError::Failed(error)) => {
            return Err(Error::model("outcome model")(error).into());
        }
    };
    let coefficients = crate::logistic::estimates(&fit, "outcome model")?;
    let cov = fit
        .robust_covariance(rows, true, SandwichType::ClusterCount)
        .map_err(Error::model("outcome model"))?;
    let g = rows.n_clusters();
    if g < 2 {
        return Err(Error::no_information("outcome model: at least two persons are needed").into());
    }
    if cov.as_slice().iter().any(Option::is_none) {
        return Err(
            Error::undefined("covariance", "outcome model: the covariance is not defined").into(),
        );
    }
    let msm = Msm {
        coefficients,
        covariance: cov,
        n_rows: n,
        n_persons: g,
        diagnostics: fit.diagnostics().clone(),
    };
    match refusal {
        None => Ok(msm),
        Some(refusal) => Err(FitError::refused(msm, refusal)),
    }
}

/// Rows whose clusters are counted in advance.
pub(crate) trait Clustered {
    /// The number of clusters among the rows.
    fn n_clusters(&self) -> usize;
}

impl Clustered for TrialStack<'_> {
    fn n_clusters(&self) -> usize {
        self.stack.clusters
    }
}

/// The cumulative incidence at each follow-up time, with its standard error.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct CumulativeIncidence {
    pub(crate) risk: Vec<f64>,
    pub(crate) se: Vec<Option<f64>>,
}

impl CumulativeIncidence {
    /// $1 - \operatorname{mean}\bigl(\prod_{s \le t} (1 - p_s)\bigr)$ at each time.
    #[must_use]
    pub fn risk(&self) -> &[f64] {
        &self.risk
    }

    /// The delta-method standard error at each time.
    #[must_use]
    pub fn se(&self) -> &[Option<f64>] {
        &self.se
    }
}

impl std::fmt::Debug for Population<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Designs(designs) => f.debug_tuple("Designs").field(designs).finish(),
            Self::Rows { rows, times, .. } => f
                .debug_struct("Rows")
                .field("rows", rows)
                .field("times", times)
                .finish_non_exhaustive(),
        }
    }
}

/// A function that writes the design of a row at a time into its third
/// argument.
type DesignFill<'a> = Box<dyn Fn(usize, usize, &mut [f64]) + Sync + 'a>;

impl<'a> Population<'a> {
    /// The rows, the times and the design of each row at each time, checking
    /// held designs against the $p$ coefficients of a model.
    pub(crate) fn rows(&self, p: usize) -> Result<(usize, usize, DesignFill<'a>)> {
        match *self {
            Self::Designs(designs) => {
                let Some(first) = designs.first() else {
                    return Err(Error::from(InputError::Empty { what: "designs" }));
                };
                let rows = first.nrows();
                for (t, d) in designs.iter().enumerate() {
                    if d.nrows() != rows || d.ncols() != p {
                        return Err(Error::mismatch(format!(
                            "designs[{t}]: {} by {} where {rows} by {p} is needed",
                            d.nrows(),
                            d.ncols()
                        )));
                    }
                }
                Ok((
                    rows,
                    designs.len(),
                    Box::new(move |r, t, out: &mut [f64]| {
                        for (j, v) in out.iter_mut().enumerate() {
                            *v = designs[t][(r, j)];
                        }
                    }),
                ))
            }
            Self::Rows {
                rows,
                times,
                design,
            } => Ok((rows, times, Box::new(design))),
        }
    }
}

/// The entries of `covariance`, row-major, refusing an undefined one.
/// The standard error of a variance, `None` for a negative one.
pub(crate) fn root(variance: f64) -> Option<f64> {
    (variance >= 0.0).then(|| variance.sqrt())
}

pub(crate) fn dense(covariance: &Covariance, what: &str) -> Result<Vec<f64>> {
    covariance
        .as_slice()
        .iter()
        .map(|v| v.ok_or_else(|| Error::fit(format!("{what}: the covariance is not defined"))))
        .collect()
}

/// $g^\top V g$ for a $p \times p$ matrix $V$ in row order, summed as `a` then `b`.
pub(crate) fn quadratic_form(g: &[f64], v: &[f64]) -> f64 {
    let p = g.len();
    let mut var = 0.0;
    for a in 0..p {
        for b in 0..p {
            var += g[a] * v[a * p + b] * g[b];
        }
    }
    var
}
