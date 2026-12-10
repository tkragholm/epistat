//! Marginal structural models for a treatment over periods: inverse
//! probability of treatment weights from a person-period table, the outcome
//! model fitted with them, and the balance of the covariates in each period.
//!
//! # Weights
//!
//! The table has a row per unit (person) and period, sorted by unit and
//! period, with the binary treatment $a_t$ of the period and the designs of
//! the treatment models. The denominator model gives
//! $p_t = \Pr(A_t = 1 \mid \text{history})$, a logistic regression on a design
//! that holds the confounders up to the period and the earlier treatment; the
//! numerator model gives
//! $q_t = \Pr(A_t = 1 \mid \text{earlier treatment, baseline})$ on its own
//! design. The weight of a unit's row $t$ is the product over its rows up to
//! $t$:
//!
//! $$
//! \begin{aligned}
//! &\text{plain:} && W_t = \prod_{j \le t} 1 / f(a_j; p_j) \cr
//! &\text{stabilised:} && \mathrm{SW}_ t = \prod_{j \le t} f(a_j; q_j) / f(a_j; p_j)
//! \end{aligned}
//! $$
//!
//! with $f(a; p) = p$ if $a = 1$ and $1 - p$ if $a = 0$ (Robins, Hernan and
//! Brumback 2000). [`ModelForm::PerPeriod`] fits each
//! model on each period's rows separately, `WeightIt::weightitMSM(method =
//! "glm")`: a column of the design that is zero in every row of a period's
//! fit is left out of that period's model, so one design can hold the earlier
//! treatment, which is zero in the first period. [`ModelForm::Pooled`], the
//! default, fits one model over every row of the fit, `ipw::ipwtm(family =
//! "binomial")`; terms for the period go in its design.
//!
//! [`TreatmentHistory::Switching`] allows any history of treatment: every row
//! is in the fits and in the product (`ipwtm(type = "all")`).
//! [`TreatmentHistory::Absorbing`] is for a treatment that stays on once
//! started, histories `0, ..., 0, 1, ..., 1`: the fits and the product run
//! from a unit's first row up to and including its first treated row, and the
//! later rows carry the weight of that row (`ipwtm(type = "first")`). A unit
//! that is treated in a row after an untreated row and untreated later is an
//! error there.
//!
//! [`PeriodWeights::weights`] are the stabilised weights when a numerator
//! design is given and the plain weights otherwise, as `ipwtm`'s
//! `ipw.weights`. Truncation ([`MsmWeights::weight_truncation`], `ipwtm`'s
//! `trunc`) sets those below the `lower` and above the `upper` type 7
//! quantile over every row to the quantile.
//!
//! # Outcome model
//!
//! [`PeriodWeights::weighted_glm`] fits a generalised linear model, the
//! marginal structural model, on rows of the table with the weights times the
//! units' sample weights: every row for a model of an outcome in each period,
//! or the last row of each unit ([`PeriodWeights::last_rows`]) for an outcome
//! at the end. With $\theta$ its coefficients, $U_r$ the score of row $r$,
//! $\gamma$ the coefficients of every treatment model stacked, $G$ the
//! inverse of their information (block diagonal), $\psi_u$ the scores of unit
//! $u$'s rows in their fits and $d_r = \partial \log w_r / \partial \gamma$,
//! the influence of unit $u$ is
//!
//! $$
//! \mathrm{IF}_ u = H^{-1} \Bigl( \sum_{r \in u} U_r + B G \psi_u \Bigr), \qquad
//! B = \sum_r U_r d_r^\top,
//! $$
//!
//! with $d_r$ the sum over $u$'s rows $j \le r$ in the fits of
//! $-(a_j - p_j) z_j$ for the denominator and $(a_j - q_j) \tilde z_j$ for the
//! numerator: the stacked estimating equations of every treatment model and
//! the outcome model, `WeightIt::glm_weightit` on a `weightitMSM` object
//! (`vcov = "asympt"`).
//! [`WeightVariance::Fixed`](crate::balancing::WeightVariance::Fixed) leaves
//! out $B G \psi_u$ and takes the weights as known (`vcov = "HC0"`, or
//! `sandwich::vcovCL(type = "HC0", cadjust = FALSE)` clustered by unit). A
//! truncated weight is its limit, and the limit moves with the models through
//! the two order statistics it interpolates,
//! $(1 - h) w_{(j)} + h w_{(j+1)}$, whose derivatives replace that of the
//! row; the ranks are held fixed. The units are the influence's units, with
//! the crate's rule: the $n$ divisor without clusters, $G / (G - 1)$ with
//! clusters of units.
//!
//! # Balance by period
//!
//! [`PeriodWeights::balance`] gives, in each period, the difference of each
//! covariate's mean between the treated and untreated rows of the period's
//! fit, with the sample weights alone and with the weights, raw and
//! standardised by the pooled standard deviation with the sample weights
//! alone, $\sqrt{(s_1^2 + s_0^2) / 2}$: the variance with reliability weights
//! for a continuous covariate and $p (1 - p)$ for one that is 0 or 1
//! (`cobalt::bal.tab` on a `weightitMSM` object, `s.d.denom = "pooled"`). The
//! weights are those of the row or, as `cobalt` takes them, the unit's last
//! ([`WeightsAt`]).
//!
//! # Edge cases
//!
//! A design without an intercept column, a model whose rows are all treated
//! or all untreated, an aliased column, a fit that does not converge and a
//! fitted probability numerically 0 or 1 are errors. A period whose rows are
//! all out of the fits, as under an absorbing treatment that every unit has
//! started, has no model. Sample weights are per unit and probability
//! weights, as in [`crate::balancing`].
//!
//! # References
//!
//! 1. Robins JM, Hernan MA, Brumback B. Marginal structural models and causal
//!    inference in epidemiology. Epidemiology. 2000;11(5):550-60.
//! 2. Cole SR, Hernan MA. Constructing inverse probability weights for
//!    marginal structural models. Am J Epidemiol. 2008;168(6):656-64.
//! 3. van der Wal WM, Geskus RB. ipw: an R package for inverse probability
//!    weighting. J Stat Softw. 2011;43(13):1-23.
//! 4. Greifer N. WeightIt: weighting for covariate balance in observational
//!    studies. R package, version 2.1.0.
//! 5. Jackson JW. Diagnostics for confounding of time-varying and other joint
//!    exposures. Epidemiology. 2016;27(6):859-69.

mod balance;
mod door;
mod outcome;

use epistat_core::{CaseWeights, FitPolicy, Level, Panel};
use epistat_glm::{Family, Link};
use epistat_linalg::{Mat, MatRef};
use epistat_stats::weighted::{
    ProbabilityBounds, QuantileLimit, quantile_limits, running_products,
};

use crate::error::{Error, Model, Result};
use crate::shared::{case_weights, check_design, check_intercept, compensated, fit_glm, glm_data};
use crate::stack::{root_glm, scores_and_bread};

pub use balance::{CovariateDifference, PeriodBalance, WeightsAt};
pub use door::{MsmOutcome, MsmWeights, OutcomeRows};
pub use outcome::MsmInput;

/// How the treatment models are fitted over the periods.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum ModelForm {
    /// One model over every row of the fit, with terms for the period in its
    /// design, as `ipw::ipwtm`.
    #[default]
    Pooled,
    /// A model for each period on its own rows, as `WeightIt::weightitMSM`.
    PerPeriod,
}

/// The histories of treatment the weights allow.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum TreatmentHistory {
    /// Any history: treatment may start and stop. Every row is in the fits
    /// and the product.
    #[default]
    Switching,
    /// Treatment stays on once started. A unit's rows up to and including its
    /// first treated row are in the fits and the product; the later rows,
    /// which must be treated, carry its weight.
    Absorbing,
}

/// The person-period table of [`MsmWeights::fit_data`].
#[derive(Debug, Clone, Copy)]
pub struct PeriodInput<'a> {
    /// The unit and period of each row, sorted by unit and period.
    pub key: Panel<'a>,
    /// Whether the unit is treated in the row's period.
    pub treatment: &'a [bool],
    /// The design of the denominator model, one row per row of the table,
    /// with an intercept column: the confounders up to the period and the
    /// earlier treatment.
    pub design: MatRef<'a, f64>,
    /// The design of the numerator model of stabilised weights, with an
    /// intercept column, `None` for plain weights only.
    pub numerator: Option<MatRef<'a, f64>>,
    /// Sample weights, one per unit in the order of the key; 1 for each unit
    /// when `None`.
    pub weight: Option<CaseWeights<'a>>,
}

/// What the weights over periods do besides the data, as the specification
/// gives it.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(crate) struct PeriodOptions {
    /// One pooled model, the default, or a model per period.
    pub models: ModelForm,
    /// The histories of treatment allowed, by default any.
    pub history: TreatmentHistory,
    /// Truncation of [`PeriodWeights::weights`] at the type 7 quantiles of
    /// these probabilities over every row; `ipwtm(trunc = t)` is
    /// `ProbabilityBounds::new(t, 1 - t)`. `None`, the default, keeps them.
    pub truncation: Option<ProbabilityBounds>,
    /// What the treatment models accept of a fit they flag.
    pub policy: FitPolicy,
}

/// A fitted treatment model.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct TreatmentModel {
    period: Option<i64>,
    columns: Vec<usize>,
    coefficients: Vec<f64>,
    n: usize,
}

impl TreatmentModel {
    /// The period of a model per period, `None` for the pooled model.
    #[must_use]
    pub const fn period(&self) -> Option<i64> {
        self.period
    }

    /// The columns of the design in the model, increasing.
    #[must_use]
    pub fn columns(&self) -> &[usize] {
        &self.columns
    }

    /// The coefficients, one per entry of `columns`.
    #[must_use]
    pub fn estimates(&self) -> &[f64] {
        &self.coefficients
    }

    /// The number of rows of the fit.
    #[must_use]
    pub const fn n(&self) -> usize {
        self.n
    }
}

/// The summary of a set of weights, as R's `summary` and `WeightIt` give it.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeightQuantiles {
    n: usize,
    mean: f64,
    min: f64,
    quartiles: [f64; 3],
    max: f64,
    effective_sample_size: Option<f64>,
}

impl WeightQuantiles {
    /// The number of weights.
    #[must_use]
    pub const fn n(&self) -> usize {
        self.n
    }

    /// The mean.
    #[must_use]
    pub const fn mean(&self) -> f64 {
        self.mean
    }

    /// The smallest weight.
    #[must_use]
    pub const fn min(&self) -> f64 {
        self.min
    }

    /// The quartiles, R's type 7.
    #[must_use]
    pub const fn quartiles(&self) -> &[f64; 3] {
        &self.quartiles
    }

    /// The largest weight.
    #[must_use]
    pub const fn max(&self) -> f64 {
        self.max
    }

    /// Kish's effective sample size $(\sum w)^2 / \sum w^2$, `None` when every
    /// weight is 0.
    #[must_use]
    pub const fn effective_sample_size(&self) -> Option<f64> {
        self.effective_sample_size
    }
}

impl WeightQuantiles {
    /// The summary of `weights`, `None` for no weights or one that is not
    /// finite.
    #[must_use]
    pub fn new(weights: &[f64]) -> Option<Self> {
        if weights.is_empty() || weights.iter().any(|w| !w.is_finite()) {
            return None;
        }
        let mut sorted = weights.to_vec();
        sorted.sort_by(f64::total_cmp);
        let q = |p| epistat_stats::quantile::type7(&sorted, p);
        #[expect(clippy::cast_precision_loss, reason = "a count of rows")]
        let n = weights.len() as f64;
        Some(Self {
            n: weights.len(),
            mean: compensated(weights.iter().copied()) / n,
            min: sorted[0],
            quartiles: [q(0.25)?, q(0.5)?, q(0.75)?],
            max: sorted[sorted.len() - 1],
            effective_sample_size: epistat_stats::weighted::effective_sample_size(weights)
                .ok()
                .flatten(),
        })
    }
}

/// The truncation of the weights: the limits and the rows set to one.
#[derive(Debug, Clone)]
struct Truncation {
    limits: [QuantileLimit; 2],
    clamped: Vec<bool>,
}

/// One set of fitted models, the denominator's or the numerator's.
#[derive(Debug, Clone)]
struct Models {
    design: Mat<f64>,
    fitted: Vec<TreatmentModel>,
    /// The inverse of each model's information, $H^{-1}$ of its fit.
    breads: Vec<Mat<f64>>,
    /// The position of each model's first coefficient in the stack.
    offsets: Vec<usize>,
    /// The model of each row, `None` where its period has none.
    model_of_row: Vec<Option<usize>>,
    /// The fitted probability of treatment in each row; NaN in a row whose
    /// period has no model.
    probability: Vec<f64>,
}

/// Treatment weights over periods and what the variance of an outcome model
/// fitted with them needs.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct PeriodWeights {
    unit_of_row: Vec<usize>,
    unit_start: Vec<usize>,
    periods: Vec<i64>,
    period_of_row: Vec<usize>,
    treatment: Vec<bool>,
    in_fit: Vec<bool>,
    sample_weight: Vec<f64>,
    denominator: Models,
    numerator: Option<Models>,
    plain: Vec<f64>,
    stabilised: Option<Vec<f64>>,
    weights: Vec<f64>,
    untruncated: Option<Vec<f64>>,
    truncation: Option<Truncation>,
    pub(crate) level: Level,
    pub(crate) diagnostics: epistat_core::Diagnostics,
    pub(crate) rows: Option<Vec<usize>>,
    pub(crate) spec: Option<MsmWeights>,
}

impl PeriodWeights {
    /// The number of rows of the table.
    #[must_use]
    pub fn len(&self) -> usize {
        self.treatment.len()
    }

    /// Whether the table has no rows, which the fit refuses, so always
    /// false.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.treatment.is_empty()
    }

    /// The number of units.
    #[must_use]
    pub fn n_units(&self) -> usize {
        self.unit_start.len()
    }

    /// The distinct periods, increasing.
    #[must_use]
    pub fn periods(&self) -> &[i64] {
        &self.periods
    }

    /// The weight of each row that the outcome model takes: the stabilised
    /// weights with a numerator model and the plain weights without, after
    /// the truncation.
    #[must_use]
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// The plain weight of each row, $\prod_j 1 / f(a_j; p_j)$.
    #[must_use]
    pub fn plain(&self) -> &[f64] {
        &self.plain
    }

    /// The stabilised weight of each row, `None` without a numerator model.
    #[must_use]
    pub fn stabilised(&self) -> Option<&[f64]> {
        self.stabilised.as_deref()
    }

    /// [`PeriodWeights::weights`] before the truncation, `None` without one.
    #[must_use]
    pub fn untruncated(&self) -> Option<&[f64]> {
        self.untruncated.as_deref()
    }

    /// The lower and upper limits of the truncation, `None` without one.
    #[must_use]
    pub fn limits(&self) -> Option<[f64; 2]> {
        self.truncation
            .as_ref()
            .map(|t| [t.limits[0].value, t.limits[1].value])
    }

    /// Whether each row is in the fits and the product: every row for a
    /// switching treatment, the rows up to the first treated one for an
    /// absorbing treatment.
    #[must_use]
    pub fn in_fit(&self) -> &[bool] {
        &self.in_fit
    }

    /// The probability of treatment in each row under the denominator model,
    /// NaN in a period without a model.
    #[must_use]
    pub fn probability(&self) -> &[f64] {
        &self.denominator.probability
    }

    /// The probability of treatment in each row under the numerator model,
    /// `None` without one.
    #[must_use]
    pub fn numerator_probability(&self) -> Option<&[f64]> {
        self.numerator.as_ref().map(|m| m.probability.as_slice())
    }

    /// The denominator models: one pooled model, or one per period with a
    /// fit, in the order of the periods.
    #[must_use]
    pub fn models(&self) -> &[TreatmentModel] {
        &self.denominator.fitted
    }

    /// The numerator models, `None` without a numerator design.
    #[must_use]
    pub fn numerator_models(&self) -> Option<&[TreatmentModel]> {
        self.numerator.as_ref().map(|m| m.fitted.as_slice())
    }

    /// The sample weight of each unit, 1 when none was given.
    #[must_use]
    pub fn sample_weight(&self) -> &[f64] {
        &self.sample_weight
    }

    /// The last row of each unit, the rows of an outcome model for an
    /// outcome at the end of follow-up.
    #[must_use]
    pub fn last_rows(&self) -> Vec<usize> {
        let n = self.len();
        (0..self.n_units())
            .map(|u| self.unit_start.get(u + 1).map_or(n, |&e| e) - 1)
            .collect()
    }

    /// The summary of `values`, one per row of the table, in each period, in
    /// the order of [`PeriodWeights::periods`]; for the weights of every row
    /// at once, [`WeightQuantiles::new`].
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for values of another length than the table and a
    /// value that is not finite.
    pub fn summary(&self, values: &[f64]) -> Result<Vec<WeightQuantiles>> {
        crate::shared::check_len("values", values.len(), self.len())?;
        crate::shared::check_finite("values", values)?;
        let mut by_period = vec![Vec::new(); self.periods.len()];
        for (r, &v) in values.iter().enumerate() {
            by_period[self.period_of_row[r]].push(v);
        }
        by_period
            .iter()
            .map(|v| WeightQuantiles::new(v))
            .collect::<Option<Vec<_>>>()
            .ok_or(Error::invalid("values", "a period has no rows"))
    }

    /// The rows of unit `u`.
    fn unit_rows(&self, u: usize) -> core::ops::Range<usize> {
        let end = self.unit_start.get(u + 1).map_or(self.len(), |&e| e);
        self.unit_start[u]..end
    }

    /// The number of parameters of the stacked treatment models.
    fn n_params(&self) -> usize {
        self.denominator.n_params() + self.numerator.as_ref().map_or(0, Models::n_params)
    }

    /// Add to `out` the derivative of the log of the factor of row `r`,
    /// which is in the fits: $-(a - p) z$ for the denominator and
    /// $(a - q) \tilde z$ for the numerator, each in the block of its model.
    fn add_factor_gradient(&self, r: usize, out: &mut [f64]) {
        let a = f64::from(u8::from(self.treatment[r]));
        self.denominator.add_score(r, -1.0, a, 0, out);
        if let Some(num) = &self.numerator {
            num.add_score(r, 1.0, a, self.denominator.n_params(), out);
        }
    }

    /// The derivative of the log of the untruncated weight of row `r` with
    /// respect to the stacked parameters.
    fn log_gradient(&self, r: usize, out: &mut [f64]) {
        out.fill(0.0);
        let u = self.unit_of_row[r];
        for j in self.unit_start[u]..=r {
            if self.in_fit[j] {
                self.add_factor_gradient(j, out);
            }
        }
    }
}

impl Models {
    fn n_params(&self) -> usize {
        self.offsets
            .last()
            .zip(self.fitted.last())
            .map_or(0, |(o, m)| o + m.columns.len())
    }

    /// Add `sign` times $(a - p) z$ of row `r` to the block of its model in
    /// `out`, whose blocks start at `start`.
    fn add_score(&self, r: usize, sign: f64, a: f64, start: usize, out: &mut [f64]) {
        let Some(m) = self.model_of_row[r] else {
            return;
        };
        let v = sign * (a - self.probability[r]);
        let at = start + self.offsets[m];
        for (o, &c) in out[at..].iter_mut().zip(&self.fitted[m].columns) {
            *o += v * self.design[(r, c)];
        }
    }
}

/// The groups of rows a set of models is fitted on: every row, or each
/// period's rows, with the period's position.
fn groups(
    form: ModelForm,
    period_of_row: &[usize],
    n_periods: usize,
) -> Vec<(Option<usize>, Vec<usize>)> {
    match form {
        ModelForm::Pooled => vec![(None, (0..period_of_row.len()).collect())],
        ModelForm::PerPeriod => {
            let mut rows = vec![Vec::new(); n_periods];
            for (r, &p) in period_of_row.iter().enumerate() {
                rows[p].push(r);
            }
            rows.into_iter()
                .enumerate()
                .map(|(p, r)| (Some(p), r))
                .collect()
        }
    }
}

/// The data a set of models is fitted to.
struct Fitting<'a> {
    treatment: &'a [bool],
    in_fit: &'a [bool],
    /// The sample weight of each row.
    weight: &'a [f64],
    periods: &'a [i64],
    period_of_row: &'a [usize],
    form: ModelForm,
    policy: FitPolicy,
}

/// Fit the logistic models of `design` on each group of rows.
fn fit_models(data: &Fitting<'_>, design: MatRef<'_, f64>, model: Model) -> Result<Models> {
    let n = design.nrows();
    let glm = root_glm(Family::Binomial, Link::Logit).policy(data.policy);
    let mut out = Models {
        design: design.to_owned(),
        fitted: Vec::new(),
        breads: Vec::new(),
        offsets: Vec::new(),
        model_of_row: vec![None; n],
        probability: vec![f64::NAN; n],
    };
    let mut offset = 0;
    for (period, rows) in groups(data.form, data.period_of_row, data.periods.len()) {
        let fit_rows: Vec<usize> = rows.iter().copied().filter(|&r| data.in_fit[r]).collect();
        if fit_rows.is_empty() {
            continue;
        }
        let arms = |t: bool| {
            fit_rows
                .iter()
                .any(|&r| data.weight[r] > 0.0 && data.treatment[r] == t)
        };
        if !(arms(true) && arms(false)) {
            const RULE: &str =
                "the rows of a treatment model need treated and untreated units of positive weight";
            return Err(match period {
                Some(p) => Error::invalid_at("period", p, RULE),
                None => Error::invalid("treatment", RULE),
            });
        }
        let columns: Vec<usize> = match period {
            None => (0..design.ncols()).collect(),
            Some(_) => (0..design.ncols())
                .filter(|&c| fit_rows.iter().any(|&r| design[(r, c)] != 0.0))
                .collect(),
        };
        let sub = |rows: &[usize]| {
            Mat::from_fn(rows.len(), columns.len(), |i, j| {
                design[(rows[i], columns[j])]
            })
        };
        let x = sub(&fit_rows);
        let name = if model == Model::Numerator {
            "numerator"
        } else {
            "design"
        };
        check_intercept(name, x.as_ref())?;
        let y: Vec<f64> = fit_rows
            .iter()
            .map(|&r| f64::from(u8::from(data.treatment[r])))
            .collect();
        let s: Vec<f64> = fit_rows.iter().map(|&r| data.weight[r]).collect();
        let fit_data = glm_data(x.as_ref(), &y, Some(&s), None, model)?;
        let (fit, coefficients) = fit_glm(&glm, &fit_data, model)?;
        let (_, bread) = scores_and_bread(&fit, &fit_data, model)?;
        let all = sub(&rows);
        let p = fit
            .mean_at(all.as_ref(), None)
            .map_err(|e| Error::fit(model, e))?;
        let m = out.fitted.len();
        let eps10 = 10.0 * f64::EPSILON;
        for (&r, &p) in rows.iter().zip(&p) {
            if data.in_fit[r] && !(eps10..=1.0 - eps10).contains(&p) {
                return Err(Error::Separation { model, row: r });
            }
            out.probability[r] = p;
            out.model_of_row[r] = Some(m);
        }
        out.offsets.push(offset);
        offset += columns.len();
        out.fitted.push(TreatmentModel {
            period: period.map(|p| data.periods[p]),
            columns,
            coefficients,
            n: fit_rows.len(),
        });
        out.breads.push(bread);
    }
    Ok(out)
}

/// `f(a; p)`, the probability of the treatment observed.
fn observed(a: bool, p: f64) -> f64 {
    if a { p } else { 1.0 - p }
}

/// Treatment weights over periods from the person-period table `input`, as
/// the module documentation describes.
///
/// # Errors
///
/// [`Error::Input`] for a treatment or a design of another number of rows
/// than the key, a design without columns or with a value that is not
/// finite, and sample weights of another length than the number of units;
/// [`Error::Invalid`] for a design without an intercept column in the rows of
/// a model, a model whose rows lack treated or untreated units of positive
/// weight (with the period's position among the periods for a model per
/// period) and, for an absorbing treatment, an untreated row after a treated
/// one; [`Error::Separation`] for a fitted probability numerically 0 or 1 in
/// a row of a fit; [`Error::Aliased`] for a model with an aliased column, and
/// a refusal of the nuisance policy for one that does not converge.
pub(crate) fn period_weights(
    input: &PeriodInput<'_>,
    opts: &PeriodOptions,
) -> Result<PeriodWeights> {
    let key = input.key;
    let n = key.len();
    crate::shared::check_len("treatment", input.treatment.len(), n)?;
    check_design("design", input.design, n)?;
    if let Some(m) = input.numerator {
        check_design("numerator", m, n)?;
    }
    let mut unit_start = Vec::new();
    let mut unit_of_row = vec![0; n];
    for (u, (_, rows)) in key.units().enumerate() {
        unit_start.push(rows.start);
        unit_of_row[rows].fill(u);
    }
    let sample_weight = case_weights("weight", input.weight, unit_start.len())?;
    let mut periods = key.period().to_vec();
    periods.sort_unstable();
    periods.dedup();
    let period_of_row: Vec<usize> = key
        .period()
        .iter()
        .map(|p| periods.partition_point(|q| q < p))
        .collect();
    let treatment = input.treatment;
    let mut in_fit = vec![true; n];
    if opts.history == TreatmentHistory::Absorbing {
        for &start in &unit_start {
            let u = unit_of_row[start];
            let mut started = false;
            for r in (start..n).take_while(|&r| unit_of_row[r] == u) {
                if started && !treatment[r] {
                    return Err(Error::invalid_at(
                        "treatment",
                        r,
                        "is untreated after a treated row of its unit; an absorbing treatment stays on",
                    ));
                }
                in_fit[r] = !started;
                started |= treatment[r];
            }
        }
    }
    let row_weight: Vec<f64> = unit_of_row.iter().map(|&u| sample_weight[u]).collect();
    let data = Fitting {
        treatment,
        in_fit: &in_fit,
        weight: &row_weight,
        periods: &periods,
        period_of_row: &period_of_row,
        form: opts.models,
        policy: opts.policy,
    };
    let denominator = fit_models(&data, input.design, Model::Propensity)?;
    let numerator = input
        .numerator
        .map(|m| fit_models(&data, m, Model::Numerator))
        .transpose()?;
    let p = &denominator.probability;
    let rows = || 0..n;
    let plain = running_products(key.unit(), rows(), |r| {
        in_fit[r].then(|| 1.0 / observed(treatment[r], p[r]))
    })
    .through;
    let stabilised = numerator.as_ref().map(|num| {
        let q = &num.probability;
        running_products(key.unit(), rows(), |r| {
            in_fit[r].then(|| observed(treatment[r], q[r]) / observed(treatment[r], p[r]))
        })
        .through
    });
    let mut weights = stabilised.clone().unwrap_or_else(|| plain.clone());
    let mut untruncated = None;
    let mut truncation = None;
    if let Some(bounds) = opts.truncation {
        let limits = quantile_limits(&weights, bounds).ok_or(Error::invalid(
            "truncation",
            "the weights have no quantiles",
        ))?;
        let (lo, hi) = (limits[0].value, limits[1].value);
        let clamped = weights.iter().map(|&w| w < lo || w > hi).collect();
        untruncated = Some(weights.clone());
        for w in &mut weights {
            *w = w.clamp(lo, hi);
        }
        truncation = Some(Truncation { limits, clamped });
    }
    Ok(PeriodWeights {
        unit_of_row,
        unit_start,
        periods,
        period_of_row,
        treatment: treatment.to_vec(),
        in_fit,
        sample_weight,
        denominator,
        numerator,
        plain,
        stabilised,
        weights,
        untruncated,
        truncation,
        level: Level::P95,
        diagnostics: epistat_core::Diagnostics::new(epistat_core::Acceptances::none()),
        rows: None,
        spec: None,
    })
}
