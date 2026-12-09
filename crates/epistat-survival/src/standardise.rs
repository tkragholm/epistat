//! Standardised risks and average treatment effects by the g-formula, with
//! influence-function standard errors, as `ate` of riskRegression with
//! `estimator = "GFORMULA"`, and population-averaged predictions and
//! contrasts of a fitted model as `yates` of survival ([`yates`]).
//!
//! # The estimate
//!
//! An outcome model is fitted to the population: one Cox model
//! ([`cox`](fn@cox)) or cause-specific Cox models
//! ([`cause_specific`]). For each level $a$ of the exposure the
//! caller gives the covariates of every person with the exposure set to $a$
//! ([`ExposureLevel`]). The model gives each person a risk of the event by time $t$,
//! $F(t \mid x_i(a))$, and the standardised risk is the mean over the persons,
//!
//! $$
//! F_a(t) = \frac{\sum_{i=1}^{n} w_i F(t \mid x_i(a))}{\sum_{i=1}^{n} w_i},
//! $$
//!
//! with $w_i$ the case weight, so that it is the risk the whole population would
//! have had if everybody had the exposure $a$ \[1, 2\]. For a Cox model
//! $F = 1 - \exp(-\theta \Lambda_0(t))$, with $\theta = \exp(x^\top \hat\beta)$ and $\Lambda_0$ the
//! baseline cumulative hazard of the stratum of the person, as `predictCox`
//! of riskRegression. For cause-specific models $F$ is the absolute risk of
//! [`absrisk`](crate::absrisk) of the cause asked. A risk is `None` after the
//! last follow-up time of any stratum of the population, and where the risk of
//! a person is `None`.
//!
//! The contrasts between two levels are the risk difference $F_a - F_b$ and the
//! risk ratio $F_a / F_b$ ([`Standardised::contrast`]).
//!
//! # The standard error
//!
//! The estimate depends on the data twice: through the outcome model and
//! through the empirical distribution of the covariates over which the risks
//! are averaged. With the same persons as the population and $W = \sum_i w_i$ the sum of
//! the case weights, the influence function of $F_a(t)$ for person $i$ is
//!
//! $$
//! \operatorname{IF}_ {a,i} = \frac{1}{W} \sum_{l=1}^{n} w_l \operatorname{IF}_ i\bigl(F(t \mid x_l(a))\bigr) +
//! \frac{w_i}{W} \bigl(F(t \mid x_i(a)) - F_a(t)\bigr),
//! $$
//!
//! where the first term is the influence function of the risk of one covariate
//! row, as [`absrisk`](crate::absrisk) forms it, averaged over the rows, and the
//! second is the influence function of the mean \[2, 3\]. The standard error is
//! $\sqrt{\sum_i \operatorname{IF}_ {a,i}^2}$, and the covariance of the standardised
//! risks of two levels is $\sum_i \operatorname{IF}_ {a,i} \operatorname{IF}_ {b,i}$, so that the standard error
//! of the difference is that of $\operatorname{IF}_ a - \operatorname{IF}_ b$. The ratio has the influence
//! function $\operatorname{IF}_ a / F_b - F_a \operatorname{IF}_ b / F_b^2$, the delta method, and
//! the limits are normal, $\text{estimate} \pm z \thinspace \mathrm{se}$, as in `ate`. A p-value is that
//! of the Wald test of a difference of 0 and of a ratio of 1.
//!
//! The influence function of a risk is linear in running sums over the grid
//! of event times whose coefficients depend on the row only through its
//! risk path and covariates. The average over the rows is taken on those sums,
//! once per level, so that the influence function of the $n$ persons is formed
//! from them in a second pass without an $n$ by $n$ product. For
//! cause-specific models the cost is $O(n J p)$ for the risk paths of the
//! persons, done twice, and $O(n T J_m)$ for the weights of the baseline
//! increments, with $T$ the number of distinct times and $J_m$ the number of
//! event times of a model, plus $O(n p)$ per distinct time and level for the
//! influence; the memory is $O(J p + T J_m)$ per level and stratum, not
//! $O(n J)$. Sums over persons are formed in blocks of a fixed size and added in
//! order, so that the bits do not depend on the number of threads.
//!
//! The influence functions of the outcome models are those of
//! [`absrisk`](crate::absrisk), with case weights, entry times and, for
//! [`cox`](fn@cox), an offset, with the score residuals of the Breslow
//! likelihood and the baseline form of the fit, so that the standard errors
//! differ from riskRegression's with tied event times in the way described
//! there. The case weight of a person enters the influence function as the
//! weight of the person in the models and as the weight of the person in the
//! average.
//!
//! With an offset, the baseline of the model is that of `basehaz`, at the mean
//! offset of the fit, and the risk of each person is that of the person's own
//! offset, as in `ate` of riskRegression: the exposure changes the covariates
//! and the offset stays. The mean offset cancels from the risk, so the
//! influence function has no term for it.
//!
//! # Where this differs from riskRegression
//!
//! - The exposure is not a factor of the data frame. The caller gives the
//!   covariates under each level, either by setting columns of the design to
//!   constants ([`Counterfactual::Columns`]) or as a full design matrix
//!   ([`Counterfactual::Design`]), which allows interactions and
//!   transformations of the exposure.
//! - Only the g-formula estimator is provided, with the population of the
//!   fitted data. Inverse probability weighting is in
//!   [`weighting`](crate::weighting), and augmented inverse probability
//!   weighting of the risk with censoring is in [`aipw`](crate::aipw).
//! - With the product limit the standard error is that of the exact derivative
//!   of the estimate, not riskRegression's first-order one, unless
//!   [`InfluenceForm::Exponential`] is chosen.
//! - Case weights enter the estimate as weights of the persons averaged and
//!   the standard error takes them into account, `ate` has none.
//! - With entry times riskRegression's standard error is not the derivative of
//!   the estimate, see [`absrisk`](crate::absrisk). The one here is.
//! - Cause-specific models with `surv.type = "survival"` are standardised as
//!   `ate` does: the overall model gives the event-free survival, as in
//!   [`SurvType::Survival`].
//!
//! # References
//!
//! 1. Robins J. A new approach to causal inference in mortality studies with a
//!    sustained exposure period. Math Model 1986;7(9-12):1393-512.
//!    doi:10.1016/0270-0255(86)90088-6
//! 2. Ozenne BMH, Scheike TH, Staerk L, Gerds TA. On the estimation of average
//!    treatment effects with right-censored time to event outcome and competing
//!    risks. Biom J 2020;62(3):751-63. doi:10.1002/bimj.201800298
//! 3. Sjolander A, Dahlqwist E. stdReg: an R package for estimating
//!    standardized effects. J Stat Softw 2021;99(6):1-20.
//!    doi:10.18637/jss.v099.i06

use std::ops::Range;

use epistat_core::{
    Covariance, FitError, Horizon, InputError, Intervention, Level, StandardErrors, Table,
};

use epistat_linalg::MatRef;
use epistat_stats::dist::normal;

use crate::absrisk::{CscOptions, EventFree, SurvType, overall_data};
use crate::bind::{self, Kept};
use crate::check::{check_lengths, refuse_non_finite};
use crate::covariance;
use crate::cox::{Cox, CoxModelFit};
use crate::error::{Error, Result};
use crate::par;
use crate::surv::SurvData;
use crate::timefix::TimeFix;

pub mod area;
pub mod attributable;
mod cox;
mod csc;
pub mod yates;

pub use crate::absrisk::InfluenceForm;
use crate::absrisk::influence::{Baselines, Influence, ModelInput};
pub use area::StandardisedRmst;

pub(crate) mod engine;
pub(crate) use engine::*;

/// The covariates of one model with the exposure set to one level.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub enum Counterfactual<'a> {
    /// The design the model was fitted on, with these columns set to these
    /// values for every row.
    Columns(&'a [(usize, f64)]),
    /// A design matrix with one row per row of the data and the columns of the
    /// model.
    Design(MatRef<'a, f64>),
}

/// One level of the exposure: the covariates of every model under it.
#[derive(Debug, Clone)]
pub struct ExposureLevel<'a> {
    /// One entry per model, in the order of the models.
    pub designs: Vec<Counterfactual<'a>>,
}

impl<'a> ExposureLevel<'a> {
    /// A level for a single model.
    #[must_use]
    pub fn single(design: Counterfactual<'a>) -> Self {
        Self {
            designs: vec![design],
        }
    }
}

impl Default for StandardiseOptions {
    fn default() -> Self {
        Self {
            se: StandardErrors::None,
            level: Level::default(),
            product_limit: EventFree::ProductLimit,
            influence: InfluenceForm::Exact,
        }
    }
}

/// The standardised risks of every level at every time.
///
/// The tables hold `n_levels` rows of `n_times` values, stored by level. A
/// value is `None` where it is not defined.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Standardised {
    pub(crate) n_levels: usize,
    pub(crate) n_times: usize,
    pub(crate) n_rows: usize,
    pub(crate) n_used: usize,
    pub(crate) risk: Vec<Option<f64>>,
    pub(crate) se: Option<Vec<Option<f64>>>,
    pub(crate) lower: Option<Vec<Option<f64>>>,
    pub(crate) upper: Option<Vec<Option<f64>>>,
    pub(crate) covariance: Option<Vec<Covariance>>,
    pub(crate) level: Level,
}

impl Standardised {
    /// The number of levels.
    #[must_use]
    pub const fn n_levels(&self) -> usize {
        self.n_levels
    }

    /// The number of times.
    #[must_use]
    pub const fn n_times(&self) -> usize {
        self.n_times
    }

    /// The rows of the data.
    #[must_use]
    pub const fn n_rows(&self) -> usize {
        self.n_rows
    }

    /// The rows of positive weight, the population.
    #[must_use]
    pub const fn n_used(&self) -> usize {
        self.n_used
    }

    /// The standardised risk.
    #[must_use]
    pub fn risk(&self) -> &[Option<f64>] {
        &self.risk
    }

    /// The standard error, with `se`.
    #[must_use]
    pub fn se(&self) -> Option<&[Option<f64>]> {
        self.se.as_deref()
    }

    /// The lower normal limit, with `se`.
    #[must_use]
    pub fn lower(&self) -> Option<&[Option<f64>]> {
        self.lower.as_deref()
    }

    /// The upper normal limit, with `se`.
    #[must_use]
    pub fn upper(&self) -> Option<&[Option<f64>]> {
        self.upper.as_deref()
    }

    /// The covariance of the standardised risks of the levels at each time,
    /// `n_times` matrices of `n_levels` by `n_levels`, with `se`.
    #[must_use]
    pub fn covariance(&self) -> Option<&[Covariance]> {
        self.covariance.as_deref()
    }

    /// The confidence level of the limits.
    #[must_use]
    pub const fn level(&self) -> Level {
        self.level
    }
}

/// The risk difference and the risk ratio of two levels at every time.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct StandardiseContrast {
    pub(crate) difference: Vec<Option<f64>>,
    pub(crate) ratio: Vec<Option<f64>>,
    pub(crate) difference_inference: Option<Inference>,
    pub(crate) ratio_inference: Option<Inference>,
}

impl StandardiseContrast {
    /// The risk of the first level minus that of the second.
    #[must_use]
    pub fn difference(&self) -> &[Option<f64>] {
        &self.difference
    }

    /// The risk of the first level over that of the second, `None` where the
    /// second is 0.
    #[must_use]
    pub fn ratio(&self) -> &[Option<f64>] {
        &self.ratio
    }

    /// Standard errors, limits and p-values, with `se`.
    #[must_use]
    pub const fn difference_inference(&self) -> Option<&Inference> {
        self.difference_inference.as_ref()
    }

    /// As `difference_inference` for the ratio, tested against 1.
    #[must_use]
    pub const fn ratio_inference(&self) -> Option<&Inference> {
        self.ratio_inference.as_ref()
    }
}

/// The standard error, limits and p-value of a contrast at every time.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Inference {
    pub(crate) se: Vec<Option<f64>>,
    pub(crate) lower: Vec<Option<f64>>,
    pub(crate) upper: Vec<Option<f64>>,
    pub(crate) p_value: Vec<Option<f64>>,
}

impl Inference {
    /// The standard error.
    #[must_use]
    pub fn se(&self) -> &[Option<f64>] {
        &self.se
    }

    /// The lower normal limit.
    #[must_use]
    pub fn lower(&self) -> &[Option<f64>] {
        &self.lower
    }

    /// The upper normal limit.
    #[must_use]
    pub fn upper(&self) -> &[Option<f64>] {
        &self.upper
    }

    /// The two-sided p-value of the Wald test of no effect.
    #[must_use]
    pub fn p_value(&self) -> &[Option<f64>] {
        &self.p_value
    }
}

impl Standardised {
    /// Refuse a result whose tables do not have the sizes `n_levels` and
    /// `n_times` give them.
    fn check_layout(&self) -> Result<()> {
        let expected = self.n_levels.checked_mul(self.n_times).ok_or_else(|| {
            Error::mismatch("n_levels times n_times is more than a table can hold")
        })?;
        if self.risk.len() != expected {
            return Err(InputError::Length {
                what: "risk",
                expected,
                found: self.risk.len(),
            }
            .into());
        }
        if let Some(cov) = &self.covariance
            && cov.len() != self.n_times
        {
            return Err(InputError::Length {
                what: "covariance",
                expected: self.n_times,
                found: cov.len(),
            }
            .into());
        }
        Ok(())
    }

    /// The Wald test that the standardised risks of the levels are equal at time
    /// `k`, with the covariance of the risks of the levels from the influence
    /// function, as the tests of [`yates`]. The global test is of all levels, the
    /// others one per pair or per level against the mean.
    ///
    /// # Errors
    ///
    /// An input error without `se`, for a time that does not exist or
    /// where a risk is not defined, for fewer than two levels, and when `risk`
    /// or `covariance` is not of the size `n_levels` and `n_times` give.
    pub fn tests(&self, k: usize, kind: yates::YatesTest) -> Result<Vec<yates::WaldTest>> {
        let Some(cov) = &self.covariance else {
            return Err(Error::fit("tests: the result has no standard errors"));
        };
        if k >= self.n_times {
            return Err(Error::out_of_range(format!(
                "time {k} is outside the times"
            )));
        }
        self.check_layout()?;
        let l = self.n_levels;
        let estimate: Option<Vec<f64>> = (0..l).map(|a| self.risk[a * self.n_times + k]).collect();
        let block: Option<Vec<f64>> = cov[k].as_slice().iter().copied().collect();
        match (estimate, block) {
            (Some(e), Some(b)) => yates::wald_tests(&e, &b, kind),
            _ => Err(Error::fit(format!("time {k}: a risk is not defined"))),
        }
    }

    /// The risk difference and the risk ratio of level `first` against level
    /// `second`, as `diffRisk` and `ratioRisk` of `ate`.
    ///
    /// # Errors
    ///
    /// An input error for a level that does not exist, and when `risk` or
    /// `covariance` is not of the size `n_levels` and `n_times` give.
    pub fn contrast(&self, first: usize, second: usize) -> Result<StandardiseContrast> {
        let l = self.n_levels;
        if first >= l || second >= l {
            return Err(Error::out_of_range(format!(
                "levels: {first} and {second} must be below {l}"
            )));
        }
        self.check_layout()?;
        let t = self.n_times;
        let at = |level: usize, k: usize| self.risk[level * t + k];
        let mut difference = Vec::with_capacity(t);
        let mut ratio = Vec::with_capacity(t);
        for k in 0..t {
            if let (Some(a), Some(b)) = (at(first, k), at(second, k)) {
                difference.push(Some(a - b));
                ratio.push((b != 0.0).then(|| a / b));
            } else {
                difference.push(None);
                ratio.push(None);
            }
        }
        let (difference_inference, ratio_inference) = match &self.covariance {
            Some(cov) => {
                let z = normal::quantile(self.level.upper_probability());
                let mut d_se = Vec::with_capacity(t);
                let mut r_se = Vec::with_capacity(t);
                for (k, block) in cov.iter().enumerate().take(t) {
                    let c = |a: usize, b: usize| block.get(a, b);
                    let (Some(va), Some(vb), Some(vab)) =
                        (c(first, first), c(second, second), c(first, second))
                    else {
                        d_se.push(None);
                        r_se.push(None);
                        continue;
                    };
                    d_se.push(Some((va - 2.0 * vab + vb).max(0.0).sqrt()));
                    r_se.push(match (at(first, k), at(second, k)) {
                        (Some(fa), Some(fb)) if fb != 0.0 => {
                            let v = va / (fb * fb) - 2.0 * fa * vab / (fb * fb * fb)
                                + fa * fa * vb / (fb * fb * fb * fb);
                            Some(v.max(0.0).sqrt())
                        }
                        _ => None,
                    });
                }
                (
                    Some(inference(&difference, &d_se, 0.0, z)),
                    Some(inference(&ratio, &r_se, 1.0, z)),
                )
            }
            None => (None, None),
        };
        Ok(StandardiseContrast {
            difference,
            ratio,
            difference_inference,
            ratio_inference,
        })
    }
}

fn inference(estimate: &[Option<f64>], se: &[Option<f64>], null: f64, z: f64) -> Inference {
    let mut lower = Vec::with_capacity(estimate.len());
    let mut upper = Vec::with_capacity(estimate.len());
    let mut p_value = Vec::with_capacity(estimate.len());
    for (e, s) in estimate.iter().zip(se) {
        if let (Some(e), Some(s)) = (e, s) {
            lower.push(Some(e - z * s));
            upper.push(Some(e + z * s));
            p_value.push((*s > 0.0).then(|| normal::two_sided_p((e - null) / s)));
        } else {
            lower.push(None);
            upper.push(None);
            p_value.push(None);
        }
    }
    Inference {
        se: se.to_vec(),
        lower,
        upper,
        p_value,
    }
}

epistat_core::spec! {
    /// The standardised risks of the event by the g-formula from one Cox
    /// model fitted to a table, `ate` of riskRegression with
    /// `estimator = "GFORMULA"`: the model, one [`Intervention`] per level
    /// of the exposure, and the horizons.
    ///
    /// [`fit`](Self::fit) fits the model to the table, applies each
    /// intervention to the rows the model used, rebuilds the design from
    /// them with the model's coding, and standardises as [`cox`](fn@cox)
    /// does, with the influence-function standard errors. For the point
    /// estimate alone of any model that predicts,
    /// `epistat_inference::standardise` averages the predictions of a
    /// fitted model under an intervention; for a Cox model fitted to a table
    /// with [`Prediction::Risk`](epistat_core::Prediction::Risk) it gives the
    /// same risks up to the order of the sums.
    #[derive(Clone, Debug, PartialEq)]
    pub struct Standardise {
        required {
            /// The Cox model of the outcome, by column name.
            model / get_model: Cox, r "object";
            /// The exposure levels compared, one intervention each.
            interventions / get_interventions: Vec<Intervention> as list, r "treatment";
            /// The horizons of the risks, ascending, in the data's unit or
            /// in a unit of their own when the outcome has one.
            horizons / get_horizons: Vec<Horizon> as list, r "times";
        }
        optional {
            /// Whether to give standard errors and limits.
            se / get_se: StandardErrors = StandardErrors::Compute, r "se";
            /// The confidence level of the limits.
            level / get_level: Level = Level::P95, r "level";
        }
    }
}

impl Standardise {
    /// The standardised risks of `data` under each intervention at each
    /// horizon. See the [module documentation](self) for the estimate and
    /// the standard error.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] with the standardised risks, computed from the
    /// refused Cox fit, when the model's policy refuses that fit.
    /// [`FitError::Failed`] with the errors of the model's fit,
    /// of [`Intervention::apply`], of rebuilding the design from an
    /// intervened table, as for a level the model did not see, a horizon in
    /// a unit when the outcome has none, and the errors of [`cox`](fn@cox).
    pub fn fit(
        &self,
        data: &Table<'_>,
    ) -> core::result::Result<Standardised, FitError<Standardised, Error>> {
        let model = self.get_model();
        let (fit, refusal) = match model.fit(data) {
            Ok(fit) => (fit, None),
            Err(FitError::Refused(refused)) => {
                let (fit, refusal) = refused.into_parts();
                (fit, Some(refusal))
            }
            Err(FitError::Failed(error)) => return Err(FitError::Failed(error)),
        };
        let roles = model.roles();
        let kept = Kept::rows(data, &roles.columns(), *model.get_missing(), None)?;
        let table = kept.table(data);
        let bound = bind::bind(&roles, table, None)?;
        let design = bound
            .design()
            .ok_or_else(|| Error::internal("a Cox specification has terms"))?;
        let surv = bound.data()?;
        let coding = design.coding();
        let counterfactual = self
            .get_interventions()
            .iter()
            .map(|intervention| {
                let intervened = intervention.apply(table).map_err(Error::from)?;
                coding.apply(&intervened).map_err(Error::from)
            })
            .collect::<Result<Vec<_>>>()?;
        let levels: Vec<ExposureLevel<'_>> = counterfactual
            .iter()
            .map(|x| ExposureLevel::single(Counterfactual::Design(x.as_ref())))
            .collect();
        let times = self
            .get_horizons()
            .iter()
            .map(|&h| crate::check::horizon_time(h, bound.unit()))
            .collect::<Result<Vec<f64>>>()?;
        let opts = StandardiseOptions {
            se: *self.get_se(),
            level: *self.get_level(),
            ..StandardiseOptions::default()
        };
        let standardised = cox(&surv, design.x(), &fit, model, &levels, &times, &opts)?;
        match refusal {
            Some(refusal) => Err(FitError::refused(standardised, refusal)),
            None => Ok(standardised),
        }
    }
}

/// Check that each fit is the Cox fit of its model: of its design, on the
/// data as given or as the model reads it, for the model's cause and ties.
fn check_models(data: &SurvData<'_>, models: &[ModelInput<'_>]) -> Result<()> {
    for (k, m) in models.iter().enumerate() {
        m.fit.check_slot(
            &[data, &m.data],
            m.x,
            m.options.get_cause().copied(),
            *m.options.get_ties(),
            &format!("fits[{k}]"),
        )?;
    }
    Ok(())
}

/// The rows of a level for one model.
pub(crate) enum Source<'a> {
    Design(MatRef<'a, f64>),
    Over(Vec<Option<f64>>),
}

pub(crate) struct LevelRows<'a> {
    models: Vec<Source<'a>>,
}

impl LevelRows<'_> {
    /// The covariates of `row` for model `m`.
    pub(crate) fn fill(&self, m: usize, x: MatRef<'_, f64>, row: usize, out: &mut [f64]) {
        match &self.models[m] {
            Source::Design(d) => {
                for (a, o) in out.iter_mut().enumerate() {
                    *o = d[(row, a)];
                }
            }
            Source::Over(over) => {
                for (a, o) in out.iter_mut().enumerate() {
                    *o = over[a].unwrap_or_else(|| x[(row, a)]);
                }
            }
        }
    }
}

fn prepare<'a>(
    levels: &'a [ExposureLevel<'_>],
    models: &[ModelInput<'_>],
    rows: &[usize],
) -> Result<Vec<LevelRows<'a>>> {
    if levels.is_empty() {
        return Err(InputError::Empty { what: "levels" }.into());
    }
    let mut out = Vec::with_capacity(levels.len());
    for (l, level) in levels.iter().enumerate() {
        check_lengths(&[
            ("models", models.len()),
            ("level designs", level.designs.len()),
        ])?;
        let mut sources = Vec::with_capacity(models.len());
        for (m, (model, cf)) in models.iter().zip(&level.designs).enumerate() {
            let p = model.x.ncols();
            match cf {
                Counterfactual::Columns(set) => {
                    let mut over = vec![None; p];
                    for &(col, value) in *set {
                        if col >= p {
                            return Err(Error::out_of_range(format!(
                                "level {l}, model {m}: column {col} is outside the {p} columns"
                            )));
                        }
                        if !value.is_finite() {
                            return Err(Error::value(format!(
                                "level {l}, model {m}: a value is not finite"
                            )));
                        }
                        over[col] = Some(value);
                    }
                    sources.push(Source::Over(over));
                }
                Counterfactual::Design(d) => {
                    check_lengths(&[("data", model.x.nrows()), ("level designs", d.nrows())])?;
                    if d.ncols() != p {
                        return Err(Error::mismatch(format!(
                            "level {l}, model {m}: the design is {} by {}, the model's is {} by {p}",
                            d.nrows(),
                            d.ncols(),
                            model.x.nrows()
                        )));
                    }
                    for &i in rows {
                        for a in 0..p {
                            if !d[(i, a)].is_finite() {
                                return Err(InputError::NotFinite {
                                    what: "level designs",
                                    row: i,
                                    column: Some(a),
                                }
                                .into());
                            }
                        }
                    }
                    sources.push(Source::Design(*d));
                }
            }
        }
        out.push(LevelRows { models: sources });
    }
    Ok(out)
}

/// The persons, their strata and normalised weights, the levels' rows, the
/// baselines and the influence sums that [`run`] and [`cox_rmst`] share.
struct Setup<'a> {
    rows: Vec<usize>,
    stratum: Vec<usize>,
    weight: Vec<f64>,
    rows_of_levels: Vec<LevelRows<'a>>,
    base: Baselines,
    infl: Option<Influence>,
}

impl Setup<'_> {
    /// The latest time for which every stratum of the population has a
    /// baseline.
    fn max_time(base: &Baselines) -> f64 {
        base.last_time
            .iter()
            .copied()
            .filter(|t| t.is_finite())
            .fold(f64::INFINITY, f64::min)
    }

    fn t_max(&self) -> f64 {
        Self::max_time(&self.base)
    }
}

fn setup<'a>(
    models: &[ModelInput<'_>],
    levels: &'a [ExposureLevel<'_>],
    times: &[f64],
    opts: &StandardiseOptions,
) -> Result<Setup<'a>> {
    refuse_non_finite(times, "times")?;
    let data = &models[0].data;
    for (m, model) in models.iter().enumerate() {
        if model.x.nrows() != data.n_rows() {
            return Err(Error::mismatch(format!(
                "design {m}: {} rows for {} rows of data",
                model.x.nrows(),
                data.n_rows()
            )));
        }
    }
    let rows: Vec<usize> = data.used_rows().map(|i| i as usize).collect();
    if rows.is_empty() {
        return Err(Error::no_information("data: no row has positive weight"));
    }
    let stratum: Vec<usize> = rows
        .iter()
        .map(|&i| data.stratum().map_or(0, |c| c[i] as usize))
        .collect();
    let raw: Vec<f64> = rows
        .iter()
        .map(|&i| data.weight().map_or(1.0, |w| w[i]))
        .collect();
    let total: f64 = raw.iter().sum();
    let weight: Vec<f64> = raw.iter().map(|w| w / total).collect();
    let rows_of_levels = prepare(levels, models, &rows)?;
    let base = Baselines::new(models)?;
    let infl = if opts.se.computed() {
        Some(Influence::new(models, &base)?)
    } else {
        None
    };
    Ok(Setup {
        rows,
        stratum,
        weight,
        rows_of_levels,
        base,
        infl,
    })
}

fn run(
    models: &[ModelInput<'_>],
    cause_model: Option<(usize, &[usize])>,
    levels: &[ExposureLevel<'_>],
    times: &[f64],
    opts: &StandardiseOptions,
) -> Result<Standardised> {
    let Setup {
        rows,
        stratum,
        weight,
        rows_of_levels,
        base,
        infl,
    } = setup(models, levels, times, opts)?;
    let t_max = Setup::max_time(&base);
    let counts: Vec<Option<usize>> = times
        .iter()
        .map(|&t| (t <= t_max).then(|| base.grid.partition_point(|&g| g <= t)))
        .collect();
    let mut needed: Vec<usize> = counts
        .iter()
        .flatten()
        .copied()
        .filter(|&c| c > 0)
        .collect();
    needed.sort_unstable();
    needed.dedup();
    let evaluated = match cause_model {
        None => cox::CoxEval {
            model: &models[0],
            base: &base,
            rows: &rows,
            stratum: &stratum,
            weight: &weight,
        }
        .evaluate(&rows_of_levels, infl.as_ref(), &needed, None)?,
        Some((k, survival)) => csc::Csc {
            models,
            base: &base,
            cause_model: k,
            survival,
            product_limit: opts.product_limit == EventFree::ProductLimit,
            form: opts.influence,
            rows: &rows,
            stratum: &stratum,
            weight: &weight,
        }
        .evaluate(&rows_of_levels, infl.as_ref(), &needed)?,
    };
    let n_levels = levels.len();
    let n_times = times.len();
    let n_needed = needed.len();
    let mut risk = vec![None; n_levels * n_times];
    let mut std_err = infl.as_ref().map(|_| vec![None; n_levels * n_times]);
    let mut covariance = infl
        .as_ref()
        .map(|_| vec![None; n_times * n_levels * n_levels]);
    for (k, c) in counts.iter().enumerate() {
        let Some(c) = *c else {
            continue;
        };
        if c == 0 {
            for l in 0..n_levels {
                risk[l * n_times + k] = Some(0.0);
                if let Some(se) = std_err.as_mut() {
                    se[l * n_times + k] = Some(0.0);
                }
            }
            if let Some(cov) = covariance.as_mut() {
                for v in &mut cov[k * n_levels * n_levels..(k + 1) * n_levels * n_levels] {
                    *v = Some(0.0);
                }
            }
            continue;
        }
        let u = needed
            .binary_search(&c)
            .map_err(|_| Error::internal("count"))?;
        for l in 0..n_levels {
            risk[l * n_times + k] = evaluated.risk[l * n_needed + u];
        }
        if let (Some(cov), Some(gram)) = (covariance.as_mut(), evaluated.gram.as_ref()) {
            for a in 0..n_levels {
                for b in 0..n_levels {
                    if evaluated.std_ok[a * n_needed + u] && evaluated.std_ok[b * n_needed + u] {
                        cov[k * n_levels * n_levels + a * n_levels + b] =
                            Some(gram[u * n_levels * n_levels + a * n_levels + b]);
                    }
                }
            }
            if let Some(se) = std_err.as_mut() {
                for l in 0..n_levels {
                    se[l * n_times + k] =
                        cov[k * n_levels * n_levels + l * n_levels + l].map(f64::sqrt);
                }
            }
        }
    }
    let (lower, upper) = match &std_err {
        Some(se) => {
            let z = normal::quantile(opts.level.upper_probability());
            let lo = risk
                .iter()
                .zip(se)
                .map(|(r, s)| r.zip(*s).map(|(r, s)| r - z * s))
                .collect();
            let up = risk
                .iter()
                .zip(se)
                .map(|(r, s)| r.zip(*s).map(|(r, s)| r + z * s))
                .collect();
            (Some(lo), Some(up))
        }
        None => (None, None),
    };
    Ok(Standardised {
        n_levels,
        n_times,
        n_rows: models[0].data.n_rows(),
        n_used: rows.len(),
        risk,
        se: std_err,
        lower,
        upper,
        covariance: covariance
            .map(|values| covariance::option_blocks(n_times, n_levels, &values))
            .transpose()?,
        level: opts.level,
    })
}

/// The rows per block of a sum over the persons.
const BLOCK: usize = 128;
/// The blocks computed at once.
const WAVE: usize = 32;

/// Sum over the blocks of `0..n`: `make` forms the value of a block, and the
/// values are merged in the order of the blocks, so that the result does not
/// depend on the number of threads. `n` is at least 1.
pub(crate) fn ordered_reduce<T: Send>(
    n: usize,
    make: impl Fn(Range<usize>) -> Result<T> + Sync,
    merge: impl Fn(&mut T, T),
) -> Result<T> {
    par::try_ordered_reduce(n, BLOCK, WAVE, make, merge)
}
