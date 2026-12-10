//! The log-binomial model of risk ratios, with the maximum on the boundary of
//! the parameter space handled, as `glm(family = binomial(link = "log"))` at
//! an interior maximum and `logbin::logbin(method = "ab")` on the boundary.
//!
//! # Model
//!
//! A binary or proportion response $y$ with prior weight $w$ has
//! $\log \Pr(y = 1 \mid x) = \eta = x^\top \beta + o$, so $\exp(\beta_j)$ is a
//! risk ratio. The probabilities must stay at most 1, so the parameter space is
//! $\lbrace \beta : \eta_i \le 0 \text{ for every row} \rbrace$. The log
//! likelihood
//!
//! $$
//! l(\beta) = \sum_i w_i \bigl\lbrack y_i \eta_i + (1 - y_i) \log(1 - e^{\eta_i}) \bigr\rbrack
//! $$
//!
//! is concave there, since $\log(1 - e^{\eta})$ is concave in $\eta$, and its maximum
//! can lie on the boundary, with fitted probabilities equal to 1. There R's
//! `glm` fails to find starting values or stops at its iteration limit, and
//! the usual covariance is not valid.
//!
//! # Algorithm
//!
//! The start is the Poisson fit with log link, its intercept lowered until
//! every $\eta$ is below 0, or the data's starting coefficients if they are
//! inside. From it [`Glm::fit`] with the binomial family and log link, R's
//! Fisher scoring, fits the model. If it converges without halving a step
//! in its last iteration and every fitted probability is below `1 - 1e-6`,
//! the maximum is interior: the
//! estimate and the covariance, the inverse of the expected information
//! $X^\top \operatorname{diag}(w p / (1 - p)) X$ with $p = e^{\eta}$, are those
//! of `glm`.
//!
//! Otherwise a log-barrier method finds the constrained maximum: Newton's
//! method on
//!
//! $$
//! \varphi_\mu(\beta) = l(\beta) + \mu \sum_i w_i \log(-\eta_i)
//! $$
//!
//! for $\mu = 1, 0.1, 0.01, \dots$, each from the previous maximum, with the
//! gradient $X^\top g$ and information $X^\top \operatorname{diag}(h) X$,
//!
//! $$
//! \begin{aligned}
//! g_i &= w_i \Bigl\lbrack y_i - (1 - y_i) \frac{p_i}{1 - p_i} + \frac{\mu}{\eta_i} \Bigr\rbrack \cr
//! h_i &= w_i \Bigl\lbrack (1 - y_i) \frac{p_i}{(1 - p_i)^2} + \frac{\mu}{\eta_i^2} \Bigr\rbrack
//! \end{aligned}
//! $$
//!
//! with $p_i = e^{\eta_i}$, and steps halved to stay inside. At a maximum of
//! $\varphi_\mu$ the log likelihood is within $\mu \sum_i w_i$ of the
//! constrained maximum (the duality gap of the barrier), so $\mu$ falls until
//! $\mu \sum_i w_i \le 10^{-10} (\lvert l \rvert + 1)$. From the barrier
//! maximum `glm`'s fit, by the same test, decides whether the maximum is
//! interior after all, and then gives the estimate and covariance as above.
//! Else the maximum is on the boundary: the estimate is the barrier's, the
//! number of rows with a fitted probability within `1e-6` of 1 is reported
//! as the active constraints, and the covariance is undefined, since the
//! asymptotic normal covariance does not hold with active constraints. A
//! modified Poisson fit ([`RiskRegression`](crate::RiskRegression)) or a
//! bootstrap gives a variance there.
//!
//! # References
//!
//! 1. Wacholder S. Binomial regression in GLIM: estimating risk ratios and
//!    risk differences. Am J Epidemiol. 1986;123(1):174-84.
//! 2. Marschner IC, Gillett AC. Relative risk regression: reliable and
//!    flexible methods for log-binomial models. Biostatistics.
//!    2012;13(1):179-92.
//! 3. Donoghoe MW, Marschner IC. logbin: an R package for relative risk
//!    regression using the log-binomial model. J Stat Softw. 2018;86(9):1-22.
//! 4. Boyd S, Vandenberghe L. Convex Optimization. Cambridge: Cambridge
//!    University Press; 2004. Section 11.2, the barrier method.

use epistat_core::Missing;
use epistat_core::{
    CodeOrder, Coefficients, Covariance, EffectScale, Estimator, FitError, FitPolicy, Glance,
    Level, Table, Tidy, VarianceKind, Weights,
};
use epistat_kernels::math;
use epistat_linalg::design::{Intercept, Terms};
use epistat_linalg::{weighted_gram, xtv};

use crate::bind::{self, Roles, Settle, settle};
use crate::columns::{column_slices, contiguous_copy, linear_predictor_into};
use crate::fit::constant;
use crate::maximise::{Derivatives, newton, sum_rounding};
use crate::{Error, Family, Glm, GlmData, Link};

/// The fitted probability within this of 1 at which a row's constraint is
/// active.
const ACTIVE: f64 = 1e-6;

epistat_core::spec! {
    /// A log-binomial regression, the risk ratios of a binary outcome: the
    /// outcome, weights and offset by name, the terms, and the controls of
    /// the fit.
    #[derive(Clone, Debug, PartialEq)]
    pub struct LogBinomial {
        optional {
            /// The covariates, built into the design.
            terms / get_terms: Terms as into = Terms::new(), r "formula";
            /// Whether the design has a column of ones.
            intercept / get_intercept: Intercept = Intercept::Included, r "formula";
            /// The tolerance of `glm`'s fits (`epsilon`) and of each barrier
            /// stage (the Newton decrement).
            tolerance / get_tolerance: f64 = 1e-10, r "epsilon";
            /// The most iterations of each of `glm`'s fits and Newton steps
            /// of each stage.
            max_iterations / get_max_iterations: usize = 100, r "maxit";
            /// What the fit accepts of a result it flags: non-convergence is
            /// refused unless accepted here.
            policy / get_policy: FitPolicy = FitPolicy::strict(), r _;
            /// The level of every interval the fit reports.
            level / get_level: Level = Level::P95, r "level";
            /// What a null in a column a role or term reads does: refused by
            /// default, or with [`Missing::DropRows`] its row left out and
            /// counted in the fit's diagnostics.
            missing / get_missing: Missing = Missing::Error, r "na.action";
        }
        maybe {
            /// The column of the outcome, a bool or proportions.
            outcome / get_outcome: String as into, r "formula";
            /// The column of the prior weights, the numbers of trials.
            weights / get_weights: Weights as into, r "weights";
            /// The column added to the linear predictor.
            offset / get_offset: String as into, r "offset";
        }
    }
}

impl Default for LogBinomial {
    fn default() -> Self {
        Self::new()
    }
}

impl LogBinomial {
    /// Fits the model to `data`, the outcome, weights and offset read from
    /// the columns the specification names and the design built from its
    /// terms.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] with the fit when it did not converge and the
    /// policy does not accept it; [`FitError::Failed`] with the errors of
    /// reading the roles and building the design, as in
    /// [`Glm::fit`](crate::Glm::fit), and of [`fit_data`](Self::fit_data).
    pub fn fit(&self, data: &Table<'_>) -> Result<LogBinomialFit, FitError<LogBinomialFit, Error>> {
        self.fit_counted(data, None)
    }

    fn fit_counted(
        &self,
        data: &Table<'_>,
        counts: Option<&[u32]>,
    ) -> Result<LogBinomialFit, FitError<LogBinomialFit, Error>> {
        let roles = Roles {
            outcome: self.outcome.as_deref(),
            weights: self.weights.as_ref(),
            offset: self.offset.as_deref(),
            exposure: None,
            cluster: None,
            cluster_order: CodeOrder::Natural,
            terms: &self.terms,
            intercept: self.intercept,
        };
        let kept = bind::Kept::rows(data, &roles.columns(), self.missing, counts)?;
        let bound = bind::bind(&roles, kept.table(data), kept.counts(counts))?;
        let names = bound.names();
        bind::finish(
            self.fit_data(&bind::view(&bound, &names, None)?),
            |mut fit| {
                kept.record(&mut fit.diagnostics);
                Ok(fit)
            },
        )
    }

    /// Fits the model to the response of `data` on its design, the engine
    /// of [`fit`](Self::fit); the specification's roles and terms are not
    /// read. The prior weights are numbers of trials, and starting
    /// coefficients are used when they are inside the parameter space.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] with the fit when it did not converge and the
    /// policy does not accept it. [`FitError::Failed`] with
    /// [`Error::Input`] for a tolerance or iteration limit out of range,
    /// [`Error::Unsupported`] for weights that are not prior weights,
    /// [`Error::Response`] for a response outside $[0, 1]$,
    /// [`Error::Undefined`] for a response that is 0 on every row or 1 on
    /// every row, [`Error::NoValidStart`] without starting coefficients
    /// inside the space and without a constant column to lower, and
    /// [`Error::Singular`] for a design whose information is singular.
    pub fn fit_data(
        &self,
        data: &GlmData<'_>,
    ) -> Result<LogBinomialFit, FitError<LogBinomialFit, Error>> {
        let mut fit = self.fit_unchecked(data)?;
        fit.level = self.level;
        fit.settle(self.policy)
    }
}

impl Estimator for LogBinomial {
    type Fit = LogBinomialFit;
    type Error = Error;

    fn fit(&self, data: &Table<'_>) -> Result<LogBinomialFit, FitError<LogBinomialFit, Error>> {
        Self::fit(self, data)
    }

    fn fit_resampled(
        &self,
        data: &Table<'_>,
        counts: &[u32],
    ) -> Result<LogBinomialFit, FitError<LogBinomialFit, Error>> {
        self.fit_counted(data, Some(counts))
    }
}

settle!(LogBinomialFit);

/// A fitted log-binomial model.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct LogBinomialFit {
    /// The coefficients, log risk ratios.
    pub(crate) coefficients: Vec<f64>,
    /// The log likelihood at the estimate.
    pub(crate) log_likelihood: f64,
    /// The inverse expected information at an interior maximum; every entry
    /// undefined on the boundary.
    pub(crate) covariance: Covariance,
    /// The fitted probabilities.
    pub(crate) fitted: Vec<f64>,
    /// The largest fitted probability.
    pub(crate) max_fitted: f64,
    /// The rows whose fitted probability is within `1e-6` of 1.
    pub(crate) n_active_constraints: usize,
    /// Whether the maximum is on the boundary of the parameter space.
    pub(crate) on_boundary: bool,
    /// The iterations of `glm`'s fit when it is interior from the start,
    /// else the Newton steps of the barrier stages.
    pub(crate) iterations: usize,
    /// Whether `glm`'s fit from the start, or else every barrier stage,
    /// converged.
    pub(crate) converged: bool,
    names: Vec<String>,
    n_used: usize,
    /// How the fit was reached and what it accepts.
    pub(crate) diagnostics: epistat_core::Diagnostics,
    pub(crate) level: Level,
}

impl LogBinomialFit {
    /// The log likelihood at the estimate.
    #[must_use]
    pub const fn log_likelihood(&self) -> f64 {
        self.log_likelihood
    }

    /// The coefficients, log risk ratios.
    #[must_use]
    pub fn estimates(&self) -> &[f64] {
        &self.coefficients
    }

    /// The inverse expected information at an interior maximum; every entry
    /// undefined on the boundary.
    #[must_use]
    pub const fn covariance(&self) -> &Covariance {
        &self.covariance
    }

    /// The fitted probabilities.
    #[must_use]
    pub fn fitted(&self) -> &[f64] {
        &self.fitted
    }

    /// The largest fitted probability.
    #[must_use]
    pub const fn max_fitted(&self) -> f64 {
        self.max_fitted
    }

    /// The rows whose fitted probability is within `1e-6` of 1.
    #[must_use]
    pub const fn n_active_constraints(&self) -> usize {
        self.n_active_constraints
    }

    /// Whether the maximum is on the boundary of the parameter space.
    #[must_use]
    pub const fn on_boundary(&self) -> bool {
        self.on_boundary
    }

    /// The iterations of `glm`'s fit when it is interior from the start,
    /// else the Newton steps of the barrier stages.
    #[must_use]
    pub const fn iterations(&self) -> usize {
        self.iterations
    }

    /// Whether `glm`'s fit from the start, or else every barrier stage,
    /// converged.
    #[must_use]
    pub const fn converged(&self) -> bool {
        self.converged
    }
}

/// The estimate, covariance, fitted probabilities and iterations of `glm`'s
/// fit at an interior maximum.
type Interior = (Vec<f64>, Covariance, Vec<f64>, usize);

/// The barrier problem of one stage.
struct Barrier<'a> {
    x: epistat_linalg::MatRef<'a, f64>,
    columns: Vec<&'a [f64]>,
    y: &'a [f64],
    w: Vec<f64>,
    offset: Option<&'a [f64]>,
    mu: f64,
}

impl Barrier<'_> {
    fn eta(&self, beta: &[f64]) -> Option<Vec<f64>> {
        let mut eta = vec![0.0; self.y.len()];
        linear_predictor_into(&self.columns, beta, self.offset, &mut eta);
        (0..eta.len())
            .all(|i| self.w[i] == 0.0 || eta[i] < 0.0)
            .then_some(eta)
    }

    fn log_likelihood(&self, eta: &[f64]) -> f64 {
        let mut total = 0.0;
        for i in 0..eta.len() {
            if self.w[i] > 0.0 {
                total += self.w[i] * row_log_likelihood(self.y[i], eta[i]);
            }
        }
        total
    }

    fn value(&self, beta: &[f64]) -> Option<f64> {
        self.value_at(&self.eta(beta)?).map(|(v, _)| v)
    }

    /// $\varphi_\mu$ at the linear predictors `eta`, with a bound on its
    /// rounding. The terms of the log likelihood are negative, so their
    /// absolute values add to $\lvert l \rvert$.
    fn value_at(&self, eta: &[f64]) -> Option<(f64, f64)> {
        let mut barrier = 0.0;
        let mut size = 0.0;
        let mut terms = 0;
        for i in 0..eta.len() {
            if self.w[i] > 0.0 {
                let term = self.w[i] * math::ln(-eta[i]);
                barrier += term;
                size += term.abs();
                terms += 2;
            }
        }
        let l = self.log_likelihood(eta);
        let v = l + self.mu * barrier;
        v.is_finite()
            .then(|| (v, sum_rounding(terms, l.abs() + self.mu * size)))
    }

    fn derivatives(&self, beta: &[f64]) -> Option<Derivatives> {
        let eta = self.eta(beta)?;
        let (value, rounding) = self.value_at(&eta)?;
        let n = eta.len();
        let (mut g, mut h) = (vec![0.0; n], vec![0.0; n]);
        for i in 0..n {
            let w = self.w[i];
            if w == 0.0 {
                continue;
            }
            let (y, e) = (self.y[i], eta[i]);
            // p / (1 - p) = 1 / expm1(-η).
            let odds = 1.0 / math::exp_m1(-e);
            g[i] = w * (y - (1.0 - y) * odds + self.mu / e);
            h[i] = w * ((1.0 - y) * odds * (1.0 + odds) + self.mu / (e * e));
        }
        let p = self.x.ncols();
        let gradient = xtv(self.x, &g);
        let information = weighted_gram(self.x, &h).ok()?;
        Some(Derivatives {
            value,
            rounding,
            gradient: (0..p).map(|j| gradient[(j, 0)]).collect(),
            information: (0..p * p).map(|e| information[(e / p, e % p)]).collect(),
        })
    }
}

/// The fit at an interior maximum.
fn interior_fit(
    barrier: &Barrier<'_>,
    (coefficients, covariance, fitted, iterations): Interior,
    converged: bool,
    names: Vec<String>,
    n_used: usize,
) -> Result<LogBinomialFit, Error> {
    let eta = barrier.eta(&coefficients).ok_or(Error::StepHalving)?;
    Ok(LogBinomialFit {
        log_likelihood: barrier.log_likelihood(&eta),
        max_fitted: fitted.iter().copied().fold(0.0, f64::max),
        coefficients,
        covariance,
        fitted,
        n_active_constraints: 0,
        on_boundary: false,
        iterations,
        converged,
        names,
        n_used,
        diagnostics: crate::fitted::iterative(converged, iterations),
        level: Level::P95,
    })
}

/// $y \eta + (1 - y) \log(1 - e^{\eta})$, the second term only where $y \lt 1$.
fn row_log_likelihood(y: f64, eta: f64) -> f64 {
    let mut term = y * eta;
    if y < 1.0 {
        term += (1.0 - y) * math::ln(-math::exp_m1(eta));
    }
    term
}

impl LogBinomial {
    /// Fits the model to the binary or proportion response of `data`, with
    /// its prior weights as numbers of trials, its offset and, when they are
    /// inside the parameter space, its starting coefficients.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a tolerance or iteration limit out of range,
    /// [`Error::Unsupported`] for weights that are not prior weights,
    /// [`Error::Response`] for a response outside `[0, 1]`,
    /// [`Error::Undefined`] for a response that is 0 on every row or 1 on
    /// every row, [`Error::NoValidStart`] without starting coefficients inside
    /// the space and without a constant column to lower, and
    /// [`Error::Singular`] for a design whose information is singular.
    fn fit_unchecked(&self, data: &GlmData<'_>) -> Result<LogBinomialFit, Error> {
        crate::error::tolerance("tolerance", self.tolerance)?;
        crate::error::iterations("max_iterations", self.max_iterations)?;
        data.prior_weights_only("frequency or sampling weights for a log-binomial fit")?;
        let (x, y) = (data.x(), data.y());
        let (n, p) = (x.nrows(), x.ncols());
        if let Some((row, &value)) = y
            .iter()
            .enumerate()
            .find(|&(_, &v)| !(0.0..=1.0).contains(&v))
        {
            return Err(Error::Response { row, value });
        }
        let w: Vec<f64> = data.weights().map_or_else(|| vec![1.0; n], <[f64]>::to_vec);
        let total: f64 = w.iter().sum();
        let events: f64 = (0..n).map(|i| w[i] * y[i]).sum();
        if !(events > 0.0 && events < total) {
            return Err(Error::Undefined(
                "a log-binomial model of a response that does not vary",
            ));
        }
        let copy = contiguous_copy(x);
        let mut barrier = Barrier {
            x,
            columns: column_slices(x, &copy),
            y,
            w,
            offset: data.offset(),
            mu: 1.0,
        };
        let start = self.start(data, &barrier)?;
        let names = crate::tidy::names_of(data.names(), p);
        let n_used = (0..n).filter(|&i| barrier.w[i] > 0.0).count();
        if let Some(interior) = self.glm_interior(data, &start)? {
            return interior_fit(&barrier, interior, true, names, n_used);
        }
        let mut beta = start;
        let mut iterations = 0;
        let mut converged = true;
        loop {
            let max = newton(
                |b| barrier.value(b),
                |b| barrier.derivatives(b),
                beta,
                self.tolerance,
                self.max_iterations,
            )?;
            iterations += max.iterations;
            converged &= max.converged;
            beta = max.parameters;
            let eta = barrier.eta(&beta).ok_or(Error::StepHalving)?;
            let l = barrier.log_likelihood(&eta);
            if barrier.mu * total <= 1e-10 * (l.abs() + 1.0) {
                break;
            }
            barrier.mu /= 10.0;
        }
        if let Some((coefficients, covariance, fitted, _)) = self.glm_interior(data, &beta)? {
            let interior = (coefficients, covariance, fitted, iterations);
            return interior_fit(&barrier, interior, converged, names, n_used);
        }
        let eta = barrier.eta(&beta).ok_or(Error::StepHalving)?;
        let fitted: Vec<f64> = eta.iter().map(|&e| math::exp(e)).collect();
        let n_active = (0..n)
            .filter(|&i| barrier.w[i] > 0.0 && fitted[i] >= 1.0 - ACTIVE)
            .count();
        Ok(LogBinomialFit {
            log_likelihood: barrier.log_likelihood(&eta),
            max_fitted: fitted.iter().copied().fold(0.0, f64::max),
            coefficients: beta,
            covariance: Covariance::new(p, vec![None; p * p])?,
            fitted,
            n_active_constraints: n_active,
            on_boundary: true,
            iterations,
            converged,
            names,
            n_used,
            diagnostics: crate::fitted::iterative(converged, iterations),
            level: Level::P95,
        })
    }

    /// A start inside the space: the data's, or the Poisson fit with the
    /// intercept, the first constant column, lowered until every $\eta \lt 0$.
    fn start(&self, data: &GlmData<'_>, barrier: &Barrier<'_>) -> Result<Vec<f64>, Error> {
        if let Some(start) = data.start()
            && barrier.eta(start).is_some()
        {
            return Ok(start.to_vec());
        }
        let x = data.x();
        let intercept = (0..x.ncols())
            .find(|&j| constant(x, j) && x[(0, j)] != 0.0)
            .ok_or(Error::NoValidStart)?;
        let poisson = Glm::new(Family::Poisson, Link::Log)
            .tolerance(self.tolerance.max(1e-8))
            .max_iterations(self.max_iterations)
            .fit_inner(&data.with_start(None)?)?;
        let mut beta: Vec<f64> = poisson
            .coefficients
            .iter()
            .map(|c| c.unwrap_or(0.0))
            .collect();
        let mut eta = vec![0.0; x.nrows()];
        linear_predictor_into(&barrier.columns, &beta, barrier.offset, &mut eta);
        let largest = (0..eta.len())
            .filter(|&i| barrier.w[i] > 0.0)
            .map(|i| eta[i])
            .fold(f64::NEG_INFINITY, f64::max);
        // Shift the intercept so that the largest η is at most -0.1.
        beta[intercept] -= (largest + 0.1).max(0.0) / x[(0, intercept)];
        barrier.eta(&beta).map(|_| beta).ok_or(Error::NoValidStart)
    }

    /// `glm`'s fit from `beta`, when it converges to an interior maximum.
    fn glm_interior(&self, data: &GlmData<'_>, beta: &[f64]) -> Result<Option<Interior>, Error> {
        let glm = Glm::new(Family::Binomial, Link::Log)
            .tolerance(self.tolerance)
            .max_iterations(self.max_iterations);
        let Ok(fit) = glm.fit_inner(&data.with_start(Some(beta))?) else {
            return Ok(None);
        };
        let interior = fit.converged
            && !fit.boundary
            && fit.coefficients.iter().all(Option::is_some)
            && fit.fitted.iter().all(|&m| m < 1.0 - ACTIVE);
        Ok(interior.then(|| {
            (
                fit.coefficients.iter().map(|c| c.unwrap_or(0.0)).collect(),
                fit.covariance,
                fit.fitted,
                fit.iterations,
            )
        }))
    }
}

/// Log risk ratios, with the model-based covariance at an interior maximum.
impl Tidy for LogBinomialFit {
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients, Error> {
        if variance != VarianceKind::ModelBased {
            return Err(Error::Unsupported {
                what: "a robust covariance, which this fit does not have",
            });
        }
        let estimates: Vec<Option<f64>> = self.coefficients.iter().map(|&b| Some(b)).collect();
        epistat_stats::coefficients(
            self.names.clone(),
            &estimates,
            self.covariance.clone(),
            level,
            variance,
            EffectScale::LogRiskRatio,
            None,
        )
        .map_err(Error::Table)
    }

    fn default_variance(&self) -> VarianceKind {
        VarianceKind::ModelBased
    }

    fn level(&self) -> Level {
        self.level
    }
}

impl epistat_core::Fitted for LogBinomialFit {
    type Error = Error;

    fn diagnostics(&self) -> &epistat_core::Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        let k = self.coefficients.len() as f64;
        let ll = self.log_likelihood;
        Glance::new(self.fitted.len(), self.n_used)
            .with_log_likelihood(Some(ll), None)
            .with_information(
                Some(2.0 * k - 2.0 * ll),
                Some(k * math::ln(self.n_used as f64) - 2.0 * ll),
            )
            .with_iterations(Some(self.iterations))
    }

    fn to_table(&self) -> epistat_core::Table<'static> {
        epistat_core::Tidy::tidy_table(self)
    }
}

impl core::fmt::Display for LogBinomialFit {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        crate::fitted::display(self, "LogBinomialFit", f)
    }
}
