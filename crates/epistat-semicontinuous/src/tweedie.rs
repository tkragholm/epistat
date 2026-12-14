//! The Tweedie GLM with log link, fitted by quasi-likelihood.
//!
//! # The model
//!
//! The mean is $\mu = \exp(x^\top b)$ and the variance $\phi \mu^p$, with the
//! power $p$ in $[1, 2]$: at $p = 1$ the quasi-Poisson, at $p = 2$ the gamma,
//! and in between the compound Poisson-gamma, which has a mass at zero and a
//! continuous positive part \[1\]. The estimand is $b$, whose entries are log
//! ratios of the mean $\mathbb{E}[y \mid x]$. Only the mean and variance are
//! used, so the fit is the solution of the quasi-score equations
//!
//! $$
//! \sum_i w_i x_i (y_i - \mu_i) \mu_i^{1 - p} = 0.
//! $$
//!
//! # Algorithm
//!
//! The fit is [`epistat_glm::Glm::fit`] with `Family::Tweedie { power }` and the
//! log link: the iteration of R's `glm.fit`, with a step also halved when it
//! gives less than a tenth of the decrease in deviance that its slope promises
//! ([`epistat_glm::StepHalving::SufficientDecrease`]), and its convergence rule on the
//! deviance
//!
//! $$
//! D = 2 \sum_i w_i \left[ \frac{y_i^{2-p}}{(1-p)(2-p)} - \frac{y_i \mu_i^{1-p}}{1-p} + \frac{\mu_i^{2-p}}{2-p} \right],
//! $$
//!
//! with its limits at $p = 1$ and $p = 2$. At $p = 2$ a zero outcome, which has
//! no gamma density, contributes $2 w_i \log(10 \mu_i)$, as in the
//! quasi-likelihood of `statmod::tweedie`. The non-intercept columns are
//! centred on their weighted means before the fit, and the iteration starts
//! from the intercept-only model, $\log$ of the weighted mean of $y$, or from
//! the warm start. A converged fit whose largest $\lvert x^\top b \rvert$
//! reaches 30 is refused with [`Error::Saturated`]. The quasi-likelihood used
//! for information criteria is $-D / 2$ \[2\].
//!
//! The halving matters for dispersed outcomes. A step adds about
//! $(y - \mu) / \mu$ to the linear predictor of a level held by few rows. That
//! is 99 where the outcome is 100 times its fitted mean, when $\log 100$, 4.6,
//! is enough, and never below -1, so after an unhalved step of 99 the fit needs
//! about 94 iterations to come back. The long step can still lower the
//! deviance, so a rule against rising deviances alone lets it through.
//!
//! # Convergence
//!
//! The fit stops when two rules hold in the same iteration: R's rule on the
//! deviance, $\lvert D - D_{\text{old}} \rvert / (\lvert D \rvert + 0.1) < \text{tolerance}$,
//! and glm's rule on the coefficients
//! ([`epistat_glm::ConvergenceRule::DevianceAndCoefficients`]),
//!
//! $$
//! \max_j \frac{s_j \lvert b_j - b_{j,\text{old}} \rvert}{s_j \lvert b_j \rvert + 1} < \text{tolerance},
//! $$
//!
//! on the centred design, with $s_j$ the weighted root mean square of centred
//! column $j$, its weighted standard deviation, and 1 for the intercept. The
//! default `tolerance` is R's `epsilon`, `1e-8`, for both.
//!
//! The coefficient rule is there because the deviance rule alone stops this
//! fit short of the maximum, the more so the more rows there are. The
//! iteration is Fisher scoring, which shrinks the distance from the maximum by
//! a factor $\rho$ per step. Near the maximum $D - D_{\min}$ is about
//! $\phi z^2$, with $z$ the distance in standard errors, and $D$ about
//! $\phi n$, so the deviance rule stops about
//! $\rho \sqrt{\text{tolerance} \cdot n}$ standard errors short: at
//! $\rho = 0.1$, $10^{-3}$ at $10^4$ rows and $3 \cdot 10^{-2}$ at $10^7$.
//!
//! After a step that moves the coefficients by less than `tolerance` in the
//! measure above, the fit is about $\rho / (1 - \rho)$ times that step from
//! the maximum, so within `tolerance` when $\rho < 1/2$. On thousands of
//! weighted costs, as in this crate's tests, $\rho$ is 0.02 to 0.08. On a
//! small, dispersed sample, such as a bootstrap or subgroup slice of a few
//! dozen rows, it can be near 0.8 with alternating signs, or above 1, and the
//! coefficient rule may not hold within `max_iterations`. Newton's method, which solves with the
//! observed information instead of the expected one and converges
//! quadratically, then takes the fit to the same maximum in up to
//! `max_iterations` more steps. Should that fail as well, the fit is converged
//! if the deviance rule held in the last of the first `max_iterations`
//! iterations ([`epistat_glm::fit::converges`]). The $+1$ and the
//! scales $s_j$ make the measure a relative change for a coefficient whose
//! term $s_j b_j$ of the linear predictor exceeds 1, and an absolute change of
//! the linear predictor, in the units of $\log \mu$, for a smaller one,
//! whatever the units of the column. In standard errors, a coefficient of a
//! column little correlated with the others has
//! $\mathrm{se}_ j \approx \sqrt{\phi / n} / s_j$, so the distance is about
//! $\text{tolerance} \cdot \sqrt{n / \phi} \thinspace (s_j \lvert b_j \rvert + 1)$
//! standard errors: $3 \cdot 10^{-5} (s_j \lvert b_j \rvert + 1)$ at $10^7$
//! rows and $\phi = 1$, far below what the covariance resolves. The step
//! cannot fall below the rounding of the normal equations, about
//! $\kappa \cdot 10^{-16}$ with $\kappa$ the condition number of the
//! information on the scaled columns, so `1e-8` is reached up to $\kappa$ near
//! $10^7$, and a tolerance below about `1e-13` may not be reached at all.
//! The fit then stops by the rule above, with `max_iterations` 50 by default.
//! A fit that neither method settles and whose deviance rule does not hold
//! is refused, with the fit inside, unless the policy accepts
//! non-convergence. Fifty iterations leave room for slow iterations: a
//! contraction of 0.3 per step goes from a distance of 1 to `1e-8` in 16 steps.
//!
//! # Standard errors
//!
//! The model-based covariance is
//!
//! $$
//! \hat\phi \thinspace A^{-1}, \qquad A = X^\top \operatorname{diag}(w_i \hat\mu_i^{2-p}) X, \qquad \hat\phi = \frac{1}{n - k} \sum_i w_i \frac{(y_i - \hat\mu_i)^2}{\hat\mu_i^p},
//! $$
//!
//! with the Pearson dispersion $\hat\phi$ as R's `summary.glm` reports it, $n$
//! the rows with a positive weight (or the sum of frequency weights) and $k$
//! the coefficients, and `None` when $A$ is singular. A ridge $\lambda$ is
//! added to the diagonal of $A$ but the intercept's. The sandwich \[3\] is
//!
//! $$
//! A^{-1} M A^{-1}, \qquad M = \sum_i r_i^2 x_i x_i^\top, \qquad r_i = w_i (y_i - \hat\mu_i) \hat\mu_i^{1-p},
//! $$
//!
//! from the quasi-score residual $r_i$, and with cluster labels
//! $M = \sum_g s_g s_g^\top$, $s_g = \sum_{i \in g} r_i x_i$, without a
//! small-sample factor. Its inverse is taken by the
//! symmetric factorisations and then by LU with a ridge of `1e-10` growing
//! tenfold up to eight times, and the sandwich is `None` when none gives a
//! finite one. [`CostVariance`] chooses, the sandwich by default for clustered
//! data. The fit agrees with R's `glm` with `statmod::tweedie(var.power = p,
//! link.power = 0)` and with that sandwich computed in R
//! (`tests/it/tweedie_reference.rs`).
//!
//! # References
//!
//! 1. Jorgensen B. The Theory of Dispersion Models. London: Chapman & Hall;
//!    1997.
//! 2. McCullagh P, Nelder JA. Generalized Linear Models. 2nd ed. London:
//!    Chapman & Hall; 1989. Chapter 9.
//! 3. Zeileis A. Object-oriented computation of sandwich estimators. J Stat
//!    Softw. 2006;16(9):1-16.

use epistat_core::{CaseWeights, FitPolicy};
use epistat_glm::diagnostics::{pearson_statistic, residual_df};
use epistat_glm::{Family, Link};
use epistat_linalg::design::Coding;
use epistat_linalg::{Mat, MatRef};

use crate::covariance::score_meat;
use crate::data::CostData;
use crate::fit::{AttemptDiagnostics, CostModel, FitMetadata, Retry, SolverKind, run_with_retries};
use crate::glm_part::{self, Control, Rows};
use crate::matrix_ops::{DesignBuffer, DesignScratch};
use crate::tidy::{TableParts, table};
use crate::utils::{add_ridge_to_diagonal, col_slice, linear_predictor, weighted_xtx_ref};
use crate::utils::{column_mat, column_values, exp_clamped_in_place, solve_linear_system};
use crate::variance::{CostVariance, Inference, standard_errors, to_covariance};
use crate::{Error, check_columns};
use epistat_core::{
    Acceptances, Coefficients, Covariance, Diagnostics, EffectScale, Fitted, Glance, Level, Table,
    Tidy, VarianceKind,
};
use epistat_kernels::math;
use epistat_linalg::{Attempt, Method, Ridge};

pub(crate) const LINEAR_PREDICTOR_CLIP: f64 = 30.0;

/// The controls of a fit, from [`Tweedie`](crate::Tweedie).
///
/// `max_iterations` and `tolerance` are R's `maxit` and `epsilon` of
/// `glm.control`, with `maxit` at 50 rather than 25, and `tolerance` bounds the
/// change of the coefficients as well ([convergence](self#convergence)).
/// Below about `1e-13` that change may not be reached in rounding, and the fit
/// then runs to `max_iterations`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct TweedieOptions {
    /// The most IRLS iterations.
    pub max_iterations: usize,
    /// The fit has converged when the relative change of the deviance,
    /// $\lvert D - D_{\text{old}} \rvert / (\lvert D \rvert + 0.1)$, and the change of the coefficients are
    /// both below this, or when the first is in the last iteration
    /// ([convergence](self#convergence)); R's `epsilon` and
    /// its default.
    pub tolerance: f64,
    /// L2 (ridge) penalty on the sum scale of the weights, on every
    /// coefficient but the intercept in column 0.
    pub l2_penalty: f64,
    /// The covariance; by default the sandwich for clustered data or
    /// sampling weights and the model-based covariance otherwise.
    pub variance: CostVariance,
    /// What a fit that fails does.
    pub strategy: Retry,
    /// Whether a fit that has not converged after the retries is accepted.
    pub policy: FitPolicy,
}

impl Default for TweedieOptions {
    fn default() -> Self {
        Self {
            max_iterations: 50,
            tolerance: 1e-8,
            l2_penalty: 0.0,
            variance: CostVariance::Auto,
            strategy: Retry::None,
            policy: FitPolicy::strict(),
        }
    }
}

/// A fitted Tweedie model.
///
/// [`Tidy`] gives its coefficient table of log mean ratios; the model-based
/// table refers the Wald statistics to Student's t on the residual degrees
/// of freedom, as R's `summary.glm` does, the sandwich table to the normal.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct TweedieFit {
    /// The coefficients, one per column of the design.
    pub coefficients: Vec<f64>,
    /// The Tweedie power $p$.
    pub power: f64,
    /// The covariance of the coefficients, `None` when the options asked for
    /// none ([`CostVariance::None`]) and when it is undefined ([`CostVariance`]).
    pub covariance: Option<Covariance>,
    /// The standard errors, the roots of the covariance's diagonal; `None`
    /// where the variance is undefined or negative, and for every coefficient
    /// without a covariance.
    pub se: Vec<Option<f64>>,
    /// The Pearson dispersion $\sum_i w_i (y_i - \hat\mu_i)^2 / \hat\mu_i^p / (n - k)$,
    /// `None` without residual degrees of freedom or when no covariance was
    /// computed.
    pub dispersion: Option<f64>,
    /// The residual degrees of freedom, the rows with a positive weight (or
    /// the sum of frequency weights) less the coefficients; `None` when not
    /// positive.
    pub df_residual: Option<f64>,
    /// The rows of the data.
    pub n: usize,
    /// The rows with a positive weight, which entered the fit.
    pub n_used: usize,
    /// Fit diagnostics.
    pub report: TweedieReport,
    /// The names of the data's columns, when it had them.
    names: Option<Vec<String>>,
    coding: Option<Coding>,
    diagnostics: Diagnostics,
    level: Level,
}

/// The diagnostics of a Tweedie fit.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct TweedieReport {
    /// Standardized fit metadata.
    pub meta: FitMetadata,
    /// The covariance computed, `None` for none.
    pub variance: Option<VarianceKind>,
    /// The number of clusters of a clustered sandwich, `None` otherwise.
    pub cluster_count: Option<usize>,
    /// The failed attempts before the one that succeeded, under
    /// [`Retry::Ridge`].
    pub attempts: Vec<AttemptDiagnostics>,
}

/// Tweedie predictions, one entry per row of the design.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct TweediePrediction {
    /// The predicted mean, $\mathbb{E}[y \mid x]$.
    pub mean: Vec<f64>,
}

impl Tidy for TweedieFit {
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients, Error> {
        table(
            &TableParts {
                coefficients: &self.coefficients,
                names: self.names.as_deref(),
                covariance: self.covariance.as_ref(),
                computed: self.report.variance,
                effect: EffectScale::LogMeanRatio,
                t_df: (variance == VarianceKind::ModelBased)
                    .then_some(self.df_residual)
                    .flatten(),
            },
            level,
            variance,
        )
    }

    /// The covariance the fit computed, model-based when it computed none.
    fn default_variance(&self) -> VarianceKind {
        self.report.variance.unwrap_or(VarianceKind::ModelBased)
    }

    fn level(&self) -> Level {
        self.level
    }
}

impl TweedieFit {
    /// The coefficient of the design column named `name`, such as
    /// `"sex[M]"`; `None` when the fit has no column of that name or was
    /// made from a design without names.
    #[must_use]
    pub fn coefficient(&self, name: &str) -> Option<f64> {
        let j = self.names.as_ref()?.iter().position(|n| n == name)?;
        self.coefficients.get(j).copied()
    }

    /// The fit with the level of its coefficient table.
    pub(crate) const fn with_level(mut self, level: Level) -> Self {
        self.level = level;
        self
    }

    /// The coding of the design, for a fit made from a table: its columns,
    /// factor levels and bases, with which
    /// [`predict`](epistat_core::Predict::predict) rebuilds the design of a
    /// new table. `None` for a fit made from a design matrix.
    #[must_use]
    pub const fn coding(&self) -> Option<&Coding> {
        self.coding.as_ref()
    }

    pub(crate) fn with_coding(mut self, coding: Coding) -> Self {
        self.coding = Some(coding);
        self
    }

    /// The rows the table door left out, recorded in the diagnostics.
    pub(crate) fn record_dropped(&mut self, kept: &crate::bind::Kept<'_>) {
        self.diagnostics = kept.record(core::mem::take(&mut self.diagnostics));
    }
}

impl Fitted for TweedieFit {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        Glance::new(self.n, self.n_used)
            .with_iterations(Some(self.report.meta.iterations))
            .with_deviance(None, self.df_residual)
    }

    fn to_table(&self) -> Table<'static> {
        epistat_core::Tidy::tidy_table(self)
    }
}

impl core::fmt::Display for TweedieFit {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let title = format!("Tweedie model with power {} and log link", self.power);
        crate::tidy::display(self, &title, f)
    }
}

impl TweedieFit {
    /// The mean of the predicted outcome over the rows of `x`, without forming the
    /// predictions.
    ///
    /// With `weights` this is $\sum_i w_i m_i / \sum_i w_i$, with $m_i$ the
    /// predicted mean of row $i$, over the rows with $w_i \ne 0$; with `None`
    /// it is the plain mean. It is bit-identical to averaging the column that
    /// [`CostModel::predict_design`] returns in row order. Only blocks of the linear predictors
    /// are held in memory.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] when `x` does not have one column per coefficient or
    /// `weights` is not one value per row.
    pub fn predict_mean(&self, x: MatRef<'_, f64>, weights: Option<&[f64]>) -> Result<f64, Error> {
        check_columns(x, self.coefficients.len(), weights)?;
        Ok(crate::utils::mean_of_row_values(
            x,
            [&column_mat(&self.coefficients)],
            weights,
            |[eta]| exp_clamped_in_place(eta, LINEAR_PREDICTOR_CLIP),
        ))
    }

    /// The deviance of `data` at the fitted means, weighted by the weights of
    /// `data`: R's `deviance` of the fit when `data` is the data it was
    /// fitted to.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] when the design of `data` does not have one column
    /// per coefficient.
    pub fn deviance(&self, data: &CostData<'_>) -> Result<f64, Error> {
        let mu = column_mat(&self.predict_design(data.x())?.mean);
        Ok(weighted_deviance(
            data.y_column(),
            &mu,
            self.power,
            data.weights_column(),
        ))
    }

    /// The quasi-log-likelihood $-D / 2$ of `data`, with $D$ the
    /// [`deviance`](Self::deviance), weighted as it is, as the information
    /// criteria of [`compare`](crate::compare) use it.
    ///
    /// # Errors
    ///
    /// As [`deviance`](Self::deviance).
    pub fn quasi_log_likelihood(&self, data: &CostData<'_>) -> Result<f64, Error> {
        let mu = column_mat(&self.predict_design(data.x())?.mean);
        Ok(quasi_log_likelihood(
            data.y_column(),
            &mu,
            self.power,
            data.weights_column(),
        ))
    }
}

impl CostModel for TweedieFit {
    type Prediction = TweediePrediction;
    type Report = TweedieReport;

    fn predict_design(&self, x: MatRef<'_, f64>) -> Result<Self::Prediction, Error> {
        check_columns(x, self.coefficients.len(), None)?;
        let eta = linear_predictor(x, &column_mat(&self.coefficients));
        let mut mean = eta.col_as_slice(0).to_vec();
        exp_clamped_in_place(&mut mean, LINEAR_PREDICTOR_CLIP);
        Ok(TweediePrediction { mean })
    }

    fn report(&self) -> &Self::Report {
        &self.report
    }
}

/// The Tweedie fit of `x` and `y` without weights or clusters, with the
/// covariance `inference` asks for.
pub(crate) fn fit_tweedie(
    x: MatRef<'_, f64>,
    y: MatRef<'_, f64>,
    power: f64,
    options: TweedieOptions,
    inference: Inference,
) -> Result<TweedieFit, Error> {
    fit_tweedie_weighted(
        x,
        y,
        None,
        None,
        power,
        options,
        inference,
        None,
        &mut DesignScratch::default(),
    )
}

/// The Tweedie fit of checked columns, under the strategy of `options`.
#[expect(
    clippy::too_many_arguments,
    reason = "the columns of the data, the power, the options and the warm start"
)]
fn fit_tweedie_weighted(
    x: MatRef<'_, f64>,
    y: MatRef<'_, f64>,
    sample_weights: Option<MatRef<'_, f64>>,
    clusters: Option<&[u32]>,
    power: f64,
    options: TweedieOptions,
    inference: Inference,
    // Warm-start coefficients on the design as given. A bootstrap replicate is a
    // perturbation of the full sample, so seeding from the full-sample fit
    // converges in fewer iterations to the same optimum. `None` starts from the
    // intercept-only model.
    warm: Option<&[f64]>,
    scratch: &mut DesignScratch,
) -> Result<TweedieFit, Error> {
    if !(1.0..=2.0).contains(&power) {
        return Err(crate::error::domain("power", power, "[1, 2]"));
    }
    let retried = run_with_retries(
        options,
        options.strategy,
        |base, fallback_lambda, scale| TweedieOptions {
            l2_penalty: (fallback_lambda * scale + base.l2_penalty).max(1e-8),
            ..base
        },
        |current| current.l2_penalty,
        |fit: &TweedieFit| fit.report.meta.converged,
        |current_options| {
            fit_tweedie_once(
                FinalFit {
                    x,
                    y,
                    sample_weights,
                    clusters,
                    power,
                    inference,
                    lambda: current_options.l2_penalty,
                    policy: current_options.policy,
                },
                current_options,
                warm,
                &mut scratch.design,
            )
        },
    )?;

    let mut model = retried.fit;
    model.report.attempts = retried.attempts;
    model.report.meta.fallback_attempts = retried.attempt_idx;
    Ok(model)
}

/// One attempt: glm's fit at the ridge `request.lambda`, then the covariance.
/// The centred design is formed in `buffer`.
fn fit_tweedie_once(
    request: FinalFit<'_>,
    options: TweedieOptions,
    warm: Option<&[f64]>,
    buffer: &mut DesignBuffer,
) -> Result<TweedieFit, Error> {
    let FinalFit {
        x,
        y,
        sample_weights,
        lambda,
        ..
    } = request;
    let y_values = col_slice(y, 0);
    let ones;
    let weight_values = if let Some(weights) = sample_weights {
        col_slice(weights, 0)
    } else {
        ones = vec![1.0; x.nrows()];
        ones.as_slice()
    };
    let weights = CaseWeights::new(weight_values)?;
    let control = Control {
        family: Family::Tweedie {
            power: request.power,
        },
        link: Link::Log,
        ridge: lambda,
        max_iterations: options.max_iterations,
        tolerance: options.tolerance,
        eta_bound: LINEAR_PREDICTOR_CLIP,
    };
    let cold;
    let start = match warm {
        Some(warm) if warm.len() == x.ncols() => warm,
        _ => {
            cold = crate::two_part::irls::intercept_only_start(y_values, weight_values, x.ncols());
            cold.as_slice()
        }
    };
    let (design, means) = glm_part::centred(x, weight_values, buffer);
    let fitted = glm_part::fit(
        Rows {
            x: design,
            y: y_values,
            weights,
        },
        means,
        control,
        Some(start),
    )?;
    finalize_fit(
        request,
        &column_mat(&fitted.coefficients),
        fitted.iterations,
        fitted.converged,
    )
}

/// The data and choices a fit is finished with.
#[derive(Clone, Copy)]
struct FinalFit<'a> {
    x: MatRef<'a, f64>,
    y: MatRef<'a, f64>,
    sample_weights: Option<MatRef<'a, f64>>,
    clusters: Option<&'a [u32]>,
    power: f64,
    inference: Inference,
    lambda: f64,
    policy: FitPolicy,
}

fn finalize_fit(
    request: FinalFit<'_>,
    beta_final: &Mat<f64>,
    iterations: usize,
    converged: bool,
) -> Result<TweedieFit, Error> {
    let FinalFit {
        x,
        y,
        sample_weights,
        clusters,
        power,
        inference,
        lambda,
        policy,
    } = request;
    let p = x.ncols();
    let ones = Mat::from_fn(x.nrows(), 1, |_, _| 1.0);
    let prior = sample_weights.unwrap_or(ones.as_ref());
    let prior_weights = col_slice(prior, 0);
    let rows = residual_df(
        prior.nrows(),
        Some(prior_weights),
        inference.weight_kind(),
        p,
    );
    let (n_used, df_residual) = (rows.used, rows.df);
    // The information matrix and fitted means feed only the covariance, so a
    // fit that does not ask for one skips both.
    let (covariance, dispersion, cluster_count) = match inference.variance {
        Some(kind) => {
            let mut mu = linear_predictor(x, beta_final);
            exp_clamped_in_place(mu.col_as_slice_mut(0), LINEAR_PREDICTOR_CLIP);
            let weights = Mat::from_fn(mu.nrows(), 1, |i, _| {
                prior[(i, 0)] * math::pow(mu[(i, 0)], 2.0 - power)
            });
            let mut xtwx = weighted_xtx_ref(x, weights.as_ref())?;
            if lambda > 0.0 {
                add_ridge_to_diagonal(&mut xtwx, lambda, true);
            }
            let dispersion = df_residual
                .map(|df| {
                    pearson_statistic(prior.nrows(), Some(prior_weights), |i| {
                        (y[(i, 0)] - mu[(i, 0)]) / math::pow(mu[(i, 0)], 0.5 * power)
                    }) / df
                })
                .filter(|dispersion| dispersion.is_finite());
            if kind == VarianceKind::Robust {
                let (cov, cluster_count) =
                    robust_covariance(x, y, &mu, prior, power, clusters, &xtwx)?;
                (
                    cov.map(|cov| to_covariance(&cov, 1.0)),
                    dispersion,
                    cluster_count,
                )
            } else {
                // A singular information matrix leaves the converged coefficients
                // without a covariance.
                let identity = Mat::<f64>::identity(p, p);
                let inverse = solve_linear_system(&xtwx, &identity).ok();
                let covariance = inverse
                    .zip(dispersion)
                    .map(|(inverse, phi)| to_covariance(&inverse, phi));
                (covariance, dispersion, None)
            }
        }
        None => (None, None, None),
    };
    let meta = FitMetadata {
        iterations,
        converged,
        solver: SolverKind::Irls,
        ..FitMetadata::default()
    };
    let report = TweedieReport {
        meta,
        variance: inference.variance,
        cluster_count,
        attempts: Vec::new(),
    };
    Ok(TweedieFit {
        coefficients: column_values(beta_final),
        power,
        se: standard_errors(covariance.as_ref(), p),
        covariance,
        dispersion,
        df_residual,
        n: x.nrows(),
        n_used,
        diagnostics: crate::tidy::diagnostics(
            &report.meta,
            Acceptances::none().with_policy(policy),
        ),
        report,
        names: None,
        coding: None,
        level: Level::P95,
    })
}

/// Fit the Tweedie GLM with log link and power `power` by quasi-likelihood,
/// from the coefficients `warm` when given.
///
/// The weights of `data` are case weights, a row with weight 0 leaving the
/// fit; the covariance is the one `options.variance` chooses, clustered when
/// `data` has clusters and the sandwich is chosen.
///
/// # Errors
///
/// [`Error::Input`] for a power outside $[1, 2]$; [`Error::Unsupported`] for a
/// model-based covariance with sampling weights, and for a ridge on a design
/// whose first column is not a constant intercept; [`Error::Saturated`],
/// [`Error::NotFinite`] or [`Error::Singular`] when the fit fails and the
/// strategy does not recover it. A fit that has not converged after the
/// strategy's retries is returned marked as unconverged, for the policy to
/// decide.
pub(crate) fn fit(
    data: &CostData<'_>,
    power: f64,
    options: &TweedieOptions,
    warm: Option<&[f64]>,
) -> Result<TweedieFit, Error> {
    fit_in(data, power, options, warm, &mut DesignScratch::default())
}

/// [`fit`], with the centred design formed in `scratch`.
pub(crate) fn fit_in(
    data: &CostData<'_>,
    power: f64,
    options: &TweedieOptions,
    warm: Option<&[f64]>,
    scratch: &mut DesignScratch,
) -> Result<TweedieFit, Error> {
    let inference = options.variance.resolve(data)?;
    let mut model = fit_tweedie_weighted(
        data.x(),
        data.y_column(),
        data.weights_column(),
        data.clusters(),
        power,
        *options,
        inference,
        warm,
        scratch,
    )?;
    model.names = crate::two_part::column_names(data);
    Ok(model)
}

/// The unweighted Tweedie deviance of `y` at the means `mu`, NaN for a power
/// outside $[1, 2]$.
pub(crate) fn deviance(y: MatRef<'_, f64>, mu: &Mat<f64>, power: f64) -> f64 {
    if !power.is_finite() || !(1.0..=2.0).contains(&power) {
        return f64::NAN;
    }
    weighted_deviance(y, mu, power, None)
}

fn weighted_deviance(
    y: MatRef<'_, f64>,
    mu: &Mat<f64>,
    power: f64,
    sample_weights: Option<MatRef<'_, f64>>,
) -> f64 {
    // Closed-form endpoint for p = 1 (Poisson deviance limit).
    if (power - 1.0).abs() < 1e-12 {
        // ln(y / mu) of every row, read where y is positive.
        let mut logs: Vec<f64> = (0..y.nrows())
            .map(|i| y[(i, 0)].max(0.0) / mu[(i, 0)].max(1e-12))
            .collect();
        math::ln_in_place(&mut logs);
        let mut result = 0.0;
        for i in 0..y.nrows() {
            let yi = y[(i, 0)].max(0.0);
            let mui = mu[(i, 0)].max(1e-12);
            let weight = sample_weight_at(sample_weights, i);
            if yi == 0.0 {
                result += (weight * 2.0) * mui;
            } else {
                result += (weight * 2.0) * (yi * logs[i] - (yi - mui));
            }
        }
        return result;
    }

    // Closed-form endpoint for p = 2 (Gamma deviance limit).
    if (power - 2.0).abs() < 1e-12 {
        let weight_column = sample_weights.map(|weights| col_slice(weights, 0));
        let ys = col_slice(y, 0);
        if ys.iter().any(|&yi| yi < 0.0) {
            return f64::INFINITY;
        }
        // The logarithm each row's term takes: of mu / 0.1 at a zero, of y / mu
        // otherwise.
        let mut logs: Vec<f64> = ys
            .iter()
            .zip(mu.col_as_slice(0))
            .map(|(&yi, &mu_i)| {
                let mui = mu_i.max(1e-12);
                if yi == 0.0 { mui / 0.1 } else { yi / mui }
            })
            .collect();
        math::ln_in_place(&mut logs);
        let mut result = 0.0;
        for (i, (&yi, &mu_i)) in ys.iter().zip(mu.col_as_slice(0)).enumerate() {
            let mui = mu_i.max(1e-12);
            let weight = weight_column.map_or(1.0, |weights| weights[i]);
            if yi == 0.0 {
                // The quasi-likelihood deviance of a zero at p = 2.
                result += (weight * 2.0) * logs[i];
            } else {
                result += (weight * 2.0) * (((yi - mui) / mui) - logs[i]);
            }
        }
        return result;
    }

    let mut deviance = 0.0;
    for i in 0..y.nrows() {
        let yi = y[(i, 0)];
        let mui = mu[(i, 0)].max(1e-12);
        if yi == 0.0 {
            deviance += sample_weight_at(sample_weights, i) * 2.0 * math::pow(mui, 2.0 - power)
                / (2.0 - power);
        } else {
            let term1 = math::pow(yi, 2.0 - power) / ((1.0 - power) * (2.0 - power));
            let term2 = yi * math::pow(mui, 1.0 - power) / (1.0 - power);
            let term3 = math::pow(mui, 2.0 - power) / (2.0 - power);
            deviance += (sample_weight_at(sample_weights, i) * 2.0) * (term1 - term2 + term3);
        }
    }
    deviance
}

fn sample_weight_at(sample_weights: Option<MatRef<'_, f64>>, row: usize) -> f64 {
    sample_weights.map_or(1.0, |weights| weights[(row, 0)])
}

/// The quasi-log-likelihood $-D / 2$ of the deviance weighted by `weights`
/// when given, NaN for a power outside $[1, 2]$.
pub(crate) fn quasi_log_likelihood(
    y: MatRef<'_, f64>,
    mu: &Mat<f64>,
    power: f64,
    weights: Option<MatRef<'_, f64>>,
) -> f64 {
    if !power.is_finite() || !(1.0..=2.0).contains(&power) {
        return f64::NAN;
    }
    let dev = weighted_deviance(y, mu, power, weights);
    if dev.is_finite() { -0.5 * dev } else { dev }
}

/// Sandwich covariance from the Tweedie log-link quasi-score, `None` when the
/// information matrix has no stabilised inverse.
///
/// Row $i$ contributes
/// $u_i = x_i w_i (y_i - \mu_i) (\partial\mu / \partial\eta) / V(\mu_i)$ with
/// prior weight $w_i$, $V(\mu) = \mu^p$ and $\partial\mu / \partial\eta = \mu$, so
/// the score residual is $w_i (y_i - \mu_i) \mu_i^{1 - p}$, with $p$ the
/// `power`. The clustered and unclustered meat are built from this one residual.
fn robust_covariance(
    x: MatRef<'_, f64>,
    y: MatRef<'_, f64>,
    mu: &Mat<f64>,
    prior: MatRef<'_, f64>,
    power: f64,
    clusters: Option<&[u32]>,
    xtwx: &Mat<f64>,
) -> Result<(Option<Mat<f64>>, Option<usize>), Error> {
    let score_residual =
        |i: usize| prior[(i, 0)] * (y[(i, 0)] - mu[(i, 0)]) * math::pow(mu[(i, 0)], 1.0 - power);
    let (meat, cluster_count) = score_meat(x, score_residual, clusters)?;
    Ok((stabilized_sandwich(xtwx, &meat), cluster_count))
}

/// The symmetric fallback sequence, then partial-pivot LU with a ridge of
/// `1e-10` growing tenfold up to eight times: the factorisation of the Tweedie
/// sandwich.
const STABILISED: [Attempt; 5] = [
    Attempt::SYMMETRIC[0],
    Attempt::SYMMETRIC[1],
    Attempt::SYMMETRIC[2],
    Attempt::SYMMETRIC[3],
    Attempt::ridged(
        Method::PartialPivLu,
        Ridge {
            start: 1e-10,
            growth: 10.0,
            tries: 8,
        },
    ),
];

/// The sandwich $A^{-1} M A^{-1}$ of the information $A$ and meat $M$ by
/// [`STABILISED`], `None` when no factorisation gives a finite one.
fn stabilized_sandwich(information: &Mat<f64>, meat: &Mat<f64>) -> Option<Mat<f64>> {
    epistat_inference::sandwich::sandwich(information.as_ref(), meat.as_ref(), &STABILISED).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::utils::usize_to_f64;
    use epistat_core::CaseWeights;
    use epistat_kernels::math;

    /// The fit of `x` and the outcome column `y` with the public entry
    /// point, clustered when `clusters` is given.
    fn fit_tweedie(
        x: MatRef<'_, f64>,
        y: MatRef<'_, f64>,
        clusters: Option<&[u32]>,
        power: f64,
        options: TweedieOptions,
    ) -> Result<TweedieFit, Error> {
        let y: Vec<f64> = (0..y.nrows()).map(|i| y[(i, 0)]).collect();
        let builder = CostData::builder(x, &y);
        let data = match clusters {
            Some(clusters) => builder.cluster(clusters),
            None => builder,
        }
        .build()?;
        fit(&data, power, &options, None)
    }

    #[test]
    fn fit_tweedie_runs() {
        let n = 100;
        let x = Mat::from_fn(
            n,
            2,
            |i, j| if j == 0 { 1.0 } else { usize_to_f64(i) / 20.0 },
        );
        let y = Mat::from_fn(n, 1, |i, _| {
            if i % 5 == 0 {
                0.0
            } else {
                0.2f64 * usize_to_f64(i) + 2.0
            }
        });
        let model =
            fit_tweedie(x.as_ref(), y.as_ref(), None, 1.5, TweedieOptions::default()).expect("fit");
        let pred = model.predict_design(x.as_ref()).expect("predict");
        assert_eq!(pred.mean.len(), n);
        let dev = deviance(y.as_ref(), &column_mat(&pred.mean), 1.5);
        assert!(dev.is_finite());
    }

    // Mean of the predictions (the g-computation counterfactual mean).
    fn mean_of(pred: &[f64]) -> f64 {
        pred.iter().sum::<f64>() / pred.len() as f64
    }

    // Set the exposure column (index 1) to a constant `value` for the whole design — the
    // counterfactual design the runner feeds the marginal standardisation.
    fn set_exposure(x: &Mat<f64>, value: f64) -> Mat<f64> {
        Mat::from_fn(
            x.nrows(),
            x.ncols(),
            |i, j| if j == 1 { value } else { x[(i, j)] },
        )
    }

    #[test]
    fn gamma_marginal_ratio_equals_exposure_coefficient() {
        // Regression guard for the counterfactual-mean explosion (run_010726 fully_adjusted:
        // exposed/unexposed means ~35M DKK, marginal_ratio 1.007 vs exp(β_exposed)=4.85).
        // For a log-link gamma the g-computation ratio is EXACTLY exp(β_exposed) — unless the
        // fit saturates the η-clamp, which collapses the ratio toward 1. Design: intercept,
        // binary exposure (col 1), and a large-offset covariate (col 2 ~1000) that makes the
        // UNCENTERED fit ill-conditioned. With centering the identity must hold tightly and
        // the means must stay on the data scale.
        let n = 400;
        let x = Mat::from_fn(n, 3, |i, j| match j {
            0 => 1.0,
            1 => f64::from(u32::try_from(i % 2).unwrap()),
            _ => 1000.0 + usize_to_f64(i % 50),
        });
        // log μ = 9 + 0.02·(cov-1025) + 1.3·exposed, with deterministic within-cell scatter.
        let y = Mat::from_fn(n, 1, |i, _| {
            let cov = 1000.0 + usize_to_f64(i % 50);
            let exposed = f64::from(u32::try_from(i % 2).unwrap());
            let lin = 1.3f64 * exposed + (0.02f64 * (cov - 1025.0) + 9.0);
            let perturb = [0.7, 1.0, 1.4][i % 3];
            math::exp(lin) * perturb
        });

        let model =
            fit_tweedie(x.as_ref(), y.as_ref(), None, 2.0, TweedieOptions::default()).expect("fit");

        let mean_exposed = mean_of(
            &model
                .predict_design(set_exposure(&x, 1.0).as_ref())
                .expect("predict")
                .mean,
        );
        let mean_unexposed = mean_of(
            &model
                .predict_design(set_exposure(&x, 0.0).as_ref())
                .expect("predict")
                .mean,
        );
        let ratio = mean_exposed / mean_unexposed;
        let expected = math::exp(model.coefficients[1]);

        assert!(
            (ratio - expected).abs() / expected < 1e-6,
            "marginal ratio {ratio} != exp(beta_exposed) {expected} (clamp saturation?)"
        );
        // ...and the counterfactual means are on the data scale, not blown up past the clamp.
        let max_y = (0..n).map(|i| y[(i, 0)]).fold(0.0_f64, f64::max);
        assert!(
            mean_exposed.is_finite() && mean_exposed < 100.0 * max_y,
            "exposed counterfactual mean exploded: {mean_exposed} (max y {max_y})"
        );
    }

    #[test]
    fn gamma_fit_conditions_large_offset_covariate() {
        // Centering must keep η in the data-supported range for a covariate whose raw scale
        // (~1000) would otherwise ill-condition the fit and let η drift toward the ±30 clamp.
        // The fitted mean tracks the data mean and no row's |η| approaches the ceiling.
        let n = 300;
        let x = Mat::from_fn(n, 2, |i, j| {
            if j == 0 {
                1.0
            } else {
                1000.0 + usize_to_f64(i % 40)
            }
        });
        let y = Mat::from_fn(n, 1, |i, _| {
            let cov = 1000.0 + usize_to_f64(i % 40);
            math::exp(0.01f64 * (cov - 1020.0) + 8.5) * [0.8, 1.0, 1.2][i % 3]
        });

        let model =
            fit_tweedie(x.as_ref(), y.as_ref(), None, 2.0, TweedieOptions::default()).expect("fit");

        let eta = linear_predictor(x.as_ref(), &column_mat(&model.coefficients));
        let max_abs_eta = eta
            .col_as_slice(0)
            .iter()
            .fold(0.0_f64, |acc, v| acc.max(v.abs()));
        assert!(
            max_abs_eta < LINEAR_PREDICTOR_CLIP,
            "linear predictor reached the clamp: max|eta| = {max_abs_eta}"
        );
        let mean_pred = mean_of(&model.predict_design(x.as_ref()).expect("predict").mean);
        let mean_y = (0..n).map(|i| y[(i, 0)]).sum::<f64>() / n as f64;
        assert!(
            (mean_pred - mean_y).abs() / mean_y < 0.05,
            "fitted mean {mean_pred} does not track data mean {mean_y}"
        );
    }

    #[test]
    fn gamma_fit_fails_loudly_when_outcome_forces_clamp() {
        // Saturation guard: an outcome so large that its log-mean exceeds the ±30 clamp
        // (exp(34) ≈ 5.8e14) cannot be represented below the ceiling. The fit must report
        // an error rather than silently returning a degenerate model whose predictions are
        // pinned at exp(30) — the failure mode that produced the meaningless fully_adjusted
        // headline. Strict strategy (the default) surfaces it directly with no ridge retry.
        let n = 50;
        let x = Mat::from_fn(n, 1, |_, _| 1.0); // intercept-only
        let y = Mat::from_fn(n, 1, |_, _| math::exp(34.0_f64));
        let result = fit_tweedie(x.as_ref(), y.as_ref(), None, 2.0, TweedieOptions::default());
        assert!(
            result.is_err(),
            "a fit that can only converge at a saturated linear predictor must fail loudly"
        );
    }

    #[test]
    fn tweedie_reports_robust_se_with_clusters() {
        let n = 40;
        let x = Mat::from_fn(
            n,
            2,
            |i, j| if j == 0 { 1.0 } else { usize_to_f64(i) / 20.0 },
        );
        let y = Mat::from_fn(n, 1, |i, _| {
            if i % 5 == 0 {
                0.0
            } else {
                0.2f64 * usize_to_f64(i) + 2.0
            }
        });
        let clusters: Vec<u32> = (0..n)
            .map(|i| u32::try_from(i / 4).expect("small"))
            .collect();
        let options = TweedieOptions {
            variance: CostVariance::Sandwich,
            ..TweedieOptions::default()
        };
        let model =
            fit_tweedie(x.as_ref(), y.as_ref(), Some(&clusters), 1.5, options).expect("fit");
        let pred = model.predict_design(x.as_ref()).expect("predict");
        assert_eq!(pred.mean.len(), n);
        assert_eq!(model.report.variance, Some(VarianceKind::Robust));
        assert_eq!(model.report.cluster_count, Some(10));
        assert!(model.se.iter().all(Option::is_some));
    }

    #[test]
    fn robust_se_is_scale_invariant_for_log_link_gamma() {
        // Regression guard: the sandwich score must use the WORKING residual (y-μ)/μ,
        // not the raw response residual (y-μ). Under a log link, scaling y by a constant
        // shifts only the intercept and leaves every coefficient's robust SE unchanged.
        // The old bug used the raw residual, so SE(c*y) ≈ c*SE(y) — which on cost-scale
        // outcomes (μ ~ 1e4–1e5 DKK) inflated the gamma SEs by ~1e4×.
        let n = 60;
        let x = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { usize_to_f64(i % 6) });
        // Strictly positive, associated with the covariate, with within-level scatter so
        // the residuals (and hence the robust SE) are non-degenerate.
        let make_y = |scale: f64| {
            Mat::from_fn(n, 1, |i, _| {
                let lin = 0.4f64 * usize_to_f64(i % 6) + 1.0;
                let perturb = 0.4f64 * (usize_to_f64(i % 3) - 1.0) + 1.0; // 0.6, 1.0, 1.4
                math::exp(lin) * perturb * scale
            })
        };
        let clusters: Vec<u32> = (0..n)
            .map(|i| u32::try_from(i / 4).expect("small"))
            .collect();
        let slope_se = |scale: f64| {
            let options = TweedieOptions {
                variance: CostVariance::Sandwich,
                ..TweedieOptions::default()
            };
            fit_tweedie(
                x.as_ref(),
                make_y(scale).as_ref(),
                Some(&clusters),
                2.0,
                options,
            )
            .expect("fit")
            .se[1]
                .expect("se")
        };
        let se_base = slope_se(1.0);
        let se_scaled = slope_se(1000.0);
        // Scale-invariant to <1% (the raw-residual bug gives ~1000x here).
        assert!(
            (se_scaled - se_base).abs() / se_base < 0.01,
            "robust SE not scale-invariant: base={se_base} scaled={se_scaled}"
        );
        // ...and a sane log-scale magnitude, not cost-scale.
        assert!(se_base < 1.0, "robust SE implausibly large: {se_base}");
    }

    #[test]
    fn fit_strategy_relaxed_handles_tweedie_non_convergence() {
        let n = 10;
        let x = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { usize_to_f64(i) });
        let y: Vec<f64> = (0..n).map(|i| if i == 0 { 0.0 } else { 1.0 }).collect();

        let options = TweedieOptions {
            max_iterations: 1, // Force early failure
            strategy: Retry::Ridge {
                lambda: 1.0,
                max_retries: 2,
            },
            ..TweedieOptions::default()
        };

        let data = CostData::builder(x.as_ref(), &y).build().expect("data");
        match fit(&data, 1.5, &options, None) {
            Ok(TweedieFit { report, .. }) => {
                assert!(report.meta.fallback_attempts > 0);
                assert_ne!(report.attempts.len(), 0);
            }
            Err(Error::NotConverged { .. } | Error::Singular) => {
                // On tiny pathological samples, relaxed retries may still fail.
            }
            Err(other) => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn power_two_factor_once_recovers_group_log_means() {
        // Gamma (power == 2) log-link with intercept + one binary covariate: the MLE is
        // exactly the per-group log-means. This exercises the cached-factor
        // (constant-weight) IRLS path end to end and pins it to the correct optimum.
        let n = 200;
        let x = Mat::from_fn(n, 2, |i, j| {
            if j == 0 {
                1.0
            } else {
                f64::from(u32::from(i % 2 == 1))
            }
        });
        // Group 0 (even rows) mean 10, group 1 (odd rows) mean 30.
        let y = Mat::from_fn(n, 1, |i, _| if i % 2 == 0 { 10.0 } else { 30.0 });

        let model = fit_tweedie(x.as_ref(), y.as_ref(), None, 2.0, TweedieOptions::default())
            .expect("power-2 fit");

        // Intercept -> ln(10); slope -> ln(30) - ln(10) = ln(3).
        assert!(
            (model.coefficients[0] - math::ln(10f64)).abs() < 1e-4,
            "intercept = {}",
            model.coefficients[0]
        );
        assert!(
            (model.coefficients[1] - math::ln(3f64)).abs() < 1e-4,
            "slope = {}",
            model.coefficients[1]
        );
        assert!(model.report.meta.converged);
    }

    #[test]
    fn power_two_factor_once_respects_sample_weights() {
        // With constant weights the cached factor is X'diag(w)X; up-weighting one group
        // must still recover that group's log-mean (the weights cancel within a group),
        // confirming the cached factor carries the prior weights correctly.
        let n = 120;
        let x = Mat::from_fn(n, 2, |i, j| {
            if j == 0 {
                1.0
            } else {
                f64::from(u32::from(i % 2 == 1))
            }
        });
        let y: Vec<f64> = (0..n)
            .map(|i| if i % 2 == 0 { 5.0 } else { 50.0 })
            .collect();
        let w: Vec<f64> = (0..n).map(|i| if i % 2 == 0 { 3.0 } else { 1.0 }).collect();
        let data = CostData::builder(x.as_ref(), &y)
            .weights(CaseWeights::new(&w).expect("weights"))
            .build()
            .expect("data");

        let model =
            fit(&data, 2.0, &TweedieOptions::default(), None).expect("weighted power-2 fit");
        assert_eq!(model.deviance(&data).map(f64::is_finite), Ok(true));
        assert!((model.coefficients[0] - math::ln(5f64)).abs() < 1e-4);
        assert!((model.coefficients[1] - (math::ln(50f64) - math::ln(5f64))).abs() < 1e-4);
    }

    #[test]
    fn warm_start_matches_cold_start_and_converges_faster() {
        let n = 60;
        let x = Mat::from_fn(
            n,
            2,
            |i, j| if j == 0 { 1.0 } else { usize_to_f64(i) / 20.0 },
        );
        let y: Vec<f64> = (0..n).map(|i| 1.0 + usize_to_f64(i)).collect();
        let data = CostData::builder(x.as_ref(), &y).build().expect("data");
        let options = TweedieOptions::default();

        let cold = fit(&data, 2.0, &options, None).expect("cold fit");
        let warm = fit(&data, 2.0, &options, Some(&cold.coefficients)).expect("warm fit");
        let (cold_report, warm_report) = (&cold.report, &warm.report);

        // Same optimum to the IRLS convergence tolerance. (IRLS stops on a small STEP,
        // so cold and warm both land within tolerance of the unique MLE but not at the
        // identical point — they agree to ~the step tolerance, far below any reported
        // precision, which is exactly the warm-start guarantee.)
        for (i, (c, w)) in cold.coefficients.iter().zip(&warm.coefficients).enumerate() {
            assert!(
                (c - w).abs() < 1e-3,
                "coefficient {i} diverged: cold={c} warm={w}"
            );
        }
        // Starting at the converged solution converges essentially immediately, and
        // never in more iterations than the cold start.
        assert!(warm_report.meta.iterations <= cold_report.meta.iterations);
        assert!(warm_report.meta.iterations <= 2);
    }

    fn tidy_sample() -> (Mat<f64>, Vec<f64>) {
        let n = 60;
        let x = Mat::from_fn(
            n,
            2,
            |i, j| if j == 0 { 1.0 } else { usize_to_f64(i) / 20.0 },
        );
        let y = (0..n)
            .map(|i| {
                if i % 5 == 0 {
                    0.0
                } else {
                    (0.2f64 * usize_to_f64(i) + 2.0) * [0.7, 1.0, 1.3][i % 3]
                }
            })
            .collect();
        (x, y)
    }

    #[test]
    fn the_table_carries_the_coefficients_and_standard_errors() {
        let (x, y) = tidy_sample();
        let data = CostData::builder(x.as_ref(), &y).build().expect("data");
        let model = fit(&data, 1.5, &TweedieOptions::default(), None).expect("fit");
        assert_eq!(model.report.variance, Some(VarianceKind::ModelBased));
        assert_eq!(model.default_variance(), VarianceKind::ModelBased);
        let level = Level::alpha(0.05).expect("level");
        let table = model
            .coefficients(level, VarianceKind::ModelBased)
            .expect("table");
        assert_eq!(table.effect(), EffectScale::LogMeanRatio);
        assert_eq!(table.len(), model.coefficients.len());
        for (j, term) in table.terms().iter().enumerate() {
            let estimate = term.estimate.expect("estimated");
            assert_eq!(estimate.estimate, model.coefficients[j]);
            assert_eq!(estimate.se, model.se[j]);
            assert!(estimate.se.is_some());
        }
        assert_eq!(
            model
                .coefficients(level, VarianceKind::Robust)
                .expect_err("no sandwich"),
            Error::NoCovariance {
                asked: VarianceKind::Robust
            }
        );

        let without = fit(
            &data,
            1.5,
            &TweedieOptions {
                variance: CostVariance::None,
                ..TweedieOptions::default()
            },
            None,
        )
        .expect("fit");
        assert!(without.covariance.is_none());
        assert!(without.se.iter().all(Option::is_none));
        assert_eq!(without.coefficients, model.coefficients);
        assert_eq!(
            without.tidy().expect_err("no covariance"),
            Error::NoCovariance {
                asked: VarianceKind::ModelBased
            }
        );
    }

    #[rstest::rstest]
    #[case::compound_poisson(1.5)]
    #[case::gamma(2.0)]
    fn a_converged_fit_with_a_singular_information_keeps_its_coefficients(#[case] power: f64) {
        // A column of zeros: the IRLS solves through its stabilised path and
        // converges, but the information matrix has a zero row and no inverse.
        let (x, y) = tidy_sample();
        let y: Vec<f64> = y.iter().map(|&v| if v > 0.0 { v } else { 1.5 }).collect();
        let with_zeros = Mat::from_fn(x.nrows(), 3, |i, j| if j < 2 { x[(i, j)] } else { 0.0 });
        let data = CostData::builder(with_zeros.as_ref(), &y)
            .build()
            .expect("data");
        let model = fit(&data, power, &TweedieOptions::default(), None).expect("fit");
        assert!(model.report.meta.converged);
        assert_eq!(model.report.variance, Some(VarianceKind::ModelBased));
        assert!(model.covariance.is_none());
        assert_eq!(model.se, vec![None; 3]);
        assert!(model.dispersion.is_some());
        assert_eq!(
            model.tidy().expect_err("no covariance"),
            Error::NoCovariance {
                asked: VarianceKind::ModelBased
            }
        );

        let reduced = CostData::builder(x.as_ref(), &y).build().expect("data");
        let reduced = fit(&reduced, power, &TweedieOptions::default(), None).expect("fit");
        assert_eq!(model.coefficients[2], 0.0);
        for (with, without) in model.coefficients.iter().zip(&reduced.coefficients) {
            assert!((with - without).abs() < 1e-6, "{with} against {without}");
        }
    }

    #[test]
    fn a_model_based_covariance_with_sampling_weights_is_refused() {
        let (x, y) = tidy_sample();
        let w: Vec<f64> = (0..y.len()).map(|i| 1.0 + usize_to_f64(i % 4)).collect();
        let data = CostData::builder(x.as_ref(), &y)
            .weights(CaseWeights::sampling(&w).expect("weights"))
            .build()
            .expect("data");
        let model_based = TweedieOptions {
            variance: CostVariance::ModelBased,
            ..TweedieOptions::default()
        };
        assert!(matches!(
            fit(&data, 1.5, &model_based, None),
            Err(Error::Unsupported { .. })
        ));
        let auto = fit(&data, 1.5, &TweedieOptions::default(), None).expect("auto");
        assert_eq!(auto.report.variance, Some(VarianceKind::Robust));
    }
}
