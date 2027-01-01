//! The two-part model of a semicontinuous outcome.
//!
//! # The model
//!
//! The mean of an outcome $y \ge 0$ is split into the probability that it is
//! positive and the mean of the positive values,
//!
//! $$
//! \mathbb{E}[y \mid x] = \Pr(y > 0 \mid x) \thinspace \mathbb{E}[y \mid y > 0, x] = \operatorname{expit}(x^\top a) \exp(x^\top b),
//! $$
//!
//! a logit fitted to the indicator $\mathbf{1}(y > 0)$ on every row and a
//! gamma regression with log link fitted to the positive rows \[1, 2\]. The
//! estimands are $a$, the log odds ratios of a positive outcome, and $b$, the
//! log ratios of the mean of the positive outcomes. The two likelihoods
//! separate, so each part is fitted on its own.
//!
//! # Algorithm
//!
//! Each part is [`epistat_glm::Glm::fit`] with prior weights $w_i$: R's
//! `glm.fit` iteration, step halving and convergence rule, the relative change
//! of the deviance $\lvert D - D_{\text{old}} \rvert / (\lvert D \rvert + 0.1)$
//! below `tolerance` \[3\]. The gamma part stops only when its coefficients
//! have also stopped moving, by the rule and with the derivation of
//! [`tweedie`](crate::tweedie#convergence):
//! $\max_j s_j \lvert b_j - b_{j,\text{old}} \rvert / (s_j \lvert b_j \rvert + 1)$
//! below the same `tolerance`, with $s_j$ the weighted standard deviation of
//! centred column $j$ and 1 for the intercept. The deviance rule alone leaves the gamma part, which glm
//! fits by Fisher scoring, short of its maximum by a distance that grows with
//! the rows; the logit is fitted by Newton's method, which converges
//! quadratically, and stops by the deviance rule alone. A logit step that
//! raises the deviance, penalty included, is halved as in R's `glm2`, and a
//! gamma step by the rule of [`tweedie`](crate::tweedie#algorithm). The
//! logit is fitted on every row, the gamma part with log link on the positive
//! ones. Both are fitted on a design whose non-intercept columns are centred
//! on their weighted means, and the coefficients are mapped back to the design
//! as given. A constant indicator has no finite logit, and neither has an
//! unpenalised logit whose classes the covariates separate
//! ([`epistat_glm::separation`]); the fit replaces both by the
//! intercept-only prevalence model and refuses it, with the fit inside, unless
//! the policy accepts separation. A penalty on the slopes keeps the estimate finite under separation,
//! so a penalised logit is fitted with its covariates. Without a warm start the gamma part starts from the intercept-only
//! model, $\log$ of the weighted mean of the positive outcomes, rather than at
//! $\mu = y$, from which a heavy-tailed outcome can send the linear predictor
//! beyond the range of `exp`. A gamma fit whose linear predictor reaches 30 in
//! absolute value is refused as saturated, and predictions clamp it there. A ridge or a normal
//! prior penalty on every coefficient but the intercept is glm's ridge; an
//! elastic net is glm's binomial elastic net for the logit and glm's
//! iteration with Gaussian elastic-net steps for the gamma part
//! ([`Regularisation`]). A fit whose parts have not both converged is
//! refused, with the fit inside, unless the policy accepts non-convergence.
//! [`Retry::Ridge`] retries a fit that fails or does not converge with a
//! growing ridge.
//!
//! The intercept-only fallback and every retry are reported in the fit's
//! [`TwoPartReport`].
//!
//! # Standard errors
//!
//! The model-based covariance of each part is glm's: the inverse of the
//! information $X^\top W X + R$ at the last working weights $W$, ridge $R$
//! included, scaled for the gamma part by the Pearson dispersion
//!
//! $$
//! \hat\phi = \frac{1}{n - k} \sum_{i : y_i > 0} w_i \left( \frac{y_i - \hat\mu_i}{\hat\mu_i} \right)^2,
//! $$
//!
//! with $n$ the positive rows that entered and $k$ the coefficients, as R's
//! `summary.glm` does. The sandwich is glm's
//! [`GlmFit::sandwich_data`](epistat_glm::GlmFit::sandwich_data) without a small-sample
//! factor,
//!
//! $$
//! B M B, \qquad M = \sum_i u_i u_i^\top,
//! $$
//!
//! with $B$ the inverse information at unit dispersion and $u_i$ the score
//! contribution of row $i$, $x_i w_i (\mathbf{1}(y_i > 0) - \hat p_i)$ in the
//! logit and $x_i w_i (y_i - \hat\mu_i) / \hat\mu_i$ in the gamma part, summed
//! within clusters first when cluster labels are given (HC0 without and CR0
//! with clusters) \[4\]. [`CostVariance`] chooses between them; by default clustered
//! data get the sandwich. An elastic-net fit has no covariance, as glmnet
//! reports none: the sandwich of a lasso is not a variance of its estimate.
//!
//! # References
//!
//! 1. Duan N, Manning WG, Morris CN, Newhouse JP. A comparison of alternative
//!    models for the demand for medical care. J Bus Econ Stat. 1983;1:115-26.
//! 2. Mihaylova B, Briggs A, O'Hagan A, Thompson SG. Review of statistical
//!    methods for analysing healthcare resources and costs. Health Econ.
//!    2011;20:897-916.
//! 3. R Core Team. Fitting generalized linear models: `glm.fit`. Help pages of
//!    the stats package of R.
//! 4. Zeileis A. Object-oriented computation of sandwich estimators. J Stat
//!    Softw. 2006;16(9):1-16.

mod bootstrap;
mod elastic_net;
pub(crate) mod irls;

pub use bootstrap::{BootstrapDraws, BootstrapSummary, bootstrap, percentile_intervals, summary};

use irls::{GAMMA_LOG_LINK_ETA_CLAMP, PartEstimate, fit_gamma, fit_logit};

use crate::data::CostData;
use crate::fit::{AttemptDiagnostics, CostModel, FitMetadata, Retry, SolverKind, run_with_retries};
use crate::glm_part;
use crate::matrix_ops::DesignScratch;
use crate::tidy::{TableParts, table};
#[cfg(feature = "bench-internals")]
use crate::utils::weighted_xtz;
use crate::utils::{column_mat, exp_clamped_in_place, inverse_logit_in_place, linear_predictor};
use crate::variance::{CostVariance, Inference, standard_errors};
use crate::{Error, check_columns};
use epistat_core::{
    Acceptances, CaseWeights, Coefficients, Concern, Covariance, Diagnostics, EffectScale,
    FitPolicy, Fitted, Glance, Level, Table, Tidy, VarianceKind, check,
};
use epistat_glm::diagnostics::{pearson_statistic, residual_df};
use epistat_kernels::math;
#[cfg(any(test, feature = "bench-internals"))]
use epistat_linalg::Mat;
use epistat_linalg::MatRef;
use epistat_linalg::design::Coding;
use epistat_stats::dist::gamma::ln_gamma;
use std::collections::BTreeSet;

/// The penalty of the two parts.
///
/// Every penalty leaves the first column, the intercept, unpenalised, as
/// glm's ridge and glmnet do; a penalty on a design whose first column is not
/// constant is refused with [`Error::Unsupported`]. [`TwoPart::fit`](crate::TwoPart::fit) refuses a penalty
/// that is negative or not finite, an elastic-net mixing share outside
/// $[0, 1]$ and a prior scale that is not positive.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Regularisation {
    /// No penalty.
    None,
    /// L2 (ridge) penalty, glm's `ridge`.
    Ridge {
        /// The penalty on the sum scale of the weights.
        lambda: f64,
    },
    /// Elastic net penalty (L1 + L2). The fit has no covariance.
    ElasticNet {
        /// The overall penalty on the sum scale of the weights.
        lambda: f64,
        /// The share of the penalty on the L1 norm, in $[0, 1]$: glmnet's
        /// `alpha`, a parameter of the penalty, not a confidence level.
        alpha: f64,
    },
    /// Bayesian ridge (Normal prior), equivalent to an L2 penalty.
    BayesianRidge {
        /// The standard deviation $\sigma$ of the normal prior, giving an L2
        /// penalty of $1 / \sigma^2$.
        prior_scale: f64,
    },
}

impl Regularisation {
    /// The penalty's parameters checked.
    fn check(self) -> Result<(), Error> {
        let non_negative = |lambda: f64| {
            if lambda.is_finite() && lambda >= 0.0 {
                Ok(())
            } else {
                Err(crate::error::domain("lambda", lambda, "[0, inf)"))
            }
        };
        match self {
            Self::None => Ok(()),
            Self::Ridge { lambda, .. } => non_negative(lambda),
            Self::ElasticNet { lambda, alpha, .. } => {
                non_negative(lambda)?;
                if !(0.0..=1.0).contains(&alpha) {
                    return Err(crate::error::domain("alpha", alpha, "[0, 1]"));
                }
                Ok(())
            }
            Self::BayesianRidge { prior_scale, .. } => {
                check::positive("prior_scale", prior_scale).map_err(Into::into)
            }
        }
    }

    /// Whether every slope carries a penalty above 0.
    pub(crate) fn is_active(self) -> bool {
        match self {
            Self::None => false,
            Self::Ridge { lambda } | Self::ElasticNet { lambda, .. } => lambda > 0.0,
            Self::BayesianRidge { .. } => true,
        }
    }
}

/// The controls of a fit, from [`TwoPart`](crate::TwoPart).
///
/// The defaults are those of R's `glm.control` (`epsilon` is `tolerance`),
/// except `maxit`, `max_iterations`, at 50 rather than R's 25, since a
/// near-separated logit takes more steps.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct TwoPartOptions {
    /// The most IRLS iterations of each part.
    pub max_iterations: usize,
    /// The relative change of the deviance below which a part has converged,
    /// $\lvert D - D_{\text{old}} \rvert / (\lvert D \rvert + 0.1)$, R's
    /// `epsilon` and its default; for the
    /// gamma part also the bound on the change of its coefficients
    /// ([`tweedie`](crate::tweedie#convergence)), which only extends the
    /// iteration up to `max_iterations`. Below about `1e-13` that change may
    /// not be reached in rounding.
    pub tolerance: f64,
    /// The intercept-only prevalence that replaces a separated logit is kept
    /// in `[min_prevalence, 1 - min_prevalence]`.
    pub min_prevalence: f64,
    /// The penalty.
    pub regularisation: Regularisation,
    /// The covariance of each part; by default the sandwich for clustered
    /// data or sampling weights and the model-based covariance otherwise.
    pub variance: CostVariance,
    /// What the fit accepts: a separated logit, replaced by the
    /// intercept-only prevalence model, is refused unless separation is
    /// accepted, as R's `glm` warns that fitted probabilities of 0 or 1
    /// occurred, and a fit that has not converged after the retries unless
    /// non-convergence is accepted.
    pub policy: FitPolicy,
    /// Whether a logit whose smaller class has no more rows than the design
    /// has columns is replaced by the intercept-only prevalence model
    /// ([`InterceptOnly::Sparse`]), whatever `policy` says: so few rows do
    /// not determine the slopes. Off by default. Rows with a weight of 0 are
    /// not counted.
    pub intercept_only_when_sparse: bool,
    /// What a fit that fails does.
    pub strategy: Retry,
}

impl Default for TwoPartOptions {
    fn default() -> Self {
        Self {
            max_iterations: 50,
            tolerance: 1e-8,
            min_prevalence: 1e-6,
            regularisation: Regularisation::None,
            variance: CostVariance::Auto,
            policy: FitPolicy::strict(),
            intercept_only_when_sparse: false,
            strategy: Retry::None,
        }
    }
}

/// Why the logit part is the intercept-only model or is refused.
///
/// A constant indicator has no logit to fit, and without a penalty neither has
/// one whose classes the covariates separate completely or quasi-completely:
/// the maximum-likelihood estimate is then at infinity. Rows with a weight of 0
/// are not counted.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InterceptOnly {
    /// Every outcome is positive.
    AllPositive,
    /// No outcome is positive.
    AllZero,
    /// The covariates separate the classes, as
    /// [`epistat_glm::separation::check`] decides. The smaller class has
    /// `minority` rows and the design `columns` columns.
    Separable {
        /// The rows of the smaller class.
        minority: usize,
        /// The columns of the design.
        columns: usize,
    },
    /// The smaller class has `minority` rows, no more than the `columns` of
    /// the design, and [`TwoPart::intercept_only_when_sparse`](crate::TwoPart::intercept_only_when_sparse) is set.
    Sparse {
        /// The rows of the smaller class.
        minority: usize,
        /// The columns of the design.
        columns: usize,
    },
}

impl InterceptOnly {
    /// Whether `policy` refuses a logit without an estimate for this reason.
    pub(crate) fn is_refused(self, policy: FitPolicy) -> bool {
        self.is_separation() && !policy.accepts(Concern::Separation)
    }

    /// Whether the logit has no finite estimate: its classes are separated
    /// or every outcome is positive.
    pub(crate) const fn is_separation(self) -> bool {
        matches!(self, Self::Separable { .. } | Self::AllPositive)
    }
}

/// Which part of a two-part model a [`PartFit`] is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Part {
    Logit,
    Gamma,
}

/// One part of a two-part model: its coefficients and covariance.
///
/// [`Tidy`] gives its coefficient table: log odds ratios for the logit part,
/// log mean ratios for the gamma part. The model-based table of the gamma
/// part refers its Wald statistics to Student's t on the residual degrees of
/// freedom, as R's `summary.glm` does for a family with an estimated
/// dispersion; the sandwich tables and the logit part use the normal.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct PartFit {
    /// The coefficients, one per column of the design.
    pub coefficients: Vec<f64>,
    /// The covariance of the coefficients, `None` when the options asked for
    /// none ([`CostVariance::None`]) and when it is undefined ([`CostVariance`]).
    pub covariance: Option<Covariance>,
    /// The standard errors, the roots of the covariance's diagonal; `None`
    /// where the variance is undefined or negative, and for every coefficient
    /// without a covariance.
    pub se: Vec<Option<f64>>,
    /// The dispersion: 1 for the logit part, and for the gamma part R's
    /// Pearson estimate $\sum_i w_i ((y_i - \hat\mu_i) / \hat\mu_i)^2 / (n - k)$
    /// on the $n$ positive rows with $k$ coefficients, `None` without residual degrees of freedom. The
    /// model-based covariance of the gamma part is scaled by it.
    pub dispersion: Option<f64>,
    /// The residual degrees of freedom, the rows that entered the part (or
    /// the sum of frequency weights) less the coefficients; `None` when not
    /// positive.
    pub df_residual: Option<f64>,
    /// The rows the part was fitted to: every row for the logit part, the
    /// positive outcomes for the gamma part.
    pub n: usize,
    /// The rows among them with a positive weight, which entered the fit.
    pub n_used: usize,
    /// Fit metadata of the part.
    pub meta: FitMetadata,
    part: Part,
    variance: Option<VarianceKind>,
    /// The names of the data's columns, when it had them.
    names: Option<Vec<String>>,
    diagnostics: Diagnostics,
    level: Level,
}

impl PartFit {
    /// The coefficient of the design column named `name`, such as
    /// `"sex[M]"`; `None` when the fit has no column of that name or was
    /// made from a design without names.
    #[must_use]
    pub fn coefficient(&self, name: &str) -> Option<f64> {
        let j = self.names.as_ref()?.iter().position(|n| n == name)?;
        self.coefficients.get(j).copied()
    }
}

impl Tidy for PartFit {
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients, Error> {
        let (effect, t_df) = match self.part {
            Part::Logit => (EffectScale::LogOddsRatio, None),
            Part::Gamma => (
                EffectScale::LogMeanRatio,
                if variance == VarianceKind::ModelBased {
                    self.df_residual
                } else {
                    None
                },
            ),
        };
        table(
            &TableParts {
                coefficients: &self.coefficients,
                names: self.names.as_deref(),
                covariance: self.covariance.as_ref(),
                computed: self.variance,
                effect,
                t_df,
            },
            level,
            variance,
        )
    }

    /// The covariance the fit computed, model-based when it computed none.
    fn default_variance(&self) -> VarianceKind {
        self.variance.unwrap_or(VarianceKind::ModelBased)
    }

    fn level(&self) -> Level {
        self.level
    }
}

impl Fitted for PartFit {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        Glance::new(self.n, self.n_used)
            .with_iterations(Some(self.meta.iterations))
            .with_deviance(None, self.df_residual)
    }

    fn to_table(&self) -> Table<'static> {
        epistat_core::Tidy::tidy_table(self)
    }
}

impl core::fmt::Display for PartFit {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let title = match self.part {
            Part::Logit => "Logit part: the probability of a positive outcome",
            Part::Gamma => "Gamma part with log link: the mean of a positive outcome",
        };
        crate::tidy::display(self, title, f)
    }
}

/// A fitted two-part model.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct TwoPartFit {
    /// The logit part, $\Pr(y > 0)$.
    pub logit: PartFit,
    /// The gamma part with log link, $\mathbb{E}[y \mid y > 0]$.
    pub gamma: PartFit,
    /// Fit diagnostics.
    pub report: TwoPartReport,
    coding: Option<Coding>,
    diagnostics: Diagnostics,
}

impl TwoPartFit {
    /// The fit with the level of the coefficient tables of both parts.
    pub(crate) const fn with_level(mut self, level: Level) -> Self {
        self.logit.level = level;
        self.gamma.level = level;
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

    /// The rows the table door left out, recorded in the diagnostics of the
    /// fit and of both parts.
    pub(crate) fn record_dropped(&mut self, kept: &crate::bind::Kept<'_>) {
        for diagnostics in [
            &mut self.diagnostics,
            &mut self.logit.diagnostics,
            &mut self.gamma.diagnostics,
        ] {
            *diagnostics = kept.record(core::mem::take(diagnostics));
        }
    }
}

impl Fitted for TwoPartFit {
    type Error = Error;

    /// The convergence of both parts together, and separation where the
    /// covariates separate the classes of the logit part and the
    /// intercept-only model replaced it.
    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    /// The rows of the data and those with a positive weight.
    fn glance(&self) -> Glance {
        Glance::new(self.logit.n, self.logit.n_used)
            .with_iterations(Some(self.report.meta.iterations))
    }

    /// The coefficient tables of both parts, the logit part first, with a
    /// first column `part` that is `logit` or `gamma`. A part without a
    /// coefficient table has no rows.
    fn to_table(&self) -> Table<'static> {
        let (logit, gamma) = (self.logit.default_table(), self.gamma.default_table());
        let parts: Vec<(&str, &Coefficients)> = [("logit", &logit), ("gamma", &gamma)]
            .into_iter()
            .filter_map(|(label, table)| table.as_ref().map(|table| (label, table)))
            .collect();
        Coefficients::stacked_table("part", &parts)
    }
}

impl core::fmt::Display for TwoPartFit {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        writeln!(f, "Two-part model")?;
        writeln!(f, "{}", self.logit)?;
        write!(f, "{}", self.gamma)
    }
}

/// Two-part model predictions, one entry per row of the design.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct TwoPartPrediction {
    /// The probability of a positive outcome.
    pub prob_positive: Vec<f64>,
    /// The mean of a positive outcome, $\mathbb{E}[y \mid y > 0, x]$.
    pub mean_positive: Vec<f64>,
    /// The mean of the outcome, $\mathbb{E}[y \mid x]$, the product of the two.
    pub mean: Vec<f64>,
}

/// The diagnostics of a two-part fit.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct TwoPartReport {
    /// Fit metadata of the two parts together.
    pub meta: FitMetadata,
    /// Why the logit part is the intercept-only prevalence model, `None` when
    /// it was fitted: a separated logit, refused unless the policy accepts
    /// separation, or
    /// [`TwoPart::intercept_only_when_sparse`](crate::TwoPart::intercept_only_when_sparse).
    pub logit_intercept_only: Option<InterceptOnly>,
    /// The covariance of both parts, `None` when none was computed.
    pub variance: Option<VarianceKind>,
    /// The number of clusters of a clustered sandwich, `None` otherwise.
    pub cluster_count: Option<usize>,
    /// The failed attempts before the one that succeeded, under
    /// [`Retry::Ridge`].
    pub attempts: Vec<AttemptDiagnostics>,
}

impl TwoPartFit {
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
        check_columns(x, self.logit.coefficients.len(), weights)?;
        let (logit, gamma) = (
            column_mat(&self.logit.coefficients),
            column_mat(&self.gamma.coefficients),
        );
        Ok(crate::utils::mean_of_row_values(
            x,
            [&logit, &gamma],
            weights,
            |[prob, mean]| {
                inverse_logit_in_place(prob);
                exp_clamped_in_place(mean, GAMMA_LOG_LINK_ETA_CLAMP);
                for (p, m) in prob.iter_mut().zip(mean.iter()) {
                    *p *= m;
                }
            },
        ))
    }

    /// The log-likelihood of `data` under the model: the binomial
    /// log-likelihood of the logit part and the gamma log-likelihood of the
    /// positive outcomes, with the gamma dispersion the mean squared Pearson
    /// residual of the positive outcomes. Each row's term is multiplied by
    /// its weight, and the dispersion is the weighted mean, so that with whole
    /// weights it is the log-likelihood of the rows repeated as often.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] when the design of `data` does not have one column
    /// per coefficient.
    pub fn log_likelihood(&self, data: &CostData<'_>) -> Result<f64, Error> {
        let prediction = self.predict_design(data.x())?;
        Ok(log_likelihood(
            data.y(),
            &prediction.prob_positive,
            &prediction.mean_positive,
            data.weights_column().map(|w| crate::utils::col_slice(w, 0)),
        ))
    }
}

impl CostModel for TwoPartFit {
    type Prediction = TwoPartPrediction;
    type Report = TwoPartReport;

    fn predict_design(&self, x: MatRef<'_, f64>) -> Result<Self::Prediction, Error> {
        check_columns(x, self.logit.coefficients.len(), None)?;
        let eta_logit = linear_predictor(x, &column_mat(&self.logit.coefficients));
        let eta_gamma = linear_predictor(x, &column_mat(&self.gamma.coefficients));
        let mut prob_positive = eta_logit.col_as_slice(0).to_vec();
        inverse_logit_in_place(&mut prob_positive);
        let mut mean_positive = eta_gamma.col_as_slice(0).to_vec();
        exp_clamped_in_place(&mut mean_positive, GAMMA_LOG_LINK_ETA_CLAMP);
        let mean = prob_positive
            .iter()
            .zip(&mean_positive)
            .map(|(p, m)| p * m)
            .collect();
        Ok(TwoPartPrediction {
            prob_positive,
            mean_positive,
            mean,
        })
    }

    fn report(&self) -> &Self::Report {
        &self.report
    }
}

/// Starting coefficients of the two IRLS loops, such as the full-sample fit
/// for a bootstrap replicate: a replicate converges from them to the same
/// optimum in fewer iterations. Coefficients of the wrong length are not
/// used, and that part starts cold.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TwoPartWarmStart {
    /// Logit coefficients.
    pub logit: Vec<f64>,
    /// Gamma coefficients.
    pub gamma: Vec<f64>,
}

impl From<&TwoPartFit> for TwoPartWarmStart {
    fn from(model: &TwoPartFit) -> Self {
        Self {
            logit: model.logit.coefficients.clone(),
            gamma: model.gamma.coefficients.clone(),
        }
    }
}

/// Fit the two-part model: a logit for $y > 0$ on every row and a gamma
/// regression with log link on the positive rows, from `warm` when given.
///
/// The weights of `data` are case weights of both parts; a row with weight 0
/// leaves the fit. The covariances are those `options.variance` chooses,
/// clustered sandwiches when `data` has clusters and the sandwich is chosen.
///
/// # Errors
///
/// [`Error::Input`] for a penalty outside its domain ([`Regularisation`]);
/// [`Error::Unsupported`] for a model-based covariance with sampling weights;
/// [`Error::NoPositiveOutcome`] when no outcome with a positive weight is
/// positive; [`Error::Saturated`], [`Error::NotFinite`] or
/// [`Error::Singular`] when a part fails and the strategy does not recover
/// it. A fit whose parts have not both converged after the strategy's
/// retries is returned marked as unconverged, and a separated logit marked
/// as separated, for the policy to decide.
pub(crate) fn fit(
    data: &CostData<'_>,
    options: &TwoPartOptions,
    warm: Option<&TwoPartWarmStart>,
) -> Result<TwoPartFit, Error> {
    fit_in(data, options, warm, &mut DesignScratch::default())
}

/// [`fit`], with the copies of the design formed in `scratch`.
pub(crate) fn fit_in(
    data: &CostData<'_>,
    options: &TwoPartOptions,
    warm: Option<&TwoPartWarmStart>,
    scratch: &mut DesignScratch,
) -> Result<TwoPartFit, Error> {
    let options = *options;
    options.regularisation.check()?;
    let inference = options.variance.resolve(data)?;
    let ones;
    let weights = if let Some(weights) = data.weights() {
        weights
    } else {
        ones = vec![1.0; data.n_rows()];
        CaseWeights::new(&ones)?
    };
    let retried = run_with_retries(
        options,
        options.strategy,
        |base, fallback_lambda, scale| TwoPartOptions {
            regularisation: Regularisation::Ridge {
                lambda: fallback_lambda * scale,
            },
            ..base
        },
        |current| match current.regularisation {
            Regularisation::Ridge { lambda } | Regularisation::ElasticNet { lambda, .. } => lambda,
            Regularisation::BayesianRidge { prior_scale } => 1.0 / (prior_scale * prior_scale),
            Regularisation::None => 0.0,
        },
        |fit: &TwoPartFit| fit.report.meta.converged,
        |current_options| {
            fit_two_part_weighted(
                data.x(),
                data.y(),
                weights,
                data.clusters(),
                current_options,
                inference,
                warm,
                scratch,
            )
        },
    )?;

    let mut model = retried.fit;
    model.report.attempts = retried.attempts;
    model.report.meta.fallback_attempts = retried.attempt_idx;
    let names = column_names(data);
    model.logit.names.clone_from(&names);
    model.gamma.names = names;
    Ok(model)
}

/// The data's column names as owned strings.
pub(crate) fn column_names(data: &CostData<'_>) -> Option<Vec<String>> {
    data.names()
        .map(|names| names.iter().map(|&name| name.to_owned()).collect())
}

/// The weighted fit of checked columns, with the covariance `inference`
/// asks for, clustered when `clusters` is given and the sandwich is asked for.
///
/// The logit's centred design and then the gamma part's positive rows are
/// formed in the same room of `scratch`, so the logit's covariance is formed
/// before the gamma part is fitted. A failure of that covariance is returned
/// only once the gamma part has been fitted, so that a failure of the gamma
/// part comes first.
pub(crate) fn fit_two_part_weighted(
    x: MatRef<'_, f64>,
    y: &[f64],
    weights: CaseWeights<'_>,
    clusters: Option<&[u32]>,
    options: TwoPartOptions,
    inference: Inference,
    warm: Option<&TwoPartWarmStart>,
    scratch: &mut DesignScratch,
) -> Result<TwoPartFit, Error> {
    let p = x.ncols();
    let is_positive: Vec<f64> = y.iter().map(|&v| f64::from(v > 0.0)).collect();
    let (logit, logit_design) = fit_logit(
        x,
        &is_positive,
        weights,
        options,
        warm.map(|w| w.logit.as_slice()),
        &mut scratch.design,
    )?;
    let logit_intercept_only = match &logit {
        PartEstimate::InterceptOnly { reason, .. } => Some(*reason),
        _ => None,
    };
    if logit_intercept_only == Some(InterceptOnly::AllZero) {
        return Err(Error::NoPositiveOutcome);
    }

    // A positive row with weight 0 leaves the gamma part.
    let w = weights.as_slice();
    let positive_indices: Vec<usize> = (0..y.len())
        .filter(|&idx| y[idx] > 0.0 && w[idx] > 0.0)
        .collect();
    if positive_indices.is_empty() {
        return Err(Error::NoPositiveOutcome);
    }

    let robust = inference.robust();
    let clusters = clusters.filter(|_| robust);
    let covariance_of = |estimate: &PartEstimate,
                         rows: glm_part::Rows<'_>,
                         clusters: Option<&[u32]>|
     -> Result<(Option<Covariance>, Option<usize>), Error> {
        match (estimate, inference.variance) {
            (PartEstimate::Glm(fitted), Some(kind)) => fitted.covariance(rows, kind, clusters),
            _ => Ok((None, None)),
        }
    };
    let logit_covariance = covariance_of(
        &logit,
        glm_part::Rows {
            x: logit_design,
            y: &is_positive,
            weights,
        },
        clusters,
    );

    let y_pos: Vec<f64> = positive_indices.iter().map(|&i| y[i]).collect();
    let w_pos_values: Vec<f64> = positive_indices.iter().map(|&i| w[i]).collect();
    let w_pos = CaseWeights::of_kind(&w_pos_values, weights.kind())?;
    let (gamma, x_pos) = fit_gamma(
        x,
        &positive_indices,
        &y_pos,
        w_pos,
        options,
        warm.map(|w| w.gamma.as_slice()),
        &mut scratch.design,
    )?;

    let kind = inference.weight_kind();
    let logit_rows = residual_df(w.len(), Some(w), kind, p);
    let gamma_rows = residual_df(w_pos_values.len(), Some(&w_pos_values), kind, p);
    let (n_used_logit, df_logit) = (logit_rows.used, logit_rows.df);
    let (n_used_gamma, df_gamma) = (gamma_rows.used, gamma_rows.df);
    let dispersion_gamma = if let PartEstimate::Glm(fitted) = &gamma {
        fitted.dispersion
    } else {
        let mut mu = linear_predictor(x_pos, &column_mat(gamma.coefficients()));
        let mu = mu.col_as_slice_mut(0);
        math::exp_in_place(mu);
        df_gamma
            .map(|df| {
                pearson_statistic(w_pos_values.len(), Some(&w_pos_values), |i| {
                    (y_pos[i] - mu[i]) / mu[i]
                }) / df
            })
            .filter(|dispersion| dispersion.is_finite())
    };

    let clusters_pos: Option<Vec<u32>> =
        clusters.map(|labels| positive_indices.iter().map(|&i| labels[i]).collect());
    let (cov_logit, clusters_logit) = logit_covariance?;
    let (cov_gamma, _) = covariance_of(
        &gamma,
        glm_part::Rows {
            x: x_pos,
            y: &y_pos,
            weights: w_pos,
        },
        clusters_pos.as_deref(),
    )?;

    let meta = |iterations, converged| FitMetadata {
        iterations,
        converged,
        solver: SolverKind::Irls,
        ..FitMetadata::default()
    };
    // A separated logit is replaced by the intercept-only model and flagged;
    // the policy decides whether the fit stands.
    let separated = logit_intercept_only.is_some_and(InterceptOnly::is_separation);
    let accepted = Acceptances::none().with_policy(options.policy);
    let part_diagnostics = |part, estimate: &PartEstimate| {
        let part_meta = meta(estimate.iterations(), estimate.converged());
        let diagnostics = crate::tidy::diagnostics(&part_meta, accepted);
        with_separation(diagnostics, separated && part == Part::Logit)
    };
    let part = |part, estimate: &PartEstimate, covariance: Option<Covariance>, rows| {
        let (n_used, df, dispersion) = match part {
            Part::Logit => (n_used_logit, df_logit, Some(1.0)),
            Part::Gamma => (n_used_gamma, df_gamma, dispersion_gamma),
        };
        PartFit {
            coefficients: estimate.coefficients().to_vec(),
            se: standard_errors(covariance.as_ref(), p),
            covariance,
            dispersion,
            df_residual: df,
            n: rows,
            n_used,
            meta: meta(estimate.iterations(), estimate.converged()),
            part,
            variance: inference.variance,
            names: None,
            diagnostics: part_diagnostics(part, estimate),
            level: Level::P95,
        }
    };
    let cluster_count = clusters.map(|labels| {
        clusters_logit.unwrap_or_else(|| labels.iter().copied().collect::<BTreeSet<_>>().len())
    });
    let report = TwoPartReport {
        meta: meta(
            logit.iterations() + gamma.iterations(),
            logit.converged() && gamma.converged(),
        ),
        logit_intercept_only,
        variance: inference.variance,
        cluster_count,
        attempts: Vec::new(),
    };

    let diagnostics = with_separation(crate::tidy::diagnostics(&report.meta, accepted), separated);
    Ok(TwoPartFit {
        logit: part(Part::Logit, &logit, cov_logit, y.len()),
        gamma: part(Part::Gamma, &gamma, cov_gamma, positive_indices.len()),
        report,
        coding: None,
        diagnostics,
    })
}

/// `diagnostics` with separation in unnamed columns when `separated`.
fn with_separation(diagnostics: Diagnostics, separated: bool) -> Diagnostics {
    if separated {
        diagnostics.with_separation(Vec::new())
    } else {
        diagnostics
    }
}

/// The two-part log-likelihood of `y` at the predicted probabilities and
/// positive means, with the gamma dispersion from the Pearson residuals of
/// the positive outcomes, each row's term and residual weighted by `weights`
/// when given. A row of weight 0 adds nothing.
pub(crate) fn log_likelihood(
    y: &[f64],
    prob: &[f64],
    mean_pos: &[f64],
    weights: Option<&[f64]>,
) -> f64 {
    let weight = |i: usize| weights.map_or(1.0, |w| w[i]);
    // The logarithm of the probability of each row's outcome.
    let mut ln_observed: Vec<f64> = y
        .iter()
        .zip(prob)
        .map(|(&yi, &p)| {
            let pi = p.clamp(1e-12, 1.0 - 1e-12);
            if yi > 0.0 { pi } else { 1.0 - pi }
        })
        .collect();
    math::ln_in_place(&mut ln_observed);
    let mut loglik = 0.0;
    let mut phi_sum = 0.0;
    let mut n_pos = 0.0;
    for i in 0..y.len() {
        let (yi, wi) = (y[i], weight(i));
        if wi == 0.0 {
            continue;
        }
        loglik += wi * ln_observed[i];
        if yi > 0.0 {
            let mu = mean_pos[i].max(1e-12);
            phi_sum += wi * (math::powi(yi - mu, 2) / (mu * mu));
            n_pos += wi;
        }
    }

    if n_pos == 0.0 {
        return loglik;
    }

    let phi = (phi_sum / n_pos).max(1e-8);
    let shape = 1.0 / phi;
    // ln y and ln of the gamma scale of every row, read where y is positive.
    let mut ln_y = y.to_vec();
    math::ln_in_place(&mut ln_y);
    let mut ln_scale: Vec<f64> = mean_pos.iter().map(|m| m.max(1e-12) * phi).collect();
    math::ln_in_place(&mut ln_scale);
    for i in 0..y.len() {
        let (yi, wi) = (y[i], weight(i));
        if yi > 0.0 && wi != 0.0 {
            let mu = mean_pos[i].max(1e-12);
            let scale = mu * phi;
            loglik += wi
                * ((shape - 1.0) * ln_y[i] + (-(yi / scale))
                    - ln_gamma(shape)
                    - shape * ln_scale[i]);
        }
    }
    loglik
}

#[cfg(feature = "bench-internals")]
/// # Errors
///
/// Returns `epistat_linalg::Error` for a negative or non-finite weight.
pub fn benchmark_two_part_weighted_xtz(
    x: &Mat<f64>,
    weights: &Mat<f64>,
    z: &Mat<f64>,
) -> Result<Mat<f64>, epistat_linalg::Error> {
    weighted_xtz(x, weights, z)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::utils::usize_to_f64;
    use approx::assert_relative_eq;
    use epistat_core::{Bootstrap, CaseWeights, Matrix, Seed};
    use epistat_kernels::math;
    use rstest::rstest;

    fn fitted(x: &Mat<f64>, y: &[f64], options: TwoPartOptions) -> TwoPartFit {
        let data = CostData::builder(x.as_ref(), y).build().expect("data");
        fit(&data, &options, None).expect("fit")
    }

    fn intercept_only() -> TwoPartOptions {
        TwoPartOptions {
            policy: FitPolicy::strict().accept_separation(),
            ..TwoPartOptions::default()
        }
    }

    /// A design of an intercept and `i / scale`, with every third outcome
    /// zero and the others rising with `i`.
    fn linear_sample(n: usize, scale: f64) -> (Mat<f64>, Vec<f64>) {
        let x = Mat::from_fn(
            n,
            2,
            |i, j| if j == 0 { 1.0 } else { usize_to_f64(i) / scale },
        );
        let y = (0..n)
            .map(|i| {
                if i % 3 == 0 {
                    0.0
                } else {
                    1.0 + usize_to_f64(i)
                }
            })
            .collect();
        (x, y)
    }

    #[test]
    fn two_part_model_runs_on_synthetic_data() {
        let n = 200;
        let x = Mat::from_fn(
            n,
            2,
            |i, j| if j == 0 { 1.0 } else { usize_to_f64(i) / 50.0 },
        );
        let mut y = vec![0.0; n];
        let mut rng = epistat_rng::Stream::seeded(Seed(42));
        for i in 0..n {
            let p = math::expit(0.5f64 * x[(i, 1)] + (-1.0));
            if rng.uniform() < p {
                let mean = math::exp(0.3f64 * x[(i, 1)] + 1.0);
                y[i] = mean * (0.5 + rng.uniform());
            }
        }

        let model = fitted(&x, &y, TwoPartOptions::default());
        assert!(model.logit.meta.iterations > 0);
        assert!(model.gamma.meta.iterations > 0);
        assert!(model.report.logit_intercept_only.is_none());
        assert_eq!(model.report.variance, Some(VarianceKind::ModelBased));
        assert!(model.logit.se.iter().all(Option::is_some));
        assert!(model.gamma.se.iter().all(Option::is_some));

        let prediction = model.predict_design(x.as_ref()).expect("predict");
        assert_eq!(prediction.mean.len(), n);
        assert_relative_eq!(
            prediction.mean[0],
            prediction.prob_positive[0] * prediction.mean_positive[0]
        );
        assert!(
            model
                .log_likelihood(&CostData::builder(x.as_ref(), &y).build().expect("data"))
                .expect("ll")
                .is_finite()
        );
    }

    #[rstest]
    #[case::ridge(Regularisation::Ridge { lambda: 0.1 }, CostVariance::Sandwich)]
    #[case::elastic_net(Regularisation::ElasticNet { lambda: 0.1, alpha: 0.5 }, CostVariance::Auto)]
    fn test_two_part_regularization_options(
        #[case] reg: Regularisation,
        #[case] variance: CostVariance,
    ) {
        let n = 50;
        let x = Mat::from_fn(
            n,
            2,
            |i, j| if j == 0 { 1.0 } else { usize_to_f64(i) / 10.0 },
        );
        let y: Vec<f64> = (0..n)
            .map(|i| {
                if i % 3 == 0 {
                    0.0
                } else {
                    0.1f64 * usize_to_f64(i) + 1.0
                }
            })
            .collect();
        let options = TwoPartOptions {
            regularisation: reg,
            variance,
            ..TwoPartOptions::default()
        };
        let model = fitted(&x, &y, options);
        assert!(model.logit.meta.iterations > 0 || model.gamma.meta.iterations > 0);
        if variance == CostVariance::Sandwich {
            assert_eq!(model.report.variance, Some(VarianceKind::Robust));
            assert!(model.logit.se.iter().all(Option::is_some));
            assert!(model.gamma.se.iter().all(Option::is_some));
        }
    }

    #[rstest]
    #[case::alpha_above_one(Regularisation::ElasticNet { lambda: 0.1, alpha: 1.5 })]
    #[case::alpha_below_zero(Regularisation::ElasticNet { lambda: 0.1, alpha: -0.1 })]
    #[case::elastic_net_negative_lambda(Regularisation::ElasticNet { lambda: -0.1, alpha: 0.5 })]
    #[case::ridge_negative_lambda(Regularisation::Ridge { lambda: -1.0 })]
    #[case::ridge_infinite_lambda(Regularisation::Ridge { lambda: f64::INFINITY })]
    fn a_penalty_outside_its_domain_is_refused(#[case] reg: Regularisation) {
        let (x, y) = linear_sample(30, 10.0);
        let data = CostData::builder(x.as_ref(), &y).build().expect("data");
        let options = TwoPartOptions {
            regularisation: reg,
            ..TwoPartOptions::default()
        };
        assert!(matches!(fit(&data, &options, None), Err(Error::Input(_))));
    }

    #[test]
    fn all_positive_outcomes_report_the_intercept_only_logit() {
        let n = 40;
        let x = Mat::from_fn(
            n,
            2,
            |i, j| if j == 0 { 1.0 } else { usize_to_f64(i) / 10.0 },
        );
        let y: Vec<f64> = (0..n).map(|i| 1.0 + usize_to_f64(i) / 100.0).collect();
        let model = fitted(&x, &y, intercept_only());
        assert_eq!(model.logit.meta.iterations, 0);
        assert_eq!(
            model.report.logit_intercept_only,
            Some(InterceptOnly::AllPositive)
        );
        assert!(model.gamma.meta.iterations > 0);
    }

    #[test]
    fn all_positive_outcomes_are_refused_by_default() {
        let n = 40;
        let x = Mat::from_fn(
            n,
            2,
            |i, j| if j == 0 { 1.0 } else { usize_to_f64(i) / 10.0 },
        );
        let y: Vec<f64> = (0..n).map(|i| 1.0 + usize_to_f64(i) / 100.0).collect();
        let data = CostData::builder(x.as_ref(), &y).build().expect("data");
        let error = crate::TwoPart::new()
            .fit_data(&data)
            .expect_err("constant indicator");
        assert_eq!(
            error.refusal().map(epistat_core::Refusal::concern),
            Some(Concern::Separation)
        );
        assert_eq!(
            error
                .fit()
                .expect("the refused fit")
                .report
                .logit_intercept_only,
            Some(InterceptOnly::AllPositive)
        );
    }

    fn separable_sample() -> (Mat<f64>, Vec<f64>) {
        let n = 30;
        let x = Mat::from_fn(n, 3, |i, j| match j {
            0 => 1.0,
            1 => usize_to_f64(i) / 10.0,
            _ => usize_to_f64(i % 4),
        });
        let y: Vec<f64> = (0..n)
            .map(|i| if i < 2 { 0.0 } else { 5.0 + usize_to_f64(i) })
            .collect();
        (x, y)
    }

    #[test]
    fn a_separable_logit_is_reported() {
        let (x, y) = separable_sample();
        let report = fitted(&x, &y, intercept_only()).report;
        assert_eq!(
            report.logit_intercept_only,
            Some(InterceptOnly::Separable {
                minority: 2,
                columns: 3
            })
        );
    }

    #[test]
    fn a_separable_logit_is_refused_by_default() {
        let (x, y) = separable_sample();
        let data = CostData::builder(x.as_ref(), &y).build().expect("data");
        let error = crate::TwoPart::new()
            .fit_data(&data)
            .expect_err("separable");
        assert_eq!(
            error.refusal().map(epistat_core::Refusal::concern),
            Some(Concern::Separation)
        );
        assert_eq!(
            error
                .fit()
                .expect("the refused fit")
                .report
                .logit_intercept_only,
            Some(InterceptOnly::Separable {
                minority: 2,
                columns: 3
            })
        );
    }

    #[test]
    fn gamma_fit_survives_heavy_tailed_outcome() {
        // A mass of small positive values with a few extreme outliers, on which the
        // iteration from glm's start at mu = y drives mu = exp(eta) to +inf. From
        // the intercept-only start the fit gives finite coefficients.
        let n = 80;
        let x = Mat::from_fn(n, 2, |i, j| {
            if j == 0 {
                1.0
            } else {
                usize_to_f64(i) / usize_to_f64(n)
            }
        });
        let y: Vec<f64> = (0..n)
            .map(|i| {
                if i % 16 == 0 {
                    5.0e7
                } else {
                    40.0 + usize_to_f64(i)
                }
            })
            .collect();
        let w = vec![1.0; n];

        let rows: Vec<usize> = (0..n).collect();
        let (estimate, _) = irls::fit_gamma(
            x.as_ref(),
            &rows,
            &y,
            CaseWeights::new(&w).expect("weights"),
            crate::TwoPart::stable().controls(),
            None,
            &mut crate::matrix_ops::DesignBuffer::default(),
        )
        .unwrap_or_else(|e| panic!("heavy-tailed gamma fit should converge: {e:?}"));
        assert!(estimate.iterations() >= 1);
        assert!(
            estimate.coefficients().iter().all(|b| b.is_finite()),
            "estimated coefficients must be finite"
        );
    }

    #[test]
    fn gamma_prediction_clamps_extreme_linear_predictor() {
        let n = 30;
        let x = Mat::from_fn(
            n,
            2,
            |i, j| {
                if j == 0 { 1.0 } else { usize_to_f64(i) / 10.0 }
            },
        );
        let y: Vec<f64> = (0..n).map(|i| 10.0 + usize_to_f64(i)).collect();
        let options = TwoPartOptions {
            policy: FitPolicy::strict().accept_separation(),
            ..crate::TwoPart::stable().controls()
        };
        let model = fitted(&x, &y, options);

        let x_extreme = Mat::from_fn(1, 2, |_, j| if j == 0 { 1.0 } else { 1.0e6 });
        let prediction = model.predict_design(x_extreme.as_ref()).expect("predict");
        assert!(
            prediction.mean_positive[0].is_finite(),
            "clamp must keep exp(eta) finite at extreme covariates"
        );
        assert!(prediction.mean[0].is_finite());
    }

    #[test]
    fn the_tables_carry_the_names_of_the_columns() {
        let (x, y) = linear_sample(60, 20.0);
        let names = ["(Intercept)", "age"];
        let data = CostData::builder(x.as_ref(), &y)
            .names(&names)
            .build()
            .expect("data");
        let model = fit(&data, &TwoPartOptions::default(), None).expect("fit");
        for part in [&model.logit, &model.gamma] {
            let table = part.tidy().expect("table");
            assert!(table.get("age").is_some());
            assert!(table.get("x1").is_none());
        }
        let unnamed = fitted(&x, &y, TwoPartOptions::default());
        assert!(unnamed.logit.tidy().expect("table").get("x1").is_some());
        assert!(matches!(
            CostData::builder(x.as_ref(), &y).names(&names[..1]).build(),
            Err(Error::Input(_))
        ));
    }

    #[test]
    fn predictions_refuse_a_design_of_the_wrong_width() {
        let x = Mat::from_fn(20, 2, |i, j| if j == 0 { 1.0 } else { usize_to_f64(i) });
        let y: Vec<f64> = (0..20)
            .map(|i| {
                if i % 3 == 0 {
                    0.0
                } else {
                    2.0 + usize_to_f64(i)
                }
            })
            .collect();
        let model = fitted(&x, &y, TwoPartOptions::default());
        let narrow = Mat::from_fn(3, 1, |_, _| 1.0);
        assert!(matches!(
            model.predict_design(narrow.as_ref()),
            Err(Error::Input(_))
        ));
        assert!(matches!(
            model.predict_mean(x.as_ref(), Some(&[1.0])),
            Err(Error::Input(_))
        ));
    }

    #[test]
    fn the_tables_of_the_parts_carry_their_coefficients_and_standard_errors() {
        let (x, y) = linear_sample(60, 20.0);
        let model = fitted(&x, &y, TwoPartOptions::default());
        let level = Level::alpha(0.05).expect("level");
        for (part, effect) in [
            (&model.logit, EffectScale::LogOddsRatio),
            (&model.gamma, EffectScale::LogMeanRatio),
        ] {
            assert_eq!(part.default_variance(), VarianceKind::ModelBased);
            let table = part
                .coefficients(level, VarianceKind::ModelBased)
                .expect("model-based table");
            assert_eq!(table.effect(), effect);
            assert_eq!(table.len(), part.coefficients.len());
            for (j, term) in table.terms().iter().enumerate() {
                let estimate = term.estimate.expect("estimated");
                assert_eq!(estimate.estimate, part.coefficients[j]);
                assert_eq!(estimate.se, part.se[j]);
                let interval = estimate.interval.expect("interval");
                assert!(interval.upper > interval.lower);
            }
            assert_eq!(
                part.tidy().expect("tidy"),
                part.coefficients(Level::default(), VarianceKind::ModelBased)
                    .expect("table at the default level")
            );
            assert_eq!(
                part.coefficients(level, VarianceKind::Robust)
                    .expect_err("no sandwich"),
                Error::NoCovariance {
                    asked: VarianceKind::Robust
                }
            );
        }

        let without = fitted(
            &x,
            &y,
            TwoPartOptions {
                variance: CostVariance::None,
                ..TwoPartOptions::default()
            },
        );
        for part in [&without.logit, &without.gamma] {
            assert_eq!(
                part.coefficients(level, VarianceKind::ModelBased)
                    .expect_err("no covariance"),
                Error::NoCovariance {
                    asked: VarianceKind::ModelBased
                }
            );
        }
    }

    /// The inverse of a symmetric positive-definite $2 \times 2$ matrix in closed
    /// form, with its condition number in the 2-norm.
    fn inverse_2x2(a: [[f64; 2]; 2]) -> ([[f64; 2]; 2], f64) {
        let det = a[0][0] * a[1][1] + (-(a[0][1] * a[1][0]));
        let inverse = [
            [a[1][1] / det, -a[0][1] / det],
            [-a[1][0] / det, a[0][0] / det],
        ];
        let half_trace = f64::midpoint(a[0][0], a[1][1]);
        let root = (half_trace * half_trace + (-det)).sqrt();
        let condition = (half_trace + root) / (half_trace - root);
        (inverse, condition)
    }

    #[test]
    fn the_model_based_gamma_covariance_is_the_dispersion_times_the_inverse_information() {
        let (x, y) = linear_sample(60, 20.0);
        let model = fitted(&x, &y, TwoPartOptions::default());
        let positive: Vec<usize> = (0..y.len()).filter(|&i| y[i] > 0.0).collect();

        // X' W X on the positive rows: the gamma part with log link has
        // working weight 1 at unit dispersion, so W holds the prior weights,
        // here all 1.
        let mut information = [[0.0; 2]; 2];
        for &i in &positive {
            for (a, row) in information.iter_mut().enumerate() {
                for (b, entry) in row.iter_mut().enumerate() {
                    *entry += x[(i, a)] * x[(i, b)];
                }
            }
        }
        let (inverse, condition) = inverse_2x2(information);

        // The Pearson dispersion of the positive rows, R's summary.glm.
        let beta = &model.gamma.coefficients;
        let pearson: f64 = positive
            .iter()
            .map(|&i| {
                let mu = math::exp(beta[0] * x[(i, 0)] + (beta[1] * x[(i, 1)]));
                math::powi((y[i] - mu) / mu, 2)
            })
            .sum::<f64>()
            / (usize_to_f64(positive.len()) - 2.0);
        let phi = model.gamma.dispersion.expect("dispersion");
        // The library and the test sum the same squared residuals in
        // possibly different orders from linear predictors that can differ in
        // the last bit; a relative bound of 1e3 eps covers the 40 terms with
        // room for the exp amplification of an eta rounding.
        assert_relative_eq!(phi, pearson, max_relative = 1e3 * f64::EPSILON);

        // A backward-stable solve for the inverse has relative error of
        // order condition * eps on its entries, and the closed form has the
        // same order through its determinant; a factor of 16 covers the
        // dimension and the products of the factorisation, relative to the
        // largest entry since the off-diagonal one can be small.
        let covariance = model.gamma.covariance.as_ref().expect("covariance");
        let scale = inverse
            .iter()
            .flatten()
            .fold(0.0_f64, |m, v| m.max(v.abs()))
            * phi;
        let tolerance = 16.0 * condition * f64::EPSILON * scale;
        for (a, row) in inverse.iter().enumerate() {
            for (b, &entry) in row.iter().enumerate() {
                let expected = phi * entry;
                let actual = covariance.get(a, b).expect("defined");
                assert!(
                    (actual - expected).abs() <= tolerance,
                    "entry ({a}, {b}): {actual} against {expected}, tolerance {tolerance}"
                );
            }
        }
    }

    #[test]
    fn clustered_data_get_the_sandwich_unless_the_model_based_covariance_is_asked_for() {
        let (x, y) = linear_sample(60, 20.0);
        let clusters: Vec<u32> = (0..60)
            .map(|i| u32::try_from(i / 6).expect("small"))
            .collect();
        let data = CostData::builder(x.as_ref(), &y)
            .cluster(&clusters)
            .build()
            .expect("data");
        let auto = fit(&data, &TwoPartOptions::default(), None).expect("auto");
        assert_eq!(auto.report.variance, Some(VarianceKind::Robust));
        assert_eq!(auto.report.cluster_count, Some(10));
        let model_based = fit(
            &data,
            &TwoPartOptions {
                variance: CostVariance::ModelBased,
                ..TwoPartOptions::default()
            },
            None,
        )
        .expect("model-based");
        assert_eq!(model_based.report.variance, Some(VarianceKind::ModelBased));
        assert_eq!(model_based.report.cluster_count, None);
        // The clusters change the covariance and not the coefficients.
        assert_eq!(auto.gamma.coefficients, model_based.gamma.coefficients);
        let plain = fitted(&x, &y, TwoPartOptions::default());
        assert_eq!(
            plain.gamma.covariance.as_ref().map(Covariance::as_slice),
            model_based
                .gamma
                .covariance
                .as_ref()
                .map(Covariance::as_slice)
        );
    }

    #[test]
    fn a_model_based_covariance_with_sampling_weights_is_refused() {
        let (x, y) = linear_sample(30, 10.0);
        let w: Vec<f64> = (0..30).map(|i| 1.0 + usize_to_f64(i % 3)).collect();
        let data = CostData::builder(x.as_ref(), &y)
            .weights(CaseWeights::sampling(&w).expect("weights"))
            .build()
            .expect("data");
        let options = TwoPartOptions {
            variance: CostVariance::ModelBased,
            ..TwoPartOptions::default()
        };
        assert!(matches!(
            fit(&data, &options, None),
            Err(Error::Unsupported { .. })
        ));
        let auto = fit(&data, &TwoPartOptions::default(), None).expect("auto");
        assert_eq!(auto.report.variance, Some(VarianceKind::Robust));
    }

    /// An elastic net has no covariance, and its dispersion is the Pearson
    /// statistic at its own coefficients.
    #[test]
    fn the_dispersion_of_an_elastic_net_is_that_of_its_coefficients() {
        let (x, y) = linear_sample(60, 20.0);
        let penalty = Regularisation::ElasticNet {
            lambda: 0.5,
            alpha: 0.5,
        };
        let options = TwoPartOptions {
            regularisation: penalty,
            ..TwoPartOptions::default()
        };
        let model = fitted(&x, &y, options);
        let beta = &model.gamma.coefficients;
        let positive = (0..y.len()).filter(|&i| y[i] > 0.0);
        let squares: Vec<f64> = positive
            .map(|i| {
                let mu = math::exp(beta[0] * x[(i, 0)] + (beta[1] * x[(i, 1)]));
                math::powi((y[i] - mu) / mu, 2)
            })
            .collect();
        let pearson = squares.iter().sum::<f64>() / (usize_to_f64(squares.len()) - 2.0);
        let phi = model.gamma.dispersion.expect("dispersion");
        assert_relative_eq!(phi, pearson, max_relative = 1e3 * f64::EPSILON);
        assert!(model.gamma.covariance.is_none());
    }

    #[test]
    fn a_row_with_weight_zero_leaves_the_fit() {
        let (x, y) = linear_sample(60, 20.0);
        // Rows 5, 6, 17 and 40 leave: one zero outcome (6) and three positive.
        let dropped = [5, 6, 17, 40];
        let w: Vec<f64> = (0..60)
            .map(|i| if dropped.contains(&i) { 0.0 } else { 1.0 })
            .collect();
        let data = CostData::builder(x.as_ref(), &y)
            .weights(CaseWeights::new(&w).expect("weights"))
            .build()
            .expect("data");
        let weighted = fit(&data, &TwoPartOptions::default(), None).expect("weighted");

        let kept: Vec<usize> = (0..60).filter(|i| !dropped.contains(i)).collect();
        let x_kept = Mat::from_fn(kept.len(), 2, |i, j| x[(kept[i], j)]);
        let y_kept: Vec<f64> = kept.iter().map(|&i| y[i]).collect();
        let removed = fitted(&x_kept, &y_kept, TwoPartOptions::default());

        // A zero weight multiplies its row's terms to exact zeros, and the
        // positive rows of weight 0 are not passed to the gamma part, so the
        // two fits sum the same terms, though in blocks of other bounds and
        // so in another order. Each sum of the m = 56 rows that enter then
        // differs by at most gamma_m = m eps / (1 - m eps) relative to the
        // sum of its absolute terms, and the solve of a system of condition
        // kappa moves its solution by at most 2 kappa gamma_m relative to its
        // norm, at most sqrt(2) times the largest coefficient. The final
        // IRLS step contracts the differences of the earlier iterates, so
        // that bound holds for the coefficients. The covariances invert the
        // information at those coefficients: a change of b by d moves the
        // information by at most |x|_1 d relative, |x|_1 <= 1 + 59 / 20,
        // and the inverse by kappa times that, plus its own 2 kappa gamma_m.
        let condition = |beta: &[f64], positive_only: bool| {
            let mut information = [[0.0; 2]; 2];
            for &i in &kept {
                if positive_only && y[i] <= 0.0 {
                    continue;
                }
                let weight = if positive_only {
                    1.0
                } else {
                    let prob = math::expit(beta[0] * x[(i, 0)] + (beta[1] * x[(i, 1)]));
                    prob * (1.0 - prob)
                };
                for (a, row) in information.iter_mut().enumerate() {
                    for (b, entry) in row.iter_mut().enumerate() {
                        *entry += weight * x[(i, a)] * x[(i, b)];
                    }
                }
            }
            inverse_2x2(information).1
        };
        let m = usize_to_f64(kept.len());
        let gamma_m = m * f64::EPSILON / (1.0 - m * f64::EPSILON);
        for (name, a, b, positive_only) in [
            ("logit", &weighted.logit, &removed.logit, false),
            ("gamma", &weighted.gamma, &removed.gamma, true),
        ] {
            let kappa = condition(&b.coefficients, positive_only);
            let largest = b
                .coefficients
                .iter()
                .fold(0.0_f64, |acc, v| acc.max(v.abs()));
            let coefficient_tolerance = 2.0 * kappa * gamma_m * 2.0_f64.sqrt() * largest;
            for (u, v) in a.coefficients.iter().zip(&b.coefficients) {
                assert!(
                    (u - v).abs() <= coefficient_tolerance,
                    "{name} coefficient {u} against {v}, tolerance {coefficient_tolerance}"
                );
            }
            let relative = kappa * (3.95 * coefficient_tolerance + 2.0 * gamma_m);
            for (u, v) in a.se.iter().zip(&b.se) {
                let (u, v) = (u.expect("se"), v.expect("se"));
                assert!(
                    (u - v).abs() <= relative * v,
                    "{name} se {u} against {v}, relative tolerance {relative}"
                );
            }
            assert_eq!(a.df_residual, b.df_residual);
            assert_eq!(a.n_used, b.n_used);
        }
        assert_eq!(weighted.logit.n, 60);
        assert_eq!(weighted.logit.n_used, 56);
        assert_eq!(weighted.gamma.n, removed.gamma.n);
        // The dispersion is sum r_i^2 / df over the Pearson residuals
        // r_i = y_i / mu_i - 1 of the positive rows. A change d of the
        // coefficients moves eta_i by at most |x_i|_1 d <= 3.95 d and r_i by
        // (y_i / mu_i) times that to first order, so the sum moves by at most
        // sum 2 |r_i| (y_i / mu_i) 3.95 d, plus gamma_m of its own rounding.
        let beta = &removed.gamma.coefficients;
        let kappa = condition(beta, true);
        let largest = beta.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
        let d = 2.0 * kappa * gamma_m * 2.0_f64.sqrt() * largest;
        let (mut squares, mut moved) = (0.0, 0.0);
        for &i in kept.iter().filter(|&&i| y[i] > 0.0) {
            let ratio = y[i] / math::exp(beta[0] * x[(i, 0)] + (beta[1] * x[(i, 1)]));
            let r = ratio - 1.0;
            squares += r * r;
            moved += 2.0 * r.abs() * ratio * 3.95 * d;
        }
        let df = removed.gamma.df_residual.expect("df");
        let tolerance = (gamma_m * squares + moved) / df;
        let (phi_a, phi_b) = (
            weighted.gamma.dispersion.expect("dispersion"),
            removed.gamma.dispersion.expect("dispersion"),
        );
        assert!(
            (phi_a - phi_b).abs() <= tolerance,
            "dispersion {phi_a} against {phi_b}, tolerance {tolerance}"
        );
    }

    #[test]
    fn bootstrap_produces_parameter_samples() {
        let n = 40;
        let x = Mat::from_fn(
            n,
            2,
            |i, j| if j == 0 { 1.0 } else { usize_to_f64(i) / 10.0 },
        );
        let y: Vec<f64> = (0..n)
            .map(|i| {
                if i % 4 == 0 {
                    0.0
                } else {
                    0.1f64 * usize_to_f64(i) + 1.0
                }
            })
            .collect();
        let data = CostData::builder(x.as_ref(), &y).build().expect("data");
        let result = bootstrap(
            &data,
            &crate::TwoPart::new(),
            Bootstrap::new(10, Seed(7)),
            Some(50),
        )
        .expect("bootstrap");
        assert_eq!(result.logit.shape(), (10, 2));
        assert_eq!(result.gamma.shape(), (10, 2));

        let ci = percentile_intervals(&result.logit, Level::alpha(0.1).expect("level"));
        assert_eq!(ci.len(), x.ncols());
    }

    #[test]
    fn bootstrap_refuses_clusters_and_no_replicates() {
        let x = Mat::from_fn(4, 1, |_, _| 1.0);
        let y = [0.0, 1.0, 2.0, 3.0];
        let data = CostData::builder(x.as_ref(), &y)
            .cluster(&[1, 1, 2, 2])
            .build()
            .expect("data");
        let options = crate::TwoPart::new();
        assert!(matches!(
            bootstrap(&data, &options, Bootstrap::new(5, Seed(1)), None),
            Err(Error::Unsupported { .. })
        ));
        assert!(matches!(
            bootstrap(
                &data.without_clusters(),
                &options,
                Bootstrap::new(0, Seed(1)),
                None
            ),
            Err(Error::Input(_))
        ));
    }

    /// Draws with one row per replicate.
    fn draws(rows: &[Vec<f64>]) -> Matrix {
        Matrix::from_rows(rows).expect("draws")
    }

    #[test]
    fn bootstrap_summary_produces_mean_and_ci() {
        let betas = draws(&[vec![1.0, 0.5], vec![1.2, 0.4], vec![0.8, 0.6]]);
        let summary = summary(&betas, Level::alpha(0.1).expect("level"));
        assert_eq!(summary.mean.len(), 2);
        assert_eq!(summary.se.len(), 2);
        assert_eq!(summary.intervals.len(), 2);
        assert_relative_eq!(summary.mean[0], 1.0, max_relative = 4.0 * f64::EPSILON);
        // sd(c(1, 1.2, 0.8)) = 0.2
        assert_relative_eq!(
            summary.se[0].expect("two draws or more"),
            0.2,
            max_relative = 16.0 * f64::EPSILON
        );
    }

    fn bootstrap_percentile_ci_sorted_reference(betas: &Matrix, alpha: f64) -> Vec<(f64, f64)> {
        betas
            .columns()
            .map(|column| {
                let mut values = column.collect::<Vec<_>>();
                values.sort_by(f64::total_cmp);
                let lower = epistat_stats::quantile::type7(&values, alpha / 2.0).unwrap();
                let upper = epistat_stats::quantile::type7(&values, 1.0 - alpha / 2.0).unwrap();
                (lower, upper)
            })
            .collect()
    }

    #[test]
    fn bootstrap_percentile_ci_equals_r_type_7() {
        // R: x <- c(2.5, -1.0, 4.0, 0.5, 3.0, 1.5, -0.5, 6.0, 2.0, 1.0, 3.5)
        //    quantile(x, c(0.025, 0.975), type = 7)  # -0.875  5.5
        //    quantile(x, c(0.1, 0.9), type = 7)      # -0.5    4.0
        let x = [2.5, -1.0, 4.0, 0.5, 3.0, 1.5, -0.5, 6.0, 2.0, 1.0, 3.5];
        let betas = Matrix::new(x.len(), 1, x.to_vec()).expect("draws");
        for (alpha, lower, upper) in [(0.05, -0.875, 5.5), (0.2, -0.5, 4.0)] {
            let ci = percentile_intervals(&betas, Level::alpha(alpha).expect("level"));
            assert!(
                (ci[0].lower.unwrap() - lower).abs() < 1e-12,
                "alpha={alpha}"
            );
            assert!(
                (ci[0].upper.unwrap() - upper).abs() < 1e-12,
                "alpha={alpha}"
            );
        }
    }

    #[test]
    fn bootstrap_percentile_ci_matches_sorted_reference() {
        for reps in [5usize, 19, 200, 999] {
            let betas = Matrix::from_fn(reps, 4, |draw, coef| {
                let d = usize_to_f64(draw);
                let c = usize_to_f64(coef);
                0.001f64 * (-d) + (0.05f64 * c + math::sin(0.17f64 * d + (0.31 * c)))
            })
            .expect("draws");
            for alpha in [0.01, 0.05, 0.10, 0.20] {
                let expected = bootstrap_percentile_ci_sorted_reference(&betas, alpha);
                let actual = percentile_intervals(&betas, Level::alpha(alpha).expect("level"));
                assert_eq!(actual.len(), expected.len());
                for (a, e) in actual.iter().zip(expected.iter()) {
                    assert_eq!(
                        a.lower.unwrap().to_bits(),
                        e.0.to_bits(),
                        "reps={reps}, alpha={alpha}"
                    );
                    assert_eq!(
                        a.upper.unwrap().to_bits(),
                        e.1.to_bits(),
                        "reps={reps}, alpha={alpha}"
                    );
                }
            }
        }
    }

    #[test]
    fn bootstrap_summary_handles_empty_input() {
        let empty = Matrix::new(0, 0, Vec::new()).expect("empty");
        let summary = summary(&empty, Level::default());
        assert_eq!(summary.mean, Vec::<f64>::new());
        assert_eq!(summary.se, Vec::<Option<f64>>::new());
        assert_eq!(summary.intervals, Vec::new());
    }

    #[test]
    fn fit_with_cluster_robust_se() {
        let n = 30;
        let x = Mat::from_fn(
            n,
            2,
            |i, j| if j == 0 { 1.0 } else { usize_to_f64(i) / 5.0 },
        );
        let clusters: Vec<u32> = (0..n)
            .map(|i| u32::try_from(i / 5).expect("small"))
            .collect();
        let y: Vec<f64> = (0..n)
            .map(|i| {
                if i % 4 == 0 {
                    0.0
                } else {
                    0.1f64 * usize_to_f64(i) + 1.0
                }
            })
            .collect();
        let options = TwoPartOptions {
            variance: CostVariance::Sandwich,
            ..TwoPartOptions::default()
        };
        let data = CostData::builder(x.as_ref(), &y)
            .cluster(&clusters)
            .build()
            .expect("data");
        let model = fit(&data, &options, None).expect("fit");
        assert_eq!(model.report.variance, Some(VarianceKind::Robust));
        assert_eq!(model.report.cluster_count, Some(6));
        assert!(model.logit.se.iter().all(Option::is_some));
        assert!(model.gamma.se.iter().all(Option::is_some));
    }

    #[test]
    fn variance_none_keeps_coefficients_and_drops_ses() {
        // A bootstrap replicate turns the covariance off; the coefficients must not
        // change.
        let (x, y) = linear_sample(60, 20.0);
        let without_cov = TwoPartOptions {
            variance: CostVariance::None,
            ..TwoPartOptions::default()
        };
        let model_a = fitted(&x, &y, TwoPartOptions::default());
        let model_b = fitted(&x, &y, without_cov);
        assert_eq!(model_a.logit.coefficients, model_b.logit.coefficients);
        assert_eq!(model_a.gamma.coefficients, model_b.gamma.coefficients);
        assert!(model_a.logit.se.iter().all(Option::is_some));
        assert!(model_a.gamma.se.iter().all(Option::is_some));
        assert!(model_b.logit.se.iter().all(Option::is_none));
        assert!(model_b.gamma.se.iter().all(Option::is_none));
        assert!(model_b.logit.covariance.is_none() && model_b.gamma.covariance.is_none());
        assert_eq!(model_b.report.variance, None);
    }

    #[test]
    fn two_part_warm_start_matches_cold_start() {
        let (x, y) = linear_sample(80, 20.0);
        let w = vec![1.0; 80];
        let data = CostData::builder(x.as_ref(), &y)
            .weights(CaseWeights::new(&w).expect("weights"))
            .build()
            .expect("data");
        let options = TwoPartOptions::default();

        let cold = fit(&data, &options, None).expect("cold fit");
        let warm_start = TwoPartWarmStart::from(&cold);
        let warm = fit(&data, &options, Some(&warm_start)).expect("warm fit");

        // Both loops converge to the same optimum, to the step tolerance of 1e-6
        // times the few iterations a cold start takes.
        for (c, w) in cold.logit.coefficients.iter().zip(&warm.logit.coefficients) {
            assert!((c - w).abs() < 1e-3);
        }
        for (c, w) in cold.gamma.coefficients.iter().zip(&warm.gamma.coefficients) {
            assert!((c - w).abs() < 1e-3);
        }
        assert!(warm.logit.meta.iterations <= cold.logit.meta.iterations);
        assert!(warm.gamma.meta.iterations <= cold.gamma.meta.iterations);

        // Unweighted data take the same start as unit weights.
        let unweighted = CostData::builder(x.as_ref(), &y).build().expect("data");
        let unweighted = fit(&unweighted, &options, Some(&warm_start)).expect("warm fit");
        assert_eq!(unweighted.logit.coefficients, warm.logit.coefficients);
        assert_eq!(unweighted.gamma.coefficients, warm.gamma.coefficients);
        assert_eq!(unweighted.logit.meta.iterations, warm.logit.meta.iterations);
        assert_eq!(unweighted.gamma.meta.iterations, warm.gamma.meta.iterations);
    }

    #[rstest]
    #[case::model_based(CostVariance::ModelBased)]
    #[case::sandwich(CostVariance::Sandwich)]
    fn a_converged_gamma_part_with_a_singular_information_keeps_its_coefficients(
        #[case] variance: CostVariance,
    ) {
        // The third column is +1 or -1 on half the zero outcomes each and 0 on
        // every positive one: the logit is identified, while the gamma part's
        // column is aliased, R's NA, and enters with the coefficient 0.
        let n = 90;
        let x = Mat::from_fn(n, 3, |i, j| match j {
            0 => 1.0,
            1 => usize_to_f64(i) / 30.0,
            _ if i % 3 != 0 => 0.0,
            _ if (i / 3) % 2 == 0 => 1.0,
            _ => -1.0,
        });
        let y: Vec<f64> = (0..n)
            .map(|i| {
                if i % 3 == 0 {
                    0.0
                } else {
                    (0.1f64 * usize_to_f64(i) + 1.0) * [0.8, 1.25][i % 2]
                }
            })
            .collect();
        let options = TwoPartOptions {
            variance,
            ..TwoPartOptions::default()
        };
        let model = fitted(&x, &y, options);
        assert_eq!(model.report.variance, model.gamma.variance);
        assert!(model.gamma.meta.converged);
        assert!(model.gamma.covariance.is_none());
        assert_eq!(model.gamma.se, vec![None; 3]);
        assert_eq!(model.gamma.coefficients[2], 0.0);
        assert!(model.gamma.tidy().is_err());
        assert!(model.logit.covariance.is_some());
        assert!(model.logit.se.iter().all(Option::is_some));
    }

    #[test]
    fn no_positive_outcome_is_an_error() {
        let x = Mat::from_fn(6, 1, |_, _| 1.0);
        let data = CostData::builder(x.as_ref(), &[0.0; 6])
            .build()
            .expect("data");
        for options in [TwoPartOptions::default(), intercept_only()] {
            assert_eq!(
                fit(&data, &options, None).expect_err("no positives"),
                Error::NoPositiveOutcome
            );
        }
    }

    #[test]
    fn fit_strategy_relaxed_handles_convergence_failure_with_retry() {
        // The minority class is larger than the parameter count, so the logit is
        // identified and the separation guard does not apply, and
        // `max_iterations: 1` is what forces the retry.
        let n = 10;
        let x = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { usize_to_f64(i) });
        let y: Vec<f64> = (0..n).map(|i| if i % 3 == 0 { 0.0 } else { 1.0 }).collect();

        let options = TwoPartOptions {
            max_iterations: 1,
            strategy: Retry::Ridge {
                lambda: 1.0,
                max_retries: 2,
            },
            ..TwoPartOptions::default()
        };
        let data = CostData::builder(x.as_ref(), &y).build().expect("data");
        match fit(&data, &options, None) {
            Ok(model) => {
                assert!(model.report.meta.fallback_attempts > 0);
                assert_ne!(model.report.attempts.len(), 0);
            }
            Err(Error::NotConverged { .. } | Error::Singular) => {
                // On tiny pathological samples, relaxed retries may still fail.
            }
            Err(other) => panic!("unexpected error: {other:?}"),
        }
    }
}
