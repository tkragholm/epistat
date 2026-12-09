//! Comparison, cross-validation and selection of the cost models.
//!
//! [`Compare`] fits the two-part model, the Tweedie model and the log-normal
//! model to one sample and reports, for each, in-sample metrics, information
//! criteria and $K$-fold cross-validated metrics, with the Tweedie powers ranked
//! on their own. [`CrossValidate`] runs the cross-validation alone and
//! [`select`] fits a grid of Tweedie powers and the log-normal model, with the
//! classic Park test \[1, 2\]. Each names the models by [`Candidate`].
//!
//! [`Compare`] and [`CrossValidate`] read the outcome, the covariates, the
//! weights and the clusters from a table by the names their setters give, as
//! the model specifications do, and every model is fitted with those roles;
//! `fit_data` takes the same data given as numbers.
//!
//! # What is compared with what
//!
//! The two-part and Tweedie models predict the mean of the outcome over every
//! row, $\mathbb{E}[y \mid x]$; the log-normal model is fitted to the positive
//! outcomes and predicts their mean, $\mathbb{E}[y \mid y > 0, x]$. Its metrics are those of the
//! positive rows, reported apart ([`ModelComparison::lognormal`],
//! [`CrossValidation::lognormal_metrics`]), and it is not ranked with the
//! models of $\mathbb{E}[y \mid x]$: scoring it against every row, zeros included, would
//! penalise it for a quantity it does not predict.
//!
//! An information criterion compares models of one likelihood only
//! ([`Likelihood`]): the two-part likelihood, the Tweedie quasi-likelihood
//! and the log-normal likelihood of the positive rows are not on one scale.
//! [`select`] recommends a Tweedie power by them.
//!
//! # Metrics
//!
//! For outcomes $y_i$ and predicted means $m_i$ on $n$ rows, unweighted,
//!
//! $$
//! \begin{aligned}
//! \mathrm{RMSE} &= \sqrt{\frac{1}{n} \sum_i (y_i - m_i)^2}, & \mathrm{MAE} &= \frac{1}{n} \sum_i \lvert y_i - m_i \rvert, \cr
//! \mathrm{RMSLE} &= \sqrt{\frac{1}{n} \sum_i \left( \log(1 + y_i) - \log(1 + m_i) \right)^2}, & R^2 &= 1 - \frac{\mathrm{SSE}}{\mathrm{SST}} = 1 - \frac{\sum_i (y_i - m_i)^2}{\sum_i (y_i - \bar y)^2},
//! \end{aligned}
//! $$
//!
//! with a negative $y_i$ or $m_i$ taken as 0 in the RMSLE, and a deviance: the
//! Tweedie deviance $D$ for a Tweedie model and the mean squared error
//! $\mathrm{RMSE}^2$ otherwise. $R^2$, the field `r2`, is `None` when the
//! outcome does not vary, where $\mathrm{SST}$ is 0 and the ratio is
//! undefined.
//!
//! The cross-validated metrics are the means of the fold metrics, except
//! `r2`, which is the mean over the folds where it is defined and `None` when
//! no fold has one, as caret's `na.rm = TRUE`. A fold whose held-out outcome
//! is constant, as a fold of zero costs can be, has no `r2`; counting it as 0
//! would pull the mean toward 0 and could let a fit whose other folds failed
//! pass the ranking guard. [`CrossValidation::constant_folds`] and
//! [`ModelComparison::constant_folds`] count those folds.
//!
//! # Information criteria
//!
//! $$
//! \mathrm{AIC} = 2k - 2\ell, \qquad \mathrm{BIC} = k \log n - 2\ell,
//! $$
//!
//! with $\ell$ the log-likelihood, $k$ the number of coefficients (twice the
//! columns for the two-part model) and $n$ the rows. The Tweedie
//! log-likelihood is the quasi-likelihood $-D / 2$, the log-normal one is that
//! of the positive outcomes, with $n$ the positive rows that entered the fit,
//! and the two-part one is the binomial plus the gamma log-likelihood at the
//! moment estimate of the dispersion. With weights $w_i$ each is
//! $\ell = \sum_i w_i \ell_i$, the dispersion and the deviance weighted too,
//! as R's `logLik` of a weighted `glm`, so that whole weights give the
//! log-likelihood of the rows repeated as often; $n$ stays the rows.
//!
//! # Folds
//!
//! The rows, or, when the data carry clusters and the options keep
//! [`FoldRule::Clusters`], the clusters, are dealt to the folds in a random
//! order by [`epistat_rng::Folds`], so that the rows of one cluster are
//! never both fitted and scored in one fold; splitting a cluster would make
//! the cross-validated metrics optimistic. The folds' sizes, in rows or
//! clusters, differ by at most one, and none is empty.
//!
//! # Weights
//!
//! Every fit uses the weights and clusters of the data, and the information
//! criteria use the weights. The metrics are unweighted.
//!
//! # References
//!
//! 1. Park RE. Estimation with heteroscedastic error terms. Econometrica.
//!    1966;34(4):888.
//! 2. Manning WG, Mullahy J. Estimating log models: to transform or not to
//!    transform? J Health Econ. 2001;20(4):461-94.
//!    doi:10.1016/S0167-6296(01)00086-8

use epistat_core::role::Weights;
use epistat_core::{Acceptances, CaseWeights, Diagnostics, Missing, Table, WeightKind, check};
use epistat_linalg::design::{Intercept, Terms};
use epistat_linalg::{Mat, MatRef};
use epistat_rng::Folds;
use epistat_stats::likelihood;
use rayon::prelude::*;

use crate::bind::Roles;
use crate::data::{CostData, column};
use crate::fit::{CostModel, converged};
use crate::lognormal::{
    LogNormalFit, LogNormalOptions, log_likelihood as lognormal_log_likelihood,
};
use crate::matrix_ops::{select_rows_ref, select_values_ref};
use crate::spec::{LogNormal, Tweedie, TwoPart};
use crate::tweedie::{
    TweedieFit, TweedieOptions, deviance as tweedie_deviance, fit_tweedie,
    quasi_log_likelihood as tweedie_quasi_log_likelihood,
};
use crate::two_part::{TwoPartFit, log_likelihood as two_part_log_likelihood};
use crate::utils::column_mat;
use crate::variance::CostVariance;
use crate::{Error, lognormal, tweedie, two_part};
use epistat_core::Seed;

/// A model [`Compare`] and [`CrossValidate`] can include, the
/// [`candidates`](Compare::candidates) setter's values.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum CandidateModel {
    /// The two-part model, with its elastic-net variant when that is set.
    TwoPart,
    /// The Tweedie model.
    Tweedie,
    /// The log-normal model with smearing.
    LogNormal,
}

impl CandidateModel {
    /// The three models.
    pub const ALL: [Self; 3] = [Self::TwoPart, Self::Tweedie, Self::LogNormal];
}

impl Compare {
    /// Whether `model` is among the candidates.
    fn includes(&self, model: CandidateModel) -> bool {
        self.candidates.contains(&model)
    }
}

impl CrossValidate {
    /// Whether `model` is among the candidates.
    fn includes(&self, model: CandidateModel) -> bool {
        self.candidates.contains(&model)
    }

    /// The Tweedie powers cross-validated: none without
    /// [`CandidateModel::Tweedie`].
    fn powers(&self) -> &[f64] {
        if self.includes(CandidateModel::Tweedie) {
            &self.tweedie_powers
        } else {
            &[]
        }
    }
}

/// A model the comparison fits.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Candidate {
    /// The two-part model.
    TwoPart,
    /// The two-part model with the elastic-net options.
    TwoPartElasticNet,
    /// The Tweedie model at a power.
    Tweedie {
        /// The power.
        power: f64,
    },
    /// The log-normal model with smearing.
    LogNormal,
}

impl Candidate {
    /// A short label: `"two_part"`, `"two_part_elastic_net"`, `"tweedie p=1.5"`
    /// with the power to one decimal, or `"lognormal"`.
    #[must_use]
    pub fn label(&self) -> String {
        match self {
            Self::TwoPart => "two_part".to_string(),
            Self::TwoPartElasticNet => "two_part_elastic_net".to_string(),
            Self::Tweedie { power } => format!("tweedie p={power:.1}"),
            Self::LogNormal => "lognormal".to_string(),
        }
    }
}

/// Goodness-of-fit metrics, as the [module](self) defines them.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModelFitMetrics {
    /// Root mean squared error.
    pub rmse: f64,
    /// Mean absolute error.
    pub mae: f64,
    /// Root mean squared log error (log1p scale).
    pub rmsle: f64,
    /// Coefficient of determination, `None` when the outcome does not vary,
    /// where it is undefined. Cross-validated, the mean over the folds where
    /// it is defined.
    pub r2: Option<f64>,
    /// The Tweedie deviance, or the mean squared error.
    pub deviance: f64,
}

/// The information criteria of a fitted model.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InformationCriteria {
    /// The log-likelihood.
    pub loglik: f64,
    /// Akaike's information criterion, $2k - 2\ell$.
    pub aic: f64,
    /// The Bayesian information criterion, $k \log n - 2\ell$.
    pub bic: f64,
}

/// The metrics of one model.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct ModelScore {
    /// The model.
    pub candidate: Candidate,
    /// The fit metrics.
    pub metrics: ModelFitMetrics,
}

/// The likelihood an information criterion is formed from. Criteria of
/// different likelihoods are not comparable.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Likelihood {
    /// The binomial likelihood of the logit part plus the gamma likelihood of
    /// the positive outcomes, on every row.
    TwoPart,
    /// The Tweedie quasi-likelihood $-D / 2$, on every row.
    TweedieQuasi,
    /// The normal likelihood of $\log y$ with its Jacobian, on the positive
    /// rows only.
    LogNormalPositive,
}

/// How [`CrossValidate`] cuts its folds.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum FoldRule {
    /// Whole clusters to folds when the data carry clusters, rows otherwise.
    #[default]
    Clusters,
    /// Rows to folds, a cluster's rows split between folds.
    Rows,
}

/// The information criteria of one model.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct ModelInformationCriteria {
    /// The model.
    pub candidate: Candidate,
    /// The likelihood of the criteria; only rows of one likelihood compare.
    pub likelihood: Likelihood,
    /// The log-likelihood, a quasi-likelihood for Tweedie.
    pub loglik: f64,
    /// Akaike's information criterion.
    pub aic: f64,
    /// The Bayesian information criterion.
    pub bic: f64,
}

/// A Tweedie power with its cross-validated metrics and in-sample criteria.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct TweedieRankingRow {
    /// The Tweedie power.
    pub power: f64,
    /// The cross-validated metrics.
    pub metrics: ModelFitMetrics,
    /// Akaike's information criterion in the full sample, `None` when the
    /// full-sample fit at this power failed.
    pub aic: Option<f64>,
    /// The Bayesian information criterion in the full sample, as `aic`.
    pub bic: Option<f64>,
}

/// A Tweedie fit at one power with its in-sample metrics.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct TweedieCandidate {
    /// The Tweedie power.
    pub power: f64,
    /// The fitted model.
    pub model: TweedieFit,
    /// In-sample metrics.
    pub metrics: ModelFitMetrics,
    /// Information criteria from the quasi-likelihood.
    pub information_criteria: InformationCriteria,
}

/// The log-normal fit with its in-sample metrics.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct LogNormalCandidate {
    /// The fitted model.
    pub model: LogNormalFit,
    /// In-sample metrics on the positive outcomes, `None` without one.
    pub metrics: Option<ModelFitMetrics>,
    /// Information criteria on the positive outcomes.
    pub information_criteria: InformationCriteria,
}

/// The cross-validated metrics of one Tweedie power.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct TweedieCvCandidate {
    /// The Tweedie power.
    pub power: f64,
    /// Cross-validated metrics.
    pub metrics: ModelFitMetrics,
}

/// The models [`Compare`] fitted to the full sample.
#[non_exhaustive]
#[derive(Debug, Clone, Default)]
pub struct ComparisonModels {
    /// The two-part model.
    pub two_part: Option<TwoPartFit>,
    /// The two-part model with the elastic-net options, when they were given.
    pub two_part_elastic_net: Option<TwoPartFit>,
    /// The Tweedie model at the comparison's power.
    pub tweedie: Option<TweedieFit>,
    /// The log-normal model.
    pub lognormal: Option<LogNormalFit>,
}

epistat_core::spec! {
    /// A comparison of the two-part, Tweedie and log-normal models of one
    /// cost: in-sample metrics, information criteria and cross-validated
    /// metrics over folds dealt from a seed.
    ///
    /// The outcome, covariates, weights and clusters are the comparison's
    /// own roles, read from the table as [`TwoPart`] reads them. The seed
    /// has no default; the controls of each model are those of its
    /// specification, whose roles and starting values the comparison does
    /// not read. Each Tweedie fit takes its power from
    /// [`tweedie_powers`](Self::tweedie_powers), the comparison's model
    /// 1.5 when listed, else the first.
    #[derive(Clone, Debug, PartialEq)]
    pub struct Compare {
        required {
            /// The seed of the fold assignment.
            seed / get_seed: Seed, r "seed";
        }
        optional {
            /// The covariates of every model.
            terms / get_terms: Terms as into = Terms::new(), r "formula";
            /// Whether the design has a column of ones.
            intercept / get_intercept: Intercept = Intercept::Included, r "formula";
            /// What a null in a column the comparison reads does.
            missing / get_missing: Missing = Missing::Error, r "na.action";
            /// The Tweedie powers to fit.
            tweedie_powers / get_tweedie_powers: Vec<f64> as into = vec![1.2, 1.5, 1.8], r _;
            /// The controls of the two-part fit.
            two_part / get_two_part: TwoPart = TwoPart::new(), r _;
            /// The controls of the Tweedie fits.
            tweedie / get_tweedie: Tweedie = Tweedie::new(1.5), r _;
            /// The controls of the log-normal fit.
            lognormal / get_lognormal: LogNormal = LogNormal::new(), r _;
            /// The number of folds, at least 2 and at most the number of
            /// units, rows or clusters, which are dealt to the folds in a
            /// random order.
            folds / get_folds: usize = 5, r "K";
            /// How the folds are cut.
            fold_rule / get_fold_rule: FoldRule = FoldRule::Clusters, r _;
            /// The models to fit: all three by default.
            candidates / get_candidates: Vec<CandidateModel> as list = CandidateModel::ALL.to_vec(), r _;
        }
        maybe {
            /// The column of the outcome, non-negative.
            outcome / get_outcome: String as into, r "formula";
            /// The weights of every model, of their kind.
            weights / get_weights: Weights as into, r "weights";
            /// The column of the clusters, which the folds keep whole under
            /// [`FoldRule::Clusters`] and the sandwiches use.
            cluster / get_cluster: String as into, r "cluster";
            /// The controls of a second two-part fit with an elastic-net
            /// penalty.
            two_part_elastic_net / get_two_part_elastic_net: TwoPart, r _;
        }
    }
}

/// The metrics of the log-normal model on the positive outcomes.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PositiveScore {
    /// In-sample metrics on the positive outcomes.
    pub in_sample: ModelFitMetrics,
    /// Cross-validated metrics on the held-out positive outcomes, `None` when
    /// no fold held one.
    pub cross_validated: Option<ModelFitMetrics>,
}

/// The result of [`Compare`].
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct ModelComparison {
    /// Metrics of each model of $\mathbb{E}[y \mid x]$ in the full sample.
    pub in_sample: Vec<ModelScore>,
    /// Information criteria of each model in the full sample; compare only
    /// rows of one [`Likelihood`].
    pub information_criteria: Vec<ModelInformationCriteria>,
    /// Cross-validated metrics of each model of $\mathbb{E}[y \mid x]$.
    pub cv_summary: Vec<ModelScore>,
    /// The cross-validated metrics of the models of $\mathbb{E}[y \mid x]$ ordered from
    /// best to worst.
    pub cv_ranking: Vec<ModelScore>,
    /// The log-normal model's metrics on the positive outcomes, when it was
    /// included; it predicts $\mathbb{E}[y \mid y > 0, x]$ and is not in the rankings.
    pub lognormal: Option<PositiveScore>,
    /// How the folds were cut: [`FoldRule::Rows`] for data without clusters.
    pub fold_rule: FoldRule,
    /// Information criteria of each Tweedie power.
    pub tweedie_ic: Vec<ModelInformationCriteria>,
    /// The Tweedie powers ordered by their cross-validated metrics.
    pub tweedie_cv_ranking: Vec<TweedieRankingRow>,
    /// The models fitted to the full sample.
    pub models: ComparisonModels,
    /// The number of cross-validation folds whose held-out outcome is
    /// constant, which have no `r2` and are left out of its mean.
    pub constant_folds: usize,
    /// The rows left out under [`Missing::DropRows`] and the acceptance
    /// that left them out.
    pub diagnostics: Diagnostics,
}

epistat_core::spec! {
    /// A K-fold cross-validation of the two-part model, the Tweedie model
    /// at each power and the log-normal model.
    ///
    /// The outcome, covariates, weights and clusters are its own roles, as
    /// [`Compare`]'s. The seed has no default; the controls of each model
    /// are those of its specification, whose roles and starting values the
    /// cross-validation does not read, and the power of the Tweedie
    /// specification is replaced by each power cross-validated.
    #[derive(Clone, Debug, PartialEq)]
    pub struct CrossValidate {
        required {
            /// The seed of the fold assignment.
            seed / get_seed: Seed, r "seed";
        }
        optional {
            /// The covariates of every model.
            terms / get_terms: Terms as into = Terms::new(), r "formula";
            /// Whether the design has a column of ones.
            intercept / get_intercept: Intercept = Intercept::Included, r "formula";
            /// What a null in a column the cross-validation reads does.
            missing / get_missing: Missing = Missing::Error, r "na.action";
            /// The Tweedie powers to cross-validate; none leaves the Tweedie
            /// model out.
            tweedie_powers / get_tweedie_powers: Vec<f64> as into = vec![1.2, 1.5, 1.8], r _;
            /// The number of folds, at least 2 and at most the number of
            /// rows, or of clusters when whole clusters go to folds. The
            /// units are dealt to the folds in a random order, so the folds'
            /// sizes differ by at most one.
            folds / get_folds: usize = 5, r "K";
            /// How the folds are cut.
            fold_rule / get_fold_rule: FoldRule = FoldRule::Clusters, r _;
            /// The controls of the two-part fits.
            two_part / get_two_part: TwoPart = TwoPart::new(), r _;
            /// The controls of the Tweedie fits.
            tweedie / get_tweedie: Tweedie = Tweedie::new(1.5), r _;
            /// The controls of the log-normal fits.
            lognormal / get_lognormal: LogNormal = LogNormal::new(), r _;
            /// The models to cross-validate: all three by default. The
            /// Tweedie model is left out without
            /// [`CandidateModel::Tweedie`] or without powers.
            candidates / get_candidates: Vec<CandidateModel> as list = CandidateModel::ALL.to_vec(), r _;
        }
        maybe {
            /// The column of the outcome, non-negative.
            outcome / get_outcome: String as into, r "formula";
            /// The weights of every model, of their kind.
            weights / get_weights: Weights as into, r "weights";
            /// The column of the clusters, which the folds keep whole under
            /// [`FoldRule::Clusters`] and the sandwiches use.
            cluster / get_cluster: String as into, r "cluster";
        }
    }
}

/// The result of [`CrossValidate`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct CrossValidation {
    /// The number of folds used, the number asked for.
    pub folds_used: usize,
    /// How the folds were cut: [`FoldRule::Rows`] for data without clusters.
    pub fold_rule: FoldRule,
    /// The number of folds whose held-out outcome is constant, which have no
    /// `r2` and are left out of its mean.
    pub constant_folds: usize,
    /// Cross-validated metrics of the two-part model, when included.
    pub two_part_metrics: Option<ModelFitMetrics>,
    /// Cross-validated metrics of each Tweedie power.
    pub tweedie_candidates: Vec<TweedieCvCandidate>,
    /// Cross-validated metrics of the log-normal model on the held-out
    /// positive outcomes, when included and some fold held one.
    pub lognormal_metrics: Option<ModelFitMetrics>,
    /// The rows left out under [`Missing::DropRows`] and the acceptance
    /// that left them out.
    pub diagnostics: Diagnostics,
}

impl CrossValidation {
    /// The model of $\mathbb{E}[y \mid x]$ with the smallest cross-validated RMSE, the
    /// first in the order two-part, Tweedie powers on a tie; `None` when no
    /// RMSE is below infinity. The log-normal model, which predicts
    /// $\mathbb{E}[y \mid y > 0, x]$, is not a candidate.
    #[must_use]
    pub fn best(&self) -> Option<Candidate> {
        let mut best: Option<Candidate> = None;
        let mut best_rmse = f64::INFINITY;
        if let Some(metrics) = &self.two_part_metrics
            && metrics.rmse < best_rmse
        {
            best_rmse = metrics.rmse;
            best = Some(Candidate::TwoPart);
        }
        for candidate in &self.tweedie_candidates {
            if candidate.metrics.rmse < best_rmse {
                best_rmse = candidate.metrics.rmse;
                best = Some(Candidate::Tweedie {
                    power: candidate.power,
                });
            }
        }
        best
    }
}

/// The classic Park test of Park (1966): the slope of $\log (y - \hat\mu)^2$ on $\log \hat\mu$
/// from a gamma fit of the positive outcomes, an estimate of the power of the mean in
/// the variance. It is biased where the modified test of Manning and Mullahy (2001) is
/// not, and reported for comparison. The [module](self#references) lists both papers.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParkTest {
    /// The intercept of the regression.
    pub intercept: f64,
    /// The slope, the estimated power.
    pub slope: f64,
}

/// The result of [`select`].
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct Selection {
    /// The classic Park test, `None` when its gamma fit or regression fails.
    pub park_test: Option<ParkTest>,
    /// The Tweedie fits that succeeded, one per power.
    pub tweedie_candidates: Vec<TweedieCandidate>,
    /// The log-normal fit, if it succeeded.
    pub lognormal_candidate: Option<LogNormalCandidate>,
    /// The Tweedie power with the smallest AIC, the first on a tie. The
    /// log-normal model's criteria are of another likelihood and are not
    /// compared.
    pub recommended_by_aic: Option<Candidate>,
    /// The Tweedie power with the smallest BIC, as `recommended_by_aic`.
    pub recommended_by_bic: Option<Candidate>,
}

/// The roles of a comparison or cross-validation, as the model
/// specifications give theirs.
macro_rules! roles {
    ($spec:expr) => {
        Roles {
            outcome: $spec.outcome.as_deref(),
            weights: $spec.weights.as_ref(),
            cluster: $spec.cluster.as_deref(),
            terms: &$spec.terms,
            intercept: $spec.intercept,
            missing: $spec.missing,
        }
    };
}

/// No rows dropped and nothing accepted.
fn no_diagnostics() -> Diagnostics {
    Diagnostics::new(Acceptances::none())
}

impl Compare {
    /// Compare the models on the columns of `data` the setters name.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] when the outcome is not set, a column is missing or
    /// of the wrong kind, or a null is met under [`Missing::Error`]; the
    /// errors of [`fit_data`](Self::fit_data).
    pub fn fit(&self, data: &Table<'_>) -> Result<ModelComparison, Error> {
        let roles = roles!(self);
        let kept = roles.kept(data, None)?;
        let bound = roles.bind(kept.table(data), None)?;
        let names = bound.names();
        let mut comparison = compare(&bound.view(&names)?, self)?;
        comparison.diagnostics = kept.record(comparison.diagnostics);
        Ok(comparison)
    }

    /// Compare the models on the data given as numbers, the engine's path;
    /// the roles of the specification are not read.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a Tweedie power that is not finite; the error of
    /// a full-sample fit or of a fold.
    pub fn fit_data(&self, data: &CostData<'_>) -> Result<ModelComparison, Error> {
        compare(data, self)
    }
}

impl CrossValidate {
    /// Cross-validate the models on the columns of `data` the setters name.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] when the outcome is not set, a column is missing or
    /// of the wrong kind, or a null is met under [`Missing::Error`]; the
    /// errors of [`fit_data`](Self::fit_data).
    pub fn fit(&self, data: &Table<'_>) -> Result<CrossValidation, Error> {
        let roles = roles!(self);
        let kept = roles.kept(data, None)?;
        let bound = roles.bind(kept.table(data), None)?;
        let names = bound.names();
        let mut validation = cross_validate(&bound.view(&names)?, self.powers(), self)?;
        validation.diagnostics = kept.record(validation.diagnostics);
        Ok(validation)
    }

    /// Cross-validate the models on the data given as numbers, the
    /// engine's path; the roles of the specification are not read.
    ///
    /// The rows are dealt to the folds in a random order from the seed by
    /// [`epistat_rng::Folds`], so the fold sizes differ by at most one.
    /// Under [`FoldRule::Clusters`], for data with clusters, the clusters
    /// are dealt the same way, and a fold holds every row of its clusters.
    /// Each model is fitted to the other folds and scored on the fold, the
    /// log-normal model on the fold's positive outcomes; the folds run in
    /// parallel and are averaged in fold order. A fold whose held-out
    /// outcome is constant has no `r2`; the cross-validated `r2` is the
    /// mean over the other folds.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for fewer than 2 folds or more folds than rows (or
    /// clusters), or a power that is not finite; the error of a fold's fit.
    pub fn fit_data(&self, data: &CostData<'_>) -> Result<CrossValidation, Error> {
        cross_validate(data, self.powers(), self)
    }
}

/// Compare the two-part, Tweedie and log-normal models on `data`.
fn compare(data: &CostData<'_>, options: &Compare) -> Result<ModelComparison, Error> {
    check::finite("tweedie_powers", &options.tweedie_powers)?;
    let x = data.x();
    let y = data.y_column();
    let two_part_default = options
        .includes(CandidateModel::TwoPart)
        .then(|| two_part::fit(data, &options.two_part.controls(), None).and_then(converged))
        .transpose()?;
    let two_part_elastic_net = options
        .includes(CandidateModel::TwoPart)
        .then_some(options.two_part_elastic_net.as_ref())
        .flatten()
        .map(|elastic_net| two_part::fit(data, &elastic_net.controls(), None).and_then(converged))
        .transpose()?;

    let tweedie_power = options
        .tweedie_powers
        .iter()
        .copied()
        .find(|power| (*power - 1.5).abs() < 1.0e-12)
        .or_else(|| options.tweedie_powers.first().copied())
        .unwrap_or(1.5);
    let tweedie_model = options
        .includes(CandidateModel::Tweedie)
        .then(|| {
            tweedie::fit(data, tweedie_power, &options.tweedie.controls(), None)
                .and_then(converged)
        })
        .transpose()?;
    let lognormal_model = options
        .includes(CandidateModel::LogNormal)
        .then(|| lognormal::fit(data, &options.lognormal.controls()).and_then(converged))
        .transpose()?;

    let tweedie_candidates = tweedie_candidates(data, &options.tweedie_powers)?;

    let predictions = InSamplePredictions {
        two_part: two_part_default
            .as_ref()
            .map(|m| m.predict_design(x))
            .transpose()?,
        two_part_elastic_net: two_part_elastic_net
            .as_ref()
            .map(|m| m.predict_design(x))
            .transpose()?,
        tweedie: tweedie_model.as_ref().map(|m| m.predict_design(x)).transpose()?,
        lognormal: lognormal_model.as_ref().map(|m| m.predict_design(x)).transpose()?,
    };
    let in_sample = build_in_sample(y, &predictions, tweedie_model.as_ref())?;
    let information_criteria = build_information_criteria(
        x,
        y,
        data.weights_column(),
        &predictions,
        tweedie_model.as_ref(),
        lognormal_model.as_ref(),
    )?;
    let tweedie_ic = tweedie_candidates
        .iter()
        .map(|candidate| ModelInformationCriteria {
            candidate: Candidate::Tweedie {
                power: candidate.power,
            },
            likelihood: Likelihood::TweedieQuasi,
            loglik: candidate.information_criteria.loglik,
            aic: candidate.information_criteria.aic,
            bic: candidate.information_criteria.bic,
        })
        .collect();

    let cv_default = cross_validate(
        data,
        &options.tweedie_powers,
        &CrossValidate::new(options.seed)
            .folds(options.folds)
            .fold_rule(options.fold_rule)
            .two_part(options.two_part.clone())
            .tweedie(options.tweedie.clone())
            .lognormal(options.lognormal.clone())
            .candidates(
                [CandidateModel::TwoPart, CandidateModel::LogNormal]
                    .into_iter()
                    .filter(|&model| options.includes(model))
                    .chain([CandidateModel::Tweedie]),
            ),
    )?;
    let cv_elastic_net = options
        .two_part_elastic_net
        .as_ref()
        .map(|elastic_net| {
            cross_validate(
                data,
                &[],
                &CrossValidate::new(options.seed)
                    .folds(options.folds)
                    .fold_rule(options.fold_rule)
                    .two_part(elastic_net.clone())
                    .tweedie(options.tweedie.clone())
                    .lognormal(options.lognormal.clone())
                    .candidates([CandidateModel::TwoPart]),
            )
        })
        .transpose()?;
    let cv_summary = build_cv_summary(&cv_default, cv_elastic_net.as_ref());
    let cv_ranking = build_cv_ranking(&cv_summary);
    let tweedie_cv_ranking = build_tweedie_cv_ranking(&cv_default, &tweedie_candidates);
    let lognormal = predictions
        .lognormal
        .as_ref()
        .map(|pred| positive_metrics(data.y(), &pred.mean_positive))
        .transpose()?
        .flatten()
        .map(|in_sample| PositiveScore {
            in_sample,
            cross_validated: cv_default.lognormal_metrics,
        });

    Ok(ModelComparison {
        in_sample,
        information_criteria,
        cv_summary,
        cv_ranking,
        lognormal,
        fold_rule: cv_default.fold_rule,
        tweedie_ic,
        tweedie_cv_ranking,
        models: ComparisonModels {
            two_part: two_part_default,
            two_part_elastic_net,
            tweedie: tweedie_model,
            lognormal: lognormal_model,
        },
        constant_folds: cv_default.constant_folds,
        diagnostics: no_diagnostics(),
    })
}

/// $K$-fold cross-validation of the two-part model, the Tweedie model at each
/// of `powers` and the log-normal model, as [`CrossValidate::fit_data`]
/// describes.
fn cross_validate(
    data: &CostData<'_>,
    powers: &[f64],
    options: &CrossValidate,
) -> Result<CrossValidation, Error> {
    check::finite("powers", powers)?;
    let n = data.n_rows();
    let (two_part_controls, tweedie_controls, lognormal_controls) = (
        options.two_part.controls(),
        options.tweedie.controls(),
        options.lognormal.controls(),
    );
    let (fold_rule, test_sets) = fold_rows(data, options.folds, options.fold_rule, options.seed)?;

    let fold_metrics = test_sets
        .par_iter()
        .map(|test_idx| -> Result<FoldMetrics, Error> {
            let test_idx = test_idx.as_slice();
            let train_idx = complement_indices(n, test_idx);
            let train = Subset::new(data, &train_idx);
            let test = Subset::new(data, test_idx);
            let train_data = train.data()?;

            let mut two_part = zero_metrics();
            let mut lognormal = None;
            let mut tweedie = powers.iter().map(|_| zero_metrics()).collect::<Vec<_>>();
            let constant = is_constant(test.y());

            if options.includes(CandidateModel::TwoPart) {
                let fitted = converged(two_part::fit(&train_data, &two_part_controls, None)?)?;
                let prediction = fitted.predict_design(test.x.as_ref())?;
                two_part = compute_model_fit_metrics(test.y(), &prediction.mean, None)?;
            }

            for (pos, power) in powers.iter().copied().enumerate() {
                let model = converged(tweedie::fit(&train_data, power, &tweedie_controls, None)?)?;
                let prediction = model.predict_design(test.x.as_ref())?;
                tweedie[pos] = compute_model_fit_metrics(test.y(), &prediction.mean, Some(power))?;
            }

            if options.includes(CandidateModel::LogNormal) {
                let model = converged(lognormal::fit(&train_data, &lognormal_controls)?)?;
                let prediction = model.predict_design(test.x.as_ref())?;
                lognormal = positive_metrics(&test.y, &prediction.mean_positive)?;
            }

            Ok(FoldMetrics {
                two_part,
                lognormal,
                tweedie,
                constant,
            })
        })
        .collect::<Vec<_>>()
        .into_iter()
        .collect::<Result<Vec<_>, Error>>()?;

    let folds_used = fold_metrics.len();
    let constant_folds = fold_metrics.iter().filter(|fold| fold.constant).count();
    let two_part_metrics = options
        .includes(CandidateModel::TwoPart)
        .then(|| average_folds(fold_metrics.iter().map(|fold| &fold.two_part)));
    let lognormal_metrics = options
        .includes(CandidateModel::LogNormal)
        .then(|| {
            let mut folds = fold_metrics
                .iter()
                .filter_map(|fold| fold.lognormal.as_ref())
                .peekable();
            folds.peek().is_some().then(|| average_folds(folds))
        })
        .flatten();
    let tweedie_candidates = powers
        .iter()
        .copied()
        .enumerate()
        .map(|(pos, power)| TweedieCvCandidate {
            power,
            metrics: average_folds(fold_metrics.iter().map(|fold| &fold.tweedie[pos])),
        })
        .collect();

    Ok(CrossValidation {
        folds_used,
        fold_rule,
        constant_folds,
        two_part_metrics,
        tweedie_candidates,
        lognormal_metrics,
        diagnostics: no_diagnostics(),
    })
}

/// Fit the Tweedie model at each of `powers` and the log-normal model, with
/// the weights of `data` and default options, and recommend a Tweedie power
/// by AIC and one by BIC. A power whose fit fails is left out. The
/// log-normal model's criteria are of the positive rows' likelihood and are
/// reported, not compared.
///
/// ```
/// use epistat_linalg::Mat;
/// use epistat_semicontinuous::{CostData, compare};
///
/// let n = 50;
/// let x = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { i as f64 / 15.0 });
/// let y: Vec<f64> = (0..n).map(|i| if i % 5 == 0 { 0.0 } else { 1.5 + 0.2 * i as f64 }).collect();
/// let data = CostData::builder(x.as_ref(), &y).build()?;
/// let selection = compare::select(&data, &[1.2, 1.5])?;
/// assert_ne!(selection.tweedie_candidates.len(), 0);
/// # Ok::<(), epistat_semicontinuous::Error>(())
/// ```
///
/// # Errors
///
/// [`Error::Input`] for a power that is not finite.
pub fn select(data: &CostData<'_>, powers: &[f64]) -> Result<Selection, Error> {
    check::finite("powers", powers)?;
    let x = data.x();
    let y = data.y_column();
    let park_test = classic_park_test(x, y);

    let tweedie_candidates = tweedie_candidates(data, powers)?;

    let lognormal_candidate = match lognormal::fit(data, &LogNormalOptions::default()).and_then(converged) {
        Ok(model) => {
            let pred = model.predict_design(x)?;
            let metrics = positive_metrics(data.y(), &pred.mean_positive)?;
            let ll = lognormal_log_likelihood(x, y, data.weights_column(), &model);
            // The likelihood is that of the positive rows, so they are its n.
            let ic = compute_information_criteria(ll, x.ncols(), model.n_used)?;
            Some(LogNormalCandidate {
                model,
                metrics,
                information_criteria: ic,
            })
        }
        Err(_) => None,
    };

    let recommended = recommend_by_ic(&tweedie_candidates);

    Ok(Selection {
        park_test,
        tweedie_candidates,
        lognormal_candidate,
        recommended_by_aic: recommended.0,
        recommended_by_bic: recommended.1,
    })
}

/// Park's (1966) test of the variance function: a gamma fit of the positive outcomes
/// on `x` with a log link, then the least-squares regression of
/// $\log (y - \hat\mu)^2$ on $\log \hat\mu$. The regression is `epistat_glm::engine::classic_park_test`. It is biased where
/// Manning and Mullahy's (2001) modified test, `epistat_glm::engine::modified_park_test`, is
/// not, and is kept for comparison.
fn classic_park_test(x: MatRef<'_, f64>, y: MatRef<'_, f64>) -> Option<ParkTest> {
    let positive_indices: Vec<usize> = (0..y.nrows()).filter(|&idx| y[(idx, 0)] > 0.0).collect();
    if positive_indices.is_empty() {
        return None;
    }
    let x_pos = select_rows_ref(x, &positive_indices);
    let y_pos = select_values_ref(y, &positive_indices);

    let options = TweedieOptions {
        variance: CostVariance::None,
        ..TweedieOptions::default()
    };
    let none = crate::variance::Inference {
        variance: None,
        frequency: false,
    };
    let gamma = fit_tweedie(x_pos.as_ref(), y_pos.as_ref(), 2.0, options, none)
        .and_then(converged)
        .ok()?;
    let fitted = gamma.predict_design(x_pos.as_ref()).ok()?.mean;
    let outcome: Vec<f64> = (0..y_pos.nrows()).map(|i| y_pos[(i, 0)]).collect();
    let spec = epistat_glm::park::ClassicPark::new();
    let test = epistat_glm::engine::classic_park_test(&spec, &fitted, &outcome).ok()??;

    Some(ParkTest {
        intercept: test.intercept(),
        slope: test.power(),
    })
}

/// Tweedie fits of `data` at each power with default options, with in-sample
/// metrics and quasi-likelihood criteria; a power whose fit fails is left out,
/// and a power that is not finite is an input error.
fn tweedie_candidates(data: &CostData<'_>, powers: &[f64]) -> Result<Vec<TweedieCandidate>, Error> {
    check::finite("powers", powers)?;
    let (x, y) = (data.x(), data.y_column());
    let mut candidates = Vec::new();
    for &power in powers {
        let Ok(model) =
            tweedie::fit(data, power, &TweedieOptions::default(), None).and_then(converged)
        else {
            continue;
        };
        let pred = model.predict_design(x)?;
        let metrics = compute_model_fit_metrics(y, &pred.mean, Some(power))?;
        let ll =
            tweedie_quasi_log_likelihood(y, &column_mat(&pred.mean), power, data.weights_column());
        let information_criteria = compute_information_criteria(ll, x.ncols(), y.nrows())?;
        candidates.push(TweedieCandidate {
            power,
            model,
            metrics,
            information_criteria,
        });
    }
    Ok(candidates)
}

/// The metrics of the [module](self) for `y` and the predictions `mu`.
///
/// # Errors
///
/// [`InputError::Empty`] for no rows and [`InputError::Length`] for
/// predictions of another length, where the metrics are undefined.
fn compute_model_fit_metrics(
    y: MatRef<'_, f64>,
    mu: &[f64],
    tweedie_power: Option<f64>,
) -> Result<ModelFitMetrics, Error> {
    check::same_length("predictions", y.nrows(), mu.len())?;
    check::non_empty("outcome", y.nrows())?;
    let mut mse = 0.0;
    let mut mae = 0.0;
    let mut log_error_sq_sum = 0.0;
    let mut sst = 0.0;
    let mut mean_y = 0.0;
    let denom = f64::from(u32::try_from(y.nrows()).unwrap_or(u32::MAX));
    for i in 0..y.nrows() {
        mean_y += y[(i, 0)];
    }
    mean_y /= denom.max(1.0);

    for i in 0..y.nrows() {
        let yi = y[(i, 0)];
        let mui = mu[i];
        let diff = yi - mui;
        mse += diff * diff;
        mae += diff.abs();
        let log_diff = yi.max(0.0).ln_1p() - mui.max(0.0).ln_1p();
        log_error_sq_sum += log_diff * log_diff;
        let dev = yi - mean_y;
        sst += dev * dev;
    }
    let rmse = (mse / denom).sqrt();
    let mae = mae / denom;
    let rms_log_error = (log_error_sq_sum / denom).sqrt();
    let r2 = (!is_constant(y) && sst > 0.0).then(|| 1.0 - (mse / sst));
    let deviance = tweedie_power.map_or(rmse * rmse, |power| {
        tweedie_deviance(y, &column_mat(mu), power)
    });

    Ok(ModelFitMetrics {
        rmse,
        mae,
        rmsle: rms_log_error,
        r2,
        deviance,
    })
}

/// The metrics of the positive outcomes of `y` against the predictions `mu`
/// of their mean, `None` when no outcome is positive.
fn positive_metrics(y: &[f64], mu: &[f64]) -> Result<Option<ModelFitMetrics>, Error> {
    check::same_length("predictions", y.len(), mu.len())?;
    let (y_pos, mu_pos): (Vec<f64>, Vec<f64>) = y
        .iter()
        .zip(mu)
        .filter(|&(&yi, _)| yi > 0.0)
        .map(|(&yi, &mi)| (yi, mi))
        .unzip();
    if y_pos.is_empty() {
        return Ok(None);
    }
    compute_model_fit_metrics(column(&y_pos), &mu_pos, None).map(Some)
}

/// The test rows of each fold, in increasing order, from
/// [`epistat_rng::Folds`] over the rows, or over the clusters under
/// [`FoldRule::Clusters`] for data with clusters. Returns the rule applied
/// with the folds.
fn fold_rows(
    data: &CostData<'_>,
    folds: usize,
    rule: FoldRule,
    seed: Seed,
) -> Result<(FoldRule, Vec<Vec<usize>>), Error> {
    let clusters = data.clusters().filter(|_| rule == FoldRule::Clusters);
    let rule = if clusters.is_some() {
        FoldRule::Clusters
    } else {
        FoldRule::Rows
    };
    let mut assignment = Folds::new(folds, seed);
    if let Some(clusters) = clusters {
        assignment = assignment.cluster(clusters);
    }
    // The data hold one cluster per row, so the count is the one refusal.
    let assigned = assignment.assign(data.n_rows()).map_err(|_| {
        crate::error::domain(
            "folds",
            folds as f64,
            match rule {
                FoldRule::Clusters => "from 2 to the number of clusters",
                FoldRule::Rows => "from 2 to the number of rows",
            },
        )
    })?;
    Ok((rule, assigned.rows()))
}

/// AIC and BIC for a log-likelihood, parameter count and sample size.
///
/// # Errors
///
/// [`InputError::Empty`] for no rows, where the BIC is undefined.
fn compute_information_criteria(
    loglik: f64,
    k: usize,
    n: usize,
) -> Result<InformationCriteria, Error> {
    check::non_empty("outcome", n)?;
    Ok(InformationCriteria {
        loglik,
        aic: likelihood::aic(loglik, k),
        bic: likelihood::bic(loglik, k, n),
    })
}

#[derive(Debug, Clone, Default)]
struct InSamplePredictions {
    two_part: Option<two_part::TwoPartPrediction>,
    two_part_elastic_net: Option<two_part::TwoPartPrediction>,
    tweedie: Option<tweedie::TweediePrediction>,
    lognormal: Option<lognormal::LogNormalPrediction>,
}

fn build_in_sample(
    y: MatRef<'_, f64>,
    predictions: &InSamplePredictions,
    tweedie: Option<&TweedieFit>,
) -> Result<Vec<ModelScore>, Error> {
    let mut scores = Vec::new();
    if let Some(pred) = predictions.two_part.as_ref() {
        scores.push(ModelScore {
            candidate: Candidate::TwoPart,
            metrics: compute_model_fit_metrics(y, &pred.mean, None)?,
        });
    }
    if let Some(pred) = predictions.two_part_elastic_net.as_ref() {
        scores.push(ModelScore {
            candidate: Candidate::TwoPartElasticNet,
            metrics: compute_model_fit_metrics(y, &pred.mean, None)?,
        });
    }
    if let (Some(tweedie), Some(pred)) = (tweedie, predictions.tweedie.as_ref()) {
        scores.push(ModelScore {
            candidate: Candidate::Tweedie {
                power: tweedie.power,
            },
            metrics: compute_model_fit_metrics(y, &pred.mean, Some(tweedie.power))?,
        });
    }
    Ok(scores)
}

fn build_information_criteria(
    x: MatRef<'_, f64>,
    y: MatRef<'_, f64>,
    weights: Option<MatRef<'_, f64>>,
    predictions: &InSamplePredictions,
    tweedie: Option<&TweedieFit>,
    lognormal: Option<&LogNormalFit>,
) -> Result<Vec<ModelInformationCriteria>, Error> {
    let row = |candidate, likelihood, ic: InformationCriteria| ModelInformationCriteria {
        candidate,
        likelihood,
        loglik: ic.loglik,
        aic: ic.aic,
        bic: ic.bic,
    };
    let mut rows = Vec::new();
    for (candidate, pred) in [
        (Candidate::TwoPart, predictions.two_part.as_ref()),
        (
            Candidate::TwoPartElasticNet,
            predictions.two_part_elastic_net.as_ref(),
        ),
    ] {
        if let Some(pred) = pred {
            let ll = two_part_log_likelihood(
                crate::utils::col_slice(y, 0),
                &pred.prob_positive,
                &pred.mean_positive,
                weights.map(|w| crate::utils::col_slice(w, 0)),
            );
            let ic = compute_information_criteria(ll, 2 * x.ncols(), y.nrows())?;
            rows.push(row(candidate, Likelihood::TwoPart, ic));
        }
    }
    if let (Some(tweedie), Some(pred)) = (tweedie, predictions.tweedie.as_ref()) {
        let ll = tweedie_quasi_log_likelihood(y, &column_mat(&pred.mean), tweedie.power, weights);
        let ic = compute_information_criteria(ll, x.ncols(), y.nrows())?;
        rows.push(row(
            Candidate::Tweedie {
                power: tweedie.power,
            },
            Likelihood::TweedieQuasi,
            ic,
        ));
    }
    if let Some(lognormal) = lognormal {
        let ll = lognormal_log_likelihood(x, y, weights, lognormal);
        if ll.is_finite() {
            // The likelihood is that of the positive rows, so they are its n.
            let ic = compute_information_criteria(ll, x.ncols(), lognormal.n_used)?;
            rows.push(row(Candidate::LogNormal, Likelihood::LogNormalPositive, ic));
        }
    }
    Ok(rows)
}

fn build_cv_summary(
    cv_default: &CrossValidation,
    cv_elastic_net: Option<&CrossValidation>,
) -> Vec<ModelScore> {
    let mut rows = Vec::new();
    if let Some(metrics) = cv_default.two_part_metrics {
        rows.push(ModelScore {
            candidate: Candidate::TwoPart,
            metrics,
        });
    }
    if let Some(metrics) = cv_elastic_net.and_then(|cv| cv.two_part_metrics) {
        rows.push(ModelScore {
            candidate: Candidate::TwoPartElasticNet,
            metrics,
        });
    }
    for candidate in &cv_default.tweedie_candidates {
        rows.push(ModelScore {
            candidate: Candidate::Tweedie {
                power: candidate.power,
            },
            metrics: candidate.metrics,
        });
    }
    rows
}

/// How far past the mean predictor a CV score may fall and still be a score.
///
/// Something is implausible once it exceeds its reference scale by 50x. Here the
/// reference is the trivial mean predictor, whose RMSE is the outcome's own spread and
/// whose $R^2$ is 0 by definition, so an RMSE above 50 times that of the mean
/// predictor is exactly $R^2 < -2499$, since $R^2 = 1 - (\mathrm{RMSE} / \mathrm{RMSE}_ {\text{mean}})^2$.
/// Without an $R^2$, where every fold's outcome was constant, there is no spread to
/// compare with and only the RMSE being finite is judged.
const CV_MAGNITUDE_GUARD_K: f64 = 50.0;

/// Whether a cross-validated score can be compared with the others at all.
///
/// A model that generalises badly still has a score: `two_part` at
/// $R^2 = -0.06$ and a Tweedie at $R^2 = -3.7$ are poor fits, and ranking them is meaningful.
/// A model whose held-out RMSE is ten orders of magnitude above the outcome
/// scale has not produced a score, it has failed, and putting it in a ranked
/// list says it came last when what happened is that it did not run.
///
/// The $R^2$ judged is the mean over the folds where it is defined. A constant
/// fold counted as $R^2 = 0$ would pull that mean toward 0 and let a failed fit
/// pass, which is why such a fold has no $R^2$.
fn cv_score_is_comparable(metrics: &ModelFitMetrics) -> bool {
    metrics.rmse.is_finite()
        && metrics.r2.is_none_or(|r2| {
            r2.is_finite() && r2 >= 1.0 - CV_MAGNITUDE_GUARD_K * CV_MAGNITUDE_GUARD_K
        })
}

/// Comparable scores first, ordered by RMSE; failures after them, and within
/// each group ties broken by label so the order does not depend on the order the
/// candidates happened to be built in.
fn cv_order(a: &ModelScore, b: &ModelScore) -> std::cmp::Ordering {
    cv_score_is_comparable(&b.metrics)
        .cmp(&cv_score_is_comparable(&a.metrics))
        .then_with(|| a.metrics.rmse.total_cmp(&b.metrics.rmse))
        .then_with(|| a.candidate.label().cmp(&b.candidate.label()))
}

fn build_cv_ranking(cv_summary: &[ModelScore]) -> Vec<ModelScore> {
    let mut rows = cv_summary.to_vec();
    rows.sort_by(cv_order);
    rows
}

fn build_tweedie_cv_ranking(
    cv_default: &CrossValidation,
    tweedie_candidates: &[TweedieCandidate],
) -> Vec<TweedieRankingRow> {
    let mut candidates = cv_default.tweedie_candidates.clone();
    candidates.sort_by(|a, b| {
        cv_score_is_comparable(&b.metrics)
            .cmp(&cv_score_is_comparable(&a.metrics))
            .then_with(|| a.metrics.rmse.total_cmp(&b.metrics.rmse))
            .then_with(|| a.power.total_cmp(&b.power))
    });
    candidates
        .into_iter()
        .map(|candidate| {
            let in_sample = tweedie_candidates
                .iter()
                .find(|entry| (entry.power - candidate.power).abs() < 1e-12);
            TweedieRankingRow {
                power: candidate.power,
                metrics: candidate.metrics,
                aic: in_sample.map(|entry| entry.information_criteria.aic),
                bic: in_sample.map(|entry| entry.information_criteria.bic),
            }
        })
        .collect()
}

#[derive(Clone)]
struct FoldMetrics {
    two_part: ModelFitMetrics,
    /// On the held-out positive outcomes, `None` when there are none.
    lognormal: Option<ModelFitMetrics>,
    tweedie: Vec<ModelFitMetrics>,
    /// Whether the held-out outcome is constant.
    constant: bool,
}

/// The rows `indices` of the data, copied.
struct Subset {
    x: Mat<f64>,
    y: Vec<f64>,
    weights: Option<(Vec<f64>, WeightKind)>,
    clusters: Option<Vec<u32>>,
}

impl Subset {
    fn new(data: &CostData<'_>, indices: &[usize]) -> Self {
        let y = data.y();
        Self {
            x: select_rows_ref(data.x(), indices),
            y: indices.iter().map(|&i| y[i]).collect(),
            weights: data
                .weights()
                .map(|w| (indices.iter().map(|&i| w[i]).collect(), w.kind())),
            clusters: data
                .clusters()
                .map(|c| indices.iter().map(|&i| c[i]).collect()),
        }
    }

    fn y(&self) -> MatRef<'_, f64> {
        column(&self.y)
    }

    /// The rows as data. Rows of checked data are checked, so only the
    /// weights are checked again, which refuse a subset whose weights are
    /// all zero.
    fn data(&self) -> Result<CostData<'_>, Error> {
        let weights = self
            .weights
            .as_ref()
            .map(|(w, kind)| CaseWeights::of_kind(w, *kind))
            .transpose()?;
        Ok(CostData::from_checked(
            self.x.as_ref(),
            &self.y,
            weights,
            self.clusters.as_deref(),
        ))
    }
}

const fn zero_metrics() -> ModelFitMetrics {
    ModelFitMetrics {
        rmse: 0.0,
        mae: 0.0,
        rmsle: 0.0,
        r2: None,
        deviance: 0.0,
    }
}

/// Whether every value of the outcome equals the first, so it does not vary.
#[expect(
    clippy::float_cmp,
    reason = "an outcome is constant when its values are exactly equal"
)]
fn is_constant(y: MatRef<'_, f64>) -> bool {
    (1..y.nrows()).all(|i| y[(i, 0)] == y[(0, 0)])
}

/// The means of the fold metrics, summed in fold order; `r2` is the mean over
/// the folds that have one, `None` when none has.
fn average_folds<'a>(folds: impl Iterator<Item = &'a ModelFitMetrics>) -> ModelFitMetrics {
    let mut sum = zero_metrics();
    let mut count = 0_u32;
    let mut r2_sum = 0.0;
    let mut r2_count = 0_u32;
    for fold in folds {
        sum.rmse += fold.rmse;
        sum.mae += fold.mae;
        sum.rmsle += fold.rmsle;
        sum.deviance += fold.deviance;
        count += 1;
        if let Some(r2) = fold.r2 {
            r2_sum += r2;
            r2_count += 1;
        }
    }
    if count > 0 {
        let folds = f64::from(count);
        sum.rmse /= folds;
        sum.mae /= folds;
        sum.rmsle /= folds;
        sum.deviance /= folds;
    }
    sum.r2 = (r2_count > 0).then(|| r2_sum / f64::from(r2_count));
    sum
}

fn complement_indices(n: usize, test_idx: &[usize]) -> Vec<usize> {
    let mut mask = vec![false; n];
    for &idx in test_idx {
        mask[idx] = true;
    }
    (0..n).filter(|&idx| !mask[idx]).collect()
}

fn recommend_by_ic(
    tweedie_candidates: &[TweedieCandidate],
) -> (Option<Candidate>, Option<Candidate>) {
    let mut by_akaike: Option<(f64, Candidate)> = None;
    let mut by_bayes: Option<(f64, Candidate)> = None;
    let mut consider = |aic: f64, bic: f64, candidate: Candidate| {
        by_akaike = pick_best(by_akaike, aic, candidate);
        by_bayes = pick_best(by_bayes, bic, candidate);
    };
    for candidate in tweedie_candidates {
        consider(
            candidate.information_criteria.aic,
            candidate.information_criteria.bic,
            Candidate::Tweedie {
                power: candidate.power,
            },
        );
    }
    (
        by_akaike.map(|(_, candidate)| candidate),
        by_bayes.map(|(_, candidate)| candidate),
    )
}

fn pick_best(
    current: Option<(f64, Candidate)>,
    value: f64,
    candidate: Candidate,
) -> Option<(f64, Candidate)> {
    match current {
        Some((best, _)) if value >= best => current,
        _ => Some((value, candidate)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fold_rows_fills_every_fold_asked_for() {
        let x = Mat::from_fn(10, 1, |_, _| 1.0);
        let y = vec![1.0; 10];
        let data = CostData::builder(x.as_ref(), &y).build().expect("data");
        let (_, folds) = fold_rows(&data, 6, FoldRule::Rows, Seed(1)).expect("folds");
        let mut sizes: Vec<usize> = folds.iter().map(Vec::len).collect();
        sizes.sort_unstable();
        assert_eq!(sizes, [1, 1, 2, 2, 2, 2]);
        let (_, folds) = fold_rows(&data, 4, FoldRule::Rows, Seed(1)).expect("folds");
        assert_eq!(folds.len(), 4);
    }
    use crate::two_part::Regularisation;
    use crate::utils::usize_to_f64;
    use epistat_core::InputError;
    use std::collections::BTreeSet;

    const SEED: Seed = Seed(42);

    struct Sample {
        x: Mat<f64>,
        y: Vec<f64>,
    }

    impl Sample {
        fn data(&self) -> CostData<'_> {
            CostData::builder(self.x.as_ref(), &self.y)
                .build()
                .expect("data")
        }
    }

    fn sample(n: usize, slope: f64, every: usize, base: f64, step: f64) -> Sample {
        Sample {
            x: Mat::from_fn(
                n,
                2,
                |i, j| if j == 0 { 1.0 } else { usize_to_f64(i) / slope },
            ),
            y: (0..n)
                .map(|i| {
                    if i % every == 0 {
                        0.0
                    } else {
                        step * usize_to_f64(i) + base
                    }
                })
                .collect(),
        }
    }

    fn sample_input(n: usize) -> Sample {
        sample(n, 25.0, 5, 1.2, 0.15)
    }

    fn score(candidate: Candidate, rmse: f64, r2: f64) -> ModelScore {
        score_with(candidate, rmse, Some(r2))
    }

    fn score_with(candidate: Candidate, rmse: f64, r2: Option<f64>) -> ModelScore {
        ModelScore {
            candidate,
            metrics: ModelFitMetrics {
                rmse,
                mae: 0.0,
                rmsle: 0.0,
                r2,
                deviance: 0.0,
            },
        }
    }

    #[test]
    fn a_failed_cv_fit_ranks_below_every_real_one() {
        // A model that generalises badly keeps its place; one whose held-out
        // error is orders of magnitude past the outcome scale did not produce a
        // score and must not be ranked as though it merely came last.
        let ranked = build_cv_ranking(&[
            score(Candidate::Tweedie { power: 1.2 }, 2.7e11, -1.1e13),
            score(Candidate::Tweedie { power: 1.5 }, 276_867.0, -3.71),
            score(Candidate::TwoPartElasticNet, 149_339.0, -0.06),
            score(Candidate::TwoPart, 144_962.0, 0.009),
        ]);
        let candidates: Vec<Candidate> = ranked.iter().map(|row| row.candidate).collect();
        assert_eq!(
            candidates,
            [
                Candidate::TwoPart,
                Candidate::TwoPartElasticNet,
                Candidate::Tweedie { power: 1.5 },
                Candidate::Tweedie { power: 1.2 }
            ]
        );
    }

    #[test]
    fn cv_ties_break_on_label_not_construction_order() {
        let tweedie = Candidate::Tweedie { power: 1.5 };
        let one = build_cv_ranking(&[
            score(Candidate::TwoPart, 1.0, 0.5),
            score(tweedie, 1.0, 0.5),
        ]);
        let other = build_cv_ranking(&[
            score(tweedie, 1.0, 0.5),
            score(Candidate::TwoPart, 1.0, 0.5),
        ]);
        assert_eq!(one[0].candidate, tweedie);
        assert_eq!(one[0].candidate, other[0].candidate);
    }

    #[test]
    fn labels_are_the_names_of_the_models() {
        assert_eq!(Candidate::TwoPart.label(), "two_part");
        assert_eq!(Candidate::Tweedie { power: 1.5 }.label(), "tweedie p=1.5");
        assert_eq!(Candidate::LogNormal.label(), "lognormal");
    }

    #[test]
    fn compare_runs() {
        let s = sample_input(80);
        let report = compare(&s.data(), &CompareOptions::new(SEED)).expect("comparison");
        assert_ne!(report.in_sample.len(), 0);
        assert_ne!(report.information_criteria.len(), 0);
        assert_ne!(report.cv_summary.len(), 0);
        assert!(report.models.two_part.is_some());
        assert_eq!(report.fold_rule, FoldRule::Rows);
        // The log-normal model predicts E[y | y > 0] and is scored apart, on
        // the positive rows, with criteria of its own likelihood.
        let lognormal = report.lognormal.expect("log-normal scores");
        assert!(lognormal.cross_validated.is_some());
        let rows: Vec<usize> = (0..s.y.len()).filter(|&r| s.y[r] > 0.0).collect();
        let positives: Vec<f64> = rows.iter().map(|&r| s.y[r]).collect();
        let model = report.models.lognormal.as_ref().expect("log-normal model");
        let x_pos = select_rows_ref(s.x.as_ref(), &rows);
        let expected = compute_model_fit_metrics(
            column(&positives),
            &model
                .predict(x_pos.as_ref())
                .expect("predict")
                .mean_positive,
            None,
        )
        .expect("metrics");
        assert_eq!(lognormal.in_sample, expected);
        for rows in [&report.in_sample, &report.cv_summary, &report.cv_ranking] {
            assert!(rows.iter().all(|row| row.candidate != Candidate::LogNormal));
        }
        let ic = report
            .information_criteria
            .iter()
            .find(|row| row.candidate == Candidate::LogNormal)
            .expect("log-normal criteria");
        assert_eq!(ic.likelihood, Likelihood::LogNormalPositive);
        for row in &report.information_criteria {
            let expected = match row.candidate {
                Candidate::TwoPart | Candidate::TwoPartElasticNet => Likelihood::TwoPart,
                Candidate::Tweedie { .. } => Likelihood::TweedieQuasi,
                Candidate::LogNormal => Likelihood::LogNormalPositive,
            };
            assert_eq!(row.likelihood, expected);
        }
    }

    #[test]
    fn compare_excludes_lognormal_when_disabled() {
        let s = sample_input(70);
        let options = CompareOptions {
            include_lognormal: false,
            ..CompareOptions::new(SEED)
        };
        let report = compare(&s.data(), &options).expect("comparison");
        let lognormal = |c: &Candidate| *c == Candidate::LogNormal;
        assert!(report.lognormal.is_none());
        assert!(report.models.lognormal.is_none());
        assert!(
            !report
                .information_criteria
                .iter()
                .any(|row| lognormal(&row.candidate))
        );
    }

    #[test]
    fn compare_excludes_two_part_when_disabled() {
        let s = sample_input(70);
        let options = CompareOptions {
            include_two_part: false,
            ..CompareOptions::new(SEED)
        };
        let report = compare(&s.data(), &options).expect("comparison");
        let two_part = |c: &Candidate| *c == Candidate::TwoPart;
        assert!(!report.in_sample.iter().any(|row| two_part(&row.candidate)));
        assert!(!report.cv_summary.iter().any(|row| two_part(&row.candidate)));
    }

    #[test]
    fn compare_handles_empty_tweedie_power_grid() {
        let s = sample_input(60);
        let options = CompareOptions {
            include_tweedie: false,
            tweedie_powers: Vec::new(),
            ..CompareOptions::new(SEED)
        };
        let report = compare(&s.data(), &options).expect("comparison");
        assert_eq!(report.tweedie_ic.len(), 0);
        assert_eq!(report.tweedie_cv_ranking.len(), 0);
        assert!(
            !report
                .in_sample
                .iter()
                .any(|row| matches!(row.candidate, Candidate::Tweedie { .. }))
        );
    }

    #[test]
    fn compare_adds_elastic_net_two_part_results() {
        let s = sample_input(80);
        let options = CompareOptions {
            two_part_elastic_net: Some(TwoPartOptions {
                regularisation: Regularisation::ElasticNet {
                    lambda: 0.05,
                    alpha: 0.5,
                },
                ..TwoPartOptions::default()
            }),
            ..CompareOptions::new(SEED)
        };
        let report = compare(&s.data(), &options).expect("comparison");
        let elastic = |c: &Candidate| *c == Candidate::TwoPartElasticNet;
        assert!(report.in_sample.iter().any(|row| elastic(&row.candidate)));
        assert!(
            report
                .information_criteria
                .iter()
                .any(|row| elastic(&row.candidate))
        );
        assert!(report.cv_summary.iter().any(|row| elastic(&row.candidate)));
    }

    #[test]
    fn selection_runs() {
        let s = sample(60, 10.0, 6, 1.0, 0.2);
        let result = select(&s.data(), &[1.2, 1.5, 1.8]).expect("selection");
        assert_ne!(result.tweedie_candidates.len(), 0);
        assert!(result.park_test.expect("park").slope.is_finite());
        assert!(result.recommended_by_aic.is_some());
    }

    #[test]
    fn selection_recommends_only_tweedie_powers() {
        let s = sample(60, 10.0, 6, 1.0, 0.2);
        let result = select(&s.data(), &[1.2, 1.5, 1.8]).expect("selection");
        for recommended in [result.recommended_by_aic, result.recommended_by_bic] {
            assert!(matches!(recommended, Some(Candidate::Tweedie { .. })));
        }
        let lognormal = result.lognormal_candidate.expect("log-normal fit");
        assert!(lognormal.metrics.is_some());
    }

    #[test]
    fn selection_uses_weights() {
        let s = sample(40, 10.0, 6, 1.0, 0.2);
        let w: Vec<f64> = (0..40).map(|i| 1.0 + usize_to_f64(i % 3)).collect();
        let data = s
            .data()
            .with_weights(CaseWeights::new(&w).expect("weights"))
            .expect("data");
        let weighted = select(&data, &[1.5]).expect("weighted selection");
        let unweighted = select(&s.data(), &[1.5]).expect("selection");
        assert_eq!(weighted.tweedie_candidates.len(), 1);
        let expected =
            tweedie::fit(&data, 1.5, &TweedieOptions::default(), None).expect("weighted fit");
        assert_eq!(
            weighted.tweedie_candidates[0].model.coefficients,
            expected.coefficients
        );
        assert_ne!(
            weighted.tweedie_candidates[0].model.coefficients,
            unweighted.tweedie_candidates[0].model.coefficients
        );
        let lognormal = weighted.lognormal_candidate.expect("log-normal fit");
        let expected = lognormal::fit(&data, &LogNormalOptions::default()).expect("weighted fit");
        assert_eq!(lognormal.model.coefficients, expected.coefficients);
    }

    #[test]
    fn cross_validate_runs() {
        let s = sample(50, 10.0, 7, 1.0, 0.2);
        let result =
            cross_validate(&s.data(), &[1.2, 1.5], &CrossValidationOptions::new(SEED)).expect("cv");
        assert_eq!(result.tweedie_candidates.len(), 2);
        assert!(result.folds_used > 0);
        assert!(result.best().is_some());
    }

    #[test]
    fn compute_metrics_refuses_a_dimension_mismatch() {
        let y = [0.0, 1.0];
        let mu = [1.0; 3];
        assert!(matches!(
            compute_model_fit_metrics(column(&y), &mu, None),
            Err(Error::Input(InputError::Length { .. }))
        ));
    }

    #[test]
    fn bic_is_defined_from_one_observation() {
        let ic = compute_information_criteria(-10.0, 3, 1).unwrap();
        assert!((ic.bic - 20.0).abs() < 1e-12);
        assert!(compute_information_criteria(-10.0, 3, 0).is_err());
    }

    #[test]
    fn cross_validate_rejects_invalid_fold_counts() {
        let n = 8;
        let s = sample(n, 10.0, 3, 1.0, 0.0);
        for folds in [1, n + 1] {
            let options = CrossValidationOptions {
                folds,
                ..CrossValidationOptions::new(SEED)
            };
            assert!(matches!(
                cross_validate(&s.data(), &[1.5], &options),
                Err(Error::Input(_))
            ));
        }
    }

    #[test]
    fn cross_validate_allows_empty_power_grid() {
        let s = sample(30, 10.0, 5, 1.0, 0.0);
        let result = cross_validate(&s.data(), &[], &CrossValidationOptions::new(SEED))
            .expect("cv should run without Tweedie powers");
        assert_eq!(result.tweedie_candidates.len(), 0);
    }

    #[test]
    fn cross_validate_can_skip_two_part_and_lognormal() {
        let s = sample(30, 10.0, 5, 1.0, 0.0);
        let options = CrossValidationOptions {
            include_two_part: false,
            include_lognormal: false,
            ..CrossValidationOptions::new(SEED)
        };
        let result = cross_validate(&s.data(), &[1.2], &options)
            .expect("cv should run with only Tweedie enabled");
        assert!(result.two_part_metrics.is_none());
        assert!(result.lognormal_metrics.is_none());
        assert_eq!(result.tweedie_candidates.len(), 1);
    }

    #[test]
    fn cross_validate_is_deterministic_for_fixed_seed() {
        let s = sample(40, 8.0, 6, 1.0, 0.0);
        let options = CrossValidationOptions {
            folds: 4,
            ..CrossValidationOptions::new(Seed(12345))
        };
        let first = cross_validate(&s.data(), &[1.2, 1.5], &options).expect("first run");
        let second = cross_validate(&s.data(), &[1.2, 1.5], &options).expect("second run");
        assert_eq!(first, second);
    }

    #[test]
    fn cross_validate_propagates_two_part_model_errors() {
        let n = 20;
        let x = Mat::from_fn(
            n,
            2,
            |i, j| if j == 0 { 1.0 } else { usize_to_f64(i) / 5.0 },
        );
        let y = vec![0.0; n];
        let data = CostData::builder(x.as_ref(), &y).build().expect("data");
        let err = cross_validate(&data, &[], &CrossValidationOptions::new(SEED))
            .expect_err("all-zero outcomes should fail two-part fitting");
        assert_eq!(err, Error::NoPositiveOutcome);
    }

    fn fold(rmse: f64, r2: Option<f64>) -> ModelFitMetrics {
        score_with(Candidate::TwoPart, rmse, r2).metrics
    }

    #[test]
    fn a_constant_outcome_has_no_r2() {
        let y = [3.0, 3.0, 3.0];
        let mu = [0.0, 1.0, 2.0];
        let metrics = compute_model_fit_metrics(column(&y), &mu, None).unwrap();
        assert_eq!(metrics.r2, None);
        assert!(metrics.rmse > 0.0);
    }

    #[test]
    fn the_cv_r2_is_the_mean_over_the_folds_that_have_one() {
        let mean =
            average_folds([fold(1.0, Some(0.2)), fold(2.0, None), fold(3.0, Some(0.4))].iter());
        // The RMSE averages over all three folds, the r2 over the two that have one.
        assert_eq!(mean.rmse, (1.0 + 2.0 + 3.0) / 3.0);
        assert_eq!(mean.r2, Some(f64::midpoint(0.2, 0.4)));
        let none = average_folds([fold(1.0, None), fold(2.0, None)].iter());
        assert_eq!(none.r2, None);
        assert_eq!(none.rmse, 1.5);
    }

    #[test]
    fn a_constant_fold_does_not_carry_a_failed_fit_past_the_guard() {
        // Four folds where the fit failed, with r2 = -2800 (RMSE about 53 times the
        // outcome's spread), and one constant fold. Counted as 0, the constant fold
        // would give a mean r2 of -2240, inside the guard's -2499.
        let folds = [
            fold(5.3e7, Some(-2800.0)),
            fold(5.3e7, Some(-2800.0)),
            fold(0.0, None),
            fold(5.3e7, Some(-2800.0)),
            fold(5.3e7, Some(-2800.0)),
        ];
        let mean = average_folds(folds.iter());
        assert_eq!(mean.r2, Some(-2800.0));
        assert!(!cv_score_is_comparable(&mean));
        let ranked = build_cv_ranking(&[
            score_with(Candidate::Tweedie { power: 1.5 }, mean.rmse, mean.r2),
            score(Candidate::TwoPart, 1.0e8, 0.1),
        ]);
        assert_eq!(ranked[0].candidate, Candidate::TwoPart);
    }

    #[test]
    fn a_score_without_r2_is_judged_by_its_rmse() {
        assert!(cv_score_is_comparable(&fold(1.0e9, None)));
        assert!(!cv_score_is_comparable(&fold(f64::INFINITY, None)));
        assert!(!cv_score_is_comparable(&fold(f64::NAN, None)));
    }

    /// Sixty rows, the even ones zero, and the first fold seed from 0 whose
    /// first fold holds only zero rows and whose other folds all vary.
    #[expect(clippy::float_cmp, reason = "the zero costs are exactly 0")]
    fn sample_with_a_zero_fold(folds: usize) -> (Sample, u64) {
        let s = sample(60, 10.0, 2, 1.0, 0.2);
        let n = s.y.len();
        let seed = (0..100_000_u64)
            .find(|&seed| {
                let rows = assign_folds(n, folds, Seed(seed), &FoldOptions::default())
                    .expect("folds")
                    .rows();
                rows[0].iter().all(|&i| s.y[i] == 0.0)
                    && rows[1..]
                        .iter()
                        .all(|fold| fold.iter().any(|&i| s.y[i] != s.y[fold[0]]))
            })
            .expect("a seed with one zero fold");
        (s, seed)
    }

    #[test]
    fn cross_validation_counts_a_constant_fold_and_leaves_it_out_of_r2() {
        let folds = 10;
        let (s, seed) = sample_with_a_zero_fold(folds);
        let options = CrossValidationOptions {
            folds,
            include_lognormal: false,
            ..CrossValidationOptions::new(Seed(seed))
        };
        let cv = cross_validate(&s.data(), &[1.5], &options).expect("cv");
        assert_eq!(cv.constant_folds, 1);
        assert_eq!(cv.folds_used, folds);
        assert!(cv.two_part_metrics.expect("two-part").r2.is_some());
        assert!(cv.tweedie_candidates[0].metrics.r2.is_some());
        let report = compare(
            &s.data(),
            &CompareOptions {
                folds,
                include_lognormal: false,
                ..CompareOptions::new(Seed(seed))
            },
        )
        .expect("comparison");
        assert_eq!(report.constant_folds, 1);
    }

    #[test]
    fn cross_validation_without_variation_in_any_fold_has_no_r2() {
        // Positive costs of 2 everywhere: each fold, and each training set, is
        // constant, and only the Tweedie fit, which needs no zero, runs.
        let n = 12;
        let x = Mat::from_fn(n, 1, |_, _| 1.0);
        let y = vec![2.0; n];
        let data = CostData::builder(x.as_ref(), &y).build().expect("data");
        let options = CrossValidationOptions {
            folds: 3,
            include_two_part: false,
            include_lognormal: false,
            ..CrossValidationOptions::new(SEED)
        };
        let cv = cross_validate(&data, &[1.5], &options).expect("cv");
        assert_eq!(cv.constant_folds, 3);
        let metrics = cv.tweedie_candidates[0].metrics;
        assert_eq!(metrics.r2, None);
        assert!(metrics.rmse.is_finite());
        assert!(cv_score_is_comparable(&metrics));
    }

    /// Sixty rows in ten clusters of six, every fourth outcome zero.
    fn clustered_sample() -> (Sample, Vec<u32>) {
        let s = sample(60, 10.0, 4, 1.0, 0.2);
        let clusters = (0..60)
            .map(|i| u32::try_from(i / 6).expect("small"))
            .collect();
        (s, clusters)
    }

    #[test]
    fn folds_of_clustered_data_hold_whole_clusters() {
        let (s, clusters) = clustered_sample();
        let data = CostData::builder(s.x.as_ref(), &s.y)
            .cluster(&clusters)
            .build()
            .expect("data");
        let (rule, sets) = fold_rows(&data, 5, FoldRule::Clusters, SEED).expect("folds");
        assert_eq!(rule, FoldRule::Clusters);
        assert_eq!(sets.len(), 5);
        // Every row is held out once, and a cluster's rows all in one fold,
        // so no cluster is in both a training and a test set.
        let mut fold_of_row = vec![None; 60];
        for (fold, rows) in sets.iter().enumerate() {
            for &row in rows {
                assert_eq!(fold_of_row[row], None, "row {row} held out twice");
                fold_of_row[row] = Some(fold);
            }
        }
        assert!(fold_of_row.iter().all(Option::is_some));
        for i in 0..60 {
            for j in 0..60 {
                if clusters[i] == clusters[j] {
                    assert_eq!(
                        fold_of_row[i], fold_of_row[j],
                        "cluster {} split",
                        clusters[i]
                    );
                }
            }
        }

        // Folds of rows split the clusters of this sample.
        let (rule, sets) = fold_rows(&data, 5, FoldRule::Rows, SEED).expect("folds");
        assert_eq!(rule, FoldRule::Rows);
        let split = (0..10_u32).any(|cluster| {
            let folds: BTreeSet<usize> = sets
                .iter()
                .enumerate()
                .filter(|(_, rows)| rows.iter().any(|&i| clusters[i] == cluster))
                .map(|(fold, _)| fold)
                .collect();
            folds.len() > 1
        });
        assert!(split);
    }

    #[test]
    fn cross_validation_reports_its_fold_rule_and_refuses_more_folds_than_clusters() {
        let (s, clusters) = clustered_sample();
        let clustered = CostData::builder(s.x.as_ref(), &s.y)
            .cluster(&clusters)
            .build()
            .expect("data");
        let options = CrossValidationOptions::new(SEED);
        let cv = cross_validate(&clustered, &[1.5], &options).expect("cv");
        assert_eq!(cv.fold_rule, FoldRule::Clusters);
        assert_eq!(cv.folds_used, 5);
        let cv = cross_validate(&s.data(), &[1.5], &options).expect("cv");
        assert_eq!(cv.fold_rule, FoldRule::Rows);
        let rows = CrossValidationOptions {
            fold_rule: FoldRule::Rows,
            ..options
        };
        let cv = cross_validate(&clustered, &[1.5], &rows).expect("cv");
        assert_eq!(cv.fold_rule, FoldRule::Rows);

        // Ten clusters allow ten folds and no more, though there are sixty
        // rows.
        let too_many = CrossValidationOptions {
            folds: 11,
            ..options
        };
        assert!(matches!(
            cross_validate(&clustered, &[1.5], &too_many),
            Err(Error::Input(_))
        ));
        assert!(cross_validate(&clustered.without_clusters(), &[1.5], &too_many).is_ok());
        let as_many = CrossValidationOptions {
            folds: 10,
            include_lognormal: false,
            ..options
        };
        assert_eq!(
            cross_validate(&clustered, &[1.5], &as_many)
                .expect("cv")
                .folds_used,
            10
        );
    }
}
