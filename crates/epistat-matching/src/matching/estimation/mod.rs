//! Propensity scores and Mahalanobis and Euclidean distances estimated from
//! covariate records.
//!
//! The records are encoded into a numeric matrix ([`encode_covariates`]), a
//! model or a covariance matrix is fitted on it, and the result is a
//! [`DistanceConfig`](crate::DistanceConfig) that a matcher reads.
//!
//! # Propensity scores
//!
//! The cases are the treated group, coded 1, and the controls the
//! comparison group, coded 0. The score is the fitted probability, or the
//! linear predictor when [`PropensityScoreOutputScale::LinearPredictor`] is
//! asked for. The estimator is one of
//!
//! - a binomial generalised linear model with a logit, probit or complementary
//!   log-log link, fitted by iteratively reweighted least squares as R's
//!   `glm()` does;
//! - an elastic-net penalised logistic regression, at a fixed penalty or with
//!   the penalty chosen by cross-validation, as `glmnet` does;
//! - the covariate balancing propensity score of Imai and Ratkovic \[1\].
//!
//! With `reestimate` set, the units outside common support are found from the
//! first fit, as MatchIt's `discard` does, and the model is fitted again on the
//! others.
//!
//! # Mahalanobis distance
//!
//! The covariance matrix $S$ of the encoded covariates is pooled over the two
//! groups, or taken over the full sample. Its inverse $S^{-1}$ is the matrix of
//! the distance $\sqrt{(x - y)^\top S^{-1} (x - y)}$. When $S$ is singular a
//! generalised inverse is formed from its eigendecomposition, with eigenvalues
//! at most $10^{-8}$ times the largest counted as zero. The rank transform of
//! Rosenbaum \[2\] replaces each column by its ranks first.
//!
//! # Euclidean distance
//!
//! The columns are optionally divided by their pooled within-group standard
//! deviation, and the indicators of a categorical covariate are multiplied by
//! $1/\sqrt{2}$ so that a mismatch on a categorical covariate counts as 1 in
//! the squared distance, as in MatchIt.
//!
//! # References
//!
//! 1. Imai K, Ratkovic M. Covariate balancing propensity score. Journal of the
//!    Royal Statistical Society Series B 2014;76:243-263.
//! 2. Rosenbaum PR. Design of Observational Studies. Springer, 2010, section
//!    8.3.
//! 3. Ho DE, Imai K, King G, Stuart EA. MatchIt: nonparametric preprocessing
//!    for parametric causal inference. Journal of Statistical Software
//!    2011;42(8).

mod cbps;
mod config;
mod covariance;
mod cross_validation;
mod encoding;
mod linalg;
mod logistic;

pub use cbps::CbpsFit;
pub use config::*;
pub use cross_validation::{CrossValidation, cross_validation_folds};
pub use encoding::CovariateMatrix;

use super::distance::{DistanceConfig, ScoreTable, VectorTable};
use super::engine::{
    DiscardedUnits, StandardMatchRequest, match_standard, match_standard_with_discard,
};
use super::records::{CovariateRecord, MatchingRecord};
use super::selection::SelectionStrategy;
use crate::Error;
use crate::constraints::ConstraintGroup;
use crate::overlap::{Overlap, finite_bounds};
use crate::types::{
    CommonSupport, DistanceCaliper, Estimand, MatchRatio, MatchingCriteria, PassOutcome,
};
use cbps::fit_cbps;
use covariance::{covariance_matrix, rank_transform_columns, rescale_rank_covariance};
use cross_validation::fit_elastic_net_cv;
use encoding::{build_covariate_matrix, build_covariate_matrix_marked};
use itertools::Itertools;
use linalg::invert_or_generalise;
use logistic::{any_fitted_at_boundary, fit_elastic_net_logistic, fit_glm};
use rapidhash::RapidHashMap;
use std::sync::{Arc, OnceLock};

/// Propensity-score estimation output.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct PropensityScoreEstimate {
    ids: Arc<[u32]>,
    probabilities: Vec<f64>,
    linear_predictor: Vec<f64>,
    distance_scores: Arc<[f64]>,
    index: Arc<OnceLock<RapidHashMap<u32, usize>>>,
    coefficients: Vec<Option<f64>>,
    column_names: Vec<String>,
    dropped_columns: Vec<String>,
    estimator: &'static str,
    converged: bool,
    iterations: usize,
    aliased_columns: Vec<String>,
    fitted_at_boundary: bool,
    separated: Vec<String>,
    lambda: Option<f64>,
    cross_validation: Option<CrossValidation>,
    cbps: Option<CbpsFit>,
    discarded_cases: Vec<u32>,
    discarded_controls: Vec<u32>,
}

impl PropensityScoreEstimate {
    /// The ids of the units, the cases first and then the controls, each
    /// in the order it was given. The three score columns below are in this
    /// order.
    #[must_use]
    pub const fn ids(&self) -> &Arc<[u32]> {
        &self.ids
    }

    /// Probability-scale propensity scores, by position in `ids`.
    #[must_use]
    pub fn probabilities(&self) -> &[f64] {
        &self.probabilities
    }

    /// Linear predictor values, by position in `ids`.
    #[must_use]
    pub fn linear_predictor(&self) -> &[f64] {
        &self.linear_predictor
    }

    /// Distance-scale scores (selected by [`PropensityScoreOutputScale`]), by
    /// position in `ids`.
    #[must_use]
    pub const fn distance_scores(&self) -> &Arc<[f64]> {
        &self.distance_scores
    }

    /// Fitted coefficients aligned with `column_names`. `None` for a column
    /// the generalised linear model could not identify, which R reports as
    /// `NA`; the names are in `aliased_columns`.
    #[must_use]
    pub fn estimates(&self) -> &[Option<f64>] {
        &self.coefficients
    }

    /// Design-matrix column names.
    #[must_use]
    pub fn column_names(&self) -> &[String] {
        &self.column_names
    }

    /// Columns left out of the design because every unit has the same value
    /// in them.
    #[must_use]
    pub fn dropped_columns(&self) -> &[String] {
        &self.dropped_columns
    }

    /// Estimator used for this run.
    #[must_use]
    pub const fn estimator(&self) -> &'static str {
        self.estimator
    }

    /// Whether the fit met its stopping rule within the iteration limit.
    #[must_use]
    pub const fn converged(&self) -> bool {
        self.converged
    }

    /// Iterations executed.
    #[must_use]
    pub const fn iterations(&self) -> usize {
        self.iterations
    }

    /// The columns the generalised linear model dropped because they are a
    /// linear combination of the columns before them, as R's `glm()` does.
    /// Always empty for the elastic net.
    #[must_use]
    pub fn aliased_columns(&self) -> &[String] {
        &self.aliased_columns
    }

    /// Whether a fitted probability lies within ten machine epsilons of 0 or
    /// 1, the condition R reports as "fitted probabilities numerically 0 or 1
    /// occurred". It marks complete or quasi-complete separation, where the
    /// likelihood has no finite maximum and the scores are not reliable.
    #[must_use]
    pub const fn fitted_at_boundary(&self) -> bool {
        self.fitted_at_boundary
    }

    /// The columns that separate the groups, as the generalised linear model
    /// finds them: the likelihood has no finite maximum along them. Empty
    /// when there are none, and for the elastic net and the covariate
    /// balancing score.
    #[must_use]
    pub fn separated(&self) -> &[String] {
        &self.separated
    }

    /// The penalty of an elastic net fit, given or chosen by cross-validation.
    /// `None` for the generalised linear model.
    #[must_use]
    pub const fn lambda(&self) -> Option<f64> {
        self.lambda
    }

    /// The cross-validation curve and the folds, for the cross-validated
    /// elastic net.
    #[must_use]
    pub fn cross_validation(&self) -> Option<&CrossValidation> {
        self.cross_validation.as_ref()
    }

    /// The statistics of a covariate balancing propensity score fit.
    #[must_use]
    pub fn cbps(&self) -> Option<&CbpsFit> {
        self.cbps.as_ref()
    }

    /// Case ids discarded by common-support trimming before the refit, when
    /// the model was re-estimated. Their scores are those of the first fit.
    #[must_use]
    pub fn discarded_cases(&self) -> &[u32] {
        &self.discarded_cases
    }

    /// Control ids discarded by common-support trimming before the refit.
    #[must_use]
    pub fn discarded_controls(&self) -> &[u32] {
        &self.discarded_controls
    }
}

impl PropensityScoreEstimate {
    /// This first fit with the scores of `refit` for the units it covers, the
    /// fit's other results (coefficients, convergence, penalty) taken from
    /// `refit`, and `discarded_cases` and `discarded_controls` set. It is
    /// what `matchit(reestimate = TRUE)` reports: the kept units carry the
    /// refitted scores and the discarded ones keep those of the first fit.
    #[must_use]
    pub(crate) fn with_refit(
        mut self,
        refit: Self,
        discarded_cases: &[u32],
        discarded_controls: &[u32],
    ) -> Self {
        let mut distance = self.distance_scores.to_vec();
        for (from, id) in refit.ids.iter().enumerate() {
            if let Some(to) = self.position(*id) {
                self.probabilities[to] = refit.probabilities[from];
                self.linear_predictor[to] = refit.linear_predictor[from];
                distance[to] = refit.distance_scores[from];
            }
        }
        Self {
            ids: self.ids,
            probabilities: self.probabilities,
            linear_predictor: self.linear_predictor,
            distance_scores: distance.into(),
            index: self.index,
            discarded_cases: discarded_cases.to_vec(),
            discarded_controls: discarded_controls.to_vec(),
            ..refit
        }
    }

    /// The position of the unit `id` in the score columns, `None` when it
    /// was not among the units. The first call builds a lookup of every id.
    #[must_use]
    pub fn position(&self, id: u32) -> Option<usize> {
        self.index
            .get_or_init(|| {
                self.ids
                    .iter()
                    .enumerate()
                    .map(|(position, id)| (*id, position))
                    .collect()
            })
            .get(&id)
            .copied()
    }

    /// The probability-scale score of the unit `id`.
    #[must_use]
    pub fn probability(&self, id: u32) -> Option<f64> {
        self.position(id)
            .map(|position| self.probabilities[position])
    }

    /// The linear predictor of the unit `id`.
    #[must_use]
    pub fn linear_predictor_of(&self, id: u32) -> Option<f64> {
        self.position(id)
            .map(|position| self.linear_predictor[position])
    }

    /// The distance-scale score of the unit `id`.
    #[must_use]
    pub fn distance_score(&self, id: u32) -> Option<f64> {
        self.position(id)
            .map(|position| self.distance_scores[position])
    }

    /// The distance-scale scores as a [`ScoreTable`] that shares this
    /// estimate's ids and scores.
    #[must_use]
    pub fn score_table(&self) -> ScoreTable {
        ScoreTable::with_shared_index(
            Arc::clone(&self.ids),
            Arc::clone(&self.distance_scores),
            Arc::clone(&self.index),
        )
    }
}

/// Combined propensity output and distance config.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct PropensityDistancePreparation {
    /// Prepared distance config for matching APIs.
    pub distance_config: DistanceConfig,
    /// Estimation details and diagnostics.
    pub estimate: PropensityScoreEstimate,
}

/// In-crate Mahalanobis preprocessing result.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct MahalanobisDistancePreparation {
    /// Prepared distance config for matching APIs.
    pub distance_config: DistanceConfig,
    /// Encoded vectors by unit position, shared with `distance_config`.
    pub vectors: VectorTable,
    /// Inverse covariance in row-major format.
    pub inverse_covariance: Vec<f64>,
    /// Vector dimension.
    pub dimension: usize,
    /// Encoded vector column names.
    pub column_names: Vec<String>,
    /// Columns left out of the design because every unit has the same value
    /// in them.
    pub dropped_columns: Vec<String>,
    /// The rank of the inverse: `dimension` for an ordinary inverse, fewer
    /// when the covariance is singular and the generalised inverse drops
    /// directions.
    pub covariance_rank: usize,
}

/// Euclidean distance preprocessing result.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct EuclideanDistancePreparation {
    /// Prepared distance config for matching APIs.
    pub distance_config: DistanceConfig,
    /// Encoded, and if asked scaled, vectors by unit position, shared with
    /// `distance_config`.
    pub vectors: VectorTable,
    /// Vector dimension.
    pub dimension: usize,
    /// Encoded vector column names.
    pub column_names: Vec<String>,
    /// Columns left out of the design because every unit has the same value
    /// in them.
    pub dropped_columns: Vec<String>,
    /// The divisor of each column, all 1 without scaling.
    pub divisors: Vec<f64>,
}

/// Matched output combined with in-crate propensity estimation details.
#[derive(Debug, Clone)]
pub(crate) struct PropensityMatchedOutcome {
    /// Matching outcome.
    pub outcome: PassOutcome,
    /// Propensity estimation output used to build matching distance.
    pub propensity: PropensityScoreEstimate,
}

/// The estimator's fit on a design, with prior weights.
fn fit_estimator(
    matrix: &CovariateMatrix,
    labels: &[f64],
    weights: Option<&[f64]>,
    config: &PropensityScoreConfig,
) -> Result<(logistic::LogisticFit, &'static str), Error> {
    Ok(match &config.estimator {
        PropensityEstimator::GlmLogit => (
            fit_glm(matrix, labels, weights, &config.logistic)?,
            match config.logistic.link {
                PropensityLink::Logit => "glm_logit",
                PropensityLink::Probit => "glm_probit",
                PropensityLink::Cloglog => "glm_cloglog",
            },
        ),
        PropensityEstimator::ElasticNetLogit(elastic_net) => (
            fit_elastic_net_logistic(matrix, labels, weights, elastic_net)?,
            "elastic_net_logit",
        ),
        PropensityEstimator::ElasticNetCv(cv) => (
            fit_elastic_net_cv(matrix, labels, weights, cv)?,
            "elastic_net_cv",
        ),
        PropensityEstimator::Cbps(cbps) => (
            fit_cbps(matrix, labels, weights, cbps)?,
            match (cbps.method, cbps.estimand) {
                (CbpsMethod::Over, Estimand::Att) => "cbps_over_att",
                (CbpsMethod::Over, _) => "cbps_over_ate",
                (CbpsMethod::Exact, Estimand::Att) => "cbps_exact_att",
                (CbpsMethod::Exact, _) => "cbps_exact_ate",
            },
        ),
    })
}

/// The rows of `matrix` at `rows`, in that order.
fn select_rows(matrix: &CovariateMatrix, rows: &[usize]) -> CovariateMatrix {
    let mut values = Vec::with_capacity(rows.len() * matrix.n_cols);
    for &row in rows {
        values.extend_from_slice(matrix.row(row));
    }
    CovariateMatrix {
        row_ids: Vec::new(),
        column_names: matrix.column_names.clone(),
        values,
        n_rows: rows.len(),
        n_cols: matrix.n_cols,
        dropped_columns: matrix.dropped_columns.clone(),
    }
}

/// The rows that common-support trimming discards: those whose score is not
/// inside the interval where the two groups' score ranges overlap, with its
/// ends inside, for the groups the policy names. `n_anchors` rows come first.
/// `None` when the groups' ranges do not overlap.
fn rows_outside_common_support(
    scores: &[f64],
    n_anchors: usize,
    policy: CommonSupport,
) -> Option<Vec<usize>> {
    let anchor_bounds = finite_bounds(scores[..n_anchors].iter().copied())?;
    let candidate_bounds = finite_bounds(scores[n_anchors..].iter().copied())?;
    let overlap = Overlap::from_bounds(anchor_bounds, candidate_bounds)?;
    let outside = |row: usize| !overlap.contains(scores[row]);
    let mut rows = Vec::new();
    if policy.trims_anchors() {
        rows.extend((0..n_anchors).filter(|&row| outside(row)));
    }
    if policy.trims_candidates() {
        rows.extend((n_anchors..scores.len()).filter(|&row| outside(row)));
    }
    Some(rows)
}

/// Build propensity-score distance config from covariate records, with
/// common-support trimming by `discard` for `config.reestimate`.
///
/// The model is fitted on all units. When `config.reestimate` is set, the units
/// that `discard` removes are found from those scores, on the scale of the
/// distance used, as MatchIt's `discard` does, and the model is fitted again on
/// the others, as `matchit(reestimate = TRUE)` does. The scores of the kept
/// units are those of the second fit. The discarded units keep the scores of the
/// first fit and are listed in the estimate. Without `config.reestimate`,
/// `discard` is not used.
///
/// # Errors
///
/// Returns [`Error`] when preprocessing or model fitting fails, when
/// a sampling weight is missing or invalid, when `config.reestimate` is set
/// without a `discard` policy, or when the two groups' scores do not overlap.
pub fn prepare_propensity_distance_config<R: CovariateRecord>(
    anchors: &[R],
    candidates: &[R],
    config: &PropensityScoreConfig,
    discard: Option<CommonSupport>,
) -> Result<PropensityDistancePreparation, Error> {
    if anchors.is_empty() || candidates.is_empty() {
        return Err(Error::EmptyGroup);
    }
    if config.reestimate && discard.is_none() {
        return Err(Error::ReestimateWithoutDiscard);
    }

    let records = anchors.iter().chain(candidates.iter()).collect_vec();
    let matrix = build_covariate_matrix(&records, &config.encoding)?;

    let labels = std::iter::repeat_n(1.0_f64, anchors.len())
        .chain(std::iter::repeat_n(0.0_f64, candidates.len()))
        .collect_vec();
    let weights = config
        .sampling_weights
        .as_ref()
        .map(|by_id| {
            matrix
                .row_ids
                .iter()
                .map(|id| match by_id.get(id) {
                    Some(weight) if weight.is_finite() && *weight >= 0.0 => Ok(*weight),
                    _ => Err(Error::InvalidSamplingWeight { id: *id }),
                })
                .collect::<Result<Vec<_>, _>>()
        })
        .transpose()?;
    let (mut fit, estimator_name) = fit_estimator(&matrix, &labels, weights.as_deref(), config)?;

    let score_of = |fit: &logistic::LogisticFit| match config.output_scale {
        PropensityScoreOutputScale::Probability => fit.probabilities.clone(),
        PropensityScoreOutputScale::LinearPredictor => fit.linear_predictor.clone(),
    };
    let mut probabilities = fit.probabilities.clone();
    let mut linear_predictor = fit.linear_predictor.clone();
    let mut distance = score_of(&fit);
    let mut discarded_cases = Vec::new();
    let mut discarded_controls = Vec::new();

    if let (true, Some(policy)) = (config.reestimate, discard) {
        let outside = rows_outside_common_support(&distance, anchors.len(), policy)
            .ok_or(Error::NoCommonSupport)?;
        let dropped: std::collections::HashSet<usize> = outside.iter().copied().collect();
        let kept = (0..matrix.n_rows)
            .filter(|row| !dropped.contains(row))
            .collect_vec();
        let kept_labels = kept.iter().map(|&row| labels[row]).collect_vec();
        let kept_weights = weights
            .as_ref()
            .map(|w| kept.iter().map(|&row| w[row]).collect_vec());
        let (refit, _) = fit_estimator(
            &select_rows(&matrix, &kept),
            &kept_labels,
            kept_weights.as_deref(),
            config,
        )?;
        let refit_distance = score_of(&refit);
        for (position, &row) in kept.iter().enumerate() {
            probabilities[row] = refit.probabilities[position];
            linear_predictor[row] = refit.linear_predictor[position];
            distance[row] = refit_distance[position];
        }
        for &row in &outside {
            let id = matrix.row_ids[row];
            if row < anchors.len() {
                discarded_cases.push(id);
            } else {
                discarded_controls.push(id);
            }
        }
        fit = refit;
    }

    let fitted_at_boundary = any_fitted_at_boundary(&fit.probabilities) || fit.at_boundary;
    let distance_scores: Arc<[f64]> = distance.into();
    let estimate = PropensityScoreEstimate {
        ids: matrix.row_ids.into(),
        probabilities,
        linear_predictor,
        distance_scores: Arc::clone(&distance_scores),
        index: Arc::new(OnceLock::new()),
        coefficients: fit.coefficients,
        dropped_columns: matrix.dropped_columns,
        column_names: matrix.column_names,
        estimator: estimator_name,
        converged: fit.converged,
        iterations: fit.iterations,
        aliased_columns: fit.aliased_columns,
        fitted_at_boundary,
        separated: fit.separated,
        lambda: fit.lambda,
        cross_validation: fit.cross_validation,
        cbps: fit.cbps,
        discarded_cases,
        discarded_controls,
    };
    let distance_config =
        DistanceConfig::propensity_score_table(estimate.score_table(), config.caliper);

    Ok(PropensityDistancePreparation {
        distance_config,
        estimate,
    })
}

/// Prepare Mahalanobis vectors and inverse covariance directly from covariates.
///
/// # Errors
///
/// Returns [`Error`] when preprocessing or covariance inversion fails.
pub fn prepare_mahalanobis_distance_config<R: CovariateRecord>(
    anchors: &[R],
    candidates: &[R],
    caliper: Option<DistanceCaliper>,
    config: &MahalanobisPreparationConfig,
) -> Result<MahalanobisDistancePreparation, Error> {
    if anchors.is_empty() || candidates.is_empty() {
        return Err(Error::EmptyGroup);
    }

    let tie_adjusted = matches!(config.transform, MahalanobisTransform::RankTieAdjusted);
    let mut encoding = config.encoding.clone();
    encoding.include_intercept = false;
    if tie_adjusted {
        encoding.drop_first_categorical_level = false;
    }
    let records = anchors.iter().chain(candidates.iter()).collect_vec();
    let mut matrix = build_covariate_matrix(&records, &encoding)?;
    if matches!(
        config.transform,
        MahalanobisTransform::Rank | MahalanobisTransform::RankTieAdjusted
    ) {
        rank_transform_columns(&mut matrix);
    }
    let mut covariance = covariance_matrix(
        &matrix,
        anchors.len(),
        candidates.len(),
        config.covariance_strategy,
    )?;
    if tie_adjusted {
        rescale_rank_covariance(&mut covariance, matrix.n_cols, matrix.n_rows)?;
    }
    let (inverse_covariance, covariance_rank) =
        invert_or_generalise(&covariance, GENERALISED_INVERSE_TOLERANCE)?;

    let dimension = matrix.n_cols;
    let vectors = VectorTable::new(matrix.row_ids.into(), dimension, matrix.values.into())
        .map_err(|_| Error::DistanceBuild)?;
    let distance_config =
        DistanceConfig::mahalanobis_table(vectors.clone(), inverse_covariance.clone(), caliper)
            .map_err(|_| Error::DistanceBuild)?;

    Ok(MahalanobisDistancePreparation {
        distance_config,
        vectors,
        inverse_covariance,
        dimension,
        dropped_columns: matrix.dropped_columns,
        column_names: matrix.column_names,
        covariance_rank,
    })
}

/// Eigenvalues of the covariance of the ranks at most this fraction of the
/// largest count as zero when the generalised inverse is formed.
const GENERALISED_INVERSE_TOLERANCE: f64 = 1e-8;

/// Prepare Euclidean vectors directly from covariates.
///
/// Cases are the first group and controls the second, which matters only
/// for [`EuclideanScale::PooledWithinGroupSd`]. The covariates of units left
/// out of the matching, for instance trimmed to common support, should not be
/// passed: they would enter the standard deviations.
///
/// # Errors
///
/// Returns [`Error`] when encoding fails, or when a scaled column
/// has no variance within either group.
pub fn prepare_euclidean_distance_config<R: CovariateRecord>(
    anchors: &[R],
    candidates: &[R],
    caliper: Option<DistanceCaliper>,
    config: &EuclideanPreparationConfig,
) -> Result<EuclideanDistancePreparation, Error> {
    if anchors.is_empty() || candidates.is_empty() {
        return Err(Error::EmptyGroup);
    }

    let mut encoding = config.encoding.clone();
    encoding.include_intercept = false;
    encoding.drop_first_categorical_level = false;
    let records = anchors.iter().chain(candidates.iter()).collect_vec();
    let (mut matrix, indicator) = build_covariate_matrix_marked(&records, &encoding)?;
    for row_idx in 0..matrix.n_rows {
        for (col_idx, is_indicator) in indicator.iter().enumerate() {
            if *is_indicator {
                matrix.values[row_idx * matrix.n_cols + col_idx] *= std::f64::consts::FRAC_1_SQRT_2;
            }
        }
    }

    let mut divisors = vec![1.0_f64; matrix.n_cols];
    if config.scale == EuclideanScale::PooledWithinGroupSd {
        if matrix.n_rows <= 2 {
            return Err(Error::EmptyGroup);
        }
        for (col_idx, divisor) in divisors.iter_mut().enumerate() {
            let variance = covariance::pooled_within_group_variance(
                &matrix,
                col_idx,
                anchors.len(),
                candidates.len(),
            );
            let valid = variance.is_finite() && variance > 0.0;
            if !valid {
                return Err(Error::ZeroWithinGroupVariance {
                    column: matrix.column_names[col_idx].clone(),
                });
            }
            *divisor = variance.sqrt();
        }
        for row_idx in 0..matrix.n_rows {
            for (col_idx, divisor) in divisors.iter().enumerate() {
                matrix.values[row_idx * matrix.n_cols + col_idx] /= divisor;
            }
        }
    }

    let dimension = matrix.n_cols;
    let vectors = VectorTable::new(matrix.row_ids.into(), dimension, matrix.values.into())
        .map_err(|_| Error::DistanceBuild)?;
    let distance_config = DistanceConfig::euclidean_table(vectors.clone(), caliper)
        .map_err(|_| Error::DistanceBuild)?;

    Ok(EuclideanDistancePreparation {
        distance_config,
        vectors,
        dimension,
        dropped_columns: matrix.dropped_columns,
        column_names: matrix.column_names,
        divisors,
    })
}

/// The design matrix of the records' covariates, encoded as the propensity
/// score models encode them: numeric covariates as they are, categorical ones
/// as indicators, an intercept column if `config.include_intercept`, in the
/// order of `records`.
///
/// # Errors
///
/// [`Error`] for no records, a missing or non-finite value the
/// policy does not allow, or a covariate of mixed type.
pub fn encode_covariates<R: CovariateRecord>(
    records: &[R],
    config: &CovariateEncodingConfig,
) -> Result<CovariateMatrix, Error> {
    let refs = records.iter().collect_vec();
    build_covariate_matrix(&refs, config)
}

/// The design matrix of two groups of records, the first group's rows first,
/// encoded together as [`encode_covariates`] does.
pub(crate) fn encode_covariates_pooled<R: CovariateRecord>(
    first: &[R],
    second: &[R],
    config: &CovariateEncodingConfig,
) -> Result<CovariateMatrix, Error> {
    let refs = first.iter().chain(second).collect_vec();
    build_covariate_matrix(&refs, config)
}

/// Run matching with propensity scores estimated internally from covariates.
///
/// With `propensity_config.reestimate`, the units that `criteria.common_support`
/// removes are found once, from the first fit, and the model is fitted again
/// on the others. The matching uses those units and the refitted scores and
/// does not trim again, so it keeps the units `matchit()` keeps. Without
/// `reestimate`, the matching trims to common support on the scores of the one
/// fit. The scores themselves are MatchIt's.
///
/// # Errors
///
/// Returns [`Error`] when preprocessing or model fitting fails.
pub(crate) fn estimate_propensity_and_match<
    R: MatchingRecord + CovariateRecord,
    S: SelectionStrategy<R> + Clone + Send + Sync,
    G: ConstraintGroup<R> + ?Sized,
>(
    anchors: &[R],
    candidates: &[R],
    criteria: &MatchingCriteria,
    strategy: S,
    ratio_fallback: &[MatchRatio],
    extra_constraints: &G,
    propensity_config: &PropensityScoreConfig,
) -> Result<PropensityMatchedOutcome, Error> {
    let prepared = prepare_propensity_distance_config(
        anchors,
        candidates,
        propensity_config,
        criteria.common_support,
    )?;
    let request = StandardMatchRequest {
        criteria,
        strategy,
        constraints: extra_constraints,
        ratio_fallback,
        distance_config: Some(&prepared.distance_config),
    };
    let outcome = if propensity_config.reestimate {
        let discarded = DiscardedUnits {
            cases: prepared.estimate.discarded_cases.iter().copied().collect(),
            controls: prepared
                .estimate
                .discarded_controls
                .iter()
                .copied()
                .collect(),
        };
        match_standard_with_discard(anchors, candidates, request, Some(&discarded))
    } else {
        match_standard(anchors, candidates, request)
    };

    Ok(PropensityMatchedOutcome {
        outcome,
        propensity: prepared.estimate,
    })
}

#[expect(
    deprecated,
    reason = "the tests check the deprecated items until they are removed"
)]
#[cfg(test)]
mod tests {
    use super::*;
    use crate::date;
    use crate::matching::DeterministicSelection;
    use crate::test_utils::code;
    use crate::types::{BalanceRecord, CovariateValue, MatchDiagnostics, MatchedPair};
    use epistat_core::Day;
    use epistat_core::Seed;

    fn record(id: &str, birth_date: Day, age: f64, region: &str) -> BalanceRecord {
        let mut row = BalanceRecord::new(code(id), birth_date);
        row.covariates
            .insert("age".to_string(), CovariateValue::Numeric(age));
        row.covariates.insert(
            "region".to_string(),
            CovariateValue::Categorical(region.to_string()),
        );
        row
    }

    #[test]
    fn propensity_distance_preparation_returns_finite_scores() {
        let anchors = vec![
            record("a1", date(2010, 1, 1), 10.0, "north"),
            record("a2", date(2010, 1, 2), 11.0, "north"),
        ];
        let candidates = vec![
            record("c1", date(2010, 1, 3), 1.0, "south"),
            record("c2", date(2010, 1, 4), 2.0, "south"),
        ];

        let prepared = prepare_propensity_distance_config(
            &anchors,
            &candidates,
            &PropensityScoreConfig::default(),
            None,
        )
        .expect("propensity estimation should succeed");
        assert_eq!(prepared.estimate.estimator, "glm_logit");
        assert_eq!(prepared.estimate.distance_scores.len(), 4);
        assert!(
            prepared
                .estimate
                .distance_scores
                .iter()
                .all(|value| value.is_finite())
        );

        let anchor_mean = f64::midpoint(
            prepared.estimate.probability(code("a1")).unwrap(),
            prepared.estimate.probability(code("a2")).unwrap(),
        );
        let candidate_mean = f64::midpoint(
            prepared.estimate.probability(code("c1")).unwrap(),
            prepared.estimate.probability(code("c2")).unwrap(),
        );
        assert!(anchor_mean > candidate_mean);
    }

    #[test]
    fn elastic_net_propensity_estimator_runs_and_shrinks_coefficients() {
        let anchors = vec![
            record("a1", date(2010, 1, 1), 10.0, "north"),
            record("a2", date(2010, 1, 2), 11.0, "north"),
            record("a3", date(2010, 1, 3), 12.0, "north"),
        ];
        let candidates = vec![
            record("c1", date(2010, 1, 4), 1.0, "south"),
            record("c2", date(2010, 1, 5), 2.0, "south"),
            record("c3", date(2010, 1, 6), 3.0, "south"),
        ];

        let glm_prepared = prepare_propensity_distance_config(
            &anchors,
            &candidates,
            &PropensityScoreConfig::default(),
            None,
        )
        .expect("glm propensity estimation should succeed");
        let elastic_net_prepared = prepare_propensity_distance_config(
            &anchors,
            &candidates,
            &PropensityScoreConfig {
                estimator: PropensityEstimator::ElasticNetLogit(ElasticNetLogisticConfig {
                    lambda: 0.5,
                    mixing: 1.0,
                    ..ElasticNetLogisticConfig::default()
                }),
                ..PropensityScoreConfig::default()
            },
            None,
        )
        .expect("elastic-net propensity estimation should succeed");

        assert_eq!(elastic_net_prepared.estimate.estimator, "elastic_net_logit");
        let glm_abs_sum = glm_prepared
            .estimate
            .coefficients
            .iter()
            .enumerate()
            .filter(|(idx, _)| glm_prepared.estimate.column_names[*idx] != "intercept")
            .map(|(_, value)| value.expect("glm identifies every column").abs())
            .sum::<f64>();
        let elastic_abs_sum = elastic_net_prepared
            .estimate
            .coefficients
            .iter()
            .enumerate()
            .filter(|(idx, _)| elastic_net_prepared.estimate.column_names[*idx] != "intercept")
            .map(|(_, value)| value.expect("the elastic net fits every column").abs())
            .sum::<f64>();
        assert!(elastic_abs_sum <= glm_abs_sum + 1e-8);
    }

    #[test]
    fn elastic_net_respects_linear_predictor_output_scale() {
        let anchors = vec![
            record("a1", date(2010, 1, 1), 10.0, "north"),
            record("a2", date(2010, 1, 2), 11.0, "north"),
        ];
        let candidates = vec![
            record("c1", date(2010, 1, 3), 1.0, "south"),
            record("c2", date(2010, 1, 4), 2.0, "south"),
        ];

        let prepared =
            prepare_propensity_distance_config(
                &anchors,
                &candidates,
                &PropensityScoreConfig {
                    estimator: PropensityEstimator::ElasticNetLogit(
                        ElasticNetLogisticConfig::default(),
                    ),
                    output_scale: PropensityScoreOutputScale::LinearPredictor,
                    ..PropensityScoreConfig::default()
                },
                None,
            )
            .expect("elastic-net propensity estimation should succeed");
        assert_eq!(prepared.estimate.estimator, "elastic_net_logit");
        for (id, score) in prepared
            .estimate
            .ids
            .iter()
            .zip(prepared.estimate.distance_scores.iter())
        {
            assert!(
                (*score - prepared.estimate.linear_predictor_of(*id).unwrap()).abs() < 1e-12,
                "distance score should equal linear predictor for {id}"
            );
        }
    }

    #[test]
    fn elastic_net_rejects_invalid_config() {
        let anchors = vec![record("a1", date(2010, 1, 1), 10.0, "north")];
        let candidates = vec![record("c1", date(2010, 1, 2), 1.0, "south")];

        let err = prepare_propensity_distance_config(
            &anchors,
            &candidates,
            &PropensityScoreConfig {
                estimator: PropensityEstimator::ElasticNetLogit(ElasticNetLogisticConfig {
                    probability_clip: 0.75,
                    ..ElasticNetLogisticConfig::default()
                }),
                ..PropensityScoreConfig::default()
            },
            None,
        )
        .expect_err("invalid elastic-net configuration should fail");
        assert!(matches!(err, Error::InvalidElasticNet));
    }

    #[test]
    fn estimated_propensity_matching_wrapper_runs() {
        let anchors = vec![record("a1", date(2010, 1, 1), 10.0, "north")];
        let candidates = vec![
            record("c1", date(2010, 1, 1), 9.5, "north"),
            record("c2", date(2010, 1, 2), 1.5, "south"),
        ];
        let criteria = MatchingCriteria::default();
        let matched = estimate_propensity_and_match(
            &anchors,
            &candidates,
            &criteria,
            DeterministicSelection,
            &[],
            &(),
            &PropensityScoreConfig {
                caliper: Some(DistanceCaliper::new(10.0).expect("valid positive caliper")),
                ..PropensityScoreConfig::default()
            },
        )
        .expect("matching wrapper should succeed");

        assert_eq!(matched.propensity.distance_scores.len(), 3);
        assert_eq!(matched.outcome.matched_cases, 1);
        assert_eq!(matched.outcome.pairs.len(), 1);
    }

    #[test]
    fn mahalanobis_preparation_produces_config() {
        let anchors = vec![
            record("a1", date(2010, 1, 1), 10.0, "north"),
            record("a2", date(2010, 1, 2), 11.0, "north"),
        ];
        let candidates = vec![
            record("c1", date(2010, 1, 3), 1.0, "south"),
            record("c2", date(2010, 1, 4), 2.0, "south"),
        ];

        let prepared = prepare_mahalanobis_distance_config(
            &anchors,
            &candidates,
            Some(DistanceCaliper::new(5.0).expect("valid positive caliper")),
            &MahalanobisPreparationConfig::default(),
        )
        .expect("mahalanobis preparation should succeed");
        assert_eq!(prepared.dimension, prepared.column_names.len());
        assert_eq!(prepared.vectors.len(), 4);
        assert_eq!(
            prepared.inverse_covariance.len(),
            prepared.dimension * prepared.dimension
        );
    }

    #[test]
    fn mahalanobis_preparation_supports_rank_transform_and_full_sample_covariance() {
        let anchors = vec![
            record("a1", date(2010, 1, 1), 10.0, "north"),
            record("a2", date(2010, 1, 2), 10.0, "south"),
        ];
        let candidates = vec![
            record("c1", date(2010, 1, 3), 1.0, "south"),
            record("c2", date(2010, 1, 4), 2.0, "north"),
        ];

        let prepared = prepare_mahalanobis_distance_config(
            &anchors,
            &candidates,
            Some(DistanceCaliper::new(5.0).expect("valid positive caliper")),
            &MahalanobisPreparationConfig {
                covariance_strategy: MahalanobisCovarianceStrategy::FullSample,
                transform: MahalanobisTransform::Rank,
                ..MahalanobisPreparationConfig::default()
            },
        )
        .expect("rank + full-sample config should succeed");
        assert_eq!(prepared.vectors.len(), 4);
        assert!(
            prepared
                .inverse_covariance
                .iter()
                .all(|value| value.is_finite())
        );
    }

    #[test]
    fn euclidean_config_restricts_candidates_as_a_caliper() {
        let anchors = [record("a1", date(2010, 1, 1), 10.0, "x")];
        let candidates = [
            record("c1", date(2010, 1, 1), 11.0, "x"),
            record("c2", date(2010, 1, 1), 14.0, "x"),
            record("c3", date(2010, 1, 1), 40.0, "x"),
        ];
        let matched = |caliper: f64| {
            let prepared = prepare_euclidean_distance_config(
                &anchors,
                &candidates,
                Some(DistanceCaliper::new(caliper).expect("valid positive caliper")),
                &EuclideanPreparationConfig::default(),
            )
            .expect("euclidean preparation should succeed");
            // The region column is constant, so the distance is the age gap.
            assert_eq!(prepared.column_names, ["age"]);
            let outcome = crate::MatchJob::new_standard(&anchors, &candidates, Seed(1))
                .with_ratio(MatchRatio::new(3).expect("ratio"))
                .with_distance_config(prepared.distance_config)
                .run()
                .expect("a valid job");
            let mut ids: Vec<_> = outcome.pairs.into_iter().map(|p| p.control_id).collect();
            ids.sort_unstable();
            ids
        };
        assert_eq!(matched(5.0), [code("c1"), code("c2")]);
        assert_eq!(matched(2.0), [code("c1")]);
    }

    #[test]
    fn pooled_covariance_by_degrees_of_freedom_weights_groups_by_size() {
        let matrix = CovariateMatrix {
            row_ids: ["a1", "a2", "c1", "c2", "c3", "c4"].map(code).to_vec(),
            column_names: vec!["x".to_string()],
            values: vec![0.0, 2.0, 10.0, 12.0, 14.0, 20.0],
            n_rows: 6,
            n_cols: 1,
            dropped_columns: Vec::new(),
        };
        // Group means 1 and 14, sums of squares 2 and 56, over 6 - 2 units.
        let pooled = covariance_matrix(
            &matrix,
            2,
            4,
            MahalanobisCovarianceStrategy::PooledByDegreesOfFreedom,
        )
        .expect("pooled covariance should compute");
        assert!((pooled[0] - 14.5).abs() < 1e-12);
        // The mean of the two group variances, 2 and 56 / 3, differs.
        let mean_of_groups = covariance_matrix(
            &matrix,
            2,
            4,
            MahalanobisCovarianceStrategy::PooledWithinGroups,
        )
        .expect("pooled covariance should compute");
        assert!((mean_of_groups[0] - f64::midpoint(2.0, 56.0 / 3.0)).abs() < 1e-12);
    }

    #[test]
    fn covariance_strategy_changes_covariance_matrix() {
        let matrix = CovariateMatrix {
            row_ids: vec![code("a1"), code("a2"), code("c1"), code("c2")],
            column_names: vec!["x".to_string()],
            values: vec![0.0, 2.0, 10.0, 12.0],
            n_rows: 4,
            n_cols: 1,
            dropped_columns: Vec::new(),
        };

        let pooled = covariance_matrix(
            &matrix,
            2,
            2,
            MahalanobisCovarianceStrategy::PooledWithinGroups,
        )
        .expect("pooled covariance should compute");
        let full = covariance_matrix(&matrix, 2, 2, MahalanobisCovarianceStrategy::FullSample)
            .expect("full covariance should compute");

        assert!((pooled[0] - full[0]).abs() > 1e-12);
        assert!((pooled[0] - 2.0).abs() < 1e-12);
        assert!((full[0] - 34.666_666_666_666_664).abs() < 1e-12);
    }

    #[test]
    fn rank_transform_columns_uses_average_ranks_for_ties() {
        let mut matrix = CovariateMatrix {
            row_ids: vec![code("r1"), code("r2"), code("r3")],
            column_names: vec!["x".to_string(), "y".to_string()],
            values: vec![
                5.0, 10.0, //
                5.0, 30.0, //
                9.0, 20.0, //
            ],
            n_rows: 3,
            n_cols: 2,
            dropped_columns: Vec::new(),
        };

        rank_transform_columns(&mut matrix);

        assert!((matrix.values[0] - 1.5).abs() < 1e-12);
        assert!((matrix.values[2] - 1.5).abs() < 1e-12);
        assert!((matrix.values[4] - 3.0).abs() < 1e-12);
        assert!((matrix.values[1] - 1.0).abs() < 1e-12);
        assert!((matrix.values[3] - 3.0).abs() < 1e-12);
        assert!((matrix.values[5] - 2.0).abs() < 1e-12);
    }

    #[test]
    fn missing_value_policy_error_rejects_missing_covariate() {
        let mut anchor = BalanceRecord::new(code("a1"), date(2010, 1, 1));
        anchor
            .covariates
            .insert("age".to_string(), CovariateValue::Numeric(5.0));
        let candidate = BalanceRecord::new(code("c1"), date(2010, 1, 1));

        let config = PropensityScoreConfig {
            encoding: CovariateEncodingConfig {
                covariate_keys: vec!["age".to_string()],
                include_intercept: true,
                ..CovariateEncodingConfig::default()
            },
            ..PropensityScoreConfig::default()
        };

        let err = prepare_propensity_distance_config(&[anchor], &[candidate], &config, None)
            .expect_err("missing values should fail");
        assert!(matches!(err, Error::MissingValues { .. }));
    }

    #[test]
    fn impute_policy_handles_missing_values() {
        let mut anchor = BalanceRecord::new(code("a1"), date(2010, 1, 1));
        anchor
            .covariates
            .insert("age".to_string(), CovariateValue::Numeric(5.0));
        let candidate = BalanceRecord::new(code("c1"), date(2010, 1, 1));

        let config = PropensityScoreConfig {
            encoding: CovariateEncodingConfig {
                covariate_keys: vec!["age".to_string()],
                include_intercept: true,
                missing_value_policy: MissingValuePolicy::Impute,
                ..CovariateEncodingConfig::default()
            },
            ..PropensityScoreConfig::default()
        };

        let prepared = prepare_propensity_distance_config(&[anchor], &[candidate], &config, None)
            .expect("impute mode should succeed");
        assert_eq!(prepared.estimate.distance_scores.len(), 2);
    }

    fn record_with_duplicate_age(id: &str, day: i64, age: f64) -> BalanceRecord {
        let mut row = BalanceRecord::new(code(id), date(2010, 1, day));
        row.covariates
            .insert("age".to_string(), CovariateValue::Numeric(age));
        row.covariates
            .insert("age_twice".to_string(), CovariateValue::Numeric(2.0 * age));
        row
    }

    fn collinear_groups() -> (Vec<BalanceRecord>, Vec<BalanceRecord>) {
        let ages_anchor = [3.0, 5.0, 4.0, 9.0, 6.0];
        let ages_candidate = [1.0, 2.0, 8.0, 3.5, 7.0];
        let anchors = ages_anchor
            .iter()
            .enumerate()
            .map(|(idx, age)| {
                record_with_duplicate_age(&format!("a{idx}"), 1 + i64::try_from(idx).unwrap(), *age)
            })
            .collect();
        let candidates = ages_candidate
            .iter()
            .enumerate()
            .map(|(idx, age)| {
                record_with_duplicate_age(
                    &format!("c{idx}"),
                    10 + i64::try_from(idx).unwrap(),
                    *age,
                )
            })
            .collect();
        (anchors, candidates)
    }

    #[test]
    fn collinear_covariates_are_reported_by_the_propensity_fit() {
        let (anchors, candidates) = collinear_groups();
        let prepared = prepare_propensity_distance_config(
            &anchors,
            &candidates,
            &PropensityScoreConfig::default(),
            None,
        )
        .expect("an aliased column is dropped, as in R");
        assert_eq!(prepared.estimate.aliased_columns, ["age_twice"]);
        let position = prepared
            .estimate
            .column_names
            .iter()
            .position(|name| name == "age_twice")
            .expect("column exists");
        assert_eq!(prepared.estimate.coefficients[position], None);
        assert!(
            prepared
                .estimate
                .distance_scores
                .iter()
                .all(|score| score.is_finite())
        );
    }

    #[test]
    fn independent_covariates_report_no_aliased_column_in_the_propensity_fit() {
        let anchors = vec![
            record("a1", date(2010, 1, 1), 10.0, "north"),
            record("a2", date(2010, 1, 2), 12.0, "south"),
            record("a3", date(2010, 1, 3), 7.0, "north"),
        ];
        let candidates = vec![
            record("c1", date(2010, 1, 3), 1.0, "south"),
            record("c2", date(2010, 1, 4), 9.0, "north"),
            record("c3", date(2010, 1, 5), 5.0, "south"),
        ];
        let prepared = prepare_propensity_distance_config(
            &anchors,
            &candidates,
            &PropensityScoreConfig::default(),
            None,
        )
        .expect("propensity estimation should succeed");
        assert_eq!(prepared.estimate.aliased_columns, Vec::<String>::new());
        assert!(prepared.estimate.coefficients.iter().all(Option::is_some));
    }

    #[test]
    fn separated_data_is_flagged_and_a_short_fit_reports_non_convergence() {
        let anchors = (0..6)
            .map(|i| {
                record(
                    &format!("a{i}"),
                    date(2010, 1, 1),
                    10.0 + f64::from(i),
                    "north",
                )
            })
            .collect::<Vec<_>>();
        let candidates = (0..6)
            .map(|i| record(&format!("c{i}"), date(2010, 1, 2), f64::from(i), "north"))
            .collect::<Vec<_>>();
        let prepared = prepare_propensity_distance_config(
            &anchors,
            &candidates,
            &PropensityScoreConfig::default(),
            None,
        )
        .expect("a separated fit is returned and flagged");
        assert!(prepared.estimate.fitted_at_boundary);

        let (anchors, candidates) = collinear_groups();
        let short = PropensityScoreConfig {
            logistic: LogisticRegressionConfig {
                max_iterations: 1,
                ..LogisticRegressionConfig::default()
            },
            ..PropensityScoreConfig::default()
        };
        let prepared = prepare_propensity_distance_config(&anchors, &candidates, &short, None)
            .expect("a short fit is returned");
        assert!(!prepared.estimate.converged);
        assert!(!prepared.estimate.fitted_at_boundary);
    }

    #[test]
    fn invalid_glm_settings_and_reestimate_without_a_policy_are_errors() {
        let (anchors, candidates) = collinear_groups();
        for logistic in [
            LogisticRegressionConfig {
                max_iterations: 0,
                ..LogisticRegressionConfig::default()
            },
            LogisticRegressionConfig {
                tolerance: 0.0,
                ..LogisticRegressionConfig::default()
            },
        ] {
            let config = PropensityScoreConfig {
                logistic,
                ..PropensityScoreConfig::default()
            };
            let err = prepare_propensity_distance_config(&anchors, &candidates, &config, None)
                .expect_err("invalid settings are refused");
            assert!(matches!(err, Error::InvalidModelControl));
        }
        let config = PropensityScoreConfig {
            reestimate: true,
            ..PropensityScoreConfig::default()
        };
        let err = prepare_propensity_distance_config(&anchors, &candidates, &config, None)
            .expect_err("reestimate needs a policy");
        assert!(matches!(err, Error::ReestimateWithoutDiscard));
    }

    #[test]
    fn collinear_covariates_lower_the_rank_of_the_mahalanobis_inverse() {
        let (anchors, candidates) = collinear_groups();
        let prepared = prepare_mahalanobis_distance_config(
            &anchors,
            &candidates,
            None,
            &MahalanobisPreparationConfig::default(),
        )
        .expect("a generalised inverse should succeed");
        assert!(prepared.covariance_rank < prepared.dimension);
    }

    #[test]
    fn independent_covariates_have_a_full_rank_mahalanobis_inverse() {
        let anchors = vec![
            record("a1", date(2010, 1, 1), 10.0, "north"),
            record("a2", date(2010, 1, 2), 12.0, "south"),
            record("a3", date(2010, 1, 3), 7.0, "north"),
        ];
        let candidates = vec![
            record("c1", date(2010, 1, 3), 1.0, "south"),
            record("c2", date(2010, 1, 4), 9.0, "north"),
            record("c3", date(2010, 1, 5), 5.0, "south"),
        ];
        let prepared = prepare_mahalanobis_distance_config(
            &anchors,
            &candidates,
            None,
            &MahalanobisPreparationConfig::default(),
        )
        .expect("mahalanobis preparation should succeed");
        assert_eq!(prepared.covariance_rank, prepared.dimension);
    }

    #[test]
    fn elastic_net_fit_reports_no_aliased_column() {
        let (anchors, candidates) = collinear_groups();
        let config = PropensityScoreConfig {
            estimator: PropensityEstimator::ElasticNetLogit(ElasticNetLogisticConfig::default()),
            ..PropensityScoreConfig::default()
        };
        let prepared = prepare_propensity_distance_config(&anchors, &candidates, &config, None)
            .expect("elastic net fit should succeed");
        assert_eq!(prepared.estimate.aliased_columns, Vec::<String>::new());
    }

    #[test]
    fn helper_type_is_constructible_for_external_use() {
        let _unused = PropensityMatchedOutcome {
            outcome: PassOutcome {
                pairs: vec![MatchedPair::new(code("a"), code("c"))],
                unmatched_cases: 0,
                used_controls: 1,
                matched_cases: 1,
                avg_controls_per_case: Some(1.0),
                diagnostics: MatchDiagnostics::default(),
            },
            propensity: PropensityScoreEstimate {
                ids: Arc::from(Vec::<u32>::new()),
                probabilities: Vec::new(),
                linear_predictor: Vec::new(),
                distance_scores: Arc::from(Vec::<f64>::new()),
                index: Arc::new(OnceLock::new()),
                coefficients: Vec::new(),
                column_names: Vec::new(),
                dropped_columns: Vec::new(),
                estimator: "glm_logit",
                converged: true,
                iterations: 0,
                aliased_columns: Vec::new(),
                fitted_at_boundary: false,
                lambda: None,
                cross_validation: None,
                cbps: None,
                discarded_cases: Vec::new(),
                discarded_controls: Vec::new(),
            },
        };
    }
}
