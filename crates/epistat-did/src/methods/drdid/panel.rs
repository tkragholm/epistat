use epistat_linalg::{Mat, MatRef};
use epistat_linalg::{weighted_gram as linalg_weighted_gram, weighted_xtz};

use super::design::{DEPENDENCE_TOLERANCE, prune_design};
use crate::estimators::common::linalg::{product, solve_spd_system, solve_spd_system_multi_rhs};
use crate::estimators::common::logit::{fit_logit, is_separation};
use crate::inference::{standard_error_from_influence, validate_confidence_level};
use crate::methods::drdid::moments::normalize_weights_to_n as normalize_weights_to_n_shared;
use crate::types::{DrDidConfig, DrDidError, DrDidEstimate, DrDidObservation};
use crate::util::usize_to_f64;
use epistat_core::{FitPolicy, Separation};
use epistat_stats::sum::lanes;

/// Estimate the locally efficient panel `DR-DiD` ATT from outcome changes.
///
/// This is the panel estimator of Sant'Anna and Zhao \[1\], as
/// `DRDID::drdid_panel` computes it. Let $\Delta Y_i = Y_{i1} - Y_{i0}$, $D_i$
/// the treatment and $v_i$ the sampling weight scaled to mean one. The
/// estimator combines
///
/// - a logistic propensity score $\hat\pi(X_i)$ for $\Pr(D_i = 1 \mid X_i)$,
///   fitted by weighted maximum likelihood,
/// - a comparator outcome regression $\hat m_0(X_i)$ for
///   $\mathbb{E}[\Delta Y_i \mid D_i = 0, X_i]$, fitted by weighted least
///   squares,
/// - and the augmented inverse probability weighted estimate
///
/// $$
/// \widehat{\text{ATT}} = \frac{\sum_i w_{1,i} \lbrace \Delta Y_i - \hat m_0(X_i) \rbrace}{\sum_i w_{1,i}} -
///   \frac{\sum_i w_{0,i} \lbrace \Delta Y_i - \hat m_0(X_i) \rbrace}{\sum_i w_{0,i}},
/// $$
///
/// with $w_{1,i} = v_i D_i$ and
/// $w_{0,i} = t_i v_i \hat\pi(X_i) (1 - D_i) / \lbrace 1 - \hat\pi(X_i) \rbrace$.
///
/// The trim indicator $t_i$ is zero for a comparator whose fitted propensity
/// score is 0.995 or higher: its weight in both terms of the ATT, and in its
/// influence function, is zero. This is `DRDID::drdid_panel` at its default
/// `trim.level = 0.995`. Treated units are never trimmed, and the nuisance
/// models are fitted on every row before the trim applies. The score itself
/// is capped at `1 - propensity_clip`. [`fit_drdid_panel_nuisance`] returns
/// the fitted scores, so a caller can count the comparators the trim removes.
///
/// # References
///
/// 1. Sant'Anna PHC, Zhao J. Doubly robust difference-in-differences
///    estimators. J Econom 2020;219(1):101-22.
///    doi:10.1016/j.jeconom.2020.06.003
///
/// `DRDID::drdid_panel` (R) is the numerical parity reference.
///
/// # Errors
///
/// Returns [`DrDidError`] when inputs/configuration are invalid or nuisance models cannot be fit.
pub(crate) fn estimate_drdid_panel(
    observations: &[DrDidObservation],
    config: DrDidConfig,
) -> Result<DrDidEstimate, DrDidError> {
    validate_drdid_config(config)?;
    if observations.is_empty() {
        return Err(DrDidError::EmptyInput);
    }

    let (design, outcome_delta) = prepare_panel_data(observations)?;
    let score = PanelScore::new(&design, config)?;
    estimate_on(&design, &score, &outcome_delta, config)
}

/// Panel DR-DiD input as parallel slices, one entry per row, with the design
/// matrix in a single flat row-major buffer.
///
/// The flat layout avoids a covariate vector per row. `design_matrix_flat`
/// includes whatever intercept the caller wants and nothing is prepended, as for
/// `DrDidObservation::covariates` in [`estimate_drdid_panel`], which is a
/// finished design.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PanelFlatInput<'a> {
    /// One per row.
    pub(crate) treated: &'a [bool],
    /// Follow-up outcome minus baseline outcome, one per row.
    pub(crate) delta_outcome: &'a [f64],
    /// Sampling weight, one per row. Must be finite and positive.
    pub(crate) weight: &'a [f64],
    /// Row-major, `treated.len() * feature_count`.
    pub(crate) design_matrix_flat: &'a [f64],
    /// Columns per row, at least one.
    pub(crate) feature_count: usize,
}

/// The panel DR estimator on a design that is already flat.
///
/// Identical arithmetic to [`estimate_drdid_panel`] -- the same validation, the
/// same nuisance fits, the same influence function -- reached without building a
/// vector per row. See [`PanelFlatInput`].
///
/// # Errors
/// As [`estimate_drdid_panel`], plus [`DrDidError::InconsistentCovariateCount`]
/// if `design_matrix_flat` is not `rows * feature_count` long.
pub(crate) fn estimate_drdid_panel_flat(
    input: PanelFlatInput<'_>,
    config: DrDidConfig,
) -> Result<DrDidEstimate, DrDidError> {
    validate_drdid_config(config)?;
    if input.treated.is_empty() {
        return Err(DrDidError::EmptyInput);
    }
    let design = prepare_panel_flat(input)?;
    let score = PanelScore::new(&design, config)?;
    estimate_on(&design, &score, input.delta_outcome, config)
}

/// The panel DR estimator's two nuisance models, as
/// [`estimate_drdid_panel`] fits them for its ATT.
///
/// The fits are the estimator's own: the same pruning of `input`'s design, the
/// same weighted logistic propensity score by maximum likelihood, and the same
/// weighted least squares outcome regression among comparators, which carries
/// `config.ridge` on its diagonal. The standard errors are
/// computed here and play no part in the ATT. Neither accounts for clustering.
///
/// # Errors
/// As [`estimate_drdid_panel`], plus [`DrDidError::InconsistentCovariateCount`]
/// if `design_matrix_flat` is not `rows * feature_count` long, and
/// [`DrDidError::SingularSystem`] when
/// an information matrix cannot be inverted for the standard errors.
pub(crate) fn fit_drdid_panel_nuisance(
    input: PanelFlatInput<'_>,
    config: DrDidConfig,
) -> Result<NuisanceFit, DrDidError> {
    validate_drdid_config(config)?;
    if input.treated.is_empty() {
        return Err(DrDidError::EmptyInput);
    }
    let design = prepare_panel_flat(input)?;
    let score = PanelScore::new(&design, config)?;
    let outcome = fit_outcome_regression(&design, &score, input.delta_outcome, config)?;
    let propensity_se = propensity_model_standard_errors(&design, &score)?;
    let outcome_se =
        outcome_hc0_standard_errors(&design, &score, input.delta_outcome, &outcome.predictions)?;
    Ok(NuisanceFit {
        kept_columns: design.kept_columns,
        propensity_coefficients: score.propensity.coefficients,
        propensity_se,
        iterations: score.propensity.iterations,
        converged: score.propensity.converged,
        propensity_scores: score.propensity_scores,
        outcome_coefficients: outcome.coefficients,
        outcome_se,
        outcome_predictions: outcome.predictions,
    })
}

/// The propensity score of [`fit_drdid_panel_nuisance`], without the rest.
///
/// Runs the same validation, the same per-arm pruning of `input`'s design and
/// the same weighted logistic iterations as [`fit_drdid_panel_nuisance`], so
/// the coefficients, the iteration count and the convergence flag equal its
/// bit for bit whenever that fit succeeds. It skips the propensity and outcome
/// standard errors and the outcome regression. A design for which those would
/// fail with [`DrDidError::SingularSystem`] therefore succeeds here.
///
/// # Errors
/// As [`estimate_drdid_panel`], plus [`DrDidError::InconsistentCovariateCount`]
/// if `design_matrix_flat` is not `rows * feature_count` long, and the errors
/// of the propensity iterations.
pub(crate) fn fit_drdid_panel_propensity_coefficients(
    input: PanelFlatInput<'_>,
    config: DrDidConfig,
) -> Result<Propensity, DrDidError> {
    validate_drdid_config(config)?;
    if input.treated.is_empty() {
        return Err(DrDidError::EmptyInput);
    }
    let design = prepare_panel_flat(input)?;
    let normalized_weights = normalize_weights_to_n(&design.sampling_weights)?;
    let propensity = fit_propensity(&design, &normalized_weights, config)?;
    Ok(Propensity {
        kept_columns: design.kept_columns,
        coefficients: propensity.coefficients,
        iterations: propensity.iterations,
        converged: propensity.converged,
    })
}

/// The propensity score of the panel doubly robust estimator; see
/// [`propensity`](crate::engine::nuisance::propensity). The fields are
/// those of [`NuisanceFit`] by the names `kept_columns`,
/// `propensity_coefficients`, `iterations` and `converged`.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct Propensity {
    /// One flag per column of the caller's design, true where the fit kept it.
    pub kept_columns: Vec<bool>,
    /// Propensity score coefficients, over the kept columns.
    pub coefficients: Vec<f64>,
    /// Newton steps the propensity score took, counting the last.
    pub iterations: usize,
    /// Whether the iterations stopped at the maximum of the likelihood, as
    /// [`NuisanceFit::converged`].
    pub converged: bool,
}

/// The two nuisance models of one panel doubly robust fit; see
/// [`fit`](crate::engine::nuisance::fit).
///
/// The coefficient vectors cover the kept columns only, in the design's order.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct NuisanceFit {
    /// One flag per column of the estimators' design, true where the fit kept
    /// it, by the per-arm rule of
    /// [`independent_columns`](crate::engine::nuisance::independent_columns).
    pub kept_columns: Vec<bool>,
    /// Propensity score coefficients.
    pub propensity_coefficients: Vec<f64>,
    /// Their model-based standard errors: the root of the diagonal of the
    /// inverse information matrix at the solution, without the ridge.
    pub propensity_se: Vec<f64>,
    /// Newton steps the propensity score took, counting the last.
    pub iterations: usize,
    /// Whether the iterations stopped at the maximum of the likelihood: the
    /// deviance changed by less than a relative `tolerance` and the score
    /// equations hold to the same tolerance. False when the iteration budget
    /// ran out, or when a step overshot to fitted values of 0 and 1 from
    /// which the iterations cannot return. The estimators refuse such a
    /// score; see [`two_period`](crate::two_period#propensity-scores-that-do-not-converge).
    pub converged: bool,
    /// The fitted propensity score of every row, capped at
    /// `1 - propensity_clip`.
    pub propensity_scores: Vec<f64>,
    /// Outcome regression coefficients, fitted among comparators.
    pub outcome_coefficients: Vec<f64>,
    /// Their heteroskedasticity-robust (HC0) standard errors.
    pub outcome_se: Vec<f64>,
    /// The outcome regression's prediction for every row.
    pub outcome_predictions: Vec<f64>,
}

/// The panel doubly robust estimate of the outcome changes `outcome_delta`,
/// one per row of `design`, whose propensity score is `score`.
///
/// The design and the score do not depend on the outcome, so a caller with
/// several outcomes on the same units computes them once.
///
/// # Errors
/// As [`estimate_drdid_panel`].
pub(crate) fn estimate_on(
    design: &PanelDesign,
    score: &PanelScore,
    outcome_delta: &[f64],
    config: DrDidConfig,
) -> Result<DrDidEstimate, DrDidError> {
    check_outcome(outcome_delta)?;
    let outcome = fit_outcome_regression(design, score, outcome_delta, config)?;
    let weighting = score.weighting.as_ref().map_err(Clone::clone)?;
    let panel_att = estimate_panel_att_and_influence(
        design,
        score,
        weighting,
        outcome_delta,
        &outcome.predictions,
    )?;

    let se = standard_error_from_influence(&panel_att.influence_function);
    let (ci_low, ci_high) = crate::methods::drdid::confidence_interval(
        panel_att.att,
        se,
        &panel_att.influence_function,
        config,
    );

    Ok(DrDidEstimate {
        att: panel_att.att,
        se,
        ci_low,
        ci_high,
        treated_n: design.treated_n,
        control_n: design.control_n,
        total_weight: design.total_weight,
        influence_function: panel_att.influence_function,
        design_columns_dropped: design.design_columns_dropped,
    })
}

fn check_outcome(outcome_delta: &[f64]) -> Result<(), DrDidError> {
    match outcome_delta.iter().find(|value| !value.is_finite()) {
        Some(&value) => Err(DrDidError::InvalidOutcome { value }),
        None => Ok(()),
    }
}

fn prepare_panel_flat(input: PanelFlatInput<'_>) -> Result<PanelDesign, DrDidError> {
    let observation_count = input.treated.len();
    if input.delta_outcome.len() != observation_count {
        return Err(DrDidError::InconsistentCovariateCount {
            expected: observation_count * input.feature_count.max(1),
            actual: input.design_matrix_flat.len(),
        });
    }
    check_outcome(input.delta_outcome)?;
    PanelDesign::new(
        input.treated,
        input.weight,
        input.design_matrix_flat,
        input.feature_count,
    )
}

/// Row groups for [`prune_design`]: the comparison arm is 0, the treated arm 1.
fn arms(treated_indicator: &[f64]) -> Vec<usize> {
    treated_indicator
        .iter()
        .map(|&treated| usize::from(treated > 0.5))
        .collect()
}

/// The units of one panel fit: their arms, weights and covariates, without
/// an outcome.
pub(crate) struct PanelDesign {
    /// Columns of `design_matrix_flat` per row, AFTER pruning: the intercept
    /// plus the covariates this sample can identify. See [`prune_design`].
    feature_count: usize,
    design_columns_dropped: usize,
    /// One flag per input column, true where pruning kept it.
    kept_columns: Vec<bool>,
    treated_n: usize,
    control_n: usize,
    total_weight: f64,
    treated_indicator: Vec<f64>,
    sampling_weights: Vec<f64>,
    design_matrix_flat: Vec<f64>,
}

impl PanelDesign {
    /// The design of `treated.len()` rows, with the weights `weight` and the
    /// row-major `design_matrix_flat` of `feature_count` columns, as in
    /// [`PanelFlatInput`], pruned to the columns each arm identifies.
    ///
    /// # Errors
    /// The errors of [`estimate_drdid_panel`] that do not concern the
    /// outcome or a nuisance model, and
    /// [`DrDidError::InconsistentCovariateCount`] for columns of the wrong
    /// length.
    pub(crate) fn new(
        treated: &[bool],
        weight: &[f64],
        design_matrix_flat: &[f64],
        feature_count: usize,
    ) -> Result<Self, DrDidError> {
        let observation_count = treated.len();
        let feature_count = feature_count.max(1);
        if weight.len() != observation_count
            || design_matrix_flat.len() != observation_count * feature_count
        {
            return Err(DrDidError::InconsistentCovariateCount {
                expected: observation_count * feature_count,
                actual: design_matrix_flat.len(),
            });
        }
        if let Some(&value) = weight.iter().find(|w| !w.is_finite() || **w <= 0.0) {
            return Err(DrDidError::InvalidWeight { value });
        }
        if let Some(&value) = design_matrix_flat.iter().find(|x| !x.is_finite()) {
            return Err(DrDidError::InvalidCovariate { value });
        }
        Self::pruned(
            treated.iter().map(|&d| f64::from(u8::from(d))).collect(),
            weight.to_vec(),
            design_matrix_flat,
            feature_count,
        )
    }

    /// The design of checked columns.
    fn pruned(
        treated_indicator: Vec<f64>,
        sampling_weights: Vec<f64>,
        design_matrix_flat: &[f64],
        feature_count: usize,
    ) -> Result<Self, DrDidError> {
        let treated_n = treated_indicator.iter().filter(|&&d| d > 0.5).count();
        let control_n = treated_indicator.len() - treated_n;
        let mut total_weight = 0.0_f64;
        for weight in &sampling_weights {
            total_weight += weight;
        }
        if treated_n == 0 {
            return Err(DrDidError::NoTreated);
        }
        if control_n == 0 {
            return Err(DrDidError::NoControl);
        }
        let design = prune_design(
            design_matrix_flat,
            feature_count,
            &arms(&treated_indicator),
            &sampling_weights,
            DEPENDENCE_TOLERANCE,
        )?;
        Ok(Self {
            feature_count: design.feature_count,
            design_columns_dropped: design.dropped,
            kept_columns: design.kept,
            treated_n,
            control_n,
            total_weight,
            treated_indicator,
            sampling_weights,
            design_matrix_flat: design.design_flat,
        })
    }

    /// The kept columns, row-major.
    pub(crate) fn columns(&self) -> &[f64] {
        &self.design_matrix_flat
    }

    /// How many columns [`columns`](Self::columns) has.
    pub(crate) const fn feature_count(&self) -> usize {
        self.feature_count
    }

    /// 1 for a treated row and 0 for a comparator.
    pub(crate) fn treated_indicator(&self) -> &[f64] {
        &self.treated_indicator
    }
}

/// The propensity score of a [`PanelDesign`], and what the estimate needs of
/// the design beside the outcome.
pub(crate) struct PanelScore {
    normalized_weights: Vec<f64>,
    propensity: LogisticIrlsFit,
    propensity_scores: Vec<f64>,
    /// The comparators' rows of the design, which the outcome regression is
    /// fitted on, with their normalised weights.
    control_design: Vec<f64>,
    control_weights: Vec<f64>,
    /// The regression's normal matrix, with the ridge on its diagonal.
    control_normal: Result<Vec<f64>, DrDidError>,
    /// The weights of the ATT; the error is that of a score that cannot give
    /// them.
    weighting: Result<Weighting, DrDidError>,
}

/// The weights of the two terms of the ATT and their influence, by row.
struct Weighting {
    treated: Vec<f64>,
    control: Vec<f64>,
    mean_treated: f64,
    mean_control: f64,
    /// The comparators' $X^\top W X / n$, row-major.
    outcome_bread: Vec<f64>,
    propensity_influence: Result<Mat<f64>, DrDidError>,
    treated_moment: Vec<f64>,
    control_moment: Vec<f64>,
}

impl PanelScore {
    /// The propensity score of `design` by weighted maximum likelihood. A
    /// score that has not converged is refused by [`estimate_on`], unless
    /// `config` accepts it.
    ///
    /// # Errors
    /// The errors of [`estimate_drdid_panel`] for the propensity model.
    pub(crate) fn new(design: &PanelDesign, config: DrDidConfig) -> Result<Self, DrDidError> {
        let normalized_weights = normalize_weights_to_n(&design.sampling_weights)?;
        let propensity = fit_propensity(design, &normalized_weights, config)?;
        let propensity_scores = predict_logistic_scores(
            &design.design_matrix_flat,
            design.feature_count,
            &propensity.coefficients,
            config.propensity_clip,
        );
        let mut control_design = Vec::with_capacity(design.control_n * design.feature_count);
        let mut control_weights = Vec::with_capacity(design.control_n);
        for ((row, &treated), &weight) in design
            .design_matrix_flat
            .chunks_exact(design.feature_count)
            .zip(&design.treated_indicator)
            .zip(&normalized_weights)
        {
            if treated < 0.5 {
                control_design.extend_from_slice(row);
                control_weights.push(weight);
            }
        }
        let control_normal = weighted_normal_matrix(
            &control_design,
            design.feature_count,
            &control_weights,
            config.ridge,
        );
        let weighting = propensity
            .at_maximum(config.nuisance)
            .and_then(|_| Weighting::new(design, &normalized_weights, &propensity_scores));
        Ok(Self {
            normalized_weights,
            propensity,
            propensity_scores,
            control_design,
            control_weights,
            control_normal,
            weighting,
        })
    }
}

fn fit_propensity(
    design: &PanelDesign,
    normalized_weights: &[f64],
    config: DrDidConfig,
) -> Result<LogisticIrlsFit, DrDidError> {
    fit_logistic_irls(
        LogisticIrlsInputs {
            design_matrix_flat: &design.design_matrix_flat,
            feature_count: design.feature_count,
            treated_indicator: &design.treated_indicator,
            normalized_weights,
        },
        LogisticIrlsSettings {
            max_iter: config.max_iter,
            tol: config.tol,
            separation: config.nuisance.get_separation(),
        },
    )
}

/// The weighted least squares regression of the outcome change among the
/// comparators, and its prediction for every row.
struct OutcomeRegression {
    coefficients: Vec<f64>,
    predictions: Vec<f64>,
}

struct PanelAttEstimate {
    att: f64,
    influence_function: Vec<f64>,
}

/// Comparators at or above this propensity score are trimmed from the ATT, as
/// at `DRDID::drdid_panel`'s default `trim.level`.
const PANEL_TRIM_LEVEL: f64 = 0.995;

/// The design of `observations` and their outcome changes.
fn prepare_panel_data(
    observations: &[DrDidObservation],
) -> Result<(PanelDesign, Vec<f64>), DrDidError> {
    let covariate_count = observations.first().map_or(0, |row| row.covariates.len());
    let feature_count = covariate_count.max(1);
    let observation_count = observations.len();

    let mut treated_indicator = Vec::with_capacity(observation_count);
    let mut outcome_delta = Vec::with_capacity(observation_count);
    let mut sampling_weights = Vec::with_capacity(observation_count);
    let mut design_matrix_flat = Vec::with_capacity(observation_count * feature_count);

    for row in observations {
        if row.covariates.len() != covariate_count {
            return Err(DrDidError::InconsistentCovariateCount {
                expected: covariate_count,
                actual: row.covariates.len(),
            });
        }
        if !row.delta_outcome.is_finite() {
            return Err(DrDidError::InvalidOutcome {
                value: row.delta_outcome,
            });
        }
        if !row.weight.is_finite() || row.weight <= 0.0 {
            return Err(DrDidError::InvalidWeight { value: row.weight });
        }
        for covariate in &row.covariates {
            if !covariate.is_finite() {
                return Err(DrDidError::InvalidCovariate { value: *covariate });
            }
        }

        treated_indicator.push(f64::from(u8::from(row.treated)));
        outcome_delta.push(row.delta_outcome);
        sampling_weights.push(row.weight);
        if covariate_count == 0 {
            design_matrix_flat.push(1.0);
        } else {
            design_matrix_flat.extend_from_slice(&row.covariates);
        }
    }

    let design = PanelDesign::pruned(
        treated_indicator,
        sampling_weights,
        &design_matrix_flat,
        feature_count,
    )?;
    Ok((design, outcome_delta))
}

fn fit_outcome_regression(
    design: &PanelDesign,
    score: &PanelScore,
    outcome_delta: &[f64],
    config: DrDidConfig,
) -> Result<OutcomeRegression, DrDidError> {
    let control_outcome: Vec<f64> = outcome_delta
        .iter()
        .zip(&design.treated_indicator)
        .filter(|&(_, &treated)| treated < 0.5)
        .map(|(&delta, _)| delta)
        .collect();
    let coefficients = solve_weighted_linear(
        &score.control_design,
        design.feature_count,
        score.control_normal.as_ref().map_err(Clone::clone)?,
        &control_outcome,
        &score.control_weights,
        config.ridge,
    )?;
    let predictions = predict_linear(
        &design.design_matrix_flat,
        design.feature_count,
        &coefficients,
    );
    Ok(OutcomeRegression {
        coefficients,
        predictions,
    })
}

/// The model-based standard errors of the propensity score: the root of the
/// diagonal of $\lbrace X^\top \operatorname{diag}(w p (1 - p)) X \rbrace^{-1}$ over every row.
fn propensity_model_standard_errors(
    design: &PanelDesign,
    score: &PanelScore,
) -> Result<Vec<f64>, DrDidError> {
    let information = weighted_gram(design, |row| {
        let p = score.propensity_scores[row];
        score.normalized_weights[row] * p * (1.0 - p)
    });
    let inverse = spd_inverse(&information, design.feature_count)?;
    Ok((0..design.feature_count)
        .map(|i| inverse[(i, i)].max(0.0).sqrt())
        .collect())
}

/// The HC0 standard errors of the outcome regression among comparators:
/// $B^{-1} M B^{-1}$ with $B = X^\top W X$ and
/// $M = X^\top \operatorname{diag}\lbrace (w r)^2 \rbrace X$ over comparators,
/// $r$ the residual.
fn outcome_hc0_standard_errors(
    design: &PanelDesign,
    score: &PanelScore,
    outcome_delta: &[f64],
    outcome_predictions: &[f64],
) -> Result<Vec<f64>, DrDidError> {
    let comparator = |row: usize| design.treated_indicator[row] < 0.5;
    let bread = weighted_gram(design, |row| {
        if comparator(row) {
            score.normalized_weights[row]
        } else {
            0.0
        }
    });
    let meat = weighted_gram(design, |row| {
        if comparator(row) {
            let scaled =
                score.normalized_weights[row] * (outcome_delta[row] - outcome_predictions[row]);
            scaled * scaled
        } else {
            0.0
        }
    });
    let feature_count = design.feature_count;
    let bread_inverse = spd_inverse(&bread, feature_count)?;
    let meat = Mat::from_fn(feature_count, feature_count, |row, col| {
        meat[row * feature_count + col]
    });
    let covariance =
        epistat_inference::sandwich::sandwich_with_inverse(bread_inverse.as_ref(), meat.as_ref());
    Ok((0..feature_count)
        .map(|i| covariance[(i, i)].max(0.0).sqrt())
        .collect())
}

/// $X^\top \operatorname{diag}(\text{weight}) X$ over every row, row-major. The weights are not negative.
fn weighted_gram(design: &PanelDesign, weight: impl Fn(usize) -> f64) -> Vec<f64> {
    let feature_count = design.feature_count;
    let row_count = design.treated_indicator.len();
    let weights: Vec<f64> = (0..row_count).map(weight).collect();
    let rows = MatRef::from_row_major_slice(&design.design_matrix_flat, row_count, feature_count);
    let gram = linalg_weighted_gram(rows, &weights)
        .expect("the weights are products of non-negative factors");
    row_major(gram.as_ref())
}

/// The entries of a matrix, row after row.
fn row_major(matrix: MatRef<'_, f64>) -> Vec<f64> {
    (0..matrix.nrows())
        .flat_map(|row| (0..matrix.ncols()).map(move |col| matrix[(row, col)]))
        .collect()
}

fn spd_inverse(matrix: &[f64], size: usize) -> Result<Mat<f64>, DrDidError> {
    solve_spd_system_multi_rhs(matrix, &Mat::identity(size, size))
        .map_err(|_| DrDidError::SingularSystem)
}

impl Weighting {
    fn new(
        design: &PanelDesign,
        normalized_weights: &[f64],
        propensity_scores: &[f64],
    ) -> Result<Self, DrDidError> {
        let observation_count = design.treated_indicator.len();
        let n_f = observation_count_f64(observation_count);
        let mut treated_weights = Vec::with_capacity(observation_count);
        let mut control_weights = Vec::with_capacity(observation_count);
        let mut hessian_weights = Vec::with_capacity(observation_count);
        for ((treated, propensity_score), normalized_weight) in design
            .treated_indicator
            .iter()
            .zip(propensity_scores)
            .zip(normalized_weights)
        {
            let trim = if *treated < 0.5 && *propensity_score >= PANEL_TRIM_LEVEL {
                0.0
            } else {
                1.0
            };
            treated_weights.push(trim * (normalized_weight * treated));
            control_weights.push(
                trim * normalized_weight * propensity_score * (1.0 - treated)
                    / (1.0 - propensity_score),
            );
            hessian_weights.push(propensity_score * (1.0 - propensity_score) * normalized_weight);
        }

        let mean_treated = lanes::sum(&treated_weights) / n_f;
        let mean_control = lanes::sum(&control_weights) / n_f;
        if mean_treated <= 0.0 {
            return Err(DrDidError::NoTreated);
        }
        if mean_control <= 0.0 {
            return Err(DrDidError::NoControl);
        }

        let ones = vec![1.0; observation_count];
        Ok(Self {
            mean_treated,
            mean_control,
            outcome_bread: scaled_gram(design, |row| {
                (normalized_weights[row] * (1.0 - design.treated_indicator[row]) / n_f).sqrt()
            }),
            propensity_influence: propensity_score_influence(
                design,
                normalized_weights,
                &hessian_weights,
                propensity_scores,
            ),
            treated_moment: column_means(design, &treated_weights, &ones),
            control_moment: column_means(design, &control_weights, &ones),
            treated: treated_weights,
            control: control_weights,
        })
    }
}

fn estimate_panel_att_and_influence(
    design: &PanelDesign,
    score: &PanelScore,
    weighting: &Weighting,
    outcome_delta: &[f64],
    outcome_predictions: &[f64],
) -> Result<PanelAttEstimate, DrDidError> {
    let observation_count = design.treated_indicator.len();
    let n_f = observation_count_f64(observation_count);
    let residuals: Vec<f64> = outcome_delta
        .iter()
        .zip(outcome_predictions)
        .map(|(delta, prediction)| delta - prediction)
        .collect();
    let contributions = |weights: &[f64]| -> Vec<f64> {
        weights.iter().zip(&residuals).map(|(w, r)| w * r).collect()
    };
    let treated_contributions = contributions(&weighting.treated);
    let control_contributions = contributions(&weighting.control);
    let treated_eta = (lanes::sum(&treated_contributions) / n_f) / weighting.mean_treated;
    let control_eta = (lanes::sum(&control_contributions) / n_f) / weighting.mean_control;

    let wols_influence = weighted_outcome_influence(design, score, weighting, &residuals)?;
    let propensity_influence = weighting
        .propensity_influence
        .as_ref()
        .map_err(Clone::clone)?;
    let centred: Vec<f64> = residuals.iter().map(|r| r - control_eta).collect();
    let control_ps_moment = column_means(design, &weighting.control, &centred);

    let influence_function = (0..observation_count)
        .map(|row| {
            let wols = wols_influence.col_as_slice(row);
            let treated_main = treated_contributions[row] - weighting.treated[row] * treated_eta;
            let treated_component =
                (treated_main - dot(wols, &weighting.treated_moment)) / weighting.mean_treated;

            let control_main = control_contributions[row] - weighting.control[row] * control_eta;
            let control_ps = dot(propensity_influence.col_as_slice(row), &control_ps_moment);
            let control_component = (control_main + control_ps
                - dot(wols, &weighting.control_moment))
                / weighting.mean_control;

            treated_component - control_component
        })
        .collect();

    Ok(PanelAttEstimate {
        att: treated_eta - control_eta,
        influence_function,
    })
}

/// $\sum_i r_i^2 x_i x_i^\top$ over the rows $x_i$ of the design, row-major,
/// with $r_i$ the `root` of row $i$.
fn scaled_gram(design: &PanelDesign, root: impl Fn(usize) -> f64) -> Vec<f64> {
    let feature_count = design.feature_count;
    let columns = &design.design_matrix_flat;
    let scaled = Mat::from_fn(design.treated_indicator.len(), feature_count, |row, col| {
        columns[row * feature_count + col] * root(row)
    });
    row_major(product(scaled.transpose(), scaled.as_ref()).as_ref())
}

/// The influence of the outcome regression's coefficients, one column per
/// row: column $i$ is $(X^\top W X / n)^{-1} w_i r_i x_i$, with $W$ the
/// comparators' weights, $w_i$ row $i$'s entry of it, $r_i$ its residual and
/// $x_i$ its covariates.
fn weighted_outcome_influence(
    design: &PanelDesign,
    score: &PanelScore,
    weighting: &Weighting,
    residuals: &[f64],
) -> Result<Mat<f64>, DrDidError> {
    let feature_count = design.feature_count;
    let columns = &design.design_matrix_flat;
    let features = Mat::from_fn(feature_count, residuals.len(), |col, row| {
        score.normalized_weights[row]
            * (1.0 - design.treated_indicator[row])
            * residuals[row]
            * columns[row * feature_count + col]
    });
    solve_spd_system_multi_rhs(&weighting.outcome_bread, &features)
        .map_err(|_| DrDidError::SingularSystem)
}

/// The influence of the propensity score's coefficients, one column per
/// row: column $i$ is $n H^{-1} v_i (D_i - \hat\pi_i) x_i$, with
/// $H = \sum_j v_j \hat\pi_j (1 - \hat\pi_j) x_j x_j^\top$ the Hessian and
/// $v_i (D_i - \hat\pi_i) x_i$ row $i$'s score.
fn propensity_score_influence(
    design: &PanelDesign,
    normalized_weights: &[f64],
    hessian_weights: &[f64],
    propensity_scores: &[f64],
) -> Result<Mat<f64>, DrDidError> {
    let observation_count = design.treated_indicator.len();
    let feature_count = design.feature_count;
    let columns = &design.design_matrix_flat;
    let hessian = scaled_gram(design, |row| hessian_weights[row].sqrt());

    let scale = usize_to_f64(observation_count);
    let score_rows = Mat::from_fn(feature_count, observation_count, |col, row| {
        let score_scalar =
            normalized_weights[row] * (design.treated_indicator[row] - propensity_scores[row]);
        score_scalar * columns[row * feature_count + col]
    });
    let mut influence = solve_spd_system_multi_rhs(&hessian, &score_rows)
        .map_err(|_| DrDidError::SingularSystem)?;
    for row in 0..observation_count {
        for value in influence.col_as_slice_mut(row) {
            *value *= scale;
        }
    }
    Ok(influence)
}

fn column_means(design: &PanelDesign, row_weights: &[f64], row_values: &[f64]) -> Vec<f64> {
    let observation_count = design.treated_indicator.len();
    let feature_count = design.feature_count;
    let mut means = vec![0.0; feature_count];
    for (row_index, row) in design
        .design_matrix_flat
        .chunks_exact(feature_count)
        .enumerate()
    {
        let scalar = row_weights[row_index] * row_values[row_index]
            / observation_count_f64(observation_count);
        for (mean, x) in means.iter_mut().zip(row) {
            *mean += scalar * x;
        }
    }
    means
}

fn observation_count_f64(observation_count: usize) -> f64 {
    usize_to_f64(observation_count)
}

pub(super) fn validate_drdid_config(config: DrDidConfig) -> Result<(), DrDidError> {
    if !validate_confidence_level(config.confidence_level) {
        return Err(DrDidError::InvalidConfig(
            "confidence_level must be finite and in (0, 1)".to_string(),
        ));
    }
    if !config.propensity_clip.is_finite()
        || config.propensity_clip <= 0.0
        || config.propensity_clip >= 0.5
    {
        return Err(DrDidError::InvalidConfig(
            "propensity_clip must be finite and in (0, 0.5)".to_string(),
        ));
    }
    if !config.ridge.is_finite() || config.ridge < 0.0 {
        return Err(DrDidError::InvalidConfig(
            "ridge must be finite and non-negative".to_string(),
        ));
    }
    if config.max_iter == 0 {
        return Err(DrDidError::InvalidConfig(
            "max_iter must be > 0".to_string(),
        ));
    }
    if !config.tol.is_finite() || config.tol <= 0.0 {
        return Err(DrDidError::InvalidConfig(
            "tol must be finite and > 0".to_string(),
        ));
    }
    Ok(())
}

fn normalize_weights_to_n(weights: &[f64]) -> Result<Vec<f64>, DrDidError> {
    normalize_weights_to_n_shared(weights)
        .map_err(|_| DrDidError::InvalidConfig("sum of weights must be > 0".to_string()))
}

fn dot(left: &[f64], right: &[f64]) -> f64 {
    lanes::dot(left, right)
}

#[derive(Clone, Copy)]
pub(super) struct LogisticIrlsInputs<'a> {
    pub(super) design_matrix_flat: &'a [f64],
    pub(super) feature_count: usize,
    pub(super) treated_indicator: &'a [f64],
    pub(super) normalized_weights: &'a [f64],
}

/// The propensity score's coefficients and how the iterations ended.
#[derive(Debug)]
pub(super) struct LogisticIrlsFit {
    pub(super) coefficients: Vec<f64>,
    iterations: usize,
    converged: bool,
}

impl LogisticIrlsFit {
    /// The coefficients, for an estimate: those of a fit that has not
    /// converged are refused.
    /// `policy` may accept a fit that has not converged.
    pub(super) fn at_maximum(&self, policy: FitPolicy) -> Result<&[f64], DrDidError> {
        if self.converged || policy.get_non_convergence().accepts() {
            Ok(&self.coefficients)
        } else {
            Err(DrDidError::PropensityFit)
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct LogisticIrlsSettings {
    pub(super) max_iter: usize,
    pub(super) tol: f64,
    pub(super) separation: Separation,
}

pub(super) fn fit_weighted_linear(
    design_matrix_flat: &[f64],
    feature_count: usize,
    outcome: &[f64],
    normalized_weights: &[f64],
    ridge: f64,
) -> Result<Vec<f64>, DrDidError> {
    let normal =
        weighted_normal_matrix(design_matrix_flat, feature_count, normalized_weights, ridge)?;
    solve_weighted_linear(
        design_matrix_flat,
        feature_count,
        &normal,
        outcome,
        normalized_weights,
        ridge,
    )
}

/// $X^\top W X$ with `ridge` added on the diagonal, row-major.
fn weighted_normal_matrix(
    design_matrix_flat: &[f64],
    feature_count: usize,
    normalized_weights: &[f64],
    ridge: f64,
) -> Result<Vec<f64>, DrDidError> {
    let design =
        MatRef::from_row_major_slice(design_matrix_flat, normalized_weights.len(), feature_count);
    let gram =
        linalg_weighted_gram(design, normalized_weights).map_err(|_| DrDidError::SingularSystem)?;
    let mut normal_matrix = row_major(gram.as_ref());
    for feature_index in 0..feature_count {
        normal_matrix[feature_index * feature_count + feature_index] += ridge;
    }
    Ok(normal_matrix)
}

/// The weighted least squares coefficients of `outcome`, from the design's
/// [`weighted_normal_matrix`].
fn solve_weighted_linear(
    design_matrix_flat: &[f64],
    feature_count: usize,
    normal_matrix: &[f64],
    outcome: &[f64],
    normalized_weights: &[f64],
    ridge: f64,
) -> Result<Vec<f64>, DrDidError> {
    let observation_count = outcome.len();
    let design = MatRef::from_row_major_slice(design_matrix_flat, observation_count, feature_count);
    let rhs_mat = weighted_xtz(design, normalized_weights, outcome)
        .map_err(|_| DrDidError::SingularSystem)?;
    let rhs_vector: Vec<f64> = (0..feature_count).map(|j| rhs_mat[(j, 0)]).collect();

    match solve_spd_system(normal_matrix, &rhs_vector) {
        Ok(solution) => Ok(solution),
        Err(_) if ridge > 0.0 && ridge <= 1e-6 => {
            let weighted_design = Mat::from_fn(observation_count, feature_count, |row, col| {
                design[(row, col)] * normalized_weights[row].sqrt()
            });
            let weighted_outcome = Mat::from_fn(observation_count, 1, |row, _| {
                normalized_weights[row].sqrt() * outcome[row]
            });
            let solution = epistat_linalg::solve::least_squares(
                weighted_design.as_ref(),
                weighted_outcome.as_ref(),
            )
            .map_err(|_| DrDidError::SingularSystem)?;
            let mut out = vec![0.0; feature_count];
            for feature_index in 0..feature_count {
                let value = solution[(feature_index, 0)];
                if !value.is_finite() {
                    return Err(DrDidError::SingularSystem);
                }
                out[feature_index] = value;
            }
            Ok(out)
        }
        Err(_) => Err(DrDidError::SingularSystem),
    }
}

/// The weighted logit maximum likelihood fit, `glm(family = binomial)` with
/// `epsilon = tol` and `maxit = max_iter`.
pub(super) fn fit_logistic_irls(
    inputs: LogisticIrlsInputs<'_>,
    settings: LogisticIrlsSettings,
) -> Result<LogisticIrlsFit, DrDidError> {
    let observation_count = inputs.treated_indicator.len();
    let design = MatRef::from_row_major_slice(
        inputs.design_matrix_flat,
        observation_count,
        inputs.feature_count,
    );
    let fit = fit_logit(
        design,
        inputs.treated_indicator,
        Some(inputs.normalized_weights),
        settings.tol,
        settings.max_iter.max(1),
        settings.separation,
    )
    .map_err(|error| {
        if is_separation(&error) {
            DrDidError::Separation
        } else {
            DrDidError::SingularSystem
        }
    })?;
    Ok(LogisticIrlsFit {
        coefficients: fit.coefficients,
        iterations: fit.iterations,
        converged: fit.converged,
    })
}

pub(super) fn predict_linear(x: &[f64], p: usize, beta: &[f64]) -> Vec<f64> {
    let n = x.len() / p;
    let mut out = Vec::with_capacity(n);
    for row_idx in 0..n {
        let x_row = &x[row_idx * p..(row_idx + 1) * p];
        out.push(dot(x_row, beta));
    }
    out
}

pub(super) fn predict_logistic_scores(x: &[f64], p: usize, beta: &[f64], clip: f64) -> Vec<f64> {
    predict_linear(x, p, beta)
        .into_iter()
        .map(|value| sigmoid(value).min(1.0 - clip))
        .collect()
}

/// The logistic function of `value` clamped to $\lbrack -35, 35 \rbrack$, so a
/// score is never closer to 0 or 1 than $\operatorname{expit}(35)$ is.
fn sigmoid(value: f64) -> f64 {
    epistat_stats::logistic::expit(value.clamp(-35.0, 35.0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use epistat_kernels::math;

    /// Two strata of a binary covariate: two cases of ten at $x = 0$, six of
    /// ten at $x = 1$, so a saturated score is 0.2 and 0.6.
    fn strata() -> (Vec<bool>, Vec<f64>, Vec<f64>) {
        let mut treated = Vec::new();
        let mut delta = Vec::new();
        let mut design = Vec::new();
        for (x, cases) in [(0.0, 2), (1.0, 6)] {
            for unit in 0..10_i32 {
                let case = unit < cases;
                treated.push(case);
                delta.push(
                    3.0_f64 * x
                        + 5.0
                        + if case { -2.0 } else { 0.0 }
                        + f64::from(unit) * f64::from(unit) * 0.01,
                );
                design.extend_from_slice(&[1.0, x]);
            }
        }
        (treated, delta, design)
    }

    fn flat<'a>(
        treated: &'a [bool],
        delta: &'a [f64],
        weight: &'a [f64],
        design: &'a [f64],
        feature_count: usize,
    ) -> PanelFlatInput<'a> {
        PanelFlatInput {
            treated,
            delta_outcome: delta,
            weight,
            design_matrix_flat: design,
            feature_count,
        }
    }

    #[test]
    fn a_saturated_nuisance_fit_has_the_closed_form_coefficients_and_errors() {
        let (treated, delta, design) = strata();
        let weight = vec![1.0; treated.len()];
        let fit = fit_drdid_panel_nuisance(
            flat(&treated, &delta, &weight, &design, 2),
            DrDidConfig::default(),
        )
        .unwrap();
        assert!(fit.converged);
        assert!(fit.iterations > 0);
        assert_eq!(fit.kept_columns, vec![true, true]);

        // logit(0.2) and logit(0.6) - logit(0.2), with variances
        // 1 / (n p (1 - p)) per stratum.
        let ps = &fit.propensity_coefficients;
        assert!((ps[0] - math::ln(0.25_f64)).abs() < 1e-7);
        assert!((ps[1] - (math::ln(1.5_f64) - math::ln(0.25_f64))).abs() < 1e-7);
        assert!((fit.propensity_scores[0] - 0.2).abs() < 1e-8);
        assert!((fit.propensity_scores[10] - 0.6).abs() < 1e-8);
        let var0: f64 = 1.0 / (10.0 * 0.2 * 0.8);
        let var1: f64 = 1.0 / (10.0 * 0.6 * 0.4);
        assert!((fit.propensity_se[0] - var0.sqrt()).abs() < 1e-7);
        assert!((fit.propensity_se[1] - (var0 + var1).sqrt()).abs() < 1e-7);

        // Comparator means per stratum, and HC0 variances sum(r^2) / n^2.
        let comparators = |lo: usize, hi: usize| -> (f64, f64) {
            let rows: Vec<f64> = (lo..hi).map(|r| delta[r]).collect();
            let n = usize_to_f64(rows.len());
            let mean = rows.iter().sum::<f64>() / n;
            let ss = rows.iter().map(|v| math::powi(v - mean, 2)).sum::<f64>();
            (mean, ss / (n * n))
        };
        let (mean0, hc0) = comparators(2, 10);
        let (mean1, hc1) = comparators(16, 20);
        let or = &fit.outcome_coefficients;
        // The outcome regression carries `config.ridge` on its diagonal.
        assert!((or[0] - mean0).abs() < 1e-7);
        assert!((or[1] - (mean1 - mean0)).abs() < 1e-7);
        assert!((fit.outcome_se[0] - hc0.sqrt()).abs() < 1e-7);
        assert!((fit.outcome_se[1] - (hc0 + hc1).sqrt()).abs() < 1e-7);
        assert!((fit.outcome_predictions[0] - mean0).abs() < 1e-7);
        assert!((fit.outcome_predictions[19] - mean1).abs() < 1e-7);
    }

    /// The ATT from a nuisance fit, comparators at or above `trim` given no
    /// weight.
    fn att_from(
        fit: &NuisanceFit,
        treated: &[bool],
        delta: &[f64],
        weight: &[f64],
        trim: f64,
    ) -> f64 {
        let (mut case_sum, mut case_weight) = (0.0, 0.0);
        let (mut comp_sum, mut comp_weight) = (0.0, 0.0);
        for row in 0..treated.len() {
            let residual = delta[row] - fit.outcome_predictions[row];
            let p = fit.propensity_scores[row];
            if treated[row] {
                case_sum += weight[row] * residual;
                case_weight += weight[row];
            } else if p < trim {
                let odds = weight[row] * p / (1.0 - p);
                comp_sum += odds * residual;
                comp_weight += odds;
            }
        }
        case_sum / case_weight - comp_sum / comp_weight
    }

    /// A panel with a stratum of 400 units of which one is a comparator, so
    /// its score is above the trim, a column held only by cases, and a column
    /// that repeats another.
    fn panel_with_a_trimmed_comparator() -> (Vec<bool>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut state = 7_u64;
        let mut uniform = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            usize_to_f64(usize::try_from(state >> 40).unwrap()) / usize_to_f64(1 << 24)
        };
        let (mut treated, mut delta, mut weight, mut design) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for row in 0..600_usize {
            let x = if row < 200 { 0.0 } else { 1.0 };
            let case = if row < 200 {
                uniform() < 0.4
            } else {
                row != 302
            };
            let z = uniform() - 0.5;
            let rare = if case && row % 5 == 0 { 1.0 } else { 0.0 };
            treated.push(case);
            delta.push(2.0f64 * x + z + if case { 1.0 } else { 0.0 } + uniform());
            weight.push([1.0, 0.5, 0.25][row % 3]);
            design.extend_from_slice(&[1.0, x, z, rare, 2.0 * x]);
        }
        (treated, delta, weight, design)
    }

    #[test]
    fn the_nuisance_fit_is_the_one_the_att_is_computed_from() {
        let (treated, delta, weight, design) = panel_with_a_trimmed_comparator();
        let config = DrDidConfig::default();
        let input = flat(&treated, &delta, &weight, &design, 5);
        let fit = fit_drdid_panel_nuisance(input, config).unwrap();
        let estimate = estimate_drdid_panel_flat(input, config).unwrap();

        // The rare column is zero among comparators and the last repeats x.
        assert_eq!(fit.kept_columns, vec![true, true, true, false, false]);
        assert_eq!(estimate.design_columns_dropped, 2);
        assert_eq!(fit.propensity_coefficients.len(), 3);
        assert_eq!(fit.outcome_coefficients.len(), 3);

        // Some comparators sit above the trim, and the ATT is the one the
        // fitted models give with those comparators left out.
        assert!(
            treated
                .iter()
                .zip(&fit.propensity_scores)
                .any(|(&t, &p)| !t && p >= PANEL_TRIM_LEVEL)
        );
        let trimmed = att_from(&fit, &treated, &delta, &weight, PANEL_TRIM_LEVEL);
        let untrimmed = att_from(&fit, &treated, &delta, &weight, f64::INFINITY);
        assert!(
            (estimate.att - trimmed).abs() < 1e-10,
            "{} {trimmed}",
            estimate.att
        );
        assert!((estimate.att - untrimmed).abs() > 1e-6);
    }

    /// Twelve indicators, an age and a spline term of it, and an indicator
    /// held by one case in twenty and one comparator in two thousand, which
    /// nearly separates the arms.
    fn registry_like_panel(seed: u64, n: usize) -> (Vec<bool>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut state = seed;
        let mut uniform = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            usize_to_f64(usize::try_from(state >> 40).unwrap()) / usize_to_f64(1 << 24)
        };
        let (mut treated, mut delta, mut weight, mut design) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for _ in 0..n {
            let case = uniform() < 0.2;
            let age = 10.0f64 * uniform() - 5.0;
            design.push(1.0);
            for _ in 0..12 {
                design.push(f64::from(u8::from(
                    uniform() < if case { 0.25 } else { 0.2 },
                )));
            }
            let rare = uniform() < if case { 0.05 } else { 0.0005 };
            design.extend_from_slice(&[
                age,
                math::powi((age - 2.0).max(0.0), 3) / 9.0,
                f64::from(u8::from(rare)),
            ]);
            treated.push(case);
            delta.push(uniform());
            weight.push(if case { 1.0 } else { 0.25 });
        }
        (treated, delta, weight, design)
    }

    #[test]
    fn the_default_tolerance_converges_to_the_maximum_likelihood_coefficients() {
        let (treated, delta, weight, design) = registry_like_panel(1, 4000);
        let input = flat(&treated, &delta, &weight, &design, 16);
        let fit = fit_drdid_panel_nuisance(input, DrDidConfig::default()).unwrap();
        assert!(fit.converged);
        assert!(fit.iterations < DrDidConfig::default().max_iter);
        let tight = fit_drdid_panel_nuisance(
            input,
            DrDidConfig {
                tol: 1e-13,
                ..DrDidConfig::default()
            },
        )
        .unwrap();
        for (a, b) in fit
            .propensity_coefficients
            .iter()
            .zip(&tight.propensity_coefficients)
        {
            assert!((a - b).abs() < 1e-5, "{a} {b}");
        }
    }

    #[test]
    fn a_score_that_runs_out_of_iterations_has_not_converged() {
        let (treated, delta, weight, design) = registry_like_panel(1, 4000);
        let fit = fit_drdid_panel_nuisance(
            flat(&treated, &delta, &weight, &design, 16),
            DrDidConfig {
                max_iter: 2,
                ..DrDidConfig::default()
            },
        )
        .unwrap();
        assert!(!fit.converged);
        assert_eq!(fit.iterations, 2);
    }

    #[test]
    fn computes_standard_error_from_influence_function() {
        let influence = [2.0, -1.0, 0.0, 1.0];
        let se = standard_error_from_influence(&influence);
        assert!((se - 0.559_016_994_374_947_5).abs() < 1e-12);
    }

    #[test]
    fn validate_config_rejects_invalid_values() {
        assert!(matches!(
            validate_drdid_config(DrDidConfig { confidence_level: 1.0, ..DrDidConfig::default() }),
            Err(DrDidError::InvalidConfig(msg)) if msg.contains("confidence_level")
        ));
        assert!(matches!(
            validate_drdid_config(DrDidConfig { propensity_clip: 0.5, ..DrDidConfig::default() }),
            Err(DrDidError::InvalidConfig(msg)) if msg.contains("propensity_clip")
        ));
        assert!(matches!(
            validate_drdid_config(DrDidConfig { ridge: -1.0, ..DrDidConfig::default() }),
            Err(DrDidError::InvalidConfig(msg)) if msg.contains("ridge")
        ));
        assert!(matches!(
            validate_drdid_config(DrDidConfig { max_iter: 0, ..DrDidConfig::default() }),
            Err(DrDidError::InvalidConfig(msg)) if msg.contains("max_iter")
        ));
        assert!(matches!(
            validate_drdid_config(DrDidConfig { tol: 0.0, ..DrDidConfig::default() }),
            Err(DrDidError::InvalidConfig(msg)) if msg.contains("tol")
        ));
        assert!(
            validate_drdid_config(DrDidConfig {
                bootstrap_reps: 0,
                ..DrDidConfig::default()
            })
            .is_ok()
        );
    }

    #[test]
    fn normalize_weights_to_n_scales_and_rejects_invalid_totals() {
        let out = normalize_weights_to_n(&[2.0, 2.0, 4.0]).expect("normalized");
        assert!((out.iter().sum::<f64>() - 3.0).abs() < 1e-12);

        let err = normalize_weights_to_n(&[0.0, 0.0]).expect_err("must fail");
        assert!(matches!(
            err,
            DrDidError::InvalidConfig(msg) if msg.contains("sum of weights")
        ));

        let err = normalize_weights_to_n(&[f64::INFINITY, 1.0]).expect_err("must fail");
        assert!(matches!(
            err,
            DrDidError::InvalidConfig(msg) if msg.contains("sum of weights")
        ));
    }

    #[test]
    fn shared_dense_solver_handles_regular_and_singular_cases() {
        let a = vec![2.0, 1.0, 1.0, 3.0];
        let b = vec![1.0, 2.0];
        let sol = crate::estimators::common::linalg::solve_dense_system(&a, &b).expect("solve");
        assert!((sol[0] - 0.2).abs() < 1e-12);
        assert!((sol[1] - 0.6).abs() < 1e-12);

        let singular = vec![1.0, 2.0, 2.0, 4.0];
        let err = crate::estimators::common::linalg::solve_dense_system(&singular, &b)
            .expect_err("must fail");
        assert!(err.contains("non-finite"));
    }

    #[test]
    fn fit_weighted_linear_and_predict_helpers_work() {
        let x = vec![1.0, 0.0, 1.0, 1.0, 1.0, 2.0];
        let y = vec![1.0, 3.0, 5.0];
        let w = vec![1.0, 2.0, 1.0];
        let beta = fit_weighted_linear(&x, 2, &y, &w, 1e-8).expect("fit");
        assert!((beta[0] - 1.0).abs() < 1e-6);
        assert!((beta[1] - 2.0).abs() < 1e-6);

        let pred = predict_linear(&x, 2, &beta);
        assert_eq!(pred.len(), 3);
        assert!((pred[0] - 1.0).abs() < 1e-6);
        assert!((pred[2] - 5.0).abs() < 1e-6);
    }

    #[test]
    fn fit_weighted_linear_rejects_singular_system_without_ridge() {
        let x = vec![1.0, 0.0, 1.0, 0.0];
        let y = vec![1.0, 2.0];
        let w = vec![1.0, 1.0];
        let err = fit_weighted_linear(&x, 2, &y, &w, 0.0).expect_err("must fail");
        assert_eq!(err, DrDidError::SingularSystem);
    }

    #[test]
    fn fit_logistic_and_prediction_helpers_are_finite_and_clipped() {
        let x = vec![1.0, -2.0, 1.0, -1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 2.0];
        let d = vec![0.0, 0.0, 0.0, 1.0, 1.0];
        let w = vec![1.0; 5];
        let beta = fit_logistic_irls(
            LogisticIrlsInputs {
                design_matrix_flat: &x,
                feature_count: 2,
                treated_indicator: &d,
                normalized_weights: &w,
            },
            LogisticIrlsSettings {
                max_iter: 200,
                tol: 1e-8,
                separation: Separation::Accept,
            },
        )
        .expect("irls")
        .coefficients;
        assert_eq!(beta.len(), 2);
        assert!(beta.iter().all(|value| value.is_finite()));

        let ps = predict_logistic_scores(&x, 2, &beta, 0.1);
        assert_eq!(ps.len(), 5);
        assert!(ps.iter().all(|value| *value > 0.0 && *value <= 0.9));
    }

    #[test]
    fn fit_logistic_irls_gives_an_aliased_column_the_coefficient_zero() {
        let x = vec![1.0, 0.0, 1.0, 0.0, 1.0, 0.0];
        let d = vec![0.0, 1.0, 0.0];
        let w = vec![1.0; 3];
        let fit = fit_logistic_irls(
            LogisticIrlsInputs {
                design_matrix_flat: &x,
                feature_count: 2,
                treated_indicator: &d,
                normalized_weights: &w,
            },
            LogisticIrlsSettings {
                max_iter: 25,
                tol: 1e-12,
                separation: Separation::Error,
            },
        )
        .expect("fit");
        assert_eq!(fit.coefficients[1].abs().to_bits(), 0.0_f64.to_bits());
        assert!((fit.coefficients[0] - math::ln(0.5_f64)).abs() < 1e-8);
    }

    #[test]
    fn bootstrap_and_quantile_helpers_are_stable() {
        let influence = [1.0, -1.0, 2.0, -2.0];
        let config = DrDidConfig {
            bootstrap_reps: 200,
            bootstrap_seed: 42,
            ..DrDidConfig::default()
        };
        let ci_a = crate::inference::multiplier_bootstrap_ci(
            1.0,
            &influence,
            config.confidence_level,
            config.bootstrap(),
        );
        let ci_b = crate::inference::multiplier_bootstrap_ci(
            1.0,
            &influence,
            config.confidence_level,
            config.bootstrap(),
        );
        assert_eq!(ci_a, ci_b);
        assert!(ci_a.0 <= ci_a.1);
    }

    #[test]
    fn small_numeric_helpers_cover_edge_branches() {
        assert!((dot(&[1.0, 2.0], &[3.0, 4.0]) - 11.0).abs() < 1e-12);
        assert!(sigmoid(-1_000.0) > 0.0);
        assert!(sigmoid(1_000.0) < 1.0);
    }

    /// A deterministic stream in [0, 1).
    fn stream(seed: u64) -> impl FnMut() -> f64 {
        let mut state = seed;
        move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 11) as f64 / (1_u64 << 53) as f64
        }
    }

    /// A register cost study's shape: an intercept, period and cell dummies
    /// that are sparse in one arm, and one that only the treated arm has.
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a uniform draw in [0, 1) scaled to a period index"
    )]
    fn dummy_design(n: usize, seed: u64) -> (Vec<bool>, Vec<f64>, Vec<f64>, Vec<f64>, usize) {
        let mut next = stream(seed);
        let k = 9;
        let (mut treated, mut delta, mut weight, mut design) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for row in 0..n {
            let case = next() < 0.4;
            let period = (next() * 6.0) as usize;
            treated.push(case);
            delta.push(0.0);
            weight.push(0.2 + 3.0 * next());
            let mut x = vec![0.0; k];
            x[0] = 1.0;
            x[1 + period] = 1.0;
            x[7] = if case && row % 3 == 0 { 1.0 } else { 0.0 };
            x[8] = 1.0 - x[1];
            design.extend(x);
        }
        (treated, delta, weight, design, k)
    }

    fn continuous_design(
        n: usize,
        k: usize,
        seed: u64,
    ) -> (Vec<bool>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut next = stream(seed);
        let (mut treated, mut delta, mut weight, mut design) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for _ in 0..n {
            let x: Vec<f64> = (1..k).map(|_| next() * 4.0 - 2.0).collect();
            let case = next() < epistat_stats::logistic::expit(0.5 * x[0] - 0.3);
            treated.push(case);
            delta.push(next() - 0.5 + if case { 0.3 } else { 0.0 });
            weight.push(0.3 + 2.0 * next());
            design.push(1.0);
            design.extend(x);
        }
        (treated, delta, weight, design)
    }

    fn assert_same_coefficients(
        treated: &[bool],
        delta: &[f64],
        weight: &[f64],
        design: &[f64],
        k: usize,
        config: DrDidConfig,
    ) -> bool {
        let input = PanelFlatInput {
            treated,
            delta_outcome: delta,
            weight,
            design_matrix_flat: design,
            feature_count: k,
        };
        let full = fit_drdid_panel_nuisance(input, config);
        let lean = fit_drdid_panel_propensity_coefficients(input, config);
        let Ok(full) = full else {
            return false;
        };
        let lean = lean.expect("the coefficients-only fit succeeds when the full fit does");
        assert_eq!(lean.kept_columns, full.kept_columns);
        assert_eq!(lean.iterations, full.iterations);
        assert_eq!(lean.converged, full.converged);
        assert_eq!(lean.coefficients.len(), full.propensity_coefficients.len());
        for (a, b) in lean.coefficients.iter().zip(&full.propensity_coefficients) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        true
    }

    #[test]
    fn propensity_coefficients_equal_the_full_fits_bit_for_bit() {
        let mut compared = 0;
        for seed in 1..=12_u64 {
            let seed_index = usize::try_from(seed).expect("a small seed");
            let (t, d, w, x, k) = dummy_design(400 + 37 * seed_index, seed);
            for config in [
                DrDidConfig::default(),
                DrDidConfig {
                    tol: 1e-5,
                    ..DrDidConfig::default()
                },
            ] {
                compared += usize::from(assert_same_coefficients(&t, &d, &w, &x, k, config));
            }
            let kc = 2 + (seed_index % 6);
            let (t, d, w, x) = continuous_design(300 + 50 * seed_index, kc, 100 + seed);
            compared += usize::from(assert_same_coefficients(
                &t,
                &d,
                &w,
                &x,
                kc,
                DrDidConfig::default(),
            ));
        }
        assert!(compared >= 30, "only {compared} designs were compared");
    }

    #[test]
    fn propensity_coefficients_keep_the_pruning_of_the_full_fit() {
        let (t, d, w, x, k) = dummy_design(500, 7);
        let input = PanelFlatInput {
            treated: &t,
            delta_outcome: &d,
            weight: &w,
            design_matrix_flat: &x,
            feature_count: k,
        };
        let lean = fit_drdid_panel_propensity_coefficients(input, DrDidConfig::default()).unwrap();
        assert!(lean.kept_columns.iter().any(|&kept| !kept));
        assert_eq!(
            lean.coefficients.len(),
            lean.kept_columns.iter().filter(|&&kept| kept).count()
        );
    }

    #[test]
    fn propensity_coefficients_reject_what_the_full_fit_rejects_up_front() {
        let config = DrDidConfig::default();
        let input = PanelFlatInput {
            treated: &[true, true],
            delta_outcome: &[0.0, 1.0],
            weight: &[1.0, 1.0],
            design_matrix_flat: &[1.0, 1.0],
            feature_count: 1,
        };
        assert_eq!(
            fit_drdid_panel_propensity_coefficients(input, config).unwrap_err(),
            fit_drdid_panel_nuisance(input, config).unwrap_err()
        );
    }
}
