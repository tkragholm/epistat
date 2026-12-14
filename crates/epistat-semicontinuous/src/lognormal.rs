//! Log-normal regression with Duan's smearing retransformation.
//!
//! # The model
//!
//! On the positive outcomes, $\log y = x^\top b + e$ with errors of mean zero,
//! fitted by weighted least squares with an optional ridge:
//! [`epistat_glm::Glm`] with the Gaussian family and identity link on
//! $\log y$, on a design whose non-intercept columns are centred, mapped back
//! to the design as given. The mean of a positive outcome on the original
//! scale is not $\exp(x^\top b)$ but $\exp(x^\top b) \thinspace \mathbb{E}[\exp(e)]$,
//! and the smearing estimate of the second factor is the weighted mean of the
//! exponentiated residuals \[1\],
//!
//! $$
//! \hat s = \frac{\sum_i w_i \exp(\log y_i - x_i^\top \hat b)}{\sum_i w_i}, \qquad \hat{\mathbb{E}}[y \mid y > 0, x] = \hat s \exp(x^\top \hat b),
//! $$
//!
//! over the positive rows, which needs no normality of the errors. The
//! estimands are $b$, whose entries are log ratios of geometric means of the
//! positive outcomes, and the mean $\mathbb{E}[y \mid y > 0, x]$. The model is
//! fitted to the positive rows only, so its prediction is the mean of a
//! positive outcome, [`LogNormalPrediction::mean_positive`], not the mean of
//! the outcome over every row; [`compare`](crate::compare) scores it on the
//! positive rows and ranks it apart from the models of $\mathbb{E}[y \mid x]$.
//! The log-likelihood reported for information criteria is the weighted
//! normal one of $\log y$ on the positive rows at the maximum-likelihood
//! variance, with the Jacobian $-\sum_i w_i \log y_i$:
//!
//! $$
//! \ell = -\sum_i w_i \left[ \frac{1}{2} \left( \log 2\pi + \log \hat\sigma^2 + \frac{e_i^2}{\hat\sigma^2} \right) + \log y_i \right], \qquad \hat\sigma^2 = \frac{\sum_i w_i e_i^2}{\sum_i w_i},
//! $$
//!
//! with $e_i = \log y_i - x_i^\top \hat b$.
//!
//! # Standard errors
//!
//! The model-based covariance is glm's,
//!
//! $$
//! \hat\sigma_{\text{r}}^2 (X^\top W X + R)^{-1}, \qquad \hat\sigma_{\text{r}}^2 = \frac{1}{n - k} \sum_i w_i e_i^2,
//! $$
//!
//! with $W$ the weights, $R$ the ridge on the diagonal, $n$ the positive rows
//! with a positive weight and $k$ the coefficients, as R's `summary.lm`. The
//! sandwich is glm's HC0 on the positive rows,
//! $(X^\top W X + R)^{-1} M (X^\top W X + R)^{-1}$ with
//! $M = \sum_i w_i^2 e_i^2 x_i x_i^\top$, the scores $w_i e_i x_i$ summed within
//! clusters first when cluster labels are given \[2\]. [`CostVariance`] chooses, the sandwich by
//! default for clustered data. Both tables refer the Wald statistics to
//! Student's t on $n - k$ degrees of freedom, as `lmtest::coeftest` does for
//! a linear model.
//!
//! # References
//!
//! 1. Duan N. Smearing estimate: a nonparametric retransformation method. J Am
//!    Stat Assoc. 1983;78:605-10.
//! 2. Zeileis A. Object-oriented computation of sandwich estimators. J Stat
//!    Softw. 2006;16(9):1-16.

use epistat_core::{
    Acceptances, CaseWeights, Coefficients, Covariance, Diagnostics, EffectScale, FitPolicy,
    Fitted, Glance, Level, Table, Tidy, VarianceKind, WeightKind,
};
use epistat_glm::{Family, Link};
use epistat_linalg::MatRef;
use epistat_linalg::design::Coding;
use epistat_stats::sum::lanes;

use crate::data::CostData;
use crate::fit::{AttemptDiagnostics, CostModel, FitMetadata, Retry, SolverKind, run_with_retries};
use crate::glm_part::{self, Control, GLM_MAX_ITERATIONS, GLM_TOLERANCE, Rows};
use crate::matrix_ops::DesignScratch;
use crate::tidy::{TableParts, table};
use crate::utils::{column_mat, linear_predictor};
use crate::variance::{CostVariance, Inference, standard_errors};
use crate::{Error, check_columns};
use epistat_glm::diagnostics::residual_df;
use epistat_kernels::math;

/// The controls of a fit, from [`LogNormal`](crate::LogNormal).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct LogNormalOptions {
    /// L2 (ridge) penalty on every coefficient but the first, the intercept,
    /// glm's `ridge`; a penalty on a design whose first column is not
    /// constant is refused.
    pub l2_penalty: f64,
    /// The covariance; by default the sandwich for clustered data or
    /// sampling weights and the model-based covariance otherwise.
    pub variance: CostVariance,
    /// What a fit that fails does.
    pub strategy: Retry,
    /// Whether a fit that has not converged after the retries is accepted.
    pub policy: FitPolicy,
}

impl Default for LogNormalOptions {
    fn default() -> Self {
        Self {
            l2_penalty: 0.0,
            variance: CostVariance::Auto,
            strategy: Retry::None,
            policy: FitPolicy::strict(),
        }
    }
}

/// A fitted log-normal model with its smearing factor.
///
/// [`Tidy`] gives its coefficient table on the log scale of the outcome:
/// $\exp$ of a coefficient is a ratio of geometric means of the positive
/// outcomes, which with a common smearing factor is also the ratio of their
/// means.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct LogNormalFit {
    /// The coefficients of $\log y$, one per column of the design.
    pub coefficients: Vec<f64>,
    /// Duan's smearing factor, the weighted mean of the exponentiated residuals.
    pub smearing_factor: f64,
    /// The covariance of the coefficients, `None` when the options asked for
    /// none ([`CostVariance::None`]) and when it is undefined ([`CostVariance`]).
    pub covariance: Option<Covariance>,
    /// The standard errors, the roots of the covariance's diagonal; `None`
    /// where the variance is undefined or negative, and for every coefficient
    /// without a covariance.
    pub se: Vec<Option<f64>>,
    /// The residual variance $\sum_i w_i e_i^2 / (n - k)$ of $\log y$, `None`
    /// without residual degrees of freedom.
    pub residual_variance: Option<f64>,
    /// The residual degrees of freedom, the positive rows with a positive
    /// weight (or the sum of their frequency weights) less the coefficients;
    /// `None` when not positive.
    pub df_residual: Option<f64>,
    /// The positive rows, which the model is fitted to.
    pub n: usize,
    /// The positive rows with a positive weight, which entered the fit.
    pub n_used: usize,
    /// Fit diagnostics.
    pub report: LogNormalReport,
    /// The names of the data's columns, when it had them.
    names: Option<Vec<String>>,
    coding: Option<Coding>,
    diagnostics: Diagnostics,
    level: Level,
}

/// The diagnostics of a log-normal fit.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct LogNormalReport {
    /// Fit metadata.
    pub meta: FitMetadata,
    /// The covariance computed, `None` for none.
    pub variance: Option<VarianceKind>,
    /// The number of clusters of a clustered sandwich, `None` otherwise.
    pub cluster_count: Option<usize>,
    /// The failed attempts before the one that succeeded, under
    /// [`Retry::Ridge`].
    pub attempts: Vec<AttemptDiagnostics>,
}

/// Log-normal predictions on the original scale, one entry per row of the
/// design.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct LogNormalPrediction {
    /// The smeared retransformation, the mean of a positive outcome
    /// $\mathbb{E}[y \mid y > 0, x]$.
    pub mean_positive: Vec<f64>,
}

impl Tidy for LogNormalFit {
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients, Error> {
        table(
            &TableParts {
                coefficients: &self.coefficients,
                names: self.names.as_deref(),
                covariance: self.covariance.as_ref(),
                computed: self.report.variance,
                effect: EffectScale::LogMeanRatio,
                t_df: self.df_residual,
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

impl LogNormalFit {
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

impl Fitted for LogNormalFit {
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

impl core::fmt::Display for LogNormalFit {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        crate::tidy::display(self, "Log-normal model of the positive outcomes", f)
    }
}

impl LogNormalFit {
    /// The mean of the predicted positive outcome over the rows of `x`,
    /// without forming the predictions.
    ///
    /// With `weights` this is $\sum_i w_i m_i / \sum_i w_i$, with $m_i$ the
    /// predicted mean of row $i$, over the rows with $w_i \ne 0$; with `None`
    /// it is the plain mean. It is bit-identical to averaging the column that
    /// [`CostModel::predict_design`] returns in row order.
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
            |[eta]| {
                math::exp_in_place(eta);
                for v in eta {
                    *v *= self.smearing_factor;
                }
            },
        ))
    }

    /// The log-likelihood of the positive outcomes of `data`, weighted by its
    /// weights: the normal log-likelihood of $\log y$ at the maximum-likelihood
    /// variance with the Jacobian $-\sum_i w_i \log y_i$. `None` when no outcome
    /// with a positive weight is positive.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] when the design of `data` does not have one column
    /// per coefficient.
    pub fn log_likelihood(&self, data: &CostData<'_>) -> Result<Option<f64>, Error> {
        check_columns(data.x(), self.coefficients.len(), None)?;
        let ll = log_likelihood(data.x(), data.y_column(), data.weights_column(), self);
        Ok((!ll.is_nan()).then_some(ll))
    }
}

impl CostModel for LogNormalFit {
    type Prediction = LogNormalPrediction;
    type Report = LogNormalReport;

    fn predict_design(&self, x: MatRef<'_, f64>) -> Result<Self::Prediction, Error> {
        check_columns(x, self.coefficients.len(), None)?;
        let eta = linear_predictor(x, &column_mat(&self.coefficients));
        let mut mean_positive = eta.col_as_slice(0).to_vec();
        math::exp_in_place(&mut mean_positive);
        for v in &mut mean_positive {
            *v *= self.smearing_factor;
        }
        Ok(LogNormalPrediction { mean_positive })
    }

    fn report(&self) -> &Self::Report {
        &self.report
    }
}

/// The weight of row $i$, 1 without weights.
fn weight_at(weights: Option<MatRef<'_, f64>>, i: usize) -> f64 {
    weights.map_or(1.0, |w| w[(i, 0)])
}

/// The log-likelihood of the positive outcomes, NaN when none with a
/// positive weight is positive.
pub(crate) fn log_likelihood(
    x: MatRef<'_, f64>,
    y: MatRef<'_, f64>,
    weights: Option<MatRef<'_, f64>>,
    model: &LogNormalFit,
) -> f64 {
    let eta = linear_predictor(x, &column_mat(&model.coefficients));
    // ln y of every row, NaN or -inf where y is not positive and not read.
    let mut ln_y: Vec<f64> = (0..y.nrows()).map(|i| y[(i, 0)]).collect();
    math::ln_in_place(&mut ln_y);
    let mut sumsq = 0.0;
    let mut n_pos = 0.0;
    for i in 0..y.nrows() {
        let yi = y[(i, 0)];
        let wi = weight_at(weights, i);
        if yi > 0.0 && wi > 0.0 {
            let resid = ln_y[i] - eta[(i, 0)];
            if weights.is_some() {
                sumsq += (wi * resid) * resid;
                n_pos += wi;
            } else {
                sumsq += resid * resid;
                n_pos += 1.0;
            }
        }
    }
    if n_pos == 0.0 {
        return f64::NAN;
    }
    let sigma2 = (sumsq / n_pos).max(1e-12);
    let mut loglik = 0.0;
    for i in 0..y.nrows() {
        let yi = y[(i, 0)];
        let wi = weight_at(weights, i);
        if yi > 0.0 && wi > 0.0 {
            let resid = ln_y[i] - eta[(i, 0)];
            let term = (-0.5f64)
                * (math::ln(std::f64::consts::TAU) + math::ln(sigma2) + resid * resid / sigma2)
                + (-ln_y[i]);
            if weights.is_some() {
                loglik += wi * term;
            } else {
                loglik += term;
            }
        }
    }
    loglik
}

/// Fit log-normal regression with Duan's smearing to the positive outcomes
/// of `data`, by weighted least squares under its case weights.
///
/// # Errors
///
/// [`Error::Unsupported`] for a model-based covariance with sampling weights;
/// [`Error::NoPositiveOutcome`] when no outcome with a positive weight is
/// positive; [`Error::Singular`] when the least-squares system cannot be
/// solved and the strategy does not recover it.
pub(crate) fn fit(data: &CostData<'_>, options: &LogNormalOptions) -> Result<LogNormalFit, Error> {
    fit_in(data, options, &mut DesignScratch::default())
}

/// [`fit`], with the positive rows and their centred design formed in
/// `scratch`.
pub(crate) fn fit_in(
    data: &CostData<'_>,
    options: &LogNormalOptions,
    scratch: &mut DesignScratch,
) -> Result<LogNormalFit, Error> {
    let inference = options.variance.resolve(data)?;
    let mut model = fit_lognormal(
        data.x(),
        data.y_column(),
        data.weights(),
        data.clusters(),
        *options,
        inference,
        scratch,
    )?;
    model.names = crate::two_part::column_names(data);
    Ok(model)
}

/// The fit of checked columns, under the strategy of `options`.
pub(crate) fn fit_lognormal(
    x: MatRef<'_, f64>,
    y: MatRef<'_, f64>,
    weights: Option<CaseWeights<'_>>,
    clusters: Option<&[u32]>,
    options: LogNormalOptions,
    inference: Inference,
    scratch: &mut DesignScratch,
) -> Result<LogNormalFit, Error> {
    let retried = run_with_retries(
        options,
        options.strategy,
        |base, fallback_lambda, scale| LogNormalOptions {
            l2_penalty: (fallback_lambda * scale + base.l2_penalty).max(1e-8),
            ..base
        },
        |current| current.l2_penalty,
        |fit: &LogNormalFit| fit.report.meta.converged,
        |current_options| {
            fit_lognormal_with_lambda(x, y, weights, clusters, current_options, inference, scratch)
        },
    )?;
    let mut model = retried.fit;
    model.report.attempts = retried.attempts;
    model.report.meta.fallback_attempts = retried.attempt_idx;
    Ok(model)
}

fn fit_lognormal_with_lambda(
    x: MatRef<'_, f64>,
    y: MatRef<'_, f64>,
    weights: Option<CaseWeights<'_>>,
    clusters: Option<&[u32]>,
    options: LogNormalOptions,
    inference: Inference,
    scratch: &mut DesignScratch,
) -> Result<LogNormalFit, Error> {
    // A positive row with weight 0 leaves the fit.
    let weight_at = |i: usize| weights.map_or(1.0, |w| w.as_slice()[i]);
    let positive_indices: Vec<usize> = (0..y.nrows())
        .filter(|&idx| y[(idx, 0)] > 0.0 && weight_at(idx) > 0.0)
        .collect();
    if positive_indices.is_empty() {
        return Err(Error::NoPositiveOutcome);
    }

    let x_pos = scratch.rows.gathered(x, &positive_indices);
    let mut y_log: Vec<f64> = positive_indices.iter().map(|&i| y[(i, 0)]).collect();
    math::ln_in_place(&mut y_log);
    let w_pos: Vec<f64> = positive_indices.iter().map(|&i| weight_at(i)).collect();
    let kind = weights.map_or(WeightKind::Prior, |w| w.kind());
    let w_pos = CaseWeights::of_kind(&w_pos, kind)?;
    let cluster_ids_pos = clusters.map(|labels| {
        positive_indices
            .iter()
            .map(|&idx| labels[idx])
            .collect::<Vec<_>>()
    });

    let (design, means) = glm_part::centred(x_pos, w_pos.as_slice(), &mut scratch.design);
    let rows = Rows {
        x: design,
        y: &y_log,
        weights: w_pos,
    };
    let control = Control {
        family: Family::Gaussian,
        link: Link::Identity,
        ridge: options.l2_penalty.max(0.0),
        max_iterations: GLM_MAX_ITERATIONS,
        tolerance: GLM_TOLERANCE,
        eta_bound: f64::INFINITY,
    };
    let fitted = glm_part::fit(rows, means, control, None)?;
    let beta = &fitted.coefficients;

    let eta = linear_predictor(x_pos, &column_mat(beta));
    let mut exp_residuals: Vec<f64> = (0..y_log.len()).map(|i| y_log[i] - eta[(i, 0)]).collect();
    math::exp_in_place(&mut exp_residuals);
    let smearing = match weights {
        None => lanes::sum(&exp_residuals) / exp_residuals.len() as f64,
        Some(_) => {
            lanes::sum_map2(w_pos.as_slice(), &exp_residuals, |w, e| w * e)
                / lanes::sum(w_pos.as_slice())
        }
    };

    let p = x_pos.ncols();
    let used_rows = residual_df(
        w_pos.as_slice().len(),
        Some(w_pos.as_slice()),
        inference.weight_kind(),
        p,
    );
    let (n_used, df_residual) = (used_rows.used, used_rows.df);
    let (covariance, cluster_count) = match inference.variance {
        Some(kind) => fitted.covariance(rows, kind, cluster_ids_pos.as_deref())?,
        None => (None, None),
    };

    let meta = FitMetadata {
        iterations: fitted.iterations,
        converged: fitted.converged,
        solver: SolverKind::Irls,
        ..FitMetadata::default()
    };
    let report = LogNormalReport {
        meta,
        variance: inference.variance,
        cluster_count,
        attempts: Vec::new(),
    };
    Ok(LogNormalFit {
        coefficients: beta.clone(),
        smearing_factor: smearing,
        se: standard_errors(covariance.as_ref(), p),
        covariance,
        residual_variance: fitted.dispersion,
        df_residual,
        n: (0..y.nrows()).filter(|&i| y[(i, 0)] > 0.0).count(),
        n_used,
        diagnostics: crate::tidy::diagnostics(
            &report.meta,
            Acceptances::none().with_policy(options.policy),
        ),
        report,
        names: None,
        coding: None,
        level: Level::P95,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::utils::usize_to_f64;
    use epistat_core::CaseWeights;
    use epistat_kernels::math;
    use epistat_linalg::Mat;

    #[test]
    fn fit_runs() {
        let n = 80;
        let x = Mat::from_fn(
            n,
            2,
            |i, j| if j == 0 { 1.0 } else { usize_to_f64(i) / 10.0 },
        );
        let y = Mat::from_fn(n, 1, |i, _| {
            if i % 7 == 0 {
                0.0
            } else {
                0.3f64 * usize_to_f64(i) + 2.0
            }
        });
        let y: Vec<f64> = (0..n).map(|i| y[(i, 0)]).collect();
        let data = CostData::builder(x.as_ref(), &y).build().expect("data");
        let model = fit(&data, &LogNormalOptions::default()).expect("fit");
        let pred = model.predict_design(x.as_ref()).expect("predict");
        assert_eq!(pred.mean_positive.len(), n);
        assert!(model.smearing_factor > 0.0);
    }

    #[test]
    fn lognormal_reports_robust_se_with_clusters() {
        let n = 30;
        let x = Mat::from_fn(
            n,
            2,
            |i, j| if j == 0 { 1.0 } else { usize_to_f64(i) / 10.0 },
        );
        let y = Mat::from_fn(n, 1, |i, _| {
            if i % 3 == 0 {
                0.0
            } else {
                0.2f64 * usize_to_f64(i) + 1.5
            }
        });
        let clusters: Vec<u32> = (0..n)
            .map(|i| u32::try_from(i / 5).expect("small"))
            .collect();
        let y: Vec<f64> = (0..n).map(|i| y[(i, 0)]).collect();
        let data = CostData::builder(x.as_ref(), &y)
            .cluster(&clusters)
            .build()
            .expect("data");
        let options = LogNormalOptions {
            variance: CostVariance::Sandwich,
            ..LogNormalOptions::default()
        };
        let model = fit(&data, &options).expect("fit");
        assert_eq!(model.report.variance, Some(VarianceKind::Robust));
        assert!(model.se.iter().all(Option::is_some));
        assert_eq!(model.report.cluster_count, Some(6));
    }

    #[test]
    fn fit_strategy_relaxed_handles_lognormal_solve_failure() {
        let n = 5;
        // Near-singular design
        let x = Mat::from_fn(n, 2, |_, _| 1.0);
        let y = vec![10.0; n];

        let options = LogNormalOptions {
            l2_penalty: 0.0,
            strategy: Retry::Ridge {
                lambda: 1.0,
                max_retries: 1,
            },
            ..LogNormalOptions::default()
        };

        // This might still solve depending on floating point, but ridge should make it safer.
        let data = CostData::builder(x.as_ref(), &y).build().expect("data");
        let report = fit(&data, &options).expect("fit").report;
        // If it succeeded without retry, fallback_attempts is 0.
        // If it failed and retried with lambda, fallback_attempts is 1.
        assert!(report.meta.converged);
    }

    /// A design of an intercept and `i / 10` with positive outcomes that
    /// scatter around a log-linear trend, every seventh outcome zero.
    fn sample(n: usize) -> (Mat<f64>, Vec<f64>) {
        let x = Mat::from_fn(
            n,
            2,
            |i, j| if j == 0 { 1.0 } else { usize_to_f64(i) / 10.0 },
        );
        let y = (0..n)
            .map(|i| {
                if i % 7 == 0 {
                    0.0
                } else {
                    math::exp(0.1f64 * usize_to_f64(i) + 1.0) * [0.6, 1.0, 1.5][i % 3]
                }
            })
            .collect();
        (x, y)
    }

    #[test]
    fn frequency_weights_equal_duplicated_rows() {
        let n = 42;
        let (x, y) = sample(n);
        let counts: Vec<f64> = (0..n).map(|i| usize_to_f64(1 + i % 3)).collect();
        let data = CostData::builder(x.as_ref(), &y)
            .weights(CaseWeights::frequency(&counts).expect("weights"))
            .build()
            .expect("data");
        let weighted = fit(&data, &LogNormalOptions::default()).expect("weighted");

        let rows: Vec<usize> = (0..n)
            .flat_map(|i| std::iter::repeat_n(i, 1 + i % 3))
            .collect();
        let x_long = Mat::from_fn(rows.len(), 2, |i, j| x[(rows[i], j)]);
        let y_long: Vec<f64> = rows.iter().map(|&i| y[i]).collect();
        let long = CostData::builder(x_long.as_ref(), &y_long)
            .build()
            .expect("data");
        let duplicated = fit(&long, &LogNormalOptions::default()).expect("duplicated");

        // The two fits sum the same terms of X'WX and X'Wz, a weight of k
        // standing for k equal terms, so each sum differs by at most
        // gamma_m = m eps / (1 - m eps) relative to the sum of its absolute
        // terms, m the rows of the long data. A perturbation of relative size
        // e of a system of condition kappa moves its solution by at most
        // 2 kappa e relative to its norm, here bounded by the largest
        // coefficient times the 2 coefficients.
        let mut information = [[0.0_f64; 2]; 2];
        for &i in rows.iter().filter(|&&i| y[i] > 0.0) {
            for (a, row) in information.iter_mut().enumerate() {
                for (b, entry) in row.iter_mut().enumerate() {
                    *entry += x[(i, a)] * x[(i, b)];
                }
            }
        }
        let half_trace = f64::midpoint(information[0][0], information[1][1]);
        let det =
            information[0][0] * information[1][1] + (-(information[0][1] * information[0][1]));
        let root = (half_trace * half_trace + (-det)).sqrt();
        let kappa = (half_trace + root) / (half_trace - root);
        let m = usize_to_f64(rows.len());
        let gamma_m = m * f64::EPSILON / (1.0 - m * f64::EPSILON);
        let scale = weighted
            .coefficients
            .iter()
            .fold(0.0_f64, |acc, b| acc.max(b.abs()));
        let tolerance = 2.0 * kappa * gamma_m * 2.0 * scale;
        for (a, b) in weighted.coefficients.iter().zip(&duplicated.coefficients) {
            assert!((a - b).abs() <= tolerance, "{a} against {b}");
        }
        // Each residual moves by at most |x_i|_1 times the largest change of
        // a coefficient, |x_i|_1 <= 1 + 4.1, and exp turns that into the same
        // relative change of its term; the weighted mean adds gamma_m.
        let smearing_tolerance = (5.1 * tolerance + gamma_m) * duplicated.smearing_factor;
        assert!(
            (weighted.smearing_factor - duplicated.smearing_factor).abs() <= smearing_tolerance,
            "{} against {}",
            weighted.smearing_factor,
            duplicated.smearing_factor
        );
        // Frequency weights count sum(w) rows in the residual degrees of
        // freedom, as the duplicated data do.
        assert_eq!(weighted.df_residual, duplicated.df_residual);

        // Weights that are not all equal move the fit off the unweighted one:
        // they up-weight the rows whose noise factor is 1.5.
        let unweighted = fit(&data.without_weights(), &LogNormalOptions::default()).expect("fit");
        assert!(
            (unweighted.coefficients[0] - weighted.coefficients[0]).abs() > 1e3 * tolerance,
            "the weights did not enter the fit"
        );
    }

    #[test]
    fn the_table_carries_the_coefficients_and_standard_errors() {
        let (x, y) = sample(60);
        let data = CostData::builder(x.as_ref(), &y).build().expect("data");
        let model = fit(&data, &LogNormalOptions::default()).expect("fit");
        assert_eq!(model.report.variance, Some(VarianceKind::ModelBased));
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
            &LogNormalOptions {
                variance: CostVariance::None,
                ..LogNormalOptions::default()
            },
        )
        .expect("fit");
        assert!(without.se.iter().all(Option::is_none));
        assert_eq!(
            without
                .coefficients(level, VarianceKind::ModelBased)
                .expect_err("no covariance"),
            Error::NoCovariance {
                asked: VarianceKind::ModelBased
            }
        );
    }

    #[test]
    fn a_model_based_covariance_with_sampling_weights_is_refused() {
        let (x, y) = sample(40);
        let w: Vec<f64> = (0..40).map(|i| 1.0 + usize_to_f64(i % 4)).collect();
        let data = CostData::builder(x.as_ref(), &y)
            .weights(CaseWeights::sampling(&w).expect("weights"))
            .build()
            .expect("data");
        let model_based = LogNormalOptions {
            variance: CostVariance::ModelBased,
            ..LogNormalOptions::default()
        };
        assert!(matches!(
            fit(&data, &model_based),
            Err(Error::Unsupported { .. })
        ));
        let auto = fit(&data, &LogNormalOptions::default()).expect("auto");
        assert_eq!(auto.report.variance, Some(VarianceKind::Robust));
    }
}
