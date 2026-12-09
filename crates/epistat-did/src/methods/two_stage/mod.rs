//! The two-stage difference-in-differences estimator of Gardner \[1\], as
//! `did2s::did2s` 1.2.1 \[2\] computes it with indicator second stages.
//!
//! # Algorithm
//!
//! 1. The first stage is that of the imputation estimator
//!    ([`crate::imputation`]): unit and period effects and covariates fitted
//!    by weighted least squares on the untreated rows of positive weight, with
//!    levels of one row kept. Rows whose untreated outcome cannot be imputed
//!    are dropped.
//! 2. The outcome is residualised on every remaining row,
//!    $\tilde y_{it} = y_{it} - \hat\alpha_i - \hat\lambda_t - x_{it}^\top
//!    \hat\delta$.
//! 3. The second stage regresses $\tilde y$ on the treatment indicators by weighted
//!    least squares over all rows, without an intercept: being treated
//!    ([`TwoStageForm::Static`], `i(treat, ref = 0)`), or one indicator per
//!    period relative to treatment of the units ever treated, with the
//!    reference periods and the never treated left out
//!    ([`TwoStageForm::EventStudy`], `i(rel, ref = c(-1, Inf))`). The
//!    indicators are exclusive, so each coefficient is the weighted mean of
//!    $\tilde y$ over its rows; an indicator without rows of positive weight has no
//!    coefficient.
//!
//! For the static effect and for the horizons $k \ge 0$ the coefficients are
//! the imputation estimates with the prior weights as target weights \[3\];
//! the tests check this equality.
//!
//! # Estimand
//!
//! Under parallel trends and no anticipation in the first-stage model, the
//! static coefficient estimates the prior-weighted mean of the treated rows'
//! effects $\tau_{it} = y_{it} - y_{it}(0)$, and the coefficient of horizon
//! $k \ge 0$ that mean over the rows $k$ periods after treatment \[1\]. A
//! coefficient of a negative relative period estimates zero under those
//! assumptions and serves as a pre-trend check.
//!
//! # Variance
//!
//! The coefficients $\hat\beta_2$ solve the moment conditions of the two
//! stages jointly, and the GMM variance \[1\] has the influence of row $i$
//!
//! $$
//! \begin{aligned}
//! \psi_i &= B_2 \bigl[ w_i x_{2i} e_{2i} - \mathbf{1}(i \text{ untreated}) \thinspace w_i \Gamma^\top z_i u_i \bigr], \cr
//! B_2 &= (X_2^\top W X_2)^{-1}, \qquad \Gamma = (Z_0^\top W_0 Z_0)^{-1} Z^\top W X_2,
//! \end{aligned}
//! $$
//!
//! with $e_2$ the second-stage residual, $u$ the first-stage residual and $z$
//! the first stage's covariates and dummies. The covariance is
//! $\sum_c \bigl( \sum_{i \in c} \psi_i \bigr) \bigl( \sum_{i \in c} \psi_i \bigr)^\top$
//! over the clusters, without small-sample factors, as in the package. The
//! intervals and p-values use the t distribution with $n - K$ degrees of
//! freedom, $n$ the rows of positive weight in the estimation and $K$ the
//! coefficients, as `fixest` forms them from the package's covariance. The
//! products $z_i^\top \Gamma$ on the untreated rows are the projections of
//! the module `first_stage` of [`crate::imputation`] with the column
//! $x_{2k}$ on the untreated rows and $w x_{2k}$ on the treated rows, so no
//! dummies are formed.
//! Clusters must contain whole units; they are the units by default.
//!
//! # Influence
//!
//! The influence function of a coefficient for unit $u$ is $N \sum_t
//! \psi_{ut}$, $N$ the units in the estimation; it sums to zero over the units
//! (the two stages' normal equations), so [`Influence::variance`] over the
//! clusters gives the covariance above, under its rule
//! [`ClusterRule::NoSmallSample`](epistat_inference::ClusterRule).
//!
//! # References
//!
//! 1. Gardner J. Two-stage differences in differences. Working paper, 2021.
//!    arXiv:2207.05943
//! 2. Butts K, Gardner J. did2s: Two-stage difference-in-differences. R J.
//!    2022;14(3):162-73. The R package `did2s` 1.2.1: `did2s` and
//!    `did2s_estimate`.
//! 3. Borusyak K, Jaravel X, Spiess J. Revisiting event-study designs: robust
//!    and efficient estimation. Rev Econ Stud. 2024;91(6):3253-85.
//!    doi:10.1093/restud/rdae007

use epistat_core::{Acceptances, Diagnostics, FitError, Table, WeightKind};
use std::collections::BTreeSet;

use epistat_core::{Covariance, Estimate, Level};
use epistat_glm::engine::FeolsData;
use epistat_glm::{Absorb, Feols};
use epistat_inference::{ClusterRule, Influence};

use crate::error::Error;
use crate::methods::bind::{in_table_order, table_rows};
use crate::methods::fe_output::TableSpec;
use crate::methods::fe_output::{self, Reference};
use crate::methods::imputation::first_stage::{FirstStage, Projection, Projector};
use crate::methods::imputation::{
    Prepared, UnitIndex, first_stage_fixed_effects, outer_covariance,
};
use crate::methods::staggered::StaggeredPanel;
use epistat_core::{EffectScale, VarianceKind};

/// The second-stage indicators.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum TwoStageForm {
    /// One indicator of being treated, `second_stage = ~ i(treat, ref =
    /// FALSE)`.
    #[default]
    Static,
    /// One indicator per period relative to treatment of the units ever
    /// treated, but the reference periods, `~ i(rel, ref = c(-1, Inf))`.
    EventStudy {
        /// The relative periods left out, each negative.
        references: Vec<i64>,
    },
}

panel_spec! {
    /// The two-stage estimator of Gardner, as `did2s::did2s` computes it
    /// with indicator second stages, with standard errors clustered by the
    /// cluster role, or by unit without one.
    ///
    /// [`fit`](Self::fit) reads the columns its roles name from a table, one
    /// row per unit and period, and sorts them by unit and period; the
    /// per-row results are put back in the table's row order.
    /// [`fit_data`](Self::fit_data) takes a [`StaggeredPanel`] and ignores
    /// the roles, and its per-row results are in the panel's order.
    #[derive(Clone, Debug, PartialEq)]
    pub struct TwoStage {
        required {}
        optional {
            /// The second stage; by default the static effect.
            form / get_form: TwoStageForm = TwoStageForm::Static, r "second_stage";
            /// The demeaning of the first stage and of the variance's
            /// projections.
            absorb / get_absorb: Absorb = Absorb::new(), r _;
            /// Whether to return the projections $z_i^\top \Gamma$ of each term.
            keep_projections / get_keep_projections: bool = false, r _;
            /// The level of the intervals.
            level / get_level: Level = Level::P95, r _;
        }
        weights: WeightKind::Prior, "The prior weights, `Weights::prior(column)`; weights of another kind are refused. The column holds the prior weights, `weights`.";
    }
}

/// One second-stage coefficient.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct TwoStageTerm {
    /// The relative period, `None` for the static indicator.
    pub relative_period: Option<i64>,
    /// The coefficient with its corrected clustered standard error, interval
    /// and p-value, `None` when the indicator has no rows of positive weight.
    pub estimate: Option<Estimate>,
}

/// The two-stage estimates.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct TwoStageFit {
    pub(crate) table: TableSpec,
    terms: Vec<TwoStageTerm>,
    covariance: Covariance,
    influence: Option<Influence>,
    n_units: usize,
    n_clusters: usize,
    covariate_coefficients: Vec<Option<f64>>,
    n_rows: usize,
    n_untreated: usize,
    dropped_rows: Vec<usize>,
    residualised: Vec<Option<f64>>,
    projections: Option<Vec<Vec<f64>>>,
    pub(crate) level: Level,
    pub(crate) diagnostics: Diagnostics,
}

impl TwoStageFit {
    /// The coefficients, in increasing relative period.
    #[must_use]
    pub fn terms(&self) -> &[TwoStageTerm] {
        &self.terms
    }

    /// Their corrected clustered covariance, `None` where a coefficient is
    /// undefined.
    #[must_use]
    pub const fn covariance(&self) -> &Covariance {
        &self.covariance
    }

    /// The influence functions of the coefficients that are defined, one
    /// column each in their order with one value per unit in the estimation
    /// in increasing code; `None` when none is. [`TwoStageFit::influence_of`]
    /// finds the column of a coefficient.
    #[must_use]
    pub fn influence(&self) -> Option<&Influence> {
        self.influence.as_ref()
    }

    /// The units in the estimation.
    #[must_use]
    pub const fn n_units(&self) -> usize {
        self.n_units
    }

    /// The number of clusters.
    #[must_use]
    pub const fn n_clusters(&self) -> usize {
        self.n_clusters
    }

    /// The coefficients of the first stage's covariates, `None` if aliased.
    #[must_use]
    pub fn covariate_coefficients(&self) -> &[Option<f64>] {
        &self.covariate_coefficients
    }

    /// The rows in the estimation.
    #[must_use]
    pub const fn n_rows(&self) -> usize {
        self.n_rows
    }

    /// The untreated rows in the first stage.
    #[must_use]
    pub const fn n_untreated(&self) -> usize {
        self.n_untreated
    }

    /// The rows dropped because their untreated outcome cannot be imputed.
    #[must_use]
    pub fn dropped_rows(&self) -> &[usize] {
        &self.dropped_rows
    }

    /// The residualised outcome $y_{it} - \hat y_{it}(0)$ of every row, `None` on dropped
    /// rows.
    #[must_use]
    pub fn residualised(&self) -> &[Option<f64>] {
        &self.residualised
    }

    /// With [`TwoStage::keep_projections`], $z_i^\top \Gamma$ of each term
    /// on the untreated rows of the first stage, one value per row of the
    /// input and zero elsewhere.
    #[must_use]
    pub fn projections(&self) -> Option<&[Vec<f64>]> {
        self.projections.as_deref()
    }
}

impl TwoStageFit {
    /// The influence function of coefficient `j`; `None` for an undefined
    /// coefficient or one out of range.
    #[must_use]
    pub fn influence_of(&self, j: usize) -> Option<&[f64]> {
        let defined = self.terms.iter().map(|t| t.estimate.is_some());
        fe_output::column_of(self.influence.as_ref(), defined, j)
    }
}

impl TwoStage {
    /// The two-stage estimates of the columns of `table` that the roles name.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with [`Error::Input`] for a role that is not
    /// set, a column that is missing, of the wrong kind or null where it may
    /// not be, and the checks of [`StaggeredPanel`]; otherwise as
    /// [`fit_data`](Self::fit_data).
    pub fn fit(&self, table: &Table<'_>) -> Result<TwoStageFit, FitError<TwoStageFit, Error>> {
        let bound = self.bind(table)?;
        let fit = estimate(&bound.view()?, self)?;
        bound.dropped.record(Ok(fit.in_table_order(&bound.rows)))
    }

    /// The two-stage estimates of `panel`; the roles are not read.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with [`Error::Reference`] for a reference
    /// period that is not negative, [`Error::Periods`] for periods out of
    /// range, [`Error::Unsupported`] for repeated cross-sections, and
    /// [`Error::Glm`] for the errors of the first stage.
    pub fn fit_data(
        &self,
        panel: &StaggeredPanel<'_>,
    ) -> Result<TwoStageFit, FitError<TwoStageFit, Error>> {
        Ok(estimate(panel, self)?)
    }
}

impl TwoStageFit {
    /// The per-row results with panel row `i` at table row `rows[i]`.
    fn in_table_order(mut self, rows: &[u32]) -> Self {
        self.dropped_rows = table_rows(&self.dropped_rows, rows);
        self.residualised = in_table_order(&self.residualised, rows);
        if let Some(projections) = &mut self.projections {
            for column in projections {
                *column = in_table_order(column, rows);
            }
        }
        self
    }
}

/// The two-stage estimates of `options` on `panel`.
#[expect(
    clippy::too_many_lines,
    reason = "one pass from the first stage to the second and its variance"
)]
fn estimate(panel: &StaggeredPanel<'_>, options: &TwoStage) -> Result<TwoStageFit, Error> {
    let n = panel.len();
    if let TwoStageForm::EventStudy { references } = &options.form
        && let Some(&bad) = references.iter().find(|&&r| r >= 0)
    {
        return Err(Error::Reference(bad));
    }
    let prepared = Prepared::new(panel)?;
    let fe = first_stage_fixed_effects(panel, &prepared)?;
    let feols = Feols::new().absorb(options.absorb);
    let x = prepared.covariates.as_ref();
    let fit = feols.fit_data(&FeolsData::builder(x, panel.outcome(), &fe).build()?)?;
    let stage = FirstStage::new(
        panel.panel_unit()?,
        &prepared.time,
        prepared.treated.clone(),
        panel.outcome(),
        prepared.weight.clone(),
        x,
        &fe,
        &fit,
    )?;
    let used: Vec<bool> = stage.adjusted.iter().map(Option::is_some).collect();
    let dropped_rows: Vec<usize> = (0..n).filter(|&i| !used[i]).collect();
    let treated_rows: Vec<usize> = (0..n).filter(|&i| used[i] && stage.treated[i]).collect();
    let index = UnitIndex::new(panel.panel_unit()?, &used, panel.clusters())?;
    let n_units = index.units.len();

    // The indicator of each row: its term, or None.
    let periods: Vec<Option<i64>> = match &options.form {
        TwoStageForm::Static => vec![None],
        TwoStageForm::EventStudy { references } => {
            let set: BTreeSet<i64> = (0..n)
                .filter(|&i| used[i] && stage.weight[i] > 0.0)
                .filter_map(|i| prepared.event[i])
                .filter(|e| !references.contains(e))
                .collect();
            set.into_iter().map(Some).collect()
        }
    };
    let term_of = |i: usize| -> Option<usize> {
        match options.form {
            TwoStageForm::Static => stage.treated[i].then_some(0),
            TwoStageForm::EventStudy { .. } => {
                let e = prepared.event[i]?;
                periods.binary_search(&Some(e)).ok()
            }
        }
    };
    let k_terms = periods.len();
    let mut weight_sum = vec![0.0; k_terms];
    let mut weighted_y = vec![0.0; k_terms];
    let mut row_term: Vec<Option<usize>> = vec![None; n];
    for i in 0..n {
        let Some(adjusted) = stage.adjusted[i] else {
            continue;
        };
        if let Some(k) = term_of(i) {
            row_term[i] = Some(k);
            weight_sum[k] += stage.weight[i];
            weighted_y[k] += stage.weight[i] * adjusted;
        }
    }
    let beta: Vec<Option<f64>> = (0..k_terms)
        .map(|k| (weight_sum[k] > 0.0).then(|| weighted_y[k] / weight_sum[k]))
        .collect();

    let projector = Projector::new(&fe, &fit, x, &[panel.panel_unit()?, &prepared.time]);
    let fit_rows = fe.rows();
    let fit_weights = fe.weights();
    let mut sums: Vec<Option<Vec<f64>>> = Vec::with_capacity(k_terms);
    let mut influence = Vec::with_capacity(k_terms);
    let mut kept_projections = options.keep_projections.then(Vec::new);
    for k in 0..k_terms {
        let Some(b) = beta[k] else {
            sums.push(None);
            influence.push(None);
            if let Some(p) = kept_projections.as_mut() {
                p.push(vec![0.0; n]);
            }
            continue;
        };
        let mut base = vec![0.0; n];
        let mut treated = vec![0.0; n];
        for i in 0..n {
            if row_term[i] == Some(k) {
                if stage.treated[i] {
                    treated[i] = stage.weight[i];
                } else {
                    base[i] = 1.0;
                }
            }
        }
        let h = projector.project(
            &Projection {
                base: Some(&base),
                treated: &treated,
            },
            &treated_rows,
            &options.absorb,
        )?;
        let scale = 1.0 / weight_sum[k];
        let mut by_unit = vec![0.0; n_units];
        for i in 0..n {
            if row_term[i] == Some(k) {
                let e2 = stage.adjusted[i].unwrap_or(0.0) - b;
                let u = index.position[panel.panel_unit()?[i] as usize] as usize;
                by_unit[u] += scale * stage.weight[i] * e2;
            }
        }
        for (j, &i) in fit_rows.iter().enumerate() {
            let w = fit_weights.map_or(1.0, |w| w[j]);
            let u = index.position[panel.panel_unit()?[i] as usize] as usize;
            by_unit[u] -= scale * w * h[j] * stage.adjusted[i].unwrap_or(0.0);
        }
        sums.push(Some(index.cluster_sums(&by_unit)));
        influence.push(Some(by_unit.iter().map(|s| s * n_units as f64).collect()));
        if let Some(p) = kept_projections.as_mut() {
            let mut full = vec![0.0; n];
            for (j, &i) in fit_rows.iter().enumerate() {
                full[i] = h[j];
            }
            p.push(full);
        }
    }
    let covariance = outer_covariance(&sums)?;
    // fixest's residual degrees of freedom of the second stage: its rows of
    // positive weight less its coefficients.
    let n_fit = (0..n)
        .filter(|&i| stage.adjusted[i].is_some() && stage.weight[i] > 0.0)
        .count();
    let k_fit = beta.iter().flatten().count();
    let reference = Reference::StudentT(n_fit.saturating_sub(k_fit).max(1) as f64);
    let terms = periods
        .iter()
        .enumerate()
        .map(|(k, &r)| TwoStageTerm {
            relative_period: r,
            estimate: beta[k].map(|b| {
                let se = covariance.get(k, k).map(|v| v.max(0.0).sqrt());
                fe_output::estimate(b, se, options.level, reference)
            }),
        })
        .collect();
    Ok(TwoStageFit {
        level: options.level,
        diagnostics: Diagnostics::new(Acceptances::none()),
        table: TableSpec {
            reference,
            variance: VarianceKind::Robust,
            effect: EffectScale::Identity,
        },
        terms,
        covariance,
        influence: fe_output::influence(influence, index.units, ClusterRule::NoSmallSample)?,
        n_units,
        n_clusters: index.clusters.count(),
        covariate_coefficients: stage.coefficients.clone(),
        n_rows: n - dropped_rows.len(),
        n_untreated: fe.n_rows(),
        dropped_rows,
        residualised: stage.adjusted,
        projections: kept_projections,
    })
}

impl epistat_core::Estimator for TwoStage {
    type Fit = TwoStageFit;
    type Error = Error;

    fn fit(&self, data: &Table<'_>) -> Result<TwoStageFit, FitError<TwoStageFit, Error>> {
        Self::fit(self, data)
    }

    /// The fit with row `i` of `data` counted `counts[i]` times. The counts
    /// must be the same on every row of a unit, and each copy of a unit is a
    /// unit of its own in the same cluster. The per-row results are in the
    /// order of the resampled panel, by unit and period.
    fn fit_resampled(
        &self,
        data: &Table<'_>,
        counts: &[u32],
    ) -> Result<TwoStageFit, FitError<TwoStageFit, Error>> {
        let bound = self.bind_resampled(data, counts)?;
        bound.dropped.record(self.fit_data(&bound.view()?))
    }
}
