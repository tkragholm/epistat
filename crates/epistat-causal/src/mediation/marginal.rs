//! The result of the estimators of the nested means `E[Y(a, M(a'))]` over
//! the population: the means, the effects that are their differences, and
//! their covariance from the stacked influence functions.

use epistat_core::{
    Acceptances, Coefficients, Covariance, Diagnostics, EffectScale, Estimate, Glance, Level, Tidy,
    VarianceKind,
};
use epistat_inference::{Clusters, Influence};

use crate::error::{Error, Model, Result};
use crate::shared::{clusters, coefficient_table, combined_variance, wald};
use crate::stack::row_influence;

/// A model fitted by a mediation estimator.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct FittedModel {
    pub(crate) model: Model,
    pub(crate) coefficients: Vec<f64>,
    pub(crate) residual_variance: Option<f64>,
}

impl FittedModel {
    /// Which model it is.
    #[must_use]
    pub const fn model(&self) -> &Model {
        &self.model
    }

    /// Its coefficients, in the order of its design, which the estimator's
    /// documentation gives.
    #[must_use]
    pub fn estimates(&self) -> &[f64] {
        &self.coefficients
    }

    /// The residual variance of a normal linear model, $\sum w r^2 / \sum w$.
    #[must_use]
    pub const fn residual_variance(&self) -> Option<f64> {
        self.residual_variance
    }
}

/// The nested means `E[Y(a, M(a'))]` of a mediation estimator that averages
/// over the covariates, with the natural (or interventional) direct and
/// indirect effects as their differences.
///
/// The effects have the names of [`Mediation`](super::Mediation), on the
/// difference scale, with $y(e, m)$ the mean with the exposure at level $e$
/// and the mediator as under level $m$, 1 the exposed level $a$ and 0 the
/// reference $a^\ast$:
///
/// | Effect | Contrast |
/// | --- | --- |
/// | `pure_direct` | $y(1, 0) - y(0, 0)$ |
/// | `total_indirect` | $y(1, 1) - y(1, 0)$ |
/// | `total_direct` | $y(1, 1) - y(0, 1)$ |
/// | `pure_indirect` | $y(0, 1) - y(0, 0)$ |
/// | `total` | $y(1, 1) - y(0, 0)$ |
/// | `proportion` | `total_indirect / total` |
///
/// Each estimate has the standard error of the stacked estimating equations
/// of the means and every model fitted, with the crate's rule: the $n$
/// divisor without clusters and $G / (G - 1)$ with $G$ clusters.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct MarginalMediation {
    nested: [[Estimate; 2]; 2],
    controlled_direct: Option<Estimate>,
    pure_direct: Estimate,
    total_indirect: Estimate,
    total_direct: Estimate,
    pure_indirect: Estimate,
    total: Estimate,
    proportion_mediated: Option<Estimate>,
    models: Vec<FittedModel>,
    influence: Influence,
    names: Vec<String>,
    values: Vec<f64>,
    covariance: Covariance,
    n: (usize, usize),
    level: Level,
    pub(crate) diagnostics: Diagnostics,
    pub(crate) rows: Option<Vec<usize>>,
}

impl MarginalMediation {
    /// `E[Y(a, M(a'))]` indexed `[e][m]`: the exposure at level `e` and the
    /// mediator as under level `m`, 1 for the exposed level and 0 for the
    /// reference.
    #[must_use]
    pub const fn nested(&self) -> &[[Estimate; 2]; 2] {
        &self.nested
    }

    /// The controlled direct effect $\mathbb{E}[Y(a, m) - Y(a^\ast, m)]$ at the mediator
    /// level of the options, where the estimator gives it.
    #[must_use]
    pub fn controlled_direct(&self) -> Option<&Estimate> {
        self.controlled_direct.as_ref()
    }

    /// The pure natural direct effect, with the mediator as under $a^\ast$.
    #[must_use]
    pub const fn pure_direct(&self) -> &Estimate {
        &self.pure_direct
    }

    /// The total natural indirect effect, with the exposure at `a`.
    #[must_use]
    pub const fn total_indirect(&self) -> &Estimate {
        &self.total_indirect
    }

    /// The total natural direct effect, with the mediator as under `a`.
    #[must_use]
    pub const fn total_direct(&self) -> &Estimate {
        &self.total_direct
    }

    /// The pure natural indirect effect, with the exposure at $a^\ast$.
    #[must_use]
    pub const fn pure_indirect(&self) -> &Estimate {
        &self.pure_indirect
    }

    /// The total effect, `pure_direct + total_indirect`.
    #[must_use]
    pub const fn total(&self) -> &Estimate {
        &self.total
    }

    /// The proportion mediated, `total_indirect / total`, `None` when the
    /// total effect is 0 or the pure direct and total indirect effects have
    /// opposite signs.
    #[must_use]
    pub fn proportion_mediated(&self) -> Option<&Estimate> {
        self.proportion_mediated.as_ref()
    }

    /// The models fitted.
    #[must_use]
    pub fn models(&self) -> &[FittedModel] {
        &self.models
    }

    /// The influence functions of the rows of the [`Tidy`] table, per unit,
    /// each person a unit coded by its row number, from which the variance
    /// of any linear combination of them follows.
    #[must_use]
    pub const fn influence(&self) -> &Influence {
        &self.influence
    }
}

impl MarginalMediation {
    /// The rows of the table the estimate used, when rows with a null were
    /// left out; `None` when every row was used.
    #[must_use]
    pub fn rows(&self) -> Option<&[usize]> {
        self.rows.as_deref()
    }
}

/// The table of the nested means `y11`, `y10`, `y01` and `y00` (`yem` with
/// the exposure at `e` and the mediator as under `m`), the controlled direct
/// effect `cde` where it is estimated, and the effects `pnde`, `tnie`,
/// `tnde`, `pnie` and `te`, with the covariance of their influence
/// functions, reported as [`VarianceKind::Robust`].
impl Tidy for MarginalMediation {
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients> {
        if variance != VarianceKind::Robust {
            return Err(Error::invalid(
                "variance",
                "the estimate has the influence-function (robust) covariance only",
            ));
        }
        coefficient_table(
            self.names.clone(),
            &self.values,
            self.covariance.clone(),
            level,
            VarianceKind::Robust,
            EffectScale::Identity,
            None,
        )
    }

    fn default_variance(&self) -> VarianceKind {
        VarianceKind::Robust
    }

    fn level(&self) -> Level {
        self.level
    }
}

crate::fitted::fitted!(MarginalMediation, "Natural and interventional effects", |s| diagnostics &s.diagnostics, glance Glance::new(s.n.0, s.n.1));

/// The estimates of an estimator of the nested means and their influence
/// functions on the dfbeta scale, $\hat\theta - \theta \approx \sum_i D_i$.
pub(crate) struct NestedMeans {
    /// `[y11, y10, y01, y00]`.
    pub theta: [f64; 4],
    /// The controlled direct effect, where the estimator gives it.
    pub cde: Option<f64>,
    /// The influences of `theta` and then of `cde`, column-major, `n`
    /// values per column.
    pub values: Vec<f64>,
}

/// Whether the proportion mediated is defined: a total effect other than 0
/// and direct and indirect effects of the same sign.
pub(crate) fn proportion_defined(pnde: f64, tnie: f64, te: f64) -> bool {
    te != 0.0 && pnde * tnie >= 0.0
}

/// The effects as combinations of `[y11, y10, y01, y00]`.
const EFFECTS: [(&str, [f64; 4]); 5] = [
    ("pnde", [0.0, 1.0, 0.0, -1.0]),
    ("tnie", [1.0, -1.0, 0.0, 0.0]),
    ("tnde", [1.0, 0.0, -1.0, 0.0]),
    ("pnie", [0.0, 0.0, 1.0, -1.0]),
    ("te", [1.0, 0.0, 0.0, -1.0]),
];

/// The result from the means and their influences over `n` persons, of
/// whom `used` have positive weight.
pub(crate) fn finish(
    means: NestedMeans,
    n: usize,
    used: usize,
    cluster: Option<&[u32]>,
    level: Level,
    models: Vec<FittedModel>,
) -> Result<MarginalMediation> {
    let NestedMeans { theta, cde, values } = means;
    let mut names: Vec<String> = ["y11", "y10", "y01", "y00"].map(String::from).to_vec();
    let mut estimates = theta.to_vec();
    let mut columns = values;
    if let Some(cde) = cde {
        names.push("cde".into());
        estimates.push(cde);
    }
    for (name, weights) in EFFECTS {
        let combined: Vec<f64> = (0..n)
            .map(|i| (0..4).map(|j| weights[j] * columns[j * n + i]).sum())
            .collect();
        names.push(name.into());
        estimates.push((0..4).map(|j| weights[j] * theta[j]).sum());
        columns.extend(combined);
    }
    let k = names.len();
    let influence = row_influence(columns, n, cluster.is_some())?;
    let clusters: Option<Clusters> = clusters(cluster, n)?;
    let covariance = influence.variance(clusters.as_ref()).map_err(Error::from)?;
    let estimate = |j: usize| wald(estimates[j], covariance.get(j, j), level);
    let nested = [[estimate(3), estimate(2)], [estimate(1), estimate(0)]];
    let offset = k - 5;
    let controlled_direct = cde.map(|_| estimate(4));
    let [
        pure_direct,
        total_indirect,
        total_direct,
        pure_indirect,
        total,
    ] = core::array::from_fn(|e| estimate(offset + e));
    let (vpnde, vtnie, vte) = (
        estimates[offset],
        estimates[offset + 1],
        estimates[offset + 4],
    );
    let proportion_mediated = if proportion_defined(vpnde, vtnie, vte) {
        let pm = vtnie / vte;
        let mut weights = vec![0.0; k];
        weights[offset + 1] = 1.0 / vte;
        weights[offset + 4] = -pm / vte;
        let variance = combined_variance(&influence, &weights, clusters.as_ref())?;
        Some(wald(pm, variance, level))
    } else {
        None
    };
    Ok(MarginalMediation {
        level: level,
        nested,
        controlled_direct,
        pure_direct,
        total_indirect,
        total_direct,
        pure_indirect,
        total,
        proportion_mediated,
        models,
        influence,
        names,
        values: estimates,
        covariance,
        n: (n, used),
        diagnostics: Diagnostics::new(Acceptances::none()),
        rows: None,
    })
}
