//! Influence functions of stacked estimating equations: those of a fitted
//! generalised linear model, and those of an estimator whose rows carry weights
//! estimated by another model.
//!
//! An estimator $\theta$ with per-person scores $U_i(\theta)$ that carry a
//! weight $w_i(\phi)$, where $\phi$ has the influence functions $\phi_i$, has
//! on the dfbeta scale
//!
//! $$
//! \mathrm{IF}_ i = H^{-1} ( U_i + B \phi_i ), \qquad
//! B = \sum_j U_j \thinspace d_j^\top, \qquad
//! d_j = \partial \log w_j / \partial \phi
//! $$
//!
//! with $H^{-1}$ the inverse of the derivative of $\sum_i U_i$ (Newey and
//! McFadden 1994, section 6). The term $B \phi_i$ is what the estimation of
//! the weights adds; a row whose scores are all 0, such as a row of weight 0,
//! adds nothing and is skipped, so its derivative is never formed. Where
//! $\phi_i = G t_i$ is formed from terms $t_i$ of each person, $B \phi_i$ is
//! formed as $(B G) t_i$.

use epistat_glm::engine::GlmData;
use epistat_glm::{ConvergenceRule, Family, Glm, GlmFit, Link};
use epistat_inference::{Influence, InfluenceScale, Keys};
use epistat_linalg::design::independent_columns;
use epistat_linalg::{Attempt, Mat, MatMut, MatRef, inverse, weighted_gram, weighted_xtz};

use epistat_core::{FitPolicy, Level, check};

use crate::aipw::canonical;
use crate::balancing::{WeightVariance, WeightedRegression};
use crate::error::{Error, Model, Result};
use crate::shared::{
    check_finite, check_len, clusters, compensated, finite_design, fit_glm, glm_data, row_keys,
    rule,
};

/// The influence of the parameters of the weights and the derivative of the
/// log weights with respect to them, one row per person.
#[derive(Debug, Clone)]
pub(crate) struct Nuisance {
    pub influence: Mat<f64>,
    pub dlog: Mat<f64>,
}

impl Nuisance {
    pub fn view(&self) -> NuisanceRef<'_> {
        NuisanceRef::Matrices {
            influence: self.influence.as_ref(),
            dlog: self.dlog.as_ref(),
        }
    }
}

/// The influence of the $d$ parameters of the weights, $\phi_i = G t_i$, and
/// the derivative of the log weights, formed for one person at a time from
/// what the weights' model keeps, so that no $n \times d$ matrix is formed.
pub(crate) trait NuisanceRows {
    /// $d$.
    fn n_params(&self) -> usize;
    /// The derivative of the log weight of person $i$, $d$ values.
    fn dlog(&self, i: usize, out: &mut [f64]);
    /// The width of $t_i$.
    fn n_terms(&self) -> usize;
    /// $t_i$.
    fn terms(&self, i: usize, out: &mut [f64]);
    /// $B G$ for $B$ of $k$ rows and $d$ columns, both row by row.
    fn premultiply(&self, b: &[f64], k: usize) -> Vec<f64>;
}

/// The nuisance of the weights, borrowed: matrices of either layout with a
/// row per person, or formed row by row.
#[derive(Clone, Copy)]
pub(crate) enum NuisanceRef<'a> {
    Matrices {
        influence: MatRef<'a, f64>,
        dlog: MatRef<'a, f64>,
    },
    Rows(&'a dyn NuisanceRows),
}

/// Influence functions of `k` parameters over `n` persons on the dfbeta
/// scale, column-major: the values of parameter `j` are `values[j n..(j + 1)
/// n]`, the layout [`Influence::from_values`] takes.
#[derive(Debug, Clone)]
pub(crate) struct Columns {
    pub values: Vec<f64>,
    pub n: usize,
}

impl Columns {
    /// The values of parameter `j`.
    pub fn column(&self, j: usize) -> &[f64] {
        &self.values[j * self.n..(j + 1) * self.n]
    }

    /// The values as an `n x k` matrix.
    pub fn as_ref(&self) -> MatRef<'_, f64> {
        let k = self.values.len().checked_div(self.n).unwrap_or(0);
        MatRef::from_column_major_slice(&self.values, self.n, k)
    }
}

/// The coefficients of a weighted least squares stage and their influence
/// functions on the dfbeta scale.
pub(crate) struct Stage {
    pub theta: Vec<f64>,
    pub influence: Columns,
}

/// The entries of `m` row by row, for reading in loops over rows.
fn row_major(m: MatRef<'_, f64>) -> Vec<f64> {
    (0..m.nrows())
        .flat_map(|a| (0..m.ncols()).map(move |b| m[(a, b)]))
        .collect()
}

/// The influence functions $H^{-1} (U_i + B \phi_i)$ of the module
/// documentation, from `bread` $= H^{-1}$ and the scores, $n \times k$ with
/// the score of parameter $j$ and person $i$ at $(i, j)$; $H^{-1} U_i$ when
/// `nuisance` is `None`, the weights taken as given. For a nuisance formed
/// row by row, $B \phi_i$ is formed as $(B G) t_i$.
pub(crate) fn estimated_influence(
    bread: MatRef<'_, f64>,
    scores: MatRef<'_, f64>,
    nuisance: Option<NuisanceRef<'_>>,
) -> Columns {
    let (n, k) = (scores.nrows(), scores.ncols());
    let Some(u) = nuisance else {
        return corrected_influence(bread, scores, &[]);
    };
    let d = match u {
        NuisanceRef::Matrices { influence, .. } => influence.ncols(),
        NuisanceRef::Rows(rows) => rows.n_params(),
    };
    let mut b = vec![0.0; k * d];
    let mut z = vec![0.0; k];
    let mut dlog = vec![0.0; d];
    for i in 0..n {
        for (a, za) in z.iter_mut().enumerate() {
            *za = scores[(i, a)];
        }
        if z.iter().all(|&s| s == 0.0) {
            continue;
        }
        match u {
            NuisanceRef::Matrices { dlog: m, .. } => {
                for (e, value) in dlog.iter_mut().enumerate() {
                    *value = m[(i, e)];
                }
            }
            NuisanceRef::Rows(rows) => rows.dlog(i, &mut dlog),
        }
        for (za, row) in z.iter().zip(b.chunks_exact_mut(d.max(1))) {
            for (value, de) in row.iter_mut().zip(&dlog) {
                *value += za * de;
            }
        }
    }
    match u {
        NuisanceRef::Matrices { influence, .. } => {
            let b = MatRef::from_row_major_slice(&b, k, d);
            corrected_influence(bread, scores, &[Correction::new(b, influence)])
        }
        NuisanceRef::Rows(rows) => {
            let bg = rows.premultiply(&b, k);
            let correction = Correction {
                b: MatRef::from_row_major_slice(&bg, k, rows.n_terms()),
                phi: Phi::Rows(rows),
                rows: None,
            };
            corrected_influence(bread, scores, &[correction])
        }
    }
}

/// The influence functions of a correction term, a matrix with a row per
/// person, or formed row by row.
#[derive(Clone, Copy)]
pub(crate) enum Phi<'a> {
    Matrix(MatRef<'a, f64>),
    Rows(&'a dyn NuisanceRows),
}

impl Phi<'_> {
    fn width(&self) -> usize {
        match self {
            Self::Matrix(m) => m.ncols(),
            Self::Rows(rows) => rows.n_terms(),
        }
    }

    fn row(&self, t: usize, out: &mut [f64]) {
        match self {
            Self::Matrix(m) => {
                for (e, value) in out.iter_mut().enumerate() {
                    *value = m[(t, e)];
                }
            }
            Self::Rows(rows) => rows.terms(t, out),
        }
    }
}

/// A correction term $B \phi_i$ of [`corrected_influence`]: the derivative
/// `b` of the summed scores with respect to an estimated parameter, and that
/// parameter's influence functions `phi`, one row per person, or one row per
/// person of `rows`, in increasing order, with $\phi_i$ 0 for the others.
#[derive(Clone, Copy)]
pub(crate) struct Correction<'a> {
    pub b: MatRef<'a, f64>,
    pub phi: Phi<'a>,
    pub rows: Option<&'a [usize]>,
}

impl<'a> Correction<'a> {
    /// The correction with a row of `phi` per person.
    pub fn new(b: MatRef<'a, f64>, phi: MatRef<'a, f64>) -> Self {
        Self {
            b,
            phi: Phi::Matrix(phi),
            rows: None,
        }
    }
}

/// The influence functions $H^{-1} (U_i + \sum_t B_t \phi_{ti})$ from
/// `bread` $= H^{-1}$, the scores, $n \times k$, and the correction terms.
pub(crate) fn corrected_influence(
    bread: MatRef<'_, f64>,
    scores: MatRef<'_, f64>,
    corrections: &[Correction<'_>],
) -> Columns {
    let (n, k) = (scores.nrows(), scores.ncols());
    let bread = row_major(bread);
    let terms: Vec<(Vec<f64>, Correction<'_>)> =
        corrections.iter().map(|&c| (row_major(c.b), c)).collect();
    // The row of each correction's `phi` that the next person of its rows
    // has, the current person's row of `phi`, and whether it has one.
    let mut next = vec![0; terms.len()];
    let mut phi: Vec<Vec<f64>> = terms
        .iter()
        .map(|(_, c)| vec![0.0; c.phi.width()])
        .collect();
    let mut active = vec![false; terms.len()];
    let mut values = vec![0.0; n * k];
    let mut v = vec![0.0; k];
    for i in 0..n {
        for (((_, c), next), (row, active)) in terms
            .iter()
            .zip(&mut next)
            .zip(phi.iter_mut().zip(&mut active))
        {
            let at = match c.rows {
                None => Some(i),
                Some(rows) if rows.get(*next) == Some(&i) => {
                    *next += 1;
                    Some(*next - 1)
                }
                Some(_) => None,
            };
            *active = at.is_some();
            if let Some(t) = at {
                c.phi.row(t, row);
            }
        }
        for (a, va) in v.iter_mut().enumerate() {
            let mut x = scores[(i, a)];
            for (((b, _), row), _) in terms.iter().zip(&phi).zip(&active).filter(|(_, a)| **a) {
                let d = row.len();
                for (be, value) in b[a * d..(a + 1) * d].iter().zip(row) {
                    x += be * value;
                }
            }
            *va = x;
        }
        for (a, row) in bread.chunks_exact(k.max(1)).take(k).enumerate() {
            values[a * n + i] = row.iter().zip(&v).map(|(b, v)| b * v).sum();
        }
    }
    Columns { values, n }
}

/// The weighted least squares fit of `outcome` on `design` with the weights
/// `s w`, and the influence functions of its coefficients, with the term of
/// the estimated weights for [`WeightVariance::Estimated`].
pub(crate) fn least_squares(
    sample_weight: &[f64],
    weights: &[f64],
    nuisance: NuisanceRef<'_>,
    outcome: &[f64],
    design: MatRef<'_, f64>,
    variance: WeightVariance,
) -> Result<Stage> {
    let n = weights.len();
    check_len("outcome", outcome.len(), n)?;
    check_len("design", design.nrows(), n)?;
    check_finite("outcome", outcome)?;
    let k = design.ncols();
    check::non_empty("design", k)?;
    finite_design("design", design)?;
    let total: Vec<f64> = (0..n).map(|i| sample_weight[i] * weights[i]).collect();
    let model = Model::Regression;
    let keep =
        independent_columns(design, &total, None, 1e-8).map_err(|e| Error::linalg(model, e))?;
    if let Some(column) = keep.iter().position(|&x| !x) {
        return Err(Error::Aliased { model, column });
    }
    let h = weighted_gram(design, &total).map_err(|e| Error::linalg(model, e))?;
    let rhs = weighted_xtz(design, &total, outcome).map_err(|e| Error::linalg(model, e))?;
    let hinv = inverse(h.as_ref(), &Attempt::SYMMETRIC)
        .map_err(|_| Error::Singular { model })?
        .x;
    let theta: Vec<f64> = (0..k)
        .map(|a| compensated((0..k).map(|b| hinv[(a, b)] * rhs[(b, 0)])))
        .collect();
    let resid: Vec<f64> = (0..n)
        .map(|i| outcome[i] - (0..k).map(|j| design[(i, j)] * theta[j]).sum::<f64>())
        .collect();
    let scores = Mat::from_fn(n, k, |i, a| total[i] * resid[i] * design[(i, a)]);
    let estimated = (variance == WeightVariance::Estimated).then_some(nuisance);
    let influence = estimated_influence(hinv.as_ref(), scores.as_ref(), estimated);
    Ok(Stage { theta, influence })
}

/// The influence function of `k` parameters with the values `values`,
/// column-major over `n` persons, on the per-unit scale with the persons as
/// units and the crate's rule.
pub(crate) fn row_influence(values: Vec<f64>, n: usize, clustered: bool) -> Result<Influence> {
    let k = values.len().checked_div(n).unwrap_or(0);
    Influence::from_values(
        values,
        Keys::Rows(row_keys(0..n)?),
        k,
        InfluenceScale::Dfbeta,
        rule(clustered),
    )
    .map_err(Error::from)
}

/// The weighted least squares regression of `outcome` on `design` with the
/// weights `s w` and the covariance of its influence functions, clustered
/// when clusters are given, its intervals at `level`.
pub(crate) fn weighted_regression(
    sample_weight: &[f64],
    weights: &[f64],
    nuisance: NuisanceRef<'_>,
    outcome: &[f64],
    design: MatRef<'_, f64>,
    cluster: Option<&[u32]>,
    variance: WeightVariance,
    level: Level,
) -> Result<WeightedRegression> {
    let n = weights.len();
    let clusters = clusters(cluster, n)?;
    let st = least_squares(sample_weight, weights, nuisance, outcome, design, variance)?;
    let influence = row_influence(st.influence.values, n, cluster.is_some())?;
    let covariance = influence.variance(clusters.as_ref()).map_err(Error::from)?;
    Ok(WeightedRegression {
        coefficients: st.theta,
        covariance,
        influence,
        variance,
        level,
        coding: None,
    })
}

/// A generalised linear model of `outcome` on `design`, `family` with its
/// canonical link, fitted with the weights `s w`, and the covariance of the
/// influence functions of its coefficients, with the term of the estimated
/// weights for [`WeightVariance::Estimated`]; clustered when clusters are
/// given.
#[expect(
    clippy::too_many_arguments,
    reason = "the weights, the model and the variance"
)]
pub(crate) fn weighted_glm(
    sample_weight: &[f64],
    weights: &[f64],
    nuisance: NuisanceRef<'_>,
    outcome: &[f64],
    design: MatRef<'_, f64>,
    family: Family,
    cluster: Option<&[u32]>,
    variance: WeightVariance,
    level: Level,
    policy: FitPolicy,
) -> Result<WeightedRegression> {
    let n = weights.len();
    check_len("outcome", outcome.len(), n)?;
    check_len("design", design.nrows(), n)?;
    check_finite("outcome", outcome)?;
    let k = design.ncols();
    check::non_empty("design", k)?;
    finite_design("design", design)?;
    let clusters = clusters(cluster, n)?;
    let (link, _) = canonical(family)?;
    let total: Vec<f64> = (0..n).map(|i| sample_weight[i] * weights[i]).collect();
    let model = Model::Regression;
    let data = glm_data(design, outcome, Some(&total), None, model)?;
    let (fit, theta) = fit_glm(&root_glm(family, link).policy(policy), &data, model)?;
    let (scores, bread) = scores_and_bread(&fit, &data, model)?;
    let estimated = (variance == WeightVariance::Estimated).then_some(nuisance);
    let scores = MatRef::from_row_major_slice(scores.as_slice(), n, bread.nrows());
    let st = estimated_influence(bread.as_ref(), scores, estimated);
    let influence = row_influence(st.values, n, cluster.is_some())?;
    let covariance = influence.variance(clusters.as_ref()).map_err(Error::from)?;
    Ok(WeightedRegression {
        coefficients: theta,
        covariance,
        influence,
        variance,
        level,
        coding: None,
    })
}

/// A model fitted by R's rule and on until its coefficients stop moving, a
/// change below `1e-10` relative to the size of each column's part of the
/// linear predictor: the variance of stacked estimating equations holds at
/// their root, which R's rule on the deviance alone leaves about the size of
/// the last step away.
pub(crate) fn root_glm(family: Family, link: Link) -> Glm {
    Glm::new(family, link).convergence(ConvergenceRule::DevianceAndCoefficients(1e-10))
}

/// The scores of a fit's coefficients, $n \times k$ row by row, and the inverse
/// of the derivative of their sum, $H^{-1}$: `sandwich::estfun` and
/// `sandwich::bread / N` of a `glm`, from one [`GlmFit::checked`]. Both take the
/// working weights of the last iteration.
pub(crate) fn scores_and_bread(
    fit: &GlmFit,
    data: &GlmData<'_>,
    model: Model,
) -> Result<(epistat_core::Matrix, Mat<f64>)> {
    let checked = fit.checked(data).map_err(|e| Error::fit(model, e))?;
    let scores = checked.scores().map_err(|e| Error::fit(model, e))?;
    let bread = checked.bread().map_err(|e| Error::fit(model, e))?;
    #[expect(
        clippy::cast_precision_loss,
        reason = "a count of rows, far below 2^53"
    )]
    let total = (fit.rank() + fit.residual_df()) as f64;
    let k = bread.n_rows();
    let inverse = Mat::from_fn(k, k, |a, b| bread.get(a, b).unwrap_or(f64::NAN) / total);
    Ok((scores, inverse))
}

/// The influence functions of a fit's coefficients on the dfbeta scale,
/// $H^{-1} U_i$ of [`estimated_influence`] with the scores and bread of
/// `sandwich` for a `glm`, [`GlmFit::influence_functions`], written into `out`,
/// one row per row of the data. `data` are the data of the fit.
pub(crate) fn fit_influence_into(
    fit: &GlmFit,
    data: &GlmData<'_>,
    model: Model,
    out: MatMut<'_, f64>,
) -> Result<()> {
    fit.checked(data)
        .and_then(|checked| checked.influence_into(out))
        .map_err(|e| Error::fit(model, e))
}

/// [`fit_influence_into`] in a new `n x k` matrix.
pub(crate) fn fit_influence(fit: &GlmFit, data: &GlmData<'_>, model: Model) -> Result<Mat<f64>> {
    let k = fit.estimates().iter().filter(|c| c.is_some()).count();
    let mut out = Mat::<f64>::zeros(data.n_rows(), k);
    fit_influence_into(fit, data, model, out.as_mut())?;
    Ok(out)
}
