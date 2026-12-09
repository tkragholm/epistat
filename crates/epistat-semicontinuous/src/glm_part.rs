//! The generalised linear models of the crate, fitted by [`epistat_glm`].
//!
//! The logit and gamma parts of the two-part model, the Tweedie model and the
//! log-normal regression are [`Glm::fit`]: R's `glm.fit` iteration, its
//! convergence rule and its covariances. This module adds what the crate
//! documents on top:
//!
//! - the gamma and Tweedie fits stop only when glm's coefficient rule holds as
//!   well as its deviance rule, both at the deviance tolerance
//!   ([`coefficient_tolerance`], glm's
//!   [`ConvergenceRule::DevianceAndCoefficients`]). One that has not settled in the iterations
//!   allowed is finished by Newton's method ([`crate::newton`]), and where
//!   that fails too it has converged if the deviance rule held in its last
//!   iteration;
//! - a step of the logit that raises the deviance, ridge penalty included, is
//!   halved ([`StepHalving::Rising`]): with a rare covariate level a
//!   full step can overshoot and the iteration then cycles between linear
//!   predictors of opposite signs;
//! - a gamma or Tweedie step that gives less than [`SUFFICIENT_DECREASE`] of
//!   the decrease its slope promises is halved
//!   ([`StepHalving::SufficientDecrease`]),
//!   since an outcome many times its fitted mean asks for a far too long step;
//! - the non-intercept columns of the design are centred on their weighted
//!   means before the fit, when column 0 is a constant intercept, and the
//!   coefficients and covariances are mapped back to the design as given;
//! - a converged fit whose linear predictor reaches the bound of a log link
//!   is refused with [`Error::Saturated`], and one with coefficients that are
//!   not finite with [`Error::NotFinite`]; a fit that does not converge is
//!   returned marked as such, for the caller to refuse with the fit inside.
//!   [`Retry::Ridge`](crate::Retry) retries all three;
//! - an aliased column, for which R reports `NA`, has the coefficient 0, as it
//!   enters R's predictions, and the fit then has no covariance;
//! - an undefined covariance, such as one without residual degrees of
//!   freedom, is `None`.
//!
//! Centring is a reparametrisation: with $m$ the weighted column means and
//! $\tilde x = x - m$ for every column but the intercept,
//! $\tilde x^\top \tilde b = x^\top b$ when
//! $b_0 = \tilde b_0 - \sum_{j \ge 1} m_j \tilde b_j$ and the slopes agree. A
//! ridge on every coefficient but the intercept is the same penalty on both
//! scales. The covariance on the design as given is $T \tilde V T^\top$ with
//! $T$ the identity except for its first row, $(1, -m_1, \dots, -m_k)$.

use epistat_core::{CaseWeights, Covariance, FitPolicy, VarianceKind};
use epistat_glm::engine::GlmData;
use epistat_glm::{ConvergenceRule, Family, Glm, GlmFit, Link, SandwichType, StepHalving};
use epistat_inference::Clusters;
use epistat_linalg::{Mat, MatRef};
use epistat_stats::sum::lanes;

use crate::Error;
use crate::matrix_ops::{center_columns, weighted_column_means};
use crate::newton::Problem;

/// glm's `maxit` for a model that converges in two iterations, such as least
/// squares.
pub(crate) const GLM_MAX_ITERATIONS: usize = 25;

/// glm's `epsilon`, R's default.
pub(crate) const GLM_TOLERANCE: f64 = 1e-8;

/// The bound on glm's coefficient change ([`epistat_glm::fit::coefficient_change`])
/// of a fit of `family` at the deviance tolerance `tolerance`: the same tolerance
/// for the gamma and Tweedie families, which glm fits by Fisher scoring, and none
/// for the others, whose deviance rule already stops near the maximum.
///
/// Fisher scoring contracts the distance from the maximum by a factor $\rho$
/// per step, and the deviance rule alone stops it about
/// $\rho \sqrt{\text{tolerance} \cdot n}$ standard errors short of it, a
/// distance that grows with the rows $n$. After a step whose coefficient change
/// is below `tolerance` the fit is about $\rho / (1 - \rho)$ times that change
/// from the maximum, below the change when $\rho < 1/2$. A fit that does not meet the rule in the iterations allowed goes on
/// with Newton's method ([`finish_by_newton`]). The logit converges by Newton's method,
/// quadratically, and the log-normal model in one step, so neither needs the
/// rule.
pub(crate) const fn coefficient_tolerance(family: Family, tolerance: f64) -> Option<f64> {
    match family {
        Family::Gamma | Family::Tweedie { .. } => Some(tolerance),
        _ => None,
    }
}

/// The share of [`StepHalving::SufficientDecrease`] of the gamma and Tweedie
/// fits.
pub(crate) const SUFFICIENT_DECREASE: f64 = 0.1;

/// The model and controls of one fit.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Control {
    pub family: Family,
    pub link: Link,
    /// The ridge on every coefficient but the intercept.
    pub ridge: f64,
    pub max_iterations: usize,
    /// glm's `epsilon`, on the relative change of the deviance, and for the
    /// gamma and Tweedie families on the change of the coefficients as well
    /// ([`coefficient_tolerance`]).
    pub tolerance: f64,
    /// A converged fit whose largest $\lvert \eta \rvert$ reaches this is refused with
    /// [`Error::Saturated`]; infinite for no bound.
    pub eta_bound: f64,
}

/// A fit, with what its covariance needs.
pub(crate) struct Fitted {
    /// The coefficients on the design as given.
    pub coefficients: Vec<f64>,
    pub iterations: usize,
    /// Whether the fit met its convergence rule.
    pub converged: bool,
    /// The Pearson dispersion, 1 for the binomial family.
    pub dispersion: Option<f64>,
    fit: GlmFit,
    /// The centred design and the means it was centred on, when centred.
    centred: Option<(Mat<f64>, Vec<f64>)>,
}

/// The rows of a fit: the design, the response and the weights.
#[derive(Clone, Copy)]
pub(crate) struct Rows<'a> {
    pub x: MatRef<'a, f64>,
    pub y: &'a [f64],
    pub weights: CaseWeights<'a>,
}

fn data<'a>(
    x: MatRef<'a, f64>,
    rows: Rows<'a>,
    start: Option<&'a [f64]>,
) -> Result<GlmData<'a>, Error> {
    let builder = GlmData::builder(x, rows.y).weights(rows.weights);
    let builder = match start {
        Some(start) => builder.start(start),
        None => builder,
    };
    builder.build().map_err(glm_error)
}

/// The crate's error for a failure of [`Glm::fit`]: the failures of the
/// iteration are retryable, the others are passed on.
pub(crate) fn glm_error(error: epistat_glm::Error) -> Error {
    use epistat_glm::Error as E;
    match error {
        // A step that leaves the family's domain, or working weights that are
        // not finite, so that the weighted products cannot be formed.
        E::NoValidStart | E::StepHalving | E::Design(_) => Error::NotFinite,
        E::NotConverged { iterations, .. } => Error::NotConverged { iterations },
        E::Singular | E::Solve(_) => Error::Singular,
        E::NotIntercept { .. } => Error::Unsupported {
            what: "a penalty on a design whose first column is not a constant intercept",
        },
        other => Error::Glm(other),
    }
}

/// Fit `control`'s model to `rows`, from the coefficients `start` on the
/// design as given when they have one value per column.
pub(crate) fn fit(
    rows: Rows<'_>,
    control: Control,
    start: Option<&[f64]>,
) -> Result<Fitted, Error> {
    let (x, p) = (rows.x, rows.x.ncols());
    let weight_column = crate::data::column(rows.weights.as_slice());
    let centred = weighted_column_means(x, Some(weight_column))
        .map(|means| (center_columns(x, &means), means));
    let design = centred.as_ref().map_or(x, |(cx, _)| cx.as_ref());
    let start = start.filter(|s| s.len() == p).map(|s| match &centred {
        Some((_, means)) => centre(s, means),
        None => s.to_vec(),
    });
    let convergence = match coefficient_tolerance(control.family, control.tolerance) {
        Some(tolerance) => ConvergenceRule::DevianceAndCoefficients(tolerance),
        None => ConvergenceRule::Deviance,
    };
    let step_halving = match control.family {
        Family::Binomial => StepHalving::Rising,
        Family::Gamma | Family::Tweedie { .. } => {
            StepHalving::SufficientDecrease(SUFFICIENT_DECREASE)
        }
        _ => StepHalving::Invalid,
    };
    // The crate decides convergence below, after Newton's finish, and the
    // two-part model handles separation by its own option.
    let model = Glm::new(control.family, control.link)
        .tolerance(control.tolerance)
        .max_iterations(control.max_iterations)
        .ridge(control.ridge)
        .convergence(convergence)
        .step_halving(step_halving)
        .policy(
            FitPolicy::strict()
                .accept_non_convergence()
                .accept_separation(),
        );
    let mut fit = model
        .fit_data(&data(design, rows, start.as_deref())?)
        .map_err(|e| glm_error(e.into()))?;
    let mut iterations = fit.iterations();
    if fit.iterations() == control.max_iterations
        && let Some((settled, steps)) = finish_by_newton(&model, design, rows, &fit)
    {
        iterations = settled.iterations() + fit.iterations() + steps;
        fit = settled;
    }
    let converged = fit.converged();
    // An aliased column, R's `NA`, enters the predictions as 0, as in R's
    // `predict.glm`; its fit has no covariance.
    let coefficients: Vec<f64> = fit.estimates().iter().map(|b| b.unwrap_or(0.0)).collect();
    if coefficients.iter().any(|b| !b.is_finite()) {
        return Err(Error::NotFinite);
    }
    // The bound is a property of the estimate, so only a converged fit is
    // held to it; one that has not converged is refused for that.
    let max_eta = fit
        .linear_predictor()
        .iter()
        .fold(0.0_f64, |acc, eta| acc.max(eta.abs()));
    if converged && max_eta >= control.eta_bound {
        return Err(Error::Saturated);
    }
    let coefficients = match &centred {
        Some((_, means)) => uncentre(&coefficients, means),
        None => coefficients,
    };
    Ok(Fitted {
        coefficients,
        iterations,
        converged,
        dispersion: fit.dispersion(),
        fit,
        centred,
    })
}

/// The fit of a gamma or Tweedie `model` from where Newton's method takes the
/// coefficients of `fit`, or `None` for another family or when that does not settle.
/// The last iteration is [`Glm::fit_data`]'s, so every other value is its
/// own. Returns the settled fit with the Newton steps taken.
fn finish_by_newton(
    model: &Glm,
    x: MatRef<'_, f64>,
    rows: Rows<'_>,
    fit: &GlmFit,
) -> Option<(GlmFit, usize)> {
    let power = match *model.get_family() {
        Family::Gamma => 2.0,
        Family::Tweedie { power } if (1.0..=2.0).contains(&power) => power,
        _ => return None,
    };
    if *model.get_link() != Link::Log {
        return None;
    }
    let kept: Vec<usize> = (0..x.ncols())
        .filter(|&j| fit.estimates()[j].is_some())
        .collect();
    let start: Vec<f64> = fit.estimates().iter().flatten().copied().collect();
    let reduced;
    let design = if kept.len() == x.ncols() {
        x
    } else {
        reduced = Mat::from_fn(x.nrows(), kept.len(), |i, j| x[(i, kept[j])]);
        reduced.as_ref()
    };
    let weights = rows.weights.as_slice();
    let problem = Problem {
        x: design,
        y: rows.y,
        weights,
        power,
        ridge: *model.get_ridge(),
        scales: &epistat_glm::fit::column_scales(design, Some(weights)),
    };
    let (solution, steps) =
        problem.solve(&start, *model.get_tolerance(), *model.get_max_iterations())?;
    let mut coefficients = vec![0.0; x.ncols()];
    for (&j, b) in kept.iter().zip(solution) {
        coefficients[j] = b;
    }
    let settled = model
        .fit_data(&data(x, rows, Some(&coefficients)).ok()?)
        .ok()?;
    settled.converged().then_some((settled, steps))
}

impl Fitted {
    /// The covariance of the coefficients on the design as given: the
    /// model-based one (the dispersion times the inverse information, ridge
    /// included) or the sandwich, HC0 or CR0 over `clusters`, with the
    /// number of clusters. `None` where it is undefined.
    pub(crate) fn covariance(
        &self,
        rows: Rows<'_>,
        kind: VarianceKind,
        clusters: Option<&[u32]>,
    ) -> Result<(Option<Covariance>, Option<usize>), Error> {
        let design = self.centred.as_ref().map_or(rows.x, |(cx, _)| cx.as_ref());
        let (covariance, cluster_count) = if kind == VarianceKind::Robust {
            if let Some(labels) = clusters {
                epistat_core::check::fits_u32("clusters", labels.len())?;
            }
            let clusters = clusters.map(|labels| {
                Clusters::from_labels_first_seen(labels).expect("at most u32::MAX clusters")
            });
            let sandwich = match self.fit.sandwich_data(
                &data(design, rows, None)?,
                clusters.as_ref(),
                SandwichType::Unadjusted,
            ) {
                Ok(sandwich) => Some(sandwich),
                Err(epistat_glm::Error::Undefined(_)) => None,
                Err(error) => return Err(Error::Glm(error)),
            };
            (sandwich, clusters.map(|c| c.count()))
        } else {
            (Some(self.fit.covariance().clone()), None)
        };
        let covariance = covariance.and_then(|v| self.on_design(&v));
        Ok((covariance, cluster_count))
    }

    /// `v` on the design as given, `None` when an entry is undefined.
    fn on_design(&self, v: &Covariance) -> Option<Covariance> {
        let p = self.coefficients.len();
        let mut values = Vec::with_capacity(p * p);
        for i in 0..p {
            for j in 0..p {
                values.push(v.get(i, j)?);
            }
        }
        if let Some((_, means)) = &self.centred {
            values = transform(&values, means);
        }
        let values = values
            .into_iter()
            .map(|value| value.is_finite().then_some(value))
            .collect();
        Covariance::new(p, values).ok()
    }
}

/// $\tilde b$ from $b$: the intercept takes $\sum_{j \ge 1} m_j b_j$.
fn centre(beta: &[f64], means: &[f64]) -> Vec<f64> {
    let mut out = beta.to_vec();
    out[0] += lanes::dot(&beta[1..], &means[1..]);
    out
}

/// $b$ from $\tilde b$: the intercept gives up $\sum_{j \ge 1} m_j \tilde b_j$.
fn uncentre(beta: &[f64], means: &[f64]) -> Vec<f64> {
    let mut out = beta.to_vec();
    out[0] -= lanes::dot(&beta[1..], &means[1..]);
    out
}

/// $T V T^\top$ for the row-major $p \times p$ matrix `v`, with $T$ the
/// identity but for its first row $(1, -m_1, \dots, -m_k)$.
fn transform(v: &[f64], means: &[f64]) -> Vec<f64> {
    let p = means.len();
    // `T V` changes only the first row: row 0 less `m_k` times row `k`.
    let mut tv = v.to_vec();
    for j in 0..p {
        let column: Vec<f64> = (1..p).map(|k| v[k * p + j]).collect();
        tv[j] -= lanes::dot(&means[1..], &column);
    }
    // `(T V) T'` changes only the first column in the same way.
    let mut out = tv.clone();
    for i in 0..p {
        out[i * p] -= lanes::dot(&means[1..], &tv[i * p + 1..(i + 1) * p]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_transform_is_the_covariance_of_the_uncentred_coefficients() {
        // With b = T b~, Var(b) = T Var(b~) T'; check against the explicit product.
        let means = [0.0, 2.0, -0.5];
        let v = [4.0, 0.3, -0.2, 0.3, 1.5, 0.1, -0.2, 0.1, 0.8];
        let t = [1.0, -2.0, 0.5, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let mut expected = [0.0; 9];
        for i in 0..3 {
            for j in 0..3 {
                for a in 0..3 {
                    for b in 0..3 {
                        expected[i * 3 + j] += t[i * 3 + a] * v[a * 3 + b] * t[j * 3 + b];
                    }
                }
            }
        }
        for (got, want) in transform(&v, &means).iter().zip(expected) {
            assert!((got - want).abs() < 1e-12, "{got} against {want}");
        }
    }

    #[test]
    fn centring_and_uncentring_are_inverse() {
        let means = [0.0, 3.0, -1.0];
        let beta = [0.5, 0.2, -0.7];
        let back = uncentre(&centre(&beta, &means), &means);
        for (a, b) in back.iter().zip(beta) {
            assert!((a - b).abs() < 1e-15);
        }
    }
}
