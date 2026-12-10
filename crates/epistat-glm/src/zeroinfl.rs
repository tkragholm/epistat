//! Hurdle and zero-inflated count models with a logit zero part, as
//! `pscl::hurdle` and `pscl::zeroinfl` fit them.
//!
//! # Models
//!
//! Both models have a count part, a Poisson or negative binomial (type 2)
//! distribution $f(y; \mu, \theta)$ with $\log \mu = x^\top \beta + o$, and a
//! zero part with $\operatorname{logit} p = z^\top \gamma + o_z$. Write
//! $f_0 = f(0; \mu, \theta)$, which is $\exp(-\mu)$ for the Poisson and
//! $(\theta / (\theta + \mu))^\theta$ for the negative binomial. The estimands
//! are $\beta$, log rate ratios of the count part, $\gamma$, log odds ratios of
//! the zero part, and $\theta$.
//!
//! The hurdle model takes $p$ as the probability of a positive count and the
//! positive counts from the count distribution truncated at zero:
//!
//! $$
//! \Pr(Y = 0) = 1 - p, \qquad
//! \Pr(Y = y) = \frac{p f(y)}{1 - f_0} \enspace (y \gt 0), \qquad
//! \mathbb{E}(Y) = \frac{p \mu}{1 - f_0}.
//! $$
//!
//! The zero-inflated model takes $p = \pi$ as the probability of a structural
//! zero, mixed with the count distribution:
//!
//! $$
//! \Pr(Y = 0) = \pi + (1 - \pi) f_0, \qquad
//! \Pr(Y = y) = (1 - \pi) f(y) \enspace (y \gt 0), \qquad
//! \mathbb{E}(Y) = (1 - \pi) \mu.
//! $$
//!
//! With prior weights $w_i$ as frequencies the log likelihood is
//! $\sum_i w_i \log \Pr(Y = y_i)$.
//!
//! # Algorithm
//!
//! The hurdle likelihood separates into the logit of $\mathbf{1}(y \gt 0)$ on
//! $z$, fitted by [`Glm::fit`], and the truncated count likelihood of the
//! positive rows, maximised over $(\beta, \log \theta)$ by Newton's method
//! from the Poisson fit of the positive rows and $\theta = 1$. The
//! zero-inflated likelihood is maximised over $(\beta, \gamma, \log \theta)$
//! jointly by Newton's method from the starting values of `pscl::zeroinfl`:
//! the Poisson fit of every row, the logit of $\mathbf{1}(y = 0)$ on $z$ and
//! $\theta = 1$.
//!
//! Before either fit, the [`separation`](crate::separation) check on the
//! zero part's design and the indicator of a zero refuses data where some
//! direction of $z$ separates the zero from the positive counts: then a
//! coefficient of the zero part is infinite in both models, since the
//! likelihood rises as $p$ goes to 0 or 1 on either side. The count part's
//! design is checked as a Poisson fit's is: in the zero-inflated model a
//! direction of $x$ that lowers $\mu$ on the zeros and leaves it on the
//! positive counts raises $f_0$ and so the likelihood, and in the hurdle the
//! truncated likelihood of a count of 1 rises as $\mu$ goes to 0, so the
//! positive counts less 1 are checked as counts.
//!
//! Newton's method uses the analytic Hessian. With $a = \log f_0$,
//! $r = \operatorname{expit}(\zeta - a)$ the posterior probability that a zero
//! is structural and $q = f_0 / (1 - f_0)$, the derivatives of a row's log
//! likelihood with respect to the linear predictors $\eta = \log \mu$,
//! $\zeta$ and $\alpha = \log \theta$ follow from those of $a$ and of
//! $b = \log f(y)$. Zero-inflated, $y = 0$:
//!
//! $$
//! \begin{aligned}
//! \ell &= \log(e^\zeta + e^a) - \log(1 + e^\zeta), \qquad
//! \ell_\zeta = r - \pi, \qquad \ell_a = 1 - r, \cr
//! \ell_{\zeta\zeta} &= r(1 - r) - \pi(1 - \pi), \qquad
//! \ell_{aa} = r(1 - r), \qquad \ell_{\zeta a} = -r(1 - r).
//! \end{aligned}
//! $$
//!
//! Zero-inflated, $y \gt 0$:
//! $\ell = b - \log(1 + e^\zeta)$, $\ell_\zeta = -\pi$,
//! $\ell_{\zeta\zeta} = -\pi(1 - \pi)$. Hurdle, $y \gt 0$:
//! $\ell = b - \log(1 - e^a)$, $\ell_a = q$, $\ell_{aa} = q(1 + q)$. Then the
//! chain rule through $a(\eta, \alpha)$. For the negative binomial with
//! $\theta = e^\alpha$:
//!
//! $$
//! \begin{aligned}
//! a_\eta &= -\frac{\theta \mu}{\theta + \mu}, &
//! a_{\eta\eta} &= -\frac{\theta^2 \mu}{(\theta + \mu)^2}, \cr
//! a_\theta &= -\log(1 + \mu/\theta) + \frac{\mu}{\theta + \mu}, &
//! a_{\theta\theta} &= \frac{\mu^2}{\theta (\theta + \mu)^2}, \cr
//! a_{\eta\theta} &= -\frac{\mu^2}{(\theta + \mu)^2}, && \cr
//! b_\eta &= \frac{\theta (y - \mu)}{\theta + \mu}, &
//! b_{\eta\eta} &= -\frac{\theta \mu (\theta + y)}{(\theta + \mu)^2}, \cr
//! b_\theta &= \psi(\theta + y) - \psi(\theta) - \log(1 + \mu/\theta) + \frac{\mu - y}{\theta + \mu}, && \cr
//! b_{\theta\theta} &= \psi^{\prime}(\theta + y) - \psi^{\prime}(\theta) + \frac{\mu}{\theta (\theta + \mu)} + \frac{y - \mu}{(\theta + \mu)^2}, && \cr
//! b_{\eta\theta} &= \frac{\mu (y - \mu)}{(\theta + \mu)^2}, &&
//! \end{aligned}
//! $$
//!
//! with $X_\alpha = \theta X_\theta$,
//! $X_{\alpha\alpha} = \theta X_\theta + \theta^2 X_{\theta\theta}$ and
//! $X_{\eta\alpha} = \theta X_{\eta\theta}$ for $X$ either of $a$ and $b$;
//! for the Poisson $a = -\mu$ and $b = y \eta - \mu - \log y!$. Each Newton
//! step solves the information $A$ against the gradient $g$, damped where the
//! information is not positive definite and halved until the likelihood does
//! not fall, and the iteration stops when the Newton decrement
//! $g^\top A^{-1} g$ of an undamped step is below the tolerance. The
//! covariance of $(\hat\beta, \hat\gamma)$ is the inverse of the information
//! at the estimate, with $\log \theta$ among the parameters; for the hurdle
//! it is block diagonal, the logit's from [`Glm::fit`]. The standard error of
//! $\log \hat\theta$ is from the same inverse, as `pscl` reports
//! `SE.logtheta`.
//!
//! The sums over rows that form the log likelihood and its derivatives are
//! taken over blocks of 4096 rows in parallel, each block's rows in order,
//! and the block sums are added in block order, so the results do not depend
//! on the number of threads.
//!
//! `pscl` maximises with BFGS and takes the Hessian by finite differences of
//! the gradient, so its estimates agree with these to its `reltol` and its
//! standard errors to the error of the differences.
//!
//! # Comparison of models
//!
//! [`Fitted::glance`](epistat_core::Fitted::glance) gives the log likelihood
//! with AIC and BIC counting $\theta$ as a parameter, so Poisson, negative binomial, hurdle and zero-inflated fits
//! of the same counts compare on one scale. The Vuong test that `pscl` prints
//! is not offered: the models it compares are not strictly non-nested
//! (Wilson 2015).
//!
//! # References
//!
//! 1. Lambert D. Zero-inflated Poisson regression, with an application to
//!    defects in manufacturing. Technometrics. 1992;34(1):1-14.
//! 2. Mullahy J. Specification and testing of some modified count data models.
//!    J Econom. 1986;33(3):341-65.
//! 3. Zeileis A, Kleiber C, Jackman S. Regression models for count data in R.
//!    J Stat Softw. 2008;27(8):1-25.
//! 4. Wilson P. The misuse of the Vuong test for non-nested models to test for
//!    zero-inflation. Econ Lett. 2015;127:51-3.

use epistat_core::role::Role;
use epistat_core::{
    CodeOrder, Coefficients, Covariance, EffectScale, Estimator, FitError, FitPolicy, Glance,
    Level, Missing, Table, Tidy, VarianceKind, WeightKind, Weights,
};
use epistat_kernels::math;
use std::ops::Range;

use epistat_linalg::design::{Design, Intercept, Terms};
use epistat_linalg::{MatRef, ROW_BLOCK};
use epistat_stats::dist::gamma::ln_gamma;
use epistat_stats::logistic::{expit, log1p_exp};
use rayon::prelude::*;

use crate::bind::{self, Roles, Settle, settle};
use crate::columns::{column_slices, contiguous_copy};
use crate::maximise::{Derivatives, newton, sum_rounding};
use crate::negbin::{ln_gamma_difference, psi_difference, trigamma_difference};
use crate::separation::Rows;
use crate::{Error, Family, Glm, GlmData, GlmFit, Link};

settle!(ZeroCountFit);

/// The distribution of the counts.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum CountDist {
    /// Poisson.
    Poisson,
    /// Negative binomial of type 2, variance $\mu + \mu^2/\theta$, with $\theta$ estimated.
    NegBin,
}

/// Which of the two models a fit is.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZeroModel {
    /// A hurdle: the zero part is the probability of a positive count.
    Hurdle,
    /// Zero inflation: the zero part is the probability of a structural zero.
    ZeroInflated,
}

epistat_core::spec! {
    /// A hurdle model, `pscl::hurdle(y ~ x | z, dist, zero.dist =
    /// "binomial")`: the counts, weights and the offsets of the two parts by
    /// name, the terms of the count and the zero part, and the controls of
    /// the fit.
    #[derive(Clone, Debug, PartialEq)]
    pub struct Hurdle {
        required {
            /// The distribution of the counts.
            dist / get_dist: CountDist, r "dist";
        }
        optional {
            /// The covariates of the count part, built into its design with
            /// a column of ones.
            terms / get_terms: Terms as into = Terms::new(), r "formula";
            /// The Newton decrement below which the fit has converged.
            tolerance / get_tolerance: f64 = 1e-10, r _;
            /// The most Newton steps.
            max_iterations / get_max_iterations: usize = 100, r "maxit";
            /// What the fit accepts of a result it flags: non-convergence and
            /// separation of either part are refused unless accepted here.
            policy / get_policy: FitPolicy = FitPolicy::strict(), r _;
            /// The level of every interval the fit reports.
            level / get_level: Level = Level::P95, r _;
            /// What a null in a column a role or term reads does: refused by
            /// default, or with [`Missing::DropRows`] its row left out and
            /// counted in the fit's diagnostics.
            missing / get_missing: Missing = Missing::Error, r "na.action";
        }
        maybe {
            /// The column of the counts.
            outcome / get_outcome: String as into, r "formula";
            /// The covariates of the zero part, built into its design with a
            /// column of ones; those of the count part when not set, as
            /// `y ~ x` without `| z`.
            zero_terms / get_zero_terms: Terms as into, r "formula";
            /// The column of the prior weights, shared by the two parts.
            weights / get_weights: Weights as into, r "weights";
            /// The column added to the linear predictor of the count part.
            offset / get_offset: String as into, r "offset";
            /// The column of each row's exposure, such as its person-years,
            /// whose log is the offset of the count part: Stata's
            /// `exposure()`, R's `offset(log(exposure))`. Refused beside an
            /// [`offset`](Self::offset).
            exposure / get_exposure: String as into, r "offset";
            /// The column added to the linear predictor of the zero part.
            zero_offset / get_zero_offset: String as into, r "offset";
        }
    }
}

epistat_core::spec! {
    /// A zero-inflated model, `pscl::zeroinfl(y ~ x | z, dist)`: the counts,
    /// weights and the offsets of the two parts by name, the terms of the
    /// count and the zero part, and the controls of the fit.
    #[derive(Clone, Debug, PartialEq)]
    pub struct ZeroInfl {
        required {
            /// The distribution of the counts.
            dist / get_dist: CountDist, r "dist";
        }
        optional {
            /// The covariates of the count part, built into its design with
            /// a column of ones.
            terms / get_terms: Terms as into = Terms::new(), r "formula";
            /// The Newton decrement below which the fit has converged.
            tolerance / get_tolerance: f64 = 1e-10, r _;
            /// The most Newton steps.
            max_iterations / get_max_iterations: usize = 100, r "maxit";
            /// What the fit accepts of a result it flags: non-convergence and
            /// separation of either part are refused unless accepted here.
            policy / get_policy: FitPolicy = FitPolicy::strict(), r _;
            /// The level of every interval the fit reports.
            level / get_level: Level = Level::P95, r _;
            /// What a null in a column a role or term reads does: refused by
            /// default, or with [`Missing::DropRows`] its row left out and
            /// counted in the fit's diagnostics.
            missing / get_missing: Missing = Missing::Error, r "na.action";
        }
        maybe {
            /// The column of the counts.
            outcome / get_outcome: String as into, r "formula";
            /// The covariates of the zero part, built into its design with a
            /// column of ones; those of the count part when not set, as
            /// `y ~ x` without `| z`.
            zero_terms / get_zero_terms: Terms as into, r "formula";
            /// The column of the prior weights, shared by the two parts.
            weights / get_weights: Weights as into, r "weights";
            /// The column added to the linear predictor of the count part.
            offset / get_offset: String as into, r "offset";
            /// The column of each row's exposure, such as its person-years,
            /// whose log is the offset of the count part: Stata's
            /// `exposure()`, R's `offset(log(exposure))`. Refused beside an
            /// [`offset`](Self::offset).
            exposure / get_exposure: String as into, r "offset";
            /// The column added to the linear predictor of the zero part.
            zero_offset / get_zero_offset: String as into, r "offset";
        }
    }
}

/// The parts of a [`Hurdle`] or [`ZeroInfl`] specification a table door
/// reads.
struct Parts<'s> {
    outcome: Option<&'s str>,
    terms: &'s Terms,
    zero_terms: Option<&'s Terms>,
    weights: Option<&'s Weights>,
    offset: Option<&'s str>,
    exposure: Option<&'s str>,
    zero_offset: Option<&'s str>,
    missing: Missing,
}

/// Fits a zero-count model to `data` through `fit_data`, its count and zero
/// views bound from the roles of `parts`, with `counts` as resample counts.
fn fit_table(
    parts: &Parts<'_>,
    data: &Table<'_>,
    counts: Option<&[u32]>,
    fit_data: impl FnOnce(
        &GlmData<'_>,
        &GlmData<'_>,
    ) -> Result<ZeroCountFit, FitError<ZeroCountFit, Error>>,
) -> Result<ZeroCountFit, FitError<ZeroCountFit, Error>> {
    let roles = Roles {
        outcome: parts.outcome,
        weights: parts.weights,
        offset: parts.offset,
        exposure: parts.exposure,
        cluster: None,
        cluster_order: CodeOrder::Natural,
        terms: parts.terms,
        intercept: Intercept::Included,
    };
    let zero_terms = parts.zero_terms.unwrap_or(parts.terms);
    let mut columns = roles.columns();
    columns.extend(zero_terms.columns());
    columns.extend(parts.zero_offset);
    let kept = bind::Kept::rows(data, &columns, parts.missing, counts)?;
    let (data, counts) = (kept.table(data), kept.counts(counts));
    let mut bound = bind::bind(&roles, data, counts)?;
    // Resample counts multiply prior weights and give the same likelihood,
    // so they enter as prior weights.
    if counts.is_some() && parts.weights.is_none() {
        bound.weight_kind = WeightKind::Prior;
    }
    let zero_design =
        Design::build(zero_terms, data, Intercept::Included).map_err(Error::Design)?;
    let zero_offset = parts
        .zero_offset
        .map(|name| Role::new("zero offset", name).numeric(data))
        .transpose()
        .map_err(Error::from)?;
    let names = bound.names();
    let count_view = bind::view(&bound, &names, None)?;
    let zero_names: Vec<&str> = zero_design.names().iter().map(String::as_str).collect();
    let mut zero_view = GlmData::builder(zero_design.x(), count_view.y()).names(&zero_names);
    if let Some(weights) = bound.weights() {
        zero_view = zero_view.weights(
            epistat_core::CaseWeights::of_kind(weights, bound.weight_kind).map_err(Error::from)?,
        );
    }
    if let Some(offset) = &zero_offset {
        zero_view = zero_view.offset(offset.values());
    }
    bind::finish(fit_data(&count_view, &zero_view.build()?), |mut fit| {
        kept.record(&mut fit.diagnostics);
        Ok(fit)
    })
}

/// A fitted hurdle or zero-inflated model.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct ZeroCountFit {
    model: ZeroModel,
    dist: CountDist,
    count: Vec<f64>,
    zero: Vec<f64>,
    theta: Option<f64>,
    log_theta_se: Option<f64>,
    covariance: Covariance,
    log_likelihood: f64,
    fitted: Vec<f64>,
    iterations: usize,
    converged: bool,
    n_used: usize,
    count_names: Vec<String>,
    zero_names: Vec<String>,
    pub(crate) diagnostics: epistat_core::Diagnostics,
    level: Level,
}

impl ZeroCountFit {
    /// The model.
    #[must_use]
    pub const fn model(&self) -> ZeroModel {
        self.model
    }

    /// The distribution of the counts.
    #[must_use]
    pub const fn dist(&self) -> CountDist {
        self.dist
    }

    /// The coefficients $\beta$ of the count part.
    #[must_use]
    pub fn count(&self) -> &[f64] {
        &self.count
    }

    /// The coefficients $\gamma$ of the zero part.
    #[must_use]
    pub fn zero(&self) -> &[f64] {
        &self.zero
    }

    /// $\theta$ of the negative binomial, `None` for the Poisson.
    #[must_use]
    pub const fn theta(&self) -> Option<f64> {
        self.theta
    }

    /// The standard error of $\log \hat\theta$.
    #[must_use]
    pub const fn log_theta_se(&self) -> Option<f64> {
        self.log_theta_se
    }

    /// The covariance of $(\hat\beta, \hat\gamma)$, count part first.
    #[must_use]
    pub const fn covariance(&self) -> &Covariance {
        &self.covariance
    }

    /// The log likelihood at the estimate.
    #[must_use]
    pub const fn log_likelihood(&self) -> f64 {
        self.log_likelihood
    }

    /// The fitted means `E[Y]` of the rows.
    #[must_use]
    pub fn fitted(&self) -> &[f64] {
        &self.fitted
    }

    /// The Newton steps taken.
    #[must_use]
    pub const fn iterations(&self) -> usize {
        self.iterations
    }

    /// Whether every part converged.
    #[must_use]
    pub const fn converged(&self) -> bool {
        self.converged
    }
}

/// Predictions of a [`ZeroCountFit`] on new rows.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct ZeroCountPrediction {
    /// $\mathbb{E}(Y)$, `pscl`'s `type = "response"`.
    pub mean: Vec<f64>,
    /// $\mu$, the mean of the count distribution, `type = "count"`.
    pub count_mean: Vec<f64>,
    /// The zero part's probability: of a structural zero for the
    /// zero-inflated model (`type = "zero"`), of a positive count for the
    /// hurdle.
    pub zero_part: Vec<f64>,
    /// `P(Y = 0)`.
    pub probability_zero: Vec<f64>,
}

impl ZeroCountFit {
    /// The number of parameters, $\theta$ included.
    #[must_use]
    pub fn n_parameters(&self) -> usize {
        self.count.len() + self.zero.len() + usize::from(self.theta.is_some())
    }

    /// Predictions on the count design `x` and zero design `z` of new rows,
    /// with their offsets.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] when a design does not have the columns of the fit,
    /// the two have different rows, an offset is not one per row, or a value
    /// is not finite.
    pub fn predict(
        &self,
        x: MatRef<'_, f64>,
        z: MatRef<'_, f64>,
        count_offset: Option<&[f64]>,
        zero_offset: Option<&[f64]>,
    ) -> Result<ZeroCountPrediction, Error> {
        let n = x.nrows();
        crate::error::length("columns of x", self.count.len(), x.ncols())?;
        crate::error::length("columns of z", self.zero.len(), z.ncols())?;
        crate::error::length("rows of z", n, z.nrows())?;
        crate::error::finite_matrix("x", x)?;
        crate::error::finite_matrix("z", z)?;
        for (what, offset) in [("count_offset", count_offset), ("zero_offset", zero_offset)] {
            if let Some(o) = offset {
                crate::error::length(what, n, o.len())?;
                crate::error::finite(what, o)?;
            }
        }
        let eta = linear(x, &self.count, count_offset);
        let zeta = linear(z, &self.zero, zero_offset);
        let mut out = ZeroCountPrediction {
            mean: Vec::with_capacity(n),
            count_mean: Vec::with_capacity(n),
            zero_part: Vec::with_capacity(n),
            probability_zero: Vec::with_capacity(n),
        };
        for i in 0..n {
            let mu = math::exp(eta[i]);
            let a = log_f0(self.theta, mu);
            let p = expit(zeta[i]);
            let (mean, p0) = match self.model {
                ZeroModel::Hurdle => (p * mu / -math::exp_m1(a), 1.0 - p),
                ZeroModel::ZeroInflated => ((1.0 - p) * mu, p + (1.0 - p) * math::exp(a)),
            };
            out.mean.push(mean);
            out.count_mean.push(mu);
            out.zero_part.push(p);
            out.probability_zero.push(p0);
        }
        Ok(out)
    }
}

/// $x^\top \beta + o$, added in column order for each row.
fn linear(x: MatRef<'_, f64>, beta: &[f64], offset: Option<&[f64]>) -> Vec<f64> {
    (0..x.nrows())
        .map(|i| {
            let mut s = offset.map_or(0.0, |o| o[i]);
            for (j, b) in beta.iter().enumerate() {
                s += x[(i, j)] * b;
            }
            s
        })
        .collect()
}

/// $\log f(0; \mu, \theta)$: $-\mu$ for the Poisson,
/// $-\theta \log(1 + \mu/\theta)$ for the negative binomial.
fn log_f0(theta: Option<f64>, mu: f64) -> f64 {
    theta.map_or(-mu, |t| -t * math::ln_1p(mu / t))
}

/// The derivatives of $a = \log f_0$ and $b = \log f(y)$ with respect to
/// $\eta$ and $\alpha = \log \theta$.
#[derive(Clone, Copy, Default)]
struct CountTerms {
    a: f64,
    a_e: f64,
    a_ee: f64,
    a_a: f64,
    a_aa: f64,
    a_ea: f64,
    b: f64,
    b_e: f64,
    b_ee: f64,
    b_a: f64,
    b_aa: f64,
    b_ea: f64,
}

/// The count terms at $y$, $\eta$ and $\theta$ (`None` for the Poisson). The
/// $b$ terms are those of $y \gt 0$ only when `positive`.
fn count_terms(y: f64, eta: f64, theta: Option<f64>, positive: bool) -> CountTerms {
    let mu = math::exp(eta);
    let Some(t) = theta else {
        return CountTerms {
            a: -mu,
            a_e: -mu,
            a_ee: -mu,
            b: if positive {
                y * eta - mu - ln_gamma(y + 1.0)
            } else {
                0.0
            },
            b_e: y - mu,
            b_ee: -mu,
            ..CountTerms::default()
        };
    };
    let s = t + mu;
    let l1p = math::ln_1p(mu / t);
    let a_t = -l1p + mu / s;
    let a_tt = mu * mu / (t * s * s);
    let a_cross = -mu * mu / (s * s);
    let mut terms = CountTerms {
        a: -t * l1p,
        a_e: -t * mu / s,
        a_ee: -t * t * mu / (s * s),
        a_a: t * a_t,
        a_aa: t * a_t + t * t * a_tt,
        a_ea: t * a_cross,
        ..CountTerms::default()
    };
    if positive {
        let b_t = psi_difference(t, y) - l1p + (mu - y) / s;
        let b_tt = -trigamma_difference(t, y) + mu / (t * s) + (y - mu) / (s * s);
        let b_cross = mu * (y - mu) / (s * s);
        terms.b = ln_gamma_difference(t, y) - ln_gamma(y + 1.0) - t * l1p + y * (eta - math::ln(s));
        terms.b_e = t * (y - mu) / s;
        terms.b_ee = -t * mu * (t + y) / (s * s);
        terms.b_a = t * b_t;
        terms.b_aa = t * b_t + t * t * b_tt;
        terms.b_ea = t * b_cross;
    }
    terms
}

/// A row's log likelihood with its gradient and Hessian in
/// $(\eta, \zeta, \alpha)$; the Hessian as
/// $(\eta\eta, \eta\zeta, \eta\alpha, \zeta\zeta, \zeta\alpha, \alpha\alpha)$.
#[derive(Clone, Copy, Default)]
struct RowTerms {
    value: f64,
    gradient: [f64; 3],
    hessian: [f64; 6],
}

/// The terms of a row of the truncated count part of a hurdle model, $y \gt 0$.
fn truncated_row(y: f64, eta: f64, theta: Option<f64>) -> RowTerms {
    let c = count_terms(y, eta, theta, true);
    // q = f0 / (1 - f0) = 1 / expm1(-a); ln(1 - f0) = ln(-expm1(a)).
    let q = 1.0 / math::exp_m1(-c.a);
    let q2 = q * (1.0 + q);
    RowTerms {
        value: c.b - math::ln(-math::exp_m1(c.a)),
        gradient: [c.b_e + q * c.a_e, 0.0, c.b_a + q * c.a_a],
        hessian: [
            c.b_ee + q2 * c.a_e * c.a_e + q * c.a_ee,
            0.0,
            c.b_ea + q2 * c.a_e * c.a_a + q * c.a_ea,
            0.0,
            0.0,
            c.b_aa + q2 * c.a_a * c.a_a + q * c.a_aa,
        ],
    }
}

/// The terms of a row of the zero-inflated model.
fn inflated_row(y: f64, eta: f64, zeta: f64, theta: Option<f64>) -> RowTerms {
    let pi = expit(zeta);
    let softplus = log1p_exp(zeta);
    if y > 0.0 {
        let c = count_terms(y, eta, theta, true);
        return RowTerms {
            value: c.b - softplus,
            gradient: [c.b_e, -pi, c.b_a],
            hessian: [c.b_ee, 0.0, c.b_ea, -pi * (1.0 - pi), 0.0, c.b_aa],
        };
    }
    let c = count_terms(0.0, eta, theta, false);
    let (m, other) = if zeta > c.a { (zeta, c.a) } else { (c.a, zeta) };
    let value = m + math::log1p_exp(other - m) - softplus;
    let r = expit(zeta - c.a);
    let v = r * (1.0 - r);
    let s = 1.0 - r;
    RowTerms {
        value,
        gradient: [s * c.a_e, r - pi, s * c.a_a],
        hessian: [
            v * c.a_e * c.a_e + s * c.a_ee,
            -v * c.a_e,
            v * c.a_e * c.a_a + s * c.a_ea,
            v - pi * (1.0 - pi),
            -v * c.a_a,
            v * c.a_a * c.a_a + s * c.a_aa,
        ],
    }
}

/// The data and parameter layout of one likelihood: $(\beta, \gamma, \alpha)$
/// with $\gamma$ and $\alpha$ present or not.
struct Problem<'a> {
    x: MatRef<'a, f64>,
    x_columns: Vec<&'a [f64]>,
    x_offset: Option<&'a [f64]>,
    z: Option<(MatRef<'a, f64>, Option<&'a [f64]>)>,
    z_columns: Vec<&'a [f64]>,
    y: &'a [f64],
    weights: Option<&'a [f64]>,
    negbin: bool,
    row: fn(f64, f64, f64, Option<f64>) -> Option<RowTerms>,
}

fn hurdle_row(y: f64, eta: f64, _zeta: f64, theta: Option<f64>) -> Option<RowTerms> {
    (y > 0.0).then(|| truncated_row(y, eta, theta))
}

#[expect(
    clippy::unnecessary_wraps,
    reason = "the row function of a problem, which skips rows where it returns None"
)]
fn inflated(y: f64, eta: f64, zeta: f64, theta: Option<f64>) -> Option<RowTerms> {
    Some(inflated_row(y, eta, zeta, theta))
}

impl Problem<'_> {
    fn p(&self) -> usize {
        self.x.ncols()
    }

    fn q(&self) -> usize {
        self.z.map_or(0, |(z, _)| z.ncols())
    }

    fn dimension(&self) -> usize {
        self.p() + self.q() + usize::from(self.negbin)
    }

    /// The component, 0 for $\eta$, 1 for $\zeta$, 2 for $\alpha$, of each parameter.
    fn components(&self) -> Vec<usize> {
        let mut c = vec![0; self.p()];
        c.extend(std::iter::repeat_n(1, self.q()));
        if self.negbin {
            c.push(2);
        }
        c
    }

    /// $\theta$ at `params`, `None` for the Poisson, or `None` outright when $\theta$
    /// is not finite and positive.
    #[expect(
        clippy::option_option,
        reason = "outside the domain is None, the Poisson's θ Some(None)"
    )]
    fn theta(&self, params: &[f64]) -> Option<Option<f64>> {
        if !self.negbin {
            return Some(None);
        }
        let t = math::exp(params[self.p() + self.q()]);
        (t.is_finite() && t > 0.0).then_some(Some(t))
    }

    /// The linear predictors $\eta$ and $\zeta$ of row $i$, each
    /// $x^\top \beta + o$ added in column order from the offset; $\zeta$ is 0
    /// without a zero part.
    fn predictors(&self, params: &[f64], i: usize) -> (f64, f64) {
        let (p, q) = (self.p(), self.q());
        let mut eta = self.x_offset.map_or(0.0, |o| o[i]);
        for (column, b) in self.x_columns.iter().zip(&params[..p]) {
            eta += column[i] * b;
        }
        let zeta = self.z.map_or(0.0, |(_, offset)| {
            let mut zeta = offset.map_or(0.0, |o| o[i]);
            for (column, b) in self.z_columns.iter().zip(&params[p..p + q]) {
                zeta += column[i] * b;
            }
            zeta
        });
        (eta, zeta)
    }

    fn weight(&self, i: usize) -> f64 {
        self.weights.map_or(1.0, |w| w[i])
    }

    /// The blocks of [`ROW_BLOCK`] rows over which the sums are formed, in
    /// parallel, and then added in block order.
    fn blocks(&self) -> Vec<Range<usize>> {
        let n = self.y.len();
        (0..n.div_ceil(ROW_BLOCK))
            .map(|b| b * ROW_BLOCK..n.min((b + 1) * ROW_BLOCK))
            .collect()
    }

    fn value(&self, params: &[f64]) -> Option<f64> {
        let theta = self.theta(params)?;
        let sums: Vec<f64> = self
            .blocks()
            .into_par_iter()
            .map(|rows| {
                let mut total = 0.0;
                for i in rows {
                    let w = self.weight(i);
                    if w == 0.0 {
                        continue;
                    }
                    let (eta, zeta) = self.predictors(params, i);
                    if let Some(row) = (self.row)(self.y[i], eta, zeta, theta) {
                        total += w * row.value;
                    }
                }
                total
            })
            .collect();
        let total = sums.into_iter().reduce(|a, b| a + b)?;
        total.is_finite().then_some(total)
    }

    /// The sums of one block of rows: the value with the absolute values
    /// and number of its terms, the gradient and the upper triangle of the
    /// information.
    fn block_derivatives(&self, params: &[f64], theta: Option<f64>, rows: Range<usize>) -> Sums {
        let (p, q, k) = (self.p(), self.q(), self.dimension());
        let comp = self.components();
        let index = |a: usize, b: usize| match (a.min(b), a.max(b)) {
            (0, 0) => 0,
            (0, 1) => 1,
            (0, 2) => 2,
            (1, 1) => 3,
            (1, 2) => 4,
            _ => 5,
        };
        let mut sums = Sums {
            value: 0.0,
            size: 0.0,
            terms: 0,
            gradient: vec![0.0; k],
            information: vec![0.0; k * k],
        };
        let mut load = vec![0.0; k];
        for i in rows {
            let w = self.weight(i);
            if w == 0.0 {
                continue;
            }
            let (eta, zeta) = self.predictors(params, i);
            let Some(row) = (self.row)(self.y[i], eta, zeta, theta) else {
                continue;
            };
            sums.value += w * row.value;
            sums.size += (w * row.value).abs();
            sums.terms += 1;
            for (l, column) in load.iter_mut().zip(&self.x_columns) {
                *l = column[i];
            }
            for (l, column) in load[p..p + q].iter_mut().zip(&self.z_columns) {
                *l = column[i];
            }
            if self.negbin {
                load[k - 1] = 1.0;
            }
            for a in 0..k {
                sums.gradient[a] += w * row.gradient[comp[a]] * load[a];
                for b in a..k {
                    sums.information[a * k + b] -=
                        w * row.hessian[index(comp[a], comp[b])] * load[a] * load[b];
                }
            }
        }
        sums
    }

    fn derivatives(&self, params: &[f64]) -> Option<Derivatives> {
        let theta = self.theta(params)?;
        let k = self.dimension();
        let blocks: Vec<Sums> = self
            .blocks()
            .into_par_iter()
            .map(|rows| self.block_derivatives(params, theta, rows))
            .collect();
        let mut blocks = blocks.into_iter();
        let mut total = blocks.next()?;
        for block in blocks {
            total.add(&block);
        }
        let mut information = total.information;
        for a in 0..k {
            for b in 0..a {
                information[a * k + b] = information[b * k + a];
            }
        }
        (total.value.is_finite() && information.iter().all(|v| v.is_finite())).then_some(
            Derivatives {
                value: total.value,
                rounding: sum_rounding(total.terms, total.size),
                gradient: total.gradient,
                information,
            },
        )
    }
}

/// The sums over the rows of a block that [`Problem::derivatives`] adds in
/// block order.
struct Sums {
    value: f64,
    size: f64,
    terms: usize,
    gradient: Vec<f64>,
    information: Vec<f64>,
}

impl Sums {
    fn add(&mut self, other: &Self) {
        self.value += other.value;
        self.size += other.size;
        self.terms += other.terms;
        for (a, b) in self.gradient.iter_mut().zip(&other.gradient) {
            *a += b;
        }
        for (a, b) in self.information.iter_mut().zip(&other.information) {
            *a += b;
        }
    }
}

/// The checked common parts of the two data views.
struct Checked<'a> {
    y: &'a [f64],
    weights: Option<&'a [f64]>,
    n_used: usize,
}

fn check_views<'a>(count: &GlmData<'a>, zero: &GlmData<'a>) -> Result<Checked<'a>, Error> {
    count.prior_weights_only("frequency or sampling weights for a zero-count model")?;
    zero.prior_weights_only("frequency or sampling weights for a zero-count model")?;
    let (y, n) = (count.y(), count.n_rows());
    crate::error::length("rows of the zero part", n, zero.n_rows())?;
    if zero
        .y()
        .iter()
        .zip(y)
        .any(|(a, b)| a.to_bits() != b.to_bits())
    {
        return Err(Error::Invalid("the two parts have different responses"));
    }
    let same_weights = match (count.weights(), zero.weights()) {
        (None, None) => true,
        (Some(a), Some(b)) => a.iter().zip(b).all(|(u, v)| u.to_bits() == v.to_bits()),
        _ => false,
    };
    if !same_weights {
        return Err(Error::Invalid("the two parts have different weights"));
    }
    if let Some((row, &value)) = y
        .iter()
        .enumerate()
        .find(|&(_, &v)| !(v >= 0.0 && v.fract() == 0.0))
    {
        return Err(Error::Response { row, value });
    }
    let weights = count.weights();
    let used = |i: usize| weights.is_none_or(|w| w[i] > 0.0);
    let zeros = (0..n).any(|i| used(i) && y[i] == 0.0);
    let positives = (0..n).any(|i| used(i) && y[i] > 0.0);
    if !(zeros && positives) {
        return Err(Error::Undefined(
            "a zero part without both zero and positive counts",
        ));
    }
    Ok(Checked {
        y,
        weights,
        n_used: (0..n).filter(|&i| used(i)).count(),
    })
}

/// The names of the columns whose coefficients separation sends to
/// infinity, unless `policy` accepts separation, when they are not looked
/// for; `None` when there are none. The zero part's design `zero` is checked
/// on the binary outcome of `zero_data`, and the count part's design `count`
/// on the counts of `count_data` signed as counts. In the zero-inflated
/// model a group of rows without a positive count sends its count
/// coefficient to $-\infty$; in the hurdle's truncated count part a count of 1
/// plays the part of a zero, so `count_data` holds the positive counts less
/// 1.
fn separated_names(
    policy: FitPolicy,
    zero: &GlmData<'_>,
    zero_data: &GlmData<'_>,
    count: &GlmData<'_>,
    count_data: &GlmData<'_>,
) -> Result<Option<Vec<String>>, Error> {
    if policy.get_separation().accepts() {
        return Ok(None);
    }
    let mut named = Vec::new();
    for (design, data, rows, prefix) in [
        (zero, zero_data, Rows::Binomial, "zero"),
        (count, count_data, Rows::Count, "count"),
    ] {
        let found = crate::separation::check_rows(data, rows)?;
        if found.separated() {
            let columns = names(design, prefix);
            named.extend(found.infinite().into_iter().map(|j| columns[j].clone()));
        }
    }
    Ok((!named.is_empty()).then_some(named))
}

/// `result`, refused under `policy` when it did not converge or a part is
/// separated at the columns named `separated`, which its diagnostics
/// record. A failure with separation found is the policy's refusal of the
/// separated columns, coded `fit.separation`.
fn settled(
    result: Result<ZeroCountFit, Error>,
    separated: Option<Vec<String>>,
    policy: FitPolicy,
    level: Level,
) -> Result<ZeroCountFit, FitError<ZeroCountFit, Error>> {
    let mut fit = match (result, separated.clone()) {
        (Ok(fit), _) => fit,
        (Err(_), Some(named)) => {
            return Err(crate::error::separation_refusal(policy, named).into());
        }
        (Err(error), None) => return Err(error.into()),
    };
    fit.level = level;
    if let Some(named) = separated {
        fit.diagnostics = core::mem::take(&mut fit.diagnostics).with_separation(named);
    }
    fit.settle(policy)
}

/// Every coefficient of `fit`, or [`Error::Aliased`] at the first aliased one.
fn full(fit: &GlmFit) -> Result<Vec<f64>, Error> {
    fit.coefficients
        .iter()
        .enumerate()
        .map(|(column, c)| c.ok_or(Error::Aliased { column }))
        .collect()
}

fn names(data: &GlmData<'_>, prefix: &str) -> Vec<String> {
    crate::tidy::names_of(data.names(), data.n_columns())
        .into_iter()
        .map(|n| format!("{prefix}_{n}"))
        .collect()
}

impl Hurdle {
    fn parts(&self) -> Parts<'_> {
        Parts {
            outcome: self.outcome.as_deref(),
            terms: &self.terms,
            zero_terms: self.zero_terms.as_ref(),
            weights: self.weights.as_ref(),
            offset: self.offset.as_deref(),
            exposure: self.exposure.as_deref(),
            zero_offset: self.zero_offset.as_deref(),
            missing: self.missing,
        }
    }

    /// Fits the hurdle model to `data`: the counts, prior weights and
    /// offsets read from the columns the specification names, the count
    /// part's design built from the terms and the zero part's from the zero
    /// terms, each with a column of ones. Coefficients are named
    /// `count_<name>` and `zero_<name>`, as `pscl` names them.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] with the fit when it did not converge or a
    /// part is separated and the policy does not accept it;
    /// [`FitError::Failed`] with the errors of reading the roles and
    /// building the designs, as in [`Glm::fit`], and of
    /// [`fit_data`](Self::fit_data).
    pub fn fit(&self, data: &Table<'_>) -> Result<ZeroCountFit, FitError<ZeroCountFit, Error>> {
        fit_table(&self.parts(), data, None, |count, zero| {
            self.fit_data(count, zero)
        })
    }

    /// Fits the hurdle model, the engine of [`fit`](Self::fit): the count
    /// part on `count` (design, response, weights and offset), the zero part
    /// on the design and offset of `zero`, which has the same response and
    /// weights. The specification's roles and terms are not read. Unless the
    /// policy accepts separation, both parts are checked for it first, as
    /// the [module documentation](self#algorithm) describes.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] with the fit when it did not converge or a
    /// part is separated and the policy does not accept it.
    /// [`FitError::Failed`] with [`Error::Input`] for a tolerance or
    /// iteration limit out of range, [`Error::Response`] for a count that is
    /// not a whole number at least 0, [`Error::Invalid`] when the two views
    /// differ in response or weights, [`Error::Unsupported`] for weights
    /// that are not prior weights, [`Error::Undefined`] without both zero
    /// and positive counts, [`Error::Refused`] coded `fit.separation` when
    /// separation makes the fit fail, [`Error::Aliased`] for an aliased column of either design,
    /// and the errors of [`Glm::fit`] and of the Newton steps
    /// ([`Error::Singular`]).
    pub fn fit_data(
        &self,
        count: &GlmData<'_>,
        zero: &GlmData<'_>,
    ) -> Result<ZeroCountFit, FitError<ZeroCountFit, Error>> {
        crate::error::tolerance("tolerance", self.tolerance)?;
        crate::error::iterations("max_iterations", self.max_iterations)?;
        let checked = check_views(count, zero)?;
        let positive: Vec<f64> = checked
            .y
            .iter()
            .map(|&v| f64::from(u8::from(v > 0.0)))
            .collect();
        let zero_data =
            GlmData::from_parts(zero.x(), &positive, checked.weights, zero.offset(), None)?;
        let (shifted, positive_weights): (Vec<f64>, Vec<f64>) = checked
            .y
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                if v > 0.0 {
                    (v - 1.0, checked.weights.map_or(1.0, |w| w[i]))
                } else {
                    (0.0, 0.0)
                }
            })
            .unzip();
        let truncated =
            GlmData::from_parts(count.x(), &shifted, Some(&positive_weights), None, None)?;
        let separated = separated_names(self.policy, zero, &zero_data, count, &truncated)?;
        let result = self.fit_unchecked(count, zero, &checked, &zero_data);
        settled(result, separated, self.policy, self.level)
    }

    /// The fit of [`fit_data`](Self::fit_data) before the policy is applied.
    fn fit_unchecked(
        &self,
        count: &GlmData<'_>,
        zero: &GlmData<'_>,
        checked: &Checked<'_>,
        zero_data: &GlmData<'_>,
    ) -> Result<ZeroCountFit, Error> {
        let (y, weights) = (checked.y, checked.weights);
        let n = y.len();
        // The covariance of glm's fit is formed at the working weights of the
        // iterate before the last. At R's tolerance of 1e-8 that iterate can
        // be 1e-3 standard errors from the maximum, which moves the standard
        // errors by about 1e-5; at 1e-12 it is within 1e-5 standard errors,
        // and the logit, fitted by Newton's method, reaches it in a few more
        // steps.
        let logit = Glm::new(Family::Binomial, Link::Logit)
            .tolerance(1e-12)
            .max_iterations(100_usize)
            .fit_inner(zero_data)?;
        let gamma = full(&logit)?;
        let positive_weights: Vec<f64> = (0..n)
            .map(|i| {
                if y[i] > 0.0 {
                    weights.map_or(1.0, |w| w[i])
                } else {
                    0.0
                }
            })
            .collect();
        let start_data =
            GlmData::from_parts(count.x(), y, Some(&positive_weights), count.offset(), None)?;
        let poisson = Glm::new(Family::Poisson, Link::Log).fit_inner(&start_data)?;
        let mut start = full(&poisson)?;
        let negbin = self.dist == CountDist::NegBin;
        if negbin {
            start.push(0.0);
        }
        let x_copy = contiguous_copy(count.x());
        let problem = Problem {
            x: count.x(),
            x_columns: column_slices(count.x(), &x_copy),
            x_offset: count.offset(),
            z: None,
            z_columns: Vec::new(),
            y,
            weights,
            negbin,
            row: hurdle_row,
        };
        let max = newton(
            |t| problem.value(t),
            |t| problem.derivatives(t),
            start,
            self.tolerance,
            self.max_iterations,
        )?;
        let (p, q) = (count.n_columns(), zero.n_columns());
        let k = p + q;
        let mut cov = vec![None; k * k];
        let count_cov = max.covariance.as_ref();
        let d = problem.dimension();
        for a in 0..p {
            for b in 0..p {
                cov[a * k + b] = count_cov.map(|c| c[a * d + b]);
            }
        }
        let logit_cov = logit.covariance.as_slice();
        for a in 0..q {
            for b in 0..q {
                cov[(p + a) * k + p + b] = logit_cov[a * q + b];
            }
        }
        for a in 0..p {
            for b in 0..q {
                cov[a * k + p + b] = Some(0.0);
                cov[(p + b) * k + a] = Some(0.0);
            }
        }
        let theta = negbin.then(|| math::exp(max.parameters[p]));
        let log_theta_se = if negbin {
            count_cov
                .map(|c| c[d * d - 1])
                .filter(|v| *v > 0.0)
                .map(f64::sqrt)
        } else {
            None
        };
        let mut fit = ZeroCountFit {
            model: ZeroModel::Hurdle,
            dist: self.dist,
            count: max.parameters[..p].to_vec(),
            zero: gamma,
            theta,
            log_theta_se,
            covariance: crate::fit::covariance(k, cov)?,
            log_likelihood: max.value - logit.deviance / 2.0,
            fitted: Vec::new(),
            iterations: max.iterations,
            converged: max.converged && logit.converged,
            n_used: checked.n_used,
            count_names: names(count, "count"),
            zero_names: names(zero, "zero"),
            diagnostics: crate::fitted::iterative(max.converged && logit.converged, max.iterations),
            level: Level::P95,
        };
        fit.fitted = fit
            .predict(count.x(), zero.x(), count.offset(), zero.offset())?
            .mean;
        Ok(fit)
    }
}

impl ZeroInfl {
    fn parts(&self) -> Parts<'_> {
        Parts {
            outcome: self.outcome.as_deref(),
            terms: &self.terms,
            zero_terms: self.zero_terms.as_ref(),
            weights: self.weights.as_ref(),
            offset: self.offset.as_deref(),
            exposure: self.exposure.as_deref(),
            zero_offset: self.zero_offset.as_deref(),
            missing: self.missing,
        }
    }

    /// Fits the zero-inflated model to `data`, the roles and designs read as
    /// [`Hurdle::fit`] reads them.
    ///
    /// # Errors
    ///
    /// As [`Hurdle::fit`].
    pub fn fit(&self, data: &Table<'_>) -> Result<ZeroCountFit, FitError<ZeroCountFit, Error>> {
        fit_table(&self.parts(), data, None, |count, zero| {
            self.fit_data(count, zero)
        })
    }

    /// Fits the zero-inflated model, the engine of [`fit`](Self::fit): the
    /// count part on `count` (design, response, weights and offset), the
    /// zero part on the design and offset of `zero`, which has the same
    /// response and weights. The specification's roles and terms are not
    /// read. Unless the policy accepts separation, both parts are checked
    /// for it first.
    ///
    /// # Errors
    ///
    /// As [`Hurdle::fit_data`].
    pub fn fit_data(
        &self,
        count: &GlmData<'_>,
        zero: &GlmData<'_>,
    ) -> Result<ZeroCountFit, FitError<ZeroCountFit, Error>> {
        crate::error::tolerance("tolerance", self.tolerance)?;
        crate::error::iterations("max_iterations", self.max_iterations)?;
        let checked = check_views(count, zero)?;
        let is_zero: Vec<f64> = checked
            .y
            .iter()
            .map(|&v| f64::from(u8::from(v == 0.0)))
            .collect();
        let zero_data =
            GlmData::from_parts(zero.x(), &is_zero, checked.weights, zero.offset(), None)?;
        let separated = separated_names(self.policy, zero, &zero_data, count, count)?;
        let result = self.fit_unchecked(count, zero, &checked, &zero_data);
        settled(result, separated, self.policy, self.level)
    }

    /// The fit of [`fit_data`](Self::fit_data) before the policy is applied.
    fn fit_unchecked(
        &self,
        count: &GlmData<'_>,
        zero: &GlmData<'_>,
        checked: &Checked<'_>,
        zero_data: &GlmData<'_>,
    ) -> Result<ZeroCountFit, Error> {
        let (y, weights) = (checked.y, checked.weights);
        let logit = Glm::new(Family::Binomial, Link::Logit).fit_inner(zero_data)?;
        let poisson = Glm::new(Family::Poisson, Link::Log).fit_inner(&GlmData::from_parts(
            count.x(),
            y,
            weights,
            count.offset(),
            None,
        )?)?;
        let mut start = full(&poisson)?;
        start.extend(full(&logit)?);
        let negbin = self.dist == CountDist::NegBin;
        if negbin {
            start.push(0.0);
        }
        let (x_copy, z_copy) = (contiguous_copy(count.x()), contiguous_copy(zero.x()));
        let problem = Problem {
            x: count.x(),
            x_columns: column_slices(count.x(), &x_copy),
            x_offset: count.offset(),
            z: Some((zero.x(), zero.offset())),
            z_columns: column_slices(zero.x(), &z_copy),
            y,
            weights,
            negbin,
            row: inflated,
        };
        let max = newton(
            |t| problem.value(t),
            |t| problem.derivatives(t),
            start,
            self.tolerance,
            self.max_iterations,
        )?;
        let (p, q) = (count.n_columns(), zero.n_columns());
        let (k, d) = (p + q, problem.dimension());
        let cov: Vec<Option<f64>> = (0..k * k)
            .map(|e| {
                let (a, b) = (e / k, e % k);
                max.covariance.as_ref().map(|c| c[a * d + b])
            })
            .collect();
        let theta = negbin.then(|| math::exp(max.parameters[k]));
        let log_theta_se = if negbin {
            max.covariance
                .as_ref()
                .map(|c| c[d * d - 1])
                .filter(|v| *v > 0.0)
                .map(f64::sqrt)
        } else {
            None
        };
        let mut fit = ZeroCountFit {
            model: ZeroModel::ZeroInflated,
            dist: self.dist,
            count: max.parameters[..p].to_vec(),
            zero: max.parameters[p..k].to_vec(),
            theta,
            log_theta_se,
            covariance: crate::fit::covariance(k, cov)?,
            log_likelihood: max.value,
            fitted: Vec::new(),
            iterations: max.iterations,
            converged: max.converged,
            n_used: checked.n_used,
            count_names: names(count, "count"),
            zero_names: names(zero, "zero"),
            diagnostics: crate::fitted::iterative(max.converged, max.iterations),
            level: Level::P95,
        };
        fit.fitted = fit
            .predict(count.x(), zero.x(), count.offset(), zero.offset())?
            .mean;
        Ok(fit)
    }
}

/// The count coefficients `count_<name>` and the zero coefficients
/// `zero_<name>`, as `pscl` names them, on the identity scale since the two
/// parts are a log rate and a log odds. The model-based covariance only.
impl Tidy for ZeroCountFit {
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients, Error> {
        if variance != VarianceKind::ModelBased {
            return Err(Error::Unsupported {
                what: "a robust covariance, which this fit does not have",
            });
        }
        let mut names = self.count_names.clone();
        names.extend(self.zero_names.iter().cloned());
        let estimates: Vec<Option<f64>> = self
            .count
            .iter()
            .chain(&self.zero)
            .map(|&b| Some(b))
            .collect();
        epistat_stats::coefficients(
            names,
            &estimates,
            self.covariance.clone(),
            level,
            variance,
            EffectScale::Identity,
            None,
        )
        .map_err(Error::Table)
    }

    fn default_variance(&self) -> VarianceKind {
        VarianceKind::ModelBased
    }

    fn level(&self) -> Level {
        self.level
    }
}

macro_rules! zero_count_estimator {
    ($($spec:ty),*) => {
        $(
            impl Estimator for $spec {
                type Fit = ZeroCountFit;
                type Error = Error;

                fn fit(
                    &self,
                    data: &Table<'_>,
                ) -> Result<ZeroCountFit, FitError<ZeroCountFit, Error>> {
                    Self::fit(self, data)
                }

                fn fit_resampled(
                    &self,
                    data: &Table<'_>,
                    counts: &[u32],
                ) -> Result<ZeroCountFit, FitError<ZeroCountFit, Error>> {
                    fit_table(&self.parts(), data, Some(counts), |count, zero| {
                        self.fit_data(count, zero)
                    })
                }
            }
        )*
    };
}

zero_count_estimator!(Hurdle, ZeroInfl);

impl epistat_core::Fitted for ZeroCountFit {
    type Error = Error;

    fn diagnostics(&self) -> &epistat_core::Diagnostics {
        &self.diagnostics
    }

    /// The log likelihood with $\mathrm{AIC} = -2 \ell + 2 k$ and
    /// $\mathrm{BIC} = -2 \ell + k \log n$, $k$ the parameters with $\theta$
    /// and $n$ the rows with positive weight.
    fn glance(&self) -> Glance {
        let k = self.n_parameters() as f64;
        let ll = self.log_likelihood;
        Glance::new(self.fitted.len(), self.n_used)
            .with_log_likelihood(Some(ll), None)
            .with_information(
                Some(2.0 * k - 2.0 * ll),
                Some(k * math::ln(self.n_used as f64) - 2.0 * ll),
            )
            .with_iterations(Some(self.iterations))
    }

    fn to_table(&self) -> epistat_core::Table<'static> {
        epistat_core::Tidy::tidy_table(self)
    }
}

impl core::fmt::Display for ZeroCountFit {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        crate::fitted::display(self, "ZeroCountFit", f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Central differences of `f` at `x` with step `h`.
    fn numeric(f: impl Fn(f64) -> f64, x: f64, h: f64) -> f64 {
        (f(x + h) - f(x - h)) / (2.0 * h)
    }

    #[test]
    #[expect(clippy::similar_names, reason = "h_ab is the derivative in a and b")]
    fn row_derivatives_are_those_of_the_row_likelihood() {
        let h = 1e-5;
        for theta in [None, Some(0.7), Some(4.0)] {
            for (model, y) in [(0, 0.0), (0, 3.0), (1, 2.0), (1, 7.0)] {
                let row = |eta: f64, zeta: f64, alpha: f64| {
                    let t = theta.map(|_| math::exp(alpha));
                    if model == 0 {
                        inflated_row(y, eta, zeta, t)
                    } else {
                        truncated_row(y, eta, t)
                    }
                };
                let (e, z, a) = (0.4, -0.3, theta.map_or(0.0, math::ln));
                let base = row(e, z, a);
                let d_e = numeric(|v| row(v, z, a).value, e, h);
                let d_z = numeric(|v| row(e, v, a).value, z, h);
                assert!(
                    (d_e - base.gradient[0]).abs() < 1e-8,
                    "{model} {y} {theta:?}"
                );
                assert!((d_z - base.gradient[1]).abs() < 1e-8);
                let h_ee = numeric(|v| row(v, z, a).gradient[0], e, h);
                let h_ez = numeric(|v| row(e, v, a).gradient[0], z, h);
                let h_zz = numeric(|v| row(e, v, a).gradient[1], z, h);
                assert!((h_ee - base.hessian[0]).abs() < 1e-7);
                assert!((h_ez - base.hessian[1]).abs() < 1e-7);
                assert!((h_zz - base.hessian[3]).abs() < 1e-7);
                if theta.is_some() {
                    let d_a = numeric(|v| row(e, z, v).value, a, h);
                    assert!((d_a - base.gradient[2]).abs() < 1e-8);
                    let h_ea = numeric(|v| row(e, z, v).gradient[0], a, h);
                    let h_za = numeric(|v| row(e, z, v).gradient[1], a, h);
                    let h_aa = numeric(|v| row(e, z, v).gradient[2], a, h);
                    assert!((h_ea - base.hessian[2]).abs() < 1e-7);
                    assert!((h_za - base.hessian[4]).abs() < 1e-7);
                    assert!((h_aa - base.hessian[5]).abs() < 1e-7);
                }
            }
        }
    }
}
