//! Cumulative link models for an ordered outcome, with the proportional odds
//! model as the main case, and the Brant test of proportional odds.
//!
//! The outcome $y$ takes the categories $0, \dots, K - 1$ in order. With a
//! distribution function $F$ (the link), thresholds
//! $\zeta_0 \lt \dots \lt \zeta_{K-2}$ and the linear predictor
//! $\eta = x^\top \beta + o$, with $o$ the offset,
//!
//! $$
//! \begin{aligned}
//! \Pr(y \le k \mid x) &= F(\zeta_k - \eta), \qquad k = 0, \dots, K - 2, \cr
//! \Pr(y = k \mid x) &= F(\zeta_k - \eta) - F(\zeta_{k-1} - \eta), \qquad
//! \zeta_{-1} = -\infty, \enspace \zeta_{K-1} = \infty.
//! \end{aligned}
//! $$
//!
//! [`OrdinalLink::Logit`] is the proportional odds model, whose
//! $\exp(\beta)$ is the odds ratio of a higher category and the same at every
//! threshold \[1\]: the estimand is $\beta$, the log of that odds ratio per
//! unit of a covariate. [`OrdinalLink::Probit`] has the normal,
//! [`OrdinalLink::Cloglog`] the extreme-value distribution
//! $F(z) = 1 - \exp(-\exp(z))$ and [`OrdinalLink::LogLog`]
//! $F(z) = \exp(-\exp(-z))$. The parametrisation is that of `MASS::polr` and
//! `ordinal::clm`.
//!
//! Category-specific columns, a second matrix $W$ given to [`OrdinalData`]'s
//! builder, with row $w$, have a coefficient for each threshold,
//! $\eta_k = x^\top \beta + w^\top \tau_k + o$ in the place of $\eta$ at
//! threshold $k$, the partial proportional odds model of Peterson and
//! Harrell \[2\].
//!
//! # Algorithm
//!
//! The log-likelihood with case weights $w_i$ is
//! $\ell = \sum_i w_i \log \Pr(y_i \mid x_i)$. For the logit, probit and
//! extreme-value links the probability of an interval under a log-concave
//! density is log-concave in its end points, so $\ell$ is concave in
//! $(\zeta, \beta)$ \[3\]. Writing $u = \zeta_y - \eta_y$ and
//! $v = \zeta_{y-1} - \eta_{y-1}$ for the ends of the interval of the
//! observed category, $P = F(u) - F(v)$ and $f = F^{\prime}$, a row
//! contributes
//!
//! $$
//! \begin{aligned}
//! \frac{\partial \ell}{\partial u} &= \frac{f(u)}{P}, &
//! \frac{\partial \ell}{\partial v} &= -\frac{f(v)}{P}, \cr
//! \frac{\partial^2 \ell}{\partial u^2} &= \frac{f^{\prime}(u)}{P} - \Big(\frac{f(u)}{P}\Big)^2, &
//! \frac{\partial^2 \ell}{\partial v^2} &= -\frac{f^{\prime}(v)}{P} - \Big(\frac{f(v)}{P}\Big)^2, \cr
//! \frac{\partial^2 \ell}{\partial u \thinspace \partial v} &= \frac{f(u) f(v)}{P^2}, &&
//! \end{aligned}
//! $$
//!
//! times its weight, and $u$ and $v$ are linear in the parameters, so the
//! score and Hessian are sums of these terms times outer products of sparse
//! vectors. Newton's method starts from the thresholds that reproduce the
//! marginal cumulative proportions, $\zeta_k = F^{-1}(c_k)$ with $c_k$ the
//! weighted share of the rows in categories up to $k$, and $\beta = 0$. A
//! step that lowers $\ell$, or that gives a non-positive probability
//! to any observed category, which includes thresholds that are not
//! increasing, is halved, at most 30 times. With $\theta$ all the parameters,
//! the fit has converged when the largest step is at most
//! $\text{tolerance} \cdot (1 + \max_j \lvert \theta_j \rvert)$, or when no
//! halved step keeps $\ell$ from falling and the Newton step is at most
//! $\sqrt{\epsilon} (1 + \max_j \lvert \theta_j \rvert)$, with $\epsilon$ the
//! machine epsilon. The partial model starts from the proportional odds fit
//! with $\tau = 0$.
//!
//! $P$ is the difference of two distribution values, computed where it
//! cannot cancel: for the symmetric logit and probit as $F(-v) - F(-u)$ when
//! $v \ge 0$, and for the extreme-value links as
//! $\exp(-e^v) \thinspace (1 - \exp(e^v - e^u))$, with $1 - e^x$ formed by
//! `expm1`, and its mirror image.
//!
//! The covariance is the inverse information at the maximum,
//! $I(\hat\theta)^{-1}$, thresholds first, then the coefficients, then the
//! category-specific coefficients threshold by threshold. With `cluster`
//! given, the robust covariance
//! $I^{-1} \big(\sum_g s_g s_g^\top\big) I^{-1}$ is formed from the score
//! $s_g$ summed over the rows of cluster $g$, without a small-sample factor.
//! The scores of all rows are held in memory for it, $n (K - 1 + p)$ values.
//!
//! # Edge cases
//!
//! A design with a constant column is an error: the thresholds are the
//! intercepts. A column that is a linear combination of the columns before
//! it, with the constant counted, is aliased: its coefficient and covariance
//! are `None` as in [`Glm`]. A category with no row of positive
//! weight is an error, since its threshold would diverge. Complete or
//! quasi-complete separation sends a coefficient to infinity: the information
//! becomes singular, which is [`Error::Singular`], or the iteration reaches
//! its limit with [`OrdinalFit::converged`] false. Such a
//! fit is refused unless the specification's policy accepts
//! non-convergence, and also separation when an observed category's
//! probability is at the boundary. The null
//! log-likelihood is that of the thresholds alone, without covariates or
//! offset. In the partial model the probabilities of a category can be
//! negative for covariate values away from the data, and
//! [`OrdinalFit::ordering_violations`] counts the rows of the data where it
//! happens.
//!
//! # Brant test
//!
//! [`Brant`] fits the $K - 1$ binary logistic models of $y \gt k$ and tests
//! that each covariate has the same coefficient in all of them \[4\]. The
//! covariance of the stacked estimates $b_k$ uses the model-based moments,
//! for $j \le k$ with $\pi_k = \Pr(y \gt k)$ from the binary fit of $k$ and
//! $X$ the design with a column of ones,
//!
//! $$
//! \begin{aligned}
//! \operatorname{Cov}(b_j, b_k) &= (X^\top W_j X)^{-1} (X^\top W_{jk} X) (X^\top W_k X)^{-1}, \cr
//! W_j &= \operatorname{diag}\big(w \pi_j (1 - \pi_j)\big), \qquad
//! W_{jk} = \operatorname{diag}\big(w \pi_k (1 - \pi_j)\big),
//! \end{aligned}
//! $$
//!
//! and the Wald statistic of the $K - 2$ differences $b_k - b_{k+1}$ of a
//! covariate has $K - 2$ degrees of freedom, that of all covariates together
//! $p (K - 2)$. It is defined for the logit link only.
//!
//! # Determinism and cost
//!
//! Sums run over fixed blocks of rows added in block order, so results do not
//! depend on the number of threads. A Newton iteration costs
//! $O(n (K + p)^2)$ for the proportional odds model.
//!
//! The fit is checked against `ordinal::clm` 2026.7.26 (Newton with analytic
//! derivatives), `MASS::polr` 7.3.66, `rms::orm` 8.2.1 and `VGAM::vglm` 1.1.14,
//! and the Brant test against a transcription of Brant's formulas.
//!
//! # References
//!
//! 1. McCullagh P. Regression models for ordinal data. J R Stat Soc Ser B.
//!    1980;42(2):109-42.
//! 2. Peterson B, Harrell FE Jr. Partial proportional odds models for ordinal
//!    response variables. J R Stat Soc Ser C. 1990;39(2):205-17.
//! 3. Pratt JW. Concavity of the log likelihood. J Am Stat Assoc.
//!    1981;76(373):103-6.
//! 4. Brant R. Assessing proportionality in the proportional odds model for
//!    ordinal logistic regression. Biometrics. 1990;46(4):1171-8.

#![expect(clippy::float_cmp, reason = "a constant column holds one exact value")]

use epistat_core::role::Role;
use epistat_core::{
    CaseWeights, CodeOrder, Column, Covariance, Diagnostics, Estimator, FitError, FitPolicy,
    InputError, Level, Missing, Table, Test, WeightKind, Weights,
};
use epistat_inference::Clusters;
use epistat_inference::sandwich::{meat, sandwich_with_inverse};
use epistat_inference::wald;
use epistat_kernels::math;
use epistat_linalg::design::{Design, Intercept, Terms, independent_columns};
use epistat_linalg::{Attempt, Factor, Mat, MatRef, Method, weighted_gram};
use epistat_stats::dist::normal;
use epistat_stats::sum::lanes;
use rayon::prelude::*;

use crate::bind::{self, Roles, Settle, settle};
use crate::fit::covariance;
use crate::{Error, Family, Glm, GlmData, Link, OrdinalData, expit};

settle!(OrdinalFit);

/// Rows per block of the sums.
const ROWS: usize = 1024;

/// The distribution function $F$ of the cumulative link model.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum OrdinalLink {
    /// The logistic distribution: the proportional odds model.
    Logit,
    /// The standard normal distribution.
    Probit,
    /// $F(z) = 1 - \exp(-\exp(z))$.
    Cloglog,
    /// $F(z) = \exp(-\exp(-z))$.
    #[cfg_attr(feature = "serde", serde(rename = "loglog"))]
    LogLog,
}

impl OrdinalLink {
    fn cdf(self, z: f64) -> f64 {
        match self {
            Self::Logit => expit(z),
            Self::Probit => normal::cdf(z),
            Self::Cloglog => -math::exp_m1(-math::exp(z)),
            Self::LogLog => math::exp(-math::exp(-z)),
        }
    }

    /// The density $f = F^{\prime}$, 0 at infinite arguments.
    fn density(self, z: f64) -> f64 {
        if z.is_infinite() {
            return 0.0;
        }
        match self {
            Self::Logit => {
                let e = math::exp(-z.abs());
                e / ((1.0 + e) * (1.0 + e))
            }
            Self::Probit => normal::pdf(z),
            Self::Cloglog => math::exp(z - math::exp(z)),
            Self::LogLog => math::exp(-z - math::exp(-z)),
        }
    }

    /// $f^{\prime}$, 0 at infinite arguments.
    fn density_derivative(self, z: f64) -> f64 {
        if z.is_infinite() {
            return 0.0;
        }
        let f = self.density(z);
        match self {
            Self::Logit => f * (1.0 - 2.0 * expit(z)),
            Self::Probit => -z * f,
            Self::Cloglog => f * (1.0 - math::exp(z)),
            Self::LogLog => f * (math::exp(-z) - 1.0),
        }
    }

    fn quantile(self, p: f64) -> f64 {
        match self {
            Self::Logit => math::ln(p / (1.0 - p)),
            Self::Probit => normal::quantile(p),
            Self::Cloglog => math::ln(-math::ln(1.0 - p)),
            Self::LogLog => -math::ln(-math::ln(p)),
        }
    }

    /// $F(u) - F(v)$, without cancellation in the tails.
    fn interval(self, v: f64, u: f64) -> f64 {
        match self {
            Self::Logit | Self::Probit => {
                if v >= 0.0 {
                    self.cdf(-v) - self.cdf(-u)
                } else {
                    self.cdf(u) - self.cdf(v)
                }
            }
            Self::Cloglog => math::exp(-math::exp(v)) * -math::exp_m1(math::exp(v) - math::exp(u)),
            Self::LogLog => {
                math::exp(-math::exp(-u)) * -math::exp_m1(math::exp(-u) - math::exp(-v))
            }
        }
    }
}

epistat_core::spec! {
    /// A cumulative link model of an ordered outcome, as `MASS::polr` and
    /// `ordinal::clm`: the link, the columns of the categories, weights,
    /// offset and clusters by name, the terms and the category-specific
    /// terms, and the controls of the fit.
    #[derive(Clone, Debug, PartialEq)]
    pub struct Ordinal {
        required {
            /// The distribution function.
            link / get_link: OrdinalLink, r "method";
        }
        optional {
            /// The covariates, built into the design without a column of
            /// ones: the thresholds are the intercepts.
            terms / get_terms: Terms as into = Terms::new(), r "formula";
            /// The category-specific covariates, with a coefficient for
            /// each threshold: the partial proportional odds model.
            nominal_terms / get_nominal_terms: Terms as into = Terms::new(), r "nominal";
            /// The largest Newton step, relative to $1 + \max |\theta|$ over
            /// the parameters, at which the fit has converged.
            tolerance / get_tolerance: f64 = 1e-10, r _;
            /// The most Newton iterations.
            max_iterations / get_max_iterations: usize = 100, r "maxIter";
            /// What the fit accepts of a result it flags: non-convergence and
            /// separation are refused unless accepted here.
            policy / get_policy: FitPolicy = FitPolicy::strict(), r _;
            /// The level of every interval the fit reports.
            level / get_level: Level = Level::P95, r _;
            /// What a null in a column a role or term reads does: refused by
            /// default, or with [`Missing::DropRows`] its row left out and
            /// counted in the fit's diagnostics.
            missing / get_missing: Missing = Missing::Error, r "na.action";
            /// The order in which the cluster role numbers its labels.
            cluster_order / get_cluster_order: CodeOrder = CodeOrder::Natural, r _;
        }
        maybe {
            /// The column of the categories: integers, ordered by value, or
            /// a factor, ordered by its levels. Text has no order of its own
            /// and is refused.
            outcome / get_outcome: String as into, r "formula";
            /// The column of the prior weights.
            weights / get_weights: Weights as into, r "weights";
            /// The column added to the linear predictor.
            offset / get_offset: String as into, r "offset";
            /// The column of the clusters of the robust covariance.
            cluster / get_cluster: String as into, r _;
        }
    }
}

/// A fitted cumulative link model.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct OrdinalFit {
    link: OrdinalLink,
    classes: usize,
    thresholds: Vec<f64>,
    coefficients: Vec<Option<f64>>,
    nominal: Vec<f64>,
    covariance: Covariance,
    robust_covariance: Option<Covariance>,
    log_likelihood: f64,
    null_log_likelihood: f64,
    iterations: usize,
    converged: bool,
    fitted_at_boundary: bool,
    ordering_violations: usize,
    pub(crate) names: Vec<String>,
    pub(crate) nominal_names: Option<Vec<String>>,
    pub(crate) labels: Option<Vec<String>>,
    pub(crate) n_rows: usize,
    pub(crate) diagnostics: Diagnostics,
    pub(crate) level: Level,
}

impl OrdinalFit {
    /// The link of the fit.
    #[must_use]
    pub const fn link(&self) -> OrdinalLink {
        self.link
    }

    /// The number of categories $K$.
    #[must_use]
    pub const fn classes(&self) -> usize {
        self.classes
    }

    /// The $K - 1$ thresholds.
    #[must_use]
    pub fn thresholds(&self) -> &[f64] {
        &self.thresholds
    }

    /// The coefficients of the columns of `x`, `None` for an aliased column.
    #[must_use]
    pub fn estimates(&self) -> &[Option<f64>] {
        &self.coefficients
    }

    /// The category-specific coefficients $\tau$, row-major $K - 1$ by the
    /// number of columns of `W`, empty for the proportional odds model.
    #[must_use]
    pub fn nominal(&self) -> &[f64] {
        &self.nominal
    }

    /// The covariance of the parameters, with the thresholds first, then the
    /// coefficients and then $\tau$, `None` in the rows and columns of an aliased
    /// coefficient.
    #[must_use]
    pub const fn covariance(&self) -> &Covariance {
        &self.covariance
    }

    /// The cluster-robust covariance, in the same layout, when clusters were
    /// given.
    #[must_use]
    pub fn robust_covariance(&self) -> Option<&Covariance> {
        self.robust_covariance.as_ref()
    }

    /// The log-likelihood at the fit.
    #[must_use]
    pub const fn log_likelihood(&self) -> f64 {
        self.log_likelihood
    }

    /// The log-likelihood of the thresholds alone.
    #[must_use]
    pub const fn null_log_likelihood(&self) -> f64 {
        self.null_log_likelihood
    }

    /// The number of Newton iterations.
    #[must_use]
    pub const fn iterations(&self) -> usize {
        self.iterations
    }

    /// Whether the largest step fell below the tolerance.
    #[must_use]
    pub const fn converged(&self) -> bool {
        self.converged
    }

    /// Whether an observed category has probability within ten machine
    /// epsilons of 0 or 1, which marks separation.
    #[must_use]
    pub const fn fitted_at_boundary(&self) -> bool {
        self.fitted_at_boundary
    }

    /// The number of rows for which some category has a negative
    /// probability, which can happen in the partial model only.
    #[must_use]
    pub const fn ordering_violations(&self) -> usize {
        self.ordering_violations
    }
}

impl OrdinalFit {
    /// The labels of the categories in order, for a fit from a table;
    /// `None` for a fit made by [`fit_data`](Ordinal::fit_data), whose
    /// categories are their numbers.
    #[must_use]
    pub fn category_labels(&self) -> Option<&[String]> {
        self.labels.as_deref()
    }

    /// The standard errors of all parameters in the order of
    /// [`covariance`](Self::covariance), `None` for an aliased coefficient.
    #[must_use]
    pub fn standard_errors(&self) -> Vec<Option<f64>> {
        self.covariance.standard_errors()
    }

    /// The probabilities of the categories for the rows of `x`, row-major `n`
    /// by `K`, with `nominal` the category-specific columns of a partial model.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] when `x` has another number of columns than the fit,
    /// `nominal` is missing for a partial model or has the wrong shape, or
    /// `offset` has another number of rows than `x`.
    pub fn probabilities(
        &self,
        x: MatRef<'_, f64>,
        nominal: Option<MatRef<'_, f64>>,
        offset: Option<&[f64]>,
    ) -> Result<Vec<f64>, Error> {
        let k1 = self.classes - 1;
        let q = self.nominal.len().checked_div(k1).unwrap_or(0);
        crate::error::length("x columns", self.coefficients.len(), x.ncols())?;
        if let Some(o) = offset {
            crate::error::length("offset", x.nrows(), o.len())?;
        }
        if q > 0 {
            let w = nominal.ok_or(epistat_core::InputError::Empty { what: "nominal" })?;
            crate::error::length("nominal", x.nrows(), w.nrows())?;
            crate::error::length("nominal columns", q, w.ncols())?;
        }
        let mut out = Vec::with_capacity(x.nrows() * self.classes);
        for i in 0..x.nrows() {
            let mut xb = offset.map_or(0.0, |o| o[i]);
            for (j, b) in self.coefficients.iter().enumerate() {
                if let Some(b) = b {
                    xb += x[(i, j)] * b;
                }
            }
            let eta = |k: usize| {
                let mut e = xb;
                if let (true, Some(w)) = (q > 0, nominal) {
                    for l in 0..q {
                        e += w[(i, l)] * self.nominal[k * q + l];
                    }
                }
                e
            };
            for c in 0..self.classes {
                let u = if c < k1 {
                    self.thresholds[c] - eta(c)
                } else {
                    f64::INFINITY
                };
                let v = if c > 0 {
                    self.thresholds[c - 1] - eta(c - 1)
                } else {
                    f64::NEG_INFINITY
                };
                out.push(self.link.interval(v, u));
            }
        }
        Ok(out)
    }
}

/// The model with the identifiable columns, rows in input order.
struct Spec<'a> {
    link: OrdinalLink,
    classes: usize,
    /// Column-major, $n$ by $p$.
    x: Vec<f64>,
    p: usize,
    /// Column-major, $n$ by $q$.
    w_nominal: Vec<f64>,
    q: usize,
    y: &'a [u32],
    weight: &'a [f64],
    offset: &'a [f64],
}

impl Spec<'_> {
    fn n(&self) -> usize {
        self.y.len()
    }

    fn dimension(&self) -> usize {
        let k1 = self.classes - 1;
        k1 + self.p + k1 * self.q
    }
}

/// The terms of one row, in the arguments `u` and `v` of its interval.
struct Row {
    class: usize,
    has_upper: bool,
    has_lower: bool,
    /// $w \thinspace \partial \ell / \partial u$ and $w \thinspace \partial \ell / \partial v$.
    gu: f64,
    gv: f64,
    /// $w \thinspace \partial^2 \ell / \partial u^2$, $w \thinspace \partial^2 \ell / \partial v^2$ and
    /// $w \thinspace \partial^2 \ell / \partial u \thinspace \partial v$.
    a: f64,
    b: f64,
    m: f64,
    log_probability: f64,
}

impl Spec<'_> {
    /// The terms of row `i` at `theta`, `None` when the observed category
    /// has a probability that is not positive.
    fn row(&self, i: usize, theta: &[f64], derivatives: bool) -> Option<Row> {
        let k1 = self.classes - 1;
        let c = self.y[i] as usize;
        let n = self.n();
        let beta = &theta[k1..k1 + self.p];
        let tau = &theta[k1 + self.p..];
        let mut xb = self.offset[i];
        for (j, b) in beta.iter().enumerate() {
            xb += self.x[j * n + i] * b;
        }
        let eta = |k: usize| {
            let mut e = xb;
            for l in 0..self.q {
                e += self.w_nominal[l * n + i] * tau[k * self.q + l];
            }
            e
        };
        let has_upper = c < k1;
        let has_lower = c > 0;
        let u = if has_upper {
            theta[c] - eta(c)
        } else {
            f64::INFINITY
        };
        let v = if has_lower {
            theta[c - 1] - eta(c - 1)
        } else {
            f64::NEG_INFINITY
        };
        let p = self.link.interval(v, u);
        if !(p > 0.0 && p.is_finite()) {
            return None;
        }
        let w = self.weight[i];
        let mut row = Row {
            class: c,
            has_upper,
            has_lower,
            gu: 0.0,
            gv: 0.0,
            a: 0.0,
            b: 0.0,
            m: 0.0,
            log_probability: w * math::ln(p),
        };
        if derivatives {
            let (fu, fv) = (self.link.density(u), self.link.density(v));
            let (du, dv) = (
                self.link.density_derivative(u),
                self.link.density_derivative(v),
            );
            let lu = fu / p;
            let lv = -fv / p;
            row.gu = w * lu;
            row.gv = w * lv;
            row.a = w * (du / p - lu * lu);
            row.b = w * (-dv / p - lv * lv);
            row.m = w * (-lu * lv);
        }
        Some(row)
    }

    /// The gradient of the log-likelihood contribution of a row, added into
    /// `out` with the row's `x` and `w` columns.
    fn add_gradient(&self, i: usize, row: &Row, out: &mut [f64]) {
        let k1 = self.classes - 1;
        let n = self.n();
        let c = row.class;
        if row.has_upper {
            out[c] += row.gu;
        }
        if row.has_lower {
            out[c - 1] += row.gv;
        }
        let both = row.gu + row.gv;
        for j in 0..self.p {
            out[k1 + j] -= both * self.x[j * n + i];
        }
        for l in 0..self.q {
            let wl = self.w_nominal[l * n + i];
            if row.has_upper {
                out[k1 + self.p + c * self.q + l] -= row.gu * wl;
            }
            if row.has_lower {
                out[k1 + self.p + (c - 1) * self.q + l] -= row.gv * wl;
            }
        }
    }

    /// Adds the Hessian of the log-likelihood contribution of a row to the
    /// upper triangle of `h`.
    fn add_hessian(&self, i: usize, row: &Row, h: &mut [f64]) {
        let k1 = self.classes - 1;
        let (p, q, n) = (self.p, self.q, self.n());
        let t = self.dimension();
        let c = row.class;
        let (a, b, m) = (row.a, row.b, row.m);
        let beta = |j: usize| k1 + j;
        let tau = |k: usize, l: usize| k1 + p + k * q + l;
        let xj = |j: usize| self.x[j * n + i];
        let wl = |l: usize| self.w_nominal[l * n + i];
        let (hu, hv) = (row.has_upper, row.has_lower);
        if hu {
            h[c * t + c] += a;
        }
        if hv {
            h[(c - 1) * t + c - 1] += b;
        }
        if hu && hv {
            h[(c - 1) * t + c] += m;
        }
        for j in 0..p {
            if hu {
                h[c * t + beta(j)] -= (a + m) * xj(j);
            }
            if hv {
                h[(c - 1) * t + beta(j)] -= (b + m) * xj(j);
            }
        }
        let coefficient = a + b + 2.0 * m;
        for j in 0..p {
            let cj = coefficient * xj(j);
            for k in j..p {
                h[beta(j) * t + beta(k)] += cj * xj(k);
            }
        }
        for l in 0..q {
            let w = wl(l);
            if hu {
                h[c * t + tau(c, l)] -= a * w;
            }
            if hv {
                h[(c - 1) * t + tau(c - 1, l)] -= b * w;
            }
            if hu && hv {
                h[c * t + tau(c - 1, l)] -= m * w;
                h[(c - 1) * t + tau(c, l)] -= m * w;
            }
            for j in 0..p {
                if hu {
                    h[beta(j) * t + tau(c, l)] += (a + m) * xj(j) * w;
                }
                if hv {
                    h[beta(j) * t + tau(c - 1, l)] += (b + m) * xj(j) * w;
                }
            }
            for l2 in l..q {
                let w2 = wl(l2);
                if hu {
                    h[tau(c, l) * t + tau(c, l2)] += a * w * w2;
                }
                if hv {
                    h[tau(c - 1, l) * t + tau(c - 1, l2)] += b * w * w2;
                }
            }
            if hu && hv {
                for l2 in 0..q {
                    h[tau(c - 1, l) * t + tau(c, l2)] += m * w * wl(l2);
                }
            }
        }
    }

    /// The log-likelihood at `theta`, `None` when a probability is not
    /// positive.
    fn log_likelihood(&self, theta: &[f64]) -> Option<f64> {
        let n = self.n();
        let blocks = n.div_ceil(ROWS);
        let parts: Vec<Option<f64>> = (0..blocks)
            .into_par_iter()
            .map(|b| {
                let mut sum = 0.0;
                for i in b * ROWS..((b + 1) * ROWS).min(n) {
                    if self.weight[i] > 0.0 {
                        sum += self.row(i, theta, false)?.log_probability;
                    }
                }
                Some(sum)
            })
            .collect();
        let mut total = 0.0;
        for part in parts {
            total += part?;
        }
        Some(total)
    }

    /// The gradient and the information matrix, `-H`, with the upper triangle
    /// mirrored.
    fn information(&self, theta: &[f64]) -> Option<(Vec<f64>, Vec<f64>)> {
        let n = self.n();
        let t = self.dimension();
        let blocks = n.div_ceil(ROWS);
        let parts: Vec<Option<(Vec<f64>, Vec<f64>)>> = (0..blocks)
            .into_par_iter()
            .map(|b| {
                let mut gradient = vec![0.0; t];
                let mut hessian = vec![0.0; t * t];
                for i in b * ROWS..((b + 1) * ROWS).min(n) {
                    if self.weight[i] > 0.0 {
                        let row = self.row(i, theta, true)?;
                        self.add_gradient(i, &row, &mut gradient);
                        self.add_hessian(i, &row, &mut hessian);
                    }
                }
                Some((gradient, hessian))
            })
            .collect();
        let mut gradient = vec![0.0; t];
        let mut hessian = vec![0.0; t * t];
        for part in parts {
            let (g, h) = part?;
            for (a, v) in gradient.iter_mut().zip(&g) {
                *a += v;
            }
            for (a, v) in hessian.iter_mut().zip(&h) {
                *a += v;
            }
        }
        for a in 0..t {
            for b in 0..a {
                hessian[a * t + b] = hessian[b * t + a];
            }
        }
        for v in &mut hessian {
            *v = -*v;
        }
        Some((gradient, hessian))
    }
}

/// What a fit keeps of the binding of a table: the labels of the
/// categories, the names of the category-specific columns and the rows
/// kept.
pub(crate) struct Binding<'k, 't> {
    labels: Vec<String>,
    nominal_names: Option<Vec<String>>,
    kept: &'k bind::Kept<'t>,
}

/// The inverse of a symmetric positive definite matrix.
fn inverse_of(information: &[f64], t: usize) -> Result<Mat<f64>, Error> {
    let a = Mat::from_fn(t, t, |i, j| information[i * t + j]);
    epistat_linalg::inverse(a.as_ref(), &[Attempt::plain(Method::Cholesky)])
        .map(|solution| solution.x)
        .map_err(|_| Error::Singular)
}

impl Ordinal {
    /// Fits the model to `data`: the categories read from the outcome
    /// column, the prior weights, offset and clusters from theirs, and the
    /// designs of the terms and the category-specific terms, built without a
    /// column of ones. The thresholds are named by the category labels,
    /// `1|2`, `2|3`, as `polr` names them.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] with the fit when it did not converge or an
    /// observed category is separated and the policy does not accept it;
    /// [`FitError::Failed`] with [`Error::Input`] for an outcome role that
    /// is not set, a column that is missing, of the wrong kind (text for the
    /// outcome) or null; [`Error::Unsupported`] for frequency or sampling
    /// weights; [`Error::Design`] when a design cannot be built, such as for
    /// a constant column; and the errors of [`fit_data`](Self::fit_data).
    pub fn fit(&self, data: &Table<'_>) -> Result<OrdinalFit, FitError<OrdinalFit, Error>> {
        self.fit_counted(data, None)
    }

    fn fit_counted(
        &self,
        data: &Table<'_>,
        counts: Option<&[u32]>,
    ) -> Result<OrdinalFit, FitError<OrdinalFit, Error>> {
        self.bound(data, counts, |view, bound| {
            bind::finish(self.fit_data(view), |mut fit| {
                fit.labels = Some(bound.labels);
                fit.nominal_names = bound.nominal_names;
                bound.kept.record(&mut fit.diagnostics);
                Ok(fit)
            })
        })
    }

    /// `call` on the view of `data` bound under the specification's roles
    /// and terms, with row `i` counted `counts[i]` times when given, and
    /// what the fit keeps of the binding.
    pub(crate) fn bound<T, E: From<Error>>(
        &self,
        data: &Table<'_>,
        counts: Option<&[u32]>,
        call: impl FnOnce(&OrdinalData<'_>, Binding<'_, '_>) -> Result<T, E>,
    ) -> Result<T, E> {
        let name = self
            .outcome
            .as_deref()
            .ok_or(Error::from(InputError::RoleNotSet { role: "outcome" }))?;
        let roles = Roles {
            outcome: Some(name),
            weights: self.weights.as_ref(),
            offset: self.offset.as_deref(),
            exposure: None,
            cluster: None,
            cluster_order: self.cluster_order,
            terms: &self.terms,
            intercept: Intercept::Absorbed,
        };
        let mut columns = roles.columns();
        columns.extend(self.nominal_terms.columns());
        columns.extend(self.cluster.as_deref());
        let kept = bind::Kept::rows(data, &columns, self.missing, counts)?;
        let (data, counts) = (kept.table(data), kept.counts(counts));
        let role = Role::new("outcome", name);
        let column = role.column(data).map_err(Error::from)?;
        if let Column::Text(_) = column {
            return Err(Error::from(InputError::ColumnKind {
                role: "outcome",
                name: name.to_owned(),
                found: column.kind(),
                expected: "integers or a factor, whose order is the order of the categories",
            })
            .into());
        }
        let categories = role.code(data, CodeOrder::Natural).map_err(Error::from)?;
        let bound = bind::covariates(&roles, data, counts)?;
        let nominal = (!self.nominal_terms.is_empty())
            .then(|| Design::build(&self.nominal_terms, data, Intercept::Absorbed))
            .transpose()
            .map_err(Error::Design)?;
        let clusters = self
            .cluster
            .as_deref()
            .map(|cluster| Role::new("cluster", cluster).code(data, self.cluster_order))
            .transpose()
            .map_err(Error::from)?;
        // Resample counts multiply prior weights and give the same
        // likelihood, so they enter as prior weights.
        let kind = match (counts, self.weights.as_ref()) {
            (Some(_), None) => WeightKind::Prior,
            _ => bound.weight_kind,
        };
        let names = bound.names();
        let mut builder =
            OrdinalData::builder(bound.design.x(), categories.codes().values()).names(&names);
        if let Some(weights) = bound.weights() {
            builder = builder.weights(CaseWeights::of_kind(weights, kind).map_err(Error::from)?);
        }
        if let Some(offset) = &bound.offset {
            builder = builder.offset(offset.values());
        }
        if let Some(nominal) = &nominal {
            builder = builder.nominal(nominal.x());
        }
        if let Some(clusters) = &clusters {
            builder = builder.cluster(clusters.codes().values());
        }
        let labels: Vec<String> = (0..categories.n_codes())
            .map(|code| {
                u32::try_from(code)
                    .ok()
                    .and_then(|code| categories.label(code))
                    .map_or_else(String::new, |label| label.to_string())
            })
            .collect();
        let view = builder.build()?;
        call(
            &view,
            Binding {
                labels,
                nominal_names: nominal.as_ref().map(|design| design.names().to_vec()),
                kept: &kept,
            },
        )
    }

    /// Fits the cumulative link model of the categories of `data` (numbered
    /// `0..K`) on the columns of its design, which must not hold an
    /// intercept, the engine of [`fit`](Self::fit); the specification's
    /// roles and terms are not read. With category-specific columns in the
    /// data it is the partial proportional odds model, in which those
    /// columns have a coefficient for each threshold. Case weights are 1
    /// when the data have none, the offset is added to the linear
    /// predictor, and clusters, if given, sum the scores of the robust
    /// covariance.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] with the fit when it did not converge or an
    /// observed category is separated and the policy does not accept it.
    /// [`FitError::Failed`] with [`Error::Input`] for a tolerance that is
    /// not positive and finite, [`Error::Invalid`] for fewer than two
    /// categories, [`Error::EmptyClass`] for a category without a row of
    /// positive weight, [`Error::Intercept`] for a constant column,
    /// [`Error::Aliased`] for a category-specific column that is a
    /// combination of the other columns, and [`Error::Singular`] when the
    /// information is singular, as separation can make it.
    pub fn fit_data(
        &self,
        data: &OrdinalData<'_>,
    ) -> Result<OrdinalFit, FitError<OrdinalFit, Error>> {
        let mut fit = self.fit_unchecked(data)?;
        fit.level = self.level;
        if !fit.converged && fit.fitted_at_boundary {
            fit.diagnostics = core::mem::take(&mut fit.diagnostics).with_separation(Vec::new());
        }
        fit.settle(self.policy)
    }

    /// The fit of [`fit_data`](Self::fit_data) before the policy is applied.
    fn fit_unchecked(&self, data: &OrdinalData<'_>) -> Result<OrdinalFit, Error> {
        let (x, nominal, y) = (data.x(), data.nominal(), data.y());
        let (weights, offset, cluster) = (data.weights(), data.offset(), data.clusters());
        let n = x.nrows();
        let ones = vec![1.0; n];
        let zeros = vec![0.0; n];
        let w = weights.unwrap_or(&ones);
        let o = offset.unwrap_or(&zeros);
        crate::error::tolerance("tolerance", self.tolerance)?;
        let classes = y.iter().copied().max().map_or(0, |m| m as usize + 1);
        if classes < 2 {
            return Err(Error::Invalid("the outcome has fewer than two categories"));
        }
        let mut totals = vec![0.0; classes];
        for (&c, &wi) in y.iter().zip(w) {
            totals[c as usize] += wi;
        }
        if let Some(class) = totals.iter().position(|&t| t <= 0.0) {
            return Err(Error::EmptyClass { class });
        }
        let constant = |m: MatRef<'_, f64>, j: usize| {
            let first = (0..n).find(|&i| w[i] > 0.0);
            first.is_some_and(|f| {
                m[(f, j)] != 0.0 && (0..n).all(|i| w[i] == 0.0 || m[(i, j)] == m[(f, j)])
            })
        };
        for j in 0..x.ncols() {
            if constant(x, j) {
                return Err(Error::Intercept { column: j });
            }
        }
        if let Some(m) = nominal {
            for j in 0..m.ncols() {
                if constant(m, j) {
                    return Err(Error::Intercept { column: j });
                }
            }
        }

        // Aliased columns, with the constant counted.
        let p_in = x.ncols();
        let q = nominal.map_or(0, |m| m.ncols());
        let joint = Mat::from_fn(n, 1 + p_in + q, |i, j| match j {
            0 => 1.0,
            j if j <= p_in => x[(i, j - 1)],
            j => nominal.map_or(0.0, |m| m[(i, j - 1 - p_in)]),
        });
        let keep = independent_columns(joint.as_ref(), w, None, 1e-8).map_err(Error::Design)?;
        if let Some(l) = keep[1 + p_in..].iter().position(|&k| !k) {
            return Err(Error::Aliased { column: p_in + l });
        }
        let kept: Vec<usize> = (0..p_in).filter(|&j| keep[1 + j]).collect();
        let p = kept.len();
        let mut xs = Vec::with_capacity(n * p);
        for &j in &kept {
            xs.extend((0..n).map(|i| x[(i, j)]));
        }
        let mut ws = Vec::with_capacity(n * q);
        if let Some(m) = nominal {
            for l in 0..q {
                ws.extend((0..n).map(|i| m[(i, l)]));
            }
        }
        let spec = Spec {
            link: self.link,
            classes,
            x: xs,
            p,
            w_nominal: ws,
            q,
            y,
            weight: w,
            offset: o,
        };
        let k1 = classes - 1;

        // Proportional odds first, then the partial model from it.
        let base = Spec {
            link: self.link,
            classes,
            x: spec.x.clone(),
            p,
            w_nominal: Vec::new(),
            q: 0,
            y,
            weight: w,
            offset: o,
        };
        let total = lanes::sum(&totals);
        let mut theta = vec![0.0; k1 + p];
        let mut cumulative = 0.0;
        for k in 0..k1 {
            cumulative += totals[k];
            theta[k] = self.link.quantile(cumulative / total);
            if !theta[k].is_finite() {
                return Err(Error::Undefined("the starting thresholds"));
            }
        }
        let first = self.newton(&base, theta)?;
        let (theta, iterations, converged) = if q == 0 {
            first
        } else {
            let mut start = first.0;
            start.extend(std::iter::repeat_n(0.0, k1 * q));
            self.newton(&spec, start)?
        };

        let log_likelihood = spec.log_likelihood(&theta).ok_or(Error::Singular)?;
        let (_, information) = spec.information(&theta).ok_or(Error::Singular)?;
        let t = spec.dimension();
        let inverse = inverse_of(&information, t)?;
        let robust = match cluster {
            None => None,
            Some(labels) => {
                let clusters = Clusters::from_labels_first_seen(labels)?;
                let mut scores = Mat::<f64>::zeros(n, t);
                let mut row_score = vec![0.0; t];
                for i in 0..n {
                    if w[i] > 0.0 {
                        row_score.fill(0.0);
                        let row = spec.row(i, &theta, true).ok_or(Error::Singular)?;
                        spec.add_gradient(i, &row, &mut row_score);
                        for (j, v) in row_score.iter().enumerate() {
                            scores[(i, j)] = *v;
                        }
                    }
                }
                let m = meat(scores.as_ref(), |_| 1.0, Some(&clusters))?;
                Some(sandwich_with_inverse(inverse.as_ref(), m.as_ref()))
            }
        };

        // Expand to the layout with every input column.
        let full = k1 + p_in + k1 * q;
        let position: Vec<Option<usize>> = (0..full)
            .map(|index| {
                if index < k1 {
                    Some(index)
                } else if index < k1 + p_in {
                    kept.iter().position(|&j| j == index - k1).map(|r| k1 + r)
                } else {
                    Some(k1 + p + (index - k1 - p_in))
                }
            })
            .collect();
        let expand = |m: &Mat<f64>| -> Result<Covariance, Error> {
            let mut out = vec![None; full * full];
            for a in 0..full {
                for b in 0..full {
                    if let (Some(i), Some(j)) = (position[a], position[b]) {
                        out[a * full + b] = Some(m[(i, j)]);
                    }
                }
            }
            covariance(full, out)
        };
        let mut coefficients = vec![None; p_in];
        for (r, &j) in kept.iter().enumerate() {
            coefficients[j] = Some(theta[k1 + r]);
        }
        let null = lanes::sum_map(&totals, |c| c * math::ln(c / total));
        let mut violations = 0;
        if q > 0 {
            violations = count_violations(&spec, &theta);
        }
        Ok(OrdinalFit {
            link: self.link,
            classes,
            thresholds: theta[..k1].to_vec(),
            coefficients,
            nominal: theta[k1 + p..].to_vec(),
            covariance: expand(&inverse)?,
            robust_covariance: robust.as_ref().map(expand).transpose()?,
            log_likelihood,
            null_log_likelihood: null,
            iterations,
            converged,
            fitted_at_boundary: boundary(&spec, &theta),
            ordering_violations: violations,
            names: crate::tidy::names_of(data.names(), p_in),
            nominal_names: None,
            labels: None,
            n_rows: data.x().nrows(),
            diagnostics: crate::fitted::iterative(converged, iterations)
                .with_fitted_at_boundary(rows_at_boundary(&spec, &theta)),
            level: Level::P95,
        })
    }

    /// Newton's method with step halving from `theta`, returning the
    /// parameters, the iterations and whether it converged.
    fn newton(
        &self,
        spec: &Spec<'_>,
        mut theta: Vec<f64>,
    ) -> Result<(Vec<f64>, usize, bool), Error> {
        let t = spec.dimension();
        let mut loglik = spec
            .log_likelihood(&theta)
            .ok_or(Error::Undefined("the starting thresholds"))?;
        let mut converged = false;
        let mut iterations = 0;
        for iteration in 1..=self.max_iterations {
            iterations = iteration;
            let (gradient, information) = spec.information(&theta).ok_or(Error::Singular)?;
            let a = Mat::from_fn(t, t, |i, j| information[i * t + j]);
            let factor = Factor::new(a.as_ref(), &[Attempt::plain(Method::Cholesky)])
                .map_err(|_| Error::Singular)?;
            let rhs = Mat::from_fn(t, 1, |i, _| gradient[i]);
            let step = factor.solve(rhs.as_ref())?;
            let mut scale = 1.0;
            let mut accepted = None;
            for _ in 0..30 {
                let trial: Vec<f64> = (0..t).map(|i| theta[i] + scale * step[(i, 0)]).collect();
                if let Some(l) = spec.log_likelihood(&trial)
                    && l >= loglik
                {
                    accepted = Some((trial, l));
                    break;
                }
                scale /= 2.0;
            }
            let largest_beta = theta.iter().map(|b| b.abs()).fold(0.0_f64, f64::max);
            let Some((trial, l)) = accepted else {
                let largest_step = (0..t).map(|i| step[(i, 0)].abs()).fold(0.0_f64, f64::max);
                converged = largest_step <= f64::EPSILON.sqrt() * (1.0 + largest_beta);
                break;
            };
            let largest_step = (0..t)
                .map(|i| (trial[i] - theta[i]).abs())
                .fold(0.0_f64, f64::max);
            let largest = trial.iter().map(|b| b.abs()).fold(0.0_f64, f64::max);
            theta = trial;
            loglik = l;
            if largest_step <= self.tolerance * (1.0 + largest) {
                converged = true;
                break;
            }
        }
        Ok((theta, iterations, converged))
    }
}

/// Whether an observed category has a probability within ten machine epsilons
/// of 0 or 1.
fn boundary(spec: &Spec<'_>, theta: &[f64]) -> bool {
    (0..spec.n()).any(|i| row_at_boundary(spec, theta, i))
}

/// The rows whose observed category has a probability within ten machine
/// epsilons of 0 or 1.
fn rows_at_boundary(spec: &Spec<'_>, theta: &[f64]) -> usize {
    (0..spec.n())
        .filter(|&i| row_at_boundary(spec, theta, i))
        .count()
}

/// Whether row `i` is of positive weight and its observed category has a
/// probability within ten machine epsilons of 0 or 1.
fn row_at_boundary(spec: &Spec<'_>, theta: &[f64], i: usize) -> bool {
    spec.weight[i] > 0.0
        && match spec.row(i, theta, false) {
            None => true,
            Some(row) => {
                let p = math::exp(row.log_probability / spec.weight[i]);
                !(p > 10.0 * f64::EPSILON && p < 1.0 - 10.0 * f64::EPSILON)
            }
        }
}

impl Estimator for Ordinal {
    type Fit = OrdinalFit;
    type Error = Error;

    fn fit(&self, data: &Table<'_>) -> Result<OrdinalFit, FitError<OrdinalFit, Error>> {
        Self::fit(self, data)
    }

    fn fit_resampled(
        &self,
        data: &Table<'_>,
        counts: &[u32],
    ) -> Result<OrdinalFit, FitError<OrdinalFit, Error>> {
        self.fit_counted(data, Some(counts))
    }
}

/// The rows at which some category has a negative probability.
fn count_violations(spec: &Spec<'_>, theta: &[f64]) -> usize {
    let k1 = spec.classes - 1;
    let n = spec.n();
    let mut count = 0;
    for i in 0..n {
        let mut xb = spec.offset[i];
        for j in 0..spec.p {
            xb += spec.x[j * n + i] * theta[k1 + j];
        }
        let eta = |k: usize| {
            let mut e = xb;
            for l in 0..spec.q {
                e += spec.w_nominal[l * n + i] * theta[k1 + spec.p + k * spec.q + l];
            }
            e
        };
        let bad = (0..spec.classes).any(|c| {
            let u = if c < k1 {
                theta[c] - eta(c)
            } else {
                f64::INFINITY
            };
            let v = if c > 0 {
                theta[c - 1] - eta(c - 1)
            } else {
                f64::NEG_INFINITY
            };
            spec.link.interval(v, u) < 0.0
        });
        count += usize::from(bad);
    }
    count
}

epistat_core::spec! {
    /// The Brant test of the proportional odds assumption of an ordinal
    /// logistic model, as `brant::brant` of a `MASS::polr` fit: one binary
    /// logistic model of $y \gt k$ for each threshold $k$, and the Wald test
    /// that each covariate has the same slope in all of them.
    #[derive(Clone, Debug, PartialEq)]
    pub struct Brant {
        optional {
            /// The covariates, built into the design without a column of
            /// ones.
            terms / get_terms: Terms as into = Terms::new(), r "formula";
            /// What a null in a column a role or term reads does.
            missing / get_missing: Missing = Missing::Error, r "na.action";
        }
        maybe {
            /// The column of the categories, at least three: integers,
            /// ordered by value, or a factor, ordered by its levels.
            outcome / get_outcome: String as into, r "formula";
            /// The column of the prior weights.
            weights / get_weights: Weights as into, r "weights";
        }
    }
}

impl Default for Brant {
    fn default() -> Self {
        Self::new()
    }
}

impl Brant {
    /// The test of the categories of the outcome column of `data` on the
    /// design of the terms.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for an outcome role that is not set or a column that
    /// is missing, of the wrong kind or null; [`Error::Unsupported`] for
    /// frequency or sampling weights; [`Error::Design`] when the design
    /// cannot be built; and the errors of
    /// [`engine::brant`](crate::engine::brant).
    pub fn test(&self, data: &Table<'_>) -> Result<BrantTest, Error> {
        let mut model = Ordinal::new(OrdinalLink::Logit)
            .terms(self.terms.clone())
            .missing(self.missing);
        if let Some(outcome) = &self.outcome {
            model = model.outcome(outcome.as_str());
        }
        if let Some(weights) = &self.weights {
            model = model.weights(weights.clone());
        }
        model.bound(data, None, |view, _| brant(view))
    }
}

/// The result of [`Brant::test`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct BrantTest {
    names: Vec<String>,
    coefficients: Vec<f64>,
    omnibus: Test,
    per_covariate: Vec<Test>,
}

impl BrantTest {
    /// The names of the covariates, in the order of
    /// [`per_covariate`](Self::per_covariate).
    #[must_use]
    pub fn names(&self) -> &[String] {
        &self.names
    }

    /// The slopes of the binary logistic models of $y \gt k$, row-major
    /// $K - 1$ by $p$.
    #[must_use]
    pub fn estimates(&self) -> &[f64] {
        &self.coefficients
    }

    /// The Wald test that every covariate has the same slope in all models,
    /// with $p (K - 2)$ degrees of freedom.
    #[must_use]
    pub const fn omnibus(&self) -> &Test {
        &self.omnibus
    }

    /// The Wald test of each covariate, with $K - 2$ degrees of freedom.
    #[must_use]
    pub fn per_covariate(&self) -> &[Test] {
        &self.per_covariate
    }
}

impl AsRef<Test> for BrantTest {
    /// The omnibus test.
    fn as_ref(&self) -> &Test {
        &self.omnibus
    }
}

impl core::fmt::Display for BrantTest {
    /// The omnibus test, then one line per covariate, as `brant::brant`
    /// prints them.
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let width = self.names.iter().map(String::len).max().unwrap_or(0).max(7);
        write!(f, "{:<width$}  {}", "Omnibus", self.omnibus)?;
        for (name, test) in self.names.iter().zip(&self.per_covariate) {
            write!(f, "\n{name:<width$}  {test}")?;
        }
        Ok(())
    }
}

/// The Brant test of [`Brant`] on the view of the data; see
/// [`engine::brant`](crate::engine::brant).
pub(crate) fn brant(data: &OrdinalData<'_>) -> Result<BrantTest, Error> {
    if data.nominal().is_some() || data.offset().is_some() || data.clusters().is_some() {
        return Err(Error::Unsupported {
            what: "the Brant test with category-specific columns, an offset or clusters",
        });
    }
    let (x, y, weights) = (data.x(), data.y(), data.weights());
    let (n, p) = (x.nrows(), x.ncols());
    let ones = vec![1.0; n];
    let w = weights.unwrap_or(&ones);
    let classes = y.iter().copied().max().map_or(0, |m| m as usize + 1);
    if classes < 3 {
        return Err(Error::Invalid("the Brant test needs three categories"));
    }
    let k1 = classes - 1;
    let z = Mat::from_fn(n, p + 1, |i, j| if j == 0 { 1.0 } else { x[(i, j - 1)] });
    let model = Glm::new(Family::Binomial, Link::Logit)
        .tolerance(1e-12)
        .max_iterations(100_usize);
    let mut pis = Vec::with_capacity(k1);
    let mut slopes = vec![0.0; k1 * p];
    let mut inverses = Vec::with_capacity(k1);
    for k in 0..k1 {
        let response: Vec<f64> = y
            .iter()
            .map(|&c| f64::from(u8::from(c as usize > k)))
            .collect();
        let fit = model.fit_inner(&GlmData::from_parts(
            z.as_ref(),
            &response,
            Some(w),
            None,
            None,
        )?)?;
        for j in 0..=p {
            let b = fit.coefficients[j].ok_or(Error::Singular)?;
            if j > 0 {
                slopes[k * p + j - 1] = b;
            }
        }
        let weight_k: Vec<f64> = (0..n)
            .map(|i| w[i] * fit.fitted[i] * (1.0 - fit.fitted[i]))
            .collect();
        let info = weighted_gram(z.as_ref(), &weight_k).map_err(Error::Design)?;
        let factor = Factor::new(info.as_ref(), &[Attempt::plain(Method::Cholesky)])
            .map_err(|_| Error::Singular)?;
        inverses.push(factor.solve(Mat::<f64>::identity(p + 1, p + 1).as_ref())?);
        pis.push(fit.fitted);
    }
    // The covariance of the stacked slopes.
    let size = k1 * p;
    let mut stacked = Mat::<f64>::zeros(size, size);
    for j in 0..k1 {
        for k in j..k1 {
            let pair: Vec<f64> = (0..n)
                .map(|i| w[i] * pis[k][i] * (1.0 - pis[j][i]))
                .collect();
            let middle = weighted_gram(z.as_ref(), &pair).map_err(Error::Design)?;
            let left = Mat::from_fn(p + 1, p + 1, |a, b| {
                lanes::sum_indexed(p + 1, |c| inverses[j][(a, c)] * middle[(c, b)])
            });
            for a in 1..=p {
                for b in 1..=p {
                    let v = lanes::sum_indexed(p + 1, |c| left[(a, c)] * inverses[k][(c, b)]);
                    stacked[(j * p + a - 1, k * p + b - 1)] = v;
                    stacked[(k * p + b - 1, j * p + a - 1)] = v;
                }
            }
        }
    }
    // The differences b_k - b_{k+1}, for the covariates in `which`.
    let test = |which: &[usize]| -> Result<Test, Error> {
        let rows: Vec<(usize, usize)> = which
            .iter()
            .flat_map(|&j| (0..k1 - 1).map(move |k| (j, k)))
            .collect();
        let m = rows.len();
        let estimates: Vec<f64> = rows
            .iter()
            .map(|&(j, k)| slopes[k * p + j] - slopes[(k + 1) * p + j])
            .collect();
        let at = |r: usize, c: usize| -> f64 {
            let ((j1, k1_), (j2, k2)) = (rows[r], rows[c]);
            stacked[(k1_ * p + j1, k2 * p + j2)]
                - stacked[(k1_ * p + j1, (k2 + 1) * p + j2)]
                - stacked[((k1_ + 1) * p + j1, k2 * p + j2)]
                + stacked[((k1_ + 1) * p + j1, (k2 + 1) * p + j2)]
        };
        let covariance = Mat::from_fn(m, m, at);
        Ok(wald::test(&estimates, covariance.as_ref())?)
    };
    let all: Vec<usize> = (0..p).collect();
    let omnibus = test(&all)?;
    let per_covariate = (0..p).map(|j| test(&[j])).collect::<Result<Vec<_>, _>>()?;
    Ok(BrantTest {
        names: crate::tidy::names_of(data.names(), p),
        coefficients: slopes,
        omnibus,
        per_covariate,
    })
}
