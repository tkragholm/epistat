//! Generalised linear mixed models with a random intercept for one grouping
//! factor, as `lme4::glmer` fits them with `nAGQ = 1` (the Laplace
//! approximation) and `nAGQ > 1` (adaptive Gauss-Hermite quadrature).
//!
//! The model for row $j$ of cluster $i$ is
//!
//! $$
//! g\bigl(\mathbb{E} \lbrack y_{ij} \mid u_i \rbrack\bigr) = \eta_{ij}
//! = x_{ij}^\top \beta + o_{ij} + \theta u_i, \qquad u_i \sim N(0, 1)
//! $$
//!
//! for the binomial family with the logit link ($y$ a proportion and the
//! prior weight its number of trials) and the Poisson family with the log
//! link. $\theta$ is the standard deviation of the random intercept
//! $b_i = \theta u_i$. The estimands are the fixed effects $\beta$, log odds
//! ratios or log rate ratios conditional on the cluster, and $\theta$.
//!
//! # Likelihood
//!
//! Cluster $i$ contributes
//! $L_i = \int \prod_j f(y_{ij} \mid \eta_{ij}) \thinspace \phi(u) \thinspace du$. With
//! $h_i(u) = \sum_j w_{ij} \bigl(y_{ij} \eta_{ij} - b(\eta_{ij})\bigr) - u^2/2$,
//! $b$ the cumulant function ($\log(1 + e^\eta)$ or $e^\eta$), the
//! conditional mode $\hat u_i$ maximises $h_i$, and
//! $a_i = -h_i^{\prime\prime}(\hat u_i) = 1 + \theta^2 \sum_j w_{ij} b^{\prime\prime}(\eta_{ij})$
//! is its curvature. Adaptive Gauss-Hermite quadrature with the nodes $z_k$
//! and weights $w_k$ of [`gauss_hermite`] for the standard normal density
//! (Liu and Pierce \[4\]) places the nodes at $u_{ik} = \hat u_i + s_i z_k$,
//! $s_i = a_i^{-1/2}$:
//!
//! $$
//! \log L_i \approx c_i + \log s_i + \log \sum_k w_k \exp\bigl(z_k^2/2 + h_i(u_{ik})\bigr)
//! $$
//!
//! with the constant $c_i$ the log binomial coefficients or
//! $-\sum_j w_{ij} \log y_{ij}!$. One node, $z = 0$, is the Laplace
//! approximation $c_i + h_i(\hat u_i) - \log(a_i)/2$. These are `lme4`'s
//! formulas: its Laplace deviance is $-2 \sum_i \log L_i$, and its deviance
//! for `nAGQ > 1` leaves out $\sum_i c_i$, as does the `logLik` it reports
//! then. [`GlmmFit::log_likelihood`] always includes it, so values for
//! different numbers of nodes can be compared.
//!
//! # Algorithm
//!
//! The mode of each cluster comes from Newton's method on $u$, from the mode
//! at the last evaluation, with the step halved until $h_i$ does not
//! decrease. $h_i$ is strictly concave, because $b^{\prime\prime} > 0$ and
//! the prior adds $-u^2/2$, so the mode exists and is unique even when all
//! outcomes of a cluster are equal. Newton stops after a step below
//! $10^{-11} (1 + \lvert u \rvert)$, which leaves the mode exact to rounding
//! since the convergence is quadratic.
//!
//! The gradient of $\log L_i$ with respect to $\psi = (\theta, \beta)$ is
//! closed form. The nodes move with $\psi$ through $\hat u_i$ and $s_i$, so
//! with $\pi_k$ the normalised terms of the sum,
//!
//! $$
//! \begin{aligned}
//! \frac{d \log L_i}{d \psi} &= s_i^{-1} \frac{d s_i}{d \psi} +
//! \sum_k \pi_k \Bigl\lbrack \frac{\partial h_i}{\partial \psi}(u_{ik}) +
//! h_i^{\prime}(u_{ik}) \Bigl(\frac{d \hat u_i}{d \psi} + z_k \frac{d s_i}{d \psi}\Bigr) \Bigr\rbrack, \cr
//! \frac{d \hat u_i}{d \psi} &= \frac{\partial h_i^{\prime}}{\partial \psi}(\hat u_i) \Big/ a_i
//! \qquad \text{(implicit function)}, \cr
//! \frac{d s_i}{d \psi} &= -\frac{s_i}{2 a_i} \frac{d a_i}{d \psi}, \cr
//! \frac{d a_i}{d \beta} &= \theta^2 \sum_j w_{ij} b^{\prime\prime\prime}(\eta_{ij})
//! \Bigl(x_{ij} + \theta \frac{d \hat u_i}{d \beta}\Bigr), \cr
//! \frac{d a_i}{d \theta} &= 2 \theta \sum_j w_{ij} b^{\prime\prime}(\eta_{ij}) +
//! \theta^2 \sum_j w_{ij} b^{\prime\prime\prime}(\eta_{ij})
//! \Bigl(\hat u_i + \theta \frac{d \hat u_i}{d \theta}\Bigr),
//! \end{aligned}
//! $$
//!
//! at $\eta$ of the mode, with $b^{\prime\prime\prime} = b^{\prime\prime}(1 - 2\mu)$
//! for the logit and $\mu$ for the log link. The $\beta$ part is
//! $X^\top c$ for a coefficient $c_{ij}$ per row, one pass over the design.
//! The criterion $-2 \sum_i \log L_i / n$, for $n$ rows and without the
//! constants $c_i$, is minimised over $(\theta, \beta)$ by BFGS
//! (`epistat-optim`), from the fit without random effects (`epistat-glm`)
//! and $\theta = 1$, `lme4`'s start, with the inverse Hessian started at
//! $n/2$ times the covariance of that fit for $\beta$ and at 1 for
//! $\theta$. A search that stops without meeting its gradient tolerance is
//! restarted from where it stopped, at most three times. The likelihood is
//! even in $\theta$, so the optimisation runs over all real $\theta$ and the
//! estimate is $\lvert \theta \rvert$; an estimate below $10^{-4}$, `lme4`'s
//! tolerance for a singular fit, is replaced by the fit at $\theta = 0$ (the
//! model without random effects) when its $D = -2 \sum_i \log L_i$, without
//! the constants, is not above that of the first fit by more than
//! $10^{-10} \max(1, \lvert D \rvert)$. Newton steps with the Hessian below
//! follow, until the step is below [`Glmm::tolerance`] times
//! $\max(1, \lVert (\theta, \beta) \rVert)$; that last step is not taken,
//! and the fit has converged. A Newton step is taken only when it lowers the
//! norm of the gradient.
//!
//! The covariance of $(\hat\theta, \hat\beta)$ is $2 H^{-1}$ with $H$ the
//! Hessian of $-2 \sum_i \log L_i$, taken by central differences of the
//! closed-form gradient with steps $10^{-5} \max(1, \lvert \psi_j \rvert)$,
//! which balance the truncation error, of the order of the step squared,
//! against the rounding of the gradient divided by the step, and made
//! symmetric by averaging. `lme4`'s `vcov` uses the same Hessian, from
//! differences of the deviance itself. At $\theta = 0$ the Hessian is over
//! $\beta$ alone and $\theta$ has no standard error.
//!
//! The conditional modes are $b_i = \theta \hat u_i$ and their conditional
//! variances $\theta^2 / a_i$ (`ranef(condVar = TRUE)`). For the logit link
//! the latent-scale intraclass correlation is $\theta^2 / (\theta^2 + \pi^2/3)$.
//!
//! The fit is checked against `lme4` 2.0.6 at fixed parameters (deviance,
//! modes, conditional variances and the Hessian), at the optimum, and, for
//! more than one node, against the marginal likelihood integrated by R's
//! `integrate()`.
//!
//! # Hazards
//!
//! The Laplace approximation is poor for binary outcomes in small clusters,
//! such as sibling pairs, and the quadrature then needs more nodes. Comparing
//! [`Glmm::evaluate_data`] at the estimate for several numbers of nodes shows how
//! much the approximation moves the likelihood.
//!
//! # Scope
//!
//! A random intercept for one grouping factor, with the canonical links of the
//! binomial and Poisson families. Random slopes, other links and families,
//! and several grouping factors are not fitted: `lme4` allows `nAGQ > 1` only
//! for a single scalar random effect, and the others need its sparse
//! formulation.
//!
//! # Cost
//!
//! $O\bigl(n (k + c)\bigr)$ exponentials per evaluation, with $k$ nodes and $c$
//! Newton steps per cluster, and $O(n p)$ for $X \beta$ and $X^\top c$. Memory
//! $O(n + G)$ besides the design.
//!
//! # Determinism
//!
//! Clusters are processed in blocks of 512 clusters, each block in order, and
//! the blocks summed in order, so results do not depend on the number of
//! threads. The block size is fixed and part of the bits of a fit.
//!
//! # References
//!
//! 1. Pinheiro JC, Bates DM. Mixed-Effects Models in S and S-PLUS. New York:
//!    Springer; 2000.
//! 2. Bates D, Mächler M, Bolker B, Walker S. Fitting linear mixed-effects
//!    models using lme4. J Stat Softw. 2015;67(1):1-48.
//! 3. Breslow NE, Clayton DG. Approximate inference in generalized linear
//!    mixed models. J Am Stat Assoc. 1993;88(421):9-25.
//! 4. Liu Q, Pierce DA. A note on Gauss-Hermite quadrature. Biometrika.
//!    1994;81(3):624-9.

use epistat_core::role::Weights;
use epistat_core::{
    CaseWeights, Covariance, Diagnostics, EffectScale, FitError, FitPolicy, Label, Labels, Level,
    Missing, Table, check,
};
use epistat_glm::engine::GlmData;
use epistat_glm::{Family, Glm, Link};
use epistat_kernels::math;
use epistat_linalg::cholesky::{Pivot, cholesky_lower_in_place};
use epistat_linalg::design::{Coding, Intercept, Terms};
use epistat_linalg::small::{cholesky_inverse, cholesky_solve};
use epistat_linalg::{Mat, MatRef, matvec_into, xtv};
use epistat_optim::bfgs::Bfgs;
use epistat_stats::dist::gamma::ln_gamma;
use rayon::prelude::*;

use crate::Error;
use crate::bind::{self, Roles};
use crate::data::MixedData;
use crate::error::{ORIGIN, iterations, tolerance};
use crate::groups::Groups;
use crate::lmm::{BLOCK, check_size, covariance, position};
use crate::quadrature::gauss_hermite;

/// `lme4`'s tolerance below which $\theta$ counts as zero.
const SINGULAR: f64 = 1e-4;

epistat_core::spec! {
    /// A generalised linear mixed model with a random intercept for one
    /// grouping factor, `glmer(y ~ x + (1 | g), family, nAGQ)`.
    ///
    /// The outcome, group, weights and offset are columns of the table named
    /// by their setters, and the fixed effects a list of [`Terms`], with an
    /// intercept unless [`intercept`](Self::intercept) says otherwise. Only
    /// the binomial family with the logit link and the Poisson family with
    /// the log link fit. The controls are tolerance `1e-8` and 200
    /// iterations of one search.
    #[derive(Clone, Debug, PartialEq)]
    pub struct Glmm {
        required {
            /// The family: [`Family::Binomial`] or [`Family::Poisson`].
            family / get_family: Family, r "family";
            /// The link: [`Link::Logit`] for the binomial, [`Link::Log`] for
            /// the Poisson family.
            link / get_link: Link, r "family";
        }
        optional {
            /// The quadrature of the likelihood.
            quadrature / get_quadrature: Quadrature = Quadrature::Laplace, r "nAGQ";
            /// The fixed effects.
            terms / get_terms: Terms as into = Terms::new(), r "formula";
            /// Whether the design of the fixed effects has a column of ones.
            intercept / get_intercept: Intercept = Intercept::Included, r "formula";
            /// What the fit accepts of its own optimisation.
            policy / get_policy: FitPolicy = FitPolicy::strict(), r _;
            /// The level of the Wald intervals of the coefficient table.
            level / get_level: Level = Level::P95, r "level";
            /// What a null in a column the model reads does.
            missing / get_missing: Missing = Missing::Error, r "na.action";
            /// The fit has converged when the Newton step from the returned
            /// $(\theta, \beta)$ is below this times
            /// $\max(1, \lVert (\theta, \beta) \rVert)$, Euclidean norms. BFGS also
            /// stops when the norm of the gradient of $-2 \log L / n$, for $n$
            /// rows, is below it.
            tolerance / get_tolerance: f64 = 1e-8, r _;
            /// The most BFGS iterations of one search.
            max_iterations / get_max_iterations: usize = 200, r _;
        }
        maybe {
            /// The column of the outcome: a proportion for the binomial
            /// family, with the number of trials as the weight, or a count.
            outcome / get_outcome: String as into, r "formula";
            /// The column of the grouping factor, `g` in `(1 | g)`.
            group / get_group: String as into, r "formula";
            /// Prior weights, the number of trials of a binomial proportion.
            weights / get_weights: Weights as into, r "weights";
            /// The column of a known part of the linear predictor.
            offset / get_offset: String as into, r "offset";
            /// The column of each row's exposure, such as its person-years,
            /// whose log is the offset: Stata's `exposure()`, R's
            /// `offset(log(exposure))`. Refused beside an
            /// [`offset`](Self::offset).
            exposure / get_exposure: String as into, r "offset";
        }
    }
}

impl Glmm {
    /// The binomial model with the logit link by the Laplace approximation,
    /// `glmer(.., family = binomial)`.
    #[must_use]
    pub fn binomial() -> Self {
        Self::new(Family::Binomial, Link::Logit)
    }

    /// The Poisson model with the log link by the Laplace approximation,
    /// `glmer(.., family = poisson)`.
    #[must_use]
    pub fn poisson() -> Self {
        Self::new(Family::Poisson, Link::Log)
    }
}

/// A fitted generalised linear mixed model.
#[derive(Clone, Debug)]
#[must_use]
pub struct GlmmFit {
    coefficients: Vec<f64>,
    covariance: Covariance,
    theta: f64,
    theta_se: Option<f64>,
    log_likelihood: f64,
    gradient: Vec<f64>,
    groups: Labels,
    modes: Vec<f64>,
    mode_variances: Vec<f64>,
    icc_latent: Option<f64>,
    singular: bool,
    names: Vec<String>,
    effect: EffectScale,
    n_rows: usize,
    diagnostics: Diagnostics,
    spec: Glmm,
    coding: Option<Coding>,
}

impl GlmmFit {
    /// The fixed effects, in the order of the design's columns.
    #[must_use]
    pub fn estimates(&self) -> &[f64] {
        &self.coefficients
    }

    /// Their covariance, $p \times p$, from the Hessian of the likelihood in
    /// $(\theta, \beta)$; every entry `None` when that Hessian is not positive
    /// definite, and an entry that is not finite is `None`.
    #[must_use]
    pub const fn covariance(&self) -> &Covariance {
        &self.covariance
    }

    /// The standard deviation $\theta$ of the random intercept.
    #[must_use]
    pub const fn theta(&self) -> f64 {
        self.theta
    }

    /// The standard error of $\theta$; `None` at $\theta = 0$ or when the Hessian is
    /// not positive definite.
    #[must_use]
    pub const fn theta_se(&self) -> Option<f64> {
        self.theta_se
    }

    /// The approximated marginal log likelihood, with the constants of the
    /// family included.
    #[must_use]
    pub const fn log_likelihood(&self) -> f64 {
        self.log_likelihood
    }

    /// The gradient of $-2$ times the log likelihood with respect to
    /// $(\theta, \beta)$.
    #[must_use]
    pub fn gradient(&self) -> &[f64] {
        &self.gradient
    }

    /// The labels of the groups, in the order of the modes.
    #[must_use]
    pub const fn groups(&self) -> &Labels {
        &self.groups
    }

    /// The number of groups.
    #[must_use]
    pub fn n_groups(&self) -> usize {
        self.groups.len()
    }

    /// The conditional modes $b_i = \theta \hat u_i$.
    #[must_use]
    pub fn modes(&self) -> &[f64] {
        &self.modes
    }

    /// Their conditional variances $\theta^2 / a_i$.
    #[must_use]
    pub fn mode_variances(&self) -> &[f64] {
        &self.mode_variances
    }

    /// The latent-scale intraclass correlation $\theta^2 / (\theta^2 + \pi^2/3)$ of the
    /// logit link; `None` for the Poisson family.
    #[must_use]
    pub const fn icc_latent(&self) -> Option<f64> {
        self.icc_latent
    }

    /// Whether $\theta$ is 0.
    #[must_use]
    pub const fn singular(&self) -> bool {
        self.singular
    }

    /// The names of the fixed effects.
    #[must_use]
    pub fn names(&self) -> &[String] {
        &self.names
    }

    /// The scale of the coefficients: log odds ratios or log rate ratios.
    #[must_use]
    pub const fn effect(&self) -> EffectScale {
        self.effect
    }

    /// The rows fitted.
    #[must_use]
    pub const fn n_rows(&self) -> usize {
        self.n_rows
    }

    /// The diagnostics, for the crate's trait implementations.
    pub(crate) const fn diagnostics_ref(&self) -> &Diagnostics {
        &self.diagnostics
    }

    /// The specification the fit was made by.
    #[must_use]
    pub const fn spec(&self) -> &Glmm {
        &self.spec
    }

    /// The coding of the design, for a fit made from a table.
    #[must_use]
    pub const fn coding(&self) -> Option<&Coding> {
        self.coding.as_ref()
    }

    /// The conditional mode $b_i$ of the group labelled `label`, `None` for
    /// a label without rows.
    #[must_use]
    pub fn mode(&self, label: Label<'_>) -> Option<f64> {
        let g = position(&self.groups, label)?;
        self.modes.get(g).copied()
    }
}

/// How the marginal likelihood of a [`Glmm`] is approximated, `lme4`'s
/// `nAGQ`.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Quadrature {
    /// The Laplace approximation, one node, `nAGQ = 1`.
    #[default]
    Laplace,
    /// Adaptive Gauss-Hermite quadrature on this many nodes, from 1 to
    /// [`MAX_NODES`](crate::quadrature::MAX_NODES); one node is the Laplace
    /// approximation.
    Adaptive(usize),
}

impl Quadrature {
    /// The number of nodes.
    #[must_use]
    pub const fn count(self) -> usize {
        match self {
            Self::Laplace => 1,
            Self::Adaptive(k) => k,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Binomial,
    Poisson,
}

impl Kind {
    /// The exponentials the terms of a run of linear predictors need, over
    /// the run at once: for the binomial $a = \exp(-\lvert \eta \rvert)$ and
    /// $b = \log(1 + a)$, for the Poisson $a = \exp(\eta)$.
    fn exponentials(self, eta: &[f64], a: &mut Vec<f64>, b: &mut Vec<f64>) {
        a.clear();
        match self {
            Self::Binomial => {
                a.extend(eta.iter().map(|e| -e.abs()));
                math::exp_in_place(a);
                b.clear();
                b.extend_from_slice(a);
                math::ln_1p_in_place(b);
            }
            Self::Poisson => {
                a.extend_from_slice(eta);
                math::exp_in_place(a);
            }
        }
    }

    /// $\bigl(y \eta - b(\eta), \mu, b^{\prime\prime}(\eta), b^{\prime\prime\prime}(\eta)\bigr)$,
    /// from the exponentials $a$ and $b$ of [`Kind::exponentials`] at $\eta$.
    #[inline]
    fn terms(self, eta: f64, y: f64, a: f64, b: f64) -> (f64, f64, f64, f64) {
        match self {
            Self::Binomial => {
                let (mu, softplus) = if eta >= 0.0 {
                    (1.0 / (1.0 + a), eta + b)
                } else {
                    (a / (1.0 + a), b)
                };
                let v = mu * (1.0 - mu);
                (y * eta - softplus, mu, v, v * (1.0 - 2.0 * mu))
            }
            Self::Poisson => (y * eta - a, a, a, a),
        }
    }

    /// $y \eta - b(\eta)$ and $\mu$, from the exponentials as [`Kind::terms`].
    #[inline]
    fn kernel(self, eta: f64, y: f64, a: f64, b: f64) -> (f64, f64) {
        match self {
            Self::Binomial => {
                if eta >= 0.0 {
                    (y * eta - (eta + b), 1.0 / (1.0 + a))
                } else {
                    (y * eta - b, a / (1.0 + a))
                }
            }
            Self::Poisson => (y * eta - a, a),
        }
    }
}

/// The value and gradient of $-2 \sum_i \log L_i$, without the constants, at one
/// point.
struct Evaluation {
    value: f64,
    gradient: Vec<f64>,
    /// $a_i$ at the modes.
    curvature: Vec<f64>,
}

struct Problem<'a> {
    n: usize,
    p: usize,
    kind: Kind,
    x: MatRef<'a, f64>,
    offset: Vec<f64>,
    groups: Groups,
    /// Response and prior weights in cluster order.
    y: Vec<f64>,
    w: Vec<f64>,
    nodes: Vec<f64>,
    /// $\log w_k + z_k^2 / 2$.
    log_weights: Vec<f64>,
    /// $\sum_i c_i$.
    constant: f64,
}

/// Buffers reused from cluster to cluster: the node terms, the node sums
/// of $w (y - \mu)$, and the means at the nodes with $b^{\prime\prime}$ and $b^{\prime\prime\prime}$ at the
/// mode.
#[derive(Default)]
struct Scratch {
    terms: Vec<f64>,
    totals: Vec<f64>,
    mus: Vec<f64>,
}

/// The linear predictors of a run of rows of several clusters, at a point
/// each, with their exponentials from [`Kind::exponentials`].
#[derive(Default)]
struct Runs {
    eta: Vec<f64>,
    a: Vec<f64>,
    b: Vec<f64>,
}

impl Runs {
    /// The run's values `at..at + m`: the linear predictors and the two
    /// exponentials, the second empty for the Poisson.
    fn part(&self, at: usize, m: usize) -> (&[f64], &[f64], &[f64]) {
        let b = if self.b.is_empty() {
            &self.b[..]
        } else {
            &self.b[at..at + m]
        };
        (&self.eta[at..at + m], &self.a[at..at + m], b)
    }
}

/// Where Newton's method for one cluster's mode stands.
#[derive(Clone, Copy)]
enum Stage {
    /// The terms at the starting point are wanted.
    Start,
    /// The terms at $u + t \cdot \text{step}$ are wanted, a step of the line search.
    Line {
        t: f64,
        step: f64,
    },
    /// The terms at the mode, after its last step, are wanted.
    Last,
    Done,
    Failed,
}

#[derive(Clone, Copy)]
struct Search {
    u: f64,
    h: f64,
    score: f64,
    a: f64,
    iterations: usize,
    stage: Stage,
    /// The point whose terms are wanted next.
    point: f64,
}

impl Search {
    fn new(start: f64) -> Self {
        let u = if start.is_finite() { start } else { 0.0 };
        Self {
            u,
            h: 0.0,
            score: 0.0,
            a: 0.0,
            iterations: 0,
            stage: Stage::Start,
            point: u,
        }
    }

    /// One step of Newton's method from $u$, with $h$, its derivative and
    /// curvature there: the last when the step is below $10^{-11} (1 + \lvert u \rvert)$,
    /// otherwise a line search from the full step. At most 200 steps.
    /// Whether another point is wanted.
    fn decide(&mut self) -> bool {
        if self.iterations == 200
            || !(self.h.is_finite() && self.score.is_finite() && self.a.is_finite())
        {
            self.stage = Stage::Failed;
            return false;
        }
        self.iterations += 1;
        let step = self.score / self.a;
        if step.abs() <= 1e-11 * (1.0 + self.u.abs()) {
            self.u += step;
            self.stage = Stage::Last;
            self.point = self.u;
        } else {
            self.stage = Stage::Line { t: 1.0, step };
            self.point = self.u + step;
        }
        true
    }

    /// Takes $(h, h^{\prime}, a)$ at `point`; whether another point is wanted.
    fn advance(&mut self, (h, score, a): (f64, f64, f64)) -> bool {
        match self.stage {
            Stage::Start => {
                (self.h, self.score, self.a) = (h, score, a);
                self.decide()
            }
            Stage::Line { t, step } => {
                // Below a step of 1e-6 Newton converges quadratically, and a
                // decrease of `h` is rounding.
                if (h.is_finite() && h >= self.h) || (t * step).abs() < 1e-6 * (1.0 + self.u.abs())
                {
                    self.u = self.point;
                    (self.h, self.score, self.a) = (h, score, a);
                    self.decide()
                } else {
                    let t = t / 2.0;
                    self.stage = Stage::Line { t, step };
                    self.point = self.u + t * step;
                    true
                }
            }
            Stage::Last => {
                (self.h, self.a) = (h, a);
                self.stage = Stage::Done;
                false
            }
            Stage::Done | Stage::Failed => false,
        }
    }
}

/// What one cluster contributes.
struct Contribution {
    log_l: f64,
    d_theta: f64,
    mode: f64,
    curvature: f64,
}

impl<'a> Problem<'a> {
    fn new(model: &Glmm, data: &MixedData<'a>) -> Result<Self, Error> {
        let kind = match (*model.get_family(), *model.get_link()) {
            (Family::Binomial, Link::Logit) => Kind::Binomial,
            (Family::Poisson, Link::Log) => Kind::Poisson,
            _ => {
                return Err(Error::Unsupported {
                    what: "a family and link other than binomial-logit and Poisson-log",
                });
            }
        };
        if data.slope().is_some() {
            return Err(Error::Unsupported {
                what: "a random slope in a generalised linear mixed model",
            });
        }
        let (x, y, offset) = (data.x(), data.y(), data.offset());
        let (n, p) = (x.nrows(), x.ncols());
        check_size(n, p)?;
        let w: Vec<f64> = data.weights().map_or_else(|| vec![1.0; n], <[f64]>::to_vec);
        let valid = |v: f64| match kind {
            Kind::Binomial => (0.0..=1.0).contains(&v),
            Kind::Poisson => v >= 0.0,
        };
        if let Some((row, &value)) = y.iter().enumerate().find(|&(_, &v)| !valid(v)) {
            return Err(Error::Response { row, value });
        }
        tolerance(*model.get_tolerance())?;
        iterations(*model.get_max_iterations())?;
        let (nodes, node_weights) = gauss_hermite(model.get_quadrature().count())?;
        let log_weights = nodes
            .iter()
            .zip(&node_weights)
            .map(|(z, &w)| math::ln(w) + z * z / 2.0)
            .collect();
        let mut constant = 0.0;
        for i in 0..n {
            constant += match kind {
                Kind::Binomial => {
                    let (m, s) = (w[i], w[i] * y[i]);
                    ln_gamma(m + 1.0) - ln_gamma(s + 1.0) - ln_gamma(m - s + 1.0)
                }
                Kind::Poisson => {
                    if w[i] == 0.0 {
                        0.0
                    } else {
                        -w[i] * ln_gamma(y[i] + 1.0)
                    }
                }
            };
        }
        let groups = Groups::new(data.groups());
        Ok(Self {
            n,
            p,
            kind,
            x,
            offset: offset.map_or_else(|| vec![0.0; n], <[f64]>::to_vec),
            y: groups.gather(y),
            w: groups.gather(&w),
            groups,
            nodes,
            log_weights,
            constant,
        })
    }

    /// $\bigl(h(u), h^{\prime}(u), a(u)\bigr)$ for one cluster, from its linear predictors at
    /// $u$ and their exponentials.
    fn mode_terms(
        &self,
        theta: f64,
        y: &[f64],
        w: &[f64],
        u: f64,
        (shifted, a, b): (&[f64], &[f64], &[f64]),
    ) -> (f64, f64, f64) {
        let (mut h, mut score, mut info) = (0.0, 0.0, 0.0);
        for j in 0..y.len() {
            let second = b.get(j).copied().unwrap_or(0.0);
            let (k, mu, v, _) = self.kind.terms(shifted[j], y[j], a[j], second);
            h += w[j] * k;
            score += w[j] * (y[j] - mu);
            info += w[j] * v;
        }
        (
            h - u * u / 2.0,
            theta * score - u,
            1.0 + theta * theta * info,
        )
    }

    /// The conditional modes, with $h$ and $a$ there, of the clusters from
    /// `first` on, one per starting point of `start`, or the first cluster,
    /// counted from `first`, whose mode is not found. Each cluster takes
    /// Newton's method with a line search from its start on its own; they go
    /// in step so that the exponentials of every cluster's rows at its next
    /// point are formed in one run.
    fn modes(
        &self,
        theta: f64,
        eta: &[f64],
        first: usize,
        start: &[f64],
        runs: &mut Runs,
    ) -> Result<Vec<(f64, f64, f64)>, usize> {
        let starts = &self.groups.starts;
        let rows = |c: usize| starts[first + c]..starts[first + c + 1];
        let mut search: Vec<Search> = start.iter().map(|&u| Search::new(u)).collect();
        let mut pending: Vec<usize> = (0..start.len()).collect();
        while !pending.is_empty() {
            runs.eta.clear();
            for &c in &pending {
                let v = search[c].point;
                runs.eta.extend(eta[rows(c)].iter().map(|e| e + theta * v));
            }
            self.kind.exponentials(&runs.eta, &mut runs.a, &mut runs.b);
            let mut at = 0;
            pending.retain(|&c| {
                let r = rows(c);
                let m = r.len();
                let terms = self.mode_terms(
                    theta,
                    &self.y[r.clone()],
                    &self.w[r],
                    search[c].point,
                    runs.part(at, m),
                );
                at += m;
                search[c].advance(terms)
            });
        }
        search
            .iter()
            .enumerate()
            .map(|(c, s)| match s.stage {
                Stage::Done => Ok((s.u, s.h, s.a)),
                _ => Err(c),
            })
            .collect()
    }

    /// One cluster's log likelihood and gradient at its mode, writing the row
    /// coefficients of the $\beta$ gradient to `coef` when given, from its
    /// linear predictors at every node, then at the mode when the gradient is
    /// wanted, and their exponentials, laid out node after node.
    #[expect(clippy::too_many_arguments, reason = "the parts of one cluster")]
    fn cluster(
        &self,
        theta: f64,
        y: &[f64],
        w: &[f64],
        (u_hat, h_hat, a): (f64, f64, f64),
        (shifted, exp_a, exp_b): (&[f64], &[f64], &[f64]),
        coef: Option<&mut [f64]>,
        scratch: &mut Scratch,
    ) -> Contribution {
        let s = 1.0 / a.sqrt();
        let m = y.len();
        let k = self.nodes.len();
        let gradient = coef.is_some();
        let Scratch { terms, totals, mus } = scratch;
        if gradient {
            mus.clear();
            mus.resize(m * (k + 2), 0.0);
        }
        terms.clear();
        terms.resize(k, 0.0);
        totals.clear();
        totals.resize(k, 0.0);
        let second = |i: usize| exp_b.get(i).copied().unwrap_or(0.0);
        for (node, &z) in self.nodes.iter().enumerate() {
            let u = u_hat + s * z;
            let mut total = 0.0;
            let h = if z == 0.0 && !gradient {
                h_hat
            } else {
                let mut sum = 0.0;
                for j in 0..m {
                    let i = node * m + j;
                    let (kern, mu) = self.kind.kernel(shifted[i], y[j], exp_a[i], second(i));
                    sum += w[j] * kern;
                    total += w[j] * (y[j] - mu);
                    if gradient {
                        mus[node * m + j] = mu;
                    }
                }
                if z == 0.0 { h_hat } else { sum - u * u / 2.0 }
            };
            terms[node] = self.log_weights[node] + h;
            totals[node] = total;
        }
        let top = terms.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut sum = 0.0;
        for t in terms.iter_mut() {
            *t = math::exp(*t - top);
            sum += *t;
        }
        let log_l = math::ln(s) + top + math::ln(sum);
        let mut d_theta = 0.0;
        if let Some(coef) = coef {
            for t in terms.iter_mut() {
                *t /= sum;
            }
            let pi = &*terms;
            // The second and third derivatives of b at the mode.
            let (mut big_v, mut big_vp, mut t_hat) = (0.0, 0.0, 0.0);
            for j in 0..m {
                let i = k * m + j;
                let (_, mu, v, vp) = self.kind.terms(shifted[i], y[j], exp_a[i], second(i));
                big_v += w[j] * v;
                big_vp += w[j] * vp;
                t_hat += w[j] * (y[j] - mu);
                mus[k * m + j] = v;
                mus[(k + 1) * m + j] = vp;
            }
            let (mut g, mut gz, mut pu_t) = (0.0, 0.0, 0.0);
            for (node, &z) in self.nodes.iter().enumerate() {
                let u = u_hat + s * z;
                let score = theta * totals[node] - u;
                g += pi[node] * score;
                gz += pi[node] * score * z;
                pu_t += pi[node] * u * totals[node];
            }
            let factor = (1.0 + s * gz) / (2.0 * a);
            for j in 0..m {
                let (v, vp) = (mus[k * m + j], mus[(k + 1) * m + j]);
                let alpha = -(theta / a) * w[j] * v;
                let delta = theta * theta * w[j] * vp + theta * theta * theta * big_vp * alpha;
                let mut mean = 0.0;
                for node in 0..k {
                    mean += pi[node] * mus[node * m + j];
                }
                coef[j] = w[j] * (y[j] - mean) + g * alpha - factor * delta;
            }
            let du = (t_hat - theta * u_hat * big_v) / a;
            let da = 2.0 * theta * big_v + theta * theta * big_vp * (u_hat + theta * du);
            let ds = -(s / (2.0 * a)) * da;
            d_theta = pu_t + g * du + (1.0 / s + gz) * ds;
        }
        Contribution {
            log_l,
            d_theta,
            mode: u_hat,
            curvature: a,
        }
    }

    /// Whether [`Problem::cluster`] reads the linear predictors at the nodes.
    fn reads_nodes(&self, gradient: bool) -> bool {
        gradient || self.nodes.iter().any(|&z| z != 0.0)
    }

    /// $-2 \sum_i \log L_i$ without the constants, its gradient when asked, from the
    /// modes in `modes`, which are replaced by the new ones.
    fn evaluate(
        &self,
        params: &[f64],
        modes: &mut [f64],
        gradient: bool,
    ) -> Result<Evaluation, Error> {
        let (n, p) = (self.n, self.p);
        let theta = params[0];
        let beta = Mat::from_fn(p, 1, |j, _| params[1 + j]);
        let mut eta = vec![0.0; n];
        matvec_into(&mut eta, self.x, beta.as_ref());
        for (e, o) in eta.iter_mut().zip(&self.offset) {
            *e += o;
        }
        let eta = self.groups.gather(&eta);
        let count = self.groups.count();
        let blocks = count.div_ceil(BLOCK);
        let starts = &self.groups.starts;
        let mut coef = vec![0.0; if gradient { n } else { 0 }];
        let mut slices: Vec<&mut [f64]> = Vec::with_capacity(blocks);
        {
            let mut rest: &mut [f64] = &mut coef;
            for b in 0..blocks {
                let len = if gradient {
                    starts[((b + 1) * BLOCK).min(count)] - starts[b * BLOCK]
                } else {
                    0
                };
                let (head, tail) = rest.split_at_mut(len);
                slices.push(head);
                rest = tail;
            }
        }
        let mut curvature = vec![0.0; count];
        let parts: Vec<Result<(f64, f64), usize>> = slices
            .into_par_iter()
            .zip(modes.par_chunks_mut(BLOCK))
            .zip(curvature.par_chunks_mut(BLOCK))
            .enumerate()
            .map(|(b, ((coef, modes), curv))| {
                let (mut log_l, mut d_theta) = (0.0, 0.0);
                let mut scratch = Scratch::default();
                let mut runs = Runs::default();
                let first = b * BLOCK;
                let base = starts[first];
                let found = self
                    .modes(theta, &eta, first, modes, &mut runs)
                    .map_err(|local| first + local)?;
                // The linear predictors of every cluster of the block at its
                // nodes, then at its mode when the gradient is wanted, with
                // their exponentials in one run.
                let per = self.nodes.len() + usize::from(gradient);
                let reads = self.reads_nodes(gradient);
                runs.eta.clear();
                if reads {
                    for (local, &(u_hat, _, a)) in found.iter().enumerate() {
                        let i = first + local;
                        let rows = &eta[starts[i]..starts[i + 1]];
                        let s = 1.0 / a.sqrt();
                        for &z in &self.nodes {
                            let u = u_hat + s * z;
                            runs.eta.extend(rows.iter().map(|e| e + theta * u));
                        }
                        if gradient {
                            runs.eta.extend(rows.iter().map(|e| e + theta * u_hat));
                        }
                    }
                    self.kind.exponentials(&runs.eta, &mut runs.a, &mut runs.b);
                }
                for (local, ((mode, c), at_mode)) in
                    modes.iter_mut().zip(curv.iter_mut()).zip(found).enumerate()
                {
                    let i = first + local;
                    let (lo, hi) = (starts[i], starts[i + 1]);
                    let values = if reads {
                        runs.part(per * (lo - base), per * (hi - lo))
                    } else {
                        (&[][..], &[][..], &[][..])
                    };
                    let out = self.cluster(
                        theta,
                        &self.y[lo..hi],
                        &self.w[lo..hi],
                        at_mode,
                        values,
                        gradient.then(|| &mut coef[lo - base..hi - base]),
                        &mut scratch,
                    );
                    log_l += out.log_l;
                    d_theta += out.d_theta;
                    *mode = out.mode;
                    *c = out.curvature;
                }
                Ok((log_l, d_theta))
            })
            .collect();
        let (mut log_l, mut d_theta) = (0.0, 0.0);
        for part in parts {
            let (l, d) = part.map_err(|cluster| Error::Mode { cluster })?;
            log_l += l;
            d_theta += d;
        }
        let mut grad = Vec::new();
        if gradient {
            let mut ordered = vec![0.0; n];
            self.groups.scatter(&coef, &mut ordered);
            let xc = xtv(self.x, &ordered);
            grad.push(-2.0 * d_theta);
            grad.extend((0..p).map(|j| -2.0 * xc[(j, 0)]));
        }
        Ok(Evaluation {
            value: -2.0 * log_l,
            gradient: grad,
            curvature,
        })
    }

    /// The Hessian of $-2 \sum_i \log L_i$ over the free parameters, by central
    /// differences of the gradient, with the modes started from `modes` at
    /// every point; `None` when an evaluation fails.
    fn hessian(&self, params: &[f64], modes: &[f64], free: &[usize]) -> Option<Vec<f64>> {
        let k = free.len();
        let mut hessian = vec![0.0; k * k];
        for (a, &j) in free.iter().enumerate() {
            let h = 1e-5 * params[j].abs().max(1.0);
            let mut grads = [Vec::new(), Vec::new()];
            for (side, sign) in [1.0, -1.0].into_iter().enumerate() {
                let mut point = params.to_vec();
                point[j] += sign * h;
                let mut m = modes.to_vec();
                grads[side] = self.evaluate(&point, &mut m, true).ok()?.gradient;
            }
            for (b, &l) in free.iter().enumerate() {
                hessian[a * k + b] = (grads[0][l] - grads[1][l]) / (2.0 * h);
            }
        }
        for a in 0..k {
            for b in 0..a {
                let v = f64::midpoint(hessian[a * k + b], hessian[b * k + a]);
                hessian[a * k + b] = v;
                hessian[b * k + a] = v;
            }
        }
        Some(hessian)
    }

    /// Newton steps on the free parameters with the Hessian of
    /// [`Problem::hessian`], until the step is below the tolerance, which is
    /// then not taken. A step is taken only when it lowers the norm of the
    /// gradient. Returns whether the step fell below the tolerance, the
    /// Newton steps taken and the Hessian at the returned point.
    fn polish(
        &self,
        tolerance: f64,
        params: &mut [f64],
        modes: &mut Vec<f64>,
        free: &[usize],
    ) -> Result<(bool, usize, Option<Vec<f64>>), Error> {
        let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
        let pick = |g: &[f64]| free.iter().map(|&j| g[j]).collect::<Vec<f64>>();
        let mut gradient = pick(&self.evaluate(params, modes, true)?.gradient);
        let k = free.len();
        let mut steps = 0;
        for _ in 0..8 {
            let Some(hessian) = self.hessian(params, modes, free) else {
                return Ok((false, steps, None));
            };
            let mut factor = hessian.clone();
            if cholesky_lower_in_place(&mut factor, k, Pivot::Strict).is_none() {
                return Ok((false, steps, Some(hessian)));
            }
            let mut step = gradient.clone();
            cholesky_solve(&factor, k, &mut step)?;
            if norm(&step) <= tolerance * norm(&pick(params)).max(1.0) {
                return Ok((true, steps, Some(hessian)));
            }
            let mut trial = params.to_vec();
            for (&j, s) in free.iter().zip(&step) {
                trial[j] -= s;
            }
            let mut trial_modes = modes.clone();
            let next = match self.evaluate(&trial, &mut trial_modes, true) {
                Ok(e) if e.value.is_finite() => pick(&e.gradient),
                _ => return Ok((false, steps, Some(hessian))),
            };
            if norm(&next).partial_cmp(&norm(&gradient)) != Some(std::cmp::Ordering::Less) {
                return Ok((false, steps, Some(hessian)));
            }
            params.copy_from_slice(&trial);
            *modes = trial_modes;
            gradient = next;
            steps += 1;
        }
        Ok((false, steps, self.hessian(params, modes, free)))
    }

    /// Everything a fit reports, at `params`, from the modes `modes`, with
    /// the Hessian over the free parameters when it is known and computed
    /// otherwise.
    fn at(
        &self,
        params: &[f64],
        modes: &mut [f64],
        hessian: Option<Vec<f64>>,
    ) -> Result<GlmmFit, Error> {
        let e = self.evaluate(params, modes, true)?;
        let p = self.p;
        let theta = params[0];
        let singular = theta == 0.0;
        let free: Vec<usize> = if singular {
            (1..=p).collect()
        } else {
            (0..=p).collect()
        };
        let hessian = hessian.or_else(|| self.hessian(params, modes, &free));
        let k = free.len();
        let factor = hessian.and_then(|mut h| {
            cholesky_lower_in_place(&mut h, k, Pivot::Strict)?;
            Some(h)
        });
        let inverse = match factor {
            Some(r) => Some(
                cholesky_inverse(&r, k)?
                    .iter()
                    .map(|v| 2.0 * v)
                    .collect::<Vec<f64>>(),
            ),
            None => None,
        };
        let (beta_covariance, theta_se) = match inverse {
            Some(c) if singular => (covariance(p, &c)?, None),
            Some(c) => {
                let k = p + 1;
                let beta_cov: Vec<f64> =
                    (0..p * p).map(|i| c[(1 + i / p) * k + 1 + i % p]).collect();
                (covariance(p, &beta_cov)?, Some(c[0].max(0.0).sqrt()))
            }
            None => (Covariance::new(p, vec![None; p * p])?, None),
        };
        let modes_b: Vec<f64> = modes.iter().map(|u| theta * u).collect();
        let mode_variances = e.curvature.iter().map(|a| theta * theta / a).collect();
        let icc_latent = (self.kind == Kind::Binomial).then(|| {
            let t2 = theta * theta;
            t2 / (t2 + std::f64::consts::PI * std::f64::consts::PI / 3.0)
        });
        Ok(GlmmFit {
            coefficients: params[1..].to_vec(),
            covariance: beta_covariance,
            theta: theta.abs(),
            theta_se,
            log_likelihood: -e.value / 2.0 + self.constant,
            gradient: e.gradient,
            groups: crate::bind::integer_labels(&self.groups.labels),
            modes: modes_b,
            mode_variances,
            icc_latent,
            singular,
            names: Vec::new(),
            effect: match self.kind {
                Kind::Binomial => epistat_core::EffectScale::LogOddsRatio,
                Kind::Poisson => epistat_core::EffectScale::LogRateRatio,
            },
            n_rows: self.n,
            diagnostics: Diagnostics::default(),
            spec: Glmm::binomial(),
            coding: None,
        })
    }

    /// Minimises over the free parameters from `params`, in place, with up to
    /// three restarts; returns the criterion, the iterations and whether the
    /// tolerance was met.
    fn optimise(
        &self,
        controls: &Glmm,
        params: &mut [f64],
        modes: &mut Vec<f64>,
        free: &[usize],
        inverse_hessian: &[f64],
    ) -> Result<(f64, usize, bool), Error> {
        let scale = self.n as f64;
        // A search that stops at its limit is restarted below while it
        // improves; whether the fit converged is decided by `polish`.
        let bfgs = Bfgs::new()
            .max_iterations(*controls.get_max_iterations())
            .gradient_tolerance(*controls.get_tolerance())
            .policy(FitPolicy::strict().accept_non_convergence());
        let k = free.len();
        let mut h0 = vec![0.0; k * k];
        for (a, &i) in free.iter().enumerate() {
            for (b, &j) in free.iter().enumerate() {
                h0[a * k + b] = inverse_hessian[i * (self.p + 1) + j];
            }
        }
        let (mut iterations, mut converged, mut value) = (0, false, f64::INFINITY);
        for _ in 0..4 {
            let fixed = params.to_vec();
            let start: Vec<f64> = free.iter().map(|&j| params[j]).collect();
            let mut cache = modes.clone();
            let full = |point: &[f64]| {
                let mut t = fixed.clone();
                for (&j, &v) in free.iter().zip(point) {
                    t[j] = v;
                }
                t
            };
            let minimum = bfgs
                .minimise(
                    &start,
                    |point| {
                        let mut trial = cache.clone();
                        match self.evaluate(&full(point), &mut trial, true) {
                            Ok(e) if e.value.is_finite() => {
                                cache = trial;
                                (
                                    e.value / scale,
                                    free.iter().map(|&j| e.gradient[j] / scale).collect(),
                                )
                            }
                            _ => (f64::INFINITY, vec![0.0; k]),
                        }
                    },
                    Some(h0.clone()),
                )
                .map_err(|_| Error::NotFiniteStart)?;
            iterations += minimum.iterations;
            let improved = minimum.value * scale < value;
            for (&j, &v) in free.iter().zip(&minimum.x) {
                params[j] = v;
            }
            value = minimum.value * scale;
            // The modes of the returned point, from those of the last point
            // evaluated.
            self.evaluate(params, &mut cache, false)?;
            *modes = cache;
            converged = minimum.converged();
            if converged || !improved {
                break;
            }
        }
        Ok((value, iterations, converged))
    }
}

impl Glmm {
    /// The roles of the specification.
    fn roles(&self) -> Roles<'_> {
        Roles {
            outcome: self.get_outcome().map(String::as_str),
            group: self.get_group().map(String::as_str),
            slope: None,
            weights: self.get_weights(),
            offset: self.get_offset().map(String::as_str),
            exposure: self.get_exposure().map(String::as_str),
            terms: self.get_terms(),
            intercept: *self.get_intercept(),
            missing: *self.get_missing(),
        }
    }

    /// Fits the model to `data`: the outcome, group, weights and offset
    /// read from the columns the specification names, and the design of
    /// the fixed effects built from its terms. The response is a proportion
    /// for the binomial family, with the number of trials as the prior
    /// weight, or a count; the weights are not negative and the offset is a
    /// known part of the linear predictor.
    ///
    /// ```
    /// use epistat_core::{Table, Tidy};
    /// use epistat_linalg::design::Terms;
    /// use epistat_mixed::{Glmm, Quadrature};
    ///
    /// let x = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0];
    /// let y = [0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    /// let g = ["a", "a", "a", "b", "b", "b", "c", "c", "c", "d", "d", "d"];
    /// let data = Table::builder().col("x", &x).col("y", &y).col("g", &g).build()?;
    /// let fit = Glmm::binomial()
    ///     .quadrature(Quadrature::Adaptive(5))
    ///     .outcome("y")
    ///     .group("g")
    ///     .terms(Terms::new().numeric("x"))
    ///     .fit(&data)?;
    /// assert_eq!(fit.n_groups(), 4);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] with the fit when the optimisation did not
    /// converge and the [`policy`](Self::policy) does not accept it.
    /// [`FitError::Failed`] with [`Error::Unsupported`] for a family and
    /// link other than binomial-logit and Poisson-log, or weights other
    /// than prior weights; [`Error::Input`] for an outcome or group role
    /// that is not set, a column that is missing, of the wrong kind or null,
    /// a tolerance that is not positive and finite, an iteration limit of 0
    /// or a number of nodes outside `1..=100`; [`Error::Design`] when the
    /// design cannot be built; [`Error::Response`] for a response outside
    /// the family's support; [`InputError::TooFew`](epistat_core::InputError::TooFew) and
    /// [`Error::RankDeficient`] for a design whose fixed effects are not
    /// identified; [`Error::Start`] when the fit without random effects
    /// fails; [`Error::Mode`] and [`Error::NotFiniteStart`] when the
    /// likelihood cannot be evaluated.
    ///
    /// Under [`Missing::DropRows`] the rows with a null in a column the model
    /// reads are left out first, and the fit's diagnostics count them.
    pub fn fit(&self, data: &Table<'_>) -> Result<GlmmFit, FitError<GlmmFit, Error>> {
        let roles = self.roles();
        let kept = roles.kept(data)?;
        let table = kept.as_ref().map_or(data, |(table, _)| table);
        let bound = roles.bind(table)?;
        let names = bound.names();
        let mut fit = self.fit_unchecked(&bound.view(&names)?)?;
        fit.groups = bound.labels();
        fit.coding = Some(bound.coding());
        if let Some((_, dropped)) = kept {
            fit.diagnostics = bind::with_dropped(fit.diagnostics, dropped);
        }
        FitError::check(fit, ORIGIN)
    }

    /// Fits the model to the engine's view `data`, whose design the caller
    /// built. The family, link, nodes, controls, policy and level are the
    /// specification's; its roles and terms are not read.
    ///
    /// # Errors
    ///
    /// As [`fit`](Self::fit), for the model and the data, and
    /// [`Error::Unsupported`] for data with a random slope.
    pub fn fit_data(&self, data: &MixedData<'_>) -> Result<GlmmFit, FitError<GlmmFit, Error>> {
        FitError::check(self.fit_unchecked(data)?, ORIGIN)
    }

    /// The fit to `data` with its diagnostics, not yet checked against the
    /// policy.
    fn fit_unchecked(&self, data: &MixedData<'_>) -> Result<GlmmFit, Error> {
        let problem = Problem::new(self, data)?;
        let p = problem.p;
        let mut start = GlmData::builder(data.x(), data.y());
        if let Some(weights) = data.weights() {
            let weights = CaseWeights::new(weights).map_err(epistat_glm::Error::from)?;
            start = start.weights(weights);
        }
        if let Some(offset) = data.offset() {
            start = start.offset(offset);
        }
        // The fit without random effects only starts the search, so its own
        // convergence and separation are not the model's.
        let start = Glm::new(*self.get_family(), *self.get_link())
            .policy(
                FitPolicy::strict()
                    .accept_non_convergence()
                    .accept_separation(),
            )
            .fit_data(&start.build()?)
            .map_err(epistat_glm::Error::from)?;
        let mut params = Vec::with_capacity(p + 1);
        params.push(1.0);
        for c in start.estimates() {
            params.push(c.ok_or(Error::RankDeficient)?);
        }
        let k = p + 1;
        let scale = problem.n as f64 / 2.0;
        let mut h0 = vec![0.0; k * k];
        h0[0] = 1.0;
        for i in 0..p {
            for j in 0..p {
                h0[(1 + i) * k + 1 + j] =
                    scale * start.covariance().as_slice()[i * p + j].ok_or(Error::RankDeficient)?;
            }
        }
        let mut modes = vec![0.0; problem.groups.count()];
        let all: Vec<usize> = (0..k).collect();
        let (value, mut iterations, _) =
            problem.optimise(self, &mut params, &mut modes, &all, &h0)?;
        params[0] = params[0].abs();
        let mut free = all;
        if params[0] < SINGULAR {
            let mut candidate = params.clone();
            candidate[0] = 0.0;
            let mut candidate_modes = vec![0.0; modes.len()];
            let beta_only: Vec<usize> = (1..k).collect();
            let (v, it, _) =
                problem.optimise(self, &mut candidate, &mut candidate_modes, &beta_only, &h0)?;
            iterations += it;
            if v <= value + 1e-10 * value.abs().max(1.0) {
                params = candidate;
                modes = candidate_modes;
                free = beta_only;
            }
        }
        let (converged, steps, hessian) =
            problem.polish(*self.get_tolerance(), &mut params, &mut modes, &free)?;
        iterations += steps;
        let mut fit = problem.at(&params, &mut modes, hessian)?;
        fit.diagnostics = bind::diagnostics(*self.get_policy(), Some((converged, iterations)));
        fit.names = data.term_names();
        fit.spec = self.clone();
        Ok(fit)
    }

    /// The fit at given $\theta$ and $\beta$: the log likelihood, its gradient, the
    /// modes and their variances, and the covariance from the Hessian there.
    /// The sign of $\theta$ is ignored, since the likelihood is even in it. The
    /// fit has no convergence in its diagnostics, since nothing was
    /// optimised.
    ///
    /// # Errors
    ///
    /// As [`Glmm::fit_data`] for the model and the data, and
    /// [`Error::Input`] when `beta` does not have one entry per column of
    /// the design or a parameter is not finite.
    pub fn evaluate_data(
        &self,
        data: &MixedData<'_>,
        theta: f64,
        beta: &[f64],
    ) -> Result<GlmmFit, Error> {
        let problem = Problem::new(self, data)?;
        check::same_length("beta", problem.p, beta.len())?;
        check::finite("theta", &[theta])?;
        check::finite("beta", beta)?;
        let mut params = vec![theta.abs()];
        params.extend_from_slice(beta);
        let mut modes = vec![0.0; problem.groups.count()];
        let mut fit = problem.at(&params, &mut modes, None)?;
        fit.diagnostics = bind::diagnostics(*self.get_policy(), None);
        fit.names = data.term_names();
        fit.spec = self.clone();
        Ok(fit)
    }
}
