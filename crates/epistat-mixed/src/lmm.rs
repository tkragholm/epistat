//! Linear mixed models with one grouping factor, as `lme4::lmer` fits them.
//!
//! The model for row $j$ of cluster $i$ is
//!
//! $$
//! y_{ij} = x_{ij}^\top \beta + z_{ij}^\top b_i + e_{ij}, \qquad
//! e_{ij} \sim N(0, \sigma^2 / w_{ij}), \qquad
//! b_i \sim N(0, \sigma^2 \Lambda \Lambda^\top)
//! $$
//!
//! with $z_{ij} = 1$ (a random intercept) or $z_{ij} = (1, t_{ij})^\top$ (a random
//! intercept and one random slope on $t$), prior weights $w$ and an offset
//! subtracted from $y$. $\Lambda$ is the lower triangular relative covariance
//! factor of `lme4`, with $\theta = (\Lambda_{11})$ or
//! $\theta = (\Lambda_{11}, \Lambda_{21}, \Lambda_{22})$ in `lme4`'s
//! order. The random effects are $b_i = \Lambda u_i$ with spherical $u_i$.
//! The estimands are the fixed effects $\beta$, the residual variance
//! $\sigma^2$ and the random-effect covariance $\sigma^2 \Lambda \Lambda^\top$.
//!
//! # Algorithm
//!
//! With one grouping factor the clusters are independent, and every matrix
//! of `lme4`'s sparse formulation \[2\] is block diagonal. For cluster $i$,
//! with $S_i = Z_i^\top W_i Z_i$ ($q \times q$), $F_i = Z_i^\top W_i X_i$
//! ($q \times p$) and $g_i = Z_i^\top W_i y_i$, formed once, and for a given
//! $\theta$,
//!
//! $$
//! \begin{aligned}
//! A_i &= \Lambda^\top S_i \Lambda + I = L_i L_i^\top, \qquad
//! c_i = L_i^{-1} \Lambda^\top g_i, \qquad C_i = L_i^{-1} \Lambda^\top F_i, \cr
//! M &= X^\top W X - \textstyle\sum_i C_i^\top C_i = R_X R_X^\top, \qquad
//! m = X^\top W y - \textstyle\sum_i C_i^\top c_i, \cr
//! \beta(\theta) &= M^{-1} m, \qquad u_i = L_i^{-\top} (c_i - C_i \beta), \cr
//! r^2(\theta) &= y^\top W y - \textstyle\sum_i c_i^\top c_i - m^\top \beta,
//! \end{aligned}
//! $$
//!
//! with $r^2$ the penalised weighted residual sum of squares, and the
//! profiled criteria of `lme4` are
//!
//! $$
//! \begin{aligned}
//! d_{\text{ML}}(\theta) &= \sum_i \log \lvert A_i \rvert +
//! n \bigl(1 + \log(2 \pi r^2 / n)\bigr) - \sum_{ij} \log w_{ij}, \cr
//! d_{\text{REML}}(\theta) &= \sum_i \log \lvert A_i \rvert + \log \lvert M \rvert +
//! (n - p) \bigl(1 + \log(2 \pi r^2 / (n - p))\bigr) - \sum_{ij} \log w_{ij},
//! \end{aligned}
//! $$
//!
//! with $\hat\sigma^2 = r^2 / n$ or $r^2 / (n - p)$. Each evaluation costs
//! $O(G q p^2)$ for $G$ clusters, after the sums, which cost
//! $O(n (p + q)^2)$ once: the fit is linear in rows and in clusters.
//!
//! The gradient is closed form. Writing $E = \partial \Lambda / \partial \theta_k$
//! for the matrix with a single 1 at the position $(a, b)$ of $\Lambda$ that
//! $\theta_k$ fills, $B_i = A_i^{-1} \Lambda^\top$,
//! $v_i = g_i - F_i \beta - S_i \Lambda u_i$ and $Q_i = F_i M^{-1} F_i^\top$,
//!
//! $$
//! \begin{aligned}
//! \frac{\partial}{\partial \theta_k} \sum_i \log \lvert A_i \rvert
//! &= 2 \sum_i (B_i S_i)_ {ba}, \cr
//! \frac{\partial r^2}{\partial \theta_k} &= -2 \sum_i v_{ia} u_{ib}, \cr
//! \frac{\partial \log \lvert M \rvert}{\partial \theta_k}
//! &= -\sum_i \bigl\lbrack 2 (B_i Q_i)_ {ba} - 2 (S_i \Lambda B_i Q_i B_i^\top)_ {ab} \bigr\rbrack,
//! \end{aligned}
//! $$
//!
//! the second with $\beta$ and $u$ at their optimum. The gradient of $d$ is
//! the first, plus $\nu / r^2$ times the second, plus the third for REML,
//! with $\nu = n$ (ML) or $\nu = n - p$ (REML).
//!
//! $d(\theta) / \nu$ is minimised by BFGS (`epistat-optim`) from
//! $\Lambda = I$, as `lme4` starts, over all real $\theta$: $d$ depends on
//! $\Lambda$ only through $\Lambda \Lambda^\top$, so a change of sign of a
//! column of $\Lambda$ leaves it unchanged and the boundary
//! $\Lambda_{jj} = 0$ of `lme4`'s bounded optimisation is an interior point.
//! Newton steps follow, with the Hessian from central differences of the
//! closed-form gradient at steps $10^{-5} \max(1, \lvert \theta_j \rvert)$,
//! until the step is below [`Lmm::tolerance`] times
//! $\max(1, \lVert \theta \rVert)$; that last step is not taken, and the fit
//! has converged. A Newton step is taken only when it lowers the norm of the
//! gradient. The signs are then made non-negative on the diagonal. A diagonal
//! entry below $10^{-4}$ in absolute value, `lme4`'s tolerance for a singular
//! fit, is set to 0 and the other entries refitted; the boundary fit is kept
//! when its criterion is not above the interior one by more than
//! $10^{-10} \max(1, \lvert d \rvert)$, far below what a likelihood ratio
//! resolves.
//!
//! At the estimate, $r^2$ is recomputed from the residuals, as `lme4` does,
//!
//! $$
//! r^2 = \sum_i \lVert u_i \rVert^2 +
//! \sum_{ij} w_{ij} \bigl(y_{ij} - x_{ij}^\top \hat\beta - z_{ij}^\top b_i\bigr)^2.
//! $$
//!
//! The covariance of $\hat\beta$ is $\hat\sigma^2 M^{-1}$ (`vcov`), which
//! holds $\theta$ at $\hat\theta$, the random-effect covariance is
//! $\hat\sigma^2 \Lambda \Lambda^\top$ (`VarCorr`), the conditional modes are
//! $b_i = \Lambda u_i$ (`ranef`) and their conditional covariances
//! $\hat\sigma^2 \Lambda A_i^{-1} \Lambda^\top$ (`ranef(condVar = TRUE)`),
//! which hold $\theta$, $\beta$ and $\sigma$ fixed.
//!
//! The fit is checked against `lme4` 2.0.6 at fixed $\theta$ and at the optimum.
//!
//! # Scope
//!
//! One grouping factor, a random intercept and at most one random slope with
//! an unstructured $2 \times 2$ covariance. Several grouping factors, nested or
//! crossed, need the sparse Cholesky factor of the whole random-effects
//! system that `lme4` uses, and are not fitted. A design without full column
//! rank is an error, where `lme4` drops columns.
//!
//! # Determinism
//!
//! Clusters are summed in blocks of 512 clusters, each block in order, and
//! the blocks in order, so results do not depend on the number of threads.
//! The block size is fixed and part of the bits of a fit: a different size
//! would sum in a different order and move the last bits.
//!
//! # References
//!
//! 1. Pinheiro JC, Bates DM. Mixed-Effects Models in S and S-PLUS. New York:
//!    Springer; 2000.
//! 2. Bates D, Mächler M, Bolker B, Walker S. Fitting linear mixed-effects
//!    models using lme4. J Stat Softw. 2015;67(1):1-48.

use epistat_core::role::Weights;
use epistat_core::{
    Covariance, Diagnostics, FitError, FitPolicy, InputError, Label, Labels, Level, Missing, Table,
    check,
};
use epistat_kernels::math;
use epistat_linalg::cholesky::{Pivot, cholesky_lower, cholesky_lower_in_place};
use epistat_linalg::design::{Coding, Intercept, Terms};
use epistat_linalg::small::{
    cholesky_inverse, cholesky_solve, forward_solve, log_det_from_cholesky,
};
use epistat_linalg::{MatRef, matvec_into, weighted_gram, weighted_xtz};
use epistat_optim::bfgs::Bfgs;
use rayon::prelude::*;

use crate::Error;
use crate::bind::{self, Roles};
use crate::data::MixedData;
use crate::error::{ORIGIN, iterations, tolerance};
use crate::groups::Groups;

/// Clusters per block of a parallel sum. The sums of a block are taken in
/// cluster order and the blocks are added in order, so the block size fixes
/// the order of every sum and is part of the bits of a fit.
pub(crate) const BLOCK: usize = 512;

/// `lme4`'s tolerance below which a diagonal entry of $\Lambda$ counts as zero.
const SINGULAR: f64 = 1e-4;

/// The criterion a linear mixed model is fitted by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Criterion {
    /// Restricted maximum likelihood, `lmer`'s default.
    Reml,
    /// Maximum likelihood, `REML = FALSE`.
    Ml,
}

epistat_core::spec! {
    /// A linear mixed model with a random intercept, and optionally one
    /// random slope, for one grouping factor: `lmer(y ~ x + (1 | g))` or
    /// `lmer(y ~ x + (1 + t | g))`.
    ///
    /// The outcome, group, slope, weights and offset are columns of the
    /// table named by their setters, and the fixed effects a list of
    /// [`Terms`], with an intercept unless [`intercept`](Self::intercept)
    /// says otherwise. The controls are `lmer`'s: REML, with tolerance
    /// `1e-8` and 200 iterations.
    #[derive(Clone, Debug, PartialEq)]
    pub struct Lmm {
        optional {
            /// The criterion the model is fitted by.
            criterion / get_criterion: Criterion = Criterion::Reml, r "REML";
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
            /// $\theta$ is below this times $\max(1, \lVert \theta \rVert)$, Euclidean
            /// norms. BFGS also stops when the norm of the gradient of the
            /// criterion divided by $n$ (ML) or $n - p$ (REML) is below it.
            tolerance / get_tolerance: f64 = 1e-8, r _;
            /// The most BFGS iterations.
            max_iterations / get_max_iterations: usize = 200, r _;
        }
        maybe {
            /// The column of the outcome.
            outcome / get_outcome: String as into, r "formula";
            /// The column of the grouping factor, `g` in `(1 | g)`: integers,
            /// text or a factor.
            group / get_group: String as into, r "formula";
            /// The column of the variable `t` of a random slope, as
            /// `(1 + t | g)`.
            slope / get_slope: String as into, r "formula";
            /// Prior weights, the only kind a mixed model reads.
            weights / get_weights: Weights as into, r "weights";
            /// The column of a known part of the mean.
            offset / get_offset: String as into, r "offset";
        }
    }
}

impl Default for Lmm {
    fn default() -> Self {
        Self::new()
    }
}

/// A fitted linear mixed model.
#[derive(Clone, Debug)]
#[must_use]
pub struct LmmFit {
    coefficients: Vec<f64>,
    covariance: Covariance,
    sigma: f64,
    theta: Vec<f64>,
    random_covariance: Covariance,
    criterion: f64,
    log_likelihood: f64,
    gradient: Vec<f64>,
    groups: Labels,
    modes: Vec<f64>,
    mode_covariances: Vec<f64>,
    icc: Option<f64>,
    singular: bool,
    names: Vec<String>,
    n_rows: usize,
    diagnostics: Diagnostics,
    spec: Lmm,
    coding: Option<Coding>,
}

impl LmmFit {
    /// The fixed effects, in the order of the design's columns.
    #[must_use]
    pub fn estimates(&self) -> &[f64] {
        &self.coefficients
    }

    /// The covariance $\hat\sigma^2 M^{-1}$ of the fixed effects, $p \times p$; an entry
    /// that is not finite is `None`.
    #[must_use]
    pub const fn covariance(&self) -> &Covariance {
        &self.covariance
    }

    /// The residual standard deviation $\hat\sigma$.
    #[must_use]
    pub const fn sigma(&self) -> f64 {
        self.sigma
    }

    /// `lme4`'s $\theta$, the lower triangle of $\Lambda$ by columns, with a
    /// non-negative diagonal.
    #[must_use]
    pub fn theta(&self) -> &[f64] {
        &self.theta
    }

    /// The covariance $\hat\sigma^2 \Lambda \Lambda^\top$ of the random effects, $q \times q$, the intercept
    /// first; an entry that is not finite is `None`.
    #[must_use]
    pub const fn random_covariance(&self) -> &Covariance {
        &self.random_covariance
    }

    /// The criterion: $-2$ times the REML log likelihood (`REMLcrit`) or
    /// $-2$ times the log likelihood (`deviance`).
    #[must_use]
    pub const fn criterion(&self) -> f64 {
        self.criterion
    }

    /// $-d / 2$ for the [`criterion`](Self::criterion) $d$, which is what `logLik` reports.
    #[must_use]
    pub const fn log_likelihood(&self) -> f64 {
        self.log_likelihood
    }

    /// The gradient of the criterion with respect to $\theta$.
    #[must_use]
    pub fn gradient(&self) -> &[f64] {
        &self.gradient
    }

    /// The labels of the groups, in the order of the modes: the natural
    /// order of the labels, numbers by value and text by its bytes.
    #[must_use]
    pub const fn groups(&self) -> &Labels {
        &self.groups
    }

    /// The number of groups.
    #[must_use]
    pub fn n_groups(&self) -> usize {
        self.groups.len()
    }

    /// The conditional modes $b_i$, row-major $G \times q$.
    #[must_use]
    pub fn modes(&self) -> &[f64] {
        &self.modes
    }

    /// Their conditional covariances $\hat\sigma^2 \Lambda A_i^{-1} \Lambda^\top$, $G$ row-major
    /// $q \times q$ blocks.
    #[must_use]
    pub fn mode_covariances(&self) -> &[f64] {
        &self.mode_covariances
    }

    /// The intraclass correlation $\tau^2 / (\tau^2 + \sigma^2)$ of a random-intercept
    /// model, with $\tau^2 = \sigma^2 \theta^2$ the variance of the intercepts, so
    /// $\theta^2 / (1 + \theta^2)$; `None` with a random slope, where it depends on the slope's
    /// variable.
    #[must_use]
    pub const fn icc(&self) -> Option<f64> {
        self.icc
    }

    /// Whether a diagonal entry of $\Lambda$ is 0, so that the random-effect
    /// covariance is singular.
    #[must_use]
    pub const fn singular(&self) -> bool {
        self.singular
    }

    /// The names of the fixed effects, from the design.
    #[must_use]
    pub fn names(&self) -> &[String] {
        &self.names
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
    pub const fn spec(&self) -> &Lmm {
        &self.spec
    }

    /// The coding of the design, for a fit made from a table.
    #[must_use]
    pub const fn coding(&self) -> Option<&Coding> {
        self.coding.as_ref()
    }

    /// The conditional modes of the group labelled `label`: its random
    /// intercept, then its slope when the model has one. `None` for a label
    /// without rows.
    #[must_use]
    pub fn mode(&self, label: Label<'_>) -> Option<&[f64]> {
        let q = self.random_covariance.dim();
        let g = position(&self.groups, label)?;
        self.modes.get(g * q..(g + 1) * q)
    }
}

/// The position of `label` among `labels`.
pub(crate) fn position(labels: &Labels, label: Label<'_>) -> Option<usize> {
    (0..labels.len()).find(|&g| u32::try_from(g).ok().and_then(|g| labels.get(g)) == Some(label))
}

impl Lmm {
    /// The roles of the specification.
    fn roles(&self) -> Roles<'_> {
        Roles {
            outcome: self.get_outcome().map(String::as_str),
            group: self.get_group().map(String::as_str),
            slope: self.get_slope().map(String::as_str),
            weights: self.get_weights(),
            offset: self.get_offset().map(String::as_str),
            exposure: None,
            terms: self.get_terms(),
            intercept: *self.get_intercept(),
            missing: *self.get_missing(),
        }
    }

    /// Fits the model to `data`: the outcome, group, slope, weights and
    /// offset read from the columns the specification names, and the design
    /// of the fixed effects built from its terms. The prior weights must be
    /// positive and the offset is a known part of the mean.
    ///
    /// ```
    /// use epistat_core::{Table, Tidy};
    /// use epistat_linalg::design::Terms;
    /// use epistat_mixed::Lmm;
    ///
    /// let t = [0.0, 1.0, 2.0, 0.0, 1.0, 2.0, 0.0, 1.0, 2.0];
    /// let y = [1.0, 1.6, 2.1, 2.2, 2.9, 3.1, 0.4, 0.9, 1.7];
    /// let g = [1_i32, 1, 1, 2, 2, 2, 3, 3, 3];
    /// let data = Table::builder().col("t", &t).col("y", &y).col("g", &g).build()?;
    /// let fit = Lmm::new()
    ///     .outcome("y")
    ///     .group("g")
    ///     .terms(Terms::new().numeric("t"))
    ///     .fit(&data)?;
    /// assert!(fit.tidy()?.get("t").is_some());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] with the fit when the optimisation did not
    /// converge and the [`policy`](Self::policy) does not accept it.
    /// [`FitError::Failed`] with [`Error::Input`] for an outcome or group
    /// role that is not set, a column that is missing, of the wrong kind or
    /// null, a tolerance that is not positive and finite, an iteration limit
    /// of 0, or a weight that is not positive; [`Error::Unsupported`] for
    /// weights other than prior weights; [`Error::Design`] when the design
    /// cannot be built; [`InputError::TooFew`] and [`Error::RankDeficient`]
    /// for a design whose fixed effects are not identified;
    /// [`Error::NotFiniteStart`] when the criterion is not finite at the
    /// start.
    ///
    /// Under [`Missing::DropRows`] the rows with a null in a column the model
    /// reads are left out first, and the fit's diagnostics count them.
    pub fn fit(&self, data: &Table<'_>) -> Result<LmmFit, FitError<LmmFit, Error>> {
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
    /// built. The controls, policy and level are the specification's; its
    /// roles and terms are not read.
    ///
    /// # Errors
    ///
    /// As [`fit`](Self::fit), for the controls and the data.
    pub fn fit_data(&self, data: &MixedData<'_>) -> Result<LmmFit, FitError<LmmFit, Error>> {
        FitError::check(self.fit_unchecked(data)?, ORIGIN)
    }

    /// The fit to `data` with its diagnostics, not yet checked against the
    /// policy.
    fn fit_unchecked(&self, data: &MixedData<'_>) -> Result<LmmFit, Error> {
        tolerance(*self.get_tolerance())?;
        iterations(*self.get_max_iterations())?;
        let problem = Problem::new(data, *self.get_criterion())?;
        let q = problem.q;
        let k = q * (q + 1) / 2;
        let diagonal: &[usize] = if q == 1 { &[0] } else { &[0, 2] };
        let mut theta = if q == 1 {
            vec![1.0]
        } else {
            vec![1.0, 0.0, 1.0]
        };
        let mut free = vec![true; k];
        let (mut value, mut iterations, mut converged) =
            self.optimise(&problem, &mut theta, &free)?;
        canonical_signs(&mut theta, q);
        for &j in diagonal {
            if theta[j].abs() >= SINGULAR {
                continue;
            }
            let mut candidate = theta.clone();
            candidate[j] = 0.0;
            let mut candidate_free = free.clone();
            candidate_free[j] = false;
            let (v, it, c) = self.optimise(&problem, &mut candidate, &candidate_free)?;
            iterations += it;
            canonical_signs(&mut candidate, q);
            if v <= value + 1e-10 * value.abs().max(1.0) {
                theta = candidate;
                free = candidate_free;
                value = v;
                converged = c;
            }
        }
        let mut fit = problem.at(&theta)?;
        fit.diagnostics = bind::diagnostics(*self.get_policy(), Some((converged, iterations)));
        Ok(self.label(fit, data))
    }

    /// `fit` with the names, rows, groups and specification of `data` and
    /// `self`.
    fn label(&self, mut fit: LmmFit, data: &MixedData<'_>) -> LmmFit {
        fit.names = data.term_names();
        fit.n_rows = data.n_rows();
        fit.spec = self.clone();
        fit
    }

    /// The fit at a given $\theta$, with $\beta$, $\sigma$ and everything else at their
    /// profiled values, as `lme4` reports them for a model whose optimiser
    /// returned $\theta$. The fit has no convergence in its diagnostics, since
    /// nothing was optimised.
    ///
    /// # Errors
    ///
    /// As [`Lmm::fit_data`] for the data, and [`Error::Input`] when `theta`
    /// does not have 1 entry (no slope) or 3 (a slope), or has one that is
    /// not finite.
    pub fn evaluate_data(&self, data: &MixedData<'_>, theta: &[f64]) -> Result<LmmFit, Error> {
        let problem = Problem::new(data, *self.get_criterion())?;
        let k = problem.q * (problem.q + 1) / 2;
        check::same_length("theta", k, theta.len())?;
        check::finite("theta", theta)?;
        let mut fit = problem.at(theta)?;
        fit.diagnostics = bind::diagnostics(*self.get_policy(), None);
        Ok(self.label(fit, data))
    }

    /// Minimises the criterion over the free entries of `theta`, in place,
    /// returning the criterion, the iterations and whether BFGS converged.
    fn optimise(
        &self,
        problem: &Problem<'_>,
        theta: &mut [f64],
        free: &[bool],
    ) -> Result<(f64, usize, bool), Error> {
        let index: Vec<usize> = (0..theta.len()).filter(|&j| free[j]).collect();
        let nu = problem.nu();
        if index.is_empty() {
            let e = problem.evaluate(theta, false)?;
            return Ok((e.criterion, 0, true));
        }
        let fixed = theta.to_vec();
        let full = |point: &[f64]| {
            let mut t = fixed.clone();
            for (&j, &v) in index.iter().zip(point) {
                t[j] = v;
            }
            t
        };
        // A search that stops short is finished by the Newton steps of
        // `polish`, which decide whether the fit converged.
        let bfgs = Bfgs::new()
            .max_iterations(*self.get_max_iterations())
            .gradient_tolerance(*self.get_tolerance())
            .policy(FitPolicy::strict().accept_non_convergence());
        let start: Vec<f64> = index.iter().map(|&j| theta[j]).collect();
        let result = bfgs.minimise(
            &start,
            |point| match problem.evaluate(&full(point), true) {
                Ok(e) => (
                    e.criterion / nu,
                    index.iter().map(|&j| e.gradient[j] / nu).collect(),
                ),
                Err(_) => (f64::INFINITY, vec![0.0; index.len()]),
            },
            None,
        );
        let minimum = result.map_err(|_| Error::NotFiniteStart)?;
        for (&j, &v) in index.iter().zip(&minimum.x) {
            theta[j] = v;
        }
        let converged = self.polish(problem, theta, &index)?;
        let value = problem.evaluate(theta, false)?.criterion;
        Ok((value, minimum.iterations, converged))
    }

    /// Newton steps on the free entries `index` of `theta`, with the Hessian
    /// from central differences of the gradient, until the step is below the
    /// tolerance, which is then not taken. A step is taken only when it
    /// lowers the norm of the gradient. Returns whether the step fell below
    /// the tolerance.
    fn polish(
        &self,
        problem: &Problem<'_>,
        theta: &mut [f64],
        index: &[usize],
    ) -> Result<bool, Error> {
        let k = index.len();
        let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
        let mut gradient: Vec<f64> = {
            let e = problem.evaluate(theta, true)?;
            index.iter().map(|&j| e.gradient[j]).collect()
        };
        for _ in 0..8 {
            let mut hessian = vec![0.0; k * k];
            for (a, &j) in index.iter().enumerate() {
                let h = 1e-5 * theta[j].abs().max(1.0);
                let mut plus = theta.to_vec();
                let mut minus = theta.to_vec();
                plus[j] += h;
                minus[j] -= h;
                let gp = problem.evaluate(&plus, true)?.gradient;
                let gm = problem.evaluate(&minus, true)?.gradient;
                for (b, &l) in index.iter().enumerate() {
                    hessian[a * k + b] = (gp[l] - gm[l]) / (2.0 * h);
                }
            }
            let Some(factor) = cholesky_lower(&hessian, k, Pivot::Strict) else {
                return Ok(false);
            };
            let mut step = gradient.clone();
            cholesky_solve(&factor, k, &mut step)?;
            let scale = norm(&index.iter().map(|&j| theta[j]).collect::<Vec<_>>()).max(1.0);
            if norm(&step) <= *self.get_tolerance() * scale {
                return Ok(true);
            }
            let mut trial = theta.to_vec();
            for (&j, s) in index.iter().zip(&step) {
                trial[j] -= s;
            }
            let e = problem.evaluate(&trial, true)?;
            let next: Vec<f64> = index.iter().map(|&j| e.gradient[j]).collect();
            if norm(&next).partial_cmp(&norm(&gradient)) != Some(std::cmp::Ordering::Less) {
                return Ok(false);
            }
            theta.copy_from_slice(&trial);
            gradient = next;
        }
        Ok(false)
    }
}

/// Makes the diagonal of $\Lambda$ non-negative by changing the signs of its
/// columns, which leaves $\Lambda \Lambda^\top$ unchanged.
fn canonical_signs(theta: &mut [f64], q: usize) {
    if theta[0] < 0.0 {
        theta[0] = -theta[0];
        if q == 2 {
            theta[1] = -theta[1];
        }
    }
    if q == 2 && theta[2] < 0.0 {
        theta[2] = -theta[2];
    }
}

/// $\Lambda$, row-major $q \times q$ in the first $q^2$ entries.
fn lambda(theta: &[f64], q: usize) -> [f64; 4] {
    if q == 1 {
        [theta[0], 0.0, 0.0, 0.0]
    } else {
        [theta[0], 0.0, theta[1], theta[2]]
    }
}

/// The positions $(a, b)$ in $\Lambda$ of the entries of $\theta$, from 0.
const POSITIONS: [(usize, usize); 3] = [(0, 0), (1, 0), (1, 1)];

/// The criterion and the profiled quantities at one $\theta$.
struct Evaluation {
    criterion: f64,
    gradient: Vec<f64>,
    beta: Vec<f64>,
    /// The lower factor of $M$.
    r: Vec<f64>,
    /// $\sum_i \log \lvert A_i \rvert$.
    log_det: f64,
}

/// The data of a fit reduced to the sums it needs.
struct Problem<'a> {
    n: usize,
    p: usize,
    q: usize,
    reml: bool,
    x: MatRef<'a, f64>,
    /// $y$ less the offset.
    y: Vec<f64>,
    slope: Option<&'a [f64]>,
    w: Vec<f64>,
    groups: Groups,
    /// $S_i$, $G$ blocks of $q \times q$.
    s: Vec<f64>,
    /// $F_i$, $G$ blocks of $q \times p$.
    f: Vec<f64>,
    /// $g_i$, $G$ blocks of $q$.
    g: Vec<f64>,
    sxx: Vec<f64>,
    sxy: Vec<f64>,
    yy: f64,
    log_w: f64,
}

/// The Cholesky factor of a $q \times q$ matrix, $q$ at most 2, row-major with
/// stride `q`.
#[inline]
fn cholesky_q(t: &[f64; 4], q: usize) -> [f64; 4] {
    if q == 1 {
        return [t[0].sqrt(), 0.0, 0.0, 0.0];
    }
    let l00 = t[0].sqrt();
    let l10 = t[2] / l00;
    let l11 = (t[3] - l10 * l10).sqrt();
    [l00, 0.0, l10, l11]
}

/// $L^{-1} b$ for a $q \times q$ lower factor, in place.
#[inline]
fn forward_q(l: &[f64; 4], q: usize, b: &mut [f64]) {
    b[0] /= l[0];
    if q == 2 {
        b[1] = (b[1] - l[2] * b[0]) / l[3];
    }
}

/// $L^{-\top} b$ for a $q \times q$ lower factor, in place.
#[inline]
fn backward_q(l: &[f64; 4], q: usize, b: &mut [f64]) {
    if q == 2 {
        b[1] /= l[3];
        b[0] = (b[0] - l[2] * b[1]) / l[0];
    } else {
        b[0] /= l[0];
    }
}

/// Per-cluster quantities at one $\theta$.
struct Cluster {
    /// The factor of $A_i$.
    l: [f64; 4],
    /// $c_i$.
    c: [f64; 2],
}

impl<'a> Problem<'a> {
    fn new(data: &MixedData<'a>, criterion: Criterion) -> Result<Self, Error> {
        let (x, y, slope, offset) = (data.x(), data.y(), data.slope(), data.offset());
        let (n, p) = (x.nrows(), x.ncols());
        check_size(n, p)?;
        let w: Vec<f64> = match data.weights() {
            Some(weights) => {
                check::positive_weights("weights", weights)?;
                weights.to_vec()
            }
            None => vec![1.0; n],
        };
        let y: Vec<f64> = match offset {
            Some(o) => y.iter().zip(o).map(|(a, b)| a - b).collect(),
            None => y.to_vec(),
        };
        let q = if slope.is_some() { 2 } else { 1 };
        let groups = Groups::new(data.groups());
        let count = groups.count();

        let gram = weighted_gram(x, &w).map_err(|_| Error::RankDeficient)?;
        let sxx: Vec<f64> = (0..p * p).map(|k| gram[(k / p, k % p)]).collect();
        let xty = weighted_xtz(x, &w, &y).map_err(|_| Error::RankDeficient)?;
        let sxy: Vec<f64> = (0..p).map(|k| xty[(k, 0)]).collect();
        // R's QR rank test, a pivot below 1e-7 of its column's norm, on the
        // Cholesky factor of X'WX.
        let mut factor = sxx.clone();
        cholesky_lower_in_place(&mut factor, p, Pivot::Strict).ok_or(Error::RankDeficient)?;
        for k in 0..p {
            let pivot = factor[k * p + k];
            if pivot * pivot < 1e-14 * sxx[k * p + k] {
                return Err(Error::RankDeficient);
            }
        }
        let mut yy = 0.0;
        let mut log_w = 0.0;
        for i in 0..n {
            yy += w[i] * y[i] * y[i];
            log_w += math::ln(w[i]);
        }

        let mut s = vec![0.0; count * q * q];
        let mut f = vec![0.0; count * q * p];
        let mut g = vec![0.0; count * q];
        s.par_chunks_mut(BLOCK * q * q)
            .zip(f.par_chunks_mut(BLOCK * q * p))
            .zip(g.par_chunks_mut(BLOCK * q))
            .enumerate()
            .for_each(|(block, ((s, f), g))| {
                let first = block * BLOCK;
                for local in 0..s.len() / (q * q) {
                    let c = first + local;
                    let (s, f, g) = (
                        &mut s[local * q * q..(local + 1) * q * q],
                        &mut f[local * q * p..(local + 1) * q * p],
                        &mut g[local * q..(local + 1) * q],
                    );
                    for &row in &groups.rows[groups.starts[c]..groups.starts[c + 1]] {
                        let wr = w[row];
                        let z = [1.0, slope.map_or(0.0, |t| t[row])];
                        for a in 0..q {
                            let wz = wr * z[a];
                            for b in 0..q {
                                s[a * q + b] += wz * z[b];
                            }
                            g[a] += wz * y[row];
                            for col in 0..p {
                                f[a * p + col] += wz * x[(row, col)];
                            }
                        }
                    }
                }
            });
        Ok(Self {
            n,
            p,
            q,
            reml: criterion == Criterion::Reml,
            x,
            y,
            slope,
            w,
            groups,
            s,
            f,
            g,
            sxx,
            sxy,
            yy,
            log_w,
        })
    }

    /// $\nu$: $n$ for ML, $n - p$ for REML.
    fn nu(&self) -> f64 {
        if self.reml {
            (self.n - self.p) as f64
        } else {
            self.n as f64
        }
    }

    /// $A_i$'s factor and $c_i$, with $C_i$ written to `cmat` ($q \times p$), for
    /// $q$ = `Q`.
    fn cluster<const Q: usize>(&self, i: usize, lam: &[f64; 4], cmat: &mut [f64]) -> Cluster {
        let (q, p) = (Q, self.p);
        let s = &self.s[i * q * q..(i + 1) * q * q];
        let f = &self.f[i * q * p..(i + 1) * q * p];
        let g = &self.g[i * q..(i + 1) * q];
        let mut t = [0.0; 4];
        for a in 0..q {
            for b in 0..q {
                let mut v = 0.0;
                for c in 0..q {
                    for d in 0..q {
                        v += lam[c * q + a] * s[c * q + d] * lam[d * q + b];
                    }
                }
                t[a * q + b] = v + if a == b { 1.0 } else { 0.0 };
            }
        }
        let l = cholesky_q(&t, q);
        let mut c = [0.0; 2];
        for a in 0..q {
            let mut v = 0.0;
            for d in 0..q {
                v += lam[d * q + a] * g[d];
            }
            c[a] = v;
        }
        forward_q(&l, q, &mut c);
        let mut column = [0.0; 2];
        for col in 0..p {
            for a in 0..q {
                let mut v = 0.0;
                for d in 0..q {
                    v += lam[d * q + a] * f[d * p + col];
                }
                column[a] = v;
            }
            forward_q(&l, q, &mut column);
            for a in 0..q {
                cmat[a * p + col] = column[a];
            }
        }
        Cluster { l, c }
    }

    /// The criterion at `theta`, with its gradient when `gradient` is set.
    fn evaluate(&self, theta: &[f64], gradient: bool) -> Result<Evaluation, Error> {
        if self.q == 1 {
            self.evaluate_with::<1>(theta, gradient)
        } else {
            self.evaluate_with::<2>(theta, gradient)
        }
    }

    /// [`Problem::evaluate`] for $q$ = `Q`, so that the loops over the random
    /// effects have a fixed length.
    fn evaluate_with<const Q: usize>(
        &self,
        theta: &[f64],
        gradient: bool,
    ) -> Result<Evaluation, Error> {
        let (q, p, count) = (Q, self.p, self.groups.count());
        let lam = lambda(theta, q);
        let blocks = count.div_ceil(BLOCK);
        // Σ ln|A_i|, Σ C_i'C_i (lower triangle), Σ C_i'c_i, Σ c_i'c_i.
        let parts: Vec<(f64, Vec<f64>, Vec<f64>, f64)> = (0..blocks)
            .into_par_iter()
            .map(|b| {
                let mut log_det = 0.0;
                let mut ctc = vec![0.0; p * p];
                let mut ctv = vec![0.0; p];
                let mut cc = 0.0;
                let mut cmat = vec![0.0; q * p];
                for i in b * BLOCK..((b + 1) * BLOCK).min(count) {
                    let cl = self.cluster::<Q>(i, &lam, &mut cmat);
                    for a in 0..q {
                        log_det += 2.0 * math::ln(cl.l[a * q + a]);
                        cc += cl.c[a] * cl.c[a];
                    }
                    for (j, total) in ctv.iter_mut().enumerate() {
                        let mut v = 0.0;
                        for a in 0..q {
                            v += cmat[a * p + j] * cl.c[a];
                        }
                        *total += v;
                        for (k, entry) in ctc[j * p..=j * p + j].iter_mut().enumerate() {
                            let mut v = 0.0;
                            for a in 0..q {
                                v += cmat[a * p + j] * cmat[a * p + k];
                            }
                            *entry += v;
                        }
                    }
                }
                (log_det, ctc, ctv, cc)
            })
            .collect();
        let mut log_det = 0.0;
        let mut m_mat = self.sxx.clone();
        let mut m = self.sxy.clone();
        let mut r2 = self.yy;
        for (ld, ctc, ctv, cc) in &parts {
            log_det += ld;
            for j in 0..p {
                m[j] -= ctv[j];
                for k in 0..=j {
                    m_mat[j * p + k] -= ctc[j * p + k];
                }
            }
            r2 -= cc;
        }
        // The factor reads only the lower triangle, and takes its place.
        cholesky_lower_in_place(&mut m_mat, p, Pivot::Strict).ok_or(Error::RankDeficient)?;
        let r = m_mat;
        let mut beta = m.clone();
        cholesky_solve(&r, p, &mut beta)?;
        for j in 0..p {
            r2 -= m[j] * beta[j];
        }
        let criterion = self.criterion(log_det, &r, r2)?;
        let k = q * (q + 1) / 2;
        let mut grad = vec![0.0; k];
        if gradient {
            let parts: Vec<[f64; 9]> = (0..blocks)
                .into_par_iter()
                .map(|b| {
                    let mut acc = [0.0; 9];
                    let mut cmat = vec![0.0; q * p];
                    let mut y_col = vec![0.0; p * q];
                    for i in b * BLOCK..((b + 1) * BLOCK).min(count) {
                        self.gradient_terms::<Q>(
                            i, &lam, &beta, &r, &mut cmat, &mut y_col, &mut acc,
                        )?;
                    }
                    Ok(acc)
                })
                .collect::<Result<_, Error>>()?;
            let mut acc = [0.0; 9];
            for part in &parts {
                for (a, v) in acc.iter_mut().zip(part) {
                    *a += v;
                }
            }
            let nu = self.nu();
            for kk in 0..k {
                grad[kk] = acc[kk] + nu / r2 * acc[3 + kk];
                if self.reml {
                    grad[kk] += acc[6 + kk];
                }
            }
        }
        Ok(Evaluation {
            criterion,
            gradient: grad,
            beta,
            r,
            log_det,
        })
    }

    /// The criterion from $\sum_i \log \lvert A_i \rvert$, the factor of $M$ and $r^2$.
    fn criterion(&self, log_det: f64, r: &[f64], r2: f64) -> Result<f64, Error> {
        let nu = self.nu();
        let mut d =
            log_det + nu * (1.0 + math::ln(2.0 * std::f64::consts::PI * r2 / nu)) - self.log_w;
        if self.reml {
            d += log_det_from_cholesky(r, self.p)?;
        }
        Ok(d)
    }

    /// Adds cluster $i$'s terms of the three gradient sums to `acc`: entries
    /// `0..3` for $\sum_i \log \lvert A_i \rvert$, `3..6` for $r^2$ and `6..9` for
    /// $\log \lvert M \rvert$, for $q$ = `Q`.
    fn gradient_terms<const Q: usize>(
        &self,
        i: usize,
        lam: &[f64; 4],
        beta: &[f64],
        r: &[f64],
        cmat: &mut [f64],
        y_col: &mut [f64],
        acc: &mut [f64; 9],
    ) -> Result<(), Error> {
        let (q, p) = (Q, self.p);
        let cl = self.cluster::<Q>(i, lam, cmat);
        let s = &self.s[i * q * q..(i + 1) * q * q];
        let f = &self.f[i * q * p..(i + 1) * q * p];
        let g = &self.g[i * q..(i + 1) * q];
        // u = L^{-T} (c - C β), e = g - F β, v = e - S Λ u.
        let mut u = [0.0; 2];
        let mut e = [0.0; 2];
        for a in 0..q {
            let (mut cb, mut fb) = (0.0, 0.0);
            for j in 0..p {
                cb += cmat[a * p + j] * beta[j];
                fb += f[a * p + j] * beta[j];
            }
            u[a] = cl.c[a] - cb;
            e[a] = g[a] - fb;
        }
        backward_q(&cl.l, q, &mut u);
        let mut lu = [0.0; 2];
        for a in 0..q {
            for b in 0..q {
                lu[a] += lam[a * q + b] * u[b];
            }
        }
        let mut v = [0.0; 2];
        for a in 0..q {
            let mut slu = 0.0;
            for b in 0..q {
                slu += s[a * q + b] * lu[b];
            }
            v[a] = e[a] - slu;
        }
        // B = A^{-1} Λ', column by column: B e_b = A^{-1} (row b of Λ).
        let mut bm = [0.0; 4];
        for col in 0..q {
            let mut rhs = [0.0; 2];
            for a in 0..q {
                rhs[a] = lam[col * q + a];
            }
            forward_q(&cl.l, q, &mut rhs);
            backward_q(&cl.l, q, &mut rhs);
            for a in 0..q {
                bm[a * q + col] = rhs[a];
            }
        }
        let bs = mul(&bm, s, q);
        let k = q * (q + 1) / 2;
        for (kk, &(a, b)) in POSITIONS.iter().take(k).enumerate() {
            acc[kk] += 2.0 * bs[b * q + a];
            acc[3 + kk] -= 2.0 * v[a] * u[b];
        }
        if self.reml {
            // Q = F M^{-1} F' = Y'Y with Y = R^{-1} F'.
            for a in 0..q {
                let column = &mut y_col[a * p..(a + 1) * p];
                column.copy_from_slice(&f[a * p..(a + 1) * p]);
                forward_solve(r, p, column)?;
            }
            let mut qm = [0.0; 4];
            for a in 0..q {
                for b in 0..q {
                    let mut v = 0.0;
                    for j in 0..p {
                        v += y_col[a * p + j] * y_col[b * p + j];
                    }
                    qm[a * q + b] = v;
                }
            }
            let bq = mul(&bm, &qm, q);
            let mut bt = [0.0; 4];
            for a in 0..q {
                for b in 0..q {
                    bt[a * q + b] = bm[b * q + a];
                }
            }
            let kmat = mul(&bq, &bt, q);
            let slam = mul(s, lam, q);
            let sk = mul(&slam, &kmat, q);
            for (kk, &(a, b)) in POSITIONS.iter().take(k).enumerate() {
                acc[6 + kk] += -2.0 * bq[b * q + a] + 2.0 * sk[a * q + b];
            }
        }
        Ok(())
    }

    /// Everything a fit reports, at `theta`.
    fn at(&self, theta: &[f64]) -> Result<LmmFit, Error> {
        if self.q == 1 {
            self.at_with::<1>(theta)
        } else {
            self.at_with::<2>(theta)
        }
    }

    /// [`Problem::at`] for $q$ = `Q`.
    fn at_with<const Q: usize>(&self, theta: &[f64]) -> Result<LmmFit, Error> {
        let (n, p, q, count) = (self.n, self.p, Q, self.groups.count());
        let e = self.evaluate(theta, true)?;
        let lam = lambda(theta, q);
        // Modes, their unscaled conditional covariances, and ||u||².
        let mut modes = vec![0.0; count * q];
        let mut covariances = vec![0.0; count * q * q];
        let uu_parts: Vec<f64> = modes
            .par_chunks_mut(BLOCK * q)
            .zip(covariances.par_chunks_mut(BLOCK * q * q))
            .enumerate()
            .map(|(block, (modes, covs))| {
                let mut cmat = vec![0.0; q * p];
                let mut uu = 0.0;
                for local in 0..modes.len() / q {
                    let i = block * BLOCK + local;
                    let cl = self.cluster::<Q>(i, &lam, &mut cmat);
                    let mut u = [0.0; 2];
                    for a in 0..q {
                        let mut cb = 0.0;
                        for j in 0..p {
                            cb += cmat[a * p + j] * e.beta[j];
                        }
                        u[a] = cl.c[a] - cb;
                    }
                    backward_q(&cl.l, q, &mut u);
                    for a in 0..q {
                        uu += u[a] * u[a];
                        let mut b = 0.0;
                        for c in 0..q {
                            b += lam[a * q + c] * u[c];
                        }
                        modes[local * q + a] = b;
                    }
                    // Λ A^{-1} Λ' = (L^{-1} Λ')' (L^{-1} Λ').
                    let mut h = [0.0; 4];
                    for col in 0..q {
                        let mut rhs = [0.0; 2];
                        for a in 0..q {
                            rhs[a] = lam[col * q + a];
                        }
                        forward_q(&cl.l, q, &mut rhs);
                        for a in 0..q {
                            h[a * q + col] = rhs[a];
                        }
                    }
                    for a in 0..q {
                        for b in 0..q {
                            let mut v = 0.0;
                            for c in 0..q {
                                v += h[c * q + a] * h[c * q + b];
                            }
                            covs[local * q * q + a * q + b] = v;
                        }
                    }
                }
                uu
            })
            .collect();
        let mut r2 = 0.0;
        for v in &uu_parts {
            r2 += v;
        }
        // The weighted residual sum of squares, cluster by cluster.
        let mut fitted = vec![0.0; n];
        let beta_col = epistat_linalg::Mat::from_fn(p, 1, |j, _| e.beta[j]);
        matvec_into(&mut fitted, self.x, beta_col.as_ref());
        let blocks = count.div_ceil(BLOCK);
        let rss_parts: Vec<f64> = (0..blocks)
            .into_par_iter()
            .map(|b| {
                let mut rss = 0.0;
                for i in b * BLOCK..((b + 1) * BLOCK).min(count) {
                    for &row in &self.groups.rows[self.groups.starts[i]..self.groups.starts[i + 1]]
                    {
                        let mut mean = fitted[row] + modes[i * q];
                        if let Some(t) = self.slope {
                            mean += modes[i * q + 1] * t[row];
                        }
                        let res = self.y[row] - mean;
                        rss += self.w[row] * res * res;
                    }
                }
                rss
            })
            .collect();
        for v in &rss_parts {
            r2 += v;
        }
        let criterion = self.criterion(e.log_det, &e.r, r2)?;
        let sigma2 = r2 / self.nu();
        let inverse = cholesky_inverse(&e.r, p)?;
        let beta_covariance: Vec<f64> = inverse.iter().map(|v| sigma2 * v).collect();
        for v in &mut covariances {
            *v *= sigma2;
        }
        let mut random_covariance = vec![0.0; q * q];
        for a in 0..q {
            for b in 0..q {
                let mut v = 0.0;
                for c in 0..q {
                    v += lam[a * q + c] * lam[b * q + c];
                }
                random_covariance[a * q + b] = sigma2 * v;
            }
        }
        let icc = (q == 1).then(|| {
            let t2 = theta[0] * theta[0];
            t2 / (1.0 + t2)
        });
        let singular = theta[0] == 0.0 || (q == 2 && theta[2] == 0.0);
        Ok(LmmFit {
            coefficients: e.beta,
            covariance: covariance(p, &beta_covariance)?,
            sigma: sigma2.sqrt(),
            theta: theta.to_vec(),
            random_covariance: covariance(q, &random_covariance)?,
            criterion,
            log_likelihood: -criterion / 2.0,
            gradient: e.gradient,
            groups: crate::bind::integer_labels(&self.groups.labels),
            modes,
            mode_covariances: covariances,
            icc,
            singular,
            names: Vec::new(),
            n_rows: 0,
            diagnostics: Diagnostics::default(),
            spec: Lmm::new(),
            coding: None,
        })
    }
}

/// The product of two $q \times q$ row-major matrices.
#[inline]
fn mul(a: &[f64], b: &[f64], q: usize) -> [f64; 4] {
    let mut out = [0.0; 4];
    for i in 0..q {
        for j in 0..q {
            let mut v = 0.0;
            for k in 0..q {
                v += a[i * q + k] * b[k * q + j];
            }
            out[i * q + j] = v;
        }
    }
    out
}

/// A design with columns and more rows than columns.
pub(crate) fn check_size(rows: usize, coefficients: usize) -> Result<(), Error> {
    check::non_empty("the columns of x", coefficients)?;
    if rows <= coefficients {
        return Err(InputError::TooFew {
            what: "rows, more than the coefficients",
            found: rows,
            needed: coefficients + 1,
        }
        .into());
    }
    Ok(())
}

/// The covariance of side `dim` with the row-major `values`, an entry that is
/// not finite undefined.
pub(crate) fn covariance(dim: usize, values: &[f64]) -> Result<Covariance, Error> {
    let values = values.iter().map(|v| v.is_finite().then_some(*v)).collect();
    Ok(Covariance::new(dim, values)?)
}
