//! Shared log-normal frailty Cox models, as `coxme::coxme` with one random
//! intercept, `Surv(t, d) ~ x + (1 | cluster)`.
//!
//! # The model
//!
//! Row $j$ of cluster $i$ has the hazard $h_0(t) \exp(x_j^\top \beta + o_j + b_i)$,
//! where the log frailties $b_i$ are independent normal with mean 0 and
//! variance $\sigma^2$, shared by the rows of the cluster \[1\] \[2\]. The
//! estimands are the coefficients $\beta$, conditional on the cluster, and
//! $\sigma^2$. Clusters are the cluster
//! column of the [`SurvData`], which is required. Strata give each stratum
//! its own $h_0$ with the log frailties shared across strata, entry times make
//! rows (start, stop] intervals of a counting process, and case weights and an
//! offset enter as in [`Cox::fit`](crate::cox::Cox::fit).
//!
//! # Penalised partial likelihood
//!
//! At a given $\sigma^2$ the fit maximises
//!
//! $$
//! \mathrm{PPL}(\beta, b) = l(\beta, b) - \frac{b^\top b}{2 \sigma^2},
//! $$
//!
//! with $l$ the Cox partial log likelihood (Breslow or Efron) with linear
//! predictor $x_j^\top \beta + o_j + b_{i(j)}$ \[2\] \[3\]. $l$ does not change when
//! the same constant is added to every $b_i$, and the penalty is smallest when
//! the $b_i$ have mean 0, so after every step they are shifted to mean 0,
//! where the maximum lies. The score, the information and the Newton
//! iteration are those of the gamma frailty in [`crate::frailty`], with the
//! penalty's gradient $-b_i / \sigma^2$ and curvature $1 / \sigma^2$ in place of
//! the gamma's: Newton's method on all $p + G$ parameters, its step solved by
//! conjugate gradients preconditioned by the information with its frailty
//! block replaced by the diagonal, so that no $G \times G$ matrix is formed.
//!
//! # The Laplace approximation
//!
//! The likelihood of $\beta$ and $\sigma^2$ integrates the partial likelihood
//! over the normal density of $b$. Replacing $\mathrm{PPL}$ by its second-order Taylor
//! series in $b$ about the maximum $(\hat\beta, \hat b)$ gives the integrated
//! partial log likelihood of `coxme` \[4\] \[5\],
//!
//! $$
//! \begin{aligned}
//! \mathrm{IPL}(\sigma^2) &= \mathrm{PPL}(\hat\beta, \hat b) - \frac{G}{2} \log\sigma^2 - \frac12 \log\det H_{bb} \cr
//! &= \mathrm{PPL}(\hat\beta, \hat b) - \frac12 \log\det(I + \sigma^2 I_{bb}),
//! \end{aligned}
//! $$
//!
//! with $H_{bb} = I_{bb} + I / \sigma^2$ the frailty block of the information of
//! $\mathrm{PPL}$ and $I_{bb}$ that of $l$. The second form has no cancellation as
//! $\sigma^2$ goes to 0, where $\mathrm{IPL}$ is the Cox partial log likelihood. It is
//! `coxme`'s `Integrated` log likelihood; $\mathrm{PPL}$ is its `Penalized` one and
//! $l$ its `Fitted` one.
//!
//! # The log determinant
//!
//! With the notation of [`crate::frailty`], the frailty block of $l$ is
//!
//! $$
//! I_{bb} = \Delta - F, \qquad
//! F = \sum_t \bigl( k_1 R R^\top - k_2 (R E^\top + E R^\top) + k_3 E E^\top \bigr),
//! $$
//!
//! $\Delta$ diagonal and $R = R(t)$, $E = E(t)$ the vectors of the clusters'
//! risk-set totals and event totals at event time $t$. The $2 \times 2$ matrix
//! $\begin{pmatrix} k_1 & -k_2 \cr -k_2 & k_3 \end{pmatrix}$ is positive semidefinite, so
//! $F = A A^\top$ with one
//! column $\sqrt{k_1} R - (k_2 / \sqrt{k_1}) E$ per event time and a second,
//! $\sqrt{k_3 - k_2^2 / k_1} E$, at a time of tied events with Efron's
//! approximation; with $T^{\prime}$ columns in all, $F$ has rank at most $T^{\prime}$. Of
//! the two dense forms the smaller is factorised by Cholesky:
//!
//! $$
//! \begin{aligned}
//! G \le T^{\prime}: &\quad \log\det(I + \sigma^2 I_{bb}), \text{ the } G \times G \text{ matrix formed one column at a time} \cr
//! G > T^{\prime}: &\quad \log\det D + \log\det(I - \sigma^2 A^\top D^{-1} A), \qquad D = I + \sigma^2 \Delta,
//! \end{aligned}
//! $$
//!
//! the second by the matrix determinant lemma \[6\]. The $G \times G$ matrix
//! is formed one column at a time, each column a sweep over the rows and the
//! event times, at $O(G (n + T))$. In the $T^{\prime} \times T^{\prime}$ matrix, entry $(r, c)$
//! is a sum over the clusters of products of their risk and event totals at
//! the event times of the two columns. A cluster's risk total changes only
//! where one of its rows leaves or enters the risk sets, so each pair of its
//! changes adds its product over a rectangle of pairs of event times, and
//! the matrix is the two-dimensional prefix sums of those products, at
//! $O(\sum_i c_i^2 + T^2)$ with $c_i$ the number of event times at which the
//! risk total of cluster $i$ changes, at most twice its rows and at most
//! $T$. Either matrix, of side $m = \min(G, T^{\prime})$, is factorised in place by
//! a Cholesky factorisation in tiles at $m^3 / 3$ multiplications, with
//! memory $m^2$. With many clusters and many distinct event times the
//! exact determinant is the cost of the fit.
//! [`LogDeterminant::Diagonal`] keeps only the diagonal of $I_{bb}$, at $O(G)$.
//! This is `coxme`'s sparse approximation, which it uses for a grouping with
//! at least 50 levels, for the levels holding less than 2% of the rows; with
//! no level that large, the diagonal form reproduces `coxme`'s default fit.
//! The two forms differ little when clusters are small against the risk
//! sets.
//!
//! # The variance of the frailty
//!
//! [`Variance::Estimated`] maximises the criterion, $\mathrm{IPL}$ unless
//! [`Criterion::Restricted`] is asked for, over $\log\sigma^2$ by Brent's method ([`epistat_optim::brent`]), as the gamma frailty with Efron
//! ties does: from $\sigma^2 = 0$, 1 and $1/4$, by steps of factors of 4 until
//! the maximum is bracketed, down to about `4e-6`, where the estimate is 0
//! (`ThetaStatus::Boundary`), and up to `1e4` (`ThetaStatus::Unbounded`).
//! Each fit starts from the fit at the nearest $\sigma^2$ already fitted. The
//! profile-likelihood interval of $\sigma^2$ is the two roots of
//! $\mathrm{IPL}(\sigma^2) - \mathrm{IPL}(\hat\sigma^2) + q / 2$, $q$ the chi-square quantile on
//! one degree of freedom, and the likelihood ratio test of $\sigma^2 = 0$ uses
//! the 50:50 mixture of 0 and chi-square on one degree of freedom of Self and
//! Liang \[7\]. `coxme`'s own search, BFGS with a relative tolerance of
//! `1e-5`, is less precise; to reproduce a `coxme` fit, pass its variance as
//! [`Variance::Fixed`].
//!
//! When every cluster has one row, an estimate other than the boundary is an
//! error, as for the gamma frailty.
//!
//! # Restricted maximum likelihood
//!
//! [`Criterion::Restricted`] integrates the coefficients out
//! as well, with a flat prior, which takes the loss of degrees of freedom to
//! their estimation into account as REML does in the linear mixed model
//! \[8\]. The Laplace approximation is then taken in $(\beta, b)$ together,
//!
//! $$
//! \begin{aligned}
//! \mathrm{IPL}_ R(\sigma^2) &= \mathrm{PPL}(\hat\beta, \hat b) - \frac{G}{2} \log\sigma^2 - \frac12 \log\det H \cr
//! &= \mathrm{IPL}(\sigma^2) - \frac12 \log\det\bigl(A - B^\top H_{bb}^{-1} B\bigr),
//! \end{aligned}
//! $$
//!
//! with $H$ the whole information, $A$ its coefficient block and $B$ the
//! cross block. The Schur complement is the inverse of `covariance`, from
//! `p` conjugate gradient solves at each variance, or with the diagonal form
//! the factorised preconditioner. At a variance of 0 it is the information
//! of the Cox model. `coxme` has no such criterion; the tests compute it from
//! the factor of `H` that `coxme` returns. The search, the interval and the
//! test of a variance of 0 are those above, on $\mathrm{IPL}_ R$.
//!
//! # Covariance matrices
//!
//! `covariance` is the coefficient block of the inverse of the whole
//! information of $\mathrm{PPL}$, by $p$ conjugate gradient solves, `vcov` of `coxme`
//! when it does not use its sparse approximation, and `diagonal_covariance`
//! that with the frailty block replaced by its diagonal, `vcov` of `coxme`'s
//! default fit for many clusters. `frailty_variances` are the diagonal of the
//! frailty block of the inverse of the information in its diagonal form. All
//! condition on $\sigma^2$ and ignore its uncertainty.
//!
//! # Case weights
//!
//! With case weights `l` is the weighted partial log likelihood, as in
//! `coxme`, and $\mathrm{IPL}$ is then a criterion rather than a likelihood.
//!
//! # Results that are not numbers, and invalid input
//!
//! As for the gamma frailty: an aliased column has `None` for its coefficient
//! and its covariances, and a cluster whose rows all have weight zero has no
//! frailty. A missing cluster column, exact ties, a variance that is negative
//! or not finite, no event, and an information that is not positive definite
//! at a trial point are errors; under [`Variance::Estimated`] a
//! failure at a trial variance is [`Error::Frailty`], which names it.
//!
//! # Scale
//!
//! A fit at one $\sigma^2$ costs what the gamma frailty's does, $O(n p^2)$ per
//! Newton iteration and $O(n + G p)$ per conjugate gradient iteration, plus
//! the log determinant above. The work is serial and in a fixed order but
//! for the Cholesky factorisation of the exact log determinant, which runs
//! on the rayon pool in fixed tiles, each entry of the factor computed by
//! one thread in a fixed order, so the result does not depend on the number
//! of threads.
//!
//! # Agreement with R
//!
//! The tests compare with `coxme` 2.2.22 at fixed variances, with Breslow and
//! Efron ties, strata, entry times, offsets, case weights, a variance near 0
//! and up to 500 clusters, in its dense and its sparse form, with
//! `survival::coxph` with `frailty(cluster, distribution = "gaussian")` at a
//! fixed variance as a second reference for the penalised fit, and with
//! `optimize` on `coxme`'s integrated likelihood, and on the restricted
//! criterion computed from `coxme`'s factor of the information, for the
//! estimates.
//!
//! # Not built
//!
//! The Monte Carlo refinement of `coxme`'s
//! `refine.n`, its mixed rule that keeps the frequent levels of a grouping
//! dense, and more than one grouping or random slopes.
//!
//! # References
//!
//! 1. Hougaard P. Analysis of Multivariate Survival Data. New York: Springer;
//!    2000.
//! 2. Ripatti S, Palmgren J. Estimation of multivariate frailty models using
//!    penalized partial likelihood. Biometrics. 2000;56(4):1016-22.
//! 3. Therneau TM, Grambsch PM, Pankratz VS. Penalized survival models and
//!    frailty. J Comput Graph Stat. 2003;12(1):156-75.
//! 4. Tierney L, Kadane JB. Accurate approximations for posterior moments and
//!    marginal densities. J Am Stat Assoc. 1986;81(393):82-6.
//! 5. Therneau TM. Coxme and the Laplace approximation. Vignette of the R
//!    package coxme, version 2.2.
//! 6. Harville DA. Matrix Algebra From a Statistician's Perspective. New
//!    York: Springer; 1997. Section 18.1.
//! 7. Self SG, Liang KY. Asymptotic properties of maximum likelihood
//!    estimators and likelihood ratio tests under nonstandard conditions. J
//!    Am Stat Assoc. 1987;82(398):605-10.
//! 8. Harville DA. Bayesian inference for variance components using only
//!    error contrasts. Biometrika. 1974;61(2):383-5.

use epistat_core::role::Weights;
use epistat_core::{
    CodeOrder, Covariance, Diagnostics, Estimator, FitError, FitPolicy, Interval, Level, Missing,
    Table, WeightKind,
};
use epistat_linalg::MatRef;
use epistat_linalg::design::Terms;
use epistat_stats::dist::chi_square::sf as chi_square_sf;

use super::penalised::{Determinant, Failure};
use super::{
    BoundaryTest, Distribution, FrailtyMethod, Prepared, Problem, Search, ThetaInterval,
    ThetaStatus, check_iteration, check_offset, expand, failure, prepare, profile,
    profile_interval, sampling_refused, singletons, standard_errors,
};
use crate::bind::{self, Roles};
use crate::check::{check_lengths, refuse_non_finite_matrix};
use crate::covariance;
use crate::cox::CoxTies;
use crate::error::{Error, Result};
use crate::fitted::Naming;
use crate::surv::{Surv, SurvData};
use crate::timefix::TimeFix;

/// How the variance of the log frailty is chosen.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Variance {
    /// A given variance, finite and not negative. Zero is the Cox model.
    Fixed(f64),
    /// The maximum of the criterion on $\log\sigma^2$, to within
    /// [`LogNormalFrailty::variance_tolerance`].
    ///
    /// The maximum is located only to within that tolerance. A change in the
    /// last bits of any arithmetic in the fit, from another mathematical
    /// library, compiler or CPU, can make the search stop at another point
    /// inside it, and moves the estimate and every quantity fitted at it
    /// accordingly. Set a smaller tolerance where more digits must hold.
    Estimated,
}

/// The likelihood whose maximum estimates the variance.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Criterion {
    /// The integrated partial likelihood, `coxme`'s criterion.
    MaximumLikelihood,
    /// The integrated partial likelihood with the coefficients integrated out
    /// as well, REML.
    Restricted,
}

/// How the log determinant of the Laplace approximation is computed.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum LogDeterminant {
    /// The whole frailty block of the information, at $O(m^3)$ with $m$ the
    /// smaller of the number of clusters and of the columns of its low-rank
    /// part, plus the forming of the matrix described in the module
    /// documentation.
    Exact,
    /// Its diagonal only, at $O(G)$: `coxme`'s sparse approximation.
    Diagonal,
}

epistat_core::spec! {
    /// A Cox model with a shared log-normal frailty, R's
    /// `coxme(Surv(t, d) ~ x + (1 | id))`: the outcome, the terms, the
    /// column of the shared frailty, the strata, weights and offset by
    /// column name, how the variance is chosen and the controls of the fit.
    ///
    /// [`fit`](Self::fit) reads the roles from a [`Table`] and builds the
    /// design from [`terms`](Self::terms) without an intercept. A final fit
    /// that did not converge, or a criterion still rising at the largest
    /// variance tried, is refused with the fit inside the error unless
    /// [`policy`](Self::policy) accepts non-convergence.
    /// [`fit_data`](Self::fit_data) fits a design built by the caller on a
    /// [`SurvData`] whose cluster column holds the frailty groups.
    #[derive(Clone, Debug, PartialEq)]
    pub struct LogNormalFrailty {
        required {
            /// The outcome: the exit time, the entry time for delayed entry,
            /// and the event status.
            surv / get_surv: Surv, r "formula";
            /// The column of the groups that share a frailty, `id` of
            /// `(1 | id)`.
            frailty / get_frailty: String as into, r "formula";
        }
        optional {
            /// The covariates, built into the design without an intercept.
            terms / get_terms: Terms as into = Terms::new(), r "formula";
            /// Breslow or Efron; exact ties are refused.
            ties / get_ties: CoxTies = CoxTies::Efron, r "ties";
            /// The rule that makes nearly equal times equal.
            timefix / get_timefix: TimeFix = TimeFix::default(), r _;
            /// How the variance is chosen.
            variance / get_variance: Variance = Variance::Estimated, r "vfixed";
            /// The criterion that is reported and, for
            /// [`Variance::Estimated`], maximised.
            criterion / get_criterion: Criterion = Criterion::MaximumLikelihood, r _;
            /// How the log determinant is computed.
            log_determinant / get_log_determinant: LogDeterminant = LogDeterminant::Exact, r "sparse";
            /// The Newton iteration has converged when the decrement
            /// $U^\top H^{-1} U$ is at most this; positive.
            tolerance / get_tolerance: f64 = 1e-10, r _;
            /// The most Newton trial points at one variance.
            max_iterations / get_max_iterations: usize = 50, r _;
            /// The tolerance on $\log\sigma^2$ of Brent's method.
            variance_tolerance / get_variance_tolerance: f64 = 1e-6, r _;
            /// Whether the profile-likelihood interval of the variance is
            /// given when it is estimated.
            variance_interval / get_variance_interval: ThetaInterval = ThetaInterval::Profile, r _;
            /// What the fit accepts of a result it flags: non-convergence is
            /// refused unless accepted here.
            policy / get_policy: FitPolicy = FitPolicy::strict(), r _;
            /// The level of every interval the fit reports.
            level / get_level: Level = Level::P95, r _;
            /// What a null in a column a role or term reads does.
            missing / get_missing: Missing = Missing::Error, r "na.action";
            /// The order in which the frailty and strata roles number their
            /// labels.
            code_order / get_code_order: CodeOrder = CodeOrder::Natural, r _;
        }
        maybe {
            /// The event code to model, required when the event column has
            /// several codes.
            cause / get_cause: u32, r _;
            /// The column of the strata, each with its own baseline hazard.
            strata / get_strata: String as into, r "strata";
            /// The column of the case weights and what they mean. Sampling
            /// weights are refused.
            weights / get_weights: Weights as into, r "weights";
            /// The column of the offset, added to the linear predictor.
            offset / get_offset: String as into, r "offset";
        }
    }
}

impl LogNormalFrailty {
    fn roles(&self) -> Roles<'_> {
        Roles {
            surv: Some(self.get_surv()),
            weights: self.get_weights(),
            offset: self.get_offset().map(String::as_str),
            strata: self.get_strata().map(String::as_str),
            cluster: Some(self.get_frailty()),
            cluster_role: "frailty",
            order: *self.get_code_order(),
            terms: Some(self.get_terms()),
            ..Roles::default()
        }
    }

    /// Fits the model to `data`, with the coefficients named by the design.
    /// See the [module documentation](self) for the method.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] with the fit when the final fit did not
    /// converge or the variance is unbounded, unless the
    /// [`policy`](Self::policy) accepts non-convergence.
    /// [`FitError::Failed`] for a role that is not set, a column that is
    /// missing, of the wrong kind or null, a design that cannot be built,
    /// and the errors of [`fit_data`](Self::fit_data).
    pub fn fit(
        &self,
        data: &Table<'_>,
    ) -> core::result::Result<LogNormalFit, FitError<LogNormalFit, Error>> {
        self.fit_counted(data, None)
    }

    fn fit_counted(
        &self,
        data: &Table<'_>,
        counts: Option<&[u32]>,
    ) -> core::result::Result<LogNormalFit, FitError<LogNormalFit, Error>> {
        bind::fit_table(
            &self.roles(),
            *self.get_missing(),
            data,
            counts,
            |bound, surv, design| {
                if bound.weight_kind() == WeightKind::Sampling {
                    return Err(sampling_refused().into());
                }
                self.fit_named(surv, design.x(), Naming::of(design))
            },
            |fit| &mut fit.diagnostics,
        )
    }

    /// Fits the model to the design `x` on `data`, whose cluster column
    /// holds the groups that share a frailty: the engine of
    /// [`fit`](Self::fit). The coefficients are named `x0, x1, ..`.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] as for [`fit`](Self::fit). [`FitError::Failed`]
    /// with an input error when `x` has another number of rows than `data`
    /// or a value that is not finite, when the data has no cluster column or
    /// sampling weights, when the ties are exact, when an option is out of
    /// its range, and when a fit meets a risk score that is not finite or an
    /// information that is not positive definite.
    pub fn fit_data(
        &self,
        data: &SurvData<'_>,
        x: MatRef<'_, f64>,
    ) -> core::result::Result<LogNormalFit, FitError<LogNormalFit, Error>> {
        if data.weight_kind() == WeightKind::Sampling {
            return Err(sampling_refused().into());
        }
        self.fit_named(data, x, Naming::default())
    }

    fn fit_named(
        &self,
        data: &SurvData<'_>,
        x: MatRef<'_, f64>,
        naming: Naming,
    ) -> core::result::Result<LogNormalFit, FitError<LogNormalFit, Error>> {
        let mut fit = fit(data, x, self)?;
        fit.naming = naming;
        fit.level = *self.get_level();
        bind::settle(fit, |fit| &mut fit.diagnostics, *self.get_policy())
    }
}

impl Estimator for LogNormalFrailty {
    type Fit = LogNormalFit;
    type Error = Error;

    fn fit(
        &self,
        data: &Table<'_>,
    ) -> core::result::Result<LogNormalFit, FitError<LogNormalFit, Error>> {
        Self::fit(self, data)
    }

    /// The fit with the resample counts as frequency weights.
    fn fit_resampled(
        &self,
        data: &Table<'_>,
        counts: &[u32],
    ) -> core::result::Result<LogNormalFit, FitError<LogNormalFit, Error>> {
        self.fit_counted(data, Some(counts))
    }
}

/// One variance of a search.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct VarianceStep {
    pub(crate) variance: f64,
    pub(crate) log_partial_likelihood: f64,
    pub(crate) integrated_log_likelihood: Option<f64>,
    pub(crate) converged: bool,
}

impl VarianceStep {
    /// The variance of the log frailty.
    #[must_use]
    pub const fn variance(&self) -> f64 {
        self.variance
    }

    /// The partial log likelihood at the solution for this variance.
    #[must_use]
    pub const fn log_partial_likelihood(&self) -> f64 {
        self.log_partial_likelihood
    }

    /// The integrated partial log likelihood, `None` where it is not
    /// defined.
    #[must_use]
    pub const fn integrated_log_likelihood(&self) -> Option<f64> {
        self.integrated_log_likelihood
    }

    /// Whether the fit at this variance converged.
    #[must_use]
    pub const fn converged(&self) -> bool {
        self.converged
    }
}

/// A shared log-normal frailty Cox model. See the module documentation.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct LogNormalFit {
    pub(crate) coefficients: Vec<Option<f64>>,
    pub(crate) se: Vec<Option<f64>>,
    pub(crate) covariance: Covariance,
    pub(crate) diagonal_se: Vec<Option<f64>>,
    pub(crate) diagonal_covariance: Covariance,
    pub(crate) frailties: Vec<Option<f64>>,
    pub(crate) frailty_variances: Vec<Option<f64>>,
    pub(crate) variance: f64,
    pub(crate) variance_status: ThetaStatus,
    pub(crate) log_partial_likelihood: f64,
    pub(crate) penalised_log_likelihood: f64,
    pub(crate) integrated_log_likelihood: f64,
    pub(crate) cox_log_likelihood: f64,
    pub(crate) likelihood_ratio: Option<BoundaryTest>,
    pub(crate) variance_interval: Option<Interval>,
    pub(crate) history: Vec<VarianceStep>,
    pub(crate) n_events: f64,
    pub(crate) n_rows: usize,
    pub(crate) n_used: usize,
    pub(crate) n_clusters: usize,
    pub(crate) naming: Naming,
    pub(crate) level: Level,
    /// The convergence of the final fit in Newton trial points, recorded as
    /// not converged also when the variance is unbounded.
    pub(crate) diagnostics: Diagnostics,
}

impl LogNormalFit {
    /// The estimated coefficients, on the scale of the linear predictor,
    /// `None` for an aliased column.
    #[must_use]
    pub fn estimates(&self) -> &[Option<f64>] {
        &self.coefficients
    }

    /// Standard errors from `covariance`.
    #[must_use]
    pub fn se(&self) -> &[Option<f64>] {
        &self.se
    }

    /// The coefficient block of the inverse of the whole penalised
    /// information, `p` by `p`. `None` in an entry of an aliased column, and
    /// everywhere when the iterative solve did not meet its tolerance.
    #[must_use]
    pub const fn covariance(&self) -> &Covariance {
        &self.covariance
    }

    /// Standard errors from `diagonal_covariance`.
    #[must_use]
    pub fn diagonal_se(&self) -> &[Option<f64>] {
        &self.diagonal_se
    }

    /// The covariance with the frailty block of the information replaced by
    /// its diagonal, as `coxme`'s sparse approximation.
    #[must_use]
    pub const fn diagonal_covariance(&self) -> &Covariance {
        &self.diagonal_covariance
    }

    /// The log frailty $b_i$ of each cluster of the data, `ranef` of
    /// `coxme`, with mean 0. `None` for a cluster whose rows all have weight
    /// zero.
    #[must_use]
    pub fn frailties(&self) -> &[Option<f64>] {
        &self.frailties
    }

    /// The variance of each log frailty from the diagonal form of the
    /// information.
    #[must_use]
    pub fn frailty_variances(&self) -> &[Option<f64>] {
        &self.frailty_variances
    }

    /// The variance $\sigma^2$ of the log frailty.
    #[must_use]
    pub const fn variance(&self) -> f64 {
        self.variance
    }

    /// How `variance` was reached.
    #[must_use]
    pub const fn variance_status(&self) -> ThetaStatus {
        self.variance_status
    }

    /// The partial log likelihood at the estimate, `coxme`'s `Fitted`.
    #[must_use]
    pub const fn log_partial_likelihood(&self) -> f64 {
        self.log_partial_likelihood
    }

    /// The penalised log likelihood that the fit maximises, `coxme`'s
    /// `Penalized`.
    #[must_use]
    pub const fn penalised_log_likelihood(&self) -> f64 {
        self.penalised_log_likelihood
    }

    /// The integrated partial log likelihood at `variance`, `coxme`'s
    /// `Integrated`; with [`Criterion::Restricted`] the restricted criterion
    /// $\mathrm{IPL}_ R$, which does not compare models with other coefficients.
    #[must_use]
    pub const fn integrated_log_likelihood(&self) -> f64 {
        self.integrated_log_likelihood
    }

    /// The same criterion at a variance of 0: the partial log likelihood of
    /// the Cox model without frailty, less $\tfrac12 \log\det$ of its information
    /// for the restricted criterion.
    #[must_use]
    pub const fn cox_log_likelihood(&self) -> f64 {
        self.cox_log_likelihood
    }

    /// The test of a variance of 0 on the criterion maximised, given when the
    /// variance is estimated.
    #[must_use]
    pub const fn likelihood_ratio(&self) -> Option<BoundaryTest> {
        self.likelihood_ratio
    }

    /// The profile-likelihood interval of the variance at
    /// [`LogNormalFrailty::level`]. The lower limit is 0 when the integrated
    /// likelihood at 0 is above the cut, and the upper limit `None` when it is
    /// still above it at `1e4`. Given when the variance is estimated, inside
    /// the range searched or on the boundary.
    #[must_use]
    pub const fn variance_interval(&self) -> Option<Interval> {
        self.variance_interval
    }

    /// Every variance fitted, in order, when the variance is estimated.
    #[must_use]
    pub fn history(&self) -> &[VarianceStep] {
        &self.history
    }

    /// The summed weight of the events.
    #[must_use]
    pub const fn n_events(&self) -> f64 {
        self.n_events
    }

    /// Every row of the data.
    #[must_use]
    pub const fn n_rows(&self) -> usize {
        self.n_rows
    }

    /// The rows with a weight above zero.
    #[must_use]
    pub const fn n_used(&self) -> usize {
        self.n_used
    }

    /// Clusters with a row of positive weight.
    #[must_use]
    pub const fn n_clusters(&self) -> usize {
        self.n_clusters
    }
}

fn check_options(opts: &LogNormalFrailty, data: &SurvData<'_>) -> Result<()> {
    check_iteration(
        *opts.get_ties(),
        *opts.get_tolerance(),
        *opts.get_max_iterations(),
    )?;
    let variance_tolerance = *opts.get_variance_tolerance();
    if !(variance_tolerance.is_finite() && variance_tolerance > 0.0) {
        return Err(Error::options(
            "variance_tolerance: must be finite and positive",
        ));
    }
    if let Variance::Fixed(v) = *opts.get_variance()
        && !(v.is_finite() && v >= 0.0)
    {
        return Err(Error::options(
            "variance: a fixed variance must be finite and not negative",
        ));
    }
    check_offset(data)
}

/// Fit a shared log-normal frailty Cox model. See the module documentation
/// for the model, the algorithm and what each field means.
///
/// # Errors
///
/// An input error when `x` has another number of rows than `data` or a
/// value that is not finite, when the data has no cluster column, when the
/// ties are exact, when an option is out of its range, and when a fit meets
/// a risk score that is not finite or an information that is not positive
/// definite. Under [`Variance::Estimated`] such a failure at a trial
/// variance is [`Error::Frailty`], which names it.
///
/// # Panics
///
/// Only on a broken internal invariant.
#[expect(
    clippy::too_many_lines,
    reason = "the checks, the search and the assembly of the result in order"
)]
pub(crate) fn fit(
    data: &SurvData<'_>,
    x: MatRef<'_, f64>,
    opts: &LogNormalFrailty,
) -> Result<LogNormalFit> {
    check_lengths(&[("data", data.n_rows()), ("x", x.nrows())])?;
    refuse_non_finite_matrix(x, "x")?;
    check_options(opts, data)?;
    let Prepared {
        layout,
        kept,
        cluster,
        dense,
        g,
        n_used,
        n_events,
        rows,
        ..
    } = prepare(
        data,
        x,
        *opts.get_ties(),
        *opts.get_timefix(),
        opts.get_cause().copied(),
    )?;
    if n_events == 0.0 {
        return Err(Error::no_information(
            "status: there is no event among the rows used",
        ));
    }
    let determinant = match *opts.get_log_determinant() {
        LogDeterminant::Exact => Determinant::Exact,
        LogDeterminant::Diagonal => Determinant::Diagonal,
    };
    let restricted = *opts.get_criterion() == Criterion::Restricted;
    let problem = Problem {
        layout,
        distribution: Distribution::LogNormal {
            determinant,
            restricted,
        },
        tolerance: *opts.get_tolerance(),
        max_iterations: *opts.get_max_iterations(),
        method: FrailtyMethod::Penalised,
        em: None,
    };
    let mut search = Search {
        problem: &problem,
        fits: Vec::new(),
    };
    let estimated = !matches!(opts.get_variance(), Variance::Fixed(_));
    let (chosen, status) = match *opts.get_variance() {
        Variance::Fixed(v) => {
            search.run(0.0)?;
            if v > 0.0 {
                search.run(v)?;
            }
            (search.fits.len() - 1, ThetaStatus::Fixed)
        }
        Variance::Estimated => profile(&mut search, *opts.get_variance_tolerance())?,
    };
    if estimated && status != ThetaStatus::Boundary && singletons(&cluster, g as usize) {
        return Err(Error::not_identified(
            "variance",
            "variance: every cluster has one row, so the data do not identify the variance, \
             and the profile is not on the boundary",
        ));
    }
    let cox_log_likelihood = search
        .fits
        .iter()
        .find(|f| f.theta == 0.0)
        .and_then(|f| f.marginal)
        .expect("every fit starts with the Cox model");
    let level =
        (*opts.get_variance_interval() == ThetaInterval::Profile).then_some(*opts.get_level());
    let variance_interval = match (estimated, level, status) {
        (true, Some(level), ThetaStatus::Interior | ThetaStatus::Boundary) => {
            let theta_hat = (status == ThetaStatus::Interior).then(|| search.fits[chosen].theta);
            let smallest = search
                .fits
                .iter()
                .map(|f| f.theta)
                .filter(|&t| t > 0.0)
                .fold(f64::INFINITY, f64::min);
            Some(profile_interval(
                &mut search,
                theta_hat,
                smallest,
                cox_log_likelihood,
                level,
                *opts.get_variance_tolerance(),
            )?)
        }
        _ => None,
    };
    let history = if estimated {
        search
            .fits
            .iter()
            .map(|f| VarianceStep {
                variance: f.theta,
                log_partial_likelihood: f.eval.loglik,
                integrated_log_likelihood: f.marginal,
                converged: f.converged,
            })
            .collect()
    } else {
        Vec::new()
    };
    let fits = std::mem::take(&mut search.fits);
    let chosen = fits.into_iter().nth(chosen).expect("a chosen fit");
    let integrated = chosen.marginal.expect("the log-normal fit has a marginal");
    let penalty = problem.penalty(chosen.theta);
    let covariances = problem
        .layout
        .covariances(&chosen.eval, penalty)
        .ok_or_else(|| failure(Failure::Information))?;
    let width = x.ncols();
    let covariance = expand(&kept, width, covariances.exact.as_deref());
    let diagonal_covariance = expand(&kept, width, Some(&covariances.diagonal));
    let mut coefficients = vec![None; width];
    for (a, &c) in kept.iter().enumerate() {
        coefficients[c] = Some(chosen.state.beta[a]);
    }
    let frail = chosen.theta > 0.0;
    let frailties = dense
        .iter()
        .map(|&d| {
            (d != u32::MAX).then(|| {
                if frail {
                    chosen.state.w[d as usize]
                } else {
                    0.0
                }
            })
        })
        .collect();
    let frailty_variances = dense
        .iter()
        .map(|&d| (d != u32::MAX).then(|| covariances.frailty_diagonal[d as usize]))
        .collect();
    let likelihood_ratio = estimated.then(|| {
        let statistic = (2.0 * (integrated - cox_log_likelihood)).max(0.0);
        BoundaryTest {
            statistic,
            p_value: if statistic > 0.0 {
                0.5 * chi_square_sf(statistic, 1.0)
            } else {
                1.0
            },
        }
    });
    Ok(LogNormalFit {
        se: standard_errors(&covariance, width),
        diagonal_se: standard_errors(&diagonal_covariance, width),
        coefficients,
        covariance: covariance::from_options(width, covariance)?,
        diagonal_covariance: covariance::from_options(width, diagonal_covariance)?,
        frailties,
        frailty_variances,
        variance: chosen.theta,
        variance_status: status,
        log_partial_likelihood: chosen.eval.loglik,
        penalised_log_likelihood: chosen.eval.ppl,
        integrated_log_likelihood: integrated,
        cox_log_likelihood,
        likelihood_ratio,
        variance_interval,
        history,
        n_events,
        n_rows: rows,
        n_used,
        n_clusters: g as usize,
        naming: Naming::default(),
        level: *opts.get_level(),
        diagnostics: Diagnostics::default().with_convergence(
            chosen.converged && status != ThetaStatus::Unbounded,
            chosen.iterations,
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::super::penalised::{Penalty, State};
    use super::*;
    use crate::engine::SurvBuf;
    use epistat_linalg::Mat;

    /// A small clustered data set with tied times, so that Efron's
    /// approximation has a second column at some event times.
    fn data() -> (SurvBuf, Mat<f64>) {
        let n = 60;
        let mut time = Vec::new();
        let mut status = Vec::new();
        let mut cluster = Vec::new();
        let mut x = Mat::<f64>::zeros(n, 1);
        for i in 0..n {
            let c = i / 3;
            let u = ((i * 37 + 11) % 23) as f64 / 23.0;
            time.push(((1.0 + 3.0 * u + 0.2 * (c % 4) as f64) * 2.0).round() / 2.0);
            status.push(i32::from((i * 7) % 5 != 0));
            cluster.push(u32::try_from(c).unwrap());
            x[(i, 0)] = ((i * 13) % 7) as f64 / 7.0 - 0.5;
        }
        let buf = SurvBuf::builder(time, status)
            .cluster(cluster)
            .build()
            .unwrap();
        (buf, x)
    }

    /// Clusters whose rows fall in two strata, entry times for a third of
    /// the rows, case weights and tied times.
    fn strata_and_entry() -> (SurvBuf, Mat<f64>) {
        let n = 400;
        let mut time = Vec::new();
        let mut start = Vec::new();
        let mut status = Vec::new();
        let mut cluster = Vec::new();
        let mut stratum = Vec::new();
        let mut weight = Vec::new();
        let mut x = Mat::<f64>::zeros(n, 1);
        for i in 0..n {
            let c = i / 4;
            let u = ((i * 37 + 11) % 41) as f64 / 41.0;
            let stop = ((1.0 + 6.0 * u + 0.3 * (c % 5) as f64) * 10.0).round() / 10.0;
            time.push(stop);
            start.push(if i % 3 == 0 {
                (0.4 * stop * 10.0).floor() / 10.0
            } else {
                0.0
            });
            status.push(i32::from((i * 7) % 5 != 0));
            cluster.push(u32::try_from(c).unwrap());
            stratum.push(u32::try_from(i % 2).unwrap());
            weight.push(0.5 + ((i * 11) % 4) as f64 / 2.0);
            x[(i, 0)] = ((i * 13) % 7) as f64 / 7.0 - 0.5;
        }
        let buf = SurvBuf::builder(time, status)
            .start(start)
            .cluster(cluster)
            .stratum(stratum)
            .weight(weight)
            .build()
            .unwrap();
        (buf, x)
    }

    /// The matrix of the low-rank form built from the clusters' changes at
    /// pairs of event times equals the one built a column at a time by
    /// sweeps over the rows, to within the rounding of the two orders of
    /// summation, with strata, entry times, case weights and both ties.
    #[test]
    fn the_low_rank_matrix_by_rectangles_is_the_one_by_columns() {
        let (buf, x) = strata_and_entry();
        let data = buf.as_data();
        for ties in [CoxTies::Breslow, CoxTies::Efron] {
            let prepared = prepare(&data, x.as_ref(), ties, TimeFix::default(), None).unwrap();
            let layout = prepared.layout;
            let penalty = Penalty::Gaussian { precision: 2.0 };
            let inner = layout
                .maximise(&State::zero(layout.p, layout.g), penalty, 1e-10, 50)
                .unwrap();
            let (by_columns, by_rectangles) = layout.low_rank_matrices(&inner.eval, 0.5);
            let bounds = layout.low_rank_bounds(&inner.eval, 0.5);
            let m = bounds.len().isqrt();
            assert!(m > 40, "{ties:?}: {m} columns");
            for r in 0..m {
                for c in 0..=r {
                    let (a, b) = (by_columns[r * m + c], by_rectangles[r * m + c]);
                    assert!(
                        (a - b).abs() <= bounds[r * m + c],
                        "{ties:?} ({r}, {c}): {a} {b} {}",
                        bounds[r * m + c]
                    );
                }
            }
        }
    }

    /// The two dense forms of the exact log determinant agree, for Breslow
    /// and Efron ties: both are Cholesky factorisations of matrices of side
    /// at most 40 with entries of order 1, so they agree to a small multiple
    /// of $40\varepsilon$ relative.
    #[test]
    fn the_two_exact_determinants_agree() {
        let (buf, x) = data();
        let data = buf.as_data();
        for ties in [CoxTies::Breslow, CoxTies::Efron] {
            let prepared = prepare(&data, x.as_ref(), ties, TimeFix::default(), None).unwrap();
            let layout = prepared.layout;
            let penalty = Penalty::Gaussian { precision: 2.0 };
            let inner = layout
                .maximise(&State::zero(layout.p, layout.g), penalty, 1e-10, 50)
                .unwrap();
            let a = layout
                .frailty_log_det(&inner.eval, 0.5, Determinant::Clusters)
                .unwrap();
            let b = layout
                .frailty_log_det(&inner.eval, 0.5, Determinant::LowRank)
                .unwrap();
            assert!(
                (a - b).abs() <= 1e-12 * (1.0 + a.abs()),
                "{ties:?}: {a} {b}"
            );
            let d = layout
                .frailty_log_det(&inner.eval, 0.5, Determinant::Diagonal)
                .unwrap();
            // F is positive semidefinite, so dropping it from the diagonal
            // form's off-diagonal part does not lower the determinant below
            // the exact one by Hadamard's inequality.
            assert!(d >= a, "{ties:?}: {d} {a}");
        }
    }
}
