//! Iteratively reweighted least squares for generalised linear models.
//!
//! [`Glm::fit_data`] follows R's `glm.fit`: the same starting values, working response
//! and weights, step halving, convergence rule, dispersion and covariance. The
//! families and links, with their formulas, are described in the documentation
//! of [`Family`] and [`Link`].
//!
//! # Algorithm
//!
//! For observation $i$ let $y$ be the response, $w$ the prior weight, $o$ the
//! offset, $x$ the row of the design matrix and $\beta$ the coefficients. The
//! linear predictor is $\eta = x^\top \beta + o$, the mean is
//! $\mu = g^{-1}(\eta)$ for the link $g$, $V$ is the variance function of the
//! family, and $\mu^{\prime}(\eta) = d\mu / d\eta$.
//!
//! Start. Unless starting coefficients are given, the mean starts at the
//! family's starting value $\mu_0(y, w)$ and $\eta = g(\mu_0)$, so
//! $\mu = g^{-1}(\eta)$ is $\mu_0$ up to the bounds of the inverse link. Given
//! coefficients, $\eta$ and $\mu$ are computed from them. The deviance
//! $D_{\text{old}}$ is computed at this $\mu$.
//!
//! Each iteration forms the working response and the working weight
//!
//! $$
//! \begin{aligned}
//! z &= \eta - o + (y - \mu) / \mu^{\prime}(\eta) \cr
//! W &= w \mu^{\prime}(\eta)^2 / V(\mu)
//! \end{aligned}
//! $$
//!
//! and solves the weighted least-squares problem for the new coefficients by the
//! normal equations
//!
//! $$
//! (X^\top W X + R) \beta = X^\top W z
//! $$
//!
//! where $R$ is the ridge, below. A row whose prior weight is not positive, or
//! whose $\mu^{\prime}(\eta)$ is 0, gets $z = 0$ and $W = 0$ and does not enter. The system is
//! solved by `epistat_linalg`, which tries a Cholesky factorisation, then
//! Bunch-Kaufman, then LU with partial and with full pivoting. Its weighted
//! products do not depend on the number of threads. The working responses and
//! weights, the linear predictor, the means and the deviance terms are formed
//! row by row in parallel chunks, and the deviance and the Pearson sum add
//! their terms in row order on one thread, so the fit does not depend on the
//! number of threads either.
//! R solves the same problem by a pivoted QR of $\sqrt{W} X$, which agrees to
//! about $10^{-11}$ on well-conditioned designs. The normal equations square the
//! condition number, so a design with nearly collinear columns loses about twice
//! as many digits as in R.
//!
//! Then $\eta$, $\mu$ and the deviance $D = \sum_i w_i d(y_i, \mu_i)$ are
//! computed at the new $\beta$, with $d$ the unit deviance of the family.
//!
//! # Step halving
//!
//! If $D$ is not finite, or some $\mu$ is outside the range of the family, $\beta$ is
//! replaced by the mean of itself and the coefficients of the previous iteration,
//! and $\eta$, $\mu$ and $D$ are recomputed. This repeats until both are valid, at
//! most `max_iterations` times, after which the fit fails with
//! [`Error::StepHalving`]. If there are no previous coefficients, because the
//! first step from the family's starting means is invalid, the fit fails with
//! [`Error::NoValidStart`]. [`GlmFit::boundary`] is true when the last iteration
//! halved. R's `glm.fit` also halves on an invalid $\eta$, which is not checked here.
//!
//! With [`StepHalving::Rising`], a step is also halved while it raises
//! the deviance by a relative
//! $(D - D_{\text{old}}) / (0.1 + \lvert D \rvert)$ of at least the
//! tolerance, with $\lambda \sum_j \beta_j^2$ over the penalised coefficients
//! added to both deviances under a ridge $\lambda$, from the second iteration
//! on or from the first when starting coefficients are given, the rule of R's
//! `glm2` (Marschner IC. glm2:
//! fitting generalized linear models with convergence problems. R J.
//! 2011;3(2):12-15).
//!
//! That rule lets a step through that goes far too long and still lowers the
//! deviance. With the gamma family and log link a row whose outcome is $R$
//! times its mean asks for a step of $R - 1$ in its linear predictor, where
//! $\log R$ is the best one, and the deviance grows only linearly beyond it. The
//! iteration then comes back by 1 per step. With
//! [`StepHalving::SufficientDecrease`] with the share $c$, a step $t d$, with
//! $d$ the full step and $t$ a power of 1/2, is halved unless
//!
//! $$
//! D(\beta_{\text{old}} + t d) \le D(\beta_{\text{old}}) - 2 c t \thinspace d^\top (X^\top W X + R) d,
//! $$
//!
//! up to the relative tolerance of the rule above and with the penalty in both
//! deviances. $-2 d^\top (X^\top W X + R) d$ is the slope of the penalised
//! deviance along $d$ at $\beta_{\text{old}}$, so the step has to give the
//! share $c$ of what the slope promises, Armijo's rule (Nocedal J, Wright SJ.
//! Numerical Optimization. 2nd ed. Springer; 2006. Section 3.1). Near the
//! maximum a full Newton step gives half of it. A full step of Fisher scoring
//! gives $1 - k/2$ of it where the observed curvature along $d$ is $k$ times
//! the expected one, so at $c = 0.1$ steps are left alone up to $k = 1.8$,
//! where the iteration still contracts by 0.8 per step.
//!
//! # Convergence
//!
//! The iteration stops, converged, when
//!
//! $$
//! \frac{\lvert D - D_{\text{old}} \rvert}{\lvert D \rvert + 0.1} \lt \epsilon
//! $$
//!
//! with $\epsilon$ = `tolerance`, by default $10^{-8}$. Otherwise
//! $D_{\text{old}} = D$ and the
//! iteration continues, up to `max_iterations`, by default 25. The fit then
//! did not converge, and the coefficients are those of the last iteration; it
//! is refused unless the specification's policy accepts non-convergence. The rule is that of R's `glm.control` \[1\].
//!
//! With [`ConvergenceRule::DevianceAndCoefficients`] and a tolerance $\tau$,
//! the iteration stops only when, in the same iteration, the coefficients have
//! also stopped moving:
//!
//! $$
//! \max_j \frac{s_j \lvert \beta_j - \beta_{j,\text{old}} \rvert}{s_j \lvert \beta_j \rvert + 1} \lt \tau
//! $$
//!
//! with $\beta_{\text{old}}$ the coefficients of the iteration before, or the
//! starting coefficients, and $s_j$ the root mean square of column $j$ under
//! the prior weights, $\sqrt{\sum_i w_i x_{ij}^2 / \sum_i w_i}$
//! ([`coefficient_change`]). $s_j \beta_j$ is the
//! size of column $j$'s part of the linear predictor, so the measure is a
//! relative change where that part exceeds 1 and an absolute change of the
//! linear predictor where it is smaller, the same for a column in any units.
//! Without starting coefficients the first iteration has nothing to compare
//! with and does not stop. The default, [`ConvergenceRule::Deviance`], is R's rule alone.
//!
//! The coefficient rule only extends the iteration. When it has not held by
//! `max_iterations` but the deviance rule holds in the last iteration, the
//! fit is converged after `max_iterations` iterations, at least as near the
//! maximum as the deviance rule alone would have left it. When
//! the deviance rule does not hold in the last iteration either, the fit has
//! `converged = false`, as without the coefficient rule ([`converges`]).
//!
//! The deviance rule alone stops further from the maximum the more rows there
//! are. Near the maximum $D - D_{\min} \approx \phi z^2$, with $z$ the
//! distance from it in standard errors (the Mahalanobis distance under the
//! covariance), and $D \approx \phi (n - k)$. An iteration that contracts the
//! error by $\rho$ per step stops when the change
//! $(1 - \rho^2)(D - D_{\min})$ falls below $\epsilon D$, so
//! $z \approx \rho \sqrt{\epsilon (n - k) / (1 - \rho^2)}$: at $\rho = 0.1$,
//! $10^{-3}$ standard errors at $10^4$ rows and $3 \cdot 10^{-2}$ at $10^7$.
//! Fisher scoring, as with the
//! gamma family and log link, contracts linearly and stops there; Newton's
//! method, as with a canonical link, contracts quadratically and lands far
//! nearer. The coefficient rule bounds the last step instead, whatever $n$,
//! and the distance after it is about $\rho / (1 - \rho)$ times that step, below
//! the step when $\rho \lt 1/2$. On large samples $\rho$ is small. On a small,
//! dispersed sample, such as a few dozen weighted costs, $\rho$ can be 0.8 with
//! alternating signs; the coefficient rule may then not hold within
//! `max_iterations`, and the fit stops there, still nearer the maximum than
//! the deviance rule alone leaves it.
//!
//! # Aliased columns
//!
//! R's pivoted QR (LINPACK `dqrdc2`) tests the columns of $U = \sqrt{W} X$ in
//! order. Column $j$ is aliased when the part of it left after projecting out the
//! columns kept before it has a norm below $\text{tol}$ times its own norm,
//!
//! $$
//! \lVert u_j - P_{\text{kept}} u_j \rVert \lt \text{tol} \thinspace \lVert u_j \rVert,
//! \qquad \text{tol} = \min(10^{-7}, \epsilon / 1000)
//! $$
//!
//! and a column of zeros is aliased. With the default $\epsilon = 10^{-8}$ that is a
//! relative norm of $10^{-11}$. The first of a dependent set is kept, so the last
//! dummy of a set that adds up to the intercept is dropped. R reports `NA` for the
//! coefficient and the standard error of an aliased column and fits the others,
//! with $n_w - \text{rank}$ degrees of freedom. [`Glm::fit_data`] does the same: the
//! coefficient, the standard error and the covariance entries of an aliased
//! column are `None`, and [`GlmFit::rank`] counts the others.
//!
//! The decisions are those of modified Gram-Schmidt with a second pass of
//! orthogonalisation on $U$ at the working weights of the first iteration, in
//! order, which keeps the residual norm accurate to the rounding of $U$
//! itself, far below $\text{tol}$, so exactly aliased columns are found. The set is
//! fixed from then on, where R tests again in each iteration, so a column
//! whose aliasing depends on the weights as they change between iterations is
//! not treated as R does. The test is skipped when `ridge` is positive, since
//! the penalised system is not singular.
//!
//! Gram-Schmidt holds the $n$ values of every column it tests. A column whose
//! decision is clear from the weighted Gram matrix $G = U^\top U$, which the first
//! iteration forms anyway, is settled from $G$ without it; Gram-Schmidt runs
//! only up to a column the bound below does not settle. The decisions are the
//! same either way. The derivation follows.
//!
//! Let $u$ be the unit roundoff, $\gamma_m = m u / (1 - m u)$, $K$ the $k$
//! columns kept before column $j$, and $\rho$ the exact relative distance of
//! $u_j$ from the span of $U_K$. With $C$ the Gram matrix of the columns of
//! $K$ and $j$ scaled to unit norm, $\rho^2$ is the Schur complement of
//! $C_{KK}$ in $C$.
//!
//! *Gram-Schmidt keeps a column with $\rho$ large enough.* Each update
//! $v \leftarrow \operatorname{fl}(v - d q)$ of the two passes errs by at most
//! $7 u \lVert u_j \rVert$ when the kept columns have norm at most
//! $1 + \gamma_n$ and $\lVert v \rVert \le 2 \lVert u_j \rVert$, which holds
//! while $4 k \gamma_n \le 1$, since an inexact projection on a vector of norm
//! below $\sqrt{2}$ does not increase the norm by more than the error of its
//! coefficient. The $2k$ updates err by $14 k u \lVert u_j \rVert$ in all. The
//! computed columns $q_a$ span the columns $u_a + e_a$ with
//! $\lVert e_a \rVert \le c \lVert u_a \rVert$, $c = (14 k + 2) u$, the two
//! counting the normalisation. A vector of the form $u_j - Q c$ is then at
//! least
//! $\operatorname{dist}(u_j, \operatorname{span}(U_K + E)) \ge \rho \lVert u_j \rVert - c \sqrt{k} \thinspace \lVert u_j \rVert / \sigma$
//! from zero, with $\sigma = \sqrt{\lambda_{\min}(C_{KK})} - c \sqrt{k}$, by
//! comparing the two spans at the minimiser over the perturbed one. The
//! computed norm of the residual is at least $1 - \gamma_n - u$ times its true
//! norm, and the column's own norm at most $1 + \gamma_n + u$ times its true
//! one. Gram-Schmidt therefore keeps column $j$ when
//!
//! $$
//! \rho - c \sqrt{k} / \sigma - 14 k u \ge \text{tol} \thinspace \frac{1 + \gamma_n + u}{1 - \gamma_n - u}.
//! $$
//!
//! *The Gram matrix bounds $\rho$ from below.* Each entry of the computed $G$
//! errs by at most $\gamma_n \lVert u_a \rVert \thinspace \lVert u_b \rVert$,
//! in any order of summation, so the computed normalised entries err by at
//! most $\eta = 2.01 \gamma_n + 5 u$. The Cholesky factor $L$ computed from
//! them is the exact factor of a matrix within
//! $\gamma_{k+2} \lvert L \rvert \thinspace \lvert L^\top \rvert$ of them, and
//! the rows of $L$ have norm near one. The computed factor is thus the exact
//! factor of $M = C + F$ with
//! $\lVert F \rVert_2 \le \phi = (k + 1) (\eta + 2 \gamma_{k+2})$. As
//! $C \succeq M - \phi I$ and Schur complements keep the order of positive
//! definite matrices,
//! $\rho^2 \ge s(M - \phi I) \ge s(M) - \phi (1 + 2 \lVert y \rVert^2)$ when
//! $\lambda_{\min}(M_{KK}) \ge 2 \phi$, with $s(M) = 1 - \lVert l \rVert^2$
//! the square of the last pivot, $l$ the solution of $L_{KK} l = c_{Kj}$ and
//! $y = L_{KK}^{-\top} l$ the minimiser of the Schur form. The inverse $Z$ of
//! $L_{KK}$ is built row by row as columns are kept; when
//! $k u \lVert L \rVert_F \lVert Z \rVert_F \le 1/4$ the inverse of $L_{KK}$
//! has a norm at most twice $\lVert Z \rVert_F$ (Higham 2002, section 8.2),
//! which bounds $\lVert y \rVert \le 2 \lVert l \rVert \thinspace \lVert Z \rVert_F$
//! and $\lambda_{\min}(M_{KK}) \ge 1 / (2 \lVert Z \rVert_F)^2$, and also
//! $\lambda_{\min}(C_{KK}) \ge \lambda_{\min}(M_{KK}) - \phi$ for $\sigma$
//! above. The rounding of $1 - \lVert l \rVert^2$ adds
//! $(k + 2) u (1 + \lVert l \rVert^2)$, and that of the square root a factor
//! $1 - u$.
//!
//! A column is kept without Gram-Schmidt when the lower bound on $\rho$ from the
//! second part meets the condition of the first, with a further factor
//! $1 + 4 u$ of margin, and when $\gamma_n \le 1/64$. Otherwise, at the first
//! such column, Gram-Schmidt decides the columns up to it and the screen
//! resumes on the columns it kept; at a second such column, or when the
//! conditions on $Z$ and $\lambda_{\min}$ fail, Gram-Schmidt decides all
//! columns. An aliased column is never settled by the screen: at $n = 10^7$
//! rows the bounds settle only columns with $\rho$ above about $10^{-4}$, and
//! an aliased column has $\rho$ at the rounding level, so it always goes to
//! Gram-Schmidt, which holds the columns up to it.
//!
//! In Gram-Schmidt each projection is a sum over the rows in row order. The
//! first-pass projections on a kept column are made on all later columns at
//! once, one thread per column, which changes no operation of any column.
//!
//! # Dispersion and covariance
//!
//! The dispersion is 1 for the binomial, Poisson and negative binomial
//! families, and for the others the Pearson estimate
//!
//! $$
//! \hat\phi = \frac{\sum_i W_i r_i^2}{n_w - k}, \qquad r_i = \frac{y_i - \mu_i}{\mu^{\prime}(\eta_i)}
//! $$
//!
//! summed over rows with positive working weight $W$, those of the last
//! iteration, with $r$ the working residual at the final $\mu$ and $\eta$, as R's
//! `summary.glm` computes it. $n_w$ is the number of rows with positive prior
//! weight and $k$ the rank, the number of coefficients that are not
//! aliased. It is
//! `None` when $n_w \le k$, and the covariance is then `None` too. The covariance
//! matrix is
//!
//! $$
//! \hat\phi (X^\top W X + R)^{-1}
//! $$
//!
//! over the columns that are not aliased, with `None` in the rows and columns of
//! the others,
//!
//! with $W$ the working weights of the last iteration, which were computed from
//! the $\mu$ before the last update, as R's `summary.glm` does. The working weights
//! are reported as [`GlmFit::working_weights`]. The deviance, $\eta$ and $\mu$ are those
//! after the last update.
//!
//! # Ridge
//!
//! `ridge` is added to the diagonal of $X^\top W X$ for every coefficient but the first.
//! The first column of `X` is taken to be the intercept, which is not penalised,
//! so a nonzero ridge refuses a design whose first column is not constant with
//! [`Error::NotIntercept`]. The default is 0, which is R's fit. The covariance above includes the ridge,
//! so with a nonzero ridge it is the covariance of the penalised normal
//! equations and not $\hat\phi (X^\top W X)^{-1}$.
//!
//! The penalised likelihood has a finite maximum along every penalised
//! coefficient, so under a ridge separation can send only the intercept to
//! infinity, when every row has the same outcome at a bound of its range.
//! That is all the separation check of a ridge fit looks for.
//!
//! # Arguments
//!
//! The data come as a [`GlmData`], which has checked the lengths and that
//! every value is finite and every weight not negative. Prior weights default
//! to 1, the offset to 0. A response outside the support of the family is
//! rejected with [`Error::Response`] before any iteration, a family parameter
//! outside its range and a tolerance that is not positive and finite with
//! [`Error::Input`].
//!
//! # Full rank and prediction
//!
//! [`GlmFit::full_rank`] gives every coefficient of a fit that converged with no
//! aliased column, and refuses any other fit: the strict fit an estimator
//! needs when it reuses the coefficients of a nuisance model, such as a
//! propensity score. [`GlmFit::linear_predictor_at`] and [`GlmFit::mean_at`]
//! give $\eta = x^\top \hat\beta + o$ and $\mu = g^{-1}(\eta)$ on new rows, with the arithmetic of the fit,
//! so that on the rows of the fit they reproduce [`GlmFit::linear_predictor`] and
//! [`GlmFit::fitted`] to the bit. An aliased coefficient enters them as 0, as it
//! entered the fit, which is what R's `predict.glm` does for a fit that is not
//! of full rank.
//!
//! # References
//!
//! 1. R Core Team. Fitting generalized linear models: `glm`, `glm.fit` and
//!    `glm.control`. Help pages of the stats package of R.
//! 2. Nelder JA, Wedderburn RWM. Generalized linear models. J R Stat Soc Ser A.
//!    1972;135(3):370-84. doi:10.2307/2344614
//! 3. McCullagh P, Nelder JA. Generalized Linear Models. 2nd ed. London: Chapman
//!    and Hall; 1989.
//! 4. Green PJ. Iteratively reweighted least squares for maximum likelihood
//!    estimation, and some robust and resistant alternatives. J R Stat Soc Ser B.
//!    1984;46(2):149-92.
//! 5. Dongarra JJ, Bunch JR, Moler CB, Stewart GW. LINPACK Users' Guide.
//!    Philadelphia: SIAM; 1979. R's `dqrdc2` modifies its `dqrdc` to pivot
//!    only the columns that fall below the tolerance.
//! 6. Higham NJ. Accuracy and Stability of Numerical Algorithms. 2nd ed.
//!    Philadelphia: SIAM; 2002. Chapters 3, 8 and 10: the error bounds of
//!    inner products, triangular inversion and the Cholesky factorisation.

use epistat_core::Missing;
use epistat_core::covariance::Vcov;
use epistat_core::{
    CodeOrder, Concern, Covariance, Diagnostics, FitError, FitPolicy, Level, Refusal, WeightKind,
    Weights,
};
use epistat_linalg::design::{Coding, Intercept, Terms, select_columns};
use epistat_linalg::{Attempt, Factor, row_scaled_gram, weight_error, xtv};
use epistat_linalg::{Mat, MatRef};
use epistat_stats::sum::lanes;
use rayon::prelude::*;

use crate::columns::{column_slices, contiguous_copy, linear_predictor_into, rows};
use crate::error::{ORIGIN, finite, finite_matrix, length};
use crate::robust::SandwichType;
use crate::working::{Inputs, Summary, every_row_at};
use crate::{Error, Family, GlmData, Link};

epistat_core::spec! {
    /// A generalised linear model, R's `glm`: the family and link, the
    /// columns of the outcome, weights, offset and clusters, the terms, and
    /// the controls of the fit.
    ///
    /// [`fit`](Self::fit) reads its roles from a [`Table`](epistat_core::Table)
    /// by name and builds the design from [`terms`](Self::terms), with an
    /// intercept unless [`no_intercept`](Self::no_intercept) is set. A fit
    /// that did not converge, or an outcome the covariates separate (a
    /// binomial outcome, or a count with a group of rows without events),
    /// is refused through [`FitError::Refused`] with the fit inside, unless
    /// [`policy`](Self::policy) accepts it.
    #[derive(Clone, Debug, PartialEq)]
    pub struct Glm {
        required {
            /// The distribution of the outcome.
            family / get_family: Family, r "family";
            /// The link between the mean and the linear predictor.
            link / get_link: Link, r "family";
        }
        optional {
            /// The covariates, built into the design with the intercept.
            terms / get_terms: Terms as into = Terms::new(), r "formula";
            /// Whether the design has a column of ones:
            /// [`Intercept::Included`], or [`Intercept::Excluded`] for R's
            /// `y ~ 0 + ...`.
            intercept / get_intercept: Intercept = Intercept::Included, r "formula";
            /// What the fit accepts of a result it flags: non-convergence and
            /// separation are refused unless accepted here.
            policy / get_policy: FitPolicy = FitPolicy::strict(), r _;
            /// The level of every interval the fit reports.
            level / get_level: Level = Level::P95, r "level";
            /// What a null in a column a role or term reads does: refused by
            /// default, or with [`Missing::DropRows`] its row left out and
            /// counted in the fit's diagnostics.
            missing / get_missing: Missing = Missing::Error, r "na.action";
            /// The relative change of the deviance below which the iteration
            /// stops.
            tolerance / get_tolerance: f64 = 1e-8, r "epsilon";
            /// The most iterations.
            max_iterations / get_max_iterations: usize = 25, r "maxit";
            /// Added to the diagonal of $X^\top W X$ for every coefficient but the
            /// first, which is then the intercept and must be constant. A
            /// nonzero ridge bounds every penalised coefficient, so the
            /// separation check looks only at the intercept; see
            /// [`fit_data`](Self::fit_data).
            ridge / get_ridge: f64 = 0.0, r _;
            /// When the iteration stops; see the
            /// [module documentation](self#convergence).
            convergence / get_convergence: ConvergenceRule = ConvergenceRule::Deviance, r _;
            /// Which steps are halved; see the
            /// [module documentation](self#step-halving).
            step_halving / get_step_halving: StepHalving = StepHalving::Invalid, r _;
            /// The small-sample form of the sandwich, under [`Vcov::Robust`]
            /// and [`Vcov::Cluster`]; `ClusterCount` is
            /// `sandwich::vcovCL`'s default for a `glm`.
            sandwich / get_sandwich: SandwichType = SandwichType::ClusterCount, r "type";
            /// The order in which the cluster role numbers its labels.
            cluster_order / get_cluster_order: CodeOrder = CodeOrder::Natural, r _;
        }
        maybe {
            /// The column of the outcome: numbers in the family's support, or
            /// a bool or 0 and 1 column for a binomial outcome.
            outcome / get_outcome: String as into, r "formula";
            /// The column of the case weights and what they mean.
            weights / get_weights: Weights as into, r "weights";
            /// The column added to the linear predictor.
            offset / get_offset: String as into, r "offset";
            /// The column of each row's exposure, such as its person-years,
            /// whose log is the offset: Stata's `exposure()`, R's
            /// `offset(log(exposure))`. Read the same way by `predict`, and
            /// refused beside an [`offset`](Self::offset).
            exposure / get_exposure: String as into, r "offset";
            /// The column of the clusters, which makes the clustered sandwich
            /// the default covariance, as `sandwich::vcovCL(fit, cluster = )`.
            cluster / get_cluster: String as into, r "cluster";
            /// Starting coefficients, one per column of the design.
            start / get_start: Vec<f64> as into, r "start";
            /// The covariance the fit's table reports. Unset, it is
            /// [`Vcov::Cluster`] with a cluster role, [`Vcov::Robust`] under
            /// sampling weights, and [`Vcov::ModelBased`] otherwise.
            /// [`Vcov::Robust`] is `sandwich::vcovHC(fit, type)` with the
            /// form of [`sandwich`](Self::sandwich); the model-based
            /// covariance is refused under sampling weights.
            vcov / get_vcov: Vcov, r "vcov";
        }
    }
}

impl Glm {
    /// The binomial family with `link`, R's `binomial(link)`.
    #[must_use]
    pub fn binomial(link: Link) -> Self {
        Self::new(Family::Binomial, link)
    }

    /// The binomial variance with the dispersion estimated, R's
    /// `quasibinomial(link)`.
    #[must_use]
    pub fn quasibinomial(link: Link) -> Self {
        Self::new(Family::QuasiBinomial, link)
    }

    /// The Poisson family with `link`, R's `poisson(link)`.
    #[must_use]
    pub fn poisson(link: Link) -> Self {
        Self::new(Family::Poisson, link)
    }

    /// The Poisson variance with the dispersion estimated, R's
    /// `quasipoisson(link)`.
    #[must_use]
    pub fn quasipoisson(link: Link) -> Self {
        Self::new(Family::QuasiPoisson, link)
    }

    /// The Gaussian family with `link`, R's `gaussian(link)`.
    #[must_use]
    pub fn gaussian(link: Link) -> Self {
        Self::new(Family::Gaussian, link)
    }

    /// The gamma family with `link`, R's `Gamma(link)`.
    #[must_use]
    pub fn gamma(link: Link) -> Self {
        Self::new(Family::Gamma, link)
    }

    /// The Tweedie family of variance $\mu^p$ with `power` $p$ and `link`, as
    /// `statmod::tweedie(var.power = p)`.
    #[must_use]
    pub fn tweedie(power: f64, link: Link) -> Self {
        Self::new(Family::Tweedie { power }, link)
    }

    /// The design without a column of ones, R's `y ~ 0 + ...`: the first
    /// factor then has a column for every level.
    #[must_use]
    pub fn no_intercept(self) -> Self {
        self.intercept(Intercept::Excluded)
    }

    /// The same model accepting every concern, for a refit inside another
    /// method whose result the caller's own policy settles.
    pub(crate) fn lenient(&self) -> Self {
        self.clone().policy(
            FitPolicy::strict()
                .accept_non_convergence()
                .accept_separation(),
        )
    }
}

/// When the iteration of a [`Glm`] stops, as the
/// [module documentation](self#convergence) describes.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum ConvergenceRule {
    /// R's rule on the relative change of the deviance alone.
    #[default]
    Deviance,
    /// The deviance rule and, in the same iteration, a change of the
    /// coefficients ([`coefficient_change`]) below the tolerance given.
    DevianceAndCoefficients(f64),
}

/// Which steps of a [`Glm`] are halved, as the
/// [module documentation](self#step-halving) describes.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum StepHalving {
    /// Steps that leave the family's domain, as R's `glm.fit` halves them.
    #[default]
    Invalid,
    /// Also steps that raise the deviance, as R's `glm2` halves them.
    Rising,
    /// Also steps that give less than the share given, above 0 and below
    /// 1/2, of the decrease the slope of the deviance promises (Armijo's
    /// rule). A share of 0.1 suits a gamma or Tweedie model of very
    /// dispersed outcomes.
    SufficientDecrease(f64),
}

impl StepHalving {
    /// Whether a step that raises the deviance is halved.
    const fn checks_rise(self) -> bool {
        !matches!(self, Self::Invalid)
    }

    /// The share of the promised decrease a step must give, if any.
    const fn share(self) -> Option<f64> {
        match self {
            Self::SufficientDecrease(share) => Some(share),
            Self::Invalid | Self::Rising => None,
        }
    }
}

impl ConvergenceRule {
    /// The tolerance of the coefficient rule, if any.
    const fn coefficient_tolerance(self) -> Option<f64> {
        match self {
            Self::Deviance => None,
            Self::DevianceAndCoefficients(tolerance) => Some(tolerance),
        }
    }
}

/// $2 d^\top G d$ for the step $d$ from `old` to `new` and the information $G$, ridge
/// included: how fast the penalised deviance falls along $d$ at `old`.
#[must_use]
pub fn promised_decrease(information: MatRef<'_, f64>, new: &[f64], old: &[f64]) -> f64 {
    let step: Vec<f64> = new.iter().zip(old).map(|(b, o)| b - o).collect();
    let product: f64 = (0..step.len())
        .map(|j| {
            let row: f64 = (0..step.len()).map(|k| information[(k, j)] * step[k]).sum();
            step[j] * row
        })
        .sum();
    2.0 * product
}

/// Whether a step to the penalised deviance `criterion` from `old` gives too little:
/// less than `required`, the share of the promised decrease that is asked for, by a
/// relative `(criterion - old + required) / (0.1 + criterion.abs())` of at least
/// `tolerance`. With `required` 0 it is whether the step raises the deviance.
#[must_use]
pub fn falls_short(criterion: f64, old: f64, required: f64, tolerance: f64) -> bool {
    (criterion - old + required) / (0.1 + criterion.abs()) >= tolerance
}

/// The root mean square of each column of `x` under the prior `weights`,
/// $\sqrt{\sum_i w_i x_{ij}^2 / \sum_i w_i}$, or under unit weights without
/// them: the $s_j$ of
/// [`coefficient_change`]. Rows with weight 0 do not count; with no weight at
/// all every scale is 0.
#[must_use]
pub fn column_scales(x: MatRef<'_, f64>, weights: Option<&[f64]>) -> Vec<f64> {
    let copy = contiguous_copy(x);
    scales_of(&column_slices(x, &copy), weights, x.nrows())
}

/// [`column_scales`] of the `n` rows of `columns`.
fn scales_of(columns: &[&[f64]], weights: Option<&[f64]>, n: usize) -> Vec<f64> {
    let total = weights.map_or(n as f64, lanes::sum);
    columns
        .iter()
        .map(|column| {
            let squares = match weights {
                Some(w) => lanes::sum_map2(w, column, |w, x| w * x * x),
                None => lanes::sum_squares(column),
            };
            if total > 0.0 {
                (squares / total).sqrt()
            } else {
                0.0
            }
        })
        .collect()
}

/// The change of the coefficients from `previous` to `current` that
/// [`ConvergenceRule::DevianceAndCoefficients`] bounds,
/// $\max_j s_j \lvert b_j - b_j^{\text{old}} \rvert / (s_j \lvert b_j \rvert + 1)$
/// with $b$ = `current` and $b^{\text{old}}$ = `previous`, with the
/// column scales $s_j$ of [`column_scales`]. A column of scale 0 does not
/// count. Infinite when a coefficient is not finite.
///
/// Exposed for fitters that take [`Glm::fit_data`]'s steps on their own, so that
/// they stop by the same rule.
///
/// # Panics
///
/// Panics if the three slices differ in length.
#[must_use]
pub fn coefficient_change(current: &[f64], previous: &[f64], scales: &[f64]) -> f64 {
    assert!(
        current.len() == previous.len() && current.len() == scales.len(),
        "one coefficient, one previous value and one scale per column"
    );
    current
        .iter()
        .zip(previous)
        .zip(scales)
        .fold(0.0_f64, |largest, ((&b, &old), &s)| {
            let change = s * (b - old).abs() / (s * b.abs() + 1.0);
            if change.is_nan() {
                f64::INFINITY
            } else {
                largest.max(change)
            }
        })
}

/// Whether an iteration stops converged, by the rule of the
/// [module documentation](self#convergence): when the deviance rule holds and
/// either the coefficient rule holds or the iteration is the last one.
/// `coefficients_settled` is true under [`ConvergenceRule::Deviance`],
/// which is R's rule on the deviance alone.
///
/// Exposed for fitters that take [`Glm::fit_data`]'s steps on their own, so that
/// they stop by the same rule.
#[must_use]
pub const fn converges(
    deviance_settled: bool,
    coefficients_settled: bool,
    last_iteration: bool,
) -> bool {
    deviance_settled && (coefficients_settled || last_iteration)
}

/// A fitted generalised linear model.
///
/// A fit is returned only when its specification accepts what its
/// [`Diagnostics`] record, non-convergence and separation; a refused fit is
/// inside the [`FitError`]. [`Tidy`](epistat_core::Tidy) gives the
/// coefficient table: with the robust covariance where the specification
/// has a cluster role or sampling weights, as the table says, and the
/// model-based covariance of R's `summary.glm` otherwise.
///
/// [`estimates`](Self::estimates) are the coefficients as numbers, R's
/// `coef`; [`coefficient`](Self::coefficient) reads one by name, and
/// `Tidy::coefficients` is the table. [`covariance`](Self::covariance) is
/// R's `vcov`, [`robust_covariance`](Self::robust_covariance) the
/// sandwich formed at the fit, and [`dispersion`](Self::dispersion) the
/// dispersion of `summary.glm`. [`sandwich`](Self::sandwich) forms another
/// sandwich from the fit's table.
#[derive(Clone, Debug)]
pub struct GlmFit {
    pub(crate) coefficients: Vec<Option<f64>>,
    pub(crate) rank: usize,
    pub(crate) residual_df: usize,
    pub(crate) fitted: Vec<f64>,
    pub(crate) linear_predictor: Vec<f64>,
    pub(crate) deviance: f64,
    pub(crate) iterations: usize,
    pub(crate) converged: bool,
    pub(crate) boundary: bool,
    pub(crate) working_weights: Vec<f64>,
    pub(crate) dispersion: Option<f64>,
    pub(crate) covariance: Covariance,
    /// The specification that was fitted.
    spec: Glm,
    /// The names of the columns of the design, when the data had them.
    names: Option<Vec<String>>,
    /// The rows with a positive prior weight.
    n_used: usize,
    /// What the weights of the data meant.
    weight_kind: WeightKind,
    /// The inverse information times the dispersion, where `covariance` is
    /// undefined because the weights are sampling weights.
    bread: Option<Covariance>,
    /// The rows whose fitted mean is within $10\varepsilon$ of a bound of
    /// the family's range, as R's `glm.fit` warns of them.
    at_bounds: usize,
    /// The coding of the design, for a fit from a table.
    pub(crate) coding: Option<Coding>,
    /// The name of the form of `robust`, for its table.
    pub(crate) robust_form: Option<&'static str>,
    /// The rows of the table the fit was made from, for a fit from a table
    /// without resample counts: with the linear predictor and the deviance,
    /// the fingerprint a call on the same table checks.
    pub(crate) table_rows: Option<usize>,
    /// The robust covariance a cluster role or sampling weights make the
    /// default, formed when the fit was made.
    pub(crate) robust: Option<Covariance>,
    /// How the fit was reached and what it accepts.
    pub(crate) diagnostics: Diagnostics,
}

impl GlmFit {
    /// The coefficients, `None` for an aliased column, as R reports `NA`.
    #[must_use]
    pub fn estimates(&self) -> &[Option<f64>] {
        &self.coefficients
    }

    /// The number of coefficients that are not aliased.
    #[must_use]
    pub const fn rank(&self) -> usize {
        self.rank
    }

    /// The number of rows with positive prior weight less the rank, the
    /// degrees of freedom of the t distribution of a coefficient when the
    /// dispersion is estimated; under frequency weights the sum of the
    /// weights less the rank.
    #[must_use]
    pub const fn residual_df(&self) -> usize {
        self.residual_df
    }

    /// The fitted means.
    #[must_use]
    pub fn fitted(&self) -> &[f64] {
        &self.fitted
    }

    /// The linear predictor, offset included.
    #[must_use]
    pub fn linear_predictor(&self) -> &[f64] {
        &self.linear_predictor
    }

    /// The residual deviance.
    #[must_use]
    pub const fn deviance(&self) -> f64 {
        self.deviance
    }

    /// The number of IRLS iterations.
    #[must_use]
    pub const fn iterations(&self) -> usize {
        self.iterations
    }

    /// Whether the convergence rule held within the iteration limit.
    #[must_use]
    pub const fn converged(&self) -> bool {
        self.converged
    }

    /// Whether a step was halved in the last iteration.
    #[must_use]
    pub const fn boundary(&self) -> bool {
        self.boundary
    }

    /// The IRLS weights $w \mu^{\prime}(\eta)^2 / V(\mu)$ of the last iteration,
    /// which R reports as the fit's weights.
    #[must_use]
    pub fn working_weights(&self) -> &[f64] {
        &self.working_weights
    }

    /// The Pearson dispersion, or 1 for the binomial and Poisson families.
    /// `None` when there are no residual degrees of freedom.
    #[must_use]
    pub const fn dispersion(&self) -> Option<f64> {
        self.dispersion
    }

    /// The model-based covariance, `dispersion` times the inverse of
    /// $X^\top W X$ with the ridge on every diagonal entry but the first, with the
    /// last iteration's weights, as R's `summary.glm` computes it. The rows
    /// and columns of aliased coefficients are `None`, and so is every entry
    /// when the dispersion is or the weights are sampling weights, whose
    /// standard errors are those of the sandwich.
    #[must_use]
    pub const fn covariance(&self) -> &Covariance {
        &self.covariance
    }

    /// The sandwich covariance formed when the fit was made from a table
    /// under a robust or cluster [`vcov`](Glm::vcov), the default with a
    /// cluster role or sampling weights, in the specification's
    /// [`sandwich`](Glm::sandwich) form; `None` otherwise. The coefficient
    /// table uses it where it is formed.
    #[must_use]
    pub const fn robust_covariance(&self) -> Option<&Covariance> {
        self.robust.as_ref()
    }

    /// The square roots of the covariance diagonal, `None` for an aliased
    /// coefficient, an undefined dispersion or a negative variance.
    #[must_use]
    pub fn standard_errors(&self) -> Vec<Option<f64>> {
        self.covariance.standard_errors()
    }

    /// Every coefficient, for a fit with no aliased column.
    ///
    /// This is the strict fit of a nuisance model whose coefficients an
    /// estimator reuses, such as a propensity score: a fit that dropped a
    /// column is not the model the estimator assumes.
    ///
    /// # Errors
    ///
    /// [`Error::Refused`], coded `fit.not_converged` and with the fit's
    /// diagnostics, for a fit that did not converge, even one its policy
    /// accepted, and [`Error::Aliased`] with the first aliased column.
    pub fn full_rank(&self) -> Result<Vec<f64>, Error> {
        if !self.converged {
            return Err(Error::from(Refusal::new(
                Concern::NonConvergence,
                ORIGIN,
                self.diagnostics.clone(),
            )));
        }
        self.coefficients
            .iter()
            .enumerate()
            .map(|(column, c)| c.ok_or(Error::Aliased { column }))
            .collect()
    }

    /// The specification that was fitted.
    #[must_use]
    pub const fn spec(&self) -> &Glm {
        &self.spec
    }

    /// The family that was fitted.
    #[must_use]
    pub const fn family(&self) -> Family {
        self.spec.family
    }

    /// The link that was fitted.
    #[must_use]
    pub const fn link(&self) -> Link {
        self.spec.link
    }

    /// The name of each coefficient: the design's names, or `x0`, `x1`, ...
    /// for a design without them.
    #[must_use]
    pub fn names(&self) -> Vec<String> {
        self.names.clone().unwrap_or_else(|| {
            epistat_core::Coefficients::positional_names(self.coefficients.len())
        })
    }

    /// The position of the coefficient named `name`, as
    /// [`names`](Self::names) gives the names.
    #[must_use]
    pub fn position(&self, name: &str) -> Option<usize> {
        match &self.names {
            Some(names) => names.iter().position(|n| n == name),
            None => name
                .strip_prefix('x')
                .and_then(|k| k.parse::<usize>().ok())
                .filter(|&k| k < self.coefficients.len() && name == format!("x{k}")),
        }
    }

    /// The coefficient named `name`, `None` when no column has that name or
    /// the column is aliased.
    #[must_use]
    pub fn coefficient(&self, name: &str) -> Option<f64> {
        self.position(name).and_then(|j| self.coefficients[j])
    }

    /// The rows that entered the fit, those with a positive prior weight.
    #[must_use]
    pub const fn n_used(&self) -> usize {
        self.n_used
    }

    /// What the weights of the fit's data meant.
    #[must_use]
    pub const fn weight_kind(&self) -> WeightKind {
        self.weight_kind
    }

    /// The rows whose fitted mean lies within $10\varepsilon$ of 0 or 1 for
    /// a binomial family, or of 0 for a Poisson family: R's warning
    /// "fitted probabilities numerically 0 or 1 occurred", which separation
    /// usually causes. The fit's diagnostics record the same count.
    #[must_use]
    pub const fn fitted_at_bounds(&self) -> usize {
        self.at_bounds
    }

    /// The coding of the design, for a fit made from a table; `None` for a
    /// fit of a design built by hand.
    #[must_use]
    pub const fn coding(&self) -> Option<&Coding> {
        self.coding.as_ref()
    }

    /// The model-based covariance the sandwich is formed from: `covariance`,
    /// or under sampling weights the one kept in its place.
    pub(crate) fn information_covariance(&self) -> &Covariance {
        self.bread.as_ref().unwrap_or(&self.covariance)
    }

    /// The linear predictor $\eta = x^\top \beta + o$ of the fit on the rows of
    /// `x`, with the offset $o$ (0 when `None`), formed as the fit formed
    /// it. An aliased coefficient enters as 0.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] when `x` does not have one column per coefficient of
    /// the fit, `offset` not one value per row of `x`, or either holds a
    /// value that is not finite.
    pub fn linear_predictor_at(
        &self,
        x: MatRef<'_, f64>,
        offset: Option<&[f64]>,
    ) -> Result<Vec<f64>, Error> {
        let n = x.nrows();
        length("x columns", self.coefficients.len(), x.ncols())?;
        finite_matrix("x", x)?;
        if let Some(o) = offset {
            length("offset", n, o.len())?;
            finite("offset", o)?;
        }
        let beta: Vec<f64> = self.coefficients.iter().map(|c| c.unwrap_or(0.0)).collect();
        let copy = contiguous_copy(x);
        let columns = column_slices(x, &copy);
        let mut eta = vec![0.0; n];
        linear_predictor_into(&columns, &beta, offset, &mut eta);
        Ok(eta)
    }

    /// The mean $\mu = g^{-1}(x^\top \beta + o)$ of the fit on the rows of `x`,
    /// with the fit's own inverse link, which keeps a mean off the bounds of
    /// its range as R's does. On the rows of the fit it is
    /// [`fitted`](Self::fitted).
    ///
    /// # Errors
    ///
    /// As [`linear_predictor_at`](Self::linear_predictor_at).
    pub fn mean_at(&self, x: MatRef<'_, f64>, offset: Option<&[f64]>) -> Result<Vec<f64>, Error> {
        let mut values = self.linear_predictor_at(x, offset)?;
        let link = self.link();
        rows::each(&mut values, |_, v| *v = link.inverse(*v));
        Ok(values)
    }
}

/// The number of rows `rows` stands for, a whole number of at least 0 by the
/// checks of the weights.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "a count of rows or a sum of whole frequency weights"
)]
const fn whole_rows(rows: f64) -> usize {
    rows as usize
}

/// Whether every entry of column `j` of `x` equals the first.
#[expect(clippy::float_cmp, reason = "an intercept column is exactly constant")]
pub(crate) fn constant(x: MatRef<'_, f64>, j: usize) -> bool {
    (0..x.nrows()).all(|i| x[(i, j)] == x[(0, j)])
}

/// The covariance with the row-major `values`, an entry that is not finite
/// read as undefined.
pub(crate) fn covariance(dim: usize, mut values: Vec<Option<f64>>) -> Result<Covariance, Error> {
    for value in &mut values {
        if value.is_some_and(|v| !v.is_finite()) {
            *value = None;
        }
    }
    Ok(Covariance::new(dim, values)?)
}

/// The rows whose mean lies within $10\varepsilon$ of a bound of the range
/// of a binomial or Poisson family, the rows R's `glm.fit` warns of; 0 for
/// the other families.
fn at_bounds(family: Family, mu: &[f64]) -> usize {
    let eps = 10.0 * f64::EPSILON;
    match family {
        Family::Binomial | Family::QuasiBinomial => {
            mu.iter().filter(|&&m| m < eps || m > 1.0 - eps).count()
        }
        Family::Poisson | Family::QuasiPoisson => mu.iter().filter(|&&m| m < eps).count(),
        _ => 0,
    }
}

impl GlmFit {
    /// The fit with the separated columns `separated` found before it, by
    /// their positions, recorded in its diagnostics by name.
    fn with_separation(mut self, separated: Option<Vec<usize>>) -> Self {
        if let Some(columns) = separated {
            let names = self.names();
            let separated = columns.iter().map(|&j| names[j].clone()).collect();
            self.diagnostics = self.diagnostics.with_separation(separated);
        }
        self
    }
}

impl Glm {
    /// Fits the model to the outcome of `data` on the columns of its design,
    /// the engine of [`fit`](Self::fit) for a caller that has built the
    /// design and read the roles itself. The specification's roles and terms
    /// are not read; its family, link, controls, policy and level are.
    ///
    /// Prior weights are 1 when the data have none, and rows with weight 0 do
    /// not enter the fit. The offset is added to the linear predictor.
    /// Starting coefficients replace the family's starting means.
    ///
    /// Columns of the design that are linear combinations of the columns
    /// before them are aliased: their coefficients and standard errors are
    /// `None`, as R's `NA`, and the others are fitted without them.
    ///
    /// Unless the policy accepts separation, the fit is checked for it when
    /// its estimates can go to infinity: the binomial and quasi-binomial
    /// families with the logit, probit and complementary log-log links, and
    /// the Poisson, quasi-Poisson, negative binomial and Tweedie (power from
    /// 1 to below 2) families with the log link, where a group of rows
    /// without events sends its coefficient to $-\infty$. The check of the
    /// [`separation`](crate::separation) module decides it, after the fit
    /// and only when the fit does not itself show that no direction
    /// separates the rows, and the columns it finds are recorded in the
    /// fit's diagnostics. With a nonzero [`ridge`](Self::ridge) the
    /// penalised likelihood has a finite maximum along every penalised
    /// coefficient, so only the intercept can go to infinity, when every
    /// row has the same outcome at a bound of its range (every binomial
    /// outcome 0 or every one 1, every count 0), and only that is checked.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`], with the fit, when it did not converge or the
    /// rows are separated and the policy does not accept it.
    /// [`FitError::Failed`] with [`Error::Input`] for a control outside its
    /// range or a family parameter outside its range,
    /// [`Error::Unsupported`] for a link the family does not take (see
    /// [`Family::supports`]), [`Error::NotIntercept`] for a ridge with a
    /// first column that is not constant, [`Error::Response`] for a response
    /// outside the family's support, [`Error::NoValidStart`] and
    /// [`Error::StepHalving`] when the iteration leaves the family's domain,
    /// [`Error::Refused`] coded `fit.separation`, with the separated
    /// columns in its diagnostics, when the rows are separated and the
    /// iteration fails, [`Error::Programme`] when the separation check's
    /// simplex method fails,
    /// and [`Error::Design`] and [`Error::Solve`] when the normal equations
    /// cannot be formed or solved.
    pub fn fit_data(&self, data: &GlmData<'_>) -> Result<GlmFit, FitError<GlmFit, Error>> {
        self.check_controls(data)?;
        let rows = self
            .separation_rows()
            .filter(|_| !self.policy.get_separation().accepts());
        let fit = match self.irls(data) {
            Ok(fit) => fit,
            Err(error) => {
                let separated = match rows {
                    Some(rows) => self.separated_columns(data, rows, None)?,
                    None => None,
                };
                return Err(FitError::Failed(match separated {
                    Some(columns) => {
                        let names = crate::tidy::names_of(data.names(), data.x().ncols());
                        let infinite = columns.iter().map(|&j| names[j].clone()).collect();
                        crate::error::separation_refusal(self.policy, infinite)
                    }
                    None => error,
                }));
            }
        };
        let separated = match rows {
            Some(rows) => self.separated_columns(data, rows, Some(&fit))?,
            None => None,
        };
        let fit = fit.with_separation(separated);
        FitError::check(fit, ORIGIN)
    }

    /// The columns of `data` whose estimates separation sends to infinity
    /// for the rows signed by `rows`, `None` when it finds none: under a
    /// ridge only the intercept's, otherwise those of the
    /// [`separation`](crate::separation) programmes, which do not run when
    /// `fit` certifies that the rows are not separated.
    pub(crate) fn separated_columns(
        &self,
        data: &GlmData<'_>,
        rows: crate::separation::Rows,
        fit: Option<&GlmFit>,
    ) -> Result<Option<Vec<usize>>, Error> {
        if self.ridge != 0.0 {
            return Ok(crate::separation::constant_at_bound(data, rows).then(|| vec![0]));
        }
        if fit.is_some_and(|fit| crate::separation::certified(fit, data, rows)) {
            return Ok(None);
        }
        let check = crate::separation::check_rows(data, rows)?;
        Ok(check.separated().then(|| check.infinite()))
    }

    /// [`fit_data`](Self::fit_data) accepting every concern, for a fit
    /// inside another method whose own result the caller's policy settles.
    pub(crate) fn fit_inner(&self, data: &GlmData<'_>) -> Result<GlmFit, Error> {
        self.lenient().fit_data(data).map_err(Error::from)
    }

    /// How separation signs the rows of the outcome for the family and
    /// link, `None` where no estimate can go to infinity: the binomial
    /// families with the logit, probit and complementary log-log links, and
    /// the count families and the Tweedie family with zeros under the log
    /// link.
    pub(crate) fn separation_rows(&self) -> Option<crate::separation::Rows> {
        use crate::separation::Rows;
        match (self.family, self.link) {
            (
                Family::Binomial | Family::QuasiBinomial,
                Link::Logit | Link::Probit | Link::Cloglog,
            ) => Some(Rows::Binomial),
            (
                Family::Poisson | Family::QuasiPoisson | Family::NegativeBinomial { .. },
                Link::Log,
            ) => Some(Rows::Count),
            (Family::Tweedie { power }, Link::Log) if (1.0..2.0).contains(&power) => {
                Some(Rows::Count)
            }
            _ => None,
        }
    }

    /// The checks of the controls and the data that come before any fit.
    fn check_controls(&self, data: &GlmData<'_>) -> Result<(), Error> {
        let (x, y) = (data.x(), data.y());
        crate::error::tolerance("tolerance", self.tolerance)?;
        if let Some(tolerance) = self.convergence.coefficient_tolerance() {
            crate::error::tolerance("coefficient tolerance", tolerance)?;
        }
        if let Some(share) = self.step_halving.share()
            && !(share > 0.0 && share < 0.5)
        {
            return Err(epistat_core::InputError::Domain {
                what: "sufficient decrease",
                value: share,
                domain: "(0, 1/2)",
                row: None,
            }
            .into());
        }
        self.family.check()?;
        self.family.check_link(self.link)?;
        if self.ridge != 0.0 && x.ncols() > 0 && !constant(x, 0) {
            return Err(Error::NotIntercept { column: 0 });
        }
        if let Some((row, &value)) = y
            .iter()
            .enumerate()
            .find(|&(_, &v)| !self.family.valid_response(v))
        {
            return Err(Error::Response { row, value });
        }
        Ok(())
    }

    /// The iteration of the module documentation, after
    /// [`check_controls`](Self::check_controls).
    fn irls(&self, data: &GlmData<'_>) -> Result<GlmFit, Error> {
        let (x, y) = (data.x(), data.y());
        let (weights, offset, start) = (data.weights(), data.offset(), data.start());
        let (n, p) = (x.nrows(), x.ncols());
        let (family, link) = (self.family, self.link);
        let weight = |i: usize| weights.map_or(1.0, |w| w[i]);
        let copy = contiguous_copy(x);
        let columns = column_slices(x, &copy);
        // The linear predictor and the mean, the deviance terms, and the
        // working weights and the products `W z` that the next normal
        // equations read, all formed together from the linear predictor.
        let mut eta = vec![0.0; n];
        let mut mu = vec![0.0; n];
        let mut terms = vec![0.0; n];
        let mut w2 = vec![0.0; n];
        let mut wz = vec![0.0; n];
        // Every value at `eta`, with the deviance, its terms added in row
        // order, and whether every mean is valid and every weight usable.
        let at_eta = |eta: &[f64],
                      mu: &mut [f64],
                      terms: &mut [f64],
                      w2: &mut [f64],
                      wz: &mut [f64]|
         -> (f64, Summary) {
            let inputs = Inputs {
                eta,
                y,
                weight: weights,
                offset,
            };
            let summary = every_row_at(family, link, inputs, mu, terms, w2, wz);
            (terms.iter().copied().sum(), summary)
        };

        // R starts from the family's means, mapped to the linear predictor and
        // back, unless coefficients are given.
        if let Some(start) = start {
            linear_predictor_into(&columns, start, offset, &mut eta);
        } else {
            rows::each(&mut eta, |i, e| {
                *e = link.link(family.start(y[i], weight(i)));
            });
        }
        let (mut old_deviance, mut summary) = at_eta(&eta, &mut mu, &mut terms, &mut w2, &mut wz);
        let scales = self
            .convergence
            .coefficient_tolerance()
            .map(|_| scales_of(&columns, weights, n));
        let mut previous: Option<Vec<f64>> = start.map(<[f64]>::to_vec);
        let mut beta = previous.clone().unwrap_or_else(|| vec![0.0; p]);
        let (mut converged, mut boundary, mut iterations) = (false, false, 0);
        let mut current_deviance = old_deviance;
        let mut last_weights = vec![0.0; n];
        let mut last_gram = Mat::<f64>::zeros(p, p);
        // The columns kept when some are aliased, and the design without the
        // others.
        let mut active: Option<(Vec<usize>, Mat<f64>)> = None;

        for iteration in 1..=self.max_iterations {
            iterations = iteration;
            if let Some(error) = summary.bad.and_then(|_| weight_error(&w2)) {
                return Err(Error::Design(error));
            }
            // The Gram matrix of the first iteration settles the aliased
            // columns, and is that of the normal equations when none is.
            let mut first_gram = None;
            if iteration == 1 && self.ridge == 0.0 {
                let gram = self.information(x, &w2);
                let keep = independent_columns(&columns, &w2, self.tolerance, &gram);
                if keep.iter().any(|&k| !k) {
                    let columns = (0..p).filter(|&j| keep[j]).collect();
                    active = Some((columns, select_columns(x, &keep)));
                } else {
                    first_gram = Some(gram);
                }
            }
            let design = active.as_ref().map_or(x, |(_, reduced)| reduced.as_ref());
            let gram = first_gram.unwrap_or_else(|| self.information(design, &w2));
            let (solution, gram) = Self::least_squares(design, gram, &wz)?;
            last_gram = gram;
            beta = vec![0.0; p];
            match &active {
                Some((columns, _)) => {
                    for (&j, &b) in columns.iter().zip(&solution) {
                        beta[j] = b;
                    }
                }
                None => beta = solution,
            }
            // The weights of this iteration become the last ones; `w2` is
            // written in full at the new coefficients.
            std::mem::swap(&mut last_weights, &mut w2);
            linear_predictor_into(&columns, &beta, offset, &mut eta);
            (current_deviance, summary) = at_eta(&eta, &mut mu, &mut terms, &mut w2, &mut wz);
            boundary = false;
            // With the ridge's penalty, the criterion that a penalised step lowers.
            let old_criterion = previous
                .as_ref()
                .map(|old| old_deviance + self.penalty(old));
            // What the full step has to give. The starting coefficients of
            // aliased columns are no part of the step, so a first step from
            // them is only held to a deviance that does not rise.
            let mut required = match (self.step_halving.share(), previous.as_ref(), &active) {
                (Some(share), Some(old), None) => {
                    share * promised_decrease(last_gram.as_ref(), &beta, old)
                }
                (Some(share), Some(old), Some((columns, _))) if iteration > 1 => {
                    let kept = |b: &[f64]| columns.iter().map(|&j| b[j]).collect::<Vec<f64>>();
                    share * promised_decrease(last_gram.as_ref(), &kept(&beta), &kept(old))
                }
                _ => 0.0,
            };
            let checked = self.step_halving.checks_rise();
            let rising = |deviance: f64, beta: &[f64], required: f64| {
                checked
                    && old_criterion.is_some_and(|old| {
                        let criterion = deviance + self.penalty(beta);
                        falls_short(criterion, old, required, self.tolerance)
                    })
            };
            if !current_deviance.is_finite()
                || !summary.valid
                || rising(current_deviance, &beta, required)
            {
                let Some(old) = previous.as_ref() else {
                    return Err(Error::NoValidStart);
                };
                let mut halvings = 0;
                while !current_deviance.is_finite()
                    || !summary.valid
                    || rising(current_deviance, &beta, required)
                {
                    halvings += 1;
                    if halvings > self.max_iterations {
                        return Err(Error::StepHalving);
                    }
                    for (b, o) in beta.iter_mut().zip(old) {
                        *b = (*b + o) / 2.0;
                    }
                    required /= 2.0;
                    linear_predictor_into(&columns, &beta, offset, &mut eta);
                    (current_deviance, summary) =
                        at_eta(&eta, &mut mu, &mut terms, &mut w2, &mut wz);
                }
                boundary = true;
            }
            let deviance_settled = (current_deviance - old_deviance).abs()
                / (0.1 + current_deviance.abs())
                < self.tolerance;
            let coefficients_settled = match (self.convergence.coefficient_tolerance(), &scales) {
                (Some(tolerance), Some(scales)) => previous
                    .as_ref()
                    .is_some_and(|old| coefficient_change(&beta, old, scales) < tolerance),
                _ => true,
            };
            if converges(
                deviance_settled,
                coefficients_settled,
                iteration == self.max_iterations,
            ) {
                converged = true;
                break;
            }
            old_deviance = current_deviance;
            previous = Some(beta.clone());
        }

        let kind = data.weight_kind();
        let columns: Vec<usize> = active
            .as_ref()
            .map_or_else(|| (0..p).collect(), |(columns, _)| columns.clone());
        let rank = columns.len();
        // Under frequency weights each row counts its weight times, a whole
        // number the weights have checked.
        let rows = crate::diagnostics::residual_df(n, weights, kind, rank);
        let dispersion = if family.fixed_dispersion() {
            Some(1.0)
        } else if let Some(df) = rows.df {
            // As summary.glm: the working weights of the last iteration times
            // the working residuals at the final mean, formed in parallel and
            // added in row order over the rows with a positive weight.
            rows::each(&mut terms, |i, term| {
                if last_weights[i] > 0.0 {
                    let slope = link.inverse_and_derivative(eta[i]).1;
                    let residual = (y[i] - mu[i]) / slope;
                    *term = last_weights[i] * residual * residual;
                }
            });
            let pearson: f64 = (0..n)
                .filter(|&i| last_weights[i] > 0.0)
                .map(|i| terms[i])
                .sum();
            Some(pearson / df)
        } else {
            None
        };
        let inverse = Factor::new(last_gram.as_ref(), &Attempt::SYMMETRIC)?
            .solve(Mat::<f64>::identity(rank, rank).as_ref())?;
        let mut values = vec![None; p * p];
        if let Some(dispersion) = dispersion {
            for (a, &i) in columns.iter().enumerate() {
                for (b, &j) in columns.iter().enumerate() {
                    values[i * p + j] = Some(dispersion * inverse[(a, b)]);
                }
            }
        }
        let mut covariance = covariance(p, values)?;
        // Under sampling weights the inverse information is no variance of
        // the coefficients; it is kept as the bread of the sandwich only.
        let bread = if kind == WeightKind::Sampling {
            let undefined = Covariance::new(p, vec![None; p * p])?;
            Some(std::mem::replace(&mut covariance, undefined))
        } else {
            None
        };
        let coefficients = (0..p)
            .map(|j| columns.contains(&j).then_some(beta[j]))
            .collect();
        let at_bounds = at_bounds(family, &mu);
        Ok(GlmFit {
            coefficients,
            rank,
            residual_df: rows.df.map_or(0, whole_rows),
            fitted: mu,
            linear_predictor: eta,
            deviance: current_deviance,
            iterations,
            converged,
            boundary,
            working_weights: last_weights,
            dispersion,
            covariance,
            spec: self.clone(),
            names: data
                .names()
                .map(|names| names.iter().map(|&n| n.to_owned()).collect()),
            n_used: rows.used,
            weight_kind: kind,
            bread,
            at_bounds,
            coding: None,
            table_rows: None,
            robust: None,
            robust_form: None,
            diagnostics: Diagnostics::new(self.policy.into())
                .with_convergence(converged, iterations)
                .with_fitted_at_boundary(at_bounds),
        })
    }

    /// $\lambda \sum_j \beta_j^2$ over the coefficients the ridge $\lambda$
    /// penalises, which is 0 without one.
    fn penalty(&self, beta: &[f64]) -> f64 {
        self.ridge * beta.iter().skip(1).map(|b| b * b).sum::<f64>()
    }

    /// `X'WX` with the ridge, for working weights that [`every_row_at`] has
    /// found finite and not negative.
    fn information(&self, x: MatRef<'_, f64>, w2: &[f64]) -> Mat<f64> {
        let mut gram = row_scaled_gram(x, |i| w2[i].sqrt());
        for j in 1..gram.ncols() {
            gram[(j, j)] += self.ridge;
        }
        gram
    }

    /// The solution of the normal equations with `gram`, `X'WX` with the
    /// ridge, and `X'Wz` from the products `wz`, and `gram`.
    fn least_squares(
        x: MatRef<'_, f64>,
        gram: Mat<f64>,
        wz: &[f64],
    ) -> Result<(Vec<f64>, Mat<f64>), Error> {
        // `X'Wz` as `weighted_xtz` forms it, from the products `w z`.
        let rhs = xtv(x, wz);
        let solution = epistat_linalg::solve(gram.as_ref(), rhs.as_ref(), &Attempt::SYMMETRIC)?;
        Ok(((0..x.ncols()).map(|j| solution.x[(j, 0)]).collect(), gram))
    }
}

/// The columns of `x` that [`Glm::fit_data`] keeps without a ridge, when its first
/// working weights are `weights` and its tolerance is `epsilon`.
///
/// It is false for a column that is a linear combination of the kept columns
/// before it up to rounding, which the fit reports as aliased. Which columns
/// are exact combinations of others does not depend on the weights while these
/// are positive, so a caller that refits one design under many positive weights
/// can ask once.
///
/// # Panics
///
/// Panics if `weights` does not have one value for each row of `x`.
#[must_use]
pub fn kept_columns(x: MatRef<'_, f64>, weights: &[f64], epsilon: f64) -> Vec<bool> {
    assert_eq!(x.nrows(), weights.len(), "one weight for each row");
    let copy = contiguous_copy(x);
    let columns = column_slices(x, &copy);
    let gram = row_scaled_gram(x, |i| weights[i].sqrt());
    independent_columns(&columns, weights, epsilon, &gram)
}

/// The columns of $\sqrt{W} X$ that R's `dqrdc2` keeps, as
/// [`exact_independent_columns`] decides them, settled from the weighted Gram
/// matrix `gram` where its error bound allows and by Gram-Schmidt otherwise.
///
/// The columns are screened in order, as the module documentation describes.
/// At the first column the screen cannot settle, Gram-Schmidt decides the
/// columns up to it, holding the basis of only those, and the screen resumes
/// on the columns it kept. At a second such column, or when the screen cannot
/// resume, Gram-Schmidt decides every column.
fn independent_columns(columns: &[&[f64]], w2: &[f64], epsilon: f64, gram: &Mat<f64>) -> Vec<bool> {
    screened_columns(gram, w2.len(), epsilon, |m| {
        exact_independent_columns(&columns[..m], w2, epsilon)
    })
}

/// The aliased columns of a design of `n` rows whose weighted Gram matrix is
/// `gram`, settled by the screen of the module documentation where its bound
/// allows. `exact(m)` gives the decisions of modified Gram-Schmidt for the
/// first `m` columns, which are those of a test of all columns, since each
/// column's decision depends on the columns before it only.
pub(crate) fn screened_columns(
    gram: &Mat<f64>,
    n: usize,
    epsilon: f64,
    mut exact: impl FnMut(usize) -> Vec<bool>,
) -> Vec<bool> {
    let p = gram.ncols();
    let tol = 1e-7_f64.min(epsilon / 1000.0);
    let Some(bounds) = Bounds::new(n, tol) else {
        return exact(p);
    };
    let mut keep = vec![false; p];
    let mut screen = Screen::default();
    let mut fallen_back = false;
    for j in 0..p {
        if screen.certifies(gram, j, &bounds) {
            keep[j] = true;
            screen.push(gram, j);
            continue;
        }
        if fallen_back {
            return exact(p);
        }
        fallen_back = true;
        keep[..=j].copy_from_slice(&exact(j + 1));
        screen = Screen::default();
        for k in (0..=j).filter(|&k| keep[k]) {
            if !screen.usable(gram, k, &bounds) {
                return exact(p);
            }
            screen.push(gram, k);
        }
    }
    keep
}

/// The constants of the error bounds of the screen.
struct Bounds {
    /// The unit roundoff $u$.
    u: f64,
    /// The bound $\eta$ on an entry of the normalised Gram matrix.
    eta: f64,
    /// The relative norm a column must keep for Gram-Schmidt to keep it, with
    /// the rounding of its two norms.
    need: f64,
}

impl Bounds {
    /// `None` when $n u$ is too large for the bounds, $\gamma_n \gt 1 / 64$.
    fn new(n: usize, tol: f64) -> Option<Self> {
        let u = f64::EPSILON / 2.0;
        let gamma = gamma(n as f64, u)?;
        (gamma <= 1.0 / 64.0).then(|| Self {
            u,
            eta: 2.01 * gamma + 5.0 * u,
            need: tol * (1.0 + gamma + u) / (1.0 - gamma - u),
        })
    }

    /// $\phi$, the bound on the norm of the error of the normalised Gram
    /// matrix and of its Cholesky factor over $k + 1$ columns.
    fn phi(&self, k: usize) -> f64 {
        let size = k as f64 + 1.0;
        size * (self.eta + 2.0 * gamma(size + 1.0, self.u).unwrap_or(f64::INFINITY))
    }
}

/// $\gamma_m = m u / (1 - m u)$, `None` when $m u \ge 1$.
fn gamma(m: f64, u: f64) -> Option<f64> {
    (m * u < 1.0).then(|| m * u / (1.0 - m * u))
}

/// The Cholesky factor $L$ of the normalised Gram matrix over the kept
/// columns, its inverse $Z$, and the Frobenius norms of both.
#[derive(Default)]
struct Screen {
    kept: Vec<usize>,
    /// Row-major lower triangles, `k` by `k`.
    l: Vec<f64>,
    z: Vec<f64>,
    l_norm2: f64,
    z_norm2: f64,
}

/// The row of a column against the kept ones, $l = L^{-1} c$, and the square
/// of its last pivot, $1 - \lVert l \rVert^2$ on the normalised scale.
struct Row {
    l: Vec<f64>,
    pivot2: f64,
}

impl Screen {
    fn k(&self) -> usize {
        self.kept.len()
    }

    /// The normalised Gram entry of columns `a` and `b`.
    fn entry(gram: &Mat<f64>, a: usize, b: usize) -> f64 {
        gram[(a, b)] / (gram[(a, a)].sqrt() * gram[(b, b)].sqrt())
    }

    /// The row of column `j`, `None` when its squared norm is not positive
    /// and finite.
    fn row(&self, gram: &Mat<f64>, j: usize) -> Option<Row> {
        let g = gram[(j, j)];
        if !(g > 0.0 && g.is_finite()) {
            return None;
        }
        let k = self.k();
        let mut l = vec![0.0; k];
        for a in 0..k {
            let mut value = Self::entry(gram, self.kept[a], j);
            for (factor, solved) in self.l[a * k..a * k + a].iter().zip(&l) {
                value -= factor * solved;
            }
            l[a] = value / self.l[a * k + a];
        }
        let pivot2 = Self::entry(gram, j, j) - lanes::sum_squares(&l);
        Some(Row { l, pivot2 })
    }

    /// Whether the bounds that the screen rests on hold for the kept columns:
    /// $k u \lVert L \rVert_F \lVert Z \rVert_F \le 1/4$, so that the computed
    /// $Z$ bounds $L^{-1}$, and $\lambda_{\text{low}} \ge 2 \phi$.
    fn holds(&self, bounds: &Bounds) -> Option<(f64, f64)> {
        let k = self.k();
        if k == 0 {
            return Some((f64::INFINITY, 0.0));
        }
        let (l_norm, z_norm) = (self.l_norm2.sqrt(), self.z_norm2.sqrt());
        let phi = bounds.phi(k);
        // |L^{-1}|_2 <= 2 |Z|_F, so lambda_min(L L') >= 1 / (2 |Z|_F)^2.
        let lambda = 1.0 / (4.0 * self.z_norm2);
        let sound = k as f64 * bounds.u * l_norm * z_norm <= 0.25
            && lambda.is_finite()
            && lambda >= 2.0 * phi;
        sound.then_some((lambda, 2.0 * z_norm))
    }

    /// Whether column `j` can be added to the kept columns with the bounds
    /// still holding.
    fn usable(&self, gram: &Mat<f64>, j: usize, bounds: &Bounds) -> bool {
        self.holds(bounds).is_some() && self.row(gram, j).is_some_and(|row| row.pivot2 > 0.0)
    }

    /// Whether the bound shows that Gram-Schmidt keeps column `j`, as the
    /// module documentation derives it.
    fn certifies(&self, gram: &Mat<f64>, j: usize, bounds: &Bounds) -> bool {
        let Some((lambda, inverse_norm)) = self.holds(bounds) else {
            return false;
        };
        let Some(row) = self.row(gram, j) else {
            return false;
        };
        let k = self.k() as f64;
        let u = bounds.u;
        let phi = bounds.phi(self.k());
        let l2 = lanes::sum_squares(&row.l);
        // |y*| <= |l| |L^{-1}|_2.
        let y2 = l2 * inverse_norm * inverse_norm;
        let s_low = row.pivot2 - phi * (1.0 + 2.0 * y2) - (k + 2.0) * u * (1.0 + l2);
        if s_low.is_nan() || s_low <= 0.0 {
            return false;
        }
        let rho_low = s_low.sqrt() * (1.0 - u);
        let mgs = if self.k() == 0 {
            0.0
        } else {
            let c = (14.0 * k + 2.0) * u;
            let sigma = (lambda - phi).sqrt() - c * k.sqrt();
            if sigma.is_nan() || sigma <= 0.0 {
                return false;
            }
            c * k.sqrt() / sigma + 14.0 * k * u
        };
        rho_low - mgs >= bounds.need * (1.0 + 4.0 * u)
    }

    /// Adds column `j`, whose pivot is positive, to the kept columns.
    fn push(&mut self, gram: &Mat<f64>, j: usize) {
        let row = self.row(gram, j).expect("a column the screen has accepted");
        let k = self.k();
        let pivot = row.pivot2.sqrt();
        let grow = |old: &[f64], fill: &dyn Fn(usize, usize) -> f64| {
            let mut new = vec![0.0; (k + 1) * (k + 1)];
            for a in 0..k {
                new[a * (k + 1)..=a * (k + 1) + a].copy_from_slice(&old[a * k..=a * k + a]);
            }
            for b in 0..=k {
                new[k * (k + 1) + b] = fill(k, b);
            }
            new
        };
        let l = grow(&self.l, &|_, b| if b < k { row.l[b] } else { pivot });
        // The new row of L^{-1}: z_jj = 1 / pivot and, for b < k,
        // z_jb = -(sum over a >= b of l_a z_ab) / pivot.
        let z_old = &self.z;
        let z = grow(z_old, &|_, b| {
            if b == k {
                1.0 / pivot
            } else {
                -lanes::sum_indexed(k - b, |t| row.l[b + t] * z_old[(b + t) * k + b]) / pivot
            }
        });
        let last = |m: &[f64]| lanes::sum_squares(&m[k * (k + 1)..]);
        self.l_norm2 += last(&l);
        self.z_norm2 += last(&z);
        self.l = l;
        self.z = z;
        self.kept.push(j);
    }
}

/// The columns of $\sqrt{W} X$ that R's `dqrdc2` keeps: true where the norm left
/// after projecting out the kept columns before it is at least $\text{tol}$ times the
/// norm of the column. Modified Gram-Schmidt with a second pass, in column
/// order. It holds the columns, `n` values each, while it runs.
///
/// Column `j` is projected on the kept columns before it in their order, twice
/// over, and each projection is the sum over the rows in row order. The
/// projections of the first pass are made as each kept column is finished, on
/// every later column at once and in parallel, which is the same sequence of
/// operations on each column as projecting column `j` on all of them when its
/// turn comes; the second pass runs at its turn. The update $u \leftarrow u - d q$ of one
/// projection is made in the same pass over the rows as the sum of the next,
/// which reads the updated value, so every value has the bits of the plain
/// sequence.
pub(crate) fn exact_independent_columns(columns: &[&[f64]], w2: &[f64], epsilon: f64) -> Vec<bool> {
    let tol = 1e-7_f64.min(epsilon / 1000.0);
    let p = columns.len();
    // Each column scaled, its norm, and the projection last summed on it
    // whose update is not yet made: the coefficient and the kept column.
    let serial = crate::columns::rows::serial();
    let scaled = |column: &&[f64]| -> (Vec<f64>, Deferred) {
        let u = column.iter().zip(w2).map(|(x, w)| w.sqrt() * x).collect();
        (u, None)
    };
    let mut pending: Vec<(Vec<f64>, Deferred)> = if serial {
        columns.iter().map(scaled).collect()
    } else {
        columns.par_iter().map(scaled).collect()
    };
    let original: Vec<f64> = if serial {
        pending.iter().map(|(u, _)| norm(u)).collect()
    } else {
        pending.par_iter().map(|(u, _)| norm(u)).collect()
    };
    let mut basis: Vec<Vec<f64>> = Vec::new();
    let mut keep = vec![false; p];
    for j in 0..p {
        let (mut u, mut deferred) = (std::mem::take(&mut pending[j].0), pending[j].1);
        for (k, q) in basis.iter().enumerate() {
            let dot = update_and_dot(&mut u, deferred.map(|(d, m)| (d, &basis[m][..])), Some(q));
            deferred = Some((dot, k));
        }
        let left = update_and_dot(&mut u, deferred.map(|(d, m)| (d, &basis[m][..])), None).sqrt();
        // A column of zeros is aliased, as in dqrdc2, which compares with 1.
        let original = original[j];
        if left < tol * if original > 0.0 { original } else { 1.0 } {
            continue;
        }
        keep[j] = true;
        for v in &mut u {
            *v /= left;
        }
        let k = basis.len();
        let project = |(later, deferred): &mut (Vec<f64>, Deferred)| {
            let dot = update_and_dot(later, deferred.map(|(d, m)| (d, &basis[m][..])), Some(&u));
            *deferred = Some((dot, k));
        };
        if serial {
            pending[j + 1..].iter_mut().for_each(project);
        } else {
            pending[j + 1..].par_iter_mut().for_each(project);
        }
        basis.push(u);
    }
    keep
}

/// A projection summed on a column whose update $u \leftarrow u - d q$ is not
/// yet made: the coefficient $d$ and the position of $q$ among the kept columns.
type Deferred = Option<(f64, usize)>;

/// Makes the update $u \leftarrow u - d q$ of `deferred` and returns
/// $\sum_i q_i u_i$ over the updated $u$ for the column $q$, or
/// $\sum_i u_i^2$ without one, in one
/// pass over the rows.
fn update_and_dot(u: &mut [f64], deferred: Option<(f64, &[f64])>, q: Option<&[f64]>) -> f64 {
    match (deferred, q) {
        (None, None) => u.iter().map(|a| a * a).sum(),
        (None, Some(q)) => q.iter().zip(&*u).map(|(a, b)| a * b).sum(),
        (Some((d, previous)), None) => u
            .iter_mut()
            .zip(previous)
            .map(|(v, a)| {
                *v -= d * a;
                *v * *v
            })
            .sum(),
        (Some((d, previous)), Some(q)) => u
            .iter_mut()
            .zip(previous)
            .zip(q)
            .map(|((v, a), b)| {
                *v -= d * a;
                b * *v
            })
            .sum(),
    }
}

fn norm(v: &[f64]) -> f64 {
    lanes::sum_squares(v).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use epistat_kernels::math;
    use epistat_linalg::weighted_gram;

    /// A stream of standard normal draws from a fixed seed.
    struct Normals(u64);

    impl Normals {
        fn next(&mut self) -> f64 {
            let mut unit = || {
                self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = self.0;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                ((z ^ (z >> 31)) >> 11) as f64 / (1_u64 << 53) as f64
            };
            let (a, b) = (1.0 - unit(), unit());
            (-2.0 * math::ln(a)).sqrt() * math::sin_cos_turns(b).1
        }
    }

    /// The decisions of the screen and of Gram-Schmidt alone, and whether the
    /// screen settled every column without Gram-Schmidt.
    fn decisions(x: &Mat<f64>, w: &[f64], epsilon: f64) -> (Vec<bool>, Vec<bool>, bool) {
        let copy = contiguous_copy(x.as_ref());
        let columns = column_slices(x.as_ref(), &copy);
        let gram = weighted_gram(x.as_ref(), w).unwrap();
        let screened = independent_columns(&columns, w, epsilon, &gram);
        let exact = exact_independent_columns(&columns, w, epsilon);
        let bounds = Bounds::new(w.len(), 1e-7_f64.min(epsilon / 1000.0)).unwrap();
        let mut screen = Screen::default();
        let mut settled = true;
        for j in 0..x.ncols() {
            if screen.certifies(&gram, j, &bounds) {
                screen.push(&gram, j);
            } else {
                settled = false;
                break;
            }
        }
        (screened, exact, settled)
    }

    fn design(n: usize, p: usize, seed: u64) -> Mat<f64> {
        let mut rng = Normals(seed);
        Mat::from_fn(n, p, |_, j| if j == 0 { 1.0 } else { rng.next() })
    }

    fn weights(n: usize) -> Vec<f64> {
        (0..n)
            .map(|i| match i % 9 {
                0 => 0.0,
                1 => 3.5,
                _ => 0.25 + (i % 5) as f64 / 4.0,
            })
            .collect()
    }

    #[test]
    fn a_well_conditioned_design_is_settled_without_gram_schmidt() {
        for (n, p) in [(2_000, 3), (5_000, 8), (20_000, 25)] {
            let x = design(n, p, 7);
            let (screened, exact, settled) = decisions(&x, &weights(n), 1e-8);
            assert_eq!(screened, exact);
            assert!(settled, "n {n}, p {p}");
            assert!(screened.iter().all(|&k| k));
        }
    }

    #[test]
    fn near_collinear_columns_get_the_decisions_of_gram_schmidt() {
        // Column 3 is column 1 plus delta times an independent column, so
        // its relative distance from the span of the others is about delta;
        // the tolerance is 1e-11, and a further column follows it.
        let n = 4_000;
        let w = weights(n);
        let mut aliased = 0;
        for delta in [
            0.0, 1e-16, 1e-14, 1e-13, 5e-13, 1e-12, 3e-12, 6e-12, 9e-12, 1e-11, 1.1e-11, 1.5e-11,
            2e-11, 5e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2,
        ] {
            let base = design(n, 6, 11);
            let x = Mat::from_fn(n, 6, |i, j| {
                if j == 3 {
                    base[(i, 1)] + delta * base[(i, 3)]
                } else {
                    base[(i, j)]
                }
            });
            for epsilon in [1e-8, 1e-6, 1e-10] {
                let (screened, exact, _) = decisions(&x, &w, epsilon);
                assert_eq!(screened, exact, "delta {delta}, epsilon {epsilon}");
                aliased += usize::from(!exact[3]);
            }
        }
        // Both sides of the tolerance are reached.
        assert!(aliased > 0 && aliased < 69);
    }

    #[test]
    fn scaled_zero_and_dependent_columns_get_the_decisions_of_gram_schmidt() {
        let n = 3_000;
        let w = weights(n);
        let base = design(n, 8, 13);
        let mut groups = Normals(17);
        // A dummy set of three that adds up to the intercept, columns scaled
        // far from one, a column of zeros and a scaled copy.
        let group: Vec<usize> = (0..n)
            .map(|_| {
                let draw = groups.next();
                usize::from(draw > -0.43) + usize::from(draw > 0.43)
            })
            .collect();
        let x = Mat::from_fn(n, 12, |i, j| match j {
            0..=2 => base[(i, j)],
            3..=5 => f64::from(u8::from(group[i] == j - 3)),
            6 => base[(i, 3)] * 1e8,
            7 => base[(i, 4)] * 1e-8,
            8 => 0.0,
            9 => base[(i, 6)] * 1e-150,
            10 => base[(i, 1)] * -3e5,
            _ => base[(i, 7)],
        });
        let (screened, exact, _) = decisions(&x, &w, 1e-8);
        assert_eq!(screened, exact);
        assert_eq!(
            exact,
            [
                true, true, true, true, true, false, true, true, false, true, false, true
            ]
        );
    }

    #[test]
    fn many_columns_with_dependencies_get_the_decisions_of_gram_schmidt() {
        let n = 6_000;
        let w = weights(n);
        let base = design(n, 60, 19);
        // Every seventh column a combination of two earlier ones, with a
        // perturbation that ranges over both sides of the tolerance.
        let x = Mat::from_fn(n, 60, |i, j| {
            if j > 7 && j % 7 == 0 {
                let delta = [0.0, 1e-13, 8e-12, 1.2e-11, 1e-9, 1e-6, 1e-3][j / 7 % 7];
                base[(i, j - 3)] - 2.0 * base[(i, j - 5)] + delta * base[(i, j)]
            } else {
                base[(i, j)]
            }
        });
        let (screened, exact, _) = decisions(&x, &w, 1e-8);
        assert_eq!(screened, exact);
        assert!(exact.iter().any(|&k| !k));
    }

    fn data() -> (Mat<f64>, Vec<f64>) {
        let x = Mat::from_fn(40, 2, |i, j| {
            if j == 0 {
                1.0
            } else {
                f64::from(u32::try_from(i).unwrap()) / 10.0
            }
        });
        let y = (0..40)
            .map(|i| {
                0.5 + f64::from(u32::try_from(i % 7).unwrap()) * 0.3
                    + f64::from(u32::try_from(i).unwrap()) / 20.0
            })
            .collect();
        (x, y)
    }

    #[test]
    fn tweedie_at_power_two_is_the_gamma_fit() {
        let (x, y) = data();
        let gamma = Glm::new(Family::Gamma, Link::Log)
            .fit5(x.as_ref(), &y, None, None, None)
            .unwrap();
        let tweedie = Glm::new(Family::Tweedie { power: 2.0 }, Link::Log)
            .fit5(x.as_ref(), &y, None, None, None)
            .unwrap();
        assert_eq!(gamma.coefficients, tweedie.coefficients);
        assert_eq!(gamma.rank, 2);
    }

    #[test]
    fn tweedie_between_one_and_two_fits() {
        let (x, mut y) = data();
        y[3] = 0.0;
        let fit = Glm::new(Family::Tweedie { power: 1.5 }, Link::Log)
            .fit5(x.as_ref(), &y, None, None, None)
            .unwrap();
        assert!(fit.converged && fit.deviance.is_finite() && fit.dispersion.unwrap() > 0.0);
    }

    #[test]
    fn a_ridge_shrinks_the_slope() {
        let (x, y) = data();
        let plain = Glm::new(Family::Gaussian, Link::Identity)
            .fit5(x.as_ref(), &y, None, None, None)
            .unwrap();
        let ridged = Glm {
            ridge: 50.0,
            ..Glm::new(Family::Gaussian, Link::Identity)
        }
        .fit5(x.as_ref(), &y, None, None, None)
        .unwrap();
        assert!(ridged.coefficients[1].unwrap().abs() < plain.coefficients[1].unwrap().abs());
    }

    #[test]
    fn a_ridge_needs_a_constant_first_column() {
        let (x, y) = data();
        let swapped = Mat::from_fn(x.nrows(), 2, |i, j| x[(i, 1 - j)]);
        let ridged = Glm {
            ridge: 50.0,
            ..Glm::new(Family::Gaussian, Link::Identity)
        };
        assert_eq!(
            ridged.fit5(swapped.as_ref(), &y, None, None, None).err(),
            Some(Error::NotIntercept { column: 0 })
        );
    }

    #[test]
    fn a_family_refuses_the_links_of_a_probability_for_a_count() {
        let (x, y) = data();
        for family in [Family::Poisson, Family::Gamma, Family::QuasiPoisson] {
            for link in [Link::Logit, Link::Probit, Link::Cloglog] {
                assert!(matches!(
                    Glm::new(family, link).fit5(x.as_ref(), &y, None, None, None),
                    Err(Error::Unsupported { .. })
                ));
            }
            assert!(family.supports(family.canonical_link()));
        }
    }

    #[test]
    fn tweedie_parameters_and_zeros_are_checked() {
        let (x, y) = data();
        let between = Glm::new(Family::Tweedie { power: 0.5 }, Link::Log);
        assert!(matches!(
            between.fit5(x.as_ref(), &y, None, None, None).unwrap_err(),
            Error::Input(epistat_core::InputError::Domain {
                what: "Tweedie power",
                ..
            })
        ));
        let mut zero = y.clone();
        zero[0] = 0.0;
        let above_two = Glm::new(Family::Tweedie { power: 2.5 }, Link::Log);
        assert!(matches!(
            above_two.fit5(x.as_ref(), &zero, None, None, None),
            Err(Error::Response { row: 0, .. })
        ));
        let gamma = Glm::new(Family::Gamma, Link::Log);
        assert!(matches!(
            gamma.fit5(x.as_ref(), &zero, None, None, None),
            Err(Error::Response { row: 0, .. })
        ));
        let two = Glm::new(Family::Tweedie { power: 2.0 }, Link::Log);
        assert!(two.fit5(x.as_ref(), &zero, None, None, None).is_ok());
        let compound = Glm::new(Family::Tweedie { power: 1.5 }, Link::Log);
        assert!(compound.fit5(x.as_ref(), &zero, None, None, None).is_ok());
    }

    #[test]
    fn an_aliased_column_has_no_coefficient() {
        let (x, y) = data();
        let wide = Mat::from_fn(
            40,
            3,
            |i, j| if j < 2 { x[(i, j)] } else { 2.0 * x[(i, 1)] },
        );
        let fit = Glm::new(Family::Gaussian, Link::Identity)
            .fit5(wide.as_ref(), &y, None, None, None)
            .unwrap();
        let plain = Glm::new(Family::Gaussian, Link::Identity)
            .fit5(x.as_ref(), &y, None, None, None)
            .unwrap();
        assert_eq!(fit.rank, 2);
        assert_eq!(fit.coefficients[2], None);
        assert_eq!(fit.standard_errors()[2], None);
        assert_eq!(fit.covariance.get(2, 1), None);
        assert_eq!(fit.coefficients[..2], plain.coefficients[..]);
        assert_eq!(fit.standard_errors()[..2], plain.standard_errors()[..]);
    }

    #[test]
    fn no_residual_degrees_of_freedom_leaves_the_dispersion_undefined() {
        let x = Mat::from_fn(2, 2, |i, j| if j == 0 { 1.0 } else { i as f64 });
        let fit = Glm::new(Family::Gaussian, Link::Identity)
            .fit5(x.as_ref(), &[1.0, 2.0], None, None, None)
            .unwrap();
        assert_eq!(fit.dispersion, None);
        assert_eq!(fit.standard_errors(), [None, None]);
    }

    #[test]
    fn errors() {
        let (x, y) = data();
        let glm = Glm::new(Family::Binomial, Link::Logit);
        assert!(matches!(
            glm.fit5(x.as_ref(), &y, None, None, None),
            Err(Error::Response { .. })
        ));
        assert!(matches!(
            glm.fit5(x.as_ref(), &y[..3], None, None, None),
            Err(Error::Input(epistat_core::InputError::Length { .. }))
        ));
        let gaussian = Glm::new(Family::Gaussian, Link::Identity);
        let mut weights = vec![1.0; 40];
        weights[5] = -1.0;
        assert!(matches!(
            gaussian.fit5(x.as_ref(), &y, Some(&weights), None, None),
            Err(Error::Input(epistat_core::InputError::Domain {
                what: "weights",
                ..
            }))
        ));
        let loose = gaussian.tolerance(0.0);
        assert!(matches!(
            loose.fit5(x.as_ref(), &y, None, None, None).unwrap_err(),
            Error::Input(epistat_core::InputError::Domain {
                what: "tolerance",
                ..
            })
        ));
    }

    #[test]
    fn the_coefficient_rule_refuses_a_bad_tolerance_and_ends_nearer_the_maximum() {
        let (x, y) = data();
        let model = Glm::new(Family::Gamma, Link::Log);
        let refused = model
            .clone()
            .convergence(ConvergenceRule::DevianceAndCoefficients(-1.0));
        assert!(matches!(
            refused.fit5(x.as_ref(), &y, None, None, None).unwrap_err(),
            Error::Input(epistat_core::InputError::Domain {
                what: "coefficient tolerance",
                ..
            })
        ));
        let coefficients = |model: Glm| -> (Vec<f64>, usize) {
            let fit = model.fit5(x.as_ref(), &y, None, None, None).unwrap();
            assert!(fit.converged);
            let beta = fit.coefficients.iter().map(|b| b.unwrap()).collect();
            (beta, fit.iterations)
        };
        let (deviance_only, iterations) = coefficients(model.clone());
        let (both, more) = coefficients(
            model
                .clone()
                .convergence(ConvergenceRule::DevianceAndCoefficients(1e-8)),
        );
        let (tight, _) = coefficients(
            model
                .clone()
                .tolerance(1e-15)
                .convergence(ConvergenceRule::DevianceAndCoefficients(1e-14)),
        );
        let scales = column_scales(x.as_ref(), None);
        assert!(more > iterations, "{more} against {iterations}");
        // A step below 1e-8 leaves at most about that distance when the
        // iteration contracts by less than a half per step.
        let distance = coefficient_change(&both, &tight, &scales);
        assert!(distance < 1e-8, "{distance}");
        assert!(coefficient_change(&deviance_only, &tight, &scales) > distance);
    }

    #[test]
    fn the_coefficient_rule_extends_the_iteration_but_fails_no_fit() {
        let (x, y) = data();
        let model = Glm::new(Family::Gamma, Link::Log);
        let deviance_only = model.fit5(x.as_ref(), &y, None, None, None).unwrap();
        assert!(deviance_only.converged);
        let limit = deviance_only.iterations + 2;
        // A coefficient tolerance no step reaches: the deviance rule holds
        // in the last iteration, so the fit is converged at the limit.
        let unreachable = model
            .clone()
            .convergence(ConvergenceRule::DevianceAndCoefficients(1e-300))
            .max_iterations(limit);
        let fit = unreachable.fit5(x.as_ref(), &y, None, None, None).unwrap();
        assert!(fit.converged);
        assert_eq!(fit.iterations, limit);
        // Stopped before the deviance rule holds, the fit has not converged,
        // with or without the coefficient rule.
        for rule in [
            ConvergenceRule::Deviance,
            ConvergenceRule::DevianceAndCoefficients(1e-300),
        ] {
            let short = model
                .clone()
                .convergence(rule)
                .max_iterations(deviance_only.iterations - 1);
            assert!(matches!(
                short.fit5(x.as_ref(), &y, None, None, None),
                Err(Error::Refused(_))
            ));
            let fit = short
                .policy(FitPolicy::strict().accept_non_convergence())
                .fit5(x.as_ref(), &y, None, None, None)
                .unwrap();
            assert!(!fit.converged);
            assert_eq!(fit.iterations, deviance_only.iterations - 1);
        }
        assert!(converges(true, false, true));
        assert!(!converges(true, false, false));
        assert!(!converges(false, true, true));
    }

    #[test]
    fn the_coefficient_change_is_relative_above_one_and_absolute_below() {
        assert_eq!(
            column_scales(
                Mat::from_fn(2, 1, |i, _| [3.0, 4.0][i]).as_ref(),
                Some(&[1.0, 1.0])
            ),
            [12.5_f64.sqrt()]
        );
        assert_eq!(
            column_scales(
                Mat::from_fn(2, 1, |i, _| [3.0, 4.0][i]).as_ref(),
                Some(&[0.0, 0.0])
            ),
            [0.0]
        );
        let change = coefficient_change(&[100.0, 0.001], &[101.0, 0.0], &[1.0, 1.0]);
        assert!((change - 1.0 / 101.0).abs() < 1e-15);
        let change = coefficient_change(&[0.0, 0.001], &[0.0, 0.0], &[1.0, 0.5]);
        assert!((change - 0.0005 / 1.0005).abs() < 1e-15);
        assert_eq!(coefficient_change(&[1.0], &[2.0], &[0.0]), 0.0);
        assert_eq!(
            coefficient_change(&[f64::NAN], &[2.0], &[1.0]),
            f64::INFINITY
        );
    }

    #[test]
    fn predict_on_the_rows_of_the_fit_is_the_fit() {
        let (x, y) = data();
        let mut offset = vec![0.0; 40];
        offset[3] = 0.25;
        let wide = Mat::from_fn(
            40,
            3,
            |i, j| if j < 2 { x[(i, j)] } else { 2.0 * x[(i, 1)] },
        );
        for (model, design) in [
            (Glm::new(Family::Gamma, Link::Log), &x),
            (Glm::new(Family::Gaussian, Link::Identity), &wide),
        ] {
            let fit = model
                .fit5(design.as_ref(), &y, None, Some(&offset), None)
                .unwrap();
            let eta = fit
                .linear_predictor_at(design.as_ref(), Some(&offset))
                .unwrap();
            let mu = fit.mean_at(design.as_ref(), Some(&offset)).unwrap();
            let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&eta), bits(&fit.linear_predictor));
            assert_eq!(bits(&mu), bits(&fit.fitted));
        }
        let fit = Glm::new(Family::Gamma, Link::Log)
            .fit5(x.as_ref(), &y, None, None, None)
            .unwrap();
        assert!(matches!(
            fit.mean_at(wide.as_ref(), None),
            Err(Error::Input(epistat_core::InputError::Length { .. }))
        ));
    }

    #[test]
    fn full_rank_refuses_aliased_and_unconverged_fits() {
        let (x, y) = data();
        let model = Glm::new(Family::Gaussian, Link::Identity);
        let fit = model.fit5(x.as_ref(), &y, None, None, None).unwrap();
        let coefficients = fit.full_rank().unwrap();
        assert_eq!(
            coefficients.iter().map(|c| Some(*c)).collect::<Vec<_>>(),
            fit.coefficients
        );
        let wide = Mat::from_fn(
            40,
            3,
            |i, j| if j < 2 { x[(i, j)] } else { 2.0 * x[(i, 1)] },
        );
        let aliased = model.fit5(wide.as_ref(), &y, None, None, None).unwrap();
        assert_eq!(aliased.full_rank(), Err(Error::Aliased { column: 2 }));
        let short = Glm::new(Family::Gamma, Link::Log)
            .max_iterations(1)
            .policy(FitPolicy::strict().accept_non_convergence());
        let unconverged = short.fit5(x.as_ref(), &y, None, None, None).unwrap();
        assert!(!unconverged.converged);
        assert!(matches!(
            unconverged.full_rank(),
            Err(Error::Refused(refusal)) if epistat_core::Classify::code(&*refusal) == epistat_core::Concept::NotConverged
        ));
    }

    #[test]
    fn a_ridge_step_is_halved_by_the_penalised_deviance() {
        // A rare level whose one zero carries most of its weight. From the estimates
        // under equal weights a full step overshoots, and without halving the
        // iteration cycles.
        let n = 2_000;
        let x = Mat::from_fn(n, 2, |i, j| f64::from(j == 0 || i < 38));
        let y: Vec<f64> = (0..n)
            .map(|i| f64::from(if i < 38 { i > 0 } else { i % 70 > 0 }))
            .collect();
        let mut weights = vec![1.0; n];
        weights[0] = 6.0;
        weights[1..38].fill(0.05);
        let start = [4.2, -0.6];
        let full = Glm::new(Family::Binomial, Link::Logit)
            .ridge(1e-4)
            .max_iterations(50)
            .policy(FitPolicy::strict().accept_non_convergence());
        let halved = full.clone().step_halving(StepHalving::Rising);
        let fit = |model: &Glm, start: &[f64]| {
            model.fit5(x.as_ref(), &y, Some(&weights), None, Some(start))
        };
        assert!(!fit(&full, &start).is_ok_and(|fit| fit.converged));
        let estimate = fit(&halved, &start).unwrap();
        assert!(estimate.converged);
        let eta = estimate.linear_predictor[0];
        let share = 37.0 * 0.05 / (6.0 + 37.0 * 0.05);
        assert!((math::expit(eta) - share).abs() < 1e-3);

        // From the unpenalised estimates a strong ridge raises the deviance, and the
        // penalised criterion still lets the steps through.
        let start: Vec<f64> = estimate.full_rank().unwrap();
        let strong = halved.clone().ridge(50.0);
        let warm = fit(&strong, &start).unwrap().full_rank().unwrap();
        let cold = fit(&strong, &[4.0, 0.0]).unwrap().full_rank().unwrap();
        for (a, b) in warm.iter().zip(&cold) {
            assert!((a - b).abs() < 1e-5, "{a} {b}");
        }
        assert!(warm[1].abs() < 0.5 * start[1].abs());
    }

    /// Three of 2,000 rows have outcomes 400 times the others. The full step from the
    /// intercept-only model lowers the deviance and puts their linear predictor near 400.
    #[test]
    fn a_gamma_step_that_goes_too_long_is_halved() {
        let n = 2_000;
        let x = Mat::from_fn(n, 2, |i, j| f64::from(j == 0 || i < 3));
        let y: Vec<f64> = (0..n)
            .map(|i| if i < 3 { 400.0 } else { 1.0 } * (1.0 + (i % 5) as f64))
            .collect();
        let start = [math::ln(y.iter().sum::<f64>()) - math::ln(n as f64), 0.0];
        let rising = Glm::new(Family::Gamma, Link::Log)
            .max_iterations(50)
            .step_halving(StepHalving::Rising)
            .policy(FitPolicy::strict().accept_non_convergence());
        let model = rising
            .clone()
            .step_halving(StepHalving::SufficientDecrease(0.1));
        let fit = |model: &Glm| model.fit5(x.as_ref(), &y, None, None, Some(&start));
        assert!(!fit(&rising).is_ok_and(|fit| fit.converged));
        let estimate = fit(&model).unwrap();
        assert!(estimate.converged);
        // One indicator: each group's fitted mean is its mean outcome, 800 in the three.
        assert!((estimate.linear_predictor[0] - math::ln(800.0_f64)).abs() < 1e-4);

        for share in [0.0, 0.5, f64::NAN] {
            let bad = model
                .clone()
                .step_halving(StepHalving::SufficientDecrease(share));
            assert!(matches!(fit(&bad).unwrap_err(), Error::Input(_)));
        }
    }

    #[test]
    fn kept_columns_are_those_of_the_fit() {
        let (x, y) = data();
        let wide = Mat::from_fn(40, 5, |i, j| match j {
            0 | 1 => x[(i, j)],
            2 => 2.0 * x[(i, 1)],
            3 => f64::from(u32::from(i % 3 == 0)),
            _ => 0.0,
        });
        let model = Glm::new(Family::Gaussian, Link::Identity);
        let fit = model.fit5(wide.as_ref(), &y, None, None, None).unwrap();
        let kept = kept_columns(wide.as_ref(), &[1.0; 40], model.tolerance);
        assert_eq!(kept, [true, true, false, true, false]);
        let fitted: Vec<bool> = fit.coefficients.iter().map(Option::is_some).collect();
        assert_eq!(kept, fitted);
    }

    /// Inside `epistat_linalg::serial::run` a fit, its sandwich and the test
    /// for separation run their row loops on the calling thread, over rows
    /// enough for several chunks, and give the bits they give on the pool,
    /// also as tasks of a parallel loop.
    #[test]
    fn a_fit_on_the_calling_thread_has_the_bits_of_the_pooled_one() {
        use rayon::prelude::*;

        let n = 3 * crate::columns::rows::CHUNK + 11;
        let base = design(n, 4, 17);
        // The last column repeats the second, so the aliased columns are
        // decided by Gram-Schmidt.
        let x = Mat::from_fn(n, 5, |i, j| base[(i, j.min(3) - usize::from(j == 4) * 2)]);
        let y: Vec<f64> = (0..n)
            .map(|i| f64::from(u8::from(base[(i, 1)] + 0.5 * base[(i, 2)] > 0.3)))
            .collect();
        let mut noisy = y.clone();
        for (i, v) in noisy.iter_mut().enumerate() {
            if i % 7 == 0 {
                *v = 1.0 - *v;
            }
        }
        let w = weights(n);
        let labels: Vec<u32> = (0..n).map(|i| u32::try_from(i / 4).unwrap()).collect();
        let clusters = epistat_inference::Clusters::from_labels_first_seen(&labels).unwrap();
        let everything = || {
            let data = GlmData::builder(x.as_ref(), &noisy)
                .weights(epistat_core::CaseWeights::new(&w).unwrap())
                .build()
                .unwrap();
            let fit = Glm::new(Family::Binomial, Link::Logit)
                .fit_data(&data)
                .unwrap();
            let mut out: Vec<u64> = fit
                .estimates()
                .iter()
                .map(|b| b.map_or(u64::MAX, f64::to_bits))
                .collect();
            let sandwich = fit
                .sandwich_data(&data, Some(&clusters), crate::SandwichType::Unadjusted)
                .unwrap();
            for i in 0..5 {
                for j in 0..5 {
                    for v in [fit.covariance().get(i, j), sandwich.get(i, j)] {
                        out.push(v.map_or(u64::MAX, f64::to_bits));
                    }
                }
            }
            let separable = GlmData::builder(x.as_ref(), &y).build().unwrap();
            out.push(u64::from(
                crate::separation::check(&separable).unwrap().separated(),
            ));
            out.push(u64::from(
                crate::separation::check(&data).unwrap().separated(),
            ));
            out
        };
        let pooled = everything();
        assert_eq!(pooled[4], u64::MAX, "the repeated column is aliased");
        assert_eq!(epistat_linalg::serial::run(everything), pooled);
        let tasks: Vec<Vec<u64>> = (0..3)
            .into_par_iter()
            .map(|_| epistat_linalg::serial::run(everything))
            .collect();
        assert!(tasks.iter().all(|bits| *bits == pooled));
    }
}
