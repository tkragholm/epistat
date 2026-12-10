//! Shared gamma frailty Cox models, as `survival::coxph` with
//! `frailty(cluster, distribution = "gamma")`. The shared log-normal frailty
//! of `coxme` is in [`lognormal`], on the same penalised fit.
//!
//! # The model
//!
//! Row $j$ of cluster $i$ has the hazard $z_i h_0(t) \exp(x_j^\top \beta + o_j)$,
//! where the frailty $z_i$ is gamma distributed with mean 1 and variance
//! $\theta$, shared by the rows of the cluster \[1\] \[2\]. The estimands are
//! the coefficients $\beta$, conditional on the cluster, and $\theta$, which
//! measures the dependence within clusters. Kendall's tau of two members of a
//! cluster is $\theta / (\theta + 2)$
//! \[6\]. Clusters are the cluster column of the [`SurvData`], which is
//! required. Strata give each stratum its own $h_0$ with the frailties shared
//! across strata, entry times make rows (start, stop] intervals of a counting
//! process, and case weights and an offset enter as in [`Cox::fit`](crate::cox::Cox::fit).
//!
//! # Penalised partial likelihood
//!
//! With $w_i = \log z_i$ as parameters and $\nu = 1 / \theta$, the fit
//! maximises
//!
//! $$
//! \mathrm{PPL}(\beta, w) = l(\beta, w) - \nu \sum_i \bigl(e^{w_i} - w_i\bigr),
//! $$
//!
//! where $l$ is the Cox partial log likelihood (Breslow or Efron) with linear
//! predictor $x_j^\top \beta + o_j + w_{i(j)}$ \[4\] \[5\]. $l$ does not change when
//! the same constant is added to every $w_i$, and the penalty is smallest when
//! the frailties have mean 1, so after every step the $w_i$ are shifted to
//! $\operatorname{mean}(e^{w}) = 1$, which is also where the maximum lies. At the
//! maximum the score of $w_i$ gives
//! $e^{w_i} = (\nu + D_i) / (\nu + \Lambda_i)$, with $D_i$ the
//! weighted events of the cluster and $\Lambda_i$ its Breslow cumulative hazard
//! without the frailty, which is the E-step of the EM algorithm below, so for
//! Breslow ties the two fits have the same solution \[5\].
//!
//! # Score and information
//!
//! At an event time $t$ of a stratum with $d$ events, Efron's approximation has
//! terms $k = 0, \dots, d - 1$ with weight $u$ (the mean case weight of the events)
//! and fraction $f_k = k / d$, Breslow's one term with $u$ the summed weight and
//! $f = 0$. With $r_j = c_j \exp(\eta_j)$, the case weight $c_j$ and the
//! linear predictor $\eta_j$ including the frailty, and the sums
//! $S_0$, $S_1$, $S_2$ over the
//! risk set and $E_0$, $E_1$, $E_2$ over the events at $t$, a term has the
//! denominators $D_r = S_r - f E_r$, as in [`crate::cox`]. The coefficient
//! block of the information is that of the Cox model. For the frailties, form at
//! each event time
//!
//! $$
//! \begin{aligned}
//! h &= \sum_k u / D_0, & g &= \sum_k u f_k / D_0, \cr
//! k_1 &= \sum_k u / D_0^2, & k_2 &= \sum_k u f_k / D_0^2, \cr
//! k_3 &= \sum_k u f_k^2 / D_0^2, \cr
//! m_1 &= \sum_k u D_1 / D_0^2, & m_2 &= \sum_k u f_k D_1 / D_0^2
//! \end{aligned}
//! $$
//!
//! and their sums $H$, $M_1$ and $K_1$ over the event times of the stratum. A row
//! is in the risk set of every term at a time except its own event time, where
//! Efron's $k$-th term counts it with weight $1 - f_k$. With $dH_j$ the sum of $h$
//! over the times the row is at risk less $g$ at its own event time, and $dM_j$
//! likewise from $m_1$ and $m_2$, both differences of the running sums:
//!
//! $$
//! \begin{aligned}
//! U_{w_i} &= \sum_{j \in i} (c_j \delta_j - r_j\thinspace dH_j) - \nu (e^{w_i} - 1) \cr
//! I_{\beta, w_i} &= \sum_{j \in i} r_j (x_j\thinspace dH_j - dM_j) \cr
//! I_{w_i, w_i} &= \sum_{j \in i} r_j\thinspace dH_j - \sum_t \bigl(k_1 R_i^2 - 2 k_2 R_i E_i + k_3 E_i^2\bigr) + \nu e^{w_i} \cr
//! I_{w_i, w_m} &= -\sum_t \sum_k u (R_i - f_k E_i)(R_m - f_k E_m) / D_0^2
//! \end{aligned}
//! $$
//!
//! with $\delta_j$ the event indicator, $R_i(t)$ the risk-set total of
//! cluster $i$ and $E_i(t)$ its total over
//! the events at $t$. $R_i$ is constant between the entry and exit times of the
//! cluster's own rows, so the sum over $t$ of $k_1 R_i^2$ is a sum over those
//! segments of $R_i^2$ times the increase of $K_1$, a pass over the cluster's
//! rows. The frailty block is dense, but its product with a vector $v$ needs
//! only one pass: $q(t) = \sum r_j v_{i(j)}$ over the risk set is a running
//! sum, and the product for cluster $i$ is a difference of running sums of
//! $q k_1$ and $q k_2$ over the times its rows are at risk. Nothing of size $G^2$
//! is formed.
//!
//! # Algorithm
//!
//! Newton's method on $\mathrm{PPL}$ with the whole information $H$. The step
//! $H^{-1} U$
//! is solved by conjugate gradients on the $p + G$ parameters, preconditioned by
//! the information with its frailty block replaced by its diagonal $\Delta$,
//! which is solved exactly through the Schur complement
//! $A - B^\top \Delta^{-1} B$ of the coefficient block $A$ and the cross block $B$.
//! The off-diagonal part of the frailty block is small when clusters are small
//! against the risk sets, so few iterations are needed; the solve stops at a
//! relative residual of `1e-12` in the norm of the preconditioner. A step that
//! lowers $\mathrm{PPL}$ is halved, up to 40 times. The iteration has converged when the
//! decrement $U^\top H^{-1} U$ at the last accepted point is at most
//! [`Frailty::tolerance`]; the step it predicts is then taken. The
//! decrement is the squared length of the step in standard errors. At $\theta = 0$
//! the model is the Cox model, fitted by Newton's method on the coefficients
//! alone with the frailties at 0. Each fit of a search starts from the fit at
//! the nearest $\theta$ already fitted.
//!
//! `coxph` iterates with the diagonal form of the frailty block (`sparse = TRUE`,
//! its default for more than five clusters) or with the whole information as
//! ordinary penalised columns (`sparse = FALSE`). Both solve the same score
//! equations, so the estimates are the same; the first converges linearly, and
//! the second needs $G^2$ memory.
//!
//! # Covariance matrices
//!
//! The variance of $\hat\beta$ conditions on $\theta$ and is one of two forms.
//! `covariance` is the coefficient block of $H^{-1}$, found by $p$ solves of the
//! conjugate gradient method, `var` of `coxph(sparse = FALSE)`, and
//! `covariance_sandwich` is that of $H^{-1} (H - P) H^{-1}$ with $P$ the
//! penalty's curvature $\nu e^{w_i}$, its `var2`. `diagonal_covariance` is
//! $(A - B^\top \Delta^{-1} B)^{-1}$, the variance of `coxph(sparse = TRUE)`, with its
//! own sandwich and the frailty variances $1 / \Delta_i + b_i^\top V b_i / \Delta_i^2$
//! (`fvar`), with $b_i$ the row of $B$ for cluster $i$ and $V$ the diagonal
//! covariance. The two forms differ by a few percent \[5\]; on `kidney` the diagonal
//! form's standard errors are 2 percent larger. Both condition on $\theta$ and
//! ignore its uncertainty. When a conjugate gradient solve does not meet its
//! tolerance in 500 iterations the exact covariances are `None`.
//!
//! # The profile likelihood of $\theta$
//!
//! For Breslow ties and case weights of 1 the marginal likelihood, with the
//! frailties integrated out and the baseline hazard profiled out, is
//!
//! $$
//! \sum_{\text{events}} \bigl(x^\top\beta + o + \log dH_0\bigr) +
//! \sum_i \Bigl[\log\Gamma(\nu + D_i) - \log\Gamma(\nu) +
//! D_i \log\theta - (\nu + D_i) \log(1 + \theta \Lambda_i)\Bigr]
//! $$
//!
//! \[2\] \[3\] \[6\]. At the maximum over $\beta$ and $h_0$ it equals the corrected
//! likelihood of `coxph`,
//!
//! $$
//! c(\theta) = l + \nu \sum_i w_i + \sum_i \Bigl[D_i - \nu \log(1 + D_i / \nu) +
//! \sum_{m=1}^{D_i} \log\bigl(1 - m / (\nu + D_i)\bigr)\Bigr],
//! $$
//!
//! (`frailty.gammacon`) with $D_i$ the unweighted events, up to the constant
//! $\sum_k (d_k \log d_k - d_k)$ over the event times, which $c$ leaves out so that
//! $c(0)$ is the Cox partial log likelihood. `marginal_log_likelihood` is $c$, on
//! that scale. The two forms of the correction are computed without
//! cancellation for large $\nu$. With Efron ties $c$ is the same expression with
//! Efron's $l$, as in `coxph`, and is not a likelihood. With case weights other
//! than 1 there is no marginal likelihood: `marginal_log_likelihood` is `None`,
//! and $\theta$ can only be fixed.
//!
//! [`Theta::Profile`] maximises $c$ over $\log\theta$, bracketing the maximum
//! from $\theta = 0$ and 1 by steps of factors of 4, down to the last power of 4
//! above `1e-6`, about `4e-6`, and up to `1e4`. A fit that fails at a trial
//! $\theta$ ends the search with [`Error::Frailty`], which names that $\theta$ and
//! holds the failure. When $c$ still rises at `1e4` the fit is at the last
//! $\theta$ tried and is not an estimate (`ThetaStatus::Unbounded`).
//!
//! With Breslow ties $c$ is a profile likelihood, and its derivative in $\theta$
//! is, by the envelope theorem, the partial derivative of the marginal log
//! likelihood above at the fit's coefficients and baseline hazard \[2\] \[5\],
//!
//! $$
//! \frac{dc}{d\theta} = \sum_i \Bigl[ -\nu^2 \bigl(\psi(\nu + D_i) - \psi(\nu)\bigr) + \frac{D_i}{\theta} +
//! \nu^2 \log(1 + \theta \Lambda_i) - \frac{(\nu + D_i) \Lambda_i}{1 + \theta \Lambda_i} \Bigr],
//! $$
//!
//! with $\psi$ the digamma function and $\Lambda_i$ from the fit at $\theta$, computed in a form without
//! cancellation as $\theta$ goes to 0, where it is the score of Commenges and
//! Andersen, $\tfrac12 \sum_i \bigl[(D_i - \Lambda_i)^2 - D_i\bigr]$ from the Cox fit \[10\]
//! (`score_at_zero`). The bracketing follows the sign of this score from
//! $\theta = 1$, and the estimate is its root on $\log\theta$ by the ITP method
//! (`epistat_optim::root::itp`). The estimate is 0 (`ThetaStatus::Boundary`)
//! when the score at 0 is at most 0 and $c$ is not higher at the smallest
//! $\theta$ of the bracketing than at 0; when the score at 0 is positive and the
//! score is negative down to that $\theta$, the root lies between 0 and it and is
//! found on $\theta$ itself. A score at 0 that is not positive with $c$ higher at
//! the smallest $\theta$ is an error. The profile-likelihood interval
//! (`theta_interval`) is the two roots of $c(\theta) - c(\hat\theta) + q / 2$,
//! $q$ the chi-square quantile on one degree of freedom at
//! [`Frailty::level`], found by the same root finder after the same
//! steps, with the lower limit 0 when $c(0)$ is above the cut. The standard
//! error of $\log\theta$ (`ln_theta_se`) is from the second derivative of $c$
//! in $\log\theta$ by a central difference of its score with steps of `1e-3`,
//! whose truncation error is of the order of `1e-6` relative.
//!
//! With Efron ties $c$ is not a likelihood and the score above does not
//! apply. The search fits $\theta = 0$, 1 and $1/4$, steps by factors of 4 until
//! $c$ is bracketed and runs Brent's minimiser ([`epistat_optim::brent`]) on
//! the bracket; when $c$ still rises towards 0 at about `4e-6`, the estimate
//! is 0, so a maximum below that is reported as 0. Neither interval nor
//! standard error is given.
//!
//! When every cluster has one row the data do not identify $\theta$, and an
//! estimate other than the boundary is an error.
//!
//! `coxph`'s default search stops before the maximum: its estimate is the last
//! $\theta$ it tried, on `kidney` with Efron ties 0.4122 where the maximum is at
//! 0.4078. To reproduce a `coxph` fit, pass its reported $\theta$ as
//! [`Theta::Fixed`]; every other output then agrees with `coxph`. The
//! likelihood ratio test of $\theta = 0$ compares $c$ with the Cox model on the
//! boundary of the parameter space, with the 50:50 mixture of 0 and chi-square
//! on one degree of freedom of Self and Liang \[8\].
//!
//! # EM
//!
//! [`FrailtyMethod::Em`] alternates a Cox fit of [`Cox::fit`](crate::cox::Cox::fit) with the offset
//! $o_j + \log z_i$ (the M-step for $\beta$ and the Breslow $h_0$) and the E-step
//! $z_i = (\nu + D_i) / (\nu + \Lambda_i)$ \[2\] \[3\], and computes the marginal
//! likelihood above from the gamma integral, on the scale of $c$. It stops when
//! the marginal likelihood changes by less than its tolerance, relative. It
//! converges linearly, often in tens of steps, each a Cox fit, and is offered as
//! an independent route to the same estimate and likelihood, for Breslow ties
//! and case weights of 1 only. Its covariance is that of the penalised fit at
//! the EM solution.
//!
//! # Entry times
//!
//! Entry times are the start of the rows' intervals at risk, as in `coxph`. The
//! gamma distribution of the frailties is then that of the clusters as they are
//! observed. This is right for follow-up split into intervals and for
//! time-varying covariates; it is not right when clusters enter late and are
//! selected by having survived to entry, whose frailties are then not gamma
//! with mean 1 \[7\]. The likelihood corrected for such selection is not built.
//!
//! # Results that are not numbers, and invalid input
//!
//! An aliased column, constant or a linear combination of those before it over
//! the rows used (by the $LDL^\top$ factorisation of their weighted correlation
//! matrix with a pivot floor of `1e-10`), has `None` for its coefficient and its
//! covariances. A cluster whose rows all have weight zero has no frailty. A
//! missing cluster column, exact ties, a $\theta$ that is negative or not finite,
//! an estimated $\theta$ or EM with case weights other than 1, EM with Efron ties,
//! no event, and an information that is not positive definite at a trial point
//! are errors.
//!
//! # Scale
//!
//! An evaluation is one sweep over the rows in each stratum, $O(n p^2)$, a pass
//! over the rows for the frailty terms, $O(n p)$, and a pass over the clusters'
//! rows in time order. A conjugate gradient iteration is $O(n + G p)$. The
//! memory is $O(n p + G p + T p)$ with $T$ event times. Rows are sorted once.
//! The work is serial and in a fixed order, so the result does not depend on the
//! number of threads. At $10^5$ rows in $2.5 \times 10^4$ clusters a fit at a fixed
//! $\theta$ takes about 0.15 s on an M-series Mac and the profile search 1.3 s.
//!
//! # Agreement with R
//!
//! The tests compare with `coxph` from `survival` 3.8.12 at fixed $\theta$ with
//! both variance forms, Breslow and Efron ties, strata, entry times, offsets and
//! case weights, up to 5,000 clusters, and with `optimize` on its corrected
//! likelihood. Coefficients and frailties agree
//! to well within bounds derived from R's stopping rule, about `1e-12` standard
//! errors against the dense fits. Two defects of `coxph`'s C code are avoided
//! there: with case weights the diagonal form of `coxph(sparse = TRUE)` leaves
//! out the case weights of the events from the diagonal of the frailty block,
//! so its standard errors are wrong, and with case weights, Efron ties and
//! entry times `coxph` sums the squared weights into Efron's correction and does
//! not converge; that case is compared with a transcription of the penalised
//! likelihood on `coxph`'s own unpenalised fit.
//!
//! # Not built
//!
//! The standard error and the profile interval of $\theta$ for Efron ties, the observed information of $\theta$ of
//! Andersen et al. \[9\], the exact variances of the frailties, and the correction
//! for late entry.
//!
//! # References
//!
//! 1. Vaupel JW, Manton KG, Stallard E. The impact of heterogeneity in individual
//!    frailty on the dynamics of mortality. Demography. 1979;16(3):439-54.
//! 2. Nielsen GG, Gill RD, Andersen PK, Sorensen TIA. A counting process approach
//!    to maximum likelihood estimation in frailty models. Scand J Stat.
//!    1992;19(1):25-43.
//! 3. Klein JP. Semiparametric estimation of random effects using the Cox model
//!    based on the EM algorithm. Biometrics. 1992;48(3):795-806.
//! 4. Ripatti S, Palmgren J. Estimation of multivariate frailty models using
//!    penalized partial likelihood. Biometrics. 2000;56(4):1016-22.
//! 5. Therneau TM, Grambsch PM, Pankratz VS. Penalized survival models and
//!    frailty. J Comput Graph Stat. 2003;12(1):156-75.
//! 6. Hougaard P. Analysis of Multivariate Survival Data. New York: Springer;
//!    2000.
//! 7. van den Berg GJ, Drepper B. Inference for shared-frailty survival models
//!    with left-truncated data. Econom Rev. 2016;35(6):1075-98.
//! 8. Self SG, Liang KY. Asymptotic properties of maximum likelihood estimators
//!    and likelihood ratio tests under nonstandard conditions. J Am Stat Assoc.
//!    1987;82(398):605-10.
//! 9. Andersen PK, Klein JP, Knudsen KM, Palacios RT. Estimation of variance
//!    in Cox's regression model with shared gamma frailties. Biometrics.
//!    1997;53(4):1475-84.
//! 10. Commenges D, Andersen PK. Score test of homogeneity for survival data.
//!     Lifetime Data Anal. 1995;1(2):145-56.

mod em;
pub mod lognormal;
mod penalised;

use std::borrow::Cow;

use epistat_core::role::Weights;
use epistat_core::{
    CodeOrder, Covariance, Diagnostics, Estimator, FitError, FitPolicy, Interval, Level, Missing,
    Table, WeightKind,
};
use epistat_linalg::design::Terms;
use epistat_linalg::{Mat, MatRef};
use epistat_optim::{brent, root};
use epistat_stats::dist::chi_square::{quantile as chi_square_quantile, sf as chi_square_sf};

use self::em::{EmInput, fit_em};
use self::penalised::{Determinant, Eval, Failure, Layout, Penalty, Rows, State};
use crate::bind::{self, Roles};
use crate::check::{check_lengths, refuse_non_finite_matrix};
use crate::covariance;
use crate::cox::CoxTies;
use crate::error::{Error, Result};
use crate::fitted::Naming;
use crate::ldl;
use crate::surv::{Surv, SurvData};
use crate::timefix::TimeFix;
use epistat_kernels::math;

/// The profile search reports $\theta$ as 0 when the profile still rises at the
/// last power of 4 above this.
const THETA_MIN: f64 = 1e-6;
/// Largest $\theta$ the profile search tries.
const THETA_MAX: f64 = 1e4;
/// Pivot floor of the check for aliased columns, on the correlation matrix.
const ALIAS_TOLERANCE: f64 = 1e-10;

/// How the variance of the frailty is chosen.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Theta {
    /// A given variance, finite and not negative. Zero is the Cox model.
    Fixed(f64),
    /// The maximum of the profile marginal log likelihood on $\log\theta$, to
    /// within [`Frailty::theta_tolerance`]: the root of its score for
    /// Breslow ties, Brent's minimiser for Efron ties.
    ///
    /// The maximum is located only to within that tolerance. A change in the
    /// last bits of any arithmetic in the fit, from another mathematical
    /// library, compiler or CPU, can make the search stop at another point
    /// inside it, and moves the estimate and every quantity fitted at it
    /// accordingly. Set a smaller tolerance where more digits must hold.
    Profile,
}

/// How the model is fitted at a given $\theta$.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum FrailtyMethod {
    /// Newton's method on the penalised partial likelihood with the whole
    /// information, `coxph`'s model.
    Penalised,
    /// The EM algorithm on the marginal likelihood, Breslow ties and case
    /// weights of 1 only. It reaches the same estimate as `Penalised` with
    /// Breslow ties, slowly, and computes the marginal likelihood from the
    /// gamma integral rather than from the penalised fit.
    Em {
        /// Most EM steps at one $\theta$.
        max_iterations: usize,
        /// Relative change of the marginal log likelihood at which EM stops.
        tolerance: f64,
    },
}

/// Whether [`Theta::Profile`] with Breslow ties gives the profile-likelihood
/// interval of $\theta$, which costs about ten more fits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum ThetaInterval {
    /// The interval at the fit's level.
    Profile,
    /// No interval, and none of its fits.
    None,
}

epistat_core::spec! {
    /// A Cox model with a shared gamma frailty, R's `coxph` with a
    /// `frailty()` term: the outcome, the terms, the column of the shared
    /// frailty, the strata, weights and offset by column name, how $\theta$ is
    /// chosen and the controls of the fit.
    ///
    /// [`fit`](Self::fit) reads the roles from a [`Table`] and builds the
    /// design from [`terms`](Self::terms) without an intercept. A final fit
    /// that did not converge, or a profile still rising at the largest
    /// $\theta$ tried ([`ThetaStatus::Unbounded`]), is refused with the fit
    /// inside the error unless [`policy`](Self::policy) accepts
    /// non-convergence. [`fit_data`](Self::fit_data) fits a design built by
    /// the caller on a [`SurvData`] whose cluster column holds the frailty
    /// groups.
    ///
    /// ```
    /// use epistat_core::{Table, Tidy};
    /// use epistat_linalg::design::Terms;
    /// use epistat_survival::Surv;
    /// use epistat_survival::frailty::{Frailty, Theta};
    ///
    /// let time = [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0];
    /// let status = [1, 0, 1, 1, 1, 0, 1, 0, 1, 1, 1, 0];
    /// let age = [50.0, 61.0, 45.0, 70.0, 58.0, 49.0, 66.0, 53.0, 62.0, 57.0, 48.0, 64.0];
    /// let family = [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6];
    /// let data = Table::builder()
    ///     .col("time", &time)
    ///     .col("status", &status)
    ///     .col("age", &age)
    ///     .col("family", &family)
    ///     .build()?;
    /// let fit = Frailty::new(Surv::right("time", "status"), "family")
    ///     .terms(Terms::new().numeric("age"))
    ///     .theta(Theta::Fixed(0.5))
    ///     .fit(&data)?;
    /// assert!(fit.ratio("age")?.estimate > 0.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    #[expect(
        clippy::struct_field_names,
        reason = "`frailty` is R's name for the term, and the setter takes it"
    )]
    pub struct Frailty {
        required {
            /// The outcome: the exit time, the entry time for delayed entry,
            /// and the event status.
            surv / get_surv: Surv, r "formula";
            /// The column of the groups that share a frailty, `x` of
            /// `frailty(x)`.
            frailty / get_frailty: String as into, r "frailty";
        }
        optional {
            /// The covariates, built into the design without an intercept.
            terms / get_terms: Terms as into = Terms::new(), r "formula";
            /// Breslow or Efron; exact ties are refused.
            ties / get_ties: CoxTies = CoxTies::Efron, r "ties";
            /// The rule that makes nearly equal times equal.
            timefix / get_timefix: TimeFix = TimeFix::default(), r "timefix";
            /// How $\theta$ is chosen.
            theta / get_theta: Theta = Theta::Profile, r "theta";
            /// How the model is fitted at each $\theta$.
            method / get_method: FrailtyMethod = FrailtyMethod::Penalised, r "method";
            /// The Newton iteration has converged when the decrement
            /// $U^\top H^{-1} U$ is at most this; positive.
            tolerance / get_tolerance: f64 = 1e-10, r "eps";
            /// The most Newton trial points at one $\theta$.
            max_iterations / get_max_iterations: usize = 50, r "outer.max";
            /// The tolerance on $\log\theta$ of the root finder (Breslow ties)
            /// or of Brent's method (Efron ties) for [`Theta::Profile`].
            theta_tolerance / get_theta_tolerance: f64 = 1e-6, r _;
            /// Whether the profile-likelihood interval of $\theta$ is given.
            theta_interval / get_theta_interval: ThetaInterval = ThetaInterval::Profile, r _;
            /// What the fit accepts of a result it flags: non-convergence is
            /// refused unless accepted here.
            policy / get_policy: FitPolicy = FitPolicy::strict(), r _;
            /// The level of every interval the fit reports, the
            /// profile-likelihood interval of $\theta$ among them.
            level / get_level: Level = Level::P95, r _;
            /// What a null in a column a role or term reads does.
            missing / get_missing: Missing = Missing::Error, r "na.action";
            /// The order in which the frailty and strata roles number their
            /// labels.
            code_order / get_code_order: CodeOrder = CodeOrder::Natural, r _;
        }
        maybe {
            /// The event code to model, required when the event column has
            /// several codes, as for [`Cox`](crate::cox::Cox).
            cause / get_cause: u32, r _;
            /// The column of the strata, each with its own baseline hazard.
            strata / get_strata: String as into, r "strata";
            /// The column of the case weights and what they mean. Sampling
            /// weights are refused: the fit has no variance for them.
            weights / get_weights: Weights as into, r "weights";
            /// The column of the offset, added to the linear predictor.
            offset / get_offset: String as into, r "offset";
        }
    }
}

impl Frailty {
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

    /// Fits the model to `data`: the outcome, frailty groups, strata,
    /// weights and offset read from the columns the specification names,
    /// and the design built from its terms without an intercept. The
    /// coefficients are named by the design. See the
    /// [module documentation](self) for the method.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] with the fit when the final fit did not
    /// converge or $\theta$ is unbounded, unless the [`policy`](Self::policy)
    /// accepts non-convergence. [`FitError::Failed`] with [`Error::Input`]
    /// for a role that is not set, a column that is missing, of the wrong
    /// kind or null; [`Error::Linalg`] when the design cannot be built; and
    /// the errors of [`fit_data`](Self::fit_data).
    pub fn fit(
        &self,
        data: &Table<'_>,
    ) -> core::result::Result<FrailtyFit, FitError<FrailtyFit, Error>> {
        self.fit_counted(data, None)
    }

    fn fit_counted(
        &self,
        data: &Table<'_>,
        counts: Option<&[u32]>,
    ) -> core::result::Result<FrailtyFit, FitError<FrailtyFit, Error>> {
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
    /// [`fit`](Self::fit). The specification's roles and terms are not read.
    /// The coefficients are named `x0, x1, ..` by position.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] as for [`fit`](Self::fit). [`FitError::Failed`]
    /// with an input error when `x` has another number of rows than `data`
    /// or a value that is not finite, when the data has no cluster column,
    /// when the ties are exact, when an option is out of its range, when
    /// $\theta$ is estimated or EM is asked for and a case weight is not 1,
    /// when EM is asked for with Efron ties, when the data have sampling
    /// weights, and when a fit meets a risk score that is not finite or an
    /// information that is not positive definite. Under [`Theta::Profile`]
    /// such a failure at a trial $\theta$ is [`Error::Frailty`], which names
    /// the $\theta$.
    pub fn fit_data(
        &self,
        data: &SurvData<'_>,
        x: MatRef<'_, f64>,
    ) -> core::result::Result<FrailtyFit, FitError<FrailtyFit, Error>> {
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
    ) -> core::result::Result<FrailtyFit, FitError<FrailtyFit, Error>> {
        let mut fit = fit(data, x, self)?;
        fit.naming = naming;
        fit.level = *self.get_level();
        bind::settle(fit, |fit| &mut fit.diagnostics, *self.get_policy())
    }
}

fn sampling_refused() -> Error {
    Error::unsupported(
        "weights",
        "weights: a frailty model has no variance for sampling weights",
    )
}

impl Estimator for Frailty {
    type Fit = FrailtyFit;
    type Error = Error;

    fn fit(
        &self,
        data: &Table<'_>,
    ) -> core::result::Result<FrailtyFit, FitError<FrailtyFit, Error>> {
        Self::fit(self, data)
    }

    /// The fit with the resample counts as frequency weights. Estimating
    /// $\theta$ needs case weights of 1, so a resampled fit takes a fixed
    /// $\theta$.
    fn fit_resampled(
        &self,
        data: &Table<'_>,
        counts: &[u32],
    ) -> core::result::Result<FrailtyFit, FitError<FrailtyFit, Error>> {
        self.fit_counted(data, Some(counts))
    }
}

/// How the reported $\theta$ was reached.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThetaStatus {
    /// Given by the caller.
    Fixed,
    /// A maximum of the profile inside the range searched.
    Interior,
    /// Theta is reported as 0: the model is the Cox model and every log
    /// frailty is 0. With Breslow ties the score of $\theta$ at 0 is at most 0
    /// and the profile is not higher at the smallest $\theta$ of the bracketing,
    /// about `4e-6`; with Efron ties the profile rises towards 0 down to that
    /// $\theta$.
    Boundary,
    /// The profile was still rising at the largest $\theta$ tried, `1e4`; the
    /// fit is at that $\theta$ and is not an estimate.
    Unbounded,
}

/// One $\theta$ of a search.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct ThetaStep {
    pub(crate) theta: f64,
    pub(crate) log_partial_likelihood: f64,
    pub(crate) marginal_log_likelihood: Option<f64>,
    pub(crate) converged: bool,
}

impl ThetaStep {
    /// The variance of the frailty.
    #[must_use]
    pub const fn theta(&self) -> f64 {
        self.theta
    }

    /// The partial log likelihood at the solution for this $\theta$.
    #[must_use]
    pub const fn log_partial_likelihood(&self) -> f64 {
        self.log_partial_likelihood
    }

    /// The profile marginal log likelihood, `c.loglik` of `coxph`, `None`
    /// when a case weight is not 1.
    #[must_use]
    pub const fn marginal_log_likelihood(&self) -> Option<f64> {
        self.marginal_log_likelihood
    }

    /// Whether the fit at this $\theta$ converged.
    #[must_use]
    pub const fn converged(&self) -> bool {
        self.converged
    }
}

/// The likelihood-ratio test of $\theta = 0$, on the boundary of the parameter
/// space.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct BoundaryTest {
    pub(crate) statistic: f64,
    pub(crate) p_value: f64,
}

impl BoundaryTest {
    /// Twice the gain of the profile marginal log likelihood over the Cox model.
    #[must_use]
    pub const fn statistic(&self) -> f64 {
        self.statistic
    }

    /// Half the upper tail of the chi-square with one degree of freedom, the
    /// 50:50 mixture of 0 and chi-square 1 of Self and Liang.
    #[must_use]
    pub const fn p_value(&self) -> f64 {
        self.p_value
    }
}

/// A shared gamma frailty Cox model. See the module documentation.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct FrailtyFit {
    pub(crate) coefficients: Vec<Option<f64>>,
    pub(crate) se: Vec<Option<f64>>,
    pub(crate) covariance: Covariance,
    pub(crate) covariance_sandwich: Covariance,
    pub(crate) diagonal_se: Vec<Option<f64>>,
    pub(crate) diagonal_covariance: Covariance,
    pub(crate) diagonal_covariance_sandwich: Covariance,
    pub(crate) frailties: Vec<Option<f64>>,
    pub(crate) frailty_variances: Vec<Option<f64>>,
    pub(crate) theta: f64,
    pub(crate) theta_status: ThetaStatus,
    pub(crate) kendall_tau: f64,
    pub(crate) log_partial_likelihood: f64,
    pub(crate) penalised_log_likelihood: f64,
    pub(crate) marginal_log_likelihood: Option<f64>,
    pub(crate) cox_log_likelihood: Option<f64>,
    pub(crate) likelihood_ratio: Option<BoundaryTest>,
    pub(crate) score_at_zero: Option<f64>,
    pub(crate) theta_score: Option<f64>,
    pub(crate) theta_interval: Option<Interval>,
    pub(crate) ln_theta_se: Option<f64>,
    pub(crate) history: Vec<ThetaStep>,
    pub(crate) n_events: f64,
    pub(crate) n_rows: usize,
    pub(crate) n_used: usize,
    pub(crate) n_clusters: usize,
    pub(crate) naming: Naming,
    pub(crate) level: Level,
    /// The convergence of the final fit, in trial points (Newton) or EM
    /// steps, recorded as not converged also when $\theta$ is unbounded.
    pub(crate) diagnostics: Diagnostics,
}

impl FrailtyFit {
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
    /// information, `p` by `p`, `var` of `coxph(sparse = FALSE)`.
    /// `None` in an entry of an aliased column, and everywhere when the
    /// iterative solve did not meet its tolerance.
    #[must_use]
    pub const fn covariance(&self) -> &Covariance {
        &self.covariance
    }

    /// The covariance with the penalty's curvature taken out,
    /// $H^{-1} (H - P) H^{-1}$, `var2` of `coxph(sparse = FALSE)`.
    #[must_use]
    pub const fn covariance_sandwich(&self) -> &Covariance {
        &self.covariance_sandwich
    }

    /// Standard errors from `diagonal_covariance`.
    #[must_use]
    pub fn diagonal_se(&self) -> &[Option<f64>] {
        &self.diagonal_se
    }

    /// The covariance with the frailty block of the information replaced by
    /// its diagonal, `var` of `coxph(sparse = TRUE)`, the default for more
    /// than five clusters.
    #[must_use]
    pub const fn diagonal_covariance(&self) -> &Covariance {
        &self.diagonal_covariance
    }

    /// `var2` of `coxph(sparse = TRUE)`.
    #[must_use]
    pub const fn diagonal_covariance_sandwich(&self) -> &Covariance {
        &self.diagonal_covariance_sandwich
    }

    /// The log frailty of each cluster of the data, `frail` of `coxph`,
    /// centred so that the frailties have mean 1. `None` for a cluster whose
    /// rows all have weight zero.
    #[must_use]
    pub fn frailties(&self) -> &[Option<f64>] {
        &self.frailties
    }

    /// The variance of each log frailty from the diagonal form, `fvar` of
    /// `coxph(sparse = TRUE)`.
    #[must_use]
    pub fn frailty_variances(&self) -> &[Option<f64>] {
        &self.frailty_variances
    }

    /// The variance of the frailty.
    #[must_use]
    pub const fn theta(&self) -> f64 {
        self.theta
    }

    /// How $\theta$ was reached.
    #[must_use]
    pub const fn theta_status(&self) -> ThetaStatus {
        self.theta_status
    }

    /// Kendall's tau of two members of a cluster, $\theta / (\theta + 2)$.
    #[must_use]
    pub const fn kendall_tau(&self) -> f64 {
        self.kendall_tau
    }

    /// The partial log likelihood at the estimate, `loglik[2]` of `coxph`.
    #[must_use]
    pub const fn log_partial_likelihood(&self) -> f64 {
        self.log_partial_likelihood
    }

    /// The penalised log likelihood that the fit maximises.
    #[must_use]
    pub const fn penalised_log_likelihood(&self) -> f64 {
        self.penalised_log_likelihood
    }

    /// The profile marginal log likelihood at $\theta$, `c.loglik` of `coxph`.
    /// `None` when a case weight is not 1.
    #[must_use]
    pub const fn marginal_log_likelihood(&self) -> Option<f64> {
        self.marginal_log_likelihood
    }

    /// The partial log likelihood of the Cox model without frailty, which is
    /// the marginal log likelihood at $\theta = 0$. `None` when a case weight is
    /// not 1.
    #[must_use]
    pub const fn cox_log_likelihood(&self) -> Option<f64> {
        self.cox_log_likelihood
    }

    /// The test of $\theta = 0$, given when $\theta$ is estimated.
    #[must_use]
    pub const fn likelihood_ratio(&self) -> Option<BoundaryTest> {
        self.likelihood_ratio
    }

    /// The score of the profile marginal log likelihood in $\theta$ at $\theta =$
    /// 0, $\tfrac12 \sum_i \bigl[(D_i - \Lambda_i)^2 - D_i\bigr]$ from the Cox fit. Given
    /// for Breslow ties and case weights of 1 when the Cox model is fitted,
    /// which it is unless $\theta$ is fixed at a positive value with other
    /// weights.
    #[must_use]
    pub const fn score_at_zero(&self) -> Option<f64> {
        self.score_at_zero
    }

    /// The score of the profile in $\theta$ at the reported $\theta$, for Breslow
    /// ties and case weights of 1; near 0 at an interior estimate.
    #[must_use]
    pub const fn theta_score(&self) -> Option<f64> {
        self.theta_score
    }

    /// The profile-likelihood interval of $\theta$ at [`Frailty::level`]:
    /// the values of $\theta$ where the profile is $q / 2$ below its maximum, $q$ the
    /// chi-square quantile on one degree of freedom. The lower limit is 0
    /// when the profile at 0 is above that cut, and the upper limit `None`
    /// when the profile is still above it at `1e4`. Given by
    /// [`Theta::Profile`] with Breslow ties for an interior or boundary
    /// estimate.
    #[must_use]
    pub const fn theta_interval(&self) -> Option<Interval> {
        self.theta_interval
    }

    /// The standard error of $\log\theta$, $\bigl(-c^{\prime\prime}(\log\theta)\bigr)^{-1/2}$ with the
    /// second derivative of the profile from a central difference of its
    /// score, steps of `1e-3` on $\log\theta$. Given by [`Theta::Profile`]
    /// with Breslow ties for an interior estimate where the second
    /// derivative is negative.
    #[must_use]
    pub const fn ln_theta_se(&self) -> Option<f64> {
        self.ln_theta_se
    }

    /// Every $\theta$ fitted, in order.
    #[must_use]
    pub fn history(&self) -> &[ThetaStep] {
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

/// The columns of the design that are not constant and not linear
/// combinations of those before them, over the rows of positive weight.
fn kept_columns(x: MatRef<'_, f64>, used: &[usize], weight: &[f64]) -> Vec<usize> {
    let p = x.ncols();
    let total: f64 = used.iter().map(|&i| weight[i]).sum();
    let mut mean = vec![0.0; p];
    for &i in used {
        for (c, m) in mean.iter_mut().enumerate() {
            *m += weight[i] * x[(i, c)];
        }
    }
    for m in &mut mean {
        *m /= total;
    }
    let mut gram = vec![0.0; p * p];
    for &i in used {
        for r in 0..p {
            let dr = x[(i, r)] - mean[r];
            for c in 0..=r {
                gram[r * p + c] += weight[i] * dr * (x[(i, c)] - mean[c]);
            }
        }
    }
    let scale: Vec<f64> = (0..p).map(|c| gram[c * p + c].sqrt()).collect();
    let varying: Vec<usize> = (0..p).filter(|&c| scale[c] > 0.0).collect();
    let q = varying.len();
    let mut corr = vec![0.0; q * q];
    for (a, &r) in varying.iter().enumerate() {
        for (b, &c) in varying.iter().enumerate().take(a + 1) {
            let v = gram[r * p + c] / (scale[r] * scale[c]);
            corr[a * q + b] = v;
            corr[b * q + a] = v;
        }
    }
    ldl::factorise(&mut corr, q, ALIAS_TOLERANCE);
    varying
        .iter()
        .enumerate()
        .filter(|&(a, _)| corr[a * q + a] != 0.0)
        .map(|(_, &c)| c)
        .collect()
}

/// Whether every cluster has exactly one row of positive weight; `cluster`
/// holds the dense index of each row, `u32::MAX` for a row left out.
fn singletons(cluster: &[u32], g: usize) -> bool {
    let mut size = vec![0_u32; g];
    for &c in cluster {
        if c != u32::MAX {
            size[c as usize] += 1;
        }
    }
    size.iter().all(|&n| n == 1)
}

/// $x - \log(1 + x)$ for $x \ge 0$ without cancellation near 0.
fn x_minus_ln_1p(x: f64) -> f64 {
    if x < 1e-2 {
        let mut term = x * x;
        let mut sum = 0.0;
        for k in 2..=14 {
            let t = term / f64::from(k);
            sum += if k % 2 == 0 { t } else { -t };
            term *= x;
        }
        sum
    } else {
        x - math::ln_1p(x)
    }
}

/// The correction that turns the penalised log likelihood into the profile
/// marginal log likelihood, `frailty.gammacon` of `survival`, for clusters
/// with `events` events each and $\nu = 1 / \theta$.
fn gamma_correction(events: &[u32], nu: f64) -> f64 {
    let mut total = 0.0;
    for &d in events {
        if d == 0 {
            continue;
        }
        let df = f64::from(d);
        let mut term = nu * x_minus_ln_1p(df / nu);
        let denominator = nu + df;
        for m in 1..=d {
            term += math::ln_1p(-f64::from(m) / denominator);
        }
        total += term;
    }
    total
}

/// The `p` by `p` matrix `values` of the fitted columns `kept` placed in a
/// `width` by `width` matrix, `None` in the rows and columns of the aliased
/// columns and everywhere when `values` is `None`.
fn expand(kept: &[usize], width: usize, values: Option<&[f64]>) -> Vec<Option<f64>> {
    let p = kept.len();
    let mut out = vec![None; width * width];
    if let Some(values) = values {
        for (a, &ra) in kept.iter().enumerate() {
            for (b, &rb) in kept.iter().enumerate() {
                out[ra * width + rb] = Some(values[a * p + b]);
            }
        }
    }
    out
}

/// The square roots of the diagonal of a `width` by `width` matrix.
fn standard_errors(m: &[Option<f64>], width: usize) -> Vec<Option<f64>> {
    (0..width)
        .map(|c| m[c * width + c].map(f64::sqrt))
        .collect()
}

/// The fit at one $\theta$.
struct AtTheta {
    theta: f64,
    state: State,
    eval: Eval,
    marginal: Option<f64>,
    iterations: usize,
    converged: bool,
}

/// The frailty distribution of a fit, and for the log-normal how the log
/// determinant of its Laplace approximation is computed and whether the
/// coefficients are integrated out as well.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Distribution {
    Gamma,
    LogNormal {
        determinant: Determinant,
        restricted: bool,
    },
}

struct Problem<'a> {
    layout: Layout,
    distribution: Distribution,
    tolerance: f64,
    max_iterations: usize,
    method: FrailtyMethod,
    em: Option<EmInput<'a>>,
}

fn failure(f: Failure) -> Error {
    match f {
        Failure::NotFinite => Error::undefined(
            "risk score",
            "a risk score or a risk-set total is not finite",
        ),
        Failure::Information => Error::not_positive_definite(
            "information",
            "the penalised information is not positive definite at a trial point",
        ),
    }
}

impl Problem<'_> {
    fn penalty(&self, theta: f64) -> Penalty {
        if theta == 0.0 {
            Penalty::None
        } else if let Distribution::LogNormal { .. } = self.distribution {
            Penalty::Gaussian {
                precision: 1.0 / theta,
            }
        } else {
            Penalty::Gamma { nu: 1.0 / theta }
        }
    }

    fn at(&self, theta: f64, start: &State) -> Result<AtTheta> {
        let layout = &self.layout;
        let penalty = self.penalty(theta);
        let (state, eval, iterations, converged, em_marginal) = match (self.method, &self.em) {
            (FrailtyMethod::Em { .. }, Some(input)) if theta > 0.0 => {
                let em = fit_em(layout, input, theta, start)?;
                let eval = layout
                    .evaluate(&em.state, penalty)
                    .ok_or_else(|| failure(Failure::NotFinite))?;
                (
                    em.state,
                    eval,
                    em.iterations,
                    em.converged,
                    Some(em.marginal),
                )
            }
            _ => {
                let inner = layout
                    .maximise(start, penalty, self.tolerance, self.max_iterations)
                    .map_err(failure)?;
                (
                    inner.state,
                    inner.eval,
                    inner.iterations,
                    inner.converged,
                    None,
                )
            }
        };
        let marginal = if let Distribution::LogNormal {
            determinant,
            restricted,
        } = self.distribution
        {
            let mut value = eval.ppl;
            if theta > 0.0 {
                let log_det = layout
                    .frailty_log_det(&eval, theta, determinant)
                    .ok_or_else(|| failure(Failure::Information))?;
                value -= 0.5 * log_det;
            }
            if restricted {
                let log_det = layout
                    .coefficient_log_det(&eval, penalty, determinant)
                    .ok_or_else(|| failure(Failure::Information))?;
                value -= 0.5 * log_det;
            }
            Some(value)
        } else if !layout.unit_weights {
            None
        } else if let Some(m) = em_marginal {
            Some(m)
        } else if theta == 0.0 {
            Some(eval.loglik)
        } else {
            let nu = 1.0 / theta;
            let sum_w: f64 = state.w.iter().sum();
            Some(eval.loglik + nu * sum_w + gamma_correction(&layout.events, nu))
        };
        Ok(AtTheta {
            theta,
            state,
            eval,
            marginal,
            iterations,
            converged,
        })
    }
}

/// The searches over $\theta$ keep every fit, to start each new one from the
/// fit at the nearest $\theta$.
struct Search<'p, 'a> {
    problem: &'p Problem<'a>,
    fits: Vec<AtTheta>,
}

impl Search<'_, '_> {
    fn nearest(&self, theta: f64) -> State {
        let key = |t: f64| {
            if t > 0.0 {
                math::ln(t)
            } else {
                f64::NEG_INFINITY
            }
        };
        let target = key(theta);
        self.fits
            .iter()
            .filter(|f| f.theta > 0.0 || theta == 0.0)
            .min_by(|a, b| {
                (key(a.theta) - target)
                    .abs()
                    .total_cmp(&(key(b.theta) - target).abs())
            })
            .map_or_else(
                || {
                    let base = self.fits.first().map(|f| f.state.beta.clone());
                    let mut s = State::zero(self.problem.layout.p, self.problem.layout.g);
                    if let Some(beta) = base {
                        s.beta = beta;
                    }
                    s
                },
                |f| f.state.clone(),
            )
    }

    fn run(&mut self, theta: f64) -> Result<f64> {
        let start = self.nearest(theta);
        let fit = self.problem.at(theta, &start)?;
        let m = fit.marginal.expect("searches require case weights of 1");
        self.fits.push(fit);
        Ok(m)
    }

    /// The index of the fit at $\theta$, which is fitted unless it is there.
    /// A failure is [`Error::Frailty`] at $\theta$.
    fn index(&mut self, theta: f64) -> Result<usize> {
        if let Some(i) = self
            .fits
            .iter()
            .position(|f| f.theta.to_bits() == theta.to_bits())
        {
            return Ok(i);
        }
        self.run(theta).map_err(at_theta(theta))?;
        Ok(self.fits.len() - 1)
    }

    /// The profile marginal log likelihood `c` at $\theta$.
    fn marginal(&mut self, theta: f64) -> Result<f64> {
        let i = self.index(theta)?;
        Ok(self.fits[i]
            .marginal
            .expect("searches require case weights of 1"))
    }

    /// The derivative in $\theta$ of `c` at $\theta$, for Breslow ties.
    fn score(&mut self, theta: f64) -> Result<f64> {
        let i = self.index(theta)?;
        let layout = &self.problem.layout;
        let (lambda, _) = layout
            .breslow_cluster_hazards(&self.fits[i].state)
            .ok_or_else(|| at_theta(theta)(failure(Failure::NotFinite)))?;
        Ok(profile_score(&layout.events, &lambda, theta))
    }

    fn history(&self) -> Vec<ThetaStep> {
        self.fits
            .iter()
            .map(|f| ThetaStep {
                theta: f.theta,
                log_partial_likelihood: f.eval.loglik,
                marginal_log_likelihood: f.marginal,
                converged: f.converged,
            })
            .collect()
    }
}

/// A closure that wraps the failure of the fit at $\theta$.
fn at_theta(theta: f64) -> impl FnOnce(Error) -> Error {
    move |source| match source {
        Error::Frailty { .. } => source,
        source => Error::Frailty {
            theta,
            source: Box::new(source),
        },
    }
}

/// $\bigl(\log(1 + x) - x / (1 + x)\bigr) / x^2$ for $x \ge 0$, without cancellation near
/// 0, where it is $1/2$.
fn log_excess_ratio(x: f64) -> f64 {
    if x < 0.1 {
        // sum_{k >= 2} (-1)^k (k - 1) / k x^(k - 2); the terms after k = 21
        // are below 0.1^20 of the first.
        let mut sum = 0.0;
        let mut power = 1.0;
        for k in 2..=21_u32 {
            let t = power * f64::from(k - 1) / f64::from(k);
            sum += if k % 2 == 0 { t } else { -t };
            power *= x;
        }
        sum
    } else {
        (math::ln_1p(x) - x / (1.0 + x)) / (x * x)
    }
}

/// The derivative in $\theta$ of the profile marginal log likelihood for
/// Breslow ties, from the events $D_i$ and the cumulative hazards $\Lambda_i$
/// of the clusters without the frailty at the fit at $\theta$, which may be 0.
/// By the envelope theorem it is the partial derivative of the marginal log
/// likelihood at fixed coefficients and baseline hazard,
///
/// $$
/// -\nu^2 \bigl(\psi(\nu + D) - \psi(\nu)\bigr) + \frac{D}{\theta} +
/// \nu^2 \log(1 + \theta \Lambda) - \frac{(\nu + D) \Lambda}{1 + \theta \Lambda},
/// $$
///
/// summed over the clusters, written as
///
/// $$
/// \sum_{m < D} \frac{m}{1 + m\theta} +
/// \Lambda^2 \frac{\log(1 + x) - x / (1 + x)}{x^2} - \frac{D \Lambda}{1 + x}
/// $$
///
/// with $x = \theta \Lambda$, which has no cancellation as $\theta$ goes to 0 and
/// is $\tfrac12 \bigl[(D - \Lambda)^2 - D\bigr]$ there.
fn profile_score(events: &[u32], lambda: &[f64], theta: f64) -> f64 {
    let mut total = 0.0;
    for (&d, &l) in events.iter().zip(lambda) {
        let mut term = 0.0;
        for m in 1..d {
            let m = f64::from(m);
            term += m / (1.0 + m * theta);
        }
        let x = theta * l;
        term += l * l * log_excess_ratio(x);
        term -= f64::from(d) * l / (1.0 + x);
        total += term;
    }
    total
}

/// A root of `f` in `[lower, upper]` by the ITP method, where `f` may fail; the
/// first failure is returned.
fn find_root<'p, 'a>(
    search: &mut Search<'p, 'a>,
    mut f: impl FnMut(&mut Search<'p, 'a>, f64) -> Result<f64>,
    lower: f64,
    upper: f64,
    tolerance: f64,
) -> Result<f64> {
    let mut failed = None;
    let options = root::Itp::new()
        .tolerance(tolerance)
        .policy(FitPolicy::strict().accept_non_convergence());
    let found = options.solve(
        |x| match f(search, x) {
            Ok(v) => v,
            Err(e) => {
                failed.get_or_insert(e);
                f64::NAN
            }
        },
        lower,
        upper,
    );
    if let Some(e) = failed {
        return Err(e);
    }
    Ok(found.map_err(|e| Error::Optim(e.into_error()))?.x)
}

/// What the profile by the score found.
struct ScoreProfile {
    chosen: usize,
    status: ThetaStatus,
    interval: Option<Interval>,
    ln_theta_se: Option<f64>,
}

/// Step on $\log\theta$ of the central difference of the score.
const SE_STEP: f64 = 1e-3;

/// The maximum of the profile on $\log\theta$ for Breslow ties, as the root of
/// its score, with the boundary rule, the profile-likelihood interval and the
/// standard error of $\log\theta$.
fn profile_by_score(
    search: &mut Search<'_, '_>,
    tolerance: f64,
    level: Option<Level>,
) -> Result<ScoreProfile> {
    let c0 = search.marginal(0.0)?;
    let u0 = search.score(0.0)?;
    let step = math::ln(4.0_f64);
    let (t_min, t_max) = (math::ln(THETA_MIN), math::ln(THETA_MAX));
    // The score in ln theta, which has the sign of the score in theta.
    let slope = |s: &mut Search<'_, '_>, t: f64| -> Result<f64> {
        let theta = math::exp(t);
        Ok(theta * s.score(theta)?)
    };
    let mut t = 0.0;
    let first = slope(search, t)?;
    // A bracket on ln theta, or None when the score is negative down to the
    // smallest theta of the bracketing, e^t.
    let bracket = if first < 0.0 {
        loop {
            let next = t - step;
            if next < t_min {
                break None;
            }
            if slope(search, next)? >= 0.0 {
                break Some((next, t));
            }
            t = next;
        }
    } else if first > 0.0 {
        loop {
            let next = t + step;
            if next > t_max {
                let last = search.index(math::exp(t))?;
                return Ok(ScoreProfile {
                    chosen: last,
                    status: ThetaStatus::Unbounded,
                    interval: None,
                    ln_theta_se: None,
                });
            }
            if slope(search, next)? <= 0.0 {
                break Some((t, next));
            }
            t = next;
        }
    } else {
        // The score is 0 at theta = 1: a bracket of the two points about it.
        Some((-step, step))
    };
    let smallest = math::exp(t);
    let theta_hat = match bracket {
        Some((a, b)) => Some(math::exp(find_root(search, slope, a, b, tolerance)?)),
        None if u0 > 0.0 => Some(find_root(
            search,
            Search::score,
            0.0,
            smallest,
            tolerance * smallest,
        )?),
        None if search.marginal(smallest)? <= c0 => None,
        None => {
            return Err(Error::undefined(
                "theta",
                format!(
                    "theta: the score of the profile at theta = 0 is not positive, but the profile \
                 is higher at theta = {smallest:e} than at 0, so its maximum near 0 is not \
                 resolved"
                ),
            ));
        }
    };
    let (chosen, status) = match theta_hat {
        Some(theta) => (search.index(theta)?, ThetaStatus::Interior),
        None => (search.index(0.0)?, ThetaStatus::Boundary),
    };
    let ln_theta_se = match theta_hat {
        Some(theta) => {
            let t_hat = math::ln(theta);
            let up = slope(search, t_hat + SE_STEP)?;
            let down = slope(search, t_hat - SE_STEP)?;
            let curvature = (up - down) / (2.0 * SE_STEP);
            (curvature < 0.0).then(|| (-1.0 / curvature).sqrt())
        }
        None => None,
    };
    let interval = match level {
        Some(level) => Some(profile_interval(
            search, theta_hat, smallest, c0, level, tolerance,
        )?),
        None => None,
    };
    Ok(ScoreProfile {
        chosen,
        status,
        interval,
        ln_theta_se,
    })
}

/// The profile-likelihood interval of $\theta$ around the estimate $\hat\theta$
/// (`None` on the boundary, where `smallest` is the smallest $\theta$ of the
/// bracketing).
fn profile_interval(
    search: &mut Search<'_, '_>,
    theta_hat: Option<f64>,
    smallest: f64,
    c0: f64,
    level: Level,
    tolerance: f64,
) -> Result<Interval> {
    let step = math::ln(4.0_f64);
    let (t_min, t_max) = (math::ln(THETA_MIN), math::ln(THETA_MAX));
    let top = match theta_hat {
        Some(theta) => search.marginal(theta)?,
        None => c0,
    };
    let cut = top - 0.5 * chi_square_quantile(level.confidence_value(), 1.0);
    let gap =
        |s: &mut Search<'_, '_>, t: f64| -> Result<f64> { Ok(s.marginal(math::exp(t))? - cut) };
    let linear_gap =
        |s: &mut Search<'_, '_>, theta: f64| -> Result<f64> { Ok(s.marginal(theta)? - cut) };
    let base = math::ln(theta_hat.unwrap_or(smallest));
    // The upper limit, walking up from the estimate.
    let upper = if gap(search, base)? < 0.0 {
        Some(find_root(
            search,
            linear_gap,
            0.0,
            smallest,
            tolerance * smallest,
        )?)
    } else {
        let mut t = base;
        loop {
            let next = t + step;
            if next > t_max {
                break None;
            }
            if gap(search, next)? < 0.0 {
                break Some(math::exp(find_root(search, gap, t, next, tolerance)?));
            }
            t = next;
        }
    };
    // The lower limit, walking down from the estimate.
    let lower = match theta_hat {
        None => 0.0,
        Some(_) if c0 >= cut => 0.0,
        Some(theta) => {
            let mut t = math::ln(theta);
            loop {
                let next = t - step;
                if next < t_min {
                    let last = math::exp(t);
                    break find_root(search, linear_gap, 0.0, last, tolerance * last)?;
                }
                if gap(search, next)? < 0.0 {
                    break math::exp(find_root(search, gap, next, t, tolerance)?);
                }
                t = next;
            }
        }
    };
    Ok(Interval::new(Some(lower), upper, level))
}

/// The maximum of the profile marginal log likelihood on $\log\theta$ by Brent's
/// minimiser, for Efron ties. Returns the index of the chosen fit and its
/// status.
fn profile(search: &mut Search<'_, '_>, tolerance: f64) -> Result<(usize, ThetaStatus)> {
    let at = at_theta;
    search.run(0.0).map_err(at(0.0))?;
    let step = math::ln(4.0_f64);
    let (t_min, t_max) = (math::ln(THETA_MIN), math::ln(THETA_MAX));
    let f = |s: &mut Search<'_, '_>, t: f64| -> Result<f64> {
        let theta = math::exp(t);
        Ok(-s.run(theta).map_err(at(theta))?)
    };
    let (mut t0, mut f0) = (0.0, f(search, 0.0)?);
    let (mut t1, mut f1) = (-step, f(search, -step)?);
    let bracket = if f1 <= f0 {
        loop {
            let t2 = t1 - step;
            if t2 < t_min {
                return Ok((0, ThetaStatus::Boundary));
            }
            let f2 = f(search, t2)?;
            if f2 > f1 {
                break (t2, t0);
            }
            (t0, f0, t1, f1) = (t1, f1, t2, f2);
        }
    } else {
        (t0, f0, t1, f1) = (t1, f1, t0, f0);
        loop {
            let t2 = t1 + step;
            if t2 > t_max {
                return Ok((search.fits.len() - 1, ThetaStatus::Unbounded));
            }
            let f2 = f(search, t2)?;
            if f2 > f1 {
                break (t0, t2);
            }
            (t0, f0, t1, f1) = (t1, f1, t2, f2);
        }
    };
    let _ = (f0, f1);
    let options = brent::Brent::new()
        .tolerance(tolerance)
        .policy(FitPolicy::strict().accept_non_convergence());
    let found = options.minimise(|t| f(search, t), bracket.0, bracket.1)?;
    let best = search
        .fits
        .iter()
        .enumerate()
        .filter(|(_, fit)| fit.theta > 0.0)
        .min_by(|a, b| {
            (math::ln(a.1.theta) - found.x)
                .abs()
                .total_cmp(&(math::ln(b.1.theta) - found.x).abs())
        })
        .map(|(i, _)| i)
        .expect("Brent evaluates at least one point");
    Ok((best, ThetaStatus::Interior))
}

/// The checks of the options that both frailty fits share, before their own.
fn check_iteration(ties: CoxTies, tolerance: f64, max_iterations: usize) -> Result<()> {
    if ties == CoxTies::Exact {
        return Err(Error::unsupported(
            "ties",
            "ties: the frailty model supports Breslow and Efron ties only",
        ));
    }
    if !(tolerance.is_finite() && tolerance > 0.0) {
        return Err(Error::options("tolerance: must be finite and positive"));
    }
    if max_iterations == 0 {
        return Err(Error::options("max_iterations: must be at least 1"));
    }
    Ok(())
}

/// The check of the offset that both frailty fits share, after their own.
fn check_offset(data: &SurvData<'_>) -> Result<()> {
    if let Some(offset) = data.offset()
        && offset
            .iter()
            .any(|o| !o.is_finite() || !math::exp(*o).is_finite())
    {
        return Err(Error::value(
            "offset: a value is not finite or gives a risk score that is not finite",
        ));
    }
    Ok(())
}

fn check_options(opts: &Frailty, data: &SurvData<'_>) -> Result<()> {
    check_iteration(
        *opts.get_ties(),
        *opts.get_tolerance(),
        *opts.get_max_iterations(),
    )?;
    let theta_tolerance = *opts.get_theta_tolerance();
    if !(theta_tolerance.is_finite() && theta_tolerance > 0.0) {
        return Err(Error::options(
            "theta_tolerance: must be finite and positive",
        ));
    }
    match *opts.get_theta() {
        Theta::Fixed(t) if !(t.is_finite() && t >= 0.0) => {
            return Err(Error::options(
                "theta: a fixed theta must be finite and not negative",
            ));
        }
        _ => {}
    }
    if let FrailtyMethod::Em {
        max_iterations,
        tolerance,
    } = *opts.get_method()
    {
        if *opts.get_ties() != CoxTies::Breslow {
            return Err(Error::options(
                "method: EM gives the maximum of the marginal likelihood for Breslow ties only",
            ));
        }
        if max_iterations == 0 || !(tolerance.is_finite() && tolerance > 0.0) {
            return Err(Error::options(
                "method: EM needs at least one step and a positive tolerance",
            ));
        }
    }
    check_offset(data)
}

/// What both frailty fits build from the data before fitting.
struct Prepared<'a> {
    /// The data with the rule for the times applied.
    data: SurvData<'a>,
    layout: Layout,
    /// The columns of the design that are fitted.
    kept: Vec<usize>,
    /// The fitted columns, `kept.len()` per row of the data.
    xk: Vec<f64>,
    /// Dense cluster index of each row, `u32::MAX` for a row of weight zero.
    cluster: Vec<u32>,
    /// Dense index of each cluster code, `u32::MAX` for a cluster without a
    /// row of positive weight.
    dense: Vec<u32>,
    g: u32,
    n_used: usize,
    n_events: f64,
    rows: usize,
}

/// The checks that the cluster column exists and the event code is known,
/// the dense cluster index, the columns that are not aliased and the layout.
fn prepare<'a>(
    data: &SurvData<'a>,
    x: MatRef<'_, f64>,
    ties: CoxTies,
    timefix: TimeFix,
    cause: Option<u32>,
) -> Result<Prepared<'a>> {
    if data.cluster().is_none() {
        return Err(Error::missing(
            "cluster: the frailty model needs a cluster column",
        ));
    }
    let data = data.clone().with_timefix(timefix)?;
    let surv = data.followup();
    let code = match (cause, surv.n_codes()) {
        (None, 1) => 1,
        (Some(code), _) => code,
        (None, _) => {
            return Err(Error::missing(
                "cause: the status has several codes, so the event code is required",
            ));
        }
    };
    let is_event: Vec<bool> = data.cause(code)?.iter().collect();
    let rows = data.n_rows();
    let start = surv
        .start()
        .map_or_else(|| Cow::Owned(vec![f64::NEG_INFINITY; rows]), Cow::Borrowed);
    let weight = data
        .weight()
        .map_or_else(|| Cow::Owned(vec![1.0; rows]), Cow::Borrowed);
    let stratum = data
        .stratum()
        .map_or_else(|| Cow::Owned(vec![0; rows]), Cow::Borrowed);
    let cluster_codes = data.cluster().expect("checked above");
    let used: Vec<usize> = (0..rows).filter(|&i| weight[i] > 0.0).collect();
    let mut dense = vec![u32::MAX; data.n_clusters()];
    for &i in &used {
        dense[cluster_codes[i] as usize] = 0;
    }
    let mut g = 0u32;
    for d in &mut dense {
        if *d == 0 {
            *d = g;
            g += 1;
        }
    }
    let cluster: Vec<u32> = (0..rows)
        .map(|i| {
            if weight[i] > 0.0 {
                dense[cluster_codes[i] as usize]
            } else {
                u32::MAX
            }
        })
        .collect();
    let kept = if used.is_empty() {
        Vec::new()
    } else {
        kept_columns(x, &used, &weight)
    };
    let p = kept.len();
    let mut xk = Vec::with_capacity(rows * p);
    for i in 0..rows {
        for &c in &kept {
            xk.push(x[(i, c)]);
        }
    }
    let layout = Layout::new(&Rows {
        x: &xk,
        p,
        start: &start,
        stop: surv.stop(),
        event: &is_event,
        weight: &weight,
        stratum: &stratum,
        n_strata: data.n_strata(),
        cluster: &cluster,
        g: g as usize,
        offset: data.offset(),
        efron: ties == CoxTies::Efron,
    });
    let n_events: f64 = used
        .iter()
        .filter(|&&i| is_event[i])
        .map(|&i| weight[i])
        .sum();
    drop((start, weight, stratum));
    Ok(Prepared {
        data,
        layout,
        kept,
        xk,
        cluster,
        dense,
        g,
        n_used: used.len(),
        n_events,
        rows,
    })
}

/// Fit a shared gamma frailty Cox model with no refusal, the engine of
/// [`Frailty::fit_data`]. See the module documentation for the model, the
/// algorithm and what each field means.
///
/// # Errors
///
/// An input error when `x` has another number of rows than `data` or a
/// value that is not finite, when the data has no cluster column, when the
/// ties are exact, when an option is out of its range, when $\theta$ is
/// estimated or EM is asked for and a case weight is not 1, when EM is asked
/// for with Efron ties, and when a fit meets a risk score that is not finite
/// or an information that is not positive definite. Under [`Theta::Profile`]
/// such a failure at a trial $\theta$ is [`Error::Frailty`], which names the
/// $\theta$.
///
/// # Panics
///
/// Only on a broken internal invariant.
#[expect(
    clippy::too_many_lines,
    reason = "the checks, the search and the assembly of the result in order"
)]
pub(crate) fn fit(data: &SurvData<'_>, x: MatRef<'_, f64>, opts: &Frailty) -> Result<FrailtyFit> {
    check_lengths(&[("data", data.n_rows()), ("x", x.nrows())])?;
    refuse_non_finite_matrix(x, "x")?;
    check_options(opts, data)?;
    let ties = *opts.get_ties();
    let prepared = prepare(
        data,
        x,
        ties,
        *opts.get_timefix(),
        opts.get_cause().copied(),
    )?;
    let Prepared {
        data,
        layout,
        kept,
        xk,
        cluster,
        dense,
        g,
        n_used,
        n_events,
        rows,
    } = prepared;
    let p = kept.len();
    let estimated = !matches!(*opts.get_theta(), Theta::Fixed(_));
    let em = matches!(*opts.get_method(), FrailtyMethod::Em { .. });
    if (estimated || em) && !layout.unit_weights {
        return Err(Error::not_applicable(
            "weight: estimating theta and EM need case weights of 1, for which the marginal \
             likelihood is defined",
        ));
    }
    if n_events == 0.0 {
        return Err(Error::no_information(
            "status: there is no event among the rows used",
        ));
    }
    let zero_offset = vec![0.0; rows];
    let x_kept = Mat::from_fn(rows, p, |i, c| xk[i * p + c]);
    let em_input = match *opts.get_method() {
        FrailtyMethod::Em {
            max_iterations,
            tolerance,
        } => Some(EmInput {
            data: &data,
            x: x_kept.as_ref(),
            cause: opts.get_cause().copied(),
            offset: data.offset().unwrap_or(&zero_offset),
            cluster: &cluster,
            max_iterations,
            tolerance,
        }),
        FrailtyMethod::Penalised => None,
    };
    let problem = Problem {
        layout,
        distribution: Distribution::Gamma,
        tolerance: *opts.get_tolerance(),
        max_iterations: *opts.get_max_iterations(),
        method: *opts.get_method(),
        em: em_input,
    };
    let mut search = Search {
        problem: &problem,
        fits: Vec::new(),
    };
    let mut theta_interval = None;
    let mut ln_theta_se = None;
    let (chosen, status) = match *opts.get_theta() {
        Theta::Fixed(theta) => {
            if problem.layout.unit_weights && theta > 0.0 {
                search.run(0.0)?;
                let start = search.nearest(theta);
                let fit = problem.at(theta, &start)?;
                search.fits.push(fit);
            } else {
                let start = State::zero(p, g as usize);
                let fit = problem.at(theta, &start)?;
                search.fits.push(fit);
            }
            (search.fits.len() - 1, ThetaStatus::Fixed)
        }
        Theta::Profile if ties == CoxTies::Breslow => {
            let found = profile_by_score(
                &mut search,
                *opts.get_theta_tolerance(),
                (*opts.get_theta_interval() == ThetaInterval::Profile).then_some(*opts.get_level()),
            )?;
            theta_interval = found.interval;
            ln_theta_se = found.ln_theta_se;
            (found.chosen, found.status)
        }
        Theta::Profile => profile(&mut search, *opts.get_theta_tolerance())?,
    };
    if estimated && status != ThetaStatus::Boundary && singletons(&cluster, g as usize) {
        return Err(Error::not_identified(
            "theta",
            "theta: every cluster has one row, so the data do not identify theta, and the \
             profile is not on the boundary",
        ));
    }
    let score_at_zero = if ties == CoxTies::Breslow && problem.layout.unit_weights {
        if search.fits.iter().any(|f| f.theta == 0.0) {
            Some(search.score(0.0)?)
        } else {
            None
        }
    } else {
        None
    };
    let theta_score = if ties == CoxTies::Breslow && problem.layout.unit_weights {
        Some(search.score(search.fits[chosen].theta)?)
    } else {
        None
    };
    let history = if estimated {
        search.history()
    } else {
        Vec::new()
    };
    let cox_log_likelihood = search
        .fits
        .iter()
        .find(|f| f.theta == 0.0)
        .and_then(|f| f.marginal);
    let fits = std::mem::take(&mut search.fits);
    let chosen = fits.into_iter().nth(chosen).expect("a chosen fit");
    let penalty = problem.penalty(chosen.theta);
    let layout = &problem.layout;
    let covariances = layout
        .covariances(&chosen.eval, penalty)
        .ok_or_else(|| failure(Failure::Information))?;
    let full = |values: Option<&[f64]>| expand(&kept, x.ncols(), values);
    let diagonal = |m: &[Option<f64>]| standard_errors(m, x.ncols());
    let mut coefficients = vec![None; x.ncols()];
    for (a, &c) in kept.iter().enumerate() {
        coefficients[c] = Some(chosen.state.beta[a]);
    }
    let covariance = full(covariances.exact.as_deref());
    let covariance_sandwich = full(covariances.exact_sandwich.as_deref());
    let diagonal_covariance = full(Some(&covariances.diagonal));
    let diagonal_covariance_sandwich = full(Some(&covariances.diagonal_sandwich));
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
    let likelihood_ratio = if estimated {
        match (chosen.marginal, cox_log_likelihood) {
            (Some(m), Some(m0)) => {
                let statistic = (2.0 * (m - m0)).max(0.0);
                Some(BoundaryTest {
                    statistic,
                    p_value: if statistic > 0.0 {
                        0.5 * chi_square_sf(statistic, 1.0)
                    } else {
                        1.0
                    },
                })
            }
            _ => None,
        }
    } else {
        None
    };
    let width = x.ncols();
    Ok(FrailtyFit {
        se: diagonal(&covariance),
        diagonal_se: diagonal(&diagonal_covariance),
        coefficients,
        covariance: covariance::from_options(width, covariance)?,
        covariance_sandwich: covariance::from_options(width, covariance_sandwich)?,
        diagonal_covariance: covariance::from_options(width, diagonal_covariance)?,
        diagonal_covariance_sandwich: covariance::from_options(
            width,
            diagonal_covariance_sandwich,
        )?,
        frailties,
        frailty_variances,
        theta: chosen.theta,
        theta_status: status,
        kendall_tau: chosen.theta / (chosen.theta + 2.0),
        log_partial_likelihood: chosen.eval.loglik,
        penalised_log_likelihood: chosen.eval.ppl,
        marginal_log_likelihood: chosen.marginal,
        cox_log_likelihood,
        likelihood_ratio,
        score_at_zero,
        theta_score,
        theta_interval,
        ln_theta_se,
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
    use super::*;
    use epistat_kernels::math;

    #[test]
    fn correction_equals_the_log_gamma_form() {
        let events = [0u32, 1, 2, 3, 7];
        for nu in [0.3, 1.0, 2.5, 40.0] {
            let direct: f64 = events
                .iter()
                .map(|&d| {
                    let d = f64::from(d);
                    d + nu * math::ln(nu / (nu + d)) + epistat_stats::dist::gamma::ln_gamma(nu + d)
                        - epistat_stats::dist::gamma::ln_gamma(nu)
                        - d * math::ln(nu + d)
                })
                .sum();
            let got = gamma_correction(&events, nu);
            assert!(
                (got - direct).abs() <= 1e-12 * (1.0 + direct.abs()),
                "{nu}: {got} {direct}"
            );
        }
    }

    /// The series and the direct form meet at $x = 0.1$: the direct form loses
    /// a factor of about $\log(1.1) / 0.0044$, 22, to cancellation there, and the
    /// series' truncation is below $0.1^{20}$, so they agree to $64\varepsilon$.
    #[test]
    fn the_two_forms_of_the_log_excess_ratio_meet() {
        let below = log_excess_ratio(0.1_f64.next_down());
        let x = 0.1_f64;
        let direct = (math::ln_1p(x) - x / (1.0 + x)) / (x * x);
        assert!(
            (below - direct).abs() <= 64.0 * f64::EPSILON * direct,
            "{below} {direct}"
        );
        assert_eq!(log_excess_ratio(0.0).to_bits(), 0.5_f64.to_bits());
    }

    /// At $\theta = 0$ the score is $\tfrac12 \bigl[(D - \Lambda)^2 - D\bigr]$, in which every
    /// term is exact for these small integers and halves.
    #[test]
    fn the_score_at_zero_is_the_homogeneity_score() {
        let events = [0_u32, 1, 2, 5];
        let lambda = [0.5, 1.5, 2.0, 3.0];
        let want: f64 = events
            .iter()
            .zip(&lambda)
            .map(|(&d, &l)| 0.5 * (math::powi(f64::from(d) - l, 2) - f64::from(d)))
            .sum();
        assert_eq!(profile_score(&events, &lambda, 0.0), want);
    }

    #[test]
    fn correction_vanishes_as_theta_goes_to_zero() {
        // sum over clusters of D^2 / (2 nu) - D (D + 1) / (2 nu) = -D / (2 nu) to first order.
        let events = [1u32, 2, 3];
        let nu = 1e9;
        let got = gamma_correction(&events, nu);
        let first_order = -(1.0 + 2.0 + 3.0) / (2.0 * nu);
        assert!(
            (got - first_order).abs() <= 1e-6 * first_order.abs(),
            "{got} {first_order}"
        );
    }
}
