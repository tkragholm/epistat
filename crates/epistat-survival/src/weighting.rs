//! Inverse probability weights for treatment and for censoring, and weighted
//! outcome models whose variance accounts for the estimated weights.
//!
//! - The treatment weights are [`PropensityWeights`] from `epistat-glm`'s
//!   [`Propensity`]: the logistic propensity model and the weights of the
//!   average treatment effect, of the treated or of the controls,
//!   unstabilised or stabilised, as `WeightIt::weightit(method = "glm")`, and
//!   the overlap, matching and optimal-subset weights of `estimand = "ATO"`,
//!   `"ATM"` and `"ATOS"`. [`cox`] and [`km`] stack its estimating equations
//!   under their own when it is fitted without case weights.
//! - [`ipcw`] gives inverse probability of censoring weights for time-to-event
//!   data from a Kaplan-Meier or Cox model of the censoring hazard, with
//!   counting-process rows and covariates that change over time.
//! - [`cox`] fits a weighted Cox model on estimated treatment weights and
//!   gives the variance that accounts for the estimation of the weights, with
//!   the variance that ignores it for comparison.
//! - [`km`] gives the weighted Kaplan-Meier curves at chosen times, with the
//!   same two variances.
//! - [`pooled`] gives inverse probability of censoring weights from a pooled
//!   logistic model of censoring on person-period data, as
//!   `ipw::ipwtm(type = "cens", family = "binomial")`, stabilised by a numerator
//!   model, and inverse probability weights for a treatment that changes over
//!   time from a pooled logistic model of treatment, as `ipwtm(type = "first"`
//!   or `"all")`, with truncation. Its fit goes into [`OutcomeWeights`] as a
//!   [`OutcomeCensoring::Pooled`], since the variance treats it as any other pooled
//!   model of weights.
//! - [`clone`] clones persons under treatment strategies with grace periods,
//!   censors the clones at their first deviation, weights the artificial censoring
//!   by pooled logistic models of the deviation and resamples persons for the
//!   bootstrap, the clone-censor-weight analysis of target trial emulation.
//! - [`trials`] gives the weights of treatment switches and of censoring of
//!   sequential trial emulation, the weight of each row of the stacked trials, the
//!   weighted logistic outcome model with its person-clustered covariance and the
//!   cumulative incidence it implies, as `TrialEmulation::initiators(estimand_type =
//!   "PP")`.
//! - [`response`] fits a Cox model of the complete cases weighted by the
//!   inverse of their probability of being complete, from the response model
//!   of `epistat_glm::response`, for a covariate missing at random, with the
//!   variance that accounts for the response model.
//! - [`estimated`] names the weights of an outcome model, known or estimated by
//!   models of treatment, of censoring or both, and [`cox::fit`] and
//!   [`km::estimate`] give the variance that accounts for every model being
//!   estimated.
//!
//! # Variance
//!
//! The treatment weights come from a propensity model whose parameters
//! $\alpha$ solve $\sum_i \psi_i(\alpha) = 0$, and the outcome estimate $\beta$
//! from weights $w_i(\alpha)$ solves $\sum_i U_i(\beta; w(\alpha)) = 0$. Treating
//! the weights as known gives the robust variance of `coxph(weights =,
//! robust = TRUE)`. Stacking the two sets of equations gives the M-estimation
//! variance of Shu, Young, Toh and Wang \[3\] and of `WeightIt::coxph_weightit`,
//! $A^{-1} B A^{-\top}$ with
//!
//! $$
//! A = \begin{pmatrix} \partial\psi/\partial\alpha & 0 \cr
//! \partial U/\partial\alpha & \partial U/\partial\beta \end{pmatrix},
//! \qquad
//! B = \sum_u s_u s_u^\top, \qquad s_u = \begin{pmatrix} \psi_u \cr U_u \end{pmatrix},
//! $$
//!
//! the sum running over units. The off-diagonal block is the dependence of
//! the outcome equations on the weights,
//!
//! $$
//! \frac{\partial U}{\partial\alpha} = \sum_i \frac{\partial U}{\partial w_i}
//! \frac{\partial w_i}{\partial\alpha}.
//! $$
//!
//! For the Cox score $\partial U/\partial w_i$ is the score residual of subject
//! $i$ divided by its weight, and for the Kaplan-Meier curve it is the
//! infinitesimal jackknife derivative. The stabilised weights add the marginal
//! probability of treatment $\pi$ as a parameter, fitted by the equation
//! $\sum_i (a_i - \pi) = 0$ with $a_i$ the treatment of subject $i$.
//!
//! The estimating functions of a unit (a subject, or a cluster of subjects)
//! are summed before the outer product is formed, so subjects with several
//! rows and clustered data are handled by the units. With propensity weights
//! alone, the stacked matrix of [`cox::fit`] and [`km::estimate`] is held in memory as one row per unit and
//! one column per parameter.
//!
//! # Estimated censoring weights, and both kinds together
//!
//! With censoring weights, [`cox::fit`] and [`km::estimate`] take the weights as
//! the product of those of the models named in a [`OutcomeWeights`]: the propensity model
//! of treatment, and the pooled logistic, Kaplan-Meier or Cox model of
//! censoring. Write the stacked equations for one model of weights with parameters
//! $\theta$ as above. The influence of a unit $u$ on the outcome estimate is
//!
//! $$
//! V \Bigl( U_u + \sum_k g_k \operatorname{IF} _u(w_k) \Bigr),
//! $$
//!
//! with the sum over the rows $k$, $V$ the inverse of minus the derivative of
//! $U$, $g_k = \partial U/\partial w_k$ and $\operatorname{IF} _u(w_k)$ the change
//! of the weight of row $k$ when the case weight of unit $u$ is perturbed. For a
//! model with parameters this is $-A^{-1}\psi_u$ times
//! $\partial w_k/\partial\theta$, which is what stacking gives. Writing it as an
//! influence applies to every model of weights, also the Kaplan-Meier and Cox
//! models of the censoring hazard, whose parameters are the jumps of a baseline
//! hazard. The weights are positive, so
//! $\operatorname{IF} _u(w_k) = w_k \operatorname{IF} _u(\log w_k)$, and the log of
//! a product is a sum: the term of each model is added to the influence, and the
//! models, fitted separately, do not affect each other's parameters. The variance
//! is the sum over units of the outer products of the total influences,
//!
//! $$
//! V \Bigl( \sum_u (U_u + \text{terms} _u)(U_u + \text{terms} _u)^\top \Bigr) V.
//! $$
//!
//! With treatment weights alone it equals the stacked variance above up to
//! rounding, and the stacked form is the one used for them.
//!
//! The terms for a logistic model (propensity, pooled censoring) need the
//! derivative $\partial \log w_k/\partial\theta$ and $\psi_u$ of its items, which are added into
//! one matrix of units by outcome parameters, without the matrix of units by
//! parameters of the weights that stacking would form. The Kaplan-Meier censoring
//! model has the jumps $\log Y_l - \log (Y_l - d_l)$ of its cumulative hazard and
//! the Cox model the increments of its baseline hazard, together with the
//! coefficients, whose influence is the covariance times the score residual of the
//! unit; see `censoring` for the derivatives. All are computed from sums over the
//! risk sets.
//!
//! # Memory and cost
//!
//! With censoring weights, [`cox::fit`] holds the score residuals of the rows ($\text{rows} \times p$, in
//! two copies), the sums of the residuals by unit ($\text{units} \times p$), and again the
//! sums with the terms of the weights added. No matrix of units by parameters of
//! the weights is formed, as stacking would: a term is added into the same
//! $\text{units} \times p$ matrix, so the memory does not grow with the number of parameters of
//! the weights. [`km::estimate`] holds $\text{rows} \times \text{curves}$ and $\text{units} \times
//! \text{curves}$ for one time at a time. At register scale, with $10^7$ units and $p =
//! 10$, a matrix of units is $10^7 \times 10 \times 8$ bytes, 0.8 GB, and there are two of
//! them besides the residuals. The matrices of units could be streamed by
//! forming the terms unit by unit, but the rows of a unit are scattered in the
//! data and the residuals are needed for every unit, so that is not done.
//!
//! The time is $O((n + L) \log n)$ per outcome parameter for the Kaplan-Meier and
//! Cox models of censoring, with $L$ the number of censoring times, and $O(n q)$
//! per outcome parameter for logistic models with $q$ parameters. With propensity
//! weights alone, [`cox::fit`] and [`km::estimate`] stack the propensity model and
//! hold $\text{units} \times (q + p)$ and $\text{units} \times q$.
//!
//! # What is not here
//!
//! Sampling weights in the propensity model, and the propensity models of
//! `WeightIt` other than the logistic one, are not implemented. The censoring
//! models are fitted without treatment weights and the propensity model without
//! censoring weights, and the variance treats their parameters as not affecting
//! each other. The variance of weights from a Cox model of censoring is not
//! available for exact ties, and rows of the outcome data are those of the
//! censoring model.
//!
//! # References
//!
//! 1. Robins JM, Hernan MA, Brumback B. Marginal structural models and
//!    causal inference in epidemiology. Epidemiology. 2000;11(5):550-60.
//! 2. Hernan MA, Robins JM. Estimating causal effects from epidemiological
//!    data. J Epidemiol Community Health. 2006;60(7):578-86.
//! 3. Shu D, Young JG, Toh S, Wang R. Variance estimation in inverse
//!    probability weighted Cox models. Biometrics. 2021;77(3):1101-12.
//! 4. Stefanski LA, Boos DD. The calculus of M-estimation. Am Stat.
//!    2002;56(1):29-38.
//! 5. Robins JM, Finkelstein DM. Correcting for noncompliance and dependent
//!    censoring in an AIDS clinical trial with inverse probability of
//!    censoring weighted (IPCW) log-rank tests. Biometrics. 2000;56(3):779-88.
//! 6. Greifer N. WeightIt: weighting for covariate balance in observational
//!    studies. R package.

// Rows and subjects are counted in `u32`: `SurvData` refuses more rows, and the
// subject map is `u32`.
#![expect(
    clippy::cast_possible_truncation,
    reason = "the rows and subjects are counted in u32, which the data type checks"
)]

mod adjust;
mod censoring;
pub mod clone;
pub mod cox;
pub mod estimated;
pub mod ipcw;
pub mod km;
mod panel;
pub mod pooled;
pub mod response;
mod specs;
mod stack;
mod summary;
pub mod trials;

pub use adjust::WeightAt;
pub use clone::{CloneCensorWeight, CloneCensorWeightFit};
pub use epistat_glm::propensity::{OptimalSubset, Propensity, PropensityWeights, Stabilisation};
pub use estimated::{OutcomeCensoring, OutcomeWeights};
pub use specs::{CoxphResponse, CoxphWeightit, IptwKm, IptwKmFit};
pub use summary::WeightSummary;
pub use trials::{Initiators, InitiatorsFit};
