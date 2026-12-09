//! Cox regression on a design matrix, with Breslow, Efron or exact ties,
//! delayed entry, strata, case weights and a cluster-robust variance.
//!
//! The fit follows `survival::coxph` step by step: the same standardisation of
//! the covariates, the same factorisation of the information matrix, the same
//! step halving and the same stopping rule, so that the iterations, and not
//! only the limit, can be compared with R's. It takes an offset, starting
//! coefficients and the limits of `coxph.control`, and reports the Wald, score
//! and likelihood-ratio tests of `summary.coxph`.
//!
//! # The data and the entry points
//!
//! [`Cox::fit_data`](crate::cox::Cox::fit_data) and [`score_residuals`] take a [`SurvData`], which holds the exit
//! time, the optional entry time, the status, the case weight, the strata and
//! the clusters, a design matrix with one row per row of the data, and a
//! [`Cox`]. The data type checks its columns once when it is built. The
//! entry points check the design matrix, which must have a column and finite
//! values.
//!
//! The times are first passed through the rule of `survival::aeqSurv`, as
//! `coxph` does: times that differ by no more than $\sqrt{\text{eps}}$, absolutely or
//! relative to their mean, are made equal. `Cox::timefix` sets the rule,
//! and `TimeFix::Exact` compares the times as they are. A missing entry time
//! means that every row is at risk from the beginning.
//!
//! The event is the status `Cox::cause`. With one status code that is 1
//! and the option may stay `None`. With several codes the option names the one
//! to model, the other codes are censored, and the fit is cause-specific. A
//! status code is never read as a transition between states; that is a model
//! of its own.
//!
//! Rows of weight zero are left out of the fit. `n_rows` of the
//! result counts every row of the data, as `n` of a `coxph` fit does, and
//! `n_used` the rows with a weight above zero. Strata and clusters are the
//! dense codes of the data, which are in the order of the codes the caller
//! gave, so the strata are summed in that order. A cluster whose rows all have
//! weight zero adds a row of zeros to the sum of cluster scores.
//!
//! # Algorithm
//!
//! The estimand is the log hazard ratio $\beta$ of the proportional hazards
//! model $h(t \mid x) = h_0(t) \exp(\beta^\top x + o)$, with the baseline hazard
//! $h_0$ of each stratum left unspecified \[3\]. The estimate maximises the
//! partial likelihood below, and its variance is the inverse information
//! $I(\hat\beta)^{-1}$, or the cluster-robust sandwich given further down.
//!
//! Row $i$ has a covariate vector $x_i$ of length $p$, a case weight $w_i > 0$,
//! an entry time $a_i$, an exit time $t_i$ and an event indicator $\delta_i$.
//! Rows are in strata, and a stratum has its own baseline hazard. At an event
//! time $t$ the risk set $R(t)$ of a stratum is the rows with
//! $a_j < t \le t_j$. With $\theta_j = \exp(\beta^\top x_j + o_j)$, where $o_j$ is
//! the offset, zero without one, the weighted sums over the risk set are
//!
//! $$
//! \begin{aligned}
//! S_0(t) &= \sum_{j \in R(t)} w_j \theta_j, \cr
//! S_1(t) &= \sum_{j \in R(t)} w_j \theta_j x_j, \cr
//! S_2(t) &= \sum_{j \in R(t)} w_j \theta_j x_j x_j^\top.
//! \end{aligned}
//! $$
//!
//! Let $D(t)$ be the events at $t$, $d$ their number and $\bar w$ the mean of
//! their weights, and let $E_0, E_1, E_2$ be the sums above taken over $D(t)$
//! only. Breslow's approximation \[1\] gives every tied event the whole risk set
//! as its denominator. Efron's approximation \[2\] gives the $k$-th tied event
//! the risk set less $k / d$ of the tied events, $k = 0, \dots, d - 1$:
//!
//! $$
//! \begin{aligned}
//! \text{Breslow:}\quad & \text{one term, weight } \textstyle\sum_{j \in D(t)} w_j, \text{ denominators } S_r \cr
//! \text{Efron:}\quad & d \text{ terms, weight } \bar w \text{ each, denominators } S_r - \tfrac{k}{d} E_r
//! \end{aligned}
//! $$
//!
//! For a term with weight $u$ and denominators $D_0, D_1, D_2$, the log
//! partial likelihood \[3\] gains $u (\beta^\top x_j + o_j - \log D_0)$ over the covariates of
//! the events, so
//!
//! $$
//! \begin{aligned}
//! l(\beta) &= \sum_t \Bigl[ \sum_{j \in D(t)} w_j (\beta^\top x_j + o_j) - \sum_{\text{terms at } t} u \log D_0 \Bigr], \cr
//! U(\beta) &= \sum_t \Bigl[ \sum_{j \in D(t)} w_j x_j - \sum_{\text{terms at } t} u \tfrac{D_1}{D_0} \Bigr], \cr
//! I(\beta) &= \sum_t \sum_{\text{terms at } t} u \Bigl[ \tfrac{D_2}{D_0} - \tfrac{D_1}{D_0} \bigl(\tfrac{D_1}{D_0}\bigr)^\top \Bigr].
//! \end{aligned}
//! $$
//!
//! Strata add their terms. A stratum with no event adds nothing.
//!
//! # Exact ties
//!
//! `CoxTies::Exact` is the exact partial likelihood of `coxph(ties = "exact")`,
//! the discrete-time conditional logistic likelihood \[6\]. At an event time
//! the `d` tied events are taken to be one set of `d` rows out of the risk set
//! `R(t)` of size `n`, each set `S` having the probability proportional to
//! the product of its risk scores. With $r_j = \exp(\beta^\top x_j + o_j)$:
//!
//! $$
//! \begin{aligned}
//! D_0 &= \sum_{S \subset R(t),\ \lvert S \rvert = d} \prod_{j \in S} r_j, \cr
//! D_1 &= \sum_{S} \Bigl(\sum_{j \in S} x_j\Bigr) \prod_{j \in S} r_j, \cr
//! D_2 &= \sum_{S} \Bigl(\sum_{j \in S} x_j\Bigr) \Bigl(\sum_{j \in S} x_j\Bigr)^\top \prod_{j \in S} r_j, \cr
//! l(\beta) &= \sum_t \Bigl[ \sum_{j \in D(t)} (\beta^\top x_j + o_j) - \log D_0 \Bigr], \cr
//! U(\beta) &= \sum_t \Bigl[ \sum_{j \in D(t)} x_j - \tfrac{D_1}{D_0} \Bigr], \cr
//! I(\beta) &= \sum_t \Bigl[ \tfrac{D_2}{D_0} - \tfrac{D_1}{D_0} \bigl(\tfrac{D_1}{D_0}\bigr)^\top \Bigr].
//! \end{aligned}
//! $$
//!
//! The sums over sets are not enumerated. They follow the recursion of Gail,
//! Lubin and Rubinstein \[6\] over the rows of the risk set $j = 1, \dots, n$,
//! with $D_r(m, j)$ the sum over the sets of size $m$ among the first $j$ rows,
//! $D_0(0, j) = 1$ and $D_1(0, j) = D_2(0, j) = 0$:
//!
//! $$
//! \begin{aligned}
//! D_0(m, j) &= D_0(m, j-1) + r_j D_0(m-1, j-1), \cr
//! D_1(m, j) &= D_1(m, j-1) + r_j \bigl[ D_1(m-1, j-1) + x_j D_0(m-1, j-1) \bigr], \cr
//! D_2(m, j) &= D_2(m, j-1) + r_j \bigl[ D_2(m-1, j-1) + x_j D_1(m-1, j-1)^\top \cr
//! &\qquad {}+ D_1(m-1, j-1) x_j^\top + x_j x_j^\top D_0(m-1, j-1) \bigr].
//! \end{aligned}
//! $$
//!
//! The risk set is scanned once for each such time, and only the $m$ of the
//! last row of the recursion is kept, so the memory is $d p^2$ and the time
//! $d n p^2$ for a time with $d$ tied events among $n$ at risk and $p$
//! columns. A time with one event costs the same as in a Breslow fit and is
//! computed as one. The cost of a fit with exact ties is therefore the sum over
//! the event times with ties of $d n p^2$, which is small for matched sets
//! and large for a stratum of many thousand rows with ties of many events. R
//! refuses only when its working array overflows an `int`, which this
//! algorithm does not need, so no limit is imposed here. For data with entry
//! times R does not use the recursion but lists every subset of the risk set,
//! which is of the order of $\binom{n}{d}$ per time, and so cannot fit a time
//! with ten events among thirty at risk in reasonable time. A caller who
//! expects large tied sets should expect the time, which is not reported.
//!
//! `coxph` supports exact ties for data with and without entry times, strata
//! and offsets. It does not support case weights other than 1, which is an
//! error here, a cluster-robust variance, which needs score residuals, or score
//! and Schoenfeld residuals, all of which are errors here. The iteration
//! follows `coxexact.fit` for data without entry times and `agexact.fit` for
//! data with them, which differ from `coxph.fit` and `agreg.fit`: the
//! halving goes half way back each time, no convergence is accepted during
//! halving, and on running out of iterations `coxexact.fit` goes back to the
//! last accepted point where `agexact.fit` keeps the last trial point. Both
//! flag a coefficient as possibly infinite when the Newton step at the end
//! exceeds both `eps` and $\sqrt{\text{eps}}$ times the coefficient, on the scaled
//! covariates here, on the scale of the columns in R for data with entry times,
//! so the flag can differ in a borderline case.
//!
//! # Newton-Raphson with step halving
//!
//! The covariates are centred at their weighted mean and divided by their
//! weighted mean absolute deviation, as `coxph` does, and the iteration runs on
//! these. A column that is constant over the rows is set to zero. Starting at
//! the coefficients $\beta$ of `Cox::start`, zero by default, with $l_0$
//! the log partial likelihood there:
//!
//! 1. The trial point is $\beta + I^{-1} U$, with $I$ and $U$ taken at the last
//!    accepted $\beta$. The first trial is the first Newton step.
//! 2. The log partial likelihood $l$ at the trial point is computed. When
//!    $\lvert 1 - l_{\text{prev}} / l \rvert \le \text{eps}$ the fit has converged at the trial point, with
//!    `eps` of `Cox::tolerance`, `1e-9` by default as in `coxph.control`.
//! 3. Otherwise, when $l$ is below the last accepted value, or is not finite,
//!    the trial point moves back towards the last accepted $\beta$, and step 2
//!    is repeated. The $h$-th halving in a row sets the trial point to
//!    $(\text{trial} + h \beta) / (h + 1)$, so that the first goes half way, the second
//!    two thirds of the way and so on. When $l$ is not below the last accepted
//!    value, the trial point is accepted, and the next trial is a Newton step
//!    from it.
//! 4. After `Cox::max_iterations` trial points without convergence, 20 by
//!    default as `iter.max` of `coxph.control`, the fit stops, with
//!    `converged` false. `iterations` counts the trial points.
//!
//! With `max_iterations` 0 no trial point is computed: the model is the one at the
//! starting coefficients, its coefficients are those, and its covariance and
//! tests are taken there. `coxph` fits that way to get a score test.
//!
//! `coxph` has two fitting routines, `coxph.fit` for data without entry times
//! and `agreg.fit` for data with them, and the steps above follow each in what
//! it does when it meets the limit. In both, the halving is as in step 3.
//! `agreg.fit` also does not accept convergence during halving, and treats a
//! change of the rank of the information as a failed step. When it runs out of
//! iterations it keeps the last trial point unless the likelihood there is
//! lower than at the last accepted point by more than `eps`, relative, in
//! which case it goes back to the last accepted point. `coxph.fit` accepts
//! convergence also during halving, and when it runs out of iterations it goes
//! back to the last accepted point if the last trial was not an improvement.
//! `coxph.fit` reports one trial point more than the limit when it runs out of
//! iterations, and also returns a variance matrix that is not that of the point
//! it reports. `iterations` is the number of trial points, and the variance is
//! that of the point reported.
//!
//! The offset enters the linear predictor of every row, $\beta^\top x_j + o_j$, and
//! therefore the risk score and the log partial likelihood, but not the score
//! or the information in any other way. The mean of the offsets is taken out
//! before the fit, as `coxph` does, to keep the exponential in range. A constant
//! added to every offset does not change the partial likelihood, so this changes
//! no result.
//!
//! The Newton step solves $I s = U$ by the factorisation $I = L D L^\top$ of
//! `coxph`. A pivot at most `1.8e-12` (`.Machine$double.eps^0.75`, `toler.chol`)
//! of the largest diagonal element of $I$ is treated as zero, and its column is
//! removed from the solve. A column removed this way is aliased with the
//! columns before it, as when `coxph` reports `NA`, and its coefficient and
//! standard error are `None`. The standard errors come from the diagonal of
//! the inverse of $I$ over the other columns, with $1 / \sqrt{\cdot}$ of the scale
//! undone, so they are on the scale of the columns given.
//!
//! # Covariance matrices
//!
//! `covariance` is the whole inverse $V$, not only its diagonal, on the scale
//! of the columns given: entry $(a, b)$ is $V_{ab} f_a f_b$ with $f$ the factor
//! that undoes the scaling of the columns. Row-major, $p \times p$ entries, and
//! `None` in every entry whose row or column is an aliased coefficient, as the
//! standard errors are. It is exactly symmetric. The standard errors are
//! computed as $\sqrt{V_{aa}} f_a$, which differs from the square root of the
//! diagonal entry in the last bits.
//!
//! # Cluster-robust variance
//!
//! With cluster codes the robust variance is the grouped sandwich estimate of
//! Lin and Wei \[4\]:
//!
//! $$
//! V_{\text{robust}} = V \Bigl(\sum_{g} U_g U_g^\top\Bigr) V, \qquad V = I(\hat\beta)^{-1},
//! $$
//!
//! with no small-sample factor, as `coxph` computes it. $U_g$ is the sum within
//! cluster $g$ of the score residuals, which are defined below. The sum of the
//! cross-products $U_g U_g^\top$ is the meat of the sandwich. It is formed by
//! `epistat_inference::sandwich::meat` from the matrix with one row $U_g$ per
//! cluster, and $V M V$ is then formed here, in a fixed order and averaged with
//! its transpose, since $V$ has zero rows for aliased columns and is not the
//! inverse of a matrix that `epistat-inference` could factorise. The
//! covariance of `epistat_inference::influence` is not used: it multiplies by
//! $G / (G - 1)$ and divides by $n^2$, which `coxph` does not. With a
//! cluster code that no row carries, the cluster has no row and adds nothing.
//! `robust_covariance` is the whole matrix $V M V$ on the scale of the columns
//! given, laid out as `covariance`.
//!
//! # Score residuals
//!
//! [`score_residuals`] returns, for every row, the derivative of the log
//! partial likelihood with respect to each coefficient through the case weight
//! of the row, on the scale of the columns given. A row with an event
//! contributes $w_j (x_j - m)$ with $m$ the mean over the terms at its time of
//! $D_1 / D_0$. Every row contributes $-w_j \theta_j \sum_t (x_j h_t - c_t)$ over
//! the event times it is at risk at, where $h_t$ is the sum of $u / D_0$ over
//! the terms at $t$ and $c_t$ the sum of $u D_1 / D_0^2$. The sums over the
//! event times are differences of running sums over the times of the stratum.
//! Under Efron's approximation a tied event is at risk in only part of the
//! terms of its own time, and a final correction adds that back \[5\]. The
//! residuals add up to the score, so at the estimate their sum is zero up to
//! the stopping rule. They contain the case weight. `residuals(fit, "score")`
//! of `survival` leaves it out by default, and `weighted = TRUE` puts it in,
//! so that column divided by the weights of the rows is R's default. The
//! residual of a row whose weight is zero, and of a row in a stratum without
//! events, is zero.
//!
//! The residuals are a separate function and not a field of the fit because
//! they are $n p$ numbers, which at $n = 10^7$ rows is `80` MB per column,
//! and most fits do not need them. The robust variance does not hold them
//! either: it sums them by cluster as they are produced. The function repeats
//! the sort of the rows by stratum and exit time, which costs a sort of the
//! rows, and takes the coefficients as an argument, so it also gives the
//! residuals at a point other than the estimate.
//!
//! # Tests of the coefficients
//!
//! [`CoxTests`] in `CoxModelFit::tests` holds the three tests of
//! `summary.coxph` that all coefficients equal their starting values, which are
//! zero unless `Cox::start` says otherwise. With $d$ the distance of the
//! estimate from the starting values, $U_0$ and $I_0$ the score and information
//! there, $l_0$ and $l$ the log partial likelihoods at the starting values and
//! at the estimate, and $V$ the covariance of the estimate:
//!
//! $$
//! \begin{aligned}
//! \text{likelihood ratio:} \quad & 2 (l - l_0), \cr
//! \text{Wald:} \quad & d^\top V^{-1} d, \cr
//! \text{score (log-rank):} \quad & U_0^\top I_0^{-1} U_0.
//! \end{aligned}
//! $$
//!
//! each with the rank of the fit as degrees of freedom, compared with the
//! chi-square distribution. The Wald test is also given with the robust
//! covariance (`robust_wald`, which `summary.coxph` reports as its Wald test
//! when clusters are given). The robust score test replaces $I_0$ by the sum of
//! the cross-products of the cluster score sums at the starting values
//! (`robust_score`, `rscore` of the `coxph` fit). `coxph` leaves the offset
//! out of the residuals of that test, so its value is not that of the model with
//! the offset. These tests use the offset.
//!
//! The model-based Wald statistic is computed as $d^\top I d$ over the columns that
//! are not aliased, which is the same quantity. The solves with $I_0$ and with
//! the robust covariance use the pivot rule described above, on the scaled
//! covariates, and a test is `None` when the matrix does not have the rank of
//! the fit, when the statistic is negative, or when it is not finite. The score
//! tests do not need the estimate, so they are given also when a coefficient
//! diverges. The others are `None` then, as for no estimate. The robust tests
//! are `None` without clusters and with fewer than two.
//!
//! The tests are a field of the fit and not a function of it because the score
//! tests need the score and information at the starting values, which the fit
//! has computed already and which a function of the fit alone would have to
//! compute again with a pass over the rows. Adding the field changes no
//! existing field.
//!
//! # Results that are not numbers
//!
//! The estimate is `None`, with zero iterations and `converged` false, when no
//! row has a positive weight, no row has an event, every column is aliased, the
//! information matrix is not positive semi-definite, or the log partial
//! likelihood is not finite at $\beta = 0$.
//!
//! The maximum of the partial likelihood does not exist when a column
//! separates the events, for example when every row with `x = 1` is censored.
//! The likelihood then rises towards a limit, the coefficient grows without
//! bound, and `coxph` stops when the likelihood stops changing and warns that
//! the coefficient may be infinite. It warns for column `j` when, at the end,
//! the Newton step $\lvert (I^{-1} U)_ j \rvert$ on the scaled covariates exceeds
//! $10^{-9} + \sqrt{10^{-9}}$. The fit does the same test, lists those columns in
//! `monotone_columns`, and reports the estimate, standard error and covariance
//! of those columns as `None`. The other columns keep theirs, as `coxph`
//! reports them: as the diverging coefficient grows, the maximiser of the
//! likelihood over the other coefficients and their block of the inverse
//! information converge, so the values at the stop are those limits to the
//! tolerance of the iteration. The Wald and likelihood ratio tests and the
//! log partial likelihood are `None`, and `converged` is false. The iteration
//! count is that of the run, which `coxph` also reports. A prediction,
//! residuals or a proportional hazards test of such a fit is refused, since
//! the linear predictor holds an infinite term.
//!
//! The robust standard errors are `None` with fewer than two clusters, where
//! the sum of residuals within the one cluster is the score and the variance
//! is zero by construction.
//!
//! # Invalid input
//!
//! A design matrix whose number of rows differs from the data's, a design
//! without columns, a covariate that is not finite, an event code that is
//! missing for a status with several codes or outside the codes, and an
//! interval that the tie rule collapses to length zero are errors. The data
//! type refuses the rest when it is built: columns of different lengths, a
//! time or weight that is not finite, a negative weight, an entry time that is
//! not before the exit time, and more rows than a `u32` addresses.
//!
//! # Agreement with R
//!
//! The tests run [`Cox::fit_data`](crate::cox::Cox::fit_data) and [`score_residuals`] with the default tie rule, as
//! `coxph` has it, and compare coefficients, both standard errors, both covariance
//! matrices, the score residuals with and without the case weight, the log
//! partial likelihood and the iteration count with `survival::coxph` for
//! Breslow and Efron ties, delayed entry, strata, weights, clusters, aliased
//! columns and a diverging coefficient. A second set of fits adds offsets,
//! starting values near and far from the estimate, `iter.max` of 0 to 3 and
//! other values of `eps`, and checks the three tests, with the robust ones, on
//! all of them. Two implementations of one Newton
//! iteration that take the same steps differ by the error of the solve, which
//! is about the condition number of the information matrix on the scaled
//! covariates times the machine epsilon. The tolerance is 8 times that for a
//! coefficient and a standard error. The covariance tolerance is $p$ times
//! that, since each entry of a row of an inverse carries it, and the robust
//! covariance twice as much again, since the error of $V$ enters twice. The
//! tolerance of a residual adds $n$ times the machine epsilon, the error of a
//! running sum over at most $n$ event times, to $p$ times the 8 above.
//!
//! # Threads
//!
//! The rows are sorted, scaled and gathered into strata in parallel, and the
//! risk scores and the score residuals of the rows are formed in parallel
//! chunks, each value from its own row alone. The sort is by a strict order,
//! stratum, then descending exit, then row, so it gives the order of a stable
//! sort.
//!
//! The sweep over the event times runs in pieces: a stratum of fewer than
//! $2^{14}$ rows is one piece, and a larger one is cut into blocks of event
//! times as the `sweep` module describes, each started from the risk-set sums
//! of the rows before it. The pieces are grouped in order into tasks of at
//! least $2^{14}$ rows, each task sums its terms of the log partial likelihood,
//! the score and the information in the order of the sweep, and the sums of
//! the tasks are added in task order. The pieces and the tasks depend on the
//! data alone, so every result is the same on every number of threads. A fit
//! of fewer rows is one task, one running sum over every stratum. The
//! grouping changes the order of the additions in a larger fit, which moves
//! its results by about the rounding error of the sums, a few hundred times
//! the machine epsilon relative at $2 \times 10^5$ rows.
//!
//! # References
//!
//! 1. Breslow N. Covariance analysis of censored survival data. Biometrics
//!    1974;30(1):89-99. doi:10.2307/2529620
//! 2. Efron B. The efficiency of Cox's likelihood function for censored data.
//!    J Am Stat Assoc 1977;72(359):557-65. doi:10.1080/01621459.1977.10480613
//! 3. Cox DR. Regression models and life-tables. J R Stat Soc Series B
//!    1972;34(2):187-220. doi:10.1111/j.2517-6161.1972.tb00899.x
//! 4. Lin DY, Wei LJ. The robust inference for the Cox proportional hazards
//!    model. J Am Stat Assoc 1989;84(408):1074-8.
//!    doi:10.1080/01621459.1989.10478874
//! 5. Therneau TM, Grambsch PM. Modeling survival data: extending the Cox
//!    model. New York: Springer; 2000.
//! 6. Gail MH, Lubin JH, Rubinstein LV. Likelihood calculations for matched
//!    case-control studies and survival studies with tied death times.
//!    Biometrika 1981;68(3):703-7. doi:10.1093/biomet/68.3.703

// Rows and clusters are counted in `u32`; the entry point refuses more rows
// than that.
#![expect(
    clippy::cast_possible_truncation,
    reason = "the entry point checks that the row count fits in u32"
)]

use epistat_core::role::Weights;
use epistat_core::{
    CodeOrder, Coefficients, Covariance, Diagnostics, Estimator, FitError, FitPolicy, InputError,
    Level, Missing, Table, TermGroup,
};
use epistat_linalg::design::{Coding, Terms};

use crate::bind::{self, Kept, Roles};
use crate::surv::Surv;
use epistat_inference::sandwich::{meat, sandwich_with_inverse};
use epistat_linalg::{Mat, MatRef};
use epistat_stats::dist::chi_square::sf as chi_square_sf;
use rayon::prelude::*;

use super::fitted::{CoxModel, HorizonBasis, Record, RecordedOptions};
use super::sweep::{BLOCK_ROWS, Block, Moments, RiskSets, Sums, terms};
use super::{Baseline, CoxTies, moments};
use crate::check::{check_lengths, refuse_non_finite, refuse_non_finite_matrix};
use crate::covariance;
use crate::error::{Error, Result};
use crate::ldl;
use crate::order::ascending_key;
use crate::surv::SurvData;
use crate::timefix::TimeFix;

pub(crate) mod engine;
pub(crate) use engine::*;

/// Largest number of trial points, `iter.max` of `coxph.control`.
pub(crate) const MAX_ITERATIONS: usize = 20;
/// Relative change of the log partial likelihood at convergence, `eps`.
pub(crate) const EPS: f64 = 1e-9;
/// Smallest pivot of the information matrix relative to its largest diagonal
/// element, `.Machine$double.eps^0.75`, which is $2^{-39}$.
const TOLER_CHOL: f64 = 1.818_989_403_545_856_5e-12;

/// One Cox fit on a design matrix, or the Fine-Gray fit, which has the same
/// parts. See [`Cox::fit`](crate::cox::Cox::fit) for when entries are `None`.
///
/// The parts are read through methods: the fit is taken back by
/// [`residuals`](fn@super::residuals), [`zph`](fn@super::zph),
/// [`anova`](fn@super::anova) and [`FittedModel::new`](super::FittedModel::new),
/// which rely on it being what [`Cox::fit`](crate::cox::Cox::fit) returned for the data and design they
/// are given, and a caller cannot edit it. [`vcov`](Self::vcov) and
/// [`se`](Self::se) give the covariance and standard errors of either kind,
/// [`variance_used`](Self::variance_used) the kind reported by default, and
/// the [`Tidy`](epistat_core::Tidy) implementation the table of hazard
/// ratios.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct CoxModelFit {
    /// One coefficient per column of the design, `None` for an aliased or a
    /// diverging column and for every column when the fit is degenerate.
    pub(crate) coefficients: Vec<Option<f64>>,
    /// The model-based standard errors, `None` where the coefficient is.
    pub(crate) se: Vec<Option<f64>>,
    /// The model-based covariance matrix of the coefficients, $p$ by $p$ on
    /// the scale of the columns given. An entry is `None` where its row or
    /// its column is a coefficient that is `None`.
    pub(crate) covariance: Covariance,
    /// Standard errors from the cluster-robust variance. `None` when no
    /// cluster was given or there are fewer than two clusters.
    pub(crate) robust_se: Option<Vec<Option<f64>>>,
    /// The cluster-robust covariance matrix, laid out as `covariance`. `None`
    /// exactly when `robust_se` is, and with every entry `None`
    /// when clusters were given and the fit has no robust variance.
    pub(crate) robust_covariance: Option<Covariance>,
    /// The log partial likelihood at the estimate, `None` when there is no
    /// estimate.
    pub(crate) log_partial_likelihood: Option<f64>,
    /// The log partial likelihood at zero, `None` when it is not finite or
    /// there are no events.
    pub(crate) null_log_partial_likelihood: Option<f64>,
    /// The tests that the coefficients equal the starting coefficients, zero
    /// unless `Cox::start` says otherwise.
    pub(crate) tests: CoxTests,
    /// The summed weight of the events among the rows fitted.
    pub(crate) n_events: f64,
    /// The rows of the input, every row, as `n` of a `coxph` fit does.
    pub(crate) n_rows: usize,
    /// The rows fitted: those with a weight above zero.
    pub(crate) n_used: usize,
    /// The columns that are not aliased, 0 when there is no estimate.
    pub(crate) rank: usize,
    /// The trial points computed, as `iter` in a `coxph` fit.
    pub(crate) iterations: usize,
    /// Whether the log partial likelihood stopped changing within the
    /// iteration limit.
    pub(crate) converged: bool,
    /// The columns whose coefficient diverges, which `coxph` warns about as
    /// possibly infinite. Empty when none do.
    pub(crate) monotone_columns: Vec<usize>,
    /// The names of the design's columns, given by `with_names`.
    pub(crate) names: Option<Vec<String>>,
    /// What the fit was made on, for the calls that take it back.
    pub(crate) record: Record,
    /// How the fit was reached: its convergence, the columns whose
    /// coefficient diverges, and the acceptances in force.
    pub(crate) diagnostics: Diagnostics,
    /// The level of every interval the fit reports by default.
    pub(crate) level: Level,
    /// The terms of the design, by name, for a fit made from a table.
    pub(crate) groups: Option<Vec<TermGroup>>,
    /// The coding of the design, for a fit made from a table, which
    /// prediction applies to new rows.
    pub(crate) coding: Option<Coding>,
    /// The column of the offset, for a fit made from a table with one.
    pub(crate) offset_column: Option<String>,
    /// The baseline hazard and how new rows find their stratum, for a
    /// prediction at a horizon. Kept by a fit made from a table whose
    /// specification asks for it.
    pub(crate) horizon: Option<Box<HorizonBasis>>,
    /// Whether the specification of a fit made from a table asked for the
    /// baseline hazard, `None` for a fit made otherwise.
    pub(crate) baseline: Baseline,
}

/// A chi-square test: the statistic, its degrees of freedom and the upper tail
/// probability.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct ChiSquareTest {
    pub(crate) statistic: f64,
    pub(crate) df: usize,
    pub(crate) p_value: f64,
}

impl ChiSquareTest {
    /// The statistic.
    #[must_use]
    pub const fn statistic(&self) -> f64 {
        self.statistic
    }

    /// The rank of the fit.
    #[must_use]
    pub const fn df(&self) -> usize {
        self.df
    }

    /// The upper tail probability.
    #[must_use]
    pub const fn p_value(&self) -> f64 {
        self.p_value
    }
}

impl ChiSquareTest {
    /// The test of a statistic with `df` degrees of freedom, or `None` when
    /// the statistic is negative or not finite.
    pub(crate) fn new(statistic: f64, df: usize) -> Option<Self> {
        (statistic.is_finite() && statistic >= 0.0).then(|| Self {
            statistic,
            df,
            p_value: chi_square_sf(statistic, df as f64),
        })
    }
}

/// The tests of `summary.coxph` that all coefficients equal their starting
/// values, which are zero by default. Each is `None` where it is undefined.
///
/// The tests are a field of the fit and not a function of it because the
/// score test needs the score and the information at the starting
/// coefficients. The fit has computed them already, and a function of the
/// fit would have to read the data again, which is a pass over the rows. The
/// other tests could be computed from the rest of the fit, but they are given
/// here so that the four are in one place.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[non_exhaustive]
pub struct CoxTests {
    pub(crate) wald: Option<ChiSquareTest>,
    pub(crate) robust_wald: Option<ChiSquareTest>,
    pub(crate) score: Option<ChiSquareTest>,
    pub(crate) robust_score: Option<ChiSquareTest>,
    pub(crate) likelihood_ratio: Option<ChiSquareTest>,
}

impl CoxTests {
    /// The Wald test with the model-based covariance matrix.
    #[must_use]
    pub const fn wald(&self) -> Option<ChiSquareTest> {
        self.wald
    }

    /// The Wald test with the cluster-robust covariance matrix. `None` without
    /// clusters, and when the robust matrix does not have the rank of the fit.
    /// This is the test `summary.coxph` reports as the Wald test when clusters
    /// are given.
    #[must_use]
    pub const fn robust_wald(&self) -> Option<ChiSquareTest> {
        self.robust_wald
    }

    /// The score (log-rank) test, defined also when a coefficient diverges.
    #[must_use]
    pub const fn score(&self) -> Option<ChiSquareTest> {
        self.score
    }

    /// The score test with the sum of the cross-products of the cluster score
    /// sums in place of the information, `rscore` of a `coxph` fit.
    #[must_use]
    pub const fn robust_score(&self) -> Option<ChiSquareTest> {
        self.robust_score
    }

    /// The likelihood-ratio test, twice the gain in log partial likelihood
    /// from the starting coefficients to the estimate.
    #[must_use]
    pub const fn likelihood_ratio(&self) -> Option<ChiSquareTest> {
        self.likelihood_ratio
    }
}

impl CoxModelFit {
    /// Refuses a fit whose likelihood is monotone in a column, for the uses
    /// that need the whole linear predictor.
    pub(crate) fn refuse_monotone(&self, what: &str) -> Result<()> {
        if self.monotone_columns.is_empty() {
            Ok(())
        } else {
            Err(Error::fit(format!(
                "{what}: the coefficient of column {} may be infinite, so the linear predictor is not finite",
                self.monotone_columns
                    .iter()
                    .map(usize::to_string)
                    .collect::<Vec<_>>()
                    .join(", ")
            )))
        }
    }

    pub(crate) fn degenerate(
        p: usize,
        n_events: f64,
        n_rows: usize,
        with_clusters: bool,
    ) -> Result<Self> {
        Ok(Self {
            coefficients: vec![None; p],
            se: vec![None; p],
            covariance: covariance::undefined(p)?,
            robust_se: with_clusters.then(|| vec![None; p]),
            robust_covariance: with_clusters
                .then(|| covariance::undefined(p))
                .transpose()?,
            log_partial_likelihood: None,
            null_log_partial_likelihood: None,
            tests: CoxTests::default(),
            n_events,
            n_rows,
            n_used: n_rows,
            rank: 0,
            iterations: 0,
            converged: false,
            monotone_columns: Vec::new(),
            names: None,
            record: Record::unrecorded(),
            diagnostics: Diagnostics::default(),
            level: Level::P95,
            groups: None,
            coding: None,
            offset_column: None,
            horizon: None,
            baseline: Baseline::None,
        })
    }
}

/// The columns the fit works on, after the checks of either entry point.
struct Input<'a> {
    x: MatRef<'a, f64>,
    is_event: &'a [bool],
    /// Entry times, `None` when every row is at risk from the beginning.
    start: Option<&'a [f64]>,
    stop: &'a [f64],
    /// Case weights, `None` for weights of one.
    weight: Option<&'a [f64]>,
    /// Stratum codes, `None` for one stratum.
    stratum: Option<&'a [u32]>,
    ties: CoxTies,
    cluster: Option<&'a [u32]>,
    /// One offset per row of the data.
    offset: Option<&'a [f64]>,
    /// Starting coefficients on the scale of the columns given.
    init: Option<&'a [f64]>,
    max_iterations: usize,
    tolerance: f64,
    stepping: Stepping,
}

impl Input<'_> {
    /// The entry time of row `i`, minus infinity without entry times.
    fn start(&self, i: usize) -> f64 {
        self.start.map_or(f64::NEG_INFINITY, |start| start[i])
    }

    fn weight(&self, i: usize) -> f64 {
        self.weight.map_or(1.0, |weight| weight[i])
    }

    fn stratum(&self, i: usize) -> u32 {
        self.stratum.map_or(0, |stratum| stratum[i])
    }

    /// The rows with a weight above zero, ascending.
    fn kept(&self) -> Vec<u32> {
        (0..self.x.nrows() as u32)
            .filter(|&i| self.weight(i as usize) > 0.0)
            .collect()
    }
}

/// Which of the fitting routines of `survival` the iteration follows. They
/// differ in what they do when the likelihood stops changing during step
/// halving, and when they run out of iterations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Stepping {
    /// `coxph.fit`, which `coxph` calls for data without entry times.
    RightCensored,
    /// `agreg.fit`, which `coxph` calls for data with entry times.
    Counting,
    /// `coxexact.fit`, which `coxph` calls for exact ties without entry times:
    /// half way back at each halving, no convergence during halving, and the
    /// last accepted point on running out of iterations after the first.
    ExactRight,
    /// `agexact.fit`, which `coxph` calls for exact ties with entry times:
    /// half way back at each halving, no convergence during halving, and the
    /// last trial point kept on running out of iterations.
    AgExact,
}

epistat_core::spec! {
    /// A Cox proportional hazards model, R's `coxph`: the outcome, the
    /// terms, the strata, clusters, weights and offset by column name, the
    /// treatment of ties and the controls of the fit.
    ///
    /// [`fit`](Self::fit) reads the roles from a [`Table`] and builds the
    /// design from [`terms`](Self::terms) without an intercept, which the
    /// baseline hazard absorbs; a constant column is refused. A fit that did
    /// not converge, or whose likelihood is monotone in a column, is refused
    /// with the fit inside the error unless [`policy`](Self::policy) accepts
    /// it. [`fit_data`](Self::fit_data) fits a design built by the caller on
    /// a [`SurvData`], the engine path for estimators that fit Cox models
    /// inside.
    ///
    /// ```
    /// use epistat_core::{Table, Tidy};
    /// use epistat_survival::{Cox, Surv};
    ///
    /// let time = [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0];
    /// let status = [1, 0, 1, 1, 1, 0, 1, 0, 1, 1];
    /// let arm = ["a", "b", "a", "b", "a", "b", "a", "b", "b", "a"];
    /// let data = Table::builder()
    ///     .col("time", &time)
    ///     .col("status", &status)
    ///     .col("arm", &arm)
    ///     .build()?;
    /// let fit = Cox::new(Surv::right("time", "status"))
    ///     .terms("arm")
    ///     .fit(&data)?;
    /// let hazard_ratio = fit.ratio("arm[b]")?;
    /// assert!(hazard_ratio.estimate > 0.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct Cox {
        required {
            /// The outcome: the exit time, the entry time for delayed entry,
            /// and the event status.
            surv / get_surv: Surv, r "formula";
        }
        optional {
            /// The covariates, built into the design without an intercept.
            terms / get_terms: Terms as into = Terms::new(), r "formula";
            /// How tied events enter the partial likelihood.
            ties / get_ties: CoxTies = CoxTies::Efron, r "ties";
            /// The rule that makes times equal when they differ by rounding
            /// error, applied before the fit; `survival::aeqSurv`'s by
            /// default, as `coxph` applies it.
            timefix / get_timefix: TimeFix = TimeFix::default(), r "timefix";
            /// The largest number of trial points. With 0 the fit is the
            /// model at [`start`](Self::start): its coefficients are those,
            /// except that an aliased column is `None`, and its covariance
            /// and tests are taken there.
            max_iterations / get_max_iterations: usize = MAX_ITERATIONS, r "iter.max";
            /// The relative change of the log partial likelihood at which the
            /// iteration stops; finite and positive.
            tolerance / get_tolerance: f64 = EPS, r "eps";
            /// What the fit accepts of a result it flags: non-convergence and
            /// a monotone likelihood are refused unless accepted here.
            policy / get_policy: FitPolicy = FitPolicy::strict(), r _;
            /// The level of every interval the fit reports.
            level / get_level: Level = Level::P95, r "conf.int";
            /// What a null in a column a role or term reads does: refused, or
            /// with [`Missing::DropRows`] its row left out and counted in the
            /// fit's diagnostics.
            missing / get_missing: Missing = Missing::Error, r "na.action";
            /// The order in which the strata and cluster roles number their
            /// labels.
            code_order / get_code_order: CodeOrder = CodeOrder::Natural, r _;
            /// Whether the fit keeps its baseline hazard for a prediction of
            /// the risk or survival at a horizon; see [`Baseline`] for the
            /// cost.
            baseline / get_baseline: Baseline = Baseline::Keep, r _;
        }
        maybe {
            /// The event code to model. With several codes in the event
            /// column the rows with this code have the event and the others
            /// are censored, so the model is cause-specific, and the code is
            /// required. With one code it may be left unset.
            cause / get_cause: u32, r _;
            /// The coefficients the iteration starts from, one per column of
            /// the design on the scale of the columns. A value for a column
            /// without variation is ignored. Unset, they are zero.
            start / get_start: Vec<f64> as into, r "init";
            /// The column of the strata, each with its own baseline hazard,
            /// R's `strata()` term.
            strata / get_strata: String as into, r "strata";
            /// The column of the clusters of the robust variance, which it
            /// makes the default of [`Tidy::tidy`](epistat_core::Tidy::tidy), R's `cluster`.
            cluster / get_cluster: String as into, r "cluster";
            /// The column of the case weights and what they mean. Sampling
            /// weights have no model-based variance and need a cluster role.
            weights / get_weights: Weights as into, r "weights";
            /// The column of the offset, added to the linear predictor.
            offset / get_offset: String as into, r "offset";
        }
    }
}

impl Cox {
    /// The specification of a fit on data already bound, for the steps of
    /// other estimators: no column names, every other choice at its
    /// default.
    pub(crate) fn engine() -> Self {
        Self::new(Surv::engine())
    }

    /// The same specification with the event code `cause`, or none.
    #[must_use]
    pub(crate) fn with_cause(mut self, cause: Option<u32>) -> Self {
        self.cause = cause;
        self
    }

    /// The same specification with the starting coefficients `start`, or
    /// none.
    #[must_use]
    pub(crate) fn with_start(mut self, start: Option<Vec<f64>>) -> Self {
        self.start = start;
        self
    }
}

/// Check `x` against `data`, apply the options to the data, and call `f` on the
/// columns the fit reads. The vectors that `f` borrows live only for the call.
fn with_input<R>(
    data: &SurvData<'_>,
    x: MatRef<'_, f64>,
    opts: &Cox,
    f: impl FnOnce(&Input<'_>) -> R,
) -> Result<R> {
    check_lengths(&[("data", data.n_rows()), ("x", x.nrows())])?;
    refuse_non_finite_matrix(x, "x")?;
    check_control(opts, data, x.ncols())?;
    if *opts.get_ties() == CoxTies::Exact {
        check_exact(data)?;
    }
    let data = data.clone().with_timefix(*opts.get_timefix())?;
    let surv = data.followup();
    let code = match (opts.get_cause().copied(), surv.n_codes()) {
        (None, 1) => 1,
        (Some(code), _) => code,
        (None, _) => {
            return Err(Error::missing(
                "cause: the status has several codes, so the event code is required",
            ));
        }
    };
    let is_event: Vec<bool> = data.cause(code)?.iter().collect();
    Ok(f(&Input {
        x,
        is_event: &is_event,
        start: surv.start(),
        stop: surv.stop(),
        weight: data.weight(),
        stratum: data.stratum(),
        ties: *opts.get_ties(),
        cluster: data.cluster(),
        offset: data.offset(),
        init: opts.get_start().map(Vec::as_slice),
        max_iterations: *opts.get_max_iterations(),
        tolerance: *opts.get_tolerance(),
        stepping: match (surv.start().is_some(), *opts.get_ties()) {
            (true, CoxTies::Exact) => Stepping::AgExact,
            (false, CoxTies::Exact) => Stepping::ExactRight,
            (true, _) => Stepping::Counting,
            (false, _) => Stepping::RightCensored,
        },
    }))
}

/// What `coxph` refuses with exact ties: case weights other than 1 on the rows
/// that are used, and clusters, which need score residuals.
fn check_exact(data: &SurvData<'_>) -> Result<()> {
    if data.cluster().is_some() {
        return Err(Error::unsupported(
            "ties",
            "ties: the exact method has no cluster-robust variance",
        ));
    }
    if let Some(weight) = data.weight()
        && weight.iter().any(|&w| w > 0.0 && w - 1.0 != 0.0)
    {
        return Err(Error::unsupported(
            "weight",
            "weight: the exact method supports case weights of 1 only",
        ));
    }
    Ok(())
}

/// The checks on the offset, the starting values and the convergence limit.
fn check_control(opts: &Cox, data: &SurvData<'_>, columns: usize) -> Result<()> {
    if !(opts.get_tolerance().is_finite() && *opts.get_tolerance() > 0.0) {
        return Err(Error::options("tolerance: must be finite and positive"));
    }
    if let Some(offset) = data.offset()
        && let Some(row) = offset
            .iter()
            .position(|o| !o.is_finite() || !o.exp().is_finite())
    {
        if !offset[row].is_finite() {
            return Err(InputError::NotFinite {
                what: "offset",
                row,
                column: None,
            }
            .into());
        }
        return Err(Error::value(
            "offset: a value is not finite or gives a risk score that is not finite",
        ));
    }
    if let Some(init) = opts.get_start() {
        check_lengths(&[("x columns", columns), ("start", init.len())])?;
        refuse_non_finite(init, "start")?;
    }
    Ok(())
}

/// The Cox fit of `x` on `data` under `opts`, with no diagnostics and no
/// refusal: the engine of [`Cox::fit_data`] for the steps of other
/// estimators, which read what they need of the fit themselves. The roles
/// and terms of `opts` are not read.
///
/// # Errors
///
/// As [`Cox::fit_data`], but for refusals.
pub(crate) fn fit(data: &SurvData<'_>, x: MatRef<'_, f64>, opts: &Cox) -> Result<CoxModelFit> {
    if data.weight_kind() == epistat_core::WeightKind::Sampling && data.cluster().is_none() {
        return Err(Error::missing(
            "cluster: sampling weights have no model-based variance, so the robust one needs a \
             cluster column, one code per person for one row per person",
        ));
    }
    let mut fit = with_input(data, x, opts, fit_checked)??;
    fit.n_rows = data.n_rows();
    fit.n_used = data.n_used();
    fit.level = *opts.get_level();
    fit.record = Record::of(
        CoxModel::Cox,
        data,
        x,
        RecordedOptions {
            ties: *opts.get_ties(),
            timefix: *opts.get_timefix(),
            cause: opts.get_cause().copied(),
        },
    );
    Ok(fit)
}

/// The diagnostics of `fit`, an iteration limited to `max_iterations`: a
/// monotone likelihood as separation in the columns named by `names`, with
/// the iteration converged; no estimate at all as no convergence, as
/// `coxph` warns; no record of convergence for a fit asked for no
/// iteration.
pub(crate) fn diagnostics_of(
    fit: &CoxModelFit,
    max_iterations: usize,
    names: &[String],
) -> Diagnostics {
    let diagnostics = Diagnostics::default();
    let degenerate = !fit.coefficients.is_empty() && fit.coefficients.iter().all(Option::is_none);
    if !fit.monotone_columns.is_empty() {
        let columns = fit
            .monotone_columns
            .iter()
            .map(|&j| names.get(j).cloned().unwrap_or_else(|| format!("x{j}")))
            .collect();
        diagnostics
            .with_convergence(true, fit.iterations)
            .with_separation(columns)
    } else if degenerate {
        diagnostics.with_convergence(false, fit.iterations)
    } else if max_iterations == 0 {
        diagnostics
    } else {
        diagnostics.with_convergence(fit.converged, fit.iterations)
    }
}

impl Cox {
    /// Fits the model to `data`: the outcome, strata, clusters, weights and
    /// offset read from the columns the specification names, and the design
    /// built from its terms without an intercept.
    ///
    /// The coefficients are named by the design (`age`, `sex[M]`,
    /// `ns(bmi)[2]`). A cluster role, or sampling weights, which need one,
    /// make the robust covariance the default of [`Tidy::tidy`](epistat_core::Tidy::tidy). The times
    /// are passed through [`timefix`](Self::timefix) first, and rows of
    /// weight 0 are left out of the fit; see the
    /// [module documentation](self) for the method.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] with the fit when it did not converge, when it
    /// has no estimate at all, as for data without events, or when the
    /// likelihood is monotone in a column, unless the
    /// [`policy`](Self::policy) accepts it. [`FitError::Failed`] with
    /// [`Error::Input`] for a role that is not set, a column that is
    /// missing, of the wrong kind or null; [`Error::Linalg`] when the
    /// design cannot be built, as for a constant column; and the errors of
    /// [`fit_data`](Self::fit_data).
    pub fn fit(
        &self,
        data: &Table<'_>,
    ) -> core::result::Result<CoxModelFit, FitError<CoxModelFit, Error>> {
        self.fit_counted(data, None)
    }

    /// The roles of the specification.
    pub(crate) fn roles(&self) -> Roles<'_> {
        Roles {
            surv: Some(self.get_surv()),
            weights: self.get_weights(),
            offset: self.get_offset().map(String::as_str),
            strata: self.get_strata().map(String::as_str),
            cluster: self.get_cluster().map(String::as_str),
            order: *self.get_code_order(),
            terms: Some(self.get_terms()),
            ..Roles::default()
        }
    }

    /// [`fit`](Self::fit) with row `i` counted `counts[i]` times when given.
    fn fit_counted(
        &self,
        data: &Table<'_>,
        counts: Option<&[u32]>,
    ) -> core::result::Result<CoxModelFit, FitError<CoxModelFit, Error>> {
        let roles = self.roles();
        let kept = Kept::rows(data, &roles.columns(), *self.get_missing(), counts)?;
        let bound = bind::bind(&roles, kept.table(data), kept.counts(counts))?;
        let design = bound
            .design()
            .ok_or_else(|| Error::internal("a Cox specification has terms"))?;
        let surv = bound.data()?;
        let result = self.fit_named(&surv, design.x(), design.names());
        bind::finish(result, |mut fit| {
            fit.names = Some(design.names().to_vec());
            fit.groups = Some(design.coding().groups());
            fit.coding = Some(design.coding().clone());
            fit.offset_column = self.get_offset().cloned();
            fit.baseline = *self.get_baseline();
            if counts.is_none() {
                fit.record.table = Some(Box::new(self.clone()));
            }
            if counts.is_none() && self.get_cause().is_none() && fit.baseline == Baseline::Keep {
                fit.horizon = HorizonBasis::of(&fit, &surv, design.x(), &bound, self).map(Box::new);
            }
            kept.record(&mut fit.diagnostics);
            Ok(fit)
        })
    }

    /// Fits the model to the design `x` on `data`, the engine of
    /// [`fit`](Self::fit) for a caller that has bound the data and built the
    /// design itself. The specification's roles and terms are not read; its
    /// ties, controls, cause, starting values, policy and level are. The
    /// coefficients are named `x0, x1, ..` by position.
    ///
    /// A design with no column is the model without covariates,
    /// `coxph(y ~ 1)`: no coefficients, its log partial likelihood the null
    /// one, no iteration.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] as for [`fit`](Self::fit). [`FitError::Failed`]
    /// with an input error when `x` has a number of rows other than `data`
    /// or a value that is not finite, when the cause is unset for a status
    /// with several codes or outside the codes, when the rule for the times
    /// finds an interval of length zero, when the offset gives a risk score
    /// that is not finite, when the starting values do not have one value
    /// per column or are not finite, when the tolerance is not positive and
    /// finite, and for sampling weights without a cluster column.
    pub fn fit_data(
        &self,
        data: &SurvData<'_>,
        x: MatRef<'_, f64>,
    ) -> core::result::Result<CoxModelFit, FitError<CoxModelFit, Error>> {
        let names = Coefficients::positional_names(x.ncols());
        self.fit_named(data, x, &names)
    }

    pub(crate) fn fit_named(
        &self,
        data: &SurvData<'_>,
        x: MatRef<'_, f64>,
        names: &[String],
    ) -> core::result::Result<CoxModelFit, FitError<CoxModelFit, Error>> {
        let mut fit = fit(data, x, self)?;
        fit.diagnostics = diagnostics_of(&fit, *self.get_max_iterations(), names);
        bind::settle(fit, |fit| &mut fit.diagnostics, *self.get_policy())
    }
}

impl Estimator for Cox {
    type Fit = CoxModelFit;
    type Error = Error;

    fn fit(
        &self,
        data: &Table<'_>,
    ) -> core::result::Result<CoxModelFit, FitError<CoxModelFit, Error>> {
        Self::fit(self, data)
    }

    /// The fit with the resample counts as frequency weights, multiplying
    /// the case weights when the specification has them, whose kind they
    /// then keep.
    fn fit_resampled(
        &self,
        data: &Table<'_>,
        counts: &[u32],
    ) -> core::result::Result<CoxModelFit, FitError<CoxModelFit, Error>> {
        self.fit_counted(data, Some(counts))
    }
}

/// One stratum's rows in descending exit order.
struct Stratum {
    /// Standardised covariates, `p` per row, in descending exit order.
    x: Vec<f64>,
    weight: Vec<f64>,
    /// The offset of each row less its mean, empty without an offset.
    offset: Vec<f64>,
    stop: Vec<f64>,
    /// The entry time of each row, empty without entry times, when every row
    /// is at risk from the beginning.
    start: Vec<f64>,
    is_event: Vec<bool>,
    /// Index in the input of each row.
    row: Vec<u32>,
    /// Cluster code of each row, empty without clusters.
    cluster: Vec<u32>,
    /// Positions in descending entry order, and the entry times in that order.
    /// Both are empty without entry times, when no row leaves a risk set
    /// before its exit.
    by_start: Vec<u32>,
    start_sorted: Vec<f64>,
    /// Distinct event times, descending.
    event_times: Vec<f64>,
    /// The positions of the rows with their event at each time, in the order
    /// of `event_times`: `dying_rows[dying_offset[k]..dying_offset[k + 1]]`.
    dying_rows: Vec<u32>,
    dying_offset: Vec<usize>,
    /// The blocks of event times the sweep runs in parallel, one for a
    /// stratum of fewer than `BLOCK_ROWS` rows.
    blocks: Vec<Block>,
}

impl Stratum {
    /// The entry time of position `j`, minus infinity without entry times.
    fn start(&self, j: usize) -> f64 {
        if self.start.is_empty() {
            f64::NEG_INFINITY
        } else {
            self.start[j]
        }
    }

    fn risk_sets(&self) -> RiskSets<'_> {
        RiskSets {
            x: &self.x,
            stop: &self.stop,
            by_start: &self.by_start,
            start_sorted: &self.start_sorted,
            event_times: &self.event_times,
            dying: &self.dying_rows,
            dying_offset: &self.dying_offset,
        }
    }

    /// Visit every event time in descending order with the sums at the
    /// per-row weights `risk`, which are $w \exp(\beta^\top x)$.
    fn sweep(
        &self,
        p: usize,
        risk: &[f64],
        active: &mut Vec<bool>,
        sums: &mut Sums,
        visit: impl FnMut(usize, &Sums),
    ) {
        self.risk_sets().sweep(p, risk, active, sums, visit);
    }

    /// The terms of the log partial likelihood at event time `position`, as
    /// `(weight, fraction)`: the term has denominator $S - \text{fraction} \cdot E$ and
    /// is multiplied by `weight`. A single exact event has the Breslow term;
    /// sets of more are computed by `ExactScratch` before the terms are asked
    /// for.
    fn terms(&self, position: usize, ties: CoxTies) -> impl Iterator<Item = (f64, f64)> + use<> {
        let range = self.dying_offset[position]..self.dying_offset[position + 1];
        terms(
            &self.weight,
            &self.dying_rows[range],
            ties == CoxTies::Efron,
        )
    }
}

/// Working arrays of the recursion for the exact partial likelihood.
#[derive(Default)]
struct ExactScratch {
    /// $D_0(m)$ for `m = 0..=d`.
    d0: Vec<f64>,
    /// $D_1(m)$, $p$ per `m`.
    d1: Vec<f64>,
    /// $D_2(m)$, the lower triangle of $p$ by $p$ per `m`.
    d2: Vec<f64>,
}

impl ExactScratch {
    /// The sums $D_0$, $D_1$ and $D_2$ of the module documentation over the
    /// sets of each size up to `d` among `rows`, with risk scores `risk` and
    /// covariates `x` (`p` per row). The sums for size `m` are updated from
    /// size `m - 1`, downwards in `m`, so one pass over the rows needs the
    /// arrays of one `j` only.
    fn run(
        &mut self,
        d: usize,
        p: usize,
        rows: impl Iterator<Item = usize>,
        risk: &[f64],
        x: &[f64],
    ) {
        self.d0.clear();
        self.d0.resize(d + 1, 0.0);
        self.d0[0] = 1.0;
        self.d1.clear();
        self.d1.resize((d + 1) * p, 0.0);
        self.d2.clear();
        self.d2.resize((d + 1) * p * p, 0.0);
        let mut seen = 0usize;
        for j in rows {
            seen += 1;
            let r = risk[j];
            let xj = &x[j * p..(j + 1) * p];
            for m in (1..=seen.min(d)).rev() {
                let (lo, hi) = (m - 1, m);
                for a in 0..p {
                    for b in 0..=a {
                        let t = self.d2[lo * p * p + a * p + b]
                            + xj[a] * self.d1[lo * p + b]
                            + xj[b] * self.d1[lo * p + a]
                            + xj[a] * xj[b] * self.d0[lo];
                        self.d2[hi * p * p + a * p + b] += r * t;
                    }
                }
                for (a, &xa) in xj.iter().enumerate() {
                    let t = self.d1[lo * p + a] + xa * self.d0[lo];
                    self.d1[hi * p + a] += r * t;
                }
                self.d0[hi] += r * self.d0[lo];
            }
        }
    }
}

/// The log partial likelihood, the score and the information at one $\beta$.
pub(crate) struct Evaluation {
    pub(crate) loglik: f64,
    pub(crate) score: Vec<f64>,
    /// $p$ by $p$, symmetric.
    pub(crate) information: Vec<f64>,
}

/// What the Newton iteration of [`newton`] reads of a model on scaled
/// covariates.
pub(crate) trait PartialLikelihood {
    /// The log partial likelihood, score and information at $\beta$, or `None`
    /// when any of them is not finite.
    fn evaluate(&self, beta: &[f64]) -> Option<Evaluation>;
    /// The score residuals at $\beta$ summed within cluster, $p$ per cluster
    /// code, or `None` when a risk score or a denominator is not finite.
    fn cluster_scores(&self, beta: &[f64]) -> Option<Vec<f64>>;
}

impl PartialLikelihood for Model {
    fn evaluate(&self, beta: &[f64]) -> Option<Evaluation> {
        Model::evaluate(self, beta)
    }

    fn cluster_scores(&self, beta: &[f64]) -> Option<Vec<f64>> {
        Model::cluster_scores(self, beta)
    }
}

/// The sums of one task of the sweep: the log partial likelihood, the score
/// and the lower triangle of the information.
struct Partial {
    loglik: f64,
    score: Vec<f64>,
    information: Vec<f64>,
}

impl Partial {
    fn new(p: usize) -> Self {
        Self {
            loglik: 0.0,
            score: vec![0.0; p],
            information: vec![0.0; p * p],
        }
    }
}

/// Working arrays of the terms at one event time.
struct Work {
    d1: Vec<f64>,
    quotient: Vec<f64>,
    scratch: ExactScratch,
}

impl Work {
    fn new(p: usize) -> Self {
        Self {
            d1: vec![0.0; p],
            quotient: vec![0.0; p],
            scratch: ExactScratch::default(),
        }
    }
}

/// A piece of the sweep: a stratum swept whole, or one block of a stratum.
#[derive(Clone, Copy)]
enum Piece {
    Whole(usize),
    Block(usize, usize),
}

struct Model {
    p: usize,
    ties: CoxTies,
    strata: Vec<Stratum>,
    n_clusters: usize,
}

impl Model {
    /// The linear predictor and the weighted risk score $w \exp(\eta)$ of every
    /// row of `stratum`, or `None` when a risk score is not finite. Each row's
    /// values come from that row alone, so chunks of rows run in parallel.
    fn row_risk(stratum: &Stratum, p: usize, beta: &[f64]) -> Option<(Vec<f64>, Vec<f64>)> {
        let size = stratum.stop.len();
        let mut eta = vec![0.0f64; size];
        let mut risk = vec![0.0f64; size];
        let fill = |at: usize, eta: &mut [f64], risk: &mut [f64]| -> bool {
            for (k, eta) in eta.iter_mut().enumerate() {
                let row = at + k;
                let mut value: f64 = stratum.x[row * p..(row + 1) * p]
                    .iter()
                    .zip(beta)
                    .map(|(x, b)| x * b)
                    .sum();
                if !stratum.offset.is_empty() {
                    value += stratum.offset[row];
                }
                *eta = value;
            }
            epistat_simd::math::exp_into(eta, risk);
            for (risk, &w) in risk.iter_mut().zip(&stratum.weight[at..]) {
                *risk *= w;
                if !risk.is_finite() {
                    return false;
                }
            }
            true
        };
        let finite = if size <= ROW_CHUNK {
            fill(0, &mut eta, &mut risk)
        } else {
            eta.par_chunks_mut(ROW_CHUNK)
                .zip(risk.par_chunks_mut(ROW_CHUNK))
                .enumerate()
                .all(|(c, (eta, risk))| fill(c * ROW_CHUNK, eta, risk))
        };
        finite.then_some((eta, risk))
    }

    /// Adds the terms of event time `position` of `stratum`, at the sums `at`,
    /// to `partial`. False when a denominator is not finite and positive.
    #[expect(
        clippy::too_many_arguments,
        reason = "the sweep's state is passed as it is, without a struct of borrows"
    )]
    fn add_terms(
        &self,
        stratum: &Stratum,
        position: usize,
        at: &Sums,
        eta: &[f64],
        risk: &[f64],
        partial: &mut Partial,
        work: &mut Work,
    ) -> bool {
        let p = self.p;
        let Partial {
            loglik,
            score,
            information,
        } = partial;
        let Work {
            d1,
            quotient,
            scratch,
        } = work;
        let range = stratum.dying_offset[position]..stratum.dying_offset[position + 1];
        let tied = range.len();
        for &row in &stratum.dying_rows[range] {
            let row = row as usize;
            *loglik += stratum.weight[row] * eta[row];
            for (total, x) in score.iter_mut().zip(&stratum.x[row * p..(row + 1) * p]) {
                *total += stratum.weight[row] * x;
            }
        }
        if self.ties == CoxTies::Exact && tied >= 2 {
            // The risk set is the rows that have not left before this time,
            // which are a prefix of the descending exit order, and have
            // entered before it.
            let time = stratum.event_times[position];
            let end = stratum.stop.partition_point(|&s| s >= time);
            scratch.run(
                tied,
                p,
                (0..end).filter(|&j| stratum.start(j) < time),
                risk,
                &stratum.x,
            );
            let d0 = scratch.d0[tied];
            if d0 <= 0.0 || !d0.is_finite() {
                return false;
            }
            *loglik -= d0.ln();
            for a in 0..p {
                d1[a] = scratch.d1[tied * p + a] / d0;
                score[a] -= d1[a];
            }
            for a in 0..p {
                for b in 0..=a {
                    let d2 = scratch.d2[tied * p * p + a * p + b];
                    information[a * p + b] += d2 / d0 - d1[a] * d1[b];
                }
            }
            return true;
        }
        for (u, fraction) in stratum.terms(position, self.ties) {
            let d0 = at.risk.m0 - fraction * at.dying.m0;
            if d0 <= 0.0 || !d0.is_finite() {
                return false;
            }
            *loglik -= u * d0.ln();
            for a in 0..p {
                d1[a] = at.risk.m1[a] - fraction * at.dying.m1[a];
                score[a] -= u * d1[a] / d0;
            }
            moments::quotients(d1, d0, quotient);
            moments::add_information(
                p,
                u,
                d0,
                fraction,
                &at.risk.m2,
                &at.dying.m2,
                quotient,
                information,
            );
        }
        true
    }

    /// The work of the sweep in order: whole strata of one block, and the
    /// blocks of larger strata, grouped into tasks of at least `BLOCK_ROWS`
    /// rows, which depend on the data alone.
    fn tasks(&self) -> Vec<Vec<Piece>> {
        let mut tasks = Vec::new();
        let mut task = Vec::new();
        let mut rows = 0;
        for (s, stratum) in self.strata.iter().enumerate() {
            let size = stratum.stop.len();
            let pieces: Vec<(Piece, usize)> = if stratum.blocks.len() <= 1 {
                vec![(Piece::Whole(s), size)]
            } else {
                (0..stratum.blocks.len())
                    .map(|b| {
                        let end = stratum.blocks.get(b + 1).map_or(size, |next| next.entered);
                        (Piece::Block(s, b), end - stratum.blocks[b].entered)
                    })
                    .collect()
            };
            for (piece, piece_rows) in pieces {
                task.push(piece);
                rows += piece_rows;
                if rows >= BLOCK_ROWS {
                    tasks.push(std::mem::take(&mut task));
                    rows = 0;
                }
            }
        }
        if !task.is_empty() {
            tasks.push(task);
        }
        tasks
    }

    /// The log partial likelihood, score and information at $\beta$, or `None`
    /// when any of them is not finite.
    ///
    /// The tasks of [`tasks`](Self::tasks) run in parallel, each summing its
    /// terms in the order of the sweep, and their sums are added in task
    /// order. With one task this is one running sum over every stratum.
    fn evaluate(&self, beta: &[f64]) -> Option<Evaluation> {
        let p = self.p;
        let risks: Vec<(Vec<f64>, Vec<f64>)> = self
            .strata
            .par_iter()
            .map(|stratum| Self::row_risk(stratum, p, beta))
            .collect::<Option<_>>()?;
        let starts: Vec<Vec<Moments>> = self
            .strata
            .par_iter()
            .zip(&risks)
            .map(|(stratum, (_, risk))| {
                if stratum.blocks.len() <= 1 {
                    Vec::new()
                } else {
                    stratum.risk_sets().block_starts(p, risk, &stratum.blocks)
                }
            })
            .collect();
        let run = |pieces: &Vec<Piece>| -> Option<Partial> {
            let mut partial = Partial::new(p);
            let mut work = Work::new(p);
            let mut active = Vec::new();
            let mut sums = Sums::new(p, true);
            for &piece in pieces {
                let (s, block) = match piece {
                    Piece::Whole(s) => (s, None),
                    Piece::Block(s, b) => (s, Some(b)),
                };
                let stratum = &self.strata[s];
                let (eta, risk) = &risks[s];
                let mut finite = true;
                let visit = |position: usize, at: &Sums| {
                    finite = finite
                        && self.add_terms(
                            stratum,
                            position,
                            at,
                            eta,
                            risk,
                            &mut partial,
                            &mut work,
                        );
                };
                match block {
                    None => stratum.sweep(p, risk, &mut active, &mut sums, visit),
                    Some(b) => stratum.risk_sets().sweep_block(
                        p,
                        risk,
                        &stratum.blocks[b],
                        &starts[s][b],
                        &mut sums,
                        visit,
                    ),
                }
                if !finite {
                    return None;
                }
            }
            Some(partial)
        };
        let tasks = self.tasks();
        let partials: Vec<Partial> = if tasks.len() == 1 {
            vec![run(&tasks[0])?]
        } else {
            tasks.par_iter().map(run).collect::<Option<_>>()?
        };
        let mut partials = partials.into_iter();
        let Partial {
            mut loglik,
            mut score,
            mut information,
        } = partials.next().unwrap_or_else(|| Partial::new(p));
        for partial in partials {
            loglik += partial.loglik;
            for (a, b) in score.iter_mut().zip(&partial.score) {
                *a += b;
            }
            for (a, b) in information.iter_mut().zip(&partial.information) {
                *a += b;
            }
        }
        for a in 0..p {
            for b in 0..a {
                information[b * p + a] = information[a * p + b];
            }
        }
        let finite = loglik.is_finite()
            && score.iter().all(|v| v.is_finite())
            && information.iter().all(|v| v.is_finite());
        finite.then_some(Evaluation {
            loglik,
            score,
            information,
        })
    }

    /// The score residuals summed within cluster, `p` per cluster.
    fn cluster_scores(&self, beta: &[f64]) -> Option<Vec<f64>> {
        let p = self.p;
        let mut totals = vec![0.0f64; self.n_clusters * p];
        self.score_rows(beta, |stratum, j, residual| {
            let cluster = stratum.cluster[j] as usize;
            for (total, r) in totals[cluster * p..(cluster + 1) * p]
                .iter_mut()
                .zip(residual)
            {
                *total += r;
            }
        })?;
        Some(totals)
    }

    /// Hand the score residual of every row to `emit`, as the stratum, the
    /// position in it and the `p` values, in stratum order and then in the
    /// order of the stratum. `None` when a risk score or a denominator is not
    /// finite or not positive.
    fn score_rows(
        &self,
        beta: &[f64],
        mut emit: impl FnMut(&Stratum, usize, &[f64]),
    ) -> Option<()> {
        let p = self.p;
        let mut residual = vec![0.0f64; p];
        let mut buffer = Vec::new();
        let mut active = Vec::new();
        let mut sums = Sums::new(p, true);
        for stratum in &self.strata {
            let (_, risk) = Self::row_risk(stratum, p, beta)?;
            let count = stratum.event_times.len();
            // Per event time: `hazard` is the sum of weight / d0 over the
            // terms, `centre` the sum of weight * d1 / d0^2, `late_hazard` and
            // `late_centre` the same two sums with the fraction as a factor,
            // and `mean` the mean of d1 / d0.
            let mut hazard = vec![0.0f64; count];
            let mut late_hazard = vec![0.0f64; count];
            let mut centre = vec![0.0f64; count * p];
            let mut late_centre = vec![0.0f64; count * p];
            let mut mean = vec![0.0f64; count * p];
            // The sums of one event time into its slots of the arrays above,
            // false when a denominator is not finite and positive.
            let fill = |position: usize,
                        at: &Sums,
                        hazard: &mut f64,
                        late_hazard: &mut f64,
                        centre: &mut [f64],
                        late_centre: &mut [f64],
                        mean: &mut [f64]|
             -> bool {
                let mut terms = 0.0f64;
                for (u, fraction) in stratum.terms(position, self.ties) {
                    let d0 = at.risk.m0 - fraction * at.dying.m0;
                    if d0 <= 0.0 || !d0.is_finite() {
                        return false;
                    }
                    *hazard += u / d0;
                    *late_hazard += u * fraction / d0;
                    for a in 0..p {
                        let d1 = at.risk.m1[a] - fraction * at.dying.m1[a];
                        centre[a] += u * d1 / (d0 * d0);
                        late_centre[a] += u * fraction * d1 / (d0 * d0);
                        mean[a] += d1 / d0;
                    }
                    terms += 1.0;
                }
                for value in mean {
                    *value /= terms;
                }
                true
            };
            let finite = if stratum.blocks.len() <= 1 {
                let mut finite = true;
                stratum.sweep(p, &risk, &mut active, &mut sums, |k, at| {
                    finite = finite
                        && fill(
                            k,
                            at,
                            &mut hazard[k],
                            &mut late_hazard[k],
                            &mut centre[k * p..(k + 1) * p],
                            &mut late_centre[k * p..(k + 1) * p],
                            &mut mean[k * p..(k + 1) * p],
                        );
                });
                finite
            } else {
                // Each block fills the slots of its own event times.
                let starts = stratum.risk_sets().block_starts(p, &risk, &stratum.blocks);
                let mut slots = Vec::with_capacity(stratum.blocks.len());
                let (mut h, mut lh) = (&mut hazard[..], &mut late_hazard[..]);
                let (mut c, mut lc, mut m) = (&mut centre[..], &mut late_centre[..], &mut mean[..]);
                for block in &stratum.blocks {
                    let len = block.events.len();
                    let (h0, h1) = std::mem::take(&mut h).split_at_mut(len);
                    let (lh0, lh1) = std::mem::take(&mut lh).split_at_mut(len);
                    let (c0, c1) = std::mem::take(&mut c).split_at_mut(len * p);
                    let (lc0, lc1) = std::mem::take(&mut lc).split_at_mut(len * p);
                    let (m0, m1) = std::mem::take(&mut m).split_at_mut(len * p);
                    slots.push((h0, lh0, c0, lc0, m0));
                    (h, lh, c, lc, m) = (h1, lh1, c1, lc1, m1);
                }
                stratum.blocks.par_iter().zip(&starts).zip(slots).all(
                    |((block, start), (h, lh, c, lc, m))| {
                        let mut sums = Sums::new(p, true);
                        let mut finite = true;
                        let first = block.events.start;
                        stratum.risk_sets().sweep_block(
                            p,
                            &risk,
                            block,
                            start,
                            &mut sums,
                            |k, at| {
                                let i = k - first;
                                finite = finite
                                    && fill(
                                        k,
                                        at,
                                        &mut h[i],
                                        &mut lh[i],
                                        &mut c[i * p..(i + 1) * p],
                                        &mut lc[i * p..(i + 1) * p],
                                        &mut m[i * p..(i + 1) * p],
                                    );
                            },
                        );
                        finite
                    },
                )
            };
            if !finite {
                return None;
            }
            // Prefix sums over the descending event times.
            let mut hazard_sum = vec![0.0f64; count + 1];
            let mut centre_sum = vec![0.0f64; (count + 1) * p];
            for k in 0..count {
                hazard_sum[k + 1] = hazard_sum[k] + hazard[k];
                for a in 0..p {
                    centre_sum[(k + 1) * p + a] = centre_sum[k * p + a] + centre[k * p + a];
                }
            }
            // The residual of position `j` into `out`, from the sums above.
            let residual_of = |j: usize, out: &mut [f64]| {
                let risk_j = risk[j];
                let x = &stratum.x[j * p..(j + 1) * p];
                // Event times t with start < t <= stop.
                let first = stratum
                    .event_times
                    .partition_point(|&t| t > stratum.stop[j]);
                let last = stratum
                    .event_times
                    .partition_point(|&t| t > stratum.start(j));
                let span = hazard_sum[last] - hazard_sum[first];
                for a in 0..p {
                    let around = centre_sum[last * p + a] - centre_sum[first * p + a];
                    let mut value = -risk_j * (x[a] * span - around);
                    if stratum.is_event[j] {
                        // The row has its event at `stop`, an event time of the
                        // stratum.
                        value += stratum.weight[j] * (x[a] - mean[first * p + a]);
                        value += risk_j * (x[a] * late_hazard[first] - late_centre[first * p + a]);
                    }
                    out[a] = value;
                }
            };
            // The residuals of a block of rows are formed in parallel and
            // handed to `emit` in order.
            let size = risk.len();
            let mut block = 0;
            while block < size {
                let len = (size - block).min(SCORE_BLOCK);
                if p == 0 || len <= ROW_CHUNK {
                    for j in block..block + len {
                        residual_of(j, &mut residual);
                        emit(stratum, j, &residual);
                    }
                } else {
                    buffer.resize(len * p, 0.0);
                    buffer
                        .par_chunks_mut(ROW_CHUNK * p)
                        .enumerate()
                        .for_each(|(c, chunk)| {
                            for (k, out) in chunk.chunks_mut(p).enumerate() {
                                residual_of(block + c * ROW_CHUNK + k, out);
                            }
                        });
                    for (k, out) in buffer.chunks(p).enumerate() {
                        emit(stratum, block + k, out);
                    }
                }
                block += len;
            }
        }
        Some(())
    }
}

/// The `L D L'` factorisation of `coxph` with its tolerance. `None` when a
/// pivot is not finite or is clearly negative, otherwise the number of pivots
/// kept.
fn factorise(a: &mut [f64], p: usize) -> Option<usize> {
    let pivots = ldl::factorise(a, p, TOLER_CHOL);
    pivots.clean.then_some(pivots.rank)
}

/// The model on the scaled covariates, and the factor that scales each
/// column: a column's coefficient on the scale given is its coefficient on the
/// scaled column times the factor, and a column without variation has factor 0.
struct Prepared {
    model: Model,
    factor: Vec<f64>,
}

/// Rows per task of the loops over rows that run in parallel.
const ROW_CHUNK: usize = 1 << 14;
/// Rows whose score residuals are held at once, formed in parallel and then
/// handed on in order.
const SCORE_BLOCK: usize = 1 << 17;

/// A key whose ascending order is the descending order of `value` under
/// `f64::total_cmp`.
fn descending(value: f64) -> u64 {
    !ascending_key(value)
}

/// `f(position)` for every position of `out`, in parallel chunks.
fn gather<T: Send>(out: &mut [T], f: impl Fn(usize) -> T + Sync) {
    if out.len() <= ROW_CHUNK {
        for (k, value) in out.iter_mut().enumerate() {
            *value = f(k);
        }
        return;
    }
    out.par_chunks_mut(ROW_CHUNK)
        .enumerate()
        .for_each(|(c, chunk)| {
            for (k, value) in chunk.iter_mut().enumerate() {
                *value = f(c * ROW_CHUNK + k);
            }
        });
}

/// The vector of `f(position)` for `len` positions, formed in parallel.
fn gathered<T: Send + Copy + Default>(len: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let mut out = vec![T::default(); len];
    gather(&mut out, f);
    out
}

/// The centre and the scale factor of column `a` over the rows `kept`, as
/// `coxph` standardises it: the weighted mean and one over the weighted mean
/// absolute deviation, and `(0, 0)` for a column without variation. The sums
/// run over the rows in order.
fn column_scale(input: &Input<'_>, kept: &[u32], total_weight: f64, a: usize) -> (f64, f64) {
    let x = |i: u32| input.x[(i as usize, a)];
    let first = x(kept[0]);
    if kept.iter().all(|&i| x(i) - first == 0.0) {
        return (0.0, 0.0);
    }
    let mean =
        epistat_stats::sum::compensated(kept.iter().map(|&i| input.weight(i as usize) * x(i)))
            / total_weight;
    let deviation = epistat_stats::sum::compensated(
        kept.iter()
            .map(|&i| input.weight(i as usize) * (x(i) - mean).abs()),
    ) / total_weight;
    (
        mean,
        if deviation > 0.0 {
            1.0 / deviation
        } else {
            1.0
        },
    )
}

/// Centre and scale the covariates of the rows `kept`, which are not empty,
/// and sort them into strata.
///
/// The rows are ordered by stratum code, then by descending exit time, then
/// by row, which is a strict order, so the parallel sort gives the order of
/// sorting stably by stratum and then by exit. The columns are scaled one
/// task per column with their sums in row order, and every row's values of a
/// stratum are gathered in parallel, each from that row alone.
fn prepare(input: &Input<'_>, kept: &[u32]) -> Prepared {
    let p = input.x.ncols();
    // Centre and scale as coxph does.
    let total_weight =
        epistat_stats::sum::compensated(kept.iter().map(|&i| input.weight(i as usize)));
    let scales: Vec<(f64, f64)> = (0..p)
        .into_par_iter()
        .map(|a| column_scale(input, kept, total_weight, a))
        .collect();
    let centre: Vec<f64> = scales.iter().map(|&(c, _)| c).collect();
    let factor: Vec<f64> = scales.iter().map(|&(_, f)| f).collect();

    // The partial likelihood does not change when a constant is added to every
    // offset. The mean is taken out, as `coxph` does, to keep `exp` in range.
    let shift = input.offset.map(|offset| {
        epistat_stats::sum::compensated(kept.iter().map(|&i| offset[i as usize]))
            / kept.len() as f64
    });
    let order: Vec<u32> = {
        let mut keyed: Vec<(u32, u64, u32)> = kept
            .par_iter()
            .map(|&i| {
                let row = i as usize;
                (input.stratum(row), descending(input.stop[row]), i)
            })
            .collect();
        keyed.par_sort_unstable();
        keyed.into_par_iter().map(|(_, _, i)| i).collect()
    };
    let mut ranges = Vec::new();
    let mut begin = 0;
    while begin < order.len() {
        let code = input.stratum(order[begin] as usize);
        let end = begin
            + order[begin..]
                .iter()
                .take_while(|&&i| input.stratum(i as usize) == code)
                .count();
        ranges.push(begin..end);
        begin = end;
    }
    let strata: Vec<Stratum> = ranges
        .into_par_iter()
        .filter_map(|range| {
            let members = &order[range];
            // A stratum without events has an unidentified baseline hazard and
            // adds nothing.
            members
                .iter()
                .any(|&i| input.is_event[i as usize])
                .then(|| gather_stratum(input, members, &centre, &factor, shift))
        })
        .collect();
    let n_clusters = input.cluster.map_or(0, |cluster| {
        kept.iter()
            .map(|&i| cluster[i as usize] as usize + 1)
            .max()
            .unwrap_or(0)
    });
    Prepared {
        model: Model {
            p,
            ties: input.ties,
            strata,
            n_clusters,
        },
        factor,
    }
}

/// The stratum of the rows `members`, in descending exit order.
fn gather_stratum(
    input: &Input<'_>,
    members: &[u32],
    centre: &[f64],
    factor: &[f64],
    shift: Option<f64>,
) -> Stratum {
    let p = centre.len();
    let size = members.len();
    let row = |position: usize| members[position] as usize;
    let stop = gathered(size, |k| input.stop[row(k)]);
    let is_event = gathered(size, |k| input.is_event[row(k)]);
    let start = if input.start.is_some() {
        gathered(size, |k| input.start(row(k)))
    } else {
        Vec::new()
    };
    let (by_start, start_sorted) = if start.is_empty() {
        (Vec::new(), Vec::new())
    } else {
        // Descending entry, and the position for rows that enter together, as
        // a stable sort of the positions gives.
        let mut keyed: Vec<(u64, u32)> = start
            .par_iter()
            .enumerate()
            .map(|(k, &time)| (descending(time), k as u32))
            .collect();
        keyed.par_sort_unstable();
        let by_start: Vec<u32> = keyed.into_par_iter().map(|(_, k)| k).collect();
        let start_sorted = gathered(size, |k| start[by_start[k] as usize]);
        (by_start, start_sorted)
    };
    let mut event_times = Vec::new();
    let mut dying_rows = Vec::new();
    let mut dying_offset = vec![0usize];
    for (position, (&time, &event)) in stop.iter().zip(&is_event).enumerate() {
        if !event {
            continue;
        }
        if event_times.last() != Some(&time) {
            if !event_times.is_empty() {
                dying_offset.push(dying_rows.len());
            }
            event_times.push(time);
        }
        dying_rows.push(position as u32);
    }
    dying_offset.push(dying_rows.len());
    let mut x = vec![0.0f64; size * p];
    if p > 0 {
        let rows_per_chunk = ROW_CHUNK.div_ceil(p);
        let fill = |at: usize, chunk: &mut [f64]| {
            for (k, values) in chunk.chunks_mut(p).enumerate() {
                let i = row(at + k);
                for (a, value) in values.iter_mut().enumerate() {
                    *value = if factor[a] == 0.0 {
                        0.0
                    } else {
                        (input.x[(i, a)] - centre[a]) * factor[a]
                    };
                }
            }
        };
        if size <= rows_per_chunk {
            fill(0, &mut x);
        } else {
            x.par_chunks_mut(rows_per_chunk * p)
                .enumerate()
                .for_each(|(c, chunk)| fill(c * rows_per_chunk, chunk));
        }
    }
    let mut stratum = Stratum {
        x,
        row: members.to_vec(),
        weight: gathered(size, |k| input.weight(row(k))),
        offset: match (input.offset, shift) {
            (Some(offset), Some(shift)) => gathered(size, |k| offset[row(k)] - shift),
            _ => Vec::new(),
        },
        stop,
        start,
        is_event,
        cluster: input
            .cluster
            .map_or_default(|cluster| gathered(size, |k| cluster[row(k)])),
        by_start,
        start_sorted,
        event_times,
        dying_rows,
        dying_offset,
        blocks: Vec::new(),
    };
    stratum.blocks = stratum.risk_sets().blocks(BLOCK_ROWS);
    stratum
}

/// The clusters of a fit: the number of cluster codes, which is the number of
/// rows of the cluster score sums, and the number of codes some row carries.
/// The codes are the data's own, dense from 0, and not those of
/// `epistat_inference::Clusters`, which numbers clusters in the order they
/// first appear (see `order`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct DenseClusters {
    pub(crate) count: usize,
    pub(crate) present: usize,
}

impl DenseClusters {
    /// The clusters of the rows `kept`, with codes below `count`.
    pub(crate) fn of(cluster: &[u32], kept: impl Iterator<Item = usize>, count: usize) -> Self {
        let mut seen = vec![false; count];
        for i in kept {
            seen[cluster[i] as usize] = true;
        }
        Self {
            count,
            present: seen.iter().filter(|&&seen| seen).count(),
        }
    }
}

/// The sum of the cross-products of the cluster score sums at $\beta$, or
/// `None` without clusters, with fewer than two, or when a score is not
/// finite.
fn cluster_meat(
    model: &impl PartialLikelihood,
    p: usize,
    clusters: Option<DenseClusters>,
    beta: &[f64],
) -> Option<Mat<f64>> {
    let clusters = clusters?;
    if clusters.present < 2 {
        return None;
    }
    let totals = model.cluster_scores(beta)?;
    let sums = Mat::from_fn(clusters.count, p, |g, a| totals[g * p + a]);
    // Every cluster is a row of `sums` already, so the meat is the plain
    // cross-product of the rows, `sum_g U_g U_g'`.
    Some(
        meat(sums.as_ref(), |_| 1.0, None)
            .expect("the meat of rows without clusters has no error to report"),
    )
}

/// $y^\top A^{-} y$ for the symmetric $p$ by $p$ matrix `a` with the pivot rule of
/// `coxph`, and the rank of that rule, or `None` when `a` is not positive
/// semi-definite.
fn quadratic_form(a: &[f64], p: usize, y: &[f64]) -> Option<(f64, usize)> {
    let mut factor = a.to_vec();
    let rank = factorise(&mut factor, p)?;
    let mut z = y.to_vec();
    ldl::solve(&factor, p, &mut z);
    Some((y.iter().zip(&z).map(|(a, b)| a * b).sum(), rank))
}

/// A test statistic with `df` degrees of freedom, or `None` when the degrees
/// of freedom are not those of the fit, the statistic is negative or it is not
/// finite.
fn chi_square(statistic: f64, df: usize, expected_df: usize) -> Option<ChiSquareTest> {
    if df == expected_df && df > 0 {
        ChiSquareTest::new(statistic, df)
    } else {
        None
    }
}

/// The score tests at the starting coefficients `beta0`, scaled. `score` and
/// `solved` are the score and the solution of `I z = U` there, and `rank` the
/// rank of the information.
fn score_tests(
    model: &impl PartialLikelihood,
    p: usize,
    clusters: Option<DenseClusters>,
    beta0: &[f64],
    score: &[f64],
    solved: &[f64],
    rank: usize,
) -> (Option<ChiSquareTest>, Option<ChiSquareTest>) {
    let plain = chi_square(
        score.iter().zip(solved).map(|(a, b)| a * b).sum(),
        rank,
        rank,
    );
    let robust = cluster_meat(model, p, clusters, beta0).and_then(|meat| {
        let flat: Vec<f64> = (0..p * p).map(|k| meat[(k / p, k % p)]).collect();
        let (statistic, df) = quadratic_form(&flat, p, score)?;
        chi_square(statistic, df, rank)
    });
    (plain, robust)
}

fn fit_checked(input: &Input<'_>) -> Result<CoxModelFit> {
    let p = input.x.ncols();
    let with_clusters = input.cluster.is_some();
    let kept = input.kept();
    if kept.is_empty() {
        return CoxModelFit::degenerate(p, 0.0, 0, with_clusters);
    }
    let n_rows = kept.len();
    let n_events: f64 = kept
        .iter()
        .filter(|&&i| input.is_event[i as usize])
        .map(|&i| input.weight(i as usize))
        .sum();
    if !kept.iter().any(|&i| input.is_event[i as usize]) {
        return CoxModelFit::degenerate(p, n_events, n_rows, with_clusters);
    }

    let Prepared { model, factor } = prepare(input, &kept);
    let clusters = input.cluster.map(|cluster| {
        DenseClusters::of(cluster, kept.iter().map(|&i| i as usize), model.n_clusters)
    });
    newton(
        &model,
        &Newton {
            p,
            factor: &factor,
            init: input.init,
            max_iterations: input.max_iterations,
            tolerance: input.tolerance,
            stepping: input.stepping,
            ties: input.ties,
            n_events,
            n_rows,
            clusters,
        },
    )
}

/// What [`newton`] reads besides the model.
pub(crate) struct Newton<'a> {
    /// The number of columns.
    pub(crate) p: usize,
    /// The factor of each column from the scaled coefficient to the scale of
    /// the columns given, 0 for a column without variation.
    pub(crate) factor: &'a [f64],
    /// Starting coefficients on the scale of the columns given.
    pub(crate) init: Option<&'a [f64]>,
    pub(crate) max_iterations: usize,
    pub(crate) tolerance: f64,
    pub(crate) stepping: Stepping,
    pub(crate) ties: CoxTies,
    /// The summed weight of the events, and the rows fitted, as reported.
    pub(crate) n_events: f64,
    pub(crate) n_rows: usize,
    /// The clusters of the robust variance, `None` without clusters.
    pub(crate) clusters: Option<DenseClusters>,
}

/// Newton-Raphson with step halving on `model` from the starting
/// coefficients, with the covariance, the robust covariance and the tests at
/// the point reported, as the module documentation describes. `model` has
/// at least one event.
pub(crate) fn newton(model: &impl PartialLikelihood, settings: &Newton<'_>) -> Result<CoxModelFit> {
    let Newton {
        p,
        factor,
        init,
        max_iterations,
        tolerance,
        stepping,
        ties,
        n_events,
        n_rows,
        clusters,
    } = *settings;
    let with_clusters = clusters.is_some();
    let undefined = || CoxModelFit::degenerate(p, n_events, n_rows, with_clusters);

    // The starting coefficients on the scaled covariates.
    let mut beta: Vec<f64> = init.map_or_else(
        || vec![0.0f64; p],
        |init| {
            init.iter()
                .zip(factor)
                .map(|(b, &f)| if f == 0.0 { 0.0 } else { b / f })
                .collect()
        },
    );
    let beta0 = beta.clone();
    let Some(start) = model.evaluate(&beta) else {
        if init.is_some() {
            return Err(Error::options(
                "init: the starting coefficients give a risk score or a partial \
                 likelihood that is not finite",
            ));
        }
        return undefined();
    };
    let null_loglik = if init.is_some() {
        model.evaluate(&vec![0.0f64; p]).map(|e| e.loglik)
    } else {
        Some(start.loglik)
    }
    .filter(|v| v.is_finite());
    if p == 0 {
        // The model without covariates is its null model: nothing is iterated
        // or tested.
        return Ok(CoxModelFit {
            coefficients: Vec::new(),
            se: Vec::new(),
            covariance: covariance::undefined(0)?,
            robust_se: with_clusters.then(Vec::new),
            robust_covariance: with_clusters
                .then(|| covariance::undefined(0))
                .transpose()?,
            log_partial_likelihood: Some(start.loglik),
            null_log_partial_likelihood: null_loglik,
            tests: CoxTests::default(),
            n_events,
            n_rows,
            n_used: n_rows,
            rank: 0,
            iterations: 0,
            converged: true,
            monotone_columns: Vec::new(),
            names: None,
            record: Record::unrecorded(),
            diagnostics: Diagnostics::default(),
            level: Level::P95,
            groups: None,
            coding: None,
            offset_column: None,
            horizon: None,
            baseline: Baseline::None,
        });
    }
    let initial_loglik = start.loglik;
    let mut accepted_loglik = start.loglik;
    let mut matrix = start.information.clone();
    let Some(initial_rank) = factorise(&mut matrix, p) else {
        return undefined();
    };
    if initial_rank == 0 {
        return undefined();
    }
    let mut step = start.score.clone();
    ldl::solve(&matrix, p, &mut step);
    let (score_test, robust_score_test) = score_tests(
        model,
        p,
        clusters,
        &beta0,
        &start.score,
        &step,
        initial_rank,
    );
    let mut trial: Vec<f64> = beta.iter().zip(&step).map(|(b, s)| b + s).collect();

    let mut halvings = 0u32;
    let mut iterations = 0usize;
    let mut converged = false;
    let mut last: Option<Evaluation> = None;
    if max_iterations == 0 {
        // The model at the starting coefficients.
        last = Some(start);
        trial.clone_from(&beta);
    }
    for count in 1..=max_iterations {
        iterations = count;
        let evaluation = model.evaluate(&trial);
        // Counting-process data also treat a change of the rank of the
        // information as a failed step.
        let rank_changed = stepping == Stepping::Counting
            && evaluation.as_ref().is_some_and(|e| {
                let mut m = e.information.clone();
                factorise(&mut m, p) != Some(initial_rank)
            });
        let halving = halvings > 0 && stepping != Stepping::RightCensored;
        if let Some(e) = &evaluation
            && !halving
            && !rank_changed
            && (1.0 - accepted_loglik / e.loglik).abs() <= tolerance
        {
            converged = true;
            last = evaluation;
            break;
        }
        let better = !rank_changed && matches!(&evaluation, Some(e) if e.loglik >= accepted_loglik);
        if count == max_iterations {
            // Out of iterations.
            let keep_trial = match (&evaluation, stepping) {
                (None, _) => false,
                (Some(_), Stepping::AgExact) => true,
                (Some(_), Stepping::ExactRight) => max_iterations == 1,
                (Some(e), Stepping::Counting) => {
                    max_iterations == 1
                        || (e.loglik - accepted_loglik) / accepted_loglik.abs() >= -tolerance
                }
                (Some(_), Stepping::RightCensored) => better,
            };
            if keep_trial || stepping == Stepping::AgExact {
                last = evaluation;
            } else {
                trial.clone_from(&beta);
                last = model.evaluate(&beta);
            }
            break;
        }
        if let (true, Some(e)) = (better, evaluation) {
            halvings = 0;
            accepted_loglik = e.loglik;
            beta.clone_from(&trial);
            matrix = e.information;
            if factorise(&mut matrix, p).is_none() {
                let mut fit = undefined()?;
                fit.iterations = count;
                return Ok(fit);
            }
            step = e.score;
            ldl::solve(&matrix, p, &mut step);
            for (t, s) in trial.iter_mut().zip(&step) {
                *t += s;
            }
        } else {
            // Step halving. Each halving in a row takes the trial point a
            // larger share of the way back to the last accepted point, as
            // `coxph` does, except for the exact-ties routines, which go half
            // way back each time.
            halvings += 1;
            let h = if matches!(stepping, Stepping::AgExact | Stepping::ExactRight) {
                1.0
            } else {
                f64::from(halvings)
            };
            for (t, b) in trial.iter_mut().zip(&beta) {
                *t = (*t + h * b) / (h + 1.0);
            }
        }
    }
    let Some(last) = last else {
        let mut fit = undefined()?;
        fit.iterations = iterations;
        return Ok(fit);
    };

    let mut final_matrix = last.information.clone();
    let Some(rank) = factorise(&mut final_matrix, p) else {
        let mut fit = undefined()?;
        fit.iterations = iterations;
        return Ok(fit);
    };
    if rank == 0 {
        let mut fit = undefined()?;
        fit.iterations = iterations;
        return Ok(fit);
    }
    let aliased = |a: usize| final_matrix[a * p + a] == 0.0;

    // The coefficient of a column whose Newton step is still large when the
    // likelihood has stopped changing is not finite.
    let mut newton = last.score.clone();
    ldl::solve(&final_matrix, p, &mut newton);
    let monotone_columns: Vec<usize> = if converged && ties == CoxTies::Exact {
        // The rule of `coxexact.fit` and `agexact.fit`, with `toler.inf` its
        // default `sqrt(eps)`, and no check for `iter.max` of 1 or less.
        (0..p)
            .filter(|&a| {
                let step = newton[a].abs();
                max_iterations > 1
                    && !aliased(a)
                    && step > tolerance
                    && step > tolerance.sqrt() * trial[a].abs()
            })
            .collect()
    } else if converged {
        (0..p)
            .filter(|&a| !aliased(a) && newton[a].abs() > tolerance + tolerance.sqrt())
            .collect()
    } else {
        Vec::new()
    };
    // A diverging column has no estimate. The other columns keep theirs: as
    // the diverging coefficient grows, their maximiser and the inverse of the
    // information converge, and `coxph` reports the values at the stop.
    let monotone = !monotone_columns.is_empty();
    let blank = |a: usize| aliased(a) || monotone_columns.contains(&a);

    let variance = ldl::inverse(&final_matrix, p);
    let coefficients: Vec<Option<f64>> = (0..p)
        .map(|a| (!blank(a)).then(|| trial[a] * factor[a]))
        .collect();
    let standard_errors: Vec<Option<f64>> = (0..p)
        .map(|a| (!blank(a)).then(|| variance[a * p + a].sqrt() * factor[a]))
        .collect();
    let covariance = covariance::from_options(p, on_input_scale(&variance, factor, &blank))?;

    let robust = cluster_meat(model, p, clusters, &trial).map(|meat| {
        let sandwich = sandwich(&variance, &meat, p);
        (
            (0..p)
                .map(|a| (!blank(a)).then(|| sandwich[a * p + a].sqrt() * factor[a]))
                .collect::<Vec<_>>(),
            on_input_scale(&sandwich, factor, &blank),
            sandwich,
        )
    });

    // The Wald statistics are those of the distance from the starting
    // coefficients, on the scaled covariates, over the columns that are not
    // aliased. The model-based statistic is `d' I d` since `V` is the inverse
    // of `I` on those columns.
    let distance: Vec<f64> = (0..p)
        .map(|a| if aliased(a) { 0.0 } else { trial[a] - beta0[a] })
        .collect();
    let mut wald = 0.0f64;
    for a in 0..p {
        for b in 0..p {
            if !aliased(a) && !aliased(b) {
                wald += distance[a] * last.information[a * p + b] * distance[b];
            }
        }
    }
    let robust_wald = robust.as_ref().and_then(|(_, _, sandwich)| {
        let (statistic, df) = quadratic_form(sandwich, p, &distance)?;
        chi_square(statistic, df, rank)
    });
    let tests = if monotone {
        CoxTests {
            score: score_test,
            robust_score: robust_score_test,
            ..CoxTests::default()
        }
    } else {
        CoxTests {
            wald: chi_square(wald, rank, rank),
            robust_wald,
            score: score_test,
            robust_score: robust_score_test,
            likelihood_ratio: chi_square(2.0 * (last.loglik - initial_loglik), rank, rank),
        }
    };

    let (robust_standard_errors, robust_covariance) = match (with_clusters, robust) {
        (true, None) => (Some(vec![None; p]), Some(covariance::undefined(p)?)),
        (_, Some((se, values, _))) => (Some(se), Some(covariance::from_options(p, values)?)),
        (false, None) => (None, None),
    };

    Ok(CoxModelFit {
        coefficients,
        se: standard_errors,
        covariance,
        robust_se: robust_standard_errors,
        robust_covariance,
        log_partial_likelihood: (!monotone).then_some(last.loglik),
        null_log_partial_likelihood: null_loglik,
        tests,
        n_events,
        n_rows,
        n_used: n_rows,
        rank,
        iterations,
        converged: converged && !monotone,
        monotone_columns,
        names: None,
        record: Record::unrecorded(),
        diagnostics: Diagnostics::default(),
        level: Level::P95,
        groups: None,
        coding: None,
        offset_column: None,
        horizon: None,
        baseline: Baseline::None,
    })
}

/// $V M V^\top$ for the symmetric $p$ by $p$ matrices `variance` and `meat`, as a
/// row-major vector.
fn sandwich(variance: &[f64], meat: &Mat<f64>, p: usize) -> Vec<f64> {
    let inverse = Mat::from_fn(p, p, |a, b| variance[a * p + b]);
    let v = sandwich_with_inverse(inverse.as_ref(), meat.as_ref());
    (0..p * p).map(|k| v[(k / p, k % p)]).collect()
}

/// A covariance matrix of the scaled coefficients on the scale of the columns
/// given, `None` in the rows and columns of an aliased column.
fn on_input_scale(
    scaled: &[f64],
    factor: &[f64],
    aliased: &impl Fn(usize) -> bool,
) -> Vec<Option<f64>> {
    let p = factor.len();
    (0..p * p)
        .map(|k| {
            let (a, b) = (k / p, k % p);
            (!aliased(a) && !aliased(b)).then(|| scaled[k] * (factor[a] * factor[b]))
        })
        .collect()
}

fn score_residuals_checked(
    data: &Input<'_>,
    coefficients: &[Option<f64>],
) -> Result<Vec<Option<Vec<f64>>>> {
    let (rows, p) = (data.x.nrows(), data.x.ncols());
    if coefficients.len() != p {
        return Err(Error::mismatch(format!(
            "coefficients: {} values for {p} columns",
            coefficients.len()
        )));
    }
    if coefficients.iter().flatten().any(|c| !c.is_finite()) {
        return Err(Error::value("coefficients: a value is not finite"));
    }
    let mut columns: Vec<Option<Vec<f64>>> = coefficients
        .iter()
        .map(|c| c.map(|_| vec![0.0f64; rows]))
        .collect();
    let kept = data.kept();
    if kept.is_empty() {
        return Ok(columns);
    }
    let Prepared { model, factor } = prepare(data, &kept);
    // A column without variation has a scaled column of zeros and a residual
    // of zero whatever its coefficient.
    let beta: Vec<f64> = coefficients
        .iter()
        .zip(&factor)
        .map(|(c, &f)| if f == 0.0 { 0.0 } else { c.unwrap_or(0.0) / f })
        .collect();
    model
        .score_rows(&beta, |stratum, j, residual| {
            let row = stratum.row[j] as usize;
            for (a, column) in columns.iter_mut().enumerate() {
                if let Some(column) = column {
                    column[row] = if factor[a] == 0.0 {
                        0.0
                    } else {
                        residual[a] / factor[a]
                    };
                }
            }
        })
        .ok_or_else(|| {
            Error::value(
                "coefficients: a risk score or a denominator of the partial likelihood \
                 is not finite and positive at these values",
            )
        })?;
    Ok(columns)
}

#[cfg(test)]
mod tests {
    use epistat_core::Covariance;
    use epistat_linalg::Mat;

    use super::{Cox, fit, score_residuals};
    use crate::cox::CoxTies;
    use crate::surv::SurvBuf;
    use crate::timefix::TimeFix;

    const STOP: [f64; 8] = [1., 2., 2., 3., 4., 5., 6., 7.];
    const EVENT: [i32; 8] = [1, 1, 1, 0, 1, 1, 0, 1];

    fn options(ties: CoxTies) -> Cox {
        Cox::engine().ties(ties).timefix(TimeFix::Exact)
    }

    fn buf(status: &[i32], weight: &[f64], cluster: Option<&[u32]>) -> SurvBuf {
        let mut builder = SurvBuf::builder(STOP.to_vec(), status.to_vec()).weight(weight.to_vec());
        if let Some(cluster) = cluster {
            builder = builder.cluster(cluster.to_vec());
        }
        builder.build().unwrap()
    }

    fn design(x: &Mat<f64>, cluster: Option<&[u32]>) -> super::Result<super::CoxModelFit> {
        let data = buf(&EVENT, &[1.0; 8], cluster);
        fit(&data.as_data(), x.as_ref(), &options(CoxTies::Efron))
    }

    fn column(values: [f64; 8]) -> Mat<f64> {
        Mat::from_fn(8, 1, |i, _| values[i])
    }

    #[test]
    fn one_cluster_has_no_robust_standard_error() {
        let x = column([0.5, 1.5, -1.0, 0.2, 2.0, -0.7, 1.1, 0.3]);
        let fit = design(&x, Some(&[0; 8])).unwrap();
        assert!(fit.converged && fit.coefficients[0].is_some());
        assert_eq!(fit.robust_se, Some(vec![None]));
    }

    #[test]
    fn a_column_without_variation_is_aliased() {
        let x = Mat::from_fn(8, 2, |i, j| {
            if j == 0 {
                [0.5, 1.5, -1.0, 0.2, 2.0, -0.7, 1.1, 0.3][i]
            } else {
                0.1
            }
        });
        let fit = design(&x, None).unwrap();
        assert_eq!(fit.rank, 1);
        assert!(fit.coefficients[0].is_some() && fit.coefficients[1].is_none());
        assert!(fit.se[1].is_none());
    }

    #[test]
    fn no_events_gives_no_estimate() {
        let x = column([0.5, 1.5, -1.0, 0.2, 2.0, -0.7, 1.1, 0.3]);
        let data = buf(&[0; 8], &[1.0; 8], None);
        let fit = fit(&data.as_data(), x.as_ref(), &options(CoxTies::Breslow)).unwrap();
        assert_eq!(fit.coefficients, vec![None]);
        assert!(!fit.converged && fit.iterations == 0);
    }

    #[test]
    fn invalid_input_is_an_error() {
        let x = column([0.5, 1.5, -1.0, 0.2, 2.0, -0.7, 1.1, f64::NAN]);
        assert!(
            design(&x, None)
                .unwrap_err()
                .to_string()
                .starts_with("x is not finite at row 7")
        );
        let x = column([0.5, 1.5, -1.0, 0.2, 2.0, -0.7, 1.1, 0.3]);
        let mut weight = [1.0; 8];
        weight[3] = -1.0;
        let error = SurvBuf::builder(STOP.to_vec(), EVENT.to_vec())
            .weight(weight.to_vec())
            .build()
            .unwrap_err();
        assert!(error.to_string().starts_with("weight:"), "{error}");
        let error = SurvBuf::builder(STOP.to_vec(), EVENT.to_vec())
            .start(vec![0., 0., 2., 0., 0., 0., 0., 0.])
            .build()
            .unwrap_err();
        assert!(error.to_string().starts_with("start:"), "{error}");
        let short = Mat::from_fn(7, 1, |i, _| x[(i, 0)]);
        assert!(design(&short, None).is_err());
    }

    #[test]
    fn a_design_without_columns_is_the_null_model() {
        let none = Mat::<f64>::zeros(8, 0);
        let fit = design(&none, None).unwrap();
        assert!(fit.coefficients.is_empty() && fit.rank == 0);
        assert_eq!(fit.log_partial_likelihood, fit.null_log_partial_likelihood);
    }

    #[test]
    fn covariance_matrices_are_symmetric_and_hold_the_standard_errors() {
        let x = Mat::from_fn(8, 3, |i, j| match j {
            0 => [0.5, 1.5, -1.0, 0.2, 2.0, -0.7, 1.1, 0.3][i],
            1 => [1.0, 0.0, 2.0, 1.0, 0.0, 3.0, 1.0, 0.5][i],
            _ => 0.1,
        });
        let fit = design(&x, Some(&[0, 0, 1, 1, 2, 2, 3, 3])).unwrap();
        let robust = fit.robust_covariance.as_ref().unwrap();
        let robust_se = fit.robust_se.as_ref().unwrap();
        for a in 0..3 {
            for b in 0..3 {
                assert_eq!(fit.covariance.get(a, b), fit.covariance.get(b, a));
                assert_eq!(robust.get(a, b), robust.get(b, a));
                assert_eq!(
                    fit.covariance.get(a, b).is_none(),
                    a == 2 || b == 2,
                    "the constant column is aliased"
                );
            }
            if let (Some(variance), Some(se)) = (fit.covariance.get(a, a), fit.se[a]) {
                assert!((variance.sqrt() - se).abs() <= 4.0 * f64::EPSILON * se);
            }
            if let (Some(variance), Some(se)) = (robust.get(a, a), robust_se[a]) {
                assert!((variance.sqrt() - se).abs() <= 4.0 * f64::EPSILON * se);
            }
        }
    }

    #[test]
    fn one_cluster_has_no_robust_covariance() {
        let x = column([0.5, 1.5, -1.0, 0.2, 2.0, -0.7, 1.1, 0.3]);
        let fit = design(&x, Some(&[0; 8])).unwrap();
        assert_eq!(
            fit.robust_covariance.map(Covariance::into_values),
            Some(vec![None])
        );
        assert!(design(&x, None).unwrap().robust_covariance.is_none());
    }

    fn residuals(
        x: &Mat<f64>,
        weight: &[f64; 8],
        coefficients: &[Option<f64>],
    ) -> super::Result<Vec<Option<Vec<f64>>>> {
        let data = buf(&EVENT, weight, None);
        score_residuals(
            &data.as_data(),
            x.as_ref(),
            coefficients,
            &options(CoxTies::Efron),
        )
    }

    #[test]
    fn score_residuals_add_up_to_the_score() {
        let x = column([0.5, 1.5, -1.0, 0.2, 2.0, -0.7, 1.1, 0.3]);
        let fit = design(&x, None).unwrap();
        // At the estimate the score is zero, and at zero it is the sum of the
        // residuals there, which is the first Newton step times the information.
        let at_estimate = residuals(&x, &[1.0; 8], &fit.coefficients).unwrap();
        let sum: f64 = at_estimate[0].as_ref().unwrap().iter().sum();
        assert!(sum.abs() < 1e-8, "{sum}");
        let at_zero = residuals(&x, &[1.0; 8], &[Some(0.0)]).unwrap();
        let sum: f64 = at_zero[0].as_ref().unwrap().iter().sum();
        assert!(sum.abs() > 0.1);
    }

    #[test]
    fn score_residuals_of_dropped_columns_and_rows() {
        let x = Mat::from_fn(8, 2, |i, j| {
            if j == 0 {
                [0.5, 1.5, -1.0, 0.2, 2.0, -0.7, 1.1, 0.3][i]
            } else {
                0.1
            }
        });
        let fit = design(&x, None).unwrap();
        let mut weight = [1.0; 8];
        weight[4] = 0.0;
        let residuals = residuals(&x, &weight, &fit.coefficients).unwrap();
        assert!(residuals[1].is_none());
        assert_eq!(
            residuals[0].as_ref().unwrap()[4].to_bits(),
            0.0f64.to_bits()
        );
    }

    #[test]
    fn score_residuals_refuse_invalid_coefficients() {
        let x = column([0.5, 1.5, -1.0, 0.2, 2.0, -0.7, 1.1, 0.3]);
        let wrong = residuals(&x, &[1.0; 8], &[Some(0.1), Some(0.2)]).unwrap_err();
        assert_eq!(wrong.to_string(), "coefficients: 2 values for 1 columns");
        let nan = residuals(&x, &[1.0; 8], &[Some(f64::NAN)]).unwrap_err();
        assert_eq!(nan.to_string(), "coefficients: a value is not finite");
        let huge = residuals(&x, &[1.0; 8], &[Some(1e4)]).unwrap_err();
        assert!(huge.to_string().starts_with("coefficients: a risk score"));
        let none = residuals(&x, &[1.0; 8], &[None]).unwrap();
        assert_eq!(none, vec![None]);
    }
}
