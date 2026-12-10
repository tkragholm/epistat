//! Negative binomial regression of type 2 with the shape $\theta$ estimated by
//! maximum likelihood, as `MASS::glm.nb` does.
//!
//! # Model
//!
//! A count $y$ has mean $\mu$ and variance $\mu + \mu^2/\theta$, a Poisson
//! with a gamma-distributed multiplicative heterogeneity, and
//! $g(\mu) = x^\top \beta + o$ for a link $g$ (log or identity) and an offset
//! $o$. The estimands are $\beta$, log rate ratios under the log link, and
//! $\theta$. With prior weight $w$, treated as a frequency, the log likelihood
//! is
//!
//! $$
//! \ell = \sum_i w_i \big(\log\Gamma(\theta + y_i) - \log\Gamma(\theta) - \log\Gamma(y_i + 1) +
//! \theta \log \theta + y_i \log \mu_i - (\theta + y_i) \log(\theta + \mu_i)\big)
//! $$
//!
//! and its derivative with respect to $\theta$ and the information in
//! $\theta$, $i = -\mathrm{d}s / \mathrm{d}\theta$, are, per row,
//!
//! $$
//! \begin{aligned}
//! s &= w \Big(\psi(\theta + y) - \psi(\theta) + \log \theta + 1 - \log(\theta + \mu) - \frac{y + \theta}{\mu + \theta}\Big), \cr
//! i &= w \Big(\psi^{\prime}(\theta) - \psi^{\prime}(\theta + y) - \frac{1}{\theta} + \frac{2}{\mu + \theta} - \frac{y + \theta}{(\mu + \theta)^2}\Big).
//! \end{aligned}
//! $$
//!
//! For a given $\theta$ the family is an exponential family with variance
//! $\mu + \mu^2/\theta$, so [`Glm`] fits $\beta$ by the iteratively reweighted
//! least squares of R's `glm.fit`. For the log link the expected information
//! is block diagonal in $(\beta, \theta)$, so the covariance of $\hat\beta$
//! given $\theta$ is the one to report, and the uncertainty in $\theta$ costs
//! nothing asymptotically \[1, 2\]. That covariance is
//! $(X^\top W X)^{-1}$ of the last fit of $\beta$, with the dispersion fixed at
//! 1, as `summary.negbin` reports it, or the sandwich when one is asked for.
//! The standard error of $\hat\theta$ is $i^{-1/2}$, with $i$ the
//! information in $\theta$ summed over the rows, as `theta.ml` returns it.
//!
//! # Algorithm
//!
//! Both rules start from the Poisson fit and alternate: fit $\beta$ at
//! $\theta$, then update $\theta$ at the new means, until the change is below
//! the tolerance.
//!
//! [`ThetaRule::RParity`] is `glm.nb`. $\theta$ is updated by `theta.ml`:
//! Newton's method on the score from
//! $\theta_0 = n / \sum_i w_i (y_i/\mu_i - 1)^2$, with $n = \sum_i w_i$, at
//! most `limit - 1` steps and until a step is below
//! $\epsilon^{1/4} \approx 1.2 \times 10^{-4}$, with $\epsilon$ the machine
//! epsilon. Each alternation fits $\beta$ at the old $\theta$ from the old
//! means, updates $\theta$ at the old means, and takes the new means from the
//! fit. The outer loop stops when
//!
//! $$
//! \frac{\lvert \ell_{\text{old}} - \ell \rvert}{d_1} + \lvert \theta_{\text{old}} - \theta \rvert \le \text{tolerance},
//! \qquad d_1 = \sqrt{2 \max(1, \text{df})},
//! $$
//!
//! with df the residual degrees of freedom of the first fit, after at most
//! `max_iterations` alternations. The $\theta$ that results is exact only to
//! the tolerance of `theta.ml`, about $10^{-5}$ relative, because the
//! likelihood is flat in $\theta$. The reported fit is the last one,
//! conditional on the $\theta$ before the final update, as `summary.negbin`
//! reports it.
//!
//! [`ThetaRule::Tight`] solves the score for $\theta$ at fixed means to a
//! relative step of $10^{-12}$, by Newton's method kept inside a bracket (a
//! bisection on the log scale where the step leaves it), and stops the
//! alternation when $\lvert \Delta\theta \rvert / \theta$ and
//! $\lvert \Delta\ell \rvert / (\lvert \ell \rvert + 0.1)$ are both at most
//! $\max(\text{tolerance}, 10^{-10})$. This is the maximum likelihood
//! estimate. The floor of $10^{-10}$ is the accuracy to which $\theta$ can be
//! located from a score that is a sum of terms rounded to $10^{-16}$, so a
//! smaller tolerance cannot be met.
//!
//! # The identity link
//!
//! The identity link needs positive means at every iterate, and the
//! likelihood is not defined outside that region. Where the data keep the mean
//! well above 0, the default start (the Poisson fit of `y + 0.1`) works and
//! `MASS::glm.nb(link = identity)` agrees with this crate. With an offset the
//! first Poisson fit can leave the region, in R ("no valid set of coefficients
//! has been found") and here ([`Error::NoValidStart`]), and starting
//! coefficients in the [`GlmData`], as `glm.nb`'s `start`, avoid it.
//!
//! # Large $\theta$ and the Poisson limit
//!
//! The terms $\psi(\theta + y) - \psi(\theta)$ and
//! $\log\Gamma(\theta + y) - \log\Gamma(\theta)$ are differences of nearly
//! equal numbers for large $\theta$. For integer $y$ up to 50 they are
//! computed as $\sum_{j \lt y} 1/(\theta + j)$ and
//! $\sum_{j \lt y} \log(\theta + j)$, and the terms
//! $\log \theta - \log(\theta + \mu)$ as $-\operatorname{log1p}(\mu/\theta)$,
//! which keeps the relative error of the score at about $\theta \epsilon$.
//! The score, the information and the log likelihood are sums over fixed
//! blocks of 4,096 rows, formed in parallel and added in block order, with
//! `ln1p` and `ln` from `epistat_kernels::math` over each block. When the
//! likelihood increases in $\theta$ up to $10^7$, the data are not
//! overdispersed, the estimate is not finite, and the fit is the Poisson fit
//! with [`NegBinFit::poisson_limit`] true and no $\theta$, where R warns of an
//! "iteration limit reached" or an estimate "truncated at zero".
//!
//! # Likelihood ratio against the Poisson
//!
//! The Poisson is the boundary $1/\theta = 0$, so the likelihood ratio
//! statistic $2 (\ell_{\text{NB}} - \ell_{\text{Poisson}})$ has asymptotically
//! a 50:50 mixture of a point mass at 0 and a $\chi^2$ with 1 degree of
//! freedom \[3\], and the p-value is half the $\chi^2$ tail. R does not report
//! it.
//!
//! # References
//!
//! 1. Lawless JF. Negative binomial and mixed Poisson regression. Can J Stat.
//!    1987;15(3):209-25.
//! 2. Venables WN, Ripley BD. Modern Applied Statistics with S. 4th ed. New
//!    York: Springer; 2002. Section 7.4. The `MASS` functions `glm.nb` and
//!    `theta.ml`.
//! 3. Cameron AC, Trivedi PK. Regression Analysis of Count Data. 2nd ed.
//!    Cambridge: Cambridge University Press; 2013. Section 3.4.

use std::ops::Range;

use epistat_kernels::math;
use epistat_stats::dist::chi_square::sf as chi_square_sf;
use epistat_stats::dist::gamma::{digamma, ln_gamma, trigamma};
use rayon::prelude::*;

use epistat_core::Missing;
use epistat_core::covariance::Vcov;
use epistat_core::{CodeOrder, Estimator, FitError, FitPolicy, InputError, Level, Table, Weights};
use epistat_linalg::design::{Intercept, Terms};

use crate::bind::{self, Roles, Settle, settle};
use crate::{Error, Family, Glm, GlmData, GlmFit, Link, SandwichType};

settle!(NegBinFit);

/// How $\theta$ is located.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum ThetaRule {
    /// The loops and stopping rules of `MASS::glm.nb` and `MASS::theta.ml`.
    RParity,
    /// The maximum likelihood estimate, to a relative $10^{-10}$.
    Tight,
}

epistat_core::spec! {
    /// A negative binomial regression of type 2, as `MASS::glm.nb`: the
    /// count outcome, weights, offset and clusters by name, the terms, and
    /// the controls of the fit.
    #[derive(Clone, Debug, PartialEq)]
    pub struct NegBin {
        optional {
            /// The link: [`Link::Log`] or [`Link::Identity`].
            link / get_link: Link = Link::Log, r "link";
            /// The covariates, built into the design.
            terms / get_terms: Terms as into = Terms::new(), r "formula";
            /// Whether the design has a column of ones.
            intercept / get_intercept: Intercept = Intercept::Included, r "formula";
            /// R's `epsilon`, for the fits of $\beta$ and, under
            /// [`ThetaRule::RParity`], the alternation.
            tolerance / get_tolerance: f64 = 1e-8, r "epsilon";
            /// R's `maxit`: iterations of each fit of $\beta$, steps of
            /// `theta.ml` and alternations.
            max_iterations / get_max_iterations: usize = 25, r "maxit";
            /// How $\theta$ is located.
            theta_rule / get_theta_rule: ThetaRule = ThetaRule::Tight, r _;
            /// What the fit accepts of a result it flags: non-convergence,
            /// and under the log link separation (a group of rows without
            /// events, whose coefficient goes to $-\infty$), are refused
            /// unless accepted here.
            policy / get_policy: FitPolicy = FitPolicy::strict(), r _;
            /// The level of every interval the fit reports.
            level / get_level: Level = Level::P95, r "level";
            /// What a null in a column a role or term reads does: refused by
            /// default, or with [`Missing::DropRows`] its row left out and
            /// counted in the fit's diagnostics.
            missing / get_missing: Missing = Missing::Error, r "na.action";
            /// The small-sample form of the sandwich, under [`Vcov::Robust`]
            /// and [`Vcov::Cluster`].
            sandwich / get_sandwich: SandwichType = SandwichType::ClusterCount, r "type";
            /// The order in which the cluster role numbers its labels.
            cluster_order / get_cluster_order: CodeOrder = CodeOrder::Natural, r _;
        }
        maybe {
            /// A starting $\theta$, so that the first fit is negative binomial
            /// instead of Poisson.
            init_theta / get_init_theta: f64, r "init.theta";
            /// The column of the counts.
            outcome / get_outcome: String as into, r "formula";
            /// The column of the prior weights.
            weights / get_weights: Weights as into, r "weights";
            /// The column added to the linear predictor.
            offset / get_offset: String as into, r "offset";
            /// The column of each row's exposure, such as its person-years,
            /// whose log is the offset: Stata's `exposure()`, R's
            /// `offset(log(exposure))`. Refused beside an
            /// [`offset`](Self::offset).
            exposure / get_exposure: String as into, r "offset";
            /// The column of the clusters of the robust covariance, which
            /// then is the default of the fit's table.
            cluster / get_cluster: String as into, r "cluster";
            /// The covariance the fit's table reports: unset, it is
            /// [`Vcov::Cluster`] with a cluster role and
            /// [`Vcov::ModelBased`] otherwise.
            vcov / get_vcov: Vcov, r "vcov";
        }
    }
}

impl Default for NegBin {
    fn default() -> Self {
        Self::new()
    }
}

impl NegBin {
    /// The roles of the specification.
    fn roles(&self) -> Roles<'_> {
        Roles {
            outcome: self.outcome.as_deref(),
            weights: self.weights.as_ref(),
            offset: self.offset.as_deref(),
            exposure: self.exposure.as_deref(),
            cluster: self.cluster.as_deref(),
            cluster_order: self.cluster_order,
            terms: &self.terms,
            intercept: self.intercept,
        }
    }

    /// Fits the model to `data`, the counts, weights, offset and clusters
    /// read from the columns the specification names and the design built
    /// from its terms. A cluster role adds the sandwich covariance of the
    /// coefficients given $\theta$, as `sandwich::vcovCL` on a `glm.nb`,
    /// and makes it the default of the fit's table.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] with the fit when it did not converge or the
    /// counts are separated and the policy does not accept it;
    /// [`FitError::Failed`] with the errors of
    /// reading the roles and building the design, as in
    /// [`Glm::fit`], and of [`fit_data`](Self::fit_data).
    pub fn fit(&self, data: &Table<'_>) -> Result<NegBinFit, FitError<NegBinFit, Error>> {
        self.fit_counted(data, None)
    }

    fn fit_counted(
        &self,
        data: &Table<'_>,
        counts: Option<&[u32]>,
    ) -> Result<NegBinFit, FitError<NegBinFit, Error>> {
        let roles = self.roles();
        let kept = bind::Kept::rows(data, &roles.columns(), self.missing, counts)?;
        let bound = bind::bind(&roles, kept.table(data), kept.counts(counts))?;
        let names = bound.names();
        let view = bind::view(&bound, &names, None)?;
        bind::finish(self.fit_data(&view), |mut fit| {
            kept.record(&mut fit.diagnostics);
            let vcov = self.vcov.unwrap_or(if bound.clusters.is_some() {
                Vcov::Cluster
            } else {
                Vcov::ModelBased
            });
            let clusters = match vcov {
                Vcov::Cluster => Some(
                    bound
                        .clusters
                        .as_ref()
                        .ok_or(InputError::RoleNotSet { role: "cluster" })?,
                ),
                _ => None,
            };
            if vcov != Vcov::ModelBased {
                fit.glm.robust = Some(crate::robust::sandwich_of_finite(
                    self.link,
                    &fit.glm,
                    view.x(),
                    view.y(),
                    clusters,
                    self.sandwich,
                )?);
            }
            fit.glm.coding = Some(bound.design.coding().clone());
            Ok(fit)
        })
    }
}

impl Estimator for NegBin {
    type Fit = NegBinFit;
    type Error = Error;

    fn fit(&self, data: &Table<'_>) -> Result<NegBinFit, FitError<NegBinFit, Error>> {
        Self::fit(self, data)
    }

    fn fit_resampled(
        &self,
        data: &Table<'_>,
        counts: &[u32],
    ) -> Result<NegBinFit, FitError<NegBinFit, Error>> {
        self.fit_counted(data, Some(counts))
    }
}

/// A fitted negative binomial model.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct NegBinFit {
    /// The fit of the coefficients, with the dispersion fixed at 1 and the
    /// covariance given $\theta$. When there is no $\theta$ it is the Poisson fit.
    pub(crate) glm: GlmFit,
    /// The shape $\theta$, `None` when the likelihood is largest at infinity.
    pub(crate) theta: Option<f64>,
    /// The standard error of $\theta$ from the information at the estimate.
    pub(crate) theta_se: Option<f64>,
    /// The log likelihood at the estimate, the Poisson one when there is no $\theta$.
    pub(crate) log_likelihood: f64,
    /// The number of alternations between $\beta$ and $\theta$.
    pub(crate) alternations: usize,
    /// Whether the alternation, the fits of $\beta$ and the location of $\theta$ all
    /// converged.
    pub(crate) converged: bool,
    /// Whether the data show no overdispersion, so that the Poisson model is
    /// the maximum.
    pub(crate) poisson_limit: bool,
    /// The likelihood ratio statistic against the Poisson and its p-value,
    /// half the chi-square tail. `None` without a Poisson fit to compare with
    /// or when there is no $\theta$.
    pub(crate) lr_vs_poisson: Option<(f64, f64)>,
    /// How the fit was reached and what it accepts.
    pub(crate) diagnostics: epistat_core::Diagnostics,
    pub(crate) level: Level,
}

impl NegBinFit {
    /// The fit of the coefficients, with the dispersion fixed at 1 and the
    /// covariance given $\theta$. When there is no $\theta$ it is the Poisson fit.
    #[must_use]
    pub const fn glm(&self) -> &GlmFit {
        &self.glm
    }

    /// The shape $\theta$, `None` when the likelihood is largest at infinity.
    #[must_use]
    pub const fn theta(&self) -> Option<f64> {
        self.theta
    }

    /// The standard error of $\theta$ from the information at the estimate.
    #[must_use]
    pub const fn theta_se(&self) -> Option<f64> {
        self.theta_se
    }

    /// The log likelihood at the estimate, the Poisson one when there is no $\theta$.
    #[must_use]
    pub const fn log_likelihood(&self) -> f64 {
        self.log_likelihood
    }

    /// The number of alternations between $\beta$ and $\theta$.
    #[must_use]
    pub const fn alternations(&self) -> usize {
        self.alternations
    }

    /// Whether the alternation, the fits of $\beta$ and the location of $\theta$ all
    /// converged.
    #[must_use]
    pub const fn converged(&self) -> bool {
        self.converged
    }

    /// Whether the data show no overdispersion, so that the Poisson model is
    /// the maximum.
    #[must_use]
    pub const fn poisson_limit(&self) -> bool {
        self.poisson_limit
    }

    /// The likelihood ratio statistic against the Poisson and its p-value,
    /// half the chi-square tail. `None` without a Poisson fit to compare with
    /// or when there is no $\theta$.
    #[must_use]
    pub const fn lr_vs_poisson(&self) -> Option<(f64, f64)> {
        self.lr_vs_poisson
    }
}

const THETA_MAX: f64 = 1e7;
const THETA_MIN: f64 = 1e-10;
const INTEGER_LIMIT: f64 = 50.0;

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "y is a non-negative whole number no larger than 50 where it is cast"
)]
fn small_integer(y: f64) -> Option<usize> {
    ((0.0..=INTEGER_LIMIT).contains(&y) && y.fract() == 0.0).then_some(y as usize)
}

/// $\psi(\theta + y) - \psi(\theta)$.
pub(crate) fn psi_difference(theta: f64, y: f64) -> f64 {
    match small_integer(y) {
        Some(count) => (0..count).map(|j| 1.0 / (theta + j as f64)).sum(),
        None => digamma(theta + y) - digamma(theta),
    }
}

/// $\psi^{\prime}(\theta) - \psi^{\prime}(\theta + y)$.
pub(crate) fn trigamma_difference(theta: f64, y: f64) -> f64 {
    match small_integer(y) {
        Some(count) => (0..count)
            .map(|j| {
                let t = theta + j as f64;
                1.0 / (t * t)
            })
            .sum(),
        None => trigamma(theta) - trigamma(theta + y),
    }
}

/// $\log\Gamma(\theta + y) - \log\Gamma(\theta)$.
pub(crate) fn ln_gamma_difference(theta: f64, y: f64) -> f64 {
    match small_integer(y) {
        Some(count) => (0..count).map(|j| math::ln(theta + j as f64)).sum(),
        None => ln_gamma(theta + y) - ln_gamma(theta),
    }
}

/// The rows of one block of the sums over rows.
const BLOCK: usize = 4096;

/// The sums of `f` over fixed blocks of [`BLOCK`] rows, each block's sums
/// formed in parallel and the block totals added in block order, so the
/// result does not depend on the number of threads.
fn block_sums<const K: usize>(n: usize, f: impl Fn(Range<usize>) -> [f64; K] + Sync) -> [f64; K] {
    let blocks: Vec<[f64; K]> = (0..n.div_ceil(BLOCK))
        .into_par_iter()
        .map(|b| f(b * BLOCK..((b + 1) * BLOCK).min(n)))
        .collect();
    blocks.into_iter().fold([0.0; K], |mut total, block| {
        for (t, b) in total.iter_mut().zip(block) {
            *t += b;
        }
        total
    })
}

/// $\log(1 + \mu_i/\theta)$ for the rows of a block.
fn ln_1p_ratios(theta: f64, mu: &[f64]) -> Vec<f64> {
    let mut ratios: Vec<f64> = mu.iter().map(|m| m / theta).collect();
    epistat_kernels::math::ln_1p_in_place(&mut ratios);
    ratios
}

/// The negative binomial log likelihood with prior weights.
fn log_likelihood(theta: f64, y: &[f64], mu: &[f64], w: &[f64]) -> f64 {
    let [total] = block_sums(y.len(), |rows| {
        let (y, mu, w) = (&y[rows.clone()], &mu[rows.clone()], &w[rows]);
        let ln_1p = ln_1p_ratios(theta, mu);
        let mut ln_share: Vec<f64> = mu.iter().map(|m| m / (theta + m)).collect();
        epistat_kernels::math::ln_in_place(&mut ln_share);
        let mut total = 0.0;
        for i in 0..y.len() {
            if w[i] == 0.0 {
                continue;
            }
            let yi = y[i];
            let mut term = ln_gamma_difference(theta, yi) - ln_gamma(yi + 1.0) - theta * ln_1p[i];
            if yi != 0.0 {
                term += yi * ln_share[i];
            }
            total += w[i] * term;
        }
        [total]
    });
    total
}

/// The Poisson log likelihood with prior weights.
fn poisson_log_likelihood(y: &[f64], mu: &[f64], w: &[f64]) -> f64 {
    let mut total = 0.0;
    for i in 0..y.len() {
        if w[i] == 0.0 {
            continue;
        }
        let mut term = -mu[i] - ln_gamma(y[i] + 1.0);
        if y[i] != 0.0 {
            term += y[i] * math::ln(mu[i]);
        }
        total += w[i] * term;
    }
    total
}

/// The score and the information in $\theta$ at fixed means.
fn score_and_information(theta: f64, y: &[f64], mu: &[f64], w: &[f64]) -> (f64, f64) {
    let [score, information] = block_sums(y.len(), |rows| {
        let (y, mu, w) = (&y[rows.clone()], &mu[rows.clone()], &w[rows]);
        let ln_1p = ln_1p_ratios(theta, mu);
        let (mut score, mut information) = (0.0, 0.0);
        for i in 0..y.len() {
            if w[i] == 0.0 {
                continue;
            }
            let (yi, mi) = (y[i], mu[i]);
            let total = theta + mi;
            score += w[i] * (psi_difference(theta, yi) - ln_1p[i] + (mi - yi) / total);
            information += w[i]
                * (trigamma_difference(theta, yi) - mi / (theta * total)
                    + (mi - yi) / (total * total));
        }
        [score, information]
    });
    (score, information)
}

/// The moment start of `theta.ml`: $n / \sum_i w_i (y_i/\mu_i - 1)^2$.
fn moment_start(y: &[f64], mu: &[f64], w: &[f64], n: f64) -> f64 {
    let sum: f64 = (0..y.len())
        .map(|i| w[i] * (y[i] / mu[i] - 1.0) * (y[i] / mu[i] - 1.0))
        .sum();
    n / sum
}

/// What `MASS::theta.ml` returns.
struct ThetaMl {
    theta: f64,
    information: f64,
    limit_reached: bool,
}

/// `MASS::theta.ml`, step by step.
fn theta_ml(y: &[f64], mu: &[f64], w: &[f64], n: f64, limit: usize, eps: f64) -> ThetaMl {
    let mut theta = moment_start(y, mu, w, n);
    let mut iteration = 0;
    let mut delta = 1.0_f64;
    let mut information = f64::NAN;
    loop {
        iteration += 1;
        if !(iteration < limit && delta.abs() > eps) {
            break;
        }
        theta = theta.abs();
        let (score, info) = score_and_information(theta, y, mu, w);
        information = info;
        delta = score / info;
        theta += delta;
    }
    ThetaMl {
        theta,
        information,
        limit_reached: iteration == limit,
    }
}

/// Whether `theta.ml` found no estimate: it truncated at zero or went to
/// infinity, or it ran out of steps and the likelihood has no maximum below
/// the largest $\theta$ searched, where R warns.
fn no_estimate(result: &ThetaMl, y: &[f64], mu: &[f64], w: &[f64]) -> bool {
    if !(result.theta > 0.0 && result.theta.is_finite()) {
        return true;
    }
    result.limit_reached && matches!(theta_tight(y, mu, w, result.theta), Located::Limit)
}

enum Located {
    /// The estimate, the information there and whether the search converged.
    Finite(f64, f64, bool),
    /// The likelihood still increases at the largest $\theta$ searched.
    Limit,
}

/// The root of the score in $\theta$ at fixed means.
fn theta_tight(y: &[f64], mu: &[f64], w: &[f64], start: f64) -> Located {
    let mut theta = if start.is_finite() && start > 0.0 {
        start
    } else {
        1.0
    };
    let (mut low, mut high): (Option<f64>, Option<f64>) = (None, None);
    let mut information = f64::NAN;
    for _ in 0..80 {
        let (score, info) = score_and_information(theta, y, mu, w);
        information = info;
        if score > 0.0 {
            low = Some(theta);
        } else if score < 0.0 {
            high = Some(theta);
        } else {
            return Located::Finite(theta, info, true);
        }
        let newton = theta + score / info;
        let inside = newton.is_finite()
            && info > 0.0
            && newton > low.unwrap_or(0.0)
            && newton < high.unwrap_or(f64::INFINITY);
        let next = if inside {
            newton
        } else {
            match (low, high) {
                (Some(l), Some(h)) => (l * h).sqrt(),
                (Some(l), None) => l * 4.0,
                (None, Some(h)) => h / 4.0,
                (None, None) => theta,
            }
        };
        if next > THETA_MAX {
            return Located::Limit;
        }
        let next = next.max(THETA_MIN);
        let step = (next - theta).abs();
        if step <= 1e-12 * theta {
            let (_, info) = score_and_information(next, y, mu, w);
            return Located::Finite(next, info, true);
        }
        theta = next;
    }
    Located::Finite(theta, information, false)
}

impl NegBin {
    /// Fits the model to the counts, the response of `data`, on the columns
    /// of its design, the engine of [`fit`](Self::fit). The specification's
    /// roles and terms are not read.
    ///
    /// Prior weights enter the likelihood as frequencies, so $\theta$ is estimated
    /// as if each row were repeated. The offset is added to the linear
    /// predictor. Starting coefficients, as the `start` argument of `glm.nb`,
    /// are those of the first fit; the identity link needs them when the
    /// default start, the fit of `y + 0.1`, gives a negative mean, as it can
    /// with an offset.
    ///
    /// Under the log link and a policy that does not accept separation, the
    /// counts are checked for it after the fit, as
    /// [`Glm::fit_data`] checks a Poisson fit, and the columns whose
    /// estimates go to infinity are recorded in the fit's diagnostics.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] with the fit when it did not converge or the
    /// counts are separated and the policy does not accept it.
    /// [`FitError::Failed`] with
    /// [`Error::Unsupported`] for a link other than log or identity,
    /// [`Error::Input`] for a tolerance that is not positive and finite, no
    /// iterations or an `init_theta` that is not finite and positive, and the
    /// errors of [`Glm::fit`], such as [`Error::Response`] for a negative count
    /// and [`Error::NoValidStart`] when the first fit leaves the domain of the
    /// link, and [`Error::Programme`] when the separation check fails.
    pub fn fit_data(&self, data: &GlmData<'_>) -> Result<NegBinFit, FitError<NegBinFit, Error>> {
        if !matches!(self.link, Link::Log | Link::Identity) {
            return Err(Error::Unsupported {
                what: "a negative binomial link other than log or identity",
            }
            .into());
        }
        data.prior_weights_only("frequency or sampling weights for a negative binomial fit")?;
        crate::error::tolerance("tolerance", self.tolerance)?;
        crate::error::iterations("max_iterations", self.max_iterations)?;
        let finish = |fit: NegBinFit| self.finish(fit, data);
        let (y, weights) = (data.y(), data.weights());
        let n = y.len();
        let ones = vec![1.0; n];
        let w = weights.unwrap_or(&ones);
        let n_w: f64 = w.iter().sum();
        let glm = |family: Family| {
            Glm::new(family, self.link)
                .tolerance(self.tolerance)
                .max_iterations(self.max_iterations)
        };
        let start_of = |fit: &GlmFit| -> Vec<f64> {
            fit.coefficients.iter().map(|c| c.unwrap_or(0.0)).collect()
        };

        let first = match self.init_theta {
            None => glm(Family::Poisson).fit_inner(data)?,
            Some(theta) => glm(Family::NegativeBinomial { theta }).fit_inner(data)?,
        };
        let poisson_ll = self
            .init_theta
            .is_none()
            .then(|| poisson_log_likelihood(y, &first.fitted, w));
        let poisson_limit = |first: GlmFit| NegBinFit {
            log_likelihood: poisson_log_likelihood(y, &first.fitted, w),
            glm: first,
            theta: None,
            theta_se: None,
            alternations: 0,
            converged: true,
            poisson_limit: true,
            lr_vs_poisson: None,
            diagnostics: crate::fitted::iterative(true, 0),
            level: self.level,
        };

        let mut mu = first.fitted.clone();
        let mut fit = first.clone();
        let mut converged = first.converged;
        let (theta, information, log_likelihood_value, alternations);
        match self.theta_rule {
            ThetaRule::RParity => {
                let eps = math::pow(f64::EPSILON, 0.25);
                let initial = theta_ml(y, &mu, w, n_w, self.max_iterations, eps);
                if no_estimate(&initial, y, &mu, w) {
                    return finish(poisson_limit(first));
                }
                let (mut th, mut info) = (initial.theta, initial.information);
                converged &= !initial.limit_reached;
                let d1 = (2.0 * (fit.residual_df as f64).max(1.0)).sqrt();
                let mut lm = log_likelihood(th, y, &mu, w);
                let mut lm0 = lm + 2.0 * d1;
                let mut delta = 1.0_f64;
                let mut iteration = 0;
                loop {
                    iteration += 1;
                    if iteration > self.max_iterations
                        || (lm0 - lm).abs() / d1 + delta.abs() <= self.tolerance
                    {
                        break;
                    }
                    let start = start_of(&fit);
                    fit = glm(Family::NegativeBinomial { theta: th })
                        .fit_inner(&data.with_start(Some(&start))?)?;
                    converged &= fit.converged;
                    let previous = th;
                    let update = theta_ml(y, &mu, w, n_w, self.max_iterations, eps);
                    if no_estimate(&update, y, &mu, w) {
                        return finish(poisson_limit(first));
                    }
                    th = update.theta;
                    info = update.information;
                    converged &= !update.limit_reached;
                    mu.clone_from(&fit.fitted);
                    delta = previous - th;
                    lm0 = lm;
                    lm = log_likelihood(th, y, &mu, w);
                }
                converged &= iteration <= self.max_iterations;
                theta = th;
                information = info;
                log_likelihood_value = lm;
                alternations = iteration - 1;
            }
            ThetaRule::Tight => {
                let tight_tolerance = self.tolerance.max(1e-10);
                let start = moment_start(y, &mu, w, n_w);
                let (mut th, mut info) = match theta_tight(y, &mu, w, start) {
                    Located::Limit => return finish(poisson_limit(first)),
                    Located::Finite(th, info, ok) => {
                        converged &= ok;
                        (th, info)
                    }
                };
                let mut ll = log_likelihood(th, y, &mu, w);
                let mut count = 0;
                let mut done = false;
                while count < self.max_iterations {
                    count += 1;
                    let start = start_of(&fit);
                    fit = glm(Family::NegativeBinomial { theta: th })
                        .fit_inner(&data.with_start(Some(&start))?)?;
                    converged &= fit.converged;
                    mu.clone_from(&fit.fitted);
                    let (new_th, new_info) = match theta_tight(y, &mu, w, th) {
                        Located::Limit => return finish(poisson_limit(first)),
                        Located::Finite(t, i, ok) => {
                            converged &= ok;
                            (t, i)
                        }
                    };
                    let new_ll = log_likelihood(new_th, y, &mu, w);
                    let theta_change = (new_th - th).abs() / new_th;
                    let ll_change = (new_ll - ll).abs() / (new_ll.abs() + 0.1);
                    th = new_th;
                    info = new_info;
                    ll = new_ll;
                    if theta_change <= tight_tolerance && ll_change <= tight_tolerance {
                        done = true;
                        break;
                    }
                }
                converged &= done;
                theta = th;
                information = info;
                log_likelihood_value = ll;
                alternations = count;
            }
        }
        let lr_vs_poisson = poisson_ll.map(|p| {
            let statistic = (2.0 * (log_likelihood_value - p)).max(0.0);
            let p_value = if statistic > 0.0 {
                0.5 * chi_square_sf(statistic, 1.0)
            } else {
                1.0
            };
            (statistic, p_value)
        });
        finish(NegBinFit {
            glm: fit,
            theta: Some(theta),
            theta_se: (information > 0.0).then(|| (1.0 / information).sqrt()),
            log_likelihood: log_likelihood_value,
            alternations,
            converged,
            poisson_limit: false,
            lr_vs_poisson,
            diagnostics: crate::fitted::iterative(converged, alternations),
            level: self.level,
        })
    }

    /// `fit` with the columns separation sends to infinity in its
    /// diagnostics, for the log link under a policy that does not accept
    /// separation, then settled under the policy.
    fn finish(
        &self,
        mut fit: NegBinFit,
        data: &GlmData<'_>,
    ) -> Result<NegBinFit, FitError<NegBinFit, Error>> {
        if self.link == Link::Log && !self.policy.get_separation().accepts() {
            let columns = fit.glm.spec().separated_columns(
                data,
                crate::separation::Rows::Count,
                Some(&fit.glm),
            )?;
            if let Some(columns) = columns {
                let names = fit.glm.names();
                let infinite = columns.iter().map(|&j| names[j].clone()).collect();
                fit.diagnostics = core::mem::take(&mut fit.diagnostics).with_separation(infinite);
            }
        }
        fit.settle(self.policy)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_stable_differences_equal_the_direct_ones() {
        for theta in [0.3, 2.0, 40.0] {
            for y in [0.0, 1.0, 7.0, 50.0, 3.5, 80.0] {
                let direct = digamma(theta + y) - digamma(theta);
                assert!((psi_difference(theta, y) - direct).abs() < 1e-11 * direct.abs().max(1.0));
                let direct = ln_gamma(theta + y) - ln_gamma(theta);
                assert!(
                    (ln_gamma_difference(theta, y) - direct).abs() < 1e-11 * direct.abs().max(1.0)
                );
                let direct = trigamma(theta) - trigamma(theta + y);
                assert!(
                    (trigamma_difference(theta, y) - direct).abs() < 1e-11 * direct.abs().max(1.0)
                );
            }
        }
    }

    #[test]
    fn the_score_is_the_derivative_of_the_log_likelihood() {
        let y = [0.0, 1.0, 3.0, 8.0, 0.0, 2.0];
        let mu = [0.7, 1.2, 2.5, 6.0, 0.3, 2.2];
        let w = [1.0, 2.0, 1.0, 0.5, 1.0, 1.0];
        let theta = 1.7;
        let h = 1e-6;
        let numeric = (log_likelihood(theta + h, &y, &mu, &w)
            - log_likelihood(theta - h, &y, &mu, &w))
            / (2.0 * h);
        let (score, information) = score_and_information(theta, &y, &mu, &w);
        assert!((numeric - score).abs() < 1e-7, "{numeric} {score}");
        let (up, _) = score_and_information(theta + h, &y, &mu, &w);
        let (down, _) = score_and_information(theta - h, &y, &mu, &w);
        assert!((-(up - down) / (2.0 * h) - information).abs() < 1e-6);
    }

    #[test]
    fn the_sums_over_rows_do_not_depend_on_the_number_of_threads() {
        let n = 3 * BLOCK + 517;
        let y: Vec<f64> = (0..n)
            .map(|i| {
                f64::from(u32::try_from(i % 9).unwrap()) + if i % 13 == 0 { 60.5 } else { 0.0 }
            })
            .collect();
        let mu: Vec<f64> = (0..n)
            .map(|i| 0.5 + f64::from(u32::try_from(i % 17).unwrap()) * 0.4)
            .collect();
        let w: Vec<f64> = (0..n)
            .map(|i| {
                if i % 29 == 0 {
                    0.0
                } else {
                    1.0 + f64::from(u32::try_from(i % 3).unwrap())
                }
            })
            .collect();
        let runs = epistat_testkit::on_threads(&[1, 4], || {
            let (score, information) = score_and_information(2.3, &y, &mu, &w);
            let ll = log_likelihood(2.3, &y, &mu, &w);
            [score.to_bits(), information.to_bits(), ll.to_bits()]
        });
        assert_eq!(runs[0], runs[1]);
        // Against the row-by-row sums with the C library's logarithms, to the
        // rounding of a sum of this many terms.
        let (mut score, mut information, mut ll) = (0.0, 0.0, 0.0);
        let theta = 2.3;
        for i in 0..n {
            if w[i] == 0.0 {
                continue;
            }
            let (yi, mi) = (y[i], mu[i]);
            let total = theta + mi;
            score +=
                w[i] * (psi_difference(theta, yi) - math::ln_1p(mi / theta) + (mi - yi) / total);
            information += w[i]
                * (trigamma_difference(theta, yi) - mi / (theta * total)
                    + (mi - yi) / (total * total));
            let mut term = ln_gamma_difference(theta, yi)
                - ln_gamma(yi + 1.0)
                - theta * math::ln_1p(mi / theta);
            if yi != 0.0 {
                term += yi * math::ln(mi / (theta + mi));
            }
            ll += w[i] * term;
        }
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-12 * b.abs().max(1.0);
        let (s, i) = score_and_information(theta, &y, &mu, &w);
        assert!(
            close(s, score) && close(i, information),
            "{s} {score} {i} {information}"
        );
        assert!(close(log_likelihood(theta, &y, &mu, &w), ll));
    }

    #[test]
    fn a_response_without_overdispersion_is_the_poisson_limit() {
        // Counts that are less dispersed than the Poisson.
        let y: Vec<f64> = (0..60).map(|i| f64::from(3 + (i % 2))).collect();
        let x = epistat_linalg::Mat::from_fn(60, 1, |_, _| 1.0);
        let data = GlmData::builder(x.as_ref(), &y).build().unwrap();
        let fit = NegBin::new().fit_data(&data).unwrap();
        assert!(fit.poisson_limit);
        assert!(fit.theta.is_none());
        let fit = NegBin {
            theta_rule: ThetaRule::RParity,
            ..NegBin::new()
        }
        .fit_data(&data)
        .unwrap();
        assert!(fit.poisson_limit);
    }

    #[test]
    fn invalid_arguments_are_errors() {
        let x = epistat_linalg::Mat::from_fn(3, 1, |_, _| 1.0);
        assert!(matches!(
            NegBin {
                link: Link::Logit,
                ..NegBin::new()
            }
            .fit_data(&GlmData::builder(x.as_ref(), &[1.0; 3]).build().unwrap())
            .unwrap_err(),
            FitError::Failed(Error::Unsupported { .. })
        ));
        assert!(matches!(
            NegBin::new().fit_data(
                &GlmData::builder(x.as_ref(), &[1.0, -1.0, 2.0])
                    .build()
                    .unwrap()
            ),
            Err(FitError::Failed(Error::Response { .. }))
        ));
    }
}
