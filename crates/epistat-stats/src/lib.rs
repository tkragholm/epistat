//! Distribution functions, sample quantiles, floating-point sums, weighted
//! means and variances, log-likelihood helpers, MCMC diagnostics and k-means
//! clustering, checked against R and Python and computed the same way on
//! every platform.
//!
//! | module | what it holds |
//! |---|---|
//! | [`dist`] | the normal, t, chi-square, F, beta, gamma, Poisson and binomial distributions |
//! | [`quantile`] | R's sample quantiles of types 1 and 7, and a weighted type 1 |
//! | [`density`] | kernel density estimates with the `bw.nrd0` and Sheather-Jones bandwidths, and the influence function of a quantile |
//! | [`cut`] | values grouped by cut points or at their quantiles, as R's `cut` |
//! | [`quantile_plot`] | the plotting positions, points and line of a normal quantile plot |
//! | [`sum`] | sums in the order Python and polars compute them, and over eight fixed lanes |
//! | [`weighted`] | weighted means and variances with reliability weights, effective sample size, weight limits |
//! | [`moments`] | the mean, variance and standard deviation over fixed lanes |
//! | [`concentration`] | the Gini coefficient |
//! | [`trimmed`] | the trimmed mean, its standard error from the winsorised variance and its influence function |
//! | [`ttest`] | one-sample, paired and two-sample t-tests, pooled or Welch |
//! | [`logistic`] | the logistic function, the logit and their logs |
//! | [`wald`], [`wald_from_log`], [`coefficients`] | an estimate, or a ratio from its log, with its Wald interval and p-value, and a fit's coefficient table |
//! | [`likelihood`] | log-sum-exp, softmax and information criteria |
//! | [`mcmc`] | autocorrelation, effective sample size and split R-hat |
//! | [`cluster`] | k-means from given centres |
//! | [`compat`] | older normal approximations and a rounded-rank quantile, for reproducing earlier results |
//!
//! A 95% interval for a mean, from the t distribution:
//!
//! ```
//! use epistat_stats::prelude::*;
//!
//! let x = [4.1, 5.0, 5.6, 4.8, 5.3, 6.0, 4.4, 5.1];
//! let n = x.len() as f64;
//! let (mean, sd) = moments::mean_sd(&x, moments::Divisor::NMinusOne).expect("finite values");
//! let t = StudentT::new(n - 1.0)?;
//! let half = t.quantile(0.975) * sd / n.sqrt();
//! println!("{mean:.2} ({:.2} to {:.2}), p = {:.3}", mean - half, mean + half, t.sf(2.1));
//! assert!((t.quantile(0.975) - 2.364_624_251_592_785).abs() < 1e-12);
//! # Ok::<(), epistat_stats::Error>(())
//! ```
//!
//! The [`prelude`] holds the names a first program uses.
//!
//! ## From R
//!
//! The scalar functions take the variable first and the parameters in R's
//! order. `lower.tail = FALSE` is `sf` or `isf`.
//!
//! | R | epistat |
//! |---|---|
//! | `dnorm(x)`, `pnorm(x)`, `qnorm(p)` | `dist::normal::pdf(x)`, `cdf(x)`, `quantile(p)` |
//! | `pnorm(x, 10, 2)` | `Normal::new(10.0, 2.0)?.cdf(x)` |
//! | `pt(x, df)`, `qt(p, df)` | `dist::t::cdf(x, df)`, `dist::t::quantile(p, df)` |
//! | `pt(x, df, lower.tail = FALSE)` | `dist::t::sf(x, df)` |
//! | `pchisq(x, df)` | `dist::chi_square::cdf(x, df)` |
//! | `pf(x, df1, df2, lower.tail = FALSE)` | `dist::f::sf(x, df1, df2)` |
//! | `qgamma(p, shape, rate = r)` | `Gamma::with_rate(shape, r)?.quantile(p)` |
//! | `ppois(x, lambda)` | `dist::poisson::cdf(x, lambda)` |
//! | `qbinom(p, n, prob)` | `dist::binomial::quantile(p, n, prob)` |
//! | `quantile(x, p, type = 7)` | `quantile::type7(&sorted, p)`, with `x` sorted |
//! | `density(x, bw = "SJ")`, `bw.nrd0(x)`, `bw.SJ(x)` | `density::KernelDensity::new(&x, Bandwidth::SheatherJones)?`, `Bandwidth::Nrd0.select(&x)?` |
//! | `ppoints(n)`, `qqnorm(y)`, `qqline(y)` | `quantile_plot::ppoints(n)`, `qqnorm(&y)`, `qqline(&y)` |
//! | `mean(x)`, `sd(x)` | `moments::mean_sd(&x, moments::Divisor::NMinusOne)` |
//! | `mean(x, trim = 0.2)`, `WRS2::trimse(x, 0.2)` | `trimmed::trimmed_mean(&x, 0.2)?`, its `estimate` and `se` |
//! | `t.test(y ~ g, data)`, `var.equal = TRUE` | `TTest::new().outcome("y").treatment("g").test(&data)?`, `.variance(TTestVariance::Pooled)` |
//! | `t.test(x, y, paired = TRUE)`, `t.test(x, mu = 5)` | `TTest::new().outcome("x").paired("y").test(&data)?`, `TTest::new().outcome("x").mu(5.0).test(&data)?` |
//! | `t.test(x, y)` on vectors | `engine::ttest::two_sample(&TTest::new(), &x, &y)?` |
//!
//! The distribution functions return NaN for a parameter outside the domain,
//! as R's do; every other function reports an undefined result as `None` and
//! invalid input as an [`Error`].
//!
//! Covariate balance, decompositions, E-values,
//! Rosenbaum bounds, the signed rank distribution and standardisation are in
//! `epistat-epi`.
#![warn(missing_docs)]

pub mod cluster;
pub mod compat;
pub mod concentration;
pub mod cut;
pub mod density;
pub mod dist;
pub mod engine;
mod error;
pub mod likelihood;
pub mod logistic;
pub mod mcmc;
pub mod moments;
pub mod quantile;
pub mod quantile_plot;
pub mod sum;
pub mod trimmed;
pub mod ttest;
mod wald;
pub mod weighted;

pub use error::Error;
pub use ttest::{TTest, TTestResult, TTestVariance};
pub use wald::{coefficients, wald, wald_from_log};

// Types of other crates that the public signatures name, so that a caller
// needs no second dependency, and no second version of one, to use them.
pub use epistat_core::spec::Setter;
pub use epistat_core::{
    Classify, Concept, Covariance, EffectScale, ErrorKind, InputError, VarianceKind,
};

/// The names a first program uses, for `use epistat_stats::prelude::*;`.
///
/// ```
/// use epistat_kernels::math;
/// use epistat_stats::prelude::*;
///
/// let z = Normal::new(0.0, 1.0)?;
/// assert!((z.quantile(0.975) - 1.959_963_984_540_054).abs() < 1e-12);
/// let hr = wald_from_log(math::ln(0.51), Some(0.09), Level::P95);
/// assert!(hr.interval.is_some());
/// # Ok::<(), epistat_stats::Error>(())
/// ```
pub mod prelude {
    pub use crate::dist::{
        self, Beta, Binomial, ChiSquared, FisherF, Gamma, Normal, Poisson, StudentT,
    };
    pub use crate::ttest::{TTest, TTestResult, TTestVariance};
    pub use crate::{
        cluster, coefficients, likelihood, logistic, mcmc, moments, quantile, sum, wald,
        wald_from_log, weighted,
    };
    pub use epistat_core::prelude::*;
}

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
