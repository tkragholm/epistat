//! Linear and generalised linear mixed models with one grouping factor, as
//! `lme4` fits them, with results that do not depend on the number of
//! threads.
//!
//! Each model is a specification, [`Lmm`] or [`Glmm`], whose `fit` reads the
//! outcome, the grouping factor, a random slope, prior weights and an offset
//! from a [`Table`](epistat_core::Table) by column name, and builds the
//! design of the fixed effects from a list of
//! [`Terms`](epistat_linalg::design::Terms). A fit that did not converge is
//! refused, with the fit inside the error, unless the specification's
//! [`FitPolicy`](epistat_core::FitPolicy) accepts it. The [`engine`] holds
//! the view a caller that has built its own design fits through `fit_data`,
//! and the [`prelude`] the names a first program needs.
//!
//! A random-intercept model fitted by REML, as `lmer(y ~ t + (1 | g))`:
//!
//! ```
//! use epistat_mixed::prelude::*;
//!
//! let t = [0.0, 1.0, 2.0, 0.0, 1.0, 2.0, 0.0, 1.0, 2.0];
//! let y = [1.0, 1.6, 2.1, 2.2, 2.9, 3.1, 0.4, 0.9, 1.7];
//! let g = [1_i32, 1, 1, 2, 2, 2, 3, 3, 3];
//! let data = Table::builder().col("t", &t).col("y", &y).col("g", &g).build()?;
//! let fit = Lmm::new()
//!     .outcome("y")
//!     .group("g")
//!     .terms(Terms::new().numeric("t"))
//!     .fit(&data)?;
//! let slope = fit.estimate("t")?;
//! assert!(fit.sigma() > 0.0);
//! # let _ = slope;
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! - [`Lmm`] fits a linear mixed model with a random intercept and
//!   optionally one random slope, by REML or ML, as `lme4::lmer`. With one
//!   grouping factor every matrix of `lme4`'s formulation is block diagonal,
//!   so each evaluation of the profiled criterion costs $O(G q p^2)$ for $G$
//!   clusters, $p$ fixed effects and $q$ random effects per cluster, after
//!   sums over the rows taken once, and its gradient is
//!   closed form. The method is in [`lmm`].
//! - [`Glmm`] fits a binomial (logit) or Poisson (log) model with a random
//!   intercept by the Laplace approximation or adaptive Gauss-Hermite
//!   quadrature, as `lme4::glmer` with `nAGQ = 1` or more, with a closed-form
//!   gradient of the approximated likelihood. The method is in [`glmm`].
//! - [`quadrature`] holds the Gauss-Hermite rule for the standard normal
//!   density.
//!
//! Both report the fixed effects with their covariance, the variance
//! components, the log likelihood, the conditional modes of the random
//! effects (BLUPs) with their conditional variances, and the intraclass
//! correlation where it is defined. [`Lmm::evaluate_data`] and
//! [`Glmm::evaluate_data`] give the same quantities at fixed variance parameters, for profiles and for
//! checks of the approximation.
//!
//! Only one grouping factor can be given, so nested and crossed random
//! effects are not fitted: they need the sparse Cholesky factor of the whole
//! random-effects system that `lme4` uses.
//!
//! ## From R
//!
//! | R | epistat |
//! |---|---|
//! | `lme4::lmer(y ~ x + (1 \| g))` | [`Lmm::new`]`().outcome("y").group("g").terms(Terms::new().numeric("x")).fit(&data)` |
//! | `lmer(y ~ x + (1 + z \| g))` | [`Lmm::slope`]`("z")` |
//! | `lmer(..., REML = FALSE)` | [`Lmm::criterion`]`(`[`Criterion::Ml`]`)` |
//! | `lmer(..., weights = w, offset = o)` | [`Lmm::weights`]`(Weights::prior("w"))` and [`Lmm::offset`]`("o")` |
//! | `lme4::glmer(y ~ x + (1 \| g), family = binomial)` | [`Glmm::binomial`]`().outcome("y").group("g").terms(t).fit(&data)` |
//! | `glmer(..., family = poisson)` | [`Glmm::poisson`] |
//! | `glmer(..., nAGQ = 10)` | [`Glmm::quadrature`]`(`[`Quadrature::Adaptive`]`(10))` |
//! | `fixef(fit)`, `vcov(fit)`, `sigma(fit)` | [`LmmFit::estimates`], [`LmmFit::covariance`], [`LmmFit::sigma`] |
//! | `VarCorr(fit)`, `ranef(fit)`, `logLik(fit)` | [`LmmFit::random_covariance`], [`LmmFit::mode`], [`LmmFit::log_likelihood`] |
//! | `confint(fit, method = "Wald")` | [`Tidy::tidy`](epistat_core::Tidy::tidy) on the fit |
//! | `lme4::GHrule(k)` | [`quadrature::gauss_hermite`] |
#![warn(missing_docs)]

mod bind;
mod data;
mod error;
pub mod glmm;
mod groups;
pub mod lmm;
pub mod quadrature;
pub mod tidy;

pub use error::Error;
pub use glmm::{Glmm, GlmmFit, Quadrature};
pub use lmm::{Criterion, Lmm, LmmFit};

/// The view the models' engines fit, for a caller that has built its own
/// design: [`Lmm::fit_data`] and [`Glmm::fit_data`] take it. It has no
/// promise beyond that of the crate's version.
pub mod engine {
    pub use crate::data::{MixedData, MixedDataBuilder};
}

// Types of other crates that the public signatures name, so that a caller
// needs no second dependency, and no second version of one, to use them.
pub use epistat_core::spec::Setter;
pub use epistat_core::{Classify, Concept, Glance, InputError, Label, Labels};
pub use epistat_glm::Error as GlmError;
pub use epistat_linalg::Error as LinalgError;
pub use epistat_linalg::{MatRef, design::Coding};
pub use epistat_stats::Error as StatsError;

/// The names a first program needs: the two models and their fits, and the
/// `epistat_core` and `epistat_linalg` types their specifications use.
///
/// ```
/// use epistat_mixed::prelude::*;
///
/// let y = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0];
/// let g = [1_i32, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4];
/// let data = Table::builder().col("y", &y).col("g", &g).build()?;
/// let fit = Glmm::binomial().quadrature(Quadrature::Adaptive(5)).outcome("y").group("g").fit(&data)?;
/// assert_eq!(fit.n_groups(), 4);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub mod prelude {
    pub use crate::{Criterion, Glmm, GlmmFit, Lmm, LmmFit, Quadrature};
    pub use epistat_core::prelude::*;
    pub use epistat_glm::{Family, Link};
    pub use epistat_linalg::design::{Factor, Intercept, Terms};
}

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
