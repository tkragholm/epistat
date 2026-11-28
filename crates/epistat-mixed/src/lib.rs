//! Linear and generalised linear mixed models with one grouping factor, as
//! `lme4` fits them, with results that do not depend on the number of
//! threads.
//!
//! Both take their data as one [`MixedData`] view: the design, the response,
//! the group of each row, and optionally the variable of a random slope,
//! prior weights and an offset. The [`prelude`] holds the names a first
//! program needs.
//!
//! A random-intercept model fitted by REML, as `lmer(y ~ t + (1 | g))`:
//!
//! ```
//! use epistat_mixed::prelude::*;
//!
//! let x = Mat::from_fn(9, 2, |i, j| if j == 0 { 1.0 } else { (i % 3) as f64 });
//! let y = [1.0, 1.6, 2.1, 2.2, 2.9, 3.1, 0.4, 0.9, 1.7];
//! let groups = [1, 1, 1, 2, 2, 2, 3, 3, 3];
//! let data = MixedData::builder(x.as_ref(), &y, &groups)
//!     .names(&["(Intercept)", "t"])
//!     .build()?;
//! let fit = Lmm::default().fit(&data)?.require_converged()?;
//! let table = fit.tidy()?;
//! assert!(table.get("t").is_some());
//! assert!(fit.sigma > 0.0);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! - [`Lmm`] fits a linear mixed model with a random intercept and
//!   optionally one random slope, by REML or ML, as `lme4::lmer`. With one
//!   grouping factor every matrix of `lme4`'s formulation is block diagonal,
//!   so each evaluation of the profiled criterion costs `O(G q p²)` for `G`
//!   clusters, after sums over the rows taken once, and its gradient is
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
//! correlation where it is defined. [`Lmm::evaluate`] and [`Glmm::evaluate`]
//! give the same quantities at fixed variance parameters, for profiles and for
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
//! | `lme4::lmer(y ~ x + (1 \| g))` | [`Lmm::default`]`().fit(&data)` on a [`MixedData`] built from the design, `y` and the group labels |
//! | `lmer(y ~ x + (1 + z \| g))` | [`MixedDataBuilder::slope`] with the variable `z` |
//! | `lmer(..., REML = FALSE)` | [`Lmm::new`]`(`[`Criterion::Ml`]`)` |
//! | `lmer(..., weights = w, offset = o)` | [`MixedDataBuilder::weights`] and [`MixedDataBuilder::offset`] |
//! | `lme4::glmer(y ~ x + (1 \| g), family = binomial)` | [`Glmm::binomial`]`().fit(&data)` |
//! | `glmer(..., family = poisson)` | [`Glmm::poisson`] |
//! | `glmer(..., nAGQ = 10)` | [`Glmm::new`] with [`Nodes::Adaptive`]`(10)` |
//! | `fixef(fit)`, `vcov(fit)`, `sigma(fit)` | the fields `coefficients`, `covariance` and `sigma` of [`LmmFit`] |
//! | `VarCorr(fit)`, `ranef(fit)`, `logLik(fit)` | `random_covariance`, [`LmmFit::mode`] and `log_likelihood` |
//! | `confint(fit, method = "Wald")` | [`Tidy::tidy`](epistat_core::Tidy::tidy) on the fit |
//! | `lme4::GHrule(k)` | [`quadrature::gauss_hermite`] |
#![warn(missing_docs)]

mod data;
mod error;
pub mod glmm;
mod groups;
pub mod lmm;
pub mod quadrature;
pub mod tidy;

pub use data::{MixedData, MixedDataBuilder};
pub use error::Error;
pub use glmm::{Glmm, GlmmFit, Nodes};
pub use lmm::{Convergence, Criterion, Lmm, LmmFit};

// Types of other crates that the public signatures name, so that a caller
// needs no second dependency, and no second version of one, to use them.
pub use epistat_core::{Classify, ErrorKind, Glance, InputError};
pub use epistat_glm::Error as GlmError;
pub use epistat_linalg::Error as LinalgError;
pub use epistat_stats::Error as StatsError;

/// The names a first program needs: the data view and its builder, the two
/// models and their fits, and the `epistat_core` types their signatures use.
///
/// ```
/// use epistat_mixed::prelude::*;
///
/// let x = Mat::from_fn(8, 1, |_, _| 1.0);
/// let y = [0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0];
/// let groups = [1, 1, 2, 2, 3, 3, 4, 4];
/// let data = MixedData::builder(x.as_ref(), &y, &groups).build()?;
/// let fit = Glmm::new(Family::Binomial, Link::Logit, Nodes::Adaptive(5)).fit(&data)?;
/// assert_eq!(fit.groups, [1, 2, 3, 4]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub mod prelude {
    pub use crate::{
        Convergence, Criterion, Glmm, GlmmFit, Lmm, LmmFit, MixedData, MixedDataBuilder, Nodes,
    };
    pub use epistat_core::{Coefficients, Covariance, Level, Tidy, VarianceKind};
    pub use epistat_glm::{Family, Link};
    pub use epistat_linalg::{Mat, MatRef};
}

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
