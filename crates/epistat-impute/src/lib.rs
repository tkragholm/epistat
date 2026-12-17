//! Multiple imputation by chained equations, as `mice` does it, with results
//! that do not depend on the number of threads.
//!
//! [`Impute`] is the specification of an imputation, `mice::mice`'s call:
//! the seed, the number of data sets and iterations, and by column name the
//! method, the predictors and the kind of each column. [`Impute::apply`]
//! fills the nulls of a [`Table`](epistat_core::Table) `m` times. Each
//! incomplete column is imputed from a regression on the others, in turn and
//! repeatedly, so that mixed variable types need no joint model. The result,
//! [`Imputed`], gives each completed data set as a table, and pools by
//! Rubin's rules: [`Imputed::pool_fits`] fits any model to each completed
//! table and pools its coefficients term by term, as
//! `mice::pool(with(imp, model))`; [`Imputed::pool`] and
//! [`Imputed::pool_vector`] pool what an analysis function returns, an
//! [`Analysis`] (an estimate with its standard error or its variance) or a
//! [`VectorAnalysis`] (estimates with their covariance). The complete-data
//! degrees of freedom are inference's [`Dfcom`]; `Dfcom::INFINITE` differs
//! from `mice`, which takes the residual degrees of freedom of the analysis
//! model when it has them. The [`engine`] holds the data and models of an
//! imputation given as numbers, and the [`prelude`] the names a first program
//! needs.
//!
//! Imputing a column ten times, then pooling a logistic regression as
//! `mice::pool(with(imp, glm(admitted ~ bmi + age, family = binomial)))`:
//!
//! ```
//! use epistat_glm::{Glm, Link};
//! use epistat_impute::Dfcom;
//! use epistat_impute::prelude::*;
//!
//! let n = 120;
//! let age: Vec<f64> = (0..n).map(|i| 40.0 + f64::from(i % 30)).collect();
//! let bmi: Vec<Option<f64>> = (0..n)
//!     .map(|i| (i % 6 != 0).then(|| 22.0 + f64::from(i % 9) + 0.05 * age[i as usize]))
//!     .collect();
//! let admitted: Vec<bool> = (0..n).map(|i| (i * 7) % 10 < 3 + i % 3).collect();
//! let clinic: Vec<i32> = (0..n).map(|i| i % 4).collect();
//! let data = Table::builder()
//!     .col("age", &age)
//!     .col("bmi", &bmi)
//!     .col("admitted", &admitted)
//!     .col("clinic", &clinic)
//!     .build()?;
//!
//! // mice(data, m = 10, seed = 2026), the integer clinic code a factor.
//! let imputed = Impute::new(Seed(2026))
//!     .m(10)
//!     .columns(["admitted", "bmi", "age", "clinic"])
//!     .kind("clinic", VariableKind::Nominal)
//!     .apply(&data)?;
//!
//! let model = Glm::binomial(Link::Logit)
//!     .outcome("admitted")
//!     .terms(["bmi", "age"]);
//! let pooled = imputed.pool_fits(&model, Dfcom::residual(n as usize, 3))?;
//! println!("{pooled}");
//! assert!(pooled.get("bmi").is_some());
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! ## From R
//!
//! | R | epistat |
//! |---|---|
//! | `mice::mice(data, m = 5, maxit = 5, seed = s)` | [`Impute::new`]`(`[`Seed`]`(s)).m(5).max_iterations(5).apply(&data)` on a table whose nulls are the missing cells |
//! | the default `method` | what [`Impute::apply`] gives a column that [`Impute::method`] does not name |
//! | `method = c(x = "pmm")`, `"norm"`, `"logreg"`, `"polyreg"`, `"sample"` | [`Impute::method`]`("x", `[`ImputeMethod::pmm`]`())` and the other [`ImputeMethod`] variants |
//! | `predictorMatrix`, `visitSequence` | [`Impute::predictors_of`] and [`Impute::visit_order`] |
//! | an integer column as a factor, `as.factor(x)` | [`Impute::kind`]`("x", `[`VariableKind::Nominal`]`)` |
//! | `method = "~ I(a * b)"` | [`ImputeMethod::Passive`] with a [`PassiveFn`] |
//! | `mice::complete(imp, k)` | [`Imputed::table`] |
//! | `mice::pool(with(imp, lm(y ~ x)))` | [`Imputed::pool_fits`] with the model's specification and a [`Dfcom`] |
//! | `mice::pool` of one estimate or several | [`Imputed::pool`] and [`Imputed::pool_vector`] |
//! | `mice::nelsonaalen(data, time, status)` | [`nelson_aalen`] with [`NelsonAalenTies`] |
//!
//! # Methods
//!
//! | [`ImputeMethod`] | Column | `mice` |
//! |---|---|---|
//! | `Norm` | continuous | `norm` |
//! | `Pmm` | continuous | `pmm`, with `donors` and `matchtype` |
//! | `Logreg` | binary | `logreg` |
//! | `Polyreg` | nominal | `polyreg`, drawing the coefficients |
//! | `Sample` | any | `sample` |
//! | `Passive` | continuous | a passive `~ I(...)` formula |
//!
//! Each method draws the model's parameters from their sampling distribution
//! before the missing values, as Rubin's rules require. `mice`'s `polyreg`
//! does not draw them, so it ignores the uncertainty in the coefficients and
//! understates the between-imputation variance. `Polyreg { proper: true }`
//! draws them. `proper: false` is `mice`'s version, for comparison.
//!
//! Predictive mean matching is the usual choice for a skewed continuous
//! variable such as income, because it only imputes values that occur in the
//! data. Not implemented: ordered logistic imputation (`polr`), post-processing,
//! multivariate blocks, imputing a chosen set of cells other than the missing
//! ones, and substantive-model-compatible imputation.
//!
//! # Algorithm
//!
//! Chain $c = 1, \dots, m$, iteration $t = 1, \dots, T$ (`maxit`), the
//! incomplete columns $j$ in the visit order. With $O_j$ the rows where column
//! $j$ is observed, $M_j$ the rows where it is missing, $X$ the predictors as
//! currently completed (nominal predictors as indicators of the levels after
//! the first), $X_{M_j}$ its rows in $M_j$, $\operatorname{chol}(V)$ the lower
//! Cholesky factor of $V$, and $z$ and $\tilde z$ vectors of independent
//! standard normals:
//!
//! - Norm: $(b, V, \mathrm{RSS})$ from least squares on $O_j$ with $n$ rows
//!   and $p$ columns, $\sigma^{\ast} = \sqrt{\mathrm{RSS} / \chi^2_{n-p}}$ for a
//!   chi-square variate $\chi^2_{n-p}$ with $n - p$ degrees of freedom,
//!   $\beta^{\ast} = b + \operatorname{chol}(V) z \thinspace \sigma^{\ast}$ and
//!   $y_{M_j} = X_{M_j} \beta^{\ast} + \sigma^{\ast} \tilde z$.
//! - Pmm: as Norm, then a donor from $O_j$ with predicted value near
//!   $X_{M_j} \beta^{\ast}$.
//! - Logreg: augmented IRLS, $\beta^{\ast} = b + \operatorname{chol}(V) z$, and
//!   $y_i = 1$ with probability $\operatorname{expit}(x_i^\top \beta^{\ast})$
//!   for each row $i$ of $M_j$.
//! - Polyreg: augmented multinomial logit,
//!   $\beta^{\ast} = b + \operatorname{chol}(V) z$, the class by the inverse
//!   distribution function.
//!
//! The formulas and the matching rule are in the documentation of the
//! `parts` module, which is public for the tests that compare each step with
//! `mice` and hidden from the documentation. Before the first
//! iteration each missing cell holds a random draw of an observed value of its
//! column. A column whose predictors include one that is a linear combination
//! of the others is fitted without it, and the number of such fits is
//! [`Imputed::n_aliased_dropped`]. The logistic and multinomial models add
//! the rows of `mice:::augment`, which keep the fit finite when the predictors
//! separate the outcome, and the number of fits that did so is
//! [`Imputed::n_augmented`]. Where `mice` goes on with a warning and a ridge, a
//! column with too few observed rows, a regression that does not converge and a
//! covariance without a Cholesky factor are errors.
//!
//! # Streams
//!
//! [`Impute::new`] takes the seed, a [`Seed`], so that it cannot be
//! confused with a count; there is no default seed. Every
//! draw comes from a [`SplitMix64`](epistat_rng::Stream) stream seeded from
//! the seed, the chain, the iteration, the column and the row: the seed
//! is mixed by `splitmix64` and then by `replicate_seed` with the chain, the
//! iteration, the column and the row in turn. The parameters of a column's model
//! use the row index `u64::MAX`. A draw therefore does not depend on the thread
//! that makes it or on how the rows are divided, and the chains, the rows of a
//! column and the regressions of `epistat-glm` all give the same values on any
//! number of threads.
//!
//! # Survival outcomes
//!
//! To impute a covariate of a Cox model the imputation model must contain the
//! outcome. White and Royston \[5\] show that this means the event indicator and
//! the Nelson-Aalen cumulative hazard at each person's own time, not `log T`.
//! [`nelson_aalen`] gives the second as a complete column. Put both in the data
//! and in the predictors of every incomplete covariate. See [`survival`]. With
//! competing risks the cumulative hazards of every cause and the indicators of
//! all causes are needed, which this crate does not compute.
//!
//! # Pooling
//!
//! The estimand is that of the analysis, estimated on each completed data
//! set. With $\hat Q_l$ and $U_l$ the estimate and its variance from data set
//! $l = 1, \dots, m$, Rubin's rules \[1\] give the pooled estimate and its
//! total variance
//!
//! $$
//! \bar Q = \frac{1}{m} \sum_{l=1}^{m} \hat Q_l, \qquad
//! T = \bar U + \Bigl(1 + \frac{1}{m}\Bigr) B, \qquad
//! \bar U = \frac{1}{m} \sum_{l=1}^{m} U_l, \qquad
//! B = \frac{1}{m - 1} \sum_{l=1}^{m} (\hat Q_l - \bar Q)^2,
//! $$
//!
//! with $B$ a covariance matrix of the same form for a vector of estimates.
//! The interval uses a $t$ distribution with the Barnard-Rubin degrees of
//! freedom \[10\] for the complete-data degrees of freedom of [`Dfcom`]. The
//! arithmetic is that of [`epistat_inference::pooling`].
//!
//! # Congeniality
//!
//! The imputation model has to contain every variable of the analysis model,
//! and every interaction and non-linear term of it \[8\]. A covariate with an
//! interaction in the analysis needs it in the imputation model, either by
//! imputing within groups or as a passive column, and a passive column does not
//! restore consistency with the joint distribution \[9\]. This crate does not
//! remove that bias, and substantive-model-compatible imputation \[7\], which
//! does, is not part of it.
//!
//! # Memory
//!
//! The complete columns are held once as `f64` columns, `8 n` bytes each, and
//! read by every chain. Each chain holds its own copy of the incomplete
//! columns and, while it imputes a column, the design of its observed rows and
//! the indicators of its nominal predictors. Chains run in parallel, so memory
//! is the shared columns plus about `m_parallel` times that of one chain. With
//! a passive method every chain holds the whole completed data, which the
//! passive function reads. The result holds only the imputed cells.
//!
//! # References
//!
//! 1. Rubin DB. Multiple Imputation for Nonresponse in Surveys. New York:
//!    Wiley; 1987.
//! 2. van Buuren S, Groothuis-Oudshoorn K. mice: multivariate imputation by
//!    chained equations in R. J Stat Softw. 2011;45(3):1-67.
//! 3. van Buuren S. Flexible Imputation of Missing Data. 2nd ed. Boca Raton:
//!    Chapman and Hall/CRC; 2018.
//! 4. White IR, Royston P, Wood AM. Multiple imputation using chained
//!    equations: issues and guidance for practice. Stat Med. 2011;30(4):377-99.
//! 5. White IR, Royston P. Imputing missing covariate values for the Cox
//!    model. Stat Med. 2009;28(15):1982-98.
//! 6. Morris TP, White IR, Royston P. Tuning multiple imputation by predictive
//!    mean matching and local residual draws. BMC Med Res Methodol.
//!    2014;14:75.
//! 7. Bartlett JW, Seaman SR, White IR, Carpenter JR. Multiple imputation of
//!    covariates by fully conditional specification: accommodating the
//!    substantive model. Stat Methods Med Res. 2015;24(4):462-87.
//! 8. Meng XL. Multiple-imputation inferences with uncongenial sources of
//!    input. Stat Sci. 1994;9(4):538-58.
//! 9. von Hippel PT. How to impute interactions, squares, and other
//!    transformed variables. Sociol Methodol. 2009;39(1):265-91.
//! 10. Barnard J, Rubin DB. Small-sample degrees of freedom with multiple
//!     imputation. Biometrika. 1999;86(4):948-55.
#![warn(missing_docs)]

mod data;
mod door;
mod error;
mod impute;
#[doc(hidden)]
pub mod parts;
mod pool;
mod spec;
pub mod survival;

pub use epistat_core::Seed;
pub use epistat_inference::pooling::{Dfcom, Pooled, PooledVector};
pub use error::{Error, Result};
pub use impute::Imputed;
pub use pool::{Analysis, PooledFit, VectorAnalysis};
pub use spec::{Impute, ImputeMethod, MatchType, PassiveFn, VariableKind};
pub use survival::{NelsonAalenTies, nelson_aalen};

/// The data and models of an imputation given as numbers, for a caller that
/// builds them itself: [`Impute::apply_data`] takes them. They have no
/// promise beyond that of the crate's version.
pub mod engine {
    pub use crate::data::{Column, Incomplete, Mask};
    pub use crate::spec::ImputeModels;
}

// Types of other crates that the public signatures name, so that a caller
// needs no second dependency, and no second version of one, to use them.
pub use epistat_core::spec::{List, Setter};
pub use epistat_core::{Classify, Concept, InputError};
pub use epistat_glm::Error as GlmError;
pub use epistat_inference::Error as InferenceError;
pub use epistat_rng::Error as RngError;

/// The names a first program needs: the specification and its choices, the
/// result and the pooling, with core's prelude. The pooled results and
/// [`Dfcom`] are inference's, at the crate's root.
///
/// ```
/// use epistat_impute::prelude::*;
///
/// let income = [Some(1.0), Some(2.0), None, Some(4.0), Some(5.0), Some(6.0)];
/// let data = Table::builder().col("income", &income).build()?;
/// let imputed = Impute::new(Seed(1)).apply(&data)?;
/// assert_eq!(imputed.table(0)?.n_rows(), 6);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub mod prelude {
    pub use crate::{
        Analysis, Impute, ImputeMethod, Imputed, MatchType, NelsonAalenTies, PassiveFn, PooledFit,
        VariableKind, VectorAnalysis, nelson_aalen,
    };
    pub use epistat_core::prelude::*;
}

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
