//! Counterfactual tables and standardisation over any fit that predicts.
//!
//! An [`Intervention`] sets one column of a table to one value for every
//! row, by the column's name: a treatment set to `true`, an exposure set to
//! a level. [`standardise`] predicts from a fit for every row of the table
//! under an intervention and averages the predictions, the plug-in estimate
//! of g-computation (Robins 1986; Snowden, Rose and Mortimer 2011):
//!
//! $$
//! \hat\theta_a = \frac{\sum_i w_i \thinspace \hat\mu(x_i^{(a)})}{\sum_i w_i},
//! $$
//!
//! with $x_i^{(a)}$ row $i$ with the intervened column set to $a$ and $w_i$
//! the case weights, 1 when there are none. The fit rebuilds its design
//! from the counterfactual table with its own coding, so a product of the
//! treatment and a covariate moves with it. The standard error of a
//! standardised mean comes from resampling the specification that made the
//! fit, as `epistat_inference`'s bootstrap does over any estimator. Both items
//! live in `epistat_core` and `epistat_inference`, so that every crate's
//! fits standardise the same way.
//!
//! A risk difference from a logistic model:
//!
//! ```
//! use epistat_causal::counterfactual::{Intervention, standardise};
//! use epistat_core::{Prediction, Table};
//! use epistat_glm::{Family, Glm, Link};
//! use epistat_linalg::design::Terms;
//!
//! let n = 100;
//! let age: Vec<f64> = (0..n).map(|i| (i % 10) as f64).collect();
//! let statin: Vec<bool> = (0..n).map(|i| i % 3 == 0).collect();
//! let mace: Vec<bool> = (0..n).map(|i| (i * 7) % 10 < 3 + usize::from(statin[i])).collect();
//! let cohort = Table::builder()
//!     .col("age", &age)
//!     .col("statin", &statin)
//!     .col("mace", &mace)
//!     .build()?;
//! let fit = Glm::new(Family::Binomial, Link::Logit)
//!     .outcome("mace")
//!     .terms(Terms::new().add("statin").numeric("age"))
//!     .fit(&cohort)?;
//! let risk = |treated: bool| {
//!     standardise(&fit, &cohort, &Intervention::set("statin", treated), Prediction::Response, None)
//! };
//! let difference = risk(true)? - risk(false)?;
//! assert!(difference.is_finite());
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # References
//!
//! 1. Robins J. A new approach to causal inference in mortality studies with
//!    a sustained exposure period. Math Model. 1986;7(9-12):1393-512.
//! 2. Snowden JM, Rose S, Mortimer KM. Implementation of G-computation on a
//!    simulated data set: demonstration of a causal inference technique. Am
//!    J Epidemiol. 2011;173(7):731-8.

pub use epistat_core::{Intervention, Setting};
pub use epistat_inference::standardise;
