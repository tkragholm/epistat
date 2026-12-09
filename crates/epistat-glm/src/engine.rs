//! The fitters on a design built by the caller, for crates that fit models
//! inside their own estimators.
//!
//! A model's `fit` reads its roles from a table and builds its design. A
//! caller that already has the design matrix and the role columns, such as a
//! propensity score refitted in every cell of an estimator or every
//! replicate of a bootstrap, binds them once into one of the views here and
//! calls the model's `fit_data`, which takes the family, link, controls,
//! policy and level from the specification and ignores its roles and terms:
//!
//! | view | engine fit |
//! |---|---|
//! | [`GlmData`] | [`Glm::fit_data`](crate::Glm::fit_data), and the models built on it |
//! | [`GeeData`] | [`Gee::fit_data`](crate::Gee::fit_data) |
//! | [`WithinData`] | [`Within::fit_data`](crate::Within::fit_data) |
//! | [`FeolsData`] | [`Feols::fit_data`](crate::Feols::fit_data) |
//! | [`ConditionalPoissonData`] | [`ConditionalPoisson::fit_data`](crate::ConditionalPoisson::fit_data) |
//! | [`OrdinalData`] | [`Ordinal::fit_data`](crate::Ordinal::fit_data) |
//! | [`MultinomData`] | [`Multinom::fit_data`](crate::Multinom::fit_data) |
//!
//! A fit made on a view takes the same view again in the calls that need
//! its data, the `_data` forms such as
//! [`GlmFit::residuals_data`](crate::GlmFit::residuals_data) and
//! [`GlmFit::scores_data`](crate::GlmFit::scores_data); a fit from a table
//! takes the table in the forms without the suffix.
//!
//! Each view is checked once when built. The engine has no promise beyond
//! that of the crate's version.

pub use crate::data::{
    GeeData, GeeDataBuilder, GlmData, GlmDataBuilder, MultinomData, MultinomDataBuilder,
    OrdinalData, OrdinalDataBuilder,
};
pub use crate::conditional_poisson::ConditionalPoissonData;
pub use crate::within::{WithinData, WithinDataBuilder};
pub use crate::feols::{FeolsData, FeolsDataBuilder};
