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
//! | [`GeeData`] | [`Gee::fit`](crate::Gee::fit) |
//! | [`OrdinalData`] | [`Ordinal::fit_data`](crate::Ordinal::fit_data) |
//! | [`MultinomData`] | [`Multinom::fit_data`](crate::Multinom::fit_data) |
//!
//! Each view is checked once when built. The engine has no promise beyond
//! that of the crate's version.

pub use crate::data::{
    GeeData, GeeDataBuilder, GlmData, GlmDataBuilder, MultinomData, MultinomDataBuilder,
    OrdinalData, OrdinalDataBuilder,
};
