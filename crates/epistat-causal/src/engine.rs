//! The estimators on data the caller has bound, for crates that fit causal
//! models inside their own methods and for predictions made elsewhere.
//!
//! A specification's `fit` reads its roles from a table and builds its
//! designs. A caller that already has the designs and the role columns, or
//! the predictions of models fitted elsewhere such as cross-fitted
//! learners, binds them into one of the views here and calls the engine
//! form of the specification, which takes the options from the
//! specification and ignores its roles and terms:
//!
//! | view | engine fit |
//! |---|---|
//! | [`GlmInput`] | [`Aipw::fit_data`](crate::aipw::Aipw::fit_data) |
//! | [`AipwInput`] | [`Aipw::fit_predictions`](crate::aipw::Aipw::fit_predictions) |
//!
//! Each view is checked when it is fitted. The engine has no promise beyond
//! that of the crate's version.

pub use crate::aipw::{AipwInput, ArmPredictions, GlmInput};
