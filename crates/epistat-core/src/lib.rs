//! The types every epistat crate shares.
//!
//! This crate sits at the bottom of the workspace and depends on nothing
//! (serde is optional). It holds plain data types and integer arithmetic,
//! with no floating-point algorithm beyond fixed-order loops, so that the
//! crates above it can exchange results without conversion and a binding can
//! convert one set of types.
//!
//! | item | what it is |
//! |---|---|
//! | [`Level`] | a confidence level, kept as the confidence or alpha the caller gave |
//! | [`Interval`], [`Coverage`], [`Estimate`], [`Scale`], [`Contrast`] | how an estimator reports a number |
//! | [`Coefficients`], [`Term`], [`Glance`] | a fit's coefficient table and summary |
//! | [`Estimator`], [`Fitted`], [`Tidy`], [`Predict`] | the traits every specification and fit implement |
//! | [`Table`], [`Column`] | named columns of one length, borrowed from slices or Arrow buffers |
//! | [`role`], [`Role`], [`Weights`] | a table's column read for a role, with one check and message per kind of role |
//! | [`CodeOrder`], [`Coded`] | the order a code role numbers labels in, and a coded column |
//! | [`Col`] | a column with null rows, as Arrow holds it: values and a validity bitmap |
//! | [`Covariance`] | a covariance matrix that knows its dimension |
//! | [`Vcov`], [`StandardErrors`] | which covariance standard errors come from, and whether they are computed |
//! | [`Matrix`] | a rectangular matrix of results, row-major |
//! | [`Test`], [`NullDistribution`] | a test statistic, its degrees of freedom and p-value |
//! | [`EventStudy`] | event-study coefficients, their covariance and the reference period |
//! | [`Bootstrap`], [`Seed`] | the replicates and root seed of a randomised call |
//! | [`Estimand`] | the population an average treatment effect is averaged over |
//! | [`Intervention`], [`Setting`] | one column of a table set to one value, for a counterfactual |
//! | [`PropensityRule`], [`Stabilisation`] | what an estimator does with propensities near 0 or 1, and whether its weights are stabilised |
//! | [`Codes`] | labels as dense `u32` codes in sorted order, and back |
//! | [`Panel`] | the validated unit-and-period key of person-period data |
//! | [`Permutation`] | a reordering of rows, applied to each column alike |
//! | [`day`], [`Day`] | civil dates as `i64` days since 1970-01-01, and one such date |
//! | [`CaseWeights`], [`WeightKind`] | a checked column of case weights and what they mean |
//! | [`check`], [`InputError`] | the input checks every estimator shares |
//! | [`ErrorKind`], [`Classify`], [`Concept`] | what kind of failure an error is, and its stable code |
//! | [`spec!`], [`Specification`] | a method's specification type, and its setters as data |
//!
//! An estimate with its interval, built and printed:
//!
//! ```
//! use epistat_core::prelude::*;
//!
//! let level = Level::confidence(0.95)?;
//! let hr = Estimate::point(0.510)
//!     .with_interval(Some(Interval::new(Some(0.428), Some(0.608), level)))
//!     .with_p_value(Some(4.9e-14))
//!     .with_scale(Scale::Log);
//! assert_eq!(hr.to_string(), "0.510 (95% CI 0.428 to 0.608), p = 4.9e-14");
//! # Ok::<(), InputError>(())
//! ```
//!
//! The [`prelude`] holds the names a first program uses.
//!
//! ## From R
//!
//! | R | epistat |
//! |---|---|
//! | `factor(x)` | `Codes::from_labels(&x)?` |
//! | `levels(f)` | `codes.labels()` |
//! | `as.integer(f)` | `codes.codes()`, counted from 0 |
//! | `nlevels(f)` | `codes.n_codes()` |
//! | `levels(f)[i]` | `codes.label(code)` |
//! | `summary(fit)$coefficients` | `Coefficients`, through `Tidy` |
//!
//! # Conventions
//!
//! Undefined numbers are `None`, never NaN. Units, clusters and strata are
//! `u32` codes, periods and days `i64`. Results are `#[non_exhaustive]` and
//! built through constructors, so that adding a field breaks no caller.
//! Types whose fields must stay consistent with each other ([`Covariance`],
//! [`EventStudy`], [`Codes`], [`Panel`]) keep them private and are checked
//! once, when built.
//!
//! # Options
//!
//! Each method has one specification type, named after it. Its fields are
//! private: `new` takes the choices that have no default, such as an
//! estimand, and a consuming setter named after each field sets the rest.
//! The [`spec!`] macro writes these types; [`spec`](mod@spec) shows one. A
//! specification takes the acceptances of the methods that flag their own
//! results, such as a [`FitPolicy`] for an iterative model, so a refused
//! result comes back as a [`FitError`] unless the caller named what it
//! accepts.

pub mod bootstrap;
pub mod check;
pub mod codes;
pub mod coefficients;
pub mod col;
pub mod covariance;
pub mod curve;
pub mod day;
pub mod diagnostics;
pub mod error;
pub mod estimand;
pub mod estimate;
pub mod estimator;
pub mod event_study;
mod format;
pub mod hypothesis;
pub mod intervention;
pub mod level;
pub mod matrix;
mod packed;
pub mod panel;
pub mod permutation;
pub mod policy;
pub mod probability;
pub mod propensity;
pub mod refusal;
pub mod spec;
pub mod time;
pub mod weights;

pub mod column;
pub mod role;
pub mod table;
pub use codes::{CodeOrder, Coded, Label, Labels};
pub use column::{
    BoolCol, Column, ColumnKind, ColumnValue, DateCol, FactorCol, IntoColumn, PackedOffsets,
    PackedText, SharedText, TextCol, TextMemory,
};
pub use day::Epoch;
pub use role::{Events, Nulls, Role, WeightColumn, Weights};
pub use table::{Table, TableBuilder};

pub use bootstrap::{Bootstrap, Seed};
pub use check::InputError;
pub use codes::Codes;
pub use coefficients::{
    CoefficientError, Coefficients, EffectScale, Glance, Term, TermGroup, TidyRow, VarianceKind,
};
pub use col::{Col, Memory, SharedBits, SharedSlice};
pub use covariance::{Covariance, StandardErrors, Vcov};
pub use curve::{Curve, CurveBuilder, CurveError, CurveRow, Measure, Point};
pub use day::Day;
pub use diagnostics::{Convergence, Diagnostics, SkippedCell};
pub use error::{Classify, Concept, ErrorKind, UnknownConcept};
pub use estimand::Estimand;
pub use estimate::{Contrast, Coverage, Estimate, Interval, Scale};
pub use estimator::{Estimator, Fitted, Predict, Prediction, Tidy};
pub use event_study::EventStudy;
pub use hypothesis::{NullDistribution, Test};
pub use intervention::{Intervention, Setting};
pub use level::Level;
pub use matrix::Matrix;
pub use panel::Panel;
pub use permutation::Permutation;
pub use policy::{
    Acceptances, CellFailure, Concern, FitPolicy, Missing, NonConvergence, OffTable, Separation,
    Solver,
};
pub use probability::{OpenProbability, Probability};
pub use propensity::{PropensityRule, Stabilisation};
pub use refusal::{FitError, Refusal, Refused};
pub use spec::Specification;
pub use time::{Horizon, Per, TimeUnit};
pub use weights::{CaseWeights, WeightKind};

/// The names a first program uses, for `use epistat_core::prelude::*;`:
/// the table, the four traits of a fit, the acceptances, the units and the
/// result types every crate shares.
///
/// Each crate's prelude holds this one and its own types, so a glob import
/// of several crates' preludes names each shared item once.
///
/// ```
/// use epistat_core::prelude::*;
///
/// let level = Level::P95;
/// let codes = Codes::from_labels(&["b", "a", "b"])?;
/// assert_eq!(codes.codes(), &[1, 0, 1]);
/// assert!(level.same_coverage(Level::alpha(0.05)?));
/// let policy = FitPolicy::strict().accept_non_convergence();
/// assert_ne!(policy, FitPolicy::strict());
/// # Ok::<(), InputError>(())
/// ```
pub mod prelude {
    pub use crate::{
        Bootstrap, CaseWeights, CellFailure, Classify, CodeOrder, Codes, CoefficientError,
        Coefficients, Col, Column, Concept, Contrast, Covariance, Coverage, Curve, Day,
        Diagnostics, EffectScale, Epoch, ErrorKind, Estimand, Estimate, Estimator, EventStudy,
        FitError, FitPolicy, Fitted, Glance, Horizon, InputError, Interval, Intervention, Level,
        Matrix, Missing, NonConvergence, NullDistribution, OffTable, OpenProbability, Panel, Per,
        Permutation, Predict, Prediction, Probability, PropensityRule, Refusal, Role, Scale, Seed,
        Separation, Setting, Solver, Stabilisation, StandardErrors, Table, Term, Test, Tidy,
        TidyRow, TimeUnit, VarianceKind, Vcov, WeightKind, Weights, check, day,
    };
}

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
