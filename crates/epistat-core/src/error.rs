//! What kind of failure an error is, the concept it names, and the crate it
//! comes from.
//!
//! Every epistat crate has one error enum, and every one of them implements
//! [`Classify`]. A Rust caller matches on the typed variants. A binding, a
//! test or a log reads three things that are the same in every crate:
//!
//! - the [`code`](Classify::code), a [`Concept`] from the one list below, so
//!   a fit that did not converge is `fit.not_converged` whether it is a Cox
//!   model or a logistic regression;
//! - the [`kind`](Classify::kind), which follows from the concept and
//!   decides the host language's exception or condition class;
//! - the [`origin`](Classify::origin), the crate that raised it, such as
//!   `"epistat-glm"`.
//!
//! # The concepts
//!
//! | code | kind | meaning |
//! |---|---|---|
//! | `input.length` | input | an argument or column has the wrong number of rows |
//! | `input.empty` | input | no rows where at least one is needed, or fewer rows, clusters or groups than the method needs |
//! | `input.missing` | input | a null in a column whose role gives nulls no meaning |
//! | `input.not_finite` | input | NaN or an infinity |
//! | `input.domain` | input | a value outside the set it must lie in |
//! | `input.unsorted` | input | rows out of the order the method needs |
//! | `input.duplicate` | input | a repeated key or name |
//! | `input.not_constant` | input | a value that changes within a unit where it must not |
//! | `input.no_column` | input | a role names a column the table does not have |
//! | `input.column_kind` | input | a column of a kind its role cannot read |
//! | `input.role` | input | a required role was not set |
//! | `fit.not_converged` | refused | the fit did not converge |
//! | `fit.separation` | refused | separation, or a monotone likelihood |
//! | `fit.cells_failed` | refused | cells of an estimate failed or were refused |
//! | `fit.almost_solved` | refused | a program ended almost, not fully, solved |
//! | `fit.limit_reached` | refused | a search stopped at a node or time limit before proving its solution optimal |
//! | `fit.off_table` | refused | follow-up time lies off a rate table |
//! | `fit.undefined` | undefined | the whole estimand is undefined, as with no events or no treated units |
//! | `fit.singular` | numerical | a singular or aliased system |
//! | `fit.infeasible` | numerical | a program with no feasible point |
//! | `fit.numerical` | numerical | the computation broke down on accepted input, as a value that overflowed, a NaN mid-search or a search direction that does not descend |
//! | `unsupported.option` | unsupported | an option the method does not offer for this input |
//! | `unsupported.combination` | unsupported | options that cannot be combined |
//!
//! The six `refused` concepts are the refusals of the acceptance rule: the
//! method found that the number it was about to return cannot be trusted,
//! and the caller may accept it by an option that names the concern (see
//! [`crate::policy`]).
//!
//! Codes are part of the API. A code once released keeps its meaning, and a
//! new concept is added to this list, not invented in a crate. A variant
//! that wraps a lower crate's error reports that error's code, and its
//! origin is the crate that raised it.
//!
//! # Which concept a failure is
//!
//! Each kind of failure has one concept in every crate, and each variant of
//! a crate's error names one concept, or several only where its payload
//! says which. The rules, in the order to apply them:
//!
//! - A non-convergence, separation, failed cells, an almost solved
//!   program, a search stopped at a limit or time off a rate table, where
//!   the method has a result to return, is a refusal:
//!   [`FitError::Refused`](crate::FitError) with the result inside, coded
//!   by [`Refusal::code`](crate::Refusal::code). A crate's error carries it
//!   as its `Refused` variant, not as a variant of its own. The refusal of
//!   an inner fit, such as a nuisance model, travels as that fit's
//!   refusal, with its code.
//! - An inner step that does not converge and has no result to return, as
//!   a starting fit, a profile step or a series inside a distribution
//!   function, is a failure, `FitError::Failed`, coded `fit.not_converged`.
//!   A search that a node, pivot or time limit stopped before it found
//!   anything is coded `fit.limit_reached` in the same way.
//! - A numerical breakdown on accepted input, such as a search direction
//!   that does not descend, an overflow or a NaN mid-computation, is
//!   `fit.numerical`.
//! - A NaN or an infinity in the caller's input is `input.not_finite`; one
//!   that arises in the computation is `fit.numerical`. A non-finite number
//!   is never `fit.undefined`.
//! - Too few rows, clusters or groups for the method is `input.empty`. An
//!   empty group that the estimand itself needs, as no events, no
//!   person-time, no treated or no comparison units, is `fit.undefined`.
//! - A singular, aliased, rank-deficient, collinear or ill-conditioned
//!   system, of the model or of a covariance, is `fit.singular`.
//! - An option the method does not offer, alone or for this input, is
//!   `unsupported.option`; two or more options that each work alone but
//!   not together are `unsupported.combination`. A crate whose one
//!   `Unsupported` variant covers both says which by its payload.
//! - A role whose column is missing, of the wrong kind or not set is
//!   `input.no_column`, `input.column_kind` or `input.role`, through
//!   [`InputError`](crate::InputError), never restated in a crate's own
//!   variant.

use core::fmt;
use core::str::FromStr;

/// What kind of failure an error is.
///
/// A binding maps the kinds to its own classes: Python's `ValueError` for
/// [`Input`](Self::Input) and `RuntimeError` subclasses for the others, R's
/// condition classes in the same way.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum ErrorKind {
    /// The caller's input cannot be used: a wrong length, a value outside its
    /// domain, unsorted or repeated keys, a missing column or role. The same
    /// call with other input can succeed.
    Input,
    /// The method computed a result and refuses to return it as trusted: no
    /// convergence, separation, failed cells. The error carries the result,
    /// and an option that names the concern accepts it.
    Refused,
    /// The estimand as a whole is undefined for this input, as a rate with no
    /// person-time.
    Undefined,
    /// The input was accepted, and the computation failed on it: a singular
    /// or aliased system, an infeasible program, an arithmetic breakdown.
    Numerical,
    /// The combination of options asks for something the method does not do.
    Unsupported,
}

impl ErrorKind {
    /// The kind as a lower-case word: `"input"`, `"refused"`, `"undefined"`,
    /// `"numerical"` or `"unsupported"`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Input => "input",
            Self::Refused => "refused",
            Self::Undefined => "undefined",
            Self::Numerical => "numerical",
            Self::Unsupported => "unsupported",
        }
    }
}

impl fmt::Display for ErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One failure, named the same way in every crate.
///
/// The documentation of [`crate::error`] lists every concept with its kind.
/// A concept serialises as its code, such as `"fit.not_converged"`.
///
/// ```
/// use epistat_core::{Concept, ErrorKind};
///
/// let concept: Concept = "fit.separation".parse().expect("a code on the list");
/// assert_eq!(concept, Concept::Separation);
/// assert_eq!(concept.kind(), ErrorKind::Refused);
/// assert_eq!(Concept::NoColumn.to_string(), "input.no_column");
/// assert!("glm.not_converged".parse::<Concept>().is_err());
/// ```
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Concept {
    /// `input.length`: an argument or column has the wrong number of rows.
    #[cfg_attr(feature = "serde", serde(rename = "input.length"))]
    Length,
    /// `input.empty`: no rows where at least one is needed, or fewer rows,
    /// clusters or groups than the method needs.
    #[cfg_attr(feature = "serde", serde(rename = "input.empty"))]
    Empty,
    /// `input.missing`: a null in a column whose role gives nulls no meaning.
    #[cfg_attr(feature = "serde", serde(rename = "input.missing"))]
    Missing,
    /// `input.not_finite`: NaN or an infinity.
    #[cfg_attr(feature = "serde", serde(rename = "input.not_finite"))]
    NotFinite,
    /// `input.domain`: a value outside the set it must lie in.
    #[cfg_attr(feature = "serde", serde(rename = "input.domain"))]
    Domain,
    /// `input.unsorted`: rows out of the order the method needs.
    #[cfg_attr(feature = "serde", serde(rename = "input.unsorted"))]
    Unsorted,
    /// `input.duplicate`: a repeated key or name.
    #[cfg_attr(feature = "serde", serde(rename = "input.duplicate"))]
    Duplicate,
    /// `input.not_constant`: a value that changes within a unit where it must
    /// not.
    #[cfg_attr(feature = "serde", serde(rename = "input.not_constant"))]
    NotConstant,
    /// `input.no_column`: a role names a column the table does not have.
    #[cfg_attr(feature = "serde", serde(rename = "input.no_column"))]
    NoColumn,
    /// `input.column_kind`: a column of a kind its role cannot read.
    #[cfg_attr(feature = "serde", serde(rename = "input.column_kind"))]
    ColumnKind,
    /// `input.role`: a required role was not set.
    #[cfg_attr(feature = "serde", serde(rename = "input.role"))]
    Role,
    /// `fit.not_converged`: the fit did not converge.
    #[cfg_attr(feature = "serde", serde(rename = "fit.not_converged"))]
    NotConverged,
    /// `fit.separation`: separation in a binary model, or a monotone
    /// likelihood in a survival model.
    #[cfg_attr(feature = "serde", serde(rename = "fit.separation"))]
    Separation,
    /// `fit.cells_failed`: cells of an estimate failed or were refused.
    #[cfg_attr(feature = "serde", serde(rename = "fit.cells_failed"))]
    CellsFailed,
    /// `fit.almost_solved`: a program ended almost, not fully, solved.
    #[cfg_attr(feature = "serde", serde(rename = "fit.almost_solved"))]
    AlmostSolved,
    /// `fit.limit_reached`: a search stopped at a node or time limit before
    /// proving its solution optimal.
    #[cfg_attr(feature = "serde", serde(rename = "fit.limit_reached"))]
    LimitReached,
    /// `fit.off_table`: follow-up time lies off a rate table.
    #[cfg_attr(feature = "serde", serde(rename = "fit.off_table"))]
    OffTable,
    /// `fit.undefined`: the whole estimand is undefined, as with no events or
    /// zero expected.
    #[cfg_attr(feature = "serde", serde(rename = "fit.undefined"))]
    Undefined,
    /// `fit.singular`: a singular or aliased system.
    #[cfg_attr(feature = "serde", serde(rename = "fit.singular"))]
    Singular,
    /// `fit.infeasible`: a program with no feasible point.
    #[cfg_attr(feature = "serde", serde(rename = "fit.infeasible"))]
    Infeasible,
    /// `fit.numerical`: the computation broke down on accepted input, as a
    /// value that overflowed, a NaN mid-search or a search direction that
    /// does not descend.
    #[cfg_attr(feature = "serde", serde(rename = "fit.numerical"))]
    Numerical,
    /// `unsupported.option`: an option the method does not offer for this
    /// input.
    #[cfg_attr(feature = "serde", serde(rename = "unsupported.option"))]
    UnsupportedOption,
    /// `unsupported.combination`: options that cannot be combined.
    #[cfg_attr(feature = "serde", serde(rename = "unsupported.combination"))]
    UnsupportedCombination,
}

impl Concept {
    /// Every concept, in the order of the list in [`crate::error`].
    pub const ALL: [Self; 23] = [
        Self::Length,
        Self::Empty,
        Self::Missing,
        Self::NotFinite,
        Self::Domain,
        Self::Unsorted,
        Self::Duplicate,
        Self::NotConstant,
        Self::NoColumn,
        Self::ColumnKind,
        Self::Role,
        Self::NotConverged,
        Self::Separation,
        Self::CellsFailed,
        Self::AlmostSolved,
        Self::LimitReached,
        Self::OffTable,
        Self::Undefined,
        Self::Singular,
        Self::Infeasible,
        Self::Numerical,
        Self::UnsupportedOption,
        Self::UnsupportedCombination,
    ];

    /// The code, such as `"input.length"`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Length => "input.length",
            Self::Empty => "input.empty",
            Self::Missing => "input.missing",
            Self::NotFinite => "input.not_finite",
            Self::Domain => "input.domain",
            Self::Unsorted => "input.unsorted",
            Self::Duplicate => "input.duplicate",
            Self::NotConstant => "input.not_constant",
            Self::NoColumn => "input.no_column",
            Self::ColumnKind => "input.column_kind",
            Self::Role => "input.role",
            Self::NotConverged => "fit.not_converged",
            Self::Separation => "fit.separation",
            Self::CellsFailed => "fit.cells_failed",
            Self::AlmostSolved => "fit.almost_solved",
            Self::LimitReached => "fit.limit_reached",
            Self::OffTable => "fit.off_table",
            Self::Undefined => "fit.undefined",
            Self::Singular => "fit.singular",
            Self::Infeasible => "fit.infeasible",
            Self::Numerical => "fit.numerical",
            Self::UnsupportedOption => "unsupported.option",
            Self::UnsupportedCombination => "unsupported.combination",
        }
    }

    /// The kind of failure the concept is.
    #[must_use]
    pub const fn kind(self) -> ErrorKind {
        match self {
            Self::Length
            | Self::Empty
            | Self::Missing
            | Self::NotFinite
            | Self::Domain
            | Self::Unsorted
            | Self::Duplicate
            | Self::NotConstant
            | Self::NoColumn
            | Self::ColumnKind
            | Self::Role => ErrorKind::Input,
            Self::NotConverged
            | Self::Separation
            | Self::CellsFailed
            | Self::AlmostSolved
            | Self::LimitReached
            | Self::OffTable => ErrorKind::Refused,
            Self::Undefined => ErrorKind::Undefined,
            Self::Singular | Self::Infeasible | Self::Numerical => ErrorKind::Numerical,
            Self::UnsupportedOption | Self::UnsupportedCombination => ErrorKind::Unsupported,
        }
    }
}

impl fmt::Display for Concept {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A code that is not on the list of [`Concept`]s.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnknownConcept(pub String);

impl fmt::Display for UnknownConcept {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} is not an epistat error code", self.0)
    }
}

impl std::error::Error for UnknownConcept {}

impl FromStr for Concept {
    type Err = UnknownConcept;

    fn from_str(code: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|concept| concept.as_str() == code)
            .ok_or_else(|| UnknownConcept(code.to_owned()))
    }
}

/// The concept, kind and origin of an error, what a binding reads.
///
/// An implementor is an error that can cross threads and be kept, so a
/// binding or a test can take `&dyn Classify`, print it and walk its
/// [`source`](std::error::Error::source) chain without knowing the crate.
/// It implements [`code`](Self::code) and [`origin`](Self::origin); the
/// kind follows from the code.
///
/// ```
/// use epistat_core::{Classify, InputError};
///
/// fn describe(error: &dyn Classify) -> String {
///     format!("{} ({}, {}): {error}", error.code(), error.kind(), error.origin())
/// }
///
/// let error = InputError::Empty { what: "time" };
/// assert_eq!(describe(&error), "input.empty (input, epistat-core): time is empty");
/// ```
pub trait Classify: std::error::Error + Send + Sync + 'static {
    /// The concept this error names.
    fn code(&self) -> Concept;

    /// The crate that raised the error, such as `"epistat-glm"`. A variant
    /// that wraps a lower crate's error gives that crate.
    fn origin(&self) -> &'static str;

    /// What kind of failure this is, the kind of its [`code`](Self::code).
    fn kind(&self) -> ErrorKind {
        self.code().kind()
    }
}
