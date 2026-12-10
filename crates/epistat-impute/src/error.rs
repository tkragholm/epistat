//! The one error of the crate.
//!
//! Invalid input that the shared checks describe, such as a column of the
//! wrong length or a number of data sets of 0, is [`Error::Input`] with the
//! shared [`InputError`]. The input errors that name a column of the data,
//! such as a method that does not apply to its type, have variants of their
//! own. The rest are failures of a regression or a draw on accepted input.
//! [`Classify`] gives a binding the concept and the crate that raised the
//! error.

use epistat_core::{Classify, CoefficientError, Concept, InputError, Refusal, VarianceKind};
use epistat_glm::Error as GlmError;
use epistat_inference::Error as InferenceError;

/// Why an imputation could not be made.
#[non_exhaustive]
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The input cannot be used: a column, mask, method list or predictor
    /// list of the wrong length, no rows or columns, a number of data sets or
    /// iterations of 0, an observed continuous value or a survival time that
    /// is not finite, a status other than 0 and 1.
    #[error(transparent)]
    Input(#[from] InputError),
    /// `input.domain`: an observed binary value is not 0 or 1, or a code lies
    /// outside the levels of its column.
    #[error("column {column}, row {row}: the value is not valid for the column's type")]
    Value {
        /// The column.
        column: usize,
        /// The row.
        row: usize,
    },
    /// `input.domain`: a categorical column has fewer than two levels.
    #[error("column {column} has {levels} levels, at least 2 are needed")]
    Levels {
        /// The column.
        column: usize,
        /// Its number of levels.
        levels: usize,
    },
    /// `input.domain`: a categorical column that is imputed or used as a
    /// predictor has a level that never occurs among its observed values.
    #[error("column {column}: level {level} does not occur among the observed values")]
    EmptyLevel {
        /// The column.
        column: usize,
        /// The level.
        level: usize,
    },
    /// `unsupported.combination`: a column without missing cells has a
    /// method.
    #[error("column {column} has no missing cells but has a method")]
    MethodOnComplete {
        /// The column.
        column: usize,
    },
    /// `unsupported.option`: an incomplete column has no method.
    #[error("column {column} has missing cells but no method")]
    NoMethod {
        /// The column.
        column: usize,
    },
    /// `input.domain`: predictive mean matching is asked for with no donor.
    #[error("column {column}: predictive mean matching needs at least one donor")]
    NoDonors {
        /// The column.
        column: usize,
    },
    /// `input.column_kind`: the method does not apply to the column's type,
    /// such as a logistic regression of a continuous column.
    #[error("column {column}: the method does not apply to the column's type")]
    WrongType {
        /// The column.
        column: usize,
    },
    /// `input.empty`: a column has no observed value.
    #[error("column {column} has no observed value")]
    NothingObserved {
        /// The column.
        column: usize,
    },
    /// `input.domain`: a predictor list names a column that does not exist,
    /// the column itself, or the same column twice.
    #[error("column {column}: predictor {predictor} is not valid")]
    Predictor {
        /// The imputed column.
        column: usize,
        /// The offending predictor.
        predictor: usize,
    },
    /// `input.no_column`: no column has the name given.
    #[error("no column is called {name:?}")]
    UnknownColumn {
        /// The name given.
        name: String,
    },
    /// `input.duplicate`: two columns were given the same name.
    #[error("two columns are called {name:?}")]
    DuplicateName {
        /// The name.
        name: String,
    },
    /// `input.domain`: the visit order does not list each incomplete
    /// column exactly once.
    #[error("the visit order must list each incomplete column once")]
    VisitOrder,
    /// `fit.singular`: a column has too few observed rows for its
    /// regression.
    #[error("column {column}: {observed} observed rows for {parameters} parameters")]
    TooFewObserved {
        /// The column.
        column: usize,
        /// Its observed rows.
        observed: usize,
        /// The parameters of its model, with the intercept.
        parameters: usize,
    },
    /// `input.domain`: a passive function returned a column of the wrong
    /// length or a value that is not finite at a missing cell.
    #[error("column {column}: the passive function returned an invalid column")]
    Passive {
        /// The column.
        column: usize,
    },
    /// `fit.numerical`: the covariance of the coefficients is undefined or
    /// has no Cholesky factor.
    #[error(
        "column {column}: the covariance of the coefficients is undefined or not positive definite"
    )]
    Covariance {
        /// The column.
        column: usize,
    },
    /// The regression of column `column` was refused, as one that did not
    /// converge is; its concept and origin are those of the
    /// [`Refusal`].
    #[error("column {column}: {refusal}")]
    Refused {
        /// The column.
        column: usize,
        /// Why the regression was refused.
        refusal: Box<Refusal>,
    },
    /// `fit.numerical`: a predicted value or a draw was not finite.
    #[error("column {column}: a predicted value is not finite")]
    NotFinite {
        /// The column.
        column: usize,
    },
    /// `fit.numerical`: an analysis function passed to the pooling returned
    /// an error.
    #[error("the analysis of data set {set} failed: {source}")]
    Analysis {
        /// The data set.
        set: usize,
        /// The error.
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    /// `fit.undefined`: the covariance an analysis passed to
    /// the vector pooling returned has an undefined entry.
    #[error("the covariance of the analysis of data set {set} has an undefined entry")]
    UndefinedCovariance {
        /// The data set.
        set: usize,
    },
    /// A regression could not be fitted.
    #[error(transparent)]
    Glm(#[from] GlmError),
    /// A multinomial regression could not be fitted.
    #[error(transparent)]
    Multinom(GlmError),
    /// A random draw was out of range.
    #[error(transparent)]
    Draw(#[from] epistat_rng::Error),
    /// The estimates could not be pooled.
    #[error(transparent)]
    Pooling(Box<InferenceError>),
    /// The fit of data set `set` by [`Imputed::pool_fits`] failed or was
    /// refused; its concept and origin are those of the fit's error.
    ///
    /// [`Imputed::pool_fits`]: crate::Imputed::pool_fits
    #[error("the fit to data set {set} failed: {error}")]
    Fit {
        /// The data set.
        set: usize,
        /// The fit's error.
        error: Box<dyn Classify>,
    },
    /// `input.not_constant`: the fits pooled by [`Imputed::pool_fits`] do
    /// not have the same coefficients, as when a factor level is absent from
    /// one completed data set.
    ///
    /// [`Imputed::pool_fits`]: crate::Imputed::pool_fits
    #[error("the fit to data set {set} has other coefficients than the first")]
    Terms {
        /// The data set.
        set: usize,
    },
    /// A coefficient of a pooled table asked for by name cannot be given;
    /// its concept is the [`CoefficientError`]'s.
    #[error(transparent)]
    Coefficient(#[from] CoefficientError),
    /// `unsupported.option`: a pooled table was asked for with another
    /// variance than the one its fits reported, which is the only one pooled.
    #[error("the fits were pooled with their {pooled} variance; a {asked} variance was asked for")]
    Variance {
        /// The variance asked for.
        asked: VarianceKind,
        /// The variance the fits reported and the pooling used.
        pooled: VarianceKind,
    },
}

impl From<InferenceError> for Error {
    fn from(error: InferenceError) -> Self {
        Self::Pooling(Box::new(error))
    }
}

impl Classify for Error {
    fn code(&self) -> Concept {
        match self {
            Self::Input(error) => error.code(),
            Self::Glm(error) | Self::Multinom(error) => error.code(),
            Self::Draw(error) => error.code(),
            Self::Pooling(error) => error.code(),
            Self::Fit { error, .. } => error.code(),
            Self::Coefficient(error) => error.code(),
            Self::Refused { refusal, .. } => refusal.code(),
            Self::Value { .. }
            | Self::Levels { .. }
            | Self::EmptyLevel { .. }
            | Self::NoDonors { .. }
            | Self::Predictor { .. }
            | Self::VisitOrder
            | Self::Passive { .. } => Concept::Domain,
            Self::MethodOnComplete { .. } => Concept::UnsupportedCombination,
            Self::NoMethod { .. } | Self::Variance { .. } => Concept::UnsupportedOption,
            Self::WrongType { .. } => Concept::ColumnKind,
            Self::NothingObserved { .. } => Concept::Empty,
            Self::UnknownColumn { .. } => Concept::NoColumn,
            Self::DuplicateName { .. } => Concept::Duplicate,
            Self::TooFewObserved { .. } => Concept::Singular,
            Self::Covariance { .. } | Self::NotFinite { .. } | Self::Analysis { .. } => {
                Concept::Numerical
            }
            Self::UndefinedCovariance { .. } => Concept::Undefined,
            Self::Terms { .. } => Concept::NotConstant,
        }
    }

    /// `"epistat-impute"`, or for a wrapped error of another crate or a
    /// refusal the crate that raised it.
    fn origin(&self) -> &'static str {
        match self {
            Self::Glm(error) | Self::Multinom(error) => error.origin(),
            Self::Draw(error) => error.origin(),
            Self::Pooling(error) => error.origin(),
            Self::Fit { error, .. } => error.origin(),
            Self::Coefficient(error) => error.origin(),
            Self::Refused { refusal, .. } => refusal.origin(),
            _ => ORIGIN,
        }
    }
}

/// The crate name every error raised here reports as its origin.
pub(crate) const ORIGIN: &str = "epistat-impute";

impl Error {
    /// The column of the data the error is about, for the errors that name
    /// one: its position among the columns that take part, in the order of
    /// [`Impute::get_columns`](crate::Impute::get_columns) or, when that is
    /// unset, of the table, so that a caller can report it by name.
    ///
    /// ```
    /// use epistat_impute::Error;
    ///
    /// assert_eq!(Error::NoMethod { column: 2 }.column(), Some(2));
    /// assert_eq!(Error::VisitOrder.column(), None);
    /// ```
    #[must_use]
    pub const fn column(&self) -> Option<usize> {
        match self {
            Self::Value { column, .. }
            | Self::Levels { column, .. }
            | Self::EmptyLevel { column, .. }
            | Self::MethodOnComplete { column }
            | Self::NoMethod { column }
            | Self::NoDonors { column }
            | Self::WrongType { column }
            | Self::NothingObserved { column }
            | Self::Predictor { column, .. }
            | Self::TooFewObserved { column, .. }
            | Self::Passive { column }
            | Self::Covariance { column }
            | Self::Refused { column, .. }
            | Self::NotFinite { column } => Some(*column),
            _ => None,
        }
    }
}

/// The result of an imputation step.
pub type Result<T> = std::result::Result<T, Error>;

/// A length check, as [`epistat_core::check::same_length`].
pub(crate) fn length(what: &'static str, expected: usize, found: usize) -> Result<()> {
    Ok(epistat_core::check::same_length(what, expected, found)?)
}

/// A count that must be at least 1.
pub(crate) fn at_least_one(what: &'static str, value: usize) -> Result<()> {
    if value >= 1 {
        Ok(())
    } else {
        Err(Error::Input(InputError::Domain {
            what,
            value: 0.0,
            domain: "at least 1",
            row: None,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Results that carry the error stay small enough to pass by value:
    /// the large payloads are boxed.
    #[test]
    fn the_error_is_small() {
        assert!(
            std::mem::size_of::<Error>() <= 88,
            "{}",
            std::mem::size_of::<Error>()
        );
    }

    #[test]
    fn each_variant_has_its_concept_and_origin() {
        let column = 1;
        let own: Vec<(Error, Concept)> = vec![
            (Error::Value { column, row: 2 }, Concept::Domain),
            (Error::Levels { column, levels: 1 }, Concept::Domain),
            (Error::EmptyLevel { column, level: 0 }, Concept::Domain),
            (
                Error::MethodOnComplete { column },
                Concept::UnsupportedCombination,
            ),
            (Error::NoMethod { column }, Concept::UnsupportedOption),
            (Error::NoDonors { column }, Concept::Domain),
            (Error::WrongType { column }, Concept::ColumnKind),
            (Error::NothingObserved { column }, Concept::Empty),
            (
                Error::Predictor {
                    column,
                    predictor: 1,
                },
                Concept::Domain,
            ),
            (
                Error::UnknownColumn { name: "age".into() },
                Concept::NoColumn,
            ),
            (
                Error::DuplicateName { name: "age".into() },
                Concept::Duplicate,
            ),
            (Error::VisitOrder, Concept::Domain),
            (
                Error::TooFewObserved {
                    column,
                    observed: 2,
                    parameters: 3,
                },
                Concept::Singular,
            ),
            (Error::Passive { column }, Concept::Domain),
            (Error::Covariance { column }, Concept::Numerical),
            (Error::NotFinite { column }, Concept::Numerical),
            (
                Error::Analysis {
                    set: 0,
                    source: "failed".into(),
                },
                Concept::Numerical,
            ),
            (Error::UndefinedCovariance { set: 1 }, Concept::Undefined),
            (Error::Terms { set: 1 }, Concept::NotConstant),
            (
                Error::Variance {
                    asked: VarianceKind::Robust,
                    pooled: VarianceKind::ModelBased,
                },
                Concept::UnsupportedOption,
            ),
        ];
        for (error, concept) in &own {
            assert_eq!(error.code(), *concept, "{error:?}");
            assert_eq!(error.origin(), ORIGIN, "{error:?}");
        }
        let errors: Vec<Error> = own.into_iter().map(|(error, _)| error).collect();
        epistat_testkit::assert_concepts_documented(include_str!("error.rs"), &errors);
        assert_eq!(
            Error::from(InputError::Empty { what: "columns" }).code(),
            Concept::Empty
        );
        let multinom = Error::Multinom(GlmError::Singular);
        assert_eq!(multinom.code(), Concept::Singular);
        assert_eq!(multinom.origin(), "epistat-glm");
        let refused = Error::Refused {
            column,
            refusal: Box::new(Refusal::new(
                epistat_core::Concern::NonConvergence,
                "epistat-glm",
                epistat_core::Diagnostics::new(epistat_core::Acceptances::none())
                    .with_convergence(false, 25),
            )),
        };
        assert_eq!(refused.code(), Concept::NotConverged);
        assert_eq!(refused.origin(), "epistat-glm");
        assert_eq!(refused.column(), Some(column));
        assert_eq!(
            at_least_one("m", 0).map_err(|e| e.code()),
            Err(Concept::Domain)
        );
        assert_eq!(
            length("z", 2, 3).map_err(|e| e.code()),
            Err(Concept::Length)
        );
    }
}
