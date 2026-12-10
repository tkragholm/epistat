//! The one error of the crate.

use epistat_core::{Classify, Concept, InputError};

/// Why a solve, a product over a design, a basis or a design refused its
/// input or failed.
///
/// Each variant's documentation starts with its [`Concept`], the code
/// [`Classify::code`] returns.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum Error {
    /// The code of the wrapped error: the input cannot be used, such as a
    /// matrix that is not square, a right-hand side, weight or group column
    /// of the wrong length, a weight that is negative or not finite, a knot
    /// that is not finite or out of order, or a design's column that is
    /// missing, of the wrong kind or null.
    #[error(transparent)]
    Input(#[from] InputError),
    /// `fit.singular`: no attempted factorisation gave a finite solution:
    /// the matrix is singular to working precision or is not positive
    /// definite for a Cholesky-only sequence. A ridge, a sequence with a
    /// pivoting method or dropping a collinear column may help.
    #[error(
        "no factorisation gave a finite solution: the matrix is singular to working precision; \
         drop a collinear column, add a ridge, or try a pivoting method"
    )]
    Singular,
    /// `input.empty`: a solve was given no attempts to try.
    #[error("no factorisation to attempt: the list of attempts is empty")]
    NoAttempts,
    /// `fit.singular`: the solution was found, but the reciprocal condition
    /// number of the matrix is below the limit asked for, so it has lost the
    /// digits the limit demands.
    #[error(
        "the matrix is ill conditioned: reciprocal condition number {rcond:e} is below {limit:e}"
    )]
    IllConditioned {
        /// The estimated reciprocal condition number.
        rcond: f64,
        /// The smallest reciprocal condition number accepted.
        limit: f64,
    },
    /// `input.domain`: the boundary knots are not finite, or the lower is
    /// not below the upper.
    #[error("the boundary knots must be finite with lower below upper")]
    Boundary,
    /// `input.domain`: an internal knot is not strictly inside the boundary.
    #[error("the internal knots must lie strictly inside the boundary")]
    OutsideBoundary,
    /// `input.domain`: fewer than three knots were given for a restricted
    /// cubic spline, or fewer were asked for.
    #[error("a restricted cubic spline needs at least three knots")]
    TooFewKnots,
    /// `input.empty`: the sample has too few values to place knots.
    #[error("too few observations to place the knots")]
    TooFewObservations,
    /// `input.domain`: fewer than three distinct knots can be placed.
    #[error("fewer than three distinct knots can be placed")]
    TooFewDistinct,
    /// The code of the wrapped error, raised while a design coded the
    /// variable `variable`.
    #[error("{variable}: {error}")]
    InVariable {
        /// The variable, a column of the table.
        variable: String,
        /// What went wrong.
        error: Box<Error>,
    },
    /// `input.column_kind`: a variable's column holds integers, which can be
    /// a number or a code, and the terms do not say which.
    #[error(
        "the column \"{variable}\" holds integers; say whether it is numeric or a factor"
    )]
    Ambiguous {
        /// The variable.
        variable: String,
    },
    /// `input.duplicate`: the terms give one variable two codings, such as
    /// a factor with two reference levels, or a number and a spline.
    #[error("the terms code the variable \"{variable}\" in two ways")]
    Conflicting {
        /// The variable.
        variable: String,
    },
    /// `input.duplicate`: a term is given twice, or two columns of a design
    /// have one name.
    #[error("the design has \"{name}\" twice")]
    Duplicate {
        /// The term's label or the column's name.
        name: String,
    },
    /// `input.domain`: an interaction names fewer than two variables, or one
    /// variable twice.
    #[error("the interaction {label} needs two or more distinct variables")]
    Interaction {
        /// The interaction's label.
        label: String,
    },
    /// `input.domain`: a factor's reference level is not one of its levels.
    #[error("the reference level \"{level}\" is not a level; the levels are {levels}")]
    NoSuchLevel {
        /// The reference level asked for.
        level: String,
        /// The levels, separated by commas.
        levels: String,
    },
    /// `input.domain`: a factor has one level, so it has no contrast.
    #[error("the factor has one level, \"{level}\", and nothing to contrast it with")]
    OneLevel {
        /// The level.
        level: String,
    },
    /// `input.domain`: new data holds a level the design did not see, which
    /// has no column and no coefficient.
    #[error("the level \"{level}\" was not in the data the design was built on")]
    UnseenLevel {
        /// The level.
        level: String,
    },
    /// `unsupported.combination`: a knot rule that the spline does not take,
    /// such as Harrell's rule for a natural spline.
    #[error("{spline} does not place knots by {rule}")]
    KnotRule {
        /// The kind of spline.
        spline: &'static str,
        /// The rule asked for.
        rule: &'static str,
    },
    /// `fit.singular`: a column of a design whose intercept is absorbed by
    /// the model, as in a Cox model, is constant, so it is aliased with the
    /// baseline and has no coefficient.
    #[error(
        "the column {name} is constant, and a model without an intercept column cannot \
         estimate it; drop the term or the rows that make it constant"
    )]
    Constant {
        /// The column's name.
        name: String,
    },
}

impl Error {
    /// The same error, raised while coding the variable `variable`.
    pub(crate) fn in_variable(self, variable: &str) -> Self {
        match self {
            Self::InVariable { .. } | Self::Ambiguous { .. } | Self::Conflicting { .. } => self,
            other => Self::InVariable {
                variable: variable.to_owned(),
                error: Box::new(other),
            },
        }
    }
}

impl Classify for Error {
    fn code(&self) -> Concept {
        match self {
            Self::Input(error) => error.code(),
            Self::InVariable { error, .. } => error.code(),
            Self::Singular | Self::IllConditioned { .. } | Self::Constant { .. } => {
                Concept::Singular
            }
            Self::NoAttempts | Self::TooFewObservations => Concept::Empty,
            Self::Boundary
            | Self::OutsideBoundary
            | Self::TooFewKnots
            | Self::TooFewDistinct
            | Self::Interaction { .. }
            | Self::NoSuchLevel { .. }
            | Self::OneLevel { .. }
            | Self::UnseenLevel { .. } => Concept::Domain,
            Self::Ambiguous { .. } => Concept::ColumnKind,
            Self::Conflicting { .. } | Self::Duplicate { .. } => Concept::Duplicate,
            Self::KnotRule { .. } => Concept::UnsupportedCombination,
        }
    }

    fn origin(&self) -> &'static str {
        "epistat-linalg"
    }
}

/// Checks that there is one weight per row and that each is finite and not
/// negative. Zero is a valid weight.
pub(crate) fn check_weights(weights: &[f64], rows: usize) -> Result<(), Error> {
    check_length("weights", weights.len(), rows)?;
    weight_error(weights).map_or(Ok(()), Err)
}

/// The error of the first weight that is negative or not finite, if any:
/// [`InputError::NotFinite`] for NaN or an infinity, [`InputError::Domain`]
/// for a negative weight. The products over a design refuse their weights
/// with it, and a caller that checks weights itself can return the same
/// error.
#[must_use]
pub fn weight_error(weights: &[f64]) -> Option<Error> {
    let row = weights.iter().position(|&w| !(w.is_finite() && w >= 0.0))?;
    let value = weights[row];
    Some(Error::Input(if value.is_finite() {
        InputError::Domain {
            what: "weights",
            value,
            domain: "[0, inf)",
            row: None,
        }
    } else {
        InputError::NotFinite {
            what: "weights",
            row,
            column: None,
        }
    }))
}

pub(crate) const fn check_length(
    what: &'static str,
    got: usize,
    expected: usize,
) -> Result<(), Error> {
    if got == expected {
        Ok(())
    } else {
        Err(Error::Input(InputError::Length {
            what,
            expected,
            found: got,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use epistat_core::{Concept, ErrorKind};

    #[test]
    fn errors_name_their_documented_concepts() {
        let s = String::from;
        let cases = [
            (Error::Singular, Concept::Singular),
            (Error::NoAttempts, Concept::Empty),
            (
                Error::IllConditioned {
                    rcond: 1e-17,
                    limit: 2.2e-16,
                },
                Concept::Singular,
            ),
            (Error::Boundary, Concept::Domain),
            (Error::OutsideBoundary, Concept::Domain),
            (Error::TooFewKnots, Concept::Domain),
            (Error::TooFewObservations, Concept::Empty),
            (Error::TooFewDistinct, Concept::Domain),
            (Error::Ambiguous { variable: s("x") }, Concept::ColumnKind),
            (Error::Conflicting { variable: s("x") }, Concept::Duplicate),
            (Error::Duplicate { name: s("x") }, Concept::Duplicate),
            (Error::Interaction { label: s("x:x") }, Concept::Domain),
            (
                Error::NoSuchLevel {
                    level: s("c"),
                    levels: s("a, b"),
                },
                Concept::Domain,
            ),
            (Error::OneLevel { level: s("a") }, Concept::Domain),
            (Error::UnseenLevel { level: s("c") }, Concept::Domain),
            (
                Error::KnotRule {
                    spline: "natural spline",
                    rule: "Harrell's rule",
                },
                Concept::UnsupportedCombination,
            ),
            (Error::Constant { name: s("x") }, Concept::Singular),
            (
                Error::Singular.in_variable("age"),
                Concept::Singular,
            ),
        ];
        epistat_testkit::assert_concepts(&cases);
        let errors: Vec<Error> = cases.iter().map(|(error, _)| error.clone()).collect();
        epistat_testkit::assert_concepts_documented(include_str!("error.rs"), &errors);
        epistat_testkit::assert_origin("epistat-linalg", &errors);
        assert_eq!(Error::Singular.kind(), ErrorKind::Numerical);
        assert_eq!(Error::NoAttempts.kind(), ErrorKind::Input);
        let weight = weight_error(&[1.0, -2.0]).unwrap();
        assert_eq!(
            (weight.kind(), weight.code()),
            (ErrorKind::Input, Concept::Domain)
        );
        assert_eq!(
            weight_error(&[1.0, f64::NAN]),
            Some(Error::Input(InputError::NotFinite {
                what: "weights",
                row: 1,
                column: None
            }))
        );
        assert_eq!(weight_error(&[0.0, 1.0]), None);
    }

    /// Crates that wrap this error stay under clippy's 128-byte
    /// `result_large_err` threshold.
    #[test]
    fn the_error_stays_small() {
        assert!(size_of::<Error>() <= 80, "{}", size_of::<Error>());
    }
}
