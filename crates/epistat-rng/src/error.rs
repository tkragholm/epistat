//! The error of the draws that take parameters, and of the fold assignment.

use std::fmt;

use epistat_core::{Classify, Concept, InputError};

/// Why a draw or a fold assignment was refused.
///
/// Every refusal is an input outside its range, so the one variant wraps the
/// [`InputError`] that says which input and why. No draw is taken before the
/// check, so a refused call leaves the stream where it was.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    /// A parameter outside the range of its distribution, or a column of the
    /// wrong length.
    Input(InputError),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Input(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Input(error) => Some(error),
        }
    }
}

impl From<InputError> for Error {
    fn from(error: InputError) -> Self {
        Self::Input(error)
    }
}

impl Classify for Error {
    fn code(&self) -> Concept {
        match self {
            Self::Input(error) => error.code(),
        }
    }

    /// `"epistat-rng"`: the input was checked here, whichever crate defines
    /// its error type.
    fn origin(&self) -> &'static str {
        "epistat-rng"
    }
}
