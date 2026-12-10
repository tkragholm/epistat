//! The one error of the crate.
//!
//! Every check runs before any computation, so an error means nothing was
//! computed. A slice of the wrong length, a symbol or label outside its range
//! or a negative weight is [`Error::Input`] with the shared [`InputError`], as
//! in every other epistat crate. Input that is well formed but breaks a
//! function's own contract, such as a number of types the sequences cannot
//! fill, has a variant of its own. [`Classify`] gives a binding the shared
//! concept code and the crate that raised the error.

use epistat_core::{Classify, Concept, FitError, InputError, Refusal, check};

/// The crate an error of this crate comes from.
pub(crate) const ORIGIN: &str = "epistat-sequences";

/// Why a function refused its input.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The shared input codes (`input.*`): input the function cannot take: slices of different lengths, a symbol
    /// outside the alphabet, a cost table that is not dense, a negative weight,
    /// a cluster label outside the clusters declared, a panel without length
    /// or alphabet, or more sequences than 32-bit positions can number.
    #[error(transparent)]
    Input(#[from] InputError),
    /// `input.length`: `found` values do not divide into rows of `width`: encoded symbols into
    /// sequences of a common length, or replicate weights into replicates of
    /// one weight per sequence.
    #[error("{what}: {found} values do not divide into rows of {width}")]
    Ragged {
        /// The argument.
        what: &'static str,
        /// The number of values given.
        found: usize,
        /// The length of a row.
        width: usize,
    },
    /// `input.domain`: a fit asked for no restart.
    #[error("a fit needs at least one restart")]
    NoRestarts,
    /// `input.domain`: a fit asked for `k` types from `sequences` distinct
    /// sequences: none, or
    /// more types than sequences.
    #[error("asked for {k} types from {sequences} distinct sequences")]
    Types {
        /// The types asked for.
        k: usize,
        /// The distinct sequences there are.
        sequences: usize,
    },
    /// `input.empty`: no sequence has a positive weight, so there is
    /// nothing to draw from.
    #[error("no sequence has a positive weight; there is nothing to draw from")]
    NoPositiveWeight,
    /// `unsupported.combination`: a [`SequenceSet`](crate::SequenceSet) that
    /// carries a cost table was given to a function that reads its costs from
    /// the [`Distance`](crate::Distance); give the table as
    /// `Distance::DynamicHamming { costs: Costs::Given(table) }`.
    #[error(
        "the sequence set carries a cost table, which this function does not read; give the costs on the distance"
    )]
    CostsOnSet,
    /// `input.domain`: a distance name other than `"dhd"`,
    /// `"hamming"` and `"om"`.
    #[error("unknown distance {name:?}; choose from \"dhd\", \"hamming\" and \"om\"")]
    UnknownDistance {
        /// The name given.
        name: String,
    },
    /// `input.domain`: a state label that is not in the
    /// [`Alphabet`](crate::Alphabet).
    #[error("state {label:?} at position {row} is not in the alphabet")]
    UnknownState {
        /// The label given.
        label: String,
        /// Its position in the states encoded.
        row: usize,
    },
    /// `input.duplicate`: an [`Alphabet`](crate::Alphabet) names a
    /// state twice, so the label would have two ranks.
    #[error("the alphabet names state {label:?} twice")]
    DuplicateState {
        /// The repeated label.
        label: String,
    },
    /// A fixed-point sum of weights met a term or reached a total it cannot
    /// hold, with the code of `epistat-stats`.
    #[error(transparent)]
    Sum(epistat_stats::Error),
    /// A k-medoids fit that did not converge was refused, and the caller
    /// passed the refusal on with `?`. The code is that of the [`Refusal`],
    /// `fit.not_converged`.
    #[error(transparent)]
    Refused(Refusal),
}

impl From<Refusal> for Error {
    fn from(refusal: Refusal) -> Self {
        Self::Refused(refusal)
    }
}

impl<F> From<FitError<F, Error>> for Error {
    fn from(error: FitError<F, Error>) -> Self {
        error.into_error()
    }
}

impl Classify for Error {
    fn code(&self) -> Concept {
        match self {
            Self::Input(error) => error.code(),
            Self::Ragged { .. } => Concept::Length,
            Self::Types { .. }
            | Self::UnknownDistance { .. }
            | Self::UnknownState { .. }
            | Self::NoRestarts => Concept::Domain,
            Self::NoPositiveWeight => Concept::Empty,
            Self::CostsOnSet => Concept::UnsupportedCombination,
            Self::DuplicateState { .. } => Concept::Duplicate,
            Self::Sum(error) => error.code(),
            Self::Refused(refusal) => refusal.code(),
        }
    }

    /// `"epistat-sequences"`, or `"epistat-stats"` for a fixed-point sum it
    /// refused.
    fn origin(&self) -> &'static str {
        match self {
            Self::Sum(error) => error.origin(),
            Self::Refused(refusal) => refusal.origin(),
            _ => ORIGIN,
        }
    }
}

/// The error of a count `what` of 0 where at least 1 is needed.
pub(crate) const fn positive(what: &'static str) -> InputError {
    InputError::Domain {
        what,
        value: 0.0,
        domain: "at least 1",
        row: None,
    }
}

/// `found` equals `expected`, or [`InputError::Length`].
pub(crate) fn length(what: &'static str, expected: usize, found: usize) -> Result<(), Error> {
    Ok(check::same_length(what, expected, found)?)
}

/// A rank `value` below `limit`, or [`InputError::Domain`].
pub(crate) fn below(
    what: &'static str,
    value: usize,
    limit: usize,
    domain: &'static str,
) -> Result<(), Error> {
    if value < limit {
        Ok(())
    } else {
        #[expect(clippy::cast_precision_loss, reason = "the value is reported only")]
        Err(InputError::Domain {
            what,
            value: value as f64,
            domain,
            row: None,
        }
        .into())
    }
}

/// Every symbol rank is below `alphabet`, or [`InputError::Domain`] with the
/// first that is not.
pub(crate) fn check_symbols(
    what: &'static str,
    symbols: &[u8],
    alphabet: usize,
) -> Result<(), Error> {
    match symbols.iter().find(|&&rank| usize::from(rank) >= alphabet) {
        None => Ok(()),
        Some(&rank) => Err(InputError::Domain {
            what,
            value: f64::from(rank),
            domain: "below the alphabet size",
            row: None,
        }
        .into()),
    }
}

/// Every weight is finite and not negative, or the error of the first that is
/// not.
pub(crate) fn weights(what: &'static str, values: &[f64]) -> Result<(), Error> {
    for (row, &value) in values.iter().enumerate() {
        if !value.is_finite() {
            return Err(InputError::NotFinite {
                what,
                row,
                column: None,
            }
            .into());
        }
        if value < 0.0 {
            return Err(InputError::Domain {
                what,
                value,
                domain: "[0, inf)",
                row: None,
            }
            .into());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn every_variant() -> Vec<Error> {
        vec![
            Error::Ragged {
                what: "x",
                found: 3,
                width: 2,
            },
            Error::NoRestarts,
            Error::Types { k: 0, sequences: 1 },
            Error::NoPositiveWeight,
            Error::CostsOnSet,
            Error::UnknownDistance {
                name: String::new(),
            },
            Error::UnknownState {
                label: String::new(),
                row: 0,
            },
            Error::DuplicateState {
                label: String::new(),
            },
        ]
    }

    #[test]
    fn errors_name_their_documented_concepts() {
        let concepts = [
            Concept::Length,
            Concept::Domain,
            Concept::Domain,
            Concept::Empty,
            Concept::UnsupportedCombination,
            Concept::Domain,
            Concept::Domain,
            Concept::Duplicate,
        ];
        let cases: Vec<(Error, Concept)> = every_variant().into_iter().zip(concepts).collect();
        assert_eq!(cases.len(), every_variant().len());
        epistat_testkit::assert_concepts(&cases);
        epistat_testkit::assert_concepts_documented(include_str!("error.rs"), &every_variant());
        epistat_testkit::assert_origin(ORIGIN, &every_variant());
        assert_eq!(
            Error::from(InputError::Empty { what: "x" }).code(),
            Concept::Empty
        );
    }

    /// Crates that wrap this error stay under clippy's 128-byte
    /// `result_large_err` threshold.
    #[test]
    fn the_error_stays_small() {
        assert!(size_of::<Error>() <= 80, "{}", size_of::<Error>());
    }
}
