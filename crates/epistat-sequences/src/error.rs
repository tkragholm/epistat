//! The one error of the crate.
//!
//! Every check runs before any computation, so an error means nothing was
//! computed. A slice of the wrong length, a symbol or label outside its range
//! or a negative weight is [`Error::Input`] with the shared [`InputError`], as
//! in every other epistat crate. Input that is well formed but breaks a
//! function's own contract, such as a number of types the sequences cannot
//! fill, has a variant of its own. [`Classify`] gives a binding the kind and a
//! stable code.

use epistat_core::{Classify, ErrorKind, InputError, check};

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
    /// `sequences.ragged`: `found` values do not divide into rows of `width`: encoded symbols into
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
    /// `sequences.no_restarts`: a fit asked for no restart.
    #[error("a fit needs at least one restart")]
    NoRestarts,
    /// `sequences.types`: a fit asked for `k` types from `sequences` distinct
    /// sequences: none, or
    /// more types than sequences.
    #[error("asked for {k} types from {sequences} distinct sequences")]
    Types {
        /// The types asked for.
        k: usize,
        /// The distinct sequences there are.
        sequences: usize,
    },
    /// `sequences.no_positive_weight`: no sequence has a positive weight, so
    /// there is nothing to draw from.
    #[error("no sequence has a positive weight; there is nothing to draw from")]
    NoPositiveWeight,
    /// `sequences.costs_on_set`: a [`SequenceSet`](crate::SequenceSet) that
    /// carries a cost table was given to a function that reads its costs from
    /// the [`Distance`](crate::Distance); give the table as
    /// `Distance::DynamicHamming { costs: Costs::Given(table) }`.
    #[error(
        "the sequence set carries a cost table, which this function does not read; give the costs on the distance"
    )]
    CostsOnSet,
    /// `sequences.unknown_distance`: a distance name other than `"dhd"`,
    /// `"hamming"` and `"om"`.
    #[error("unknown distance {name:?}; choose from \"dhd\", \"hamming\" and \"om\"")]
    UnknownDistance {
        /// The name given.
        name: String,
    },
    /// `sequences.unknown_state`: a state label that is not in the
    /// [`Alphabet`](crate::Alphabet).
    #[error("state {label:?} at position {row} is not in the alphabet")]
    UnknownState {
        /// The label given.
        label: String,
        /// Its position in the states encoded.
        row: usize,
    },
    /// `sequences.duplicate_state`: an [`Alphabet`](crate::Alphabet) names a
    /// state twice, so the label would have two ranks.
    #[error("the alphabet names state {label:?} twice")]
    DuplicateState {
        /// The repeated label.
        label: String,
    },
    /// A fixed-point sum of weights met a term or reached a total it cannot
    /// hold.
    #[error(transparent)]
    Sum(epistat_stats::Error),
}

impl Classify for Error {
    fn kind(&self) -> ErrorKind {
        match self {
            Self::Input(error) => error.kind(),
            Self::Ragged { .. }
            | Self::NoRestarts
            | Self::Types { .. }
            | Self::NoPositiveWeight
            | Self::CostsOnSet
            | Self::UnknownDistance { .. }
            | Self::UnknownState { .. }
            | Self::DuplicateState { .. } => ErrorKind::Input,
            Self::Sum(error) => error.kind(),
        }
    }

    fn code(&self) -> &'static str {
        match self {
            Self::Input(error) => error.code(),
            Self::Ragged { .. } => "sequences.ragged",
            Self::NoRestarts => "sequences.no_restarts",
            Self::Types { .. } => "sequences.types",
            Self::NoPositiveWeight => "sequences.no_positive_weight",
            Self::CostsOnSet => "sequences.costs_on_set",
            Self::UnknownDistance { .. } => "sequences.unknown_distance",
            Self::UnknownState { .. } => "sequences.unknown_state",
            Self::DuplicateState { .. } => "sequences.duplicate_state",
            Self::Sum(error) => error.code(),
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
    fn codes_are_unique_prefixed_and_documented() {
        epistat_testkit::assert_codes_unique("sequences", &every_variant());
        epistat_testkit::assert_codes_documented(include_str!("error.rs"), &every_variant());
        assert_eq!(
            Error::from(InputError::Empty { what: "x" }).code(),
            "input.empty"
        );
    }
}
