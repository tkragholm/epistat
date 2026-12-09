//! The error of every fallible function in the crate.

use epistat_core::{Classify, Concept, InputError, WeightKind};

/// Why a function of this crate could not give a result.
///
/// Invalid input is [`Error::Input`], with the same variants and messages as
/// in every epistat crate. The code of each other variant, a core
/// [`Concept`], is given in its documentation. The distribution functions of [`crate::dist`] do
/// not fail: they return NaN for a parameter outside the domain.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum Error {
    /// The input cannot be used.
    #[error(transparent)]
    Input(#[from] InputError),
    /// `fit.numerical`: a cluster of a k-means partition lost all its
    /// points, where R's `kmeans()` stops with "empty cluster".
    #[error("cluster {cluster} is empty")]
    EmptyCluster {
        /// The cluster.
        cluster: usize,
    },
    /// `input.domain`: the rounding of a fixed-point sum to
    /// `places` decimals could take more than `1e-12` of the magnitude of its
    /// terms, which are too small for the decimals kept.
    #[error(
        "the terms are too small for a sum to {places} decimals: its rounding of up to {bound:e} \
         is more than 1e-12 of their magnitude {magnitude:e}"
    )]
    FixedPointRounding {
        /// The decimals each term is rounded to.
        places: u32,
        /// The largest error the rounding can make in the sum.
        bound: f64,
        /// The sum of the magnitudes of the terms, rounded as they are.
        magnitude: f64,
    },
    /// `input.domain`: a term or the total of a fixed-point sum
    /// to `places` decimals has a magnitude of `10^(38 - places)` or more.
    #[error("a term or the total is too large for a sum to {places} decimals")]
    FixedPointOverflow {
        /// The decimals each term is rounded to.
        places: u32,
    },
    /// `input.not_finite`: a term of a fixed-point sum to `places`
    /// decimals is NaN or infinite.
    #[error("a term of a sum to {places} decimals is NaN or infinite")]
    FixedPointNotFinite {
        /// The decimals each term is rounded to.
        places: u32,
    },
    /// `fit.undefined`: the divisor `what` is zero or negative,
    /// as the divisor `W - sum(w^2) / W` of a weighted variance is when one
    /// row carries all the weight.
    #[error("{what} is not positive")]
    NonPositiveDivisor {
        /// The divisor.
        what: &'static str,
    },
    /// `fit.undefined`: the values of `what` are essentially constant, so
    /// that a statistic would divide by a rounding error.
    #[error("{what} are essentially constant")]
    Constant {
        /// The values.
        what: &'static str,
    },
    /// `fit.numerical`: an iteration inside `what`, such as the continued
    /// fraction of the incomplete beta function, did not converge. No
    /// option accepts it, so it is a breakdown of the computation, not a
    /// refusal.
    #[error("{what} did not converge")]
    IterationFailed {
        /// The quantity whose computation did not converge.
        what: &'static str,
    },
    /// `unsupported.combination`: the options `first` and `second` were
    /// both set, and the method takes one or the other.
    #[error("{first} and {second} cannot both be set")]
    Conflicting {
        /// The first option.
        first: &'static str,
        /// The second option.
        second: &'static str,
    },
    /// `unsupported.option`: `what` is not defined for weights of this
    /// kind, as the weighted variance for sampling weights.
    #[error("{what} is not defined for {kind:?} weights")]
    UnsupportedWeights {
        /// The quantity asked for.
        what: &'static str,
        /// The kind of the weights given.
        kind: WeightKind,
    },
}

impl Classify for Error {
    fn code(&self) -> Concept {
        match self {
            Self::Input(e) => e.code(),
            Self::FixedPointRounding { .. } | Self::FixedPointOverflow { .. } => Concept::Domain,
            Self::FixedPointNotFinite { .. } => Concept::NotFinite,
            Self::NonPositiveDivisor { .. } | Self::Constant { .. } => Concept::Undefined,
            Self::EmptyCluster { .. } | Self::IterationFailed { .. } => Concept::Numerical,
            Self::UnsupportedWeights { .. } => Concept::UnsupportedOption,
            Self::Conflicting { .. } => Concept::UnsupportedCombination,
        }
    }

    /// `"epistat-stats"`: the input was checked here, whichever crate defines
    /// its error type.
    fn origin(&self) -> &'static str {
        "epistat-stats"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn errors_have_kinds_and_codes() {
        let input = Error::from(InputError::Empty { what: "points" });
        assert_eq!(input.kind(), ErrorKind::Input);
        assert_eq!(input.code(), "input.empty");
        assert_eq!(input.to_string(), "points is empty");
        let empty = Error::EmptyCluster { cluster: 2 };
        assert_eq!(empty.kind(), ErrorKind::Numerical);
        assert_eq!(empty.code(), "stats.empty_cluster");
        let rounding = Error::FixedPointRounding {
            places: 15,
            bound: 1.5e-15,
            magnitude: 6e-16,
        };
        assert_eq!(rounding.kind(), ErrorKind::Numerical);
        assert_eq!(rounding.code(), "stats.fixed_point_rounding");
        let overflow = Error::FixedPointOverflow { places: 15 };
        assert_eq!(overflow.code(), "stats.fixed_point_overflow");
        let divisor = Error::NonPositiveDivisor {
            what: "the divisor",
        };
        assert_eq!(divisor.code(), "stats.non_positive_divisor");
        assert_eq!(divisor.to_string(), "the divisor is not positive");
        let constant = Error::Constant { what: "x" };
        assert_eq!(constant.code(), "stats.constant");
        let all = [empty, rounding, overflow, divisor, constant];
        epistat_testkit::assert_codes_unique("stats", &all);
        epistat_testkit::assert_codes_documented(include_str!("error.rs"), &all);
    }
}
