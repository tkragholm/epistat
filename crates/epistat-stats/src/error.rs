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
    /// `places` decimals could take more than $10^{-12}$ of the magnitude of its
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
    /// to `places` decimals has a magnitude of $10^{38 - \text{places}}$ or more.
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
    /// as the divisor $W - \sum_i w_i^2 / W$ of a weighted variance is when one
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
    /// `fit.not_converged`: an iteration inside `what`, such as the
    /// continued fraction of the incomplete beta function, did not converge
    /// and has no result to return.
    #[error("{what} did not converge")]
    NotConverged {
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
            Self::EmptyCluster { .. } => Concept::Numerical,
            Self::NotConverged { .. } => Concept::NotConverged,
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
    use epistat_core::ErrorKind;

    #[test]
    fn errors_name_their_documented_concepts() {
        let input = Error::from(InputError::Empty { what: "points" });
        assert_eq!(input.kind(), ErrorKind::Input);
        assert_eq!(input.code(), Concept::Empty);
        assert_eq!(input.to_string(), "points is empty");
        let cases = [
            (Error::EmptyCluster { cluster: 2 }, Concept::Numerical),
            (
                Error::FixedPointRounding {
                    places: 15,
                    bound: 1.5e-15,
                    magnitude: 6e-16,
                },
                Concept::Domain,
            ),
            (Error::FixedPointOverflow { places: 15 }, Concept::Domain),
            (
                Error::FixedPointNotFinite { places: 15 },
                Concept::NotFinite,
            ),
            (
                Error::NonPositiveDivisor {
                    what: "the divisor",
                },
                Concept::Undefined,
            ),
            (Error::Constant { what: "x" }, Concept::Undefined),
            (
                Error::NotConverged {
                    what: "the continued fraction",
                },
                Concept::NotConverged,
            ),
            (
                Error::Conflicting {
                    first: "a",
                    second: "b",
                },
                Concept::UnsupportedCombination,
            ),
            (
                Error::UnsupportedWeights {
                    what: "the variance",
                    kind: WeightKind::Sampling,
                },
                Concept::UnsupportedOption,
            ),
        ];
        epistat_testkit::assert_concepts(&cases);
        let errors: Vec<Error> = cases.iter().map(|(error, _)| error.clone()).collect();
        epistat_testkit::assert_concepts_documented(include_str!("error.rs"), &errors);
        epistat_testkit::assert_origin("epistat-stats", &errors);
        assert_eq!(errors[0].kind(), ErrorKind::Numerical);
        assert_eq!(errors[4].to_string(), "the divisor is not positive");
    }

    /// Crates that wrap this error stay under clippy's 128-byte
    /// `result_large_err` threshold.
    #[test]
    fn the_error_stays_small() {
        assert!(size_of::<Error>() <= 80, "{}", size_of::<Error>());
    }
}
