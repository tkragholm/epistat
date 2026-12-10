//! Test helpers for numerical code: tolerances, bit fingerprints, checks that
//! results do not depend on the number of threads, ratios of deviations to
//! tolerances, a `SplitMix64` generator for test problems, a marker for
//! undefined values, loading of reference values written by R, and checks
//! that an entry point refuses bad input with an error and that a crate's
//! errors name the shared concepts they document, and a log of the hashes of
//! pinned results with [`RECORDED_PLATFORM`], the target on which their
//! recorded constants are asserted (x86_64). There is no stability promise for
//! any of it.
//!
//! A test compares a result with a reference under a tolerance:
//!
//! ```
//! use epistat_testkit::prelude::*;
//!
//! let got = [1.0, 2.000_000_01];
//! let reference = [1.0, 2.0];
//! assert_close(&got, &reference, Tolerance::exact().abs(1e-7));
//! assert_close_to("second value", got[1], reference[1], Tolerance::exact().rel(1e-8));
//! ```
//!
//! The [`prelude`] holds every public name.
#![warn(missing_docs)]

mod absent;
mod deviation;
mod fingerprint;
mod generator;
mod hash_out;
mod invalid;
mod reference;
mod threads;
mod tolerance;

pub use absent::{absent, absent_all, bits, none_as_nan};
pub use deviation::{
    NanRule, worst_deviation, worst_deviation_defined, worst_deviation_defined_each,
};
pub use fingerprint::Fingerprint;
pub use generator::SplitMix64;
pub use hash_out::{RECORDED_PLATFORM, hash_out, hash_out_words};
pub use invalid::{
    BadInput, assert_concepts, assert_concepts_documented, assert_input_error,
    assert_input_error_code, assert_origin, assert_rejects_bad_input,
    assert_rejects_bad_input_with_codes,
};
pub use reference::{load_json, na_f64, na_f64_vec};
pub use threads::{POOLS, assert_same_on_pools, assert_same_on_threads, on_threads};
pub use tolerance::{
    Tolerance, assert_close, assert_close_to, assert_within_standard_errors, ulps_apart,
};

// Types of other crates that the public signatures name, so that a caller
// needs no second dependency, and no second version of one, to use them.
pub use epistat_core::{Classify, Concept};

/// Every public name, for `use epistat_testkit::prelude::*;`.
///
/// ```
/// use epistat_testkit::prelude::*;
///
/// let mut generator = SplitMix64::new(1);
/// let x: Vec<f64> = (0..4).map(|_| generator.unit()).collect();
/// assert_same_on_threads(|| x.iter().map(|v| v * 2.0).collect());
/// ```
pub mod prelude {
    pub use crate::{
        BadInput, Fingerprint, NanRule, POOLS, RECORDED_PLATFORM, SplitMix64, Tolerance, absent,
        absent_all, assert_close, assert_close_to, assert_concepts, assert_concepts_documented,
        assert_input_error, assert_input_error_code, assert_origin, assert_rejects_bad_input,
        assert_rejects_bad_input_with_codes, assert_same_on_pools, assert_same_on_threads,
        assert_within_standard_errors, bits, hash_out, hash_out_words, load_json, na_f64,
        na_f64_vec, none_as_nan, on_threads, ulps_apart, worst_deviation, worst_deviation_defined,
        worst_deviation_defined_each,
    };
}

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
