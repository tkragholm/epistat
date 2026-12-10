//! Helpers shared by the integration tests.

use epistat_core::{Classify, Concept};

/// The value of `result`, or `None` where the input leaves the estimand
/// undefined (`fit.undefined`), as R's `NA`. Any other error fails the test.
pub(crate) fn defined<T>(result: Result<T, epistat_epi::Error>) -> Option<T> {
    match result {
        Ok(value) => Some(value),
        Err(error) if error.code() == Concept::Undefined => None,
        Err(error) => panic!("{error}"),
    }
}
