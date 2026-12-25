//! One error for a program that calls several crates.

use core::fmt;

use epistat_core::{
    Classify, CoefficientError, Concept, CurveError, FitError, InputError, Refusal,
};

/// Any crate's error, boxed with its code and origin.
///
/// Every crate's `Error`, `epistat-core`'s errors and a [`FitError`] of any
/// crate convert into it, so `?` works in a function that calls several
/// crates. [`code`](Classify::code) and [`origin`](Classify::origin) are
/// those of the error inside, and a refused fit keeps the code of its
/// refusal. [`downcast_ref`](Self::downcast_ref) gives the crate's own type
/// back.
///
/// ```
/// use epistat::prelude::*;
///
/// fn rate_ratio() -> Result<Estimate, epistat::Error> {
///     let data = Table::builder()
///         .col("treated", &[true, true, false, false])
///         .col("events", &[3.0, 1.0, 0.0, 2.0])
///         .col("person_years", &[310.0, 290.0, 400.0, 350.0])
///         .build()?;
///     let arms = PersonTime2::from_table(&data, "treated", "events", "person_years")?;
///     Ok(rates::rate_ratio(&arms, Level::P95)?)
/// }
/// assert!(rate_ratio().is_ok());
/// ```
pub struct Error(Box<dyn Classify>);

impl Error {
    /// The error inside.
    #[must_use]
    pub fn get_ref(&self) -> &(dyn Classify + 'static) {
        &*self.0
    }

    /// The error inside as `T`, when it is one.
    #[must_use]
    pub fn downcast_ref<T: std::error::Error + 'static>(&self) -> Option<&T> {
        let inner: &(dyn std::error::Error + 'static) = &*self.0;
        inner.downcast_ref()
    }

    fn new(error: impl Classify) -> Self {
        Self(Box::new(error))
    }
}

impl fmt::Debug for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&*self.0, f)
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&*self.0, f)
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.0.source()
    }
}

impl Classify for Error {
    fn code(&self) -> Concept {
        self.0.code()
    }

    fn origin(&self) -> &'static str {
        self.0.origin()
    }
}

/// A refused fit gives its refusal, without the result; a failed one its
/// error.
impl<F, E: Classify> From<FitError<F, E>> for Error {
    fn from(error: FitError<F, E>) -> Self {
        match error {
            FitError::Refused(refused) => Self::new(refused.into_parts().1),
            FitError::Failed(error) => Self::new(error),
        }
    }
}

macro_rules! from {
    ($($(#[$cfg:meta])* $ty:ty;)*) => {
        $(
            $(#[$cfg])*
            impl From<$ty> for Error {
                fn from(error: $ty) -> Self {
                    Self::new(error)
                }
            }
        )*
    };
}

from! {
    InputError;
    Refusal;
    CurveError;
    CoefficientError;
    #[cfg(feature = "arrow")] epistat_arrow::Error;
    #[cfg(feature = "causal")] epistat_causal::Error;
    #[cfg(feature = "did")] epistat_did::Error;
    #[cfg(feature = "epi")] epistat_epi::Error;
    #[cfg(feature = "frame")] epistat_frame::Error;
    #[cfg(feature = "glm")] epistat_glm::Error;
    #[cfg(feature = "honestdid")] epistat_honestdid::Error;
    #[cfg(feature = "impute")] epistat_impute::Error;
    #[cfg(feature = "inference")] epistat_inference::Error;
    #[cfg(feature = "linalg")] epistat_linalg::Error;
    #[cfg(feature = "matching")] epistat_matching::Error;
    #[cfg(feature = "mixed")] epistat_mixed::Error;
    #[cfg(feature = "optim")] epistat_optim::Error;
    #[cfg(feature = "register")] epistat_register::Error;
    #[cfg(feature = "rng")] epistat_rng::Error;
    #[cfg(feature = "semicontinuous")] epistat_semicontinuous::Error;
    #[cfg(feature = "sequences")] epistat_sequences::Error;
    #[cfg(feature = "stats")] epistat_stats::Error;
    #[cfg(feature = "survival")] epistat_survival::Error;
}
