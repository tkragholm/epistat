//! The error of a fit: refused, with the fit inside, or failed.
//!
//! A method that computed a result and flags it, as a fit that did not
//! converge, returns [`FitError::Refused`] with the result and its
//! [`Diagnostics`]. A method that could not compute a result returns
//! [`FitError::Failed`] with its crate's error. Matching on the error gives
//! the refused fit; `?` turns it into the crate's error, which keeps the
//! code and the diagnostics and drops the fit.
//!
//! ```
//! use epistat_core::{
//!     Acceptances, Classify, Concept, Diagnostics, FitError, InputError, Refusal,
//! };
//!
//! #[derive(Debug)]
//! struct Fit {
//!     beta: f64,
//! }
//!
//! let diagnostics = Diagnostics::new(Acceptances::none()).with_convergence(false, 25);
//! let concern = diagnostics.unaccepted().expect("refused");
//! let error: FitError<Fit, InputError> = FitError::refused(
//!     Fit { beta: 0.4 },
//!     Refusal::new(concern, "epistat-glm", diagnostics),
//! );
//! assert_eq!(error.code(), Concept::NotConverged);
//! assert_eq!(
//!     error.to_string(),
//!     "the fit did not converge after 25 iterations; FitPolicy::accept_non_convergence() accepts it",
//! );
//! match error {
//!     FitError::Refused(refused) => assert_eq!(refused.fit().beta, 0.4),
//!     FitError::Failed(error) => panic!("{error}"),
//! }
//! ```
//!
//! A crate lets `?` turn a fit error into its own error with one impl, its
//! error having a variant that holds the [`Refusal`]:
//!
//! ```
//! use epistat_core::{Classify, Concept, FitError, InputError, Refusal};
//!
//! #[derive(Debug)]
//! enum Error {
//!     Input(InputError),
//!     Refused(Refusal),
//! }
//! # impl std::fmt::Display for Error {
//! #     fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
//! #         match self {
//! #             Self::Input(e) => e.fmt(f),
//! #             Self::Refused(r) => r.fmt(f),
//! #         }
//! #     }
//! # }
//! # impl std::error::Error for Error {}
//!
//! impl From<Refusal> for Error {
//!     fn from(refusal: Refusal) -> Self {
//!         Self::Refused(refusal)
//!     }
//! }
//!
//! impl<F> From<FitError<F, Error>> for Error {
//!     fn from(error: FitError<F, Error>) -> Self {
//!         error.into_error()
//!     }
//! }
//! ```

use core::fmt;

use crate::diagnostics::Diagnostics;
use crate::error::{Classify, Concept};
use crate::estimator::Fitted;
use crate::policy::Concern;

/// Why a result was refused: the concern, the crate that refused it and the
/// result's diagnostics, without the result itself.
///
/// It is what a crate's error keeps of a refused fit, so a caller that
/// propagates the error with `?` still has the code and the diagnostics.
#[derive(Clone, Debug, PartialEq)]
pub struct Refusal {
    concern: Concern,
    origin: &'static str,
    diagnostics: Box<Diagnostics>,
}

impl Refusal {
    /// A refusal for `concern` by the crate `origin`, of a result with
    /// `diagnostics`.
    #[must_use]
    pub fn new(concern: Concern, origin: &'static str, diagnostics: Diagnostics) -> Self {
        Self {
            concern,
            origin,
            diagnostics: Box::new(diagnostics),
        }
    }

    /// The refusal of a result whose `diagnostics` hold a concern not
    /// accepted, or `None` where every concern present is accepted.
    #[must_use]
    pub fn of(origin: &'static str, diagnostics: &Diagnostics) -> Option<Self> {
        diagnostics
            .unaccepted()
            .map(|concern| Self::new(concern, origin, diagnostics.clone()))
    }

    /// The concern the result was refused for.
    #[must_use]
    pub const fn concern(&self) -> Concern {
        self.concern
    }

    /// The refused result's diagnostics.
    #[must_use]
    pub fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    /// The diagnostics, taken out.
    #[must_use]
    pub fn into_diagnostics(self) -> Diagnostics {
        *self.diagnostics
    }
}

impl fmt::Display for Refusal {
    /// `the fit did not converge after 25 iterations;
    /// FitPolicy::accept_non_convergence() accepts it`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let what = self
            .diagnostics
            .describe(self.concern)
            .unwrap_or_else(|| self.concern.to_string());
        let subject = match self.concern {
            Concern::NonConvergence => "the fit ",
            _ => "the result is refused for ",
        };
        write!(
            f,
            "{subject}{what}; {} accepts it",
            self.diagnostics.acceptance(self.concern)
        )
    }
}

impl std::error::Error for Refusal {}

impl Classify for Refusal {
    fn code(&self) -> Concept {
        self.diagnostics.concept(self.concern)
    }

    fn origin(&self) -> &'static str {
        self.origin
    }
}

/// A refused result: the result itself, and why it was refused.
#[derive(Clone, Debug, PartialEq)]
pub struct Refused<F> {
    fit: F,
    refusal: Refusal,
}

impl<F> Refused<F> {
    /// `fit`, refused for `refusal`.
    #[must_use]
    pub const fn new(fit: F, refusal: Refusal) -> Self {
        Self { fit, refusal }
    }

    /// The refused result.
    #[must_use]
    pub const fn fit(&self) -> &F {
        &self.fit
    }

    /// Why it was refused.
    #[must_use]
    pub const fn refusal(&self) -> &Refusal {
        &self.refusal
    }

    /// The refused result's diagnostics.
    #[must_use]
    pub fn diagnostics(&self) -> &Diagnostics {
        &self.refusal.diagnostics
    }

    /// The result and the refusal, taken apart.
    #[must_use]
    pub fn into_parts(self) -> (F, Refusal) {
        (self.fit, self.refusal)
    }

    /// The result, taken out.
    #[must_use]
    pub fn into_fit(self) -> F {
        self.fit
    }
}

/// The error of a call that fits: a refused result, or a failure.
#[derive(Clone, Debug, PartialEq)]
pub enum FitError<F, E> {
    /// The method computed `F` and refuses to return it as trusted; the
    /// refusal names the concern and the option value that accepts it.
    Refused(Box<Refused<F>>),
    /// The method could not compute a result.
    Failed(E),
}

impl<F, E> FitError<F, E> {
    /// `fit`, refused for `refusal`.
    #[must_use]
    pub fn refused(fit: F, refusal: Refusal) -> Self {
        Self::Refused(Box::new(Refused::new(fit, refusal)))
    }

    /// `fit` as it is when its diagnostics hold no concern that is not
    /// accepted, and refused by the crate `origin` otherwise: the acceptance
    /// rule, in one place.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] with `fit` when a concern present is not
    /// accepted.
    pub fn check(fit: F, origin: &'static str) -> Result<F, Self>
    where
        F: Fitted,
    {
        match Refusal::of(origin, fit.diagnostics()) {
            None => Ok(fit),
            Some(refusal) => Err(Self::refused(fit, refusal)),
        }
    }

    /// As [`check`](Self::check), for a result whose `diagnostics` are kept
    /// apart from it.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] with `fit` when a concern present is not
    /// accepted.
    pub fn check_with(fit: F, origin: &'static str, diagnostics: &Diagnostics) -> Result<F, Self> {
        match Refusal::of(origin, diagnostics) {
            None => Ok(fit),
            Some(refusal) => Err(Self::refused(fit, refusal)),
        }
    }

    /// The refused result, or `None` for a failure.
    #[must_use]
    pub fn fit(&self) -> Option<&F> {
        match self {
            Self::Refused(refused) => Some(refused.fit()),
            Self::Failed(_) => None,
        }
    }

    /// The refusal, or `None` for a failure.
    #[must_use]
    pub fn refusal(&self) -> Option<&Refusal> {
        match self {
            Self::Refused(refused) => Some(refused.refusal()),
            Self::Failed(_) => None,
        }
    }

    /// The same error with the refused result mapped by `f`.
    #[must_use]
    pub fn map_fit<G>(self, f: impl FnOnce(F) -> G) -> FitError<G, E> {
        match self {
            Self::Refused(refused) => {
                let (fit, refusal) = refused.into_parts();
                FitError::refused(f(fit), refusal)
            }
            Self::Failed(error) => FitError::Failed(error),
        }
    }

    /// The crate's error: the failure as it is, or the refusal without the
    /// result. This is what `?` does through a crate's
    /// `From<FitError<F, Error>>`.
    #[must_use]
    pub fn into_error(self) -> E
    where
        E: From<Refusal>,
    {
        match self {
            Self::Refused(refused) => E::from(refused.refusal),
            Self::Failed(error) => error,
        }
    }
}

impl<F, E> From<E> for FitError<F, E> {
    fn from(error: E) -> Self {
        Self::Failed(error)
    }
}

impl<F, E: fmt::Display> fmt::Display for FitError<F, E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Refused(refused) => refused.refusal.fmt(f),
            Self::Failed(error) => error.fmt(f),
        }
    }
}

impl<F: fmt::Debug, E: std::error::Error + 'static> std::error::Error for FitError<F, E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Refused(_) => None,
            Self::Failed(error) => error.source(),
        }
    }
}

impl<F, E> Classify for FitError<F, E>
where
    F: fmt::Debug + Send + Sync + 'static,
    E: Classify,
{
    fn code(&self) -> Concept {
        match self {
            Self::Refused(refused) => refused.refusal.code(),
            Self::Failed(error) => error.code(),
        }
    }

    fn origin(&self) -> &'static str {
        match self {
            Self::Refused(refused) => refused.refusal.origin(),
            Self::Failed(error) => error.origin(),
        }
    }
}
