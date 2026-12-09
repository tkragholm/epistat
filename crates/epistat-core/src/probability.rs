//! Probabilities, checked once where they are made.
//!
//! A [`Probability`] lies in `[0, 1]`, an [`OpenProbability`] in `(0, 1)`
//! where a method needs both ends excluded, such as a trimming bound or a
//! clipping threshold. An option that takes one cannot be given a
//! percentage or a negative number, so its setter cannot fail. Both cross
//! the bindings as plain numbers and are checked again when deserialised.
//!
//! ```
//! use epistat_core::{InputError, OpenProbability, Probability};
//!
//! let sensitivity = Probability::new(0.92)?;
//! assert_eq!(sensitivity.value(), 0.92);
//! assert!(Probability::new(1.0).is_ok());
//! assert!(OpenProbability::new(1.0).is_err());
//! assert_eq!(
//!     Probability::new(5.0).unwrap_err().to_string(),
//!     "probability is 5, outside (0, 1); as a proportion, 5% is 0.05",
//! );
//! let trim = OpenProbability::new(0.01)?;
//! assert_eq!(Probability::from(trim).value(), 0.01);
//! assert_eq!(OpenProbability::HALF.value(), 0.5);
//! # Ok::<(), InputError>(())
//! ```

use core::fmt;

use crate::check::InputError;

/// A number in `[0, 1]`.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "f64", into = "f64"))]
pub struct Probability(f64);

impl Probability {
    /// 0.
    pub const ZERO: Self = Self(0.0);
    /// 1.
    pub const ONE: Self = Self(1.0);

    /// `p`, checked.
    ///
    /// # Errors
    ///
    /// [`InputError::Percentage`] for a value in `(1, 100]`, which reads as a
    /// percentage, and [`InputError::Domain`] for any other value outside
    /// `[0, 1]` and NaN.
    pub fn new(p: f64) -> Result<Self, InputError> {
        if (0.0..=1.0).contains(&p) {
            Ok(Self(p))
        } else {
            Err(refused("probability", p, "[0, 1]"))
        }
    }

    /// The number.
    #[must_use]
    pub const fn value(self) -> f64 {
        self.0
    }

    /// $1 - p$.
    #[must_use]
    pub fn complement(self) -> Self {
        Self(1.0 - self.0)
    }
}

impl TryFrom<f64> for Probability {
    type Error = InputError;

    fn try_from(p: f64) -> Result<Self, InputError> {
        Self::new(p)
    }
}

impl From<Probability> for f64 {
    fn from(p: Probability) -> Self {
        p.0
    }
}

impl fmt::Display for Probability {
    /// The number.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0, f)
    }
}

/// A number in `(0, 1)`, both ends excluded.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "f64", into = "f64"))]
pub struct OpenProbability(f64);

impl OpenProbability {
    /// 1/2, the default of a median or a balanced split.
    pub const HALF: Self = Self(0.5);

    /// `p`, checked.
    ///
    /// # Errors
    ///
    /// [`InputError::Percentage`] for a value in `(1, 100]`, which reads as a
    /// percentage, and [`InputError::Domain`] for 0, 1, any other value
    /// outside `(0, 1)` and NaN.
    pub fn new(p: f64) -> Result<Self, InputError> {
        if p > 0.0 && p < 1.0 {
            Ok(Self(p))
        } else {
            Err(refused("probability", p, "(0, 1)"))
        }
    }

    /// The number.
    #[must_use]
    pub const fn value(self) -> f64 {
        self.0
    }

    /// $1 - p$.
    #[must_use]
    pub fn complement(self) -> Self {
        Self(1.0 - self.0)
    }
}

impl TryFrom<f64> for OpenProbability {
    type Error = InputError;

    fn try_from(p: f64) -> Result<Self, InputError> {
        Self::new(p)
    }
}

impl From<OpenProbability> for f64 {
    fn from(p: OpenProbability) -> Self {
        p.0
    }
}

impl From<OpenProbability> for Probability {
    fn from(p: OpenProbability) -> Self {
        Self(p.0)
    }
}

impl fmt::Display for OpenProbability {
    /// The number.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0, f)
    }
}

/// The error for a value outside `domain`, naming a likely percentage.
fn refused(what: &'static str, value: f64, domain: &'static str) -> InputError {
    if value > 1.0 && value <= 100.0 {
        InputError::Percentage { what, value }
    } else {
        InputError::Domain {
            what,
            value,
            domain,
            row: None,
        }
    }
}
