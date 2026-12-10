//! Bias parameters named by the stratum they belong to.
//!
//! A misclassification has a sensitivity and a specificity in each of two
//! strata, and which strata depends on what is misclassified: cases and
//! non-cases for the exposure of a 2 x 2 table, the exposed and the unexposed
//! for its outcome, events and person-time for the exposure of a rate table.
//! Each analysis takes its parameters in a type whose fields name those
//! strata, so parameters built for one cannot be read as the other's.
//!
//! The two numbers of a stratum are named fields of type
//! [`Probability`], so they cannot be given in the wrong order. A rule that
//! joins them, such as a classification better than chance, is checked by
//! `checked`, and again by every analysis that reads them.
//!
//! ```
//! use epistat_core::Probability;
//! use epistat_epi::bias::{ExposureMisclass, OutcomeMisclass, SeSp, correct_exposure};
//! use epistat_epi::Counts2x2;
//!
//! let p = Probability::new;
//! let exposure = ExposureMisclass {
//!     cases: SeSp { sensitivity: p(0.9)?, specificity: p(0.95)? },
//!     noncases: SeSp { sensitivity: p(0.8)?, specificity: p(0.97)? },
//! };
//! let outcome = OutcomeMisclass::nondifferential(SeSp {
//!     sensitivity: p(0.85)?,
//!     specificity: p(0.99)?,
//! });
//! assert_eq!(outcome.exposed, outcome.unexposed);
//! let t = Counts2x2 {
//!     exposed_cases: 45.0,
//!     exposed_noncases: 94.0,
//!     unexposed_cases: 257.0,
//!     unexposed_noncases: 945.0,
//! };
//! assert!(correct_exposure(&t, &exposure)?.risk_ratio.is_some());
//! let chance = SeSp { sensitivity: p(0.5)?, specificity: p(0.4)? };
//! assert!(chance.checked().is_err());
//! # Ok::<(), epistat_epi::Error>(())
//! ```

use epistat_core::Probability;

use super::{BiasError, Dist};
use crate::Error;

/// The sensitivity and specificity of a classification in one stratum. An
/// analysis needs $\mathrm{Se} + \mathrm{Sp} > 1$, a classification better
/// than chance, which [`checked`](Self::checked) tests.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SeSp {
    /// The probability that a true positive is classified positive.
    pub sensitivity: Probability,
    /// The probability that a true negative is classified negative.
    pub specificity: Probability,
}

impl SeSp {
    /// The pair from two plain numbers, checked as
    /// [`checked`](Self::checked) checks it.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a number outside $[0, 1]$, and [`Error::Invalid`]
    /// for a sum of at most 1.
    pub fn new(sensitivity: f64, specificity: f64) -> Result<Self, Error> {
        Self {
            sensitivity: Probability::new(sensitivity)?,
            specificity: Probability::new(specificity)?,
        }
        .checked()
    }

    /// The pair, if it is better than chance.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for a sum of at most 1.
    pub fn checked(self) -> Result<Self, Error> {
        if self.sensitivity.value() - (1.0 - self.specificity.value()) <= 0.0 {
            return Err(BiasError::Parameter("sensitivity plus specificity must exceed 1").into());
        }
        Ok(self)
    }
}

/// The positive and negative predictive values of a classification in one
/// stratum.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Predictive {
    /// The probability that a positive classification is a true positive.
    pub ppv: Probability,
    /// The probability that a negative classification is a true negative.
    pub npv: Probability,
}

impl Predictive {
    /// The pair from two plain numbers.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a number outside $[0, 1]$.
    pub fn new(ppv: f64, npv: f64) -> Result<Self, Error> {
        Ok(Self {
            ppv: Probability::new(ppv)?,
            npv: Probability::new(npv)?,
        })
    }
}

/// The positive predictive value of a classification and its sensitivity in
/// one stratum, as a validation study of recorded cases reports them. An
/// analysis needs a sensitivity above 0, which [`checked`](Self::checked)
/// tests.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PpvSe {
    /// The probability that a positive classification is a true positive.
    pub ppv: Probability,
    /// The probability that a true positive is classified positive.
    pub sensitivity: Probability,
}

impl PpvSe {
    /// The pair from two plain numbers, checked as
    /// [`checked`](Self::checked) checks it.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a number outside $[0, 1]$, and [`Error::Invalid`]
    /// for a sensitivity of 0.
    pub fn new(ppv: f64, sensitivity: f64) -> Result<Self, Error> {
        Self {
            ppv: Probability::new(ppv)?,
            sensitivity: Probability::new(sensitivity)?,
        }
        .checked()
    }

    /// The pair, if the sensitivity is above 0.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for a sensitivity of 0.
    pub fn checked(self) -> Result<Self, Error> {
        if self.sensitivity.value() <= 0.0 {
            return Err(BiasError::Parameter("sensitivities must be in (0, 1]").into());
        }
        Ok(self)
    }
}

/// A parameter among the cases and among the non-cases, the strata of a
/// misclassified exposure.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ByOutcome<T> {
    /// Among the cases.
    pub cases: T,
    /// Among the non-cases.
    pub noncases: T,
}

/// A parameter among the exposed and among the unexposed, the strata of a
/// misclassified outcome.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ByExposure<T> {
    /// Among the exposed.
    pub exposed: T,
    /// Among the unexposed.
    pub unexposed: T,
}

/// A parameter for the events and for the person-time of a rate table, the
/// strata of a misclassified exposure there.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ByRateCell<T> {
    /// For the classification of the events.
    pub events: T,
    /// For the classification of the person-time.
    pub person_time: T,
}

impl<T: Copy> ByOutcome<T> {
    /// The same parameter among cases and non-cases, a non-differential
    /// misclassification.
    #[must_use]
    pub const fn nondifferential(both: T) -> Self {
        Self {
            cases: both,
            noncases: both,
        }
    }
}

impl<T: Copy> ByExposure<T> {
    /// The same parameter among the exposed and the unexposed, a
    /// non-differential misclassification.
    #[must_use]
    pub const fn nondifferential(both: T) -> Self {
        Self {
            exposed: both,
            unexposed: both,
        }
    }
}

impl<T: Copy> ByRateCell<T> {
    /// The same parameter for events and person-time.
    #[must_use]
    pub const fn nondifferential(both: T) -> Self {
        Self {
            events: both,
            person_time: both,
        }
    }
}

/// The sensitivity and specificity of the exposure classification among
/// cases and among non-cases.
pub type ExposureMisclass = ByOutcome<SeSp>;

/// The sensitivity and specificity of the outcome classification among the
/// exposed and among the unexposed.
pub type OutcomeMisclass = ByExposure<SeSp>;

/// The sensitivity and specificity of the exposure classification of the
/// events and of the person-time of a rate table.
pub type RateMisclass = ByRateCell<SeSp>;

/// A value for each cell of a 2 x 2 table, named as the cells of
/// [`Counts2x2`](crate::Counts2x2).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cells<T> {
    /// Exposed cases.
    pub exposed_cases: T,
    /// Exposed non-cases.
    pub exposed_noncases: T,
    /// Unexposed cases.
    pub unexposed_cases: T,
    /// Unexposed non-cases.
    pub unexposed_noncases: T,
}

impl<T: Copy> Cells<T> {
    /// The same value in every cell.
    #[must_use]
    pub const fn every(value: T) -> Self {
        Self {
            exposed_cases: value,
            exposed_noncases: value,
            unexposed_cases: value,
            unexposed_noncases: value,
        }
    }
}

/// The two strata of a [`Pair`](super::Pair) of bias parameters:
/// [`ByOutcome`] (cases, then non-cases), [`ByExposure`] (the exposed, then
/// the unexposed) and [`ByRateCell`] (events, then person-time), each
/// holding a [`Dist`] per stratum. The trait is sealed: the analyses read
/// the strata in this order, so no other type can stand in for them.
pub trait Strata: Copy + sealed::Sealed {}

pub(crate) mod sealed {
    use super::Dist;

    /// The distributions of the two strata in draw order, and the names of
    /// the strata as the parameters of a draw call them.
    pub trait Sealed {
        /// The names of the first and the second stratum.
        const NAMES: [&'static str; 2];
        /// The distributions of the first and the second stratum.
        fn dists(&self) -> [Dist; 2];
    }

    impl Sealed for super::ByOutcome<Dist> {
        const NAMES: [&'static str; 2] = ["cases", "non-cases"];
        fn dists(&self) -> [Dist; 2] {
            [self.cases, self.noncases]
        }
    }

    impl Sealed for super::ByExposure<Dist> {
        const NAMES: [&'static str; 2] = ["exposed", "unexposed"];
        fn dists(&self) -> [Dist; 2] {
            [self.exposed, self.unexposed]
        }
    }

    impl Sealed for super::ByRateCell<Dist> {
        const NAMES: [&'static str; 2] = ["events", "person-time"];
        fn dists(&self) -> [Dist; 2] {
            [self.events, self.person_time]
        }
    }
}

impl Strata for ByOutcome<Dist> {}
impl Strata for ByExposure<Dist> {}
impl Strata for ByRateCell<Dist> {}

/// The two sensitivities and specificities, each pair checked, as the arrays
/// the corrections compute with, stratum 0 first.
pub(crate) fn arrays(first: SeSp, second: SeSp) -> Result<([f64; 2], [f64; 2]), Error> {
    let (first, second) = (first.checked()?, second.checked()?);
    Ok((
        [first.sensitivity.value(), second.sensitivity.value()],
        [first.specificity.value(), second.specificity.value()],
    ))
}

/// The two predictive values and sensitivities, each pair checked, stratum 0
/// first.
pub(crate) fn ppv_se_arrays(first: PpvSe, second: PpvSe) -> Result<([f64; 2], [f64; 2]), Error> {
    let (first, second) = (first.checked()?, second.checked()?);
    Ok((
        [first.ppv.value(), second.ppv.value()],
        [first.sensitivity.value(), second.sensitivity.value()],
    ))
}

/// Sensitivities and specificities as two arrays, stratum 0 first, for the
/// tests that build one set of parameters and read it as either analysis.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Pairs {
    pub se: [f64; 2],
    pub sp: [f64; 2],
}

#[cfg(test)]
impl Pairs {
    fn sesp(self, k: usize) -> SeSp {
        SeSp::new(self.se[k], self.sp[k]).expect("valid test parameters")
    }

    /// Cases first.
    pub(crate) fn exposure(self) -> ExposureMisclass {
        ByOutcome {
            cases: self.sesp(0),
            noncases: self.sesp(1),
        }
    }

    /// The exposed first.
    pub(crate) fn outcome(self) -> OutcomeMisclass {
        ByExposure {
            exposed: self.sesp(0),
            unexposed: self.sesp(1),
        }
    }

    /// The events first.
    pub(crate) fn rates(self) -> RateMisclass {
        ByRateCell {
            events: self.sesp(0),
            person_time: self.sesp(1),
        }
    }
}

#[cfg(test)]
mod tests {
    use epistat_core::{Classify, Concept};

    use super::{PpvSe, Predictive, SeSp};
    use crate::Error;

    fn is_input<T>(result: &Result<T, Error>) -> bool {
        matches!(result, Err(Error::Input(_)))
    }

    fn is_invalid<T>(result: &Result<T, Error>) -> bool {
        matches!(result, Err(e @ Error::Invalid { .. }) if e.code() == Concept::Domain)
    }

    #[test]
    fn sesp_takes_a_pair_better_than_chance() {
        let pair = SeSp::new(0.9, 0.95).unwrap();
        assert_eq!(pair.sensitivity.value(), 0.9);
        assert_eq!(pair.specificity.value(), 0.95);
        assert_eq!(pair.checked(), Ok(pair));
        assert!(SeSp::new(1.0, f64::EPSILON).is_ok());
    }

    #[test]
    fn sesp_refuses_a_pair_no_better_than_chance() {
        assert!(is_invalid(&SeSp::new(0.5, 0.5)));
        assert!(is_invalid(&SeSp::new(0.4, 0.5)));
        assert!(is_invalid(&SeSp::new(0.0, 0.0)));
    }

    #[test]
    fn sesp_refuses_numbers_outside_the_unit_interval() {
        for (se, sp) in [
            (1.1, 0.9),
            (-0.1, 0.9),
            (0.9, 1.5),
            (f64::NAN, 0.9),
            (0.9, f64::INFINITY),
        ] {
            assert!(is_input(&SeSp::new(se, sp)), "{se} {sp}");
        }
    }

    #[test]
    fn predictive_takes_any_two_probabilities() {
        let pair = Predictive::new(0.8, 0.9).unwrap();
        assert_eq!(pair.ppv.value(), 0.8);
        assert_eq!(pair.npv.value(), 0.9);
        assert!(Predictive::new(0.0, 1.0).is_ok());
        assert!(Predictive::new(0.3, 0.2).is_ok());
    }

    #[test]
    fn predictive_refuses_numbers_outside_the_unit_interval() {
        for (ppv, npv) in [(1.1, 0.9), (-0.1, 0.9), (0.9, 1.5), (0.9, f64::NAN)] {
            assert!(is_input(&Predictive::new(ppv, npv)), "{ppv} {npv}");
        }
    }

    #[test]
    fn ppvse_takes_a_sensitivity_above_zero() {
        let pair = PpvSe::new(0.7, 0.6).unwrap();
        assert_eq!(pair.ppv.value(), 0.7);
        assert_eq!(pair.sensitivity.value(), 0.6);
        assert_eq!(pair.checked(), Ok(pair));
        assert!(PpvSe::new(0.0, 1.0).is_ok());
    }

    #[test]
    fn ppvse_refuses_a_sensitivity_of_zero() {
        assert!(is_invalid(&PpvSe::new(0.7, 0.0)));
    }

    #[test]
    fn ppvse_refuses_numbers_outside_the_unit_interval() {
        for (ppv, se) in [(1.1, 0.6), (-0.1, 0.6), (0.7, 1.5), (f64::NAN, 0.6)] {
            assert!(is_input(&PpvSe::new(ppv, se)), "{ppv} {se}");
        }
    }
}
