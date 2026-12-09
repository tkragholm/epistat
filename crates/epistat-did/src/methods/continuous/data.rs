//! The validated view of a continuous treatment that the specification binds a table to.

use epistat_core::{CaseWeights, InputError, check};

use crate::error::Error;


/// A validated sample of a continuous treatment, one unit per row.
///
/// A unit with dose 0 is a control, a unit with a positive dose is treated,
/// and a unit with a negative dose is in neither group and has no influence.
/// [`ContinuousData::builder`] takes the dose and the outcome change of each
/// unit between the two periods, and [`ContinuousDataBuilder::build`] checks
/// that every column has one entry per unit, at least one unit, that the
/// doses and changes are finite and that the weights are finite and not
/// negative.
#[derive(Clone, Copy, Debug)]
pub struct ContinuousData<'a> {
    pub(crate) dose: &'a [f64],
    pub(crate) change: &'a [f64],
    pub(crate) weights: Option<&'a [f64]>,
}

/// The builder of a [`ContinuousData`].
#[derive(Clone, Copy, Debug)]
#[must_use]
pub struct ContinuousDataBuilder<'a> {
    pub(crate) dose: &'a [f64],
    pub(crate) change: &'a [f64],
    pub(crate) weights: Option<&'a [f64]>,
}

impl<'a> ContinuousData<'a> {
    /// The data of the doses `dose` and the outcome changes `change`.
    pub const fn builder(dose: &'a [f64], change: &'a [f64]) -> ContinuousDataBuilder<'a> {
        ContinuousDataBuilder {
            dose,
            change,
            weights: None,
        }
    }

    /// The dose of each unit.
    #[must_use]
    pub const fn dose(&self) -> &'a [f64] {
        self.dose
    }

    /// The outcome change of each unit.
    #[must_use]
    pub const fn change(&self) -> &'a [f64] {
        self.change
    }

    /// The prior weight of each unit, `None` when every unit weighs 1.
    #[must_use]
    pub const fn weights(&self) -> Option<&'a [f64]> {
        self.weights
    }

    /// The number of units.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.dose.len()
    }

    /// Whether there are no units, which the builder refuses, so always false.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.dose.is_empty()
    }
}

impl<'a> ContinuousDataBuilder<'a> {
    /// Prior weights, one per unit; a unit of weight 0 counts in neither the
    /// trend nor the sieve, but in the means over units.
    pub const fn weights(mut self, weights: CaseWeights<'a>) -> Self {
        self.weights = Some(weights.as_slice());
        self
    }

    /// The validated data.
    ///
    /// # Errors
    ///
    /// [`Error::Input`]: [`InputError::Empty`] without units,
    /// [`InputError::TooLarge`] for more units than `u32` numbers,
    /// [`InputError::Length`] for a column of the wrong length,
    /// [`InputError::NotFinite`] for a dose, change or weight that is not
    /// finite and [`InputError::Domain`] for a negative weight.
    pub fn build(self) -> Result<ContinuousData<'a>, Error> {
        let n = self.dose.len();
        if n == 0 {
            return Err(InputError::Empty { what: "dose" }.into());
        }
        check::fits_u32("units of a continuous treatment", n)?;
        check::finite("dose", self.dose)?;
        check::same_length("change", n, self.change.len())?;
        check::finite("change", self.change)?;
        if let Some(weights) = self.weights {
            check::same_length("weights", n, weights.len())?;
            check::finite("weights", weights)?;
            if let Some(&value) = weights.iter().find(|&&w| w < 0.0) {
                return Err(InputError::Domain {
                    what: "weights",
                    value,
                    domain: "[0, inf)",
                    row: None,
                }
                .into());
            }
        }
        Ok(ContinuousData {
            dose: self.dose,
            change: self.change,
            weights: self.weights,
        })
    }
}
