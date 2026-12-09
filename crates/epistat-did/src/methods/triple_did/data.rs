//! The validated view of a triple difference that the specification binds a table to.

use epistat_core::{CaseWeights, InputError, check};
use epistat_linalg::MatRef;

use crate::error::Error;
use crate::methods::two_period::domain;


/// A validated triple-difference sample, one unit per row.
///
/// [`TripleDidData::builder`] takes the treated group, the partition and the outcome
/// change of each unit; [`TripleDidDataBuilder::build`] checks that every
/// column has one entry per unit, at least one unit, that the changes and
/// covariates are finite and that the weights are finite and positive. The
/// covariates are given without an intercept, which the estimator adds.
#[derive(Clone, Copy, Debug)]
pub struct TripleDidData<'a> {
    pub(crate) treated: &'a [bool],
    pub(crate) partition: &'a [bool],
    pub(crate) change: &'a [f64],
    pub(crate) weights: Option<&'a [f64]>,
    pub(crate) covariates: Option<MatRef<'a, f64>>,
    pub(crate) clusters: Option<&'a [u32]>,
}

/// The builder of a [`TripleDidData`].
#[derive(Clone, Copy, Debug)]
#[must_use]
pub struct TripleDidDataBuilder<'a> {
    pub(crate) data: TripleDidData<'a>,
}

impl<'a> TripleDidData<'a> {
    /// The data of the treated group `S`, the partition `Q` and the outcome
    /// change of each unit.
    pub const fn builder(
        treated: &'a [bool],
        partition: &'a [bool],
        change: &'a [f64],
    ) -> TripleDidDataBuilder<'a> {
        TripleDidDataBuilder {
            data: Self {
                treated,
                partition,
                change,
                weights: None,
                covariates: None,
                clusters: None,
            },
        }
    }

    /// Whether each unit is in the group that is treated, `S`.
    #[must_use]
    pub const fn treated(&self) -> &'a [bool] {
        self.treated
    }

    /// Whether each unit is in the eligible partition, `Q`.
    #[must_use]
    pub const fn partition(&self) -> &'a [bool] {
        self.partition
    }

    /// The outcome change of each unit.
    #[must_use]
    pub const fn change(&self) -> &'a [f64] {
        self.change
    }

    /// The number of units.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.change.len()
    }

    /// Whether there are no units, which the builder refuses, so always false.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.change.is_empty()
    }

    /// The subgroup of unit `i`, numbered as `triplediff` numbers them.
    pub(crate) const fn subgroup(&self, i: usize) -> u8 {
        match (self.treated[i], self.partition[i]) {
            (true, true) => 4,
            (true, false) => 3,
            (false, true) => 2,
            (false, false) => 1,
        }
    }

    /// The design row of unit `i`: the intercept, then the covariates.
    pub(crate) fn design_row(&self, i: usize) -> Vec<f64> {
        let mut row = vec![1.0];
        if let Some(x) = self.covariates {
            row.extend((0..x.ncols()).map(|j| x[(i, j)]));
        }
        row
    }
}

impl<'a> TripleDidDataBuilder<'a> {
    /// Prior weights, one per unit.
    pub const fn weights(mut self, weights: CaseWeights<'a>) -> Self {
        self.data.weights = Some(weights.as_slice());
        self
    }

    /// Covariates, one row per unit, without an intercept.
    pub const fn covariates(mut self, covariates: MatRef<'a, f64>) -> Self {
        self.data.covariates = Some(covariates);
        self
    }

    /// Cluster codes, one per unit.
    pub const fn clusters(mut self, clusters: &'a [u32]) -> Self {
        self.data.clusters = Some(clusters);
        self
    }

    /// The validated data.
    ///
    /// # Errors
    ///
    /// [`Error::Input`]: [`InputError::Empty`] without units,
    /// [`InputError::TooLarge`] for more units than `u32` numbers,
    /// [`InputError::Length`] for a column of the wrong length,
    /// [`InputError::NotFinite`] for a change, weight or covariate that is not
    /// finite and [`InputError::Domain`] for a weight that is not positive.
    pub fn build(self) -> Result<TripleDidData<'a>, Error> {
        let data = self.data;
        let n = data.change.len();
        if n == 0 {
            return Err(InputError::Empty { what: "change" }.into());
        }
        check::fits_u32("units of a triple difference", n)?;
        check::finite("change", data.change)?;
        check::same_length("treated", n, data.treated.len())?;
        check::same_length("partition", n, data.partition.len())?;
        if let Some(weights) = data.weights {
            check::same_length("weights", n, weights.len())?;
            check::finite("weights", weights)?;
            if let Some(&value) = weights.iter().find(|&&w| w <= 0.0) {
                return Err(domain("weights", value, "(0, inf)"));
            }
        }
        if let Some(x) = data.covariates {
            check::same_length("covariates", n, x.nrows())?;
            for j in 0..x.ncols() {
                if let Some(row) = (0..n).find(|&i| !x[(i, j)].is_finite()) {
                    return Err(InputError::NotFinite {
                        what: "covariates",
                        row,
                        column: None,
                    }
                    .into());
                }
            }
        }
        if let Some(clusters) = data.clusters {
            check::same_length("clusters", n, clusters.len())?;
        }
        Ok(data)
    }
}
