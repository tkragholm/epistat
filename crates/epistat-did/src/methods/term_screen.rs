//! The covariates of a panel that vary in both arms and are linearly
//! independent.
//!
//! A subgroup can hold a covariate constant that varies in the whole
//! sample, and a set of indicators can become dependent on the intercept
//! when a level is absent. [`TermScreen`] reduces a list of covariates to
//! those a doubly robust fit of the panel can use, before the fit.
//!
//! ```
//! use epistat_core::Table;
//! use epistat_did::TermScreen;
//!
//! let table = Table::builder()
//!     .col("unit", vec![1_u32, 1, 2, 2, 3, 3, 4, 4])
//!     .col("exposed", vec![true, true, true, true, false, false, false, false])
//!     .col("age", vec![31.0, 31.0, 28.0, 28.0, 40.0, 40.0, 33.0, 33.0])
//!     .col("urban", vec![1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0])
//!     .col("years", vec![62.0, 62.0, 56.0, 56.0, 80.0, 80.0, 66.0, 66.0])
//!     .build()?;
//! let kept = TermScreen::new(1e-8)
//!     .id("unit")
//!     .treated("exposed")
//!     .candidates(["age", "urban", "years"])
//!     .select(&table)?;
//! // `urban` is constant among the exposed, and `years` is twice `age`.
//! assert_eq!(kept, ["age"]);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # Algorithm
//!
//! 1. Each unit has the smallest of its values of a covariate and is
//!    treated when any of its rows is, so that repeated rows of a unit do
//!    not count as variation. A covariate is kept when it has more than one
//!    distinct value among the units of each arm present
//!    ([`varying_in_each_arm`]).
//! 2. With the intercept first and the covariates in the order given, a
//!    covariate $x_j$ is kept when the weighted sum of squares of its
//!    residual on the columns kept before it, over all rows, is more than
//!    the tolerance $\tau$ times its own,
//!    $\sum_i w_i \hat e_{ij}^2 > \tau \sum_i w_i x_{ij}^2$, the rule
//!    [`Pruning::Pooled`](crate::engine::nuisance::Pruning::Pooled).
//!
//! The first step reads the units and the second the rows, so a unit
//! observed more often has more weight in the second.

use epistat_core::{CaseWeights, CodeOrder, Table, Weights};
use epistat_linalg::MatRef;

use crate::error::Error;
use crate::methods::bind::{binary, codes, numeric, required};
use crate::methods::fixed_baseline::varying_in_each_arm;
use crate::methods::two_period::TwoPeriodData;
use crate::methods::two_period::nuisance::{Pruning, independent_columns};

epistat_core::spec! {
    /// The covariates that vary in both arms of a panel and are linearly
    /// independent with an intercept. See the [module documentation](self).
    #[derive(Debug, Clone, PartialEq)]
    pub struct TermScreen {
        required {
            /// The share of a covariate's weighted sum of squares left after
            /// projection on those before it at or below which it is
            /// dependent.
            tolerance / get_tolerance: f64, r _;
        }
        maybe {
            /// The column of the unit.
            id / get_id: String as into, r _;
            /// The column of whether the row's unit is treated.
            treated / get_treated: String as into, r _;
            /// The numeric columns of the covariates, in the order in which
            /// they are preferred.
            candidates / get_candidates: Vec<String> as list, r _;
            /// The weights of the rows, of any kind.
            weights / get_weights: Weights, r _;
        }
    }
}

impl TermScreen {
    /// The names of the covariates kept, in the order given; none without
    /// candidates or from a table without rows.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a role that is not set, a column that is
    /// missing, of the wrong kind or null, a covariate that is not finite,
    /// weights that are negative or all zero, and a tolerance that is
    /// negative or not finite.
    pub fn select(&self, table: &Table<'_>) -> Result<Vec<String>, Error> {
        let names = self.candidates.as_deref().unwrap_or_default();
        let (unit, labels) = codes(
            "id",
            required(self.id.as_ref(), "id")?,
            table,
            CodeOrder::Natural,
        )?;
        let treated = binary(
            "treated",
            required(self.treated.as_ref(), "treated")?,
            table,
        )?;
        if names.is_empty() || unit.is_empty() {
            return Ok(Vec::new());
        }
        let columns = names
            .iter()
            .map(|name| numeric("candidates", name, table))
            .collect::<Result<Vec<_>, _>>()?;
        let n_units = labels.len();
        let mut arm = vec![false; n_units];
        for (&unit, &treated) in unit.iter().zip(&treated) {
            arm[unit as usize] |= treated;
        }
        let mut smallest = vec![f64::INFINITY; n_units * names.len()];
        for (column, smallest) in columns.iter().zip(smallest.chunks_exact_mut(n_units)) {
            for (&unit, &value) in unit.iter().zip(column) {
                let least = &mut smallest[unit as usize];
                *least = least.min(value);
            }
        }
        let varying = varying_in_each_arm(
            &arm,
            MatRef::from_column_major_slice(&smallest, n_units, names.len()),
        )?;
        if varying.is_empty() {
            return Ok(Vec::new());
        }
        let candidates: Vec<f64> = varying
            .iter()
            .flat_map(|&j| columns[j].iter().copied())
            .collect();
        let weights = self
            .weights
            .as_ref()
            .map(|weights| numeric("weights", weights.column(), table))
            .transpose()?;
        let unchanged = vec![0.0; unit.len()];
        let mut sample = TwoPeriodData::panel(&treated, &unchanged).covariates(
            MatRef::from_column_major_slice(&candidates, unit.len(), varying.len()),
        );
        if let Some(weights) = &weights {
            sample = sample.weights(CaseWeights::new(weights)?);
        }
        // The first flag is the intercept's.
        let kept = independent_columns(&sample.build()?, Pruning::Pooled, self.tolerance)?;
        Ok(varying
            .iter()
            .zip(kept.iter().skip(1))
            .filter(|&(_, &keep)| keep)
            .map(|(&j, _)| names[j].clone())
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use epistat_core::InputError;

    use super::*;

    /// Five units, the last observed twice, with a covariate that changes
    /// only within a unit.
    fn table() -> Table<'static> {
        Table::builder()
            .col("unit", vec!["e", "a", "b", "c", "d", "d"])
            .col("exposed", vec![true, true, false, false, true, true])
            .col("x", vec![1.0, 2.0, 1.0, 5.0, 3.0, 3.0])
            .col("late", vec![0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
            .col("not_x", vec![0.0, -1.0, 0.0, -4.0, -2.0, -2.0])
            .col("weight", vec![1.0, 0.5, 1.0, 1.0, 2.0, 2.0])
            .build()
            .expect("table")
    }

    fn screen(terms: &[&str]) -> TermScreen {
        TermScreen::new(1e-8)
            .id("unit")
            .treated("exposed")
            .weights(Weights::prior("weight"))
            .candidates(terms.iter().copied())
    }

    #[test]
    fn variation_within_a_unit_does_not_count() {
        assert_eq!(screen(&["late", "x"]).select(&table()).unwrap(), ["x"]);
    }

    #[test]
    fn the_first_of_a_dependent_pair_is_kept() {
        assert_eq!(screen(&["x", "not_x"]).select(&table()).unwrap(), ["x"]);
        assert_eq!(screen(&["not_x", "x"]).select(&table()).unwrap(), ["not_x"]);
    }

    #[test]
    fn no_candidates_give_none_and_a_missing_column_is_named() {
        assert_eq!(screen(&[]).select(&table()).unwrap(), [""; 0]);
        let error = screen(&["age"]).select(&table()).unwrap_err();
        assert!(error.to_string().contains("age"), "{error}");
        assert!(matches!(
            TermScreen::new(1e-8).select(&table()),
            Err(Error::Input(InputError::RoleNotSet { role: "id" }))
        ));
    }
}
