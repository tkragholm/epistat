//! A design and outcome built from the caller's rows, with the exposure set to 1
//! and to 0 for counterfactual contrasts.

use epistat_core::{InputError, Matrix};
use epistat_linalg::{Mat, MatRef};

use crate::Error;
use crate::data::CostData;
use crate::preprocess::{column_has_variation, drop_constant_columns};

/// Default threshold where two-part models are treated as not applicable.
pub const TWO_PART_NOT_APPLICABLE_POSITIVE_SHARE: f64 = 0.995;

/// The design and outcome of a counterfactual contrast, with the designs of
/// every row exposed and every row unexposed.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct CounterfactualDesign {
    /// The design, without its constant columns other than the intercept.
    pub x: Matrix,
    /// The outcome.
    pub y: Vec<f64>,
    /// The design with the exposure set to 1.
    pub x_treated: Matrix,
    /// The design with the exposure set to 0.
    pub x_control: Matrix,
    /// The column of the exposure in `x`.
    pub exposure_column: usize,
    /// The column of the caller's design that each column of `x` is, so that
    /// a coefficient can be mapped back to the caller's column.
    pub kept_columns: Vec<usize>,
    /// The number of rows.
    pub n_rows: usize,
    /// The number of positive outcomes.
    pub n_positive: usize,
}

impl CounterfactualDesign {
    /// The design and outcome as data.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] when the design holds a value that is not finite.
    pub fn data(&self) -> Result<CostData<'_>, Error> {
        CostData::builder(view(&self.x), &self.y).build()
    }

    /// The design with the exposure set to 1, as a view a model predicts on.
    #[must_use]
    pub fn treated(&self) -> MatRef<'_, f64> {
        view(&self.x_treated)
    }

    /// The design with the exposure set to 0, as a view a model predicts on.
    #[must_use]
    pub fn control(&self) -> MatRef<'_, f64> {
        view(&self.x_control)
    }
}

/// A row-major matrix as a faer view, without a copy.
fn view(m: &Matrix) -> MatRef<'_, f64> {
    MatRef::from_row_major_slice(m.as_slice(), m.n_rows(), m.n_columns())
}

/// A faer matrix as a [`Matrix`]; its entries are finite.
fn to_matrix(m: &Mat<f64>) -> Matrix {
    Matrix::from_fn(m.nrows(), m.ncols(), |i, j| m[(i, j)]).expect("a finite design")
}

/// Return whether two-part models are applicable for a positive outcome share.
#[must_use]
pub fn two_part_applicability(positive_share: f64) -> bool {
    positive_share < TWO_PART_NOT_APPLICABLE_POSITIVE_SHARE
}

impl CounterfactualDesign {
    /// The design `x` and outcome `y`, with the exposure in column
    /// `exposure_column` set to 1 and to 0 in two copies of the design. The
    /// columns other than the intercept that are constant within
    /// `constant_column_tolerance` are dropped first.
    ///
    /// Only the exposure column changes between the two designs, so a design
    /// with a term that involves the exposure, such as an interaction, gives
    /// designs that do not set that term; build the two designs by hand for
    /// such a model.
    ///
    /// ```
    /// use epistat_linalg::Mat;
    /// use epistat_semicontinuous::counterfactual::CounterfactualDesign;
    ///
    /// let x = Mat::from_fn(4, 3, |i, j| match j {
    ///     0 => 1.0,
    ///     1 => (i % 2) as f64,
    ///     _ => i as f64,
    /// });
    /// let y = [0.0, 3.0, 1.5, 4.0];
    /// let design = CounterfactualDesign::new(x.as_ref(), &y, 1, 1e-12)?;
    /// assert_eq!(design.x_treated.get(0, 1), Some(1.0));
    /// assert_eq!(design.n_positive, 3);
    /// # Ok::<(), epistat_semicontinuous::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for no rows, an outcome of the wrong length, an
    /// exposure column outside the design, an outcome that is not finite or
    /// negative, or a design value that is not finite; [`Error::Invalid`] when
    /// the exposure does not vary or was dropped as constant.
    pub fn new(
        x: MatRef<'_, f64>,
        y: &[f64],
        exposure_column: usize,
        constant_column_tolerance: f64,
    ) -> Result<Self, Error> {
        let (n_rows, design_columns) = (x.nrows(), x.ncols());
        epistat_core::check::non_empty("rows", n_rows)?;
        epistat_core::check::same_length("y", n_rows, y.len())?;
        if exposure_column >= design_columns {
            return Err(crate::error::domain(
                "exposure column",
                exposure_column as f64,
                "a column of the design",
            ));
        }
        for (row_idx, &value) in y.iter().enumerate() {
            if !value.is_finite() {
                return Err(InputError::NotFinite {
                    what: "outcome",
                    row: row_idx,
                    column: None,
                }
                .into());
            }
            if value < 0.0 {
                return Err(InputError::Domain {
                    what: "outcome",
                    value,
                    domain: "[0, inf)",
                    row: Some(row_idx),
                }
                .into());
            }
        }
        let n_positive = y.iter().filter(|&&value| value > 0.0).count();
        let y_values = y.to_vec();
        for j in 0..design_columns {
            if let Some(row) = (0..n_rows).find(|&i| !x[(i, j)].is_finite()) {
                return Err(InputError::NotFinite {
                    what: "design",
                    row,
                    column: Some(j),
                }
                .into());
            }
        }

        if !column_has_variation(x, exposure_column, constant_column_tolerance) {
            return Err(Error::Invalid {
                what: "the exposure does not vary",
            });
        }

        let (x, kept_columns) =
            drop_constant_columns(x, constant_column_tolerance, &[0, exposure_column]);
        let Some(exposure_col_reindexed) = kept_columns
            .iter()
            .position(|column| *column == exposure_column)
        else {
            return Err(Error::Invalid {
                what: "the exposure column was dropped as constant",
            });
        };

        let mut x_treated = x.clone();
        let mut x_control = x.clone();
        for row_idx in 0..n_rows {
            x_treated[(row_idx, exposure_col_reindexed)] = 1.0;
            x_control[(row_idx, exposure_col_reindexed)] = 0.0;
        }

        Ok(Self {
            x: to_matrix(&x),
            y: y_values,
            x_treated: to_matrix(&x_treated),
            x_control: to_matrix(&x_control),
            exposure_column: exposure_col_reindexed,
            kept_columns,
            n_rows,
            n_positive,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{CounterfactualDesign, two_part_applicability};
    use crate::Error;
    use epistat_core::InputError;
    use epistat_linalg::Mat;

    /// An intercept, the exposure, a follow-up count and sex, for rows of
    /// `(outcome, exposed, followup, male)`.
    fn design(rows: &[(f64, bool, i32, bool)]) -> (Mat<f64>, Vec<f64>) {
        let x = Mat::from_fn(rows.len(), 4, |i, j| {
            let (_, exposed, followup, male) = rows[i];
            match j {
                0 => 1.0,
                1 => f64::from(u8::from(exposed)),
                2 => f64::from(followup),
                _ => f64::from(u8::from(male)),
            }
        });
        (x, rows.iter().map(|row| row.0).collect())
    }

    #[test]
    fn no_rows_are_refused() {
        let (x, y) = design(&[]);
        let result = CounterfactualDesign::new(x.as_ref(), &y, 1, 1e-12);
        assert!(matches!(
            result,
            Err(Error::Input(InputError::Empty { .. }))
        ));
    }

    #[test]
    fn an_outcome_that_is_not_finite_is_refused() {
        let (x, y) = design(&[(f64::NAN, true, 0, false)]);
        let result = CounterfactualDesign::new(x.as_ref(), &y, 1, 1e-12);
        assert!(matches!(
            result,
            Err(Error::Input(InputError::NotFinite { row: 0, .. }))
        ));
    }

    #[test]
    fn the_designs_set_the_exposure() {
        let (x, y) = design(&[(0.0, false, 0, false), (10.0, true, 1, true)]);
        let prepared = CounterfactualDesign::new(x.as_ref(), &y, 1, 1e-12).expect("design");
        assert_eq!(prepared.n_rows, 2);
        assert_eq!(prepared.n_positive, 1);
        assert_eq!(prepared.x_treated.get(0, 1), Some(1.0));
        assert_eq!(prepared.x_control.get(0, 1), Some(0.0));
        assert_eq!(prepared.kept_columns, [0, 1, 2, 3]);
        assert_eq!(prepared.treated().ncols(), 4);
        assert_eq!(prepared.exposure_column, 1);
        assert!(prepared.data().is_ok());
    }

    #[test]
    fn a_negative_outcome_or_a_short_outcome_is_refused() {
        let (x, y) = design(&[(-1.0, true, 0, false)]);
        let result = CounterfactualDesign::new(x.as_ref(), &y, 1, 1e-12);
        assert!(matches!(
            result,
            Err(Error::Input(InputError::Domain { row: Some(0), .. }))
        ));
        let result = CounterfactualDesign::new(x.as_ref(), &[], 1, 1e-12);
        assert!(matches!(result, Err(Error::Input(_))));
    }

    #[test]
    fn two_part_applicability_respects_default_threshold() {
        assert!(two_part_applicability(0.5));
        assert!(!two_part_applicability(0.995));
    }
}
