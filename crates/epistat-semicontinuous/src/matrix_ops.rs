use epistat_linalg::{Accum, Mat, MatRef, Par, matmul};
use epistat_stats::sum::lanes;

/// `lhs * rhs` on the calling thread. faer's `*` operator runs on faer's
/// global parallelism, whose threads mostly wait at a barrier on products of
/// a few columns by many rows.
pub(crate) fn product(lhs: MatRef<'_, f64>, rhs: MatRef<'_, f64>) -> Mat<f64> {
    let mut out = Mat::zeros(lhs.nrows(), rhs.ncols());
    matmul(out.as_mut(), Accum::Replace, lhs, rhs, 1.0, Par::Seq);
    out
}

#[must_use]
pub fn select_rows(matrix: &Mat<f64>, indices: &[usize]) -> Mat<f64> {
    select_rows_ref(matrix.as_ref(), indices)
}

/// [`select_rows`] on a borrowed matrix.
#[must_use]
pub fn select_rows_ref(matrix: MatRef<'_, f64>, indices: &[usize]) -> Mat<f64> {
    epistat_linalg::design::select_rows(matrix, indices)
}

#[must_use]
pub fn select_values(vector: &Mat<f64>, indices: &[usize]) -> Mat<f64> {
    select_values_ref(vector.as_ref(), indices)
}

/// [`select_values`] on a borrowed column.
#[must_use]
pub fn select_values_ref(vector: MatRef<'_, f64>, indices: &[usize]) -> Mat<f64> {
    Mat::from_fn(indices.len(), 1, |i, _| vector[(indices[i], 0)])
}

// ── Design-matrix centering ──────────────────────────────────────────────────────────
//
// On an uncentered design the intercept of a log-link GLM (Tweedie or gamma) absorbs the
// whole offset and can sit far above `ln(mean y)`, near the bound of `exp_clamped_in_place`
// (η = ±30). IRLS and the marginal standardisation then clamp η, which gives a degenerate
// fit and counterfactual means that collapse onto each other.
//
// Centering the non-intercept columns is a reparametrisation that leaves `Xβ`, the fitted
// means, and the deviance invariant, but keeps the intercept at ≈ `ln(mean y)` and the
// information matrix well-conditioned, so η stays in the data-supported range and the clamp
// never fires. Callers fit on the centered design and map the coefficients back to the
// raw-x scale before computing SE/cov, predictions, and marginal effects, so nothing
// downstream sees the centered scale.

const CONSTANT_COLUMN_TOL: f64 = 1e-12;

pub(crate) fn column_is_constant(x: MatRef<'_, f64>, column: usize) -> bool {
    let n = x.nrows();
    if n == 0 {
        return true;
    }
    let first = x[(0, column)];
    (1..n).all(|i| (x[(i, column)] - first).abs() <= CONSTANT_COLUMN_TOL)
}

/// Sample-weighted column means for centering the design, or `None` when centering must be
/// skipped (empty design, or column 0 is not a constant intercept — with no free intercept
/// to absorb the shift, centering would change the fitted model).
///
/// `means[0]` is `0.0` (the intercept is never centered); any other CONSTANT column also
/// gets `0.0` so centering leaves it intact (centering a constant column would zero it and
/// make $X^\top W X$ singular). Every remaining column gets its weighted mean.
#[must_use]
pub(crate) fn weighted_column_means(
    x: MatRef<'_, f64>,
    weights: Option<MatRef<'_, f64>>,
) -> Option<Vec<f64>> {
    let (n, p) = (x.nrows(), x.ncols());
    if n == 0 || p == 0 || !column_is_constant(x, 0) {
        return None;
    }
    let weight_sum: f64 = weights.map_or(n as f64, |w| lanes::sum(crate::utils::col_slice(w, 0)));
    if !weight_sum.is_finite() || weight_sum <= 0.0 {
        return None;
    }
    let mut means = vec![0.0_f64; p];
    let varying: Vec<usize> = (1..p).filter(|&j| !column_is_constant(x, j)).collect();
    let unit_weights;
    let weight_column: &[f64] = if let Some(weights) = weights {
        crate::utils::col_slice(weights, 0)
    } else {
        unit_weights = vec![1.0_f64; n];
        &unit_weights
    };
    // Each column's weighted sum is a dot product by the lanes of epistat-stats.
    for &j in &varying {
        means[j] = lanes::dot(weight_column, crate::utils::col_slice(x, j)) / weight_sum;
    }
    Some(means)
}

/// Return `x` with each column shifted by `-means[j]` (the intercept and any constant
/// column carry `means[j] == 0.0`, so they pass through unchanged).
#[must_use]
pub(crate) fn center_columns(x: MatRef<'_, f64>, means: &[f64]) -> Mat<f64> {
    Mat::from_fn(x.nrows(), x.ncols(), |i, j| x[(i, j)] - means[j])
}

/// Working memory of the dense fits: the copies of the design that a fit of
/// the two-part, Tweedie or log-normal model forms from its data, the
/// centred design and the positive rows.
///
/// [`TwoPart::fit_data_with`](crate::TwoPart::fit_data_with),
/// [`Tweedie::fit_data_with`](crate::Tweedie::fit_data_with) and
/// [`LogNormal::fit_data_with`](crate::LogNormal::fit_data_with) form them
/// here rather than in new allocations, so a caller that fits many times,
/// such as a bootstrap, allocates them once. A two-part fit forms its centred
/// design and then its positive rows in the same room, so it holds one copy
/// of the design at a time.
///
/// One scratch serves one fit at a time, so a caller that fits in parallel
/// keeps one per worker. It keeps the room of the largest fit it served and
/// carries nothing else from one fit to the next: a result does not depend
/// on what it held before.
#[derive(Debug, Default)]
pub struct DesignScratch {
    pub(crate) design: DesignBuffer,
    pub(crate) rows: DesignBuffer,
}

/// Column-major room for a design that a fit forms from its data, such as the
/// centred design or the positive rows, kept from one fit to the next so that
/// a fit allocates it only when it needs more room than any fit before.
///
/// The values written are those of [`center_columns`] and [`select_rows`],
/// and the fits read them through a view of the same shape, so a design held
/// here gives the bits of the matrix those functions return.
#[derive(Debug, Default)]
pub(crate) struct DesignBuffer {
    values: Vec<f64>,
    rows: usize,
    columns: usize,
}

impl DesignBuffer {
    /// The first `rows * columns` values, for a design of that shape.
    fn reshape(&mut self, rows: usize, columns: usize) -> &mut [f64] {
        let len = rows * columns;
        if self.values.len() < len {
            self.values.resize(len, 0.0);
        }
        self.rows = rows;
        self.columns = columns;
        &mut self.values[..len]
    }

    /// The design held.
    pub(crate) fn view(&self) -> MatRef<'_, f64> {
        let len = self.rows * self.columns;
        MatRef::from_column_major_slice(&self.values[..len], self.rows, self.columns)
    }

    /// Holds `x` with each column shifted by `-means[j]`, as [`center_columns`].
    pub(crate) fn centred(&mut self, x: MatRef<'_, f64>, means: &[f64]) -> MatRef<'_, f64> {
        let (n, p) = (x.nrows(), x.ncols());
        let values = self.reshape(n, p);
        if n > 0 {
            for (j, column) in values.chunks_exact_mut(n).enumerate() {
                for (i, value) in column.iter_mut().enumerate() {
                    *value = x[(i, j)] - means[j];
                }
            }
        }
        self.view()
    }

    /// Holds the rows `rows` of `x`, in that order, as [`select_rows`].
    pub(crate) fn gathered(&mut self, x: MatRef<'_, f64>, rows: &[usize]) -> MatRef<'_, f64> {
        let (n, p) = (rows.len(), x.ncols());
        let values = self.reshape(n, p);
        if n > 0 {
            for (j, column) in values.chunks_exact_mut(n).enumerate() {
                for (value, &i) in column.iter_mut().zip(rows) {
                    *value = x[(i, j)];
                }
            }
        }
        self.view()
    }

    /// Shifts each column of the design held by `-means[j]`, as
    /// [`center_columns`] would shift a copy of it.
    pub(crate) fn centre_in_place(&mut self, means: &[f64]) -> MatRef<'_, f64> {
        let n = self.rows;
        let len = n * self.columns;
        if n > 0 {
            for (column, &mean) in self.values[..len].chunks_exact_mut(n).zip(means) {
                for value in column {
                    *value -= mean;
                }
            }
        }
        self.view()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weighted_column_means_exempts_intercept_and_constant_columns() {
        // col 0 = intercept (exempt), col 1 = constant 5.0 (exempt), col 2 = varying.
        let x = Mat::from_fn(4, 3, |i, j| match j {
            0 => 1.0,
            1 => 5.0,
            _ => f64::from(u32::try_from(i).unwrap()), // 0,1,2,3 -> mean 1.5
        });
        let means = weighted_column_means(x.as_ref(), None).expect("intercept present");
        assert!(
            (means[0] - 0.0).abs() < 1e-12,
            "intercept must not be centered"
        );
        assert!(
            (means[1] - 0.0).abs() < 1e-12,
            "constant column must not be centered"
        );
        assert!((means[2] - 1.5).abs() < 1e-12, "varying column mean");
    }

    fn bits(x: MatRef<'_, f64>) -> Vec<u64> {
        (0..x.ncols())
            .flat_map(|j| (0..x.nrows()).map(move |i| x[(i, j)].to_bits()))
            .collect()
    }

    #[test]
    fn a_buffer_holds_the_values_of_the_copies() {
        let x = Mat::from_fn(9, 3, |i, j| {
            if j == 0 {
                1.0
            } else {
                f64::from(u32::try_from(i * 7 % 5 + j).unwrap()) * 0.3
            }
        });
        let means = [0.0, 1.1, -0.7];
        let rows = [4, 0, 4, 8, 2];
        let mut buffer = DesignBuffer::default();
        for _ in 0..2 {
            assert_eq!(
                bits(buffer.centred(x.as_ref(), &means)),
                bits(center_columns(x.as_ref(), &means).as_ref())
            );
            let selected = select_rows_ref(x.as_ref(), &rows);
            assert_eq!(
                bits(buffer.gathered(x.as_ref(), &rows)),
                bits(selected.as_ref())
            );
            assert_eq!(
                bits(buffer.centre_in_place(&means)),
                bits(center_columns(selected.as_ref(), &means).as_ref())
            );
            assert_eq!(buffer.gathered(x.as_ref(), &[]).nrows(), 0);
        }
    }

    #[test]
    fn weighted_column_means_skips_when_no_intercept() {
        // Column 0 is not constant -> no usable intercept -> centering must be skipped.
        let x = Mat::from_fn(4, 2, |i, j| f64::from(u32::try_from(i + j).unwrap()));
        assert!(weighted_column_means(x.as_ref(), None).is_none());
    }

    #[test]
    fn weighted_column_means_uses_weights() {
        let x = Mat::from_fn(3, 2, |i, j| if j == 0 { 1.0 } else { [0.0, 10.0, 20.0][i] });
        let w = Mat::from_fn(3, 1, |i, _| [1.0, 1.0, 2.0][i]); // weighted mean = (0+10+40)/4 = 12.5
        let means = weighted_column_means(x.as_ref(), Some(w.as_ref())).expect("intercept present");
        assert!((means[1] - 12.5).abs() < 1e-12);
    }
}
