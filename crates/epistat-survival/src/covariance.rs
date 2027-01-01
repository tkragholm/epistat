//! The [`Covariance`] results of the estimators, from the row-major values
//! they form.
//!
//! An entry that is not finite is undefined and becomes `None`, as an entry
//! the estimator leaves undefined already is. Every finite entry keeps its
//! bits.
//!
//! [`OfCoefficients`] is a covariance read beside its coefficients, where an
//! entry is missing for one of two reasons: the coefficient is aliased and
//! adds nothing, or the covariance is undefined.

use epistat_core::Covariance;

use crate::error::Result;

/// The `dim x dim` matrix of the row-major `values`.
///
/// # Errors
///
/// [`InputError::Length`](epistat_core::InputError::Length) unless there are
/// `dim * dim` values.
pub(crate) fn from_options(dim: usize, values: Vec<Option<f64>>) -> Result<Covariance> {
    let values = values
        .into_iter()
        .map(|value| value.filter(|v| v.is_finite()))
        .collect();
    Ok(Covariance::new(dim, values)?)
}

/// The `dim x dim` matrix of the row-major `values`, each defined where it
/// is finite.
///
/// # Errors
///
/// As [`from_options`].
pub(crate) fn from_values(dim: usize, values: &[f64]) -> Result<Covariance> {
    Ok(Covariance::new(
        dim,
        values.iter().map(|&v| v.is_finite().then_some(v)).collect(),
    )?)
}

/// The `dim x dim` matrix with every entry undefined.
///
/// # Errors
///
/// [`InputError::TooLarge`](epistat_core::InputError::TooLarge) when
/// `dim * dim` overflows.
pub(crate) fn undefined(dim: usize) -> Result<Covariance> {
    let size = dim
        .checked_mul(dim)
        .ok_or(epistat_core::InputError::TooLarge {
            what: "covariance",
            limit: usize::MAX as u64,
            found: u64::MAX,
        })?;
    Ok(Covariance::new(dim, vec![None; size])?)
}

/// The `count` matrices of `dim x dim` in the row-major `values`, one block
/// of `dim * dim` after the other.
///
/// # Errors
///
/// [`InputError::Length`](epistat_core::InputError::Length) unless there are
/// `count * dim * dim` values.
pub(crate) fn blocks(count: usize, dim: usize, values: &[f64]) -> Result<Vec<Covariance>> {
    let size = dim * dim;
    epistat_core::check::same_length("covariance", count * size, values.len())?;
    (0..count)
        .map(|t| from_values(dim, &values[t * size..(t + 1) * size]))
        .collect()
}

/// [`blocks`] of values that may be undefined.
///
/// # Errors
///
/// As [`blocks`].
pub(crate) fn option_blocks(
    count: usize,
    dim: usize,
    values: &[Option<f64>],
) -> Result<Vec<Covariance>> {
    let size = dim * dim;
    epistat_core::check::same_length("covariance", count * size, values.len())?;
    (0..count)
        .map(|t| from_options(dim, values[t * size..(t + 1) * size].to_vec()))
        .collect()
}

/// The covariance of fitted coefficients, for the variance of their linear
/// combinations.
///
/// An aliased coefficient counts as 0, so its entries add nothing to a
/// combination. Any other entry without a value is undefined, and so is the
/// variance of every combination that gives it weight, as in
/// [`Covariance::quadratic`]. A robust covariance from one cluster is of the
/// second kind in every entry.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct OfCoefficients {
    dim: usize,
    /// The row-major entries, 0 where there is no value.
    values: Vec<f64>,
    /// The undefined entries between coefficients that are not aliased.
    undefined: Vec<(usize, usize)>,
}

impl OfCoefficients {
    /// The covariance of `coefficients`, those without a value being aliased.
    ///
    /// # Errors
    ///
    /// [`InputError::Length`](epistat_core::InputError::Length) unless
    /// `covariance` has one row per coefficient.
    pub(crate) fn new(coefficients: &[Option<f64>], covariance: &Covariance) -> Result<Self> {
        let dim = coefficients.len();
        epistat_core::check::same_length("covariance", dim, covariance.dim())?;
        let entries = covariance.as_slice();
        let undefined = (0..dim * dim)
            .filter(|&k| entries[k].is_none())
            .map(|k| (k / dim, k % dim))
            .filter(|&(i, j)| coefficients[i].is_some() && coefficients[j].is_some())
            .collect();
        Ok(Self {
            dim,
            values: entries.iter().map(|v| v.unwrap_or(0.0)).collect(),
            undefined,
        })
    }

    /// The covariance $a^\top V b$ of two combinations, `None` when an
    /// undefined entry has a weight other than 0 on both sides. The sum runs
    /// over `b` within `a`.
    pub(crate) fn bilinear(&self, a: &[f64], b: &[f64]) -> Option<f64> {
        if self
            .undefined
            .iter()
            .any(|&(i, j)| a[i] != 0.0 && b[j] != 0.0)
        {
            return None;
        }
        let p = self.dim;
        let mut total = 0.0;
        for i in 0..p {
            let mut row = 0.0;
            for j in 0..p {
                row += self.values[i * p + j] * b[j];
            }
            total += a[i] * row;
        }
        Some(total)
    }

    /// The variance $a^\top V a$ of one combination, as
    /// [`bilinear`](Self::bilinear).
    pub(crate) fn quadratic(&self, a: &[f64]) -> Option<f64> {
        self.bilinear(a, a)
    }

    /// The variance of the combination over `columns` alone, summed in their
    /// order.
    pub(crate) fn quadratic_over(&self, columns: &[usize], a: &[f64]) -> Option<f64> {
        let weighted = |j: usize| a[j] != 0.0 && columns.contains(&j);
        if self
            .undefined
            .iter()
            .any(|&(i, j)| weighted(i) && weighted(j))
        {
            return None;
        }
        let mut total = 0.0;
        for &i in columns {
            let mut row = 0.0;
            for &j in columns {
                row += self.values[i * self.dim + j] * a[j];
            }
            total += a[i] * row;
        }
        Some(total)
    }
}

/// The square root of a variance, `None` for one that is undefined, below 0
/// or not finite.
pub(crate) fn standard_error(variance: Option<f64>) -> Option<f64> {
    variance
        .filter(|v| *v >= 0.0 && v.is_finite())
        .map(f64::sqrt)
}

#[cfg(test)]
mod tests {
    use super::{OfCoefficients, standard_error};
    use epistat_core::Covariance;

    #[test]
    fn an_aliased_coefficient_adds_nothing_and_an_undefined_entry_carries_over() {
        let b = [Some(0.5), None, Some(-1.0)];
        let (v, n) = (Some(2.0), None);
        let aliased = Covariance::new(3, vec![v, n, Some(0.5), n, n, n, Some(0.5), n, v]).unwrap();
        let aliased = OfCoefficients::new(&b, &aliased).unwrap();
        assert_eq!(aliased.quadratic(&[1.0, 7.0, 1.0]), Some(5.0));
        assert_eq!(aliased.quadratic_over(&[2], &[1.0, 7.0, 1.0]), v);

        let one_cluster = Covariance::new(3, vec![None; 9]).unwrap();
        let one_cluster = OfCoefficients::new(&b, &one_cluster).unwrap();
        assert_eq!(one_cluster.quadratic(&[1.0, 0.0, 0.0]), None);
        assert_eq!(one_cluster.bilinear(&[1.0, 0.0, 0.0], &[0.0; 3]), Some(0.0));
        assert_eq!(one_cluster.quadratic(&[0.0, 7.0, 0.0]), Some(0.0));
        assert_eq!(one_cluster.quadratic_over(&[0], &[1.0, 0.0, 0.0]), None);

        let wrong = Covariance::new(2, vec![v; 4]).unwrap();
        assert!(OfCoefficients::new(&b, &wrong).is_err());
    }

    #[test]
    fn a_standard_error_needs_a_finite_variance_of_at_least_0() {
        assert_eq!(standard_error(Some(4.0)), Some(2.0));
        for variance in [None, Some(-1e-20), Some(f64::NAN), Some(f64::INFINITY)] {
            assert_eq!(standard_error(variance), None);
        }
    }
}
