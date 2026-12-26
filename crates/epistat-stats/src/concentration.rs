//! How unequally a total is shared.
//!
//! # Formula
//!
//! With the values in ascending order $x_{(1)} \le \dots \le x_{(n)}$, the
//! Gini coefficient is
//!
//! $$
//! G = \frac{2 \sum_i i \thinspace x_{(i)}}{n \sum_i x_i} - \frac{n + 1}{n},
//! $$
//!
//! twice the area between the Lorenz curve and the diagonal: 0 when every
//! value is the same and $1 - 1/n$ when one unit has everything. This is the
//! population form, `ineq::Gini(x)`; the unbiased form multiplies it by
//! $n / (n - 1)$.
//!
//! # References
//!
//! 1. Gini C. Measurement of inequality of incomes. Econ J.
//!    1921;31(121):124-6. doi:10.2307/2223319

use crate::sum::exact;

/// The Gini coefficient of `values`, from correctly rounded sums, so any
/// order of the values gives the same bits.
///
/// `None` without values, with a value that is not finite, and when the
/// values sum to 0. Negative values are taken as they are, and the
/// coefficient can then exceed 1.
///
/// ```
/// use epistat_stats::concentration::gini;
///
/// assert_eq!(gini(&[1.0, 1.0, 1.0, 1.0]), Some(0.0));
/// assert_eq!(gini(&[0.0, 8.0, 0.0, 0.0]), Some(0.75));
/// ```
#[must_use]
pub fn gini(values: &[f64]) -> Option<f64> {
    if values.is_empty() || values.iter().any(|value| !value.is_finite()) {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    let n = sorted.len() as f64;
    let total = exact(sorted.iter().copied());
    if total == 0.0 {
        return None;
    }
    let ranked = exact(
        sorted
            .iter()
            .enumerate()
            .map(|(below, value)| (below + 1) as f64 * value),
    );
    let gini = 2.0 * ranked / (n * total) - (n + 1.0) / n;
    gini.is_finite().then_some(gini)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Half the mean absolute difference over all pairs, relative to the
    /// mean.
    #[test]
    fn it_is_half_the_relative_mean_difference() {
        let values = [3.0_f64, 0.0, 12.5, 7.0, 7.0, 41.0, 1.25];
        let mut differences = 0.0;
        for a in values {
            for b in values {
                differences += (a - b).abs();
            }
        }
        let mean = values.iter().sum::<f64>() / 7.0;
        let expected = differences / (2.0 * 49.0 * mean);
        assert!((gini(&values).unwrap() - expected).abs() < 1e-15);
        let mut reversed = values;
        reversed.reverse();
        assert_eq!(gini(&reversed), gini(&values));
    }

    #[test]
    fn it_is_undefined_without_a_total() {
        for values in [&[][..], &[0.0, 0.0], &[1.0, -1.0], &[1.0, f64::NAN]] {
            assert_eq!(gini(values), None);
        }
    }
}
