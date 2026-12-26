//! Cochran's test of heterogeneity between independent estimates, such as
//! those of the levels of a subgroup.
//!
//! # Formulas
//!
//! With $K$ estimates $t_k$ of variance $v_k$ and the weights
//! $w_k = 1 / v_k$, the pooled estimate and the statistic are
//!
//! $$
//! \bar t = \frac{\sum_k w_k t_k}{\sum_k w_k}, \qquad
//! Q = \sum_k w_k (t_k - \bar t)^2,
//! $$
//!
//! and $Q$ is compared with the chi-square distribution on $K - 1$ degrees of
//! freedom \[1\]. The variance of $\bar t$ is $1 / \sum_k w_k$, and the share of
//! the variation between the estimates beyond chance is
//! $I^2 = \max(0, (Q - (K - 1)) / Q)$ \[2\].
//!
//! Each sum is correctly rounded ([`epistat_stats::sum::exact`]), so the order
//! of the estimates does not change the result.
//!
//! # References
//!
//! 1. Cochran WG. The combination of estimates from different experiments.
//!    Biometrics. 1954;10(1):101-29. doi:10.2307/3001666
//! 2. Higgins JPT, Thompson SG. Quantifying heterogeneity in a meta-analysis.
//!    Stat Med. 2002;21(11):1539-58. doi:10.1002/sim.1186

use epistat_core::{InputError, check};
use epistat_stats::dist::chi_square;
use epistat_stats::sum::exact;

use crate::Error;

/// Cochran's test over a set of estimates, from [`cochran`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Heterogeneity {
    statistic: f64,
    df: usize,
    p_value: f64,
    pooled: f64,
    pooled_se: f64,
}

impl Heterogeneity {
    /// $Q$.
    #[must_use]
    pub const fn statistic(&self) -> f64 {
        self.statistic
    }

    /// The degrees of freedom, one less than the estimates.
    #[must_use]
    pub const fn df(&self) -> usize {
        self.df
    }

    /// The probability of a statistic at least as large when the estimates
    /// have one mean.
    #[must_use]
    pub const fn p_value(&self) -> f64 {
        self.p_value
    }

    /// The mean of the estimates, weighted by the inverse of their variances.
    #[must_use]
    pub const fn pooled(&self) -> f64 {
        self.pooled
    }

    /// The standard error of [`pooled`](Self::pooled) when the estimates have
    /// one mean.
    #[must_use]
    pub const fn pooled_se(&self) -> f64 {
        self.pooled_se
    }

    /// $I^2$, between 0 and 1.
    #[must_use]
    pub fn i_squared(&self) -> f64 {
        let beyond = self.statistic - self.df as f64;
        if beyond > 0.0 {
            beyond / self.statistic
        } else {
            0.0
        }
    }
}

/// Cochran's test of `estimates` with the variances `variances`, as
/// `metafor::rma(estimates, variances, method = "FE")` gives it.
///
/// ```
/// use epistat_epi::heterogeneity::cochran;
///
/// let test = cochran(&[0.0, 2.0], &[1.0, 1.0])?;
/// assert_eq!((test.statistic(), test.pooled()), (2.0, 1.0));
/// assert!((test.p_value() - 0.157_299_207_050_285_1).abs() < 1e-15);
/// # Ok::<(), epistat_epi::Error>(())
/// ```
///
/// # Errors
///
/// [`Error::Input`] for columns of different lengths, an estimate that is not
/// finite and a variance that is not finite and above 0; [`Error::Invalid`]
/// for fewer than two estimates; [`Error::Undefined`] when a sum overflows.
pub fn cochran(estimates: &[f64], variances: &[f64]) -> Result<Heterogeneity, Error> {
    check::same_length("variances", estimates.len(), variances.len())?;
    check::finite("estimates", estimates)?;
    if let Some(row) = variances.iter().position(|&v| !(v.is_finite() && v > 0.0)) {
        return Err(InputError::Domain {
            what: "variances",
            value: variances[row],
            domain: "(0, inf)",
            row: Some(row),
        }
        .into());
    }
    if estimates.len() < 2 {
        return Err(Error::Invalid {
            what: "estimates",
            rule: "a test of heterogeneity needs at least two",
        });
    }
    let weighted = |of: &dyn Fn(f64) -> f64| {
        exact(
            estimates
                .iter()
                .zip(variances)
                .map(|(&estimate, &variance)| 1.0 / variance * of(estimate)),
        )
    };
    let total = exact(variances.iter().map(|variance| 1.0 / variance));
    let pooled = weighted(&|estimate| estimate) / total;
    let statistic = weighted(&|estimate| (estimate - pooled) * (estimate - pooled));
    if !(pooled.is_finite() && statistic.is_finite()) {
        return Err(Error::Undefined {
            what: "Cochran's Q",
            reason: "a sum overflows",
        });
    }
    let df = estimates.len() - 1;
    Ok(Heterogeneity {
        statistic,
        df,
        p_value: chi_square::sf(statistic, df as f64),
        pooled,
        pooled_se: (1.0 / total).sqrt(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `rma(c(0.2, 0.5, -0.1, 0.9), c(0.04, 0.01, 0.0625, 0.16),
    /// method = "FE")` of metafor 5.2.1.
    #[test]
    fn four_estimates_are_pooled_as_by_metafor() {
        let (mut y, mut v) = ([0.2, 0.5, -0.1, 0.9], [0.04, 0.01, 0.0625, 0.16]);
        let test = cochran(&y, &v).unwrap();
        for (got, expected) in [
            (test.pooled(), 0.400_848_896_434_635),
            (test.pooled_se(), 0.082_408_564_343_032_92),
            (test.statistic(), 7.562_393_887_945_67),
            (test.p_value(), 0.055_976_773_865_591_7),
            (100.0 * test.i_squared(), 60.330_021_889_206_93),
        ] {
            assert!((got / expected - 1.0).abs() < 1e-14, "{got} {expected}");
        }
        assert_eq!(test.df(), 3);
        y.reverse();
        v.reverse();
        assert_eq!(cochran(&y, &v).unwrap(), test);
    }

    #[test]
    fn equal_estimates_have_no_heterogeneity() {
        let test = cochran(&[1.0; 3], &[0.25; 3]).unwrap();
        assert_eq!((test.statistic(), test.p_value()), (0.0, 1.0));
        assert_eq!(test.i_squared(), 0.0);
    }

    #[test]
    fn what_cannot_be_tested_is_refused() {
        assert!(matches!(
            cochran(&[1.0], &[1.0]),
            Err(Error::Invalid { .. })
        ));
        for (y, v) in [([1.0, f64::NAN], [1.0; 2]), ([1.0; 2], [1.0, 0.0])] {
            assert!(matches!(cochran(&y, &v), Err(Error::Input(_))));
        }
        let far = cochran(&[f64::MAX, -f64::MAX], &[1.0; 2]);
        assert!(matches!(far, Err(Error::Undefined { .. })));
    }
}
