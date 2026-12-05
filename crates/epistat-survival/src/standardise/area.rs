//! The restricted mean survival time of standardised or doubly robust curves:
//! the area under each level's survival curve `S_a = 1 - F_a` from 0 to
//! `tau`, as `adjusted_rmst` of adjustedCurves takes it.
//!
//! The curves are step functions, so the area is exact: with the times
//! `t_1 < ... < t_m <= tau` at which a curve may change,
//!
//! ```text
//! RMST_a(tau) = t_1 + sum_{s < m} (t_{s+1} - t_s) S_a(t_s) + (tau - t_m) S_a(t_m).
//! ```
//!
//! The area is linear in the curve, so its influence function is `-sum_s
//! w_s IF(F_a(t_s))` with the same widths `w_s`, and the covariance of the
//! levels' areas is that of these influences, by the rule of the curves'
//! own standard errors. The difference of two levels has the influence
//! `IF_a - IF_b`. The ratio is formed on the log scale, with the influence
//! `IF_a / RMST_a - IF_b / RMST_b`, and its limits are the exponentials of
//! the log ratio's, as [`rmst2`](crate::rmst::rmst2) forms them. The p-values
//! are of the Wald tests of a difference of 0 and of a ratio of 1.

use epistat_core::{Covariance, Level as ConfidenceLevel};
use epistat_stats::dist::normal;

use crate::error::{Error, Result};
use crate::rmst::{RmstContrast, contrast};

/// The restricted mean survival time of each level up to `tau`.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct StandardisedRmst {
    /// The horizon.
    pub tau: f64,
    /// The area under the survival curve of each level.
    pub rmst: Vec<f64>,
    /// The covariance of the areas of the levels, `None` without standard
    /// errors.
    pub covariance: Option<Covariance>,
    /// The confidence level of the limits.
    pub level: ConfidenceLevel,
}

/// The difference and the ratio of the restricted means of two levels.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct RmstContrasts {
    /// The first level's restricted mean minus the second's.
    pub difference: RmstContrast,
    /// The first level's over the second's, with the standard error of its
    /// logarithm.
    pub ratio: RmstContrast,
}

impl StandardisedRmst {
    /// The standard error of each level's restricted mean, `None` without
    /// standard errors.
    #[must_use]
    pub fn se(&self) -> Option<Vec<Option<f64>>> {
        let cov = self.covariance.as_ref()?;
        Some(
            (0..self.rmst.len())
                .map(|l| cov.get(l, l).map(|v| v.max(0.0).sqrt()))
                .collect(),
        )
    }

    /// The difference and the ratio of level `first` against level `second`.
    ///
    /// # Errors
    ///
    /// An input error for a level that does not exist.
    pub fn contrast(&self, first: usize, second: usize) -> Result<RmstContrasts> {
        let l = self.rmst.len();
        if first >= l || second >= l {
            return Err(Error::out_of_range(format!(
                "levels: {first} and {second} must be below {l}"
            )));
        }
        let (a, b) = (self.rmst[first], self.rmst[second]);
        let z = normal::quantile(self.level.upper_probability());
        let cov = |i: usize, j: usize| {
            self.covariance
                .as_ref()
                .and_then(|c| c.get(i, j))
                .unwrap_or(f64::NAN)
        };
        let (va, vb, vab) = (cov(first, first), cov(second, second), cov(first, second));
        let d_se = (va - 2.0 * vab + vb).max(0.0).sqrt();
        let r_se = (va / (a * a) - 2.0 * vab / (a * b) + vb / (b * b))
            .max(0.0)
            .sqrt();
        let mut difference = contrast(a - b, d_se, z, false);
        let mut ratio = contrast((a / b).ln(), r_se, z, true);
        if self.covariance.is_none() {
            for c in [&mut difference, &mut ratio] {
                c.se = None;
                c.lower = None;
                c.upper = None;
                c.p_value = None;
            }
        }
        Ok(RmstContrasts { difference, ratio })
    }
}

/// The widths of the steps of a curve known at `times`, ascending, up to
/// `tau`: the area is `lead + sum_s widths[s] S(times[s])` over the first
/// `widths.len()` times.
pub(crate) fn widths(times: &[f64], tau: f64) -> Result<(f64, Vec<f64>)> {
    if !(tau.is_finite() && tau > 0.0) {
        return Err(Error::options(format!(
            "tau: {tau} is not a positive finite time"
        )));
    }
    let m = times.partition_point(|&t| t <= tau);
    if m == 0 {
        return Ok((tau, Vec::new()));
    }
    let widths = (0..m)
        .map(|s| {
            times
                .get(s + 1)
                .copied()
                .filter(|_| s + 1 < m)
                .unwrap_or(tau)
                - times[s]
        })
        .collect();
    Ok((times[0], widths))
}
