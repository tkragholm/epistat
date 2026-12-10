//! The restricted mean survival time of standardised or doubly robust curves:
//! the area under each level's survival curve $S_a = 1 - F_a$ from 0 to
//! $\tau$, as `adjusted_rmst` of adjustedCurves takes it.
//!
//! The curves are step functions, so the area is exact: with the times
//! $t_1 < \dots < t_m \le \tau$ at which a curve may change,
//!
//! $$
//! \mathrm{RMST}_ a(\tau) = t_1 + \sum_{s=1}^{m-1} (t_{s+1} - t_s) S_a(t_s) + (\tau - t_m) S_a(t_m).
//! $$
//!
//! The area is linear in the curve, so its influence function is
//! $-\sum_s w_s \operatorname{IF}(F_a(t_s))$ with the same widths $w_s$, and the covariance of the
//! levels' areas is that of these influences, by the rule of the curves'
//! own standard errors. The difference of two levels has the influence
//! $\operatorname{IF}_ a - \operatorname{IF}_ b$. The ratio is formed on the log scale, with the influence
//! $\operatorname{IF}_ a / \mathrm{RMST}_ a - \operatorname{IF}_ b / \mathrm{RMST}_ b$, and its limits are the exponentials of
//! the log ratio's, as [`Rmst`](crate::Rmst) forms them. The p-values
//! are of the Wald tests of a difference of 0 and of a ratio of 1.

use epistat_core::{Contrast, Covariance, Estimate, Level};
use epistat_stats::dist::normal;

use crate::error::{Error, Result};
use crate::rmst::contrast;
use epistat_kernels::math;

/// The restricted mean survival time of each level up to `tau`.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct StandardisedRmst {
    pub(crate) tau: f64,
    pub(crate) rmst: Vec<f64>,
    pub(crate) covariance: Option<Covariance>,
    pub(crate) level: Level,
}

impl StandardisedRmst {
    /// The horizon.
    #[must_use]
    pub const fn tau(&self) -> f64 {
        self.tau
    }

    /// The area under the survival curve of each level.
    #[must_use]
    pub fn rmst(&self) -> &[f64] {
        &self.rmst
    }

    /// The covariance of the areas of the levels, `None` without standard
    /// errors.
    #[must_use]
    pub const fn covariance(&self) -> Option<&Covariance> {
        self.covariance.as_ref()
    }

    /// The confidence level of the limits.
    #[must_use]
    pub const fn level(&self) -> Level {
        self.level
    }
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

    /// The restricted means of level `first` (`mean1`) and level `second`
    /// (`mean0`), their difference and their ratio on the log scale. Without
    /// standard errors the contrast holds the point values alone.
    ///
    /// # Errors
    ///
    /// An input error for a level that does not exist.
    pub fn contrast(&self, first: usize, second: usize) -> Result<Contrast> {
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
        let level = self.level;
        let mean = |value: f64, variance: f64| {
            let se = variance.max(0.0).sqrt();
            contrast(value, se, z, false, level)
                .map_or_else(|| Estimate::point(value), |e| e.with_p_value(None))
        };
        let mut mean1 = mean(a, va);
        let mut mean0 = mean(b, vb);
        let mut difference =
            contrast(a - b, d_se, z, false, level).unwrap_or_else(|| Estimate::point(a - b));
        let mut ratio = contrast(math::ln(a / b), r_se, z, true, level);
        if self.covariance.is_none() {
            let bare = |e: &Estimate| Estimate::point(e.estimate).with_scale(e.scale);
            mean1 = bare(&mean1);
            mean0 = bare(&mean0);
            difference = bare(&difference);
            ratio = ratio.as_ref().map(bare);
        }
        Ok(Contrast::new(mean1, mean0, difference, ratio))
    }
}

/// The widths of the steps of a curve known at `times`, ascending, up to
/// `tau`: the area is $\text{lead} + \sum_s \text{widths}_ s S(\text{times}_ s)$ over the first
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
