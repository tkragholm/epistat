//! Prior specifications and log-density helpers for MTP.

use epistat_kernels::math;
use epistat_stats::dist::gamma::ln_gamma;

/// Hyperparameters for the correlated MTP prior set.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub struct MtpPriors {
    /// The variance $\sigma_\alpha^2$ of the $\mathrm{N}(0, \sigma_\alpha^2)$ prior on each
    /// binary-part coefficient.
    pub alpha_variance: f64,
    /// The variance $\sigma_\beta^2$ of the $\mathrm{N}(0, \sigma_\beta^2)$ prior on each
    /// mean coefficient.
    pub beta_variance: f64,
    /// Lower bound of the uniform prior on the skewness parameter $\kappa$.
    pub kappa_lower: f64,
    /// Upper bound of the uniform prior on the skewness parameter $\kappa$.
    pub kappa_upper: f64,
    /// Shape of the inverse-gamma prior on $\omega^2$.
    pub omega_sq_shape: f64,
    /// Scale of the inverse-gamma prior on $\omega^2$.
    pub omega_sq_scale: f64,
    /// Degrees of freedom of the inverse-Wishart prior on the random-effects
    /// covariance $\Sigma$, raised to $d + 1$ for $d$ random effects when smaller.
    pub random_effects_df: f64,
    /// The diagonal entry of the inverse-Wishart prior's scale matrix, whose other
    /// entries are 0.
    pub random_effects_scale_diag: f64,
    /// The variance $\sigma_{f1}^2$ of the $\mathrm{N}(0, \sigma_{f1}^2)$ prior on the
    /// family intercepts of the binary part.
    pub family_binary_variance: f64,
    /// The variance $\sigma_{f2}^2$ of the $\mathrm{N}(0, \sigma_{f2}^2)$ prior on the
    /// family intercepts of the mean.
    pub family_mean_variance: f64,
}

impl Default for MtpPriors {
    fn default() -> Self {
        Self {
            alpha_variance: 1_000.0,
            beta_variance: 1_000.0,
            kappa_lower: -10.0,
            kappa_upper: 10.0,
            omega_sq_shape: 0.001,
            omega_sq_scale: 0.001,
            random_effects_df: 4.0,
            random_effects_scale_diag: 1.0,
            family_binary_variance: 1.0,
            family_mean_variance: 1.0,
        }
    }
}

impl MtpPriors {
    /// Whether all prior hyperparameters are numerically valid.
    #[must_use]
    pub(crate) fn is_valid(self) -> bool {
        self.alpha_variance > 0.0
            && self.beta_variance > 0.0
            && self.kappa_lower < self.kappa_upper
            && self.omega_sq_shape > 0.0
            && self.omega_sq_scale > 0.0
            && self.random_effects_df > 0.0
            && self.random_effects_scale_diag > 0.0
            && self.family_binary_variance > 0.0
            && self.family_mean_variance > 0.0
    }
}

/// The log-density of the uniform distribution on $[\text{low}, \text{high}]$.
#[must_use]
pub(crate) fn log_uniform_density(value: f64, low: f64, high: f64) -> f64 {
    if low.partial_cmp(&high) != Some(std::cmp::Ordering::Less) {
        return f64::NAN;
    }
    if (low..=high).contains(&value) {
        -math::ln(high - low)
    } else {
        f64::NEG_INFINITY
    }
}

/// The log-density of the inverse-gamma distribution with shape $a$ and scale $b$,
/// $a \log b - \log \Gamma(a) - (a + 1) \log x - b / x$.
#[must_use]
pub(crate) fn log_inverse_gamma_density(value: f64, shape: f64, scale: f64) -> f64 {
    if !(value > 0.0 && shape > 0.0 && scale > 0.0) {
        return f64::NEG_INFINITY;
    }

    (shape * math::ln(scale) + (-ln_gamma(shape)))
        - ((shape + 1.0) * math::ln(value) + (scale / value))
}

/// The log-density of $\mathrm{N}(0, \sigma^2)$, with $\sigma^2$ the `variance`.
#[must_use]
pub(crate) fn log_zero_mean_normal_density(value: f64, variance: f64) -> f64 {
    if variance <= 0.0 {
        return f64::NEG_INFINITY;
    }
    -0.5 * (math::ln(std::f64::consts::TAU) + math::ln(variance) + value * value / variance)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prior_defaults_are_valid() {
        assert!(MtpPriors::default().is_valid());
    }

    #[test]
    fn inverse_gamma_density_requires_positive_inputs() {
        let ll = log_inverse_gamma_density(0.0, 1.0, 1.0);
        assert!(!ll.is_finite());
    }
}
