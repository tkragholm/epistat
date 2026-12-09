//! Which covariance a cost model reports, and the pieces every model shares
//! to form it.

use epistat_core::{Covariance, VarianceKind, WeightKind};
use epistat_linalg::Mat;

use crate::Error;
use crate::data::CostData;

/// The covariance a fit of [`two_part`](crate::two_part),
/// [`tweedie`](crate::tweedie) or [`lognormal`](crate::lognormal) computes.
///
/// The model-based covariance is the inverse information scaled by the
/// estimated dispersion, as R's `summary.glm` and `summary.lm` report it. The
/// sandwich is HC0 without clusters and CR0, the clusters' score sums
/// without a small-sample factor, with them, as `sandwich::vcovCL(type =
/// "HC0", cadjust = FALSE)`. Clustered rows or sampling weights make the
/// model-based covariance wrong, so [`CostVariance::Auto`] chooses the sandwich
/// for them; a caller who wants the model-based one on clustered data says so
/// with [`CostVariance::ModelBased`].
///
/// A converged fit stands when its covariance is undefined. When the
/// information matrix at the estimate has no inverse, or a model-based
/// covariance has no residual degrees of freedom for its dispersion, the fit
/// returns its coefficients with `covariance` `None` and every standard error
/// `None`, and its coefficient table is refused with
/// [`Error::NoCovariance`](crate::Error::NoCovariance). The information
/// matrix is not stabilised for this, except in the Tweedie sandwich, which
/// retries a failed factorisation with a ridge growing from `1e-10`.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum CostVariance {
    /// The sandwich when the data carry clusters or sampling weights, the
    /// model-based covariance otherwise.
    #[default]
    Auto,
    /// The model-based covariance, refused with sampling weights.
    ModelBased,
    /// The sandwich, clustered when the data carry clusters.
    Sandwich,
    /// No covariance and no standard errors, as for a bootstrap replicate
    /// whose coefficients are all that is read.
    None,
}

impl CostVariance {
    /// The covariance this choice gives for `data`, `None` for none.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for [`CostVariance::ModelBased`] with sampling
    /// weights.
    pub(crate) fn resolve(self, data: &CostData<'_>) -> Result<Inference, Error> {
        let sampling = data
            .weights()
            .is_some_and(|w| w.kind() == WeightKind::Sampling);
        let frequency = data
            .weights()
            .is_some_and(|w| w.kind() == WeightKind::Frequency);
        let variance = match self {
            Self::Auto if sampling || data.clusters().is_some() => Some(VarianceKind::Robust),
            Self::ModelBased if sampling => {
                return Err(Error::Unsupported {
                    what: "a model-based covariance with sampling weights",
                });
            }
            Self::Auto | Self::ModelBased => Some(VarianceKind::ModelBased),
            Self::Sandwich => Some(VarianceKind::Robust),
            Self::None => None,
        };
        Ok(Inference {
            variance,
            frequency,
        })
    }
}

/// The resolved choice of a fit: the covariance to compute and how the rows
/// count in the residual degrees of freedom.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Inference {
    /// The covariance, `None` for none.
    pub variance: Option<VarianceKind>,
    /// Whether the weights are frequency weights, which count $\sum_i w_i$ rows.
    pub frequency: bool,
}

impl Inference {
    /// How the weights count in the residual degrees of freedom of
    /// [`epistat_glm::diagnostics::residual_df`].
    pub(crate) const fn weight_kind(self) -> WeightKind {
        if self.frequency {
            WeightKind::Frequency
        } else {
            WeightKind::Prior
        }
    }

    /// Whether the covariance is the sandwich.
    pub(crate) fn robust(self) -> bool {
        self.variance == Some(VarianceKind::Robust)
    }
}

/// `scale` times the faer matrix `m`, as a [`Covariance`] with a non-finite
/// entry undefined.
pub(crate) fn to_covariance(m: &Mat<f64>, scale: f64) -> Covariance {
    let dim = m.nrows();
    let values = (0..dim * dim)
        .map(|k| {
            let value = scale * m[(k / dim, k % dim)];
            value.is_finite().then_some(value)
        })
        .collect();
    Covariance::new(dim, values).expect("a square matrix with finite entries")
}

/// The standard errors of `covariance`, `None` for an undefined or negative
/// variance, and all `None` for `p` coefficients without a covariance.
pub(crate) fn standard_errors(covariance: Option<&Covariance>, p: usize) -> Vec<Option<f64>> {
    covariance.map_or_else(|| vec![None; p], Covariance::standard_errors)
}
