//! Coefficient tables and one-row summaries of the fits, through
//! [`epistat_core::Tidy`].
//!
//! The table holds the fixed effects with the covariance of the fit, named
//! by the data's columns or `x0`, `x1`, ..., and refers each to the standard
//! normal: the Wald intervals of `confint(fit, method = "Wald")`. `lme4`
//! prints t statistics for a linear model without degrees of freedom or
//! p-values; the p-values here are those of the normal reference, which
//! `lmerTest`'s Satterthwaite degrees of freedom would widen in small
//! samples. A generalised model's coefficients are log odds ratios
//! (binomial) or log rate ratios (Poisson). Neither model has a robust
//! covariance.
//!
//! The summary has the log likelihood of `logLik`, the REML one for a REML
//! fit, and AIC and BIC with the variance parameters counted, as `lme4`'s.
//!
//! ```
//! use epistat_core::Tidy;
//! use epistat_linalg::Mat;
//! use epistat_mixed::{Lmm, MixedData};
//!
//! let x = Mat::from_fn(9, 2, |i, j| if j == 0 { 1.0 } else { (i % 3) as f64 });
//! let y = [1.0, 1.6, 2.1, 2.2, 2.9, 3.1, 0.4, 0.9, 1.7];
//! let groups = [1, 1, 1, 2, 2, 2, 3, 3, 3];
//! let data = MixedData::builder(x.as_ref(), &y, &groups)
//!     .names(&["(Intercept)", "t"])
//!     .build()?;
//! let fit = Lmm::default().fit(&data)?.require_converged()?;
//! let t = fit.tidy()?.get("t").and_then(|t| t.estimate).expect("a slope");
//! assert_eq!(t.estimate, fit.coefficients[1]);
//! assert_eq!(fit.glance().n, 9);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use epistat_core::{Coefficients, Covariance, EffectScale, Glance, Level, Tidy, VarianceKind};
use epistat_stats::likelihood;

use crate::{Error, GlmmFit, LmmFit};

/// The table of `coefficients` with `covariance`, or the refusal of a robust
/// one.
fn table(
    names: &[String],
    coefficients: &[f64],
    covariance: &Covariance,
    level: Level,
    variance: VarianceKind,
    effect: EffectScale,
) -> Result<Coefficients, Error> {
    if variance != VarianceKind::ModelBased {
        return Err(Error::Unsupported {
            what: "a robust covariance, which a mixed model does not have",
        });
    }
    let names = if names.is_empty() {
        Coefficients::positional_names(coefficients.len())
    } else {
        names.to_vec()
    };
    let estimates: Vec<Option<f64>> = coefficients.iter().map(|&b| Some(b)).collect();
    epistat_stats::coefficients(
        names,
        &estimates,
        covariance.clone(),
        level,
        variance,
        effect,
        None,
    )
    .map_err(Error::Table)
}

/// The summary with `k` parameters.
fn summary(
    n: usize,
    log_likelihood: f64,
    k: usize,
    convergence: Option<crate::Convergence>,
) -> Glance {
    Glance::new(n, n, convergence.is_some_and(|c| c.converged))
        .with_log_likelihood(Some(log_likelihood), None)
        .with_information(
            Some(likelihood::aic(log_likelihood, k)),
            Some(likelihood::bic(log_likelihood, k, n)),
        )
        .with_iterations(convergence.map(|c| c.iterations))
}

/// The fixed effects of a linear mixed model; see the [module](self).
impl Tidy for LmmFit {
    type Error = Error;

    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients, Error> {
        table(
            &self.names,
            &self.coefficients,
            &self.covariance,
            level,
            variance,
            EffectScale::Identity,
        )
    }

    fn default_variance(&self) -> VarianceKind {
        VarianceKind::ModelBased
    }

    /// The parameters counted are the fixed effects, `θ` and `σ`.
    fn glance(&self) -> Glance {
        let k = self.coefficients.len() + self.theta.len() + 1;
        summary(self.n_rows, self.log_likelihood, k, self.convergence)
    }
}

/// The fixed effects of a generalised linear mixed model; see the
/// [module](self).
impl Tidy for GlmmFit {
    type Error = Error;

    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients, Error> {
        table(
            &self.names,
            &self.coefficients,
            &self.covariance,
            level,
            variance,
            self.effect,
        )
    }

    fn default_variance(&self) -> VarianceKind {
        VarianceKind::ModelBased
    }

    /// The parameters counted are the fixed effects and `θ`.
    fn glance(&self) -> Glance {
        let k = self.coefficients.len() + 1;
        summary(self.n_rows, self.log_likelihood, k, self.convergence)
    }
}
