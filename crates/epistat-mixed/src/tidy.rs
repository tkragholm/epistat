//! Coefficient tables and one-row summaries of the fits, through
//! [`epistat_core::Tidy`].
//!
//! The table holds the fixed effects with the covariance of the fit, named
//! by the design (`age`, `sex[M]`) or, on the engine path, by the names
//! given or `x0`, `x1`, ..., and refers each to the standard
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
//! use epistat_core::{Fitted, Table, Tidy};
//! use epistat_linalg::design::Terms;
//! use epistat_mixed::Lmm;
//!
//! let t = [0.0, 1.0, 2.0, 0.0, 1.0, 2.0, 0.0, 1.0, 2.0];
//! let y = [1.0, 1.6, 2.1, 2.2, 2.9, 3.1, 0.4, 0.9, 1.7];
//! let g = [1_i32, 1, 1, 2, 2, 2, 3, 3, 3];
//! let data = Table::builder().col("t", &t).col("y", &y).col("g", &g).build()?;
//! let fit = Lmm::new().outcome("y").group("g").terms(Terms::new().numeric("t")).fit(&data)?;
//! let t = fit.estimate("t")?;
//! assert_eq!(t.estimate, fit.estimates()[1]);
//! assert_eq!(fit.glance().n, 9);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use core::fmt;

use epistat_core::{
    Coefficients, Covariance, Diagnostics, EffectScale, Estimator, FitError, Fitted, Glance, Level,
    Table, Tidy, VarianceKind,
};
use epistat_stats::likelihood;

use crate::bind;
use crate::{Error, Glmm, GlmmFit, Lmm, LmmFit};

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
fn summary(n: usize, log_likelihood: f64, k: usize, diagnostics: &Diagnostics) -> Glance {
    Glance::new(n, n)
        .with_log_likelihood(Some(log_likelihood), None)
        .with_information(
            Some(likelihood::aic(log_likelihood, k)),
            Some(likelihood::bic(log_likelihood, k, n)),
        )
        .with_iterations(diagnostics.convergence().map(|c| c.iterations))
}

/// The refusal of a fit to resampled counts: a group drawn twice must enter
/// as two groups, which counts as weights cannot express.
const NOT_BY_COUNTS: Error = Error::Unsupported {
    what: "a fit to resample counts, which cannot duplicate a group; resample the groups and refit",
};

/// The fixed effects of a linear mixed model; see the [module](self).
impl Tidy for LmmFit {
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients, Error> {
        let table = table(
            self.names(),
            self.estimates(),
            self.covariance(),
            level,
            variance,
            EffectScale::Identity,
        )?;
        bind::grouped(table, self.coding())
    }

    fn default_variance(&self) -> VarianceKind {
        VarianceKind::ModelBased
    }

    fn level(&self) -> Level {
        *self.spec().get_level()
    }
}

impl Fitted for LmmFit {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        self.diagnostics_ref()
    }

    /// The parameters counted are the fixed effects, $\theta$ and $\sigma$.
    fn glance(&self) -> Glance {
        let k = self.estimates().len() + self.theta().len() + 1;
        summary(
            self.n_rows(),
            self.log_likelihood(),
            k,
            self.diagnostics_ref(),
        )
    }

    fn to_table(&self) -> Table<'static> {
        epistat_core::Tidy::tidy_table(self)
    }
}

impl fmt::Display for LmmFit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        bind::display(self, "Linear mixed model", f)
    }
}

impl Estimator for Lmm {
    type Fit = LmmFit;
    type Error = Error;

    fn fit(&self, data: &Table<'_>) -> Result<LmmFit, FitError<LmmFit, Error>> {
        Self::fit(self, data)
    }

    /// Refused with [`Error::Unsupported`]: a group drawn twice by a cluster
    /// bootstrap must enter as two groups, which counts as weights cannot
    /// express.
    fn fit_resampled(
        &self,
        _data: &Table<'_>,
        _counts: &[u32],
    ) -> Result<LmmFit, FitError<LmmFit, Error>> {
        Err(FitError::Failed(NOT_BY_COUNTS))
    }
}

/// The fixed effects of a generalised linear mixed model; see the
/// [module](self).
impl Tidy for GlmmFit {
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients, Error> {
        let table = table(
            self.names(),
            self.estimates(),
            self.covariance(),
            level,
            variance,
            self.effect(),
        )?;
        bind::grouped(table, self.coding())
    }

    fn default_variance(&self) -> VarianceKind {
        VarianceKind::ModelBased
    }

    fn level(&self) -> Level {
        *self.spec().get_level()
    }
}

impl Fitted for GlmmFit {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        self.diagnostics_ref()
    }

    /// The parameters counted are the fixed effects and $\theta$.
    fn glance(&self) -> Glance {
        let k = self.estimates().len() + 1;
        summary(
            self.n_rows(),
            self.log_likelihood(),
            k,
            self.diagnostics_ref(),
        )
    }

    fn to_table(&self) -> Table<'static> {
        epistat_core::Tidy::tidy_table(self)
    }
}

impl fmt::Display for GlmmFit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        bind::display(self, "Generalised linear mixed model", f)
    }
}

impl Estimator for Glmm {
    type Fit = GlmmFit;
    type Error = Error;

    fn fit(&self, data: &Table<'_>) -> Result<GlmmFit, FitError<GlmmFit, Error>> {
        Self::fit(self, data)
    }

    /// Refused with [`Error::Unsupported`], as for [`Lmm`].
    fn fit_resampled(
        &self,
        _data: &Table<'_>,
        _counts: &[u32],
    ) -> Result<GlmmFit, FitError<GlmmFit, Error>> {
        Err(FitError::Failed(NOT_BY_COUNTS))
    }
}
