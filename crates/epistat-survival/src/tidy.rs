//! The coefficient tables of the crate's regression fits other than Cox and
//! Fine-Gray, which are in `cox`: each fit implements
//! [`Tidy`](epistat_core::Tidy) through `epistat_stats::coefficients`, with
//! the effect scale of its model and the covariance R reports by default.
//!
//! | fit | effect scale | default variance |
//! |---|---|---|
//! | [`SurvregFit`] | log time ratio | robust when computed, as `summary.survreg` |
//! | [`CoxTtFit`], [`MsModel`] | log hazard ratio | as the Cox fit |
//! | [`FrailtyFit`] | log hazard ratio | model-based, `coxph`'s `se(coef)` |
//! | [`LogNormalFit`] | log hazard ratio | model-based, `coxme`'s `vcov` |
//! | [`CaseCohortFit`] | log hazard ratio | robust, `cch`'s variance |
//! | [`EstimatedCox`] | log hazard ratio | robust: the variance with the weights estimated |
//! | [`SccsFit`] | log rate ratio | model-based, as `standardsccs` |
//! | [`EventDependentFit`] | log rate ratio | robust when computed |
//! | [`ExcessFit`] | log rate ratio | model-based |
//! | [`FlexParFit`] | log hazard or log odds ratio, by scale | robust when computed |
//! | [`PseudoRegression`] | by link | robust, the sandwich of the estimating equations |
//! | [`RmstRegression`] | difference, or log ratio of means | robust |
//!
//! Where a fit has only one covariance, both kinds give it and the table
//! records the kind asked for; the table of the default kind says which
//! covariance it is.

use epistat_core::{Coefficients, Covariance, EffectScale, Glance, Level, Tidy, VarianceKind};
use epistat_glm::Link;

use crate::casecohort::CaseCohortFit;
use crate::cox::CoxTtFit;
use crate::error::{Error, Result};
use crate::fitted::{Naming, fitted_with_diagnostics};
use crate::flexpar::{FlexParFit, FlexparScale};
use crate::frailty::FrailtyFit;
use crate::frailty::lognormal::LogNormalFit;
use crate::msreg::MsModel;
use crate::pseudo::regression::PseudoRegression;
use crate::relsurv::ExcessFit;
use crate::rmst::{RmstEffect, RmstRegression};
use crate::sccs::EventDependentFit;
use crate::sccs::SccsFit;
use crate::survreg::SurvregFit;
use crate::weighting::cox::EstimatedCox;

/// The block of `covariance` at `positions`, in that order.
fn block(covariance: &Covariance, positions: &[usize]) -> Result<Covariance> {
    let values = positions
        .iter()
        .flat_map(|&i| positions.iter().map(move |&j| covariance.get(i, j)))
        .collect();
    Ok(Covariance::new(positions.len(), values)?)
}

/// A covariance of dimension `p` with every entry undefined.
fn undefined(p: usize) -> Result<Covariance> {
    Ok(Covariance::new(p, vec![None; p * p])?)
}

fn table(
    estimates: &[Option<f64>],
    covariance: Covariance,
    level: Level,
    variance: VarianceKind,
    effect: EffectScale,
) -> Result<Coefficients> {
    named(
        &Naming::default(),
        estimates,
        covariance,
        level,
        variance,
        effect,
    )
}

/// The coefficient table with the names and term groups of `naming`.
fn named(
    naming: &Naming,
    estimates: &[Option<f64>],
    covariance: Covariance,
    level: Level,
    variance: VarianceKind,
    effect: EffectScale,
) -> Result<Coefficients> {
    naming.group(epistat_stats::coefficients(
        naming.names(estimates.len()),
        estimates,
        covariance,
        level,
        variance,
        effect,
        None,
    )?)
}

fn defined(values: &[f64]) -> Vec<Option<f64>> {
    values.iter().map(|&v| Some(v)).collect()
}

fn no_robust(what: &str) -> Error {
    Error::unsupported(
        "variance",
        format!("{what}: the fit has no robust covariance"),
    )
}

impl Tidy for SurvregFit {
    /// The regression coefficients on the log time scale, as
    /// `summary(survreg(..))` without its `Log(scale)` rows.
    ///
    /// # Errors
    ///
    /// For the model-based variance of a fit on sampling weights, which
    /// has none.
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients> {
        let positions: Vec<usize> = (0..self.coefficients.len()).collect();
        let covariance = match variance {
            VarianceKind::Robust => &self.robust_covariance,
            _ if self.sampling => return Err(no_model_based()),
            _ => &self.covariance,
        };
        named(
            &self.naming,
            &self.coefficients,
            block(covariance, &positions)?,
            level,
            variance,
            EffectScale::LogTimeRatio,
        )
    }

    /// The robust variance with a cluster column or sampling weights, as
    /// `survreg` with `cluster()`, and the model-based one otherwise.
    fn default_variance(&self) -> VarianceKind {
        if self.clustered || self.sampling {
            VarianceKind::Robust
        } else {
            VarianceKind::ModelBased
        }
    }

    fn level(&self) -> Level {
        self.level
    }
}

impl SurvregFit {
    /// The one-row summary of the fit.
    pub(crate) fn summary(&self) -> Glance {
        Glance::new(self.n_rows, self.n_used)
            .with_log_likelihood(Some(self.log_likelihood), Some(self.null_log_likelihood))
            .with_iterations(self.diagnostics.convergence().map(|c| c.iterations))
    }
}

fn no_model_based() -> Error {
    Error::unsupported(
        "variance",
        "the fit has sampling weights, which have no model-based variance; use the robust one",
    )
}

impl Tidy for CoxTtFit {
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients> {
        self.fit.coefficient_table(level, variance)
    }

    fn default_variance(&self) -> VarianceKind {
        self.fit.variance_used()
    }

    /// The level of the fit of the expansion.
    fn level(&self) -> Level {
        Tidy::level(&self.fit)
    }
}

impl CoxTtFit {
    /// The one-row summary of the fit.
    pub(crate) fn summary(&self) -> Glance {
        epistat_core::Fitted::glance(&self.fit)
    }
}

impl Tidy for MsModel {
    /// The coefficient of each term of the stacked Cox fit, in the order of
    /// [`MsModel::terms`].
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients> {
        self.fit.coefficient_table(level, variance)
    }

    fn default_variance(&self) -> VarianceKind {
        self.fit.variance_used()
    }

    /// The level of the stacked Cox fit.
    fn level(&self) -> Level {
        Tidy::level(&self.fit)
    }
}

impl MsModel {
    /// The one-row summary of the fit.
    pub(crate) fn summary(&self) -> Glance {
        epistat_core::Fitted::glance(&self.fit)
    }
}

impl Tidy for FrailtyFit {
    /// The fixed effects, with the inverse of the whole penalised
    /// information as the model-based covariance (`coxph`'s `var`) and its
    /// sandwich as the robust one.
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients> {
        let covariance = match variance {
            VarianceKind::Robust => self.covariance_sandwich.clone(),
            _ => self.covariance.clone(),
        };
        named(
            &self.naming,
            &self.coefficients,
            covariance,
            level,
            variance,
            EffectScale::LogHazardRatio,
        )
    }

    fn default_variance(&self) -> VarianceKind {
        VarianceKind::ModelBased
    }

    fn level(&self) -> Level {
        self.level
    }
}

impl FrailtyFit {
    /// The one-row summary of the fit.
    pub(crate) fn summary(&self) -> Glance {
        Glance::new(self.n_rows, self.n_used)
            .with_log_likelihood(Some(self.log_partial_likelihood), None)
            .with_iterations(self.diagnostics.convergence().map(|c| c.iterations))
    }
}

impl Tidy for LogNormalFit {
    /// The fixed effects, with the coefficient block of the inverse of the
    /// whole penalised information as the only covariance.
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients> {
        named(
            &self.naming,
            &self.coefficients,
            self.covariance.clone(),
            level,
            variance,
            EffectScale::LogHazardRatio,
        )
    }

    fn default_variance(&self) -> VarianceKind {
        VarianceKind::ModelBased
    }

    fn level(&self) -> Level {
        self.level
    }
}

impl LogNormalFit {
    /// The one-row summary of the fit.
    pub(crate) fn summary(&self) -> Glance {
        Glance::new(self.n_rows, self.n_used)
            .with_log_likelihood(Some(self.integrated_log_likelihood), None)
            .with_iterations(self.diagnostics.convergence().map(|c| c.iterations))
    }
}

impl Tidy for CaseCohortFit {
    /// The log hazard ratios with the variance of the method, which includes
    /// the sampling of the subcohort, as the robust covariance, and the naive
    /// inverse information as the model-based one.
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients> {
        let covariance = match variance {
            VarianceKind::Robust => self.covariance.clone(),
            _ => self.naive_covariance.clone(),
        };
        named(
            &self.naming,
            &self.coefficients,
            covariance,
            level,
            variance,
            EffectScale::LogHazardRatio,
        )
    }

    fn default_variance(&self) -> VarianceKind {
        VarianceKind::Robust
    }

    fn level(&self) -> Level {
        self.level
    }
}

impl CaseCohortFit {
    /// The one-row summary of the fit.
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "the cohort size is a count of persons"
    )]
    pub(crate) fn summary(&self) -> Glance {
        let n = self.n_cohort as usize;
        Glance::new(n, self.n_subcohort + self.n_cases_outside)
            .with_events(Some(self.n_cases))
            .with_iterations(self.diagnostics.convergence().map(|c| c.iterations))
    }
}

impl Tidy for EstimatedCox {
    /// The log hazard ratios of the weighted fit, named by the terms of the
    /// specification for a fit made from a table. The robust covariance is
    /// the one that accounts for the estimation of the weights, the
    /// model-based one the covariance that takes the weights as known.
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients> {
        let covariance = match variance {
            VarianceKind::Robust => self.covariance.clone(),
            _ => self.known_weights_covariance.clone(),
        };
        let table = epistat_stats::coefficients(
            self.fit.names(),
            &self.coefficients,
            covariance,
            level,
            variance,
            EffectScale::LogHazardRatio,
            None,
        )?;
        Ok(match &self.fit.groups {
            Some(groups) => table.with_groups(groups.clone())?,
            None => table,
        })
    }

    fn default_variance(&self) -> VarianceKind {
        VarianceKind::Robust
    }

    /// The level of the weighted Cox fit.
    fn level(&self) -> Level {
        Tidy::level(&self.fit)
    }
}

impl EstimatedCox {
    /// The one-row summary of the fit.
    pub(crate) fn summary(&self) -> Glance {
        epistat_core::Fitted::glance(&self.fit)
    }
}

impl Tidy for SccsFit {
    /// The log relative incidences, as `standardsccs`.
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients> {
        let covariance = match variance {
            VarianceKind::Robust => self
                .robust_covariance
                .clone()
                .ok_or_else(|| no_robust("sccs"))?,
            _ => self.covariance.clone(),
        };
        named(
            &self.naming,
            &self.coefficients,
            covariance,
            level,
            variance,
            EffectScale::LogRateRatio,
        )
    }

    /// The model-based variance, as `standardsccs` reports it.
    fn default_variance(&self) -> VarianceKind {
        VarianceKind::ModelBased
    }

    fn level(&self) -> Level {
        self.level
    }
}

impl SccsFit {
    /// The one-row summary of the fit.
    pub(crate) fn summary(&self) -> Glance {
        Glance::new(self.n_persons, self.n_persons_used)
            .with_log_likelihood(self.log_likelihood, self.null_log_likelihood)
            .with_iterations(self.diagnostics.convergence().map(|c| c.iterations))
    }
}

impl Tidy for EventDependentFit {
    /// The log relative incidences of the exposure levels, with the one
    /// covariance the fit has.
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients> {
        table(
            &self.coefficients,
            self.covariance.clone(),
            level,
            variance,
            EffectScale::LogRateRatio,
        )
    }

    fn default_variance(&self) -> VarianceKind {
        VarianceKind::ModelBased
    }

    fn level(&self) -> Level {
        self.level
    }
}

impl EventDependentFit {
    /// The one-row summary of the fit.
    pub(crate) fn summary(&self) -> Glance {
        Glance::new(self.n_cases, self.n_cases)
            .with_iterations(self.diagnostics.convergence().map(|c| c.iterations))
    }
}

impl Tidy for ExcessFit {
    /// The log excess hazard ratios, as `relpois`.
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients> {
        let covariance = match &self.covariance {
            Some(covariance) => covariance.clone(),
            None => undefined(self.coefficients.len())?,
        };
        table(
            &self.coefficients,
            covariance,
            level,
            variance,
            EffectScale::LogRateRatio,
        )
    }

    fn default_variance(&self) -> VarianceKind {
        VarianceKind::ModelBased
    }

    fn level(&self) -> Level {
        self.level
    }
}

impl ExcessFit {
    /// The one-row summary of the fit.
    pub(crate) fn summary(&self) -> Glance {
        Glance::new(self.n_cells, self.n_cells)
            .with_log_likelihood(Some(self.log_likelihood), None)
            .with_deviance(Some(self.deviance), None)
            .with_iterations(self.diagnostics.convergence().map(|c| c.iterations))
    }
}

impl Tidy for FlexParFit {
    /// The coefficients of the columns of `x`, `beta`, on the scale of the
    /// model: log hazard ratios on the hazard scale, log odds ratios on the
    /// odds scale and the identity on the probit scale. The baseline spline
    /// and the time-varying terms are left out; they are in the fit. The
    /// standard errors are `None` when the observed information is not
    /// positive definite.
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients> {
        let g = self.gamma.len();
        let positions: Vec<usize> = (g..g + self.beta.len()).collect();
        let covariance = match variance {
            VarianceKind::Robust => block(
                self.robust_covariance
                    .as_ref()
                    .ok_or_else(|| no_robust("flexpar"))?,
                &positions,
            )?,
            _ if self.sampling => return Err(no_model_based()),
            _ => match &self.covariance {
                Some(covariance) => block(covariance, &positions)?,
                None => undefined(positions.len())?,
            },
        };
        let effect = match self.scale {
            FlexparScale::Hazard => EffectScale::LogHazardRatio,
            FlexparScale::Odds => EffectScale::LogOddsRatio,
            FlexparScale::Probit => EffectScale::Identity,
        };
        named(
            &self.naming,
            &self.beta,
            covariance,
            level,
            variance,
            effect,
        )
    }

    fn default_variance(&self) -> VarianceKind {
        if self.robust_covariance.is_some() {
            VarianceKind::Robust
        } else {
            VarianceKind::ModelBased
        }
    }

    fn level(&self) -> Level {
        self.level
    }
}

impl FlexParFit {
    /// The one-row summary of the fit.
    pub(crate) fn summary(&self) -> Glance {
        Glance::new(self.n_rows, self.n_rows)
            .with_log_likelihood(Some(self.log_likelihood), self.null_log_likelihood)
            .with_iterations(self.diagnostics.convergence().map(|c| c.iterations))
    }
}

impl Tidy for PseudoRegression {
    /// The coefficients of the generalised estimating equations on the
    /// pseudo-observations, with their sandwich covariance, the one
    /// covariance the fit has: differences on the identity link, log ratios
    /// of means on the log link and log odds ratios on the logit link.
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients> {
        let effect = match self.link {
            Link::Log => EffectScale::LogMeanRatio,
            Link::Logit => EffectScale::LogOddsRatio,
            _ => EffectScale::Identity,
        };
        named(
            &self.naming,
            &defined(&self.coefficients),
            self.covariance.clone(),
            level,
            variance,
            effect,
        )
    }

    fn default_variance(&self) -> VarianceKind {
        VarianceKind::Robust
    }

    fn level(&self) -> Level {
        self.level
    }
}

impl PseudoRegression {
    /// The one-row summary of the fit.
    pub(crate) fn summary(&self) -> Glance {
        Glance::new(self.n_obs, self.n_obs)
            .with_iterations(self.diagnostics.convergence().map(|c| c.iterations))
    }
}

impl Tidy for RmstRegression {
    /// The intercept, the arm and the covariates of the regression of the
    /// restricted mean, as `rmst2` with covariates: differences for
    /// [`RmstEffect::Difference`] and log ratios of means for the ratios,
    /// with the sandwich covariance of the weighted fit.
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients> {
        let effect = match self.effect {
            RmstEffect::Difference => EffectScale::Identity,
            _ => EffectScale::LogMeanRatio,
        };
        table(
            &defined(&self.coefficients),
            self.covariance.clone(),
            level,
            variance,
            effect,
        )
    }

    fn default_variance(&self) -> VarianceKind {
        VarianceKind::Robust
    }

    fn level(&self) -> Level {
        self.level
    }
}

impl RmstRegression {
    /// The one-row summary of the fit.
    pub(crate) fn summary(&self) -> Glance {
        Glance::new(self.n_rows, self.n_used)
            .with_iterations(self.diagnostics.convergence().map(|c| c.iterations))
    }
}

fitted_with_diagnostics! {
    SurvregFit => "Accelerated failure time model",
    FrailtyFit => "Cox model with a shared gamma frailty",
    LogNormalFit => "Cox model with a shared log-normal frailty",
    FlexParFit => "Flexible parametric survival model",
    CaseCohortFit => "Cox model of a case-cohort study",
    SccsFit => "Self-controlled case series",
    PseudoRegression => "Regression on pseudo-observations",
    EventDependentFit => "Self-controlled case series for event-dependent exposures",
    ExcessFit => "Excess hazard model",
    RmstRegression => "Regression of the restricted mean survival time",
}

/// Implements [`Fitted`](epistat_core::Fitted) and `Display` for fits built
/// around a Cox fit, whose diagnostics are those of the Cox fit.
macro_rules! fitted_around_cox {
    ($($fit:ty => $title:literal),* $(,)?) => {
        $(
            impl epistat_core::Fitted for $fit {
                type Error = Error;

                fn diagnostics(&self) -> &epistat_core::Diagnostics {
                    epistat_core::Fitted::diagnostics(&self.fit)
                }

                fn glance(&self) -> Glance {
                    self.summary()
                }

                fn to_table(&self) -> epistat_core::Table<'static> {
                    epistat_core::Tidy::tidy_table(self)
                }
            }

            impl core::fmt::Display for $fit {
                fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                    crate::fitted::display(self, $title, f)
                }
            }
        )*
    };
}

fitted_around_cox! {
    CoxTtFit => "Cox model with time-transformed covariates",
    MsModel => "Multi-state Cox model",
    EstimatedCox => "Cox model with estimated weights",
}
