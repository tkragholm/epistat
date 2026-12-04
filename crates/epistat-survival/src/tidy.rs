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
//! | [`SccsFit`], [`EventDependentFit`] | log rate ratio | robust when computed |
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
    Ok(epistat_stats::coefficients(
        Coefficients::positional_names(estimates.len()),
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
    Error::not_applicable(format!("{what}: the fit has no robust covariance"))
}

impl Tidy for SurvregFit {
    type Error = Error;

    /// The regression coefficients on the log time scale, as
    /// `summary(survreg(..))` without its `Log(scale)` rows.
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients> {
        let positions: Vec<usize> = (0..self.coefficients.len()).collect();
        let covariance = match variance {
            VarianceKind::Robust => self
                .robust_covariance
                .as_ref()
                .ok_or_else(|| no_robust("survreg"))?,
            _ => &self.covariance,
        };
        table(
            &self.coefficients,
            block(covariance, &positions)?,
            level,
            variance,
            EffectScale::LogTimeRatio,
        )
    }

    fn default_variance(&self) -> VarianceKind {
        if self.robust_covariance.is_some() {
            VarianceKind::Robust
        } else {
            VarianceKind::ModelBased
        }
    }

    fn glance(&self) -> Glance {
        Glance::new(self.n_rows, self.n_used, self.converged)
            .with_log_likelihood(Some(self.log_likelihood), Some(self.null_log_likelihood))
            .with_iterations(Some(self.iterations))
    }
}

impl Tidy for CoxTtFit {
    type Error = Error;

    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients> {
        self.fit.coefficient_table(level, variance)
    }

    fn default_variance(&self) -> VarianceKind {
        self.fit.variance_used()
    }

    fn glance(&self) -> Glance {
        self.fit.glance()
    }
}

impl Tidy for MsModel {
    type Error = Error;

    /// The coefficient of each term of the stacked Cox fit, in the order of
    /// [`MsModel::terms`].
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients> {
        self.fit.coefficient_table(level, variance)
    }

    fn default_variance(&self) -> VarianceKind {
        self.fit.variance_used()
    }

    fn glance(&self) -> Glance {
        self.fit.glance()
    }
}

impl Tidy for FrailtyFit {
    type Error = Error;

    /// The fixed effects, with the inverse of the whole penalised
    /// information as the model-based covariance (`coxph`'s `var`) and its
    /// sandwich as the robust one.
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients> {
        let covariance = match variance {
            VarianceKind::Robust => self.covariance_sandwich.clone(),
            _ => self.covariance.clone(),
        };
        table(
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

    fn glance(&self) -> Glance {
        Glance::new(self.n_rows, self.n_used, self.converged)
            .with_log_likelihood(Some(self.log_partial_likelihood), None)
            .with_iterations(Some(self.iterations))
    }
}

impl Tidy for LogNormalFit {
    type Error = Error;

    /// The fixed effects, with the coefficient block of the inverse of the
    /// whole penalised information as the only covariance.
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients> {
        table(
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

    fn glance(&self) -> Glance {
        Glance::new(self.n_rows, self.n_used, self.converged)
            .with_log_likelihood(Some(self.integrated_log_likelihood), None)
            .with_iterations(Some(self.iterations))
    }
}

impl Tidy for CaseCohortFit {
    type Error = Error;

    /// The log hazard ratios with the variance of the method, which includes
    /// the sampling of the subcohort, as the robust covariance, and the naive
    /// inverse information as the model-based one.
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients> {
        let covariance = match variance {
            VarianceKind::Robust => self.covariance.clone(),
            _ => self.naive_covariance.clone(),
        };
        table(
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

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "the cohort size is a count of persons"
    )]
    fn glance(&self) -> Glance {
        let n = self.n_cohort as usize;
        Glance::new(n, self.n_subcohort + self.n_cases_outside, self.converged)
            .with_events(Some(self.n_cases))
            .with_iterations(Some(self.iterations))
    }
}

impl Tidy for EstimatedCox {
    type Error = Error;

    /// The log hazard ratios of the weighted fit. The robust covariance is
    /// the one that accounts for the estimation of the weights, the
    /// model-based one the covariance that takes the weights as known.
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients> {
        let covariance = match variance {
            VarianceKind::Robust => self.covariance.clone(),
            _ => self.known_weights_covariance.clone(),
        };
        table(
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

    fn glance(&self) -> Glance {
        self.fit.glance()
    }
}

impl Tidy for SccsFit {
    type Error = Error;

    /// The log relative incidences, as `standardsccs`.
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients> {
        let covariance = match variance {
            VarianceKind::Robust => self
                .robust_covariance
                .clone()
                .ok_or_else(|| no_robust("sccs"))?,
            _ => self.covariance.clone(),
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
        if self.robust_covariance.is_some() {
            VarianceKind::Robust
        } else {
            VarianceKind::ModelBased
        }
    }

    fn glance(&self) -> Glance {
        Glance::new(self.n_persons, self.n_persons_used, self.converged)
            .with_log_likelihood(self.log_likelihood, self.null_log_likelihood)
            .with_iterations(Some(self.iterations))
    }
}

impl Tidy for EventDependentFit {
    type Error = Error;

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

    fn glance(&self) -> Glance {
        Glance::new(self.n_cases, self.n_cases, self.converged)
            .with_iterations(Some(self.iterations))
    }
}

impl Tidy for ExcessFit {
    type Error = Error;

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

    fn glance(&self) -> Glance {
        Glance::new(self.n_cells, self.n_cells, self.converged)
            .with_log_likelihood(Some(self.log_likelihood), None)
            .with_deviance(Some(self.deviance), None)
            .with_iterations(Some(self.iterations))
    }
}

impl Tidy for FlexParFit {
    type Error = Error;

    /// The coefficients of the columns of `x`, `beta`, on the scale of the
    /// model: log hazard ratios on the hazard scale, log odds ratios on the
    /// odds scale and the identity on the probit scale. The baseline spline
    /// and the time-varying terms are left out; they are in the fit.
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients> {
        let g = self.gamma.len();
        let positions: Vec<usize> = (g..g + self.beta.len()).collect();
        let source = match variance {
            VarianceKind::Robust => self
                .robust_covariance
                .as_ref()
                .ok_or_else(|| no_robust("flexpar"))?,
            _ => self.covariance.as_ref().ok_or_else(|| {
                Error::not_applicable("flexpar: the observed information is not positive definite")
            })?,
        };
        let effect = match self.scale {
            FlexparScale::Hazard => EffectScale::LogHazardRatio,
            FlexparScale::Odds => EffectScale::LogOddsRatio,
            FlexparScale::Probit => EffectScale::Identity,
        };
        table(
            &self.beta,
            block(source, &positions)?,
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

    fn glance(&self) -> Glance {
        Glance::new(self.n_rows, self.n_rows, self.converged)
            .with_log_likelihood(Some(self.log_likelihood), self.null_log_likelihood)
            .with_iterations(Some(self.iterations))
    }
}

impl Tidy for PseudoRegression {
    type Error = Error;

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

    fn glance(&self) -> Glance {
        Glance::new(self.n_obs, self.n_obs, self.converged).with_iterations(Some(self.iterations))
    }
}

impl Tidy for RmstRegression {
    type Error = Error;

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

    fn glance(&self) -> Glance {
        Glance::new(self.n_rows, self.n_used, true)
    }
}
