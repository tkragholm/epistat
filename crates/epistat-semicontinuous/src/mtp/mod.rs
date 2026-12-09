//! The marginalised two-part model for person-period panels, fitted by MCMC.
//!
//! A logit gives the probability of a positive outcome and a log link the marginal
//! mean over zeros and positives, each with subject random intercepts and, optionally,
//! time slopes, correlated across the two parts, and optional family intercepts. The
//! positive part is log-skew-normal or log-normal. The posterior draws give period
//! effects of a counterfactual exposure, posterior predictive checks and split R-hat
//! over several chains \[1, 2\].
//!
//! # Algorithm
//!
//! Metropolis-Hastings in blocks: the fixed effects and the scale of the positive part
//! together, the skewness, the subject effects, the family effects and their
//! covariance. Proposal scales adapt during burn-in only, by a Robbins-Monro rule on
//! the log step size towards an acceptance band, so the retained draws come from a
//! fixed kernel. Chain `i` draws from `epistat_rng::replicate_seed(seed, i)`.
//!
//! # References
//!
//! 1. Smith VA, Preisser JS, Neelon B, Maciejewski ML. A marginalized two-part model
//!    for semicontinuous data. Stat Med. 2014;33:4891-903.
//! 2. Smith VA, Neelon B, Preisser JS, Maciejewski ML. A marginalized two-part model
//!    for longitudinal semicontinuous data. Stat Methods Med Res. 2017;26:1949-68.

mod diagnostics;
mod effects;
pub(crate) mod input;
mod likelihood;
mod posterior;
mod priors;
mod sampler;
mod types;

pub use crate::utils::{CalibrationBinSummary, EffectIntervalSummary};

pub use diagnostics::{
    PosteriorPredictiveSummary, autocorrelation, convergence, effective_sample_size,
    posterior_predictive_summary,
};
pub use effects::{
    CounterfactualEffects, CounterfactualEffectsSummary, CounterfactualScenario, PeriodEffect,
    PeriodEffectSummary, counterfactual_effects, counterfactual_effects_summary,
};
pub use posterior::{
    MtpPosteriorDraw, MtpPosteriorSamples, MtpPosteriorSummary, ParameterSummary,
    summarize_posterior,
};
pub use priors::MtpPriors;
pub use types::{
    FamilyRandomEffects, Mtp, MtpAcceptanceRates, MtpConvergenceSummary, MtpFit, MtpProposalTuning,
    MtpReport, MtpSamplerDiagnostics, PositivePartDistribution, RandomEffectsStructure,
};

#[cfg(feature = "bench-internals")]
pub use sampler::{benchmark_weighted_xtx, benchmark_weighted_xtz};

use epistat_core::role::Role;
use epistat_core::{Acceptances, CodeOrder, Diagnostics, InputError, Table};
use epistat_linalg::design::Design;

use crate::Error;
use crate::bind::Kept;
use crate::data::LongitudinalData;

impl Mtp {
    /// Fit the model to the panel in the columns of `data` the setters
    /// name, as [`fit_data`](Self::fit_data) fits it.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] when the outcome, id or period is not set, a column
    /// is missing or of the wrong kind, or a null is met under
    /// [`Missing::Error`](epistat_core::Missing::Error); the errors of the
    /// designs and of [`fit_data`](Self::fit_data), which include
    /// [`Error::MissingFamilies`] for family effects without a family
    /// column.
    pub fn fit(&self, data: &Table<'_>) -> Result<MtpFit, Error> {
        let outcome = self
            .get_outcome()
            .ok_or(InputError::RoleNotSet { role: "outcome" })?;
        let id = self.get_id().ok_or(InputError::RoleNotSet { role: "id" })?;
        let period = self
            .get_period()
            .ok_or(InputError::RoleNotSet { role: "period" })?;
        let mut columns: Vec<&str> = vec![outcome.as_str(), id.as_str(), period.as_str()];
        columns.extend(self.get_family_id().map(String::as_str));
        columns.extend(self.get_terms().columns());
        if let Some(terms) = self.get_zero_terms() {
            columns.extend(terms.columns());
        }
        let kept = Kept::of(data, &columns, *self.get_missing(), None)?;
        let table = kept.table(data);
        let y = Role::new("outcome", outcome).numeric(table)?;
        let subjects = Role::new("id", id).code(table, CodeOrder::Natural)?;
        let time = Role::new("period", period).numeric(table)?;
        let families = self
            .get_family_id()
            .map(|name| Role::new("family_id", name).code(table, CodeOrder::Natural))
            .transpose()?;
        let mean = Design::build(self.get_terms(), table, *self.get_intercept())?;
        let binary = self
            .get_zero_terms()
            .map(|terms| Design::build(terms, table, *self.get_intercept()))
            .transpose()?;
        let x_mean = mean.x();
        let x_binary = binary.as_ref().map_or(x_mean, Design::x);
        let mut builder = LongitudinalData::builder(
            y.values(),
            x_binary,
            x_mean,
            subjects.codes().values(),
            time.values(),
        );
        if let Some(families) = &families {
            builder = builder.family_id(families.codes().values());
        }
        let mut fit = self.fit_data(&builder.build()?)?;
        fit.diagnostics = kept.record(fit.diagnostics);
        Ok(fit)
    }

    /// Fit the marginalised two-part model by MCMC to the panel `data`.
    ///
    /// One chain draws from the seed; several draw from
    /// `epistat_rng::replicate_seed(seed, i)`, run on scoped threads, and
    /// add the split-R-hat summary. The posterior summary is that of the
    /// draws of every chain together.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for no chains or an iteration count, burn-in or
    /// thinning that keeps no draw; [`Error::Invalid`] for priors or
    /// proposal tuning that are not valid; [`Error::MissingFamilies`] for
    /// family effects without family codes; [`Error::NoPositiveOutcome`];
    /// the numerical errors of the starting values.
    pub fn fit_data(&self, data: &LongitudinalData<'_>) -> Result<MtpFit, Error> {
        let chain_count = *self.get_chains();
        if chain_count == 0 {
            return Err(crate::error::domain("chains", 0.0, "at least 1"));
        }
        let config = self.sampler_config();
        if config.family_random_effects != FamilyRandomEffects::None && data.family().is_none()
        {
            return Err(Error::MissingFamilies);
        }
        let input = data.to_owned_input();
        let (chains, posterior_summary, convergence, draws) = if chain_count == 1 {
            let (report, samples) = sampler::fit_single_chain(&input, config)?;
            let summary = report.posterior_summary.clone();
            (vec![report], summary, None, vec![samples])
        } else {
            let fit = sampler::fit_chains(&input, config, chain_count)?;
            (
                fit.chain_reports,
                fit.pooled_posterior_summary,
                Some(fit.convergence),
                fit.chain_posteriors,
            )
        };
        Ok(MtpFit {
            n_binary_covariates: data.x_binary().ncols(),
            n_mean_covariates: data.x_mean().ncols(),
            random_effect_dimension: self.get_random_effects().random_effect_dimension(),
            chains,
            posterior_summary,
            convergence,
            draws: self.get_keep_draws().then_some(draws),
            diagnostics: Diagnostics::new(Acceptances::none()),
        })
    }
}
