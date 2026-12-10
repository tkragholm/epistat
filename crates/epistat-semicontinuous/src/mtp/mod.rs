//! The marginalised two-part model for person-period panels, fitted by MCMC.
//!
//! A logit gives the probability of a positive outcome and a log link the marginal
//! mean over zeros and positives, each with subject random intercepts and, optionally,
//! time slopes, correlated across the two parts, and optional family intercepts. The
//! positive part is log-skew-normal or log-normal. The posterior draws give period
//! effects of a counterfactual exposure, posterior predictive checks and split R-hat
//! over several chains \[1, 2\].
//!
//! # The model
//!
//! For subject $i$ of family $g$ in period $t$, with $x_{it}$ the row of the logit's
//! design and $v_{it}$ the row of the mean's, the probability of a positive outcome
//! $p_{it}$ and the marginal mean $\nu_{it} = \mathbb{E}[y_{it}]$ are
//!
//! $$
//! \begin{aligned}
//! \operatorname{logit} p_{it} &= x_{it}^\top \alpha + b_{i1} + f_{g1}, \cr
//! \log \nu_{it} &= v_{it}^\top \beta + b_{i2} + f_{g2},
//! \end{aligned}
//! $$
//!
//! with random intercepts $b_i = (b_{i1}, b_{i2})$. With time slopes the subject
//! effects are $b_i = (b_{i1}, b_{i2}, b_{i3}, b_{i4})$, entering the logit as
//! $b_{i1} + b_{i2} t$ and the log mean as $b_{i3} + b_{i4} t$. The subject effects
//! are $b_i \sim \mathrm{N}(0, \Sigma)$, correlated across the two parts, and the
//! optional family intercepts $f_{g1} \sim \mathrm{N}(0, \sigma_{f1}^2)$ and
//! $f_{g2} \sim \mathrm{N}(0, \sigma_{f2}^2)$. Given $y_{it} > 0$, $\log y_{it}$ is
//! skew-normal with location $\xi_{it}$, scale $\omega$ and shape $\kappa$ \[3\],
//!
//! $$
//! f(y \mid y > 0) = \frac{2}{y \omega} \thinspace \phi(z) \thinspace \Phi(\kappa z), \qquad z = \frac{\log y - \xi_{it}}{\omega},
//! $$
//!
//! and $\xi_{it}$ is the location at which the mean of the positive part is
//! $\nu_{it} / p_{it}$, so that the mean over both parts is $\nu_{it}$:
//!
//! $$
//! \xi_{it} = \log \nu_{it} - \log p_{it} - \frac{\omega^2}{2} - \log 2 - \log \Phi(\omega \delta), \qquad \delta = \frac{\kappa}{\sqrt{1 + \kappa^2}}.
//! $$
//!
//! The log-normal positive part is $\kappa = 0$, where the last two terms cancel. The
//! priors ([`MtpPriors`]) are $\alpha_j \sim \mathrm{N}(0, \sigma_\alpha^2)$,
//! $\beta_j \sim \mathrm{N}(0, \sigma_\beta^2)$, $\kappa$ uniform on an interval,
//! $\omega^2$ inverse gamma and $\Sigma$ inverse Wishart with a diagonal scale
//! matrix.
//!
//! # Estimates
//!
//! The estimands are the posterior distributions of $\alpha$, log odds ratios of a
//! positive outcome, of $\beta$, log ratios of the marginal mean $\nu_{it}$, both
//! for a subject and family with given random effects, and of $\kappa$ and
//! $\omega^2$. Each is summarised over the retained draws of every chain by its
//! posterior mean, its posterior standard deviation with the number of draws less
//! one as divisor, as R's `sd`, and the 2.5%, 50% and 97.5% quantiles by R's type 7 rule
//! ([`ParameterSummary`]); the interval between the outer two is the 95% credible
//! interval. [`counterfactual_effects_summary`] summarises the period effects
//! of an exposure by their posterior means and the same quantiles.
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
//! 3. Azzalini A. A class of distributions which includes the normal ones. Scand J
//!    Stat. 1985;12(2):171-8.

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

use core::fmt;

use epistat_core::role::Role;
use epistat_core::{
    Acceptances, CodeOrder, Diagnostics, Estimator, FitError, Fitted, Glance, InputError, Table,
};
use epistat_linalg::design::Design;

use crate::Error;
use crate::bind::Kept;
use crate::data::LongitudinalData;
use crate::error::ORIGIN;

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
    /// column; all inside [`FitError::Failed`].
    pub fn fit(&self, data: &Table<'_>) -> Result<MtpFit, FitError<MtpFit, Error>> {
        FitError::check(self.fit_table(data)?, ORIGIN)
    }

    fn fit_table(&self, data: &Table<'_>) -> Result<MtpFit, Error> {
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
        let mut fit = self.fit_unchecked(&builder.build()?)?;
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
    /// the numerical errors of the starting values; all inside
    /// [`FitError::Failed`].
    pub fn fit_data(&self, data: &LongitudinalData<'_>) -> Result<MtpFit, FitError<MtpFit, Error>> {
        FitError::check(self.fit_unchecked(data)?, ORIGIN)
    }

    fn fit_unchecked(&self, data: &LongitudinalData<'_>) -> Result<MtpFit, Error> {
        let chain_count = *self.get_chains();
        if chain_count == 0 {
            return Err(crate::error::domain("chains", 0.0, "at least 1"));
        }
        let config = self.sampler_config();
        if config.family_random_effects != FamilyRandomEffects::None && data.family().is_none() {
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
            n: data.n_rows(),
            diagnostics: Diagnostics::new(Acceptances::none()),
        })
    }
}

/// [`fit`](Estimator::fit) is the specification's own.
/// [`fit_resampled`](Estimator::fit_resampled) is refused: the model takes no
/// weights, and repeating rows would repeat periods within a subject.
impl Estimator for Mtp {
    type Fit = MtpFit;
    type Error = Error;

    fn fit(&self, data: &Table<'_>) -> Result<MtpFit, FitError<MtpFit, Error>> {
        Self::fit(self, data)
    }

    fn fit_resampled(
        &self,
        _data: &Table<'_>,
        _counts: &[u32],
    ) -> Result<MtpFit, FitError<MtpFit, Error>> {
        Err(FitError::Failed(Error::Unsupported {
            what: "resample counts in the marginalised two-part model; resample subjects instead",
        }))
    }
}

impl MtpFit {
    /// The parameters of the posterior summary, by name, in the order of
    /// [`to_table`](Fitted::to_table).
    fn parameters(&self) -> Vec<(String, ParameterSummary)> {
        let Some(summary) = &self.posterior_summary else {
            return Vec::new();
        };
        let mut rows = Vec::new();
        for (block, values) in [("alpha", &summary.alpha), ("beta", &summary.beta)] {
            for (j, value) in values.iter().enumerate() {
                rows.push((format!("{block}[{j}]"), *value));
            }
        }
        for (name, value) in [("kappa", summary.kappa), ("omega_sq", summary.omega_sq)] {
            if let Some(value) = value {
                rows.push((name.to_owned(), value));
            }
        }
        rows
    }
}

impl Fitted for MtpFit {
    type Error = Error;

    /// The rows left out under [`Missing::DropRows`](epistat_core::Missing::DropRows).
    /// The convergence of the chains is in
    /// [`convergence`](MtpFit::convergence), not here: a sampler has no
    /// convergence criterion of its own to meet.
    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    /// The rows of the panel.
    fn glance(&self) -> Glance {
        Glance::new(self.n, self.n)
    }

    /// The posterior summary: `parameter` (`"alpha[j]"`, `"beta[j]"`, `"kappa"`,
    /// `"omega_sq"`), `mean`, `std_dev`, `q025`, `q50` and `q975`.
    fn to_table(&self) -> Table<'static> {
        let rows = self.parameters();
        let column = |value: fn(&ParameterSummary) -> Option<f64>| -> Vec<Option<f64>> {
            rows.iter().map(|(_, summary)| value(summary)).collect()
        };
        Table::builder()
            .col(
                "parameter",
                rows.iter()
                    .map(|(name, _)| name.clone())
                    .collect::<Vec<String>>(),
            )
            .col("mean", column(|s| s.mean))
            .col("std_dev", column(|s| s.std_dev))
            .col("q025", column(|s| s.q025))
            .col("q50", column(|s| s.q50))
            .col("q975", column(|s| s.q975))
            .build()
            .expect("six columns of one length")
    }
}

impl fmt::Display for MtpFit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Marginalised two-part model, fitted by MCMC")?;
        write!(f, "{} chains", self.chains.len())?;
        if let Some(max) = self.convergence.as_ref().and_then(|c| c.max_split_rhat) {
            write!(f, ", largest split R-hat {max:.3}")?;
        }
        writeln!(f)?;
        let number =
            |value: Option<f64>| value.map_or_else(|| "NA".to_owned(), |v| format!("{v:.4}"));
        write!(
            f,
            "{:<12} {:>10} {:>10} {:>10} {:>10}",
            "parameter", "mean", "sd", "2.5%", "97.5%"
        )?;
        for (name, summary) in self.parameters() {
            write!(
                f,
                "\n{name:<12} {:>10} {:>10} {:>10} {:>10}",
                number(summary.mean),
                number(summary.std_dev),
                number(summary.q025),
                number(summary.q975),
            )?;
        }
        let lines = self.diagnostics.to_string();
        if !lines.is_empty() {
            write!(f, "\n{lines}")?;
        }
        Ok(())
    }
}
