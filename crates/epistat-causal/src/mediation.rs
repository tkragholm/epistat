//! Causal mediation by regression: natural direct and indirect effects and the
//! controlled direct effect of an exposure through one mediator, from a model
//! of the mediator and a model of the outcome (Valeri and VanderWeele 2013).
//!
//! The effects are causal contrasts of potential outcomes. They are identified
//! only if, given the covariates, there is no unmeasured confounding of the
//! exposure and the outcome, of the mediator and the outcome, and of the
//! exposure and the mediator, and, for the natural effects, no confounder of
//! the mediator and the outcome that the exposure itself affects. The data
//! cannot check these conditions. This is not a decomposition of a difference
//! in rates into parts accounted for by a composition, which is arithmetic and
//! assumes nothing causal; `epistat_stats::decomposition` gives that.
//!
//! The effects here are conditional on the covariates at given values. The
//! marginal effects, means over the persons, come from
//! [`MediateWeighting`], which weights the outcomes by the ratio of mediator
//! probabilities or by models of the exposure, and from
//! [`MediateInterventional`], the interventional effects by g-computation
//! when a confounder of the mediator and the outcome is affected by the
//! exposure, and from [`engine::mediate_efficient`](crate::engine::mediate_efficient), the efficient one-step and
//! targeted estimators of the interventional or natural effects from
//! cross-fitted learners. Each returns a [`MarginalMediation`]. The parametric g-formula
//! gives the natural effects by simulation with
//! [`engine::gformula_mediation`](crate::engine::gformula_mediation).
//!
//! # Models
//!
//! With exposure $A$, mediator $M$, outcome $Y$ and covariates $C$, the
//! mediator model is linear, $M = b_0 + b_1 A + b_2^\top C + e$ with
//! $\operatorname{var}(e) = s^2$, or logistic,
//! $\operatorname{logit} \Pr(M = 1) = b_0 + b_1 A + b_2^\top C$, and the
//! outcome model is linear,
//! $Y = t_0 + t_1 A + t_2 M + t_3 A M + t_4^\top C + e$, or logistic,
//! $\operatorname{logit} \Pr(Y = 1) = t_0 + t_1 A + t_2 M + t_3 A M + t_4^\top C$,
//! fitted by weighted maximum likelihood with [`epistat_glm`], with $t_3 = 0$
//! when the interaction is left out.
//!
//! # Effects
//!
//! For the exposure levels $a$ (exposed) and $a^\ast$ (reference), the
//! covariates at $c$ and the mediator level $m$ of the controlled direct
//! effect, with $b_c = b_2^\top c$, $d = a - a^\ast$ and
//! $h(x) = b_0 + b_1 x + b_c$, the effects of Valeri and VanderWeele (2013)
//! and VanderWeele (2015, propositions 2.3 to 2.6) are, on the scale of the
//! outcome model (differences for a linear outcome, log odds ratios for a
//! logistic one), $\mathrm{CDE} = (t_1 + t_3 m) d$ for every model and, with a
//! linear mediator and a linear outcome,
//!
//! $$
//! \begin{aligned}
//! \mathrm{PNDE} &= (t_1 + t_3 h(a^\ast)) d, & \mathrm{TNIE} &= (t_2 + t_3 a) b_1 d, \cr
//! \mathrm{TNDE} &= (t_1 + t_3 h(a)) d, & \mathrm{PNIE} &= (t_2 + t_3 a^\ast) b_1 d;
//! \end{aligned}
//! $$
//!
//! with a linear mediator and a logistic outcome,
//!
//! $$
//! \begin{aligned}
//! \mathrm{PNDE} &= (t_1 + t_3 (h(a^\ast) + t_2 s^2)) d + t_3^2 s^2 (a^2 - a^{\ast 2}) / 2, & \mathrm{TNIE} &= (t_2 + t_3 a) b_1 d, \cr
//! \mathrm{TNDE} &= (t_1 + t_3 (h(a) + t_2 s^2)) d + t_3^2 s^2 (a^2 - a^{\ast 2}) / 2, & \mathrm{PNIE} &= (t_2 + t_3 a^\ast) b_1 d;
//! \end{aligned}
//! $$
//!
//! with a logistic mediator and a linear outcome,
//!
//! $$
//! \begin{aligned}
//! \mathrm{PNDE} &= t_1 d + t_3 d \operatorname{expit}(h(a^\ast)), & \mathrm{TNIE} &= (t_2 + t_3 a) \bigl(\operatorname{expit}(h(a)) - \operatorname{expit}(h(a^\ast))\bigr), \cr
//! \mathrm{TNDE} &= t_1 d + t_3 d \operatorname{expit}(h(a)), & \mathrm{PNIE} &= (t_2 + t_3 a^\ast) \bigl(\operatorname{expit}(h(a)) - \operatorname{expit}(h(a^\ast))\bigr);
//! \end{aligned}
//! $$
//!
//! and with a logistic mediator and a logistic outcome, with
//! $L(x) = \log(1 + e^x)$,
//!
//! $$
//! \begin{aligned}
//! \mathrm{PNDE} &= t_1 d + L(t_2 + t_3 a + h(a^\ast)) - L(t_2 + t_3 a^\ast + h(a^\ast)) \cr
//! \mathrm{TNIE} &= L(h(a^\ast)) - L(h(a)) + L(t_2 + t_3 a + h(a)) - L(t_2 + t_3 a + h(a^\ast)) \cr
//! \mathrm{TNDE} &= t_1 d + L(t_2 + t_3 a + h(a)) - L(t_2 + t_3 a^\ast + h(a)) \cr
//! \mathrm{PNIE} &= L(h(a^\ast)) - L(h(a)) + L(t_2 + t_3 a^\ast + h(a)) - L(t_2 + t_3 a^\ast + h(a^\ast)).
//! \end{aligned}
//! $$
//!
//! The total effect is
//! $\mathrm{TE} = \mathrm{PNDE} + \mathrm{TNIE} = \mathrm{TNDE} + \mathrm{PNIE}$.
//! For a logistic outcome the effects are odds ratios conditional on $C = c$
//! and approximate risk ratios only when the outcome is rare; with a linear
//! mediator the formulas also rest on that approximation. The proportion
//! mediated is $\mathrm{TNIE} / \mathrm{TE}$ for a linear outcome and
//! $e^{\mathrm{PNDE}} (e^{\mathrm{TNIE}} - 1) / (e^{\mathrm{TE}} - 1)$ for a
//! logistic one, the definitions of the R package `regmedint`.
//!
//! # Variance
//!
//! Every effect is a smooth function $g(\phi)$ of the parameters
//! $\phi = (b, t, s^2)$. Its gradient $J$ is exact, by forward-mode
//! differentiation of the formulas, and the delta method gives
//! $\operatorname{cov}(g) = J \operatorname{cov}(\phi) J^\top$, with
//! $\operatorname{cov}(\phi)$:
//!
//! - [`MediationVariance::ModelBased`]: block diagonal, each model's inverse
//!   information times its dispersion, and
//!   $\operatorname{var}(s^2) = 2 s^4 / \mathrm{df}$ of the linear mediator,
//!   as `regmedint`.
//! - [`MediationVariance::Robust`]: the covariance of the stacked influence
//!   functions of the two fits,
//!   $\mathrm{IF}_ i = (X^\top \Omega V X)^{-1} w_i (y_i - \mu_i) x_i$ and
//!   $w_i (r_i^2 - \operatorname{mean}_ w(r^2)) / \sum w$ for $s^2$, the
//!   influence of the residual variance with the $n$ divisor, which has the
//!   same limit; with the cross-model terms; clustered when clusters are
//!   given, under the crate's rule (the $n$ divisor without clusters,
//!   $G / (G - 1)$ with them).
//! - [`MediationVariance::Bootstrap`]: the models refitted on each
//!   replicate's draw of persons, or of clusters, from
//!   `epistat_inference::bootstrap::unit_counts_of`, to the rows drawn and
//!   from the coefficients of the full fits; the standard deviation of the
//!   replicates, percentile limits (type 7) and the bootstrap p-value of 0.
//!
//! The delta-method intervals are Wald intervals on the scale of the outcome
//! model, exponentiated for odds ratios.
//!
//! # Edge cases
//!
//! The proportion mediated is `None` when the total effect is 0, or when the
//! pure direct and total indirect effects have opposite signs, where the share
//! is not a proportion; whether a total effect near 0 makes it unstable is read
//! from the total effect's interval. A logistic model needs a mediator or
//! outcome of 0 and 1. A model that does not converge, has an aliased column
//! or does not fit is an error; in the bootstrap, a replicate whose models do
//! not fit is left out and counted in [`Mediation::failed_replicates`].
//! Clusters need the robust or bootstrap variance.
//!
//! # References
//!
//! 1. Valeri L, VanderWeele TJ. Mediation analysis allowing for
//!    exposure-mediator interactions and causal interpretation: theoretical
//!    assumptions and implementation with SAS and SPSS macros. Psychol Methods.
//!    2013;18(2):137-50.
//! 2. VanderWeele TJ. Explanation in Causal Inference: Methods for Mediation
//!    and Interaction. New York: Oxford University Press; 2015.
//! 3. Robins JM, Greenland S. Identifiability and exchangeability for direct
//!    and indirect effects. Epidemiology. 1992;3(2):143-55.
//! 4. Pearl J. Direct and indirect effects. In: Proceedings of the Seventeenth
//!    Conference on Uncertainty in Artificial Intelligence. San Francisco:
//!    Morgan Kaufmann; 2001. p. 411-20.
//! 5. Yoshida K, Li Y, Mathur MB. regmedint: regression-based causal mediation
//!    analysis with interaction and effect modification terms. R package,
//!    version 1.0.2.

pub(crate) mod efficient;
mod interventional;
mod marginal;
mod weighting;

pub use interventional::{InterventionalInput, MediateInterventional};
pub(crate) use marginal::proportion_defined;
pub use marginal::{FittedModel, MarginalMediation};
pub use weighting::{MediateWeighting, WeightingForm};

use epistat_core::{
    Acceptances, Bootstrap, CaseWeights, CodeOrder, Coded, Coefficients, Col, Covariance,
    Diagnostics, EffectScale, Estimate, Estimator, FitError, FitPolicy, Glance, Level, Missing,
    Scale, Table, Tidy, VarianceKind, Weights,
};
use epistat_glm::engine::GlmData;
use epistat_glm::{Family, Glm, GlmFit, Link};
use epistat_inference::bootstrap::unit_counts_of;
use epistat_inference::interval::{Percentile, percentile};
use epistat_inference::{Clusters, Influence, InfluenceScale, Keys};
use epistat_linalg::design::{Design, Intercept, Terms};
use epistat_linalg::{Mat, MatMut, congruence};
use rayon::prelude::*;

use crate::bind::{Kept, WeightRole, columns, design, outcome_column, required};
use crate::dual::Dual;
use crate::error::{Error, Model, Result, empty};
use crate::shared::{
    case_weights, check_finite, check_len, clusters, coefficient_table, compensated, finite_design,
    fit_glm, glm_data, is_binary, row_keys, rule, se,
};
use crate::stack::fit_influence_into;

/// The model of the mediator or of the outcome.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Regression {
    /// Linear regression, for a continuous variable.
    Linear,
    /// Logistic regression, for a variable of 0 and 1.
    Logistic,
}

/// The variance of the effects.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum MediationVariance {
    /// The delta method with each model's model-based covariance, as
    /// `regmedint`.
    ModelBased,
    /// The delta method with the sandwich of both fits, clustered when
    /// clusters are given.
    Robust,
    /// The nonparametric bootstrap of persons, or of clusters when clusters
    /// are given.
    Bootstrap(Bootstrap),
}

/// The data of [`MediateRegression::fit_data`] and
/// [`MediateWeighting::fit_data`].
#[derive(Debug, Clone, Copy)]
pub struct MediationInput<'a> {
    /// The outcome.
    pub outcome: &'a [f64],
    /// The exposure, binary or continuous.
    pub exposure: &'a [f64],
    /// The mediator.
    pub mediator: &'a [f64],
    /// The covariates of both models, one row per person, without an
    /// intercept column; no columns for none.
    pub covariates: epistat_linalg::MatRef<'a, f64>,
    /// The covariate values the effects are evaluated at, one per column of
    /// `covariates`; their weighted means when `None`.
    pub covariates_at: Option<&'a [f64]>,
    /// Case weights, 1 for each person when `None`; a person of weight 0
    /// leaves the estimate.
    pub weight: Option<CaseWeights<'a>>,
    /// The cluster of each person, for the robust or bootstrap variance.
    pub cluster: Option<&'a [u32]>,
}

/// What the regression estimator does besides the data, as the
/// specification gives it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct MediationOptions {
    /// The model of the mediator, linear by default.
    pub mediator_model: Regression,
    /// The model of the outcome, linear by default.
    pub outcome_model: Regression,
    /// Whether the outcome model has the exposure-mediator product, by default
    /// true.
    pub interaction: bool,
    /// The exposure level `a`, by default 1.
    pub exposed: f64,
    /// The reference exposure level $a^\ast$, by default 0.
    pub reference: f64,
    /// The mediator level of the controlled direct effect, by default 0.
    pub mediator_level: f64,
    /// The variance, by default [`MediationVariance::ModelBased`].
    pub variance: MediationVariance,
    /// The level of the confidence limits, by default 95%.
    pub level: Level,
    /// What the mediator and outcome models accept of a fit they flag.
    pub policy: FitPolicy,
}

/// The effects of [`MediateRegression`].
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct Mediation {
    controlled_direct: Estimate,
    pure_direct: Estimate,
    total_indirect: Estimate,
    total_direct: Estimate,
    pure_indirect: Estimate,
    total: Estimate,
    proportion_mediated: Option<Estimate>,
    scale: EffectScale,
    mediator_coefficients: Vec<f64>,
    outcome_coefficients: Vec<f64>,
    mediator_variance: Option<f64>,
    covariates_at: Vec<f64>,
    variance: MediationVariance,
    failed_replicates: usize,
    effects: [f64; 6],
    covariance: Covariance,
    n: (usize, usize),
    level: Level,
    diagnostics: Diagnostics,
    rows: Option<Vec<usize>>,
    spec: Option<MediateRegression>,
}

impl Mediation {
    /// The controlled direct effect at the mediator level of the options.
    #[must_use]
    pub const fn controlled_direct(&self) -> &Estimate {
        &self.controlled_direct
    }

    /// The pure natural direct effect, with the mediator as under $a^\ast$.
    #[must_use]
    pub const fn pure_direct(&self) -> &Estimate {
        &self.pure_direct
    }

    /// The total natural indirect effect, with the exposure at `a`.
    #[must_use]
    pub const fn total_indirect(&self) -> &Estimate {
        &self.total_indirect
    }

    /// The total natural direct effect, with the mediator as under `a`.
    #[must_use]
    pub const fn total_direct(&self) -> &Estimate {
        &self.total_direct
    }

    /// The pure natural indirect effect, with the exposure at $a^\ast$.
    #[must_use]
    pub const fn pure_indirect(&self) -> &Estimate {
        &self.pure_indirect
    }

    /// The total effect, $\mathrm{PNDE} + \mathrm{TNIE}$.
    #[must_use]
    pub const fn total(&self) -> &Estimate {
        &self.total
    }

    /// The proportion mediated, `None` when the total effect is 0 or the
    /// pure direct and total indirect effects have opposite signs.
    #[must_use]
    pub fn proportion_mediated(&self) -> Option<&Estimate> {
        self.proportion_mediated.as_ref()
    }

    /// The scale of the effects: differences for a linear outcome, log odds
    /// ratios for a logistic one, whose [`Estimate`]s are the odds ratios
    /// with the standard error on the log scale.
    #[must_use]
    pub const fn scale(&self) -> &EffectScale {
        &self.scale
    }

    /// The mediator model's coefficients: intercept, exposure, covariates.
    #[must_use]
    pub fn mediator_coefficients(&self) -> &[f64] {
        &self.mediator_coefficients
    }

    /// The outcome model's coefficients: intercept, exposure, mediator, their
    /// product when it is in the model, covariates.
    #[must_use]
    pub fn outcome_coefficients(&self) -> &[f64] {
        &self.outcome_coefficients
    }

    /// The residual variance of a linear mediator model.
    #[must_use]
    pub const fn mediator_variance(&self) -> Option<f64> {
        self.mediator_variance
    }

    /// The covariate values the effects are evaluated at.
    #[must_use]
    pub fn covariates_at(&self) -> &[f64] {
        &self.covariates_at
    }

    /// The variance of the effects.
    #[must_use]
    pub const fn variance(&self) -> &MediationVariance {
        &self.variance
    }

    /// The bootstrap replicates left out because a model did not fit.
    #[must_use]
    pub const fn failed_replicates(&self) -> usize {
        self.failed_replicates
    }
}

const NAMES: [&str; 6] = ["cde", "pnde", "tnie", "tnde", "pnie", "te"];

/// The table of the six effects, `cde`, `pnde`, `tnie`, `tnde`, `pnie` and
/// `te`, on the scale of the outcome model, with the covariance of the
/// variance the effects were estimated with: [`VarianceKind::ModelBased`],
/// [`VarianceKind::Robust`] or [`VarianceKind::Replicate`] for the bootstrap.
/// `exp` of the table gives odds ratios for a logistic outcome.
impl Tidy for Mediation {
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients> {
        if variance != self.default_variance() {
            return Err(Error::invalid(
                "variance",
                "the effects have the covariance of the variance they were estimated with only",
            ));
        }
        coefficient_table(
            NAMES.iter().map(|&s| s.to_owned()).collect(),
            &self.effects,
            self.covariance.clone(),
            level,
            variance,
            self.scale,
            None,
        )
    }

    fn default_variance(&self) -> VarianceKind {
        match self.variance {
            MediationVariance::ModelBased => VarianceKind::ModelBased,
            MediationVariance::Robust => VarianceKind::Robust,
            MediationVariance::Bootstrap(_) => VarianceKind::Replicate,
        }
    }

    fn level(&self) -> Level {
        self.level
    }
}

crate::fitted::fitted!(Mediation, "Natural and controlled effects by the regression formulas", |s| diagnostics &s.diagnostics, glance Glance::new(s.n.0, s.n.1));

/// The two levels of the exposure a mediation estimate contrasts.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ExposureLevels {
    /// The exposed level `a`.
    pub exposed: f64,
    /// The reference level $a^\ast$.
    pub reference: f64,
}

/// The models of the mediator and of the outcome of
/// [`MediateRegression`], which set the scale of the effects.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MediationModels {
    /// The model of the mediator, `regmedint`'s `mreg`.
    pub mediator: Regression,
    /// The model of the outcome, `regmedint`'s `yreg`: linear for effects
    /// as differences, logistic for odds ratios.
    pub outcome: Regression,
}

/// The roles of a mediation estimator, by the names its specification
/// gives.
pub(crate) struct MediationRoles<'s> {
    pub outcome: Option<&'s str>,
    pub exposure: Option<&'s str>,
    pub mediator: Option<&'s str>,
    pub confounder: Option<&'s str>,
    pub covariates: &'s Terms,
    pub weights: Option<&'s Weights>,
    pub cluster: Option<&'s str>,
    pub cluster_order: CodeOrder,
    pub missing: Missing,
}

/// A table bound to the roles of a mediation estimator.
pub(crate) struct BoundMediation<'t> {
    pub outcome: Col<'t, f64>,
    pub exposure: Col<'t, f64>,
    pub mediator: Col<'t, f64>,
    pub confounder: Option<Col<'t, f64>>,
    pub covariates: Design,
    weights: WeightRole<'t>,
    clusters: Option<Coded<'t>>,
}

impl MediationRoles<'_> {
    /// The rows of `data` the fit reads.
    pub(crate) fn kept<'t>(&self, data: &Table<'t>, counts: Option<&[u32]>) -> Result<Kept<'t>> {
        let read = columns(
            &[
                self.outcome,
                self.exposure,
                self.mediator,
                self.confounder,
                self.cluster,
            ],
            self.weights,
            &[self.covariates],
        );
        Kept::of(data, &read, self.missing, counts)
    }

    /// The roles read from `table`, each variable a number or a bool read as
    /// 0 and 1, and the covariates' design with each factor and bool coded
    /// against its reference level and no column of ones, since the models
    /// add their own intercept.
    pub(crate) fn bind<'t>(
        &self,
        table: &Table<'t>,
        counts: Option<&[u32]>,
    ) -> Result<BoundMediation<'t>> {
        let variable = |role: &'static str, name: Option<&str>| -> Result<Col<'t, f64>> {
            outcome_column(table, required(role, name)?)
        };
        Ok(BoundMediation {
            outcome: variable("outcome", self.outcome)?,
            exposure: variable("exposure", self.exposure)?,
            mediator: variable("mediator", self.mediator)?,
            confounder: self
                .confounder
                .map(|name| outcome_column(table, name))
                .transpose()?,
            covariates: design(table, self.covariates, Intercept::Absorbed, Model::Outcome)?,
            weights: WeightRole::read(table, self.weights, counts)?,
            clusters: crate::bind::clusters(table, self.cluster, self.cluster_order)?,
        })
    }
}

impl BoundMediation<'_> {
    /// The case weights.
    pub(crate) fn case_weights(&self) -> Result<Option<CaseWeights<'_>>> {
        self.weights.case_weights()
    }

    /// The cluster code of each row.
    pub(crate) fn cluster(&self) -> Option<&[u32]> {
        self.clusters.as_ref().map(|c| c.codes().values())
    }

    /// The engine view of the bound table, with the covariate values the
    /// effects are evaluated at.
    pub(crate) fn input<'b>(
        &'b self,
        covariates_at: Option<&'b [f64]>,
    ) -> Result<MediationInput<'b>> {
        Ok(MediationInput {
            outcome: self.outcome.values(),
            exposure: self.exposure.values(),
            mediator: self.mediator.values(),
            covariates: self.covariates.x(),
            covariates_at,
            weight: self.case_weights()?,
            cluster: self.cluster(),
        })
    }
}

/// The roles of a mediation specification, which has the fields `outcome`,
/// `exposure`, `mediator`, `covariates`, `weights`, `cluster`,
/// `cluster_order` and `missing`, and the confounder given.
macro_rules! mediation_roles {
    ($spec:expr, $confounder:expr) => {
        $crate::mediation::MediationRoles {
            outcome: $spec.outcome.as_deref(),
            exposure: $spec.exposure.as_deref(),
            mediator: $spec.mediator.as_deref(),
            confounder: $confounder,
            covariates: &$spec.terms,
            weights: $spec.weights.as_ref(),
            cluster: $spec.cluster.as_deref(),
            cluster_order: $spec.cluster_order,
            missing: $spec.missing,
        }
    };
}
use epistat_kernels::math;
pub(crate) use mediation_roles;

epistat_core::spec! {
    /// Natural and controlled direct and indirect effects by the regression
    /// formulas of Valeri and VanderWeele, as `regmedint::regmedint`: the
    /// outcome, exposure, mediator, case weights and clusters by name, the
    /// covariates of both models, the two models and the two levels of the
    /// exposure contrasted.
    ///
    /// ```
    /// use epistat_causal::mediation::{
    ///     ExposureLevels, MediateRegression, MediationModels, Regression,
    /// };
    /// use epistat_core::Table;
    /// use epistat_linalg::design::Terms;
    ///
    /// let n = 200;
    /// let a: Vec<f64> = (0..n).map(|i| f64::from(u8::from(i % 3 == 0))).collect();
    /// let c: Vec<f64> = (0..n).map(|i| ((i * 7) % 10) as f64 / 10.0).collect();
    /// let m: Vec<f64> = (0..n).map(|i| 0.5 * a[i] + c[i] + ((i * 13) % 7) as f64 / 7.0).collect();
    /// let y: Vec<f64> = (0..n).map(|i| a[i] + 2.0 * m[i] + ((i * 5) % 11) as f64 / 11.0).collect();
    /// let data = Table::builder()
    ///     .col("y", &y).col("a", &a).col("m", &m).col("c", &c)
    ///     .build()?;
    /// let models = MediationModels { mediator: Regression::Linear, outcome: Regression::Linear };
    /// let levels = ExposureLevels { exposed: 1.0, reference: 0.0 };
    /// let fit = MediateRegression::new(models, levels)
    ///     .outcome("y")
    ///     .exposure("a")
    ///     .mediator("m")
    ///     .terms(Terms::new().numeric("c"))
    ///     .fit(&data)?;
    /// assert!((fit.total_indirect().estimate - 1.0).abs() < 0.2);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct MediateRegression {
        required {
            /// The models of the mediator and of the outcome.
            models / get_models: MediationModels, r "mreg";
            /// The exposed and reference levels of the exposure.
            levels / get_levels: ExposureLevels, r "a0";
        }
        optional {
            /// The covariates of both models.
            terms / get_terms: Terms as into = Terms::new(), r "cvar";
            /// Whether the outcome model has the exposure-mediator product.
            interaction / get_interaction: bool = true, r "interaction";
            /// The mediator level of the controlled direct effect.
            mediator_level / get_mediator_level: f64 = 0.0, r "m_cde";
            /// The variance of the effects: the delta method with the
            /// model-based covariances, as `regmedint`, by default.
            variance / get_variance: MediationVariance = MediationVariance::ModelBased, r _;
            /// The level of the intervals.
            level / get_level: Level = Level::P95, r _;
            /// What the mediator and outcome models accept of a fit they
            /// flag: non-convergence and separation are refused unless
            /// accepted here.
            nuisance_policy / get_nuisance_policy: FitPolicy = FitPolicy::strict(), r _;
            /// What a null in a column a role or term reads does: refused by
            /// default, or with [`Missing::DropRows`] its row left out and
            /// counted in the diagnostics.
            missing / get_missing: Missing = Missing::Error, r _;
            /// The order in which the cluster role numbers its labels.
            cluster_order / get_cluster_order: CodeOrder = CodeOrder::Natural, r _;
        }
        maybe {
            /// The column of the outcome: a number, or a bool or 0 and 1.
            outcome / get_outcome: String as into, r "yvar";
            /// The column of the exposure: a number, or a bool or 0 and 1.
            exposure / get_exposure: String as into, r "avar";
            /// The column of the mediator: a number, or a bool or 0 and 1.
            mediator / get_mediator: String as into, r "mvar";
            /// The covariate values the effects are evaluated at, one per
            /// column of the covariates' design; their weighted means when
            /// unset.
            covariates_at / get_covariates_at: Vec<f64> as list, r "c_cond";
            /// The column of the case weights and what they mean; frequency
            /// weights are refused.
            weights / get_weights: Weights as into, r _;
            /// The column of the clusters of the robust or bootstrap
            /// variance.
            cluster / get_cluster: String as into, r _;
        }
    }
}

impl MediateRegression {
    /// The effects from `data`, the roles read from the columns the
    /// specification names and the covariates' design built from its terms
    /// with each factor and bool coded against its reference level and no
    /// column of ones, since the models add their own intercept.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with [`Error::Input`] for a role not set, a
    /// column missing or of a kind its role cannot read and a null unless
    /// [`Missing::DropRows`] is set; [`Error::Linalg`] for a design that
    /// cannot be built; [`Error::Unsupported`] for frequency weights; and
    /// the errors of [`fit_data`](Self::fit_data).
    pub fn fit(
        &self,
        data: &Table<'_>,
    ) -> core::result::Result<Mediation, FitError<Mediation, Error>> {
        self.fit_counted(data, None)
    }

    fn fit_counted(
        &self,
        data: &Table<'_>,
        counts: Option<&[u32]>,
    ) -> core::result::Result<Mediation, FitError<Mediation, Error>> {
        let roles = mediation_roles!(self, None);
        let kept = roles.kept(data, counts)?;
        let bound = roles.bind(kept.table(data), kept.counts(counts))?;
        let mut fit = self.fit_data(&bound.input(None)?)?;
        fit.diagnostics = kept.record(fit.diagnostics);
        fit.rows = kept.rows().map(<[usize]>::to_vec);
        Ok(fit)
    }

    /// The effects on the columns of `input`, the engine of
    /// [`fit`](Self::fit). The specification's roles and terms are not read;
    /// its covariate values are, when `input` has none.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with [`Error::Input`] for inputs of different
    /// lengths, no persons, a value that is not finite and covariate values
    /// of another length than the covariates; [`Error::Invalid`] for a
    /// logistic model of a variable that is not 0 and 1, the reference and
    /// exposed levels equal, clusters with the model-based variance and too
    /// few clusters for the robust one, and no bootstrap replicate whose
    /// models fit; [`Error::Aliased`] and [`Error::Fit`] for a model that has an
    /// aliased column or does not fit, and a refusal of the nuisance policy
    /// for one that does not converge.
    pub fn fit_data(
        &self,
        input: &MediationInput<'_>,
    ) -> core::result::Result<Mediation, FitError<Mediation, Error>> {
        let opts = MediationOptions {
            mediator_model: self.models.mediator,
            outcome_model: self.models.outcome,
            interaction: self.interaction,
            exposed: self.levels.exposed,
            reference: self.levels.reference,
            mediator_level: self.mediator_level,
            variance: self.variance,
            level: self.level,
            policy: self.nuisance_policy,
        };
        let mut input = *input;
        if input.covariates_at.is_none() {
            input.covariates_at = self.covariates_at.as_deref();
        }
        let mut fit = mediate_regression(&input, &opts)?;
        fit.diagnostics = Diagnostics::new(Acceptances::none().with_policy(self.nuisance_policy));
        fit.spec = Some(self.clone());
        Ok(fit)
    }
}

impl Estimator for MediateRegression {
    type Fit = Mediation;
    type Error = Error;

    fn fit(&self, data: &Table<'_>) -> core::result::Result<Mediation, FitError<Mediation, Error>> {
        Self::fit(self, data)
    }

    /// The fit with the resample counts multiplying the case weights.
    fn fit_resampled(
        &self,
        data: &Table<'_>,
        counts: &[u32],
    ) -> core::result::Result<Mediation, FitError<Mediation, Error>> {
        self.fit_counted(data, Some(counts))
    }
}

impl Mediation {
    /// The specification of the fit, `None` for a fit through the engine
    /// alone.
    #[must_use]
    pub fn spec(&self) -> Option<&MediateRegression> {
        self.spec.as_ref()
    }

    /// The rows of the table the fit used, when rows with a null were left
    /// out; `None` when every row was used.
    #[must_use]
    pub fn rows(&self) -> Option<&[usize]> {
        self.rows.as_deref()
    }
}

/// The fitted models: the parameters $\phi = (b, t, s^2)$ and what the
/// variances need.
struct Fitted {
    beta: Vec<f64>,
    theta: Vec<f64>,
    sigma2: f64,
    mediator: GlmFit,
    outcome: GlmFit,
}

/// The parameters as a vector, $s^2$ last (0 for a logistic mediator).
fn parameters(f: &Fitted) -> Vec<f64> {
    let mut phi = f.beta.clone();
    phi.extend(&f.theta);
    phi.push(f.sigma2);
    phi
}

struct Designs {
    mediator: Mat<f64>,
    outcome: Mat<f64>,
}

fn designs(input: &MediationInput<'_>, interaction: bool) -> Designs {
    let n = input.outcome.len();
    let c = input.covariates;
    let q = c.ncols();
    let mediator = Mat::from_fn(n, 2 + q, |i, j| match j {
        0 => 1.0,
        1 => input.exposure[i],
        _ => c[(i, j - 2)],
    });
    let extra = usize::from(interaction);
    let outcome = Mat::from_fn(n, 3 + extra + q, |i, j| match j {
        0 => 1.0,
        1 => input.exposure[i],
        2 => input.mediator[i],
        3 if interaction => input.exposure[i] * input.mediator[i],
        _ => c[(i, j - 3 - extra)],
    });
    Designs { mediator, outcome }
}

fn glm_of(model: Regression, policy: FitPolicy) -> Glm {
    match model {
        Regression::Linear => Glm::new(Family::Gaussian, Link::Identity),
        Regression::Logistic => Glm::new(Family::Binomial, Link::Logit),
    }
    .policy(policy)
}

/// The checked data of the two models with the weights `omega`.
struct ModelData<'a> {
    mediator: GlmData<'a>,
    outcome: GlmData<'a>,
}

fn model_data<'a>(
    input: &MediationInput<'a>,
    d: &'a Designs,
    omega: &'a [f64],
) -> Result<ModelData<'a>> {
    Ok(ModelData {
        mediator: glm_data(
            d.mediator.as_ref(),
            input.mediator,
            Some(omega),
            None,
            Model::Mediator,
        )?,
        outcome: glm_data(
            d.outcome.as_ref(),
            input.outcome,
            Some(omega),
            None,
            Model::Outcome,
        )?,
    })
}

fn fit_models(
    data: &ModelData<'_>,
    counts: Option<&[u32]>,
    opts: &MediationOptions,
) -> Result<Fitted> {
    let (mediator, beta) = fit_glm(
        &glm_of(opts.mediator_model, opts.policy),
        &data.mediator,
        Model::Mediator,
    )?;
    let (outcome, theta) = fit_glm(
        &glm_of(opts.outcome_model, opts.policy),
        &data.outcome,
        Model::Outcome,
    )?;
    // s^2 = sum w r^2 / (n - p), with n the persons of positive weight, each
    // counted as often as a bootstrap replicate draws it.
    let sigma2 = match opts.mediator_model {
        Regression::Linear => {
            let y = data.mediator.y();
            let omega = data.mediator.weights().unwrap_or(&[]);
            let n = y.len();
            let used: f64 = (0..n)
                .filter(|&i| omega[i] > 0.0)
                .map(|i| counts.map_or(1.0, |c| f64::from(c[i])))
                .sum();
            let df = used - beta.len() as f64;
            if df <= 0.0 {
                return Err(Error::invalid(
                    "mediator",
                    "the linear mediator model has no residual degrees of freedom",
                ));
            }
            let rss = compensated((0..n).map(|i| {
                let r = y[i] - mediator.fitted()[i];
                omega[i] * r * r
            }));
            rss / df
        }
        Regression::Logistic => 0.0,
    };
    Ok(Fitted {
        beta,
        theta,
        sigma2,
        mediator,
        outcome,
    })
}

/// The six effects on the outcome model's scale and the proportion mediated,
/// as functions of the parameters $\phi$ with gradients of length $k$.
fn effects(
    phi: &[f64],
    k: usize,
    q: usize,
    c: &[f64],
    opts: &MediationOptions,
) -> ([Dual; 6], Dual) {
    let var = |j: usize| {
        if k == 0 {
            Dual::constant(phi[j], 0)
        } else {
            Dual::variable(phi[j], j, k)
        }
    };
    let constant = |v: f64| Dual::constant(v, k);
    let pb = 2 + q;
    let (b0, b1) = (var(0), var(1));
    let mut bc = constant(0.0);
    for (j, &cj) in c.iter().enumerate() {
        bc = bc + var(2 + j) * cj;
    }
    let (t1, t2) = (var(pb + 1), var(pb + 2));
    let t3 = if opts.interaction {
        var(pb + 3)
    } else {
        constant(0.0)
    };
    let s2 = var(phi.len() - 1);
    let (a, a0) = (opts.exposed, opts.reference);
    let d = a - a0;
    let h = |x: f64| b0.clone() + b1.clone() * x + bc.clone();
    let cde = (t1.clone() + t3.clone() * opts.mediator_level) * d;
    let [pure_direct, total_indirect, total_direct, pure_indirect] =
        match (opts.mediator_model, opts.outcome_model) {
            (Regression::Linear, Regression::Linear) => [
                (t1.clone() + t3.clone() * h(a0)) * d,
                (t2.clone() + t3.clone() * a) * b1.clone() * d,
                (t1.clone() + t3.clone() * h(a)) * d,
                (t2.clone() + t3.clone() * a0) * b1.clone() * d,
            ],
            (Regression::Linear, Regression::Logistic) => {
                let square = t3.clone() * t3.clone() * s2.clone() * ((a * a - a0 * a0) / 2.0);
                let direct = |x: f64| {
                    (t1.clone() + t3.clone() * (h(x) + t2.clone() * s2.clone())) * d
                        + square.clone()
                };
                [
                    direct(a0),
                    (t2.clone() + t3.clone() * a) * b1.clone() * d,
                    direct(a),
                    (t2.clone() + t3.clone() * a0) * b1.clone() * d,
                ]
            }
            (Regression::Logistic, Regression::Linear) => {
                let shift = h(a).expit() - h(a0).expit();
                [
                    t1.clone() * d + t3.clone() * h(a0).expit() * d,
                    (t2.clone() + t3.clone() * a) * shift.clone(),
                    t1.clone() * d + t3.clone() * h(a).expit() * d,
                    (t2.clone() + t3.clone() * a0) * shift,
                ]
            }
            (Regression::Logistic, Regression::Logistic) => {
                let l = |x: Dual| x.softplus();
                let with = |e: f64, m: f64| l(t2.clone() + t3.clone() * e + h(m));
                let base = l(h(a0)) - l(h(a));
                [
                    t1.clone() * d + with(a, a0) - with(a0, a0),
                    base.clone() + with(a, a) - with(a, a0),
                    t1.clone() * d + with(a, a) - with(a0, a),
                    base + with(a0, a) - with(a0, a0),
                ]
            }
        };
    let te = pure_direct.clone() + total_indirect.clone();
    let pm = match opts.outcome_model {
        Regression::Linear => {
            let inverse = te.map(1.0 / te.value, -1.0 / (te.value * te.value));
            total_indirect.clone() * inverse
        }
        Regression::Logistic => {
            let denominator = te.exp() - constant(1.0);
            let inverse = denominator.map(
                1.0 / denominator.value,
                -1.0 / (denominator.value * denominator.value),
            );
            pure_direct.exp() * (total_indirect.exp() - constant(1.0)) * inverse
        }
    };
    (
        [
            cde,
            pure_direct,
            total_indirect,
            total_direct,
            pure_indirect,
            te,
        ],
        pm,
    )
}

/// The covariance of the parameters: block diagonal from the model-based
/// covariances, or the variance of their stacked influence functions.
fn parameter_covariance(
    f: &Fitted,
    input: &MediationInput<'_>,
    data: &ModelData<'_>,
    omega: &[f64],
    opts: &MediationOptions,
) -> Result<Mat<f64>> {
    let (pb, pt) = (f.beta.len(), f.theta.len());
    let k = pb + pt + 1;
    if opts.variance == MediationVariance::ModelBased {
        let mut sigma = Mat::<f64>::zeros(k, k);
        for (offset, fit, p) in [(0, &f.mediator, pb), (pb, &f.outcome, pt)] {
            for a in 0..p {
                for b in 0..p {
                    sigma[(offset + a, offset + b)] =
                        fit.covariance().get(a, b).ok_or(Error::Singular {
                            model: if offset == 0 {
                                Model::Mediator
                            } else {
                                Model::Outcome
                            },
                        })?;
                }
            }
        }
        if opts.mediator_model == Regression::Linear {
            let df = f.mediator.residual_df() as f64;
            sigma[(k - 1, k - 1)] = 2.0 * f.sigma2 * f.sigma2 / df;
        }
        return Ok(sigma);
    }
    let n = omega.len();
    let (mediator, outcome) = (Model::Mediator, Model::Outcome);
    // The influence of every parameter, column-major: the mediator model's,
    // the outcome model's, then that of s^2.
    let mut values = vec![0.0; n * k];
    let (models, last) = values.split_at_mut(n * (pb + pt));
    let (first, second) = models.split_at_mut(n * pb);
    fit_influence_into(
        &f.mediator,
        &data.mediator,
        mediator,
        MatMut::from_column_major_slice_mut(first, n, pb),
    )?;
    fit_influence_into(
        &f.outcome,
        &data.outcome,
        outcome,
        MatMut::from_column_major_slice_mut(second, n, pt),
    )?;
    if opts.mediator_model == Regression::Linear {
        residual_variance_influence(input.mediator, f.mediator.fitted(), omega, last);
    }
    let influence = Influence::from_values(
        values,
        Keys::Rows(row_keys(0..n)?),
        k,
        InfluenceScale::Dfbeta,
        rule(input.cluster.is_some()),
    )?;
    let v = influence.variance(clusters(input.cluster, n)?.as_ref())?;
    let values: Option<Vec<f64>> = v.as_slice().iter().copied().collect();
    let values = values.ok_or(Error::invalid(
        "cluster",
        "the robust variance needs at least two clusters",
    ))?;
    Ok(Mat::from_fn(k, k, |a, b| values[a * k + b]))
}

/// The weighted mean of the squared residuals
/// $\operatorname{mean}_ w(r^2) = \sum w r^2 / \sum w$, the maximum likelihood
/// estimate of a normal model's variance. Its influence on the dfbeta scale,
/// $w_i (r_i^2 - \operatorname{mean}_ w(r^2)) / \sum w$, goes into `out`, one
/// value per row.
pub(crate) fn residual_variance_influence(
    y: &[f64],
    fitted: &[f64],
    omega: &[f64],
    out: &mut [f64],
) -> f64 {
    let n = omega.len();
    let total = compensated(omega.iter().copied());
    let squares: Vec<f64> = (0..n)
        .map(|i| {
            let r = y[i] - fitted[i];
            r * r
        })
        .collect();
    let mean = compensated((0..n).map(|i| omega[i] * squares[i])) / total;
    for (i, value) in out.iter_mut().enumerate() {
        *value = omega[i] * (squares[i] - mean) / total;
    }
    mean
}

/// An estimate on the outcome model's scale, `value` with its standard error
/// there, reported as a ratio for a logistic outcome.
fn delta_estimate(value: f64, variance: f64, level: Level, scale: EffectScale) -> Estimate {
    let se = se(Some(variance));
    match scale {
        EffectScale::LogOddsRatio => epistat_stats::wald_from_log(value, se, level),
        _ => epistat_stats::wald(value, se, level),
    }
}

/// An estimate from bootstrap draws on the outcome model's scale: the
/// standard deviation, percentile limits and the bootstrap p-value of 0,
/// reported as a ratio for a logistic outcome.
fn bootstrap_estimate(value: f64, draws: &[f64], level: Level, log: bool) -> Result<Estimate> {
    let sd = epistat_stats::moments::mean_sd(draws, epistat_stats::moments::Divisor::NMinusOne)
        .map(|(_, sd)| sd);
    let mut sorted = draws.to_vec();
    let interval = percentile(&mut sorted, level, Percentile::Type7)?;
    let p = epistat_inference::bootstrap::p_value(draws, 0.0);
    let (point, interval, scale) = if log {
        let limit = |x: Option<f64>| x.map(math::exp);
        (
            math::exp(value),
            epistat_core::Interval::new(limit(interval.lower), limit(interval.upper), level),
            Scale::Log,
        )
    } else {
        (value, interval, Scale::Identity)
    };
    Ok(Estimate::point(point)
        .with_se(sd)
        .with_interval(Some(interval))
        .with_p_value(p)
        .with_scale(scale))
}

/// Natural and controlled direct and indirect effects by the regression
/// formulas of Valeri and VanderWeele, with the delta-method or bootstrap
/// variance.
///
/// # Errors
///
/// [`Error::Input`] for inputs of different lengths, no persons, a value
/// that is not finite and covariate values of another length than the
/// covariates; [`Error::Invalid`] for a logistic model of a variable that is
/// not 0 and 1, the reference and exposed levels equal, clusters with the
/// model-based variance and too few clusters for the robust one, and no
/// bootstrap replicate whose models fit; [`Error::Aliased`] and
/// [`Error::Fit`] for a model that has an aliased column or does not fit, and
/// a refusal of the nuisance policy for one that does not converge.
pub(crate) fn mediate_regression(
    input: &MediationInput<'_>,
    opts: &MediationOptions,
) -> Result<Mediation> {
    let n = input.outcome.len();
    if n == 0 {
        return Err(empty("outcome"));
    }
    check_len("exposure", input.exposure.len(), n)?;
    check_len("mediator", input.mediator.len(), n)?;
    check_len("covariates", input.covariates.nrows(), n)?;
    check_finite("outcome", input.outcome)?;
    check_finite("exposure", input.exposure)?;
    check_finite("mediator", input.mediator)?;
    finite_design("covariates", input.covariates)?;
    if let Some(cl) = input.cluster {
        check_len("cluster", cl.len(), n)?;
    }
    let omega = case_weights("weight", input.weight, n)?;
    let q = input.covariates.ncols();
    if !(opts.exposed.is_finite() && opts.reference.is_finite() && opts.mediator_level.is_finite())
    {
        return Err(Error::invalid(
            "options",
            "the exposure and mediator levels must be finite",
        ));
    }
    #[expect(clippy::float_cmp, reason = "two equal levels give no contrast")]
    if opts.exposed == opts.reference {
        return Err(Error::invalid(
            "options",
            "the exposed and reference levels are equal",
        ));
    }
    for (what, model, values) in [
        ("mediator", opts.mediator_model, input.mediator),
        ("outcome", opts.outcome_model, input.outcome),
    ] {
        if model == Regression::Logistic && !is_binary(values) {
            return Err(Error::invalid(
                what,
                "a logistic model needs values of 0 and 1",
            ));
        }
    }
    if input.cluster.is_some() && opts.variance == MediationVariance::ModelBased {
        return Err(Error::invalid(
            "cluster",
            "clusters need the robust or bootstrap variance",
        ));
    }
    let c: Vec<f64> = if let Some(at) = input.covariates_at {
        check_len("covariates_at", at.len(), q)?;
        check_finite("covariates_at", at)?;
        at.to_vec()
    } else {
        let total = compensated(omega.iter().copied());
        (0..q)
            .map(|j| compensated((0..n).map(|i| omega[i] * input.covariates[(i, j)])) / total)
            .collect()
    };
    let d = designs(input, opts.interaction);
    let data = model_data(input, &d, &omega)?;
    let fitted = fit_models(&data, None, opts)?;
    let phi = parameters(&fitted);
    let k = phi.len();
    let (six, pm) = effects(&phi, k, q, &c, opts);
    let values: [f64; 6] = core::array::from_fn(|j| six[j].value);
    let scale = match opts.outcome_model {
        Regression::Linear => EffectScale::Identity,
        Regression::Logistic => EffectScale::LogOddsRatio,
    };
    let defined = proportion_defined(values[1], values[2], values[5]);
    let (estimates, proportion, covariance, failed) =
        if let MediationVariance::Bootstrap(bootstrap) = opts.variance {
            let (draws, failed) = replicates(input, &d, &omega, &fitted, &c, opts, bootstrap)?;
            let column = |j: usize| -> Vec<f64> { draws.iter().map(|r| r.0[j]).collect() };
            let mut estimates = [Estimate::point(0.0); 6];
            for (j, estimate) in estimates.iter_mut().enumerate() {
                *estimate = bootstrap_estimate(values[j], &column(j), opts.level, scale.is_log())?;
            }
            let pm_draws: Vec<f64> = draws.iter().filter_map(|r| r.1).collect();
            let proportion = if defined && !pm_draws.is_empty() {
                Some(bootstrap_estimate(pm.value, &pm_draws, opts.level, false)?)
            } else {
                None
            };
            let columns: Vec<Vec<f64>> = (0..6).map(column).collect();
            let covariance = Covariance::new(
                6,
                (0..36)
                    .map(|e| sample_covariance(&columns[e / 6], &columns[e % 6]))
                    .collect(),
            )?;
            (estimates, proportion, covariance, failed)
        } else {
            let sigma = parameter_covariance(&fitted, input, &data, &omega, opts)?;
            let mut rows = six.iter().map(|e| &e.gradient).collect::<Vec<_>>();
            rows.push(&pm.gradient);
            let j = Mat::from_fn(7, k, |r, s| rows[r][s]);
            let v = congruence(j.as_ref(), sigma.as_ref())
                .map_err(|e| Error::linalg(Model::Outcome, e))?;
            let estimates: [Estimate; 6] =
                core::array::from_fn(|e| delta_estimate(values[e], v[(e, e)], opts.level, scale));
            let proportion = defined
                .then(|| delta_estimate(pm.value, v[(6, 6)], opts.level, EffectScale::Identity));
            let covariance =
                Covariance::new(6, (0..36).map(|e| Some(v[(e / 6, e % 6)])).collect())?;
            (estimates, proportion, covariance, 0)
        };
    Ok(Mediation {
        level: opts.level,
        controlled_direct: estimates[0],
        pure_direct: estimates[1],
        total_indirect: estimates[2],
        total_direct: estimates[3],
        pure_indirect: estimates[4],
        total: estimates[5],
        proportion_mediated: proportion,
        scale,
        mediator_variance: (opts.mediator_model == Regression::Linear).then_some(fitted.sigma2),
        mediator_coefficients: fitted.beta,
        outcome_coefficients: fitted.theta,
        covariates_at: c,
        variance: opts.variance,
        failed_replicates: failed,
        effects: values,
        covariance,
        n: (n, omega.iter().filter(|&&w| w > 0.0).count()),
        diagnostics: Diagnostics::new(Acceptances::none()),
        rows: None,
        spec: None,
    })
}

/// The sample covariance of two columns with the $n - 1$ divisor, `None` for
/// fewer than two values.
fn sample_covariance(x: &[f64], y: &[f64]) -> Option<f64> {
    let n = x.len();
    if n < 2 {
        return None;
    }
    let (mx, my) = (
        compensated(x.iter().copied()) / n as f64,
        compensated(y.iter().copied()) / n as f64,
    );
    Some(compensated(x.iter().zip(y).map(|(a, b)| (a - mx) * (b - my))) / (n - 1) as f64)
}

/// The rows of the data, summed over the bootstrap replicates fitted at
/// once, beyond which fewer replicates are fitted at once, down to
/// [`FEWEST_IN_FLIGHT`]: each holds a copy of the rows it draws.
const ROWS_IN_FLIGHT: usize = 4_000_000;
/// The fewest bootstrap replicates fitted at once.
const FEWEST_IN_FLIGHT: usize = 4;

/// The six effects and the proportion mediated of each bootstrap replicate
/// whose models fit, and the number that did not.
///
/// Each replicate fits the two models to the persons it draws, a copy of
/// their rows with the weights `omega` times the number of draws, from the
/// coefficients of the fits to all persons `full`. A person drawn no times
/// adds nothing to a fit, so leaving it out changes only the order of the
/// sums, and the replicate's fits stop at the same rule.
#[expect(
    clippy::type_complexity,
    reason = "the replicates and the count of failures, used once"
)]
fn replicates(
    input: &MediationInput<'_>,
    d: &Designs,
    omega: &[f64],
    full: &Fitted,
    c: &[f64],
    opts: &MediationOptions,
    bootstrap: Bootstrap,
) -> Result<(Vec<([f64; 6], Option<f64>)>, usize)> {
    let n = omega.len();
    let units = input.cluster.map(Clusters::from_codes);
    let count = units.as_ref().map_or(n, Clusters::count);
    let q = c.len();
    let replicate = |r: usize| {
        let draws = unit_counts_of(count, bootstrap, r);
        let times_drawn = |i: usize| draws[units.as_ref().map_or(i, |u| u.of()[i] as usize)];
        let rows: Vec<usize> = (0..n)
            .filter(|&i| omega[i] > 0.0 && times_drawn(i) > 0)
            .collect();
        let counts: Vec<u32> = rows.iter().map(|&i| times_drawn(i)).collect();
        let w: Vec<f64> = rows
            .iter()
            .zip(&counts)
            .map(|(&i, &k)| omega[i] * f64::from(k))
            .collect();
        let select = |m: &Mat<f64>| Mat::from_fn(rows.len(), m.ncols(), |t, j| m[(rows[t], j)]);
        let (xm, xo) = (select(&d.mediator), select(&d.outcome));
        let ym: Vec<f64> = rows.iter().map(|&i| input.mediator[i]).collect();
        let yo: Vec<f64> = rows.iter().map(|&i| input.outcome[i]).collect();
        let weights = CaseWeights::new(&w).ok()?;
        let data = ModelData {
            mediator: GlmData::builder(xm.as_ref(), &ym)
                .weights(weights)
                .start(&full.beta)
                .build()
                .ok()?,
            outcome: GlmData::builder(xo.as_ref(), &yo)
                .weights(weights)
                .start(&full.theta)
                .build()
                .ok()?,
        };
        let f = fit_models(&data, Some(&counts), opts).ok()?;
        let (six, pm) = effects(&parameters(&f), 0, q, c, opts);
        let values: [f64; 6] = core::array::from_fn(|j| six[j].value);
        let pm = proportion_defined(values[1], values[2], values[5]).then_some(pm.value);
        Some((values, pm))
    };
    // A bounded number of lanes, each fitting its replicates one after
    // another with the pool used within each fit, so that only that many
    // copies of the drawn rows are held at once. The results do not depend
    // on the lanes.
    let replicates = bootstrap.replicates;
    let lanes = (ROWS_IN_FLIGHT / n.max(1))
        .max(FEWEST_IN_FLIGHT)
        .min(replicates.max(1));
    let by_lane: Vec<Vec<Option<([f64; 6], Option<f64>)>>> = (0..lanes)
        .into_par_iter()
        .map(|lane| (lane..replicates).step_by(lanes).map(replicate).collect())
        .collect();
    let mut results = vec![None; replicates];
    for (lane, drawn) in by_lane.into_iter().enumerate() {
        for (k, result) in drawn.into_iter().enumerate() {
            results[lane + k * lanes] = result;
        }
    }
    let failed = results.iter().filter(|r| r.is_none()).count();
    let draws: Vec<_> = results.into_iter().flatten().collect();
    if draws.len() < 2 {
        return Err(Error::invalid(
            "bootstrap",
            "fewer than two replicates whose models fit",
        ));
    }
    Ok((draws, failed))
}
