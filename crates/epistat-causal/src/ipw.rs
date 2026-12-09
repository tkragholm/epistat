//! Inverse probability of treatment weighting from a logistic propensity
//! model, with outcome estimates whose variance includes the estimation of
//! the propensity model.
//!
//! # Weights
//!
//! The propensity `e_i = P(A_i = 1 | z_i) = expit(z_i' gamma)` is the fit of a
//! logistic regression of the treatment on the design `z` with the case
//! weights `s`. The weight of person `i` for the estimand is
//!
//! ```text
//!        treated          control           population
//! ATE    1 / e            1 / (1 - e)       everyone
//! ATT    1                e / (1 - e)       the treated
//! ATC    (1 - e) / e      1                 the controls
//! ATO    1 - e            e                 the overlap population, weight e (1 - e)
//! ```
//!
//! the weights of `WeightIt::weightit(method = "glm")` and of
//! `PSweight::PSweight` (`"IPW"`, `"treated"`, `"overlap"`). The overlap
//! weights of Li, Morgan and Zaslavsky (2018) balance the covariates of the
//! propensity model exactly and are bounded by 1.
//!
//! The mean outcome in each arm under the weights, `theta_a = sum s w A_a y /
//! sum s w A_a`, is the Hájek estimator, and their difference estimates the
//! effect in the population of the estimand.
//!
//! # Variance
//!
//! The outcome estimates are weighted least squares or generalised linear
//! models with the weights `s w`, the means a regression on the indicators of
//! the two arms, and their variance is that of the stacked estimating
//! equations of the propensity model and the outcome model, as in
//! [`crate::balance`]: `IF_i = H^-1 (U_i + B phi_i)` with `B = sum_j U_j
//! dlog_j'`, `phi_i` the influence of `gamma` from
//! `epistat_glm::Fit::influence_functions` and
//!
//! ```text
//!        treated           control
//! ATE    -(1 - e) z        e z
//! ATT    0                 z
//! ATC    -z                0
//! ATO    -e z              (1 - e) z
//! ```
//!
//! the derivative `dlog w / d gamma`. This is the M-estimation variance of
//! `WeightIt::glm_weightit` (`vcov = "asympt"`) and of `PSweight`, with the
//! `n` divisor, and with clusters the factor `G / (G - 1)`.
//! [`WeightVariance::Fixed`] leaves out `B phi_i` and takes the weights as
//! known, `glm_weightit`'s `vcov = "HC0"`; `survey::svyglm` gives the same
//! with the factor `n / (n - 1)`. Taking the weights as known overstates the
//! variance of the effect in the population and can understate that of the
//! effect on the treated (Lunceford and Davidian 2004; Reifeis and Hudgens
//! 2022).
//!
//! # Edge cases
//!
//! An estimand other than the four above, an arm without persons of positive
//! weight, a design without an intercept, and a propensity model that does
//! not converge, has an aliased column or has fitted probabilities
//! numerically 0 or 1 are errors. The weights are not truncated.
//! [`crate::positivity::propensity_overlap`] describes how far the
//! propensities of the two arms overlap.
//!
//! # References
//!
//! 1. Lunceford JK, Davidian M. Stratification and weighting via the
//!    propensity score in estimation of causal treatment effects: a
//!    comparative study. Stat Med. 2004;23(19):2937-60.
//! 2. Li F, Morgan KL, Zaslavsky AM. Balancing covariates via propensity score
//!    weighting. J Am Stat Assoc. 2018;113(521):390-400.
//! 3. Reifeis SA, Hudgens MG. On variance of the treatment effect in the
//!    treated when estimated by inverse probability weighting. Am J
//!    Epidemiol. 2022;191(6):1092-7.
//! 4. Greifer N. WeightIt: weighting for covariate balance in observational
//!    studies. R package, version 2.1.0.
//! 5. Zhou T, Tong G, Li F, Thomas LE, Li F. PSweight: an R package for
//!    propensity score weighting analysis. R J. 2022;14(1):282-300.

use epistat_core::{
    Coefficients, Diagnostics, Estimand, Estimator, FitError, FitPolicy, Fitted, Glance, Level,
    Missing, Table, Tidy, VarianceKind, Weights,
};
use epistat_glm::Family;
use epistat_glm::engine::GlmData;
use epistat_glm::propensity::{Propensity, PropensityWeights as GlmPropensityWeights};
use epistat_linalg::design::Terms;
use epistat_linalg::{Mat, MatRef};

use crate::balance::{
    BalanceWeights, GroupSummary, MeanDifference, OutcomeOptions, WeightVariance,
    WeightedRegression, summarise,
};
use crate::error::{Error, Model, Result};
use crate::shared::{check_arms, check_intercept};
use crate::stack::{Nuisance, weighted_glm};

epistat_core::spec! {
    /// Inverse probability of treatment weighting from a logistic propensity
    /// model, with outcome estimates whose variance includes the estimation
    /// of the model: the treatment and case weights by name, the covariates
    /// as terms, and the population of the weights.
    ///
    /// The propensity model and the weights are those of
    /// [`epistat_glm::propensity::Propensity`], which [`IpwFit::propensity_model`]
    /// gives; the outcome estimates are methods of the fit.
    ///
    /// ```
    /// use epistat_causal::balance::OutcomeOptions;
    /// use epistat_causal::ipw::Ipw;
    /// use epistat_core::{Estimand, Table};
    /// use epistat_linalg::design::Terms;
    ///
    /// let n = 200;
    /// let age: Vec<f64> = (0..n).map(|i| (i % 10) as f64 / 10.0).collect();
    /// let treatment: Vec<bool> = (0..n).map(|i| (i * 7) % 10 < 3 + i % 4).collect();
    /// let outcome: Vec<f64> = (0..n)
    ///     .map(|i| f64::from(u8::from((i * 13) % 10 < 4 + usize::from(treatment[i]) * 2)))
    ///     .collect();
    /// let cohort = Table::builder()
    ///     .f64("age", &age)
    ///     .bool("statin", &treatment)
    ///     .build()?;
    /// let w = Ipw::new(Estimand::Ate)
    ///     .treatment("statin")
    ///     .terms(Terms::new().numeric("age"))
    ///     .fit(&cohort)?;
    /// let risks = w.mean_difference(&outcome, None, &OutcomeOptions::default())?;
    /// assert!(risks.contrast.difference.se.is_some());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct Ipw {
        required {
            /// The population the weights refer to: [`Estimand::Ate`],
            /// [`Estimand::Att`], [`Estimand::Atc`] or [`Estimand::Ato`].
            estimand / get_estimand: Estimand, r "estimand";
        }
        optional {
            /// The covariates of the propensity model.
            terms / get_terms: Terms = Terms::new(), r "formula";
            /// What the propensity model accepts of a fit it flags:
            /// non-convergence and separation are refused unless accepted
            /// here.
            nuisance_policy / get_nuisance_policy: FitPolicy = FitPolicy::strict(), r _;
            /// What a null in a column a role or term reads does: refused by
            /// default, or with [`Missing::DropRows`] its row left out and
            /// counted in the diagnostics.
            missing / get_missing: Missing = Missing::Error, r "na.action";
        }
        maybe {
            /// The column of the treatment, a bool or 0 and 1.
            treatment / get_treatment: String, r "formula";
            /// The column of the case weights and what they mean.
            weights / get_weights: Weights, r "s.weights";
        }
    }
}

impl Ipw {
    /// The propensity specification of glm the weights come from.
    fn propensity(&self) -> Propensity {
        let mut spec = Propensity::new()
            .estimand(self.estimand)
            .terms(self.terms.clone())
            .policy(self.nuisance_policy)
            .missing(self.missing);
        if let Some(treatment) = &self.treatment {
            spec = spec.treatment(treatment.clone());
        }
        if let Some(weights) = &self.weights {
            spec = spec.weights(weights.clone());
        }
        spec
    }

    /// Checks the estimand: the four with weights here.
    fn check(&self) -> Result<()> {
        if matches!(
            self.estimand,
            Estimand::Ate | Estimand::Att | Estimand::Atc | Estimand::Ato
        ) {
            Ok(())
        } else {
            Err(Error::invalid(
                "estimand",
                "is not estimated; the estimands are ATE, ATT, ATC and ATO",
            ))
        }
    }

    /// Fits the propensity model to `data`, the treatment and case weights
    /// read from the columns the specification names and the design built
    /// from its terms with an intercept, and weights the persons.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] with the weighted fit and glm's refusal for a
    /// propensity model the nuisance policy refuses, a model that did not
    /// converge or whose fitted probabilities are numerically 0 or 1.
    /// [`FitError::Failed`] with [`Error::Invalid`] for an estimand other
    /// than the ATE, ATT, ATC and ATO and an arm without persons of positive
    /// weight, [`Error::Fit`] with the other errors of
    /// [`Propensity::fit`](epistat_glm::propensity::Propensity::fit), and
    /// [`Error::Aliased`] for a propensity model that has an aliased column.
    pub fn fit(&self, data: &Table<'_>) -> core::result::Result<IpwFit, FitError<IpwFit, Error>> {
        self.check()?;
        self.weigh_propensity(self.propensity().fit(data))
    }

    /// The weights from a propensity model fitted to `data`, whose response
    /// is the treatment in 0 and 1 and whose design has an intercept column,
    /// the engine of [`fit`](Self::fit). The specification's roles and
    /// terms are not read.
    ///
    /// # Errors
    ///
    /// As [`fit`](Self::fit), and [`Error::Invalid`] for a design without an
    /// intercept.
    pub fn fit_data(
        &self,
        data: &GlmData<'_>,
    ) -> core::result::Result<IpwFit, FitError<IpwFit, Error>> {
        self.check()?;
        check_intercept("design", data.x())?;
        self.weigh_propensity(self.propensity().fit_data(data))
    }

    /// The weights of a propensity fit. A fit the nuisance policy refused
    /// is weighed as well and comes back inside [`FitError::Refused`] with
    /// glm's refusal, so the caller can inspect it; when it cannot be
    /// weighed, the refusal is the error of the propensity model.
    fn weigh_propensity(
        &self,
        propensity: core::result::Result<
            GlmPropensityWeights,
            FitError<GlmPropensityWeights, epistat_glm::Error>,
        >,
    ) -> core::result::Result<IpwFit, FitError<IpwFit, Error>> {
        match propensity {
            Ok(weights) => Ok(self.weigh(weights)?),
            Err(FitError::Refused(refused)) => {
                let (weights, refusal) = refused.into_parts();
                match self.weigh(weights) {
                    Ok(fit) => Err(FitError::refused(fit, refusal)),
                    Err(_) => Err(FitError::Failed(Error::fit(
                        Model::Propensity,
                        epistat_glm::Error::from(refusal),
                    ))),
                }
            }
            Err(FitError::Failed(error)) => {
                Err(FitError::Failed(Error::fit(Model::Propensity, error)))
            }
        }
    }

    /// The weights of `fit` with the influences their outcome estimates
    /// need.
    fn weigh(&self, fit: GlmPropensityWeights) -> Result<IpwFit> {
        let n = fit.treatment().len();
        let s = fit
            .case_weights()
            .map_or_else(|| vec![1.0; n], <[f64]>::to_vec);
        check_arms(&s, fit.treatment())?;
        let influence = fit
            .influence()
            .map_err(|e| Error::fit(Model::Propensity, e))?;
        let q = influence.n_columns();
        let values = influence.as_slice();
        let influence = Mat::from_fn(n, q, |i, j| values[i * q + j]);
        let estimand = self.estimand;
        let weights = fit.weights().to_vec();
        let treated = summarise(
            estimand != Estimand::Att,
            true,
            fit.treatment(),
            &s,
            &weights,
        );
        let controls = summarise(
            estimand != Estimand::Atc,
            false,
            fit.treatment(),
            &s,
            &weights,
        );
        let balance = BalanceWeights::new(
            estimand,
            weights,
            s,
            fit.treatment().to_vec(),
            controls,
            treated,
            fit.model().iterations(),
            Nuisance {
                influence,
                dlog: fit.log_weight_derivative(),
            },
        );
        Ok(IpwFit {
            balance,
            propensity: fit,
            spec: self.clone(),
        })
    }
}


impl Estimator for Ipw {
    type Fit = IpwFit;
    type Error = Error;

    fn fit(&self, data: &Table<'_>) -> core::result::Result<IpwFit, FitError<IpwFit, Error>> {
        Self::fit(self, data)
    }

    /// The fit with the resample counts multiplying the case weights.
    fn fit_resampled(
        &self,
        data: &Table<'_>,
        counts: &[u32],
    ) -> core::result::Result<IpwFit, FitError<IpwFit, Error>> {
        self.check()?;
        self.weigh_propensity(self.propensity().fit_resampled(data, counts))
    }
}

/// Inverse probability of treatment weights and what the variance of the
/// estimates that use them needs.
#[derive(Debug, Clone)]
pub struct IpwFit {
    balance: BalanceWeights,
    propensity: GlmPropensityWeights,
    spec: Ipw,
}

/// The weight of a person in arm `treated` with propensity `e` for the
/// estimand, and `kappa` with `dlog w / d gamma = kappa z` for the logistic
/// model's coefficients `gamma`. The estimand is one of the ATE, ATT, ATC and
/// ATO, which the caller has checked.
pub(crate) fn treatment_weight(estimand: Estimand, treated: bool, e: f64) -> (f64, f64) {
    match (estimand, treated) {
        (Estimand::Att, true) | (Estimand::Atc, false) => (1.0, 0.0),
        (Estimand::Att, false) => (e / (1.0 - e), 1.0),
        (Estimand::Atc, true) => ((1.0 - e) / e, -1.0),
        (Estimand::Ato, true) => (1.0 - e, -e),
        (Estimand::Ato, false) => (e, 1.0 - e),
        (_, true) => (1.0 / e, -(1.0 - e)),
        (_, false) => (1.0 / (1.0 - e), e),
    }
}

impl IpwFit {
    /// The population the weights refer to.
    #[must_use]
    pub const fn estimand(&self) -> Estimand {
        self.balance.estimand()
    }

    /// The weight of each person, to be multiplied with the case weight.
    #[must_use]
    pub fn weights(&self) -> &[f64] {
        self.balance.weights()
    }

    /// The case weight of each person, 1 when none was given.
    #[must_use]
    pub fn sample_weight(&self) -> &[f64] {
        self.balance.sample_weight()
    }

    /// Whether each person is treated.
    #[must_use]
    pub fn treatment(&self) -> &[bool] {
        self.balance.treatment()
    }

    /// The fitted propensity of each person.
    #[must_use]
    pub fn propensity(&self) -> &[f64] {
        self.propensity.propensity()
    }

    /// The coefficients of the propensity model, one per design column.
    #[must_use]
    pub fn coefficients(&self) -> Vec<f64> {
        self.propensity.coefficients()
    }

    /// The propensity model and its weights.
    #[must_use]
    pub const fn propensity_model(&self) -> &GlmPropensityWeights {
        &self.propensity
    }

    /// The specification that was fitted.
    #[must_use]
    pub const fn spec(&self) -> &Ipw {
        &self.spec
    }

    /// The rows of the table the persons are, when rows with a null were
    /// left out; `None` when every row was read.
    #[must_use]
    pub fn rows(&self) -> Option<&[usize]> {
        self.propensity.rows()
    }

    /// The summary of the weights of the treated.
    #[must_use]
    pub const fn treated(&self) -> GroupSummary {
        self.balance.treated()
    }

    /// The summary of the weights of the controls.
    #[must_use]
    pub const fn controls(&self) -> GroupSummary {
        self.balance.controls()
    }

    /// The Hájek mean outcome of each arm, their difference and their ratio,
    /// with the variance that includes the propensity model or, for
    /// [`WeightVariance::Fixed`], takes the weights as known.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for an outcome or clusters of another length than the
    /// treatment and an outcome that is not finite.
    pub fn mean_difference(
        &self,
        outcome: &[f64],
        cluster: Option<&[u32]>,
        options: &OutcomeOptions,
    ) -> Result<MeanDifference> {
        self.balance.mean_difference(outcome, cluster, options)
    }

    /// A weighted least squares regression of `outcome` on `design` with the
    /// weights `s w`, a marginal structural model, and its covariance.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for values of different lengths, a design without
    /// columns and a value that is not finite; [`Error::Aliased`] for a design
    /// column that is aliased among the persons with positive weight.
    pub fn weighted_regression(
        &self,
        outcome: &[f64],
        design: MatRef<'_, f64>,
        cluster: Option<&[u32]>,
        variance: WeightVariance,
    ) -> Result<WeightedRegression> {
        self.balance
            .weighted_regression(outcome, design, cluster, variance)
    }

    /// A generalised linear model of `outcome` on `design`, `family` Gaussian,
    /// binomial or Poisson with its canonical link, fitted with the weights `s
    /// w`, and its covariance, as `WeightIt::glm_weightit`.
    ///
    /// # Errors
    ///
    /// Those of [`IpwFit::weighted_regression`]; [`Error::Invalid`]
    /// for another family, and the errors of the fit.
    pub fn weighted_glm(
        &self,
        outcome: &[f64],
        design: MatRef<'_, f64>,
        family: Family,
        cluster: Option<&[u32]>,
        variance: WeightVariance,
    ) -> Result<WeightedRegression> {
        weighted_glm(
            self.sample_weight(),
            self.weights(),
            self.balance.nuisance(),
            outcome,
            design,
            family,
            cluster,
            variance,
            Tidy::level(self),
        )
    }
}

/// The coefficients of the propensity model.
impl Tidy for IpwFit {
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients> {
        self.propensity
            .model()
            .coefficients(level, variance)
            .map_err(|e| Error::fit(Model::Propensity, e))
    }

    fn default_variance(&self) -> VarianceKind {
        self.propensity.model().default_variance()
    }

    fn level(&self) -> Level {
        self.propensity.model().level()
    }
}

impl Fitted for IpwFit {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        self.propensity.diagnostics()
    }

    fn glance(&self) -> Glance {
        let positive = self.sample_weight().iter().filter(|&&s| s > 0.0).count();
        Glance::new(self.treatment().len(), positive)
    }

    fn to_table(&self) -> Table<'static> {
        crate::fitted::tidy_table(self)
    }
}

impl core::fmt::Display for IpwFit {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let title = format!(
            "Inverse probability of treatment weights, {}, propensity model",
            self.estimand()
        );
        crate::fitted::display(self, &title, f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kappa_is_the_derivative_of_the_log_weight() {
        let expit = |t: f64| 1.0 / (1.0 + (-t).exp());
        for estimand in [Estimand::Ate, Estimand::Att, Estimand::Atc, Estimand::Ato] {
            for treated in [true, false] {
                let (eta, h) = (-0.4, 1e-6);
                let log_w = |t: f64| treatment_weight(estimand, treated, expit(t)).0.ln();
                let numeric = (log_w(eta + h) - log_w(eta - h)) / (2.0 * h);
                let exact = treatment_weight(estimand, treated, expit(eta)).1;
                assert!((numeric - exact).abs() < 1e-8, "{estimand} {treated}");
            }
        }
    }
}
