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
    CodeOrder, Coefficients, Contrast, Diagnostics, Estimand, Estimate, Estimator, FitError,
    FitPolicy, Fitted, Glance, Level, Missing, Table, Tidy, VarianceKind, Weights,
};
use epistat_glm::Family;
use epistat_glm::engine::GlmData;
use epistat_glm::propensity::{Propensity, PropensityWeights as GlmPropensityWeights};
use epistat_inference::Influence;
use epistat_linalg::design::{Intercept, Terms};
use epistat_linalg::Mat;

use crate::balance::{
    BalanceWeights, GroupSummary, MeanDifference, OutcomeOptions, WeightVariance,
    WeightedRegression, summarise,
};
use crate::bind::{Kept, clusters, columns, design, outcome_column, required};
use crate::error::{Error, Model, Result};
use crate::shared::{check_arms, check_intercept};
use crate::stack::{Nuisance, weighted_glm};

epistat_core::spec! {
    /// Inverse probability of treatment weighting from a logistic propensity
    /// model, as `WeightIt::weightit(method = "glm")` followed by
    /// `lm_weightit(y ~ a)`: the outcome, treatment, case weights and
    /// clusters by name, the covariates of the propensity model as terms,
    /// and the population of the weights.
    ///
    /// [`fit`](Self::fit) fits the propensity model and gives the Hájek
    /// mean outcome of each arm, their difference and their ratio, with the
    /// variance that includes the propensity model. The weights are those of
    /// [`epistat_glm::propensity::Propensity`], which
    /// [`IpwFit::propensity_model`] gives; a weighted outcome model on the
    /// same weights is [`IpwFit::weighted_glm`].
    ///
    /// ```
    /// use epistat_causal::ipw::Ipw;
    /// use epistat_core::{Estimand, Table};
    ///
    /// let n = 200;
    /// let age: Vec<f64> = (0..n).map(|i| (i % 10) as f64 / 10.0).collect();
    /// let statin: Vec<bool> = (0..n).map(|i| (i * 7) % 10 < 3 + i % 4).collect();
    /// let mace: Vec<bool> = (0..n)
    ///     .map(|i| (i * 13) % 10 < 4 + usize::from(statin[i]) * 2)
    ///     .collect();
    /// let cohort = Table::builder()
    ///     .col("age", &age)
    ///     .col("statin", &statin)
    ///     .col("mace", &mace)
    ///     .build()?;
    /// let fit = Ipw::new(Estimand::Ate)
    ///     .outcome("mace")
    ///     .treatment("statin")
    ///     .terms("age")
    ///     .fit(&cohort)?;
    /// assert!(fit.difference().se.is_some());
    /// println!("{fit}");
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct Ipw {
        required {
            /// The population the weights refer to: [`Estimand::Ate`],
            /// [`Estimand::Att`], [`Estimand::Atc`] or [`Estimand::Ato`].
            /// Another estimand is refused at the fit.
            estimand / get_estimand: Estimand, r "estimand";
        }
        optional {
            /// The covariates of the propensity model.
            terms / get_terms: Terms as into = Terms::new(), r "formula";
            /// What the variance takes into account: the estimation of the
            /// propensity model by default, or the weights taken as known,
            /// `glm_weightit`'s `vcov = "HC0"`.
            variance / get_variance: WeightVariance = WeightVariance::Estimated, r "vcov";
            /// What the propensity model accepts of a fit it flags:
            /// non-convergence and separation are refused unless accepted
            /// here.
            nuisance_policy / get_nuisance_policy: FitPolicy = FitPolicy::strict(), r _;
            /// The level of every interval.
            level / get_level: Level = Level::P95, r _;
            /// What a null in a column a role or term reads does: refused by
            /// default, or with [`Missing::DropRows`] its row left out and
            /// counted in the diagnostics.
            missing / get_missing: Missing = Missing::Error, r "na.action";
            /// The order in which the cluster role numbers its labels.
            cluster_order / get_cluster_order: CodeOrder = CodeOrder::Natural, r _;
        }
        maybe {
            /// The column of the outcome: a number, or a bool or 0 and 1.
            outcome / get_outcome: String as into, r "formula";
            /// The column of the treatment, a bool or 0 and 1.
            treatment / get_treatment: String as into, r "formula";
            /// The column of the case weights and what they mean.
            weights / get_weights: Weights as into, r "s.weights";
            /// The column of the clusters, whose influences are summed
            /// before the variance is formed.
            cluster / get_cluster: String as into, r "cluster";
        }
    }
}

/// The propensity model and the outcome of [`Ipw::fit_data`].
#[derive(Debug, Clone, Copy)]
pub struct IpwInput<'a> {
    /// The propensity model's data: the treatment in 0 and 1 as the
    /// response, a design with an intercept column, and the case weights.
    pub propensity: &'a GlmData<'a>,
    /// The outcome of each person.
    pub outcome: &'a [f64],
    /// The cluster of each person, each person a cluster when `None`.
    pub cluster: Option<&'a [u32]>,
}

impl Ipw {
    /// The propensity specification of glm the weights come from, on rows
    /// already chosen.
    fn propensity(&self) -> Propensity {
        let mut spec = Propensity::new()
            .estimand(self.estimand)
            .terms(self.terms.clone())
            .policy(self.nuisance_policy)
            .missing(Missing::Error);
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

    /// The options of the outcome means.
    fn outcome_options(&self) -> OutcomeOptions {
        OutcomeOptions {
            variance: self.variance,
            level: self.level,
        }
    }

    /// Fits the propensity model to `data`, the treatment and case weights
    /// read from the columns the specification names and the design built
    /// from its terms with an intercept, weights the persons, and gives the
    /// Hájek mean of the outcome in each arm with their contrast.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] with the weighted fit and glm's refusal for a
    /// propensity model the nuisance policy refuses, a model that did not
    /// converge or whose fitted probabilities are numerically 0 or 1.
    /// [`FitError::Failed`] with [`Error::Input`] for a role not set, a
    /// column missing or of a kind its role cannot read and a null unless
    /// [`Missing::DropRows`] is set; [`Error::Invalid`] for an estimand
    /// other than the ATE, ATT, ATC and ATO and an arm without persons of
    /// positive weight, [`Error::Fit`] with the other errors of
    /// [`Propensity::fit`](epistat_glm::propensity::Propensity::fit), and
    /// [`Error::Aliased`] for a propensity model that has an aliased column.
    pub fn fit(&self, data: &Table<'_>) -> core::result::Result<IpwFit, FitError<IpwFit, Error>> {
        self.fit_counted(data, None)
    }

    fn fit_counted(
        &self,
        data: &Table<'_>,
        counts: Option<&[u32]>,
    ) -> core::result::Result<IpwFit, FitError<IpwFit, Error>> {
        self.check()?;
        let outcome = required("outcome", self.outcome.as_deref())?;
        let read = columns(
            &[
                Some(outcome),
                self.treatment.as_deref(),
                self.cluster.as_deref(),
            ],
            self.weights.as_ref(),
            &[&self.terms],
        );
        let kept = Kept::of(data, &read, self.missing, counts)?;
        let table = kept.table(data);
        let y = outcome_column(table, outcome)?;
        let cluster = clusters(table, self.cluster.as_deref(), self.cluster_order)?;
        let cluster = cluster.as_ref().map(|c| c.codes().values());
        let propensity = match kept.counts(counts) {
            Some(counts) => self.propensity().fit_resampled(table, counts),
            None => self.propensity().fit(table),
        };
        let finish = |mut fit: IpwFit| {
            fit.diagnostics = kept.record(fit.diagnostics);
            fit.rows = kept.rows().map(<[usize]>::to_vec);
            fit
        };
        match self.weigh_propensity(propensity, y.values(), cluster) {
            Ok(fit) => Ok(finish(fit)),
            Err(FitError::Refused(refused)) => {
                let (fit, refusal) = refused.into_parts();
                Err(FitError::refused(finish(fit), refusal))
            }
            Err(failed) => Err(failed),
        }
    }

    /// The weights from a propensity model fitted to `input.propensity`,
    /// whose response is the treatment in 0 and 1 and whose design has an
    /// intercept column, and the Hájek means of `input.outcome`: the engine
    /// of [`fit`](Self::fit). The specification's roles and terms are not
    /// read.
    ///
    /// # Errors
    ///
    /// As [`fit`](Self::fit), and [`Error::Invalid`] for a design without an
    /// intercept.
    pub fn fit_data(
        &self,
        input: &IpwInput<'_>,
    ) -> core::result::Result<IpwFit, FitError<IpwFit, Error>> {
        self.check()?;
        check_intercept("design", input.propensity.x())?;
        self.weigh_propensity(
            self.propensity().fit_data(input.propensity),
            input.outcome,
            input.cluster,
        )
    }

    /// The weights and the outcome means of a propensity fit. A fit the
    /// nuisance policy refused is weighed as well and comes back inside
    /// [`FitError::Refused`] with glm's refusal, so the caller can inspect
    /// it; when it cannot be weighed, the refusal is the error of the
    /// propensity model.
    fn weigh_propensity(
        &self,
        propensity: core::result::Result<
            GlmPropensityWeights,
            FitError<GlmPropensityWeights, epistat_glm::Error>,
        >,
        outcome: &[f64],
        cluster: Option<&[u32]>,
    ) -> core::result::Result<IpwFit, FitError<IpwFit, Error>> {
        match propensity {
            Ok(weights) => Ok(self.weigh(weights, outcome, cluster)?),
            Err(FitError::Refused(refused)) => {
                let (weights, refusal) = refused.into_parts();
                match self.weigh(weights, outcome, cluster) {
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
    /// need, and the outcome means under them.
    fn weigh(
        &self,
        fit: GlmPropensityWeights,
        outcome: &[f64],
        cluster: Option<&[u32]>,
    ) -> Result<IpwFit> {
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
        let means = balance.mean_difference_with(outcome, cluster, &self.outcome_options())?;
        Ok(IpwFit {
            diagnostics: fit.diagnostics().clone(),
            balance,
            means,
            propensity: fit,
            cluster: cluster.map(<[u32]>::to_vec),
            rows: None,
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
        self.fit_counted(data, Some(counts))
    }
}

/// Inverse probability of treatment weights, the outcome means under them,
/// and what the variance of other estimates on the weights needs.
#[derive(Debug, Clone)]
pub struct IpwFit {
    balance: BalanceWeights,
    means: MeanDifference,
    propensity: GlmPropensityWeights,
    cluster: Option<Vec<u32>>,
    diagnostics: Diagnostics,
    rows: Option<Vec<usize>>,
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

    /// The Hájek mean outcome of the treated (`mean1`) and of the controls
    /// (`mean0`) under the weights, their difference, which estimates the
    /// effect in the population of the estimand, and their ratio with the
    /// delta-method standard error, its interval on its own scale and the
    /// p-value of a ratio of 1; `None` when `mean0` is 0.
    #[must_use]
    pub const fn contrast(&self) -> &Contrast {
        self.means.contrast()
    }

    /// The treated mean minus the control mean: a risk difference for a
    /// binary outcome.
    #[must_use]
    pub const fn difference(&self) -> &Estimate {
        self.means.difference()
    }

    /// The influence functions of `mean1` (column 0) and `mean0` (column 1),
    /// per person on the per-unit scale, with the rule of the standard
    /// errors: `NoSmallSample` without clusters, `SmallSample` with them.
    #[must_use]
    pub const fn influence(&self) -> &Influence {
        &self.means.influence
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
        self.rows.as_deref()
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

    /// A generalised linear model of the specification's outcome on `terms`,
    /// a marginal structural model such as `y ~ a`, fitted with the weights
    /// `s w` on `data`, the table the weights were fitted from, as
    /// `WeightIt::glm_weightit`. The family is Gaussian, binomial or Poisson
    /// with its canonical link, an intercept is added, and the variance and
    /// clusters are the specification's. The rows the fit left out are left
    /// out here too.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a table of another number of rows than the fit
    /// read, a column missing or of a kind its role cannot read and a value
    /// that is not finite; [`Error::Linalg`] for a design that cannot be
    /// built; [`Error::Aliased`] for a design column that is aliased among
    /// the persons with positive weight; [`Error::Invalid`] for another
    /// family; and the errors of the fit.
    pub fn weighted_glm(
        &self,
        data: &Table<'_>,
        terms: impl Into<Terms>,
        family: Family,
    ) -> Result<WeightedRegression> {
        let selected;
        let table = match self.rows() {
            Some(rows) => {
                selected = data.select(rows)?;
                &selected
            }
            None => data,
        };
        epistat_core::check::same_length("table", self.weights().len(), table.n_rows())?;
        let outcome = outcome_column(table, required("outcome", self.spec.outcome.as_deref())?)?;
        let x = design(table, &terms.into(), Intercept::Included, Model::Outcome)?;
        let fit = weighted_glm(
            self.sample_weight(),
            self.weights(),
            self.balance.nuisance(),
            outcome.values(),
            x.x(),
            family,
            self.cluster.as_deref(),
            self.spec.variance,
            self.spec.level,
        )?;
        Ok(fit.with_coding(x.coding().clone()))
    }
}

/// The table of the two means `mean1` and `mean0` on the outcome's scale,
/// with the influence-function covariance of [`IpwFit::influence`], the
/// only one the estimator has ([`VarianceKind::Robust`]).
impl Tidy for IpwFit {
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients> {
        self.means.coefficients(level, variance)
    }

    fn default_variance(&self) -> VarianceKind {
        VarianceKind::Robust
    }

    fn level(&self) -> Level {
        self.spec.level
    }
}

impl Fitted for IpwFit {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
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
            "Inverse probability of treatment weighting, {}, {} variance",
            self.estimand(),
            match self.spec.variance {
                WeightVariance::Estimated => "M-estimation",
                WeightVariance::Fixed => "weights taken as known",
            }
        );
        crate::fitted::display_contrast(f, &title, self.contrast(), &self.diagnostics)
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
