//! Augmented inverse probability weighting for binary and continuous outcomes.
//!
//! # Algorithm
//!
//! With treatment $A$, outcome $Y$, the outcome regressions
//! $\mu_a(x) = \mathbb{E}[Y \mid A = a, X = x]$ and the propensity score
//! $e(x) = \Pr(A = 1 \mid X = x)$, the augmented estimator of the mean outcome
//! under treatment $a$ in the population of the estimand is a ratio of
//! weighted sums,
//!
//! $$
//! \hat\theta_a = \frac{\sum_i w_i U_{ai}}{\sum_i w_i D_i},
//! $$
//!
//! with case weights $w_i$ and
//!
//! | Estimand | $D_i$ | $U_{1i}$ | $U_{0i}$ |
//! | --- | --- | --- | --- |
//! | ATE | $1$ | $\mu_1 + A (Y - \mu_1) / e$ | $\mu_0 + (1 - A)(Y - \mu_0) / (1 - e)$ |
//! | ATT | $A$ | $A Y$ | $A \mu_0 + (1 - A) \frac{e}{1 - e} (Y - \mu_0)$ |
//! | ATC | $1 - A$ | $(1 - A) \mu_1 + A \frac{1 - e}{e} (Y - \mu_1)$ | $(1 - A) Y$ |
//!
//! The ATE row is the estimator of Robins, Rotnitzky and Zhao (1994) and Bang
//! and Robins (2005),
//! $\hat\theta_a = n^{-1} \sum_i [\mu_a + \mathbf{1}(A_i = a)(Y_i - \mu_a) / \pi_a]$.
//! The difference of the ATT means is
//! $[A (Y - \mu_0) - (1 - A) \frac{e}{1 - e} (Y - \mu_0)] / \Pr(A = 1)$, the
//! estimator of Hahn (1998). The estimator is consistent if either the outcome
//! model or the propensity model is right, and efficient if both are.
//!
//! The influence function of a ratio $\sum w U / \sum w D$ is
//! $n w_i (U_i - \hat\theta D_i) / \sum_j w_j D_j$ per person, which for the
//! ATE is the efficient influence function $\psi_i - \tau$, and for the ATT
//! and ATC contains the term $-\tau A / \Pr(A = 1)$ that comes from estimating
//! the size of the population. The influence of the difference is the
//! difference of the influences, and of the ratio
//! $r = \hat\theta_1 / \hat\theta_0$ it is
//! $(\mathrm{IF}_ 1 - r \thinspace \mathrm{IF}_ 0) / \hat\theta_0$.
//!
//! # Variance
//!
//! [`AipwFit::influence`] holds the influence functions of the two means on the
//! per-unit scale, each person a unit coded by its row number. Every variance
//! is `Influence::variance` of them, with the influences of a cluster summed
//! first and centred, every person its own cluster when there are none. The
//! rule follows the R references. Without clusters it is
//! `ClusterRule::NoSmallSample`, the variance of a mean
//! $\sum_i \mathrm{IF}_ i^2 / n^2$ with the $n$ divisor, as
//! `riskRegression::ate` reports it (the standard error
//! $\sqrt{\sum_i \mathrm{iid}_ i^2}$ of its influence functions on the dfbeta
//! scale). With clusters it is `ClusterRule::SmallSample`, the factor
//! $G / (G - 1)$ for $G$ clusters, as `sandwich::vcovCL` and `WeightIt` apply
//! it. Fewer than two clusters leave the standard errors `None`.
//!
//! [`Variance::Efficient`], from [`Aipw::fit_predictions`], is the variance of the efficient
//! estimator when both models are right, and the right one for predictions
//! that come from cross-fitting. It takes the predictions as fixed, so with
//! models that were fitted to the same data it is not valid when only one
//! model is right.
//!
//! [`Variance::Stacked`], from [`Aipw::fit`] and [`Aipw::fit_data`]: the estimating equations of the
//! three fitted models (outcome among the treated, outcome among the controls,
//! propensity) are stacked with the equation of the estimator. With parameters
//! $\beta$ solving $\sum_i s_i(\beta) = 0$, and
//! $G = -\sum_i \partial s_i / \partial \beta$, the influence of a row gains
//!
//! $$
//! \Bigl(\frac{\sum_j w_j \thinspace \partial U_j / \partial \beta}{\sum_j w_j D_j}\Bigr)^\top G^{-1} s_i
//! $$
//!
//! for each model, and the variance is that of the sum. $G^{-1} s_i$ is taken
//! with the working weights of the model's last iteration, as
//! `sandwich::estfun` and `bread` take it. For the canonical links used here
//! the derivative of the score is the same observed and expected, so the
//! stacked variance is exact. It is valid when only one of the two models is
//! right (`known.nuisance = FALSE` of `riskRegression::ate`).
//!
//! # Edge cases
//!
//! A propensity of exactly 0 or 1, or outside the open interval, is an error. The
//! propensity may be truncated at limits of the caller's with
//! [`PropensityRule::Truncate`], which changes the estimand and is off by default;
//! [`AipwFit::n_truncated`] counts the rows it moved, and the derivative of a
//! truncated propensity with respect to the propensity model is taken as 0. A
//! truncated propensity is no longer the probability of treatment, so the
//! estimator is consistent only when the outcome model is right, and the
//! standard error, which takes the truncated propensity as the truth, does not
//! include the bias it brings otherwise: intervals then cover less than their
//! level, the more so the more persons sit at the bounds.
//! [`engine::propensity_overlap`](crate::engine::propensity_overlap) counts the persons beyond given
//! bounds.
//!
//! [`PropensityRule::Trim`] removes the persons whose propensity is outside
//! bounds instead (Crump, Hotz, Imbens and Mitnik 2009), as `PSweight` with
//! `delta` does: the estimate keeps its double robustness and refers to the
//! population of the persons kept, those whose covariates give a propensity in
//! `[lower, upper]`, with the estimand (everyone, the treated or the controls)
//! taken among them. [`AipwFit::trimmed`] holds the bounds and the persons kept.
//! [`Aipw::fit`] selects them by the propensity model fitted to everyone and
//! then fits all three models to the persons kept, as `PSweight` refits its
//! propensity model; [`Aipw::fit_predictions`] selects them by the propensities given. The
//! standard errors take the persons kept as given. `PSweight` keeps a
//! propensity strictly inside $(\delta, 1 - \delta)$, which differs from the
//! bounds here only for a propensity exactly at a bound. All
//! persons in one arm, a target group of weight 0, and a fitted model with
//! an aliased column or a propensity model with fitted probabilities
//! numerically 0 or 1 are errors. A nuisance model that does not converge,
//! or whose classes the covariates separate, is refused unless
//! [`Aipw::nuisance_policy`] accepts it, and the result then records the
//! acceptance in its diagnostics. The estimate may lie outside the range of the
//! outcome, a known property of the estimator. The ratio is `None` when the
//! mean of the controls is 0.
//!
//! # References
//!
//! 1. Robins JM, Rotnitzky A, Zhao LP. Estimation of regression coefficients when
//!    some regressors are not always observed. J Am Stat Assoc.
//!    1994;89(427):846-66.
//! 2. Bang H, Robins JM. Doubly robust estimation in missing data and causal
//!    inference models. Biometrics. 2005;61(4):962-73.
//! 3. Hahn J. On the role of the propensity score in efficient semiparametric
//!    estimation of average treatment effects. Econometrica. 1998;66(2):315-31.
//! 4. Ozenne BMH, Scheike TH, Staerk L, Gerds TA. On the estimation of average
//!    treatment effects with right-censored time to event outcome and competing
//!    risks. Biom J. 2020;62(3):751-63.
//! 5. Crump RK, Hotz VJ, Imbens GW, Mitnik OA. Dealing with limited overlap in
//!    estimation of average treatment effects. Biometrika. 2009;96(1):187-99.

use epistat_core::{
    Acceptances, CaseWeights, CodeOrder, Coefficients, Contrast, Covariance, Diagnostics, Estimand,
    Estimate, Estimator, FitError, FitPolicy, Fitted, Glance, Level, Missing, Table, Tidy,
    VarianceKind, Weights,
};
use epistat_glm::engine::GlmData;
use epistat_glm::{Family, Glm, GlmFit, Link};
use epistat_inference::{Clusters, Influence};
use epistat_linalg::design::Terms;
use epistat_linalg::{Mat, MatRef};
use epistat_stats::weighted::ProbabilityBounds;

use crate::bind::Roles;
use crate::choices::{PredictionRange, PropensityRule};
use crate::error::{Error, Model, Result, domain_at, empty};
use crate::shared::{
    binary_predictions, case_weights, check_arms, check_design, check_estimand, check_finite,
    check_intercept, check_len, check_separation, clusters, compensated, contrast_and_covariance,
    fit_glm, glm_data, influence, means_table, row_keys, rule,
};
use crate::stack::{Correction, corrected_influence, fit_influence};

/// Which variance an estimate carries.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Variance {
    /// The variance of the efficient influence function, with the predictions
    /// taken as given.
    #[default]
    Efficient,
    /// The variance that accounts for the estimation of the fitted models.
    Stacked,
}

epistat_core::spec! {
    /// Augmented inverse probability weighting, as
    /// `riskRegression::ate(estimator = "AIPTW")`: the outcome, treatment,
    /// case weights and clusters by name, the terms of the outcome and
    /// propensity models, and the population of the estimate.
    ///
    /// [`fit`](Self::fit) fits the outcome model in each arm and a logistic
    /// propensity model, each with an intercept, and gives the variance
    /// that accounts for their estimation ([`Variance::Stacked`]).
    /// [`fit_predictions`](Self::fit_predictions) takes the predictions of
    /// models fitted elsewhere, such as cross-fitted learners, and gives the
    /// variance of the efficient influence function
    /// ([`Variance::Efficient`]). A nuisance model that did not converge or
    /// whose fitted probabilities are separated is refused unless
    /// [`nuisance_policy`](Self::nuisance_policy) accepts it.
    ///
    /// ```
    /// use epistat_causal::aipw::Aipw;
    /// use epistat_causal::{Estimand, Family};
    /// use epistat_core::Table;
    /// use epistat_linalg::design::Terms;
    ///
    /// let n = 200;
    /// let age: Vec<f64> = (0..n).map(|i| (i % 10) as f64 / 10.0).collect();
    /// let treated: Vec<bool> = (0..n).map(|i| (i * 7) % 10 < 3 + i % 4).collect();
    /// let event: Vec<bool> = (0..n)
    ///     .map(|i| (i * 13) % 10 < 4 + usize::from(treated[i]) * 2)
    ///     .collect();
    /// let cohort = Table::builder()
    ///     .col("age", &age)
    ///     .col("statin", &treated)
    ///     .col("mace", &event)
    ///     .build()?;
    /// let x = Terms::new().numeric("age");
    /// let fit = Aipw::new(Estimand::Ate, Family::Binomial)
    ///     .outcome("mace")
    ///     .treatment("statin")
    ///     .terms(x)
    ///     .fit(&cohort)?;
    /// let risk_difference = fit.difference();
    /// assert!(risk_difference.se.is_some());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct Aipw {
        required {
            /// The population the effect refers to: everyone, the treated or
            /// the controls. Another estimand is refused at the fit.
            estimand / get_estimand: Estimand, r "estimand";
            /// The family of the outcome model, with its canonical link:
            /// Gaussian, binomial or Poisson.
            family / get_family: Family, r "family";
        }
        optional {
            /// The covariates of both models, the outcome model fitted in
            /// each arm and the logistic propensity model, unless
            /// [`outcome_terms`](Self::outcome_terms) or
            /// [`propensity_terms`](Self::propensity_terms) sets a model's
            /// own.
            terms / get_terms: Terms as into = Terms::new(), r "formula";
            /// What is done with propensities near 0 or 1: nothing by
            /// default, or truncation or trimming at bounds.
            propensity_rule / get_propensity_rule: PropensityRule = PropensityRule::None, r _;
            /// What is done with a given prediction of a binary outcome
            /// outside `[0, 1]`: refused by default.
            predictions / get_predictions: PredictionRange = PredictionRange::Error, r _;
            /// What the outcome and propensity models accept of a fit they
            /// flag: non-convergence and separation are refused unless
            /// accepted here.
            nuisance_policy / get_nuisance_policy: FitPolicy = FitPolicy::strict(), r _;
            /// The level of every interval.
            level / get_level: Level = Level::P95, r "conf.level";
            /// What a null in a column a role or term reads does: refused by
            /// default, or with [`Missing::DropRows`] its row left out and
            /// counted in the diagnostics.
            missing / get_missing: Missing = Missing::Error, r "na.action";
            /// The order in which the cluster role numbers its labels.
            cluster_order / get_cluster_order: CodeOrder = CodeOrder::Natural, r _;
        }
        maybe {
            /// The column of the outcome: a number, or a bool or 0 and 1.
            outcome / get_outcome: String as into, r "event";
            /// The column of the treatment: a bool, or 0 and 1.
            treatment / get_treatment: String as into, r "treatment";
            /// The column of the case weights and what they mean; frequency
            /// weights are refused.
            weights / get_weights: Weights as into, r "weights";
            /// The column of the clusters, whose influences are summed
            /// before the variance is formed.
            cluster / get_cluster: String as into, r "cluster";
            /// The covariates of the outcome model alone, in place of
            /// [`terms`](Self::terms).
            outcome_terms / get_outcome_terms: Terms as into, r "event";
            /// The covariates of the propensity model alone, in place of
            /// [`terms`](Self::terms).
            propensity_terms / get_propensity_terms: Terms as into, r "treatment";
        }
    }
}

/// The predictions of the models and the data of
/// [`Aipw::fit_predictions`].
#[derive(Debug, Clone, Copy)]
pub struct AipwInput<'a> {
    /// The outcome, 0 or 1 or continuous.
    pub outcome: &'a [f64],
    /// Whether each person is treated.
    pub treatment: &'a [bool],
    /// The predictions of the outcome model in each arm.
    pub predictions: ArmPredictions<'a>,
    /// `P(A = 1 | X)` of each person.
    pub propensity: &'a [f64],
    /// Case weights, 1 for each person when `None`; a person of weight 0
    /// leaves the estimate.
    pub weight: Option<CaseWeights<'a>>,
    /// The cluster of each person, each person a cluster when `None`.
    pub cluster: Option<&'a [u32]>,
}

/// The predictions of an outcome model for every person with the treatment
/// set to each arm.
#[derive(Debug, Clone, Copy)]
pub struct ArmPredictions<'a> {
    /// $\mathbb{E}[Y \mid A = 1, X]$ of each person.
    pub treated: &'a [f64],
    /// $\mathbb{E}[Y \mid A = 0, X]$ of each person.
    pub control: &'a [f64],
}

/// The settings of the estimator a specification gives.
#[derive(Debug, Clone, Copy)]
struct Settings {
    estimand: Estimand,
    level: Level,
    truncation: Option<ProbabilityBounds>,
    trim: Option<ProbabilityBounds>,
    clamp_predictions: bool,
    policy: FitPolicy,
}

impl Aipw {
    /// The settings of the specification, with its estimand and bounds
    /// checked.
    fn settings(&self) -> Result<Settings> {
        check_estimand(self.estimand)?;
        Ok(Settings {
            estimand: self.estimand,
            level: self.level,
            truncation: crate::choices::truncation(self.propensity_rule)?,
            trim: crate::choices::trimming(self.propensity_rule)?,
            clamp_predictions: self.predictions.clamps(),
            policy: self.nuisance_policy,
        })
    }

    /// The diagnostics of a fit under the specification: the acceptances of
    /// its nuisance policy.
    fn diagnostics(&self) -> Diagnostics {
        Diagnostics::new(Acceptances::none().with_policy(self.nuisance_policy))
    }

    /// Fits the outcome model in each arm and the logistic propensity model
    /// to `data`, the roles read from the columns the specification names
    /// and each design built from its terms with an intercept, and gives the
    /// estimate with the variance that accounts for the models.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with [`Error::Input`] for a role not set, a
    /// column missing or of a kind its role cannot read and a null unless
    /// [`Missing::DropRows`] is set; [`Error::Linalg`] for a design that
    /// cannot be built; [`Error::Unsupported`] for frequency weights; and
    /// the errors of [`fit_data`](Self::fit_data).
    pub fn fit(&self, data: &Table<'_>) -> core::result::Result<AipwFit, FitError<AipwFit, Error>> {
        self.fit_counted(data, None)
    }

    fn fit_counted(
        &self,
        data: &Table<'_>,
        counts: Option<&[u32]>,
    ) -> core::result::Result<AipwFit, FitError<AipwFit, Error>> {
        let roles = Roles {
            outcome: self.outcome.as_deref(),
            treatment: self.treatment.as_deref(),
            weights: self.weights.as_ref(),
            cluster: self.cluster.as_deref(),
            cluster_order: self.cluster_order,
            terms: vec![
                (
                    self.outcome_terms.as_ref().unwrap_or(&self.terms),
                    Model::Outcome,
                ),
                (
                    self.propensity_terms.as_ref().unwrap_or(&self.terms),
                    Model::Propensity,
                ),
            ],
            missing: self.missing,
        };
        let kept = roles.kept(data, counts)?;
        let bound = roles.bind(kept.table(data), kept.counts(counts))?;
        let input = GlmInput {
            outcome: bound.outcome.values(),
            treatment: bound.treatment.values(),
            outcome_design: bound.designs[0].x(),
            propensity_design: bound.designs[1].x(),
            weight: bound.case_weights()?,
            cluster: bound.cluster(),
        };
        let mut fit = self.fit_data(&input)?;
        fit.diagnostics = kept.record(fit.diagnostics);
        fit.rows = kept.rows().map(<[usize]>::to_vec);
        Ok(fit)
    }

    /// The estimate with generalised linear models fitted to `input`, the
    /// engine of [`fit`](Self::fit) for a caller that has built the designs
    /// and read the roles itself. The specification's roles and terms are
    /// not read.
    ///
    /// The outcome model is fitted to each arm separately, the family with
    /// its canonical link. The propensity model is a logistic regression of
    /// the treatment on `propensity_design`. Case weights enter every fit
    /// and the estimator.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with the errors of
    /// [`fit_predictions`](Self::fit_predictions); [`Error::Input`] for a
    /// design with another number of rows than the data, without columns or
    /// with a value that is not finite; [`Error::Invalid`] for an outcome
    /// family other than the three above and a design without a constant
    /// (intercept) column; [`Error::Aliased`] for a model that has an
    /// aliased column, [`Error::Fit`] for a response outside the support of
    /// the family and a model the nuisance policy refuses, and
    /// [`Error::Separation`] for a propensity model whose fitted
    /// probabilities are numerically 0 or 1. With trimming, the row of a
    /// separation error is that of the whole input.
    pub fn fit_data(
        &self,
        input: &GlmInput<'_>,
    ) -> core::result::Result<AipwFit, FitError<AipwFit, Error>> {
        let mut fit = aipw_glm(input, self.family, &self.settings()?)?;
        fit.diagnostics = self.diagnostics();
        fit.spec = self.clone();
        Ok(fit)
    }

    /// The augmented estimator on the predictions of the outcome and
    /// propensity models in `input`, with the variance of the efficient
    /// influence function. The specification's roles, terms, family and
    /// nuisance policy are not read.
    ///
    /// For a binary outcome, every outcome 0 or 1, the predictions are
    /// probabilities and one outside `[0, 1]`, such as a log odds or a
    /// percent, is refused, unless [`predictions`](Self::predictions) moves
    /// it to the nearer bound.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with [`Error::Input`] for inputs of different
    /// lengths, no persons, a value that is not finite, a propensity outside
    /// `(0, 1)` and, for a binary outcome, a prediction outside `[0, 1]`
    /// unless it is clamped; [`Error::Invalid`] for bounds that are not `0 <
    /// lower < upper < 1`, a group without persons of positive weight, among
    /// those kept when trimming, and a target population of weight 0.
    pub fn fit_predictions(
        &self,
        input: &AipwInput<'_>,
    ) -> core::result::Result<AipwFit, FitError<AipwFit, Error>> {
        let mut fit = aipw(input, &self.settings()?)?;
        fit.diagnostics = Diagnostics::new(Acceptances::none());
        fit.spec = self.clone();
        Ok(fit)
    }
}

impl Estimator for Aipw {
    type Fit = AipwFit;
    type Error = Error;

    fn fit(&self, data: &Table<'_>) -> core::result::Result<AipwFit, FitError<AipwFit, Error>> {
        Self::fit(self, data)
    }

    /// The fit with the resample counts multiplying the case weights.
    fn fit_resampled(
        &self,
        data: &Table<'_>,
        counts: &[u32],
    ) -> core::result::Result<AipwFit, FitError<AipwFit, Error>> {
        self.fit_counted(data, Some(counts))
    }
}

/// The result of an augmented estimator.
#[derive(Debug, Clone)]
pub struct AipwFit {
    estimand: Estimand,
    contrast: Contrast,
    influence: Influence,
    variance: Variance,
    n_truncated: usize,
    min_propensity: f64,
    max_propensity: f64,
    n_clamped: usize,
    trimmed: Option<Trimmed>,
    /// The persons, and those of them with a positive weight.
    n: (usize, usize),
    covariance: Covariance,
    level: Level,
    diagnostics: Diagnostics,
    spec: Aipw,
    rows: Option<Vec<usize>>,
}

impl AipwFit {
    /// The population of the estimate.
    #[must_use]
    pub const fn estimand(&self) -> Estimand {
        self.estimand
    }

    /// The mean outcome had everyone been treated (`mean1`), had no one been
    /// treated (`mean0`), their difference and their ratio, the ratio with
    /// the delta-method standard error, its interval on the scale of the
    /// ratio and the p-value of a ratio of 1; `None` when `mean0` is 0.
    #[must_use]
    pub const fn contrast(&self) -> &Contrast {
        &self.contrast
    }

    /// The treated mean minus the control mean: a risk difference for a
    /// binary outcome.
    #[must_use]
    pub const fn difference(&self) -> &Estimate {
        &self.contrast.difference
    }

    /// The influence functions of `mean1` (column 0) and `mean0` (column 1),
    /// per person on the per-unit scale, keyed by row, with the rule of the
    /// standard errors: `NoSmallSample` without clusters, `SmallSample` with
    /// them. Their `variance` with the clusters (or none) reproduces the
    /// standard errors. With trimming the rows are those of the persons
    /// kept, numbered as in the input.
    #[must_use]
    pub const fn influence(&self) -> &Influence {
        &self.influence
    }

    /// The variance of the estimates.
    #[must_use]
    pub const fn variance(&self) -> Variance {
        self.variance
    }

    /// The number of persons whose propensity was truncated.
    #[must_use]
    pub const fn n_truncated(&self) -> usize {
        self.n_truncated
    }

    /// The smallest and largest propensity used, after truncation.
    #[must_use]
    pub const fn propensity_range(&self) -> (f64, f64) {
        (self.min_propensity, self.max_propensity)
    }

    /// The given predictions of a binary outcome moved into `[0, 1]` under
    /// [`PredictionRange::Clamp`], 0 otherwise.
    #[must_use]
    pub const fn n_clamped(&self) -> usize {
        self.n_clamped
    }

    /// The persons kept under [`PropensityRule::Trim`], whose population
    /// the estimate refers to; `None` without trimming.
    #[must_use]
    pub const fn trimmed(&self) -> Option<&Trimmed> {
        self.trimmed.as_ref()
    }

    /// The specification that was fitted.
    #[must_use]
    pub const fn spec(&self) -> &Aipw {
        &self.spec
    }

    /// The rows of the table the persons are, when rows with a null were
    /// left out; `None` when every row was read.
    #[must_use]
    pub fn rows(&self) -> Option<&[usize]> {
        self.rows.as_deref()
    }
}

/// The cohort after trimming by the propensity.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct Trimmed {
    bounds: ProbabilityBounds,
    kept: Vec<bool>,
    n_removed: usize,
}

impl Trimmed {
    /// The bounds: a person is kept when $\text{lower} \le e \le \text{upper}$.
    #[must_use]
    pub const fn bounds(&self) -> &ProbabilityBounds {
        &self.bounds
    }

    /// Whether each person was kept, by row.
    #[must_use]
    pub fn kept(&self) -> &[bool] {
        &self.kept
    }

    /// The number of persons removed.
    #[must_use]
    pub const fn n_removed(&self) -> usize {
        self.n_removed
    }
}

impl Trimmed {
    fn new(bounds: ProbabilityBounds, kept: Vec<bool>) -> Self {
        let n_removed = kept.iter().filter(|&&k| !k).count();
        Self {
            bounds,
            kept,
            n_removed,
        }
    }

    /// The rows of the persons kept.
    fn rows(&self) -> Vec<usize> {
        (0..self.kept.len()).filter(|&i| self.kept[i]).collect()
    }
}

/// The table of the two means `mean1` and `mean0` on the outcome's scale,
/// with the influence-function covariance of [`AipwFit::influence`], the
/// only one the estimator has ([`VarianceKind::Robust`]).
impl Tidy for AipwFit {
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients> {
        let theta = [self.contrast.mean1.estimate, self.contrast.mean0.estimate];
        means_table(theta, &self.covariance, level, variance)
    }

    fn default_variance(&self) -> VarianceKind {
        VarianceKind::Robust
    }

    fn level(&self) -> Level {
        self.level
    }
}

impl Fitted for AipwFit {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        Glance::new(self.n.0, self.n.1)
    }

    fn to_table(&self) -> Table<'static> {
        crate::fitted::tidy_table(self)
    }
}

impl core::fmt::Display for AipwFit {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let title = format!(
            "Augmented inverse probability weighting, {}, {} variance{}",
            self.estimand,
            match self.variance {
                Variance::Efficient => "efficient influence function",
                Variance::Stacked => "stacked estimating equation",
            },
            self.trimmed.as_ref().map_or_else(String::new, |t| format!(
                ", {} persons trimmed",
                t.n_removed
            )),
        );
        crate::fitted::display_contrast(f, &title, &self.contrast, &self.diagnostics)
    }
}

/// What the estimators share: the terms of the ratios, and the influences of the
/// means with the models taken as fixed.
struct Core {
    omega: Vec<f64>,
    /// The propensity used, after truncation.
    e: Vec<f64>,
    clipped: Vec<bool>,
    /// The sum of the weights of the target, $\sum w D$.
    size: f64,
    theta: [f64; 2],
    /// The influences of the means 1 and 0, on the dfbeta scale.
    influence: [Vec<f64>; 2],
}

fn core(input: &AipwInput<'_>, opts: &Settings) -> Result<Core> {
    let n = input.treatment.len();
    if n == 0 {
        return Err(empty("treatment"));
    }
    check_estimand(opts.estimand)?;
    check_len("outcome", input.outcome.len(), n)?;
    check_len("mu1", input.predictions.treated.len(), n)?;
    check_len("mu0", input.predictions.control.len(), n)?;
    check_len("propensity", input.propensity.len(), n)?;
    if let Some(c) = input.cluster {
        check_len("cluster", c.len(), n)?;
    }
    check_bounds("truncation", opts.truncation)?;
    check_finite("outcome", input.outcome)?;
    check_finite("mu1", input.predictions.treated)?;
    check_finite("mu0", input.predictions.control)?;
    let omega = case_weights("weight", input.weight, n)?;
    let mut e = Vec::with_capacity(n);
    let mut clipped = Vec::with_capacity(n);
    for (i, &p) in input.propensity.iter().enumerate() {
        if !p.is_finite() {
            check_finite("propensity", input.propensity)?;
        }
        if !(p > 0.0 && p < 1.0) {
            return Err(domain_at("propensity", p, "(0, 1)", i));
        }
        let q = opts.truncation.map_or(p, |bounds| bounds.apply(p));
        clipped.push(q.to_bits() != p.to_bits());
        e.push(q);
    }
    check_arms(&omega, input.treatment)?;
    let (mut u1, mut u0, mut d) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        let a = f64::from(u8::from(input.treatment[i]));
        let (y, m1, m0, p) = (
            input.outcome[i],
            input.predictions.treated[i],
            input.predictions.control[i],
            e[i],
        );
        let ate1 = m1 + a * (y - m1) / p;
        let ate0 = m0 + (1.0 - a) * (y - m0) / (1.0 - p);
        match opts.estimand {
            Estimand::Att => {
                (u1[i], u0[i], d[i]) = (a * y, a * m0 + (1.0 - a) * p / (1.0 - p) * (y - m0), a);
            }
            Estimand::Atc => {
                (u1[i], u0[i], d[i]) = (
                    (1.0 - a) * m1 + a * (1.0 - p) / p * (y - m1),
                    (1.0 - a) * y,
                    1.0 - a,
                );
            }
            _ => {
                (u1[i], u0[i], d[i]) = (ate1, ate0, 1.0);
            }
        }
    }
    let size = compensated((0..n).map(|i| omega[i] * d[i]));
    if size <= 0.0 {
        return Err(Error::invalid(
            "weight",
            "the target population has weight 0",
        ));
    }
    let theta = [
        compensated((0..n).map(|i| omega[i] * u1[i])) / size,
        compensated((0..n).map(|i| omega[i] * u0[i])) / size,
    ];
    let influence = [
        (0..n)
            .map(|i| omega[i] * (u1[i] - theta[0] * d[i]) / size)
            .collect(),
        (0..n)
            .map(|i| omega[i] * (u0[i] - theta[1] * d[i]) / size)
            .collect(),
    ];
    Ok(Core {
        omega,
        e,
        clipped,
        size,
        theta,
        influence,
    })
}

/// Bounds with $0 \lt \text{lower} \lt \text{upper} \lt 1$, or none.
fn check_bounds(what: &'static str, bounds: Option<ProbabilityBounds>) -> Result<()> {
    match bounds {
        Some(b) if !(0.0 < b.lower() && b.lower() < b.upper() && b.upper() < 1.0) => Err(
            Error::invalid(what, "the limits must have 0 < lower < upper < 1"),
        ),
        _ => Ok(()),
    }
}

/// The trimming bounds of the options, checked, with the options of the
/// estimate on the persons kept.
fn trimming(opts: &Settings) -> Result<Option<(ProbabilityBounds, Settings)>> {
    let Some(bounds) = opts.trim else {
        return Ok(None);
    };
    check_bounds("trim", Some(bounds))?;
    if opts.truncation.is_some() {
        return Err(Error::invalid(
            "trim",
            "trimming and truncation are alternatives; give one of them",
        ));
    }
    Ok(Some((
        bounds,
        Settings {
            trim: None,
            ..*opts
        },
    )))
}

/// Whether each propensity is within the trimming bounds.
fn kept(propensity: &[f64], bounds: ProbabilityBounds) -> Vec<bool> {
    propensity
        .iter()
        .map(|&e| bounds.lower() <= e && e <= bounds.upper())
        .collect()
}

/// The entries of `values` at `rows`.
fn pick<T: Copy>(values: &[T], rows: &[usize]) -> Vec<T> {
    rows.iter().map(|&i| values[i]).collect()
}

/// The rows `rows` of `x`.
fn pick_rows(x: MatRef<'_, f64>, rows: &[usize]) -> Mat<f64> {
    Mat::from_fn(rows.len(), x.ncols(), |t, j| x[(rows[t], j)])
}

/// The case weights of the rows `rows`.
fn pick_weights(weight: Option<CaseWeights<'_>>, rows: &[usize]) -> Option<Vec<f64>> {
    weight.map(|w| pick(w.as_slice(), rows))
}

/// `result` of the persons kept, an error at a row of theirs moved to that
/// person's row of the whole input.
fn on_rows<T>(result: Result<T>, rows: &[usize]) -> Result<T> {
    result.map_err(|e| match e {
        Error::Separation { model, row } => Error::Separation {
            model,
            row: rows[row],
        },
        other => other,
    })
}

fn finish(
    c: &Core,
    dfbeta: &[Vec<f64>; 2],
    cluster: Option<&[u32]>,
    variance: Variance,
    opts: &Settings,
    rows: Option<&[usize]>,
) -> Result<AipwFit> {
    let n = c.omega.len();
    let keys = match rows {
        Some(rows) => row_keys(rows.iter().copied())?,
        None => row_keys(0..n)?,
    };
    let influence = influence([&dfbeta[0], &dfbeta[1]], keys, rule(cluster.is_some()))?;
    let clusters = match (cluster, rows) {
        // The clusters are looked up by row, so they are spread out to the
        // rows of the whole input; the rows removed are never looked up.
        (Some(cluster), Some(rows)) => {
            check_len("cluster", cluster.len(), n)?;
            let mut spread = vec![0; rows.last().map_or(0, |&r| r + 1)];
            for (&r, &g) in rows.iter().zip(cluster) {
                spread[r] = g;
            }
            Some(Clusters::per_row(&spread)?)
        }
        _ => clusters(cluster, n)?,
    };
    let (contrast, covariance) =
        contrast_and_covariance(c.theta, &influence, clusters.as_ref(), opts.level)?;
    Ok(AipwFit {
        level: opts.level,
        estimand: opts.estimand,
        contrast,
        influence,
        variance,
        n_truncated: c.clipped.iter().filter(|&&x| x).count(),
        min_propensity: c.e.iter().copied().fold(f64::INFINITY, f64::min),
        max_propensity: c.e.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        n_clamped: 0,
        trimmed: None,
        n: (n, c.omega.iter().filter(|&&w| w > 0.0).count()),
        covariance,
        diagnostics: Diagnostics::new(Acceptances::none()),
        // Replaced by the specification that fits it.
        spec: Aipw::new(opts.estimand, Family::Gaussian),
        rows: None,
    })
}

/// The augmented estimator on given predictions of the outcome and propensity
/// models, with the variance of the efficient influence function.
///
/// For a binary outcome, every outcome 0 or 1, the predictions `mu1` and
/// `mu0` are probabilities and one outside `[0, 1]`, such as a log odds or a
/// percent, is refused, unless [`PredictionRange::Clamp`] moves it to
/// the nearer bound.
///
/// # Errors
///
/// [`Error::Input`] for inputs of different lengths, no persons, a value that is
/// not finite, a propensity outside `(0, 1)` and, for a binary outcome, a
/// prediction outside `[0, 1]` unless it is clamped;
/// [`Error::Invalid`] for truncation or trimming limits that are not `0 <
/// lower < upper < 1`, both together, an estimand other than the ATE, ATT and
/// ATC, a group without persons of positive weight, among those kept when
/// trimming, and a target population of weight 0.
fn aipw(input: &AipwInput<'_>, opts: &Settings) -> Result<AipwFit> {
    let Some((bounds, inner)) = trimming(opts)? else {
        return aipw_rows(input, opts, None);
    };
    let n = input.treatment.len();
    if n == 0 {
        return Err(empty("treatment"));
    }
    check_len("outcome", input.outcome.len(), n)?;
    check_len("propensity", input.propensity.len(), n)?;
    if let Some(c) = input.cluster {
        check_len("cluster", c.len(), n)?;
    }
    if let Some(w) = input.weight {
        check_len("weight", w.len(), n)?;
    }
    check_finite("outcome", input.outcome)?;
    check_finite("propensity", input.propensity)?;
    if let Some(i) = input.propensity.iter().position(|&p| !(p > 0.0 && p < 1.0)) {
        return Err(domain_at("propensity", input.propensity[i], "(0, 1)", i));
    }
    check_len("mu1", input.predictions.treated.len(), n)?;
    check_len("mu0", input.predictions.control.len(), n)?;
    check_finite("mu1", input.predictions.treated)?;
    check_finite("mu0", input.predictions.control)?;
    let ([mu1, mu0], n_clamped) = binary_predictions(
        input.outcome,
        [
            ("mu1", input.predictions.treated),
            ("mu0", input.predictions.control),
        ],
        opts.clamp_predictions,
    )?;
    let trimmed = Trimmed::new(bounds, kept(input.propensity, bounds));
    let rows = trimmed.rows();
    let weight = pick_weights(input.weight, &rows);
    let cluster = input.cluster.map(|c| pick(c, &rows));
    let (outcome, treatment) = (pick(input.outcome, &rows), pick(input.treatment, &rows));
    let (mu1, mu0, propensity) = (
        pick(&mu1, &rows),
        pick(&mu0, &rows),
        pick(input.propensity, &rows),
    );
    let kept_input = AipwInput {
        outcome: &outcome,
        treatment: &treatment,
        predictions: ArmPredictions {
            treated: &mu1,
            control: &mu0,
        },
        propensity: &propensity,
        weight: weight.as_deref().map(CaseWeights::new).transpose()?,
        cluster: cluster.as_deref(),
    };
    let mut result = aipw_rows(&kept_input, &inner, Some(&rows))?;
    result.n_clamped = n_clamped;
    result.trimmed = Some(trimmed);
    Ok(result)
}

/// The estimator on given predictions without trimming, its influence keyed by `rows`, or by row
/// number when `None`.
fn aipw_rows(input: &AipwInput<'_>, opts: &Settings, rows: Option<&[usize]>) -> Result<AipwFit> {
    check_len(
        "mu1",
        input.predictions.treated.len(),
        input.treatment.len(),
    )?;
    check_len(
        "mu0",
        input.predictions.control.len(),
        input.treatment.len(),
    )?;
    check_finite("mu1", input.predictions.treated)?;
    check_finite("mu0", input.predictions.control)?;
    let ([mu1, mu0], n_clamped) = binary_predictions(
        input.outcome,
        [
            ("mu1", input.predictions.treated),
            ("mu0", input.predictions.control),
        ],
        opts.clamp_predictions,
    )?;
    let input = AipwInput {
        predictions: ArmPredictions {
            treated: &mu1,
            control: &mu0,
        },
        ..*input
    };
    let c = core(&input, opts)?;
    let mut result = finish(
        &c,
        &c.influence,
        input.cluster,
        Variance::Efficient,
        opts,
        rows,
    )?;
    result.n_clamped = n_clamped;
    Ok(result)
}

/// The data of [`Aipw::fit_data`] and of the targeted estimator with fitted models.
#[derive(Debug, Clone, Copy)]
pub struct GlmInput<'a> {
    /// The outcome.
    pub outcome: &'a [f64],
    /// Whether each person is treated.
    pub treatment: &'a [bool],
    /// The design of the outcome models, one row per person, with the intercept
    /// as a column. The same design is used in each arm.
    pub outcome_design: MatRef<'a, f64>,
    /// The design of the propensity model, with the intercept as a column.
    pub propensity_design: MatRef<'a, f64>,
    /// Case weights, 1 for each person when `None`; a person of weight 0
    /// leaves the estimate.
    pub weight: Option<CaseWeights<'a>>,
    /// The cluster of each person.
    pub cluster: Option<&'a [u32]>,
}

/// The variance function of a family, $V(\mu)$.
pub(crate) type VarianceFunction = fn(f64) -> f64;

/// The canonical link and variance function of an outcome family: Gaussian,
/// binomial or Poisson.
pub(crate) fn canonical(family: Family) -> Result<(Link, VarianceFunction)> {
    match family {
        Family::Gaussian => Ok((Link::Identity, |_| 1.0)),
        Family::Binomial => Ok((Link::Logit, |m| m * (1.0 - m))),
        Family::Poisson => Ok((Link::Log, |m| m)),
        _ => Err(Error::invalid(
            "family",
            "the outcome model is Gaussian, binomial or Poisson with its canonical link",
        )),
    }
}

/// The predictions of a strict fit of `glm` for every row of `x`, from its
/// coefficients.
pub(crate) fn fitted_mean(
    glm: &Glm,
    x: MatRef<'_, f64>,
    y: &[f64],
    weights: &[f64],
    model: Model,
) -> Result<Vec<f64>> {
    Ok(fit_and_predict(glm, x, y, weights, model)?.1)
}

/// A strict fit of `glm` and its predictions for every row of `x`, from its
/// coefficients.
fn fit_and_predict(
    glm: &Glm,
    x: MatRef<'_, f64>,
    y: &[f64],
    weights: &[f64],
    model: Model,
) -> Result<(GlmFit, Vec<f64>)> {
    fit_and_predict_data(glm, &glm_data(x, y, Some(weights), None, model)?, model)
}

/// [`fit_and_predict`] on data already checked.
pub(crate) fn fit_and_predict_data(
    glm: &Glm,
    data: &GlmData<'_>,
    model: Model,
) -> Result<(GlmFit, Vec<f64>)> {
    fit_and_predict_rows(glm, data, data.x(), model)
}

/// A strict fit of `glm` to `data` and its predictions for every row of
/// `x`, which may hold more rows than the data.
fn fit_and_predict_rows(
    glm: &Glm,
    data: &GlmData<'_>,
    x: MatRef<'_, f64>,
    model: Model,
) -> Result<(GlmFit, Vec<f64>)> {
    let (fit, coefficients) = fit_glm(glm, data, model)?;
    let mean = (0..x.nrows())
        .map(|i| {
            let eta: f64 = (0..x.ncols()).map(|j| x[(i, j)] * coefficients[j]).sum();
            glm.get_link().inverse(eta)
        })
        .collect();
    Ok((fit, mean))
}

/// For one model fitted to `data`, the rows of `x` or some of them: the
/// derivative of the two summed estimating equations of the means with
/// respect to its coefficients, $\sum_i r_{mi} x_i^\top$ over every row of
/// `x` in row $m$, with $r_{mi}$ the value `rhs[m][i]`, and the influence
/// functions of the coefficients, one row per row of the data.
fn correction(
    fit: &GlmFit,
    x: MatRef<'_, f64>,
    data: &GlmData<'_>,
    rhs: [&[f64]; 2],
    model: Model,
) -> Result<(Mat<f64>, Mat<f64>)> {
    let (n, p) = (x.nrows(), x.ncols());
    let derivative = Mat::from_fn(2, p, |m, j| {
        compensated((0..n).map(|i| x[(i, j)] * rhs[m][i]))
    });
    Ok((derivative, fit_influence(fit, data, model)?))
}

/// The persons of one arm, in row order, and their rows of the outcome
/// model's design, outcome and weights.
struct Arm {
    rows: Vec<usize>,
    x: Mat<f64>,
    y: Vec<f64>,
    w: Vec<f64>,
}

impl Arm {
    fn new(x: MatRef<'_, f64>, y: &[f64], omega: &[f64], treatment: &[bool], arm: bool) -> Self {
        let rows: Vec<usize> = (0..y.len()).filter(|&i| treatment[i] == arm).collect();
        Self {
            x: Mat::from_fn(rows.len(), x.ncols(), |t, j| x[(rows[t], j)]),
            y: rows.iter().map(|&i| y[i]).collect(),
            w: rows.iter().map(|&i| omega[i]).collect(),
            rows,
        }
    }

    fn data(&self) -> Result<GlmData<'_>> {
        glm_data(
            self.x.as_ref(),
            &self.y,
            Some(&self.w),
            None,
            Model::Outcome,
        )
    }
}

/// The augmented estimator with generalised linear models for the outcome and a
/// logistic model for the treatment, and the variance that accounts for the
/// estimation of the models.
///
/// The outcome model is fitted to each arm separately, `family` with its
/// canonical link: Gaussian, binomial or Poisson. The propensity model is a
/// logistic regression of the treatment on `propensity_design`. Case weights
/// enter every fit and the estimator.
///
/// # Errors
///
/// The errors of the estimator on given predictions; [`Error::Input`] for a design with another number
/// of rows than the data, without columns or with a value that is not finite;
/// [`Error::Invalid`] for an outcome family other than the three above and a
/// design without a constant (intercept) column;
/// [`Error::Aliased`] for a model that has an aliased column, [`Error::Fit`]
/// for a response outside the support of the family, [`Error::Separation`]
/// for a propensity model whose fitted probabilities are numerically 0 or 1
/// and [`Error::SearchFailed`] for a model that does not converge. With
/// trimming, the row of a separation error is that of the whole input.
fn aipw_glm(input: &GlmInput<'_>, family: Family, opts: &Settings) -> Result<AipwFit> {
    let Some((bounds, inner)) = trimming(opts)? else {
        return aipw_glm_rows(input, family, opts, None);
    };
    let checked = check_glm(input, family, opts)?;
    if let Some(c) = input.cluster {
        check_len("cluster", c.len(), checked.a.len())?;
    }
    let (_, _, propensity) = fit_propensity(input.propensity_design, &checked)?;
    let trimmed = Trimmed::new(bounds, kept(&propensity, bounds));
    let rows = trimmed.rows();
    let weight = pick_weights(input.weight, &rows);
    let cluster = input.cluster.map(|c| pick(c, &rows));
    let (outcome, treatment) = (pick(input.outcome, &rows), pick(input.treatment, &rows));
    let (x, z) = (
        pick_rows(input.outcome_design, &rows),
        pick_rows(input.propensity_design, &rows),
    );
    let kept_input = GlmInput {
        outcome: &outcome,
        treatment: &treatment,
        outcome_design: x.as_ref(),
        propensity_design: z.as_ref(),
        weight: weight.as_deref().map(CaseWeights::new).transpose()?,
        cluster: cluster.as_deref(),
    };
    let mut result = on_rows(
        aipw_glm_rows(&kept_input, family, &inner, Some(&rows)),
        &rows,
    )?;
    result.trimmed = Some(trimmed);
    Ok(result)
}

/// The checked input of the estimator with fitted models.
struct CheckedGlm {
    policy: FitPolicy,
    link: Link,
    variance_function: VarianceFunction,
    omega: Vec<f64>,
    a: Vec<f64>,
}

fn check_glm(input: &GlmInput<'_>, family: Family, opts: &Settings) -> Result<CheckedGlm> {
    let n = input.treatment.len();
    if n == 0 {
        return Err(empty("treatment"));
    }
    check_estimand(opts.estimand)?;
    check_len("outcome", input.outcome.len(), n)?;
    check_design("outcome_design", input.outcome_design, n)?;
    check_design("propensity_design", input.propensity_design, n)?;
    check_intercept("outcome_design", input.outcome_design)?;
    check_intercept("propensity_design", input.propensity_design)?;
    let (link, variance_function) = canonical(family)?;
    let omega = case_weights("weight", input.weight, n)?;
    let a: Vec<f64> = input
        .treatment
        .iter()
        .map(|&t| f64::from(u8::from(t)))
        .collect();
    Ok(CheckedGlm {
        policy: opts.policy,
        link,
        variance_function,
        omega,
        a,
    })
}

/// The logistic propensity model of the estimator with fitted models, its data and its
/// predictions, refused under separation.
fn fit_propensity<'a>(
    z: MatRef<'a, f64>,
    checked: &'a CheckedGlm,
) -> Result<(GlmFit, GlmData<'a>, Vec<f64>)> {
    let propensity_data = glm_data(z, &checked.a, Some(&checked.omega), None, Model::Propensity)?;
    let (fit, propensity) = fit_and_predict_data(
        &Glm::new(Family::Binomial, Link::Logit).policy(checked.policy),
        &propensity_data,
        Model::Propensity,
    )?;
    check_separation(&propensity)?;
    Ok((fit, propensity_data, propensity))
}

/// the estimator with fitted models without trimming, its influence keyed by `rows`, or by row
/// number when `None`.
fn aipw_glm_rows(
    input: &GlmInput<'_>,
    family: Family,
    opts: &Settings,
    rows: Option<&[usize]>,
) -> Result<AipwFit> {
    let checked = check_glm(input, family, opts)?;
    let n = checked.a.len();
    let (link, variance_function) = (checked.link, checked.variance_function);
    let (omega, a) = (&checked.omega, &checked.a);
    let (x, z) = (input.outcome_design, input.propensity_design);
    let (propensity_fit, propensity_data, propensity) = fit_propensity(z, &checked)?;
    let glm = Glm::new(family, link).policy(opts.policy);
    let (treated, controls) = (
        Arm::new(x, input.outcome, omega, input.treatment, true),
        Arm::new(x, input.outcome, omega, input.treatment, false),
    );
    let data1 = treated.data()?;
    let data0 = controls.data()?;
    let (fit1, m1) = fit_and_predict_rows(&glm, &data1, x, Model::Outcome)?;
    let (fit0, m0) = fit_and_predict_rows(&glm, &data0, x, Model::Outcome)?;
    let data = AipwInput {
        outcome: input.outcome,
        treatment: input.treatment,
        predictions: ArmPredictions {
            treated: &m1,
            control: &m0,
        },
        propensity: &propensity,
        weight: input.weight,
        cluster: input.cluster,
    };
    let c = core(&data, opts)?;
    let estimand = opts.estimand;

    // Derivatives of U_1 and U_0 per person with respect to the outcome models
    // (a scalar times the design row) and to the propensity model, divided by the
    // size of the target.
    let (mut d1b, mut d0b) = (vec![0.0; n], vec![0.0; n]);
    let (mut d1e, mut d0e) = (vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        let (y, p) = (input.outcome[i], c.e[i]);
        let (v1, v0) = (variance_function(m1[i]), variance_function(m0[i]));
        let (ai, wi) = (a[i], c.omega[i] / c.size);
        let odds = p / (1.0 - p);
        let inverse_odds = (1.0 - p) / p;
        d1b[i] = wi
            * v1
            * match estimand {
                Estimand::Atc => (1.0 - ai) - ai * inverse_odds,
                Estimand::Att => 0.0,
                _ => 1.0 - ai / p,
            };
        d0b[i] = wi
            * v0
            * match estimand {
                Estimand::Att => ai - (1.0 - ai) * odds,
                Estimand::Atc => 0.0,
                _ => 1.0 - (1.0 - ai) / (1.0 - p),
            };
        if !c.clipped[i] {
            if estimand != Estimand::Att {
                d1e[i] = -wi * ai * (y - m1[i]) * inverse_odds;
            }
            if estimand != Estimand::Atc {
                d0e[i] = wi * (1.0 - ai) * (y - m0[i]) * odds;
            }
        }
    }
    // The means' influences with the term of each fitted model's estimation
    // added. They are on the dfbeta scale already, so the means' own bread is
    // the identity.
    let zeros = vec![0.0; n];
    let outcome = Model::Outcome;
    let (b1, outcome1) = correction(&fit1, x, &data1, [&d1b, &zeros], outcome)?;
    let (b0, outcome0) = correction(&fit0, x, &data0, [&zeros, &d0b], outcome)?;
    let (be, treatment) = correction(
        &propensity_fit,
        z,
        &propensity_data,
        [&d1e, &d0e],
        Model::Propensity,
    )?;
    let scores = Mat::from_fn(n, 2, |i, j| c.influence[j][i]);
    let stacked = corrected_influence(
        Mat::<f64>::identity(2, 2).as_ref(),
        scores.as_ref(),
        &[
            Correction {
                rows: Some(&treated.rows),
                ..Correction::new(b1.as_ref(), outcome1.as_ref())
            },
            Correction {
                rows: Some(&controls.rows),
                ..Correction::new(b0.as_ref(), outcome0.as_ref())
            },
            Correction::new(be.as_ref(), treatment.as_ref()),
        ],
    );
    let mut mean1 = stacked.values;
    let mean0 = mean1.split_off(n);
    let influence = [mean1, mean0];
    finish(&c, &influence, input.cluster, Variance::Stacked, opts, rows)
}
