//! G-computation for a treatment given once: an outcome model fitted to the
//! data, every person's outcome predicted under each treatment, and the
//! predictions averaged over the population of the estimand. With the
//! propensity model in it as well, the two regression forms of the doubly
//! robust estimator.
//!
//! # Estimators
//!
//! With treatment $A$, outcome $Y$, case weights $w$ and a generalised
//! linear model $\mu(x) = g^{-1}(x^\top \beta)$ of the outcome, $x_{1i}$ and
//! $x_{0i}$ are person $i$'s row of the design with the treatment set to 1 and
//! to 0, so that a product of the treatment and a covariate moves with it,
//! and the model is fitted on the observed rows, $x_{1i}$ for the treated and
//! $x_{0i}$ for the controls. The standardised mean under treatment $a$ is
//!
//! $$
//! \hat\theta_a = \frac{\sum_i w_i D_i \mu(x_{ai})}{\sum_i w_i D_i},
//! \qquad D = 1 \text{ (ATE)}, \quad A \text{ (ATT)}, \quad 1 - A \text{ (ATC)},
//! $$
//!
//! the mean of the predictions over everyone, over the treated or over the
//! controls (Robins 1986; Snowden, Rose and Mortimer 2011). It is the
//! estimate of `stdReg::stdGlm` (`subsetnew` for the treated or the
//! controls) and of `riskRegression::ate(estimator = "GFORMULA")`. It is
//! consistent when the outcome model is right.
//!
//! [`Gcomputation::doubly_robust`] adds a logistic propensity model
//! $e(z) = \Pr(A = 1 \mid z)$, and the outcome model is then fitted in one of
//! two ways that make the standardised means doubly robust, consistent when
//! either model is right (Kang and Schafer 2007; Bang and Robins 2005):
//!
//! | Form | ATE | ATT | ATC |
//! | --- | --- | --- | --- |
//! | weighted | $A / e + (1 - A) / (1 - e)$ | $A + (1 - A) e / (1 - e)$ | $A (1 - e) / e + (1 - A)$ |
//! | clever covariates | $A / e$, $(1 - A) / (1 - e)$ | $(1 - A) e / (1 - e)$ | $A (1 - e) / e$ |
//!
//! [`RegressionForm::Weighted`] fits the outcome model with the case weights
//! times the inverse probability weights of the estimand in the first row.
//! Its score equations hold the treatment indicator and its complement
//! when the design spans them, as a design with an intercept and a treatment
//! column does, and then the weighted residuals of each arm sum to 0, the
//! condition under which the standardised mean is the augmented estimator.
//! [`RegressionForm::CleverCovariates`] adds the columns of the second row to
//! the design, each a covariate of one arm, 0 in the other. A prediction under
//! treatment $a$ takes the arm's covariate at its value for that treatment:
//! $1 / e$ and 0 under treatment for the ATE, 0 and $1 / (1 - e)$ under
//! control. For the ATT and the ATC the target arm's covariate is its
//! indicator, which the design is to span itself.
//!
//! # Variance
//!
//! The means are solutions of estimating equations stacked with the score
//! equations of the fitted models, as in [`crate::aipw`]. On the dfbeta scale
//! the influence of person $i$ on $\hat\theta_a$ is
//!
//! $$
//! \begin{aligned}
//! \mathrm{IF}_ i &= w_i D_i (\mu(x_{ai}) - \hat\theta_a) / S + G_\beta^\top \mathrm{IF}_ {\beta,i} + G_\gamma^\top \mathrm{IF}_ {\gamma,i} \cr
//! G_\beta &= \textstyle\sum_j w_j D_j \thinspace \mu^{\prime}(x_{aj}^\top \beta) \thinspace x_{aj} / S, \qquad S = \textstyle\sum w D
//! \end{aligned}
//! $$
//!
//! with $\mathrm{IF}_ {\beta,i}$ the influence of the outcome model's coefficients, from
//! `epistat_glm::GlmFit::influence_functions` (`sandwich::estfun` times `bread`,
//! with the working weights of the last iteration). The model is fitted by
//! R's rule and on until its coefficients stop moving, so that the variance is
//! evaluated at the root of the score equations: at R's rule alone a
//! standard error can differ from that at the root by $10^{-5}$ relative.
//! $\mathrm{IF}_ {\gamma,i}$ is the influence of the propensity model's
//! coefficients, and $G_\gamma$ is 0 for g-computation. The first term is the variation of the
//! covariates over the population, the others that of the fitted models
//! (Stefanski and Boos 2002).
//!
//! The weights of the weighted form depend on $\gamma$, so its outcome
//! coefficients carry
//! $H^{-1} \sum_j U_j \thinspace d_j^\top \mathrm{IF}_ {\gamma,i}$, which is
//! $\sum_j \mathrm{IF}_ {\beta,j} \thinspace d_j^\top \mathrm{IF}_ {\gamma,i}$
//! with the derivatives $d_j = \partial \log w_j / \partial \gamma$ of
//! [`crate::ipw`]. The clever covariates depend on $\gamma$ too: the outcome
//! coefficients carry $H^{-1} B \thinspace \mathrm{IF}_ {\gamma,i}$, with
//! $H = X^\top W X$ the information and
//! $B = \sum_j [w_j r_j \thinspace \partial x_j / \partial \gamma - W_j x_j \thinspace \partial \eta_j / \partial \gamma]$
//! the derivative of the score, and the predictions under each treatment move
//! with the covariate, which $G_\gamma$ holds. The variance is
//! `Influence::variance` of the per-unit influences, with the crate's rule:
//! the $n$ divisor without clusters, and the factor $G / (G - 1)$ for $G$
//! clusters. `stdReg::stdGlm` has the divisor $n - 1$ and, with clusters, the
//! same factor.
//!
//! # Edge cases
//!
//! The outcome family is Gaussian, binomial or Poisson with its canonical link.
//! Both arms need persons of positive weight, and the target population a
//! positive weight. An outcome model or propensity model that does not
//! converge or has an aliased column is an error, as is a propensity model
//! whose fitted probabilities are numerically 0 or 1. The ratio is `None` when
//! the mean under control is 0.
//!
//! # References
//!
//! 1. Robins JM. A new approach to causal inference in mortality studies with
//!    a sustained exposure period. Math Model. 1986;7(9-12):1393-512.
//! 2. Snowden JM, Rose S, Mortimer KM. Implementation of G-computation on a
//!    simulated data set: demonstration of a causal inference technique. Am J
//!    Epidemiol. 2011;173(7):731-8.
//! 3. Sjölander A. Regression standardization with the R package stdReg. Eur J
//!    Epidemiol. 2016;31(6):563-74.
//! 4. Bang H, Robins JM. Doubly robust estimation in missing data and causal
//!    inference models. Biometrics. 2005;61(4):962-73.
//! 5. Kang JDY, Schafer JL. Demystifying double robustness: a comparison of
//!    alternative strategies for estimating a population mean from incomplete
//!    data. Stat Sci. 2007;22(4):523-39.
//! 6. Stefanski LA, Boos DD. The calculus of M-estimation. Am Stat.
//!    2002;56(1):29-38.

use epistat_core::{
    Acceptances, CaseWeights, CodeOrder, Coefficients, Contrast, Covariance, Diagnostics, Estimand,
    Estimate, Estimator, FitError, FitPolicy, Fitted, Glance, InputError, Level, Missing, Table,
    Tidy, VarianceKind, Weights,
};
use epistat_glm::{Family, Glm, GlmFit, Link};
use epistat_inference::Influence;
use epistat_linalg::design::Terms;
use epistat_linalg::{Attempt, Mat, MatRef, inverse, weighted_gram};

use crate::aipw::{VarianceFunction, canonical};
use crate::bind::{Kept, Roles};
use crate::counterfactual::Intervention;
use crate::error::{Error, Model, Result, empty};
use crate::ipw::treatment_weight;
use crate::shared::{
    case_weights, check_arms, check_design, check_estimand, check_finite, check_intercept,
    check_len, check_separation, clusters, compensated, contrast_and_covariance, fit_glm, glm_data,
    influence, means_table, row_keys, rule,
};
use crate::stack::{Columns, Correction, corrected_influence, fit_influence, root_glm};
use epistat_core::Role;

/// The data of [`Gcomputation::fit_data`] and
/// [`Gcomputation::fit_doubly_robust_data`].
#[derive(Debug, Clone, Copy)]
pub struct GcomputationInput<'a> {
    /// The outcome.
    pub outcome: &'a [f64],
    /// Whether each person is treated.
    pub treatment: &'a [bool],
    /// The design of the outcome model with every person treated, one row
    /// per person, including the intercept and the treatment's columns.
    pub treated_design: MatRef<'a, f64>,
    /// The design with no one treated, with the columns of `treated_design`.
    /// The model is fitted on the row of `treated_design` of a treated person
    /// and the row of `control_design` of a control.
    pub control_design: MatRef<'a, f64>,
    /// Case weights, 1 for each person when `None`; a person of weight 0
    /// leaves the estimate.
    pub weight: Option<CaseWeights<'a>>,
    /// The cluster of each person, each person a cluster when `None`.
    pub cluster: Option<&'a [u32]>,
}

/// The settings of the estimators a specification gives.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Settings {
    estimand: Estimand,
    level: Level,
    policy: FitPolicy,
}

epistat_core::spec! {
    /// G-computation with a generalised linear outcome model, as
    /// `stdReg::stdGlm` and `riskRegression::ate(estimator = "GFORMULA")`,
    /// and with a propensity model the two regression forms of the doubly
    /// robust estimator: the outcome, treatment, case weights and clusters
    /// by name, the terms of the outcome model, which read the treatment,
    /// and the population the means are standardised to.
    ///
    /// [`fit`](Self::fit) fits the outcome model with an intercept and
    /// predicts every person's outcome with the treatment column set to
    /// true and to false by name, so that a product of the treatment and a
    /// covariate moves with it. The standard errors account for the
    /// estimation of the models. A model that did not converge or whose
    /// classes the covariates separate is refused unless
    /// [`nuisance_policy`](Self::nuisance_policy) accepts it. For a fit of
    /// another kind, [`crate::counterfactual::standardise`] averages the
    /// predictions of any fit that predicts.
    ///
    /// ```
    /// use epistat_causal::gcomputation::Gcomputation;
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
    /// let fit = Gcomputation::new(Estimand::Ate, Family::Binomial)
    ///     .outcome("mace")
    ///     .treatment("statin")
    ///     .terms(Terms::new().add("statin").numeric("age"))
    ///     .fit(&cohort)?;
    /// assert!(fit.difference().se.is_some());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct Gcomputation {
        required {
            /// The population the means are standardised to: everyone, the
            /// treated or the controls. Another estimand is refused at the
            /// fit.
            estimand / get_estimand: Estimand, r "subsetnew";
            /// The family of the outcome model, with its canonical link:
            /// Gaussian, binomial or Poisson.
            family / get_family: Family, r "family";
        }
        optional {
            /// The terms of the outcome model, which read the treatment.
            terms / get_terms: Terms as into = Terms::new(), r "fit";
            /// The covariates of the logistic propensity model of the doubly
            /// robust forms.
            propensity_terms / get_propensity_terms: Terms as into = Terms::new(), r "treatment";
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
            treatment / get_treatment: String as into, r "X";
            /// The doubly robust form, which adds the logistic propensity
            /// model of [`propensity_terms`](Self::propensity_terms); unset,
            /// g-computation with the outcome model alone.
            doubly_robust / get_doubly_robust: RegressionForm, r _;
            /// The column of the case weights and what they mean; frequency
            /// weights are refused.
            weights / get_weights: Weights as into, r "weights";
            /// The column of the clusters, whose influences are summed
            /// before the variance is formed.
            cluster / get_cluster: String as into, r "clusterid";
            /// The column of subgroups: the means are standardised to the
            /// population of the estimand within each level as well, from
            /// the one outcome model fitted to every person, as `stdGlm`
            /// with `subsetnew` for each level. Integers, text, a factor or
            /// a bool; refused with the doubly robust forms.
            by / get_by: String as into, r _;
        }
    }
}

impl Gcomputation {
    fn settings(&self) -> Settings {
        Settings {
            estimand: self.estimand,
            level: self.level,
            policy: self.nuisance_policy,
        }
    }

    /// Fits the outcome model, and the propensity model of the doubly
    /// robust forms, to `data`, the roles read from the columns the
    /// specification names and each design built from its terms with an
    /// intercept, and standardises its predictions with the treatment set
    /// to each arm.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with [`Error::Input`] for a role not set, a
    /// column missing or of a kind its role cannot read and a null unless
    /// [`Missing::DropRows`] is set; [`Error::Linalg`] for a design that
    /// cannot be built; [`Error::Invalid`] for outcome terms that do not
    /// read the treatment; [`Error::Unsupported`] for frequency weights; and
    /// the errors of [`fit_data`](Self::fit_data).
    pub fn fit(
        &self,
        data: &Table<'_>,
    ) -> core::result::Result<GcomputationFit, FitError<GcomputationFit, Error>> {
        self.fit_counted(data, None)
    }

    fn fit_counted(
        &self,
        data: &Table<'_>,
        counts: Option<&[u32]>,
    ) -> core::result::Result<GcomputationFit, FitError<GcomputationFit, Error>> {
        let treatment = self
            .treatment
            .as_deref()
            .ok_or(Error::from(InputError::RoleNotSet { role: "treatment" }))?;
        if !self.terms.columns().contains(&treatment) {
            return Err(Error::invalid("terms", "the outcome terms read the treatment").into());
        }
        let mut terms = vec![(&self.terms, Model::Outcome)];
        if self.doubly_robust.is_some() {
            terms.push((&self.propensity_terms, Model::Propensity));
        }
        let roles = Roles {
            outcome: self.outcome.as_deref(),
            treatment: Some(treatment),
            weights: self.weights.as_ref(),
            cluster: self.cluster.as_deref(),
            cluster_order: self.cluster_order,
            terms,
            missing: self.missing,
        };
        if self.by.is_some() && self.doubly_robust.is_some() {
            return Err(Error::Unsupported {
                what: "standardising within subgroups with the doubly robust forms",
            }
            .into());
        }
        let mut read = roles.columns();
        read.extend(self.by.as_deref());
        let kept = Kept::of(data, &read, self.missing, counts)?;
        let table = kept.table(data);
        let bound = roles.bind(table, kept.counts(counts))?;
        let groups = self
            .by
            .as_deref()
            .map(|name| Groups::read(table, name))
            .transpose()?;
        let arm = |value: bool| -> Result<Mat<f64>> {
            let counterfactual = Intervention::set(treatment, value).apply(table)?;
            bound.designs[0]
                .coding()
                .apply(&counterfactual)
                .map_err(|source| Error::linalg(Model::Outcome, source))
        };
        let (treated, control) = (arm(true)?, arm(false)?);
        let input = GcomputationInput {
            outcome: bound.outcome.values(),
            treatment: bound.treatment.values(),
            treated_design: treated.as_ref(),
            control_design: control.as_ref(),
            weight: bound.case_weights()?,
            cluster: bound.cluster(),
        };
        let mut fit = match (self.doubly_robust, &groups) {
            (Some(_), _) => self.fit_doubly_robust_data(&input, bound.designs[1].x())?,
            (None, Some(groups)) => {
                let fit = gcomputation_glm(&input, self.family, &self.settings(), Some(groups))?;
                self.finished(fit)
            }
            (None, None) => self.fit_data(&input)?,
        };
        fit.diagnostics = kept.record(fit.diagnostics);
        fit.rows = kept.rows().map(<[usize]>::to_vec);
        Ok(fit)
    }

    /// `fit` with the specification and the diagnostics that record its
    /// nuisance policy.
    fn finished(&self, mut fit: GcomputationFit) -> GcomputationFit {
        fit.diagnostics = Diagnostics::new(Acceptances::none().with_policy(self.nuisance_policy));
        fit.spec = self.clone();
        fit
    }

    /// G-computation on designs the caller has built with the treatment set
    /// to each arm, the engine of [`fit`](Self::fit): the outcome model, with
    /// the canonical link of its family, fitted with the case weights, and
    /// its predictions under each treatment averaged over the population of
    /// the estimand, with the variance that accounts for the estimation of
    /// the model. The specification's roles, terms and doubly robust form
    /// are not read.
    ///
    /// ```
    /// use epistat_causal::Estimand;
    /// use epistat_causal::engine::GcomputationInput;
    /// use epistat_causal::gcomputation::Gcomputation;
    /// use epistat_glm::Family;
    /// use epistat_linalg::Mat;
    ///
    /// let n = 200;
    /// let age: Vec<f64> = (0..n).map(|i| (i % 10) as f64 / 10.0).collect();
    /// let treatment: Vec<bool> = (0..n).map(|i| (i * 7) % 10 < 3 + i % 4).collect();
    /// let outcome: Vec<f64> = (0..n)
    ///     .map(|i| f64::from(u8::from((i * 13) % 10 < 4 + usize::from(treatment[i]) * 2)))
    ///     .collect();
    /// // Intercept, treatment, age: the design with the treatment set to 1 and 0.
    /// let design = |a: f64| Mat::from_fn(n, 3, |i, j| [1.0, a, age[i]][j]);
    /// let (treated, control) = (design(1.0), design(0.0));
    /// let input = GcomputationInput {
    ///     outcome: &outcome,
    ///     treatment: &treatment,
    ///     treated_design: treated.as_ref(),
    ///     control_design: control.as_ref(),
    ///     weight: None,
    ///     cluster: None,
    /// };
    /// let fit = Gcomputation::new(Estimand::Ate, Family::Binomial).fit_data(&input)?;
    /// assert!(fit.difference().se.is_some());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with [`Error::Input`] for inputs of different
    /// lengths, no persons, a value that is not finite and designs without
    /// columns or with different numbers of columns; [`Error::Invalid`] for
    /// an outcome family other than the Gaussian, binomial and Poisson, an
    /// arm without persons of positive weight and a target population of
    /// weight 0; [`Error::Aliased`] for an outcome model with an aliased
    /// column; [`Error::Fit`] for a response outside the support of the
    /// family and a model the nuisance policy refuses.
    pub fn fit_data(
        &self,
        input: &GcomputationInput<'_>,
    ) -> core::result::Result<GcomputationFit, FitError<GcomputationFit, Error>> {
        let fit = gcomputation_glm(input, self.family, &self.settings(), None)?;
        Ok(self.finished(fit))
    }

    /// The doubly robust form of the specification on designs the caller
    /// has built, the propensity model fitted on `propensity_design`, which
    /// has an intercept column; [`RegressionForm::Weighted`] when the
    /// specification sets no form.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with the errors of [`fit_data`](Self::fit_data);
    /// [`Error::Input`] for a propensity design with another number of rows
    /// than the data, without columns or with a value that is not finite;
    /// [`Error::Invalid`] for a propensity design without a constant column;
    /// [`Error::Separation`] for a propensity model whose fitted
    /// probabilities are numerically 0 or 1; [`Error::Aliased`] for a
    /// propensity model, or an outcome model with its clever covariates,
    /// that has an aliased column; [`Error::Singular`] for an outcome model
    /// whose information cannot be inverted.
    pub fn fit_doubly_robust_data(
        &self,
        input: &GcomputationInput<'_>,
        propensity_design: MatRef<'_, f64>,
    ) -> core::result::Result<GcomputationFit, FitError<GcomputationFit, Error>> {
        let form = self.doubly_robust.unwrap_or(RegressionForm::Weighted);
        let fit = regression_dr_glm(
            input,
            propensity_design,
            self.family,
            form,
            &self.settings(),
        )?;
        Ok(self.finished(fit))
    }
}

impl Estimator for Gcomputation {
    type Fit = GcomputationFit;
    type Error = Error;

    fn fit(
        &self,
        data: &Table<'_>,
    ) -> core::result::Result<GcomputationFit, FitError<GcomputationFit, Error>> {
        Self::fit(self, data)
    }

    /// The fit with the resample counts multiplying the case weights.
    fn fit_resampled(
        &self,
        data: &Table<'_>,
        counts: &[u32],
    ) -> core::result::Result<GcomputationFit, FitError<GcomputationFit, Error>> {
        self.fit_counted(data, Some(counts))
    }
}

/// How the doubly robust form of [`Gcomputation`] uses the propensity model
/// in the outcome model.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum RegressionForm {
    /// The outcome model fitted with inverse probability weights.
    Weighted,
    /// The outcome model with the inverse propensities as covariates.
    CleverCovariates,
}

/// Standardised means and their contrast.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct GcomputationFit {
    estimand: Estimand,
    form: Option<RegressionForm>,
    contrast: Contrast,
    influence: Influence,
    coefficients: Vec<f64>,
    propensity: Option<Vec<f64>>,
    n: (usize, usize),
    covariance: Covariance,
    level: Level,
    diagnostics: Diagnostics,
    spec: Gcomputation,
    rows: Option<Vec<usize>>,
    subgroups: Vec<Subgroup>,
}

/// The standardised means within one level of the subgroups of
/// [`Gcomputation::by`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct Subgroup {
    level: String,
    contrast: Contrast,
    n: usize,
}

impl Subgroup {
    /// The level, as the column holds it.
    #[must_use]
    pub fn level(&self) -> &str {
        &self.level
    }

    /// The means within the level, their difference and their ratio, with
    /// the standard errors of [`GcomputationFit::contrast`].
    #[must_use]
    pub const fn contrast(&self) -> &Contrast {
        &self.contrast
    }

    /// The treated mean minus the control mean within the level.
    #[must_use]
    pub const fn difference(&self) -> &Estimate {
        &self.contrast.difference
    }

    /// The number of persons of the level in the population of the
    /// estimand with a positive weight.
    #[must_use]
    pub const fn n(&self) -> usize {
        self.n
    }
}

impl GcomputationFit {
    /// The standardised means within each level of the subgroups, in the
    /// natural order of the levels; empty without [`Gcomputation::by`].
    #[must_use]
    pub fn subgroups(&self) -> &[Subgroup] {
        &self.subgroups
    }
    /// The population of the means.
    #[must_use]
    pub const fn estimand(&self) -> &Estimand {
        &self.estimand
    }

    /// How the propensity model entered the outcome model, `None` for
    /// g-computation.
    #[must_use]
    pub fn form(&self) -> Option<&RegressionForm> {
        self.form.as_ref()
    }

    /// The influence functions of `mean1` (column 0) and `mean0` (column 1),
    /// per person on the per-unit scale, keyed by row, with the rule of the
    /// standard errors: `NoSmallSample` without clusters, `SmallSample` with
    /// them.
    #[must_use]
    pub const fn influence(&self) -> &Influence {
        &self.influence
    }

    /// The coefficients of the outcome model, one per column of the design,
    /// followed by those of the clever covariates, treated first.
    #[must_use]
    pub fn estimates(&self) -> &[f64] {
        &self.coefficients
    }

    /// The fitted propensity of each person, for the doubly robust forms.
    #[must_use]
    pub fn propensity(&self) -> Option<&[f64]> {
        self.propensity.as_deref()
    }
}

impl GcomputationFit {
    /// The mean outcome had everyone in the population been treated
    /// (`mean1`), had no one been (`mean0`), their difference and their
    /// ratio, the ratio with the delta-method standard error, its interval on
    /// the scale of the ratio and the p-value of a ratio of 1; `None` when
    /// `mean0` is 0.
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

    /// The specification that was fitted.
    #[must_use]
    pub const fn spec(&self) -> &Gcomputation {
        &self.spec
    }

    /// The rows of the table the persons are, when rows with a null were
    /// left out; `None` when every row was read.
    #[must_use]
    pub fn rows(&self) -> Option<&[usize]> {
        self.rows.as_deref()
    }
}

/// The table of the two means `mean1` and `mean0` on the outcome's scale,
/// with the influence-function covariance of [`GcomputationFit::influence`],
/// the only one the estimator has ([`VarianceKind::Robust`]).
impl Tidy for GcomputationFit {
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

impl Fitted for GcomputationFit {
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

impl core::fmt::Display for GcomputationFit {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let method = match self.form {
            None => "G-computation",
            Some(RegressionForm::Weighted) => "Doubly robust g-computation, weighted outcome model",
            Some(RegressionForm::CleverCovariates) => {
                "Doubly robust g-computation, clever covariates"
            }
        };
        let title = format!("{method}, {}", self.estimand);
        crate::fitted::display_contrast(f, &title, &self.contrast, &self.diagnostics)?;
        for group in &self.subgroups {
            writeln!(f)?;
            writeln!(
                f,
                "Within {} = {} (n = {})",
                self.spec.by.as_deref().unwrap_or("by"),
                group.level,
                group.n
            )?;
            match f.precision() {
                Some(d) => write!(f, "{:.d$}", group.contrast)?,
                None => write!(f, "{}", group.contrast)?,
            }
        }
        Ok(())
    }
}

/// The checked data of an estimator.
#[derive(Clone)]
struct Prepared<'a> {
    input: &'a GcomputationInput<'a>,
    omega: Vec<f64>,
    /// The target indicator `D` of each person.
    target: Vec<f64>,
    link: Link,
    variance_function: VarianceFunction,
}

fn prepare<'a>(
    input: &'a GcomputationInput<'a>,
    family: Family,
    opts: &Settings,
) -> Result<Prepared<'a>> {
    let n = input.treatment.len();
    if n == 0 {
        return Err(empty("treatment"));
    }
    check_estimand(opts.estimand)?;
    check_len("outcome", input.outcome.len(), n)?;
    check_finite("outcome", input.outcome)?;
    check_design("treated_design", input.treated_design, n)?;
    check_design("control_design", input.control_design, n)?;
    check_len(
        "control_design",
        input.control_design.ncols(),
        input.treated_design.ncols(),
    )?;
    if let Some(c) = input.cluster {
        check_len("cluster", c.len(), n)?;
    }
    let (link, variance_function) = canonical(family)?;
    let omega = case_weights("weight", input.weight, n)?;
    check_arms(&omega, input.treatment)?;
    let target: Vec<f64> = input
        .treatment
        .iter()
        .map(|&a| match opts.estimand {
            Estimand::Att => f64::from(u8::from(a)),
            Estimand::Atc => f64::from(u8::from(!a)),
            _ => 1.0,
        })
        .collect();
    if compensated(omega.iter().zip(&target).map(|(w, d)| w * d)) <= 0.0 {
        return Err(Error::invalid(
            "weight",
            "the target population has weight 0",
        ));
    }
    Ok(Prepared {
        input,
        omega,
        target,
        link,
        variance_function,
    })
}

/// The design each person was observed on: the row of `treated` for a
/// treated person and of `control` for a control.
fn observed(treated: MatRef<'_, f64>, control: MatRef<'_, f64>, treatment: &[bool]) -> Mat<f64> {
    Mat::from_fn(treated.nrows(), treated.ncols(), |i, j| {
        if treatment[i] {
            treated[(i, j)]
        } else {
            control[(i, j)]
        }
    })
}

/// The standardised means of a fitted outcome model, with what their
/// influence needs.
struct Standardised {
    theta: [f64; 2],
    /// The predictions under treatment and under control.
    mu: [Vec<f64>; 2],
    /// $w_i D_i (\mu_{a,i} - \hat\theta_a) / S$, $n \times 2$.
    terms: Mat<f64>,
    /// $G_\beta^\top$, $2 \times p$: the derivative of the means with respect to the
    /// outcome model's coefficients.
    derivative: Mat<f64>,
    /// $S = \sum w D$.
    size: f64,
}

/// The means of the predictions of `fit` on the designs `[treated, control]`
/// over the target, the one routine of every estimator of the module.
fn standardise(
    p: &Prepared<'_>,
    fit: &GlmFit,
    designs: [MatRef<'_, f64>; 2],
) -> Result<Standardised> {
    let n = p.omega.len();
    let model = Model::Outcome;
    let mu = [
        fit.mean_at(designs[0], None)
            .map_err(|e| Error::fit(model, e))?,
        fit.mean_at(designs[1], None)
            .map_err(|e| Error::fit(model, e))?,
    ];
    let size = compensated((0..n).map(|i| p.omega[i] * p.target[i]));
    let theta =
        [0, 1].map(|a| compensated((0..n).map(|i| p.omega[i] * p.target[i] * mu[a][i])) / size);
    let terms = Mat::from_fn(n, 2, |i, a| {
        p.omega[i] * p.target[i] * (mu[a][i] - theta[a]) / size
    });
    let k = designs[0].ncols();
    let derivative = Mat::from_fn(2, k, |a, j| {
        let x = designs[a];
        compensated(
            (0..n).map(|i| p.omega[i] * p.target[i] * (p.variance_function)(mu[a][i]) * x[(i, j)]),
        ) / size
    });
    Ok(Standardised {
        theta,
        mu,
        terms,
        derivative,
        size,
    })
}

fn finish(
    p: &Prepared<'_>,
    s: &Standardised,
    columns: &Columns,
    form: Option<RegressionForm>,
    coefficients: Vec<f64>,
    propensity: Option<Vec<f64>>,
    opts: &Settings,
) -> Result<GcomputationFit> {
    let n = p.omega.len();
    let cluster = p.input.cluster;
    let influence = influence(
        [columns.column(0), columns.column(1)],
        row_keys(0..n)?,
        rule(cluster.is_some()),
    )?;
    let clusters = clusters(cluster, n)?;
    let (contrast, covariance) =
        contrast_and_covariance(s.theta, &influence, clusters.as_ref(), opts.level)?;
    Ok(GcomputationFit {
        level: opts.level,
        estimand: opts.estimand,
        form,
        contrast,
        influence,
        coefficients,
        propensity,
        n: (n, p.omega.iter().filter(|&&w| w > 0.0).count()),
        covariance,
        diagnostics: Diagnostics::new(Acceptances::none()),
        // Replaced by the specification that fits it.
        spec: Gcomputation::new(opts.estimand, Family::Gaussian),
        rows: None,
        subgroups: Vec::new(),
    })
}

/// G-computation: the outcome model `family`, with its canonical link, fitted
/// with the case weights, and its predictions under each treatment averaged
/// over the population of the estimand, with the variance that accounts for
/// the estimation of the model.
///
/// # Errors
///
/// [`Error::Input`] for inputs of different lengths, no persons, a value that
/// is not finite and designs without columns or with different numbers of
/// columns; [`Error::Invalid`] for an outcome family other than the Gaussian,
/// binomial and Poisson, an estimand other than the ATE, ATT and ATC, an arm
/// without persons of positive weight and a target population of weight 0;
/// [`Error::Aliased`] for an outcome model with an aliased column,
/// [`Error::Fit`] for a response outside the support of the family and
/// [`Error::SearchFailed`] for a model that does not converge.
fn gcomputation_glm(
    input: &GcomputationInput<'_>,
    family: Family,
    opts: &Settings,
    groups: Option<&Groups>,
) -> Result<GcomputationFit> {
    let p = prepare(input, family, opts)?;
    let (x1, x0) = (input.treated_design, input.control_design);
    let x = observed(x1, x0, input.treatment);
    let model = Model::Outcome;
    let data = glm_data(x.as_ref(), input.outcome, Some(&p.omega), None, model)?;
    let glm = root_glm(family, p.link).policy(opts.policy);
    let (fit, beta) = fit_glm(&glm, &data, model)?;
    let outcome = fit_influence(&fit, &data, model)?;
    let standardised = |p: &Prepared<'_>| -> Result<(Standardised, Columns)> {
        let s = standardise(p, &fit, [x1, x0])?;
        let columns = corrected_influence(
            Mat::<f64>::identity(2, 2).as_ref(),
            s.terms.as_ref(),
            &[Correction::new(s.derivative.as_ref(), outcome.as_ref())],
        );
        Ok((s, columns))
    };
    let (s, columns) = standardised(&p)?;
    let mut result = finish(&p, &s, &columns, None, beta, None, opts)?;
    if let Some(groups) = groups {
        check_len("by", groups.codes.len(), p.omega.len())?;
        let n = p.omega.len();
        let cluster = clusters(input.cluster, n)?;
        for (code, level) in groups.labels.iter().enumerate() {
            let target: Vec<f64> = (0..n)
                .map(|i| {
                    if groups.codes[i] as usize == code {
                        p.target[i]
                    } else {
                        0.0
                    }
                })
                .collect();
            let positive = (0..n).filter(|&i| p.omega[i] * target[i] > 0.0).count();
            if positive == 0 {
                return Err(Error::invalid_at(
                    "by",
                    code,
                    "a level with no persons of positive weight in the population of the estimand",
                ));
            }
            let within = Prepared {
                target,
                ..p.clone()
            };
            let (s, columns) = standardised(&within)?;
            let influence = influence(
                [columns.column(0), columns.column(1)],
                row_keys(0..n)?,
                rule(input.cluster.is_some()),
            )?;
            let (contrast, _) =
                contrast_and_covariance(s.theta, &influence, cluster.as_ref(), opts.level)?;
            result.subgroups.push(Subgroup {
                level: level.clone(),
                contrast,
                n: positive,
            });
        }
    }
    Ok(result)
}

/// The subgroup of each person, coded from 0, and the label of each code.
struct Groups {
    codes: Vec<u32>,
    labels: Vec<String>,
}

impl Groups {
    /// The subgroups in the column `name` of `table`, in the natural order
    /// of their labels; a null is refused.
    fn read(table: &Table<'_>, name: &str) -> Result<Self> {
        let coded = Role::new("by", name).code(table, CodeOrder::Natural)?;
        if let Some(row) = coded.codes().first_null() {
            return Err(InputError::Missing {
                role: "by",
                name: name.to_owned(),
                row,
            }
            .into());
        }
        let labels = (0..coded.n_codes())
            .map(|code| {
                let code = u32::try_from(code).expect("codes are u32");
                coded
                    .label(code)
                    .map_or_else(String::new, |label| label.to_string())
            })
            .collect();
        Ok(Self {
            codes: coded.codes().values().to_vec(),
            labels,
        })
    }
}

/// The fitted logistic propensity model, its predictions and the influence
/// functions of its coefficients.
struct Propensity {
    e: Vec<f64>,
    influence: Mat<f64>,
}

fn propensity(p: &Prepared<'_>, z: MatRef<'_, f64>, policy: FitPolicy) -> Result<Propensity> {
    let n = p.omega.len();
    check_design("propensity_design", z, n)?;
    check_intercept("propensity_design", z)?;
    let a: Vec<f64> = p
        .input
        .treatment
        .iter()
        .map(|&t| f64::from(u8::from(t)))
        .collect();
    let model = Model::Propensity;
    let data = glm_data(z, &a, Some(&p.omega), None, model)?;
    let glm = root_glm(Family::Binomial, Link::Logit).policy(policy);
    let (fit, _) = fit_glm(&glm, &data, model)?;
    let e = fit.mean_at(z, None).map_err(|e| Error::fit(model, e))?;
    check_separation(&e)?;
    let influence = fit_influence(&fit, &data, model)?;
    Ok(Propensity { e, influence })
}

/// `a b`, for `a` of `r x k` and `b` of `k x c`, each entry a compensated sum.
fn product(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Mat<f64> {
    Mat::from_fn(a.nrows(), b.ncols(), |r, c| {
        compensated((0..a.ncols()).map(|k| a[(r, k)] * b[(k, c)]))
    })
}

/// The derivative of the propensity's inverse-weight covariate of an arm with
/// respect to the logistic model's linear predictor,
/// $e (1 - e) \thinspace \partial h / \partial e$: $-(1 - e) / e$ for $1 / e$
/// and $(1 - e) / e$, and $e / (1 - e)$ for $1 / (1 - e)$ and $e / (1 - e)$.
fn covariate_slope(treated: bool, e: f64) -> f64 {
    if treated {
        -(1.0 - e) / e
    } else {
        e / (1.0 - e)
    }
}

/// The value of the clever covariate of the arm `treated` for a person with
/// propensity `e`, under that arm's treatment, for the estimand; `None` when
/// the estimand's target is that arm, whose covariate is its indicator.
fn clever_value(estimand: Estimand, treated: bool, e: f64) -> Option<f64> {
    match (estimand, treated) {
        (Estimand::Att, true) | (Estimand::Atc, false) => None,
        (Estimand::Atc, true) => Some((1.0 - e) / e),
        (Estimand::Att, false) => Some(e / (1.0 - e)),
        (_, true) => Some(1.0 / e),
        (_, false) => Some(1.0 / (1.0 - e)),
    }
}

/// The doubly robust standardised means: the outcome model fitted with the
/// inverse probability weights of the estimand, or with the inverse
/// propensities as clever covariates, from a logistic propensity model of
/// the treatment on `propensity_design`, with the variance of the stacked
/// estimating equations of both models.
///
/// The outcome design should span the treatment indicator, as one with an
/// intercept and a treatment column does; see the
/// [module documentation](self).
///
/// # Errors
///
/// Those of [`gcomputation_glm`]; [`Error::Input`] for a propensity design
/// with another number of rows than the data, without columns or with a value
/// that is not finite; [`Error::Invalid`] for a propensity design without a
/// constant column; [`Error::Separation`] for a propensity model whose fitted
/// probabilities are numerically 0 or 1; [`Error::Aliased`] for a propensity
/// model, or an outcome model with its clever covariates, that has an aliased
/// column; [`Error::Singular`] for an outcome model whose information cannot
/// be inverted.
fn regression_dr_glm(
    input: &GcomputationInput<'_>,
    propensity_design: MatRef<'_, f64>,
    family: Family,
    form: RegressionForm,
    opts: &Settings,
) -> Result<GcomputationFit> {
    let p = prepare(input, family, opts)?;
    let n = p.omega.len();
    let z = propensity_design;
    let q = z.ncols();
    let ps = propensity(&p, z, opts.policy)?;
    let (x1, x0) = (input.treated_design, input.control_design);
    let glm = root_glm(family, p.link).policy(opts.policy);
    let model = Model::Outcome;
    let treatment = input.treatment;
    let identity = Mat::<f64>::identity(2, 2);
    match form {
        RegressionForm::Weighted => {
            let x = observed(x1, x0, treatment);
            let (w, kappa): (Vec<f64>, Vec<f64>) = (0..n)
                .map(|i| treatment_weight(opts.estimand, treatment[i], ps.e[i]))
                .unzip();
            let total: Vec<f64> = (0..n).map(|i| p.omega[i] * w[i]).collect();
            let data = glm_data(x.as_ref(), input.outcome, Some(&total), None, model)?;
            let (fit, beta) = fit_glm(&glm, &data, model)?;
            let outcome = fit_influence(&fit, &data, model)?;
            let s = standardise(&p, &fit, [x1, x0])?;
            // H^-1 sum_j U_j dlog_j' = sum_j IF_beta,j kappa_j z_j'.
            let k = x.ncols();
            let shift = Mat::from_fn(k, q, |a, b| {
                compensated((0..n).map(|j| outcome[(j, a)] * kappa[j] * z[(j, b)]))
            });
            let through = product(s.derivative.as_ref(), shift.as_ref());
            let columns = corrected_influence(
                identity.as_ref(),
                s.terms.as_ref(),
                &[
                    Correction::new(s.derivative.as_ref(), outcome.as_ref()),
                    Correction::new(through.as_ref(), ps.influence.as_ref()),
                ],
            );
            finish(&p, &s, &columns, Some(form), beta, Some(ps.e), opts)
        }
        RegressionForm::CleverCovariates => clever(&p, &glm, &ps, z, form, opts, identity.as_ref()),
    }
}

/// [`regression_dr_glm`] with the clever covariates.
fn clever(
    p: &Prepared<'_>,
    glm: &Glm,
    ps: &Propensity,
    z: MatRef<'_, f64>,
    form: RegressionForm,
    opts: &Settings,
    identity: MatRef<'_, f64>,
) -> Result<GcomputationFit> {
    let input = p.input;
    let n = p.omega.len();
    let (q, k) = (z.ncols(), input.treated_design.ncols());
    let treatment = input.treatment;
    let estimand = opts.estimand;
    // The arms that have a covariate, treated first, and its column.
    let arms: Vec<bool> = [true, false]
        .into_iter()
        .filter(|&arm| clever_value(estimand, arm, 0.5).is_some())
        .collect();
    let width = k + arms.len();
    // The designs under treatment and under control, and the observed one.
    let extend = |x: MatRef<'_, f64>, under: Option<bool>| {
        Mat::from_fn(n, width, |i, j| {
            if j < k {
                return x[(i, j)];
            }
            let arm = arms[j - k];
            let on = under.unwrap_or(treatment[i]) == arm;
            if on {
                clever_value(estimand, arm, ps.e[i]).unwrap_or(0.0)
            } else {
                0.0
            }
        })
    };
    let x1 = extend(input.treated_design, Some(true));
    let x0 = extend(input.control_design, Some(false));
    let x = observed(x1.as_ref(), x0.as_ref(), treatment);
    let model = Model::Outcome;
    let data = glm_data(x.as_ref(), input.outcome, Some(&p.omega), None, model)?;
    let (fit, beta) = fit_glm(glm, &data, model)?;
    let outcome = fit_influence(&fit, &data, model)?;
    let s = standardise(p, &fit, [x1.as_ref(), x0.as_ref()])?;
    // The derivative of each person's linear predictor with respect to the
    // propensity's, `g_i`, and of each clever column, per unit of z_i.
    let slope = |i: usize, arm: bool| covariate_slope(arm, ps.e[i]);
    let column_slope = |i: usize, c: usize| -> f64 {
        let arm = arms[c];
        if treatment[i] == arm {
            slope(i, arm)
        } else {
            0.0
        }
    };
    let g: Vec<f64> = (0..n)
        .map(|i| {
            (0..arms.len())
                .map(|c| beta[k + c] * column_slope(i, c))
                .sum::<f64>()
        })
        .collect();
    let working = &fit.working_weights();
    let residual: Vec<f64> = (0..n).map(|i| input.outcome[i] - fit.fitted()[i]).collect();
    // B_gamma = sum_i [w_i r_i d x_i / d gamma - W_i x_i g_i z_i'], k + c x q.
    let b_gamma = Mat::from_fn(width, q, |a, b| {
        compensated((0..n).map(|i| {
            let direct = if a >= k {
                p.omega[i] * residual[i] * column_slope(i, a - k) * z[(i, b)]
            } else {
                0.0
            };
            direct - working[i] * x[(i, a)] * g[i] * z[(i, b)]
        }))
    });
    let information = weighted_gram(x.as_ref(), working).map_err(|e| Error::linalg(model, e))?;
    let h_inverse = inverse(information.as_ref(), &Attempt::SYMMETRIC)
        .map_err(|_| Error::Singular { model })?
        .x;
    let shift = product(h_inverse.as_ref(), b_gamma.as_ref());
    // The direct derivative of the means: the covariate of arm `a` under
    // treatment `a`.
    let mut through = product(s.derivative.as_ref(), shift.as_ref());
    for (c, &arm) in arms.iter().enumerate() {
        let a = usize::from(!arm);
        for b in 0..q {
            through[(a, b)] += compensated((0..n).map(|i| {
                p.omega[i]
                    * p.target[i]
                    * (p.variance_function)(s.mu[a][i])
                    * beta[k + c]
                    * slope(i, arm)
                    * z[(i, b)]
            })) / s.size;
        }
    }
    let columns = corrected_influence(
        identity,
        s.terms.as_ref(),
        &[
            Correction::new(s.derivative.as_ref(), outcome.as_ref()),
            Correction::new(through.as_ref(), ps.influence.as_ref()),
        ],
    );
    finish(p, &s, &columns, Some(form), beta, Some(ps.e.clone()), opts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use epistat_kernels::math;

    #[test]
    fn clever_values_follow_the_estimand() {
        assert_eq!(clever_value(Estimand::Ate, true, 0.25), Some(4.0));
        assert_eq!(clever_value(Estimand::Ate, false, 0.75), Some(4.0));
        assert_eq!(clever_value(Estimand::Att, true, 0.25), None);
        assert_eq!(clever_value(Estimand::Att, false, 0.5), Some(1.0));
        assert_eq!(clever_value(Estimand::Atc, true, 0.5), Some(1.0));
        assert_eq!(clever_value(Estimand::Atc, false, 0.5), None);
    }

    #[test]
    fn slopes_are_derivatives_of_the_covariates() {
        // e (1 - e) dh/de by central differences in the linear predictor.
        let expit = |t: f64| math::expit(t);
        for (estimand, arm) in [
            (Estimand::Ate, true),
            (Estimand::Ate, false),
            (Estimand::Att, false),
            (Estimand::Atc, true),
        ] {
            let eta = 0.3;
            let h = 1e-6;
            let value = |t: f64| clever_value(estimand, arm, expit(t)).unwrap();
            let numeric = (value(eta + h) - value(eta - h)) / (2.0 * h);
            let exact = covariate_slope(arm, expit(eta));
            assert!((numeric - exact).abs() < 1e-8, "{estimand} {arm}");
        }
    }
}
