//! Weights from the generalised propensity score, for a treatment with several
//! levels (Imbens 2000) or a continuous treatment (Hirano and Imbens 2004;
//! Robins, Hernán and Brumback 2000), with outcome estimates whose variance
//! accounts for the estimation of the weights, and balance diagnostics.
//!
//! # Weights
//!
//! A treatment with levels $0, \dots, K - 1$ has the generalised propensity
//! score $p_k(x) = \Pr(A = k \mid x)$ from a multinomial logistic model on the
//! design $x$, fitted by maximum likelihood with the sample weights $s$. The
//! weight of a person with level $a$ is
//!
//! $$
//! \begin{aligned}
//! &\text{ATE:} && w = 1 / p_a(x) \cr
//! &\text{ATT, focal level } f\text{:} && w = p_f(x) / p_a(x), \quad 1 \text{ in the focal level} \cr
//! &\text{stabilised:} && w \text{ times } \pi_a, \quad \pi_a = \textstyle\sum s \thinspace \mathbf{1}(A = a) / \sum s
//! \end{aligned}
//! $$
//!
//! A continuous treatment has the normal linear model
//! $A \mid x \sim N(x^\top b, s^2)$, fitted by weighted least squares with
//! $s^2 = \sum s r^2 / \sum s$, and the stabilised weight
//!
//! $$
//! w = \frac{\phi((A - m) / t) / t}{\phi((A - x^\top b) / s) / s}
//! $$
//!
//! with the marginal normal density of the treatment in the numerator, $m$ and
//! $t^2$ the weighted mean and variance ($\sum s$ divisor), and $\phi$ the
//! standard normal density. The weights are those of `WeightIt` with `method =
//! "glm"` for a multi-category treatment. For a continuous treatment `WeightIt`
//! 2 takes the numerator as the average of the conditional densities, read
//! from a grid and a spline; the marginal normal density here is that of
//! Robins, Hernán and Brumback (2000) and of `WeightIt` before version 1.
//!
//! # Variance
//!
//! The outcome estimates, a weighted least squares or generalised linear model
//! with the weights `s w`, have the influence functions of the stacked
//! estimating equations of the weight model and the outcome model, as in
//! [`crate::balancing`]: $\mathrm{IF}_ i = H^{-1} (U_i + B \phi_i)$ with
//! $B = \sum_j U_j \thinspace \partial \log w_j^\top$. The parameters $\phi$ of
//! the weights and the derivatives of the log weights are, for the
//! multinomial model with coefficients $b_k$, $k = 1, \dots, K - 1$, and with
//! stabilised weights the shares $\pi_k$,
//!
//! $$
//! \begin{aligned}
//! \partial \log w / \partial b_k &= -(\mathbf{1}(a = k) - p_k) x && \text{(ATE)} \cr
//! \partial \log w / \partial b_k &= (\mathbf{1}(f = k) - \mathbf{1}(a = k)) x && \text{(ATT, } a \ne f\text{)} \cr
//! \partial \log w / \partial \pi_k &= \mathbf{1}(a = k) / \pi_k &&
//! \end{aligned}
//! $$
//!
//! and for the normal model with the parameters $b$, $s^2$, $m$ and $t^2$
//!
//! $$
//! \begin{aligned}
//! \partial \log w / \partial b &= -(A - x^\top b) x / s^2 \cr
//! \partial \log w / \partial s^2 &= \bigl(1 - (A - x^\top b)^2 / s^2\bigr) / (2 s^2) \cr
//! \partial \log w / \partial m &= (A - m) / t^2 \cr
//! \partial \log w / \partial t^2 &= \bigl((A - m)^2 / t^2 - 1\bigr) / (2 t^2)
//! \end{aligned}
//! $$
//!
//! with the influence functions of maximum likelihood for $b$ and those of
//! weighted means for $\pi$, $s^2$, $m$ and $t^2$. For the multinomial model
//! these are formed one person at a time from the design and the fitted
//! probabilities, $\phi_i = G t_i$ with $t_i$ the person's scores and level
//! terms and $G = \operatorname{diag}(\operatorname{Cov} b, I)$, so that
//! $B \phi_i = (B G) t_i$ and no matrix with a row per person is kept. The
//! variance and its rule are those of [`crate::balancing`]: `WeightIt`'s
//! `glm_weightit` with `vcov = "asympt"`, clustered with the factor
//! $G / (G - 1)$.
//!
//! # Balance
//!
//! [`GpsWeights::balance`] gives, for each covariate, a statistic before and
//! after weighting, both with the sample weights. For a treatment with levels
//! it is the largest standardised difference between the weighted means of
//! two levels, the difference divided by $\sqrt{\operatorname{mean}_ k v_k}$
//! with $v_k$ the variance of the covariate in level $k$ before weighting
//! ($\sum s$ divisor).
//! For a continuous treatment it is the weighted correlation of the treatment
//! and the covariate. Both are 0 under exact balance.
//!
//! # Edge cases
//!
//! A level without persons of positive weight, a design without an intercept,
//! a multinomial fit that does not converge or has a probability numerically
//! 0 or 1, and a treatment that the model predicts exactly are errors. The
//! weights are not truncated.
//!
//! # References
//!
//! 1. Imbens GW. The role of the propensity score in estimating dose-response
//!    functions. Biometrika. 2000;87(3):706-10.
//! 2. Hirano K, Imbens GW. The propensity score with continuous treatments. In:
//!    Gelman A, Meng XL, editors. Applied Bayesian Modeling and Causal
//!    Inference from Incomplete-Data Perspectives. Chichester: Wiley; 2004.
//!    p. 73-84.
//! 3. Robins JM, Hernán MA, Brumback B. Marginal structural models and causal
//!    inference in epidemiology. Epidemiology. 2000;11(5):550-60.
//! 4. McCaffrey DF, Griffin BA, Almirall D, Slaughter ME, Ramchand R, Burgette
//!    LF. A tutorial on propensity score estimation for multiple treatments
//!    using generalized boosted models. Stat Med. 2013;32(19):3388-414.
//! 5. Greifer N. WeightIt: weighting for covariate balance in observational
//!    studies. R package, version 2.1.0.

use epistat_core::role::Role;
use epistat_core::{
    Acceptances, CaseWeights, CodeOrder, Diagnostics, Estimand, Estimator, FitError, FitPolicy,
    Fitted, Glance, Level, Missing, Stabilisation, Table, Weights,
};
use epistat_glm::engine::MultinomData;
use epistat_glm::{Family, Glm, Link, Multinom};
use epistat_kernels::math;
use epistat_linalg::design::{Intercept, Terms};
use epistat_linalg::{Mat, MatRef};
use epistat_stats::sum::Compensated;

use crate::balancing::{
    GroupSummary, WeightVariance, WeightedRegression, summarise, summarise_levels,
};
use crate::bind::{Kept, WeightRole, columns, design, numeric, outcome_column, required};
use crate::error::{Error, Model, Result, empty};
use crate::shared::{
    case_weights, check_design, check_finite, check_intercept, check_len, compensated, fit_glm,
    glm_data,
};
use crate::stack::{
    Nuisance, NuisanceRef, NuisanceRows, fit_influence_into, weighted_glm, weighted_regression,
};

/// The treatment of [`Gps::fit_data`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy)]
pub enum GpsTreatment<'a> {
    /// A treatment with levels `0, ..., K - 1`, `K` at least 2.
    Levels(&'a [usize]),
    /// A continuous treatment.
    Continuous(&'a [f64]),
}

/// The data of [`Gps::fit_data`].
#[derive(Debug, Clone, Copy)]
pub struct GpsInput<'a> {
    /// The treatment.
    pub treatment: GpsTreatment<'a>,
    /// The design of the treatment model, one row per person, with an
    /// intercept column.
    pub design: MatRef<'a, f64>,
    /// Sample weights, 1 for each person when `None`.
    pub weight: Option<CaseWeights<'a>>,
}

/// The data of [`GpsOutcome::fit_data`].
#[derive(Debug, Clone, Copy)]
pub struct GpsOutcomeInput<'a> {
    /// The outcome, one per person the weights were fitted to.
    pub outcome: &'a [f64],
    /// The design of the model, one row per person: the treatment and, for a
    /// conditional effect, covariates, with an intercept column.
    pub design: MatRef<'a, f64>,
    /// The cluster of each person; every person their own cluster when
    /// `None`.
    pub cluster: Option<&'a [u32]>,
}

/// What the estimator does besides the data, as the specification gives it.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GpsOptions {
    /// The population the weights refer to: [`Estimand::Ate`], or
    /// [`Estimand::Att`] with a focal level. A continuous treatment has the
    /// ATE only.
    pub estimand: Estimand,
    /// The focal level of [`Estimand::Att`].
    pub focal: Option<usize>,
    /// Whether the weights of a treatment with levels are multiplied by the
    /// proportion of the person's level. The weights of a continuous
    /// treatment are always stabilised.
    pub stabilise: bool,
    /// The controls of the multinomial fit, and what it accepts: a fit that
    /// did not converge or whose classes the covariates separate is refused
    /// unless its policy accepts it.
    pub multinom: Multinom,
}

/// The population of GPS weights: everyone, or the persons at a focal
/// level of the treatment.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum GpsEstimand {
    /// The average effect in the population, the only one of a continuous
    /// treatment.
    Ate,
    /// The average effect among the persons at the focal level, named by
    /// its label as the treatment column holds it. In
    /// [`Gps::fit_data`], whose levels are numbers from 0, the label is
    /// that number.
    Att(String),
}

/// Whether the treatment of [`Gps`] has levels or is continuous.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum GpsTreatmentKind {
    /// Levels, coded in their natural order: integers, text or a factor,
    /// modelled by multinomial logistic regression.
    #[default]
    Levels,
    /// A number, modelled by a normal linear model.
    Continuous,
}

epistat_core::spec! {
    /// Weights from the generalised propensity score, as
    /// `WeightIt::weightit(method = "glm")` with a factor or numeric
    /// treatment: the treatment and sample weights by name, the terms of the
    /// treatment model, and the population of the weights.
    ///
    /// [`fit`](Self::fit) builds the design from the terms with an
    /// intercept, fits a multinomial logistic model for a treatment with
    /// levels or a normal linear model for a continuous one, and weights
    /// each person by the inverse of the density of the treatment received,
    /// as the module documentation describes.
    ///
    /// ```
    /// use epistat_causal::gps::{Gps, GpsEstimand};
    /// use epistat_core::{FitPolicy, Table};
    /// use epistat_linalg::design::Terms;
    ///
    /// let n = 300;
    /// let x: Vec<f64> = (0..n).map(|i| ((i * 37) % 100) as f64 / 50.0 - 1.0).collect();
    /// let a: Vec<i32> = (0..n).map(|i| ((i * 7 + usize::from(x[i] > 0.0)) % 3) as i32).collect();
    /// let cohort = Table::builder().col("x", &x).col("drug", &a).build()?;
    /// let weights = Gps::new(GpsEstimand::Ate)
    ///     .treatment("drug")
    ///     .terms(Terms::new().numeric("x"))
    ///     .nuisance_policy(FitPolicy::strict().accept_non_convergence())
    ///     .fit(&cohort)?;
    /// assert_eq!(weights.groups().len(), 3);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct Gps {
        required {
            /// The population the weights refer to: the ATE, or the ATT of a
            /// focal level of a treatment with levels.
            estimand / get_estimand: GpsEstimand, r "estimand";
        }
        optional {
            /// The covariates of the treatment model.
            terms / get_terms: Terms as into = Terms::new(), r "formula";
            /// Whether the treatment has levels, the default, or is
            /// continuous.
            kind / get_kind: GpsTreatmentKind = GpsTreatmentKind::Levels, r _;
            /// Whether the weights of a treatment with levels are multiplied
            /// by the proportion of the person's level
            /// ([`Stabilisation::Marginal`]). The weights of a continuous
            /// treatment are always stabilised.
            stabilisation / get_stabilisation: Stabilisation = Stabilisation::None, r "stabilize";
            /// What the multinomial treatment model accepts of a fit it
            /// flags: non-convergence and separation are refused unless
            /// accepted here.
            nuisance_policy / get_nuisance_policy: FitPolicy = FitPolicy::strict(), r _;
            /// The level of the intervals of the outcome estimates that use
            /// the weights.
            level / get_level: Level = Level::P95, r _;
            /// What a null in a column a role or term reads does: refused by
            /// default, or with [`Missing::DropRows`] its row left out and
            /// counted in the diagnostics.
            missing / get_missing: Missing = Missing::Error, r "na.action";
        }
        maybe {
            /// The column of the treatment.
            treatment / get_treatment: String as into, r "formula";
            /// The column of the sample weights and what they mean;
            /// frequency weights are refused.
            weights / get_weights: Weights as into, r "s.weights";
        }
    }
}

impl Gps {
    fn options(&self, focal: Option<usize>) -> GpsOptions {
        GpsOptions {
            estimand: match self.estimand {
                GpsEstimand::Ate => Estimand::Ate,
                GpsEstimand::Att(_) => Estimand::Att,
            },
            focal,
            stabilise: self.stabilisation == Stabilisation::Marginal,
            multinom: Multinom::new().policy(self.nuisance_policy),
        }
    }

    /// Fits the treatment model to `data`, the treatment and sample weights
    /// read from the columns the specification names and the design built
    /// from its terms with an intercept, and weights the persons.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with [`Error::Input`] for a role not set, a
    /// column missing or of a kind its role cannot read and a null unless
    /// [`Missing::DropRows`] is set; [`Error::Invalid`] for a focal level the
    /// treatment does not have; [`Error::Linalg`] for a design that cannot
    /// be built; [`Error::Unsupported`] for frequency weights; and the
    /// errors of [`fit_data`](Self::fit_data).
    pub fn fit(
        &self,
        data: &Table<'_>,
    ) -> core::result::Result<GpsWeights, FitError<GpsWeights, Error>> {
        self.fit_counted(data, None)
    }

    fn fit_counted(
        &self,
        data: &Table<'_>,
        counts: Option<&[u32]>,
    ) -> core::result::Result<GpsWeights, FitError<GpsWeights, Error>> {
        let treatment = required("treatment", self.treatment.as_deref())?;
        let read = columns(&[Some(treatment)], self.weights.as_ref(), &[&self.terms]);
        let kept = Kept::of(data, &read, self.missing, counts)?;
        let table = kept.table(data);
        let x = design(table, &self.terms, Intercept::Included, Model::Propensity)?;
        let weights = WeightRole::read(table, self.weights.as_ref(), kept.counts(counts))?;
        let sample_weight = weights.case_weights()?;
        let mut fit = match self.kind {
            GpsTreatmentKind::Levels => {
                let coded = Role::new("treatment", treatment)
                    .code(table, CodeOrder::Natural)
                    .map_err(Error::from)?;
                let levels: Vec<usize> =
                    coded.codes().values().iter().map(|&c| c as usize).collect();
                let focal = match &self.estimand {
                    GpsEstimand::Ate => None,
                    GpsEstimand::Att(label) => Some(
                        (0..coded.n_codes())
                            .find(|&k| {
                                u32::try_from(k)
                                    .ok()
                                    .and_then(|k| coded.label(k))
                                    .is_some_and(|l| l.to_string() == *label)
                            })
                            .ok_or_else(|| {
                                Error::invalid(
                                    "estimand",
                                    "the focal level is not a level of the treatment",
                                )
                            })?,
                    ),
                };
                let input = GpsInput {
                    treatment: GpsTreatment::Levels(&levels),
                    design: x.x(),
                    weight: sample_weight,
                };
                self.finished(gps_weights(&input, &self.options(focal))?)
            }
            GpsTreatmentKind::Continuous => {
                let a = numeric(table, "treatment", treatment)?;
                let input = GpsInput {
                    treatment: GpsTreatment::Continuous(a.values()),
                    design: x.x(),
                    weight: sample_weight,
                };
                self.fit_data(&input)?
            }
        };
        fit.diagnostics = kept.record(fit.diagnostics);
        fit.rows = kept.rows().map(<[usize]>::to_vec);
        Ok(fit)
    }

    /// The weights for the treatment and design of `input`, the engine of
    /// [`fit`](Self::fit). The specification's roles, terms and kind are not
    /// read; the focal level of [`GpsEstimand::Att`] is the level's number.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with [`Error::Input`] for inputs of different
    /// lengths, no persons and a value that is not finite;
    /// [`Error::Invalid`] for fewer than two levels, a level without persons
    /// of positive weight, a design without an intercept, a focal level that
    /// is not a level's number, and a continuous treatment with the ATT;
    /// [`Error::SearchFailed`] and [`Error::Separation`] for a multinomial fit
    /// that does not converge or has a probability numerically 0 or 1;
    /// [`Error::Aliased`] and [`Error::Fit`] for a treatment model that has
    /// an aliased column or does not fit.
    pub fn fit_data(
        &self,
        input: &GpsInput<'_>,
    ) -> core::result::Result<GpsWeights, FitError<GpsWeights, Error>> {
        let focal = match &self.estimand {
            GpsEstimand::Ate => None,
            GpsEstimand::Att(label) => Some(label.parse::<usize>().map_err(|_| {
                Error::invalid("estimand", "the focal level is not a level's number")
            })?),
        };
        Ok(self.finished(gps_weights(input, &self.options(focal))?))
    }

    fn finished(&self, mut fit: GpsWeights) -> GpsWeights {
        fit.level = self.level;
        fit.diagnostics = Diagnostics::new(Acceptances::none().with_policy(self.nuisance_policy));
        fit.spec = Some(self.clone());
        fit
    }
}

impl Estimator for Gps {
    type Fit = GpsWeights;
    type Error = Error;

    fn fit(
        &self,
        data: &Table<'_>,
    ) -> core::result::Result<GpsWeights, FitError<GpsWeights, Error>> {
        Self::fit(self, data)
    }

    /// The fit with the resample counts multiplying the sample weights.
    fn fit_resampled(
        &self,
        data: &Table<'_>,
        counts: &[u32],
    ) -> core::result::Result<GpsWeights, FitError<GpsWeights, Error>> {
        self.fit_counted(data, Some(counts))
    }
}

impl GpsWeights {
    /// The specification the weights were fitted under.
    #[must_use]
    pub fn spec(&self) -> Option<&Gps> {
        self.spec.as_ref()
    }

    /// The rows of the table the fit used, when rows with a null were left
    /// out; `None` when every row was used.
    #[must_use]
    pub fn rows(&self) -> Option<&[usize]> {
        self.rows.as_deref()
    }
}

impl Fitted for GpsWeights {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        let s = &self.sample_weight;
        Glance::new(s.len(), s.iter().filter(|&&w| w > 0.0).count())
    }

    /// One row per person: `weight` and `sample_weight`.
    fn to_table(&self) -> Table<'static> {
        crate::fitted::weights_table(&self.weights, &self.sample_weight, None)
    }
}

impl core::fmt::Display for GpsWeights {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let names: Vec<String> = if self.levels.is_some() {
            (0..self.groups.len())
                .map(|k| format!("level {k}"))
                .collect()
        } else {
            vec!["everyone".to_owned()]
        };
        let groups: Vec<(&str, GroupSummary)> = names
            .iter()
            .map(String::as_str)
            .zip(self.groups.iter().copied())
            .collect();
        let estimand = self.spec.as_ref().map_or_else(
            || "estimand".to_owned(),
            |spec| match spec.get_estimand() {
                GpsEstimand::Ate => "ATE".to_owned(),
                GpsEstimand::Att(level) => format!("ATT of level {level}"),
            },
        );
        crate::fitted::display_weights(
            f,
            "Generalised propensity score weights",
            &estimand,
            &groups,
            &self.diagnostics,
        )
    }
}

/// The balance of one covariate before and after weighting; `None` where the
/// statistic is undefined, as for a covariate without variation.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CovariateBalance {
    pub(crate) before: Option<f64>,
    pub(crate) after: Option<f64>,
}

impl CovariateBalance {
    /// The statistic with the sample weights only.
    #[must_use]
    pub const fn before(&self) -> Option<f64> {
        self.before
    }

    /// The statistic with the weights.
    #[must_use]
    pub const fn after(&self) -> Option<f64> {
        self.after
    }
}

/// The weights of [`Gps`] and what the variance of the estimates that
/// use them needs.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct GpsWeights {
    weights: Vec<f64>,
    sample_weight: Vec<f64>,
    levels: Option<Vec<usize>>,
    continuous: Option<Vec<f64>>,
    groups: Vec<GroupSummary>,
    coefficients: Vec<f64>,
    sigma: Option<f64>,
    nuisance: GpsNuisance,
    pub(crate) level: Level,
    diagnostics: Diagnostics,
    rows: Option<Vec<usize>>,
    spec: Option<Gps>,
}

impl GpsWeights {
    /// The weight of each person, to be multiplied with the sample weight.
    #[must_use]
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// The sample weight of each person, 1 when none was given.
    #[must_use]
    pub fn sample_weight(&self) -> &[f64] {
        &self.sample_weight
    }

    /// The summary of the weights of each level, or of all persons for a
    /// continuous treatment.
    #[must_use]
    pub fn groups(&self) -> &[GroupSummary] {
        &self.groups
    }

    /// The coefficients of the treatment model: those of the levels after the
    /// first, level by level, or those of the normal linear model.
    #[must_use]
    pub fn treatment_coefficients(&self) -> &[f64] {
        &self.coefficients
    }

    /// The residual standard deviation `s` of the normal linear model of a
    /// continuous treatment.
    #[must_use]
    pub const fn sigma(&self) -> Option<f64> {
        self.sigma
    }

    /// A weighted least squares regression of `outcome` on `design` with the
    /// weights `s w`, a marginal structural model when the design holds the
    /// treatment, and the covariance of its influence functions, clustered
    /// when clusters are given.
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
        self.with_nuisance(|nuisance| {
            weighted_regression(
                &self.sample_weight,
                &self.weights,
                nuisance,
                outcome,
                design,
                cluster,
                variance,
                self.level,
            )
        })
    }

    /// A generalised linear model of `outcome` on `design`, `family`
    /// Gaussian, binomial or Poisson with its canonical link, fitted with the
    /// weights `s w`, and the covariance of its influence functions.
    ///
    /// # Errors
    ///
    /// Those of [`GpsWeights::weighted_regression`]; [`Error::Invalid`] for
    /// another family, and the errors of the fit.
    pub fn weighted_glm(
        &self,
        outcome: &[f64],
        design: MatRef<'_, f64>,
        family: Family,
        cluster: Option<&[u32]>,
        variance: WeightVariance,
    ) -> Result<WeightedRegression> {
        self.with_nuisance(|nuisance| {
            weighted_glm(
                &self.sample_weight,
                &self.weights,
                nuisance,
                outcome,
                design,
                family,
                cluster,
                variance,
                self.level,
                FitPolicy::strict(),
            )
        })
    }

    /// The balance of each column of `covariates` before and after weighting,
    /// the statistics of the module documentation.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for covariates of another number of rows or a value
    /// that is not finite.
    pub fn balance(&self, covariates: MatRef<'_, f64>) -> Result<Vec<CovariateBalance>> {
        let n = self.weights.len();
        check_len("covariates", covariates.nrows(), n)?;
        crate::shared::finite_design("covariates", covariates)?;
        let s = &self.sample_weight;
        let after: Vec<f64> = (0..n).map(|i| s[i] * self.weights[i]).collect();
        Ok((0..covariates.ncols())
            .map(|j| {
                let x: Vec<f64> = (0..n).map(|i| covariates[(i, j)]).collect();
                match (&self.levels, &self.continuous) {
                    (Some(levels), _) => {
                        let k = self.groups.len();
                        let scale = pooled_sd(&x, levels, k, s);
                        CovariateBalance {
                            before: scale.and_then(|d| largest_difference(&x, levels, k, s, d)),
                            after: scale.and_then(|d| largest_difference(&x, levels, k, &after, d)),
                        }
                    }
                    (None, Some(a)) => CovariateBalance {
                        before: correlation(a, &x, s),
                        after: correlation(a, &x, &after),
                    },
                    (None, None) => CovariateBalance {
                        before: None,
                        after: None,
                    },
                }
            })
            .collect())
    }
}

epistat_core::spec! {
    /// The outcome model fitted with the weights of [`Gps`], as
    /// `WeightIt::glm_weightit(y ~ a, weightit = W)`: the outcome and
    /// clusters by name, the terms of the model and its family.
    ///
    /// [`fit`](Self::fit) builds the design from the terms with an
    /// intercept on the rows the weights were fitted to, and fits the model
    /// with [`GpsWeights::weighted_glm`], the variance that of the stacked
    /// estimating equations of the treatment model and the outcome model.
    /// The coefficients are named by the terms.
    ///
    /// ```
    /// use epistat_causal::Family;
    /// use epistat_causal::gps::{Gps, GpsEstimand, GpsOutcome};
    /// use epistat_core::{FitPolicy, Table, Tidy};
    /// use epistat_linalg::design::Terms;
    ///
    /// let n = 300;
    /// let x: Vec<f64> = (0..n).map(|i| ((i * 37) % 100) as f64 / 50.0 - 1.0).collect();
    /// let a: Vec<i32> = (0..n).map(|i| ((i * 7 + usize::from(x[i] > 0.0)) % 3) as i32).collect();
    /// let y: Vec<f64> = (0..n).map(|i| f64::from(a[i]) + x[i] + ((i * 11) % 7) as f64 / 7.0).collect();
    /// let cohort = Table::builder().col("x", &x).col("drug", &a).col("y", &y).build()?;
    /// let weights = Gps::new(GpsEstimand::Ate)
    ///     .treatment("drug")
    ///     .terms(Terms::new().numeric("x"))
    ///     .nuisance_policy(FitPolicy::strict().accept_non_convergence())
    ///     .fit(&cohort)?;
    /// let fit = GpsOutcome::new(Family::Gaussian)
    ///     .outcome("y")
    ///     .terms(Terms::new().factor("drug"))
    ///     .fit(&weights, &cohort)?;
    /// assert!(fit.estimate("drug[2]").is_ok());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct GpsOutcome {
        required {
            /// The family of the model, with its canonical link: Gaussian,
            /// binomial or Poisson.
            family / get_family: Family, r "family";
        }
        optional {
            /// The terms of the model: the treatment and, for a conditional
            /// effect, covariates; the intercept is added.
            terms / get_terms: Terms as into = Terms::new(), r "formula";
            /// What the variance takes into account: the estimation of the
            /// weights by default, or the weights taken as known.
            variance / get_variance: WeightVariance = WeightVariance::Estimated, r _;
            /// The order in which the cluster role numbers its labels.
            /// What a null in a column a role or term reads does: refused by
            /// default. [`Missing::DropRows`] is refused as well, because
            /// the weights are fitted to fixed rows: the rows to leave out
            /// are chosen when the weights are fitted.
            missing / get_missing: Missing = Missing::Error, r _;
            cluster_order / get_cluster_order: CodeOrder = CodeOrder::Natural, r _;
        }
        maybe {
            /// The column of the outcome: a number, or a bool or 0 and 1.
            outcome / get_outcome: String as into, r "formula";
            /// The column of the clusters; every person their own cluster
            /// when unset.
            cluster / get_cluster: String as into, r "cluster";
        }
    }
}

impl GpsOutcome {
    /// The model fitted with `weights` on `data`, the table the weights
    /// were fitted from; the rows the weights left out are left out here
    /// too.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with [`Error::Input`] for a role not set, a
    /// column missing or of a kind its role cannot read, a null in a row of
    /// the model and a table of another number of rows than the weights';
    /// [`Error::Linalg`] for a design that cannot be built; and the errors
    /// of [`GpsWeights::weighted_glm`].
    pub fn fit(
        &self,
        weights: &GpsWeights,
        data: &Table<'_>,
    ) -> core::result::Result<WeightedRegression, FitError<WeightedRegression, Error>> {
        if self.missing == Missing::DropRows {
            return Err(Error::Unsupported {
                what: "leaving rows out in the outcome model: the weights are fitted to fixed rows",
            }
            .into());
        }
        let selected;
        let table = match weights.rows() {
            Some(rows) => {
                selected = data.select_when_read(rows).map_err(Error::from)?;
                &selected
            }
            None => data,
        };
        epistat_core::check::same_length("table", weights.weights().len(), table.n_rows())
            .map_err(Error::from)?;
        let outcome = outcome_column(table, required("outcome", self.outcome.as_deref())?)?;
        let x = design(table, &self.terms, Intercept::Included, Model::Outcome)?;
        let cluster = crate::bind::clusters(table, self.cluster.as_deref(), self.cluster_order)?;
        let input = GpsOutcomeInput {
            outcome: outcome.values(),
            design: x.x(),
            cluster: cluster.as_ref().map(|c| c.codes().values()),
        };
        let fit = self.fit_data(weights, &input)?;
        Ok(fit.with_coding(x.coding().clone()))
    }

    /// The model fitted with `weights` on the outcome and design of `input`,
    /// the engine of [`fit`](Self::fit). The specification's roles and terms
    /// are not read, and the coefficients are named `x0, x1, ..` by
    /// position.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with the errors of
    /// [`GpsWeights::weighted_glm`].
    pub fn fit_data(
        &self,
        weights: &GpsWeights,
        input: &GpsOutcomeInput<'_>,
    ) -> core::result::Result<WeightedRegression, FitError<WeightedRegression, Error>> {
        Ok(weights.weighted_glm(
            input.outcome,
            input.design,
            self.family,
            input.cluster,
            self.variance,
        )?)
    }
}

/// The weighted mean of `x` over the persons of level `k`, `None` without
/// weight.
fn level_mean(x: &[f64], levels: &[usize], k: usize, w: &[f64]) -> Option<f64> {
    let idx = || (0..x.len()).filter(|&i| levels[i] == k);
    let total = compensated(idx().map(|i| w[i]));
    (total > 0.0).then(|| compensated(idx().map(|i| w[i] * x[i])) / total)
}

/// $\sqrt{\operatorname{mean}_ k v_k}$ over the levels, $v_k$ the variance of
/// $x$ in level $k$ with the weights $s$ and the $\sum s$ divisor.
fn pooled_sd(x: &[f64], levels: &[usize], k: usize, s: &[f64]) -> Option<f64> {
    let mut sum = 0.0;
    for level in 0..k {
        let m = level_mean(x, levels, level, s)?;
        let idx = || (0..x.len()).filter(|&i| levels[i] == level);
        let total = compensated(idx().map(|i| s[i]));
        sum += compensated(idx().map(|i| s[i] * (x[i] - m) * (x[i] - m))) / total;
    }
    let sd = (sum / k as f64).sqrt();
    (sd > 0.0).then_some(sd)
}

/// The largest absolute difference of the weighted means of two levels,
/// divided by `scale`.
fn largest_difference(x: &[f64], levels: &[usize], k: usize, w: &[f64], scale: f64) -> Option<f64> {
    let means: Option<Vec<f64>> = (0..k)
        .map(|level| level_mean(x, levels, level, w))
        .collect();
    let means = means?;
    let hi = means.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let lo = means.iter().copied().fold(f64::INFINITY, f64::min);
    Some((hi - lo) / scale)
}

/// The weighted correlation of `a` and `x`, `None` when either has no
/// variation.
fn correlation(a: &[f64], x: &[f64], w: &[f64]) -> Option<f64> {
    let n = a.len();
    let total = compensated(w.iter().copied());
    let ma = compensated((0..n).map(|i| w[i] * a[i])) / total;
    let mx = compensated((0..n).map(|i| w[i] * x[i])) / total;
    let cov = compensated((0..n).map(|i| w[i] * (a[i] - ma) * (x[i] - mx)));
    let va = compensated((0..n).map(|i| w[i] * (a[i] - ma) * (a[i] - ma)));
    let vx = compensated((0..n).map(|i| w[i] * (x[i] - mx) * (x[i] - mx)));
    (va > 0.0 && vx > 0.0).then(|| cov / (va * vx).sqrt())
}

/// Weights from the generalised propensity score of a treatment with levels or
/// a continuous treatment, as the module documentation describes.
///
/// # Errors
///
/// [`Error::Input`] for inputs of different lengths, no persons and a value
/// that is not finite; [`Error::Invalid`] for fewer than two levels, a level
/// without persons of positive weight, a design without an intercept, an
/// estimand other than the ATE and the ATT with a focal level of the
/// treatment, and a continuous treatment with the ATT; [`Error::SearchFailed`]
/// and [`Error::Separation`] for a multinomial fit that does not converge or
/// has a probability numerically 0 or 1; [`Error::Aliased`] and
/// [`Error::Fit`] for a treatment model that has an aliased column or does not
/// fit.
pub(crate) fn gps_weights(input: &GpsInput<'_>, opts: &GpsOptions) -> Result<GpsWeights> {
    let n = input.design.nrows();
    if n == 0 {
        return Err(empty("design"));
    }
    check_design("design", input.design, n)?;
    check_intercept("design", input.design)?;
    let s = case_weights("weight", input.weight, n)?;
    match input.treatment {
        GpsTreatment::Levels(a) => levels(a, input.design, s, opts),
        GpsTreatment::Continuous(a) => {
            if opts.estimand != Estimand::Ate || opts.focal.is_some() {
                return Err(Error::invalid(
                    "estimand",
                    "a continuous treatment has the ATE only",
                ));
            }
            continuous(a, input.design, s)
        }
    }
}

fn levels(a: &[usize], x: MatRef<'_, f64>, s: Vec<f64>, opts: &GpsOptions) -> Result<GpsWeights> {
    let n = x.nrows();
    let p = x.ncols();
    check_len("treatment", a.len(), n)?;
    let k = a.iter().max().map_or(0, |&m| m + 1);
    if k < 2 {
        return Err(Error::invalid("treatment", "needs at least two levels"));
    }
    let total = compensated(s.iter().copied());
    let mut level_totals = vec![Compensated::new(); k];
    for (&level, &si) in a.iter().zip(&s) {
        level_totals[level].add(si);
    }
    let pi: Vec<f64> = level_totals.iter().map(|t| t.value() / total).collect();
    if let Some(level) = pi.iter().position(|&q| q <= 0.0) {
        return Err(Error::Invalid {
            what: "treatment",
            index: Some(level),
            rule: "a level has no persons of positive weight",
        });
    }
    let focal = match (opts.estimand, opts.focal) {
        (Estimand::Ate, None) => None,
        (Estimand::Att, Some(f)) if f < k => Some(f),
        _ => {
            return Err(Error::invalid(
                "estimand",
                "is the ATE, or the ATT with a focal level of the treatment",
            ));
        }
    };
    let model = Model::Propensity;
    let weights = CaseWeights::new(&s).map_err(|e| Error::fit(model, e.into()))?;
    let data = MultinomData::builder(x, a, k)
        .weights(weights)
        .build()
        .map_err(|e| Error::fit(model, e))?;
    let fit = opts
        .multinom
        .fit_data(&data)
        .map_err(|e| Error::fit(model, e.into_error()))?;
    let prob = |i: usize, level: usize| fit.probabilities()[i * k + level];
    let eps10 = 10.0 * f64::EPSILON;
    if let Some(row) = (0..n).find(|&i| (0..k).any(|l| prob(i, l) < eps10)) {
        return Err(Error::Separation { model, row });
    }
    let stabilise = |i: usize, w: f64| if opts.stabilise { w * pi[a[i]] } else { w };
    let w: Vec<f64> = (0..n)
        .map(|i| match focal {
            None => stabilise(i, 1.0 / prob(i, a[i])),
            Some(f) if a[i] == f => stabilise(i, 1.0),
            Some(f) => stabilise(i, prob(i, f) / prob(i, a[i])),
        })
        .collect();
    let q = (k - 1) * p;
    let cov: Vec<f64> = (0..q * q)
        .map(|e| fit.covariance().get(e / q, e % q).unwrap_or(f64::NAN))
        .collect();
    let groups = summarise_levels(|level| focal != Some(level), a, k, &s, &w);
    Ok(GpsWeights {
        weights: w,
        sample_weight: s,
        levels: Some(a.to_vec()),
        continuous: None,
        groups,
        coefficients: fit.estimates().to_vec(),
        sigma: None,
        level: Level::P95,
        diagnostics: Diagnostics::new(Acceptances::none()),
        rows: None,
        spec: None,
        nuisance: GpsNuisance::Levels(LevelsNuisance {
            x: x.to_owned(),
            probabilities: fit.into_probabilities(),
            covariance: cov,
            pi,
            total,
            focal,
            stabilise: opts.stabilise,
        }),
    })
}

/// What the variance needs of a multinomial treatment model, from which
/// the influence of its parameters and the derivatives of the log weights
/// are formed one person at a time.
#[derive(Debug, Clone)]
struct LevelsNuisance {
    /// The design of the treatment model.
    x: Mat<f64>,
    /// The fitted probability of each level, person by person.
    probabilities: Vec<f64>,
    /// The covariance of the coefficients, `q x q` row by row.
    covariance: Vec<f64>,
    /// The weighted share of each level.
    pi: Vec<f64>,
    /// The sum of the sample weights.
    total: f64,
    focal: Option<usize>,
    stabilise: bool,
}

/// The nuisance of the weights: matrices, or that of a multinomial model.
#[derive(Debug, Clone)]
enum GpsNuisance {
    Matrices(Nuisance),
    Levels(LevelsNuisance),
}

/// A [`LevelsNuisance`] with the levels and sample weights of its persons.
///
/// The parameters are the coefficients of the levels after the first and,
/// with stabilised weights, the share of each level. Person `i` has
///
/// $$
/// \begin{aligned}
/// t_i &= \bigl( (s_i (\mathbf{1}(a_i = l) - p_{il}) x_i)_ {l = 1, \dots, K-1}, \thinspace (s_i (\mathbf{1}(a_i = l) - \pi_l) / \textstyle\sum s)_ {l = 0, \dots, K-1} \bigr) \cr
/// G &= \operatorname{diag}(\operatorname{Cov}, I), \qquad \phi_i = G t_i \cr
/// \partial \log w_i &= \bigl( (c_{il} x_i)_ {l = 1, \dots, K-1}, \thinspace (\mathbf{1}(a_i = l) / \pi_l)_ {l = 0, \dots, K-1} \bigr)
/// \end{aligned}
/// $$
///
/// with $c_{il} = -(\mathbf{1}(a_i = l) - p_{il})$ for the ATE, and for the
/// ATT with focal level $f$ 0 for a person of level $f$ and
/// $\mathbf{1}(f = l) - \mathbf{1}(a_i = l)$ otherwise.
struct LevelRows<'a> {
    nuisance: &'a LevelsNuisance,
    levels: &'a [usize],
    sample_weight: &'a [f64],
}

impl LevelRows<'_> {
    fn k(&self) -> usize {
        self.nuisance.pi.len()
    }

    fn q(&self) -> usize {
        (self.k() - 1) * self.nuisance.x.ncols()
    }
}

fn indicator(c: bool) -> f64 {
    f64::from(u8::from(c))
}

impl NuisanceRows for LevelRows<'_> {
    fn n_params(&self) -> usize {
        self.q() + if self.nuisance.stabilise { self.k() } else { 0 }
    }

    fn dlog(&self, i: usize, out: &mut [f64]) {
        let (k, q, u) = (self.k(), self.q(), self.nuisance);
        let (x, a) = (&u.x, self.levels[i]);
        let p = x.ncols();
        for level in 1..k {
            let factor = match u.focal {
                None => -(indicator(a == level) - u.probabilities[i * k + level]),
                Some(f) if a == f => 0.0,
                Some(f) => indicator(f == level) - indicator(a == level),
            };
            for j in 0..p {
                out[(level - 1) * p + j] = factor * x[(i, j)];
            }
        }
        if u.stabilise {
            for level in 0..k {
                out[q + level] = indicator(a == level) / u.pi[level];
            }
        }
    }

    fn n_terms(&self) -> usize {
        self.n_params()
    }

    fn terms(&self, i: usize, out: &mut [f64]) {
        let (k, q, u) = (self.k(), self.q(), self.nuisance);
        let (x, a, s) = (&u.x, self.levels[i], self.sample_weight[i]);
        let p = x.ncols();
        for level in 1..k {
            let r = s * (indicator(a == level) - u.probabilities[i * k + level]);
            for j in 0..p {
                out[(level - 1) * p + j] = r * x[(i, j)];
            }
        }
        if u.stabilise {
            for level in 0..k {
                out[q + level] = s * (indicator(a == level) - u.pi[level]) / u.total;
            }
        }
    }

    fn premultiply(&self, b: &[f64], k: usize) -> Vec<f64> {
        let (d, q) = (self.n_params(), self.q());
        let cov = &self.nuisance.covariance;
        let mut out = vec![0.0; k * d];
        for (b, out) in b.chunks_exact(d).zip(out.chunks_exact_mut(d)) {
            for c in 0..q {
                out[c] = (0..q).map(|e| b[e] * cov[e * q + c]).sum();
            }
            out[q..].copy_from_slice(&b[q..]);
        }
        out
    }
}

impl GpsWeights {
    /// Calls `f` with the nuisance of the weights.
    fn with_nuisance<R>(&self, f: impl FnOnce(NuisanceRef<'_>) -> R) -> R {
        match &self.nuisance {
            GpsNuisance::Matrices(m) => f(m.view()),
            GpsNuisance::Levels(nuisance) => f(NuisanceRef::Rows(&LevelRows {
                nuisance,
                levels: self.levels.as_deref().unwrap_or(&[]),
                sample_weight: &self.sample_weight,
            })),
        }
    }
}

fn continuous(a: &[f64], x: MatRef<'_, f64>, s: Vec<f64>) -> Result<GpsWeights> {
    let n = x.nrows();
    let p = x.ncols();
    check_len("treatment", a.len(), n)?;
    check_finite("treatment", a)?;
    let model = Model::Propensity;
    let data = glm_data(x, a, Some(&s), None, model)?;
    let (fit, beta) = fit_glm(&Glm::new(Family::Gaussian, Link::Identity), &data, model)?;
    let total = compensated(s.iter().copied());
    let r: Vec<f64> = (0..n).map(|i| a[i] - fit.fitted()[i]).collect();
    let sigma2 = compensated((0..n).map(|i| s[i] * r[i] * r[i])) / total;
    let m = compensated((0..n).map(|i| s[i] * a[i])) / total;
    let tau2 = compensated((0..n).map(|i| s[i] * (a[i] - m) * (a[i] - m))) / total;
    if sigma2 <= 0.0 || tau2 <= 0.0 {
        return Err(Error::invalid(
            "treatment",
            "the treatment model predicts the treatment exactly",
        ));
    }
    let mut w: Vec<f64> = (0..n)
        .map(|i| {
            let c = a[i] - m;
            0.5 * (r[i] * r[i] / sigma2 - c * c / tau2) + 0.5 * math::ln(sigma2 / tau2)
        })
        .collect();
    math::exp_in_place(&mut w);
    let d = p + 3;
    let mut influence = Mat::<f64>::zeros(n, d);
    let mut dlog = Mat::<f64>::zeros(n, d);
    fit_influence_into(&fit, &data, model, influence.as_mut().subcols_mut(0, p))?;
    for i in 0..n {
        let c = a[i] - m;
        for j in 0..p {
            dlog[(i, j)] = -r[i] * x[(i, j)] / sigma2;
        }
        influence[(i, p)] = s[i] * (r[i] * r[i] - sigma2) / total;
        dlog[(i, p)] = (1.0 - r[i] * r[i] / sigma2) / (2.0 * sigma2);
        influence[(i, p + 1)] = s[i] * c / total;
        dlog[(i, p + 1)] = c / tau2;
        influence[(i, p + 2)] = s[i] * (c * c - tau2) / total;
        dlog[(i, p + 2)] = (c * c / tau2 - 1.0) / (2.0 * tau2);
    }
    let everyone = vec![true; n];
    let groups = vec![summarise(true, true, &everyone, &s, &w)];
    Ok(GpsWeights {
        weights: w,
        sample_weight: s,
        levels: None,
        continuous: Some(a.to_vec()),
        groups,
        coefficients: beta,
        sigma: Some(sigma2.sqrt()),
        level: Level::P95,
        diagnostics: Diagnostics::new(Acceptances::none()),
        rows: None,
        spec: None,
        nuisance: GpsNuisance::Matrices(Nuisance { influence, dlog }),
    })
}
