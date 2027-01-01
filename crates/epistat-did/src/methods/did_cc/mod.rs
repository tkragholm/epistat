//! Difference-in-differences with compositional changes in repeated
//! cross-sections, after Sant'Anna and Xu \[1\].
//!
//! The specification [`DidCc`] fits a table of repeated cross-sections, or
//! a repeated cross-section [`TwoPeriodData`], and returns a [`DidCcFit`];
//! [`DidCc::test`] compares the two estimators with a Hausman test.
//!
//! # Algorithm
//!
//! This is a working-model version of the estimator for the canonical
//! two-period design. The composition-robust estimator
//! ([`Assumption::Robust`]) combines four outcome regressions, one per arm and
//! period, fitted by local linear regression with the ridge of
//! [`NuisanceOptions::ridge`], with a generalised propensity score over the
//! four (arm, period) cells, a multinomial logit of the cell on the design.
//! The estimator under stationarity ([`Assumption::Stationary`]) uses the
//! Sant'Anna-Zhao weighting with a pooled propensity score of the arm. Each
//! estimate fits only the propensity model it uses. When that logit cannot
//! be fitted on the covariates the estimate is an error, unless
//! [`DidCc::propensity_fallback`] is set: then the logit is fitted on
//! the intercept alone, and failing that the shares are used, and
//! [`DidCcFit::propensity_fallbacks`] says which fallback each model took. With
//! [`DidCc::folds`] each row's nuisance values come from the
//! models fitted on the other folds, the folds drawn within each cell.
//!
//! # Estimand and estimators
//!
//! With $D$ the arm, $T$ the period (1 after) and $Y(0)$, $Y(1)$ the
//! potential outcomes, the estimand is the average effect on the treated in
//! the period after,
//!
//! $$
//! \tau = \mathbb{E}[Y(1) - Y(0) \mid D = 1, T = 1].
//! $$
//!
//! Let $v_i$ be the sampling weights scaled to mean one, $\hat m_{dt}(x)$ the
//! outcome regression of cell $(d, t)$, and $\hat\pi_{dt}(x)$ the generalised
//! propensity score of the cell. Both estimators are the mean of a score,
//! $\hat\tau = n^{-1} \sum_{i=1}^{n} s_i$, with cell weights each scaled to
//! mean one over all $n$ rows. The composition-robust score is
//!
//! $$
//! \begin{aligned}
//! s_i = {} & w_{11,i} \lbrace Y_i - \hat m_{10}(X_i) - \hat m_{01}(X_i) + \hat m_{00}(X_i) \rbrace -
//!   w_{10,i} \lbrace Y_i - \hat m_{10}(X_i) \rbrace \cr
//!   & - w_{01,i} \lbrace Y_i - \hat m_{01}(X_i) \rbrace + w_{00,i} \lbrace Y_i - \hat m_{00}(X_i) \rbrace,
//! \end{aligned}
//! $$
//!
//! with $w_{dt,i} \propto v_i \mathbf{1}(D_i = d, T_i = t) \hat\pi_{11}(X_i) / \hat\pi_{dt}(X_i)$.
//! The score under stationarity is
//!
//! $$
//! \begin{aligned}
//! s_i = {} & w_{1,i} \hat\tau(X_i) + w_{11,i} \lbrace Y_i - \hat m_{11}(X_i) \rbrace -
//!   w_{10,i} \lbrace Y_i - \hat m_{10}(X_i) \rbrace \cr
//!   & - w_{01,i} \lbrace Y_i - \hat m_{01}(X_i) \rbrace + w_{00,i} \lbrace Y_i - \hat m_{00}(X_i) \rbrace,
//! \end{aligned}
//! $$
//!
//! with $\hat\tau(x) = \hat m_{11}(x) - \hat m_{10}(x) - \hat m_{01}(x) + \hat m_{00}(x)$,
//! $w_{1,i} \propto v_i D_i$, $w_{1t,i} \propto v_i D_i \mathbf{1}(T_i = t)$ and
//! $w_{0t,i} \propto v_i (1 - D_i) \mathbf{1}(T_i = t) \hat p(X_i) / \lbrace 1 - \hat p(X_i) \rbrace$,
//! $\hat p$ the pooled propensity score of the arm.
//!
//! # Variance
//!
//! The influence function is the centred score, $\psi_i = s_i - \hat\tau$,
//! the standard error
//!
//! $$
//! \widehat{\mathrm{se}}(\hat\tau) = \frac{1}{n} \sqrt{\sum_{i=1}^{n} (\psi_i - \bar\psi)^2},
//! $$
//!
//! and the interval normal or, with [`DidCc::bootstrap`], the multiplier
//! bootstrap percentile interval. The Hausman statistic is
//! $(\hat\tau_s - \hat\tau_r)^2 / \widehat{\mathrm{se}}^2$, with
//! $\widehat{\mathrm{se}}$ the formula above applied to
//! $\psi_{s,i} - \psi_{r,i}$, the difference of the two influence functions,
//! against a chi-square distribution with one degree of freedom.
//!
//! # References
//!
//! 1. Sant'Anna PHC, Xu Q. Difference-in-differences with compositional
//!    changes. Working paper, 2023.

use core::fmt;

use epistat_core::{
    Acceptances, CaseWeights, CodeOrder, Col, Diagnostics, FitError, FitPolicy, Glance, Missing,
    Table, Test, WeightKind, Weights,
};
use epistat_linalg::design::Terms;
use epistat_linalg::{Mat, MatRef};
use epistat_rng::Folds as FoldAssignment;
use epistat_stats::dist::chi_square::sf as chi_square_sf;

use crate::estimators::outcome::nonparametric::{LocalLinearOutcome, LocalLinearScratch};
use crate::estimators::propensity::logistic::LogisticPS;
use crate::estimators::propensity::multinomial::MultinomialSoftmaxPS;
use crate::estimators::propensity::types::{
    Config as PropensityConfig, MultinomialPropensityEstimator, PropensityEstimator,
};
use crate::inference::{
    multiplier_bootstrap_ci, normal_interval, standard_error_from_influence,
    validate_confidence_level,
};
use crate::methods::drdid::moments::normalize_weights_to_n;
use crate::types::{
    DidCcConfig, DidCcError, DidCcEstimate, DidCcHausmanTest, DidCell, DrDidRepeatedObservation,
    TimePeriod, TreatmentGroup,
};

use epistat_core::{Bootstrap, Estimate, InputError, Level, Seed};
use epistat_inference::Influence;

use crate::error::Error;
use crate::methods::bind::{Arms, BoundTwoPeriods, TwoPeriodRoles, required};
use crate::methods::two_period::{
    Design, NuisanceOptions, TwoPeriodData, domain, repeated_rows, row_influence,
};
use epistat_stats::sum::lanes;

/// The identifying assumption of the estimate.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Assumption {
    /// Robust to changes in the composition of the sample between the
    /// periods.
    #[default]
    Robust,
    /// The covariates' distribution is stationary between the periods.
    Stationary,
}

pub use crate::methods::CrossFitting;
use epistat_kernels::math;

/// How far a propensity model falls back when its logit cannot be fitted on
/// the covariates: as the option [`DidCc::propensity_fallback`], the last
/// step allowed, and in [`PropensityFallback`] the step taken.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Fallback {
    /// No fallback: the fit is [`Error::PropensityFit`]. The default of the
    /// option; never a step taken.
    #[default]
    None,
    /// The logit on the intercept alone, which gives every row the same
    /// score. As the option, a model whose intercept-only logit fails too is
    /// [`Error::PropensityFit`].
    InterceptOnly,
    /// The shares, when the logit on the intercept alone could not be fitted
    /// either: for the generalised propensity score of
    /// [`Assumption::Robust`], each cell's share of the weight, clipped below
    /// at the propensity clip and renormalised; for the pooled score of
    /// [`Assumption::Stationary`], the unweighted share of treated rows,
    /// clipped to $\lbrack c, 1 - c \rbrack$, $c$ the clip. As the option, the intercept-only
    /// logit and then the shares.
    Shares,
}

/// A propensity model that took a fallback.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PropensityFallback {
    /// The cross-fitting fold whose held-out rows the model predicts, `None`
    /// for the model fitted on every row.
    pub fold: Option<usize>,
    /// The fallback it took.
    pub fallback: Fallback,
}

epistat_core::spec! {
    /// Difference-in-differences under compositional changes in repeated
    /// cross-sections, after Sant'Anna and Xu.
    ///
    /// [`fit`](Self::fit) reads a table with one row per observation: the
    /// period, with exactly two distinct values, the later the
    /// post-treatment period; whether the row is treated; the outcome; and
    /// optionally covariates and prior weights. [`fit_data`](Self::fit_data)
    /// takes a repeated cross-section [`TwoPeriodData`] and ignores the
    /// roles. Clusters are refused: the folds of cross-fitting are drawn by
    /// row within the four cells, so the rows of one cluster could fall in
    /// different folds.
    #[derive(Debug, Clone, PartialEq)]
    pub struct DidCc {
        optional {
            /// The identifying assumption of [`fit`](Self::fit);
            /// [`test`](Self::test) forms both.
            assumption / get_assumption: Assumption = Assumption::Robust, r _;
            /// The nuisance models: the treatment of extreme propensity
            /// scores, the ridge of the outcome regressions and the
            /// iterations of the logits. The legacy switch is not read.
            nuisance / get_nuisance: NuisanceOptions = NuisanceOptions::new(), r _;
            /// What the propensity logits accept: a design that separates
            /// the cells and a fit that has not converged. Strict, the
            /// default, refuses either.
            nuisance_policy / get_nuisance_policy: FitPolicy = FitPolicy::strict(), r _;
            /// The confidence level of the intervals.
            level / get_level: Level = Level::P95, r _;
            /// How far a propensity logit that cannot be fitted on the
            /// covariates falls back: to the logit on the intercept alone
            /// ([`Fallback::InterceptOnly`]) and, failing that, to the
            /// shares ([`Fallback::Shares`]), each use reported in
            /// [`DidCcFit::propensity_fallbacks`]. [`Fallback::None`], the
            /// default, makes such a fit [`Error::PropensityFit`].
            propensity_fallback / get_propensity_fallback: Fallback = Fallback::None, r _;
            /// What a null in a column a role reads does:
            /// [`Missing::Error`], the default, refuses it, and
            /// [`Missing::DropRows`] leaves the row out and counts it in the
            /// diagnostics.
            missing / get_missing: Missing = Missing::Error, r _;
        }
        maybe {
            /// The column of the period, with two distinct values.
            period / get_period: String as into, r _;
            /// The column of whether the row is treated.
            treated / get_treated: String as into, r _;
            /// The column of the outcome.
            outcome / get_outcome: String as into, r _;
            /// The covariates, without the intercept.
            terms / get_terms: Terms as into, r _;
            /// The prior weights, `Weights::prior(column)`, positive;
            /// weights of another kind are refused.
            weights / get_weights: Weights, r _;
            /// A multiplier bootstrap for the intervals: the percentile
            /// interval of Rademacher draws of the influence function.
            /// Unset, the intervals are normal.
            bootstrap / get_bootstrap: Bootstrap, r _;
            /// The folds of cross-fitting of the nuisance models, drawn
            /// within each cell; unset, the models are fitted on every row.
            folds / get_folds: CrossFitting, r _;
        }
    }
}

/// An ATT under compositional changes.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct DidCcFit {
    assumption: Assumption,
    estimate: Estimate,
    n_treated_post: usize,
    n_treated_pre: usize,
    n_control_post: usize,
    n_control_pre: usize,
    total_weight: f64,
    influence: Influence,
    propensity_fallbacks: Vec<PropensityFallback>,
    pub(crate) level: Level,
    pub(crate) diagnostics: Diagnostics,
}

impl DidCcFit {
    /// The assumption it was formed under.
    #[must_use]
    pub const fn assumption(&self) -> Assumption {
        self.assumption
    }

    /// The ATT with its standard error, interval and normal p-value.
    #[must_use]
    pub const fn effect(&self) -> &Estimate {
        &self.estimate
    }

    /// Treated rows in the post period.
    #[must_use]
    pub const fn n_treated_post(&self) -> usize {
        self.n_treated_post
    }

    /// Treated rows in the pre period.
    #[must_use]
    pub const fn n_treated_pre(&self) -> usize {
        self.n_treated_pre
    }

    /// Comparison rows in the post period.
    #[must_use]
    pub const fn n_control_post(&self) -> usize {
        self.n_control_post
    }

    /// Comparison rows in the pre period.
    #[must_use]
    pub const fn n_control_pre(&self) -> usize {
        self.n_control_pre
    }

    /// The sum of the prior weights.
    #[must_use]
    pub const fn total_weight(&self) -> f64 {
        self.total_weight
    }

    /// The influence function, one value per row, under
    /// [`epistat_inference::ClusterRule::NoSmallSample`].
    #[must_use]
    pub const fn influence(&self) -> &Influence {
        &self.influence
    }

    /// The propensity models behind the estimate that took a fallback, in
    /// fold order: empty when every model was fitted on the covariates, as
    /// it always is without [`DidCc::propensity_fallback`].
    #[must_use]
    pub fn propensity_fallbacks(&self) -> &[PropensityFallback] {
        &self.propensity_fallbacks
    }
}

/// The Hausman comparison of the robust and the stationary estimates.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct DidCcTest {
    robust: DidCcFit,
    stationary: DidCcFit,
    difference: f64,
    se: f64,
    test: Test,
}

impl DidCcTest {
    /// The composition-robust estimate.
    #[must_use]
    pub const fn robust(&self) -> &DidCcFit {
        &self.robust
    }

    /// The estimate under stationarity.
    #[must_use]
    pub const fn stationary(&self) -> &DidCcFit {
        &self.stationary
    }

    /// The stationary estimate minus the robust one.
    #[must_use]
    pub const fn difference(&self) -> f64 {
        self.difference
    }

    /// The standard error of the difference, from the difference of the two
    /// influence functions.
    #[must_use]
    pub const fn se(&self) -> f64 {
        self.se
    }

    /// The test: $(\text{difference} / \mathrm{se})^2$ against a chi-square on 1 degree of
    /// freedom, a small p-value rejecting stationarity; an undefined
    /// statistic or p-value is `None`.
    #[must_use]
    pub const fn test(&self) -> &Test {
        &self.test
    }
}

impl epistat_core::Fitted for DidCcTest {
    type Error = Error;

    /// The diagnostics of the composition-robust fit; both fits read the
    /// same rows under the same nuisance policy.
    fn diagnostics(&self) -> &Diagnostics {
        &self.robust.diagnostics
    }

    /// The rows of the four cells.
    fn glance(&self) -> Glance {
        let r = &self.robust;
        let n = r.n_treated_post + r.n_treated_pre + r.n_control_post + r.n_control_pre;
        Glance::new(n, n)
    }

    /// One row: the difference of the stationary and the robust estimate,
    /// its standard error, the statistic, its degrees of freedom and the
    /// p-value, null where undefined.
    fn to_table(&self) -> Table<'static> {
        let test = self.test();
        let one = |v: Option<f64>| Col::from_options(&[v]);
        let defined = |v: f64| Some(v).filter(|v| v.is_finite());
        Table::builder()
            .col("difference", one(defined(self.difference)))
            .col("se", one(defined(self.se)))
            .col("statistic", one(test.statistic()))
            .col("df", one(test.df()))
            .col("p_value", one(test.p_value()))
            .build()
            .expect("five columns of one row with distinct names")
    }
}

impl AsRef<Test> for DidCcTest {
    fn as_ref(&self) -> &Test {
        &self.test
    }
}

impl fmt::Display for DidCcTest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "Hausman test of stationarity under compositional changes"
        )?;
        writeln!(
            f,
            "Stationary minus composition-robust ATT: {} (se {})",
            self.difference, self.se
        )?;
        write!(f, "{}", self.test())?;
        let lines = self.robust.diagnostics.to_string();
        if !lines.is_empty() {
            write!(f, "\n{lines}")?;
        }
        Ok(())
    }
}

impl DidCc {
    /// The columns the roles name.
    fn roles(&self) -> Result<TwoPeriodRoles<'_>, Error> {
        Ok(TwoPeriodRoles {
            method: "DidCc",
            id: None,
            period: self.period.as_ref(),
            outcome: self.outcome.as_ref(),
            change: None,
            arms: Arms::Treated(required(self.treated.as_ref(), "treated")?),
            covariates: self.terms.as_ref(),
            weights: self.weights.as_ref(),
            weight_kind: WeightKind::Prior,
            cluster: None,
            cluster_order: CodeOrder::Natural,
            missing_pre: false,
            missing: self.missing,
        })
    }

    /// The repeated cross-section the roles name in `table`.
    fn bind(&self, table: &Table<'_>) -> Result<BoundTwoPeriods, Error> {
        BoundTwoPeriods::read(&self.roles()?, table)
    }

    /// The ATT of a bound sample.
    fn fit_bound(&self, bound: &BoundTwoPeriods) -> Result<DidCcFit, FitError<DidCcFit, Error>> {
        let treated = bound.treated();
        let outcome: Vec<f64> = bound.pre.iter().map(|y| y.unwrap_or(f64::NAN)).collect();
        let post = bound.post.as_deref().unwrap_or_default();
        self.fit_data(&bound_data(bound, &treated, post, &outcome)?)
    }

    /// The ATT of the columns of `table` that the roles name, under
    /// [`assumption`](Self::assumption).
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with [`Error::Input`] for a role that is not
    /// set, a column that is missing, of the wrong kind or null, or a period
    /// column without exactly two values; otherwise as
    /// [`fit_data`](Self::fit_data).
    pub fn fit(&self, table: &Table<'_>) -> Result<DidCcFit, FitError<DidCcFit, Error>> {
        let bound = self.bind(table)?;
        bound.dropped.record(self.fit_bound(&bound))
    }

    /// The ATT of the repeated cross-section `data` under
    /// [`assumption`](Self::assumption); the roles are not read.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with [`Error::Input`] for a nuisance option
    /// outside its domain, a bootstrap without replicates or fewer than two
    /// folds; [`Error::Unsupported`] for a panel, clusters or a propensity
    /// rule other than a symmetric truncation; [`Error::NoTreated`] or
    /// [`Error::NoComparison`] for an arm without rows in a period;
    /// [`Error::CrossFitCell`] for a cell with fewer rows than folds;
    /// [`Error::PropensityFit`] for a propensity logit that cannot be fitted
    /// on the covariates without [`propensity_fallback`](Self::propensity_fallback);
    /// [`Error::Singular`] for an outcome regression that cannot be solved;
    /// and [`Error::NuisanceFit`] for a local-linear outcome model that
    /// cannot be fitted.
    pub fn fit_data(
        &self,
        data: &TwoPeriodData<'_>,
    ) -> Result<DidCcFit, FitError<DidCcFit, Error>> {
        let (rows, config) = prepare(data, self)?;
        let fit = match self.assumption {
            Assumption::Robust => robust(&rows, config),
            Assumption::Stationary => stationary(&rows, config),
        }
        .map_err(Error::from)?;
        Ok(result(self.assumption, fit, self)?)
    }

    /// The Hausman test of stationarity on the columns of `table`: both
    /// estimates of [`fit`](Self::fit) and the test of their difference.
    /// [`assumption`](Self::assumption) is not read.
    ///
    /// # Errors
    ///
    /// As [`fit`](Self::fit), and [`Error::DegenerateVariance`] when the
    /// difference has no positive variance.
    pub fn test(&self, table: &Table<'_>) -> Result<DidCcTest, Error> {
        let bound = self.bind(table)?;
        let treated = bound.treated();
        let outcome: Vec<f64> = bound.pre.iter().map(|y| y.unwrap_or(f64::NAN)).collect();
        let post = bound.post.as_deref().unwrap_or_default();
        let test = self.test_data(&bound_data(&bound, &treated, post, &outcome)?)?;
        let robust = bound.dropped.record(Ok(test.robust))?;
        let stationary = bound.dropped.record(Ok(test.stationary))?;
        Ok(DidCcTest {
            robust,
            stationary,
            ..test
        })
    }

    /// The Hausman test of stationarity on `data`; the roles are not read.
    ///
    /// # Errors
    ///
    /// As [`fit_data`](Self::fit_data), and [`Error::DegenerateVariance`]
    /// when the difference has no positive variance.
    pub fn test_data(&self, data: &TwoPeriodData<'_>) -> Result<DidCcTest, Error> {
        let (rows, config) = prepare(data, self)?;
        let fit = hausman(&rows, config).map_err(Error::from)?;
        let defined = |v: f64| Some(v).filter(|v| v.is_finite());
        Ok(DidCcTest {
            robust: result(Assumption::Robust, fit.robust, self)?,
            stationary: result(Assumption::Stationary, fit.stationary, self)?,
            difference: fit.difference,
            se: fit.difference_se,
            test: Test::chi_square(defined(fit.statistic), 1.0, defined(fit.p_value)),
        })
    }
}

/// The repeated cross-section of a bound table.
fn bound_data<'a>(
    bound: &'a BoundTwoPeriods,
    treated: &'a [bool],
    post: &'a [bool],
    outcome: &'a [f64],
) -> Result<TwoPeriodData<'a>, Error> {
    let mut builder = TwoPeriodData::repeated_cross_section(treated, post, outcome);
    if let Some(weights) = &bound.weights {
        builder = builder.weights(CaseWeights::new(weights)?);
    }
    if let Some(x) = &bound.covariates {
        builder = builder.covariates(x.as_ref());
    }
    builder.build()
}

fn prepare(
    data: &TwoPeriodData<'_>,
    options: &DidCc,
) -> Result<(Vec<DrDidRepeatedObservation>, DidCcConfig), Error> {
    options.nuisance.validate()?;
    let Design::RepeatedCrossSection { post, outcome } = data.design() else {
        return Err(Error::Unsupported {
            what: "the compositional-change estimator on a panel",
        });
    };
    if data.clusters().is_some() {
        return Err(Error::Unsupported {
            what: "clusters in the compositional-change estimator",
        });
    }
    if let Some(bootstrap) = options.bootstrap
        && bootstrap.replicates == 0
    {
        return Err(domain("bootstrap replicates", 0.0, "[1, inf)"));
    }
    if let Some(cross) = options.folds
        && cross.count < 2
    {
        return Err(InputError::Domain {
            what: "cross-fitting folds",
            value: crate::util::usize_to_f64(cross.count),
            domain: "[2, inf)",
            row: None,
        }
        .into());
    }
    let config = DidCcConfig {
        drdid: options.nuisance.config(
            options.level,
            options.bootstrap,
            options.nuisance_policy,
        )?,
        bootstrap_confidence_intervals: options.bootstrap.is_some(),
        cross_fit_folds: options.folds.map_or(1, |cross| cross.count),
        cross_fit_seed: options.folds.map_or(0, |cross| cross.seed.value()),
        propensity_fallback: options.propensity_fallback,
    };
    Ok((repeated_rows(data, post, outcome), config))
}

fn result(assumption: Assumption, fit: DidCcEstimate, spec: &DidCc) -> Result<DidCcFit, Error> {
    let level = spec.level;
    Ok(DidCcFit {
        level,
        diagnostics: Diagnostics::new(Acceptances::none().with_policy(spec.nuisance_policy)),
        assumption,
        estimate: crate::inference::estimate_from(
            fit.att,
            fit.se,
            (fit.ci_low, fit.ci_high),
            level,
        ),
        n_treated_post: fit.treated_post_n,
        n_treated_pre: fit.treated_pre_n,
        n_control_post: fit.control_post_n,
        n_control_pre: fit.control_pre_n,
        total_weight: fit.total_weight,
        influence: row_influence(fit.influence_function)?,
        propensity_fallbacks: fit.propensity_fallbacks,
    })
}

impl From<DidCcError> for Error {
    fn from(error: DidCcError) -> Self {
        match error {
            DidCcError::EmptyInput => InputError::Empty { what: "rows" }.into(),
            DidCcError::NoTreated => Self::NoTreated,
            DidCcError::NoControl => Self::NoComparison,
            DidCcError::MissingCell { cell } => {
                let (treated, post) = cell.flags();
                Self::EmptyCell { treated, post }
            }
            DidCcError::InvalidWeight { value } => domain("weights", value, "(0, inf)"),
            DidCcError::InvalidOutcome { .. } => InputError::NotFinite {
                what: "outcome",
                row: 0,
                column: None,
            }
            .into(),
            DidCcError::InvalidCovariate { .. } => InputError::NotFinite {
                what: "covariates",
                row: 0,
                column: None,
            }
            .into(),
            DidCcError::InconsistentCovariateCount { expected, actual } => InputError::Length {
                what: "covariates",
                expected,
                found: actual,
            }
            .into(),
            DidCcError::InvalidConfidenceLevel | DidCcError::InvalidCrossFitFolds => {
                Self::Unsupported {
                    what: "the compositional-change options",
                }
            }
            DidCcError::OutcomeFit(reason) => Self::NuisanceFit {
                model: "local-linear outcome",
                reason,
            },
            DidCcError::InsufficientCellForCrossFit { folds, cell } => {
                let (treated, post) = cell.flags();
                Self::CrossFitCell {
                    folds,
                    treated,
                    post,
                }
            }
            DidCcError::DegenerateHausmanVariance => Self::DegenerateVariance,
            DidCcError::PropensityFit { fold } => Self::PropensityFit { fold },
        }
    }
}

#[derive(Debug, Clone)]
struct DidCcPreparedData {
    feature_count: usize,
    treated_post_n: usize,
    treated_pre_n: usize,
    control_post_n: usize,
    control_pre_n: usize,
    total_weight: f64,
    treated: Vec<f64>,
    post_period: Vec<f64>,
    outcomes: Vec<f64>,
    sampling_weights: Vec<f64>,
    class_labels: Vec<usize>,
    design_matrix_flat: Vec<f64>,
}

#[derive(Debug, Clone)]
struct OutcomePredictions {
    m11: Vec<f64>,
    m10: Vec<f64>,
    m01: Vec<f64>,
    m00: Vec<f64>,
}

#[derive(Debug, Clone)]
struct DidCcNuisance {
    normalized_weights: Vec<f64>,
    outcome_predictions: OutcomePredictions,
    /// Empty unless the robust estimate is formed.
    generalized_propensity: Vec<[f64; 4]>,
    /// Empty unless the stationary estimate is formed.
    pooled_treated_propensity: Vec<f64>,
    generalized_fallbacks: Vec<PropensityFallback>,
    pooled_fallbacks: Vec<PropensityFallback>,
}

/// The propensity models a call needs: the generalised score of the robust
/// estimate, the pooled score of the stationary one, or both for the test.
#[derive(Debug, Clone, Copy)]
struct Models {
    generalized: bool,
    pooled: bool,
}

const ROBUST: Models = Models {
    generalized: true,
    pooled: false,
};
const STATIONARY: Models = Models {
    generalized: false,
    pooled: true,
};
const BOTH: Models = Models {
    generalized: true,
    pooled: true,
};

/// A fitted propensity model: its scores and the fallback it took, if any.
type Fitted<T> = (Vec<T>, Option<Fallback>);

struct OutcomeCellScratch {
    subset_design: Mat<f64>,
    subset_outcomes: Vec<f64>,
    subset_weights: Vec<f64>,
    local_linear: LocalLinearScratch,
}

impl OutcomeCellScratch {
    fn new(max_rows: usize, feature_count: usize) -> Self {
        Self {
            subset_design: Mat::zeros(max_rows, feature_count),
            subset_outcomes: Vec::with_capacity(max_rows),
            subset_weights: Vec::with_capacity(max_rows),
            local_linear: LocalLinearScratch::new(feature_count.saturating_sub(1)),
        }
    }
}

struct OutcomeTrainData<'a> {
    outcomes: &'a [f64],
    weights: &'a [f64],
    design: MatRef<'a, f64>,
}

fn robust(
    observations: &[DrDidRepeatedObservation],
    config: DidCcConfig,
) -> Result<DidCcEstimate, DidCcError> {
    validate_did_cc_config(config)?;
    let prepared = prepare_did_cc_data(observations)?;
    let nuisance = fit_did_cc_nuisance(&prepared, config, ROBUST)?;
    Ok(build_robust_estimate(&prepared, &nuisance, config))
}

fn stationary(
    observations: &[DrDidRepeatedObservation],
    config: DidCcConfig,
) -> Result<DidCcEstimate, DidCcError> {
    validate_did_cc_config(config)?;
    let prepared = prepare_did_cc_data(observations)?;
    let nuisance = fit_did_cc_nuisance(&prepared, config, STATIONARY)?;
    Ok(build_stationary_estimate(&prepared, &nuisance, config))
}

fn hausman(
    observations: &[DrDidRepeatedObservation],
    config: DidCcConfig,
) -> Result<DidCcHausmanTest, DidCcError> {
    validate_did_cc_config(config)?;
    let prepared = prepare_did_cc_data(observations)?;
    let nuisance = fit_did_cc_nuisance(&prepared, config, BOTH)?;
    let robust = build_robust_estimate(&prepared, &nuisance, config);
    let stationary = build_stationary_estimate(&prepared, &nuisance, config);

    let difference = stationary.att - robust.att;
    let difference_se =
        standard_error_from_difference(&stationary.influence_function, &robust.influence_function);
    if !difference_se.is_finite() || difference_se <= 0.0 {
        return Err(DidCcError::DegenerateHausmanVariance);
    }
    let statistic = math::powi(difference / difference_se, 2);
    let p_value = chi_square_sf(statistic, 1.0);

    Ok(DidCcHausmanTest {
        robust,
        stationary,
        difference,
        difference_se,
        statistic,
        p_value,
    })
}

fn validate_did_cc_config(config: DidCcConfig) -> Result<(), DidCcError> {
    if !validate_confidence_level(config.drdid.confidence_level) {
        return Err(DidCcError::InvalidConfidenceLevel);
    }
    if config.cross_fit_folds == 0 {
        return Err(DidCcError::InvalidCrossFitFolds);
    }
    Ok(())
}

fn prepare_did_cc_data(
    observations: &[DrDidRepeatedObservation],
) -> Result<DidCcPreparedData, DidCcError> {
    if observations.is_empty() {
        return Err(DidCcError::EmptyInput);
    }
    let covariate_count = observations.first().map_or(0, |row| row.covariates.len());
    let feature_count = covariate_count + 1;
    let observation_count = observations.len();

    let mut treated_post_n = 0usize;
    let mut treated_pre_n = 0usize;
    let mut control_post_n = 0usize;
    let mut control_pre_n = 0usize;
    let mut total_weight = 0.0;

    let mut treated = Vec::with_capacity(observation_count);
    let mut post_period = Vec::with_capacity(observation_count);
    let mut outcomes = Vec::with_capacity(observation_count);
    let mut sampling_weights = Vec::with_capacity(observation_count);
    let mut class_labels = Vec::with_capacity(observation_count);
    let mut design_matrix_flat = Vec::with_capacity(observation_count * feature_count);

    for row in observations {
        let covariates = &row.covariates;
        if covariates.len() != covariate_count {
            return Err(DidCcError::InconsistentCovariateCount {
                expected: covariate_count,
                actual: covariates.len(),
            });
        }
        let outcome = row.outcome;
        if !outcome.is_finite() {
            return Err(DidCcError::InvalidOutcome { value: outcome });
        }
        let weight = row.weight;
        if !weight.is_finite() || weight <= 0.0 {
            return Err(DidCcError::InvalidWeight { value: weight });
        }
        for covariate in covariates.iter() {
            if !covariate.is_finite() {
                return Err(DidCcError::InvalidCovariate { value: *covariate });
            }
        }

        match (row.treated, row.post_period) {
            (true, true) => treated_post_n += 1,
            (true, false) => treated_pre_n += 1,
            (false, true) => control_post_n += 1,
            (false, false) => control_pre_n += 1,
        }

        let treated_value = if row.treated { 1.0 } else { 0.0 };
        let post_value = if row.post_period { 1.0 } else { 0.0 };
        treated.push(treated_value);
        post_period.push(post_value);
        class_labels.push(class_index_raw(treated_value, post_value));
        outcomes.push(outcome);
        sampling_weights.push(weight);
        total_weight += weight;
        design_matrix_flat.push(1.0);
        design_matrix_flat.extend_from_slice(covariates);
    }

    if treated_post_n == 0 || treated_pre_n == 0 {
        return Err(DidCcError::NoTreated);
    }
    if control_post_n == 0 || control_pre_n == 0 {
        return Err(DidCcError::NoControl);
    }

    Ok(DidCcPreparedData {
        feature_count,
        treated_post_n,
        treated_pre_n,
        control_post_n,
        control_pre_n,
        total_weight,
        treated,
        post_period,
        outcomes,
        sampling_weights,
        class_labels,
        design_matrix_flat,
    })
}

fn fit_did_cc_nuisance(
    prepared: &DidCcPreparedData,
    config: DidCcConfig,
    models: Models,
) -> Result<DidCcNuisance, DidCcError> {
    let normalized_weights = normalize_weights_to_n(&prepared.sampling_weights)
        .map_err(|_| DidCcError::InvalidWeight { value: 0.0 })?;
    if config.cross_fit_folds > 1 {
        return fit_cross_fitted_nuisance(prepared, normalized_weights, config, models);
    }
    let design_matrix = design_matrix_view(prepared);
    let cell_indices = collect_cell_indices(&prepared.class_labels);
    let outcome_predictions = fit_outcome_predictions(
        &prepared.outcomes,
        &prepared.sampling_weights,
        &cell_indices,
        design_matrix,
        design_matrix,
        config.drdid.ridge,
    )?;
    let (generalized_propensity, generalized) = if models.generalized {
        fit_generalized_propensity(
            &prepared.class_labels,
            &prepared.sampling_weights,
            design_matrix,
            design_matrix,
            config,
            None,
        )?
    } else {
        (Vec::new(), None)
    };
    let (pooled_treated_propensity, pooled) = if models.pooled {
        fit_pooled_treated_propensity(
            &prepared.treated,
            design_matrix,
            design_matrix,
            config,
            None,
        )?
    } else {
        (Vec::new(), None)
    };
    let used = |fallback: Option<Fallback>| {
        fallback
            .map(|fallback| PropensityFallback {
                fold: None,
                fallback,
            })
            .into_iter()
            .collect()
    };
    Ok(DidCcNuisance {
        normalized_weights,
        outcome_predictions,
        generalized_propensity,
        pooled_treated_propensity,
        generalized_fallbacks: used(generalized),
        pooled_fallbacks: used(pooled),
    })
}

fn fit_cross_fitted_nuisance(
    prepared: &DidCcPreparedData,
    normalized_weights: Vec<f64>,
    config: DidCcConfig,
    models: Models,
) -> Result<DidCcNuisance, DidCcError> {
    let folds = config.cross_fit_folds;
    let fold_indices = assign_cross_fit_folds(prepared, folds, config.cross_fit_seed)?;
    let row_count = prepared.outcomes.len();
    let mut m11 = vec![0.0; row_count];
    let mut m10 = vec![0.0; row_count];
    let mut m01 = vec![0.0; row_count];
    let mut m00 = vec![0.0; row_count];
    let mut generalized_propensity = vec![[0.0; 4]; if models.generalized { row_count } else { 0 }];
    let mut pooled_treated_propensity = vec![0.0; if models.pooled { row_count } else { 0 }];
    let mut generalized_fallbacks = Vec::new();
    let mut pooled_fallbacks = Vec::new();
    let mut train_outcomes = Vec::with_capacity(row_count);
    let mut train_weights = Vec::with_capacity(row_count);
    let mut train_class_labels = Vec::with_capacity(row_count);
    let mut train_treated = Vec::with_capacity(row_count);
    let mut train_indices = Vec::with_capacity(row_count);
    let mut train_cell_indices: [Vec<usize>; 4] = std::array::from_fn(|_| Vec::new());
    let mut train_scratch = Mat::<f64>::zeros(row_count, prepared.feature_count);
    let mut test_scratch = Mat::<f64>::zeros(row_count, prepared.feature_count);

    for fold in 0..folds {
        let test_indices = &fold_indices[fold];
        train_indices.clear();
        for (other_fold, indices) in fold_indices.iter().enumerate() {
            if other_fold != fold {
                train_indices.extend(indices.iter().copied());
            }
        }
        let train_size = train_indices.len();
        let test_size = test_indices.len();

        fill_design_from_flat(
            &prepared.design_matrix_flat,
            prepared.feature_count,
            &train_indices,
            &mut train_scratch,
        );
        fill_design_from_flat(
            &prepared.design_matrix_flat,
            prepared.feature_count,
            test_indices,
            &mut test_scratch,
        );
        let train_design = train_scratch.as_ref().subrows(0, train_size);
        let test_design = test_scratch.as_ref().subrows(0, test_size);
        train_outcomes.clear();
        train_weights.clear();
        train_class_labels.clear();
        train_treated.clear();
        for cell_indices in &mut train_cell_indices {
            cell_indices.clear();
        }
        for (local_idx, &idx) in train_indices.iter().enumerate() {
            train_outcomes.push(prepared.outcomes[idx]);
            train_weights.push(prepared.sampling_weights[idx]);
            train_class_labels.push(prepared.class_labels[idx]);
            train_treated.push(prepared.treated[idx]);
            train_cell_indices[prepared.class_labels[idx]].push(local_idx);
        }

        let fold_outcomes = fit_outcome_predictions(
            &train_outcomes,
            &train_weights,
            &train_cell_indices,
            train_design.as_ref(),
            test_design.as_ref(),
            config.drdid.ridge,
        )?;
        for (local_idx, global_idx) in test_indices.iter().enumerate() {
            m11[*global_idx] = fold_outcomes.m11[local_idx];
            m10[*global_idx] = fold_outcomes.m10[local_idx];
            m01[*global_idx] = fold_outcomes.m01[local_idx];
            m00[*global_idx] = fold_outcomes.m00[local_idx];
        }
        if models.generalized {
            let (scores, fallback) = fit_generalized_propensity(
                &train_class_labels,
                &train_weights,
                train_design.as_ref(),
                test_design.as_ref(),
                config,
                Some(fold),
            )?;
            for (local_idx, global_idx) in test_indices.iter().enumerate() {
                generalized_propensity[*global_idx] = scores[local_idx];
            }
            generalized_fallbacks.extend(fallback.map(|fallback| PropensityFallback {
                fold: Some(fold),
                fallback,
            }));
        }
        if models.pooled {
            let (scores, fallback) = fit_pooled_treated_propensity(
                &train_treated,
                train_design.as_ref(),
                test_design.as_ref(),
                config,
                Some(fold),
            )?;
            for (local_idx, global_idx) in test_indices.iter().enumerate() {
                pooled_treated_propensity[*global_idx] = scores[local_idx];
            }
            pooled_fallbacks.extend(fallback.map(|fallback| PropensityFallback {
                fold: Some(fold),
                fallback,
            }));
        }
    }

    Ok(DidCcNuisance {
        normalized_weights,
        outcome_predictions: OutcomePredictions { m11, m10, m01, m00 },
        generalized_propensity,
        pooled_treated_propensity,
        generalized_fallbacks,
        pooled_fallbacks,
    })
}

/// The rows of each cross-fitting fold, from [`epistat_rng::Folds`]
/// with the four cells as strata, so that each fold holds its share of each
/// cell. A cell needs at least one row per fold, which puts a row of every
/// cell in every fold.
fn assign_cross_fit_folds(
    prepared: &DidCcPreparedData,
    folds: usize,
    seed: u64,
) -> Result<Vec<Vec<usize>>, DidCcError> {
    let mut sizes = [0_usize; 4];
    for &class in &prepared.class_labels {
        sizes[class] += 1;
    }
    if let Some(class) = sizes.iter().position(|&size| size < folds) {
        let (treated, post) = class_cell_flags(class);
        return Err(DidCcError::InsufficientCellForCrossFit {
            folds,
            cell: DidCell::from_parts(
                TreatmentGroup::from_bool(treated),
                TimePeriod::from_bool(post),
            ),
        });
    }
    let strata: Vec<u32> = prepared
        .class_labels
        .iter()
        .map(|&class| u32::try_from(class).unwrap_or(u32::MAX))
        .collect();
    // Every cell holds at least `folds` rows, so the count is in range.
    let assigned = FoldAssignment::new(folds, Seed(seed))
        .strata(&strata)
        .assign(strata.len())
        .map_err(|_| DidCcError::InvalidCrossFitFolds)?;
    Ok(assigned.rows())
}

fn fill_design_from_flat(
    flat: &[f64],
    feature_count: usize,
    indices: &[usize],
    out: &mut Mat<f64>,
) {
    debug_assert!(out.nrows() >= indices.len());
    debug_assert_eq!(out.ncols(), feature_count);
    for (out_row, &src_row) in indices.iter().enumerate() {
        let src = &flat[src_row * feature_count..(src_row + 1) * feature_count];
        for (col, &value) in src.iter().enumerate() {
            out[(out_row, col)] = value;
        }
    }
}

fn design_matrix_view(prepared: &DidCcPreparedData) -> MatRef<'_, f64> {
    MatRef::from_row_major_slice(
        &prepared.design_matrix_flat,
        prepared.outcomes.len(),
        prepared.feature_count,
    )
}

fn fit_outcome_predictions(
    train_outcomes: &[f64],
    train_weights: &[f64],
    cell_indices: &[Vec<usize>; 4],
    train_design: epistat_linalg::MatRef<'_, f64>,
    query_design: epistat_linalg::MatRef<'_, f64>,
    ridge: f64,
) -> Result<OutcomePredictions, DidCcError> {
    let train_data = OutcomeTrainData {
        outcomes: train_outcomes,
        weights: train_weights,
        design: train_design,
    };
    let mut scratch = OutcomeCellScratch::new(train_design.nrows(), train_design.ncols());
    Ok(OutcomePredictions {
        m11: fit_cell_outcome(
            &train_data,
            query_design,
            &cell_indices[0],
            0,
            ridge,
            &mut scratch,
        )?,
        m10: fit_cell_outcome(
            &train_data,
            query_design,
            &cell_indices[1],
            1,
            ridge,
            &mut scratch,
        )?,
        m01: fit_cell_outcome(
            &train_data,
            query_design,
            &cell_indices[2],
            2,
            ridge,
            &mut scratch,
        )?,
        m00: fit_cell_outcome(
            &train_data,
            query_design,
            &cell_indices[3],
            3,
            ridge,
            &mut scratch,
        )?,
    })
}

fn collect_cell_indices(class_labels: &[usize]) -> [Vec<usize>; 4] {
    let mut cells = std::array::from_fn::<_, 4, _>(|_| Vec::<usize>::new());
    for (idx, class_idx) in class_labels.iter().copied().enumerate() {
        cells[class_idx].push(idx);
    }
    cells
}

fn copy_outcome_subset_into_scratch(
    train_data: &OutcomeTrainData<'_>,
    indices: &[usize],
    scratch: &mut OutcomeCellScratch,
) {
    scratch.subset_outcomes.clear();
    scratch.subset_weights.clear();
    for (out_row, &src_row) in indices.iter().enumerate() {
        for col in 0..train_data.design.ncols() {
            scratch.subset_design[(out_row, col)] = *train_data.design.get(src_row, col);
        }
        scratch.subset_outcomes.push(train_data.outcomes[src_row]);
        scratch.subset_weights.push(train_data.weights[src_row]);
    }
}

fn fit_cell_outcome(
    train_data: &OutcomeTrainData<'_>,
    query_design: epistat_linalg::MatRef<'_, f64>,
    indices: &[usize],
    class_idx: usize,
    ridge: f64,
    scratch: &mut OutcomeCellScratch,
) -> Result<Vec<f64>, DidCcError> {
    if indices.is_empty() {
        let (treated_cell, post_cell) = class_cell_flags(class_idx);
        return Err(DidCcError::MissingCell {
            cell: DidCell::from_parts(
                TreatmentGroup::from_bool(treated_cell),
                TimePeriod::from_bool(post_cell),
            ),
        });
    }

    copy_outcome_subset_into_scratch(train_data, indices, scratch);
    let subset_design = scratch.subset_design.as_ref().subrows(0, indices.len());

    let model = LocalLinearOutcome {
        ridge,
        ..LocalLinearOutcome::default()
    };
    model
        .predict_from_training(
            subset_design,
            &scratch.subset_outcomes,
            &scratch.subset_weights,
            query_design,
            &mut scratch.local_linear,
        )
        .map_err(DidCcError::OutcomeFit)
}

/// The generalised propensity score of the four cells, from the multinomial
/// logit on the design, or with `config.propensity_fallback` from the logit
/// on the intercept alone or the cell shares when that fit fails.
fn fit_generalized_propensity(
    class_labels: &[usize],
    sampling_weights: &[f64],
    train_design: epistat_linalg::MatRef<'_, f64>,
    query_design: epistat_linalg::MatRef<'_, f64>,
    config: DidCcConfig,
    fold: Option<usize>,
) -> Result<Fitted<[f64; 4]>, DidCcError> {
    let drdid = config.drdid;
    let estimator = MultinomialSoftmaxPS::new(propensity_cfg(drdid), drdid.ridge);
    if let Ok(params) = estimator.fit_multinomial(train_design, class_labels, sampling_weights, 4) {
        return Ok((
            crate::estimators::propensity::common::softmax_scores_fixed4(
                query_design,
                params.beta.as_ref(),
                drdid.propensity_clip,
            ),
            None,
        ));
    }
    if config.propensity_fallback == Fallback::None {
        return Err(DidCcError::PropensityFit { fold });
    }

    if train_design.ncols() > 1 {
        let intercept_only = Mat::<f64>::ones(train_design.nrows(), 1);
        if let Ok(params) =
            estimator.fit_multinomial(intercept_only.as_ref(), class_labels, sampling_weights, 4)
        {
            let query_intercept_only = Mat::<f64>::ones(query_design.nrows(), 1);
            return Ok((
                crate::estimators::propensity::common::softmax_scores_fixed4(
                    query_intercept_only.as_ref(),
                    params.beta.as_ref(),
                    drdid.propensity_clip,
                ),
                Some(Fallback::InterceptOnly),
            ));
        }
    }

    if config.propensity_fallback == Fallback::InterceptOnly {
        return Err(DidCcError::PropensityFit { fold });
    }
    Ok((
        empirical_generalized_propensity(
            class_labels,
            sampling_weights,
            query_design.nrows(),
            drdid.propensity_clip,
        ),
        Some(Fallback::Shares),
    ))
}

/// The pooled propensity score of the treated arm, from the logit on the
/// design, or with `config.propensity_fallback` from the logit on the
/// intercept alone or the share of treated rows when that fit fails.
fn fit_pooled_treated_propensity(
    treated: &[f64],
    train_design: epistat_linalg::MatRef<'_, f64>,
    query_design: epistat_linalg::MatRef<'_, f64>,
    config: DidCcConfig,
    fold: Option<usize>,
) -> Result<Fitted<f64>, DidCcError> {
    let drdid = config.drdid;
    let clip = |score: f64| score.clamp(drdid.propensity_clip, 1.0 - drdid.propensity_clip);
    let target = MatRef::from_column_major_slice(treated, treated.len(), 1);
    let estimator = LogisticPS::new(propensity_cfg(drdid));
    if let Ok(params) = estimator.fit(train_design, target) {
        return Ok((
            crate::estimators::propensity::common::logistic_scores(
                query_design,
                params.beta.as_ref(),
            )
            .into_iter()
            .map(clip)
            .collect(),
            None,
        ));
    }
    if config.propensity_fallback == Fallback::None {
        return Err(DidCcError::PropensityFit { fold });
    }

    if train_design.ncols() > 1 {
        let intercept_only = Mat::<f64>::ones(train_design.nrows(), 1);
        if let Ok(params) = estimator.fit(intercept_only.as_ref(), target) {
            let query_intercept_only = Mat::<f64>::ones(query_design.nrows(), 1);
            return Ok((
                crate::estimators::propensity::common::logistic_scores(
                    query_intercept_only.as_ref(),
                    params.beta.as_ref(),
                )
                .into_iter()
                .map(clip)
                .collect(),
                Some(Fallback::InterceptOnly),
            ));
        }
    }

    if config.propensity_fallback == Fallback::InterceptOnly {
        return Err(DidCcError::PropensityFit { fold });
    }
    Ok((
        empirical_pooled_treated_propensity(treated, query_design.nrows(), drdid.propensity_clip),
        Some(Fallback::Shares),
    ))
}

fn class_index_raw(treated: f64, post_period: f64) -> usize {
    match (treated > 0.5, post_period > 0.5) {
        (true, true) => 0,
        (true, false) => 1,
        (false, true) => 2,
        (false, false) => 3,
    }
}

const fn class_cell_flags(class_idx: usize) -> (bool, bool) {
    match class_idx {
        0 => (true, true),
        1 => (true, false),
        2 => (false, true),
        _ => (false, false),
    }
}

fn empirical_generalized_propensity(
    class_labels: &[usize],
    sampling_weights: &[f64],
    query_rows: usize,
    propensity_clip: f64,
) -> Vec<[f64; 4]> {
    let mut weighted_counts = [0.0; 4];
    for (class_idx, weight) in class_labels.iter().zip(sampling_weights.iter()) {
        weighted_counts[*class_idx] += *weight;
    }
    let total = lanes::sum(&weighted_counts).max(f64::EPSILON);
    let mut shares = weighted_counts.map(|count| (count / total).clamp(propensity_clip, 1.0));
    let share_sum = lanes::sum(&shares).max(f64::EPSILON);
    for share in &mut shares {
        *share /= share_sum;
    }
    vec![shares; query_rows]
}

fn empirical_pooled_treated_propensity(
    treated: &[f64],
    query_rows: usize,
    propensity_clip: f64,
) -> Vec<f64> {
    let treated_share = (lanes::sum(treated) / crate::util::usize_to_f64(treated.len()))
        .clamp(propensity_clip, 1.0 - propensity_clip);
    vec![treated_share; query_rows]
}

fn propensity_cfg(config: crate::types::DrDidConfig) -> PropensityConfig {
    PropensityConfig {
        max_iter: u64::try_from(config.max_iter).unwrap_or(u64::MAX),
        tol: config.tol,
        min_weight: config.propensity_clip,
        separation: config.nuisance.get_separation(),
    }
}

fn build_robust_estimate(
    prepared: &DidCcPreparedData,
    nuisance: &DidCcNuisance,
    config: DidCcConfig,
) -> DidCcEstimate {
    let (w11, w10, w01, w00) = precompute_robust_weights(prepared, nuisance);
    let scores = (0..prepared.outcomes.len())
        .map(|idx| {
            robust_score(
                prepared, nuisance, idx, w11[idx], w10[idx], w01[idx], w00[idx],
            )
        })
        .collect::<Vec<_>>();
    build_did_cc_estimate(
        prepared,
        config,
        &scores,
        nuisance.generalized_fallbacks.clone(),
    )
}

fn build_stationary_estimate(
    prepared: &DidCcPreparedData,
    nuisance: &DidCcNuisance,
    config: DidCcConfig,
) -> DidCcEstimate {
    let weights = precompute_stationary_weights(prepared, nuisance);
    let scores = (0..prepared.outcomes.len())
        .map(|idx| stationary_score(prepared, nuisance, idx, &weights))
        .collect::<Vec<_>>();
    build_did_cc_estimate(prepared, config, &scores, nuisance.pooled_fallbacks.clone())
}

fn build_did_cc_estimate(
    prepared: &DidCcPreparedData,
    config: DidCcConfig,
    scores: &[f64],
    propensity_fallbacks: Vec<PropensityFallback>,
) -> DidCcEstimate {
    let n = crate::util::usize_to_f64(scores.len());
    let att = lanes::sum(scores) / n;
    let influence_function = scores.iter().map(|score| score - att).collect::<Vec<_>>();
    let se = standard_error_from_influence(&influence_function);
    let (ci_low, ci_high) = if config.bootstrap_confidence_intervals {
        multiplier_bootstrap_ci(
            att,
            &influence_function,
            config.drdid.confidence_level,
            config.drdid.bootstrap(),
        )
    } else {
        normal_interval(att, se, config.drdid.confidence_level)
    };

    DidCcEstimate {
        att,
        se,
        ci_low,
        ci_high,
        treated_post_n: prepared.treated_post_n,
        treated_pre_n: prepared.treated_pre_n,
        control_post_n: prepared.control_post_n,
        control_pre_n: prepared.control_pre_n,
        total_weight: prepared.total_weight,
        influence_function,
        propensity_fallbacks,
    }
}

fn robust_score(
    prepared: &DidCcPreparedData,
    nuisance: &DidCcNuisance,
    idx: usize,
    w11: f64,
    w10: f64,
    w01: f64,
    w00: f64,
) -> f64 {
    let tau_dr_signal = prepared.outcomes[idx]
        - (nuisance.outcome_predictions.m10[idx] + nuisance.outcome_predictions.m01[idx]
            - nuisance.outcome_predictions.m00[idx]);

    let treated_pre_residual = prepared.outcomes[idx] - nuisance.outcome_predictions.m10[idx];
    let control_post_residual = prepared.outcomes[idx] - nuisance.outcome_predictions.m01[idx];
    let control_pre_residual = prepared.outcomes[idx] - nuisance.outcome_predictions.m00[idx];

    let treated_component = w11 * tau_dr_signal - w10 * treated_pre_residual;
    let control_component = w00 * control_pre_residual - w01 * control_post_residual;
    treated_component + control_component
}

fn stationary_score(
    prepared: &DidCcPreparedData,
    nuisance: &DidCcNuisance,
    idx: usize,
    weights: &DidCcStationaryWeights,
) -> f64 {
    let tau_x = nuisance.outcome_predictions.m11[idx]
        - nuisance.outcome_predictions.m10[idx]
        - nuisance.outcome_predictions.m01[idx]
        + nuisance.outcome_predictions.m00[idx];

    let treated_post_residual = prepared.outcomes[idx] - nuisance.outcome_predictions.m11[idx];
    let treated_pre_residual = prepared.outcomes[idx] - nuisance.outcome_predictions.m10[idx];
    let control_post_residual = prepared.outcomes[idx] - nuisance.outcome_predictions.m01[idx];
    let control_pre_residual = prepared.outcomes[idx] - nuisance.outcome_predictions.m00[idx];

    let treated_component = weights.treated_weight[idx] * tau_x
        + (weights.w11[idx] * treated_post_residual - weights.w10[idx] * treated_pre_residual);
    let control_component =
        weights.w00[idx] * control_pre_residual - weights.w01[idx] * control_post_residual;
    treated_component + control_component
}

fn precompute_robust_weights(
    prepared: &DidCcPreparedData,
    nuisance: &DidCcNuisance,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut w11 = Vec::with_capacity(prepared.outcomes.len());
    let mut w10 = Vec::with_capacity(prepared.outcomes.len());
    let mut w01 = Vec::with_capacity(prepared.outcomes.len());
    let mut w00 = Vec::with_capacity(prepared.outcomes.len());
    for idx in 0..prepared.outcomes.len() {
        let normalized = nuisance.normalized_weights[idx];
        let gp = nuisance.generalized_propensity[idx];
        w11.push(normalized * treated_post_indicator(prepared, idx));
        w10.push(normalized * treated_pre_indicator(prepared, idx) * gp[0] / gp[1].max(1e-12));
        w01.push(normalized * control_post_indicator(prepared, idx) * gp[0] / gp[2].max(1e-12));
        w00.push(normalized * control_pre_indicator(prepared, idx) * gp[0] / gp[3].max(1e-12));
    }
    normalize_cell_weight_vector_in_place(&mut w11);
    normalize_cell_weight_vector_in_place(&mut w10);
    normalize_cell_weight_vector_in_place(&mut w01);
    normalize_cell_weight_vector_in_place(&mut w00);
    (w11, w10, w01, w00)
}

struct DidCcStationaryWeights {
    treated_weight: Vec<f64>,
    w11: Vec<f64>,
    w10: Vec<f64>,
    w01: Vec<f64>,
    w00: Vec<f64>,
}

fn precompute_stationary_weights(
    prepared: &DidCcPreparedData,
    nuisance: &DidCcNuisance,
) -> DidCcStationaryWeights {
    let mut treated_weight = Vec::with_capacity(prepared.outcomes.len());
    let mut w11 = Vec::with_capacity(prepared.outcomes.len());
    let mut w10 = Vec::with_capacity(prepared.outcomes.len());
    let mut w01 = Vec::with_capacity(prepared.outcomes.len());
    let mut w00 = Vec::with_capacity(prepared.outcomes.len());
    for idx in 0..prepared.outcomes.len() {
        let normalized = nuisance.normalized_weights[idx];
        let pooled = nuisance.pooled_treated_propensity[idx];
        let odds = pooled / (1.0 - pooled).max(1e-12);
        treated_weight.push(normalized * prepared.treated[idx]);
        w11.push(normalized * treated_post_indicator(prepared, idx));
        w10.push(normalized * treated_pre_indicator(prepared, idx));
        w01.push(normalized * control_post_indicator(prepared, idx) * odds);
        w00.push(normalized * control_pre_indicator(prepared, idx) * odds);
    }
    normalize_cell_weight_vector_in_place(&mut treated_weight);
    normalize_cell_weight_vector_in_place(&mut w11);
    normalize_cell_weight_vector_in_place(&mut w10);
    normalize_cell_weight_vector_in_place(&mut w01);
    normalize_cell_weight_vector_in_place(&mut w00);
    DidCcStationaryWeights {
        treated_weight,
        w11,
        w10,
        w01,
        w00,
    }
}

fn normalize_cell_weight_vector_in_place(weights: &mut [f64]) {
    let denominator = lanes::sum(weights) / crate::util::usize_to_f64(weights.len());
    if denominator <= 0.0 {
        weights.fill(0.0);
    } else {
        for weight in weights {
            *weight /= denominator;
        }
    }
}

fn standard_error_from_difference(left: &[f64], right: &[f64]) -> f64 {
    debug_assert_eq!(left.len(), right.len());
    let n_f = crate::util::usize_to_f64(left.len());
    let mut mean = 0.0;
    let mut m2 = 0.0;
    for (idx, (l, r)) in left.iter().zip(right.iter()).enumerate() {
        let x = l - r;
        let count = crate::util::usize_to_f64(idx + 1);
        let delta = x - mean;
        mean += delta / count;
        let delta2 = x - mean;
        m2 += delta * delta2;
    }
    let centered_mean_square = m2 / n_f;
    centered_mean_square.sqrt() / n_f.sqrt()
}

fn treated_post_indicator(prepared: &DidCcPreparedData, idx: usize) -> f64 {
    prepared.treated[idx] * prepared.post_period[idx]
}

fn treated_pre_indicator(prepared: &DidCcPreparedData, idx: usize) -> f64 {
    prepared.treated[idx] * (1.0 - prepared.post_period[idx])
}

fn control_post_indicator(prepared: &DidCcPreparedData, idx: usize) -> f64 {
    (1.0 - prepared.treated[idx]) * prepared.post_period[idx]
}

fn control_pre_indicator(prepared: &DidCcPreparedData, idx: usize) -> f64 {
    (1.0 - prepared.treated[idx]) * (1.0 - prepared.post_period[idx])
}

#[cfg(test)]
mod tests {
    use super::*;
    use epistat_kernels::math;
    use epistat_rng::Stream;
    use rand_distr::{Bernoulli, Distribution, Normal};

    fn row(treated: bool, post_period: bool, outcome: f64, x: f64) -> DrDidRepeatedObservation {
        DrDidRepeatedObservation {
            treated,
            post_period,
            outcome,
            weight: 1.0,
            covariates: vec![x].into(),
        }
    }

    #[test]
    fn did_cc_robust_and_stationary_align_without_compositional_change() {
        let mut rows = Vec::new();
        for post in [false, true] {
            for replicate in 0_i32..200 {
                let x = if replicate % 2 == 0 { 0.0 } else { 1.0 };
                let base = x + if post { 1.0 } else { 0.0 };
                rows.push(row(false, post, base, x));
                rows.push(row(true, post, base + if post { 2.0 } else { 0.0 }, x));
            }
        }

        let robust = robust(&rows, DidCcConfig::default()).unwrap();
        let stationary = stationary(&rows, DidCcConfig::default()).unwrap();
        let test = hausman(&rows, DidCcConfig::default()).unwrap();

        assert!((robust.att - 2.0).abs() < 1e-6);
        assert!((stationary.att - 2.0).abs() < 1e-6);
        assert!(test.difference.abs() < 1e-6);
        assert!(test.p_value > 0.05);
    }

    #[test]
    fn did_cc_hausman_detects_composition_shift_when_catt_is_heterogeneous() {
        let mut rows = Vec::new();
        for replicate in 0_i32..300 {
            let control_pre_x = match replicate % 3 {
                0 => 0.0,
                1 => 1.0,
                _ => 2.0,
            };
            let control_post_x = control_pre_x;
            rows.push(row(false, false, control_pre_x, control_pre_x));
            rows.push(row(false, true, control_post_x + 1.0, control_post_x));

            let treated_pre_x = if replicate % 4 == 0 { 0.0 } else { 1.0 };
            let treated_post_x = if replicate % 4 == 0 { 1.0 } else { 2.0 };
            rows.push(row(true, false, treated_pre_x, treated_pre_x));
            rows.push(row(
                true,
                true,
                treated_post_x + 1.0 + (1.0 + treated_post_x),
                treated_post_x,
            ));
        }

        let robust = robust(&rows, DidCcConfig::default()).unwrap();
        let stationary = stationary(&rows, DidCcConfig::default()).unwrap();
        let test = hausman(&rows, DidCcConfig::default()).unwrap();

        assert!(robust.att > stationary.att + 0.5);
        assert!(test.difference.abs() > 0.5);
        assert!(test.p_value < 0.05);
    }

    #[test]
    fn multinomial_generalized_propensity_is_normalized() {
        let rows = vec![
            row(true, true, 3.0, 0.0),
            row(true, false, 1.0, 0.5),
            row(false, true, 2.0, 1.0),
            row(false, false, 0.0, 1.5),
            row(true, true, 4.0, 2.0),
            row(false, false, 1.0, 2.5),
        ];

        let prepared = prepare_did_cc_data(&rows).unwrap();
        let design_matrix = design_matrix_view(&prepared);
        let (probabilities, fallback) = fit_generalized_propensity(
            &prepared.class_labels,
            &prepared.sampling_weights,
            design_matrix,
            design_matrix,
            DidCcConfig::default(),
            None,
        )
        .unwrap();
        assert_eq!(fallback, None);

        assert_eq!(probabilities.len(), rows.len());
        for probability in probabilities {
            let sum = probability.iter().sum::<f64>();
            assert!((sum - 1.0).abs() < 1e-10);
            assert!(
                probability
                    .iter()
                    .all(|value| value.is_finite() && *value > 0.0)
            );
        }
    }

    #[test]
    fn did_cc_cross_fit_matches_stable_design() {
        let mut rows = Vec::new();
        for post in [false, true] {
            for replicate in 0_i32..240 {
                let x = f64::from(replicate % 4) / 3.0;
                let base = 2.0f64 * x + if post { 1.0 } else { 0.0 };
                rows.push(row(false, post, base, x));
                rows.push(row(true, post, base + if post { 1.5 } else { 0.0 }, x));
            }
        }

        let no_split = robust(&rows, DidCcConfig::default()).unwrap();
        let cross_fit = robust(
            &rows,
            DidCcConfig {
                drdid: crate::types::DrDidConfig {
                    max_iter: 1_000,
                    tol: 1e-6,
                    ..crate::types::DrDidConfig::default()
                },
                cross_fit_folds: 4,
                cross_fit_seed: 7,
                ..DidCcConfig::default()
            },
        )
        .unwrap();

        assert!((no_split.att - 1.5).abs() < 1e-3);
        assert!((cross_fit.att - 1.5).abs() < 0.1);
        assert!((cross_fit.att - no_split.att).abs() < 0.1);
    }

    #[test]
    fn did_cc_cross_fit_rejects_too_many_folds_for_a_cell() {
        let rows = vec![
            row(true, true, 3.0, 0.0),
            row(true, false, 1.0, 0.0),
            row(false, true, 2.0, 1.0),
            row(false, false, 0.0, 1.0),
        ];

        let err = robust(
            &rows,
            DidCcConfig {
                cross_fit_folds: 2,
                cross_fit_seed: 11,
                ..DidCcConfig::default()
            },
        )
        .expect_err("cross-fit should reject tiny cells");

        assert_eq!(
            err,
            DidCcError::InsufficientCellForCrossFit {
                folds: 2,
                cell: DidCell::TreatedPost,
            }
        );
    }

    fn simulate_did_cc_sample(
        rng: &mut Stream,
        observations_per_cell: usize,
        composition_shift: bool,
    ) -> Vec<DrDidRepeatedObservation> {
        let noise = Normal::new(0.0, 0.35).expect("normal");
        let treated_pre_mix =
            Bernoulli::new(if composition_shift { 0.25 } else { 0.5 }).expect("mix");
        let treated_post_mix =
            Bernoulli::new(if composition_shift { 0.75 } else { 0.5 }).expect("mix");
        let control_mix = Bernoulli::new(0.5).expect("mix");
        let mut rows = Vec::with_capacity(observations_per_cell * 4);

        for _ in 0..observations_per_cell {
            let x_control_pre = if control_mix.sample(rng) { 0.0 } else { 1.0 };
            let x_control_post = if control_mix.sample(rng) { 0.0 } else { 1.0 };
            let x_treated_pre = if treated_pre_mix.sample(rng) {
                1.0
            } else {
                0.0
            };
            let x_treated_post = if treated_post_mix.sample(rng) {
                1.0
            } else {
                0.0
            };

            let y_control_pre = x_control_pre + noise.sample(rng);
            let y_control_post = x_control_post + 1.0 + noise.sample(rng);
            let y_treated_pre = x_treated_pre + noise.sample(rng);
            let treatment_effect = if composition_shift {
                1.0 + x_treated_post
            } else {
                1.5
            };
            let y_treated_post = x_treated_post + 1.0 + treatment_effect + noise.sample(rng);

            rows.push(row(false, false, y_control_pre, x_control_pre));
            rows.push(row(false, true, y_control_post, x_control_post));
            rows.push(row(true, false, y_treated_pre, x_treated_pre));
            rows.push(row(true, true, y_treated_post, x_treated_post));
        }

        rows
    }

    #[test]
    fn did_cc_cross_fit_simulation_recovers_constant_effect() {
        let true_att = 1.5;
        let draws = 8;
        let mut rng = Stream::seeded(epistat_core::Seed(24_0310));
        let mut estimates = Vec::with_capacity(draws);

        for draw in 0..draws {
            let rows = simulate_did_cc_sample(&mut rng, 80, false);
            let estimate = robust(
                &rows,
                DidCcConfig {
                    drdid: crate::types::DrDidConfig {
                        bootstrap_reps: 19,
                        bootstrap_seed: 400 + u64::try_from(draw).expect("draw fits u64"),
                        max_iter: 1_000,
                        tol: 1e-6,
                        ..crate::types::DrDidConfig::default()
                    },
                    bootstrap_confidence_intervals: true,
                    cross_fit_folds: 4,
                    cross_fit_seed: 91,
                    propensity_fallback: Fallback::None,
                },
            )
            .expect("cross-fit estimate");
            estimates.push(estimate);
        }

        let mean_att = estimates.iter().map(|estimate| estimate.att).sum::<f64>()
            / crate::util::usize_to_f64(draws);
        let rmse = (estimates
            .iter()
            .map(|estimate| math::powi(estimate.att - true_att, 2))
            .sum::<f64>()
            / crate::util::usize_to_f64(draws))
        .sqrt();
        let coverage = estimates
            .iter()
            .filter(|estimate| estimate.ci_low <= true_att && true_att <= estimate.ci_high)
            .count();
        let coverage_rate = crate::util::usize_to_f64(coverage) / crate::util::usize_to_f64(draws);

        assert!((mean_att - true_att).abs() < 0.18, "mean_att={mean_att}");
        assert!(rmse < 0.35, "rmse={rmse}");
        assert!(coverage_rate > 0.50, "coverage_rate={coverage_rate}");
    }

    #[test]
    fn did_cc_robust_outperforms_stationary_under_composition_shift_simulation() {
        let target_att = 1.75;
        let draws = 8;
        let mut rng = Stream::seeded(epistat_core::Seed(24_0311));
        let mut robust_abs_error = 0.0;
        let mut stationary_abs_error = 0.0;
        let mut hausman_rejections = 0usize;

        for draw in 0..draws {
            let rows = simulate_did_cc_sample(&mut rng, 100, true);
            let config = DidCcConfig {
                drdid: crate::types::DrDidConfig {
                    bootstrap_reps: 19,
                    bootstrap_seed: 700 + u64::try_from(draw).expect("draw fits u64"),
                    max_iter: 1_000,
                    tol: 1e-6,
                    ..crate::types::DrDidConfig::default()
                },
                bootstrap_confidence_intervals: true,
                cross_fit_folds: 4,
                cross_fit_seed: 17,
                propensity_fallback: Fallback::None,
            };
            let robust = robust(&rows, config).expect("robust estimate");
            let stationary = stationary(&rows, config).expect("stationary estimate");
            let hausman = hausman(&rows, config).expect("hausman");

            robust_abs_error += (robust.att - target_att).abs();
            stationary_abs_error += (stationary.att - target_att).abs();
            hausman_rejections += usize::from(hausman.p_value < 0.05);
        }

        let mean_robust_abs_error = robust_abs_error / crate::util::usize_to_f64(draws);
        let mean_stationary_abs_error = stationary_abs_error / crate::util::usize_to_f64(draws);
        let rejection_rate =
            crate::util::usize_to_f64(hausman_rejections) / crate::util::usize_to_f64(draws);

        assert!(
            mean_robust_abs_error + 0.05 < mean_stationary_abs_error,
            "robust={mean_robust_abs_error} stationary={mean_stationary_abs_error}"
        );
        assert!(rejection_rate > 0.35, "rejection_rate={rejection_rate}");
    }

    #[test]
    fn did_cc_can_skip_bootstrap_confidence_intervals() {
        let rows =
            simulate_did_cc_sample(&mut Stream::seeded(epistat_core::Seed(24_0312)), 40, false);
        let estimate = robust(
            &rows,
            DidCcConfig {
                drdid: crate::types::DrDidConfig {
                    bootstrap_reps: 0,
                    max_iter: 1_000,
                    tol: 1e-6,
                    ..crate::types::DrDidConfig::default()
                },
                bootstrap_confidence_intervals: false,
                cross_fit_folds: 4,
                cross_fit_seed: 33,
                propensity_fallback: Fallback::None,
            },
        )
        .expect("estimate without bootstrap ci");

        assert!(estimate.se.is_finite());
        assert!(estimate.ci_low.is_finite());
        assert!(estimate.ci_high.is_finite());
        assert!(estimate.ci_low <= estimate.att && estimate.att <= estimate.ci_high);
    }

    const NONE: [PropensityFallback; 0] = [];

    /// A pooled logit stopped after one iteration cannot converge, and
    /// neither can the logit on the intercept alone.
    fn one_iteration(propensity_fallback: bool, cross_fit_folds: usize) -> DidCcConfig {
        DidCcConfig {
            drdid: crate::types::DrDidConfig {
                max_iter: 1,
                ..crate::types::DrDidConfig::default()
            },
            cross_fit_folds,
            cross_fit_seed: 5,
            propensity_fallback: if propensity_fallback {
                Fallback::Shares
            } else {
                Fallback::None
            },
            ..DidCcConfig::default()
        }
    }

    #[test]
    fn a_failed_propensity_logit_is_an_error_without_the_fallback() {
        let rows =
            simulate_did_cc_sample(&mut Stream::seeded(epistat_core::Seed(24_0313)), 40, false);
        assert_eq!(
            stationary(&rows, one_iteration(false, 1)),
            Err(DidCcError::PropensityFit { fold: None })
        );
        assert_eq!(
            hausman(&rows, one_iteration(false, 1)).map(|_| ()),
            Err(DidCcError::PropensityFit { fold: None })
        );
        assert_eq!(
            stationary(&rows, one_iteration(false, 3)),
            Err(DidCcError::PropensityFit { fold: Some(0) })
        );
        assert_eq!(
            Error::from(DidCcError::PropensityFit { fold: Some(0) }),
            Error::PropensityFit { fold: Some(0) }
        );
    }

    #[test]
    fn the_fallback_is_reported_where_it_was_taken() {
        let rows =
            simulate_did_cc_sample(&mut Stream::seeded(epistat_core::Seed(24_0313)), 40, false);
        let shares = |fold| PropensityFallback {
            fold,
            fallback: Fallback::Shares,
        };
        let estimate = stationary(&rows, one_iteration(true, 1)).expect("fallback");
        assert_eq!(estimate.propensity_fallbacks, [shares(None)]);
        let fitted = stationary(&rows, DidCcConfig::default()).expect("fit");
        assert_eq!(fitted.propensity_fallbacks, NONE);

        let crossed = stationary(&rows, one_iteration(true, 3)).expect("fallback");
        assert_eq!(
            crossed.propensity_fallbacks,
            [shares(Some(0)), shares(Some(1)), shares(Some(2))]
        );

        // The robust estimate fits only the generalised score, whose
        // optimiser takes at least 25 iterations and converges here.
        let robust = robust(&rows, one_iteration(false, 1)).expect("robust");
        assert_eq!(robust.propensity_fallbacks, NONE);
        let test = hausman(&rows, one_iteration(true, 1)).expect("test");
        assert_eq!(test.robust.propensity_fallbacks, NONE);
        assert_eq!(test.stationary.propensity_fallbacks, [shares(None)]);
    }
}

two_period_estimator!(DidCc, DidCcFit);
