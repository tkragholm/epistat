//! Two-period difference-in-differences with the pre-treatment outcome missing
//! at random, the estimators of Testa, Kennedy and Reimherr \[1\].
//!
//! # Setting
//!
//! Each unit has covariates $X$, a treatment indicator $A$, a post-treatment
//! outcome $Y_1$ that is always observed, and a pre-treatment outcome $Y_0$
//! that is observed when $R_0 = 1$. The target is the ATT,
//! $\theta = \mathbb{E}[Y_1(1) - Y_1(0) \mid A = 1]$, under conditional
//! parallel trends ($Y_1(0) - Y_0$ independent of $A$ given $X$), consistency
//! and positivity of $\pi(x) = \Pr(A = 1 \mid X = x)$, and one of two
//! missing-at-random assumptions:
//!
//! - [`MissingAssumption::MarX`]: $Y_0$ independent of $R_0$ given $X$ and
//!   $A$, with $\gamma(x, a) = \Pr(R_0 = 1 \mid X = x, A = a)$ in $(0, 1)$
//!   (their Assumption 2.3);
//! - [`MissingAssumption::MarXY1`]: $Y_0$ independent of $R_0$ given $X$,
//!   $Y_1$ and $A$, with $\gamma(x, y_1, a) = \Pr(R_0 = 1 \mid X = x, Y_1 =
//!   y_1, A = a)$ in $(0, 1)$, so that whether the baseline is recorded may
//!   depend on the later outcome (their Assumption 2.4).
//!
//! # Formulas
//!
//! With $\mu_t(x, a) = \mathbb{E}[Y_t \mid X = x, A = a]$, where $\mu_0$ is
//! fitted among the units with $R_0 = 1$, the efficient influence function
//! under `MarX` is (their equation 5)
//!
//! $$
//! \begin{aligned}
//! \phi ={}& \frac{A}{\mathbb{E} \lbrack A \rbrack} \Bigl( Y_1 - \mu_0(X,1) - \frac{R_0}{\gamma(X,1)} \bigl(Y_0 - \mu_0(X,1)\bigr) - \mu_1(X,0) + \mu_0(X,0) \Bigr) \cr
//! &- \frac{(1 - A) \thinspace \pi(X)}{\bigl(1 - \pi(X)\bigr) \mathbb{E} \lbrack A \rbrack} \Bigl( Y_1 - \mu_1(X,0) - \frac{R_0}{\gamma(X,0)} \bigl(Y_0 - \mu_0(X,0)\bigr) \Bigr) \cr
//! &- \frac{A}{\mathbb{E} \lbrack A \rbrack} \thinspace \theta.
//! \end{aligned}
//! $$
//!
//! Under `MarXY1` the pre-treatment regression conditions on $Y_1$ as well,
//! $\mu_0(x, y_1, a) = \mathbb{E}[Y_0 \mid X = x, Y_1 = y_1, A = a, R_0 = 1]$,
//! and the nested regression $\eta_0(x) = \mathbb{E}[\mu_0(x, Y_1, 0) \mid X
//! = x, A = 0]$ takes the place of $\mu_0(X, 0)$ (their equation 6):
//!
//! $$
//! \begin{aligned}
//! \phi ={}& \frac{A}{\mathbb{E} \lbrack A \rbrack} \Bigl( Y_1 - \mu_0(X,Y_1,1) - \frac{R_0}{\gamma(X,Y_1,1)} \bigl(Y_0 - \mu_0(X,Y_1,1)\bigr) - \mu_1(X,0) + \eta_0(X) \Bigr) \cr
//! &- \frac{(1 - A) \thinspace \pi(X)}{\bigl(1 - \pi(X)\bigr) \mathbb{E} \lbrack A \rbrack} \Bigl( Y_1 - \mu_0(X,Y_1,0) - \frac{R_0}{\gamma(X,Y_1,0)} \bigl(Y_0 - \mu_0(X,Y_1,0)\bigr) - \mu_1(X,0) + \eta_0(X) \Bigr) \cr
//! &- \frac{A}{\mathbb{E} \lbrack A \rbrack} \thinspace \theta.
//! \end{aligned}
//! $$
//!
//! With $Y_0$ always observed and $\gamma = 1$ both reduce to the efficient
//! influence function of the panel DiD of Sant'Anna and Zhao \[2\] (their
//! Remark 2.9), with the outcome regression of the change $Y_1 - Y_0$ among
//! the controls equal to $\mu_1(X,0) - \mu_0(X,0)$.
//!
//! # Algorithm
//!
//! The estimator solves $\frac{1}{n} \sum_i \phi_i = 0$ with the nuisance
//! functions replaced by estimates and $\mathbb{E} \lbrack A \rbrack$ by the share treated:
//!
//! $$
//! \hat\theta = \frac{\sum_i \bigl[ A_i t_{1i} - (1 - A_i) \frac{\pi_i}{1 - \pi_i} t_{0i} \bigr]}{\sum_i A_i},
//! $$
//!
//! with $t_1$ and $t_0$ the brackets of the treated and the control term
//! above. The weights of the controls are $\pi / (1 - \pi)$ divided by the
//! number treated, as in the paper's equations 12 and 13; they are not
//! normalised to sum to one as in `DRDID::drdid_panel`, so with complete data
//! the estimate differs from the panel doubly robust
//! [`TwoPeriod`](crate::TwoPeriod)'s
//! by the factor $\sum_i (1 - A_i) \frac{\pi_i}{1 - \pi_i} / \sum_i A_i$ on
//! the control term, which tends to 1 when the propensity model is right.
//!
//! [`MissingDid::fit`] and [`MissingDid::fit_data`] fit the nuisance
//! models themselves:
//!
//! - $\pi$: logistic regression of $A$ on the propensity covariates, all
//!   units;
//! - $\gamma(\cdot, a)$: logistic regression of $R_0$ on the missingness
//!   covariates, with $Y_1$ under `MarXY1`, among the units of arm $a$. An arm
//!   in which every $Y_0$ is observed gets $\gamma = 1$, the limit of the
//!   maximum likelihood fit, without a model;
//! - $\mu_0(\cdot, a)$: least squares of $Y_0$ on the outcome covariates,
//!   with $Y_1$ under `MarXY1`, among the units of arm $a$ with $R_0 = 1$;
//! - $\mu_1(\cdot, 0)$: least squares of $Y_1$ on the outcome covariates
//!   among the controls;
//! - $\eta_0$ (`MarXY1` only): least squares of a pseudo-outcome on the
//!   nested covariates among the controls. The pseudo-outcome is
//!   $\mu_0(X, Y_1, 0)$ ([`NestedOutcome::Plain`]) or the augmented
//!   $\mu_0(X, Y_1, 0) + R_0 \bigl(Y_0 - \mu_0(X, Y_1, 0)\bigr) / \gamma(X,
//!   Y_1, 0)$ ([`NestedOutcome::Augmented`], the default), which keeps the
//!   nested regression consistent when $\gamma$ is right and $\mu_0$ is not
//!   (their Theorem 3.4).
//!
//! Every model has an intercept. The covariates are centred and scaled by
//! their mean and standard deviation over all units before the fits, which
//! leaves the fitted values unchanged and keeps the normal equations well
//! conditioned. The logistic models are fitted by Newton's method with step
//! halving, stopping after a step whose largest coefficient change (on the
//! scaled covariates) is at most [`MissingDid::tolerance`]; Newton's
//! quadratic convergence leaves an error of the order of the square of that
//! step. A fit that does not stop within [`MissingDid::max_iterations`]
//! steps, typically because of separation, is an error, and so is a design
//! whose Cholesky pivot leaves less than $10^{-10}$ of a column's own squared
//! norm, a column that is collinear with the others among the rows of the
//! fit.
//!
//! With [`MissingDid::folds`] the units (or the clusters, when the data
//! have them) are put in a random order from the seed and dealt to the folds
//! in turn. For each fold the models are fitted on the other folds and
//! predict for the fold, as in the paper's equation 10, and $\hat\theta$
//! solves the estimating equation pooled over the folds. The paper writes the
//! estimate as the mean of the per-fold estimates (its equation 11), which is
//! the same when every fold has the same number of treated units. Under
//! `MarXY1` the paper fits $\eta_0$ on a subsample independent of the models
//! in its pseudo-outcome: within each fold's training units, the order above
//! also deals every unit to one of two halves, $\mu_0(\cdot, Y_1, 0)$ and
//! $\gamma(\cdot, Y_1, 0)$ of the pseudo-outcome are fitted on the first, and
//! $\eta_0$ on the controls of the second. The models that enter $\phi$ are
//! fitted on all the training units. [`cross_fit_folds`](crate::engine::cross_fit_folds) gives the
//! folds and halves. Without cross-fitting every model, $\eta_0$ included, is
//! fitted on all units, as in the authors' simulations.
//!
//! [`MissingDid::fit_predictions`] takes the predictions of any learner
//! instead, which is how random forests or other flexible models enter. For
//! the inference to hold, each unit's predictions must come from models that
//! were not fitted on that unit, by cross-fitting: split the units into $K$
//! folds, fit every model on the other folds, predict for the fold, and pass
//! the out-of-fold predictions of all units. Under `MarXY1` the nested
//! regression needs its own split within the training folds, as above. The
//! documentation of [`MissingDid::fit_predictions`] lists the steps.
//!
//! # Variance
//!
//! The influence function returned is $\phi_i$ with $\mathbb{E} \lbrack A \rbrack$ replaced
//! by the share treated, which sums to zero over the units at the estimate,
//! as an [`Influence`] keyed by row under [`ClusterRule::NoSmallSample`]. The
//! standard error is the standard deviation of the $\phi_i$ (divisor $n$)
//! over $\sqrt{n}$, the square root of the paper's
//! $\operatorname{Var}(\phi) / n$. With clusters it is the norm of
//! the cluster sums of [`did_cluster_sums`](crate::engine::did_cluster_sums), as for
//! the other estimators of the crate, and [`Influence::variance`] with the
//! same clusters gives it to rounding. The variance takes the nuisance
//! predictions as fixed, so it is the efficient variance; it is the right one
//! for cross-fitted predictions and for parametric models that are all
//! correctly specified. With parametric models fitted on the same data and
//! only some of them right, the estimate stays consistent where the paper's
//! multiple robustness says so, but this variance does not account for the
//! estimation of the wrong models. The interval is $\hat\theta \pm z
//! \thinspace \mathrm{se}$.
//!
//! # Edge cases
//!
//! A propensity outside $(0, 1)$ for a control, or a $\gamma$ outside
//! $(\gamma_{\text{floor}}, 1]$ ([`MissingDid::gamma_floor`]) for a unit with $Y_0$
//! observed, is an error: the weights $1 / (1 - \pi)$ and $1 / \gamma$ are
//! not trimmed or clipped unless
//! [`MissingDid::propensity_rule`] truncates the propensities. [`MissingDidFit`] reports the ranges of both where they enter, so
//! that overlap can be judged. An arm without units, an arm without any $Y_0$
//! observed, values that are not finite, and inputs of different lengths are
//! errors.
//!
//! # The authors' code
//!
//! The replication code of the paper (github.com/testalorenzo/MissingDiD,
//! `dgp.py`) computes the same estimator, with three differences, where this
//! module follows the paper. It regresses the nested pseudo-outcome on the
//! covariates of all units rather than of the controls, which is a different
//! function when the treatment shifts $Y_1$ and matters when the propensity
//! model is wrong. It clips the fitted propensity and `gamma` to
//! `[0.01, 0.99]`, which changes the estimand where it binds; here they are
//! used as fitted and refused at the caller's limits. Its simulations fit
//! every model on all units, as an unset [`MissingDid::folds`] does, without the
//! cross-fitting the paper's theory assumes. On the reference's own
//! predictions the estimate, influence function and standard error of
//! [`MissingDid::fit_predictions`] agree with the code's to rounding.
//!
//! # References
//!
//! 1. Testa L, Kennedy EH, Reimherr M. Efficient difference-in-differences
//!    estimation when outcomes are missing at random. arXiv:2509.25009
//!    \[stat.ME\]; 2025 (version 2, 24 January 2026).
//! 2. Sant'Anna PHC, Zhao J. Doubly robust difference-in-differences
//!    estimators. J Econom 2020;219(1):101-22.
//!    doi:10.1016/j.jeconom.2020.06.003
//! 3. Chernozhukov V, Chetverikov D, Demirer M, Duflo E, Hansen C, Newey W,
//!    Robins J. Double/debiased machine learning for treatment and structural
//!    parameters. Econom J 2018;21(1):C1-68. doi:10.1111/ectj.12097

pub(crate) mod data;
mod fit;

pub(crate) use data::{MissingData, MissingPredictions};

use epistat_core::{
    Acceptances, CodeOrder, Diagnostics, Estimate, FitError, FitPolicy, InputError, Level, Missing,
    PropensityRule, Table, check,
};
use epistat_inference::{ClusterRule, Influence, InfluenceScale, Keys};
use epistat_linalg::design::Terms;

use crate::error::Error;
use crate::inference::did_clusters::standard_error as clustered_standard_error;
use crate::inference::{estimate_from, normal_interval, standard_error_from_influence};
use crate::methods::bind::{Arms, BoundTwoPeriods, TwoPeriodRoles, required};

/// The missing-at-random assumption for the pre-treatment outcome.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum MissingAssumption {
    /// Whether $Y_0$ is observed depends on the covariates and the treatment,
    /// the default.
    #[default]
    MarX,
    /// Whether $Y_0$ is observed depends on the covariates, the treatment and
    /// the post-treatment outcome.
    MarXY1,
}

/// The covariates of each nuisance model, as column indices into the
/// covariates of [`MissingData`], which on a table are the columns of the
/// design of [`MissingDid::terms`] in order. Every model also has an intercept, and
/// under [`MissingAssumption::MarXY1`] the missingness model and the
/// regression of $Y_0$ also have $Y_1$. `None`, the default for every model,
/// is every covariate; `Some(vec![])` is the intercept alone.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct NuisanceModels {
    /// The propensity score $\pi(x)$.
    pub propensity: Option<Vec<usize>>,
    /// The probability $\gamma$ that $Y_0$ is observed, one model per arm.
    pub missingness: Option<Vec<usize>>,
    /// The outcome regressions $\mu_0(\cdot, 1)$, $\mu_1(\cdot, 0)$ and
    /// $\mu_0(\cdot, 0)$.
    pub outcome: Option<Vec<usize>>,
    /// The nested regression $\eta_0$, used under
    /// [`MissingAssumption::MarXY1`] only.
    pub nested: Option<Vec<usize>>,
}

pub use crate::methods::CrossFitting;

/// The response of the nested regression under [`MissingAssumption::MarXY1`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum NestedOutcome {
    /// The fitted $\mu_0(X, Y_1, 0)$.
    Plain,
    /// $\mu_0(X, Y_1, 0) + R_0 \bigl(Y_0 - \mu_0(X, Y_1, 0)\bigr) / \gamma(X, Y_1, 0)$.
    #[default]
    Augmented,
}

epistat_core::spec! {
    /// The estimators of Testa, Kennedy and Reimherr of the two-period ATT
    /// with the pre-treatment outcome missing at random.
    ///
    /// [`fit`](Self::fit) reads a table in long form, one row per unit and
    /// period: the unit; the period, with exactly two distinct values, the
    /// later the post-treatment period; whether the unit is treated, constant
    /// within a unit; the outcome, which is missing at the earlier period
    /// where it is null or the unit has no row then; and optionally
    /// covariates, read at the later period, and clusters, constant within
    /// a unit. [`fit_data`](Self::fit_data) takes a [`MissingData`] and
    /// ignores the roles; [`fit_predictions`](Self::fit_predictions) takes
    /// nuisance predictions made elsewhere.
    ///
    #[derive(Debug, Clone, PartialEq)]
    pub struct MissingDid {
        optional {
            /// The missing-at-random assumption.
            assumption / get_assumption: MissingAssumption = MissingAssumption::MarX, r _;
            /// The covariates of each nuisance model that
            /// [`fit_data`](Self::fit_data) fits, by default every covariate
            /// in every model. Not used by
            /// [`fit_predictions`](Self::fit_predictions).
            models / get_models: NuisanceModels = NuisanceModels::default(), r _;
            /// The level of the confidence interval.
            level / get_level: Level = Level::P95, r _;
            /// A $\gamma$ at or below this, for a unit whose $Y_0$ is
            /// observed, is an error. By default 0: any positive $\gamma$ is
            /// accepted.
            gamma_floor / get_gamma_floor: f64 = 0.0, r _;
            /// What is done with the controls' propensities before they
            /// enter the estimate. [`PropensityRule::None`], the default,
            /// uses them as they are and refuses one outside $(0, 1)$;
            /// [`PropensityRule::Truncate`] moves each into its bounds;
            /// [`PropensityRule::Trim`] is refused, since removing units
            /// changes the sample the influence function is indexed by.
            propensity_rule / get_propensity_rule: PropensityRule = PropensityRule::None, r _;
            /// The response of the nested regression, by default augmented.
            nested_outcome / get_nested_outcome: NestedOutcome = NestedOutcome::Augmented, r _;
            /// The logistic fits stop after a Newton step no larger than this
            /// in any coefficient, on the scaled covariates. By default
            /// `1e-10`.
            tolerance / get_tolerance: f64 = 1e-10, r _;
            /// The largest number of Newton steps of a logistic fit. By
            /// default 50.
            max_iterations / get_max_iterations: usize = 50, r _;
            /// What the logistic fits of the nuisance models accept. By
            /// default nothing: a fit that does not converge within
            /// [`max_iterations`](Self::max_iterations) is
            /// [`Error::NuisanceFit`]; with the non-convergence accepted its
            /// last coefficients are used and the diagnostics record it.
            nuisance_policy / get_nuisance_policy: FitPolicy = FitPolicy::strict(), r _;
            /// How the cluster labels are numbered.
            cluster_order / get_cluster_order: CodeOrder = CodeOrder::Natural, r _;
            /// What a null in a column a role reads does:
            /// [`Missing::Error`], the default, refuses it, and
            /// [`Missing::DropRows`] leaves out the unit of a row with a null
            /// and counts the rows in the diagnostics. A null outcome at the
            /// earlier period means the outcome is missing there.
            missing / get_missing: Missing = Missing::Error, r _;
        }
        maybe {
            /// The folds of cross-fitting: the units, or the clusters, are
            /// dealt to them; unset, every model is fitted on all units.
            /// Not used by [`fit_predictions`](Self::fit_predictions).
            folds / get_folds: CrossFitting, r _;
            /// The column of the unit.
            id / get_id: String as into, r _;
            /// The column of the period, with two distinct values.
            period / get_period: String as into, r _;
            /// The column of whether the unit is treated.
            treated / get_treated: String as into, r _;
            /// The column of the outcome.
            outcome / get_outcome: String as into, r _;
            /// The covariates, without the intercept.
            terms / get_terms: Terms as into, r _;
            /// The column of the clusters.
            cluster / get_cluster: String as into, r _;
        }
    }
}

impl MissingDid {
    /// The ATT of the columns of `table` that the roles name, with nuisance
    /// models fitted here.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with [`Error::Input`] for a role that is not
    /// set, a column that is missing or of the wrong kind, a null where
    /// none may be, a period column without exactly two values, a repeated
    /// unit and period, or a treatment or cluster that changes within a
    /// unit; [`Error::Unbalanced`] for a unit without its later period; and
    /// otherwise as [`fit_data`](Self::fit_data).
    pub fn fit(&self, table: &Table<'_>) -> Result<MissingDidFit, FitError<MissingDidFit, Error>> {
        let bound = BoundTwoPeriods::read(&self.roles()?, table)?;
        bound.dropped.record(self.fit_bound(&bound))
    }

    /// The columns the roles name.
    fn roles(&self) -> Result<TwoPeriodRoles<'_>, Error> {
        let treated = required(self.treated.as_ref(), "treated")?;
        required(self.id.as_ref(), "id")?;
        Ok(TwoPeriodRoles {
            method: "MissingDid",
            id: self.id.as_ref(),
            period: self.period.as_ref(),
            outcome: self.outcome.as_ref(),
            change: None,
            arms: Arms::Treated(treated),
            covariates: self.terms.as_ref(),
            weights: None,
            weight_kind: epistat_core::WeightKind::Prior,
            cluster: self.cluster.as_ref(),
            cluster_order: self.cluster_order,
            missing_pre: true,
            missing: self.missing,
        })
    }

    /// The ATT of a bound sample.
    fn fit_bound(
        &self,
        bound: &BoundTwoPeriods,
    ) -> Result<MissingDidFit, FitError<MissingDidFit, Error>> {
        let treated = bound.treated();
        let mut builder = MissingData::builder(&treated, &bound.pre[..], &bound.post_outcome);
        if let Some(x) = &bound.covariates {
            builder = builder.covariates(x.as_ref());
        }
        if let Some(clusters) = &bound.clusters {
            builder = builder.cluster(clusters);
        }
        self.fit_data(&builder.build()?)
    }

    /// The ATT of `data` with nuisance models fitted here: logistic
    /// regressions for the propensity and the missingness, least squares
    /// for the outcome regressions and the nested regression, with or
    /// without cross-fitting, under [`assumption`](Self::assumption); the
    /// roles are not read. See the module documentation.
    ///
    /// [`models`](Self::models) picks the covariates of each model.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with:
    ///
    /// - [`Error::Input`] for options that are invalid, and a model column
    ///   outside the covariates.
    /// - [`Error::NoTreated`] and [`Error::NoComparison`] for an arm without
    ///   units, and [`Error::NoObservedPre`] for an arm without $Y_0$.
    /// - [`Error::ConstantCovariate`] for a model covariate that does not
    ///   vary.
    /// - [`Error::NuisanceFit`] for a nuisance model that cannot be fitted,
    ///   among them a logistic fit that has not converged.
    /// - [`Error::PropensityRange`] and [`Error::MissingnessRange`] for
    ///   fitted predictions out of range.
    /// - [`Error::NotFinite`] for an influence function that is not finite.
    pub fn fit_data(
        &self,
        data: &MissingData<'_>,
    ) -> Result<MissingDidFit, FitError<MissingDidFit, Error>> {
        Ok(estimate(data, self)?)
    }

    /// The ATT from nuisance predictions made elsewhere, for instance
    /// out-of-fold predictions of random forests, under
    /// [`assumption`](Self::assumption). [`MissingPredictions`] lists what
    /// enters where.
    ///
    /// For the standard error to hold, the predictions of a unit must come
    /// from models that did not see it. With folds from [`cross_fit_folds`](crate::engine::cross_fit_folds)
    /// (or any other split into $K$ folds), for each fold $k$:
    ///
    /// - `train` is the units not in fold $k$;
    /// - $\pi$: a classifier of $A$ on $X$, fitted on `train`;
    /// - $\gamma(\cdot, 1)$: a classifier of $R_0$ on $X$ (and $Y_1$ under
    ///   `MarXY1`), on the treated of `train`;
    /// - $\gamma(\cdot, 0)$: the same on the controls of `train`;
    /// - $\mu_0(\cdot, 1)$: a regression of $Y_0$ on $X$ (and $Y_1$ under
    ///   `MarXY1`), on the treated of `train` with $Y_0$;
    /// - $\mu_1(\cdot, 0)$: a regression of $Y_1$ on $X$, on the controls of
    ///   `train`;
    /// - $\mu_0(\cdot, 0)$: a regression of $Y_0$ on $X$ (and $Y_1$ under
    ///   `MarXY1`), on the controls of `train` with $Y_0$;
    /// - all six predict for the units of fold $k$.
    ///
    /// Under MarXY1 the nested regression comes from the two halves of
    /// `train` given by `nested_half`: fit $\mu_0(\cdot, Y_1, 0)$ and
    /// $\gamma(\cdot, Y_1, 0)$ again on the first half, form the pseudo-outcome
    /// $m + R_0 (Y_0 - m) / g$ (or $m$) with their predictions $m$ and $g$ for
    /// the controls of the second half, regress it on $X$ among those
    /// controls, and predict for fold $k$.
    ///
    /// Probabilities from a classifier such as a random forest can be
    /// exactly 0 or 1, which is an error here where they enter. Clipping
    /// them, as the authors' code does, changes the estimand where it binds
    /// and should be a visible choice of the caller's.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with:
    ///
    /// - [`Error::Input`] for predictions or options that are invalid.
    /// - [`Error::NoTreated`] and [`Error::NoComparison`] for an arm without
    ///   units.
    /// - [`Error::NestedRegression`] for a nested regression given under
    ///   [`MissingAssumption::MarX`] or missing under
    ///   [`MissingAssumption::MarXY1`].
    /// - [`Error::PropensityRange`] and [`Error::MissingnessRange`] for
    ///   predictions out of range.
    /// - [`Error::NotFinite`] for an influence function that is not finite.
    pub fn fit_predictions(
        &self,
        data: &MissingData<'_>,
        predictions: &MissingPredictions<'_>,
    ) -> Result<MissingDidFit, FitError<MissingDidFit, Error>> {
        Ok(from_predictions(data, predictions, self)?)
    }
}

/// The nuisance predictions an estimate used, one per unit, out of fold when
/// cross-fitted. The fields are those of [`MissingPredictions`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct MissingNuisance {
    /// $\pi(X)$.
    pub propensity: Vec<f64>,
    /// $\gamma(X, 1)$ or $\gamma(X, Y_1, 1)$.
    pub gamma_treated: Vec<f64>,
    /// $\gamma(X, 0)$ or $\gamma(X, Y_1, 0)$.
    pub gamma_control: Vec<f64>,
    /// $\mu_0(X, 1)$ or $\mu_0(X, Y_1, 1)$.
    pub pre_treated: Vec<f64>,
    /// $\mu_1(X, 0)$.
    pub post_control: Vec<f64>,
    /// $\mu_0(X, 0)$ or $\mu_0(X, Y_1, 0)$.
    pub pre_control: Vec<f64>,
    /// $\eta_0(X)$, under `MarXY1`.
    pub nested_control: Option<Vec<f64>>,
}

/// The ATT with its influence function and the overlap of the nuisances.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct MissingDidFit {
    estimate: Estimate,
    influence: Influence,
    n_treated: usize,
    n_control: usize,
    observed_pre_treated: usize,
    observed_pre_control: usize,
    propensity_range: (f64, f64),
    gamma_treated_range: Option<(f64, f64)>,
    gamma_control_range: Option<(f64, f64)>,
    folds: usize,
    nuisance: MissingNuisance,
    pub(crate) level: Level,
    pub(crate) diagnostics: Diagnostics,
}

impl MissingDidFit {
    /// The ATT with its standard error, clustered when the data have
    /// clusters, the normal interval at [`MissingDid::level`] and the
    /// normal p-value; a part that is not finite is `None`.
    #[must_use]
    pub const fn effect(&self) -> &Estimate {
        &self.estimate
    }

    /// $\phi_i$ of every unit on the per-unit scale, keyed by row, under
    /// [`ClusterRule::NoSmallSample`], the rule of the standard error: its
    /// variance with the clusters of the data (or none) gives the standard
    /// error to rounding. See the module documentation.
    #[must_use]
    pub const fn influence(&self) -> &Influence {
        &self.influence
    }

    /// The number of treated units.
    #[must_use]
    pub const fn n_treated(&self) -> usize {
        self.n_treated
    }

    /// The number of controls.
    #[must_use]
    pub const fn n_control(&self) -> usize {
        self.n_control
    }

    /// The number of treated units with $Y_0$ observed.
    #[must_use]
    pub const fn observed_pre_treated(&self) -> usize {
        self.observed_pre_treated
    }

    /// The number of controls with $Y_0$ observed.
    #[must_use]
    pub const fn observed_pre_control(&self) -> usize {
        self.observed_pre_control
    }

    /// The smallest and largest propensity among the controls.
    #[must_use]
    pub const fn propensity_range(&self) -> (f64, f64) {
        self.propensity_range
    }

    /// The smallest and largest `gamma` among the treated with $Y_0$
    /// observed, `None` when no treated unit has $Y_0$.
    #[must_use]
    pub const fn gamma_treated_range(&self) -> Option<(f64, f64)> {
        self.gamma_treated_range
    }

    /// The smallest and largest `gamma` among the controls with $Y_0$
    /// observed, `None` when no control has $Y_0$.
    #[must_use]
    pub const fn gamma_control_range(&self) -> Option<(f64, f64)> {
        self.gamma_control_range
    }

    /// The number of cross-fitting folds, 1 without cross-fitting.
    #[must_use]
    pub const fn folds(&self) -> usize {
        self.folds
    }

    /// The predictions the estimate used.
    #[must_use]
    pub const fn nuisance(&self) -> &MissingNuisance {
        &self.nuisance
    }
}

/// The ATT of `data` with nuisance models fitted here.
fn estimate(data: &MissingData<'_>, options: &MissingDid) -> Result<MissingDidFit, Error> {
    validate_options(options)?;
    check_arms(data)?;
    let (nuisance, fold_count, converged) = fit::fit_nuisance(data, options)?;
    let predictions = MissingPredictions {
        propensity: &nuisance.propensity,
        gamma_treated: &nuisance.gamma_treated,
        gamma_control: &nuisance.gamma_control,
        pre_treated: &nuisance.pre_treated,
        post_control: &nuisance.post_control,
        pre_control: &nuisance.pre_control,
        nested_control: nuisance.nested_control.as_deref(),
    };
    let core = estimate_core(data, &predictions, options)?;
    let mut fit = core.finish(fold_count, nuisance, options.level)?;
    let diagnostics = Diagnostics::new(Acceptances::none().with_policy(options.nuisance_policy));
    fit.diagnostics = if converged {
        diagnostics
    } else {
        diagnostics.with_convergence(false, options.max_iterations)
    };
    Ok(fit)
}

/// The ATT of `data` from given predictions.
fn from_predictions(
    data: &MissingData<'_>,
    predictions: &MissingPredictions<'_>,
    options: &MissingDid,
) -> Result<MissingDidFit, Error> {
    validate_options(options)?;
    check_arms(data)?;
    let core = estimate_core(data, predictions, options)?;
    let nuisance = MissingNuisance {
        propensity: predictions.propensity.to_vec(),
        gamma_treated: predictions.gamma_treated.to_vec(),
        gamma_control: predictions.gamma_control.to_vec(),
        pre_treated: predictions.pre_treated.to_vec(),
        post_control: predictions.post_control.to_vec(),
        pre_control: predictions.pre_control.to_vec(),
        nested_control: predictions.nested_control.map(<[f64]>::to_vec),
    };
    core.finish(1, nuisance, options.level)
}

fn domain(what: &'static str, value: f64, domain: &'static str) -> Error {
    InputError::Domain {
        what,
        value,
        domain,
        row: None,
    }
    .into()
}

fn validate_options(options: &MissingDid) -> Result<(), Error> {
    if !(options.gamma_floor.is_finite() && (0.0..1.0).contains(&options.gamma_floor)) {
        return Err(domain("gamma_floor", options.gamma_floor, "[0, 1)"));
    }
    if matches!(options.propensity_rule, PropensityRule::Trim { .. }) {
        return Err(Error::Unsupported {
            what: "trimming the propensities of MissingDid; truncate them instead",
        });
    }
    if !(options.tolerance.is_finite() && options.tolerance > 0.0) {
        return Err(domain("tolerance", options.tolerance, "(0, inf)"));
    }
    if options.max_iterations == 0 {
        return Err(domain("max_iterations", 0.0, "[1, inf)"));
    }
    Ok(())
}

/// Checks that both arms have units.
fn check_arms(data: &MissingData<'_>) -> Result<(), Error> {
    let treated = data.treated.iter().filter(|&&a| a).count();
    if treated == 0 {
        return Err(Error::NoTreated);
    }
    if treated == data.len() {
        return Err(Error::NoComparison);
    }
    Ok(())
}

/// The estimate before the fold count and the nuisance are attached.
struct Core {
    estimate: Estimate,
    influence: Vec<f64>,
    counts: [usize; 4],
    propensity_range: (f64, f64),
    gamma_ranges: [Option<(f64, f64)>; 2],
}

impl Core {
    fn finish(
        self,
        folds: usize,
        nuisance: MissingNuisance,
        level: Level,
    ) -> Result<MissingDidFit, Error> {
        if self.influence.iter().any(|value| !value.is_finite()) {
            return Err(Error::NotFinite);
        }
        let rows = (0..self.influence.len())
            .map(|i| check::fits_u32("units", i))
            .collect::<Result<_, _>>()?;
        let influence = Influence::from_values(
            self.influence,
            Keys::Rows(rows),
            1,
            InfluenceScale::PerUnit,
            ClusterRule::NoSmallSample,
        )?;
        Ok(MissingDidFit {
            level,
            diagnostics: Diagnostics::new(Acceptances::none()),
            estimate: self.estimate,
            influence,
            n_treated: self.counts[0],
            n_control: self.counts[1],
            observed_pre_treated: self.counts[2],
            observed_pre_control: self.counts[3],
            propensity_range: self.propensity_range,
            gamma_treated_range: self.gamma_ranges[0],
            gamma_control_range: self.gamma_ranges[1],
            folds,
            nuisance,
        })
    }
}

/// A sum with Neumaier's compensation, in input order.
pub(super) fn compensated_sum(values: impl Iterator<Item = f64>) -> f64 {
    let (mut sum, mut carry) = (0.0_f64, 0.0_f64);
    for v in values {
        let t = sum + v;
        if sum.abs() >= v.abs() {
            carry += (sum - t) + v;
        } else {
            carry += (v - t) + sum;
        }
        sum = t;
    }
    sum + carry
}

fn widen(range: &mut Option<(f64, f64)>, value: f64) {
    *range = Some(range.map_or((value, value), |(low, high)| {
        (low.min(value), high.max(value))
    }));
}

/// The estimator of equations 12 and 13 on given predictions, with the
/// influence function and its standard error.
fn estimate_core(
    data: &MissingData<'_>,
    p: &MissingPredictions<'_>,
    options: &MissingDid,
) -> Result<Core, Error> {
    let n = data.treated.len();
    let nested = match (options.assumption, p.nested_control) {
        (MissingAssumption::MarX, None) => None,
        (MissingAssumption::MarXY1, Some(eta)) => Some(eta),
        _ => return Err(Error::NestedRegression),
    };
    let mut columns: Vec<(&'static str, &[f64])> = vec![
        ("propensity", p.propensity),
        ("gamma_treated", p.gamma_treated),
        ("gamma_control", p.gamma_control),
        ("pre_treated", p.pre_treated),
        ("post_control", p.post_control),
        ("pre_control", p.pre_control),
    ];
    if let Some(eta) = nested {
        columns.push(("nested_control", eta));
    }
    for &(what, values) in &columns {
        epistat_core::check::same_length(what, n, values.len())?;
        epistat_core::check::finite(what, values)?;
    }

    let mut propensity_range = None;
    let mut gamma_ranges = [None; 2];
    let mut counts = [0_usize; 4];
    let mut terms = Vec::with_capacity(n);
    for i in 0..n {
        let y1 = data.outcome_post[i];
        let y0 = data.outcome_pre[i];
        let term = if data.treated[i] {
            counts[0] += 1;
            let m01 = p.pre_treated[i];
            let augmentation = match y0 {
                Some(y0) => {
                    counts[2] += 1;
                    let gamma = p.gamma_treated[i];
                    check_gamma(i, gamma, options)?;
                    widen(&mut gamma_ranges[0], gamma);
                    (y0 - m01) / gamma
                }
                None => 0.0,
            };
            let eta = nested.map_or(p.pre_control[i], |eta| eta[i]);
            y1 - (m01 + augmentation) - p.post_control[i] + eta
        } else {
            counts[1] += 1;
            let pi = match options.propensity_rule {
                PropensityRule::Truncate { lower, upper } => {
                    p.propensity[i].clamp(lower.value(), upper.value())
                }
                _ => p.propensity[i],
            };
            if !(pi > 0.0 && pi < 1.0) {
                return Err(Error::PropensityRange { unit: i, value: pi });
            }
            widen(&mut propensity_range, pi);
            let m00 = p.pre_control[i];
            let augmentation = match y0 {
                Some(y0) => {
                    counts[3] += 1;
                    let gamma = p.gamma_control[i];
                    check_gamma(i, gamma, options)?;
                    widen(&mut gamma_ranges[1], gamma);
                    (y0 - m00) / gamma
                }
                None => 0.0,
            };
            let bracket = match nested {
                None => y1 - p.post_control[i] - augmentation,
                Some(eta) => y1 - (m00 + augmentation) - p.post_control[i] + eta[i],
            };
            -(pi / (1.0 - pi)) * bracket
        };
        terms.push(term);
    }
    let n_treated = counts[0] as f64;
    let att = compensated_sum(terms.iter().copied()) / n_treated;
    let scale = n as f64 / n_treated;
    let influence: Vec<f64> = terms
        .iter()
        .zip(data.treated)
        .map(|(&t, &a)| scale * (if a { t - att } else { t }))
        .collect();
    let se = match data.clusters() {
        None => standard_error_from_influence(&influence),
        Some(clusters) => clustered_standard_error(&influence, clusters),
    };
    let ci = normal_interval(att, se, options.level.confidence_value());
    let Some(propensity_range) = propensity_range else {
        return Err(Error::NoComparison);
    };
    Ok(Core {
        estimate: estimate_from(att, se, ci, options.level),
        influence,
        counts,
        propensity_range,
        gamma_ranges,
    })
}

fn check_gamma(unit: usize, gamma: f64, options: &MissingDid) -> Result<(), Error> {
    if gamma > options.gamma_floor && gamma > 0.0 && gamma <= 1.0 {
        Ok(())
    } else {
        Err(Error::MissingnessRange {
            unit,
            value: gamma,
            floor: options.gamma_floor,
        })
    }
}

#[cfg(test)]
mod tests;

two_period_estimator!(MissingDid, MissingDidFit);
