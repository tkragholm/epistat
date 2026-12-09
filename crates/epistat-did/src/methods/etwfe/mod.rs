//! Wooldridge's extended two-way fixed-effects regression \[1\] and its
//! average effects, as `etwfe::etwfe` and `etwfe::emfx` 0.6.2 compute them
//! \[2\], for linear models and, with cohort and period dummies, for Poisson
//! and logit models.
//!
//! # Algorithm
//!
//! For unit $i$ in period $t$, first treated in period $g_i$, with
//! covariates $x_{it}$ and their deviations $\ddot x_{it} = x_{it} - \bar x_{g_i}$
//! from the mean of the unit's cohort (over every row of the input,
//! unweighted, as `etwfe` demeans), the regression is
//!
//! $$
//! \begin{aligned}
//! y_{it} = {} & a_{g_i} + l_t + x_{it}^\top b + \sum_{g \ne r} \mathbf{1}(g_i = g) \thinspace x_{it}^\top b_g + \sum_{s \ne t_1} \mathbf{1}(t = s) \thinspace x_{it}^\top c_s \cr
//! & + \sum_{(g, s) \in C} D_{it} \mathbf{1}(g_i = g, t = s) \bigl(\tau_{gs} + \ddot x_{it}^\top d_{gs}\bigr) + e_{it}
//! \end{aligned}
//! $$
//!
//! with cohort effects $a_{g_i}$ (`etwfe`'s default) or unit effects $a_i$
//! ([`EtwfeEffects::Unit`], `ivar`), $r$ the reference cohort and $t_1$ the
//! first period. The cells $C$ and the indicator $D_{it}$ depend on the
//! controls:
//!
//! - [`EtwfeComparison::NotYetTreated`] (`cgroup = "notyet"`):
//!   $D_{it} = \mathbf{1}(t \ge g_i)$, so the cells are the treated ones and
//!   the untreated rows of every cohort are controls. Without never-treated
//!   units the last cohort is the reference and the rows from its first
//!   treated period on are removed.
//! - [`EtwfeComparison::NeverTreated`] (`cgroup = "never"`):
//!   $D_{it} = \mathbf{1}(t \ne g_i - 1)$, every cell of a treated cohort but
//!   the one before treatment, so only the never treated are controls and the
//!   cells before treatment are placebo effects.
//!
//! The reference cohort is the never treated; without them, the cohorts first
//! treated after the last period, which are never treated in the panel.
//! Cohorts first treated in or before the first period have no untreated row
//! and are removed.
//!
//! The unit or cohort and period effects are absorbed by
//! [`epistat_glm::absorb`] and the regression is fitted by
//! [`epistat_glm::feols`], so the cost is linear in the rows at a fixed
//! number of cells and covariates. The covariance is the one
//! [`Etwfe::vcov`] names, clustered by the panel's clusters or by unit
//! when it has none; `fixest`'s default, which `etwfe` keeps, is iid. The
//! intervals and p-values of the coefficients use the t distribution, with
//! $G - 1$ degrees of freedom for a clustered covariance and $n - K$
//! otherwise, as `fixest` does; those of the average effects use the normal,
//! as `marginaleffects` does.
//!
//! # Average effects
//!
//! `emfx` averages, over a set $S$ of rows, the contrast of the prediction
//! with $D = 1$ and with $D = 0$,
//!
//! $$
//! c_{it} = \tau_{g_i t} + \ddot x_{it}^\top d_{g_i t}, \qquad
//! \hat\theta = \frac{1}{\lvert S \rvert} \sum_{(i,t) \in S} c_{it} = J \hat\beta,
//! $$
//!
//! with zero for a cell without a coefficient. The rows are the treated
//! cells' (with never-treated controls, the rows of treated cohorts from
//! their first treated period on), and for [`EtwfeType::Event`] with
//! never-treated controls every row of a treated cohort; the averages are
//! overall, by cohort, by period and by event time $t - g$, and unweighted,
//! as `emfx` weights every row by one. $J$ is the mean over the rows of the
//! derivative of $c_{it}$ in the coefficients, and the delta-method variance
//! is $J V J^\top$ with $V$ the covariance of the coefficients;
//! `marginaleffects` finds $J$ by forward differences, which for this linear
//! map is exact but for rounding. The variance takes the rows and the cohort
//! means of the covariates as fixed. A zero $J$ (the cell before treatment,
//! whose coefficient the normalisation sets to zero) has no standard error.
//!
//! # Influence
//!
//! The influence function of coefficient $k$ for unit $u$ is
//!
//! $$
//! \psi_u = N_u \thinspace e_k^\top B \sum_t w_{ut} e_{ut} \tilde x_{ut}, \qquad B = (\tilde X^\top W \tilde X)^{-1},
//! $$
//!
//! with $N_u$ the units of the fit, $e_{ut}$ the residuals, $e_k$ the $k$-th
//! unit vector and $\tilde x$ the demeaned regressors, and that of an average
//! effect is $J \psi_u$. [`Influence::variance`] over unit clusters gives the
//! unit-clustered covariance without the factor $(n - 1)/(n - K)$, under the
//! [`ClusterRule`](epistat_inference::ClusterRule) of the factor $G/(G - 1)$
//! of [`Etwfe::ssc`].
//!
//! # Nonlinear models
//!
//! [`EtwfeFamily::Poisson`] and [`EtwfeFamily::Logit`] fit the Poisson (log
//! link) and logit models of `etwfe(family = "poisson" / "logit")`. `etwfe` then calls `fixest::feglm`
//! with `fe = "none"` and cohort effects: the absorbed effects become an
//! intercept $a_0$ and the dummies of the cohorts other than the reference
//! and of the periods after the first,
//!
//! $$
//! \begin{aligned}
//! g\bigl(\mathbb{E}(y_{it})\bigr) = {} & a_0 + a_{g_i} + l_t + x_{it}^\top b + \sum_{g \ne r} \mathbf{1}(g_i = g) \thinspace x_{it}^\top b_g + \sum_{s \ne t_1} \mathbf{1}(t = s) \thinspace x_{it}^\top c_s \cr
//! & + \sum_{(g, s) \in C} D_{it} \mathbf{1}(g_i = g, t = s) \bigl(\tau_{gs} + \ddot x_{it}^\top d_{gs}\bigr)
//! \end{aligned}
//! $$
//!
//! with the cells, the indicator and the covariates of the linear model and
//! $a_r = l_{t_1} = 0$. The columns are, in `etwfe`'s order, the intercept,
//! the covariates and their cohort and period slopes, the cohort and period
//! dummies, the cells and the cells' slopes ([`EtwfeTerm`]). The rows of
//! weight zero are removed, as `fixest` removes them. The model is fitted by
//! [`Glm::fit_rows`](epistat_glm::Glm::fit_rows), the iteration of R's
//! `glm.fit` \[3\] on rows formed block by block, so the memory is that of the
//! panel and the cost linear in the rows; `feglm` iterates the same way, and
//! both stop when the deviance $D$ changes by less than
//! $\mathrm{tol} \cdot (\lvert D \rvert + 0.1)$.
//!
//! With $B = (X^\top W X)^{-1}$ at the working weights of the last
//! iteration, the scores $s_i = w_i (y_i - \mu_i) x_i$ with $w_i$ the prior
//! weights, $n$ rows and $K$ coefficients, the covariances are those of
//! `fixest` for a model without fixed effects:
//!
//! $$
//! \begin{aligned}
//! \text{iid:} \quad & \frac{n - 1}{n - K} B \cr
//! \text{hetero:} \quad & \frac{n}{n - K} B \Bigl(\sum_i s_i s_i^\top\Bigr) B \cr
//! \text{cluster:} \quad & \frac{G}{G - 1} \cdot \frac{n - 1}{n - K} B \Bigl(\sum_g s_g s_g^\top\Bigr) B
//! \end{aligned}
//! $$
//!
//! with $s_g$ the sum of the scores of cluster $g$, the factors in $n$ and
//! $K$ dropped without [`Ssc::k_adj`] and the one in $G$ without
//! [`Ssc::g_adj`]. `fixest`'s default is iid.
//!
//! `emfx` averages over the rows of the linear case the contrast of the
//! predicted mean with $D = 1$ and with $D = 0$, $\mu = g^{-1}$:
//!
//! $$
//! \begin{aligned}
//! \hat\theta &= \frac{1}{\lvert S \rvert} \sum_{(i,t) \in S} \bigl(\mu(\eta^1_{it}) - \mu(\eta^0_{it})\bigr), \qquad \eta^1_{it} = \eta^0_{it} + \tau_{g_i t} + \ddot x_{it}^\top d_{g_i t} \cr
//! J &= \frac{1}{\lvert S \rvert} \sum_{(i,t) \in S} \bigl(\mu^{\prime}(\eta^1_{it}) \thinspace x^1_{it} - \mu^{\prime}(\eta^0_{it}) \thinspace x^0_{it}\bigr)
//! \end{aligned}
//! $$
//!
//! with $x^0$ the row's design without its cell and $x^1$ with it, and
//! $\operatorname{Var}(\hat\theta) = J V J^\top$. `marginaleffects` finds $J$
//! by forward differences with steps
//! $\max(\lvert \beta_j \rvert \sqrt{\epsilon}, 10^{-10})$, which err by
//! about half the step times the second derivative; here $J$ is exact. The
//! influence function of a coefficient for unit $u$ is
//! $N_u B \sum_{i \in u} s_i$, and that of an average $J \psi_u$;
//! [`Influence::variance`] over unit clusters gives the unit-clustered
//! covariance without the factor $(n - 1)/(n - K)$.
//! The intervals and p-values of the coefficients and of the averages use the
//! normal distribution, as `fixest` does for these families and
//! `marginaleffects` for every model.
//!
//! `emfx` replaces the rows by their cohort and period means from 500 000
//! rows on (`compress = "auto"`), which for these models changes the
//! averages; here every row enters, as with `compress = FALSE`. `fixest`
//! forms the clustered and robust scores from the working residuals of the
//! last iteration, at the coefficients before the last update; here they are
//! taken at the estimates. The two differ at the size of the convergence
//! criterion. The clusters are those of the panel, one variable.
//!
//! # Where this differs from `etwfe` 0.6.2
//!
//! `etwfe` takes as reference one cohort value: the smallest of those after
//! the last period, else the smallest before the first period, else the last
//! cohort. When never-treated units coded before the first period sit beside
//! a cohort treated after the last, that cohort becomes the reference and the
//! never treated are taken as treated in every period; cohorts treated before
//! the first period are kept as treated in every period. Here the never
//! treated and every cohort treated after the last period are controls, and
//! the always treated are removed.
//!
//! # References
//!
//! 1. Wooldridge JM. Two-way fixed effects, the two-way Mundlak regression,
//!    and difference-in-differences estimators. Empir Econ.
//!    2025;69:2545-87. doi:10.1007/s00181-025-02807-z (working paper 2021)
//! 2. McDermott G. The R package `etwfe` 0.6.2: `etwfe` and `emfx`; with
//!    `marginaleffects` 1.0.0 (`slopes`) and `fixest` 0.14.2 (`feols`,
//!    `feglm`).
//! 3. R Core Team. Fitting generalized linear models: `glm` and `glm.fit`.
//!    Help pages of the stats package of R.

mod glm;

use epistat_core::{
    Acceptances, Diagnostics, FitError, FitPolicy, InputError, Table, Vcov, WeightKind,
};
use std::collections::BTreeSet;

use epistat_core::{Covariance, Estimate, Level};
use epistat_glm::{Absorb, Feols, FeolsVcov, FixedEffects, Singletons, Ssc};
use epistat_inference::Influence;
use epistat_linalg::Mat;

use crate::error::{Error, ORIGIN};
use crate::methods::fe_output::TableSpec;
use crate::methods::fe_output::{self, Reference};
use crate::methods::staggered::StaggeredPanel;
use epistat_core::EffectScale;
use epistat_stats::sum::compensated;

/// The family of the regression, each with its canonical link.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum EtwfeFamily {
    /// The linear model with absorbed fixed effects, `etwfe`'s default.
    #[default]
    Gaussian,
    /// Poisson with the log link (`family = "poisson"`).
    Poisson,
    /// Binomial with the logit link (`family = "logit"`).
    Logit,
}

/// The controls of the regression.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum EtwfeComparison {
    /// The untreated rows of every cohort (`cgroup = "notyet"`), `etwfe`'s
    /// default.
    NotYetTreated,
    /// The never treated only (`cgroup = "never"`).
    NeverTreated,
}

/// The fixed effects besides the periods.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum EtwfeEffects {
    /// One per cohort, `etwfe`'s default.
    #[default]
    Cohort,
    /// One per unit (`ivar`), for the linear model.
    Unit,
}

panel_spec! {
    /// Wooldridge's extended two-way fixed-effects regression and its
    /// average effects, as `etwfe::etwfe` and `etwfe::emfx` compute them,
    /// with the defaults of `etwfe` and of `fixest::feols` and `feglm`. The
    /// controls define the estimate, so [`new`](Self::new) takes them.
    ///
    /// [`fit`](Self::fit) reads the columns its roles name from a table, one
    /// row per unit and period, and sorts them by unit and period;
    /// [`fit_data`](Self::fit_data) takes a [`StaggeredPanel`] and ignores
    /// the roles. A Poisson or logit model that has not converged is refused
    /// unless the fit policy accepts it.
    #[derive(Clone, Debug, PartialEq)]
    pub struct Etwfe {
        required {
            /// The comparison group.
            comparison / get_comparison: EtwfeComparison, r "cgroup";
        }
        optional {
            /// The family; by default the linear model.
            family / get_family: EtwfeFamily = EtwfeFamily::Gaussian, r "family";
            /// The fixed effects; by default the cohorts. The Poisson and
            /// logit models take cohort effects only.
            effects / get_effects: EtwfeEffects = EtwfeEffects::Cohort, r "ivar";
            /// The small-sample correction of the covariance; for the
            /// Poisson and logit models only [`Ssc::k_adj`] and [`Ssc::g_adj`] apply, as
            /// they have no fixed effects.
            ssc / get_ssc: Ssc = Ssc::new(), r "ssc";
            /// The demeaning of the linear model, `fixef.tol` and
            /// `fixef.iter`.
            absorb / get_absorb: Absorb = Absorb::new(), r "fixef.tol";
            /// The convergence tolerance of the deviance of the Poisson and
            /// logit models; by default `1e-8`.
            tolerance / get_tolerance: f64 = 1e-8, r "glm.tol";
            /// The largest number of iterations of the Poisson and logit
            /// models; by default 25.
            max_iterations / get_max_iterations: usize = 25, r "glm.iter";
            /// What the Poisson and logit fits accept. Strict, the default,
            /// refuses a fit whose deviance has not converged within the
            /// iterations, with the fit inside the error.
            policy / get_policy: FitPolicy = FitPolicy::strict(), r _;
            /// The level of the intervals.
            level / get_level: Level = Level::P95, r _;
        }
        maybe {
            /// The covariance of the coefficients, from which the standard
            /// errors of the average effects follow: [`Vcov::ModelBased`]
            /// is `vcov = "iid"`, [`Vcov::Robust`] `"hetero"` and
            /// [`Vcov::Cluster`] clustered by the cluster role, refused
            /// without one. Unset, clustered when there are clusters and
            /// otherwise iid, `fixest`'s default.
            vcov / get_vcov: Vcov, r "vcov";
        }
        weights: WeightKind::Prior, "The prior weights, `Weights::prior(column)`; weights of another kind are refused. The column holds the prior weights of the regression, `etwfe`'s `weights`.";
    }
}

/// A column of the regression.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EtwfeTerm {
    /// The intercept of the Poisson and logit models.
    Intercept,
    /// The dummy of a cohort other than the reference, in the Poisson and
    /// logit models.
    Cohort(i64),
    /// The dummy of a period after the first, in the Poisson and logit
    /// models.
    Period(i64),
    /// Covariate `k`.
    Covariate(usize),
    /// Covariate `k` on the rows of a cohort.
    CohortSlope {
        /// The cohort.
        cohort: i64,
        /// The covariate.
        covariate: usize,
    },
    /// Covariate `k` on the rows of a period.
    PeriodSlope {
        /// The period.
        period: i64,
        /// The covariate.
        covariate: usize,
    },
    /// The cell indicator $D_{it} \mathbf{1}(g_i = g, t = s)$, the effect
    /// $\tau_{gs}$ at the cohort's mean covariates.
    Cell {
        /// The cohort.
        cohort: i64,
        /// The period.
        period: i64,
    },
    /// The cell indicator times the cohort-demeaned covariate `k`.
    CellSlope {
        /// The cohort.
        cohort: i64,
        /// The period.
        period: i64,
        /// The covariate.
        covariate: usize,
    },
}

/// One coefficient.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct EtwfeCoefficient {
    /// Its column.
    pub term: EtwfeTerm,
    /// The coefficient with its standard error, interval and p-value, `None`
    /// when the column is collinear.
    pub estimate: Option<Estimate>,
}

/// The averages of `emfx`.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EtwfeType {
    /// Over every row (`type = "simple"`).
    Simple,
    /// By cohort (`"group"`).
    Group(i64),
    /// By period (`"calendar"`).
    Calendar(i64),
    /// By event time `t - g` (`"event"`).
    Event(i64),
}

/// One average effect.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct EtwfeEffect {
    term: EtwfeType,
    estimate: Estimate,
    n_rows: usize,
}

impl EtwfeEffect {
    /// What it averages.
    #[must_use]
    pub const fn term(&self) -> EtwfeType {
        self.term
    }

    /// The mean contrast, with the standard error $\sqrt{J V J^\top}$ (`None`
    /// when $J$ is zero or the covariance undefined), its interval and p-value.
    #[must_use]
    pub const fn estimate(&self) -> &Estimate {
        &self.estimate
    }

    /// The rows it averages.
    #[must_use]
    pub const fn n_rows(&self) -> usize {
        self.n_rows
    }
}

/// An extended two-way fixed-effects fit and its average effects.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct EtwfeFit {
    pub(crate) table: TableSpec,
    coefficients: Vec<EtwfeCoefficient>,
    covariance: Covariance,
    effects: Vec<EtwfeEffect>,
    effect_covariance: Covariance,
    effect_influence: Option<Influence>,
    influence: Option<Influence>,
    df_k: usize,
    n_units: usize,
    n_rows: usize,
    removed_singletons: usize,
    excluded_rows: usize,
    deviance: Option<f64>,
    iterations: Option<usize>,
    converged: bool,
    pub(crate) level: Level,
    pub(crate) diagnostics: Diagnostics,
}

impl EtwfeFit {
    /// The coefficients in `etwfe`'s order: for the Poisson and logit models
    /// the intercept first; the covariates and their cohort and period
    /// slopes; for the Poisson and logit models the cohort and period
    /// dummies; the cells by cohort and period; and the cells' slopes by
    /// covariate.
    #[must_use]
    pub fn estimates(&self) -> &[EtwfeCoefficient] {
        &self.coefficients
    }

    /// The covariance of the coefficients, `None` for dropped columns and,
    /// for the Poisson and logit models, everywhere when a factor of the
    /// correction does not exist.
    #[must_use]
    pub const fn covariance(&self) -> &Covariance {
        &self.covariance
    }

    /// The average effects on the scale of the mean: overall, by cohort, by
    /// period and by event time, each in increasing key.
    #[must_use]
    pub fn effects(&self) -> &[EtwfeEffect] {
        &self.effects
    }

    /// $J V J^\top$ over the average effects.
    #[must_use]
    pub const fn effect_covariance(&self) -> &Covariance {
        &self.effect_covariance
    }

    /// The influence function of each average effect, one column each in
    /// their order with one value per unit in the fit in increasing code.
    #[must_use]
    pub fn effect_influence(&self) -> Option<&Influence> {
        self.effect_influence.as_ref()
    }

    /// The influence functions of the coefficients that were estimated, one
    /// column each in their order, with one value per unit in the fit in
    /// increasing code; `None` when no coefficient was estimated.
    /// [`EtwfeFit::influence_of`] finds the column of a coefficient.
    #[must_use]
    pub fn influence(&self) -> Option<&Influence> {
        self.influence.as_ref()
    }

    /// The $K$ of the small-sample correction.
    #[must_use]
    pub const fn df_k(&self) -> usize {
        self.df_k
    }

    /// The units in the fit.
    #[must_use]
    pub const fn n_units(&self) -> usize {
        self.n_units
    }

    /// The rows in the fit.
    #[must_use]
    pub const fn n_rows(&self) -> usize {
        self.n_rows
    }

    /// The rows removed as singletons by the linear model.
    #[must_use]
    pub const fn removed_singletons(&self) -> usize {
        self.removed_singletons
    }

    /// The rows removed before the fit: those of always-treated cohorts and,
    /// without never-treated units under not-yet-treated controls, those
    /// from the last cohort's first treated period on; for the Poisson and
    /// logit models also those of weight zero.
    #[must_use]
    pub const fn excluded_rows(&self) -> usize {
        self.excluded_rows
    }

    /// The residual deviance of the Poisson and logit models.
    #[must_use]
    pub const fn deviance(&self) -> Option<f64> {
        self.deviance
    }

    /// The iterations of the Poisson and logit models.
    #[must_use]
    pub const fn iterations(&self) -> Option<usize> {
        self.iterations
    }

    /// Whether the deviance converged within the iterations; true for the
    /// linear model.
    #[must_use]
    pub const fn converged(&self) -> bool {
        self.converged
    }
}

impl EtwfeFit {
    /// The influence function of coefficient `j`; `None` for a dropped
    /// coefficient or one out of range.
    #[must_use]
    pub fn influence_of(&self, j: usize) -> Option<&[f64]> {
        let defined = self.coefficients.iter().map(|c| c.estimate.is_some());
        fe_output::column_of(self.influence.as_ref(), defined, j)
    }
}

impl Etwfe {
    /// The regression and its average effects of the columns of `table` that the roles name.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with [`Error::Input`] for a role that is not
    /// set, a column that is missing, of the wrong kind or null where it may
    /// not be, and the checks of [`StaggeredPanel`]; otherwise as
    /// [`fit_data`](Self::fit_data).
    pub fn fit(&self, table: &Table<'_>) -> Result<EtwfeFit, FitError<EtwfeFit, Error>> {
        let bound = self.bind(table)?;
        bound.dropped.record(self.fit_data(&bound.view()?))
    }

    /// The regression and its average effects of `panel`; the roles are not read.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`], with the fit, for a Poisson or logit model
    /// that has not converged and a policy that does not accept it.
    /// [`FitError::Failed`] with [`Error::NoNeverTreated`] for never-treated
    /// controls without never-treated units, [`Error::NoTreatment`] for no
    /// treated cell, [`Error::Periods`] for periods out of range,
    /// [`Error::Unsupported`] for unit effects in a Poisson or logit model
    /// and for repeated cross-sections, and [`Error::Glm`] for the errors of
    /// the fit, among them [`epistat_glm::Error::Response`] for a response
    /// outside the family's support (its row that of the input row).
    pub fn fit_data(
        &self,
        panel: &StaggeredPanel<'_>,
    ) -> Result<EtwfeFit, FitError<EtwfeFit, Error>> {
        let fit = estimate(panel, self)?;
        FitError::check(fit, ORIGIN)
    }
}

/// The regression of `options` on `panel`.
fn estimate(panel: &StaggeredPanel<'_>, options: &Etwfe) -> Result<EtwfeFit, Error> {
    match glm::model(options.family) {
        None => fit_linear(panel, options),
        Some(_) if options.effects == EtwfeEffects::Unit => Err(Error::Unsupported {
            what: "unit effects in a Poisson or logit model",
        }),
        Some((family, link)) => glm::fit(panel, options, family, link),
    }
}

/// The covariance of the coefficients as `fixest` names it, with the
/// cluster codes `ways` for a clustered one.
const fn feols_vcov<'c>(vcov: Vcov, ways: &'c [&'c [u32]]) -> FeolsVcov<'c> {
    match vcov {
        Vcov::ModelBased => FeolsVcov::Iid,
        Vcov::Robust => FeolsVcov::Hetero,
        _ => FeolsVcov::Cluster(ways),
    }
}

impl Etwfe {
    /// The covariance a fit of a panel with or without clusters uses: the
    /// one set, or by default clustered with clusters and model based
    /// without.
    pub(crate) fn covariance(&self, clustered: bool) -> Result<Vcov, Error> {
        match self.vcov {
            Some(Vcov::Cluster) if !clustered => {
                Err(InputError::RoleNotSet { role: "cluster" }.into())
            }
            Some(vcov) => Ok(vcov),
            None if clustered => Ok(Vcov::Cluster),
            None => Ok(Vcov::ModelBased),
        }
    }
}

/// The cohort of a row as a key: `None` for never treated.
type Key = Option<i64>;

/// The reference, the cells, the columns and the rows of the regression of
/// one panel under one choice of controls, shared by the linear and the
/// nonlinear fits.
struct Layout<'p> {
    panel: &'p StaggeredPanel<'p>,
    control: EtwfeComparison,
    /// The number of covariates.
    p: usize,
    /// The period codes of the fixed effects, from 0.
    time: Vec<u32>,
    /// Every cohort, never treated left out.
    cohorts: BTreeSet<i64>,
    /// The cohorts with cell indicators.
    treated: Vec<i64>,
    excluded: Vec<bool>,
    excluded_rows: usize,
    /// The index of each row's cohort: 0 for never treated, then the
    /// cohorts in increasing order.
    row_key: Vec<usize>,
    /// The cohort means of the covariates, `row_key` by covariate.
    means: Vec<f64>,
    /// The cohorts other than the reference with rows in the fit.
    slope_cohorts: Vec<i64>,
    /// The periods after the first with rows in the fit.
    slope_periods: Vec<i64>,
    cells: Vec<(i64, i64)>,
    /// The cell of each row whose indicator is one.
    row_cell: Vec<Option<usize>>,
    /// The columns of the linear regression.
    terms: Vec<EtwfeTerm>,
    /// The position of the first cell among `terms`.
    first_cell: usize,
}

impl<'p> Layout<'p> {
    fn new(panel: &'p StaggeredPanel<'p>, control: EtwfeComparison) -> Result<Self, Error> {
        let n = panel.len();
        let time = panel.period_codes().ok_or(Error::Periods)?;
        let p = panel.covariates().map_or(0, |x| x.ncols());
        let Some(t_first) = panel.period().iter().copied().min() else {
            return Err(Error::NoTreatment);
        };
        let t_last = panel.period().iter().copied().max().unwrap_or(t_first);

        // The reference, the treated cohorts and the rows removed.
        let cohorts: BTreeSet<i64> = panel.first_treated().iter().flatten().copied().collect();
        let has_never = panel.first_treated().iter().any(Option::is_none);
        let after: Vec<i64> = cohorts.iter().copied().filter(|&g| g > t_last).collect();
        let mut treated: Vec<i64> = cohorts
            .iter()
            .copied()
            .filter(|&g| g > t_first && g <= t_last)
            .collect();
        let (reference, cutoff): (Key, Option<i64>) = if has_never {
            (None, None)
        } else if let Some(&g) = after.first() {
            (Some(g), None)
        } else if control == EtwfeComparison::NeverTreated {
            return Err(Error::NoNeverTreated);
        } else {
            let last = treated.pop().ok_or(Error::NoTreatment)?;
            (Some(last), Some(last))
        };
        let excluded: Vec<bool> = (0..n)
            .map(|i| {
                panel.first_treated()[i].is_some_and(|g| g <= t_first)
                    || cutoff.is_some_and(|c| panel.period()[i] >= c)
            })
            .collect();
        let excluded_rows = excluded.iter().filter(|&&b| b).count();

        // The cohort means of the covariates, over every row of the input.
        let key_index = |g: Key| -> usize {
            g.map_or(0, |g| 1 + cohorts.iter().position(|&c| c == g).unwrap_or(0))
        };
        let groups = 1 + cohorts.len();
        let mut means = vec![0.0; groups * p];
        let mut counts = vec![0usize; groups];
        let row_key: Vec<usize> = panel
            .first_treated()
            .iter()
            .map(|&g| key_index(g))
            .collect();
        for (i, &k) in row_key.iter().enumerate() {
            counts[k] += 1;
            if let Some(x) = panel.covariates() {
                for j in 0..p {
                    means[k * p + j] += x[(i, j)];
                }
            }
        }
        for k in 0..groups {
            for j in 0..p {
                if counts[k] > 0 {
                    means[k * p + j] /= counts[k] as f64;
                }
            }
        }

        let mut layout = Self {
            panel,
            control,
            p,
            time,
            cohorts,
            treated,
            excluded,
            excluded_rows,
            row_key,
            means,
            slope_cohorts: Vec::new(),
            slope_periods: Vec::new(),
            cells: Vec::new(),
            row_cell: Vec::new(),
            terms: Vec::new(),
            first_cell: 0,
        };

        // The columns.
        let kept_rows = |i: usize| !layout.excluded[i];
        layout.slope_cohorts = layout
            .cohorts
            .iter()
            .copied()
            .filter(|&g| {
                Some(g) != reference
                    && (0..n).any(|i| kept_rows(i) && panel.first_treated()[i] == Some(g))
            })
            .collect();
        layout.slope_periods = (0..n)
            .filter(|&i| kept_rows(i) && panel.period()[i] != t_first)
            .map(|i| panel.period()[i])
            .collect::<BTreeSet<i64>>()
            .into_iter()
            .collect();
        layout.cells = (0..n)
            .filter(|&i| layout.indicator(i))
            .map(|i| (panel.first_treated()[i].unwrap_or(0), panel.period()[i]))
            .collect::<BTreeSet<(i64, i64)>>()
            .into_iter()
            .collect();
        if layout.cells.is_empty() {
            return Err(Error::NoTreatment);
        }
        let mut terms: Vec<EtwfeTerm> = (0..p).map(EtwfeTerm::Covariate).collect();
        for k in 0..p {
            terms.extend(
                layout
                    .slope_cohorts
                    .iter()
                    .map(|&cohort| EtwfeTerm::CohortSlope {
                        cohort,
                        covariate: k,
                    }),
            );
        }
        for k in 0..p {
            terms.extend(
                layout
                    .slope_periods
                    .iter()
                    .map(|&period| EtwfeTerm::PeriodSlope {
                        period,
                        covariate: k,
                    }),
            );
        }
        layout.first_cell = terms.len();
        terms.extend(
            layout
                .cells
                .iter()
                .map(|&(cohort, period)| EtwfeTerm::Cell { cohort, period }),
        );
        for k in 0..p {
            terms.extend(
                layout
                    .cells
                    .iter()
                    .map(|&(cohort, period)| EtwfeTerm::CellSlope {
                        cohort,
                        period,
                        covariate: k,
                    }),
            );
        }
        layout.terms = terms;
        layout.row_cell = (0..n)
            .map(|i| {
                if layout.indicator(i) {
                    layout.cell_of(i)
                } else {
                    None
                }
            })
            .collect();
        Ok(layout)
    }

    fn n(&self) -> usize {
        self.panel.len()
    }

    fn is_treated(&self, g: Key) -> bool {
        g.is_some_and(|g| self.treated.binary_search(&g).is_ok())
    }

    /// Whether the cell indicator $D_{it} \mathbf{1}(g_i = g, t = s)$ of row
    /// $i$ is one for its own cohort and period.
    fn indicator(&self, i: usize) -> bool {
        let g = self.panel.first_treated()[i];
        if self.excluded[i] || !self.is_treated(g) {
            return false;
        }
        let g = g.unwrap_or(0);
        match self.control {
            EtwfeComparison::NotYetTreated => self.panel.period()[i] >= g,
            EtwfeComparison::NeverTreated => self.panel.period()[i] != g - 1,
        }
    }

    /// Covariate `j` of row `i` less its cohort mean.
    fn demeaned(&self, i: usize, j: usize) -> f64 {
        self.panel.covariates().map_or(0.0, |x| {
            x[(i, j)] - self.means[self.row_key[i] * self.p + j]
        })
    }

    /// The cell of row `i`'s cohort and period, whatever its indicator.
    fn cell_of(&self, i: usize) -> Option<usize> {
        let g = self.panel.first_treated()[i]?;
        self.cells.binary_search(&(g, self.panel.period()[i])).ok()
    }

    /// The prior weights of the fit: zero for the rows removed, `None` when
    /// every row has weight one.
    fn fit_weights(&self) -> Option<Vec<f64>> {
        (self.panel.weights().is_some() || self.excluded_rows > 0).then(|| {
            (0..self.n())
                .map(|i| {
                    if self.excluded[i] {
                        0.0
                    } else {
                        self.panel.weights().map_or(1.0, |w| w[i])
                    }
                })
                .collect()
        })
    }

    /// Whether row `i` enters the effects overall, by cohort and by period.
    fn effect_row(&self, i: usize) -> bool {
        match self.control {
            EtwfeComparison::NotYetTreated => self.indicator(i),
            EtwfeComparison::NeverTreated => {
                self.indicator(i)
                    && self.panel.period()[i] >= self.panel.first_treated()[i].unwrap_or(0)
            }
        }
    }

    /// Whether row `i` enters the effects by event time.
    fn event_row(&self, i: usize) -> bool {
        match self.control {
            EtwfeComparison::NotYetTreated => self.indicator(i),
            EtwfeComparison::NeverTreated => {
                !self.excluded[i] && self.is_treated(self.panel.first_treated()[i])
            }
        }
    }

    /// The averages of `emfx`.
    fn averages(&self) -> Averages {
        let panel = self.panel;
        let set = |f: &dyn Fn(usize) -> Option<i64>| -> Vec<i64> {
            (0..self.n())
                .filter_map(f)
                .collect::<BTreeSet<i64>>()
                .into_iter()
                .collect()
        };
        let group = set(&|i| {
            self.effect_row(i)
                .then(|| panel.first_treated()[i].unwrap_or(0))
        });
        let calendar = set(&|i| self.effect_row(i).then_some(panel.period()[i]));
        let event = set(&|i| {
            self.event_row(i)
                .then(|| panel.period()[i] - panel.first_treated()[i].unwrap_or(0))
        });
        let mut keys: Vec<EtwfeType> = vec![EtwfeType::Simple];
        keys.extend(group.iter().map(|&g| EtwfeType::Group(g)));
        keys.extend(calendar.iter().map(|&t| EtwfeType::Calendar(t)));
        keys.extend(event.iter().map(|&e| EtwfeType::Event(e)));
        Averages {
            keys,
            group,
            calendar,
            event,
        }
    }
}

/// The averages of `emfx`: overall, by cohort, by period and by event time,
/// each in increasing key.
struct Averages {
    keys: Vec<EtwfeType>,
    group: Vec<i64>,
    calendar: Vec<i64>,
    event: Vec<i64>,
}

impl Averages {
    /// The averages row `i` enters, `usize::MAX` in the slots of those it
    /// does not: overall, by cohort, by period and by event time. `None`
    /// when it enters none.
    fn targets(&self, layout: &Layout<'_>, i: usize) -> Option<[usize; 4]> {
        let in_effect = layout.effect_row(i);
        let in_event = layout.event_row(i);
        if !in_effect && !in_event {
            return None;
        }
        let panel = layout.panel;
        let g = panel.first_treated()[i].unwrap_or(0);
        let g_offset = 1;
        let c_offset = g_offset + self.group.len();
        let e_offset = c_offset + self.calendar.len();
        let mut targets = [usize::MAX; 4];
        if in_effect {
            targets[0] = 0;
            targets[1] = g_offset + self.group.binary_search(&g).unwrap_or(0);
            targets[2] = c_offset + self.calendar.binary_search(&panel.period()[i]).unwrap_or(0);
        }
        if in_event {
            targets[3] = e_offset
                + self
                    .event
                    .binary_search(&(panel.period()[i] - g))
                    .unwrap_or(0);
        }
        Some(targets)
    }
}

/// The units of the rows `rows`, in increasing code, and the position of
/// each row's unit among them.
fn unit_codes(unit: &[u32], rows: &[usize]) -> (Vec<u32>, Vec<u32>) {
    let unit_rows: Vec<u32> = rows.iter().map(|&i| unit[i]).collect();
    let mut units: Vec<u32> = unit_rows.clone();
    units.sort_unstable();
    units.dedup();
    let codes: Vec<u32> = unit_rows
        .iter()
        .map(|u| u32::try_from(units.binary_search(u).unwrap_or(0)).unwrap_or(u32::MAX))
        .collect();
    (units, codes)
}

/// The linear model of [`Etwfe::fit_data`].
#[expect(
    clippy::too_many_lines,
    reason = "one pass from the layout to the design, the fit and the averages"
)]
fn fit_linear(panel: &StaggeredPanel<'_>, options: &Etwfe) -> Result<EtwfeFit, Error> {
    let layout = Layout::new(panel, options.comparison)?;
    let n = layout.n();
    let p = layout.p;
    let terms = &layout.terms;
    let first_cell = layout.first_cell;
    let n_cells = layout.cells.len();
    let row_cell = &layout.row_cell;
    let excluded_rows = layout.excluded_rows;
    let slope_cohorts = &layout.slope_cohorts;
    let slope_periods = &layout.slope_periods;

    let q = terms.len();
    let mut x = Mat::<f64>::zeros(n, q);
    if let Some(cov) = panel.covariates() {
        let gc = slope_cohorts.len();
        let tc = slope_periods.len();
        for i in 0..n {
            let cohort_slot =
                panel.first_treated()[i].and_then(|g| slope_cohorts.binary_search(&g).ok());
            let period_slot = slope_periods.binary_search(&panel.period()[i]).ok();
            for k in 0..p {
                let v = cov[(i, k)];
                x[(i, k)] = v;
                if let Some(a) = cohort_slot {
                    x[(i, p + k * gc + a)] = v;
                }
                if let Some(b) = period_slot {
                    x[(i, p + p * gc + k * tc + b)] = v;
                }
            }
        }
    }
    for (i, c) in row_cell.iter().enumerate() {
        if let Some(c) = *c {
            x[(i, first_cell + c)] = 1.0;
            for k in 0..p {
                x[(i, first_cell + n_cells * (k + 1) + c)] = layout.demeaned(i, k);
            }
        }
    }
    let fit_weights = layout.fit_weights();
    let cohort_code: Vec<u32>;
    let first_factor: &[u32] = match options.effects {
        EtwfeEffects::Unit => panel.panel_unit()?,
        EtwfeEffects::Cohort => {
            cohort_code = layout
                .row_key
                .iter()
                .map(|&k| u32::try_from(k).unwrap_or(u32::MAX))
                .collect();
            &cohort_code
        }
    };
    let fe = FixedEffects::new(
        &[first_factor, &layout.time],
        fit_weights.as_deref(),
        Singletons::Remove,
    )?;
    let fit = Feols::new()
        .absorb(options.absorb)
        .fit_owned(x, panel.outcome(), &fe)?;
    let vcov_kind = options.covariance(panel.clusters().is_some())?;
    let ways = [panel.clusters().unwrap_or(panel.panel_unit()?)];
    let cov = fit.vcov(&fe, feols_vcov(vcov_kind, &ways), options.ssc)?;
    let reference = Reference::fixest_linear(&cov, fe.n_rows());
    let table = TableSpec {
        reference,
        variance: vcov_kind.variance_kind(),
        effect: EffectScale::Identity,
    };
    let coefficients: Vec<EtwfeCoefficient> = terms
        .iter()
        .enumerate()
        .map(|(j, &term)| EtwfeCoefficient {
            term,
            estimate: fit.estimates()[j].map(|b| {
                let se = cov.matrix.as_slice()[j * q + j].map(|v| v.max(0.0).sqrt());
                fe_output::estimate(b, se, options.level, reference)
            }),
        })
        .collect();

    // Influence by unit: the units are the panel's units in either case.
    let (units, unit_codes) = unit_codes(panel.panel_unit()?, fe.rows());
    let n_units = units.len();
    let sums = fit.influence_sums(&fe, &unit_codes, n_units)?;
    let mut influence = vec![None; q];
    for (a, &j) in fit.kept_columns().iter().enumerate() {
        influence[j] = Some(
            (0..n_units)
                .map(|u| n_units as f64 * sums[(u, a)])
                .collect::<Vec<f64>>(),
        );
    }

    // The averages: sums of the cell indicators and demeaned covariates over
    // each set of rows.
    let averages = layout.averages();
    let keys = &averages.keys;
    let m = keys.len();
    let width = n_cells * (1 + p);
    let mut sums_j = vec![0.0; m * width];
    let mut rows_in = vec![0usize; m];
    for i in 0..n {
        let Some(targets) = averages.targets(&layout, i) else {
            continue;
        };
        // The contrast's derivative: the row's cell and its slopes, zero
        // for a row whose cell has no column.
        let cell = layout.cell_of(i);
        for &a in targets.iter().filter(|&&a| a != usize::MAX) {
            rows_in[a] += 1;
            if let Some(c) = cell {
                sums_j[a * width + c] += 1.0;
                for k in 0..p {
                    sums_j[a * width + n_cells * (k + 1) + c] += layout.demeaned(i, k);
                }
            }
        }
    }
    // J over all columns, row by effect.
    let jacobian: Vec<Vec<f64>> = (0..m)
        .map(|a| {
            let mut row = vec![0.0; q];
            let rows = rows_in[a] as f64;
            for (c, value) in sums_j[a * width..(a + 1) * width].iter().enumerate() {
                let j = first_cell + c;
                if fit.estimates()[j].is_some() {
                    row[j] = value / rows;
                }
            }
            row
        })
        .collect();
    let mut effect_covariance = vec![None; m * m];
    for a in 0..m {
        for b in 0..m {
            let mut total = 0.0;
            let mut defined = true;
            for (i, &ja) in jacobian[a].iter().enumerate() {
                if ja == 0.0 {
                    continue;
                }
                for (j, &jb) in jacobian[b].iter().enumerate() {
                    if jb == 0.0 {
                        continue;
                    }
                    match cov.matrix.as_slice()[i * q + j] {
                        Some(v) => total += ja * jb * v,
                        None => defined = false,
                    }
                }
            }
            effect_covariance[a * m + b] = defined.then_some(total);
        }
    }
    let effects: Vec<EtwfeEffect> = keys
        .iter()
        .enumerate()
        .map(|(a, &term)| {
            let zero = jacobian[a].iter().all(|&v| v == 0.0);
            let estimate = compensated(
                jacobian[a]
                    .iter()
                    .zip(fit.estimates())
                    .map(|(j, b)| j * b.unwrap_or(0.0)),
            );
            let se = if zero {
                None
            } else {
                effect_covariance[a * m + a].map(|v| v.max(0.0).sqrt())
            };
            EtwfeEffect {
                term,
                estimate: fe_output::estimate(estimate, se, options.level, Reference::Normal),
                n_rows: rows_in[a],
            }
        })
        .collect();
    let effect_influence = effect_influence(&jacobian, &influence, n_units);
    let rule = fe_output::fixest_rule(options.ssc.g_adj);

    Ok(EtwfeFit {
        level: options.level,
        diagnostics: Diagnostics::new(Acceptances::none().with_policy(options.policy)),
        table,
        coefficients,
        covariance: cov.matrix,
        effects,
        effect_covariance: Covariance::new(m, effect_covariance)?,
        effect_influence: fe_output::influence(effect_influence, units.clone(), rule)?,
        influence: fe_output::influence(influence, units, rule)?,
        df_k: cov.df_k,
        n_units,
        n_rows: fe.n_rows(),
        removed_singletons: fe.removed_singletons(),
        excluded_rows,
        deviance: None,
        iterations: None,
        converged: true,
    })
}

/// The influence function $J \psi_u$ of each average effect, the rows of
/// `jacobian`, from those of the coefficients.
fn effect_influence(
    jacobian: &[Vec<f64>],
    influence: &[Option<Vec<f64>>],
    n_units: usize,
) -> Vec<Option<Vec<f64>>> {
    jacobian
        .iter()
        .map(|row| {
            let mut out = vec![0.0; n_units];
            for (j, &v) in row.iter().enumerate() {
                if v != 0.0
                    && let Some(psi) = &influence[j]
                {
                    for (o, s) in out.iter_mut().zip(psi) {
                        *o += v * s;
                    }
                }
            }
            Some(out)
        })
        .collect()
}

panel_estimator!(Etwfe, EtwfeFit);
