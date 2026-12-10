//! Case-cohort analysis: the Cox model on the cases and a random subcohort, with
//! the variance of the two-phase sampling, as `survival::cch`.
//!
//! In a case-cohort study covariates are known for every case and for a
//! subcohort sampled from the whole cohort at baseline, and the cohort size is
//! known. [`CaseCohort::fit`] takes the rows of those people and the indicator of the
//! subcohort, and gives the coefficients and a covariance matrix that has the
//! model part and a part for sampling the subcohort. The five methods of `cch`
//! are the five [`CaseCohortMethod`] values.
//!
//! # Notation
//!
//! $N$ is the cohort size, $n_c$ the subcohort size, $n_d$ the number of cases
//! and $n_{cd}$ the cases inside the subcohort. A row is a subcohort non-case
//! (`cc = 0`), a subcohort case (`cc = 1`) or a case outside the subcohort
//! (`cc = 2`). $\delta$ is half the smallest gap between two distinct failure
//! times.
//!
//! # Algorithm
//!
//! Every method is a sequence of [`Cox::fit`](crate::cox::Cox::fit) calls on
//! rearranged rows, followed by a few cross-products of the `dfbeta` or score
//! residuals. A row of the Cox data is (entry, exit, event), and a row that
//! `cch` gives offset $-100$ is one that must enter no denominator while still
//! providing its event.
//!
//! - Prentice \[1\]. The coefficients are those of a Cox fit on all rows where
//!   a case outside the subcohort enters at $\text{exit} - \delta$, so it is in the risk
//!   set at its own failure time only. The variance is that of a second fit on
//!   stacked rows, all cases as events with offset $-100$ (so they contribute
//!   an event and nothing to a denominator) followed by the subcohort as
//!   non-events with offset 0, started at the first fit's coefficients. With
//!   $V_m$ the model-based covariance of the second fit and $b_i$ the `dfbeta`
//!   of its subcohort rows,
//!
//!   $$
//!   V_2 = \Bigl(1 - \frac{n_c}{N}\Bigr) \sum_i b_i b_i^\top, \qquad V = V_m + V_2.
//!   $$
//!
//! - Self-Prentice \[2\]. The second fit gives the coefficients as well, so the
//!   risk sets hold the subcohort members at risk and nothing else. $V_2$ and
//!   $V$ are as for Prentice.
//! - Lin-Ying \[3\]. One fit on all rows with offset $\log w$,
//!   $w = (N - n_d) / (n_c - n_{cd})$ for subcohort non-cases and 1 for cases.
//!   With $b_i$ the `dfbeta` of the rows, $V_m$ the model-based covariance of
//!   the fit and $B_0$ the matrix whose rows are the $b_i$ of the non-cases
//!   centred at their mean,
//!
//!   $$
//!   V_2 = \Bigl(1 - \frac{n_c - n_{cd}}{N - n_d}\Bigr) B_0^\top B_0, \qquad
//!   V = V_m + V_2 \quad \text{or, Barlow,} \quad V = \sum_i \frac{b_i b_i^\top}{w_i} + V_2.
//!   $$
//!
//!   The robust form is Barlow's \[4\] variance for the sampling of the first
//!   phase as well.
//! - Borgan I and II \[5\]. Subcohort stratum $j$ has cohort size $N_j$, $m_j$
//!   members of which $m_{0j}$ are non-cases, and $d_j$ cases. Method I is the
//!   Self-Prentice rows with weight $N_j / m_j$ on the subcohort rows and 1 on
//!   the cases. Method II is the Lin-Ying rows with weight $(N_j - d_j) / m_{0j}$
//!   on the non-cases and 1 on the cases, and no offset. With $V_n$ the
//!   model-based covariance of the weighted fit, $S_j$ the covariance of the
//!   unweighted score residuals of the subcohort rows (the non-cases for II)
//!   within the stratum, centred at the stratum mean and divided by $m_j - 1$
//!   ($m_{0j} - 1$ for II), and $w_j$ the weight of the stratum,
//!
//!   $$
//!   D = \sum_j (w_j - 1) N_j S_j, \qquad V_2 = V_n D V_n, \qquad V = V_n + V_2,
//!   $$
//!
//!   with $N_j - d_j$ in place of $N_j$ for II.
//!   The proportions $N_j \sqrt{\operatorname{diag}(V_n S_j V_n)}$, scaled to sum to 1 over the
//!   strata, are returned as `optimal_allocation`, the `opt` of `cch`.
//!
//! The entry of a case outside the subcohort at $\text{exit} - \delta$ is a device of
//! `cch`: such a case must be in the risk set at its own failure time and a
//! start-stop row cannot start where it stops. $\delta$ is half the smallest gap
//! between two distinct failure times, so the entry is after every earlier
//! failure and before its own, in any time unit. Only Prentice's method uses it.
//!
//! # Where it differs from cch
//!
//! - `cch` warns and goes on for `robust` with a stratified method and for
//!   `stratum` with an unstratified one. Both are an error here, since the
//!   request has no effect.
//! - With one distinct failure time `cch` uses $\delta = 1$. Prentice's method
//!   has no estimate there, and is an error here. The other methods do not use
//!   $\delta$ and are unaffected.
//! - A stratum of Borgan's methods with one member gives `0/0` in `cch`. Here
//!   its term is 0 when its weight is 1, which is the exact answer when the
//!   whole stratum is sampled, and an error otherwise. A stratum without
//!   subcohort members (without non-case members for II) is an error.
//! - In the stacked rows of Self-Prentice, of Prentice's variance and of Borgan I
//!   a case outside the subcohort provides an event, and the risk set is the
//!   subcohort at risk. When no subcohort member is at risk at its time, `cch`
//!   forms the risk set from the other cases, whose offsets are all $-100$ and
//!   which therefore count as fully as any, and adds a term for it, an artefact
//!   of the offset. Here such a case is not an event and adds nothing, as the
//!   estimator is defined. It does not arise when every failure time has a
//!   subcohort member at risk, as in the `nwtco` data.
//! - The times are not changed by a tie rule, as `cch` passes `timefix = FALSE`.
//!   Apply [`timefix`](crate::timefix) beforehand if the times need it.
//! - `cch` fits Efron ties only. [`CoxTies::Breslow`] is available and is checked
//!   against `cch`'s own fitters with Breslow ties; exact ties are refused.
//!
//! # Scale
//!
//! Each fit is a Cox fit on at most $n_c + n_d$ rows, plus a product of
//! `dfbeta` matrices linear in the rows. The cohort is never read, only its
//! size.
//!
//! # Agreement with R
//!
//! `tests/designs/r_casecohort.rs` compares coefficients, `var`, `phase2var`, the model
//! covariance, `opt` and the iteration count of the five methods with
//! `survival::cch` 3.8.12 on the `nwtco` data of its help page, with a
//! stratified subcohort, with delayed entry, with failure times without ties,
//! with `robust = TRUE`, and with Breslow ties.
//!
//! # References
//!
//! 1. Prentice RL. A case-cohort design for epidemiologic cohort studies and
//!    disease prevention trials. Biometrika 1986;73(1):1-11.
//! 2. Self SG, Prentice RL. Asymptotic distribution theory and efficiency
//!    results for case-cohort studies. Ann Stat 1988;16(1):64-81.
//! 3. Lin DY, Ying Z. Cox regression with incomplete covariate measurements.
//!    J Am Stat Assoc 1993;88(424):1341-9.
//! 4. Barlow WE. Robust variance estimation for the case-cohort design.
//!    Biometrics 1994;50(4):1064-72.
//! 5. Borgan O, Langholz B, Samuelsen SO, Goldstein L, Pogoda J. Exposure
//!    stratified case-cohort designs. Lifetime Data Anal 2000;6(1):39-58.
//! 6. Therneau TM, Li H. Computing the Cox model for case-cohort designs.
//!    Lifetime Data Anal 1999;5(2):99-112.

use epistat_core::role::Role;
use epistat_core::{
    CodeOrder, Covariance, Diagnostics, Estimator, FitError, FitPolicy, Level, Missing, Table,
};
use epistat_linalg::design::Terms;
use epistat_linalg::{Mat, MatRef};

use crate::bind::{self, Kept, Roles};
use crate::check::{check_lengths, refuse_non_finite, refuse_non_finite_matrix};
use crate::covariance;
use crate::cox::{
    Collapse, Cox, CoxModelFit, CoxResidualKind, CoxTies, ResidualOptions, fit as cox_fit,
};
use crate::error::{Error, Result};
use crate::fitted::Naming;
use crate::surv::{Surv, SurvData};
use crate::timefix::TimeFix;
use epistat_kernels::math;

/// The offset that keeps a row out of every denominator of the partial
/// likelihood while it still provides its event, as `cch` writes it.
const OUT_OF_RISK_SETS: f64 = -100.0;

/// Most trial points of the fits, as `cch` sets them: `coxph`'s 20 for the
/// first fit and the rows of Self-Prentice and Lin-Ying, 35 for the variance
/// fit of Prentice and 25 for Borgan's methods.
const ITER_DEFAULT: usize = 20;
const ITER_PRENTICE_VARIANCE: usize = 35;
const ITER_BORGAN: usize = 25;

/// The method of the analysis, named as `method` of `cch`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum CaseCohortMethod {
    /// `"Prentice"`: the subcohort members at risk and the failing case when it
    /// is outside the subcohort.
    Prentice,
    /// `"SelfPrentice"`: the subcohort members at risk only.
    SelfPrentice,
    /// `"LinYing"`: all subcohort members and all cases at risk, the
    /// subcohort non-cases weighted by $(N - n_d) / (n_c - n_{cd})$.
    LinYing,
    /// `"I.Borgan"`: Self-Prentice for a stratified subcohort.
    BorganI,
    /// `"II.Borgan"`: Lin-Ying for a stratified subcohort.
    BorganII,
}

impl CaseCohortMethod {
    fn stratified(self) -> bool {
        matches!(self, Self::BorganI | Self::BorganII)
    }
}

/// The variance of the first phase, the cohort, in the variance of the
/// estimate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum PhaseOneVariance {
    /// The model-based variance of the fit, as `cch` by default.
    ModelBased,
    /// Barlow's robust variance, `robust = TRUE` of `cch`; Lin-Ying only.
    Barlow,
}

epistat_core::spec! {
    /// A Cox model of a case-cohort study, R's `survival::cch`: the
    /// outcome, the terms, the subcohort column and the sampling strata by
    /// name, the method and the size of the cohort.
    ///
    /// [`fit`](Self::fit) reads the roles from a [`Table`] with one row per
    /// person of the subcohort or a case, and builds the design from
    /// [`terms`](Self::terms) without an intercept. A fit that did not
    /// converge is refused with the fit inside the error unless
    /// [`policy`](Self::policy) accepts it.
    #[derive(Clone, Debug, PartialEq)]
    pub struct CaseCohort {
        required {
            /// The outcome: the exit time, the entry time for delayed entry,
            /// and the event status.
            surv / get_surv: Surv, r "formula";
            /// The method of the analysis.
            method / get_method: CaseCohortMethod, r "method";
            /// The size of the cohort: one value for the unstratified
            /// methods, and for Borgan's one per sampling stratum in the
            /// order of the stratum codes.
            cohort_size / get_cohort_size: Vec<f64> as into, r "cohort.size";
        }
        optional {
            /// The covariates, built into the design without an intercept.
            terms / get_terms: Terms as into = Terms::new(), r "formula";
            /// The variance of the first phase.
            phase_one / get_phase_one: PhaseOneVariance = PhaseOneVariance::ModelBased, r "robust";
            /// Efron or Breslow; exact ties are refused.
            ties / get_ties: CoxTies = CoxTies::Efron, r _;
            /// The relative change of the log partial likelihood at which
            /// the fits stop.
            tolerance / get_tolerance: f64 = 1e-9, r "eps";
            /// What the fit accepts of a result it flags: non-convergence of
            /// any of its Cox fits is refused unless accepted here.
            policy / get_policy: FitPolicy = FitPolicy::strict(), r _;
            /// The level of every interval the fit reports.
            level / get_level: Level = Level::P95, r _;
            /// What a null in a column a role or term reads does.
            missing / get_missing: Missing = Missing::Error, r "na.action";
            /// The order in which the strata role numbers its labels.
            code_order / get_code_order: CodeOrder = CodeOrder::Natural, r _;
        }
        maybe {
            /// The column that marks the members of the subcohort, bool or
            /// 0 and 1. Required.
            subcohort / get_subcohort: String as into, r "subcoh";
            /// The column of the sampling strata of the subcohort, required
            /// by Borgan's methods and refused by the others.
            strata / get_strata: String as into, r "stratum";
            /// The event code to model when the event column has several.
            cause / get_cause: u32, r _;
            /// The column of the person of each row, which must not repeat.
            id / get_id: String as into, r "id";
        }
    }
}

/// The settings of one analysis, read from the specification.
#[derive(Debug, Clone, PartialEq)]
struct Settings {
    method: CaseCohortMethod,
    cohort_size: Vec<f64>,
    robust: bool,
    ties: CoxTies,
    cause: Option<u32>,
    tolerance: f64,
}

impl Settings {
    fn of(spec: &CaseCohort) -> Self {
        Self {
            method: *spec.get_method(),
            cohort_size: spec.get_cohort_size().clone(),
            robust: *spec.get_phase_one() == PhaseOneVariance::Barlow,
            ties: *spec.get_ties(),
            cause: spec.get_cause().copied(),
            tolerance: *spec.get_tolerance(),
        }
    }
}

impl CaseCohort {
    fn roles(&self) -> Roles<'_> {
        Roles {
            surv: Some(self.get_surv()),
            id: self.get_id().map(String::as_str),
            order: *self.get_code_order(),
            terms: Some(self.get_terms()),
            ..Roles::default()
        }
    }

    /// Fits the model to `data`, with the coefficients named by the design.
    /// See the [module documentation](self) for the methods.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] with the fit when a Cox fit did not converge,
    /// unless the [`policy`](Self::policy) accepts it. [`FitError::Failed`]
    /// for a role that is not set, a column that is missing, of the wrong
    /// kind or null, a design that cannot be built, and the errors of
    /// [`fit_data`](Self::fit_data).
    pub fn fit(
        &self,
        data: &Table<'_>,
    ) -> core::result::Result<CaseCohortFit, FitError<CaseCohortFit, Error>> {
        let roles = self.roles();
        let mut columns = roles.columns();
        let subcohort = self
            .get_subcohort()
            .ok_or(epistat_core::InputError::RoleNotSet { role: "subcohort" })
            .map_err(Error::from)?;
        columns.push(subcohort);
        columns.extend(self.get_strata().map(String::as_str));
        let kept = Kept::rows(data, &columns, *self.get_missing(), None)?;
        let table = kept.table(data);
        let members = Role::new("subcohort", subcohort)
            .binary(table)
            .map_err(Error::from)?;
        let stratum = self
            .get_strata()
            .map(|name| Role::new("strata", name).code(table, *self.get_code_order()))
            .transpose()
            .map_err(Error::from)?;
        let bound = bind::bind(&roles, table, None)?;
        let design = bound
            .design()
            .ok_or_else(|| Error::internal("a case-cohort specification has terms"))?;
        let surv = bound.data()?;
        let result = self.fit_named(
            &surv,
            design.x(),
            members.values(),
            stratum.as_ref().map(|s| s.codes().values()),
            Naming::of(design),
        );
        bind::finish(result, |mut fit| {
            kept.record(&mut fit.diagnostics);
            Ok(fit)
        })
    }

    /// Fits the model to the design `x` on `data`, the engine of
    /// [`fit`](Self::fit): `subcohort` marks the members of the subcohort
    /// and `stratum` gives the sampling stratum of each row for Borgan's
    /// methods. The coefficients are named `x0, x1, ..`. When the Cox fit
    /// has no estimate every entry of the matrices is `None`.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] as for [`fit`](Self::fit). [`FitError::Failed`]
    /// with an input error for the invalid input of the Cox fit; for `data`
    /// with case weights, strata or clusters, or an id that occurs twice;
    /// for a row outside the subcohort that is not a case; for `subcohort`
    /// or `stratum` of another length than the data; for Barlow's variance
    /// with a method other than Lin-Ying; for a stratum with an
    /// unstratified method, and none with a stratified one; for a cohort
    /// size that is not finite and positive, has another length than the
    /// number of strata (one without strata), or is smaller than the rows of
    /// its stratum; for no case, or no subcohort non-case for Lin-Ying and
    /// for Borgan's second method; for fewer than two distinct failure times
    /// with Prentice's method; for a stratum without the members its weight
    /// needs, or with one member and a weight other than 1; for exact ties;
    /// and for a design without columns.
    pub fn fit_data(
        &self,
        data: &SurvData<'_>,
        x: MatRef<'_, f64>,
        subcohort: &[bool],
        stratum: Option<&[u32]>,
    ) -> core::result::Result<CaseCohortFit, FitError<CaseCohortFit, Error>> {
        self.fit_named(data, x, subcohort, stratum, Naming::default())
    }

    fn fit_named(
        &self,
        data: &SurvData<'_>,
        x: MatRef<'_, f64>,
        subcohort: &[bool],
        stratum: Option<&[u32]>,
        naming: Naming,
    ) -> core::result::Result<CaseCohortFit, FitError<CaseCohortFit, Error>> {
        let mut fit = fit(data, x, subcohort, stratum, &Settings::of(self))?;
        fit.naming = naming;
        fit.level = *self.get_level();
        bind::settle(fit, |fit| &mut fit.diagnostics, *self.get_policy())
    }
}

impl Estimator for CaseCohort {
    type Fit = CaseCohortFit;
    type Error = Error;

    fn fit(
        &self,
        data: &Table<'_>,
    ) -> core::result::Result<CaseCohortFit, FitError<CaseCohortFit, Error>> {
        Self::fit(self, data)
    }

    /// Refused: a resampled case-cohort study is not a case-cohort study of
    /// the same cohort, and the variance of the method already accounts for
    /// the sampling of the subcohort.
    fn fit_resampled(
        &self,
        _data: &Table<'_>,
        _counts: &[u32],
    ) -> core::result::Result<CaseCohortFit, FitError<CaseCohortFit, Error>> {
        Err(Error::unsupported(
            "fit_resampled",
            "a case-cohort fit is not resampled: its variance accounts for the sampling of the \
             subcohort",
        )
        .into())
    }
}

/// A case-cohort fit.
///
/// The covariance matrices are `p` by `p`, `None` where the row or the
/// column is a coefficient that is `None`.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct CaseCohortFit {
    pub(crate) coefficients: Vec<Option<f64>>,
    pub(crate) covariance: Covariance,
    pub(crate) naive_covariance: Covariance,
    pub(crate) phase_two_covariance: Covariance,
    pub(crate) optimal_allocation: Option<Vec<Option<f64>>>,
    pub(crate) method: CaseCohortMethod,
    pub(crate) n_cohort: f64,
    pub(crate) n_subcohort: usize,
    pub(crate) n_cases: usize,
    pub(crate) n_cases_outside: usize,
    pub(crate) naming: Naming,
    pub(crate) level: Level,
    /// The trial points of the fit that gives the coefficients, and whether
    /// every fit stopped on the convergence limit.
    pub(crate) diagnostics: Diagnostics,
}

impl CaseCohortFit {
    /// The estimated coefficients, on the scale of the linear predictor,
    /// `None` for an aliased column.
    #[must_use]
    pub fn estimates(&self) -> &[Option<f64>] {
        &self.coefficients
    }

    /// The covariance matrix of the coefficients, `var` of `cch`: the model
    /// part plus the sampling part, or Barlow's with [`PhaseOneVariance::Barlow`].
    #[must_use]
    pub const fn covariance(&self) -> &Covariance {
        &self.covariance
    }

    /// The model-based covariance of the fit that gives the variance, before
    /// the sampling part is added. `cch` stores the sum in `naive.var`.
    #[must_use]
    pub const fn naive_covariance(&self) -> &Covariance {
        &self.naive_covariance
    }

    /// The part of the variance for sampling the subcohort, `phase2var`.
    #[must_use]
    pub const fn phase_two_covariance(&self) -> &Covariance {
        &self.phase_two_covariance
    }

    /// For Borgan's methods, the proportion of the subcohort to take from each
    /// stratum to minimise the variance of each coefficient, `opt` of `cch`: one
    /// row per stratum and one column per coefficient, row-major. `None`
    /// otherwise.
    #[must_use]
    pub fn optimal_allocation(&self) -> Option<&[Option<f64>]> {
        self.optimal_allocation.as_deref()
    }

    /// The method.
    #[must_use]
    pub const fn method(&self) -> CaseCohortMethod {
        self.method
    }

    /// The cohort size, summed over the strata.
    #[must_use]
    pub const fn n_cohort(&self) -> f64 {
        self.n_cohort
    }

    /// The number of subcohort members among the rows.
    #[must_use]
    pub const fn n_subcohort(&self) -> usize {
        self.n_subcohort
    }

    /// The number of cases among the rows.
    #[must_use]
    pub const fn n_cases(&self) -> usize {
        self.n_cases
    }

    /// The number of cases outside the subcohort.
    #[must_use]
    pub const fn n_cases_outside(&self) -> usize {
        self.n_cases_outside
    }
}

/// The rows of a Cox fit with their covariates, the offset and the weight.
struct Stack {
    stop: Vec<f64>,
    start: Vec<f64>,
    status: Vec<i32>,
    weight: Option<Vec<f64>>,
    offset: Option<Vec<f64>>,
    x: Mat<f64>,
}

/// The fixed settings of every Cox fit of one analysis.
#[derive(Clone, Copy)]
struct Control {
    ties: CoxTies,
    tolerance: f64,
}

impl Stack {
    fn data(&self) -> Result<SurvData<'_>> {
        let mut builder = SurvData::builder(&self.stop, &self.status).entry(&self.start);
        if let Some(weight) = &self.weight {
            builder = builder.prior_weight(weight);
        }
        if let Some(offset) = &self.offset {
            builder = builder.offset(offset);
        }
        builder.build()
    }

    fn options(control: Control, start: Option<&[f64]>, max_iterations: usize) -> Cox {
        Cox::engine()
            .ties(control.ties)
            .timefix(TimeFix::Exact)
            .with_cause(None)
            .with_start(start.map(<[f64]>::to_vec))
            .max_iterations(max_iterations)
            .tolerance(control.tolerance)
    }

    fn fit(
        &self,
        control: Control,
        start: Option<&[f64]>,
        max_iterations: usize,
    ) -> Result<CoxModelFit> {
        cox_fit(
            &self.data()?,
            self.x.as_ref(),
            &Self::options(control, start, max_iterations),
        )
    }

    /// One column per coefficient: the `dfbeta` (not weighted) or the
    /// unweighted score residuals of every row.
    fn residuals(
        &self,
        control: Control,
        model: &CoxModelFit,
        kind: CoxResidualKind,
    ) -> Result<Vec<Option<Vec<f64>>>> {
        let mut options = ResidualOptions::new(kind);
        options.weighted = Some(false);
        options.collapse = Collapse::None;
        Ok(crate::cox::residuals::residuals_trusted(
            &self.data()?,
            self.x.as_ref(),
            model,
            &Self::options(control, None, ITER_DEFAULT),
            &options,
        )?
        .columns)
    }
}

/// The rows of the analysis, in the order of the input.
struct Sample<'a> {
    x: MatRef<'a, f64>,
    stop: &'a [f64],
    start: Vec<f64>,
    event: Vec<bool>,
    subcohort: &'a [bool],
}

impl Sample<'_> {
    fn rows(&self) -> usize {
        self.stop.len()
    }

    /// The rows listed, each with its event indicator, offset and weight.
    fn stack(&self, rows: &[(usize, bool, f64, f64)], weighted: bool, offset: bool) -> Stack {
        let n = rows.len();
        Stack {
            stop: rows.iter().map(|r| self.stop[r.0]).collect(),
            start: rows.iter().map(|r| self.start[r.0]).collect(),
            status: rows.iter().map(|r| i32::from(r.1)).collect(),
            weight: weighted.then(|| rows.iter().map(|r| r.3).collect()),
            offset: offset.then(|| rows.iter().map(|r| r.2).collect()),
            x: Mat::from_fn(n, self.x.ncols(), |i, j| self.x[(rows[i].0, j)]),
        }
    }

    /// Whether a subcohort member is at risk at the failure time of row `i`:
    /// some subcohort row with $\text{start} < t \le \text{stop}$. A case in the subcohort is
    /// its own member.
    fn subcohort_at_risk(&self) -> impl Fn(usize) -> bool {
        let mut stops: Vec<f64> = Vec::new();
        let mut starts: Vec<f64> = Vec::new();
        for i in (0..self.rows()).filter(|&i| self.subcohort[i]) {
            stops.push(self.stop[i]);
            starts.push(self.start[i]);
        }
        stops.sort_by(f64::total_cmp);
        starts.sort_by(f64::total_cmp);
        let time: Vec<f64> = self.stop.to_vec();
        move |i| {
            let t = time[i];
            // Rows with `stop >= t`, less those with `start >= t`.
            let stopped_before = stops.partition_point(|&s| s < t);
            let started_after = starts.partition_point(|&s| s < t);
            (stops.len() - stopped_before) > (starts.len() - started_after)
        }
    }

    /// Cases first, as events outside every denominator, then the subcohort as
    /// non-events, as `cch` stacks them. `weight` gives the weight of a
    /// subcohort row by its position among the rows. A case outside the
    /// subcohort at whose time no subcohort member is at risk is not an event,
    /// since the subcohort provides the whole risk set.
    fn stacked(&self, weight: Option<&dyn Fn(usize) -> f64>) -> (Stack, usize) {
        let mut rows = Vec::new();
        let at_risk = self.subcohort_at_risk();
        for (i, _) in self.event.iter().enumerate().filter(|&(_, &e)| e) {
            rows.push((i, at_risk(i), OUT_OF_RISK_SETS, 1.0));
        }
        let cases = rows.len();
        for (i, _) in self.subcohort.iter().enumerate().filter(|&(_, &s)| s) {
            rows.push((i, false, 0.0, weight.map_or(1.0, |w| w(i))));
        }
        (self.stack(&rows, weight.is_some(), true), cases)
    }
}

/// A dense $q \times q$ matrix over the columns kept, row-major.
type Dense = Vec<f64>;

fn mat_mul(a: &[f64], b: &[f64], q: usize) -> Dense {
    let mut out = vec![0.0; q * q];
    for i in 0..q {
        for k in 0..q {
            let aik = a[i * q + k];
            for j in 0..q {
                out[i * q + j] += aik * b[k * q + j];
            }
        }
    }
    out
}

/// $\sum_i f_i r_i r_i^\top$ over the rows $r_i$ of `rows`, a `q`-vector each.
fn weighted_crossproduct(rows: &[Vec<f64>], factor: impl Fn(usize) -> f64, q: usize) -> Dense {
    let mut out = vec![0.0; q * q];
    for (i, row) in rows.iter().enumerate() {
        let f = factor(i);
        for a in 0..q {
            for b in 0..q {
                out[a * q + b] += f * row[a] * row[b];
            }
        }
    }
    out
}

/// The residual rows over the columns kept: row `i` of the result has the value
/// of each kept column at the position `rows[i]`.
fn gather(columns: &[Option<Vec<f64>>], kept: &[usize], rows: &[usize]) -> Result<Vec<Vec<f64>>> {
    let kept_columns: Vec<&Vec<f64>> = kept
        .iter()
        .map(|&j| {
            columns[j]
                .as_ref()
                .ok_or_else(|| Error::fit("fit: a residual column is missing for a coefficient"))
        })
        .collect::<Result<_>>()?;
    Ok(rows
        .iter()
        .map(|&r| kept_columns.iter().map(|c| c[r]).collect())
        .collect())
}

/// The covariance of a fit over the kept columns.
fn kept_covariance(model: &CoxModelFit, kept: &[usize]) -> Result<Dense> {
    let mut out = Vec::with_capacity(kept.len() * kept.len());
    for &a in kept {
        for &b in kept {
            out.push(
                model
                    .covariance
                    .get(a, b)
                    .ok_or_else(|| Error::fit("fit: the model covariance has no value"))?,
            );
        }
    }
    Ok(out)
}

fn kept_columns(model: &CoxModelFit) -> Vec<usize> {
    model
        .coefficients
        .iter()
        .enumerate()
        .filter_map(|(j, c)| c.map(|_| j))
        .collect()
}

/// A $q \times q$ matrix on the kept columns as a $p \times p$ one with `None` elsewhere.
fn embed(matrix: &[f64], kept: &[usize], p: usize) -> Vec<Option<f64>> {
    let mut out = vec![None; p * p];
    let q = kept.len();
    for (a, &ja) in kept.iter().enumerate() {
        for (b, &jb) in kept.iter().enumerate() {
            out[ja * p + jb] = Some(matrix[a * q + b]);
        }
    }
    out
}

/// What the method adds to a Cox fit: the pieces of the result.
struct Pieces {
    coefficients: Vec<Option<f64>>,
    naive: Vec<Option<f64>>,
    phase_two: Vec<Option<f64>>,
    covariance: Vec<Option<f64>>,
    optimal: Option<Vec<Option<f64>>>,
    iterations: usize,
    converged: bool,
}

/// A fit with no estimate: every entry `None`.
fn no_estimate(p: usize, strata: Option<usize>, fits: &[&CoxModelFit]) -> Pieces {
    Pieces {
        coefficients: vec![None; p],
        naive: vec![None; p * p],
        phase_two: vec![None; p * p],
        covariance: vec![None; p * p],
        optimal: strata.map(|j| vec![None; j * p]),
        iterations: fits.first().map_or(0, |f| f.iterations),
        converged: fits.iter().all(|f| f.converged),
    }
}

fn pieces_from(
    coefficients: Vec<Option<f64>>,
    kept: &[usize],
    naive: &[f64],
    phase_two: &[f64],
    optimal: Option<Vec<Option<f64>>>,
    iterations: usize,
    converged: bool,
) -> Pieces {
    let p = coefficients.len();
    let q = kept.len();
    let total: Vec<f64> = (0..q * q).map(|k| naive[k] + phase_two[k]).collect();
    Pieces {
        coefficients,
        naive: embed(naive, kept, p),
        phase_two: embed(phase_two, kept, p),
        covariance: embed(&total, kept, p),
        optimal,
        iterations,
        converged,
    }
}

/// The case-cohort fit of the rows in `data`.
///
/// `data` holds one row for every case and every subcohort member, with the
/// stop time, the optional start time, the status and optionally the id;
/// `x` the covariates, one row per row of `data`; and `subcohort` says which
/// rows are in the subcohort. `stratum` is the stratum of each row for
/// Borgan's methods and `None` for the others. `data` may not carry case
/// weights, strata or clusters, which the design takes over. See the module
/// documentation for the methods.
///
/// A column that is aliased has `None` for its coefficient and its row and
/// column of the matrices. When the Cox fit has no estimate every entry is
/// `None`.
///
/// # Errors
///
/// An input error for the invalid input of the Cox fit; for `data` with case
/// weights, strata or clusters, or an id that occurs twice; for a row outside
/// the subcohort that is not a case; for `subcohort` or `stratum` of another
/// length than the data; for `robust` with a method other than Lin-Ying; for a
/// stratum with an unstratified method, and none with a stratified one; for a
/// cohort size that is not finite and positive, has another length than the
/// number of strata (one without strata), or is smaller than the rows of its
/// stratum; for no case, or no subcohort non-case for Lin-Ying and for Borgan's
/// second method; for fewer than two distinct failure times with Prentice's
/// method; for a stratum without the members its weight needs, or with one
/// member and a weight other than 1; for exact ties; and for a design without
/// columns.
fn fit(
    data: &SurvData<'_>,
    x: MatRef<'_, f64>,
    subcohort: &[bool],
    stratum: Option<&[u32]>,
    opts: &Settings,
) -> Result<CaseCohortFit> {
    let rows = data.n_rows();
    check_lengths(&[
        ("data", rows),
        ("x", x.nrows()),
        ("subcohort", subcohort.len()),
    ])?;
    refuse_non_finite_matrix(x, "x")?;
    if x.ncols() == 0 {
        return Err(Error::no_information("x: the design has no columns"));
    }
    check_inputs(data, stratum, opts)?;
    let surv = data.followup();
    let code = match (opts.cause, surv.n_codes()) {
        (None, 1) => 1,
        (Some(code), _) => code,
        (None, _) => {
            return Err(Error::missing(
                "cause: the status has several codes, so the event code is required",
            ));
        }
    };
    let event: Vec<bool> = data.cause(code)?.iter().collect();
    if let Some(i) = (0..rows).find(|&i| !event[i] && !subcohort[i]) {
        let count = (0..rows).filter(|&i| !event[i] && !subcohort[i]).count();
        return Err(Error::value(format!(
            "subcohort: {count} censored observations are outside the subcohort, the first is row {i}"
        )));
    }
    let stop = surv.stop();
    let start = surv
        .start()
        .map_or_else(|| vec![0.0; rows], <[f64]>::to_vec);
    let sample = Sample {
        x,
        stop,
        start,
        event,
        subcohort,
    };
    let control = Control {
        ties: opts.ties,
        tolerance: opts.tolerance,
    };
    let n_cases = sample.event.iter().filter(|&&e| e).count();
    let n_subcohort = subcohort.iter().filter(|&&s| s).count();
    let n_cases_outside = (0..rows)
        .filter(|&i| sample.event[i] && !subcohort[i])
        .count();
    let n_cases_inside = n_cases - n_cases_outside;
    if n_cases == 0 {
        return Err(Error::no_information("data: there is no case"));
    }
    let counts = Counts {
        cases: n_cases,
        subcohort: n_subcohort,
        cases_inside: n_cases_inside,
    };
    let pieces = match opts.method {
        CaseCohortMethod::Prentice => {
            prentice(&sample, control, opts.cohort_size[0], counts, true)?
        }
        CaseCohortMethod::SelfPrentice => {
            prentice(&sample, control, opts.cohort_size[0], counts, false)?
        }
        CaseCohortMethod::LinYing => lin_ying(&sample, control, opts, counts)?,
        CaseCohortMethod::BorganI | CaseCohortMethod::BorganII => {
            let stratum = stratum.ok_or_else(|| Error::missing("stratum: required for Borgan"))?;
            borgan(&sample, control, opts, stratum)?
        }
    };
    let p = pieces.coefficients.len();
    Ok(CaseCohortFit {
        covariance: covariance::from_options(p, pieces.covariance)?,
        naive_covariance: covariance::from_options(p, pieces.naive)?,
        phase_two_covariance: covariance::from_options(p, pieces.phase_two)?,
        coefficients: pieces.coefficients,
        optimal_allocation: pieces.optimal,
        method: opts.method,
        n_cohort: opts.cohort_size.iter().sum(),
        n_subcohort,
        n_cases,
        n_cases_outside,
        naming: Naming::default(),
        level: Level::P95,
        diagnostics: Diagnostics::default().with_convergence(pieces.converged, pieces.iterations),
    })
}

#[derive(Clone, Copy)]
struct Counts {
    cases: usize,
    subcohort: usize,
    cases_inside: usize,
}

/// The checks that do not read the status.
fn check_inputs(data: &SurvData<'_>, stratum: Option<&[u32]>, opts: &Settings) -> Result<()> {
    let rows = data.n_rows();
    if opts.ties == CoxTies::Exact {
        return Err(Error::unsupported(
            "ties",
            "ties: the exact method is not supported",
        ));
    }
    if data.weight().is_some() || data.stratum().is_some() || data.cluster().is_some() {
        return Err(Error::not_applicable(
            "data: case weights, strata and clusters are set by the design, so the data may not carry them",
        ));
    }
    if let Some(id) = data.id() {
        let mut sorted = id.to_vec();
        sorted.sort_unstable();
        if sorted.windows(2).any(|w| w[0] == w[1]) {
            return Err(Error::unsupported(
                "id",
                "id: more than one row per id is not supported",
            ));
        }
    }
    if opts.robust && opts.method != CaseCohortMethod::LinYing {
        return Err(Error::options(
            "robust: only the Lin-Ying method has a robust variance",
        ));
    }
    refuse_non_finite(&opts.cohort_size, "cohort_size")?;
    if opts.cohort_size.iter().any(|&n| n <= 0.0) {
        return Err(Error::options("cohort_size: every value must be positive"));
    }
    if !(opts.tolerance.is_finite() && opts.tolerance > 0.0) {
        return Err(Error::options("tolerance: must be finite and positive"));
    }
    match (opts.method.stratified(), stratum) {
        (false, Some(_)) => {
            return Err(Error::options(
                "stratum: the unstratified methods take no stratum",
            ));
        }
        (true, None) => {
            return Err(Error::missing("stratum: Borgan's methods require it"));
        }
        (false, None) => {
            if opts.cohort_size.len() != 1 {
                return Err(Error::options(
                    "cohort_size: the unstratified methods take one value",
                ));
            }
            if opts.cohort_size[0] < rows as f64 {
                return Err(Error::options(
                    "cohort_size: smaller than the number of rows",
                ));
            }
        }
        (true, Some(stratum)) => {
            check_lengths(&[("data", rows), ("stratum", stratum.len())])?;
        }
    }
    Ok(())
}

/// The second fit of the stacked rows and the sampling part of Prentice's and
/// Self-Prentice's variance.
fn prentice(
    sample: &Sample<'_>,
    control: Control,
    cohort: f64,
    counts: Counts,
    entry_at_failure: bool,
) -> Result<Pieces> {
    let p = sample.x.ncols();
    let rows = sample.rows();
    let mut first: Option<CoxModelFit> = None;
    if entry_at_failure {
        let mut times: Vec<f64> = (0..rows)
            .filter(|&i| sample.event[i])
            .map(|i| sample.stop[i])
            .collect();
        times.sort_by(f64::total_cmp);
        times.dedup();
        if times.len() < 2 {
            return Err(Error::no_information(
                "data: Prentice's method needs at least two distinct failure times",
            ));
        }
        let delta = times
            .windows(2)
            .map(|w| w[1] - w[0])
            .fold(f64::INFINITY, f64::min)
            / 2.0;
        let all: Vec<(usize, bool, f64, f64)> =
            (0..rows).map(|i| (i, sample.event[i], 0.0, 1.0)).collect();
        let mut stack = sample.stack(&all, false, false);
        for (k, &(i, ..)) in all.iter().enumerate() {
            if sample.event[i] && !sample.subcohort[i] {
                stack.start[k] = sample.stop[i] - delta;
            }
        }
        first = Some(stack.fit(control, None, ITER_DEFAULT)?);
    }
    let (stacked, _) = sample.stacked(None);
    let init: Option<Vec<f64>> = first.as_ref().map(|f| {
        f.coefficients
            .iter()
            .map(|c| c.unwrap_or(0.0))
            .collect::<Vec<f64>>()
    });
    let second = stacked.fit(
        control,
        init.as_deref(),
        if entry_at_failure {
            ITER_PRENTICE_VARIANCE
        } else {
            ITER_DEFAULT
        },
    )?;
    let mut fits = vec![&second];
    let coefficients_fit = if let Some(f) = first.as_ref() {
        fits.insert(0, f);
        f
    } else {
        &second
    };
    if coefficients_fit.rank == 0 || second.rank == 0 {
        return Ok(no_estimate(p, None, &fits));
    }
    let kept = kept_columns(&second);
    if kept_columns(coefficients_fit) != kept {
        return Err(Error::inconsistent(
            "x: the first and the second fit alias different columns",
        ));
    }
    let model = kept_covariance(&second, &kept)?;
    let dfbeta = stacked.residuals(control, &second, CoxResidualKind::Dfbeta)?;
    let subcohort_rows: Vec<usize> = (counts.cases..stacked.stop.len()).collect();
    let db = gather(&dfbeta, &kept, &subcohort_rows)?;
    let factor = 1.0 - counts.subcohort as f64 / cohort;
    let mut phase_two = weighted_crossproduct(&db, |_| 1.0, kept.len());
    for v in &mut phase_two {
        *v *= factor;
    }
    Ok(pieces_from(
        coefficients_fit.coefficients.clone(),
        &kept,
        &model,
        &phase_two,
        None,
        coefficients_fit.iterations,
        fits.iter().all(|f| f.converged),
    ))
}

fn lin_ying(
    sample: &Sample<'_>,
    control: Control,
    opts: &Settings,
    counts: Counts,
) -> Result<Pieces> {
    let p = sample.x.ncols();
    let rows = sample.rows();
    let cohort = opts.cohort_size[0];
    let non_cases = counts.subcohort - counts.cases_inside;
    if non_cases == 0 {
        return Err(Error::no_information(
            "subcohort: Lin-Ying's weights need a subcohort member that is not a case",
        ));
    }
    let cases = counts.cases as f64;
    if cohort <= cases {
        return Err(Error::options(
            "cohort_size: must exceed the number of cases",
        ));
    }
    let weight = (cohort - cases) / non_cases as f64;
    let all: Vec<(usize, bool, f64, f64)> = (0..rows)
        .map(|i| {
            let w = if sample.event[i] { 1.0 } else { weight };
            (i, sample.event[i], math::ln(w), w)
        })
        .collect();
    let stack = sample.stack(&all, false, true);
    let model_fit = stack.fit(control, None, ITER_DEFAULT)?;
    if model_fit.rank == 0 {
        return Ok(no_estimate(p, None, &[&model_fit]));
    }
    let kept = kept_columns(&model_fit);
    let q = kept.len();
    let model = kept_covariance(&model_fit, &kept)?;
    let dfbeta = stack.residuals(control, &model_fit, CoxResidualKind::Dfbeta)?;
    let everyone: Vec<usize> = (0..rows).collect();
    let db = gather(&dfbeta, &kept, &everyone)?;
    let noncase_rows: Vec<usize> = (0..rows).filter(|&i| !sample.event[i]).collect();
    let mut db0: Vec<Vec<f64>> = noncase_rows.iter().map(|&i| db[i].clone()).collect();
    let mean: Vec<f64> = (0..q)
        .map(|a| epistat_stats::sum::compensated(db0.iter().map(|r| r[a])) / db0.len() as f64)
        .collect();
    for row in &mut db0 {
        for a in 0..q {
            row[a] -= mean[a];
        }
    }
    let factor = 1.0 - non_cases as f64 / (cohort - cases);
    let mut phase_two = weighted_crossproduct(&db0, |_| 1.0, q);
    for v in &mut phase_two {
        *v *= factor;
    }
    let mut out = pieces_from(
        model_fit.coefficients.clone(),
        &kept,
        &model,
        &phase_two,
        None,
        model_fit.iterations,
        model_fit.converged,
    );
    if opts.robust {
        let mut robust = weighted_crossproduct(&db, |i| 1.0 / all[i].3, q);
        for k in 0..q * q {
            robust[k] += phase_two[k];
        }
        out.covariance = embed(&robust, &kept, p);
    }
    Ok(out)
}

/// The dense strata `0..J` of the stratum codes, in ascending order.
fn dense_strata(stratum: &[u32]) -> (Vec<usize>, usize) {
    let mut codes = stratum.to_vec();
    codes.sort_unstable();
    codes.dedup();
    let dense = stratum
        .iter()
        .map(|c| codes.binary_search(c).expect("code is present"))
        .collect();
    (dense, codes.len())
}

fn borgan(
    sample: &Sample<'_>,
    control: Control,
    opts: &Settings,
    stratum: &[u32],
) -> Result<Pieces> {
    let second = opts.method == CaseCohortMethod::BorganII;
    let p = sample.x.ncols();
    let rows = sample.rows();
    let (dense, strata) = dense_strata(stratum);
    if opts.cohort_size.len() != strata {
        return Err(Error::mismatch(format!(
            "cohort_size: {} values for {strata} strata",
            opts.cohort_size.len()
        )));
    }
    let mut in_stratum = vec![0usize; strata];
    let mut members = vec![0usize; strata];
    let mut non_cases = vec![0usize; strata];
    let mut cases = vec![0usize; strata];
    for (i, &j) in dense.iter().enumerate() {
        in_stratum[j] += 1;
        if sample.subcohort[i] {
            members[j] += 1;
            if !sample.event[i] {
                non_cases[j] += 1;
            }
        }
        if sample.event[i] {
            cases[j] += 1;
        }
    }
    for (j, (&size, &count)) in opts.cohort_size.iter().zip(&in_stratum).enumerate() {
        if size < count as f64 {
            return Err(Error::options(format!(
                "cohort_size: stratum {j} has {count} rows and a cohort size of {size}"
            )));
        }
    }
    // The weight of a subcohort row by stratum, the number the stratum
    // covariance is divided by (less one), and the size the stratum's
    // contribution is multiplied by.
    let (weight, divisor, size): (Vec<f64>, Vec<usize>, Vec<f64>) = {
        let mut weight = Vec::new();
        let mut divisor = Vec::new();
        let mut size = Vec::new();
        for j in 0..strata {
            let (count, n) = if second {
                (non_cases[j], opts.cohort_size[j] - cases[j] as f64)
            } else {
                (members[j], opts.cohort_size[j])
            };
            if count == 0 || n <= 0.0 {
                return Err(Error::no_information(format!(
                    "stratum: stratum {j} has no {} or no cohort members to weight",
                    if second {
                        "subcohort non-case"
                    } else {
                        "subcohort member"
                    }
                )));
            }
            weight.push(n / count as f64);
            divisor.push(count);
            size.push(n);
        }
        (weight, divisor, size)
    };
    let (stack, kept_rows, model_fit) = if second {
        let all: Vec<(usize, bool, f64, f64)> = (0..rows)
            .map(|i| {
                let w = if sample.event[i] {
                    1.0
                } else {
                    weight[dense[i]]
                };
                (i, sample.event[i], 0.0, w)
            })
            .collect();
        let stack = sample.stack(&all, true, false);
        let kept_rows: Vec<usize> = (0..rows).filter(|&i| !sample.event[i]).collect();
        let model_fit = stack.fit(control, None, ITER_BORGAN)?;
        (stack, kept_rows, model_fit)
    } else {
        let w = |i: usize| weight[dense[i]];
        let (stack, cases_stacked) = sample.stacked(Some(&w));
        let kept_rows: Vec<usize> = (cases_stacked..stack.stop.len()).collect();
        let model_fit = stack.fit(control, None, ITER_BORGAN)?;
        (stack, kept_rows, model_fit)
    };
    if model_fit.rank == 0 {
        return Ok(no_estimate(p, Some(strata), &[&model_fit]));
    }
    let kept = kept_columns(&model_fit);
    let q = kept.len();
    let vn = kept_covariance(&model_fit, &kept)?;
    let scores = stack.residuals(control, &model_fit, CoxResidualKind::Score)?;
    let score_rows = gather(&scores, &kept, &kept_rows)?;
    // The stratum of each score row: the subcohort rows in input order.
    let row_stratum: Vec<usize> = if second {
        kept_rows.iter().map(|&i| dense[i]).collect()
    } else {
        (0..rows)
            .filter(|&i| sample.subcohort[i])
            .map(|i| dense[i])
            .collect()
    };
    let mut delta = vec![0.0; q * q];
    let mut contributions = Vec::with_capacity(strata);
    for j in 0..strata {
        let idx: Vec<usize> = (0..score_rows.len())
            .filter(|&k| row_stratum[k] == j)
            .collect();
        let m = idx.len() as f64;
        let mean: Vec<f64> = (0..q)
            .map(|a| epistat_stats::sum::compensated(idx.iter().map(|&k| score_rows[k][a])) / m)
            .collect();
        let centred: Vec<Vec<f64>> = idx
            .iter()
            .map(|&k| (0..q).map(|a| score_rows[k][a] - mean[a]).collect())
            .collect();
        let mut s = weighted_crossproduct(&centred, |_| 1.0, q);
        if divisor[j] < 2 {
            if weight[j] - 1.0 != 0.0 {
                return Err(Error::no_information(format!(
                    "stratum: stratum {j} has one member and a weight other than 1, so its covariance is not defined"
                )));
            }
            s.fill(0.0);
        } else {
            let d = (divisor[j] - 1) as f64;
            for v in &mut s {
                *v /= d;
            }
        }
        for k in 0..q * q {
            delta[k] += (weight[j] - 1.0) * size[j] * s[k];
        }
        contributions.push(s);
    }
    let left = mat_mul(&vn, &delta, q);
    let phase_two = mat_mul(&left, &vn, q);
    // The allocation: N_j sqrt(diag(Vn S_j Vn)), scaled over the strata.
    let mut allocation = vec![vec![0.0; q]; strata];
    for (j, s) in contributions.iter().enumerate() {
        let t = mat_mul(&mat_mul(&vn, s, q), &vn, q);
        for a in 0..q {
            allocation[j][a] = size[j] * t[a * q + a].sqrt();
        }
    }
    let mut optimal = vec![None; strata * p];
    for (a, &col) in kept.iter().enumerate() {
        let total: f64 = (0..strata).map(|j| allocation[j][a]).sum();
        for j in 0..strata {
            optimal[j * p + col] = Some(allocation[j][a] / total);
        }
    }
    Ok(pieces_from(
        model_fit.coefficients.clone(),
        &kept,
        &vn,
        &phase_two,
        Some(optimal),
        model_fit.iterations,
        model_fit.converged,
    ))
}
