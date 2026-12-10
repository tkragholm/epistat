//! Cox regression for a multi-state process: one hazard per transition, with
//! coefficients that are specific to a transition or shared between some, the
//! cumulative hazards of a covariate profile, and the transition probabilities
//! they give.
//!
//! [`fit`] is `coxph` with a multi-state outcome, `Surv(start, stop, state)`
//! with `id` and `istate`, and the stacked `coxph` of `mstate` that
//! `msprep` prepares. [`MsModel::msfit`] is `mstate::msfit` and [`probtrans`](crate::engine::msreg::probtrans)
//! is `mstate::probtrans`.
//!
//! # The model
//!
//! The process has states `1..=n_codes`. Each row of a subject is an interval
//! $(\text{start}, \text{stop}]$ spent in one state, the state the row starts in, which
//! ends with status 0 (censored) or the state entered. The hazard of the
//! transition $k$ from state $a$ to state $b$ is
//!
//! $$
//! h_k(t \mid x) = h_{0,g(k)}(t)\exp\bigl(x_k^\top \beta\bigr),
//! $$
//!
//! for a subject in state $a$ at $t$, where $g(k)$ is the baseline hazard
//! the transition has and $x_k$ is the covariate vector of the transition.
//! The estimand of the fit is $\beta$, by partial likelihood, and of
//! [`MsModel::msfit`] and [`probtrans`](crate::engine::msreg::probtrans) the cumulative hazards and transition
//! probabilities below, for a covariate profile.
//! Each coefficient of $\beta$ belongs to a term. A term is one column of the
//! covariates, or the constant 1, and the set of transitions it applies to,
//! so a coefficient is specific to one transition or shared by several. The
//! stacked design has one column per term, which holds the covariate in the
//! rows of the transitions of the term and 0 in the others.
//!
//! The partial likelihood is the sum of the partial likelihoods of the
//! transitions, with the transitions that share a baseline hazard in one
//! stratum. It is the likelihood of the stacked data, fitted by [`Cox::fit`](crate::cox::Cox::fit):
//! every row of a subject is repeated once for each transition that leaves the
//! state the row starts in, with the event indicator 1 when the row ends in the
//! state that transition enters, and 0 otherwise, so a move to another state is
//! a censoring for it. This is the cause-specific hazard model for every state
//! with competing exits, which is what `coxph` does with a multi-state
//! outcome and what `msprep` followed by `coxph(... + strata(trans))` does.
//!
//! # Terms and baselines
//!
//! [`MsTerms::Separate`] gives every covariate a coefficient in every transition,
//! as `coxph(Surv(...) ~ x)` does for a multi-state outcome. [`MsTerms::Common`]
//! gives it one coefficient for all, the `common` of `coxph`'s formula list.
//! [`MsTerms::Custom`] takes the terms, which is the formula list with one
//! formula for each set of transitions. [`MsBaseline::Separate`] gives each
//! transition its own baseline hazard. [`MsBaseline::Shared`] gives all
//! transitions one, and [`MsBaseline::Groups`] groups them. `coxph`'s `shared`
//! is a shared baseline with a term that is the constant 1 for each transition
//! but the first, the proportional baselines `ph(a:b/c:d)`, and it is built here
//! with [`MsTerm::indicator`].
//!
//! The transitions are numbered from 0 in the order of the state they leave and
//! then the state they enter, which is the numbering of `mstate`'s transition
//! matrix. [`observed_transitions`] lists those the data has, and [`MsOptions`]
//! takes a list, in which case an event that is not on it is a censoring for the
//! transitions out of its state.
//!
//! # Rows
//!
//! The data must have an id column. The times go through the tie rule of
//! [`TimeFix`], `aeqSurv` by default, then
//! [`survcheck`](crate::survcheck::check) checks the follow-up of each subject under
//! [`Policy::Strict`], so overlapping rows, jumps and teleports are errors
//! and gaps are allowed, as in `coxph`. The state a row starts in is the one
//! `survcheck` resolves: the given `istate`, or the state the earlier rows of the
//! subject led to. A row whose state is unknown is an error, and so is a row
//! that ends in the state it starts in. Rows of weight 0 are not used. A
//! subject's rows are one cluster, and the covariance has a robust version
//! with them, the way `coxph` reports a robust variance when it is given an
//! `id`. [`Msreg::vcov`] is [`Vcov::Cluster`] by default, as `coxph` is with an `id`. A cluster
//! column in the data is used in place of the id.
//!
//! # Predictions
//!
//! For a covariate profile $z$, [`MsModel::msfit`] gives the cumulative
//! hazard $H_k(t) = \theta_k H_{0,g(k)}(t)$ of every transition at every event
//! time of the model and at the last follow-up time, where $H_{0,g}$ is the
//! baseline of [`basehaz`](crate::cox::predict::basehaz) and
//! $\theta_k = \exp\bigl((x_k - c)^\top \beta\bigr)$
//! with $c$ the reference of the baseline, and an offset of the options added to
//! the exponent. This is `msfit` of `mstate`,
//! whose model has one stratum for each transition. The variance is the delta
//! method of Tsiatis \[4\] as in [`cox::predict`](mod@crate::cox::predict),
//!
//! $$
//! \begin{aligned}
//! \operatorname{Cov}(H_a, H_b) &= \theta_a \theta_b \Bigl( g_a^\top V g_b
//!   {}+ \mathbf{1}\bigl(g(a) = g(b)\bigr) \sum_{s \le t} v(s) \Bigr), \cr
//! g_k(t) &= H_0(t)\thinspace (x_k - c) - \sum_{s \le t} \bar x(s)\thinspace \Delta H_0(s),
//! \end{aligned}
//! $$
//!
//! with $V$ the covariance of the coefficients, model-based as `mstate` uses it
//! and by default here, $\bar x(s)$ the weighted mean of the covariates at the
//! risk set of the baseline at event time $s$, $\Delta H_0(s)$ the increment of the baseline, and
//! $\sum_{s \le t} v(s)$ the variance of the baseline hazard
//! with $\beta$ known. The covariances between transitions come from the
//! coefficients they share, and from the baseline they share, which `mstate`
//! cannot have because each of its transitions has its own stratum.
//!
//! [`probtrans`](crate::engine::msreg::probtrans) takes those cumulative hazards and forms the transition
//! matrix by the product integral of Aalen and Johansen \[3\]
//!
//! $$
//! P(s, t) = \prod_{u \in (s, t]} \bigl(I + dA(u)\bigr),
//! $$
//!
//! over the event times $u$, where $dA(u)$ has the increment of the cumulative hazard of the
//! transition $a \to b$ in its entry $(a, b)$ and minus the row sum on the
//! diagonal. The variance of $P$ is the recursion of Andersen et al. \[2\] in
//! the form `mstate` uses by default (`method = "aalen"`):
//!
//! $$
//! \begin{aligned}
//! P_j &= P_{j-1}\thinspace (I + dA_j), \cr
//! \operatorname{Var} P_j &= (B^\top \otimes I)\operatorname{Var} P_{j-1} (B \otimes I)
//!   {}+ (I \otimes P_j)\operatorname{Var} dA_j (I \otimes P_j^\top),
//! \end{aligned}
//! $$
//!
//! with $B = I + dA_j$, $\otimes$ the Kronecker product, $\operatorname{Var}$ the covariance matrix
//! of the entries of the matrix in column order, and $\operatorname{Var} dA_j$ the increment of
//! the covariance matrix of the cumulative hazards between the event times,
//! completed on the diagonal because the rows of $dA$ sum to 0.
//!
//! [`ProbTransMethod::Greenwood`] is `method = "greenwood"` of `mstate`. It takes
//! the derivative of the product at the matrix before the step instead of after
//! it, $(I \otimes P_{j-1})\operatorname{Var} dA_j (I \otimes P_{j-1}^\top)$ in the second term.
//!
//! # Probabilities at a fixed horizon
//!
//! With [`ProbTransDirection::FixedHorizon`] the product runs from `predt`
//! backwards over the event times up to `predt`,
//! $P(t, \text{predt}) = \prod (I + dA(u))$
//! over $u$ in $(t, \text{predt}]$ in the order of the times, so that row $k$ of the
//! result is the probability of being in each state at `predt` for a subject
//! in each state at the time $t_k$ of the row. The recursion for the variance
//! is the one of `mstate`,
//!
//! $$
//! \begin{aligned}
//! P_j &= (I + dA_j)\thinspace P_{j+1}, \cr
//! \operatorname{Var} P_j &= (I \otimes B)\operatorname{Var} P_{j+1} (I \otimes B^\top)
//!   {}+ (P_{j+1}^\top \otimes B)\operatorname{Var} dA_j (P_{j+1} \otimes B^\top),
//! \end{aligned}
//! $$
//!
//! with $B = I + dA_j$, and $P_{j+1}^\top \otimes I$ in place of $P_{j+1}^\top \otimes B$ for the
//! Greenwood form. [`ProbTransOptions::covariance`](crate::engine::msreg::ProbTransOptions::covariance) gives the whole covariance
//! matrix of the probabilities at each time. In the fixed horizon `mstate`
//! returns that array one slice off the rows of its result, the slice `k + 1`
//! holding the covariance of the matrix of row `k` (its standard errors in row
//! `k` are the square roots of that slice's diagonal, which the tests assert).
//! The covariances here are aligned to the rows.
//!
//! # Several profiles, and profiles that differ between transitions
//!
//! [`MsModel::msfit_many`] makes the cumulative hazards of several profiles with
//! one computation of the baseline hazards, and [`probtrans_many`](crate::engine::msreg::probtrans_many) the
//! probabilities of several. A profile is [`MsProfile::Same`], the values of
//! the covariate columns for every transition, or [`MsProfile::ByTransition`],
//! a vector for each transition, the `newdata` of `msfit` with one row for each
//! transition. A coefficient of a term takes the value of its column in the
//! vector of each transition it applies to.
//!
//! # Time-varying covariates
//!
//! A covariate that changes during follow-up is given as several rows for a
//! subject, each with the values it has in its interval. Nothing else is
//! needed: the covariates are per row, the stacked data repeat each row for the
//! transitions that leave its state, the risk sets of the partial likelihood
//! are formed from the intervals, and a prediction is for a covariate profile
//! held fixed, as in `mstate`. A covariate that is a function of time alone is
//! not identified (every row at risk at a time has the same value), and one
//! that does not vary among those at risk in the events of a transition is
//! aliased with the baseline hazard, in any Cox model.
//!
//! # The Greenwood variance of the hazards
//!
//! [`MsVarType::Greenwood`] is `vartype = "greenwood"` of `mstate`'s `msfit`,
//! which `mstate` allows only for a model with the transitions as strata and no
//! coefficients. It is an error here for any other model, and without variances
//! it asks for nothing.
//!
//! # Weights
//!
//! `mstate`'s `msfit` stops with "cannot (yet) compute the result for a
//! weighted model". The model here can be weighted, the weights being those of
//! the data, and [`MsModel::msfit`] is then the cumulative hazard and the
//! variance of [`basehaz`](crate::cox::predict::basehaz) with the delta method
//! above. Each transition's hazard and variance equals `survfit` of `coxph` on
//! the stacked weighted data, with the model-based covariance of the
//! coefficients, which is what the tests compare. No R function gives the
//! covariances between transitions of a weighted model, and they are not
//! checked against R: the expression is the one of the unweighted model with
//! weighted sums, as in the cumulative hazards themselves.
//!
//! # Agreement with R
//!
//! The coefficients and covariances are those of `coxph` on the same rows, and
//! the cumulative hazards, their variances, the probabilities and their
//! standard errors those of `mstate` 0.3.3 on `ebmt3`, for both forms of the
//! variance and both directions, with time-varying covariates, and the hazards
//! of weighted models those of `survival` 3.8-12. The tests give the
//! tolerances.
//!
//! # References
//!
//! 1. Putter H, Fiocco M, Geskus RB. Tutorial in biostatistics: competing risks
//!    and multi-state models. Stat Med 2007;26(11):2389-2430. doi:10.1002/sim.2712
//! 2. Andersen PK, Borgan O, Gill RD, Keiding N. Statistical models based on
//!    counting processes. New York: Springer; 1993. Section IV.4.
//! 3. Aalen OO, Johansen S. An empirical transition matrix for non-homogeneous
//!    Markov chains based on censored observations. Scand J Stat 1978;5(3):141-150.
//! 4. Tsiatis AA. A large sample study of Cox's regression model. Ann Stat
//!    1981;9(1):93-108. doi:10.1214/aos/1176345335
//! 5. de Wreede LC, Fiocco M, Putter H. The mstate package for estimation and
//!    prediction in non- and semi-parametric multi-state and competing risks
//!    models. Comput Methods Programs Biomed 2010;99(3):261-274.
//!    doi:10.1016/j.cmpb.2010.01.001
//! 6. Therneau TM, Crowson C, Atkinson E. Multi-state models and competing
//!    risks. Vignette of the survival package, version 3.8-12.

pub(crate) mod hazard;
pub(crate) mod probtrans;
mod stack;

use core::fmt;

use epistat_core::{
    CodeOrder, Diagnostics, FitError, FitPolicy, Fitted, Glance, Missing, Table, Vcov, Weights,
};
use epistat_linalg::design::{Coding, Terms};
use epistat_linalg::{Mat, MatRef};

use crate::bind::{self, Kept, Roles};
use crate::surv::Surv;

use crate::cox::{Cox, CoxModelFit, CoxTies};
use crate::error::{Error, Result};
use crate::surv::{SurvBuf, SurvData};
use crate::survcheck::Policy;
use crate::timefix::TimeFix;

pub use hazard::{CumulativeHazards, MsProfile, MsVarType, Msfit};
pub use probtrans::{
    ProbTrans, ProbTransDirection, ProbTransMethod, Probtrans, TransitionCovariance,
};

pub(crate) mod engine;
pub(crate) use engine::*;

epistat_core::spec! {
    /// The transition-specific Cox models of a multi-state process, the
    /// model `mstate` fits with `coxph(Surv(Tstart, Tstop, status) ~ terms +
    /// strata(trans), data = msprep(...))`, here from the rows of the
    /// process directly: the outcome, the subject, the state a row starts
    /// in and the covariates by column name.
    ///
    /// [`fit`](Self::fit) gives an [`MsregFit`], refused with the fit
    /// inside when it did not converge or its likelihood is monotone and the
    /// policy does not accept it. [`Msfit`] and [`Probtrans`] take it on to
    /// the cumulative hazards and the transition probabilities of a profile.
    /// See the [module documentation](self).
    ///
    /// ```no_run
    /// use epistat_core::Table;
    /// use epistat_survival::Surv;
    /// use epistat_survival::msreg::{Msfit, Msreg, Probtrans};
    ///
    /// # let data = Table::builder().build()?;
    /// # let profile = Table::builder().build()?;
    /// let fit = Msreg::new(Surv::right("stop", "state").entry("start"), "id")
    ///     .terms("age")
    ///     .istate("from")
    ///     .fit(&data)?;
    /// let hazards = Msfit::new().apply(&fit, &profile)?;
    /// let p = Probtrans::new(0.0).apply(&hazards[0])?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct Msreg {
        required {
            /// The outcome: the entry and exit times of each row and the
            /// state it ends in, 0 for censored.
            surv / get_surv: Surv, r "formula";
            /// The column of the subject.
            id / get_id: String as into, r "id";
        }
        optional {
            /// The coefficients: separate per transition, common, or custom
            /// over the columns of the terms.
            coefficients / get_coefficients: MsTerms = MsTerms::Separate, r _;
            /// The baseline hazards of the transitions.
            baseline / get_baseline: MsBaseline = MsBaseline::Separate, r _;
            /// The covariance of the coefficients.
            vcov / get_vcov: Vcov = Vcov::Cluster, r _;
            /// How tied events enter the partial likelihood.
            ties / get_ties: CoxTies = CoxTies::Efron, r "ties";
            /// The rule that makes times equal when they differ by rounding
            /// error; `survival::aeqSurv`'s by default.
            timefix / get_timefix: TimeFix = TimeFix::default(), r _;
            /// The largest number of trial points.
            max_iterations / get_max_iterations: usize = 20, r "iter.max";
            /// The relative change of the log partial likelihood at which
            /// the iteration stops.
            tolerance / get_tolerance: f64 = 1e-9, r "eps";
            /// What the fit accepts: non-convergence and a monotone
            /// likelihood.
            policy / get_policy: FitPolicy = FitPolicy::strict(), r _;
            /// What a null in a column a role reads does.
            missing / get_missing: Missing = Missing::Error, r _;
            /// The order in which the codes of a text column are numbered.
            code_order / get_code_order: CodeOrder = CodeOrder::Natural, r _;
        }
        maybe {
            /// The covariates, built without an intercept. Without them the
            /// model is the baseline hazards only.
            terms / get_terms: Terms as into, r "formula";
            /// The column of the state each row starts in.
            istate / get_istate: String as into, r "istate";
            /// The transitions of the model, from state and to state; those
            /// the data has by default.
            transitions / get_transitions: Vec<(u32, u32)> as list, r "tmat";
            /// The starting values of the coefficients, one per term.
            start / get_start: Vec<f64> as list, r "init";
            /// The case weights.
            weights / get_weights: Weights as into, r "weights";
            /// The column of the clusters of the robust covariance; the
            /// subject by default.
            cluster / get_cluster: String as into, r "cluster";
        }
    }
}

impl Msreg {
    fn options(&self) -> MsOptions {
        MsOptions {
            ties: *self.get_ties(),
            timefix: *self.get_timefix(),
            transitions: self.get_transitions().cloned(),
            terms: self.get_coefficients().clone(),
            baseline: self.get_baseline().clone(),
            vcov: *self.get_vcov(),
            start: self.get_start().cloned(),
            max_iterations: *self.get_max_iterations(),
            tolerance: *self.get_tolerance(),
        }
    }

    /// The multi-state model of `data`.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] with the fit when it did not converge or its
    /// likelihood is monotone and the policy does not accept it.
    /// [`FitError::Failed`] for a column that is missing, of the wrong kind
    /// or null, and the errors of the engine form
    /// [`engine::msreg::fit`](crate::engine::msreg::fit).
    pub fn fit(
        &self,
        data: &Table<'_>,
    ) -> core::result::Result<MsregFit, FitError<MsregFit, Error>> {
        let roles = Roles {
            surv: Some(self.get_surv()),
            weights: self.get_weights(),
            cluster: self.get_cluster().map(String::as_str),
            id: Some(self.get_id()),
            istate: self.get_istate().map(String::as_str),
            order: *self.get_code_order(),
            terms: self.get_terms(),
            ..Roles::default()
        };
        let kept = Kept::rows(data, &roles.columns(), *self.get_missing(), None)?;
        let table = kept.table(data);
        let bound = bind::bind(&roles, table, None)?;
        let surv = bound.data()?;
        let empty = Mat::<f64>::zeros(table.n_rows(), 0);
        let x = bound
            .design()
            .map_or(empty.as_ref(), epistat_linalg::design::Design::x);
        let model = fit(&surv, x, &self.options())?;
        let result = MsregFit {
            model,
            coding: bound.design().map(|d| d.coding().clone()),
        };
        let result = bind::settle(result, |f| &mut f.model.fit.diagnostics, *self.get_policy());
        bind::finish(result, |mut fit| {
            kept.record(&mut fit.model.fit.diagnostics);
            Ok(fit)
        })
    }
}

/// A multi-state model fitted by [`Msreg`], with the coding of its terms
/// for the profiles of [`Msfit`].
#[derive(Debug, Clone)]
pub struct MsregFit {
    model: MsModel,
    coding: Option<Coding>,
}

impl MsregFit {
    /// The model, as the engine form gives it.
    #[must_use]
    pub const fn model(&self) -> &MsModel {
        &self.model
    }

    /// The covariate profile of each row of `new`, in the columns of the
    /// terms.
    pub(crate) fn profiles(&self, new: &Table<'_>) -> Result<Vec<Vec<f64>>> {
        let Some(coding) = &self.coding else {
            return Ok(vec![Vec::new(); new.n_rows()]);
        };
        let (x, complete) = coding.apply_with_nulls(new)?;
        if let Some(row) = complete.iter().position(|&c| !c) {
            return Err(epistat_core::InputError::Domain {
                what: "new",
                value: f64::NAN,
                domain: "rows with a value in every column of the terms",
                row: Some(row),
            }
            .into());
        }
        Ok((0..x.nrows())
            .map(|i| (0..x.ncols()).map(|j| x[(i, j)]).collect())
            .collect())
    }
}

impl Fitted for MsregFit {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.model.fit.diagnostics
    }

    fn glance(&self) -> Glance {
        self.model.fit.glance()
    }

    /// The coefficients of the terms, as [`Tidy`](epistat_core::Tidy) of
    /// the model gives them.
    fn to_table(&self) -> Table<'static> {
        epistat_core::Tidy::tidy_table(&self.model)
    }
}

impl fmt::Display for MsregFit {
    /// The transitions and the Cox fit of the stacked rows.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Multi-state model, {} states, {} transitions, {} subjects",
            self.model.n_states,
            self.model.transitions.len(),
            self.model.n_ids
        )?;
        for t in &self.model.transitions {
            write!(f, "\n  {} -> {}: {} events", t.from, t.to, t.n_events)?;
        }
        write!(f, "\n{}", self.model.fit)
    }
}

/// One transition of the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MsTransition {
    pub(crate) from: u32,
    pub(crate) to: u32,
    pub(crate) baseline: usize,
    pub(crate) n_events: usize,
}

impl MsTransition {
    /// The state it leaves.
    #[must_use]
    pub const fn from(&self) -> u32 {
        self.from
    }

    /// The state it enters.
    #[must_use]
    pub const fn to(&self) -> u32 {
        self.to
    }

    /// The index of its baseline hazard among the baselines of the model, in
    /// the order of the group codes.
    #[must_use]
    pub const fn baseline(&self) -> usize {
        self.baseline
    }

    /// The number of rows of positive weight in which the transition happens.
    #[must_use]
    pub const fn n_events(&self) -> usize {
        self.n_events
    }
}

/// A coefficient: a column of the covariates, or the constant 1, in a set of
/// transitions.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MsTerm {
    /// The column of the covariate matrix, or `None` for the constant 1.
    pub column: Option<usize>,
    /// The transitions the coefficient applies to, as indices into
    /// [`MsModel::transitions`].
    pub transitions: Vec<usize>,
}

impl MsTerm {
    /// A covariate column with one coefficient in the given transitions.
    #[must_use]
    pub fn covariate(column: usize, transitions: &[usize]) -> Self {
        Self {
            column: Some(column),
            transitions: transitions.to_vec(),
        }
    }

    /// The constant 1 in the given transitions, an indicator of them, as the
    /// proportional baselines of `coxph`'s `shared`.
    #[must_use]
    pub fn indicator(transitions: &[usize]) -> Self {
        Self {
            column: None,
            transitions: transitions.to_vec(),
        }
    }
}

/// The coefficients of the model.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum MsTerms {
    /// A coefficient for each covariate in each transition, covariate by
    /// covariate and within a covariate in the order of the transitions.
    #[default]
    Separate,
    /// One coefficient for each covariate, shared by all transitions.
    Common,
    /// These terms, in this order.
    Custom(Vec<MsTerm>),
}

/// The baseline hazards of the transitions.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum MsBaseline {
    /// A baseline hazard of its own for each transition.
    #[default]
    Separate,
    /// One baseline hazard for all transitions.
    Shared,
    /// One group code for each transition, in the order of the transitions.
    /// Transitions with the same code share a baseline hazard.
    Groups(Vec<u32>),
}

impl Default for MsOptions {
    fn default() -> Self {
        let cox = Cox::engine();
        Self {
            ties: *cox.get_ties(),
            timefix: *cox.get_timefix(),
            transitions: None,
            terms: MsTerms::Separate,
            baseline: MsBaseline::Separate,
            vcov: Vcov::Cluster,
            start: None,
            max_iterations: *cox.get_max_iterations(),
            tolerance: *cox.get_tolerance(),
        }
    }
}

/// The result of [`fit`]: the coefficients of every term, the covariance, and
/// what the predictions need.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct MsModel {
    pub(crate) transitions: Vec<MsTransition>,
    pub(crate) terms: Vec<MsTerm>,
    pub(crate) n_states: u32,
    pub(crate) fit: CoxModelFit,
    pub(crate) n_stacked: usize,
    pub(crate) n_ids: usize,
    stacked: SurvBuf,
    design: Mat<f64>,
    n_covariates: usize,
    ties: CoxTies,
    last_time: f64,
}

impl MsModel {
    /// The transitions, in the order of the state they leave and the state they
    /// enter.
    #[must_use]
    pub fn transitions(&self) -> &[MsTransition] {
        &self.transitions
    }

    /// The terms, one coefficient each, in the order of the columns of the
    /// fit.
    #[must_use]
    pub fn terms(&self) -> &[MsTerm] {
        &self.terms
    }

    /// The number of states, `n_codes` of the data.
    #[must_use]
    pub const fn n_states(&self) -> u32 {
        self.n_states
    }

    /// The Cox fit of the stacked rows. Its coefficients and covariance are by
    /// term. `n_rows` and `n_used` are those of the data, and the rows of the
    /// stacked data are counted in [`n_stacked`](Self::n_stacked).
    #[must_use]
    pub const fn fit(&self) -> &CoxModelFit {
        &self.fit
    }

    /// The number of rows of the stacked data, a row for each transition that
    /// leaves the state of a row of positive weight.
    #[must_use]
    pub const fn n_stacked(&self) -> usize {
        self.n_stacked
    }

    /// The number of subjects.
    #[must_use]
    pub const fn n_ids(&self) -> usize {
        self.n_ids
    }
}

impl MsModel {
    /// The coefficients of the terms, `None` for an aliased term, one per term.
    #[must_use]
    pub fn estimates(&self) -> &[Option<f64>] {
        &self.fit.coefficients
    }

    /// The number of covariate columns the profile of a prediction has.
    #[must_use]
    pub fn n_covariates(&self) -> usize {
        self.n_covariates
    }
}

/// The data with the tie rule applied and the state each row starts in.
fn resolve<'a>(data: &SurvData<'a>, timefix: TimeFix) -> Result<(SurvData<'a>, Vec<u32>)> {
    let data = data.clone().with_timefix(timefix)?;
    let surv = data.followup();
    if surv.n_codes() < 2 {
        return Err(Error::not_applicable(
            "the status has one code, so there is one transition and no multi-state model; \
             use `cox::fit` for it",
        ));
    }
    let check = crate::survcheck::check(&data)?;
    check.enforce(Policy::Strict)?;
    Ok((data, check.istate))
}
