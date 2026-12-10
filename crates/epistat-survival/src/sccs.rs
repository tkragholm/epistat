//! The self-controlled case series: the conditional Poisson likelihood of the
//! events of each case given the number of events, the pieces of observation
//! time it is evaluated on, and the splitting of each case's follow-up into
//! those pieces.
//!
//! # The model
//!
//! Each person contributes the events of their own observation period, which is
//! cut into pieces with a constant age band and a constant exposure state.
//! Person $i$ has pieces $k$ of length $e_{ik}$, covariates $x_{ik}$ (indicators
//! of the risk windows and of the age bands) and $y_{ik}$ events. Events arise
//! as a Poisson process whose rate is $\phi_i \exp(x_{ik}^\top \beta)$ in piece $k$,
//! with a person-specific level $\phi_i$ that is left free. Conditional on the
//! total $n_i = \sum_k y_{ik}$ the events of the person are multinomial over the
//! pieces, and $\phi_i$ drops out \[1, 2\]:
//!
//! $$
//! \begin{aligned}
//! \eta_{ik} &= x_{ik}^\top \beta + \log e_{ik}, \qquad
//! p_{ik} = \frac{\exp(\eta_{ik})}{\sum_l \exp(\eta_{il})}, \cr
//! \log L &= \sum_i \Bigl[ \sum_k y_{ik} \eta_{ik} - n_i \log \sum_l \exp(\eta_{il}) \Bigr], \cr
//! U &= \sum_i \Bigl[ \sum_k y_{ik} x_{ik} - n_i \sum_k p_{ik} x_{ik} \Bigr], \cr
//! I &= \sum_i n_i \sum_k p_{ik} (x_{ik} - \bar x_i)(x_{ik} - \bar x_i)^\top, \qquad
//! \bar x_i = \sum_k p_{ik} x_{ik}.
//! \end{aligned}
//! $$
//!
//! This is the profile likelihood of the Poisson regression with a free
//! intercept for each person, so the slopes equal those of `glm(y ~
//! factor(person) + x + offset(log(e)), family = poisson)`, and with one event
//! per person it is the likelihood of `survival::clogit` with the piece that
//! holds the event as the case and `offset(log(e))`. With several events per
//! person it is the product of the multinomial probabilities of the events,
//! which is the likelihood of the stacked format of the `SCCS` package: one
//! stratum per event, each over the whole observation period. The information
//! $I$ is the exact negative Hessian.
//!
//! # Estimation
//!
//! Newton-Raphson from $\beta = 0$ with the information as the Hessian and step
//! halving when the log likelihood falls. The sums over persons are formed in
//! blocks of 512 persons, each person's terms in piece order and the blocks
//! added in order, so the bits do not depend on the number of threads. The
//! log-sum-exp subtracts the largest $\eta_{il}$. The information is factorised
//! as `coxph` does it ([`crate::cox`]): a column whose pivot at $\beta = 0$ is
//! below `alias_tolerance` times the largest diagonal element is aliased, as a
//! column that is constant within every person is, and its coefficient is
//! `None`.
//!
//! The iteration stops when the log likelihood changes by at most `tolerance`
//! relative to $\max(\lvert \log L \rvert, 1)$. A last step that is not small means the
//! maximum does not exist (a risk window with no events, all the events of a
//! person set in one window): the Newton step on the scaled column,
//! $\lvert (I^{-1} U)_ j \rvert s_j$, with $s_j = \sqrt{I_{jj}(0) / N}$ the within-person
//! standard deviation of the column, $I(0)$ the information at $\beta = 0$ and $N$ the
//! number of events, then exceeds $\max(\sqrt{\text{tolerance}}, 10^{-9})$, as `coxph` warns of a coefficient
//! that may be infinite. The column is listed in `monotone_columns` and every
//! estimate is `None`; [`Sccs::fit`] refuses the fit as separation unless its
//! policy accepts it. The coefficients are not repaired.
//!
//! The covariance is $I^{-1}$ at $\hat\beta$. The robust covariance, from the person-level
//! scores $U_i$, is the sandwich $I^{-1} \bigl(\sum_i U_i U_i^\top\bigr) I^{-1}$, valid when
//! the events of a
//! person are not independent given the person's rate. The standard errors
//! are the square roots of the diagonals, and
//! [`SccsFit::relative_incidence`] gives $\exp(\hat\beta_j)$ with the Wald interval
//! $\exp(\hat\beta_j \mp z \thinspace \mathrm{se}_ j)$, $z$ the normal quantile of the level, and the two-sided
//! Wald p-value. `standardsccs` prints its interval with $z = 1.96$, which
//! differs from the quantile `1.959964` in the fourth decimal of the limits.
//!
//! # The pieces
//!
//! [`build`] cuts the observation period $[\text{start}_ i, \text{end}_ i)$ of each
//! person at the age cut points, at the boundaries of every risk window of
//! every exposure date of every exposure series, and at the calendar cuts and
//! season starts, and counts the events in each piece. Time is continuous and
//! intervals are half open: an event at a boundary belongs to the piece that
//! starts there, and for dates in days `end` is the last observed day plus
//! one. All times, the observation period, the exposure dates, the events and
//! the age cut points, are on one scale, usually age in days. A
//! [`WindowSpec`] covers $[\text{date} + \text{from}, \text{date} + \text{to})$ for each exposure date of
//! the person, and `to` may be infinite. Windows of one series may not
//! overlap. Where windows of different dates of one series overlap, the piece
//! takes the window of the latest date, so that a pre-exposure window of a
//! later dose takes precedence over the late window of an earlier dose. Each
//! [`ExposureSeries`] labels the pieces on its own, so the windows of two
//! drugs may overlap and the design then has both indicators set, the
//! multiplicative model of `standardsccs` with several drugs.
//!
//! A [`Calendar`] places each person's time on the calendar: time $t$ is $t$
//! days after the day $\text{origin}_ i$, so with time as age in days $\text{origin}_ i$ is
//! the date of birth. Calendar cuts are dates, and each falls at the time
//! $\text{cut} - \text{origin}_ i$ of the person. A season starts on the same day of the
//! calendar every year, and the days before the first start of the year belong
//! to the last season, as in `standardsccs` with `seasongrp` and `dob`.
//! Neighbouring pieces with the same labels are merged, which does not change
//! the likelihood. The pieces of a person are contiguous and in time order,
//! and people appear in the order of the input.
//!
//! [`Pieces::window_summary`] and [`Pieces::exposed_cases`] count, for each
//! window, the cases observed in it, those that inform its coefficient (an
//! event, and time both in and out of the window), the events and the time in
//! it, which a report gives beside the estimate.
//!
//! # What the likelihood assumes
//!
//! The likelihood is valid when (a) the events are independent given the
//! person's rate, so that recurrent events are rare or only the first event is
//! used, (b) the observation period does not depend on the events, which is
//! violated when death or emigration follows the event, and (c) exposure after
//! an event does not depend on the event, which is violated when the exposure
//! treats the early symptoms of the event. A pre-exposure window in the design
//! shows (c). [`fit_event_dependent`](crate::engine::sccs::fit_event_dependent) fits the extension of Farrington et al.
//! \[3\] for exposures that the event censors or stops, as
//! `SCCS::eventdepenexp`. The extension for event-dependent observation
//! periods \[4\] (`SCCS::eventdepenobs`) and the smooth age effect of \[5\]
//! (`SCCS::smoothagesccs`, and with a smooth exposure effect too,
//! `nonparasccs`) are not provided. [`semiparametric_pieces`](crate::engine::sccs::semiparametric_pieces) gives the
//! semiparametric case series, with an age effect free at every event time,
//! as `SCCS::semisccs`, and [`sample_size`](crate::engine::sccs::sample_size) the number of cases a design
//! needs, as `SCCS::samplesize`.
//!
//! # Scale
//!
//! One pass is $O(P p^2)$ for $P$ pieces and $p$ columns, plus the design,
//! which is held in memory: $P p$ doubles, 12 GB for $10^8$ pieces and 15
//! columns. A study of that size cuts the cases into parts of persons and sums
//! the person terms of the parts with its own code.
//!
//! # Agreement with R
//!
//! The tests compare coefficients, both covariances and the log likelihood with
//! `SCCS::standardsccs` (SCCS 1.8) for one event per person and for several,
//! with two drugs and with seasons, with `glm` Poisson with person dummies,
//! with `survival::clogit`, and with a hand-written R loop for the pieces,
//! with R's `Date` for calendar periods and seasons. `tests/data/sccs.R` and
//! `tests/data/sccs_calendar.R` record the versions.
//!
//! # References
//!
//! 1. Farrington CP. Relative incidence estimation from case series for
//!    vaccine safety evaluation. Biometrics 1995;51(1):228-35.
//! 2. Whitaker HJ, Farrington CP, Spiessens B, Musonda P. Tutorial in
//!    biostatistics: the self-controlled case series method. Stat Med
//!    2006;25(10):1768-97.
//! 3. Farrington CP, Whitaker HJ, Hocine MN. Case series analysis for censored,
//!    perturbed, or curtailed post-event exposures. Biostatistics
//!    2009;10(1):3-16.
//! 4. Farrington CP, Anaya-Izquierdo K, Whitaker HJ, Hocine MN, Douglas I,
//!    Smeeth L. Self-controlled case series analysis with event-dependent
//!    observation periods. J Am Stat Assoc 2011;106(494):417-26.
//! 5. Ghebremichael-Weldeselassie Y, Whitaker HJ, Farrington CP. Self-controlled
//!    case series method with smooth age effect. Stat Med 2014;33(4):639-49.

pub(crate) mod event_dependent;
pub(crate) mod sample_size;
pub(crate) mod semiparametric;

pub use event_dependent::EventDependentFit;
pub use semiparametric::SemiparametricPieces;

use epistat_core::role::Role;
use epistat_core::{
    CodeOrder, Covariance, Day, Diagnostics, Estimator, FitError, FitPolicy, InputError, Level,
    Missing, Table, VarianceKind, check,
};
use epistat_linalg::design::{Design, Intercept, Terms};
use epistat_linalg::{Mat, MatRef, congruence};

use crate::bind::{self, Kept};
use crate::check::{check_ascending, check_lengths};
use crate::covariance;
use crate::error::{Error, Result};
use crate::fitted::Naming;
use crate::ldl;
use crate::par::ordered_reduce;
use epistat_kernels::math;

pub(crate) mod engine;
pub(crate) use engine::*;

/// Persons per block of the sums.
const PERSON_BLOCK: usize = 512;

/// The pieces of observation time on which the likelihood is evaluated.
///
/// The three columns have one entry per piece. The pieces of a person are
/// contiguous, and the pieces of two people are never interleaved.
#[derive(Debug, Clone, Copy)]
pub struct SccsData<'a> {
    /// The person of each piece, the id.
    pub id: &'a [u32],
    /// The length of each piece, positive and finite.
    pub length: &'a [f64],
    /// The number of events in each piece, not negative and finite.
    pub events: &'a [f64],
}

epistat_core::spec! {
    /// The self-controlled case series, `SCCS::standardsccs`: the person,
    /// the length and the events of each piece of observation time by
    /// column name, the terms (the risk windows, the age bands and any
    /// piece-level covariate), and the controls of the fit.
    ///
    /// [`fit`](Self::fit) reads one row per piece from a [`Table`], with the
    /// pieces of a person in consecutive rows, as [`Pieces`] writes them,
    /// and builds the design from [`terms`](Self::terms) without an
    /// intercept, which the person-level rates absorb. A fit that did not
    /// converge, or whose likelihood rises without bound in a column, is
    /// refused with the fit inside the error unless [`policy`](Self::policy)
    /// accepts it.
    #[derive(Clone, Debug, PartialEq)]
    pub struct Sccs {
        optional {
            /// The risk windows, age bands and other covariates of each
            /// piece, built into the design without an intercept.
            terms / get_terms: Terms as into = Terms::new(), r "formula";
            /// The most Newton steps.
            max_iterations / get_max_iterations: usize = 25, r _;
            /// The relative change of the log likelihood at convergence.
            tolerance / get_tolerance: f64 = 1e-10, r _;
            /// A column is aliased when its pivot at $\beta = 0$ is below this
            /// times the largest diagonal element of the information, as
            /// `toler.chol` of `coxph.control`.
            alias_tolerance / get_alias_tolerance: f64 = math::pow(f64::EPSILON, 0.75), r _;
            /// What the fit accepts of a result it flags.
            policy / get_policy: FitPolicy = FitPolicy::strict(), r _;
            /// The level of every interval the fit reports.
            level / get_level: Level = Level::P95, r _;
            /// What a null in a column a role or term reads does.
            missing / get_missing: Missing = Missing::Error, r "na.action";
            /// The order in which the id role numbers its labels.
            code_order / get_code_order: CodeOrder = CodeOrder::Natural, r _;
        }
        maybe {
            /// The column of the person of each piece, the id. Required.
            id / get_id: String as into, r "indiv";
            /// The column of the length of each piece, positive. Required.
            length / get_length: String as into, r _;
            /// The column of the number of events in each piece. Required.
            event / get_event: String as into, r "event";
        }
    }
}

/// The settings of one fit, read from a specification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Settings {
    pub max_iterations: usize,
    pub tolerance: f64,
    pub alias_tolerance: f64,
    /// Whether to form the person-level sandwich covariance.
    pub robust: bool,
}

impl Settings {
    /// The settings of `spec`, with the sandwich covariance.
    pub(crate) fn of(spec: &Sccs) -> Self {
        Self {
            max_iterations: *spec.get_max_iterations(),
            tolerance: *spec.get_tolerance(),
            alias_tolerance: *spec.get_alias_tolerance(),
            robust: true,
        }
    }
}

impl Sccs {
    /// Fits the model to `data`, with the coefficients named by the design.
    /// See the [module documentation](self) for the likelihood.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] with the fit when it did not converge, has no
    /// estimate, or a coefficient diverges, unless the
    /// [`policy`](Self::policy) accepts it. [`FitError::Failed`] for a role
    /// that is not set, a column that is missing, of the wrong kind or null,
    /// a design that cannot be built, and the errors of
    /// [`fit_data`](Self::fit_data).
    pub fn fit(&self, data: &Table<'_>) -> core::result::Result<SccsFit, FitError<SccsFit, Error>> {
        let person = required("id", self.get_id())?;
        let length = required("length", self.get_length())?;
        let events = required("event", self.get_event())?;
        let mut columns = vec![person, length, events];
        columns.extend(self.get_terms().columns());
        let kept = Kept::rows(data, &columns, *self.get_missing(), None)?;
        let table = kept.table(data);
        let person = Role::new("id", person)
            .code(table, *self.get_code_order())
            .map_err(Error::from)?;
        let length = Role::new("length", length)
            .numeric(table)
            .map_err(Error::from)?;
        let events = Role::new("events", events)
            .numeric(table)
            .map_err(Error::from)?;
        let design =
            Design::build(self.get_terms(), table, Intercept::Absorbed).map_err(Error::from)?;
        let data = SccsData {
            id: person.codes().values(),
            length: length.values(),
            events: events.values(),
        };
        let result = self.fit_named(&data, design.x(), Naming::of(&design));
        bind::finish(result, |mut fit| {
            kept.record(&mut fit.diagnostics);
            Ok(fit)
        })
    }

    /// Fits the model of the events in `data` on the columns of `x`, one row
    /// per piece, the engine of [`fit`](Self::fit). The columns are the risk
    /// windows and the age bands, one reference level each left out, plus
    /// any piece-level covariate; the coefficients are named `x0, x1, ..`.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] as for [`fit`](Self::fit). [`FitError::Failed`]
    /// with an input error when the columns differ in length, `x` has no
    /// column or a value that is not finite, a length is not positive, an
    /// event count is negative or not finite, the pieces of a person are not
    /// contiguous, the tolerance is not positive and finite, or the
    /// information is not positive semi-definite.
    pub fn fit_data(
        &self,
        data: &SccsData<'_>,
        x: MatRef<'_, f64>,
    ) -> core::result::Result<SccsFit, FitError<SccsFit, Error>> {
        self.fit_named(data, x, Naming::default())
    }

    fn fit_named(
        &self,
        data: &SccsData<'_>,
        x: MatRef<'_, f64>,
        naming: Naming,
    ) -> core::result::Result<SccsFit, FitError<SccsFit, Error>> {
        let mut fit = fit(data, x, &Settings::of(self))?;
        let names = naming.names(x.ncols());
        let diagnostics = if fit.monotone_columns.is_empty() {
            let estimated = fit.coefficients.iter().any(Option::is_some);
            Diagnostics::default().with_convergence(fit.converged && estimated, fit.iterations)
        } else {
            Diagnostics::default()
                .with_convergence(true, fit.iterations)
                .with_separation(
                    fit.monotone_columns
                        .iter()
                        .map(|&j| names[j].clone())
                        .collect(),
                )
        };
        fit.diagnostics = diagnostics;
        fit.naming = naming;
        fit.level = *self.get_level();
        bind::settle(fit, |fit| &mut fit.diagnostics, *self.get_policy())
    }
}

/// The column of a required role, refused when it is not set.
fn required<'s>(role: &'static str, name: Option<&'s String>) -> Result<&'s str> {
    Ok(name
        .map(String::as_str)
        .ok_or(InputError::RoleNotSet { role })?)
}

impl Estimator for Sccs {
    type Fit = SccsFit;
    type Error = Error;

    fn fit(&self, data: &Table<'_>) -> core::result::Result<SccsFit, FitError<SccsFit, Error>> {
        Self::fit(self, data)
    }

    /// Refused: a case series is resampled by person, and resample counts
    /// on its pieces would split a person's observation.
    fn fit_resampled(
        &self,
        _data: &Table<'_>,
        _counts: &[u32],
    ) -> core::result::Result<SccsFit, FitError<SccsFit, Error>> {
        Err(Error::unsupported(
            "fit_resampled",
            "a case series is not resampled by its pieces; resample persons and refit",
        )
        .into())
    }
}

/// A fitted self-controlled case series model.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct SccsFit {
    pub(crate) coefficients: Vec<Option<f64>>,
    pub(crate) covariance: Covariance,
    pub(crate) robust_covariance: Option<Covariance>,
    pub(crate) se: Vec<Option<f64>>,
    pub(crate) robust_se: Option<Vec<Option<f64>>>,
    pub(crate) log_likelihood: Option<f64>,
    pub(crate) null_log_likelihood: Option<f64>,
    pub(crate) n_persons: usize,
    pub(crate) n_persons_used: usize,
    pub(crate) n_persons_without_events: usize,
    pub(crate) n_persons_one_piece: usize,
    pub(crate) n_events: f64,
    pub(crate) n_informative_by_column: Vec<usize>,
    pub(crate) rank: usize,
    pub(crate) iterations: usize,
    pub(crate) converged: bool,
    pub(crate) monotone_columns: Vec<usize>,
    pub(crate) naming: Naming,
    pub(crate) level: Level,
    pub(crate) diagnostics: Diagnostics,
}

impl SccsFit {
    /// The estimated coefficients, on the scale of the linear predictor,
    /// `None` for an aliased column.
    #[must_use]
    pub fn estimates(&self) -> &[Option<f64>] {
        &self.coefficients
    }

    /// The model-based covariance, `p` by `p`, `None` where its row or
    /// column is a coefficient that is `None`.
    #[must_use]
    pub const fn covariance(&self) -> &Covariance {
        &self.covariance
    }

    /// The person-level sandwich covariance, laid out as `covariance`, when
    /// there is an estimate.
    #[must_use]
    pub const fn robust_covariance(&self) -> Option<&Covariance> {
        self.robust_covariance.as_ref()
    }

    /// The standard errors of the coefficients, the square roots of the
    /// diagonal of `covariance`.
    #[must_use]
    pub fn se(&self) -> &[Option<f64>] {
        &self.se
    }

    /// The standard errors from `robust_covariance`, when it is formed.
    #[must_use]
    pub fn robust_se(&self) -> Option<&[Option<f64>]> {
        self.robust_se.as_deref()
    }

    /// The log likelihood at the estimate, `None` without an estimate.
    #[must_use]
    pub const fn log_likelihood(&self) -> Option<f64> {
        self.log_likelihood
    }

    /// The log likelihood at $\beta = 0$, `None` when no person has an event in
    /// a person with more than one piece.
    #[must_use]
    pub const fn null_log_likelihood(&self) -> Option<f64> {
        self.null_log_likelihood
    }

    /// The people in the data.
    #[must_use]
    pub const fn n_persons(&self) -> usize {
        self.n_persons
    }

    /// The people who add to the likelihood: events in at least two pieces.
    #[must_use]
    pub const fn n_persons_used(&self) -> usize {
        self.n_persons_used
    }

    /// The people dropped because their events sum to 0.
    #[must_use]
    pub const fn n_persons_without_events(&self) -> usize {
        self.n_persons_without_events
    }

    /// The people dropped because all their observation is one piece.
    #[must_use]
    pub const fn n_persons_one_piece(&self) -> usize {
        self.n_persons_one_piece
    }

    /// The events of the people used.
    #[must_use]
    pub const fn n_events(&self) -> f64 {
        self.n_events
    }

    /// For each column, the people used whose value of the column is not the
    /// same in all their pieces. For the indicator of a risk window these are
    /// the cases with an event who were observed both in and out of the
    /// window, the exposed cases that inform its coefficient.
    #[must_use]
    pub fn n_informative_by_column(&self) -> &[usize] {
        &self.n_informative_by_column
    }

    /// The columns that are not aliased.
    #[must_use]
    pub const fn rank(&self) -> usize {
        self.rank
    }

    /// The Newton steps taken.
    #[must_use]
    pub const fn iterations(&self) -> usize {
        self.iterations
    }

    /// Whether the log likelihood stopped changing within the step limit with
    /// no diverging coefficient.
    #[must_use]
    pub const fn converged(&self) -> bool {
        self.converged
    }

    /// The columns whose coefficient diverges. Empty when none do.
    #[must_use]
    pub fn monotone_columns(&self) -> &[usize] {
        &self.monotone_columns
    }
}

/// Sums of one block of persons at one coefficient vector.
struct Sums {
    ll: f64,
    score: Vec<f64>,
    info: Vec<f64>,
    meat: Vec<f64>,
}

impl Sums {
    fn zero(p: usize, meat: bool) -> Self {
        Self {
            ll: 0.0,
            score: vec![0.0; p],
            info: vec![0.0; p * p],
            meat: vec![0.0; if meat { p * p } else { 0 }],
        }
    }

    fn add(&mut self, other: Self) {
        self.ll += other.ll;
        for (a, b) in self.score.iter_mut().zip(other.score) {
            *a += b;
        }
        for (a, b) in self.info.iter_mut().zip(other.info) {
            *a += b;
        }
        for (a, b) in self.meat.iter_mut().zip(other.meat) {
            *a += b;
        }
    }
}

/// The people of the data as ranges of pieces.
struct Persons {
    ranges: Vec<(usize, usize)>,
}

fn persons_of(data: &SccsData<'_>) -> Result<Persons> {
    let n = data.id.len();
    let mut ranges = Vec::new();
    let mut start = 0;
    for i in 1..=n {
        if i == n || data.id[i] != data.id[start] {
            ranges.push((start, i));
            start = i;
        }
    }
    let mut ids: Vec<u32> = ranges.iter().map(|&(a, _)| data.id[a]).collect();
    ids.sort_unstable();
    if ids.windows(2).any(|w| w[0] == w[1]) {
        return Err(Error::order(
            "the pieces of a person are not contiguous: a person code reappears after another",
        ));
    }
    Ok(Persons { ranges })
}

/// The log likelihood, score and information of the persons `range` at `beta`
/// on the columns `cols`.
fn sums_at(
    data: &SccsData<'_>,
    x: MatRef<'_, f64>,
    cols: &[usize],
    persons: &[(usize, usize)],
    beta: &[f64],
    meat: bool,
) -> Sums {
    let p = cols.len();
    let mut sums = Sums::zero(p, meat);
    // The persons with events and more than one row. For all of them at
    // once: the linear predictors, less each person's largest, and their
    // exponentials; the logarithm of each person's total; and the logarithms
    // of the exponentials of the rows with events.
    let kept: Vec<(usize, usize, f64)> = persons
        .iter()
        .map(|&(a, b)| (a, b, data.events[a..b].iter().sum::<f64>()))
        .filter(|&(a, b, n_i)| n_i != 0.0 && b - a >= 2)
        .collect();
    let mut eta: Vec<f64> = Vec::new();
    for &(a, b, _) in &kept {
        eta.extend_from_slice(&data.length[a..b]);
    }
    math::ln_in_place(&mut eta);
    let mut tops = Vec::with_capacity(kept.len());
    let mut at = 0;
    for &(a, b, _) in &kept {
        let person = &mut eta[at..at + b - a];
        let mut top = f64::NEG_INFINITY;
        for (r, e) in (a..b).zip(person.iter_mut()) {
            for (j, &c) in cols.iter().enumerate() {
                *e += x[(r, c)] * beta[j];
            }
            top = top.max(*e);
        }
        for e in person {
            *e -= top;
        }
        tops.push(top);
        at += b - a;
    }
    math::exp_in_place(&mut eta);
    let mut totals = Vec::with_capacity(kept.len());
    let mut at_events = Vec::new();
    let mut at = 0;
    for &(a, b, _) in &kept {
        let person = &eta[at..at + b - a];
        let mut total = 0.0;
        for &e in person {
            total += e;
        }
        totals.push(total);
        for (r, &e) in (a..b).zip(person) {
            if data.events[r] != 0.0 {
                at_events.push(e);
            }
        }
        at += b - a;
    }
    let mut log_totals = totals.clone();
    math::ln_in_place(&mut log_totals);
    math::ln_in_place(&mut at_events);
    let mut xbar = vec![0.0; p];
    let mut centred: Vec<f64> = Vec::new();
    let mut weight: Vec<f64> = Vec::new();
    let mut person_score = vec![0.0; p];
    let (mut at, mut event) = (0, 0);
    for (k, &(a, b, n_i)) in kept.iter().enumerate() {
        let eta = &eta[at..at + b - a];
        at += b - a;
        let (top, total) = (tops[k], totals[k]);
        let log_total = top + log_totals[k];
        let mut y_eta = 0.0;
        for &events in &data.events[a..b] {
            if events != 0.0 {
                y_eta += events * (at_events[event] + top);
                event += 1;
            }
        }
        sums.ll += y_eta - n_i * log_total;
        xbar.fill(0.0);
        for r in a..b {
            let w = eta[r - a] / total;
            for (j, &c) in cols.iter().enumerate() {
                xbar[j] += w * x[(r, c)];
            }
        }
        // The person's rows centred at xbar, one after another, and each
        // row's weight in the information, n_i w_r, the lower triangle of
        // sum_r (n_i w_r) d_r d_r' added in row order.
        centred.clear();
        weight.clear();
        for r in a..b {
            weight.push(n_i * (eta[r - a] / total));
            centred.extend(cols.iter().zip(&xbar).map(|(&c, &m)| x[(r, c)] - m));
        }
        epistat_kernels::rank_one::add_rows(p, &centred, &weight, &mut [], &mut sums.info);
        person_score.fill(0.0);
        for (r, row) in (a..b).zip(centred.chunks_exact(p.max(1))) {
            for (score, &d) in person_score.iter_mut().zip(row) {
                *score += data.events[r] * d;
            }
        }
        for j in 0..p {
            sums.score[j] += person_score[j];
            if meat {
                for l in 0..=j {
                    sums.meat[j * p + l] += person_score[j] * person_score[l];
                }
            }
        }
    }
    for j in 0..p {
        for l in 0..j {
            sums.info[l * p + j] = sums.info[j * p + l];
            if meat {
                sums.meat[l * p + j] = sums.meat[j * p + l];
            }
        }
    }
    sums
}

fn blocked(
    data: &SccsData<'_>,
    x: MatRef<'_, f64>,
    cols: &[usize],
    persons: &Persons,
    beta: &[f64],
    meat: bool,
) -> Sums {
    ordered_reduce(
        persons.ranges.len(),
        PERSON_BLOCK,
        64,
        |r| sums_at(data, x, cols, &persons.ranges[r], beta, meat),
        Sums::add,
    )
}

fn check_data(data: &SccsData<'_>, x: MatRef<'_, f64>) -> Result<()> {
    let n = data.id.len();
    check_lengths(&[
        ("person", n),
        ("length", data.length.len()),
        ("events", data.events.len()),
        ("x", x.nrows()),
    ])?;
    if x.ncols() == 0 {
        return Err(Error::no_information("x has no column"));
    }
    check::positive_weights("length", data.length)?;
    check::weights("events", data.events)?;
    for j in 0..x.ncols() {
        for i in 0..n {
            if !x[(i, j)].is_finite() {
                return Err(InputError::NotFinite {
                    what: "x",
                    row: i,
                    column: Some(j),
                }
                .into());
            }
        }
    }
    Ok(())
}

/// Fits the self-controlled case series model of the events in `data` on the
/// columns of `x`, one row per piece, with no refusal: the engine of
/// [`Sccs::fit_data`].
///
/// The columns are the risk windows and the age bands, one reference level
/// each left out, plus any piece-level covariate. See the module documentation
/// for the likelihood, the stopping rule, aliasing and what a diverging
/// coefficient gives.
///
/// # Errors
///
/// An input error when the columns differ in length, `x` has no column or a
/// value that is not finite, a length is not positive, an event count is
/// negative or not finite, the pieces of a person are not contiguous, the
/// tolerance is not positive and finite, or the information is not positive
/// semi-definite.
pub(crate) fn fit(data: &SccsData<'_>, x: MatRef<'_, f64>, opts: &Settings) -> Result<SccsFit> {
    check_data(data, x)?;
    if !opts.tolerance.is_finite()
        || opts.tolerance <= 0.0
        || !opts.alias_tolerance.is_finite()
        || opts.alias_tolerance <= 0.0
        || opts.max_iterations == 0
    {
        return Err(Error::options(
            "tolerance and alias_tolerance must be positive and finite, and max_iterations at least 1",
        ));
    }
    let persons = persons_of(data)?;
    let n_cols = x.ncols();
    let mut n_without = 0;
    let mut n_one = 0;
    let mut n_used = 0;
    let mut n_events = 0.0;
    for &(a, b) in &persons.ranges {
        let n_i: f64 = data.events[a..b].iter().sum();
        if n_i == 0.0 {
            n_without += 1;
        } else if b - a < 2 {
            n_one += 1;
        } else {
            n_used += 1;
            n_events += n_i;
        }
    }
    let mut result = SccsFit {
        coefficients: vec![None; n_cols],
        covariance: covariance::undefined(n_cols)?,
        robust_covariance: None,
        se: vec![None; n_cols],
        robust_se: None,
        log_likelihood: None,
        null_log_likelihood: None,
        n_persons: persons.ranges.len(),
        n_persons_used: n_used,
        n_persons_without_events: n_without,
        n_persons_one_piece: n_one,
        n_events,
        n_informative_by_column: informative_by_column(data, x, &persons),
        rank: 0,
        iterations: 0,
        converged: false,
        monotone_columns: Vec::new(),
        naming: Naming::default(),
        level: Level::P95,
        diagnostics: Diagnostics::default(),
    };
    if n_used == 0 {
        return Ok(result);
    }
    let all: Vec<usize> = (0..n_cols).collect();
    let zero = vec![0.0; n_cols];
    let start = blocked(data, x, &all, &persons, &zero, false);
    result.null_log_likelihood = Some(start.ll);
    let mut info0 = start.info.clone();
    let pivots = ldl::factorise(&mut info0, n_cols, opts.alias_tolerance);
    if !pivots.clean {
        return Err(Error::not_positive_definite(
            "information",
            "the information is not positive semi-definite",
        ));
    }
    let cols: Vec<usize> = all
        .iter()
        .copied()
        .filter(|&j| info0[j * n_cols + j] != 0.0)
        .collect();
    let p = cols.len();
    result.rank = p;
    if p == 0 {
        return Ok(result);
    }
    // The scale of each kept column: its within-person standard deviation.
    let scale: Vec<f64> = cols
        .iter()
        .map(|&j| (start.info[j * n_cols + j] / n_events).sqrt())
        .collect();
    let mut beta = vec![0.0; p];
    let mut current = blocked(data, x, &cols, &persons, &beta, false);
    let mut converged = false;
    let mut iterations = 0;
    for _ in 0..opts.max_iterations {
        let step = newton_step(&current, p, opts.alias_tolerance)?;
        iterations += 1;
        let mut factor = 1.0;
        let mut trial = None;
        for _ in 0..30 {
            let candidate: Vec<f64> = beta
                .iter()
                .zip(&step)
                .map(|(b, s)| b + factor * s)
                .collect();
            let sums = blocked(data, x, &cols, &persons, &candidate, false);
            if sums.ll.is_finite() && sums.ll >= current.ll - 1e-14 * current.ll.abs() {
                trial = Some((candidate, sums));
                break;
            }
            factor *= 0.5;
        }
        let Some((candidate, sums)) = trial else {
            break;
        };
        let change = (sums.ll - current.ll).abs();
        let bound = opts.tolerance * sums.ll.abs().max(1.0);
        beta = candidate;
        current = sums;
        if change <= bound {
            converged = true;
            break;
        }
    }
    result.iterations = iterations;
    // The Newton step at the estimate shows a coefficient that does not settle.
    let mut factored = current.info.clone();
    let pivots = ldl::factorise(&mut factored, p, opts.alias_tolerance);
    if !pivots.clean || pivots.rank != p {
        return Err(Error::not_positive_definite(
            "information",
            "the information is not positive definite",
        ));
    }
    let mut last = current.score.clone();
    ldl::solve(&factored, p, &mut last);
    let limit = opts.tolerance.sqrt().max(1e-9);
    let monotone: Vec<usize> = (0..p)
        .filter(|&j| (last[j] * scale[j]).abs() > limit)
        .map(|j| cols[j])
        .collect();
    if converged && !monotone.is_empty() {
        result.monotone_columns = monotone;
        result.converged = false;
        return Ok(result);
    }
    result.converged = converged;
    result.log_likelihood = Some(current.ll);
    let inverse = ldl::inverse(&factored, p);
    let mut model = vec![None; n_cols * n_cols];
    for (a, &ca) in cols.iter().enumerate() {
        result.coefficients[ca] = Some(beta[a]);
        for (b, &cb) in cols.iter().enumerate() {
            model[ca * n_cols + cb] = Some(inverse[a * p + b]);
        }
    }
    result.se = diagonal_roots(&model, n_cols);
    result.covariance = covariance::from_options(n_cols, model)?;
    if opts.robust {
        let meat = blocked(data, x, &cols, &persons, &beta, true).meat;
        let sandwich = sandwich(&inverse, &meat, p)?;
        let mut full = vec![None; n_cols * n_cols];
        for (a, &ca) in cols.iter().enumerate() {
            for (b, &cb) in cols.iter().enumerate() {
                full[ca * n_cols + cb] = Some(sandwich[a * p + b]);
            }
        }
        result.robust_se = Some(diagonal_roots(&full, n_cols));
        result.robust_covariance = Some(covariance::from_options(n_cols, full)?);
    }
    Ok(result)
}

/// The square roots of the diagonal of a $p \times p$ covariance.
fn diagonal_roots(covariance: &[Option<f64>], p: usize) -> Vec<Option<f64>> {
    (0..p)
        .map(|j| covariance[j * p + j].map(f64::sqrt))
        .collect()
}

/// For each column, the people with events in at least two pieces whose
/// value of the column varies between their pieces.
#[expect(
    clippy::float_cmp,
    reason = "a column varies within a person or it does not"
)]
fn informative_by_column(data: &SccsData<'_>, x: MatRef<'_, f64>, persons: &Persons) -> Vec<usize> {
    let p = x.ncols();
    ordered_reduce(
        persons.ranges.len(),
        PERSON_BLOCK,
        64,
        |r| {
            let mut count = vec![0_usize; p];
            for &(a, b) in &persons.ranges[r] {
                let n_i: f64 = data.events[a..b].iter().sum();
                if n_i == 0.0 || b - a < 2 {
                    continue;
                }
                for (j, c) in count.iter_mut().enumerate() {
                    let first = x[(a, j)];
                    *c += usize::from((a + 1..b).any(|k| x[(k, j)] != first));
                }
            }
            count
        },
        |total: &mut Vec<usize>, next| {
            for (t, n) in total.iter_mut().zip(next) {
                *t += n;
            }
        },
    )
}

/// The relative incidence of one column with its interval and test, from
/// [`SccsFit::relative_incidence`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
#[expect(
    clippy::struct_field_names,
    reason = "the field is the quantity the struct is named for, as its accessor is"
)]
pub struct RelativeIncidence {
    pub(crate) coefficient: f64,
    pub(crate) se: f64,
    pub(crate) relative_incidence: f64,
    pub(crate) lower: f64,
    pub(crate) upper: f64,
    pub(crate) z: f64,
    pub(crate) p_value: f64,
}

impl RelativeIncidence {
    /// The coefficient, the log relative incidence.
    #[must_use]
    pub const fn coefficient(&self) -> f64 {
        self.coefficient
    }

    /// Its standard error, model-based or robust as asked.
    #[must_use]
    pub const fn se(&self) -> f64 {
        self.se
    }

    /// $\exp(\hat\beta)$.
    #[must_use]
    pub const fn relative_incidence(&self) -> f64 {
        self.relative_incidence
    }

    /// The lower limit, $\exp(\hat\beta - z \thinspace \mathrm{se})$.
    #[must_use]
    pub const fn lower(&self) -> f64 {
        self.lower
    }

    /// The upper limit, $\exp(\hat\beta + z \thinspace \mathrm{se})$.
    #[must_use]
    pub const fn upper(&self) -> f64 {
        self.upper
    }

    /// The Wald statistic, $\hat\beta / \mathrm{se}$.
    #[must_use]
    pub const fn z(&self) -> f64 {
        self.z
    }

    /// The two-sided p-value of the Wald statistic.
    #[must_use]
    pub const fn p_value(&self) -> f64 {
        self.p_value
    }
}

impl SccsFit {
    /// The relative incidence of each column with its Wald interval at
    /// `level`, $\exp(\hat\beta \pm z \thinspace \mathrm{se})$ with $z$ the $(1 + \text{level}) / 2$ normal
    /// quantile, and the two-sided Wald test of no effect, with the standard
    /// errors of `variance`. A column whose coefficient is `None` gives
    /// `None`.
    ///
    /// # Errors
    ///
    /// An input error for the robust variance of a fit without the
    /// sandwich, as a fit made inside the event-dependent model.
    pub fn relative_incidence(
        &self,
        level: Level,
        variance: VarianceKind,
    ) -> Result<Vec<Option<RelativeIncidence>>> {
        let se = if variance == VarianceKind::Robust {
            self.robust_se
                .as_ref()
                .ok_or_else(|| Error::fit("the fit has no robust covariance"))?
        } else {
            &self.se
        };
        let z = epistat_stats::dist::normal::quantile(level.upper_probability());
        Ok(self
            .coefficients
            .iter()
            .zip(se)
            .map(|(b, s)| {
                let (b, s) = (b.as_ref()?, s.as_ref()?);
                let (b, s) = (*b, *s);
                let wald = b / s;
                Some(RelativeIncidence {
                    coefficient: b,
                    se: s,
                    relative_incidence: math::exp(b),
                    lower: math::exp(b - z * s),
                    upper: math::exp(b + z * s),
                    z: wald,
                    p_value: epistat_stats::dist::normal::two_sided_p(wald),
                })
            })
            .collect())
    }
}

fn newton_step(sums: &Sums, p: usize, tolerance: f64) -> Result<Vec<f64>> {
    let mut factored = sums.info.clone();
    let pivots = ldl::factorise(&mut factored, p, tolerance);
    if !pivots.clean || pivots.rank != p {
        return Err(Error::not_positive_definite(
            "information",
            "the information is not positive definite",
        ));
    }
    let mut step = sums.score.clone();
    ldl::solve(&factored, p, &mut step);
    Ok(step)
}

/// The sandwich `H M H'` of the inverse information `H` and the meat `M`,
/// both row-major `p x p`, as linalg's `congruence` forms it.
fn sandwich(inverse: &[f64], meat: &[f64], p: usize) -> Result<Vec<f64>> {
    let h = Mat::from_fn(p, p, |i, j| inverse[i * p + j]);
    let m = Mat::from_fn(p, p, |i, j| meat[i * p + j]);
    let out = congruence(h.as_ref(), m.as_ref())?;
    Ok((0..p * p).map(|k| out[(k / p, k % p)]).collect())
}

/// A column of [`Pieces::design`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Column {
    /// The indicator of risk window `window` of exposure series `series`.
    Window {
        /// The exposure series.
        series: usize,
        /// The window within the series.
        window: usize,
    },
    /// The indicator of an age band, from 1; band 0 is the reference.
    AgeBand(usize),
    /// The indicator of a season, from 1; season 0 is the reference.
    Season(usize),
    /// The indicator of a calendar period, from 1; period 0 is the reference.
    CalendarPeriod(usize),
}

/// The pieces of the observation periods of a set of people, built by
/// [`build`]. The columns have one entry per piece and are read through the
/// methods of the same names.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Pieces {
    /// The position of each piece's person in the input.
    person: Vec<u32>,
    /// The start of each piece.
    start: Vec<f64>,
    /// The end of each piece, exclusive.
    end: Vec<f64>,
    /// The events in each piece.
    events: Vec<f64>,
    /// The age band of each piece, from 0.
    age_band: Vec<u32>,
    /// The risk window of each piece in each exposure series, `window[s][k]`
    /// for series `s` and piece `k`, `None` outside every window of the
    /// series.
    window: Vec<Vec<Option<u32>>>,
    /// The season of each piece, 0 without seasons.
    season: Vec<u32>,
    /// The calendar period of each piece, 0 without calendar cuts.
    calendar_period: Vec<u32>,
    /// The number of age bands, one more than the cut points.
    n_age_bands: usize,
    /// The number of risk windows of each exposure series.
    n_windows: Vec<usize>,
    /// The number of seasons, 1 without seasons.
    n_seasons: usize,
    /// The number of calendar periods, one more than the calendar cuts.
    n_calendar_periods: usize,
}

/// The cases and events in one risk window, from [`Pieces::window_summary`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct WindowSummary {
    pub(crate) series: usize,
    pub(crate) window: usize,
    pub(crate) cases: usize,
    pub(crate) informative_cases: usize,
    pub(crate) events: f64,
    pub(crate) time: f64,
}

impl WindowSummary {
    /// The exposure series.
    #[must_use]
    pub const fn series(&self) -> usize {
        self.series
    }

    /// The window within the series.
    #[must_use]
    pub const fn window(&self) -> usize {
        self.window
    }

    /// The people with observed time in the window.
    #[must_use]
    pub const fn cases(&self) -> usize {
        self.cases
    }

    /// The people with observed time in the window, at least one event and
    /// observed time outside the window too, who carry information about it.
    #[must_use]
    pub const fn informative_cases(&self) -> usize {
        self.informative_cases
    }

    /// The events in the window.
    #[must_use]
    pub const fn events(&self) -> f64 {
        self.events
    }

    /// The observed time in the window.
    #[must_use]
    pub const fn time(&self) -> f64 {
        self.time
    }
}

impl Pieces {
    /// The id of each piece's person: its position in the input.
    #[must_use]
    pub fn id(&self) -> &[u32] {
        &self.person
    }

    /// The start of each piece.
    #[must_use]
    pub fn start(&self) -> &[f64] {
        &self.start
    }

    /// The end of each piece, exclusive.
    #[must_use]
    pub fn end(&self) -> &[f64] {
        &self.end
    }

    /// The events in each piece.
    #[must_use]
    pub fn events(&self) -> &[f64] {
        &self.events
    }

    /// The age band of each piece, from 0.
    #[must_use]
    pub fn age_band(&self) -> &[u32] {
        &self.age_band
    }

    /// The risk window of each piece in each exposure series, `window[s][k]`
    /// for series `s` and piece `k`, `None` outside every window of the
    /// series.
    #[must_use]
    pub fn window(&self) -> &[Vec<Option<u32>>] {
        &self.window
    }

    /// The season of each piece, 0 without seasons.
    #[must_use]
    pub fn season(&self) -> &[u32] {
        &self.season
    }

    /// The calendar period of each piece, 0 without calendar cuts.
    #[must_use]
    pub fn calendar_period(&self) -> &[u32] {
        &self.calendar_period
    }

    /// The number of age bands, one more than the cut points.
    #[must_use]
    pub fn n_age_bands(&self) -> usize {
        self.n_age_bands
    }

    /// The number of risk windows of each exposure series.
    #[must_use]
    pub fn n_windows(&self) -> &[usize] {
        &self.n_windows
    }

    /// The number of seasons, 1 without seasons.
    #[must_use]
    pub fn n_seasons(&self) -> usize {
        self.n_seasons
    }

    /// The number of calendar periods, one more than the calendar cuts.
    #[must_use]
    pub fn n_calendar_periods(&self) -> usize {
        self.n_calendar_periods
    }

    /// The value of `per_person`, one value per person of the input, at the
    /// person of each piece, for a covariate of the person.
    ///
    /// # Errors
    ///
    /// An input error when `per_person` has no value for the person of some
    /// piece.
    pub fn gather<T: Copy>(&self, per_person: &[T]) -> Result<Vec<T>> {
        crate::expanded::gather(&self.person, per_person, "per_person")
    }

    /// The length of each piece, $\text{end} - \text{start}$.
    #[must_use]
    pub fn length(&self) -> Vec<f64> {
        self.start
            .iter()
            .zip(&self.end)
            .map(|(a, b)| b - a)
            .collect()
    }

    /// One row per piece: `id`, `start`, `end`, `length`, `events`,
    /// `age_band`, the risk window of each exposure series (`window` for one
    /// series, `window_0`, `window_1`, .. for several, null outside every
    /// window of the series), `season` and `calendar_period`. Bands, windows,
    /// seasons and periods are counted from 0, as [`Pieces::columns`] numbers
    /// them.
    ///
    /// # Panics
    ///
    /// Never: the columns have one length and distinct names.
    #[must_use]
    pub fn to_table(&self) -> Table<'static> {
        let mut builder = Table::builder()
            .col("id", self.person.clone())
            .col("start", self.start.clone())
            .col("end", self.end.clone())
            .col("length", self.length())
            .col("events", self.events.clone())
            .col("age_band", self.age_band.clone());
        let several = self.window.len() > 1;
        for (s, window) in self.window.iter().enumerate() {
            let name = if several {
                format!("window_{s}")
            } else {
                "window".to_owned()
            };
            builder = builder.col(name, window.clone());
        }
        builder
            .col("season", self.season.clone())
            .col("calendar_period", self.calendar_period.clone())
            .build()
            .expect("the columns have one length and distinct names")
    }

    /// The pieces as the input of [`Sccs::fit_data`], given the lengths from
    /// [`Pieces::length`].
    #[must_use]
    pub fn data<'a>(&'a self, length: &'a [f64]) -> SccsData<'a> {
        SccsData {
            id: &self.person,
            length,
            events: &self.events,
        }
    }

    /// What each column of [`Pieces::design`] is.
    #[must_use]
    pub fn columns(&self) -> Vec<Column> {
        let mut out = Vec::new();
        for (series, &n) in self.n_windows.iter().enumerate() {
            out.extend((0..n).map(|window| Column::Window { series, window }));
        }
        out.extend((1..self.n_age_bands).map(Column::AgeBand));
        out.extend((1..self.n_seasons).map(Column::Season));
        out.extend((1..self.n_calendar_periods).map(Column::CalendarPeriod));
        out
    }

    /// The design: one indicator column per risk window of each exposure
    /// series in turn, then one per age band after the first, one per season
    /// after the first and one per calendar period after the first, as
    /// [`Pieces::columns`] lists them.
    #[must_use]
    pub fn design(&self) -> Mat<f64> {
        let columns = self.columns();
        Mat::from_fn(self.person.len(), columns.len(), |i, j| {
            let on = match columns[j] {
                Column::Window { series, window } => {
                    self.window[series][i] == u32::try_from(window).ok()
                }
                Column::AgeBand(b) => self.age_band[i] as usize == b,
                Column::Season(s) => self.season[i] as usize == s,
                Column::CalendarPeriod(c) => self.calendar_period[i] as usize == c,
            };
            f64::from(u8::from(on))
        })
    }

    /// The people with observed time in any risk window of exposure series
    /// `series`: the cases exposed while observed.
    ///
    /// # Errors
    ///
    /// An input error when `series` is not a series of the pieces.
    pub fn exposed_cases(&self, series: usize) -> Result<usize> {
        let window = self.window.get(series).ok_or_else(|| {
            Error::out_of_range(format!(
                "series {series} is not below the {} exposure series",
                self.window.len()
            ))
        })?;
        let mut count = 0;
        let mut k = 0;
        while k < self.person.len() {
            let p = self.person[k];
            let mut exposed = false;
            while k < self.person.len() && self.person[k] == p {
                exposed |= window[k].is_some();
                k += 1;
            }
            count += usize::from(exposed);
        }
        Ok(count)
    }

    /// The cases, events and time of each risk window of each series, in the
    /// order of the window columns of [`Pieces::design`].
    #[must_use]
    pub fn window_summary(&self) -> Vec<WindowSummary> {
        let mut out = Vec::new();
        for (series, &n) in self.n_windows.iter().enumerate() {
            let label = &self.window[series];
            for window in 0..n {
                let w = u32::try_from(window).ok();
                let mut summary = WindowSummary {
                    series,
                    window,
                    cases: 0,
                    informative_cases: 0,
                    events: 0.0,
                    time: 0.0,
                };
                let mut k = 0;
                while k < self.person.len() {
                    let p = self.person[k];
                    let (mut inside, mut outside, mut events) = (false, false, 0.0);
                    while k < self.person.len() && self.person[k] == p {
                        if label[k] == w {
                            inside = true;
                            summary.events += self.events[k];
                            summary.time += self.end[k] - self.start[k];
                        } else {
                            outside = true;
                        }
                        events += self.events[k];
                        k += 1;
                    }
                    summary.cases += usize::from(inside);
                    summary.informative_cases += usize::from(inside && outside && events > 0.0);
                }
                out.push(summary);
            }
        }
        out
    }
}

fn check_offsets(o: &[usize], n: usize, len: usize) -> bool {
    o.len() == n + 1 && o[0] == 0 && o[n] == len && o.windows(2).all(|w| w[0] <= w[1])
}

fn check_windows(series: usize, windows: &[WindowSpec]) -> Result<()> {
    for (k, w) in windows.iter().enumerate() {
        if w.from.is_nan()
            || w.to.is_nan()
            || w.from >= w.to
            || w.from == f64::INFINITY
            || w.from == f64::NEG_INFINITY
        {
            return Err(Error::value(format!(
                "window {k} of exposure series {series} is [{}, {}), which is not a non-empty interval with a finite start",
                w.from, w.to
            )));
        }
        for (l, v) in windows.iter().enumerate().take(k) {
            if w.from < v.to && v.from < w.to {
                return Err(Error::order(format!(
                    "windows {l} and {k} of exposure series {series} overlap"
                )));
            }
        }
    }
    Ok(())
}

/// Whether `(month, day)` is a day of the calendar other than 29 February.
fn valid_season_start(s: SeasonStart) -> bool {
    const DAYS: [u32; 12] = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
    (1..=12).contains(&s.month) && s.day >= 1 && s.day <= DAYS[s.month as usize - 1]
}

fn check_calendar(cal: &Calendar<'_>, n: usize) -> Result<()> {
    check::same_length("origin", n, cal.origin.len())?;
    check::strictly_sorted_by("cuts", cal.cuts, Ord::cmp)?;
    if cal.season_starts.len() == 1 {
        return Err(Error::value("seasons need at least two season starts"));
    }
    if let Some(s) = cal.season_starts.iter().find(|&&s| !valid_season_start(s)) {
        return Err(Error::value(format!(
            "the season start {}-{} is not a day of every year",
            s.month, s.day
        )));
    }
    if cal
        .season_starts
        .windows(2)
        .any(|w| (w[0].month, w[0].day) >= (w[1].month, w[1].day))
    {
        return Err(Error::order(
            "the season starts must be in calendar order without repeats",
        ));
    }
    Ok(())
}

pub(crate) fn check_spec(spec: &PieceSpec<'_>) -> Result<usize> {
    let n = spec.start.len();
    check::same_length("end", n, spec.end.len())?;
    check::same_length("event_offsets", n + 1, spec.event_offsets.len())?;
    if u32::try_from(n).is_err() {
        return Err(too_many_people(n));
    }
    check::csr_offsets("event_offsets", spec.event_offsets, spec.events.len())?;
    for (s, series) in spec.exposures.iter().enumerate() {
        if !check_offsets(series.offsets, n, series.dates.len()) {
            return Err(Error::order(format!(
                "the offsets of exposure series {s} must have one more entry than people, start at 0, not decrease and end at the number of its dates"
            )));
        }
        if let Some(&t) = series.dates.iter().find(|t| !t.is_finite()) {
            return Err(Error::value(format!(
                "exposure series {s} has the date {t}, which is not finite"
            )));
        }
        check_windows(s, series.windows)?;
    }
    check::finite("start", spec.start)?;
    check::finite("end", spec.end)?;
    for i in 0..n {
        if !(spec.start[i].is_finite() && spec.end[i].is_finite() && spec.start[i] < spec.end[i]) {
            return Err(Error::value(format!(
                "person {i} has the observation period [{}, {}), which is not a finite, non-empty interval",
                spec.start[i], spec.end[i]
            )));
        }
    }
    check::finite("events", spec.events)?;
    check_ascending(spec.age_cuts, "age_cuts", true)?;
    if let Some(cal) = &spec.calendar {
        check_calendar(cal, n)?;
    }
    Ok(n)
}

/// The refusal of `n` people, more than a `u32` person code addresses.
fn too_many_people(n: usize) -> Error {
    InputError::TooLarge {
        what: "start",
        limit: u64::from(u32::MAX),
        found: n as u64,
    }
    .into()
}

/// The Unix day count of a day, as the time scale of the pieces holds it.
#[expect(clippy::cast_precision_loss, reason = "day counts are far below 2^53")]
fn day_count(day: Day) -> f64 {
    day.unix_days() as f64
}

/// The day count of a time on the calendar, rounded down.
#[expect(
    clippy::cast_possible_truncation,
    reason = "a finite day count far inside the i64 range"
)]
fn day_of(t: f64) -> i64 {
    t.floor() as i64
}

/// The season boundaries of person `i` on their own time scale, as `(time,
/// season)` in time order, from the last start on or before `start` to the
/// last start before `end`.
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "day counts are far below 2^53 and seasons are few"
)]
fn season_boundaries(cal: &Calendar<'_>, origin: f64, start: f64, end: f64) -> Vec<(f64, u32)> {
    let first_year = epistat_core::day::to_civil(day_of(origin + start)).0 - 1;
    let last_year = epistat_core::day::to_civil(day_of(origin + end)).0;
    let mut out = Vec::new();
    for year in first_year..=last_year {
        for (s, start_day) in cal.season_starts.iter().enumerate() {
            let day = epistat_core::day::from_civil(
                year,
                i64::from(start_day.month),
                i64::from(start_day.day),
            );
            out.push((day as f64 - origin, s as u32));
        }
    }
    out
}

/// One person's pieces appended to the output.
#[expect(
    clippy::cast_possible_truncation,
    reason = "window, age band, season and period counts are small"
)]
fn cut_person(spec: &PieceSpec<'_>, i: usize, out: &mut Pieces) -> Result<()> {
    let (start, end) = (spec.start[i], spec.end[i]);
    let events = &spec.events[spec.event_offsets[i]..spec.event_offsets[i + 1]];
    for &t in events {
        if !(t >= start && t < end) {
            return Err(Error::value(format!(
                "person {i} has an event at {t} outside the observation period [{start}, {end})"
            )));
        }
    }
    let dates: Vec<&[f64]> = spec
        .exposures
        .iter()
        .map(|s| &s.dates[s.offsets[i]..s.offsets[i + 1]])
        .collect();
    let mut cuts = vec![start, end];
    let mut push = |c: f64| {
        if c > start && c < end {
            cuts.push(c);
        }
    };
    for &c in spec.age_cuts {
        push(c);
    }
    for (series, dates) in spec.exposures.iter().zip(&dates) {
        for &d in *dates {
            for w in series.windows {
                push(d + w.from);
                push(d + w.to);
            }
        }
    }
    let mut seasons = Vec::new();
    let origin = spec.calendar.map_or(0.0, |cal| day_count(cal.origin[i]));
    if let Some(cal) = &spec.calendar {
        for &c in cal.cuts {
            push(day_count(c) - origin);
        }
        if !cal.season_starts.is_empty() {
            seasons = season_boundaries(cal, origin, start, end);
            for &(t, _) in &seasons {
                push(t);
            }
        }
    }
    cuts.sort_by(f64::total_cmp);
    cuts.dedup();
    let person = u32::try_from(i).map_err(|_| too_many_people(i))?;
    let first = out.person.len();
    let mut labels: Vec<Option<u32>> = vec![None; spec.exposures.len()];
    for pair in cuts.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        let band = spec.age_cuts.partition_point(|&c| c <= a) as u32;
        let period = spec.calendar.map_or(0, |cal| {
            cal.cuts.partition_point(|&c| day_count(c) - origin <= a)
        }) as u32;
        let season = seasons
            .iter()
            .rev()
            .find(|&&(t, _)| t <= a)
            .map_or(0, |&(_, s)| s);
        // In each series, the latest exposure date with a window that covers
        // the piece.
        for ((series, dates), label) in spec.exposures.iter().zip(&dates).zip(&mut labels) {
            let mut best: Option<(f64, u32)> = None;
            for &d in *dates {
                for (k, w) in series.windows.iter().enumerate() {
                    if d + w.from <= a && a < d + w.to && best.is_none_or(|(top, _)| d > top) {
                        best = Some((d, k as u32));
                    }
                }
            }
            *label = best.map(|(_, k)| k);
        }
        let count = events.iter().filter(|&&t| t >= a && t < b).count() as f64;
        let last = out.person.len();
        let same = last > first
            && out.age_band[last - 1] == band
            && out.season[last - 1] == season
            && out.calendar_period[last - 1] == period
            && out
                .window
                .iter()
                .zip(&labels)
                .all(|(w, l)| w[last - 1] == *l);
        if same {
            out.end[last - 1] = b;
            out.events[last - 1] += count;
        } else {
            out.person.push(person);
            out.start.push(a);
            out.end.push(b);
            out.events.push(count);
            out.age_band.push(band);
            out.season.push(season);
            out.calendar_period.push(period);
            for (w, l) in out.window.iter_mut().zip(&labels) {
                w.push(*l);
            }
        }
    }
    Ok(())
}

fn empty(spec: &PieceSpec<'_>) -> Pieces {
    let (n_seasons, n_periods) = spec.calendar.map_or((1, 1), |cal| {
        (cal.season_starts.len().max(1), cal.cuts.len() + 1)
    });
    Pieces {
        person: Vec::new(),
        start: Vec::new(),
        end: Vec::new(),
        events: Vec::new(),
        age_band: Vec::new(),
        window: vec![Vec::new(); spec.exposures.len()],
        season: Vec::new(),
        calendar_period: Vec::new(),
        n_age_bands: spec.age_cuts.len() + 1,
        n_windows: spec.exposures.iter().map(|s| s.windows.len()).collect(),
        n_seasons,
        n_calendar_periods: n_periods,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use epistat_kernels::math;

    #[test]
    fn two_pieces_one_event_each_is_a_logit_of_the_rate_ratio() {
        // Person 0 has pieces of length 2 and 1, with the event in the second
        // piece, exposed. beta = ln(odds) with offsets: p = e^b * 1 / (e^b * 1 + 2).
        let person = [0, 0];
        let length = [2.0, 1.0];
        let events = [0.0, 1.0];
        let x = Mat::from_fn(2, 1, |i, _| i as f64);
        let data = SccsData {
            id: &person,
            length: &length,
            events: &events,
        };
        let opts = Settings {
            max_iterations: 200,
            tolerance: 1e-10,
            alias_tolerance: math::pow(f64::EPSILON, 0.75),
            robust: false,
        };
        let f = fit(&data, x.as_ref(), &opts).unwrap();
        // The likelihood is p(b); its supremum is at p = 1, which is separation.
        assert!(!f.converged);
        assert_eq!(f.monotone_columns, vec![0]);
        assert!(f.coefficients[0].is_none());
    }

    #[test]
    fn pieces_are_cut_at_cuts_and_windows() {
        let spec = PieceSpec {
            start: &[0.0],
            end: &[100.0],
            event_offsets: &[0, 2],
            events: &[10.0, 30.0],
            exposures: &[ExposureSeries {
                offsets: &[0, 1],
                dates: &[20.0],
                windows: &[WindowSpec {
                    from: 0.0,
                    to: 10.0,
                }],
            }],
            age_cuts: &[50.0],
            calendar: None,
        };
        let pieces = build(&spec).unwrap();
        assert_eq!(pieces.start, vec![0.0, 20.0, 30.0, 50.0]);
        assert_eq!(pieces.end, vec![20.0, 30.0, 50.0, 100.0]);
        assert_eq!(pieces.events, vec![1.0, 0.0, 1.0, 0.0]);
        assert_eq!(pieces.window, vec![vec![None, Some(0), None, None]]);
        assert_eq!(pieces.age_band, vec![0, 0, 0, 1]);
    }

    #[test]
    fn seasons_and_calendar_periods_cut_on_the_calendar() {
        // Time is age in days from a birth on 2000-01-01, day 10_957. Seasons
        // start on 1 March and 1 September; a calendar cut on 2001-01-01.
        let day = |y, m, d| Day::civil(y, m, d).unwrap();
        let birth = day(2000, 1, 1);
        let after = |d: Day| (d - birth) as f64;
        let march = after(day(2000, 3, 1));
        let september = after(day(2000, 9, 1));
        let new_year = day(2001, 1, 1);
        let march_next = after(day(2001, 3, 1));
        let spec = PieceSpec {
            start: &[10.0],
            end: &[500.0],
            event_offsets: &[0, 1],
            events: &[100.0],
            calendar: Some(Calendar {
                origin: &[birth],
                cuts: &[new_year],
                season_starts: &[
                    SeasonStart { month: 3, day: 1 },
                    SeasonStart { month: 9, day: 1 },
                ],
            }),
            ..PieceSpec::default()
        };
        let p = build(&spec).unwrap();
        let year = after(new_year);
        assert_eq!(p.start, vec![10.0, march, september, year, march_next]);
        assert_eq!(p.end, vec![march, september, year, march_next, 500.0]);
        // January and February belong to the last season, the autumn one.
        assert_eq!(p.season, vec![1, 0, 1, 1, 0]);
        assert_eq!(p.calendar_period, vec![0, 0, 0, 1, 1]);
        assert_eq!(
            p.columns(),
            vec![Column::Season(1), Column::CalendarPeriod(1)]
        );
    }
}
