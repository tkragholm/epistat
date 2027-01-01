//! The specifications of the outcome models on propensity weights: the
//! outcome, its terms and its groups by column name, on the table the
//! propensity model was fitted to.

use core::fmt;

use epistat_core::curve::{CurveRow, Measure};
use std::collections::BTreeMap;

use epistat_core::role::Role;
use epistat_core::{
    CodeOrder, Coded, Curve, Diagnostics, FitError, FitPolicy, Fitted, Glance, Horizon, InputError,
    Label, Level, Missing, Table,
};
use epistat_glm::PropensityWeights;
use epistat_glm::response::ResponseModel;
use epistat_linalg::design::Terms;

use super::adjust::WeightAt;
use super::cox::EstimatedCox;
use super::estimated::{OutcomeCensoring, OutcomeWeights};
use super::ipcw::{CensoringModel as HazardModel, IpcwOptions};
use super::km::{KmOptions, WeightedKm};
use crate::aipw::CensoringModel;
use crate::bind::{self, Kept, Roles};
use crate::check::check_row_count;
use crate::cox::{Cox, CoxTies};
use crate::error::{Error, Result};
use crate::surv::Surv;
use crate::timefix::TimeFix;

/// The person of the propensity weights of each kept row: `None` when the
/// rows are the persons in order, otherwise the position of the row among
/// the rows the propensity model read.
fn persons(
    kept: &Kept<'_>,
    n_rows: usize,
    weights: &PropensityWeights,
) -> Result<Option<Vec<u32>>> {
    let n_persons = weights.weights().len();
    check_row_count(n_persons)?;
    let identity = kept.dropped() == 0 && weights.rows().is_none() && n_rows == n_persons;
    if identity {
        return Ok(None);
    }
    let source: Vec<usize> = (0..n_rows).map(|i| kept.source_row(i)).collect();
    let person_rows: Vec<usize> = weights
        .rows()
        .map_or_else(|| (0..n_persons).collect(), <[usize]>::to_vec);
    let mut by_row: Vec<(usize, u32)> = person_rows
        .iter()
        .enumerate()
        .map(|(p, &r)| (r, u32::try_from(p).unwrap_or(u32::MAX)))
        .collect();
    by_row.sort_unstable();
    source
        .iter()
        .enumerate()
        .map(|(i, r)| {
            by_row
                .binary_search_by_key(r, |&(row, _)| row)
                .map(|at| by_row[at].1)
                .map_err(|_| {
                    Error::from(InputError::Domain {
                        what: "data",
                        value: *r as f64,
                        domain: "rows the propensity model read",
                        row: Some(i),
                    })
                })
        })
        .collect::<Result<Vec<u32>>>()
        .map(Some)
}

epistat_core::spec! {
    /// A Cox model weighted by estimated propensity weights, with the
    /// variance that accounts for the estimation of the weights, R's
    /// `WeightIt::coxph_weightit(Surv(time, status) ~ terms, data, weightit)`.
    ///
    /// [`fit`](Self::fit) takes the table the propensity model was fitted
    /// to and its [`PropensityWeights`], and gives an [`EstimatedCox`],
    /// refused with the fit inside when it did not converge and the policy
    /// does not accept it. See the [module documentation](super).
    #[derive(Clone, Debug, PartialEq)]
    pub struct CoxphWeightit {
        required {
            /// The outcome: the exit time, the entry time and the status.
            surv / get_surv: Surv, r "formula";
            /// The covariates, built without an intercept.
            terms / get_terms: Terms as into, r "formula";
        }
        optional {
            /// How tied events enter the partial likelihood.
            ties / get_ties: CoxTies = CoxTies::Efron, r "ties";
            /// The rule that makes times equal when they differ by rounding
            /// error.
            timefix / get_timefix: TimeFix = TimeFix::default(), r _;
            /// What the fit accepts: non-convergence and a monotone
            /// likelihood.
            policy / get_policy: FitPolicy = FitPolicy::strict(), r _;
            /// What a null in a column a role reads does.
            missing / get_missing: Missing = Missing::Error, r _;
            /// The order in which the strata and clusters are numbered.
            code_order / get_code_order: CodeOrder = CodeOrder::Natural, r _;
        }
        maybe {
            /// The column of the strata of the baseline hazard.
            strata / get_strata: String as into, r "formula";
            /// The column of the clusters of the variance.
            cluster / get_cluster: String as into, r "cluster";
        }
    }
}

impl CoxphWeightit {
    /// The weighted Cox model of `data` on `weights`.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] with the fit when it did not converge and the
    /// policy does not accept it. [`FitError::Failed`] for a column that is
    /// missing, of the wrong kind or null, a row the propensity model did
    /// not read, and the errors of
    /// [`engine::weighting::cox::fit`](crate::engine::weighting::cox::fit).
    pub fn fit(
        &self,
        data: &Table<'_>,
        weights: &PropensityWeights,
    ) -> core::result::Result<EstimatedCox, FitError<EstimatedCox, Error>> {
        let roles = Roles {
            surv: Some(self.get_surv()),
            strata: self.get_strata().map(String::as_str),
            cluster: self.get_cluster().map(String::as_str),
            order: *self.get_code_order(),
            terms: Some(self.get_terms()),
            ..Roles::default()
        };
        let kept = Kept::rows(data, &roles.columns(), *self.get_missing(), None)?;
        let table = kept.table(data);
        let bound = bind::bind(&roles, table, None)?;
        let surv = bound.data()?;
        let design = bound
            .design()
            .ok_or_else(|| Error::internal("the specification has terms"))?;
        let subject = persons(&kept, table.n_rows(), weights)?;
        let cox = Cox::new(self.get_surv().clone())
            .ties(*self.get_ties())
            .timefix(*self.get_timefix())
            .policy(*self.get_policy());
        let result = super::cox::fit(
            &surv,
            design.x(),
            &cox,
            &OutcomeWeights::iptw(weights, subject.as_deref()),
        );
        bind::finish(result, |mut fit| {
            kept.record(&mut fit.fit.diagnostics);
            fit.fit.names = Some(design.names().to_vec());
            fit.fit.groups = Some(design.coding().groups());
            Ok(fit)
        })
    }
}

epistat_core::spec! {
    /// A Cox model of the complete cases weighted by the inverse of their
    /// probability of being complete, from a fitted [`ResponseModel`], with
    /// the variance that accounts for the estimation of that probability,
    /// for a covariate missing at random.
    ///
    /// [`fit`](Self::fit) takes the table of the persons, one row each in
    /// the order of the response model, and gives an [`EstimatedCox`],
    /// refused with the fit inside when it did not converge and the policy
    /// does not accept it. The rows of the persons the response model
    /// counts incomplete are not read, so their covariates may be null. See
    /// the [module documentation](super::response).
    #[derive(Clone, Debug, PartialEq)]
    pub struct CoxphResponse {
        required {
            /// The outcome: the exit time, the entry time and the status.
            surv / get_surv: Surv, r "formula";
            /// The covariates, built without an intercept.
            terms / get_terms: Terms as into, r "formula";
        }
        optional {
            /// How tied events enter the partial likelihood.
            ties / get_ties: CoxTies = CoxTies::Efron, r "ties";
            /// The rule that makes times equal when they differ by rounding
            /// error.
            timefix / get_timefix: TimeFix = TimeFix::default(), r _;
            /// What the fit accepts: non-convergence and a monotone
            /// likelihood.
            policy / get_policy: FitPolicy = FitPolicy::strict(), r _;
            /// What a null in a column a role reads does, in the rows of the
            /// complete persons.
            missing / get_missing: Missing = Missing::Error, r _;
            /// The order in which the strata are numbered.
            code_order / get_code_order: CodeOrder = CodeOrder::Natural, r _;
        }
        maybe {
            /// The column of the strata of the baseline hazard.
            strata / get_strata: String as into, r "formula";
        }
    }
}

impl CoxphResponse {
    /// The weighted Cox model of `data` on the weights of `response`.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] with the fit when it did not converge and the
    /// policy does not accept it. [`FitError::Failed`] for a table whose
    /// number of rows is not the number of persons of `response`, a column
    /// that is missing, of the wrong kind or null in the row of a complete
    /// person, and the errors of
    /// [`engine::weighting::response::cox_fit`](crate::engine::weighting::response::cox_fit).
    pub fn fit(
        &self,
        data: &Table<'_>,
        response: &ResponseModel,
    ) -> core::result::Result<EstimatedCox, FitError<EstimatedCox, Error>> {
        if data.n_rows() != response.len() {
            return Err(Error::mismatch(format!(
                "data: {} rows for the {} persons of the response model; give one row per \
                 person in its order",
                data.n_rows(),
                response.len()
            ))
            .into());
        }
        check_row_count(data.n_rows())?;
        let complete: Vec<usize> = (0..data.n_rows())
            .filter(|&i| response.complete()[i])
            .collect();
        let persons = data.select_when_read(&complete).map_err(Error::from)?;
        let roles = Roles {
            surv: Some(self.get_surv()),
            strata: self.get_strata().map(String::as_str),
            order: *self.get_code_order(),
            terms: Some(self.get_terms()),
            ..Roles::default()
        };
        let kept = Kept::rows(&persons, &roles.columns(), *self.get_missing(), None)?;
        let table = kept.table(&persons);
        let bound = bind::bind(&roles, table, None)?;
        let surv = bound.data()?;
        let design = bound
            .design()
            .ok_or_else(|| Error::internal("the specification has terms"))?;
        let subject: Vec<u32> = (0..table.n_rows())
            .map(|i| u32::try_from(complete[kept.source_row(i)]).unwrap_or(u32::MAX))
            .collect();
        let cox = Cox::new(self.get_surv().clone())
            .ties(*self.get_ties())
            .timefix(*self.get_timefix())
            .policy(*self.get_policy());
        let result = super::response::cox_fit(&surv, design.x(), response, Some(&subject), &cox);
        bind::finish(result, |mut fit| {
            kept.record(&mut fit.fit.diagnostics);
            fit.fit.names = Some(design.names().to_vec());
            fit.fit.groups = Some(design.coding().groups());
            Ok(fit)
        })
    }
}

epistat_core::spec! {
    /// Kaplan-Meier curves weighted by estimated propensity weights, with
    /// the variance that accounts for the estimation of the weights, R's
    /// `adjustedCurves::adjustedsurv(method = "iptw_km")`, and optionally
    /// by the inverse probability of remaining uncensored.
    ///
    /// [`fit`](Self::fit) takes the table the propensity model was fitted
    /// to, one row per person, and its [`PropensityWeights`].
    /// [`fit_periods`](Self::fit_periods) takes a table of several rows per
    /// person, such as one per person and month from their entry to their
    /// exit times, with the person in the [`id`](Self::id) column, and the
    /// table of the persons the propensity model was fitted to, which has
    /// the same column: each row gets the weight of its person. Both give an
    /// [`IptwKmFit`], one curve per group at the horizons.
    ///
    /// With a [`censoring_model`](Self::censoring_model) each row is also
    /// weighted by the inverse of the probability of remaining uncensored,
    /// from a Kaplan-Meier curve of censoring in each group or a Cox model
    /// of the censoring hazard stratified by group, fitted to the same rows,
    /// and the variance accounts for that model too. A row of one row per
    /// person takes the weight at its exit time, $1 / G(T^-)$; a row of
    /// split follow-up, under [`fit_periods`](Self::fit_periods), the
    /// weight at its entry time, $1 / G(\text{start})$, which it carries
    /// over its interval.
    #[derive(Clone, Debug, PartialEq)]
    pub struct IptwKm {
        required {
            /// The outcome: the exit time, the entry time and the status.
            surv / get_surv: Surv, r "event";
            /// The times of the curves.
            horizons / get_horizons: Vec<Horizon> as list, r "times";
        }
        optional {
            /// The rule that makes times equal when they differ by rounding
            /// error.
            timefix / get_timefix: TimeFix = TimeFix::default(), r _;
            /// The level of the limits.
            level / get_level: Level = Level::P95, r "conf_level";
            /// What a null in a column a role reads does.
            missing / get_missing: Missing = Missing::Error, r _;
            /// The order in which the groups are numbered.
            code_order / get_code_order: CodeOrder = CodeOrder::Natural, r _;
            /// The model of the censoring weights, none by default:
            /// [`CensoringModel::KaplanMeierByArm`] for a Kaplan-Meier curve
            /// of censoring in each group, [`CensoringModel::KaplanMeier`]
            /// for one curve without groups, and [`CensoringModel::Cox`] for
            /// a Cox model on the censoring terms, stratified by group.
            censoring_model / get_censoring_model: CensoringModel = CensoringModel::None, r _;
            /// What the Cox model of censoring accepts of its fit:
            /// non-convergence and a monotone likelihood are refused unless
            /// accepted here.
            nuisance_policy / get_nuisance_policy: FitPolicy = FitPolicy::strict(), r _;
        }
        maybe {
            /// The column of the groups, normally the treatment arm.
            group / get_group: String as into, r "variable";
            /// The event of interest when the status has several codes.
            cause / get_cause: u32, r _;
            /// The column of the person, in the table of
            /// [`fit_periods`](Self::fit_periods) and in the table of the
            /// persons; integers, whole numbers or text.
            id / get_id: String as into, r _;
            /// The covariates of a Cox model of censoring, which may change
            /// between the rows of a person.
            censoring_terms / get_censoring_terms: Terms as into, r _;
        }
    }
}

/// A person's id as a key that matches across tables: integers of any
/// kind by value, text by its bytes.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum IdKey {
    Number(i128),
    Text(String),
    Flag(bool),
}

impl IdKey {
    fn of(label: Label<'_>) -> Self {
        match label {
            Label::Integer(v) => Self::Number(i128::from(v)),
            Label::Unsigned(v) => Self::Number(i128::from(v)),
            Label::Text(v) => Self::Text(v.to_owned()),
            Label::Bool(v) => Self::Flag(v),
            _ => Self::Text(label.to_string()),
        }
    }
}

/// The key of each code of `coded`.
fn keys(coded: &Coded<'_>) -> Vec<IdKey> {
    (0..coded.n_codes())
        .filter_map(|code| u32::try_from(code).ok().and_then(|c| coded.label(c)))
        .map(IdKey::of)
        .collect()
}

/// The person of the propensity weights of each row of `table`, read from
/// the column `id` of `table` and of `persons`, the table the propensity
/// model was fitted to.
fn persons_by_id(
    table: &Table<'_>,
    persons: &Table<'_>,
    id: &str,
    weights: &PropensityWeights,
) -> Result<Vec<u32>> {
    let role = Role::new("id", id);
    let of_persons = role.code(persons, CodeOrder::Natural)?;
    let person_keys = keys(&of_persons);
    let n_persons = weights.weights().len();
    check_row_count(n_persons)?;
    let person_rows: Vec<usize> = weights
        .rows()
        .map_or_else(|| (0..n_persons).collect(), <[usize]>::to_vec);
    if person_rows.last().is_some_and(|&r| r >= persons.n_rows()) || persons.n_rows() < n_persons {
        return Err(Error::mismatch(format!(
            "persons: {} rows for the {n_persons} persons of the propensity weights; give the \
             table the propensity model was fitted to",
            persons.n_rows()
        )));
    }
    let codes = of_persons.codes().values();
    let mut person_of: BTreeMap<&IdKey, u32> = BTreeMap::new();
    for (p, &row) in person_rows.iter().enumerate() {
        let key = &person_keys[codes[row] as usize];
        let person = u32::try_from(p).unwrap_or(u32::MAX);
        if let Some(&first) = person_of.get(key) {
            return Err(Error::from(InputError::DuplicateOf {
                what: "id among the persons",
                row,
                first: person_rows[first as usize],
            }));
        }
        person_of.insert(key, person);
    }
    let of_rows = role.code(table, CodeOrder::Natural)?;
    let person_of_code: Vec<Option<u32>> = keys(&of_rows)
        .iter()
        .map(|key| person_of.get(key).copied())
        .collect();
    of_rows
        .codes()
        .values()
        .iter()
        .enumerate()
        .map(|(row, &code)| {
            person_of_code[code as usize].ok_or_else(|| {
                Error::from(InputError::Domain {
                    what: "id",
                    value: f64::from(code),
                    domain: "the ids of the persons the propensity model read",
                    row: Some(row),
                })
            })
        })
        .collect()
}

impl IptwKm {
    /// The weighted curves of `data` on `weights`.
    ///
    /// # Errors
    ///
    /// An input error for a column that is missing, of the wrong kind or
    /// null, a row the propensity model did not read, a horizon in a unit
    /// the outcome does not state; unsupported when `id` is set, which
    /// [`fit_periods`](Self::fit_periods) reads; a censoring model that
    /// does not fit the groups or lacks its terms; and the errors of
    /// [`engine::weighting::km::estimate`](crate::engine::weighting::km::estimate),
    /// a Cox model of censoring that did not converge among them.
    pub fn fit(&self, data: &Table<'_>, weights: &PropensityWeights) -> Result<IptwKmFit> {
        if self.get_id().is_some() {
            return Err(Error::unsupported(
                "id",
                "an id names several rows per person; call fit_periods with the table of the \
                 persons the propensity model was fitted to",
            ));
        }
        let roles = self.roles(None);
        let kept = Kept::rows(data, &roles.columns(), *self.get_missing(), None)?;
        let table = kept.table(data);
        let subject = persons(&kept, table.n_rows(), weights)?;
        self.estimate(
            &roles,
            &kept,
            data,
            subject.as_deref(),
            weights,
            WeightAt::Stop,
        )
    }

    /// The weighted curves of `data`, several rows per person with the
    /// person in the [`id`](Self::id) column, on `weights`, the propensity
    /// weights fitted to `persons`, which has the same column. Each row
    /// gets the weight of its person, matched by id.
    ///
    /// # Errors
    ///
    /// As [`fit`](Self::fit), and an input error when `id` is not set, an
    /// id is null, repeated among the persons the propensity model read or
    /// not among them.
    pub fn fit_periods(
        &self,
        data: &Table<'_>,
        persons: &Table<'_>,
        weights: &PropensityWeights,
    ) -> Result<IptwKmFit> {
        let id = self
            .get_id()
            .ok_or(Error::from(InputError::RoleNotSet { role: "id" }))?;
        let roles = self.roles(Some(id));
        let kept = Kept::rows(data, &roles.columns(), *self.get_missing(), None)?;
        let table = kept.table(data);
        let subject = persons_by_id(table, persons, id, weights)?;
        self.estimate(
            &roles,
            &kept,
            data,
            Some(&subject),
            weights,
            WeightAt::Start,
        )
    }

    /// The roles the curves read, with the person's column `id`.
    fn roles<'s>(&'s self, id: Option<&'s str>) -> Roles<'s> {
        Roles {
            surv: Some(self.get_surv()),
            strata: self.get_group().map(String::as_str),
            order: *self.get_code_order(),
            id,
            terms: match self.get_censoring_model() {
                CensoringModel::Cox => self.get_censoring_terms(),
                _ => None,
            },
            ..Roles::default()
        }
    }

    /// The curves of the kept rows of `data`, the row `i` of person
    /// `subject[i]` of `weights`, with the censoring weight of each row at
    /// `at`.
    fn estimate(
        &self,
        roles: &Roles<'_>,
        kept: &Kept<'_>,
        data: &Table<'_>,
        subject: Option<&[u32]>,
        weights: &PropensityWeights,
        at: WeightAt,
    ) -> Result<IptwKmFit> {
        let table = kept.table(data);
        let bound = bind::bind(roles, table, None)?;
        let surv = bound.data()?;
        let times = bind::horizon_times(self.get_horizons(), bound.unit())?;
        let model = match (self.get_censoring_model(), self.get_group()) {
            (CensoringModel::None, _) => None,
            (CensoringModel::KaplanMeier, None) | (CensoringModel::KaplanMeierByArm, Some(_)) => {
                Some(HazardModel::KaplanMeier)
            }
            (CensoringModel::KaplanMeier, Some(_)) => {
                return Err(Error::unsupported(
                    "censoring_model",
                    "the Kaplan-Meier curve of censoring is fitted in each group; use \
                     CensoringModel::KaplanMeierByArm, or no group",
                ));
            }
            (CensoringModel::KaplanMeierByArm, None) => {
                return Err(Error::options(
                    "censoring_model: KaplanMeierByArm needs the group column",
                ));
            }
            (CensoringModel::Cox, _) => Some(HazardModel::Cox {
                x: bound
                    .design()
                    .ok_or_else(|| {
                        Error::options("censoring_terms: a Cox model of censoring needs terms")
                    })?
                    .x(),
            }),
        };
        let options = IpcwOptions {
            timefix: *self.get_timefix(),
            policy: *self.get_nuisance_policy(),
            ..IpcwOptions::default()
        };
        let mut outcome_weights = OutcomeWeights::iptw(weights, subject);
        if let Some(model) = model {
            outcome_weights = outcome_weights.with_censoring(OutcomeCensoring::Hazard {
                model,
                options: &options,
                at,
            });
        }
        let km = super::km::estimate(
            &surv,
            &times,
            &KmOptions {
                timefix: *self.get_timefix(),
                cause: self.get_cause().copied(),
            },
            &outcome_weights,
        )?;
        let labels: Vec<String> = km
            .groups
            .iter()
            .map(|&g| {
                bound
                    .strata()
                    .and_then(|coded| coded.label(g).map(|l| l.to_string()))
                    .unwrap_or_else(|| "all".to_owned())
            })
            .collect();
        let level = *self.get_level();
        let z = epistat_stats::dist::normal::quantile(level.upper_probability());
        let mut curve = Curve::builder(Measure::Survival, level);
        if let Some(unit) = bound.unit() {
            curve.unit(unit);
        }
        for (label, &g) in labels.iter().zip(&km.groups) {
            let Some(&last) = km.times.last() else {
                continue;
            };
            let origin = 0.0_f64.min(km.times[0]);
            curve.series(label, "event-free", origin, last)?;
            if km.times[0] > origin {
                curve.row(
                    CurveRow::new(origin, 1.0)
                        .with_se(Some(0.0))
                        .with_interval(Some(1.0), Some(1.0)),
                )?;
            }
            for (t, &time) in km.times.iter().enumerate() {
                let Some(s) = km.survival(g, t) else {
                    continue;
                };
                let se = km.se(g, t);
                let (lower, upper) = se.map_or((None, None), |se| {
                    (Some((s - z * se).max(0.0)), Some((s + z * se).min(1.0)))
                });
                curve.row(
                    CurveRow::new(time, s)
                        .with_se(se)
                        .with_interval(lower, upper),
                )?;
            }
        }
        let mut diagnostics = Diagnostics::default();
        kept.record(&mut diagnostics);
        Ok(IptwKmFit {
            km,
            labels,
            curve: curve.build()?,
            n_rows: data.n_rows(),
            n_used: surv.n_used(),
            diagnostics,
        })
    }
}

/// Weighted Kaplan-Meier curves, made by [`IptwKm`].
#[derive(Clone, Debug, PartialEq)]
pub struct IptwKmFit {
    km: WeightedKm,
    labels: Vec<String>,
    curve: Curve,
    n_rows: usize,
    n_used: usize,
    diagnostics: Diagnostics,
}

impl IptwKmFit {
    /// The curves with both covariances, as the engine form gives them.
    #[must_use]
    pub const fn curves(&self) -> &WeightedKm {
        &self.km
    }

    /// The label of each group, in the order of the curves.
    #[must_use]
    pub fn labels(&self) -> &[String] {
        &self.labels
    }

    /// The curves as one [`Curve`], a series per group, with normal limits
    /// from the standard error that accounts for the weights.
    #[must_use]
    pub const fn curve(&self) -> &Curve {
        &self.curve
    }
}

impl AsRef<Curve> for IptwKmFit {
    fn as_ref(&self) -> &Curve {
        &self.curve
    }
}

impl Fitted for IptwKmFit {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        Glance::new(self.n_rows, self.n_used)
    }

    fn to_table(&self) -> Table<'static> {
        self.curve.to_table()
    }
}

impl fmt::Display for IptwKmFit {
    /// Each group's curve at the last horizon.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Weighted Kaplan-Meier curves")?;
        let last = self.km.times.len().saturating_sub(1);
        for (label, &g) in self.labels.iter().zip(&self.km.groups) {
            if let Some(s) = self.km.survival(g, last) {
                write!(f, "\n  {label}: {s:.4} at {}", self.km.times[last])?;
            }
        }
        if !self.diagnostics.is_clean() {
            write!(f, "\n{}", self.diagnostics)?;
        }
        Ok(())
    }
}
