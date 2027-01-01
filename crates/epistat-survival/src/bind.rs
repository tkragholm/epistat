//! The roles of a survival specification read from a table: what every
//! specification's `fit` does before its engine runs.
//!
//! A specification names its columns; [`bind`] reads them through core's
//! role readers, so a role gets the same check and message as in every
//! crate, and [`Bound::data`] lends them to the engine as a [`SurvData`].
//! Columns are borrowed where the table holds them in the type the engine
//! reads: `f64` times, an `i32` status, `u32` codes. Under
//! [`Missing::DropRows`] the rows with a null in a column a role reads are
//! left out first, and counted in the fit's diagnostics.

use epistat_core::role::{Role, WeightColumn, Weights};
use epistat_core::{
    CaseWeights, CodeOrder, Coded, Col, Column, Diagnostics, FitError, FitPolicy, InputError,
    Missing, Table, TimeUnit, WeightKind,
};
use epistat_linalg::design::{Design, Intercept, Terms};

use crate::error::{Error, ORIGIN, Result};
use crate::surv::{Followup, IntervalCensored, Surv, SurvData};

/// The roles a specification reads, by the names it gives.
pub(crate) struct Roles<'s> {
    /// The outcome; required.
    pub surv: Option<&'s Surv<Followup>>,
    /// The one event code a method of one event models, the other codes
    /// censored; the status is then bound as 0 and 1.
    pub cause: Option<u32>,
    /// The case weights, with their kind.
    pub weights: Option<&'s Weights>,
    /// The offset.
    pub offset: Option<&'s str>,
    /// The baseline strata, or the groups of a curve.
    pub strata: Option<&'s str>,
    /// The name of the setter that sets [`strata`](Self::strata), which an
    /// error about the column names: `strata`, `groups` or
    /// `censoring_strata`.
    pub strata_role: &'static str,
    /// The clusters of a robust variance or a cluster bootstrap.
    pub cluster: Option<&'s str>,
    /// The name of the setter that sets [`cluster`](Self::cluster), which
    /// an error about the column names: `cluster` or `frailty`.
    pub cluster_role: &'static str,
    /// The person of each row.
    pub id: Option<&'s str>,
    /// The state at the start of each row.
    pub istate: Option<&'s str>,
    /// The order code roles number their labels in.
    pub order: CodeOrder,
    /// The covariates, built into a design.
    pub terms: Option<&'s Terms>,
    /// How the design holds the intercept: absorbed by a baseline hazard,
    /// unless the model has one of its own.
    pub intercept: Intercept,
}

impl Default for Roles<'_> {
    fn default() -> Self {
        Self {
            surv: None,
            cause: None,
            weights: None,
            offset: None,
            strata: None,
            strata_role: "strata",
            cluster: None,
            cluster_role: "cluster",
            id: None,
            istate: None,
            order: CodeOrder::default(),
            terms: None,
            intercept: Intercept::Absorbed,
        }
    }
}

impl<'s> Roles<'s> {
    /// The columns the roles read.
    pub(crate) fn columns(&self) -> Vec<&'s str> {
        let mut columns: Vec<&'s str> = self.surv.map_or_default(Surv::columns);
        columns.extend(
            [self.offset, self.strata, self.cluster, self.id, self.istate]
                .into_iter()
                .flatten(),
        );
        if let Some(weights) = self.weights {
            columns.push(weights.column());
        }
        if let Some(terms) = self.terms {
            columns.extend(terms.columns());
        }
        columns
    }
}

/// A table bound to a specification's roles.
pub(crate) struct Bound<'t> {
    stop: Col<'t, f64>,
    start: Option<Col<'t, f64>>,
    status: Col<'t, i32>,
    n_codes: u32,
    common: Common<'t>,
    unit: Option<TimeUnit>,
}

/// The roles other than the outcome, bound.
struct Common<'t> {
    weights: Option<Col<'t, f64>>,
    weight_kind: WeightKind,
    offset: Option<Col<'t, f64>>,
    strata: Option<Coded<'t>>,
    cluster: Option<Coded<'t>>,
    id: Option<Coded<'t>>,
    istate: Option<Col<'t, u32>>,
    design: Option<Design>,
}

impl<'t> Bound<'t> {
    /// The bound columns as the engine's view.
    ///
    /// # Errors
    ///
    /// The checks of [`SurvData`]'s builder: a status above the number of
    /// codes, an entry not below its exit, a state above the codes.
    pub(crate) fn data(&self) -> Result<SurvData<'_>> {
        let mut builder =
            SurvData::builder(self.stop.values(), self.status.values()).n_codes(self.n_codes);
        if let Some(start) = &self.start {
            builder = builder.entry(start.values());
        }
        let common = &self.common;
        if let Some(weights) = &common.weights {
            builder = builder.weights(CaseWeights::of_kind(weights.values(), common.weight_kind)?);
        }
        if let Some(offset) = &common.offset {
            builder = builder.offset(offset.values());
        }
        if let Some(strata) = &common.strata {
            builder = builder.strata(strata.codes().values());
        }
        if let Some(cluster) = &common.cluster {
            builder = builder.cluster(cluster.codes().values());
        }
        if let Some(id) = &common.id {
            builder = builder.id(id.codes().values());
        }
        if let Some(istate) = &common.istate {
            builder = builder.istate(istate.values());
        }
        builder.build()
    }

    /// The design of the terms, when the roles have terms.
    pub(crate) fn design(&self) -> Option<&Design> {
        self.common.design.as_ref()
    }

    /// The codes of the strata role, and their labels.
    pub(crate) fn strata(&self) -> Option<&Coded<'t>> {
        self.common.strata.as_ref()
    }

    /// The codes of the cluster role, and their labels.
    pub(crate) fn cluster(&self) -> Option<&Coded<'t>> {
        self.common.cluster.as_ref()
    }

    /// The codes of the id role, and their labels.
    pub(crate) fn id(&self) -> Option<&Coded<'t>> {
        self.common.id.as_ref()
    }

    /// The kind of the case weights: that of the weights role, frequency
    /// for resample counts alone, and prior without either.
    pub(crate) const fn weight_kind(&self) -> WeightKind {
        self.common.weight_kind
    }

    /// The unit of the outcome's times, when the outcome states one.
    pub(crate) const fn unit(&self) -> Option<TimeUnit> {
        self.unit
    }
}

/// The rows of a table that a fit reads under its specification's
/// [`Missing`]: every row under [`Missing::Error`], where the role that reads
/// a null refuses it, and under [`Missing::DropRows`] the rows with a value
/// in every column the roles read.
pub(crate) struct Kept<'t> {
    missing: Missing,
    selected: Option<Table<'t>>,
    rows: Option<Vec<usize>>,
    counts: Option<Vec<u32>>,
    dropped: usize,
}

impl<'t> Kept<'t> {
    /// The rows of `data` complete in `columns` under `missing`, with the
    /// resample counts `counts` of the rows kept.
    pub(crate) fn rows(
        data: &Table<'t>,
        columns: &[&str],
        missing: Missing,
        counts: Option<&[u32]>,
    ) -> Result<Self> {
        let mut kept = Self {
            missing,
            selected: None,
            rows: None,
            counts: None,
            dropped: 0,
        };
        if let Some(counts) = counts {
            crate::check::check_lengths(&[
                ("table", data.n_rows()),
                ("resample counts", counts.len()),
            ])?;
        }
        if missing == Missing::Error {
            return Ok(kept);
        }
        let rows = data.complete_rows(columns)?;
        kept.dropped = data.n_rows() - rows.len();
        if kept.dropped > 0 {
            // The kept rows are given back as `u32` rows of the whole table.
            crate::check::check_row_count(data.n_rows())?;
            kept.selected = Some(data.select_when_read(&rows)?);
            kept.counts = counts.map(|counts| rows.iter().map(|&row| counts[row]).collect());
            kept.rows = Some(rows);
        }
        Ok(kept)
    }

    /// The row of the whole table that row `i` of the kept table is.
    pub(crate) fn source_row(&self, i: usize) -> usize {
        self.rows.as_ref().map_or(i, |rows| rows[i])
    }

    /// `rows`, positions in the kept table, as rows of the whole table.
    pub(crate) fn to_source(&self, rows: &mut [u32]) {
        if let Some(kept) = &self.rows {
            for row in rows {
                *row = u32::try_from(kept[*row as usize]).unwrap_or(u32::MAX);
            }
        }
    }

    /// The number of rows left out.
    pub(crate) const fn dropped(&self) -> usize {
        self.dropped
    }

    /// The table to bind: `data`, or its kept rows when a row was left out.
    pub(crate) fn table<'k>(&'k self, data: &'k Table<'t>) -> &'k Table<'t> {
        self.selected.as_ref().unwrap_or(data)
    }

    /// The resample counts of the table to bind.
    pub(crate) fn counts<'k>(&'k self, counts: Option<&'k [u32]>) -> Option<&'k [u32]> {
        if self.selected.is_some() {
            self.counts.as_deref()
        } else {
            counts
        }
    }

    /// Records in `diagnostics`, under [`Missing::DropRows`], the rows left
    /// out and the acceptance.
    pub(crate) fn record(&self, diagnostics: &mut Diagnostics) {
        if self.missing == Missing::DropRows {
            let taken = core::mem::take(diagnostics);
            let accepted = taken.accepted().with_missing(Missing::DropRows);
            *diagnostics = taken
                .with_rows_dropped(self.dropped)
                .with_accepted(accepted);
        }
    }
}

/// The event column of `surv` read as the engine's `i32` status, with the
/// number of codes: borrowed from an `i32` column of codes from 0, read by
/// core's event role from any other kind. With `cause`, the status is 1
/// where it is that code and 0 elsewhere, one code, as R's
/// `Surv(time, status == cause)`; the recoded column is a copy, 4 bytes a
/// row.
fn status<'t>(
    table: &Table<'t>,
    surv: &Surv<Followup>,
    cause: Option<u32>,
) -> Result<(Col<'t, i32>, u32)> {
    let name = surv
        .get_event()
        .ok_or(InputError::RoleNotSet { role: "event" })?;
    let role = Role::new("event", name);
    let (status, largest) = match role.column(table)? {
        Column::I32(col) if col.values().iter().all(|&code| code >= 0) => {
            let largest = col.values().iter().copied().max().unwrap_or(0);
            (col.clone(), largest.unsigned_abs())
        }
        _ => {
            let events = role.event(table)?;
            let largest = events.causes();
            let values = events
                .status()
                .values()
                .iter()
                .map(|&code| {
                    i32::try_from(code).map_err(|_| InputError::Domain {
                        what: "event",
                        value: f64::from(code),
                        domain: "a cause of at most i32::MAX",
                        row: None,
                    })
                })
                .collect::<core::result::Result<Vec<i32>, InputError>>()?;
            (Col::from_vec(values), largest)
        }
    };
    let n_codes = match surv.get_causes() {
        Some(causes) if causes < largest => {
            return Err(Error::out_of_range(format!(
                "causes: the event column {name} has code {largest}, above the {causes} causes \
                 stated"
            )));
        }
        Some(causes) => causes,
        None => largest.max(1),
    };
    let Some(cause) = cause else {
        return Ok((status, n_codes));
    };
    if cause == 0 || cause > n_codes {
        return Err(Error::out_of_range(format!(
            "cause: {cause} is not an event code of {name}, whose codes are 1 to {n_codes}"
        )));
    }
    let code = i32::try_from(cause).map_err(|_| {
        Error::out_of_range(format!("cause: {cause} is above the largest status code"))
    })?;
    let recoded = status
        .values()
        .iter()
        .map(|&s| i32::from(s == code))
        .collect();
    Ok((Col::from_vec(recoded), 1))
}

/// A code role read from `table`.
fn code<'t>(
    table: &Table<'t>,
    role: &'static str,
    name: Option<&str>,
    order: CodeOrder,
) -> Result<Option<Coded<'t>>> {
    Ok(name
        .map(|name| Role::new(role, name).code(table, order))
        .transpose()?)
}

/// The roles of `roles` read from `table`, with `counts`, when given, as
/// frequency weights multiplying the case weights: a row counted 0 times
/// has weight 0 and does not enter a fit.
pub(crate) fn bind<'t>(
    roles: &Roles<'_>,
    table: &Table<'t>,
    counts: Option<&[u32]>,
) -> Result<Bound<'t>> {
    let surv = roles.surv.ok_or(InputError::RoleNotSet { role: "surv" })?;
    surv.check_kind()?;
    let time = surv
        .get_time()
        .ok_or(InputError::RoleNotSet { role: "time" })?;
    let stop = Role::new("time", time).numeric(table)?;
    let start = surv
        .get_entry()
        .map(|name| Role::new("entry", name).numeric(table))
        .transpose()?;
    let (status, n_codes) = status(table, surv, roles.cause)?;
    Ok(Bound {
        stop,
        start,
        status,
        n_codes,
        common: common(roles, table, counts)?,
        unit: surv.get_unit(),
    })
}

/// The roles of `roles` other than the outcome read from `table`.
fn common<'t>(roles: &Roles<'_>, table: &Table<'t>, counts: Option<&[u32]>) -> Result<Common<'t>> {
    if let Some(counts) = counts {
        crate::check::check_lengths(&[
            ("table", table.n_rows()),
            ("resample counts", counts.len()),
        ])?;
    }
    let read: Option<WeightColumn<'t>> = roles.weights.map(|w| w.read(table)).transpose()?;
    let weight_kind = match (&read, counts) {
        (Some(w), _) => w.kind(),
        (None, Some(_)) => WeightKind::Frequency,
        (None, None) => WeightKind::Prior,
    };
    let weights = match (read, counts) {
        (Some(w), Some(counts)) => Some(Col::from_vec(
            w.values()
                .iter()
                .zip(counts)
                .map(|(&w, &c)| w * f64::from(c))
                .collect(),
        )),
        (None, Some(counts)) => Some(Col::from_vec(
            counts.iter().map(|&c| f64::from(c)).collect(),
        )),
        (Some(w), None) => Some(w.into_col()),
        (None, None) => None,
    };
    let offset = roles
        .offset
        .map(|name| Role::new("offset", name).numeric(table))
        .transpose()?;
    let istate = roles
        .istate
        .map(|name| {
            Role::new("istate", name)
                .event(table)
                .map(epistat_core::Events::into_status)
        })
        .transpose()?;
    let design = roles
        .terms
        .map(|terms| Design::build(terms, table, roles.intercept))
        .transpose()?;
    Ok(Common {
        weights,
        weight_kind,
        offset,
        strata: code(table, roles.strata_role, roles.strata, roles.order)?,
        cluster: code(table, roles.cluster_role, roles.cluster, roles.order)?,
        id: code(table, "id", roles.id, roles.order)?,
        istate,
        design,
    })
}

/// A table bound to the roles of a specification with an interval-censored
/// outcome.
pub(crate) struct IntervalBound<'t> {
    lower: Vec<f64>,
    upper: Vec<f64>,
    common: Common<'t>,
}

impl<'t> IntervalBound<'t> {
    /// The bound columns as the engine's view.
    ///
    /// # Errors
    ///
    /// The checks of [`SurvData::interval_builder`]: an end that is NaN, a
    /// lower end above the upper, both ends infinite.
    pub(crate) fn data(&self) -> Result<SurvData<'_, IntervalCensored>> {
        let common = &self.common;
        let mut builder = SurvData::interval_builder(&self.lower, &self.upper);
        if let Some(weights) = &common.weights {
            builder = builder.weight(weights.values());
        }
        if let Some(offset) = &common.offset {
            builder = builder.offset(offset.values());
        }
        if let Some(strata) = &common.strata {
            builder = builder.stratum(strata.codes().values());
        }
        if let Some(cluster) = &common.cluster {
            builder = builder.cluster(cluster.codes().values());
        }
        if let Some(id) = &common.id {
            builder = builder.id(id.codes().values());
        }
        builder.build()
    }

    /// The design of the terms, when the roles have terms.
    pub(crate) fn design(&self) -> Option<&Design> {
        self.common.design.as_ref()
    }

    /// The kind of the case weights.
    pub(crate) const fn weight_kind(&self) -> WeightKind {
        self.common.weight_kind
    }

    /// The strata as coded, when the roles name a strata column.
    pub(crate) fn strata(&self) -> Option<&Coded<'t>> {
        self.common.strata.as_ref()
    }
}

/// The interval-censored outcome `surv` and the other roles of `roles` read
/// from `table`. A null lower end is minus infinity, a time left-censored at
/// the upper end, and a null upper end is infinity, a time right-censored at
/// the lower end, as `NA` in R's `Surv(type = "interval2")`; the two ends
/// are copied, 16 bytes a row.
pub(crate) fn bind_interval<'t>(
    surv: &Surv<IntervalCensored>,
    roles: &Roles<'_>,
    table: &Table<'t>,
    counts: Option<&[u32]>,
) -> Result<IntervalBound<'t>> {
    let end = |role: &'static str, name: Option<&str>, null: f64| -> Result<Vec<f64>> {
        let name = name.ok_or(InputError::RoleNotSet { role })?;
        let col = Role::new(role, name).keep_nulls().numeric(table)?;
        Ok((0..col.len())
            .map(|i| {
                if col.is_valid(i) {
                    col.values()[i]
                } else {
                    null
                }
            })
            .collect())
    };
    Ok(IntervalBound {
        lower: end("lower", surv.get_lower(), f64::NEG_INFINITY)?,
        upper: end("upper", surv.get_upper(), f64::INFINITY)?,
        common: common(roles, table, counts)?,
    })
}

/// `result` with `finish` applied to its fit, accepted or refused; a
/// failure of `finish` is the call's failure.
pub(crate) fn finish<F, G>(
    result: core::result::Result<F, FitError<F, Error>>,
    finish: impl FnOnce(F) -> Result<G>,
) -> core::result::Result<G, FitError<G, Error>> {
    match result {
        Ok(fit) => Ok(finish(fit)?),
        Err(FitError::Refused(refused)) => {
            let (fit, refusal) = refused.into_parts();
            Err(FitError::refused(finish(fit)?, refusal))
        }
        Err(FitError::Failed(error)) => Err(FitError::Failed(error)),
    }
}

/// `fit` with `policy`'s acceptances recorded in `diagnostics`, refused when
/// a concern its diagnostics hold is not accepted. The diagnostics may be
/// those of a fit inside `fit`, as the Cox fit inside a weighted estimate.
pub(crate) fn settle<F>(
    fit: F,
    diagnostics: impl FnOnce(&mut F) -> &mut Diagnostics,
    policy: FitPolicy,
) -> core::result::Result<F, FitError<F, Error>> {
    let mut fit = fit;
    let slot = diagnostics(&mut fit);
    let taken = core::mem::take(slot);
    let accepted = taken.accepted().with_policy(policy);
    *slot = taken.with_accepted(accepted);
    let recorded = slot.clone();
    FitError::check_with(fit, ORIGIN, &recorded)
}

/// Fits a specification with a follow-up outcome to `data`: the rows kept
/// under `missing`, the roles bound, the design built, `fit` run on them,
/// and the rows left out recorded in the diagnostics `diagnostics` gives.
pub(crate) fn fit_table<F>(
    roles: &Roles<'_>,
    missing: Missing,
    data: &Table<'_>,
    counts: Option<&[u32]>,
    fit: impl FnOnce(&Bound<'_>, &SurvData<'_>, &Design) -> core::result::Result<F, FitError<F, Error>>,
    diagnostics: impl FnOnce(&mut F) -> &mut Diagnostics,
) -> core::result::Result<F, FitError<F, Error>> {
    let kept = Kept::rows(data, &roles.columns(), missing, counts)?;
    let bound = bind(roles, kept.table(data), kept.counts(counts))?;
    let design = bound
        .design()
        .ok_or_else(|| Error::internal("the specification has terms"))?;
    let surv = bound.data()?;
    let result = fit(&bound, &surv, design);
    finish(result, |mut fitted| {
        kept.record(diagnostics(&mut fitted));
        Ok(fitted)
    })
}

/// One key per row of `table`, equal for two rows exactly when every column
/// of `columns` holds the same value in both, as R compares the covariates
/// of `survcondense`. A float column compares by value, with `0.0` and
/// `-0.0` one value; the other kinds through their codes. The keys are
/// numbered in order of first appearance.
pub(crate) fn row_keys(table: &Table<'_>, columns: &[&str]) -> Result<Vec<u64>> {
    let n = table.n_rows();
    let mut keys = vec![0_u64; n];
    for &name in columns {
        let codes: Vec<u32> = match table.column("terms", name)? {
            Column::F64(_) => {
                let values = Role::new("terms", name).numeric(table)?;
                let values: Vec<f64> = values
                    .values()
                    .iter()
                    .map(|&v| if v == 0.0 { 0.0 } else { v })
                    .collect();
                crate::fine_gray::codes_of(&values)
            }
            _ => Role::new("terms", name)
                .code(table, CodeOrder::FirstSeen)?
                .codes()
                .values()
                .to_vec(),
        };
        let mut seen: std::collections::BTreeMap<(u64, u32), u64> =
            std::collections::BTreeMap::new();
        for (key, code) in keys.iter_mut().zip(codes) {
            let next = seen.len() as u64;
            *key = *seen.entry((*key, code)).or_insert(next);
        }
    }
    Ok(keys)
}

/// The subjects of one table by label, to find the subject of a row of
/// another table: the base table of `tmerge`, the events of a
/// case-crossover.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Subjects {
    pub(crate) column: String,
    by_label: Vec<(String, u32)>,
}

impl Subjects {
    pub(crate) fn of(column: &str, coded: &Coded<'_>) -> Self {
        let mut by_label: Vec<(String, u32)> = (0..coded.n_codes())
            .map(|k| {
                let code = u32::try_from(k).unwrap_or(u32::MAX);
                let label = coded
                    .label(code)
                    .map_or_else(String::new, |l| l.to_string());
                (label, code)
            })
            .collect();
        by_label.sort();
        Self {
            column: column.to_owned(),
            by_label,
        }
    }

    /// The base code of the subject of each row of `coded`, `u32::MAX` for
    /// a subject the base table does not have.
    pub(crate) fn codes_in(&self, coded: &Coded<'_>) -> Vec<u32> {
        let own: Vec<u32> = (0..coded.n_codes())
            .map(|k| {
                let label = coded
                    .label(u32::try_from(k).unwrap_or(u32::MAX))
                    .map_or_else(String::new, |l| l.to_string());
                self.by_label
                    .binary_search_by(|(l, _)| l.as_str().cmp(label.as_str()))
                    .map_or(u32::MAX, |at| self.by_label[at].1)
            })
            .collect();
        coded
            .codes()
            .values()
            .iter()
            .map(|&c| own[c as usize])
            .collect()
    }
}

/// The date column `name` of `table` as days.
pub(crate) fn days(
    table: &Table<'_>,
    role: &'static str,
    name: &str,
) -> Result<Vec<epistat_core::Day>> {
    let col = Role::new(role, name).date(table)?;
    col.values()
        .iter()
        .enumerate()
        .map(|(row, &d)| {
            epistat_core::Day::from_unix_days(d).ok_or_else(|| {
                InputError::Domain {
                    what: role,
                    value: d as f64,
                    domain: "the days a Day holds",
                    row: Some(row),
                }
                .into()
            })
        })
        .collect()
}

/// The numeric columns `names` of `table` as a matrix, one column each.
pub(crate) fn matrix(
    table: &Table<'_>,
    role: &'static str,
    names: &[String],
) -> Result<epistat_linalg::Mat<f64>> {
    let columns = names
        .iter()
        .map(|name| Role::new(role, name).numeric(table))
        .collect::<core::result::Result<Vec<_>, InputError>>()?;
    Ok(epistat_linalg::Mat::from_fn(
        table.n_rows(),
        columns.len(),
        |i, j| columns[j].values()[i],
    ))
}

/// The times of `horizons` in the unit of the data, `unit`.
pub(crate) fn horizon_times(
    horizons: &[epistat_core::Horizon],
    unit: Option<TimeUnit>,
) -> Result<Vec<f64>> {
    horizons
        .iter()
        .map(|&h| crate::check::horizon_time(h, unit))
        .collect()
}

/// The largest whole number an `f64` holds exactly.
const EXACT: f64 = 9_007_199_254_740_992.0;

/// The column `name` of `table` as whole numbers, read by the role `role`:
/// an integer column, or a float column of whole numbers.
pub(crate) fn whole_numbers(table: &Table<'_>, role: &'static str, name: &str) -> Result<Vec<i64>> {
    let col = Role::new(role, name).numeric(table)?;
    col.values()
        .iter()
        .enumerate()
        .map(|(row, &v)| {
            if v.fract() == 0.0 && v.abs() <= EXACT {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "a whole number of at most 2^53 in size"
                )]
                Ok(v as i64)
            } else {
                Err(InputError::InColumn {
                    name: name.to_owned(),
                    error: Box::new(InputError::Domain {
                        what: role,
                        value: v,
                        domain: "whole numbers of at most 2^53 in size",
                        row: Some(row),
                    }),
                }
                .into())
            }
        })
        .collect()
}
