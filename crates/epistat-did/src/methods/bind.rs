//! The columns of a table that the specifications read by role, sorted into
//! the rows of the views their estimators take.
//!
//! A panel of staggered adoption is read by [`BoundPanel`] into a
//! [`StaggeredPanel`]; a panel of a treatment that switches by
//! [`BoundSwitching`] into a [`SwitchingPanel`]; a sample of two periods by
//! [`BoundTwoPeriods`] into one row per unit (a panel) or per row (repeated
//! cross-sections).

use epistat_core::{
    CaseWeights, CodeOrder, Column, Diagnostics, FitError, InputError, Labels, Missing, Panel,
    Role, Table, WeightKind, Weights,
};
use epistat_linalg::Mat;
use epistat_linalg::design::{Design, Intercept, Terms};

use crate::error::Error;
use crate::methods::dcdh::SwitchingPanel;
use crate::methods::staggered::StaggeredPanel;

/// The largest integer an `f64` holds exactly, $2^{53}$.
const EXACT: f64 = 9_007_199_254_740_992.0;

/// The column a required role names, or [`InputError::RoleNotSet`].
pub(crate) fn required<'s>(
    name: Option<&'s String>,
    role: &'static str,
) -> Result<&'s str, InputError> {
    name.map(String::as_str)
        .ok_or(InputError::RoleNotSet { role })
}

/// The rows of an integer role: integer columns as they are, whole `f64`
/// values of at most $2^{53}$ in size, and dates as days since 1970-01-01.
pub(crate) fn integers(role: &Role<'_>, table: &Table<'_>) -> Result<Vec<Option<i64>>, InputError> {
    match role.column(table)? {
        Column::I64(col) => Ok(col.iter().collect()),
        Column::I32(col) => Ok(col.iter().map(|v| v.map(i64::from)).collect()),
        Column::U32(col) => Ok(col.iter().map(|v| v.map(i64::from)).collect()),
        Column::Date(col) => Ok(col.unix_days().iter().collect()),
        Column::F64(col) => col
            .iter()
            .enumerate()
            .map(|(row, value)| match value {
                None => Ok(None),
                Some(v) if v.fract() == 0.0 && v.abs() <= EXACT => {
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "a whole number of at most 2^53 in size"
                    )]
                    let whole = v as i64;
                    Ok(Some(whole))
                }
                Some(v) => Err(InputError::InColumn {
                    name: role.column_name().to_owned(),
                    error: Box::new(InputError::Domain {
                        what: role.role(),
                        value: v,
                        domain: "whole numbers of at most 2^53 in size",
                        row: Some(row),
                    }),
                }),
            })
            .collect(),
        other => Err(InputError::ColumnKind {
            role: role.role(),
            name: role.column_name().to_owned(),
            found: other.kind(),
            expected: "integers, whole f64 or dates",
        }),
    }
}

/// The column of a weights role, after checking that the weights are of
/// the kind `accepted` that the estimator `method` takes.
pub(crate) fn weights_column<'s>(
    weights: Option<&'s Weights>,
    accepted: WeightKind,
    method: &'static str,
) -> Result<Option<&'s str>, Error> {
    let Some(weights) = weights else {
        return Ok(None);
    };
    if weights.kind() != accepted {
        return Err(Error::WeightKind {
            method,
            accepted,
            found: weights.kind(),
        });
    }
    Ok(Some(weights.column()))
}

/// A fit whose diagnostics the table door completes after the fit, with
/// the rows its [`Missing`] left out.
pub(crate) trait Recorded {
    /// The fit's diagnostics, to complete.
    fn diagnostics_mut(&mut self) -> &mut Diagnostics;
}

/// Implements [`Recorded`] for fits with a `diagnostics` field.
macro_rules! recorded {
    ($($fit:ty),* $(,)?) => {
        $(
            impl Recorded for $fit {
                fn diagnostics_mut(&mut self) -> &mut Diagnostics {
                    &mut self.diagnostics
                }
            }
        )*
    };
}

recorded!(
    crate::methods::att_gt::AttGtFit,
    crate::methods::bacon::BaconDecomposition,
    crate::methods::continuous::ContDidFit,
    crate::methods::dcdh::DcdhFit,
    crate::methods::did_cc::DidCcFit,
    crate::methods::etwfe::EtwfeFit,
    crate::methods::imputation::ImputationFit,
    crate::methods::missing_did::MissingDidFit,
    crate::methods::sunab::SunabFit,
    crate::methods::synthdid::SynthDidFit,
    crate::methods::synthdid::StaggeredSynthDidFit,
    crate::methods::triple_did::TripleDidFit,
    crate::methods::twfe::TwfeFit,
    crate::methods::two_period::TwoPeriodFit,
    crate::methods::two_period::TwoByTwoFit,
    crate::methods::two_stage::TwoStageFit,
);

/// The rows a specification's [`Missing`] left out of a table, to record
/// in the fit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Dropped {
    missing: Missing,
    rows: usize,
}

impl Dropped {
    /// Nothing left out, under [`Missing::Error`].
    pub(crate) const NONE: Self = Self {
        missing: Missing::Error,
        rows: 0,
    };

    /// The result with, under [`Missing::DropRows`], the rows left out and
    /// the acceptance recorded in the fit's diagnostics, whether the fit was
    /// returned or refused.
    pub(crate) fn record<F: Recorded>(
        self,
        result: Result<F, FitError<F, Error>>,
    ) -> Result<F, FitError<F, Error>> {
        if self.missing != Missing::DropRows {
            return result;
        }
        let note = |mut fit: F| {
            let diagnostics = fit.diagnostics_mut();
            let taken = core::mem::take(diagnostics);
            let accepted = taken.accepted().with_missing(Missing::DropRows);
            *diagnostics = taken.with_rows_dropped(self.rows).with_accepted(accepted);
            fit
        };
        match result {
            Ok(fit) => Ok(note(fit)),
            Err(error) => Err(error.map_fit(note)),
        }
    }
}

/// The rows of a table that a fit reads under its specification's
/// [`Missing`]: every row under [`Missing::Error`], where the role that
/// reads a null refuses it, and under [`Missing::DropRows`] the rows with a
/// value in every column the roles read and give nulls no meaning.
pub(crate) struct Kept<'t> {
    /// The table of the kept rows, when a row was left out.
    selected: Option<Table<'t>>,
    /// The resample counts of the kept rows, when a row was left out.
    counts: Option<Vec<u32>>,
    dropped: Dropped,
}

impl<'t> Kept<'t> {
    /// The rows of `data` complete in `columns` under `missing`, with the
    /// resample counts `counts` of the rows kept.
    /// With `unit`, the column of the unit of a two-period panel, every row
    /// of a unit with an incomplete row is left out, so that the units kept
    /// are observed in both periods.
    pub(crate) fn rows(
        data: &Table<'t>,
        columns: &[&str],
        missing: Missing,
        counts: Option<&[u32]>,
        unit: Option<&str>,
    ) -> Result<Self, Error> {
        let mut kept = Self {
            selected: None,
            counts: None,
            dropped: Dropped { missing, rows: 0 },
        };
        if missing == Missing::Error {
            return Ok(kept);
        }
        if let Some(counts) = counts {
            epistat_core::check::same_length("resample counts", data.n_rows(), counts.len())?;
        }
        let mut rows = data.complete_rows(columns)?;
        if let Some(id) = unit {
            rows = whole_units(data, id, &rows)?;
        }
        kept.dropped.rows = data.n_rows() - rows.len();
        if kept.dropped.rows > 0 {
            kept.selected = Some(data.select_when_read(&rows)?);
            kept.counts = counts.map(|counts| rows.iter().map(|&row| counts[row]).collect());
        }
        Ok(kept)
    }

    /// The table to bind: `data`, or its kept rows when a row was left out.
    pub(crate) fn table<'k>(&'k self, data: &'k Table<'t>) -> &'k Table<'t> {
        self.selected.as_ref().unwrap_or(data)
    }

    /// The resample counts of the table to bind.
    pub(crate) fn counts<'k>(&'k self, counts: &'k [u32]) -> &'k [u32] {
        self.counts.as_deref().unwrap_or(counts)
    }

    /// The rows left out.
    pub(crate) const fn dropped(&self) -> Dropped {
        self.dropped
    }
}

/// The rows of `complete` whose unit, in the column `id`, has no row
/// outside `complete`.
fn whole_units(data: &Table<'_>, id: &str, complete: &[usize]) -> Result<Vec<usize>, Error> {
    let mut is_complete = vec![false; data.n_rows()];
    for &row in complete {
        is_complete[row] = true;
    }
    let with_id = data.complete_rows(&[id])?;
    let units = Role::new("id", id).code(&data.select_when_read(&with_id)?, CodeOrder::Natural)?;
    let codes = units.codes().values();
    let mut whole = vec![true; units.n_codes()];
    for (&row, &code) in with_id.iter().zip(codes) {
        if !is_complete[row] {
            whole[code as usize] = false;
        }
    }
    Ok(with_id
        .iter()
        .zip(codes)
        .filter(|&(&row, &code)| whole[code as usize] && is_complete[row])
        .map(|(&row, _)| row)
        .collect())
}

/// The names in `columns` that are set, with the columns of `terms`.
fn role_columns<'s>(columns: &[Option<&'s str>], terms: &[Option<&'s Terms>]) -> Vec<&'s str> {
    let mut names: Vec<&str> = columns.iter().copied().flatten().collect();
    for terms in terms.iter().copied().flatten() {
        names.extend(terms.columns());
    }
    names
}

/// The unit codes of the rows `order` of a resample with counts `counts`,
/// each copy of a unit coded apart. Every row of a unit must have the
/// unit's count.
fn copies_of_units(unit: &[u32], counts: &[u32], order: &[u32]) -> Result<Vec<u32>, Error> {
    // Every row of a unit has the unit's count, so its copies are
    // numbered alike on every row.
    let n_units = unit.iter().copied().max().map_or(0, |u| u64::from(u) + 1);
    let mut count_of: Vec<Option<u32>> = vec![None; usize::try_from(n_units).unwrap_or(0)];
    for (&u, &count) in unit.iter().zip(counts) {
        match count_of[u as usize] {
            None => count_of[u as usize] = Some(count),
            Some(seen) if seen == count => {}
            Some(_) => {
                return Err(InputError::NotConstant {
                    what: "resample counts",
                    unit: u,
                }
                .into());
            }
        }
    }
    let mut copy = vec![0_u64; order.len()];
    let mut previous: Option<u32> = None;
    let mut k = 0_u64;
    for (slot, &row) in copy.iter_mut().zip(order) {
        if previous == Some(row) {
            k += 1;
        } else {
            k = 0;
            previous = Some(row);
        }
        *slot = k;
    }
    let coded = order
        .iter()
        .zip(&copy)
        .map(|(&row, &k)| {
            let code = u64::from(unit[row as usize]) + k * n_units;
            u32::try_from(code).map_err(|_| InputError::TooLarge {
                what: "resampled units",
                limit: u64::from(u32::MAX),
                found: code,
            })
        })
        .collect::<Result<Vec<u32>, InputError>>()?;
    Ok(coded)
}

/// The values of a role whose nulls were refused.
pub(crate) fn present<T: Copy + Default>(rows: Vec<Option<T>>) -> Vec<T> {
    rows.into_iter().map(Option::unwrap_or_default).collect()
}

/// The values of a numeric role, nulls refused.
pub(crate) fn numeric(
    role: &'static str,
    name: &str,
    table: &Table<'_>,
) -> Result<Vec<f64>, InputError> {
    Ok(Role::new(role, name).numeric(table)?.values().to_vec())
}

/// The values of a binary role, nulls refused.
pub(crate) fn binary(
    role: &'static str,
    name: &str,
    table: &Table<'_>,
) -> Result<Vec<bool>, InputError> {
    let col = Role::new(role, name).binary(table)?;
    Ok(col.iter().map(Option::unwrap_or_default).collect())
}

/// The codes of a code role, nulls refused, with their labels.
pub(crate) fn codes(
    role: &'static str,
    name: &str,
    table: &Table<'_>,
    order: CodeOrder,
) -> Result<(Vec<u32>, Labels), InputError> {
    let (codes, labels) = Role::new(role, name).code(table, order)?.into_parts();
    Ok((codes.values().to_vec(), labels))
}

/// A design matrix with its column names.
pub(crate) type NamedDesign = (Mat<f64>, Vec<String>);

/// The design of covariates without an intercept, with its column names.
pub(crate) fn covariates(
    terms: Option<&Terms>,
    table: &Table<'_>,
) -> Result<Option<NamedDesign>, Error> {
    let Some(terms) = terms else {
        return Ok(None);
    };
    let design = Design::build(terms, table, Intercept::Absorbed)?;
    let names = design.names().to_vec();
    Ok(Some((design.into_parts().0, names)))
}

/// The rows of `x` in the order `order`.
fn take_rows(x: &Mat<f64>, order: &[u32]) -> Mat<f64> {
    Mat::from_fn(order.len(), x.ncols(), |i, j| x[(order[i] as usize, j)])
}

/// `column` with row `k` taken from row `order[k]`.
fn take<T: Clone>(column: &[T], order: &[u32]) -> Vec<T> {
    order
        .iter()
        .map(|&row| column[row as usize].clone())
        .collect()
}

/// The resample counts as a list of rows, each row `counts[i]` times, after
/// checking their length.
fn repeated_rows(counts: &[u32], n: usize) -> Result<Vec<u32>, InputError> {
    epistat_core::check::same_length("resample counts", n, counts.len())?;
    let total: u64 = counts.iter().map(|&c| u64::from(c)).sum();
    let total = usize::try_from(total).map_err(|_| InputError::TooLarge {
        what: "resampled rows",
        limit: u64::from(u32::MAX),
        found: total,
    })?;
    epistat_core::check::fits_u32("resampled rows", total)?;
    let mut rows = Vec::with_capacity(total);
    for (row, &count) in counts.iter().enumerate() {
        let row = u32::try_from(row).map_err(|_| InputError::TooLarge {
            what: "rows",
            limit: u64::from(u32::MAX),
            found: n as u64,
        })?;
        rows.extend(std::iter::repeat_n(row, count as usize));
    }
    Ok(rows)
}

/// The names of the columns a staggered panel reads, from a specification.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PanelRoles<'s> {
    /// The estimator, for messages.
    pub method: &'static str,
    /// `None` for repeated cross-sections.
    pub id: Option<&'s String>,
    pub period: Option<&'s String>,
    pub first_treated: Option<&'s String>,
    pub outcome: Option<&'s String>,
    pub covariates: Option<&'s Terms>,
    pub weights: Option<&'s Weights>,
    pub cluster: Option<&'s String>,
    pub cluster_order: CodeOrder,
    pub comparison_cohort: Option<&'s String>,
    /// The kind of weights the estimator takes, which the panel records.
    pub weight_kind: WeightKind,
    /// What a null in a role's column does.
    pub missing: Missing,
}

impl PanelRoles<'_> {
    /// The columns whose nulls [`Missing::DropRows`] leaves out: every role
    /// but the first treated period and the comparison cohort, whose nulls
    /// mean never treated, and `extra`.
    fn null_free<'a>(&'a self, extra: &[&'a str]) -> Vec<&'a str> {
        let mut columns = role_columns(
            &[
                self.id.map(String::as_str),
                self.period.map(String::as_str),
                self.outcome.map(String::as_str),
                self.weights.map(Weights::column),
                self.cluster.map(String::as_str),
            ],
            &[self.covariates],
        );
        columns.extend_from_slice(extra);
        columns
    }
}

/// The role and the names of further numeric columns read with a panel.
pub(crate) type Extra<'n> = (&'static str, &'n [&'n str]);

/// No further columns.
pub(crate) const NO_EXTRA: Extra<'static> = ("", &[]);

/// The columns of a staggered panel's roles, owned, in panel order: by unit
/// and then period, or in table order for repeated cross-sections.
#[derive(Clone, Debug)]
pub(crate) struct BoundPanel {
    unit: Option<Vec<u32>>,
    /// The label of each unit code; `None` after resampling, whose copies
    /// of a unit have codes of their own.
    pub unit_labels: Option<Labels>,
    period: Vec<i64>,
    first_treated: Vec<Option<i64>>,
    outcome: Vec<f64>,
    weights: Option<Vec<f64>>,
    weight_kind: WeightKind,
    covariates: Option<Mat<f64>>,
    covariate_names: Option<Vec<String>>,
    clusters: Option<Vec<u32>>,
    comparison_cohort: Option<Vec<Option<i64>>>,
    /// Further numeric columns read by name.
    pub extra: Vec<Vec<f64>>,
    /// The table row of each row, in panel order, numbering the rows that
    /// the specification's [`Missing`] kept.
    pub rows: Vec<u32>,
    /// The rows the specification's [`Missing`] left out.
    pub dropped: Dropped,
}

impl BoundPanel {
    /// The columns of `roles` in `table`, sorted by unit and period when
    /// there is a unit.
    pub(crate) fn read(
        roles: &PanelRoles<'_>,
        table: &Table<'_>,
        extra: Extra<'_>,
    ) -> Result<Self, Error> {
        let kept = Kept::rows(table, &roles.null_free(extra.1), roles.missing, None, None)?;
        let mut bound = Self::read_rows(roles, kept.table(table), extra)?;
        bound.dropped = kept.dropped();
        bound.sorted()
    }

    /// The same columns with row `i` counted `counts[i]` times. On a panel
    /// the counts must be constant within a unit, and each copy of a unit
    /// is a unit of its own.
    pub(crate) fn read_resampled(
        roles: &PanelRoles<'_>,
        table: &Table<'_>,
        extra: Extra<'_>,
        counts: &[u32],
    ) -> Result<Self, Error> {
        let kept = Kept::rows(
            table,
            &roles.null_free(extra.1),
            roles.missing,
            Some(counts),
            None,
        )?;
        let mut bound = Self::read_rows(roles, kept.table(table), extra)?;
        bound.dropped = kept.dropped();
        bound.resampled(kept.counts(counts))?.sorted()
    }

    /// The columns of `roles` in table order.
    fn read_rows(
        roles: &PanelRoles<'_>,
        table: &Table<'_>,
        extra: Extra<'_>,
    ) -> Result<Self, Error> {
        let period_role = Role::new("period", required(roles.period, "period")?);
        let period = present(integers(&period_role, table)?);
        let first_role = Role::new(
            "first_treated",
            required(roles.first_treated, "first_treated")?,
        )
        .keep_nulls();
        let first_treated = integers(&first_role, table)?;
        let outcome = numeric("outcome", required(roles.outcome, "outcome")?, table)?;
        let weights = weights_column(roles.weights, roles.weight_kind, roles.method)?
            .map(|name| numeric("weights", name, table))
            .transpose()?;
        let (covariates, covariate_names) = covariates(roles.covariates, table)?.unzip();
        let clusters = roles
            .cluster
            .map(|name| codes("cluster", name, table, roles.cluster_order))
            .transpose()?
            .map(|(codes, _)| codes);
        let comparison_cohort = roles
            .comparison_cohort
            .map(|name| integers(&Role::new("comparison_cohort", name).keep_nulls(), table))
            .transpose()?;
        let (unit, unit_labels) = roles
            .id
            .map(|name| codes("id", name, table, CodeOrder::Natural))
            .transpose()?
            .unzip();
        let extra = extra
            .1
            .iter()
            .map(|name| numeric(extra.0, name, table))
            .collect::<Result<Vec<_>, _>>()?;
        let n = period.len();
        epistat_core::check::fits_u32("rows", n)?;
        let rows = (0..n)
            .map(|row| u32::try_from(row).unwrap_or(u32::MAX))
            .collect();
        Ok(Self {
            unit,
            unit_labels,
            period,
            first_treated,
            outcome,
            weights,
            weight_kind: roles.weight_kind,
            covariates,
            covariate_names,
            clusters,
            comparison_cohort,
            extra,
            rows,
            dropped: Dropped::NONE,
        })
    }

    /// The rows repeated by `counts`, copies of a unit coded apart.
    fn resampled(self, counts: &[u32]) -> Result<Self, Error> {
        let order = repeated_rows(counts, self.period.len())?;
        let unit = self
            .unit
            .as_deref()
            .map(|unit| copies_of_units(unit, counts, &order))
            .transpose()?;
        Ok(Self {
            unit,
            unit_labels: None,
            period: take(&self.period, &order),
            first_treated: take(&self.first_treated, &order),
            outcome: take(&self.outcome, &order),
            weights: self.weights.as_deref().map(|w| take(w, &order)),
            weight_kind: self.weight_kind,
            covariates: self.covariates.as_ref().map(|x| take_rows(x, &order)),
            covariate_names: self.covariate_names,
            clusters: self.clusters.as_deref().map(|c| take(c, &order)),
            comparison_cohort: self.comparison_cohort.as_deref().map(|c| take(c, &order)),
            extra: self.extra.iter().map(|c| take(c, &order)).collect(),
            rows: take(&self.rows, &order),
            dropped: self.dropped,
        })
    }

    /// The columns sorted by unit and period, when there is a unit.
    fn sorted(self) -> Result<Self, Error> {
        let Some(unit) = self.unit.as_deref() else {
            return Ok(self);
        };
        let order = Panel::sort_order(unit, &self.period)?;
        let order = order.as_slice();
        Ok(Self {
            unit: Some(take(unit, order)),
            unit_labels: self.unit_labels,
            period: take(&self.period, order),
            first_treated: take(&self.first_treated, order),
            outcome: take(&self.outcome, order),
            weights: self.weights.as_deref().map(|w| take(w, order)),
            weight_kind: self.weight_kind,
            covariates: self.covariates.as_ref().map(|x| take_rows(x, order)),
            covariate_names: self.covariate_names,
            clusters: self.clusters.as_deref().map(|c| take(c, order)),
            comparison_cohort: self.comparison_cohort.as_deref().map(|c| take(c, order)),
            extra: self.extra.iter().map(|c| take(c, order)).collect(),
            rows: take(&self.rows, order),
            dropped: self.dropped,
        })
    }

    /// The panel view of the columns.
    pub(crate) fn view(&self) -> Result<StaggeredPanel<'_>, Error> {
        let mut builder = match &self.unit {
            Some(unit) => StaggeredPanel::builder(
                unit,
                &self.period,
                self.first_treated.as_slice(),
                &self.outcome,
            ),
            None => StaggeredPanel::cross_sections(
                &self.period,
                self.first_treated.as_slice(),
                &self.outcome,
            ),
        };
        if let Some(weights) = &self.weights {
            builder = builder.weights(CaseWeights::of_kind(weights, self.weight_kind)?);
        }
        if let Some(covariates) = &self.covariates {
            builder = builder.covariates(covariates.as_ref());
        }
        if let Some(names) = &self.covariate_names {
            builder = builder.names(names);
        }
        if let Some(clusters) = &self.clusters {
            builder = builder.cluster(clusters);
        }
        if let Some(cohort) = &self.comparison_cohort {
            builder = builder.comparison_cohort(cohort.as_slice());
        }
        builder.build()
    }
}

/// What identifies the two arms or the treatment of a two-period sample.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Arms<'s> {
    /// A binary treatment.
    Treated(&'s str),
    /// The treated group and the partition of a triple difference.
    Triple {
        treated: &'s str,
        partition: &'s str,
    },
    /// A numeric dose.
    Dose(&'s str),
}

/// The names of the columns a two-period sample reads, from a
/// specification.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TwoPeriodRoles<'s> {
    /// The estimator, for messages.
    pub method: &'static str,
    /// `None` for repeated cross-sections.
    pub id: Option<&'s String>,
    pub period: Option<&'s String>,
    pub outcome: Option<&'s String>,
    /// The column of each unit's change in outcome, for a table of one row
    /// per unit; `id`, `period` and `outcome` are then not set.
    pub change: Option<&'s String>,
    pub arms: Arms<'s>,
    pub covariates: Option<&'s Terms>,
    pub weights: Option<&'s Weights>,
    /// The kind of weights the estimator takes.
    pub weight_kind: WeightKind,
    pub cluster: Option<&'s String>,
    pub cluster_order: CodeOrder,
    /// Whether a unit's pre-period outcome may be missing, as a null or an
    /// absent row; the covariates are then read at the post period.
    pub missing_pre: bool,
    /// What a null in a role's column does.
    pub missing: Missing,
}

impl TwoPeriodRoles<'_> {
    /// The columns whose nulls [`Missing::DropRows`] leaves out: every
    /// role but the outcome where a missing pre-period outcome is allowed.
    fn null_free(&self) -> Vec<&str> {
        let (first, second) = match self.arms {
            Arms::Treated(name) | Arms::Dose(name) => (name, None),
            Arms::Triple { treated, partition } => (treated, Some(partition)),
        };
        role_columns(
            &[
                self.id.map(String::as_str),
                self.period.map(String::as_str),
                self.outcome
                    .filter(|_| !self.missing_pre)
                    .map(String::as_str),
                self.change.map(String::as_str),
                Some(first),
                second,
                self.weights.map(Weights::column),
                self.cluster.map(String::as_str),
            ],
            &[self.covariates],
        )
    }
}

/// A two-period sample bound from a table: on a panel one entry per unit,
/// in natural order of the unit labels; on repeated cross-sections one per
/// row, in table order.
#[derive(Clone, Debug)]
pub(crate) struct BoundTwoPeriods {
    /// Whether each entry is from the later period; `None` on a panel.
    pub post: Option<Vec<bool>>,
    /// On a panel the pre-period outcome, `None` where it is missing; on
    /// repeated cross-sections the outcome of the row.
    pub pre: Vec<Option<f64>>,
    /// On a panel the post-period outcome; empty on repeated
    /// cross-sections.
    pub post_outcome: Vec<f64>,
    /// The first column of the arms: treated, group or dose.
    pub first: Vec<f64>,
    /// The partition of a triple difference.
    pub second: Option<Vec<f64>>,
    pub weights: Option<Vec<f64>>,
    pub covariates: Option<Mat<f64>>,
    pub clusters: Option<Vec<u32>>,
    /// The rows the specification's [`Missing`] left out.
    pub dropped: Dropped,
}

impl BoundTwoPeriods {
    /// The outcome changes of a panel, `post - pre`.
    pub(crate) fn changes(&self) -> Vec<f64> {
        self.pre
            .iter()
            .zip(&self.post_outcome)
            .map(|(pre, post)| post - pre.unwrap_or(f64::NAN))
            .collect()
    }

    /// The first column of the arms as flags.
    pub(crate) fn treated(&self) -> Vec<bool> {
        self.first.iter().map(|&v| v != 0.0).collect()
    }

    /// The second column of the arms as flags.
    pub(crate) fn partition(&self) -> Vec<bool> {
        self.second
            .as_deref()
            .unwrap_or_default()
            .iter()
            .map(|&v| v != 0.0)
            .collect()
    }

    /// The columns of `roles` in `table`. Under [`Missing::DropRows`] a
    /// panel leaves out every unit with a null in a row.
    pub(crate) fn read(roles: &TwoPeriodRoles<'_>, table: &Table<'_>) -> Result<Self, Error> {
        let kept = Kept::rows(
            table,
            &roles.null_free(),
            roles.missing,
            None,
            roles.id.map(String::as_str),
        )?;
        let (mut bound, _) = Self::read_kept(roles, kept.table(table), None)?;
        bound.dropped = kept.dropped();
        Ok(bound)
    }

    /// The same columns with row `i` counted `counts[i]` times. On a panel
    /// the counts of a unit's two rows must be equal, and each copy of a
    /// unit is a unit of its own in the same cluster.
    pub(crate) fn read_resampled(
        roles: &TwoPeriodRoles<'_>,
        table: &Table<'_>,
        counts: &[u32],
    ) -> Result<Self, Error> {
        let kept = Kept::rows(
            table,
            &roles.null_free(),
            roles.missing,
            Some(counts),
            roles.id.map(String::as_str),
        )?;
        let (bound, entry_counts) =
            Self::read_kept(roles, kept.table(table), Some(kept.counts(counts)))?;
        let mut bound = bound.repeated(&entry_counts.unwrap_or_default())?;
        bound.dropped = kept.dropped();
        Ok(bound)
    }

    /// Each entry repeated by its count.
    fn repeated(self, counts: &[u32]) -> Result<Self, Error> {
        let order = repeated_rows(counts, self.pre.len())?;
        Ok(Self {
            post: self.post.as_deref().map(|p| take(p, &order)),
            pre: take(&self.pre, &order),
            post_outcome: if self.post_outcome.is_empty() {
                Vec::new()
            } else {
                take(&self.post_outcome, &order)
            },
            first: take(&self.first, &order),
            second: self.second.as_deref().map(|c| take(c, &order)),
            weights: self.weights.as_deref().map(|w| take(w, &order)),
            covariates: self.covariates.as_ref().map(|x| take_rows(x, &order)),
            clusters: self.clusters.as_deref().map(|c| take(c, &order)),
            dropped: self.dropped,
        })
    }

    /// The columns of `roles` in `table`, every row read, with the count of
    /// each entry when `counts` gives one per row.
    fn read_kept(
        roles: &TwoPeriodRoles<'_>,
        table: &Table<'_>,
        counts: Option<&[u32]>,
    ) -> Result<(Self, Option<Vec<u32>>), Error> {
        if let Some(counts) = counts {
            epistat_core::check::same_length("resample counts", table.n_rows(), counts.len())?;
        }
        let (first, second) = match roles.arms {
            Arms::Treated(name) => (
                binary("treated", name, table)?
                    .into_iter()
                    .map(|t| f64::from(u8::from(t)))
                    .collect::<Vec<f64>>(),
                None,
            ),
            Arms::Triple { treated, partition } => (
                binary("treated", treated, table)?
                    .into_iter()
                    .map(|t| f64::from(u8::from(t)))
                    .collect(),
                Some(
                    binary("partition", partition, table)?
                        .into_iter()
                        .map(|t| f64::from(u8::from(t)))
                        .collect::<Vec<f64>>(),
                ),
            ),
            Arms::Dose(name) => (numeric("dose", name, table)?, None),
        };
        let weights = weights_column(roles.weights, roles.weight_kind, roles.method)?
            .map(|name| numeric("weights", name, table))
            .transpose()?;
        let covariates = covariates(roles.covariates, table)?.map(|(x, _)| x);
        let clusters = roles
            .cluster
            .map(|name| codes("cluster", name, table, roles.cluster_order))
            .transpose()?
            .map(|(codes, _)| codes);
        if let Some(change_name) = roles.change {
            let change = numeric("change", change_name, table)?;
            return Ok((
                Self {
                    post: None,
                    pre: vec![Some(0.0); change.len()],
                    post_outcome: change,
                    first,
                    second,
                    weights,
                    covariates,
                    clusters,
                    dropped: Dropped::NONE,
                },
                counts.map(<[u32]>::to_vec),
            ));
        }
        let period_role = Role::new("period", required(roles.period, "period")?);
        let period = present(integers(&period_role, table)?);
        let mut distinct: Vec<i64> = period.clone();
        distinct.sort_unstable();
        distinct.dedup();
        if distinct.len() != 2 {
            return Err(InputError::Domain {
                what: "period",
                value: distinct.len() as f64,
                domain: "exactly two distinct periods",
                row: None,
            }
            .into());
        }
        let later = distinct[1];
        let outcome_name = required(roles.outcome, "outcome")?;
        let outcome: Vec<Option<f64>> = if roles.missing_pre {
            Role::new("outcome", outcome_name)
                .keep_nulls()
                .numeric(table)?
                .iter()
                .collect()
        } else {
            numeric("outcome", outcome_name, table)?
                .into_iter()
                .map(Some)
                .collect()
        };
        let Some(unit_name) = roles.id else {
            if let Some(row) = outcome.iter().position(Option::is_none) {
                return Err(InputError::Missing {
                    role: "outcome",
                    name: outcome_name.to_owned(),
                    row,
                }
                .into());
            }
            return Ok((
                Self {
                    post: Some(period.iter().map(|&t| t == later).collect()),
                    pre: outcome,
                    post_outcome: Vec::new(),
                    first,
                    second,
                    weights,
                    covariates,
                    clusters,
                    dropped: Dropped::NONE,
                },
                counts.map(<[u32]>::to_vec),
            ));
        };
        let (unit, labels) = codes("id", unit_name, table, CodeOrder::Natural)?;
        let n_units = labels.len();
        // The row of each unit at each period.
        let mut at: Vec<[Option<usize>; 2]> = vec![[None, None]; n_units];
        for (row, (&u, &t)) in unit.iter().zip(&period).enumerate() {
            let slot = &mut at[u as usize][usize::from(t == later)];
            if let Some(first) = *slot {
                return Err(InputError::DuplicateOf {
                    what: "unit and period",
                    row,
                    first,
                }
                .into());
            }
            *slot = Some(row);
        }
        let mut pre = Vec::with_capacity(n_units);
        let mut post_outcome = Vec::with_capacity(n_units);
        let mut base = Vec::with_capacity(n_units);
        let mut entry_counts = counts.map(|_| Vec::with_capacity(n_units));
        for (u, [before, after]) in at.iter().enumerate() {
            let code = u32::try_from(u).unwrap_or(u32::MAX);
            let Some(after) = *after else {
                return Err(Error::Unbalanced);
            };
            let Some(post) = outcome[after] else {
                return Err(InputError::Missing {
                    role: "outcome",
                    name: outcome_name.to_owned(),
                    row: after,
                }
                .into());
            };
            if before.is_none() && !roles.missing_pre {
                return Err(Error::Unbalanced);
            }
            let unit_columns = |row: usize| {
                (
                    first[row],
                    second.as_deref().map(|s| s[row]),
                    weights.as_deref().map(|w| w[row].to_bits()),
                    clusters.as_deref().map(|c| c[row]),
                )
            };
            if let Some(before) = *before
                && unit_columns(before) != unit_columns(after)
            {
                return Err(InputError::NotConstant {
                    what: "the arms, weights and clusters",
                    unit: code,
                }
                .into());
            }
            if let (Some(counts), Some(entry_counts)) = (counts, entry_counts.as_mut()) {
                if let Some(before) = *before
                    && counts[before] != counts[after]
                {
                    return Err(InputError::NotConstant {
                        what: "resample counts",
                        unit: code,
                    }
                    .into());
                }
                entry_counts.push(counts[after]);
            }
            pre.push(before.and_then(|row| outcome[row]));
            post_outcome.push(post);
            // The covariates of a unit are those of its earlier row, or of
            // its later row when the pre-period may be missing.
            base.push(if roles.missing_pre {
                after
            } else {
                before.unwrap_or(after)
            });
        }
        let pick = |column: &[f64]| base.iter().map(|&row| column[row]).collect::<Vec<f64>>();
        let bound = Self {
            post: None,
            pre,
            post_outcome,
            first: pick(&first),
            second: second.as_deref().map(pick),
            weights: weights.as_deref().map(pick),
            covariates: covariates
                .as_ref()
                .map(|x| Mat::from_fn(base.len(), x.ncols(), |i, j| x[(base[i], j)])),
            clusters: clusters
                .as_deref()
                .map(|c| base.iter().map(|&row| c[row]).collect()),
            dropped: Dropped::NONE,
        };
        Ok((bound, entry_counts))
    }
}

/// Values in panel order put back in table order: `rows[i]` is the table
/// row of panel row `i`, and every table row has one panel row.
pub(crate) fn in_table_order<T: Clone + Default>(values: &[T], rows: &[u32]) -> Vec<T> {
    let mut out = vec![T::default(); values.len()];
    for (value, &row) in values.iter().zip(rows) {
        out[row as usize] = value.clone();
    }
    out
}

/// Panel row numbers put back as table row numbers, ascending.
pub(crate) fn table_rows(panel_rows: &[usize], rows: &[u32]) -> Vec<usize> {
    let mut out: Vec<usize> = panel_rows.iter().map(|&i| rows[i] as usize).collect();
    out.sort_unstable();
    out
}

/// The names of the columns a switching panel reads, from a specification.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SwitchingRoles<'s> {
    pub id: Option<&'s String>,
    pub period: Option<&'s String>,
    pub outcome: Option<&'s String>,
    pub treatment: Option<&'s String>,
    pub weights: Option<&'s Weights>,
    pub controls: Option<&'s Terms>,
    pub strata: Option<&'s String>,
    pub cluster: Option<&'s String>,
    pub by: Option<&'s String>,
    pub het_covariates: Option<&'s Terms>,
    pub cluster_order: CodeOrder,
    /// What a null in a role's column does.
    pub missing: Missing,
}

impl SwitchingRoles<'_> {
    /// The columns whose nulls [`Missing::DropRows`] leaves out: every role
    /// but the outcome and the treatment, whose nulls mean missing.
    fn null_free(&self) -> Vec<&str> {
        role_columns(
            &[
                self.id.map(String::as_str),
                self.period.map(String::as_str),
                self.weights.map(Weights::column),
                self.strata.map(String::as_str),
                self.cluster.map(String::as_str),
                self.by.map(String::as_str),
            ],
            &[self.controls, self.het_covariates],
        )
    }
}

/// The owned columns of a switching panel, sorted by unit and period.
#[derive(Clone, Debug)]
pub(crate) struct BoundSwitching {
    unit: Vec<u32>,
    period: Vec<i64>,
    outcome: Vec<Option<f64>>,
    treatment: Vec<Option<f64>>,
    weights: Option<Vec<f64>>,
    controls: Option<Mat<f64>>,
    strata: Option<Vec<u32>>,
    clusters: Option<Vec<u32>>,
    subgroups: Option<Vec<u32>>,
    het_covariates: Option<Mat<f64>>,
    /// The rows the specification's [`Missing`] left out.
    pub dropped: Dropped,
}

impl BoundSwitching {
    /// The columns of `roles` in `table`, sorted by unit and period. The
    /// outcome and the treatment may be null; the unit is coded in natural
    /// order and the strata and subgroups in natural order too.
    pub(crate) fn read(roles: &SwitchingRoles<'_>, table: &Table<'_>) -> Result<Self, Error> {
        let kept = Kept::rows(table, &roles.null_free(), roles.missing, None, None)?;
        let mut bound = Self::read_kept(roles, kept.table(table), None)?;
        bound.dropped = kept.dropped();
        Ok(bound)
    }

    /// The same columns with row `i` counted `counts[i]` times. The counts
    /// must be constant within a unit, and each copy of a unit is a unit of
    /// its own in the same cluster.
    pub(crate) fn read_resampled(
        roles: &SwitchingRoles<'_>,
        table: &Table<'_>,
        counts: &[u32],
    ) -> Result<Self, Error> {
        let kept = Kept::rows(table, &roles.null_free(), roles.missing, Some(counts), None)?;
        let mut bound = Self::read_kept(roles, kept.table(table), Some(kept.counts(counts)))?;
        bound.dropped = kept.dropped();
        Ok(bound)
    }

    /// The columns of `roles` in `table`, every row read, each `counts[i]`
    /// times when counts are given.
    fn read_kept(
        roles: &SwitchingRoles<'_>,
        table: &Table<'_>,
        counts: Option<&[u32]>,
    ) -> Result<Self, Error> {
        let (unit, _) = codes("id", required(roles.id, "id")?, table, CodeOrder::Natural)?;
        let period = present(integers(
            &Role::new("period", required(roles.period, "period")?),
            table,
        )?);
        let nullable = |role: &'static str, name: &str| -> Result<Vec<Option<f64>>, InputError> {
            Ok(Role::new(role, name)
                .keep_nulls()
                .numeric(table)?
                .iter()
                .collect())
        };
        let outcome = nullable("outcome", required(roles.outcome, "outcome")?)?;
        let treatment = nullable("treatment", required(roles.treatment, "treatment")?)?;
        let weights = weights_column(roles.weights, WeightKind::Sampling, "Dcdh")?
            .map(|name| numeric("weights", name, table))
            .transpose()?;
        let code = |role: &'static str, name: Option<&String>, order: CodeOrder| {
            name.map(|name| codes(role, name, table, order).map(|(codes, _)| codes))
                .transpose()
        };
        let strata = code("trends_nonparam", roles.strata, CodeOrder::Natural)?;
        let clusters = code("cluster", roles.cluster, roles.cluster_order)?;
        let subgroups = code("by", roles.by, CodeOrder::Natural)?;
        let controls = covariates(roles.controls, table)?.map(|(x, _)| x);
        let het_covariates = covariates(roles.het_covariates, table)?.map(|(x, _)| x);
        let (unit, rows) = match counts {
            None => {
                epistat_core::check::fits_u32("rows", unit.len())?;
                let rows = (0..unit.len())
                    .map(|row| u32::try_from(row).unwrap_or(u32::MAX))
                    .collect();
                (unit, rows)
            }
            Some(counts) => {
                let rows = repeated_rows(counts, unit.len())?;
                (copies_of_units(&unit, counts, &rows)?, rows)
            }
        };
        let sorted = Panel::sort_order(&unit, &take(&period, &rows))?;
        let unit = take(&unit, sorted.as_slice());
        let order = take(&rows, sorted.as_slice());
        let order = order.as_slice();
        Ok(Self {
            unit,
            period: take(&period, order),
            outcome: take(&outcome, order),
            treatment: take(&treatment, order),
            weights: weights.as_deref().map(|w| take(w, order)),
            controls: controls.as_ref().map(|x| take_rows(x, order)),
            strata: strata.as_deref().map(|c| take(c, order)),
            clusters: clusters.as_deref().map(|c| take(c, order)),
            subgroups: subgroups.as_deref().map(|c| take(c, order)),
            het_covariates: het_covariates.as_ref().map(|x| take_rows(x, order)),
            dropped: Dropped::NONE,
        })
    }

    /// The switching panel of the columns.
    pub(crate) fn view(&self) -> Result<SwitchingPanel<'_>, Error> {
        let mut builder = SwitchingPanel::builder(
            &self.unit,
            &self.period,
            &self.outcome[..],
            &self.treatment[..],
        );
        if let Some(weights) = &self.weights {
            builder = builder.weights(CaseWeights::sampling(weights)?);
        }
        if let Some(x) = &self.controls {
            builder = builder.controls(x.as_ref());
        }
        if let Some(strata) = &self.strata {
            builder = builder.strata(strata);
        }
        if let Some(clusters) = &self.clusters {
            builder = builder.cluster(clusters);
        }
        if let Some(subgroups) = &self.subgroups {
            builder = builder.by(subgroups);
        }
        if let Some(x) = &self.het_covariates {
            builder = builder.het_covariates(x.as_ref());
        }
        builder.build()
    }
}
