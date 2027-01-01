//! The roles of a model read from a table, and the design built from its
//! terms: what every model's `fit` does before its engine runs.

use epistat_core::role::{Nulls, Role, WeightColumn, Weights};
use epistat_core::{
    CaseWeights, CodeOrder, Col, Column, Diagnostics, FitError, FitPolicy, Fitted, InputError,
    Missing, Table, WeightKind,
};
use epistat_inference::Clusters;
use epistat_kernels::math;
use epistat_linalg::design::{Design, Intercept, Terms};

use crate::error::ORIGIN;
use crate::{Error, GlmData};

/// The roles a model reads, by the names its specification gives.
pub(crate) struct Roles<'s> {
    /// The outcome, required.
    pub outcome: Option<&'s str>,
    /// The case weights, with their kind.
    pub weights: Option<&'s Weights>,
    /// The offset.
    pub offset: Option<&'s str>,
    /// The exposure, whose log is the offset.
    pub exposure: Option<&'s str>,
    /// The clusters.
    pub cluster: Option<&'s str>,
    /// The order the cluster role numbers its labels in.
    pub cluster_order: CodeOrder,
    /// The covariates.
    pub terms: &'s Terms,
    /// Whether the design has a column of ones.
    pub intercept: Intercept,
}

/// A table bound to a model's roles: the design, the outcome and the
/// optional roles, the columns borrowed where their type is the one read.
pub(crate) struct Bound<'t> {
    pub design: Design,
    pub outcome: Col<'t, f64>,
    /// The weight column as the table holds it.
    weight_column: Option<WeightColumn<'t>>,
    /// The weights times the resample counts, when there are counts.
    scaled: Option<Vec<f64>>,
    pub weight_kind: WeightKind,
    pub offset: Option<Col<'t, f64>>,
    pub clusters: Option<Clusters>,
}

impl<'s> Roles<'s> {
    /// The columns the roles read: the outcome, the weights, the offset, the
    /// clusters and the columns of the terms.
    pub(crate) fn columns(&self) -> Vec<&'s str> {
        let mut columns: Vec<&'s str> = [self.outcome, self.offset, self.exposure, self.cluster]
            .into_iter()
            .flatten()
            .collect();
        if let Some(weights) = self.weights {
            columns.push(weights.column());
        }
        columns.extend(self.terms.columns());
        columns
    }
}

/// The rows of a table that a fit reads under its specification's
/// [`Missing`]: every row under [`Missing::Error`], where the role that reads
/// a null refuses it, and under [`Missing::DropRows`] the rows with a value
/// in every column the roles read.
pub(crate) struct Kept<'t> {
    missing: Missing,
    /// The table of the kept rows, when a row was left out.
    selected: Option<Table<'t>>,
    /// The positions of the kept rows in the table, when a row was left out.
    rows: Option<Vec<usize>>,
    /// The resample counts of the kept rows, when a row was left out.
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
    ) -> Result<Self, Error> {
        let mut kept = Self {
            missing,
            selected: None,
            rows: None,
            counts: None,
            dropped: 0,
        };
        if missing == Missing::Error {
            return Ok(kept);
        }
        if let Some(counts) = counts {
            crate::error::length("resample counts", data.n_rows(), counts.len())?;
        }
        let rows = data.complete_rows(columns)?;
        kept.dropped = data.n_rows() - rows.len();
        if kept.dropped > 0 {
            kept.selected = Some(data.select_when_read(&rows)?);
            kept.counts = counts.map(|counts| rows.iter().map(|&row| counts[row]).collect());
            kept.rows = Some(rows);
        }
        Ok(kept)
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

    /// The positions of the kept rows in the table, `None` when every row
    /// was kept.
    pub(crate) fn positions(&self) -> Option<&[usize]> {
        self.rows.as_deref()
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

impl Bound<'_> {
    /// The coefficient names of the design, borrowed.
    pub(crate) fn names(&self) -> Vec<&str> {
        self.design.names().iter().map(String::as_str).collect()
    }

    /// The case weights, `None` for none.
    pub(crate) fn weights(&self) -> Option<&[f64]> {
        self.scaled
            .as_deref()
            .or_else(|| self.weight_column.as_ref().map(WeightColumn::values))
    }
}

/// The outcome column `name`: a bool column read as 0 and 1, any other as a
/// number.
pub(crate) fn outcome<'t>(table: &Table<'t>, name: &str) -> Result<Col<'t, f64>, Error> {
    let role = Role::new("outcome", name);
    Ok(match role.column(table)? {
        Column::Bool(_) => role.binary_f64(table)?,
        _ => role.numeric(table)?,
    })
}

/// The roles of `roles` read from `table`, with `counts`, when given, as
/// frequency weights multiplying the case weights: a row counted 0 times
/// does not enter.
pub(crate) fn bind<'t>(
    roles: &Roles<'_>,
    table: &Table<'t>,
    counts: Option<&[u32]>,
) -> Result<Bound<'t>, Error> {
    let name = roles
        .outcome
        .ok_or(InputError::RoleNotSet { role: "outcome" })?;
    let outcome = outcome(table, name)?;
    Ok(Bound {
        outcome,
        ..covariates(roles, table, counts)?
    })
}

/// The roles of `roles` other than the outcome read from `table`, as
/// [`bind`] reads them, for a model whose outcome is not a number, such as
/// classes or ordered categories. The outcome of the result has no rows.
pub(crate) fn covariates<'t>(
    roles: &Roles<'_>,
    table: &Table<'t>,
    counts: Option<&[u32]>,
) -> Result<Bound<'t>, Error> {
    let outcome = Col::from_vec(Vec::new());
    let design = Design::build(roles.terms, table, roles.intercept).map_err(Error::Design)?;
    let read: Option<WeightColumn<'t>> = roles.weights.map(|w| w.read(table)).transpose()?;
    let weight_kind = read.as_ref().map_or(WeightKind::Prior, WeightColumn::kind);
    let scaled = match counts {
        Some(counts) => {
            crate::error::length("resample counts", table.n_rows(), counts.len())?;
            Some(match &read {
                Some(w) => w
                    .values()
                    .iter()
                    .zip(counts)
                    .map(|(&w, &c)| w * f64::from(c))
                    .collect(),
                None => counts.iter().map(|&c| f64::from(c)).collect(),
            })
        }
        None => None,
    };
    let weight_kind = match (counts, roles.weights) {
        (Some(_), None) => WeightKind::Frequency,
        _ => weight_kind,
    };
    let offset = offset(roles.offset, roles.exposure, table, Nulls::Error)?;
    let clusters = roles
        .cluster
        .map(|name| Clusters::of_column(table, name, roles.cluster_order))
        .transpose()?;
    Ok(Bound {
        design,
        outcome,
        weight_column: read,
        scaled,
        weight_kind,
        offset,
        clusters,
    })
}

/// The offset of a table: the column of the offset role, or the log of the
/// column of the exposure role, as Stata's `exposure()` and R's
/// `offset(log(exposure))`. A null row stays null under
/// [`Nulls::Keep`].
///
/// # Errors
///
/// [`Error::Invalid`] when both roles are set; those of
/// [`Role::numeric`]; and [`InputError::Domain`] for an exposure that is
/// not above 0.
pub(crate) fn offset<'t>(
    offset: Option<&str>,
    exposure: Option<&str>,
    table: &Table<'t>,
    nulls: Nulls,
) -> Result<Option<Col<'t, f64>>, Error> {
    fn role<'n>(role: &'static str, name: &'n str, nulls: Nulls) -> Role<'n> {
        let role = Role::new(role, name);
        if nulls == Nulls::Keep {
            role.keep_nulls()
        } else {
            role
        }
    }
    match (offset, exposure) {
        (Some(_), Some(_)) => Err(Error::Invalid(
            "both offset and exposure: the exposure's log is the offset, so set one",
        )),
        (Some(name), None) => Ok(Some(role("offset", name, nulls).numeric(table)?)),
        (None, Some(name)) => {
            let column = role("exposure", name, nulls).numeric(table)?;
            if let Some(row) = column
                .iter()
                .position(|value| value.is_some_and(|v| v <= 0.0))
            {
                return Err(InputError::InColumn {
                    name: name.to_owned(),
                    error: Box::new(InputError::Domain {
                        what: "exposure",
                        value: column.values()[row],
                        domain: "(0, inf)",
                        row: Some(row),
                    }),
                }
                .into());
            }
            let log = if column.null_count() == 0 {
                Col::from_vec(column.values().iter().map(|&v| math::ln(v)).collect())
            } else {
                let rows: Vec<Option<f64>> = column.iter().map(|v| v.map(math::ln)).collect();
                Col::from_options(&rows)
            };
            Ok(Some(log))
        }
        (None, None) => Ok(None),
    }
}

/// The view of a bound table for the engine of a model built on [`Glm`]:
/// the design with its names, the outcome, and the weights, offset and
/// starting coefficients where there are any.
///
/// [`Glm`]: crate::Glm
pub(crate) fn view<'b>(
    bound: &'b Bound<'_>,
    names: &'b [&'b str],
    start: Option<&'b [f64]>,
) -> Result<GlmData<'b>, Error> {
    let mut builder = GlmData::builder(bound.design.x(), bound.outcome.values()).names(names);
    if let Some(weights) = bound.weights() {
        builder = builder.weights(CaseWeights::of_kind(weights, bound.weight_kind)?);
    }
    if let Some(offset) = &bound.offset {
        builder = builder.offset(offset.values());
    }
    if let Some(start) = start {
        builder = builder.start(start);
    }
    builder.build()
}

/// `result` with `finish` applied to its fit, accepted or refused; a
/// failure of `finish` is the call's failure.
pub(crate) fn finish<F, G>(
    result: Result<F, FitError<F, Error>>,
    finish: impl FnOnce(F) -> Result<G, Error>,
) -> Result<G, FitError<G, Error>> {
    match result {
        Ok(fit) => Ok(finish(fit)?),
        Err(FitError::Refused(refused)) => {
            let (fit, refusal) = refused.into_parts();
            Err(FitError::refused(finish(fit)?, refusal))
        }
        Err(FitError::Failed(error)) => Err(FitError::Failed(error)),
    }
}

/// A fit whose diagnostics the engine of its model completes.
pub(crate) trait Settle: Fitted + Sized {
    /// The diagnostics, to be completed.
    fn diagnostics_mut(&mut self) -> &mut Diagnostics;

    /// The fit with `policy`'s acceptances recorded, refused when a concern
    /// its diagnostics hold is not accepted.
    fn settle(mut self, policy: FitPolicy) -> Result<Self, FitError<Self, Error>> {
        let diagnostics = core::mem::take(self.diagnostics_mut());
        let accepted = diagnostics.accepted().with_policy(policy);
        *self.diagnostics_mut() = diagnostics.with_accepted(accepted);
        FitError::check(self, ORIGIN)
    }
}

/// Implements [`Settle`] for fits that keep their diagnostics in a field
/// named `diagnostics`.
macro_rules! settle {
    ($($fit:ty),* $(,)?) => {
        $(
            impl crate::bind::Settle for $fit {
                fn diagnostics_mut(&mut self) -> &mut epistat_core::Diagnostics {
                    &mut self.diagnostics
                }
            }
        )*
    };
}
pub(crate) use settle;
