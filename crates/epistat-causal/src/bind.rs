//! The roles of a causal estimator read from a table: the outcome, the
//! treatment, the case weights, the clusters, and a design for each model
//! built from its terms.

use epistat_core::role::{Role, WeightColumn, Weights};
use epistat_core::{
    CaseWeights, CodeOrder, Coded, Col, ColumnKind, Diagnostics, InputError, Missing, Table,
    WeightKind, check,
};
use epistat_linalg::design::{Design, Intercept, Terms};

use crate::error::{Error, Model, Result};

/// The roles an estimator reads, by the names its specification gives.
pub(crate) struct Roles<'s> {
    pub outcome: Option<&'s str>,
    pub treatment: Option<&'s str>,
    pub weights: Option<&'s Weights>,
    pub cluster: Option<&'s str>,
    pub cluster_order: CodeOrder,
    /// The terms of each model, with the model an error names.
    pub terms: Vec<(&'s Terms, Model)>,
    pub missing: Missing,
}

/// The rows a fit reads and how many were left out.
pub(crate) struct Kept<'t> {
    table: Option<Table<'t>>,
    counts: Option<Vec<u32>>,
    rows: Option<Vec<usize>>,
    dropped: usize,
}

/// A table bound to an estimator's roles.
pub(crate) struct Bound<'t> {
    pub outcome: Col<'t, f64>,
    pub treatment: Col<'t, bool>,
    weights: WeightRole<'t>,
    pub clusters: Option<Coded<'t>>,
    /// The design of each model, in the order of the terms.
    pub designs: Vec<Design>,
}

impl Roles<'_> {
    /// The columns the roles read.
    pub(crate) fn columns(&self) -> Vec<&str> {
        let mut columns: Vec<&str> = [self.outcome, self.treatment, self.cluster]
            .into_iter()
            .flatten()
            .collect();
        if let Some(weights) = self.weights {
            columns.push(weights.column());
        }
        for (terms, _) in &self.terms {
            columns.extend(terms.columns());
        }
        columns
    }

    /// The rows of `data` the fit reads: every row under [`Missing::Error`],
    /// where a null is refused when its column is read, and otherwise the
    /// rows without a null in a column the roles read, with their resample
    /// `counts`.
    pub(crate) fn kept<'t>(&self, data: &Table<'t>, counts: Option<&[u32]>) -> Result<Kept<'t>> {
        Kept::of(data, &self.columns(), self.missing, counts)
    }

    /// The roles read from `table` and a design for each model, with an
    /// intercept, and the weights times `counts` when there are counts.
    ///
    /// The outcome is a number, or a bool read as 0 and 1; the treatment a
    /// bool, or 0 and 1. Frequency weights are refused: the influence
    /// functions take a row as one person.
    pub(crate) fn bind<'t>(&self, table: &Table<'t>, counts: Option<&[u32]>) -> Result<Bound<'t>> {
        let outcome = self
            .outcome
            .ok_or(InputError::RoleNotSet { role: "outcome" })?;
        let outcome = outcome_column(table, outcome)?;
        let treatment = self
            .treatment
            .ok_or(InputError::RoleNotSet { role: "treatment" })?;
        let treatment = Role::new("treatment", treatment).binary(table)?;
        let weights = WeightRole::read(table, self.weights, counts)?;
        let clusters = clusters(table, self.cluster, self.cluster_order)?;
        let designs = self
            .terms
            .iter()
            .map(|&(terms, model)| design(table, terms, Intercept::Included, model))
            .collect::<Result<Vec<Design>>>()?;
        Ok(Bound {
            outcome,
            treatment,
            weights,
            clusters,
            designs,
        })
    }
}

/// The outcome role: a number, or a bool read as 0 and 1.
pub(crate) fn outcome_column<'t>(table: &Table<'t>, name: &str) -> Result<Col<'t, f64>> {
    let role = Role::new("outcome", name);
    let column = role.column(table)?;
    Ok(if column.kind() == ColumnKind::Bool {
        role.binary_f64(table)?
    } else {
        role.numeric(table)?
    })
}

impl<'t> Kept<'t> {
    /// The table the fit reads: the complete rows, or `data` itself.
    pub(crate) fn table<'k>(&'k self, data: &'k Table<'t>) -> &'k Table<'t> {
        self.table.as_ref().unwrap_or(data)
    }

    /// The resample counts of the rows kept.
    pub(crate) fn counts<'k>(&'k self, counts: Option<&'k [u32]>) -> Option<&'k [u32]> {
        if self.table.is_some() {
            self.counts.as_deref()
        } else {
            counts
        }
    }

    /// The rows of the table the rows read are, when rows were left out.
    pub(crate) fn rows(&self) -> Option<&[usize]> {
        self.rows.as_deref()
    }

    /// `diagnostics` with the rows left out recorded.
    pub(crate) fn record(&self, diagnostics: Diagnostics) -> Diagnostics {
        if self.dropped == 0 {
            return diagnostics;
        }
        let accepted = diagnostics.accepted().with_missing(Missing::DropRows);
        diagnostics
            .with_rows_dropped(self.dropped)
            .with_accepted(accepted)
    }
}

impl Bound<'_> {
    /// The case weights: the weights times the resample counts, the
    /// weights of the table, or none.
    pub(crate) fn case_weights(&self) -> Result<Option<CaseWeights<'_>>> {
        self.weights.case_weights()
    }

    /// The cluster code of each row.
    pub(crate) fn cluster(&self) -> Option<&[u32]> {
        self.clusters.as_ref().map(|c| c.codes().values())
    }
}

impl<'t> Kept<'t> {
    /// The rows of `data` a fit reads: every row under [`Missing::Error`],
    /// where a null is refused when its column is read, and otherwise the
    /// rows without a null in one of `columns`, with their resample
    /// `counts`.
    pub(crate) fn of(
        data: &Table<'t>,
        columns: &[&str],
        missing: Missing,
        counts: Option<&[u32]>,
    ) -> Result<Self> {
        if let Some(counts) = counts {
            check::same_length("resample counts", data.n_rows(), counts.len())?;
        }
        let none = Kept {
            table: None,
            counts: None,
            rows: None,
            dropped: 0,
        };
        if missing == Missing::Error {
            return Ok(none);
        }
        let rows = data.complete_rows(columns)?;
        let dropped = data.n_rows() - rows.len();
        if dropped == 0 {
            return Ok(none);
        }
        Ok(Kept {
            table: Some(data.select_when_read(&rows)?),
            counts: counts.map(|counts| rows.iter().map(|&row| counts[row]).collect()),
            rows: Some(rows),
            dropped,
        })
    }
}

/// The case weights of a table, times the resample counts when there are
/// counts.
pub(crate) struct WeightRole<'t> {
    weights: Option<WeightColumn<'t>>,
    /// The weights times the resample counts, when there are counts.
    scaled: Option<Vec<f64>>,
}

impl<'t> WeightRole<'t> {
    /// The weights `weights` names in `table`, times `counts`. Frequency
    /// weights are refused: the influence functions take a row as one
    /// person.
    pub(crate) fn read(
        table: &Table<'t>,
        weights: Option<&Weights>,
        counts: Option<&[u32]>,
    ) -> Result<Self> {
        let weights = weights.map(|w| w.read(table)).transpose()?;
        if weights
            .as_ref()
            .is_some_and(|w| w.kind() == WeightKind::Frequency)
        {
            return Err(Error::Unsupported {
                what: "frequency weights, since each row is taken as one person",
            });
        }
        let scaled = counts.map(|counts| match &weights {
            Some(w) => w
                .values()
                .iter()
                .zip(counts)
                .map(|(&w, &c)| w * f64::from(c))
                .collect(),
            None => counts.iter().map(|&c| f64::from(c)).collect(),
        });
        Ok(Self { weights, scaled })
    }

    /// The case weights: the weights times the resample counts, the
    /// weights of the table, or none.
    pub(crate) fn case_weights(&self) -> Result<Option<CaseWeights<'_>>> {
        match (&self.scaled, &self.weights) {
            (Some(values), _) => Ok(Some(CaseWeights::new(values)?)),
            (None, Some(weights)) => Ok(Some(weights.case_weights())),
            (None, None) => Ok(None),
        }
    }
}

/// The column a required role names, or the error that names the role.
pub(crate) fn required<'s>(role: &'static str, name: Option<&'s str>) -> Result<&'s str> {
    Ok(name.ok_or(InputError::RoleNotSet { role })?)
}

/// The design `terms` build from `table`, an error naming `model`.
pub(crate) fn design(
    table: &Table<'_>,
    terms: &Terms,
    intercept: Intercept,
    model: Model,
) -> Result<Design> {
    Design::build(terms, table, intercept).map_err(|source| Error::linalg(model, source))
}

/// The cluster codes of the column `name`, when it is set.
pub(crate) fn clusters<'t>(
    table: &Table<'t>,
    name: Option<&str>,
    order: CodeOrder,
) -> Result<Option<Coded<'t>>> {
    Ok(name
        .map(|name| Role::new("cluster", name).code(table, order))
        .transpose()?)
}

/// The column of a numeric role.
pub(crate) fn numeric<'t>(
    table: &Table<'t>,
    role: &'static str,
    name: &str,
) -> Result<Col<'t, f64>> {
    Ok(Role::new(role, name).numeric(table)?)
}

/// The column of a binary role: a bool, or 0 and 1.
pub(crate) fn binary<'t>(
    table: &Table<'t>,
    role: &'static str,
    name: &str,
) -> Result<Col<'t, bool>> {
    Ok(Role::new(role, name).binary(table)?)
}

/// The columns a fit reads: the named roles, the weights and the columns of
/// every terms.
pub(crate) fn columns<'s>(
    roles: &[Option<&'s str>],
    weights: Option<&'s Weights>,
    terms: &[&'s Terms],
) -> Vec<&'s str> {
    let mut columns: Vec<&str> = roles.iter().copied().flatten().collect();
    if let Some(weights) = weights {
        columns.push(weights.column());
    }
    for terms in terms {
        columns.extend(terms.columns());
    }
    columns
}

/// The largest whole number an `f64` holds exactly.
const EXACT: f64 = 9_007_199_254_740_992.0;

/// The period of each row: an integer column, or whole numbers.
pub(crate) fn periods(table: &Table<'_>, name: &str) -> Result<Vec<i64>> {
    let col = Role::new("period", name).numeric(table)?;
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
                        what: "period",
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
