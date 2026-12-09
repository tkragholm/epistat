//! The roles of a model read from a table, and the design built from its
//! terms: what every model's `fit` does before its engine runs.

use epistat_core::role::{Role, WeightColumn, Weights};
use epistat_core::{CodeOrder, Col, Column, InputError, Table, WeightKind};
use epistat_inference::Clusters;
use epistat_linalg::design::{Design, Intercept, Terms};

use crate::Error;

/// The roles a model reads, by the names its specification gives.
pub(crate) struct Roles<'s> {
    /// The outcome, required.
    pub outcome: Option<&'s str>,
    /// The case weights, with their kind.
    pub weights: Option<&'s Weights>,
    /// The offset.
    pub offset: Option<&'s str>,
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
    let offset = roles
        .offset
        .map(|name| Role::new("offset", name).numeric(table))
        .transpose()?;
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
