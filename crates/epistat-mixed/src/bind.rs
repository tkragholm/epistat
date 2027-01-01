//! The roles of a mixed model read from a table, the design built from its
//! terms, and what every fit shares: its diagnostics, its long table and its
//! printed form.

use core::fmt;

use epistat_core::role::{Role, WeightColumn, Weights};
use epistat_core::{
    Acceptances, CaseWeights, CodeOrder, Coded, Coefficients, Col, Column, Diagnostics, FitPolicy,
    InputError, Labels, Missing, Table, Tidy,
};
use epistat_kernels::math;
use epistat_linalg::design::{Coding, Design, Intercept, Terms};

use crate::Error;
use crate::data::MixedData;

/// The roles a mixed model reads, by the names its specification gives.
pub(crate) struct Roles<'s> {
    pub outcome: Option<&'s str>,
    pub group: Option<&'s str>,
    pub slope: Option<&'s str>,
    pub weights: Option<&'s Weights>,
    pub offset: Option<&'s str>,
    pub exposure: Option<&'s str>,
    pub terms: &'s Terms,
    pub intercept: Intercept,
    pub missing: Missing,
}

/// A table bound to a model's roles: the design and the role columns,
/// borrowed where their type is the one read.
pub(crate) struct Bound<'t> {
    design: Design,
    outcome: Col<'t, f64>,
    groups: Coded<'t>,
    slope: Option<Col<'t, f64>>,
    weights: Option<WeightColumn<'t>>,
    offset: Option<Col<'t, f64>>,
    names: Vec<String>,
}

impl Roles<'_> {
    /// The columns the roles read.
    fn columns(&self) -> Vec<&str> {
        let mut columns: Vec<&str> = [
            self.outcome,
            self.group,
            self.slope,
            self.offset,
            self.exposure,
        ]
        .into_iter()
        .flatten()
        .collect();
        if let Some(weights) = self.weights {
            columns.push(weights.column());
        }
        columns.extend(self.terms.columns());
        columns
    }

    /// The rows of `data` the fit reads: `None` for every row, under
    /// [`Missing::Error`] or when no row has a null in a column the roles
    /// read; otherwise the table of the complete rows and the number left
    /// out.
    pub(crate) fn kept<'t>(&self, data: &Table<'t>) -> Result<Option<(Table<'t>, usize)>, Error> {
        if self.missing == Missing::Error {
            return Ok(None);
        }
        let rows = data.complete_rows(&self.columns())?;
        let dropped = data.n_rows() - rows.len();
        if dropped == 0 {
            return Ok(None);
        }
        Ok(Some((data.select_when_read(&rows)?, dropped)))
    }

    /// The roles read from `table` and the design built from the terms.
    ///
    /// The groups are coded in the natural order of their labels, numbers by
    /// value and text by its bytes, so the conditional modes follow that
    /// order.
    pub(crate) fn bind<'t>(&self, table: &Table<'t>) -> Result<Bound<'t>, Error> {
        let outcome_name = self
            .outcome
            .ok_or(InputError::RoleNotSet { role: "outcome" })?;
        let group_name = self.group.ok_or(InputError::RoleNotSet { role: "group" })?;
        let role = Role::new("outcome", outcome_name);
        let outcome = match role.column(table)? {
            Column::Bool(_) => role.binary_f64(table)?,
            _ => role.numeric(table)?,
        };
        let groups = Role::new("group", group_name).code(table, CodeOrder::Natural)?;
        let slope = self
            .slope
            .map(|name| Role::new("slope", name).numeric(table))
            .transpose()?;
        let weights = self.weights.map(|w| w.read(table)).transpose()?;
        let offset = match (self.offset, self.exposure) {
            (Some(_), Some(_)) => {
                return Err(Error::Unsupported {
                    what: "both an offset and an exposure, whose log is the offset",
                });
            }
            (Some(name), None) => Some(Role::new("offset", name).numeric(table)?),
            (None, Some(name)) => Some(log_exposure(name, table)?),
            (None, None) => None,
        };
        let design = Design::build(self.terms, table, self.intercept).map_err(Error::Design)?;
        let names = design.names().to_vec();
        Ok(Bound {
            design,
            outcome,
            groups,
            slope,
            weights,
            offset,
            names,
        })
    }
}

/// The log of the exposure column `name`, the offset it stands for.
fn log_exposure<'t>(name: &str, table: &Table<'t>) -> Result<Col<'t, f64>, Error> {
    let column = Role::new("exposure", name).numeric(table)?;
    if let Some(row) = column.values().iter().position(|&value| value <= 0.0) {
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
    Ok(Col::from_vec(
        column
            .values()
            .iter()
            .map(|&value| math::ln(value))
            .collect(),
    ))
}

impl Bound<'_> {
    /// The engine's view of the bound table, with the coefficient names
    /// `names`, which [`names`](Self::names) gives.
    pub(crate) fn view<'b>(&'b self, names: &'b [&'b str]) -> Result<MixedData<'b>, Error> {
        let mut builder = MixedData::builder(
            self.design.x(),
            self.outcome.values(),
            self.groups.codes().values(),
        )
        .names(names);
        if let Some(slope) = &self.slope {
            builder = builder.slope(slope.values());
        }
        if let Some(weights) = &self.weights {
            builder = builder.weights(CaseWeights::of_kind(weights.values(), weights.kind())?);
        }
        if let Some(offset) = &self.offset {
            builder = builder.offset(offset.values());
        }
        builder.build()
    }

    /// The coefficient names of the design, borrowed.
    pub(crate) fn names(&self) -> Vec<&str> {
        self.names.iter().map(String::as_str).collect()
    }

    /// The labels of the groups, in code order.
    pub(crate) fn labels(&self) -> Labels {
        self.groups.labels().clone()
    }

    /// The coding of the design, for the coefficient table's term groups.
    pub(crate) fn coding(&self) -> Coding {
        self.design.coding().clone()
    }
}

/// The labels of the engine's `u32` groups, increasing, as integers.
pub(crate) fn integer_labels(labels: &[u32]) -> Labels {
    Labels::Integers(labels.iter().map(|&label| i64::from(label)).collect())
}

/// The diagnostics of a fit under `policy`, with its convergence when it
/// optimised.
pub(crate) fn diagnostics(policy: FitPolicy, convergence: Option<(bool, usize)>) -> Diagnostics {
    let diagnostics = Diagnostics::new(Acceptances::none().with_policy(policy));
    match convergence {
        Some((converged, iterations)) => diagnostics.with_convergence(converged, iterations),
        None => diagnostics,
    }
}

/// `diagnostics` with `dropped` rows left out under [`Missing::DropRows`].
pub(crate) fn with_dropped(diagnostics: Diagnostics, dropped: usize) -> Diagnostics {
    let accepted = diagnostics.accepted().with_missing(Missing::DropRows);
    diagnostics
        .with_rows_dropped(dropped)
        .with_accepted(accepted)
}

/// The printed form of a fit: its title, its default coefficient table, and
/// a line for each concern its diagnostics hold.
pub(crate) fn display<T>(fit: &T, title: &str, f: &mut fmt::Formatter<'_>) -> fmt::Result
where
    T: Tidy<Error = Error>,
{
    writeln!(f, "{title}")?;
    match fit.tidy() {
        Ok(table) => write!(f, "{table}")?,
        Err(error) => write!(f, "No coefficient table: {error}.")?,
    }
    let lines = fit.diagnostics().to_string();
    if !lines.is_empty() {
        write!(f, "\n{lines}")?;
    }
    Ok(())
}

/// `table` with the term groups of `coding`, when the fit has one.
pub(crate) fn grouped(table: Coefficients, coding: Option<&Coding>) -> Result<Coefficients, Error> {
    match coding {
        Some(coding) => Ok(table.with_groups(coding.groups())?),
        None => Ok(table),
    }
}
