//! The columns of a table that [`AttGt::fit`] reads, sorted into the rows of
//! a [`StaggeredPanel`].

use epistat_core::{CaseWeights, CodeOrder, Column, InputError, Panel, Role, Table};
use epistat_linalg::Mat;
use epistat_linalg::design::{Design, Intercept};

use super::AttGt;
use crate::error::Error;
use crate::methods::staggered::StaggeredPanel;

/// The largest integer an `f64` holds exactly, `2^53`.
const EXACT: f64 = 9_007_199_254_740_992.0;

/// The columns of the specification's roles, owned, in panel order: by unit
/// and then period, or in table order for repeated cross-sections.
pub(super) struct Bound {
    unit: Option<Vec<u32>>,
    period: Vec<i64>,
    first_treated: Vec<Option<i64>>,
    outcome: Vec<f64>,
    weights: Option<Vec<f64>>,
    covariates: Option<Mat<f64>>,
    clusters: Option<Vec<u32>>,
    comparison_cohort: Option<Vec<Option<i64>>>,
}

/// The column a required role names, or [`InputError::RoleNotSet`].
fn required<'s>(name: Option<&'s String>, role: &'static str) -> Result<&'s str, InputError> {
    name.map(String::as_str)
        .ok_or(InputError::RoleNotSet { role })
}

/// The rows of an integer role: integer columns as they are, whole `f64`
/// values of at most `2^53` in size, and dates as days since 1970-01-01.
fn integers(role: &Role<'_>, table: &Table<'_>) -> Result<Vec<Option<i64>>, InputError> {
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

/// The values of a role whose nulls were refused.
fn present<T: Copy + Default>(rows: Vec<Option<T>>) -> Vec<T> {
    rows.into_iter().map(Option::unwrap_or_default).collect()
}

impl Bound {
    /// The columns of `spec`'s roles in `table`.
    pub(super) fn read(spec: &AttGt, table: &Table<'_>) -> Result<Self, Error> {
        let period_role = Role::new("period", required(spec.get_period(), "period")?);
        let period = present(integers(&period_role, table)?);
        let first_role = Role::new(
            "first_treated",
            required(spec.get_first_treated(), "first_treated")?,
        )
        .keep_nulls();
        let first_treated = integers(&first_role, table)?;
        let outcome = Role::new("outcome", required(spec.get_outcome(), "outcome")?)
            .numeric(table)?
            .values()
            .to_vec();
        let weights = spec
            .get_weights()
            .map(|name| -> Result<Vec<f64>, InputError> {
                Ok(Role::new("weights", name).numeric(table)?.values().to_vec())
            })
            .transpose()?;
        let covariates = spec
            .get_covariates()
            .map(|terms| Design::build(terms, table, Intercept::Absorbed))
            .transpose()?
            .map(|design| design.into_parts().0);
        let clusters = spec
            .get_cluster()
            .map(|name| -> Result<Vec<u32>, InputError> {
                let coded = Role::new("cluster", name).code(table, *spec.get_cluster_order())?;
                Ok(coded.codes().values().to_vec())
            })
            .transpose()?;
        let comparison_cohort = spec
            .get_comparison_cohort()
            .map(|name| integers(&Role::new("comparison_cohort", name).keep_nulls(), table))
            .transpose()?;
        let unit = spec
            .get_unit()
            .map(|name| -> Result<Vec<u32>, InputError> {
                let coded = Role::new("unit", name).code(table, CodeOrder::Natural)?;
                Ok(coded.codes().values().to_vec())
            })
            .transpose()?;
        let bound = Self {
            unit,
            period,
            first_treated,
            outcome,
            weights,
            covariates,
            clusters,
            comparison_cohort,
        };
        match bound.unit.as_deref() {
            Some(unit) => {
                let order = Panel::sort_order(unit, &bound.period)?;
                bound.sorted(order.as_slice())
            }
            None => Ok(bound),
        }
    }

    /// The columns with row `k` taken from row `order[k]`.
    fn sorted(self, order: &[u32]) -> Result<Self, Error> {
        fn take<T: Clone>(column: &[T], order: &[u32]) -> Vec<T> {
            order
                .iter()
                .map(|&row| column[row as usize].clone())
                .collect()
        }
        let covariates = self
            .covariates
            .map(|x| Mat::from_fn(order.len(), x.ncols(), |i, j| x[(order[i] as usize, j)]));
        Ok(Self {
            unit: self.unit.as_deref().map(|unit| take(unit, order)),
            period: take(&self.period, order),
            first_treated: take(&self.first_treated, order),
            outcome: take(&self.outcome, order),
            weights: self.weights.as_deref().map(|w| take(w, order)),
            covariates,
            clusters: self.clusters.as_deref().map(|c| take(c, order)),
            comparison_cohort: self.comparison_cohort.as_deref().map(|c| take(c, order)),
        })
    }

    /// The view [`AttGt::fit_panel`] takes.
    pub(super) fn view(&self) -> Result<StaggeredPanel<'_>, Error> {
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
            builder = builder.weights(CaseWeights::sampling(weights)?);
        }
        if let Some(covariates) = &self.covariates {
            builder = builder.covariates(covariates.as_ref());
        }
        if let Some(clusters) = &self.clusters {
            builder = builder.clusters(clusters);
        }
        if let Some(cohort) = &self.comparison_cohort {
            builder = builder.comparison_cohort(cohort.as_slice());
        }
        builder.build()
    }
}
