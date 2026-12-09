//! The roles of a model read from a table, and the design built from its
//! terms: what every model's `fit` does before its engine runs.

use epistat_core::role::{Role, WeightColumn, Weights};
use epistat_core::{
    CaseWeights, CodeOrder, Col, Column, Diagnostics, FitError, FitPolicy, Fitted, InputError,
    Table, WeightKind,
};
use epistat_inference::Clusters;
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
        builder = builder.case_weights(CaseWeights::of_kind(weights, bound.weight_kind)?);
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
        *self.diagnostics_mut() = diagnostics.with_accepted(policy.into());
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
