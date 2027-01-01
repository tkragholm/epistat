//! The roles of a cost model read from a table: the outcome, the design built
//! from the terms, the weights and the clusters.

use epistat_core::role::{Role, WeightColumn, Weights};
use epistat_core::{
    CaseWeights, CodeOrder, Coded, Col, Diagnostics, InputError, Missing, Table, WeightKind, check,
};
use epistat_linalg::design::{Design, Intercept, Terms};

use crate::Error;
use crate::data::CostData;

/// The roles a cost model reads, by the names its specification gives.
pub(crate) struct Roles<'s> {
    pub outcome: Option<&'s str>,
    pub weights: Option<&'s Weights>,
    pub cluster: Option<&'s str>,
    pub terms: &'s Terms,
    pub intercept: Intercept,
    pub missing: Missing,
}

/// A table bound to a model's roles: the design and the role columns,
/// borrowed where their type is the one read.
pub(crate) struct Bound<'t> {
    design: Design,
    outcome: Col<'t, f64>,
    weights: Option<WeightColumn<'t>>,
    /// The weights times the resample counts, when there are counts.
    scaled: Option<(Vec<f64>, WeightKind)>,
    clusters: Option<Coded<'t>>,
    names: Vec<String>,
}

/// The rows a fit reads and how many were left out.
pub(crate) struct Kept<'t> {
    table: Option<Table<'t>>,
    counts: Option<Vec<u32>>,
    dropped: usize,
}

impl Roles<'_> {
    /// The columns the roles read.
    pub(crate) fn columns(&self) -> Vec<&str> {
        let mut columns: Vec<&str> = [self.outcome, self.cluster].into_iter().flatten().collect();
        if let Some(weights) = self.weights {
            columns.push(weights.column());
        }
        columns.extend(self.terms.columns());
        columns
    }

    /// The rows of `data` the fit reads: every row under [`Missing::Error`],
    /// where a null is refused when the column is read, and otherwise the
    /// rows without a null in a column the roles read, with their resample
    /// `counts`.
    pub(crate) fn kept<'t>(
        &self,
        data: &Table<'t>,
        counts: Option<&[u32]>,
    ) -> Result<Kept<'t>, Error> {
        Kept::of(data, &self.columns(), self.missing, counts)
    }

    /// The roles read from `table` and the design built from the terms, with
    /// the weights times `counts` when there are counts: frequency weights
    /// without weights of the data, weights of the data's kind otherwise.
    ///
    /// The clusters are coded in the natural order of their labels.
    pub(crate) fn bind<'t>(
        &self,
        table: &Table<'t>,
        counts: Option<&[u32]>,
    ) -> Result<Bound<'t>, Error> {
        let outcome = self
            .outcome
            .ok_or(InputError::RoleNotSet { role: "outcome" })?;
        let outcome = Role::new("outcome", outcome).numeric(table)?;
        let weights = self.weights.map(|w| w.read(table)).transpose()?;
        let scaled = counts.map(|counts| match &weights {
            Some(w) => (
                w.values()
                    .iter()
                    .zip(counts)
                    .map(|(&w, &c)| w * f64::from(c))
                    .collect(),
                w.kind(),
            ),
            None => (
                counts.iter().map(|&c| f64::from(c)).collect(),
                WeightKind::Frequency,
            ),
        });
        let clusters = self
            .cluster
            .map(|name| Role::new("cluster", name).code(table, CodeOrder::Natural))
            .transpose()?;
        let design = Design::build(self.terms, table, self.intercept)?;
        let names = design.names().to_vec();
        Ok(Bound {
            design,
            outcome,
            weights,
            scaled,
            clusters,
            names,
        })
    }
}

impl<'t> Kept<'t> {
    /// The rows of `data` a fit reads from the `columns` its roles name:
    /// every row under [`Missing::Error`], where a null is refused when the
    /// column is read, and otherwise the rows without a null in those
    /// columns, with their resample `counts`.
    pub(crate) fn of(
        data: &Table<'t>,
        columns: &[&str],
        missing: Missing,
        counts: Option<&[u32]>,
    ) -> Result<Self, Error> {
        if let Some(counts) = counts {
            check::same_length("resample counts", data.n_rows(), counts.len())?;
        }
        let none = Self {
            table: None,
            counts: None,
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
        Ok(Self {
            table: Some(data.select_when_read(&rows)?),
            counts: counts.map(|counts| rows.iter().map(|&row| counts[row]).collect()),
            dropped,
        })
    }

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
    /// The engine's view of the bound table, with the coefficient names
    /// `names`, which [`names`](Self::names) gives.
    pub(crate) fn view<'b>(&'b self, names: &'b [&'b str]) -> Result<CostData<'b>, Error> {
        let mut builder = CostData::builder(self.design.x(), self.outcome.values()).names(names);
        match (&self.scaled, &self.weights) {
            (Some((values, kind)), _) => {
                builder = builder.weights(CaseWeights::of_kind(values, *kind)?);
            }
            (None, Some(weights)) => {
                builder = builder.weights(CaseWeights::of_kind(weights.values(), weights.kind())?);
            }
            (None, None) => {}
        }
        if let Some(clusters) = &self.clusters {
            builder = builder.cluster(clusters.codes().values());
        }
        builder.build()
    }

    /// The coefficient names of the design, borrowed.
    /// The coding of the design, for predictions from a new table.
    pub(crate) fn coding(&self) -> &epistat_linalg::design::Coding {
        self.design.coding()
    }

    pub(crate) fn names(&self) -> Vec<&str> {
        self.names.iter().map(String::as_str).collect()
    }
}
