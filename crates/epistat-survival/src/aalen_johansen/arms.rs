//! The table form of [`cell_incidences`](super::engine::cell_incidences):
//! the cumulative incidence of two arms, overall or in each level of a
//! column, with the cluster bootstrap of both arms and of their difference.

use core::fmt;

use epistat_core::role::Role;
use epistat_core::{
    Bootstrap, CodeOrder, Diagnostics, Estimator, FitError, Fitted, Glance, Horizon, Level,
    Missing, Table,
};
use epistat_inference::interval::{Percentile, percentile};

use super::engine::{BootstrapOptions, RowWindows, cell_incidences};
use super::{CellIncidence, Draw};
use crate::bind::{self, Kept, Roles};
use crate::error::{Error, Result};
use crate::surv::Surv;
use crate::timefix::TimeFix;

epistat_core::spec! {
    /// The Aalen-Johansen cumulative incidence of a cause in an exposed and
    /// a comparator arm at each horizon, with percentile intervals of both
    /// arms and of their difference from a bootstrap of the clusters,
    /// overall or in each level of `by`.
    ///
    /// [`fit`](Self::fit) reads the table as
    /// [`engine::aalen_johansen::cell_incidences`](crate::engine::aalen_johansen::cell_incidences)
    /// takes it, one cell per level of `by` or one of every row, and gives an
    /// [`ArmIncidenceFit`]. Every other nonzero status is a competing event.
    /// Each replicate draws Dirichlet weights over the clusters of a cell;
    /// see [`Draw`] for how the cells share them.
    #[derive(Clone, Debug, PartialEq)]
    pub struct ArmIncidence {
        required {
            /// The outcome: the exit time and the status, without an entry
            /// time.
            surv / get_surv: Surv, r "formula";
            /// The column of the arm, true or 1 for the exposed.
            exposure / get_exposure: String as into, r _;
            /// The column of the clusters the bootstrap draws, such as the
            /// family.
            cluster / get_cluster: String as into, r "cluster";
            /// The horizons, in any order.
            horizons / get_horizons: Vec<Horizon> as list, r "times";
            /// The number of replicates and the root seed.
            bootstrap / get_bootstrap: Bootstrap, r _;
        }
        optional {
            /// The event code whose incidence is estimated.
            cause / get_cause: u32 = 1, r _;
            /// How the cells draw the cluster weights.
            draw / get_draw: Draw = Draw::PerCell, r _;
            /// The level of the percentile intervals, R's type 7 quantiles
            /// of the replicates.
            level / get_level: Level = Level::P95, r _;
            /// The rule that makes times equal when they differ by rounding
            /// error.
            timefix / get_timefix: TimeFix = TimeFix::default(), r "timefix";
            /// What a null in a column a role reads does.
            missing / get_missing: Missing = Missing::Error, r _;
            /// The order in which the levels of `by` and the clusters are
            /// numbered.
            code_order / get_code_order: CodeOrder = CodeOrder::Natural, r _;
        }
        maybe {
            /// The column whose levels are the cells.
            by / get_by: String as into, r _;
        }
    }
}

impl ArmIncidence {
    fn fit_table(&self, data: &Table<'_>) -> Result<ArmIncidenceFit> {
        let roles = Roles {
            surv: Some(self.get_surv()),
            cluster: Some(self.get_cluster().as_str()),
            order: *self.get_code_order(),
            ..Roles::default()
        };
        let mut columns = roles.columns();
        columns.push(self.get_exposure().as_str());
        columns.extend(self.get_by().map(String::as_str));
        columns.sort_unstable();
        columns.dedup();
        let kept = Kept::rows(data, &columns, *self.get_missing(), None)?;
        let table = kept.table(data);
        let bound = bind::bind(&roles, table, None)?;
        let surv = bound.data()?;
        let times = bind::horizon_times(self.get_horizons(), bound.unit())?;
        let exposed = Role::new("exposure", self.get_exposure())
            .binary(table)?
            .into_values();
        let n = table.n_rows();
        let row_count = u32::try_from(n)
            .map_err(|_| Error::value("the bootstrap takes at most u32::MAX rows"))?;
        let (cells, labels) = match self.get_by() {
            None => (
                RowWindows::new((0..row_count).collect(), vec![0, row_count], n, "cells")?,
                vec!["all".to_owned()],
            ),
            Some(by) => {
                let coded = Role::new("by", by).code(table, *self.get_code_order())?;
                let k = coded.n_codes();
                let mut members: Vec<Vec<u32>> = vec![Vec::new(); k];
                for (row, &code) in (0..row_count).zip(coded.codes().values()) {
                    members[code as usize].push(row);
                }
                let mut offsets = Vec::with_capacity(k + 1);
                offsets.push(0_u32);
                let mut rows = Vec::with_capacity(n);
                for m in &members {
                    rows.extend_from_slice(m);
                    offsets.push(u32::try_from(rows.len()).unwrap_or(u32::MAX));
                }
                let labels = (0..k)
                    .map(|c| {
                        u32::try_from(c)
                            .ok()
                            .and_then(|c| coded.label(c))
                            .map_or_else(String::new, |l| l.to_string())
                    })
                    .collect();
                (RowWindows::new(rows, offsets, n, "cells")?, labels)
            }
        };
        let estimates = cell_incidences(
            &surv,
            &exposed,
            &cells,
            *self.get_bootstrap(),
            &times,
            *self.get_cause(),
            &BootstrapOptions {
                draw: *self.get_draw(),
                timefix: *self.get_timefix(),
            },
        )?;
        let level = *self.get_level();
        let mut rows = Vec::with_capacity(estimates.len() * times.len());
        for (label, cell) in labels.iter().zip(&estimates) {
            let [on, off] = cell.draws();
            for (a, &time) in times.iter().enumerate() {
                let point = cell.arms()[a];
                let interval = |draws: &mut Vec<f64>| -> Result<(Option<f64>, Option<f64>)> {
                    if draws.is_empty() {
                        return Ok((None, None));
                    }
                    let i = percentile(draws, level, Percentile::Type7)?;
                    Ok((i.lower, i.upper))
                };
                let (mut d_on, mut d_off) = match (on.get(a), off.get(a)) {
                    (Some(on), Some(off)) => (on.clone(), off.clone()),
                    _ => (Vec::new(), Vec::new()),
                };
                let mut d_diff: Vec<f64> = d_on.iter().zip(&d_off).map(|(e, c)| e - c).collect();
                rows.push(ArmIncidenceRow {
                    cell: label.clone(),
                    time,
                    exposed: point.map(|p| p[0]),
                    comparator: point.map(|p| p[1]),
                    difference: point.map(|p| p[0] - p[1]),
                    exposed_interval: interval(&mut d_on)?,
                    comparator_interval: interval(&mut d_off)?,
                    difference_interval: interval(&mut d_diff)?,
                    beyond_horizon: cell.horizon().is_some_and(|h| time > h),
                });
            }
        }
        let mut diagnostics = Diagnostics::default();
        kept.record(&mut diagnostics);
        Ok(ArmIncidenceFit {
            cells: estimates,
            labels,
            rows,
            level,
            n_rows: data.n_rows(),
            n_used: n,
            diagnostics,
        })
    }
}

impl Estimator for ArmIncidence {
    type Fit = ArmIncidenceFit;
    type Error = Error;

    /// The incidences of `data` and their bootstrap.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] for a column that is missing, of the wrong kind
    /// or null, a horizon in a unit the outcome does not state, and the
    /// errors of
    /// [`engine::aalen_johansen::cell_incidences`](crate::engine::aalen_johansen::cell_incidences).
    fn fit(
        &self,
        data: &Table<'_>,
    ) -> core::result::Result<ArmIncidenceFit, FitError<ArmIncidenceFit, Error>> {
        Ok(self.fit_table(data)?)
    }

    /// Refused: the fit is a bootstrap already.
    fn fit_resampled(
        &self,
        _data: &Table<'_>,
        _counts: &[u32],
    ) -> core::result::Result<ArmIncidenceFit, FitError<ArmIncidenceFit, Error>> {
        Err(Error::unsupported(
            "fit_resampled",
            "the arm incidences carry their own cluster bootstrap and are not resampled again",
        )
        .into())
    }
}

/// One cell at one horizon of an [`ArmIncidenceFit`].
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct ArmIncidenceRow {
    /// The label of the cell's level of `by`, `all` without it.
    pub cell: String,
    /// The horizon, in the data's unit.
    pub time: f64,
    /// The cumulative incidence of the exposed arm, `None` when an arm has
    /// no row or no row of the cell has the cause.
    pub exposed: Option<f64>,
    /// The cumulative incidence of the comparator arm.
    pub comparator: Option<f64>,
    /// Exposed minus comparator.
    pub difference: Option<f64>,
    /// The percentile limits of the exposed arm, `None` for a cell the
    /// bootstrap cannot estimate.
    pub exposed_interval: (Option<f64>, Option<f64>),
    /// The percentile limits of the comparator arm.
    pub comparator_interval: (Option<f64>, Option<f64>),
    /// The percentile limits of the difference.
    pub difference_interval: (Option<f64>, Option<f64>),
    /// Whether the horizon is after the last time both arms of the cell are
    /// observed, where the incidences are extrapolated.
    pub beyond_horizon: bool,
}

/// The incidences of two arms and their bootstrap, made by
/// [`ArmIncidence`].
#[derive(Clone, Debug)]
pub struct ArmIncidenceFit {
    cells: Vec<CellIncidence>,
    labels: Vec<String>,
    rows: Vec<ArmIncidenceRow>,
    level: Level,
    n_rows: usize,
    n_used: usize,
    diagnostics: Diagnostics,
}

impl ArmIncidenceFit {
    /// One row per cell and horizon, the cells in the order of
    /// [`labels`](Self::labels) and the horizons in the order given.
    #[must_use]
    pub fn rows(&self) -> &[ArmIncidenceRow] {
        &self.rows
    }

    /// The label of each cell.
    #[must_use]
    pub fn labels(&self) -> &[String] {
        &self.labels
    }

    /// Each cell as the engine form gives it, with the draws of both arms.
    #[must_use]
    pub fn cells(&self) -> &[CellIncidence] {
        &self.cells
    }

    /// The level of the intervals.
    #[must_use]
    pub const fn level(&self) -> Level {
        self.level
    }
}

impl Fitted for ArmIncidenceFit {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        Glance::new(self.n_rows, self.n_used)
    }

    /// One row per cell, horizon and quantity (`exposed`, `comparator`,
    /// `difference`): `cell`, `time`, `quantity`, `estimate`, `lower`,
    /// `upper` and `beyond_horizon`.
    fn to_table(&self) -> Table<'static> {
        let mut cell = Vec::new();
        let mut time = Vec::new();
        let mut quantity = Vec::new();
        let mut estimate = Vec::new();
        let mut lower = Vec::new();
        let mut upper = Vec::new();
        let mut beyond = Vec::new();
        for row in &self.rows {
            for (name, value, interval) in [
                ("exposed", row.exposed, row.exposed_interval),
                ("comparator", row.comparator, row.comparator_interval),
                ("difference", row.difference, row.difference_interval),
            ] {
                cell.push(row.cell.clone());
                time.push(row.time);
                quantity.push(name.to_owned());
                estimate.push(value);
                lower.push(interval.0);
                upper.push(interval.1);
                beyond.push(row.beyond_horizon);
            }
        }
        Table::builder()
            .col("cell", cell)
            .col("time", time)
            .col("quantity", quantity)
            .col("estimate", estimate)
            .col("lower", lower)
            .col("upper", upper)
            .col("beyond_horizon", beyond)
            .build()
            .expect("the columns have one length and distinct names")
    }
}

impl fmt::Display for ArmIncidenceFit {
    /// The difference in each cell at each horizon with its interval.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Cumulative incidence of two arms, cluster bootstrap, {} intervals",
            self.level
        )?;
        let show = |v: Option<f64>| v.map_or_else(|| "NA".to_owned(), |v| format!("{v:.4}"));
        for row in &self.rows {
            write!(
                f,
                "\n  {} at {}: {} - {} = {} ({}, {})",
                row.cell,
                row.time,
                show(row.exposed),
                show(row.comparator),
                show(row.difference),
                show(row.difference_interval.0),
                show(row.difference_interval.1),
            )?;
        }
        if !self.diagnostics.is_clean() {
            write!(f, "\n{}", self.diagnostics)?;
        }
        Ok(())
    }
}
