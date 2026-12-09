//! The long person-period table that the trial and clone specifications
//! read: one row per person and period, the columns named by role.

use epistat_core::role::Role;
use epistat_core::{CodeOrder, Panel, Table};

use crate::error::Result;

/// The columns of a person-period table that every trial and clone
/// specification reads.
pub(crate) struct LongPanel {
    /// The person of each row, numbered in the order persons first appear.
    pub(crate) unit: Vec<u32>,
    /// The period of each row.
    pub(crate) period: Vec<i64>,
    /// The treatment in the period.
    pub(crate) treatment: Vec<bool>,
    /// Whether the outcome happens in the period.
    pub(crate) outcome: Vec<bool>,
}

impl LongPanel {
    /// The roles `id`, `period`, `treatment` and `outcome` of `table`.
    ///
    /// The persons are numbered in the order they first appear, so the rows
    /// of each person must be next to each other, ordered by period, which
    /// [`panel`](Self::panel) checks.
    pub(crate) fn read(
        table: &Table<'_>,
        id: &str,
        period: &str,
        treatment: &str,
        outcome: &str,
    ) -> Result<Self> {
        let unit = Role::new("id", id)
            .code(table, CodeOrder::FirstSeen)?
            .codes()
            .values()
            .to_vec();
        Ok(Self {
            unit,
            period: crate::bind::whole_numbers(table, "period", period)?,
            treatment: binary(table, "treatment", treatment)?,
            outcome: binary(table, "outcome", outcome)?,
        })
    }

    /// The person and period of each row as a panel.
    ///
    /// # Errors
    ///
    /// An input error when the rows of a person are not next to each other
    /// in increasing period, or a person has a period twice.
    pub(crate) fn panel(&self) -> Result<Panel<'_>> {
        Ok(Panel::new(&self.unit, &self.period)?)
    }

    /// The first row of each person and the row after the last, in order.
    pub(crate) fn person_starts(&self) -> Vec<usize> {
        let n = self.unit.len();
        let mut starts: Vec<usize> = (0..n)
            .filter(|&i| i == 0 || self.unit[i] != self.unit[i - 1])
            .collect();
        starts.push(n);
        starts
    }
}

/// The binary column `name` of `table`, read by the role `role`.
pub(crate) fn binary(table: &Table<'_>, role: &'static str, name: &str) -> Result<Vec<bool>> {
    Ok(Role::new(role, name).binary(table)?.values().to_vec())
}
