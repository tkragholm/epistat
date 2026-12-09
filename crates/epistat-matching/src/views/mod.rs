//! The input views of the two matching tasks: [`TreatmentData`] for
//! treatment-group matching and [`RiskSetCohort`] for risk-set matching.
//!
//! A view takes the caller's columns ([`Col`]) by name, each once, and checks
//! them when it is built. Ids and categories are any [`Label`]; the ids are
//! coded once, in the order the view's [`IdOrder`] names: by default numbers
//! by value and text by its bytes, so that integer ids 9 and 10 are in that
//! order, or with [`IdOrder::Text`] by the text of each id, `"10"` before
//! `"9"`. Dates name their epoch
//! ([`DateCol::unix_days`], [`DateCol::sas_days`], [`DateCol::dates`]). Inside, a view holds the engine's
//! columnar [`Cohort`] and the order of its ids, which the matchers read.
//!
//! What a column is used for, an exact key, a caliper, a covariate, comes
//! from the options of a match and not from the view, so a column used as an
//! exact key and as a balance covariate is entered once.
//! [`TreatmentData::column_kind`] and [`TreatmentData::check_exact_key`], and
//! the same on [`RiskSetCohort`], are the checks of a named column against
//! the data, which refuse a name the data do not have with the names they
//! do have.

mod col;
mod risk_set;
mod treatment;

pub use col::{DateCol, Label, LabelColumn, UnixDays};
pub use epistat_core::Col;
pub use risk_set::{Residence, RiskSetCohort, RiskSetCohortBuilder, SpellEnd};
pub use treatment::{TreatmentData, TreatmentDataBuilder};

use std::collections::HashSet;
use std::fmt;

use epistat_core::{Codes, Day};
use serde::{Deserialize, Serialize};

use crate::Error;
use crate::cohort::{Cohort, CohortBuilder};
use crate::matching::MatchingRecord;
use crate::role_transition::IdRanks;
use col::{Labels, OutOfRange};

/// What a column of a view holds.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColumnKind {
    /// Numbers: a covariate, a caliper field, a score or a weight.
    Numeric,
    /// Labels: a covariate as indicators, an exact or antiexact key.
    Categorical,
    /// Dates, for a constraint within days.
    Date,
}

impl ColumnKind {
    /// The kind as a lower-case word.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Numeric => "numeric",
            Self::Categorical => "categorical",
            Self::Date => "date",
        }
    }
}

impl fmt::Display for ColumnKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// The order in which a view numbers its ids. Cases are taken, pools are
/// scanned and ties between equally good controls are broken in this order,
/// so it can change which controls a case gets, never whether the match
/// depends on the order of the rows.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IdOrder {
    /// Integer ids by value and text ids by their bytes.
    #[default]
    Natural,
    /// The bytes of each id's text, integers written in decimal, so that the
    /// id 10 comes before 9. The order of epistat-matching before 0.4.
    Text,
}

/// How an exact key treats a row without a value.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExactMissing {
    /// A null is not a value: a key with a null is refused before matching.
    #[default]
    Refuse,
    /// A null is a level of its own, so a null matches a null
    /// (`missing_as_level()`).
    OwnLevel,
}

/// A column of a view: its name, its kind and its first null.
#[derive(Clone, Debug)]
struct Column {
    name: String,
    kind: ColumnKind,
    first_null: Option<usize>,
}

/// What both views hold: the ids, the named columns and the engine's cohort.
#[derive(Debug)]
struct Columns {
    named: Vec<Column>,
    cohort: Cohort,
    order: IdRanks,
}

impl Columns {
    fn column(&self, name: &str) -> Result<&Column, Error> {
        self.named
            .iter()
            .find(|column| column.name == name)
            .ok_or_else(|| Error::UnknownColumn {
                name: name.to_string(),
                known: self.named.iter().map(|c| c.name.clone()).collect(),
            })
    }

    fn check_exact_key(&self, name: &str, missing: ExactMissing) -> Result<(), Error> {
        let column = self.column(name)?;
        if column.kind != ColumnKind::Categorical {
            return Err(Error::WrongColumnKind {
                name: name.to_string(),
                expected: ColumnKind::Categorical,
                found: column.kind,
            });
        }
        match (missing, column.first_null) {
            (ExactMissing::Refuse, Some(row)) => Err(Error::NullKey {
                column: name.to_string(),
                row,
                id: self.id(row),
            }),
            _ => Ok(()),
        }
    }

    fn id(&self, row: usize) -> String {
        self.cohort
            .row(row)
            .and_then(|record| self.cohort.label(record.id()))
            .unwrap_or_default()
            .to_string()
    }
}

/// The columns of a view as they are added, read and checked one at a time.
/// The first error is kept and returned by `build`.
struct Pending {
    ids: Vec<String>,
    /// The code of each id in the order of the labels' `Ord`, numbers by
    /// value and text by its bytes.
    natural: Vec<u32>,
    order: IdOrder,
    columns: Vec<Column>,
    numeric: Vec<(String, Vec<Option<f64>>)>,
    categorical: Vec<(String, Vec<Option<String>>)>,
    dates: Vec<(String, Vec<Option<Day>>)>,
    error: Option<Error>,
}

impl Pending {
    /// The ids, checked and coded once.
    fn new<L: Label>(ids: &[L]) -> Self {
        let mut pending = Self {
            ids: Vec::new(),
            natural: Vec::new(),
            order: IdOrder::Natural,
            columns: Vec::new(),
            numeric: Vec::new(),
            categorical: Vec::new(),
            dates: Vec::new(),
            error: None,
        };
        match code_ids(ids) {
            Ok((text, natural)) => {
                pending.ids = text;
                pending.natural = natural;
            }
            Err(error) => pending.error = Some(error),
        }
        pending
    }

    fn len(&self) -> usize {
        self.ids.len()
    }

    fn fail(&mut self, error: Error) {
        if self.error.is_none() {
            self.error = Some(error);
        }
    }

    /// Records a column by name, refusing a name already taken and a column
    /// of another length than the ids.
    fn name(&mut self, name: &str, kind: ColumnKind, len: usize, first_null: Option<usize>) {
        if self.error.is_some() {
            return;
        }
        if self.columns.iter().any(|column| column.name == name) {
            self.fail(Error::DuplicateColumn {
                column: name.to_string(),
            });
        } else if len != self.len() {
            self.fail(length(name, len, self.len()));
        } else {
            self.columns.push(Column {
                name: name.to_string(),
                kind,
                first_null,
            });
        }
    }

    fn numeric(&mut self, name: &str, values: &Col<'_, f64>) {
        if self.error.is_some() {
            return;
        }
        let n = values.len().min(self.len());
        let read: Vec<Option<f64>> = (0..n).map(|row| values.get(row)).collect();
        if let Some(row) = read.iter().position(|v| v.is_some_and(|v| !v.is_finite())) {
            return self.fail(Error::NonFiniteValue {
                column: name.to_string(),
                row,
                id: self.ids[row].clone(),
            });
        }
        let first_null = read.iter().position(Option::is_none);
        self.name(name, ColumnKind::Numeric, values.len(), first_null);
        self.numeric.push((name.to_string(), read));
    }

    fn categorical<L: Label>(&mut self, name: &str, values: &Labels<'_, L>) {
        if self.error.is_some() {
            return;
        }
        let n = values.len().min(self.len());
        let read: Vec<Option<L>> = (0..n).map(|row| values.get(row)).collect();
        let present: Vec<L> = read.iter().flatten().cloned().collect();
        if let Err(error) = distinct_text(name, &present) {
            return self.fail(error);
        }
        let first_null = read.iter().position(Option::is_none);
        self.name(name, ColumnKind::Categorical, values.len(), first_null);
        let text = read
            .into_iter()
            .map(|value| value.map(|label| label.to_string()))
            .collect();
        self.categorical.push((name.to_string(), text));
    }

    fn date(&mut self, name: &str, values: &DateCol<'_>) {
        if self.error.is_some() {
            return;
        }
        match read_days(name, values, self.len()) {
            Ok(days) => {
                let first_null = days.iter().position(Option::is_none);
                self.name(name, ColumnKind::Date, values.len(), first_null);
                self.dates.push((name.to_string(), days));
            }
            Err(error) => self.fail(error),
        }
    }

    /// A date column of the view's own, read but not named: birth, death,
    /// the index date and the like.
    fn own_dates(&mut self, name: &str, values: &DateCol<'_>) -> Vec<Option<Day>> {
        if self.error.is_some() {
            return Vec::new();
        }
        match read_days(name, values, self.len()) {
            Ok(days) if days.len() == self.len() => days,
            Ok(days) => {
                self.fail(length(name, days.len(), self.len()));
                Vec::new()
            }
            Err(error) => {
                self.fail(error);
                Vec::new()
            }
        }
    }

    /// The columns into the engine's cohort, with the given birth dates.
    fn build(
        self,
        birth: Vec<Day>,
        finish: impl FnOnce(CohortBuilder) -> CohortBuilder,
    ) -> Result<Columns, Error> {
        if let Some(error) = self.error {
            return Err(error);
        }
        let ranks = match self.order {
            IdOrder::Natural => self.natural,
            IdOrder::Text => Codes::from_labels(&self.ids)?.into_parts().0,
        };
        let mut builder = Cohort::builder_ranked(&self.ids, &ranks, birth);
        for (name, values) in &self.numeric {
            builder = builder.numeric_field_and_covariate(name.clone(), values.iter().copied());
        }
        for (name, values) in &self.categorical {
            builder = builder
                .stratum(name.clone(), values.iter().map(Option::as_deref))
                .categorical_covariate(name.clone(), values.iter().map(Option::as_deref));
        }
        for (name, values) in &self.dates {
            #[expect(
                clippy::cast_precision_loss,
                reason = "a Day is within 2^40 days of the epoch, exact in an f64"
            )]
            let days = values
                .iter()
                .map(|day| day.map(|day| day.unix_days() as f64));
            builder = builder.numeric(name.clone(), days);
        }
        let cohort = finish(builder).build()?;
        let order = IdRanks::from_ranks(&ranks);
        Ok(Columns {
            named: self.columns,
            cohort,
            order,
        })
    }
}

/// The text of each id and its code, its position among the labels in the
/// order of their `Ord`: numbers by value, text by its bytes.
///
/// # Errors
///
/// [`InputError::Empty`] for no ids, [`Error::TooManyUnits`] for more than
/// `u32::MAX`, [`Error::DuplicateIdRows`] for an id on two rows and
/// [`Error::AmbiguousLabel`] for two ids that print alike.
fn code_ids<L: Label>(ids: &[L]) -> Result<(Vec<String>, Vec<u32>), Error> {
    epistat_core::check::non_empty("ids", ids.len())?;
    if u32::try_from(ids.len()).is_err() {
        return Err(Error::TooManyUnits);
    }
    let codes = Codes::from_labels(ids)?;
    if codes.n_codes() < ids.len() {
        let mut first = vec![usize::MAX; codes.n_codes()];
        for (row, &code) in codes.codes().iter().enumerate() {
            let seen = &mut first[code as usize];
            if *seen != usize::MAX {
                return Err(Error::DuplicateIdRows {
                    id: ids[row].to_string(),
                    first: *seen,
                    row,
                });
            }
            *seen = row;
        }
    }
    distinct_text("ids", codes.labels())?;
    let text: Vec<String> = ids.iter().map(ToString::to_string).collect();
    Ok((text, codes.into_parts().0))
}

/// Refuses two distinct labels that print alike, which the engine, reading
/// labels as text, would take for one.
fn distinct_text<L: Label>(column: &str, labels: &[L]) -> Result<(), Error> {
    let mut sorted = labels.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    let mut seen = HashSet::with_capacity(sorted.len());
    for label in &sorted {
        let text = label.to_string();
        if !seen.insert(text.clone()) {
            return Err(Error::AmbiguousLabel {
                column: column.to_string(),
                text,
            });
        }
    }
    Ok(())
}

fn length(column: &str, found: usize, expected: usize) -> Error {
    Error::ColumnLength {
        column: column.to_string(),
        found,
        expected,
    }
}

/// The days of a date column, which must have `n` rows.
fn read_days(name: &str, values: &DateCol<'_>, n: usize) -> Result<Vec<Option<Day>>, Error> {
    if values.len() != n {
        return Err(length(name, values.len(), n));
    }
    (0..n)
        .map(|row| {
            values.day(row).map_err(|OutOfRange| Error::DateOutOfRange {
                column: name.to_string(),
                row,
            })
        })
        .collect()
}

/// The day, refused when it is outside the days the engine holds, those of
/// an `i32` count since 1970-01-01.
fn engine_day(column: &str, row: usize, day: Day) -> Result<Day, Error> {
    match day.unix_days_i32() {
        Some(_) => Ok(day),
        None => Err(Error::DateOutOfRange {
            column: column.to_string(),
            row,
        }),
    }
}

/// A column of days, each checked with [`engine_day`].
fn engine_days(column: &str, days: &[Option<Day>]) -> Result<Vec<Option<Day>>, Error> {
    days.iter()
        .enumerate()
        .map(|(row, day)| day.map(|day| engine_day(column, row, day)).transpose())
        .collect()
}

#[cfg(test)]
mod tests;
