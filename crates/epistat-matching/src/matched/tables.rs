//! The columns of a [`Matched`]: one row per unit, per unit and set, and per
//! pair, written to CSV or, with the `arrow` feature, to an Arrow record
//! batch, with the rows replaced by the caller's labels.

use std::collections::HashMap;
use std::fmt::Display;
use std::io::{self, Write};

use epistat_core::column::{DateCol, TextCol};

use super::{MatchKind, MatchRole, Matched, normalized};
use crate::Error;

/// One row per matched unit and role, as `match_data()`: columns of equal
/// length, ordered by the codes of the ids (the sorted labels) and, for a
/// person who is both a control and a case, the focal row first. Units in no
/// set, and units of weight 0, are left out.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct UnitTable {
    row: Vec<u32>,
    role: Vec<MatchRole>,
    set: Vec<Option<u32>>,
    weight: Vec<f64>,
    weight_normalized: Vec<f64>,
    distance: Option<Vec<f64>>,
}

impl UnitTable {
    /// The unit's row in the caller's columns.
    #[must_use]
    pub fn row(&self) -> &[u32] {
        &self.row
    }

    /// Its role.
    #[must_use]
    pub fn role(&self) -> &[MatchRole] {
        &self.role
    }

    /// The set, subclass or stratum it is in; `None` with replacement,
    /// where a unit can be in several, as `match_data()` drops `subclass`
    /// then.
    #[must_use]
    pub fn set(&self) -> &[Option<u32>] {
        &self.set
    }

    /// The raw weight, as `matchit(normalize = FALSE)`: for pairs 1 for a
    /// focal unit and the sum over its sets of 1/m for a unit of the other
    /// group, m the units matched to the set's focal unit; for subclasses
    /// and strata the method's weight for the estimand.
    #[must_use]
    pub fn weight(&self) -> &[f64] {
        &self.weight
    }

    /// The weight rescaled to a mean of 1 in each role, as `match_data()`
    /// gives it by default.
    #[must_use]
    pub fn weight_normalized(&self) -> &[f64] {
        &self.weight_normalized
    }

    /// The unit's score, `match_data()`'s `distance`, when the match had
    /// one score per unit.
    #[must_use]
    pub fn distance(&self) -> Option<&[f64]> {
        self.distance.as_deref()
    }
}

/// One row per unit and set, as `get_matches()`: each set's focal unit with
/// weight 1, then its controls in the order drawn with weight 1/m. A control
/// drawn for several sets has a row in each.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct LongTable {
    row: Vec<u32>,
    set: Vec<u32>,
    role: Vec<MatchRole>,
    weight: Vec<f64>,
    pass: Vec<u16>,
    index_day: Option<Vec<i64>>,
    later_index_day: Option<Vec<Option<i64>>>,
}

impl LongTable {
    /// The unit's row in the caller's columns.
    #[must_use]
    pub fn row(&self) -> &[u32] {
        &self.row
    }

    /// The set, from 0, in the order made.
    #[must_use]
    pub fn set(&self) -> &[u32] {
        &self.set
    }

    /// The unit's role in the set.
    #[must_use]
    pub fn role(&self) -> &[MatchRole] {
        &self.role
    }

    /// The unit's weight in the set.
    #[must_use]
    pub fn weight(&self) -> &[f64] {
        &self.weight
    }

    /// The pass that made the set, from 0.
    #[must_use]
    pub fn pass(&self) -> &[u16] {
        &self.pass
    }

    /// Risk-set matching: the set's index date, in days since 1970-01-01.
    #[must_use]
    pub fn index_day(&self) -> Option<&[i64]> {
        self.index_day.as_deref()
    }

    /// Risk-set matching: for a control that becomes a case of the cohort
    /// after the set's date, that later index date, as incidence-density
    /// sampling allows; `None` for the focal row and other controls.
    #[must_use]
    pub fn later_index_day(&self) -> Option<&[Option<i64>]> {
        self.later_index_day.as_deref()
    }
}

/// One row per pair, in the order drawn: columns of equal length.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PairTable {
    focal: Vec<u32>,
    control: Vec<u32>,
    set: Vec<u32>,
    pass: Vec<u16>,
    index_day: Option<Vec<i64>>,
}

impl PairTable {
    /// The focal unit's row.
    #[must_use]
    pub fn focal(&self) -> &[u32] {
        &self.focal
    }

    /// The row of the unit matched to it: a control, or a treated unit when
    /// the untreated are focal, under the ATC.
    #[must_use]
    pub fn control(&self) -> &[u32] {
        &self.control
    }

    /// The set's number.
    #[must_use]
    pub fn set(&self) -> &[u32] {
        &self.set
    }

    /// The pass that made the pair, from 0.
    #[must_use]
    pub fn pass(&self) -> &[u16] {
        &self.pass
    }

    /// Risk-set matching: the date the control was drawn on, which is the
    /// case's index date, in days since 1970-01-01.
    #[must_use]
    pub fn index_day(&self) -> Option<&[i64]> {
        self.index_day.as_deref()
    }
}

macro_rules! table_len {
    ($table:ty, $first:ident) => {
        impl $table {
            /// The number of rows.
            #[must_use]
            pub const fn len(&self) -> usize {
                self.$first.len()
            }

            /// Whether there are no rows.
            #[must_use]
            pub const fn is_empty(&self) -> bool {
                self.$first.is_empty()
            }
        }
    };
}

table_len!(UnitTable, row);

impl UnitTable {
    /// The table as one owned core table, with the columns `row`, `role`
    /// (`treated`, `control` or `case`), `set` (null with replacement),
    /// `weight`, `weight_normalized` and, when the match had one score per
    /// unit, `distance`.
    #[must_use]
    #[expect(
        clippy::missing_panics_doc,
        reason = "the columns are built here with one length and distinct names"
    )]
    pub fn to_table(&self) -> epistat_core::Table<'static> {
        let role: Vec<&'static str> = self
            .role
            .iter()
            .map(|role| match role {
                MatchRole::Treated => "treated",
                MatchRole::Control => "control",
                MatchRole::Case => "case",
            })
            .collect();
        let mut table = epistat_core::Table::builder()
            .col("row", self.row.clone())
            .col("role", role)
            .col("set", self.set.clone())
            .col("weight", self.weight.clone())
            .col("weight_normalized", self.weight_normalized.clone());
        if let Some(distance) = &self.distance {
            table = table.col("distance", distance.clone());
        }
        table
            .build()
            .expect("the columns of a unit table have one length and distinct names")
    }
}
table_len!(LongTable, row);
table_len!(PairTable, focal);

impl Matched {
    /// One row per matched unit and role, as `match_data()`.
    #[must_use]
    pub fn unit_table(&self) -> UnitTable {
        let units = self.unit_rows();
        let weight_normalized = normalized(&units, self.focal_role);
        UnitTable {
            row: units.iter().map(|unit| unit.row).collect(),
            role: units.iter().map(|unit| unit.role).collect(),
            set: units.iter().map(|unit| unit.set).collect(),
            weight: units.iter().map(|unit| unit.weight).collect(),
            weight_normalized,
            distance: self.distance.as_ref().map(|distance| {
                units
                    .iter()
                    .map(|unit| distance[unit.row as usize])
                    .collect()
            }),
        }
    }

    /// One row per unit and set, as `get_matches()`. For subclasses and
    /// strata, which `get_matches()` does not take, one row per unit in a
    /// subclass with its weight, as [`Self::unit_table`].
    ///
    /// The focal unit of a set comes first, then its controls in the order
    /// `get_matches()` lists them: going through the sets in order and each
    /// set's controls in the order they were assigned, a control takes its
    /// place from the first time it is met. Without replacement that is the
    /// order of assignment. With replacement a control that an earlier set
    /// used comes before one that is new to this set.
    #[must_use]
    pub fn long_table(&self) -> LongTable {
        if self.kind != MatchKind::Pairs {
            let units = self.unit_rows();
            return LongTable {
                row: units.iter().map(|unit| unit.row).collect(),
                set: units.iter().map(|unit| unit.set.unwrap_or(0)).collect(),
                role: units.iter().map(|unit| unit.role).collect(),
                weight: units.iter().map(|unit| unit.weight).collect(),
                pass: vec![0; units.len()],
                index_day: None,
                later_index_day: None,
            };
        }
        let weights = self.pair_weights();
        let n = self.n_sets() + self.controls.len();
        let mut table = LongTable {
            row: Vec::with_capacity(n),
            set: Vec::with_capacity(n),
            role: Vec::with_capacity(n),
            weight: Vec::with_capacity(n),
            pass: Vec::with_capacity(n),
            index_day: self.set_index_day.as_ref().map(|_| Vec::with_capacity(n)),
            later_index_day: self.later_index_day.as_ref().map(|_| Vec::with_capacity(n)),
        };
        // The rank of each control row: the order in which the sets, in
        // order and each in assignment order, first meet it.
        let mut first_met: HashMap<u32, usize> = HashMap::new();
        for set in self.sets() {
            for &row in set.controls {
                let next = first_met.len();
                first_met.entry(row).or_insert(next);
            }
        }
        let mut slot = 0;
        let mut controls: Vec<(u32, usize)> = Vec::new();
        for set in self.sets() {
            let day = self
                .set_index_day
                .as_ref()
                .map(|days| days[set.set as usize]);
            controls.clear();
            controls.extend(
                set.controls
                    .iter()
                    .enumerate()
                    .map(|(k, &row)| (row, slot + k)),
            );
            controls.sort_by_key(|&(row, _)| first_met[&row]);
            slot += set.controls.len();
            let members = std::iter::once((set.focal, None))
                .chain(controls.iter().map(|&(row, slot)| (row, Some(slot))));
            for (row, control_slot) in members {
                table.row.push(row);
                table.set.push(set.set);
                table.role.push(if control_slot.is_none() {
                    self.focal_role
                } else {
                    self.other_role
                });
                table
                    .weight
                    .push(control_slot.map_or(1.0, |slot| weights[slot]));
                table.pass.push(set.pass);
                if let (Some(out), Some(day)) = (&mut table.index_day, day) {
                    out.push(day);
                }
                if let (Some(out), Some(later)) =
                    (&mut table.later_index_day, &self.later_index_day)
                {
                    out.push(control_slot.and_then(|slot| later[slot]));
                }
            }
        }
        table
    }

    /// One row per pair, in the order drawn; `None` for a match that makes
    /// no pairs.
    #[must_use]
    pub fn pair_table(&self) -> Option<PairTable> {
        if self.kind != MatchKind::Pairs {
            return None;
        }
        let n = self.controls.len();
        let mut table = PairTable {
            focal: Vec::with_capacity(n),
            control: Vec::with_capacity(n),
            set: Vec::with_capacity(n),
            pass: Vec::with_capacity(n),
            index_day: self.set_index_day.as_ref().map(|_| Vec::with_capacity(n)),
        };
        for set in self.sets() {
            for &control in set.controls {
                table.focal.push(set.focal);
                table.control.push(control);
                table.set.push(set.set);
                table.pass.push(set.pass);
                if let (Some(days), Some(out)) = (&self.set_index_day, &mut table.index_day) {
                    out.push(days[set.set as usize]);
                }
            }
        }
        Some(table)
    }
}

impl Matched {
    /// The matched sets of a table match as a table, one row per person and
    /// set, with the ids of `data`, the table matched. The rows are those of
    /// [`Self::long_table`]: the sets in the order made, each focal unit
    /// followed by its controls.
    ///
    /// | Column | |
    /// | --- | --- |
    /// | `id` | the member's id, as `data` holds it |
    /// | `focal` | the id of the set's focal unit, which names the set |
    /// | `set` | the set's number, from 0 |
    /// | `role` | `case`, `control` or `treated` |
    /// | `weight` | 1 for the focal unit, 1/`set_size` for the others |
    /// | `set_size` | the controls of the set |
    /// | `pass` | the name of the pass that made the set, null for a match without passes |
    /// | `index_date` | risk-set matching: the set's index date |
    ///
    /// The focal units in no set are in [`Self::unmatched`].
    ///
    /// ```
    /// use epistat_core::{Estimator, Table};
    /// use epistat_matching::risk_set::Ratio;
    /// use epistat_matching::{RiskSet, Seed};
    ///
    /// let persons = Table::builder()
    ///     .col("person", &["a", "b", "c"])
    ///     .unix_days("birth", &[0_i64, 1, 2][..])
    ///     .unix_days("diagnosis", &[Some(800_i64), None, None][..])
    ///     .build()?;
    /// let matched = RiskSet::new(Seed(1), Ratio::up_to(2)?)
    ///     .id("person")
    ///     .birth_date("birth")
    ///     .index_date("diagnosis")
    ///     .resident(false)
    ///     .fit(&persons)?;
    /// let members = matched.members(&persons)?;
    /// assert_eq!(members.text("id")?.get(0), Some("a"));
    /// assert_eq!(members.text("focal")?.get(2), Some("a"));
    /// assert_eq!(members.f64("weight")?.values(), [1.0, 0.5, 0.5]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error::Option`] for a match that was not made from a table, whose
    /// specification names no id column, or that makes subclasses or strata,
    /// which have no focal unit; [`Error::Input`] when `data` lacks the id
    /// column or a row that was matched.
    pub fn members<'t>(
        &self,
        data: &epistat_core::Table<'t>,
    ) -> Result<epistat_core::Table<'t>, Error> {
        if self.kind != MatchKind::Pairs {
            return Err(Error::option(
                "members",
                "a subclass or stratum has no focal unit to name it; read long_table",
            ));
        }
        let ids = self.ids(data)?;
        let long = self.long_table();
        let rows: Vec<usize> = long.row.iter().map(|&row| row as usize).collect();
        let focal: Vec<usize> = long
            .set
            .iter()
            .map(|&set| self.set_focal[set as usize] as usize)
            .collect();
        let focal = ids.select(&focal)?.column("focal", "id")?.clone();
        let pass: Vec<Option<&str>> = long
            .pass
            .iter()
            .map(|&pass| {
                self.passes
                    .get(usize::from(pass))
                    .map(super::PassSummary::name)
            })
            .collect();
        let size: Vec<u32> = long
            .set
            .iter()
            .map(|&set| u32::try_from(self.set_size(set)).unwrap_or(u32::MAX))
            .collect();
        let role: Vec<String> = long.role.iter().map(|r| r.as_str().to_owned()).collect();
        let mut table = ids
            .select(&rows)?
            .with_column("focal", focal)?
            .with_column("set", long.set)?
            .with_column("role", role)?
            .with_column("weight", long.weight)?
            .with_column("set_size", size)?
            .with_column("pass", TextCol::from_options(&pass))?;
        if let Some(days) = long.index_day {
            table = table.with_column("index_date", DateCol::unix(days)?)?;
        }
        Ok(table)
    }

    /// The ids of the rows the match read, as the one column `id`.
    fn ids<'t>(&self, data: &epistat_core::Table<'t>) -> Result<epistat_core::Table<'t>, Error> {
        let door = self.door().ok_or_else(|| {
            Error::option(
                "id",
                "the match was not made from a table; use the rows of long_table",
            )
        })?;
        let name = door
            .id()
            .ok_or_else(|| Error::option("id", "name the column of the ids"))?;
        let kept = door.kept(data)?;
        let data = kept.as_ref().unwrap_or(data);
        let ids = data.column("id", name)?.clone();
        Ok(epistat_core::Table::builder().col("id", ids).build()?)
    }
}

/// The label of `row`, or the error when `labels` is too short for it.
fn label<L>(labels: &[L], row: u32) -> Result<&L, Error> {
    labels.get(row as usize).ok_or(Error::TooFewLabels {
        row,
        labels: labels.len(),
    })
}

/// `text` as a CSV field: quoted, with quotes doubled, when it holds a
/// comma, a quote or a line break.
pub(crate) fn field(text: &str) -> std::borrow::Cow<'_, str> {
    if text.contains([',', '"', '\n', '\r']) {
        std::borrow::Cow::Owned(format!("\"{}\"", text.replace('"', "\"\"")))
    } else {
        std::borrow::Cow::Borrowed(text)
    }
}

/// A day as an ISO date.
fn iso(day: i64) -> String {
    epistat_core::Day::from_unix_days(day).map_or_else(|| day.to_string(), |day| day.to_string())
}

fn write_error(error: &io::Error) -> Error {
    Error::Write {
        message: error.to_string(),
    }
}

/// Writes `lines` after `header`, each a row's fields.
pub(crate) fn write_lines(
    out: impl Write,
    header: &[&str],
    lines: impl Iterator<Item = Result<Vec<String>, Error>>,
) -> Result<(), Error> {
    let mut out = io::BufWriter::new(out);
    writeln!(out, "{}", header.join(",")).map_err(|e| write_error(&e))?;
    for line in lines {
        writeln!(out, "{}", line?.join(",")).map_err(|e| write_error(&e))?;
    }
    out.flush().map_err(|e| write_error(&e))
}

fn label_field<L: Display>(labels: &[L], row: u32) -> Result<String, Error> {
    Ok(field(&label(labels, row)?.to_string()).into_owned())
}

impl UnitTable {
    /// Writes a header and one line per row, with the row replaced by its
    /// label from `labels`, the caller's id column: `id, role, set, weight,
    /// weight_normalized` and `distance` when there is one. A set left out
    /// is an empty field, and numbers are written in the shortest form that
    /// reads back to the same bits.
    ///
    /// ```
    /// use epistat_matching::risk_set::{self, Options, Ratio};
    /// use epistat_matching::Seed;
    /// use epistat_matching::engine::{DateCol, RiskSetCohort};
    ///
    /// let ids = ["a", "p1", "p2"];
    /// let birth = [0_i64, 1, 2];
    /// let index = [Some(800_i64), None, None];
    /// let cohort = RiskSetCohort::builder(&ids, DateCol::unix_days(&birth[..]))
    ///     .index_date(DateCol::unix_days(&index[..]))
    ///     .build()?;
    /// let options = Options { resident: false, ..Options::new(Seed(1), Ratio::up_to(2)?) };
    /// let matched = risk_set::match_cases(&cohort, &options)?;
    /// let mut csv = Vec::new();
    /// matched.unit_table().write_csv(&mut csv, &ids)?;
    /// assert_eq!(
    ///     String::from_utf8(csv).unwrap(),
    ///     "id,role,set,weight,weight_normalized\n\
    ///      a,case,0,1,1\n\
    ///      p1,control,0,0.5,1\n\
    ///      p2,control,0,0.5,1\n"
    /// );
    /// # Ok::<(), epistat_matching::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error::TooFewLabels`] when `labels` has no label for a row, and
    /// [`Error::Write`] when writing fails.
    pub fn write_csv<L: Display>(&self, out: impl Write, labels: &[L]) -> Result<(), Error> {
        let mut header = vec!["id", "role", "set", "weight", "weight_normalized"];
        if self.distance.is_some() {
            header.push("distance");
        }
        write_lines(
            out,
            &header,
            (0..self.len()).map(|i| {
                let mut line = vec![
                    label_field(labels, self.row[i])?,
                    self.role[i].as_str().to_string(),
                    self.set[i].map_or_default(|set| set.to_string()),
                    self.weight[i].to_string(),
                    self.weight_normalized[i].to_string(),
                ];
                if let Some(distance) = &self.distance {
                    line.push(distance[i].to_string());
                }
                Ok(line)
            }),
        )
    }
}

impl LongTable {
    /// Writes a header and one line per row, with the row replaced by its
    /// label: `id, set, role, weight, pass` and, for a risk set,
    /// `index_date, later_index_date` as ISO dates, empty where there is none.
    ///
    /// # Errors
    ///
    /// [`Error::TooFewLabels`] when `labels` has no label for a row, and
    /// [`Error::Write`] when writing fails.
    pub fn write_csv<L: Display>(&self, out: impl Write, labels: &[L]) -> Result<(), Error> {
        let mut header = vec!["id", "set", "role", "weight", "pass"];
        if self.index_day.is_some() {
            header.push("index_date");
        }
        if self.later_index_day.is_some() {
            header.push("later_index_date");
        }
        write_lines(
            out,
            &header,
            (0..self.len()).map(|i| {
                let mut line = vec![
                    label_field(labels, self.row[i])?,
                    self.set[i].to_string(),
                    self.role[i].as_str().to_string(),
                    self.weight[i].to_string(),
                    self.pass[i].to_string(),
                ];
                if let Some(days) = &self.index_day {
                    line.push(iso(days[i]));
                }
                if let Some(days) = &self.later_index_day {
                    line.push(days[i].map_or_default(iso));
                }
                Ok(line)
            }),
        )
    }
}

impl PairTable {
    /// Writes a header and one line per pair, with the rows replaced by
    /// their labels: `focal, control, set, pass` and, for a risk set,
    /// `index_date` as an ISO date.
    ///
    /// # Errors
    ///
    /// [`Error::TooFewLabels`] when `labels` has no label for a row, and
    /// [`Error::Write`] when writing fails.
    pub fn write_csv<L: Display>(&self, out: impl Write, labels: &[L]) -> Result<(), Error> {
        let mut header = vec!["focal", "control", "set", "pass"];
        if self.index_day.is_some() {
            header.push("index_date");
        }
        write_lines(
            out,
            &header,
            (0..self.len()).map(|i| {
                let mut line = vec![
                    label_field(labels, self.focal[i])?,
                    label_field(labels, self.control[i])?,
                    self.set[i].to_string(),
                    self.pass[i].to_string(),
                ];
                if let Some(days) = &self.index_day {
                    line.push(iso(days[i]));
                }
                Ok(line)
            }),
        )
    }
}
