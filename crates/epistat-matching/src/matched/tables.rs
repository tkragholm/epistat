//! The columns of a [`Matched`]: one row per unit, per unit and set, and per
//! pair, written to CSV or, with the `arrow` feature, to an Arrow record
//! batch, with the rows replaced by the caller's labels.

use std::fmt::Display;
use std::io::{self, Write};

use super::{MatchKind, Matched, Role, normalized};
use crate::Error;

/// One row per matched unit and role, as `match_data()`: columns of equal
/// length, ordered by the codes of the ids (the sorted labels) and, for a
/// person who is both a control and a case, the focal row first. Units in no
/// set, and units of weight 0, are left out.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct UnitTable {
    /// The unit's row in the caller's columns.
    pub row: Vec<u32>,
    /// Its role.
    pub role: Vec<Role>,
    /// The set, subclass or stratum it is in; `None` with replacement,
    /// where a unit can be in several, as `match_data()` drops `subclass`
    /// then.
    pub set: Vec<Option<u32>>,
    /// The raw weight, as `matchit(normalize = FALSE)`: for pairs 1 for a
    /// focal unit and the sum over its sets of 1/m for a unit of the other
    /// group, m the units matched to the set's focal unit; for subclasses
    /// and strata the method's weight for the estimand.
    pub weight: Vec<f64>,
    /// The weight rescaled to a mean of 1 in each role, as `match_data()`
    /// gives it by default.
    pub weight_normalized: Vec<f64>,
    /// The unit's score, `match_data()`'s `distance`, when the match had
    /// one score per unit.
    pub distance: Option<Vec<f64>>,
}

/// One row per unit and set, as `get_matches()`: each set's focal unit with
/// weight 1, then its controls in the order drawn with weight 1/m. A control
/// drawn for several sets has a row in each.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct LongTable {
    /// The unit's row in the caller's columns.
    pub row: Vec<u32>,
    /// The set, from 0, in the order made.
    pub set: Vec<u32>,
    /// The unit's role in the set.
    pub role: Vec<Role>,
    /// The unit's weight in the set.
    pub weight: Vec<f64>,
    /// The pass that made the set, from 0.
    pub pass: Vec<u16>,
    /// Risk-set matching: the set's index date, in days since 1970-01-01.
    pub index_day: Option<Vec<i64>>,
    /// Risk-set matching: for a control that becomes a case of the cohort
    /// after the set's date, that later index date, as incidence-density
    /// sampling allows; `None` for the focal row and other controls.
    pub later_index_day: Option<Vec<Option<i64>>>,
}

/// One row per pair, in the order drawn: columns of equal length.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PairTable {
    /// The focal unit's row.
    pub focal: Vec<u32>,
    /// The row of the unit matched to it: a control, or a treated unit when
    /// the untreated are focal, under the ATC.
    pub control: Vec<u32>,
    /// The set's number.
    pub set: Vec<u32>,
    /// The pass that made the pair, from 0.
    pub pass: Vec<u16>,
    /// Risk-set matching: the date the control was drawn on, which is the
    /// case's index date, in days since 1970-01-01.
    pub index_day: Option<Vec<i64>>,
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
        let mut slot = 0;
        for set in self.sets() {
            let day = self
                .set_index_day
                .as_ref()
                .map(|days| days[set.set as usize]);
            for (position, row) in std::iter::once(set.focal)
                .chain(set.controls.iter().copied())
                .enumerate()
            {
                let focal = position == 0;
                table.row.push(row);
                table.set.push(set.set);
                table.role.push(if focal {
                    self.focal_role
                } else {
                    self.other_role
                });
                table.weight.push(if focal { 1.0 } else { weights[slot] });
                table.pass.push(set.pass);
                if let (Some(out), Some(day)) = (&mut table.index_day, day) {
                    out.push(day);
                }
                if let (Some(out), Some(later)) =
                    (&mut table.later_index_day, &self.later_index_day)
                {
                    out.push(if focal { None } else { later[slot] });
                }
                if !focal {
                    slot += 1;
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
    /// use epistat_matching::{DateCol, RiskSetCohort, Seed};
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
                    self.set[i].map(|set| set.to_string()).unwrap_or_default(),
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
                    line.push(days[i].map(iso).unwrap_or_default());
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

#[cfg(feature = "arrow")]
mod arrow_out {
    //! The tables as Arrow record batches.

    use std::sync::Arc;

    use arrow_array::cast::AsArray;
    use arrow_array::types::{Int32Type, Int64Type, UInt32Type, UInt64Type};
    use arrow_array::{
        Array, ArrayRef, Date32Array, Float64Array, PrimitiveArray, RecordBatch, StringArray,
        UInt16Array, UInt32Array,
    };

    use super::{LongTable, PairTable, Role, UnitTable};
    use crate::Error;

    /// The labels of `rows`, taken from `labels`, of the same type; a
    /// dictionary gives its values' type.
    fn take(labels: &dyn Array, rows: &[u32]) -> Result<ArrayRef, Error> {
        let at = |row: u32| -> Result<usize, Error> {
            let index = row as usize;
            if index < labels.len() {
                Ok(index)
            } else {
                Err(Error::TooFewLabels {
                    row,
                    labels: labels.len(),
                })
            }
        };
        macro_rules! primitive {
            ($type:ty) => {
                if let Some(values) = labels.as_primitive_opt::<$type>() {
                    let taken: PrimitiveArray<$type> = rows
                        .iter()
                        .map(|&row| at(row).map(|i| values.is_valid(i).then(|| values.value(i))))
                        .collect::<Result<_, _>>()?;
                    return Ok(Arc::new(taken));
                }
            };
        }
        primitive!(Int32Type);
        primitive!(Int64Type);
        primitive!(UInt32Type);
        primitive!(UInt64Type);
        macro_rules! text {
            ($offset:ty) => {
                if let Some(values) = labels.as_string_opt::<$offset>() {
                    let taken: arrow_array::GenericStringArray<$offset> = rows
                        .iter()
                        .map(|&row| at(row).map(|i| values.is_valid(i).then(|| values.value(i))))
                        .collect::<Result<_, _>>()?;
                    return Ok(Arc::new(taken));
                }
            };
        }
        text!(i32);
        text!(i64);
        if let Some(dictionary) = labels.as_any_dictionary_opt() {
            let keys = dictionary.normalized_keys();
            let inner = rows
                .iter()
                .map(|&row| {
                    let key = keys[at(row)?];
                    u32::try_from(key).map_err(|_| Error::TooManyUnits)
                })
                .collect::<Result<Vec<u32>, _>>()?;
            return take(dictionary.values().as_ref(), &inner);
        }
        Err(Error::WrongType {
            column: "labels".to_string(),
            found: labels.data_type().to_string(),
            expected: "Utf8, LargeUtf8, Int32, Int64, UInt32, UInt64 or a dictionary of them",
        })
    }

    fn roles(roles: &[Role]) -> ArrayRef {
        Arc::new(StringArray::from_iter_values(
            roles.iter().map(|role| role.as_str()),
        ))
    }

    fn date32(days: &[i64], column: &str) -> Result<Date32Array, Error> {
        days.iter()
            .enumerate()
            .map(|(row, &day)| {
                i32::try_from(day).map_err(|_| Error::DateOutOfRange {
                    column: column.to_string(),
                    row,
                })
            })
            .collect::<Result<Vec<i32>, _>>()
            .map(Date32Array::from)
    }

    fn batch(columns: Vec<(&str, ArrayRef)>) -> Result<RecordBatch, Error> {
        RecordBatch::try_from_iter(columns).map_err(|error| Error::Invalid(error.to_string()))
    }

    impl UnitTable {
        /// The table as an Arrow record batch with the columns of
        /// [`Self::write_csv`]: `id` from `labels`, the caller's id column,
        /// taken by row and of its type, `role` as text, `set` as a nullable
        /// `UInt32`, the weights and the distance as `Float64`.
        ///
        /// # Errors
        ///
        /// [`Error::TooFewLabels`] when `labels` has no label for a row, and
        /// [`Error::WrongType`] for a label column of another type.
        pub fn to_record_batch(&self, labels: &dyn Array) -> Result<RecordBatch, Error> {
            let mut columns: Vec<(&str, ArrayRef)> = vec![
                ("id", take(labels, &self.row)?),
                ("role", roles(&self.role)),
                ("set", Arc::new(UInt32Array::from(self.set.clone()))),
                ("weight", Arc::new(Float64Array::from(self.weight.clone()))),
                (
                    "weight_normalized",
                    Arc::new(Float64Array::from(self.weight_normalized.clone())),
                ),
            ];
            if let Some(distance) = &self.distance {
                columns.push(("distance", Arc::new(Float64Array::from(distance.clone()))));
            }
            batch(columns)
        }
    }

    impl LongTable {
        /// The table as an Arrow record batch with the columns of
        /// [`Self::write_csv`], the dates as `Date32`.
        ///
        /// # Errors
        ///
        /// [`Error::TooFewLabels`] when `labels` has no label for a row,
        /// [`Error::WrongType`] for a label column of another type, and
        /// [`Error::DateOutOfRange`] for a date `Date32` cannot hold.
        pub fn to_record_batch(&self, labels: &dyn Array) -> Result<RecordBatch, Error> {
            let mut columns: Vec<(&str, ArrayRef)> = vec![
                ("id", take(labels, &self.row)?),
                ("set", Arc::new(UInt32Array::from(self.set.clone()))),
                ("role", roles(&self.role)),
                ("weight", Arc::new(Float64Array::from(self.weight.clone()))),
                ("pass", Arc::new(UInt16Array::from(self.pass.clone()))),
            ];
            if let Some(days) = &self.index_day {
                columns.push(("index_date", Arc::new(date32(days, "index_date")?)));
            }
            if let Some(days) = &self.later_index_day {
                let later = days
                    .iter()
                    .enumerate()
                    .map(|(row, day)| {
                        day.map(|day| {
                            i32::try_from(day).map_err(|_| Error::DateOutOfRange {
                                column: "later_index_date".to_string(),
                                row,
                            })
                        })
                        .transpose()
                    })
                    .collect::<Result<Vec<Option<i32>>, _>>()?;
                columns.push(("later_index_date", Arc::new(Date32Array::from(later))));
            }
            batch(columns)
        }
    }

    impl PairTable {
        /// The table as an Arrow record batch with the columns of
        /// [`Self::write_csv`], the date as `Date32`.
        ///
        /// # Errors
        ///
        /// [`Error::TooFewLabels`] when `labels` has no label for a row,
        /// [`Error::WrongType`] for a label column of another type, and
        /// [`Error::DateOutOfRange`] for a date `Date32` cannot hold.
        pub fn to_record_batch(&self, labels: &dyn Array) -> Result<RecordBatch, Error> {
            let mut columns: Vec<(&str, ArrayRef)> = vec![
                ("focal", take(labels, &self.focal)?),
                ("control", take(labels, &self.control)?),
                ("set", Arc::new(UInt32Array::from(self.set.clone()))),
                ("pass", Arc::new(UInt16Array::from(self.pass.clone()))),
            ];
            if let Some(days) = &self.index_day {
                columns.push(("index_date", Arc::new(date32(days, "index_date")?)));
            }
            batch(columns)
        }
    }
}
