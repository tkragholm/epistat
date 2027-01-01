//! The table doors of the data operations: each specification reads its
//! columns by name from a [`Table`], runs the operation of the
//! [`engine`](crate::engine) and returns an output that becomes a table.
//!
//! Row numbers in an output are rows of the table the operation read.
//! Person and key columns are `u32` codes; the operation sorts a copy of the
//! rows it needs sorted and leaves the table as it is.

use std::cmp::Ordering;
use std::fmt;

use epistat_core::codes::position_of;
use epistat_core::{Column, DateCol, Day, InputError, Role, Table};

use crate::Error;
use crate::age::{AgeRule, ages_at};
use crate::asof::{AsOfRule, AsofTies, Granularity, Records, Roll, Undated, as_of_with};
use crate::comorbidity::{
    ComorbidityMap, IncompleteHistory, IndexDay, IndexTable, ScoreWeights,
    charlson_denmark_weights, charlson_original, charlson_quan2011, elixhauser_van_walraven,
    flags_at_index,
};
use crate::error::length;
use crate::events::{EventRows, Lookback, Outcomes, PersonWindows, PriorStatus, Rule, evaluate};
use crate::exposure::{
    Assumption, Dispensings, DoseMode, DoseRule, Pauses, Periods, PointTable, Stock, Supply,
    Windows, cumulative_dose, exposed_on, exposure_periods,
};
use crate::icd10::normalise_diagnosis_code;
use crate::lexis::{Cuts, Labels, Split, labels, split_at};
use crate::person_time::{
    EmptyYears, YearOverlap, YearOverlapOptions, calendar_year_overlaps_with,
};
use crate::spans::merge_sorted_day_spans;

/// `Display` through the output's table.
macro_rules! display_as_table {
    ($($type:ty),* $(,)?) => {
        $(impl fmt::Display for $type {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                fmt::Display::fmt(&self.to_table(), f)
            }
        })*
    };
}

/// A table of columns of one length and distinct names.
const BUILT: &str = "the columns of an output have one length and distinct names";

/// A `u32` column of `table` with no null.
pub(crate) fn codes<'t>(
    table: &'t Table<'_>,
    role: &'static str,
    name: &str,
) -> Result<&'t [u32], Error> {
    let col = table.u32(name)?;
    if let Some(row) = col.first_null() {
        return Err(InputError::Missing {
            role,
            name: name.to_owned(),
            row,
        }
        .into());
    }
    Ok(col.values())
}

/// The days of a date column with no null.
pub(crate) fn days_of(
    role: &'static str,
    name: &str,
    col: &DateCol<'_>,
) -> Result<Vec<Day>, Error> {
    (0..col.len())
        .map(|row| {
            col.day(row).ok_or_else(|| {
                InputError::Missing {
                    role,
                    name: name.to_owned(),
                    row,
                }
                .into()
            })
        })
        .collect()
}

/// The rows sorted by `key`, ties in row order.
pub(crate) fn order_by_key(key: &[u32]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..key.len()).collect();
    order.sort_by_key(|&row| key[row]);
    order
}

/// The distinct keys of rows in `order`, and the offsets of each key's run.
pub(crate) fn runs(key: &[u32], order: &[usize]) -> (Vec<u32>, Vec<usize>) {
    let mut keys: Vec<u32> = Vec::new();
    let mut offsets = vec![0_usize];
    for (at, &row) in order.iter().enumerate() {
        if keys.last() != Some(&key[row]) {
            if at > 0 {
                offsets.push(at);
            }
            keys.push(key[row]);
        }
    }
    offsets.push(order.len());
    if keys.is_empty() {
        offsets.truncate(1);
    }
    (keys, offsets)
}

/// Pauses in CSR layout by person: the offsets, the starts and the ends.
type PauseRows = (Vec<usize>, Vec<Day>, Vec<Day>);

/// The pauses `[start, end)` of `table` for the persons `persons`, sorted
/// codes, in CSR layout by person: the offsets, the starts and the ends,
/// each person's in order of start and end. Rows of other persons are not
/// read.
pub(crate) fn pause_rows(
    table: &Table<'_>,
    id: &str,
    start: &str,
    end: &str,
    persons: &[u32],
) -> Result<PauseRows, Error> {
    let who = codes(table, "id", id)?;
    let start_col = table.date(start)?;
    let end_col = table.date(end)?;
    length("pause_start", who.len(), start_col.len())?;
    length("pause_end", who.len(), end_col.len())?;
    let starts = days_of("pause_start", start, start_col)?;
    let ends = days_of("pause_end", end, end_col)?;
    let mut rows: Vec<(usize, Day, Day)> = who
        .iter()
        .zip(starts.iter().zip(&ends))
        .filter_map(|(id, (&s, &e))| persons.binary_search(id).ok().map(|at| (at, s, e)))
        .collect();
    rows.sort_unstable();
    let mut offsets = vec![0_usize; persons.len() + 1];
    for &(at, _, _) in &rows {
        offsets[at + 1] += 1;
    }
    for at in 0..persons.len() {
        offsets[at + 1] += offsets[at];
    }
    Ok((
        offsets,
        rows.iter().map(|&(_, s, _)| s).collect(),
        rows.iter().map(|&(_, _, e)| e).collect(),
    ))
}

// ---------------------------------------------------------------------------
// As-of join

epistat_core::spec! {
    /// The record of one table in force at the dates of another, per key:
    /// an as-of join. The key columns are `u32` codes; the day of a record
    /// may be null (see [`Undated`]). By default the latest record on or
    /// before the query, with no limit on the gap, the last of a day,
    /// undated records skipped and days compared.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct AsOf {
        required {
            /// The column of the key, in both tables.
            key / get_key: String as into, r "on";
            /// The column of the date, in both tables.
            day / get_day: String as into, r "on";
        }
        optional {
            /// Which records are candidates and which is chosen.
            roll / get_roll: Roll = Roll::OnOrBefore, r "roll";
            /// Which of several records of one date is taken.
            ties / get_ties: AsofTies = AsofTies::Last, r "mult";
            /// How an undated record is read.
            undated / get_undated: Undated = Undated::Skip, r _;
            /// The unit of comparison.
            granularity / get_granularity: Granularity = Granularity::Day, r _;
        }
        maybe {
            /// The column of the key in the queries, when it has another
            /// name than in the records.
            query_key / get_query_key: String as into, r "on";
            /// The column of the date in the queries, when it has another
            /// name than in the records.
            query_day / get_query_day: String as into, r "on";
            /// The largest distance of a candidate from the query in days,
            /// for [`Granularity::Day`]; no limit when unset.
            max_gap_days / get_max_gap_days: u32, r "roll";
            /// The largest distance of a candidate from the query in calendar
            /// years, for [`Granularity::Year`]; no limit when unset.
            max_gap_years / get_max_gap_years: u32, r "roll";
            /// Columns of the records that order the records of one date
            /// before `ties` takes the last or the first of them: by the
            /// first column, then the second, and so on, and in row order
            /// where all are equal. A null is below every value, a NaN above
            /// every number, and text and the labels of a factor are in the
            /// order of their bytes. A choice that does not hang on the order
            /// the records were delivered in names columns here.
            tie_break / get_tie_break: Vec<String> as list, r _;
        }
    }
}

impl AsOf {
    /// The rule of the engine this specification sets.
    fn rule(&self) -> AsOfRule {
        let rule = AsOfRule::new()
            .roll(*self.get_roll())
            .ties(*self.get_ties())
            .undated(*self.get_undated())
            .granularity(*self.get_granularity());
        let rule = match self.get_max_gap_days() {
            Some(&days) => rule.max_gap_days(days),
            None => rule,
        };
        match self.get_max_gap_years() {
            Some(&years) => rule.max_gap_years(years),
            None => rule,
        }
    }

    /// For each row of `queries`, the row of `records` in force at its date.
    ///
    /// ```
    /// use epistat_core::Table;
    /// use epistat_register::asof::AsOf;
    ///
    /// let records = Table::builder()
    ///     .unix_days("valid_from", vec![10_i64, 20, 30, 5])
    ///     .col("person", [0_u32, 0, 0, 1])
    ///     .build()?;
    /// let queries = Table::builder()
    ///     .unix_days("valid_from", vec![25_i64, 5, 6])
    ///     .col("person", [0_u32, 0, 1])
    ///     .build()?;
    /// let rows = AsOf::new("person", "valid_from").apply(&records, &queries)?;
    /// assert_eq!(rows.rows(), [Some(1), None, Some(3)]);
    /// # Ok::<(), epistat_register::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a missing column or one of the wrong kind, a
    /// null key, and a gap set in the unit of the other granularity.
    pub fn apply(&self, records: &Table<'_>, queries: &Table<'_>) -> Result<AsOfRows, Error> {
        let key = codes(records, "key", self.get_key())?;
        let day = records.date(self.get_day())?;
        length("day", key.len(), day.len())?;
        let mut order: Vec<usize> = (0..key.len()).collect();
        let tie_break = self
            .get_tie_break()
            .into_iter()
            .flatten()
            .map(|name| Role::new("tie break", name).keep_nulls().column(records))
            .collect::<Result<Vec<_>, _>>()?;
        order.sort_by(|&a, &b| {
            let at = |row: usize| (key[row], day.day(row));
            tie_break.iter().fold(at(a).cmp(&at(b)), |order, column| {
                order.then_with(|| compare(column, a, b))
            })
        });
        let (unique, key_offsets) = runs(key, &order);
        let sorted: Vec<Option<Day>> = order.iter().map(|&row| day.day(row)).collect();
        let sorted = DateCol::of_optional_days(&sorted);
        let query_key = codes(
            queries,
            "key",
            self.get_query_key().unwrap_or(self.get_key()),
        )?;
        let query_day = queries.date(self.get_query_day().unwrap_or(self.get_day()))?;
        length("query day", query_key.len(), query_day.len())?;
        let mut asked = Vec::new();
        let mut dense = Vec::new();
        let mut asked_day = Vec::new();
        for (row, &k) in query_key.iter().enumerate() {
            if let Ok(position) = unique.binary_search(&k) {
                asked.push(row);
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "the keys are rows of a table whose row count a u32 holds"
                )]
                dense.push(position as u32);
                asked_day.push(query_day.day(row));
            }
        }
        let found = as_of_with(
            &Records {
                key_offsets: &key_offsets,
                day: sorted,
            },
            &dense,
            &DateCol::of_optional_days(&asked_day),
            &self.rule(),
        )?;
        let mut rows = vec![None; query_key.len()];
        for (&row, position) in asked.iter().zip(found) {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "the rows are those of a table whose row count a u32 holds"
            )]
            {
                rows[row] = position.map(|p| order[p as usize] as u32);
            }
        }
        Ok(AsOfRows { rows })
    }
}

/// The cells of rows `a` and `b` of a column in order: a null first and a NaN
/// last.
fn compare(column: &Column<'_>, a: usize, b: usize) -> Ordering {
    let floats = |a: Option<f64>, b: Option<f64>| match (a, b) {
        (Some(a), Some(b)) => a
            .partial_cmp(&b)
            .unwrap_or_else(|| a.is_nan().cmp(&b.is_nan())),
        _ => a.is_some().cmp(&b.is_some()),
    };
    match column {
        Column::F64(col) => floats(col.get(a), col.get(b)),
        Column::I32(col) => col.get(a).cmp(&col.get(b)),
        Column::I64(col) => col.get(a).cmp(&col.get(b)),
        Column::U32(col) => col.get(a).cmp(&col.get(b)),
        Column::U64(col) => col.get(a).cmp(&col.get(b)),
        Column::Bool(col) => col.get(a).cmp(&col.get(b)),
        Column::Text(col) => col.get_bytes(a).cmp(&col.get_bytes(b)),
        Column::Factor(col) => col.label(a).cmp(&col.label(b)),
        Column::Date(col) => col.day(a).cmp(&col.day(b)),
        // The column kinds may grow; one that is not known here breaks no tie.
        _ => Ordering::Equal,
    }
}

/// The record in force for each query of an [`AsOf`] join.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AsOfRows {
    rows: Vec<Option<u32>>,
}

impl AsOfRows {
    /// For each query, the row of the record in force, or [`None`] when its
    /// key has no candidate or the query has no date.
    #[must_use]
    pub fn rows(&self) -> &[Option<u32>] {
        &self.rows
    }

    /// The number of queries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    /// Whether there are no queries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// One row per query: the column `row` holds the row of the record, null
    /// where there is none.
    ///
    /// # Panics
    ///
    /// Never: the column has one length and a distinct name.
    #[must_use]
    pub fn to_table(&self) -> Table<'static> {
        Table::builder()
            .col("row", self.rows.clone())
            .build()
            .expect(BUILT)
    }
}

// ---------------------------------------------------------------------------
// Spans

epistat_core::spec! {
    /// Intervals of days merged where they overlap or lie within a grace of
    /// each other, per person.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct MergeSpans {
        required {
            /// The column of the first day of each interval.
            start / get_start: String as into, r _;
            /// The column of the last day of each interval, at least its
            /// start.
            end / get_end: String as into, r _;
        }
        optional {
            /// The days an interval may start after the latest end of the
            /// ones before it and still extend the span.
            grace_days / get_grace_days: u32 = 0, r _;
        }
        maybe {
            /// The column of the person, a `u32` code; without it all rows
            /// are one person's.
            id / get_id: String as into, r _;
        }
    }
}

impl MergeSpans {
    /// The merged spans of `table`.
    ///
    /// ```
    /// use epistat_core::Table;
    /// use epistat_register::spans::MergeSpans;
    ///
    /// let table = Table::builder()
    ///     .col("person", [1_u32, 1, 1, 2])
    ///     .unix_days("from", vec![1_i64, 4, 20, 1])
    ///     .unix_days("to", vec![5_i64, 9, 22, 3])
    ///     .build()?;
    /// let spans = MergeSpans::new("from", "to").id("person").apply(&table)?;
    /// assert_eq!(spans.len(), 3);
    /// # Ok::<(), epistat_register::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a missing column, a null and an unsorted run, and
    /// [`Error::EndBeforeStart`] for an interval that ends before it starts.
    pub fn apply(&self, table: &Table<'_>) -> Result<Spans, Error> {
        let start = table.date(self.get_start())?;
        let end = table.date(self.get_end())?;
        let n = start.len();
        length("end", n, end.len())?;
        let start_days = days_of("start", self.get_start(), start)?;
        let end_days = days_of("end", self.get_end(), end)?;
        let person = match self.get_id() {
            Some(name) => Some(codes(table, "id", name)?),
            None => None,
        };
        length("id", n, person.map_or(n, <[u32]>::len))?;
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by_key(|&row| {
            (
                person.map_or(0, |p| p[row]),
                start_days[row].unix_days(),
                end_days[row].unix_days(),
            )
        });
        let new_key: Vec<bool> = order
            .iter()
            .enumerate()
            .map(|(at, &row)| at == 0 || person.is_some_and(|p| p[row] != p[order[at - 1]]))
            .collect();
        let sorted_start =
            DateCol::of_days(order.iter().map(|&r| start_days[r]).collect::<Vec<_>>());
        let sorted_end = DateCol::of_days(order.iter().map(|&r| end_days[r]).collect::<Vec<_>>());
        let merged =
            merge_sorted_day_spans(&new_key, &sorted_start, &sorted_end, *self.get_grace_days())?;
        let (starts, ends) = merged.bounds(&sorted_start, &sorted_end)?;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "the rows are those of a table whose row count a u32 holds"
        )]
        let original = |row: u32| order[row as usize] as u32;
        Ok(Spans {
            person: person.map(|p| {
                merged
                    .first_row
                    .iter()
                    .map(|&row| p[order[row as usize]])
                    .collect()
            }),
            start: starts,
            end: ends,
            first_row: merged.first_row.iter().map(|&r| original(r)).collect(),
            last_row: merged.last_row.iter().map(|&r| original(r)).collect(),
        })
    }
}

/// The merged spans of a [`MergeSpans`]: one row per span, in the order of
/// person and start.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Spans {
    person: Option<Vec<u32>>,
    start: Vec<Day>,
    end: Vec<Day>,
    first_row: Vec<u32>,
    last_row: Vec<u32>,
}

impl Spans {
    /// The number of spans.
    #[must_use]
    pub fn len(&self) -> usize {
        self.start.len()
    }

    /// Whether there are no spans.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.start.is_empty()
    }

    /// The person of each span, when the specification named a person
    /// column.
    #[must_use]
    pub fn person(&self) -> Option<&[u32]> {
        self.person.as_deref()
    }

    /// The first day of each span.
    #[must_use]
    pub fn start(&self) -> &[Day] {
        &self.start
    }

    /// The last day of each span.
    #[must_use]
    pub fn end(&self) -> &[Day] {
        &self.end
    }

    /// The row of the table that holds each span's start.
    #[must_use]
    pub fn first_row(&self) -> &[u32] {
        &self.first_row
    }

    /// The first row of the table that holds each span's end.
    #[must_use]
    pub fn last_row(&self) -> &[u32] {
        &self.last_row
    }

    /// One row per span: `person` when there is one, `start`, `end`,
    /// `first_row` and `last_row`.
    ///
    /// # Panics
    ///
    /// Never: the columns have one length and distinct names.
    #[must_use]
    pub fn to_table(&self) -> Table<'static> {
        let mut builder = Table::builder();
        if let Some(person) = &self.person {
            builder = builder.col("person", person.clone());
        }
        builder
            .col("start", self.start.clone())
            .col("end", self.end.clone())
            .col("first_row", self.first_row.clone())
            .col("last_row", self.last_row.clone())
            .build()
            .expect(BUILT)
    }
}

// ---------------------------------------------------------------------------
// Ages

epistat_core::spec! {
    /// The age in whole years on one date for a birth on another, row by
    /// row.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct Age {
        required {
            /// The column of the birth date. A null gives no age.
            birth_date / get_birth_date: String as into, r _;
            /// The column of the date the age is read on. A null gives no
            /// age.
            at / get_at: String as into, r _;
            /// How whole years are counted.
            rule / get_rule: AgeRule, r _;
        }
    }
}

impl Age {
    /// The age of each row.
    ///
    /// ```
    /// use epistat_core::Table;
    /// use epistat_register::age::{Age, AgeRule, LeapBirthday};
    ///
    /// let table = Table::builder()
    ///     .sas_days("born", vec![14_669_i64, 14_669])
    ///     .unix_days("on", vec![17_955_i64, 17_956])
    ///     .build()?;
    /// let rule = AgeRule::CivilYears(LeapBirthday::March1);
    /// let ages = Age::new("born", "on", rule).apply(&table)?;
    /// assert_eq!(ages.ages(), [Some(18), Some(19)]);
    /// # Ok::<(), epistat_register::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a missing column or one that is not a date.
    pub fn apply(&self, table: &Table<'_>) -> Result<Ages, Error> {
        let birth = table.date(self.get_birth_date())?;
        let at = table.date(self.get_at())?;
        Ok(Ages {
            ages: ages_at(birth, at, *self.get_rule())?,
        })
    }
}

/// The ages of an [`Age`] specification, one per row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ages {
    ages: Vec<Option<u32>>,
}

impl Ages {
    /// The age of each row, [`None`] for a null date or a date before the
    /// birth.
    #[must_use]
    pub fn ages(&self) -> &[Option<u32>] {
        &self.ages
    }

    /// The number of rows.
    #[must_use]
    pub fn len(&self) -> usize {
        self.ages.len()
    }

    /// Whether there are no rows.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ages.is_empty()
    }

    /// One row per input row, with the column `age`.
    ///
    /// # Panics
    ///
    /// Never: the column has one length and a distinct name.
    #[must_use]
    pub fn to_table(&self) -> Table<'static> {
        Table::builder()
            .col("age", self.ages.clone())
            .build()
            .expect(BUILT)
    }
}

// ---------------------------------------------------------------------------
// Lexis

/// One source of cut instants of a [`Lexis`] split, with the columns it
/// reads named.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum Cut {
    /// Each 1 January.
    CalendarYears,
    /// The day each person reaches each of `ages` whole years.
    Age {
        /// The column of the birth date.
        birth: String,
        /// The ages, in years, at which to cut.
        ages: Vec<u32>,
        /// How an age is counted.
        rule: AgeRule,
    },
    /// The same days for every row.
    Periods(Vec<Day>),
    /// $\text{entry} + \text{offset}$ days for each offset.
    SinceEntry {
        /// The column of the entry date.
        entry: String,
        /// The days since entry at which to cut.
        offsets: Vec<i64>,
    },
}

impl Cut {
    /// The name of the label column of this kind of cut.
    fn label(&self) -> &'static str {
        match self {
            Self::CalendarYears => "calendar_year",
            Self::Age { .. } => "age",
            Self::Periods(_) => "period",
            Self::SinceEntry { .. } => "since_entry",
        }
    }
}

epistat_core::spec! {
    /// Follow-up cut at calendar years, birthdays, periods and times since
    /// entry, as `Epi::splitLexis` cuts it. The follow-up of a row is the
    /// interval from its start up to, and not including, its end.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Lexis {
        required {
            /// The column of the first day of follow-up.
            start / get_start: String as into, r "entry";
            /// The column of the day follow-up ends, not included.
            end / get_end: String as into, r "exit";
        }
        optional {
            /// The sources of cut instants.
            cuts / get_cuts: Vec<Cut> as list = Vec::new(), r "breaks";
        }
    }
}

impl Lexis {
    /// The pieces of every row, with their labels.
    ///
    /// ```
    /// use epistat_core::Table;
    /// use epistat_register::lexis::{Cut, Lexis};
    ///
    /// let table = Table::builder()
    ///     .unix_days("entry", vec![18_000_i64])
    ///     .unix_days("exit", vec![18_800_i64])
    ///     .build()?;
    /// let pieces = Lexis::new("entry", "exit").cuts([Cut::CalendarYears]).apply(&table)?;
    /// assert_eq!(pieces.split().source_row.len(), 3);
    /// # Ok::<(), epistat_register::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a missing column, a null and a column that is
    /// not a date, [`Error::EndBeforeStart`] for a row that ends before it
    /// starts, and [`Error::DayOverflow`] for an age with no birthday that is
    /// a [`Day`].
    pub fn apply(&self, table: &Table<'_>) -> Result<Pieces, Error> {
        let start = table.date(self.get_start())?;
        let end = table.date(self.get_end())?;
        let cuts: Vec<Cuts<'_>> = self
            .get_cuts()
            .iter()
            .map(|cut| {
                Ok(match cut {
                    Cut::CalendarYears => Cuts::CalendarYears,
                    Cut::Age { birth, ages, rule } => Cuts::AgeYears {
                        birth: table.date(birth)?,
                        ages,
                        rule: *rule,
                    },
                    Cut::Periods(days) => Cuts::CalendarPeriods(days),
                    Cut::SinceEntry { entry, offsets } => Cuts::TimeSinceEntry {
                        entry: table.date(entry)?,
                        offsets,
                    },
                })
            })
            .collect::<Result<_, Error>>()?;
        let split = split_at(start, end, &cuts)?;
        let columns = labels(&split, &cuts)?;
        let mut named: Vec<(String, Labels)> = Vec::with_capacity(columns.len());
        for (k, (cut, column)) in self.get_cuts().iter().zip(columns).enumerate() {
            let kind = cut.label();
            let repeats = self.get_cuts().iter().filter(|c| c.label() == kind).count() > 1;
            let name = if repeats {
                format!("{kind}_{k}")
            } else {
                kind.to_owned()
            };
            named.push((name, column));
        }
        Ok(Pieces {
            split,
            labels: named,
        })
    }
}

/// The pieces of a [`Lexis`] split, with each cut source's label.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pieces {
    split: Split,
    labels: Vec<(String, Labels)>,
}

impl Pieces {
    /// The pieces: the row each came from and its first day and the day after
    /// its last.
    #[must_use]
    pub fn split(&self) -> &Split {
        &self.split
    }

    /// The label columns, one per cut source, named by its kind.
    #[must_use]
    pub fn labels(&self) -> &[(String, Labels)] {
        &self.labels
    }

    /// The labels of the cut source named `name`, such as `"age"` or
    /// `"calendar_year"`; `None` when no cut source has that name.
    #[must_use]
    pub fn label(&self, name: &str) -> Option<&Labels> {
        self.labels
            .iter()
            .find(|(label, _)| label == name)
            .map(|(_, labels)| labels)
    }

    /// The labels of the cut source named `name` when they are numbers:
    /// calendar years, ages in years or days since entry. `None` when no cut
    /// source has that name or its labels are days.
    #[must_use]
    pub fn numbers(&self, name: &str) -> Option<&[Option<i64>]> {
        match self.label(name)? {
            Labels::Number(values) => Some(values),
            Labels::Day(_) => None,
        }
    }

    /// The labels of the cut source named `name` when they are days, the
    /// cut days of calendar periods and of cuts per row. `None` when no cut
    /// source has that name or its labels are numbers.
    #[must_use]
    pub fn days(&self, name: &str) -> Option<&[Option<Day>]> {
        match self.label(name)? {
            Labels::Day(values) => Some(values),
            Labels::Number(_) => None,
        }
    }

    /// The number of pieces.
    #[must_use]
    pub fn len(&self) -> usize {
        self.split.start.len()
    }

    /// Whether there are no pieces.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.split.start.is_empty()
    }

    /// One row per piece: `source_row`, `start`, `end` and the label of each
    /// cut source.
    ///
    /// # Panics
    ///
    /// Never: the columns have one length and distinct names.
    #[must_use]
    pub fn to_table(&self) -> Table<'static> {
        let mut builder = Table::builder()
            .col("source_row", self.split.source_row.clone())
            .col("start", self.split.start.clone())
            .col("end", self.split.end.clone());
        for (name, column) in &self.labels {
            builder = match column {
                Labels::Number(values) => builder.col(name.as_str(), values.clone()),
                Labels::Day(values) => builder.col(name.as_str(), values.clone()),
            };
        }
        builder.build().expect(BUILT)
    }
}

// ---------------------------------------------------------------------------
// Events

/// One definition of a case: the column that flags its qualifying events
/// and the rule that reads them.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Definition {
    flag: String,
    rule: Rule,
}

impl Definition {
    /// The definition whose qualifying events are the rows where the bool
    /// column `flag` is true.
    #[must_use]
    pub fn new(flag: impl Into<String>, rule: Rule) -> Self {
        Self {
            flag: flag.into(),
            rule,
        }
    }

    /// The column that flags the qualifying events.
    #[must_use]
    pub fn flag(&self) -> &str {
        &self.flag
    }

    /// The rule.
    #[must_use]
    pub fn rule(&self) -> &Rule {
        &self.rule
    }
}

epistat_core::spec! {
    /// The first event of each definition in each person's window, whether
    /// the person was a case before entry, and whether a second event
    /// confirms it. Events are rows of one table and the persons with their
    /// windows rows of another, both with the person's code.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Cases {
        required {
            /// The column of the person, a `u32` code, in both tables.
            id / get_id: String as into, r _;
            /// The column of the day of each event, in the events table.
            day / get_day: String as into, r _;
        }
        optional {
            /// The definitions, at most 64.
            definitions / get_definitions: Vec<Definition> as list = Vec::new(), r _;
            /// The column of the start of follow-up, in the persons table.
            entry / get_entry: String as into = String::from("entry"), r _;
            /// The column of the end of follow-up, in the persons table.
            exit / get_exit: String as into = String::from("exit"), r _;
            /// The column of the first day the register could have recorded
            /// the person, in the persons table.
            history_start / get_history_start: String as into = String::from("history_start"), r _;
        }
        maybe {
            /// The column of the contact of each event, for a rule that
            /// confirms by contacts.
            contact / get_contact: String as into, r _;
        }
    }
}

impl Cases {
    /// The outcome of every definition for every person of `persons`.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a missing column, a null, a person listed twice
    /// and rows out of order; [`Error::OutOfRange`] for an event of a person
    /// the persons table lacks; and those of [`evaluate`].
    pub fn apply(&self, events: &Table<'_>, persons: &Table<'_>) -> Result<CaseOutcomes, Error> {
        let ids = codes(persons, "id", self.get_id())?;
        let mut by_id: Vec<(u32, usize)> = ids.iter().copied().zip(0..).collect();
        by_id.sort_unstable();
        if let Some(pair) = by_id.windows(2).find(|w| w[0].0 == w[1].0) {
            return Err(Error::DuplicateName {
                what: "person",
                name: pair[0].0.to_string(),
            });
        }
        let entry = persons.date(self.get_entry())?;
        let exit = persons.date(self.get_exit())?;
        let history_start = persons.date(self.get_history_start())?;
        let who = codes(events, "id", self.get_id())?;
        let day = events.date(self.get_day())?;
        length("day", who.len(), day.len())?;
        let mut position = Vec::with_capacity(who.len());
        for (row, id) in who.iter().enumerate() {
            let at = by_id
                .binary_search_by_key(id, |&(key, _)| key)
                .map_err(|_| Error::OutOfRange {
                    what: "person",
                    row: Some(row),
                    value: u64::from(*id),
                    limit: ids.len() as u64,
                })?;
            position.push(by_id[at].1);
        }
        let days = days_of("day", self.get_day(), day)?;
        let mut order: Vec<usize> = (0..who.len()).collect();
        order.sort_by_key(|&row| (position[row], days[row].unix_days()));
        let mut person_offsets = vec![0_usize; ids.len() + 1];
        for &row in &order {
            person_offsets[position[row] + 1] += 1;
        }
        for p in 0..ids.len() {
            person_offsets[p + 1] += person_offsets[p];
        }
        let mut mask = vec![0_u64; who.len()];
        let mut names = Vec::with_capacity(self.get_definitions().len());
        let mut rules = Vec::with_capacity(self.get_definitions().len());
        for (k, definition) in self.get_definitions().iter().enumerate() {
            let flag = events.bool(definition.flag())?;
            if let Some(row) = flag.first_null() {
                return Err(InputError::Missing {
                    role: "flag",
                    name: definition.flag().to_owned(),
                    row,
                }
                .into());
            }
            if k < 64 {
                for (at, &row) in order.iter().enumerate() {
                    if flag.get(row) == Some(true) {
                        mask[at] |= 1 << k;
                    }
                }
            }
            names.push(definition.flag().to_owned());
            rules.push(*definition.rule());
        }
        let contact: Option<Vec<u32>> = match self.get_contact() {
            Some(name) => {
                let all = codes(events, "contact", name)?;
                Some(order.iter().map(|&row| all[row]).collect())
            }
            None => None,
        };
        let sorted_days = DateCol::of_days(order.iter().map(|&row| days[row]).collect::<Vec<_>>());
        let outcomes = evaluate(
            &EventRows {
                person_offsets: &person_offsets,
                day: sorted_days,
                mask: &mask,
                contact: contact.as_deref(),
            },
            &PersonWindows {
                entry: entry.clone(),
                exit: exit.clone(),
                history_start: history_start.clone(),
            },
            &rules,
        )?;
        Ok(CaseOutcomes {
            person: ids.to_vec(),
            definitions: names,
            outcomes,
        })
    }
}

/// The outcomes of a [`Cases`] specification: every definition for every
/// person.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CaseOutcomes {
    person: Vec<u32>,
    definitions: Vec<String>,
    outcomes: Outcomes,
}

impl CaseOutcomes {
    /// The code of each person, in the order of the persons table.
    #[must_use]
    pub fn person(&self) -> &[u32] {
        &self.person
    }

    /// The flag column of each definition, in the order given.
    #[must_use]
    pub fn definitions(&self) -> &[String] {
        &self.definitions
    }

    /// The outcomes, by definition and then person.
    #[must_use]
    pub fn outcomes(&self) -> &Outcomes {
        &self.outcomes
    }

    /// One row per definition and person, definition by definition:
    /// `definition`, `person`, `first_in_window`, `case_day`, `prior`,
    /// `n_events_in_window` and `n_before_history`.
    ///
    /// # Panics
    ///
    /// Never: the columns have one length and distinct names.
    #[must_use]
    pub fn to_table(&self) -> Table<'static> {
        let cells = self.outcomes.as_slice();
        let prior = |status: PriorStatus| match status {
            PriorStatus::NotAssessed => "not_assessed",
            PriorStatus::NoneObserved => "none_observed",
            PriorStatus::Prevalent => "prevalent",
            PriorStatus::HistoryTooShort => "history_too_short",
        };
        Table::builder()
            .col(
                "definition",
                self.definitions
                    .iter()
                    .flat_map(|name| std::iter::repeat_n(name.clone(), self.person.len()))
                    .collect::<Vec<String>>(),
            )
            .col(
                "person",
                self.definitions
                    .iter()
                    .flat_map(|_| self.person.iter().copied())
                    .collect::<Vec<u32>>(),
            )
            .col(
                "first_in_window",
                cells.iter().map(|c| c.first_in_window).collect::<Vec<_>>(),
            )
            .col(
                "case_day",
                cells.iter().map(|c| c.case_day).collect::<Vec<_>>(),
            )
            .col(
                "prior",
                cells
                    .iter()
                    .map(|c| prior(c.prior).to_owned())
                    .collect::<Vec<String>>(),
            )
            .col(
                "n_events_in_window",
                cells
                    .iter()
                    .map(|c| c.n_events_in_window)
                    .collect::<Vec<_>>(),
            )
            .col(
                "n_before_history",
                cells.iter().map(|c| c.n_before_history).collect::<Vec<_>>(),
            )
            .build()
            .expect(BUILT)
    }
}

// ---------------------------------------------------------------------------
// Exposure

epistat_core::spec! {
    /// Dispensings turned into periods of drug exposure, per person and
    /// group, under assumptions the caller declares.
    #[derive(Clone, Debug, PartialEq)]
    pub struct ExposurePeriods {
        required {
            /// The column of the person, a `u32` code.
            id / get_id: String as into, r _;
            /// The column of the day of each dispensing.
            day / get_day: String as into, r _;
            /// The column of the quantity dispensed, positive and finite.
            quantity / get_quantity: String as into, r _;
            /// One assumption per group, indexed by the group column.
            assumptions / get_assumptions: Vec<Assumption> as list, r _;
        }
        optional {
            /// How the duration of a supply is set.
            dose_rule / get_dose_rule: DoseRule = DoseRule::Default, r _;
            /// What becomes of supply that overlaps the next dispensing.
            stock / get_stock: Stock = Stock::CarryForward, r _;
            /// The column of the first paused day of each pause, in the
            /// pauses table.
            pause_start / get_pause_start: String as into = String::from("pause_start"), r _;
            /// The column of the first day after each pause, in the pauses
            /// table.
            pause_end / get_pause_end: String as into = String::from("pause_end"), r _;
        }
        maybe {
            /// The column of the group of each dispensing, a `u32` code that
            /// indexes the assumptions; a null row belongs to no group. All
            /// rows are group 0 without it.
            group / get_group: String as into, r _;
        }
    }
}

impl ExposurePeriods {
    /// The exposure periods of `table`, with no pauses.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a missing column, a null person, day or quantity
    /// and a quantity that is not positive and finite; and those of
    /// [`exposure_periods`].
    pub fn apply(&self, table: &Table<'_>) -> Result<Episodes, Error> {
        self.run(table, None)
    }

    /// The exposure periods of `table`, with the spans `[pause_start,
    /// pause_end)` of `pauses`, such as hospital stays, in which supply is
    /// not consumed. The pauses table holds the person column too; pauses
    /// of persons without dispensings are not read.
    ///
    /// # Errors
    ///
    /// As [`apply`](Self::apply), and [`Error::Input`] for a missing column
    /// or a null in the pauses.
    pub fn apply_with_pauses(
        &self,
        table: &Table<'_>,
        pauses: &Table<'_>,
    ) -> Result<Episodes, Error> {
        self.run(table, Some(pauses))
    }

    fn run(&self, table: &Table<'_>, pauses: Option<&Table<'_>>) -> Result<Episodes, Error> {
        let sorted = self.sorted(table)?;
        let pause_rows = pauses
            .map(|pauses| {
                pause_rows(
                    pauses,
                    self.get_id(),
                    self.get_pause_start(),
                    self.get_pause_end(),
                    &sorted.persons,
                )
            })
            .transpose()?;
        let pauses = pause_rows.as_ref().map(|(offsets, start, end)| Pauses {
            person_offsets: offsets,
            start: DateCol::of_days(start.as_slice()),
            end: DateCol::of_days(end.as_slice()),
        });
        let periods = exposure_periods(&sorted.dispensings(), &self.supply(pauses.as_ref()))?;
        Ok(Episodes {
            persons: sorted.persons,
            periods,
        })
    }

    /// The supply rule of the specification, with `pauses`.
    fn supply<'a>(&'a self, pauses: Option<&'a Pauses<'a>>) -> Supply<'a> {
        Supply {
            assumptions: self.get_assumptions(),
            rule: *self.get_dose_rule(),
            stock: *self.get_stock(),
            pauses,
        }
    }

    /// The dispensings of `table` sorted by person, rows of a person in row
    /// order.
    fn sorted(&self, table: &Table<'_>) -> Result<SortedDispensings, Error> {
        let who = codes(table, "id", self.get_id())?;
        let day = table.date(self.get_day())?;
        let quantity = table.f64(self.get_quantity())?;
        if let Some(row) = quantity.first_null() {
            return Err(InputError::Missing {
                role: "quantity",
                name: self.get_quantity().clone(),
                row,
            }
            .into());
        }
        let n = who.len();
        length("day", n, day.len())?;
        length("quantity", n, quantity.len())?;
        let group_col = match self.get_group() {
            Some(name) => Some(table.u32(name)?),
            None => None,
        };
        let order = order_by_key(who);
        let (persons, person_offsets) = runs(who, &order);
        let group: Vec<Option<u32>> = order
            .iter()
            .map(|&row| group_col.map_or(Some(0), |col| col.get(row)))
            .collect();
        let days = days_of("day", self.get_day(), day)?;
        Ok(SortedDispensings {
            persons,
            person_offsets,
            group,
            day: order.iter().map(|&row| days[row]).collect(),
            quantity: order.iter().map(|&row| quantity.values()[row]).collect(),
        })
    }
}

/// The dispensings of a table sorted by person, in the layout of
/// [`Dispensings`].
struct SortedDispensings {
    /// The code of each person, ascending.
    persons: Vec<u32>,
    person_offsets: Vec<usize>,
    group: Vec<Option<u32>>,
    day: Vec<Day>,
    quantity: Vec<f64>,
}

impl SortedDispensings {
    fn dispensings(&self) -> Dispensings<'_> {
        Dispensings {
            person_offsets: &self.person_offsets,
            group: &self.group,
            day: DateCol::of_days(self.day.as_slice()),
            quantity: &self.quantity,
        }
    }
}

/// The rows of a query table whose person has dispensings: the row, the
/// person's position among `persons`, the group and the day.
struct Known {
    rows: Vec<usize>,
    person: Vec<u32>,
    group: Vec<u32>,
}

impl Known {
    /// The rows of `who` with a code in the sorted `persons`.
    fn of(persons: &[u32], who: &[u32], group: &[u32]) -> Self {
        let mut known = Self {
            rows: Vec::new(),
            person: Vec::new(),
            group: Vec::new(),
        };
        for (row, code) in who.iter().enumerate() {
            if let Ok(at) = persons.binary_search(code) {
                known.rows.push(row);
                known
                    .person
                    .push(u32::try_from(at).expect("no more persons than u32 codes"));
                known.group.push(group[row]);
            }
        }
        known
    }

    /// The days of `days` at the known rows.
    fn days(&self, days: &[Day]) -> Vec<Day> {
        self.rows.iter().map(|&row| days[row]).collect()
    }

    /// `values` of the known rows spread over `n` rows, `fill` elsewhere.
    fn spread<T: Copy>(&self, n: usize, values: &[T], fill: T) -> Vec<T> {
        let mut out = vec![fill; n];
        for (&row, &value) in self.rows.iter().zip(values) {
            out[row] = value;
        }
        out
    }
}

/// The group codes of a query table: its column `group`, with no null, or
/// group 0 for every row.
fn query_groups(table: &Table<'_>, group: Option<&String>, n: usize) -> Result<Vec<u32>, Error> {
    match group {
        Some(name) => {
            let col = codes(table, "group", name)?;
            length("group", n, col.len())?;
            Ok(col.to_vec())
        }
        None => Ok(vec![0; n]),
    }
}

epistat_core::spec! {
    /// Whether each point of a table, a person and a day such as the day
    /// of a fracture, lies in an exposure period of its person and group,
    /// with the point moved back by `lag_days` days. A period covers a day
    /// $t$ when $\text{start} \le t \lt \text{end}$. A person without
    /// dispensings is unexposed.
    ///
    /// ```
    /// use epistat_core::{Day, Table};
    /// use epistat_register::exposure::{Assumption, ExposedOn, ExposurePeriods};
    ///
    /// let dispensings = Table::builder()
    ///     .col("person", vec![1_u32, 1])
    ///     .col("day", vec![Day::civil(2021, 1, 1)?, Day::civil(2021, 2, 1)?])
    ///     .col("tablets", vec![30.0, 30.0])
    ///     .build()?;
    /// let one_a_day = Assumption {
    ///     dose_default: 1.0,
    ///     dose_min: 1.0,
    ///     dose_max: 1.0,
    ///     max_stock_days: f64::INFINITY,
    ///     grace_days: 0.0,
    /// };
    /// let periods = ExposurePeriods::new("person", "day", "tablets", [one_a_day])
    ///     .apply(&dispensings)?;
    /// let points = Table::builder()
    ///     .col("person", vec![1_u32, 1, 2])
    ///     .col("day", vec![Day::civil(2021, 2, 10)?, Day::civil(2021, 6, 1)?, Day::civil(2021, 2, 10)?])
    ///     .build()?;
    /// let exposed = ExposedOn::new("person", "day").apply(&periods, &points)?;
    /// assert_eq!(exposed, [true, false, false]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct ExposedOn {
        required {
            /// The column of the person of each point, a `u32` code as in
            /// the dispensings.
            id / get_id: String as into, r _;
            /// The column of the day of each point.
            day / get_day: String as into, r _;
        }
        optional {
            /// The days each point is moved back before it is looked up.
            lag_days / get_lag_days: u32 = 0, r _;
        }
        maybe {
            /// The column of the group of each point, a `u32` code as in
            /// the dispensings; every point is group 0 without it.
            group / get_group: String as into, r _;
        }
    }
}

impl ExposedOn {
    /// Whether each row of `points` lies in one of the `periods`.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a missing column, a column of another kind or a
    /// null.
    pub fn apply(&self, periods: &Episodes, points: &Table<'_>) -> Result<Vec<bool>, Error> {
        let who = codes(points, "id", self.get_id())?;
        let n = who.len();
        let day = points.date(self.get_day())?;
        length("day", n, day.len())?;
        let days = days_of("day", self.get_day(), day)?;
        let group = query_groups(points, self.get_group(), n)?;
        let known = Known::of(periods.persons(), who, &group);
        let query = PointTable {
            person: &known.person,
            group: &known.group,
            day: DateCol::of_days(known.days(&days)),
        };
        let found = exposed_on(periods.periods(), &query, *self.get_lag_days())?;
        Ok(known.spread(n, &found, false))
    }
}

/// What a cumulative dose adds up.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum DoseCount {
    /// The quantity of the packs dispensed in the window.
    #[default]
    AtDispensing,
    /// Each supply spread uniformly over its days of supply, under the
    /// assumptions of the dispensings, and the part inside the window.
    OverSupply,
}

epistat_core::spec! {
    /// The cumulative dose of each window of a table, a person and the
    /// days `[start, end)`, from the dispensings that an
    /// [`ExposurePeriods`] reads, with the window moved back by `lag_days`
    /// days. The windows table holds the person column, and the group
    /// column when the dispensings have one, under the dispensings' names.
    /// A person without dispensings has a dose of 0. The doses are summed
    /// in row order.
    ///
    /// ```
    /// use epistat_core::{Day, Table};
    /// use epistat_register::exposure::{Assumption, CumulativeDose, DoseCount, ExposurePeriods};
    ///
    /// let dispensings = Table::builder()
    ///     .col("person", vec![1_u32, 1])
    ///     .col("day", vec![Day::civil(2020, 12, 17)?, Day::civil(2021, 2, 1)?])
    ///     .col("tablets", vec![30.0, 30.0])
    ///     .build()?;
    /// let one_a_day = Assumption {
    ///     dose_default: 1.0,
    ///     dose_min: 1.0,
    ///     dose_max: 1.0,
    ///     max_stock_days: f64::INFINITY,
    ///     grace_days: 0.0,
    /// };
    /// let supply = ExposurePeriods::new("person", "day", "tablets", [one_a_day]);
    /// let years = Table::builder()
    ///     .col("person", vec![1_u32, 1])
    ///     .col("from", vec![Day::civil(2020, 1, 1)?, Day::civil(2021, 1, 1)?])
    ///     .col("to", vec![Day::civil(2021, 1, 1)?, Day::civil(2022, 1, 1)?])
    ///     .build()?;
    /// let packs = CumulativeDose::new(supply.clone(), "from", "to").apply(&dispensings, &years)?;
    /// assert_eq!(packs, [30.0, 30.0]);
    /// let spread = CumulativeDose::new(supply, "from", "to")
    ///     .count(DoseCount::OverSupply)
    ///     .apply(&dispensings, &years)?;
    /// assert_eq!(spread, [15.0, 45.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct CumulativeDose {
        required {
            /// The dispensings: their columns, and under
            /// [`DoseCount::OverSupply`] the assumptions and the rule of
            /// their supply.
            dispensings / get_dispensings: ExposurePeriods, r _;
            /// The column of the first day of each window.
            start / get_start: String as into, r _;
            /// The column of the first day after each window, at least its
            /// start.
            end / get_end: String as into, r _;
        }
        optional {
            /// What the dose adds up.
            count / get_count: DoseCount = DoseCount::AtDispensing, r _;
            /// The days each window is moved back.
            lag_days / get_lag_days: u32 = 0, r _;
        }
    }
}

impl CumulativeDose {
    /// The dose of each row of `windows` from the rows of `dispensings`.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a missing column, a column of another kind or a
    /// null, [`Error::EndBeforeStart`] for a window that ends before it
    /// starts, and under [`DoseCount::OverSupply`] the errors of
    /// [`ExposurePeriods::apply`].
    pub fn apply(&self, dispensings: &Table<'_>, windows: &Table<'_>) -> Result<Vec<f64>, Error> {
        self.run(dispensings, None, windows)
    }

    /// The dose of each row of `windows`, with the supply not consumed in
    /// the pauses of `pauses`, as [`ExposurePeriods::apply_with_pauses`]
    /// reads them. The pauses matter only under [`DoseCount::OverSupply`].
    ///
    /// # Errors
    ///
    /// As [`apply`](Self::apply), and [`Error::Input`] for a missing column
    /// or a null in the pauses.
    pub fn apply_with_pauses(
        &self,
        dispensings: &Table<'_>,
        pauses: &Table<'_>,
        windows: &Table<'_>,
    ) -> Result<Vec<f64>, Error> {
        self.run(dispensings, Some(pauses), windows)
    }

    fn run(
        &self,
        dispensings: &Table<'_>,
        pauses: Option<&Table<'_>>,
        windows: &Table<'_>,
    ) -> Result<Vec<f64>, Error> {
        let spec = self.get_dispensings();
        let sorted = spec.sorted(dispensings)?;
        let who = codes(windows, "id", spec.get_id())?;
        let n = who.len();
        let (start, end) = (
            windows.date(self.get_start())?,
            windows.date(self.get_end())?,
        );
        length("start", n, start.len())?;
        length("end", n, end.len())?;
        let start = days_of("start", self.get_start(), start)?;
        let end = days_of("end", self.get_end(), end)?;
        let group = query_groups(windows, spec.get_group(), n)?;
        let known = Known::of(&sorted.persons, who, &group);
        let query = Windows {
            person: &known.person,
            group: &known.group,
            start: DateCol::of_days(known.days(&start)),
            end: DateCol::of_days(known.days(&end)),
        };
        let pause_rows = pauses
            .map(|pauses| {
                pause_rows(
                    pauses,
                    spec.get_id(),
                    spec.get_pause_start(),
                    spec.get_pause_end(),
                    &sorted.persons,
                )
            })
            .transpose()?;
        let pauses = pause_rows.as_ref().map(|(offsets, start, end)| Pauses {
            person_offsets: offsets,
            start: DateCol::of_days(start.as_slice()),
            end: DateCol::of_days(end.as_slice()),
        });
        let supply = spec.supply(pauses.as_ref());
        let mode = match self.get_count() {
            DoseCount::AtDispensing => DoseMode::AtDispensing,
            DoseCount::OverSupply => DoseMode::ProratedOverSupply(&supply),
        };
        let doses = cumulative_dose(&sorted.dispensings(), &query, *self.get_lag_days(), mode)?;
        Ok(known.spread(n, &doses, 0.0))
    }
}

/// The exposure periods of an [`ExposurePeriods`] specification, ordered by
/// person, group and start.
#[derive(Clone, Debug, PartialEq)]
pub struct Episodes {
    persons: Vec<u32>,
    periods: Periods,
}

impl Episodes {
    /// The periods, whose person is a position in [`persons`](Self::persons).
    #[must_use]
    pub fn periods(&self) -> &Periods {
        &self.periods
    }

    /// The code of each person, in the order of the positions that the
    /// periods use.
    #[must_use]
    pub fn persons(&self) -> &[u32] {
        &self.persons
    }

    /// The number of periods.
    #[must_use]
    pub fn len(&self) -> usize {
        self.periods.len()
    }

    /// Whether there are no periods.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.periods.is_empty()
    }

    /// One row per period: `person`, `group`, `start`, `end` (the real day
    /// the supply runs out), `n_dispensing_days`, `quantity` and
    /// `daily_dose`.
    ///
    /// # Panics
    ///
    /// Never: the columns have one length and distinct names.
    #[must_use]
    pub fn to_table(&self) -> Table<'static> {
        let p = &self.periods;
        Table::builder()
            .col(
                "person",
                p.person()
                    .iter()
                    .map(|&at| self.persons[at as usize])
                    .collect::<Vec<u32>>(),
            )
            .col("group", p.group().to_vec())
            .col("start", p.start().to_vec())
            .col("end", p.end().to_vec())
            .col("n_dispensing_days", p.n_dispensing_days().to_vec())
            .col("quantity", p.quantity().to_vec())
            .col("daily_dose", p.daily_dose().to_vec())
            .build()
            .expect(BUILT)
    }
}

// ---------------------------------------------------------------------------
// Comorbidity

/// A comorbidity index: the conditions and the weights of its score.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum Index {
    /// The Charlson conditions of Quan's ICD-10 coding, with Charlson's
    /// weights of 1987.
    CharlsonOriginal,
    /// The Charlson conditions of Quan's ICD-10 coding, with the weights of
    /// Quan 2011.
    CharlsonQuan2011,
    /// The Charlson conditions of the Danish coding and their weights.
    CharlsonDenmark,
    /// The Elixhauser conditions of Quan's ICD-10 coding, with the weights of
    /// van Walraven.
    ElixhauserVanWalraven,
}

impl Index {
    fn parts(self) -> (ComorbidityMap, ScoreWeights) {
        match self {
            Self::CharlsonOriginal => (ComorbidityMap::charlson_quan_icd10(), charlson_original()),
            Self::CharlsonQuan2011 => (ComorbidityMap::charlson_quan_icd10(), charlson_quan2011()),
            Self::CharlsonDenmark => (
                ComorbidityMap::charlson_denmark(),
                charlson_denmark_weights(),
            ),
            Self::ElixhauserVanWalraven => (
                ComorbidityMap::elixhauser_quan_icd10(),
                elixhauser_van_walraven(),
            ),
        }
    }
}

epistat_core::spec! {
    /// The comorbidity score of each index: the conditions found among the
    /// person's diagnoses in a look-back window up to the index day, with
    /// the hierarchy of the index applied. Diagnoses are rows of one table
    /// and the indices rows of another, both with the person's code.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct Comorbidity {
        required {
            /// The index scored.
            index / get_index: Index, r _;
            /// The look-back window.
            lookback / get_lookback: Lookback, r _;
            /// The column of the person, a `u32` code, in both tables.
            id / get_id: String as into, r _;
        }
        optional {
            /// The column of the diagnosis day, in the diagnoses table, and
            /// of the index day, in the indices table.
            day / get_day: String as into = String::from("day"), r _;
            /// The column of the diagnosis code, in the diagnoses table.
            code / get_code: String as into = String::from("code"), r _;
            /// The column of the first day the register could have recorded
            /// the person, in the indices table.
            history_start / get_history_start: String as into = String::from("history_start"), r _;
            /// Whether a diagnosis on the index day is in the window.
            index_day / get_index_day: IndexDay = IndexDay::Excluded, r _;
            /// The score of an index whose window starts before the recorded
            /// history.
            incomplete_history / get_incomplete_history: IncompleteHistory = IncompleteHistory::Undefined, r _;
        }
    }
}

impl Comorbidity {
    /// The score of each row of `indices`.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a missing column, a null and a diagnosis code
    /// column that is not text; and those of [`flags_at_index`].
    pub fn apply(
        &self,
        diagnoses: &Table<'_>,
        indices: &Table<'_>,
    ) -> Result<ComorbidityScores, Error> {
        let (map, weights) = self.get_index().parts();
        let who = codes(diagnoses, "id", self.get_id())?;
        let day = diagnoses.date(self.get_day())?;
        let text = diagnoses.text(self.get_code())?;
        length("day", who.len(), day.len())?;
        length("code", who.len(), text.len())?;
        let days = days_of("day", self.get_day(), day)?;
        let index_who = codes(indices, "id", self.get_id())?;
        let index_day = indices.date(self.get_day())?;
        let history = indices.date(self.get_history_start())?;
        let order = {
            let mut order: Vec<usize> = (0..who.len()).collect();
            order.sort_by_key(|&row| (who[row], days[row].unix_days()));
            order
        };
        let mut people: Vec<u32> = who.iter().chain(index_who).copied().collect();
        people.sort_unstable();
        people.dedup();
        let at_person = |id: u32| position_of(&people, &id);
        let mut offsets = vec![0_usize; people.len() + 1];
        for &row in &order {
            offsets[at_person(who[row]) + 1] += 1;
        }
        for p in 0..people.len() {
            offsets[p + 1] += offsets[p];
        }
        let mut cache: std::collections::BTreeMap<String, u64> = std::collections::BTreeMap::new();
        let mut mask = Vec::with_capacity(order.len());
        for &row in &order {
            let one = match text.get(row).and_then(normalise_diagnosis_code) {
                None => 0,
                Some(normal) => *cache
                    .entry(normal.full_code.clone())
                    .or_insert_with(|| map.mask(&normal.full_code)),
            };
            mask.push(one);
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "the persons are fewer than the rows of a table a u32 holds"
        )]
        let position: Vec<u32> = index_who.iter().map(|&id| at_person(id) as u32).collect();
        let sorted_days = DateCol::of_days(order.iter().map(|&row| days[row]).collect::<Vec<_>>());
        let flags = flags_at_index(
            &EventRows {
                person_offsets: &offsets,
                day: sorted_days,
                mask: &mask,
                contact: None,
            },
            &IndexTable {
                person: &position,
                day: index_day.clone(),
                history_start: history.clone(),
            },
            *self.get_lookback(),
            *self.get_index_day(),
        )?;
        let mut score = Vec::with_capacity(flags.len());
        let mut found = Vec::with_capacity(flags.len());
        let mut complete = Vec::with_capacity(flags.len());
        for one in &flags {
            score.push(one.score(&map, &weights, *self.get_incomplete_history())?);
            found.push(map.apply_hierarchy(one.flags));
            complete.push(one.history_complete);
        }
        Ok(ComorbidityScores {
            score,
            flags: found,
            history_complete: complete,
        })
    }
}

/// The scores of a [`Comorbidity`] specification, one per index.
#[derive(Clone, Debug, PartialEq)]
pub struct ComorbidityScores {
    score: Vec<Option<f64>>,
    flags: Vec<u64>,
    history_complete: Vec<bool>,
}

impl ComorbidityScores {
    /// The score of each index, [`None`] where the window starts before the
    /// recorded history and the specification leaves such a score
    /// undefined.
    #[must_use]
    pub fn score(&self) -> &[Option<f64>] {
        &self.score
    }

    /// The conditions flagged for each index after the hierarchy, as the bits
    /// of the index's conditions in order.
    #[must_use]
    pub fn flags(&self) -> &[u64] {
        &self.flags
    }

    /// Whether each index's window lies inside the recorded history.
    #[must_use]
    pub fn history_complete(&self) -> &[bool] {
        &self.history_complete
    }

    /// The number of indices.
    #[must_use]
    pub fn len(&self) -> usize {
        self.score.len()
    }

    /// Whether there are no indices.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.score.is_empty()
    }

    /// One row per index: `score`, `flags` and `history_complete`.
    ///
    /// # Panics
    ///
    /// Never: the columns have one length and distinct names.
    #[must_use]
    pub fn to_table(&self) -> Table<'static> {
        Table::builder()
            .col("score", self.score.clone())
            .col("flags", self.flags.clone())
            .col("history_complete", self.history_complete.clone())
            .build()
            .expect(BUILT)
    }
}

// ---------------------------------------------------------------------------
// Calendar years

epistat_core::spec! {
    /// The calendar years each interval spans, with the days of the interval
    /// in each, for prorating an annual value. By default every day counts
    /// and only years with overlap are listed.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct YearOverlaps {
        required {
            /// The column of the first day of each interval.
            start / get_start: String as into, r _;
            /// The column of the last day of each interval.
            end / get_end: String as into, r _;
        }
        optional {
            /// Whether years with no overlap are listed.
            empty_years / get_empty_years: EmptyYears = EmptyYears::Skip, r _;
        }
        maybe {
            /// The first day that counts.
            floor / get_floor: Day, r _;
            /// The last day that counts.
            cap / get_cap: Day, r _;
        }
    }
}

impl YearOverlaps {
    /// The years of every row.
    ///
    /// ```
    /// use epistat_core::Table;
    /// use epistat_register::person_time::YearOverlaps;
    ///
    /// let table = Table::builder()
    ///     .unix_days("from", vec![18_000_i64])
    ///     .unix_days("to", vec![18_800_i64])
    ///     .build()?;
    /// let years = YearOverlaps::new("from", "to").apply(&table)?;
    /// assert_eq!(years.len(), 3);
    /// # Ok::<(), epistat_register::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a missing column, a null and a column that is not
    /// a date.
    pub fn apply(&self, table: &Table<'_>) -> Result<Years, Error> {
        let start = days_of("start", self.get_start(), table.date(self.get_start())?)?;
        let end = days_of("end", self.get_end(), table.date(self.get_end())?)?;
        length("end", start.len(), end.len())?;
        let mut options = YearOverlapOptions::new().empty_years(*self.get_empty_years());
        if let Some(&floor) = self.get_floor() {
            options = options.floor(floor);
        }
        if let Some(&cap) = self.get_cap() {
            options = options.cap(cap);
        }
        let mut row = Vec::new();
        let mut years: Vec<YearOverlap> = Vec::new();
        let mut one = Vec::new();
        for (r, (&s, &e)) in start.iter().zip(&end).enumerate() {
            one.clear();
            calendar_year_overlaps_with(s, e, &options, &mut one);
            #[expect(
                clippy::cast_possible_truncation,
                reason = "the rows are those of a table whose row count a u32 holds"
            )]
            row.extend(std::iter::repeat_n(r as u32, one.len()));
            years.extend(one.iter().copied());
        }
        Ok(Years { row, years })
    }
}

/// The years of a [`YearOverlaps`] specification: one entry per row and year.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Years {
    row: Vec<u32>,
    years: Vec<YearOverlap>,
}

impl Years {
    /// The row each entry came from.
    #[must_use]
    pub fn source_row(&self) -> &[u32] {
        &self.row
    }

    /// The years, in the order of the rows and of the years within a row.
    #[must_use]
    pub fn years(&self) -> &[YearOverlap] {
        &self.years
    }

    /// The number of entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.years.len()
    }

    /// Whether there are no entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.years.is_empty()
    }

    /// One row per entry: `source_row`, `calendar_year`, `overlap_days` and
    /// `calendar_days`.
    ///
    /// # Panics
    ///
    /// Never: the columns have one length and distinct names.
    #[must_use]
    pub fn to_table(&self) -> Table<'static> {
        Table::builder()
            .col("source_row", self.row.clone())
            .col(
                "calendar_year",
                self.years
                    .iter()
                    .map(|y| y.calendar_year)
                    .collect::<Vec<i64>>(),
            )
            .col(
                "overlap_days",
                self.years
                    .iter()
                    .map(|y| y.overlap_days)
                    .collect::<Vec<i64>>(),
            )
            .col(
                "calendar_days",
                self.years
                    .iter()
                    .map(|y| y.calendar_days)
                    .collect::<Vec<i64>>(),
            )
            .build()
            .expect(BUILT)
    }
}

display_as_table!(
    AsOfRows,
    Spans,
    Ages,
    Pieces,
    CaseOutcomes,
    Episodes,
    ComorbidityScores,
    Years
);
