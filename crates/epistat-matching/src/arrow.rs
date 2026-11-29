//! Views and records from Apache Arrow arrays.
//!
//! Enable the cargo feature `arrow`. The module adds `arrow-array` as a
//! dependency and nothing else, at the same version as `epistat-survival`,
//! so both crates take the same Arrow.
//!
//! [`TreatmentData::from_record_batch`](crate::TreatmentData::from_record_batch)
//! builds the view of treatment-group matching from a record batch, its
//! numbers and dates borrowed with their null buffers. A risk-set cohort is
//! built from Arrow columns with [`Col::from_arrow`] and
//! [`DateCol::unix_days`](crate::DateCol::unix_days) given to
//! [`RiskSetCohort::builder`](crate::RiskSetCohort::builder).
//!
//! `ArrowRecords`, deprecated, reads the columns into the engine's records,
//! [`BaseRecord`] and [`BalanceRecord`] and the records of risk-set
//! matching, or into a [`Cohort`]. It turns integer ids into decimal text
//! and codes the ids in text order, so `"10"` comes before `"9"`, as in the
//! views.
//!
//! # The columns of `ArrowRecords`
//!
//! | column | Arrow type |
//! |---|---|
//! | id | `Utf8`, `LargeUtf8`, a dictionary of either, or `Int32`, `Int64`, `UInt32`, `UInt64` |
//! | birth date, death, emigration, entry, event date | `Date32` |
//! | strata, unique key, categorical covariates | `Utf8`, `LargeUtf8` or a dictionary of either |
//! | numeric fields and covariates | `Float64` |
//!
//! An integer id becomes its decimal text. Any other type is an error that
//! names the column, the type found and the types expected. Nothing is cast.
//!
//! # Missing values
//!
//! Each null follows the rule the crate already has for that field.
//!
//! - The id and the birth date are required. A null is an error that names the
//!   column and the row.
//! - A null stratum is a stratum the record does not have, as a record built
//!   without the key. Exact-match constraints on that key refuse the record.
//! - A null numeric field is a field the record does not have, which a
//!   [`Caliper`](crate::constraints::Caliper) on it refuses.
//! - A null unique key, death date, emigration date, entry date or event date
//!   is `None`.
//! - A null or non-finite numeric covariate, and a null categorical covariate,
//!   is [`CovariateValue::Missing`], as [`BalanceRecordBuilder`](crate::BalanceRecordBuilder) makes it.
//!
//! A `NaN` in a numeric field is kept as it is, as it is when given to
//! [`BaseRecord::with_numeric`].
//!
//! # Names in errors
//!
//! The fixed columns are called `id`, `birth_date`, `unique_key`,
//! `death_date`, `emigration_date`, `entry_date` and `event_date` in errors.
//! Strata, numeric fields and covariates are called by the name given with
//! them, which is also the name of the key in the record.
//!
//! # Record batches
//!
//! [`column()`](fn@column) looks a column up in a [`RecordBatch`] by name and lists the
//! columns present when it is missing.
//!
//! ```
//! use std::sync::Arc;
//! use arrow_array::{ArrayRef, Date32Array, RecordBatch, StringArray};
//! use epistat_matching::arrow::column;
//! use epistat_matching::{DateCol, RiskSetCohort};
//! use epistat_core::Col;
//!
//! let batch = RecordBatch::try_from_iter([
//!     ("id", Arc::new(StringArray::from(vec!["a", "b"])) as ArrayRef),
//!     ("birth", Arc::new(Date32Array::from(vec![14_000, 14_100])) as ArrayRef),
//! ])
//! .unwrap();
//! assert!(column(&batch, "sex").is_err());
//! let birth = batch.column(1).as_any().downcast_ref::<Date32Array>().unwrap();
//! let birth = Col::from_arrow(birth.values(), None, 0, birth.len())?;
//! let cohort = RiskSetCohort::builder(&["a", "b"], DateCol::unix_days(birth)).build()?;
//! assert_eq!(cohort.len(), 2);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # Polars and pyarrow
//!
//! No polars dependency is needed. A Polars `Series` exports to Arrow with
//! `to_arrow()`, and a pyarrow table through the Arrow C data interface.
//! Polars stores strings as `Utf8View`, which is not accepted here: cast the
//! column to `large_string` first. A chunked column is several arrays, so
//! rechunk it first.

use crate::Error;
use std::collections::HashMap;
use std::fmt;

use arrow_array::cast::AsArray;
use arrow_array::{
    Array, Date32Array, Float64Array, Int32Array, Int64Array, LargeStringArray, RecordBatch,
    StringArray, UInt32Array, UInt64Array,
};
use epistat_core::Col;
use epistat_core::Day;

use crate::cohort::{Cohort, CohortBuilder};
use crate::types::{BalanceRecord, BaseRecord, CovariateValue, RoleTransitionRecord};
use crate::{DateCol, TreatmentData, TreatmentDataBuilder};

type Result<T> = std::result::Result<T, Error>;

/// The column `name` of `batch`.
///
/// # Errors
///
/// [`Error::MissingColumn`] naming the column and the columns
/// present, when there is no column of that name.
pub fn column<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a dyn Array> {
    batch
        .column_by_name(name)
        .map(|array| &**array)
        .ok_or_else(|| Error::MissingColumn {
            column: name.to_string(),
            present: batch
                .schema_ref()
                .fields()
                .iter()
                .map(|field| field.name().clone())
                .collect(),
        })
}

fn wrong_type(name: &str, array: &dyn Array, expected: &'static str) -> Error {
    Error::WrongType {
        column: name.to_string(),
        found: array.data_type().to_string(),
        expected,
    }
}

const TEXT: &str = "Utf8, LargeUtf8 or a dictionary of either";
const ID: &str = "Utf8, LargeUtf8, a dictionary of either, Int32, Int64, UInt32 or UInt64";

/// A text column read row by row.
enum Text<'a> {
    Utf8(&'a StringArray),
    Large(&'a LargeStringArray),
    Dictionary {
        array: &'a dyn Array,
        keys: Vec<usize>,
        values: Box<Text<'a>>,
    },
}

impl<'a> Text<'a> {
    fn new(name: &str, array: &'a dyn Array, expected: &'static str) -> Result<Self> {
        if let Some(text) = array.as_string_opt::<i32>() {
            return Ok(Self::Utf8(text));
        }
        if let Some(text) = array.as_string_opt::<i64>() {
            return Ok(Self::Large(text));
        }
        if let Some(dictionary) = array.as_any_dictionary_opt() {
            let values = dictionary.values();
            let inner = if let Some(text) = values.as_string_opt::<i32>() {
                Self::Utf8(text)
            } else if let Some(text) = values.as_string_opt::<i64>() {
                Self::Large(text)
            } else {
                return Err(wrong_type(name, array, expected));
            };
            return Ok(Self::Dictionary {
                array,
                keys: dictionary.normalized_keys(),
                values: Box::new(inner),
            });
        }
        Err(wrong_type(name, array, expected))
    }

    fn get(&self, row: usize) -> Option<&'a str> {
        match self {
            Self::Utf8(text) => (!text.is_null(row)).then(|| text.value(row)),
            Self::Large(text) => (!text.is_null(row)).then(|| text.value(row)),
            Self::Dictionary {
                array,
                keys,
                values,
            } => {
                if array.is_null(row) {
                    None
                } else {
                    values.get(keys[row])
                }
            }
        }
    }
}

/// An id column read row by row.
enum Ids<'a> {
    Text(Text<'a>),
    I32(&'a Int32Array),
    I64(&'a Int64Array),
    U32(&'a UInt32Array),
    U64(&'a UInt64Array),
}

impl<'a> Ids<'a> {
    fn new(array: &'a dyn Array) -> Result<Self> {
        let any = array.as_any();
        if let Some(ids) = any.downcast_ref::<Int32Array>() {
            return Ok(Self::I32(ids));
        }
        if let Some(ids) = any.downcast_ref::<Int64Array>() {
            return Ok(Self::I64(ids));
        }
        if let Some(ids) = any.downcast_ref::<UInt32Array>() {
            return Ok(Self::U32(ids));
        }
        if let Some(ids) = any.downcast_ref::<UInt64Array>() {
            return Ok(Self::U64(ids));
        }
        Text::new("id", array, ID).map(Self::Text)
    }

    fn get(&self, row: usize) -> Option<String> {
        match self {
            Self::Text(text) => text.get(row).map(str::to_string),
            Self::I32(ids) => (!ids.is_null(row)).then(|| ids.value(row).to_string()),
            Self::I64(ids) => (!ids.is_null(row)).then(|| ids.value(row).to_string()),
            Self::U32(ids) => (!ids.is_null(row)).then(|| ids.value(row).to_string()),
            Self::U64(ids) => (!ids.is_null(row)).then(|| ids.value(row).to_string()),
        }
    }
}

/// A date column, with the name it is reported under.
struct Dates<'a> {
    name: &'static str,
    array: &'a Date32Array,
}

impl<'a> Dates<'a> {
    fn new(name: &'static str, array: &'a dyn Array, len: usize) -> Result<Self> {
        let typed = array
            .as_any()
            .downcast_ref::<Date32Array>()
            .ok_or_else(|| wrong_type(name, array, "Date32"))?;
        check_len(name, array, len)?;
        Ok(Self { name, array: typed })
    }

    fn get(&self, row: usize) -> Option<Day> {
        (!self.array.is_null(row)).then(|| Day::from_unix_days_i32(self.array.value(row)))
    }

    fn required(&self, row: usize) -> Result<Day> {
        self.get(row).ok_or_else(|| Error::NullValue {
            column: self.name.to_string(),
            row,
        })
    }
}

fn check_len(name: &str, array: &dyn Array, expected: usize) -> Result<()> {
    if array.len() == expected {
        Ok(())
    } else {
        Err(Error::ColumnLength {
            column: name.to_string(),
            found: array.len(),
            expected,
        })
    }
}

fn floats<'a>(name: &str, array: &'a dyn Array, len: usize) -> Result<&'a Float64Array> {
    let typed = array
        .as_any()
        .downcast_ref::<Float64Array>()
        .ok_or_else(|| wrong_type(name, array, "Float64"))?;
    check_len(name, array, len)?;
    Ok(typed)
}

fn texts<'a>(name: &str, array: &'a dyn Array, len: usize) -> Result<Text<'a>> {
    let text = Text::new(name, array, TEXT)?;
    check_len(name, array, len)?;
    Ok(text)
}

/// A covariate column read row by row.
enum Cov<'a> {
    Numeric(&'a Float64Array),
    Categorical(Text<'a>),
}

/// The columns of a cohort, read from Arrow arrays into records.
///
/// Start with [`ArrowRecords::new`] from the id and birth date columns, add
/// the columns the analysis uses, and build the records of the type the
/// matcher takes. The arrays are read when a build method is called, and all
/// must have the length of the id column.
#[doc(hidden)]
#[deprecated(
    since = "0.3.0",
    note = "use TreatmentData::from_record_batch, or Col::from_arrow and DateCol::unix_days with the RiskSetCohort builder; removed in 0.4.0"
)]
#[derive(Clone)]
#[must_use]
pub struct ArrowRecords<'a> {
    id: &'a dyn Array,
    birth_date: &'a dyn Array,
    strata: Vec<(String, &'a dyn Array)>,
    numerics: Vec<(String, &'a dyn Array)>,
    covariates: Vec<(String, &'a dyn Array, bool)>,
    unique_key: Option<&'a dyn Array>,
    death_date: Option<&'a dyn Array>,
    emigration_date: Option<&'a dyn Array>,
    entry_date: Option<&'a dyn Array>,
    event_date: Option<&'a dyn Array>,
}

#[expect(deprecated, reason = "the impls of the deprecated type")]
impl fmt::Debug for ArrowRecords<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ArrowRecords")
            .field("rows", &self.id.len())
            .finish_non_exhaustive()
    }
}

#[expect(deprecated, reason = "the impls of the deprecated type")]
impl<'a> ArrowRecords<'a> {
    /// Start from the id column and the `Date32` birth date column.
    pub fn new(id: &'a dyn Array, birth_date: &'a dyn Array) -> Self {
        Self {
            id,
            birth_date,
            strata: Vec::new(),
            numerics: Vec::new(),
            covariates: Vec::new(),
            unique_key: None,
            death_date: None,
            emigration_date: None,
            entry_date: None,
            event_date: None,
        }
    }

    /// An exact-match stratum, kept under `name`.
    pub fn strata(mut self, name: impl Into<String>, values: &'a dyn Array) -> Self {
        self.strata.push((name.into(), values));
        self
    }

    /// A named numeric field, `Float64`, for calipers.
    pub fn numeric(mut self, name: impl Into<String>, values: &'a dyn Array) -> Self {
        self.numerics.push((name.into(), values));
        self
    }

    /// A numeric covariate for balance records, `Float64`.
    pub fn numeric_covariate(mut self, name: impl Into<String>, values: &'a dyn Array) -> Self {
        self.covariates.push((name.into(), values, true));
        self
    }

    /// A categorical covariate for balance records.
    pub fn categorical_covariate(mut self, name: impl Into<String>, values: &'a dyn Array) -> Self {
        self.covariates.push((name.into(), values, false));
        self
    }

    /// The generic uniqueness key.
    pub fn unique_key(mut self, values: &'a dyn Array) -> Self {
        self.unique_key = Some(values);
        self
    }

    /// The death date, `Date32`.
    pub fn death_date(mut self, dates: &'a dyn Array) -> Self {
        self.death_date = Some(dates);
        self
    }

    /// The emigration date, `Date32`.
    pub fn emigration_date(mut self, dates: &'a dyn Array) -> Self {
        self.emigration_date = Some(dates);
        self
    }

    /// The date from which a record is in the population at risk, `Date32`.
    pub fn entry_date(mut self, dates: &'a dyn Array) -> Self {
        self.entry_date = Some(dates);
        self
    }

    /// The event date of risk-set matching, `Date32`: the date a record
    /// moves from the comparison risk set to the case group, which is the
    /// index date of the matching. Read only by
    /// [`risk_set_records`](Self::risk_set_records).
    pub fn event_date(mut self, dates: &'a dyn Array) -> Self {
        self.event_date = Some(dates);
        self
    }

    /// One [`BaseRecord`] per row. A record's code is the position of its
    /// id among the distinct ids in text order, [`Self::labels`].
    ///
    /// # Errors
    ///
    /// An [`Error`] for a column of the wrong type or length, or a
    /// null in the id or birth date column.
    pub fn base_records(&self) -> Result<Vec<BaseRecord>> {
        self.build(|core, _row| Ok(core))
    }

    /// The distinct ids in text order: the id of code `c` is entry `c`.
    ///
    /// # Errors
    ///
    /// An [`Error`] for an id column of the wrong type or with a null.
    pub fn labels(&self) -> Result<Vec<String>> {
        let (_, labels) = self.codes()?;
        Ok(labels)
    }

    /// The code of each row's id and the distinct ids in text order.
    fn codes(&self) -> Result<(Vec<u32>, Vec<String>)> {
        let ids = Ids::new(self.id)?;
        let texts = (0..self.id.len())
            .map(|row| {
                ids.get(row).ok_or_else(|| Error::NullValue {
                    column: "id".to_string(),
                    row,
                })
            })
            .collect::<Result<Vec<String>>>()?;
        Ok(epistat_core::Codes::from_labels(&texts)?.into_parts())
    }

    /// One [`BalanceRecord`] per row, with the covariates added.
    ///
    /// # Errors
    ///
    /// As [`base_records`](Self::base_records), and for a covariate of the
    /// wrong type or length.
    pub fn balance_records(&self) -> Result<Vec<BalanceRecord>> {
        let len = self.id.len();
        let mut cols = Vec::with_capacity(self.covariates.len());
        for (name, array, numeric) in &self.covariates {
            cols.push((
                name,
                if *numeric {
                    Cov::Numeric(floats(name, *array, len)?)
                } else {
                    Cov::Categorical(texts(name, *array, len)?)
                },
            ));
        }
        self.build(|core, row| {
            let mut covariates = HashMap::with_capacity(cols.len());
            for (name, col) in &cols {
                let value = match col {
                    Cov::Numeric(values) => {
                        if values.is_null(row) || !values.value(row).is_finite() {
                            CovariateValue::Missing
                        } else {
                            CovariateValue::Numeric(values.value(row))
                        }
                    }
                    Cov::Categorical(text) => text.get(row).map_or(CovariateValue::Missing, |v| {
                        CovariateValue::Categorical(v.to_string())
                    }),
                };
                covariates.insert((*name).clone(), value);
            }
            Ok(BalanceRecord { core, covariates })
        })
    }

    /// One `RoleTransitionRecord<BaseRecord>` per row, as risk-set matching
    /// takes. The event date column is optional: without it every
    /// transition date is `None`.
    ///
    /// # Errors
    ///
    /// As [`base_records`](Self::base_records), and for an event date column
    /// of the wrong type or length.
    pub fn risk_set_records(&self) -> Result<Vec<RoleTransitionRecord<BaseRecord>>> {
        let event = self
            .event_date
            .map(|array| Dates::new("event_date", array, self.id.len()))
            .transpose()?;
        self.build(|core, row| {
            let transition = event.as_ref().and_then(|dates| dates.get(row));
            Ok(RoleTransitionRecord::from_record(core, transition))
        })
    }

    /// One [`Cohort`] holding every column, with the event date when it is
    /// given. Its rows are the records of
    /// [`balance_records`](Self::balance_records), and its
    /// [`risk_set_rows`](Cohort::risk_set_rows) those of
    /// [`risk_set_records`](Self::risk_set_records). A numeric field and a
    /// numeric covariate of the same name given the same array share one
    /// column.
    ///
    /// # Errors
    ///
    /// As [`balance_records`](Self::balance_records), and
    /// the error of the cohort when two strata, two numeric fields or two
    /// covariates have one name.
    pub fn cohort(&self) -> Result<Cohort> {
        let len = self.id.len();
        let ids = Ids::new(self.id)?;
        if let Some(row) = (0..len).find(|&row| self.id.is_null(row)) {
            return Err(Error::NullValue {
                column: "id".to_string(),
                row,
            });
        }
        let birth = Dates::new("birth_date", self.birth_date, len)?;
        let birth = (0..len)
            .map(|row| birth.required(row))
            .collect::<Result<Vec<_>>>()?;
        let optional_date = |name, array: Option<&'a dyn Array>| -> Result<_> {
            array
                .map(|array| {
                    let dates = Dates::new(name, array, len)?;
                    Ok((0..len).map(|row| dates.get(row)).collect::<Vec<_>>())
                })
                .transpose()
        };
        let death = optional_date("death_date", self.death_date)?;
        let emigration = optional_date("emigration_date", self.emigration_date)?;
        let entry = optional_date("entry_date", self.entry_date)?;
        let event = optional_date("event_date", self.event_date)?;

        let mut builder =
            Cohort::builder((0..len).map(|row| ids.get(row).unwrap_or_default()), birth);
        for (name, array) in &self.strata {
            let text = texts(name, *array, len)?;
            builder = builder.stratum(name.clone(), (0..len).map(|row| text.get(row)));
        }
        let shared = |name: &str, array: &dyn Array| {
            self.covariates.iter().any(|(other, values, numeric)| {
                *numeric && other == name && std::ptr::addr_eq(*values, array)
            })
        };
        for (name, array) in &self.numerics {
            let values = floats(name, *array, len)?;
            let column = (0..len).map(|row| (!values.is_null(row)).then(|| values.value(row)));
            builder = if shared(name, *array) {
                builder.numeric_field_and_covariate(name.clone(), column)
            } else {
                builder.numeric(name.clone(), column)
            };
        }
        for (name, array, numeric) in &self.covariates {
            if *numeric {
                let is_field = self
                    .numerics
                    .iter()
                    .any(|(other, values)| other == name && std::ptr::addr_eq(*values, *array));
                if is_field {
                    continue;
                }
                let values = floats(name, *array, len)?;
                builder = builder.numeric_covariate(
                    name.clone(),
                    (0..len).map(|row| (!values.is_null(row)).then(|| values.value(row))),
                );
            } else {
                let text = texts(name, *array, len)?;
                builder =
                    builder.categorical_covariate(name.clone(), (0..len).map(|row| text.get(row)));
            }
        }
        if let Some(array) = self.unique_key {
            let text = texts("unique_key", array, len)?;
            builder = builder.unique_key((0..len).map(|row| text.get(row)));
        }
        for (dates, set) in [
            (death, CohortBuilder::death_date as fn(_, _) -> _),
            (emigration, CohortBuilder::emigration_date),
            (entry, CohortBuilder::entry_date),
            (event, CohortBuilder::event_date),
        ] {
            if let Some(dates) = dates {
                builder = set(builder, dates);
            }
        }
        builder.build()
    }

    fn build<T>(&self, finish: impl Fn(BaseRecord, usize) -> Result<T>) -> Result<Vec<T>> {
        let len = self.id.len();
        let (codes, _) = self.codes()?;
        let birth = Dates::new("birth_date", self.birth_date, len)?;
        let strata = self
            .strata
            .iter()
            .map(|(name, array)| Ok((name, texts(name, *array, len)?)))
            .collect::<Result<Vec<_>>>()?;
        let numerics = self
            .numerics
            .iter()
            .map(|(name, array)| Ok((name, floats(name, *array, len)?)))
            .collect::<Result<Vec<_>>>()?;
        let unique = self
            .unique_key
            .map(|array| texts("unique_key", array, len))
            .transpose()?;
        let optional_date = |name, array: Option<&'a dyn Array>| {
            array.map(|array| Dates::new(name, array, len)).transpose()
        };
        let death = optional_date("death_date", self.death_date)?;
        let emigration = optional_date("emigration_date", self.emigration_date)?;
        let entry = optional_date("entry_date", self.entry_date)?;

        let mut out = Vec::with_capacity(len);
        for (row, &code) in codes.iter().enumerate() {
            let mut record = BaseRecord::new(code, birth.required(row)?);
            for (name, text) in &strata {
                if let Some(value) = text.get(row) {
                    record.strata.insert((*name).clone(), value.to_string());
                }
            }
            for (name, values) in &numerics {
                if !values.is_null(row) {
                    record.numerics.insert((*name).clone(), values.value(row));
                }
            }
            record.unique_key = unique
                .as_ref()
                .and_then(|text| text.get(row))
                .map(str::to_string);
            for (target, dates) in [
                (&mut record.death_date, &death),
                (&mut record.emigration_date, &emigration),
                (&mut record.entry_date, &entry),
            ] {
                if let Some(dates) = dates {
                    *target = dates.get(row);
                }
            }
            out.push(finish(record, row)?);
        }
        Ok(out)
    }
}

/// The types [`TreatmentData::from_record_batch`] reads a column of.
const VIEW_COLUMN: &str = "Float64, Utf8, LargeUtf8, a dictionary of either, or Date32";

/// The validity bitmap of `array` and the position of its row 0, as
/// [`Col::from_arrow`] takes them.
fn validity(array: &dyn Array) -> (Option<&[u8]>, usize) {
    array
        .nulls()
        .map_or((None, 0), |nulls| (Some(nulls.validity()), nulls.offset()))
}

/// The builder of a view with the ids of `array` and the treatment
/// `treated`. Integer ids stay integers, and the view orders them by their
/// text.
fn builder_of(array: &dyn Array, treated: Vec<bool>) -> Result<TreatmentDataBuilder<'static>> {
    let null = |row| Error::NullValue {
        column: "id".to_string(),
        row,
    };
    let any = array.as_any();
    macro_rules! integers {
        ($array:ty) => {
            if let Some(ids) = any.downcast_ref::<$array>() {
                if let Some(row) = (0..ids.len()).find(|&row| ids.is_null(row)) {
                    return Err(null(row));
                }
                return Ok(TreatmentData::builder_owning(ids.values(), treated));
            }
        };
    }
    integers!(Int32Array);
    integers!(Int64Array);
    integers!(UInt32Array);
    integers!(UInt64Array);
    let text = Text::new("id", array, ID)?;
    let ids = (0..array.len())
        .map(|row| text.get(row).ok_or_else(|| null(row)))
        .collect::<Result<Vec<&str>>>()?;
    Ok(TreatmentData::builder_owning(&ids, treated))
}

impl TreatmentData {
    /// The builder of a view of `batch`: the ids from the column `id`, the
    /// treatment from the `Boolean` column `treated`, and every other column
    /// by its type, `Float64` as numeric, text as categorical and `Date32`
    /// as a date. Numbers and dates are borrowed with their null buffers;
    /// text is read once into labels. Integer ids are kept as integers and
    /// ordered by their text, `10` before `9`. More columns, or the sampling
    /// weights, are added to the builder before it is built.
    ///
    /// ```
    /// use std::sync::Arc;
    /// use arrow_array::{ArrayRef, BooleanArray, Float64Array, Int64Array, RecordBatch, StringArray};
    /// use epistat_matching::{ColumnKind, TreatmentData};
    ///
    /// let batch = RecordBatch::try_from_iter([
    ///     ("id", Arc::new(Int64Array::from(vec![10, 9, 11, 12])) as ArrayRef),
    ///     ("treat", Arc::new(BooleanArray::from(vec![true, false, true, false])) as ArrayRef),
    ///     ("age", Arc::new(Float64Array::from(vec![Some(31.0), None, Some(40.0), Some(38.0)])) as ArrayRef),
    ///     ("sex", Arc::new(StringArray::from(vec!["f", "m", "m", "f"])) as ArrayRef),
    /// ])
    /// .unwrap();
    /// let data = TreatmentData::from_record_batch(&batch, "id", "treat")?.build()?;
    /// assert_eq!((data.len(), data.n_treated()), (4, 2));
    /// assert_eq!(data.column_kind("age")?, ColumnKind::Numeric);
    /// assert_eq!(data.column_kind("sex")?, ColumnKind::Categorical);
    /// # Ok::<(), epistat_matching::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error::MissingColumn`] when `batch` has no column `id` or
    /// `treated`, [`Error::WrongType`] for a column of another type,
    /// [`Error::NullValue`] for a null id or treatment, and
    /// [`Error::Input`] for a null buffer shorter than its column.
    pub fn from_record_batch<'a>(
        batch: &'a RecordBatch,
        id: &str,
        treated: &str,
    ) -> Result<TreatmentDataBuilder<'a>> {
        let flags = column(batch, treated)?;
        let flags = flags
            .as_boolean_opt()
            .ok_or_else(|| wrong_type(treated, flags, "Boolean"))?;
        let treatment = (0..flags.len())
            .map(|row| {
                if flags.is_null(row) {
                    Err(Error::NullValue {
                        column: treated.to_string(),
                        row,
                    })
                } else {
                    Ok(flags.value(row))
                }
            })
            .collect::<Result<Vec<bool>>>()?;
        let mut builder: TreatmentDataBuilder<'a> = builder_of(column(batch, id)?, treatment)?;
        for (field, array) in batch.schema_ref().fields().iter().zip(batch.columns()) {
            let name = field.name().as_str();
            if name == id || name == treated {
                continue;
            }
            let array = &**array;
            let (bits, offset) = validity(array);
            if let Some(values) = array.as_any().downcast_ref::<Float64Array>() {
                let col = Col::from_arrow(values.values(), bits, offset, values.len())?;
                builder = builder.numeric(name, col);
            } else if let Some(days) = array.as_any().downcast_ref::<Date32Array>() {
                let col = Col::from_arrow(days.values(), bits, offset, days.len())?;
                builder = builder.date(name, DateCol::unix_days(col));
            } else {
                let text = Text::new(name, array, VIEW_COLUMN)?;
                let labels: Vec<Option<&'a str>> =
                    (0..array.len()).map(|row| text.get(row)).collect();
                builder = builder.categorical(name, labels);
            }
        }
        Ok(builder)
    }
}
