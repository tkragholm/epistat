//! Tools for register data: person-time by calendar year, merging of
//! overlapping intervals, connected components of rows that share a key,
//! constant-price deflation, normalisation of ICD-10 codes, age in whole
//! years, code sets for ICD-10, ICD-8 and ATC, event definitions, comorbidity
//! indices, drug exposure episodes, interval sets, Lexis splitting, pedigrees and
//! residence spells.
//!
//! Each data operation is a specification that reads a table's columns by name
//! and returns an output that becomes a table. The slice and options forms
//! they call are public in [`engine`]. The [`prelude`] holds the names a first
//! program uses.
//!
//! Merging overlapping intervals of two people:
//!
//! ```
//! use epistat_register::prelude::*;
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let stays = Table::builder()
//!     .col("person", [1_u32, 1, 1, 2])
//!     .unix_days("from", vec![1_i64, 4, 20, 1])
//!     .unix_days("to", vec![5_i64, 9, 22, 3])
//!     .build()?;
//! let spans = MergeSpans::new("from", "to").id("person").apply(&stays)?;
//! let unix = |days: &[Day]| days.iter().map(|d| d.unix_days()).collect::<Vec<_>>();
//! assert_eq!(unix(spans.start()), [1, 20, 1]);
//! assert_eq!(unix(spans.end()), [9, 22, 3]);
//! # Ok(())
//! # }
//! ```
//!
//! - [`person_time`] converts between day counts and civil dates, with the
//!   SAS epoch of 1960 beside the Unix epoch, and splits an
//!   interval of days across the calendar years it spans, with the length of
//!   each year for prorating an annual value. The civil-date arithmetic is
//!   that of [`epistat_core::day`].
//! - [`spans`] merges intervals that overlap, or lie within a grace of each
//!   other, in one sweep over rows sorted by key and start.
//! - [`relations`] finds the connected components of rows that share a code in
//!   any of several key columns, for example siblings through either parent,
//!   and labels sibling groups as the clusters of a cluster bootstrap.
//! - [`icd10`] normalises ICD-10 diagnosis codes, including the Danish register
//!   prefix, and classifies them into the 22 chapters.
//! - [`age`] computes age in whole years from a birth date under a named rule,
//!   and in completed months.
//! - [`codes`] holds sets of codes written as prefixes and ranges, with
//!   classification of the distinct codes of a column, the levels of ATC and
//!   ICD-10, and ICD-8 beside ICD-10.
//! - [`events`] finds the first event of a definition in a window, whether a
//!   person was already a case before it, and whether a second record confirms
//!   it.
//! - [`comorbidity`] scores the Charlson index and the Elixhauser measure from
//!   diagnosis codes, with look-back windows and hierarchy rules.
//! - [`phenotype`] holds case definitions from diagnosis codes: the Danish
//!   paediatric list of severe chronic disease, and the rule for a definition
//!   declared as ordered lists of code prefixes, with each person's first
//!   qualifying event.
//! - [`exposure`] turns dispensings into periods of drug exposure and
//!   cumulative doses, under assumptions the caller declares.
//! - [`intervals`] intersects, subtracts, complements and clips per-key sets of
//!   half-open intervals.
//! - [`lexis`] cuts follow-up on integer days at calendar years, civil
//!   birthdays, periods and times since entry.
//! - [`lookback`] hides the part of childhood an older birth cohort could not
//!   observe, to emulate its truncated history in a younger one.
//! - [`years_of_life`] splits follow-up from a birthday into years of life,
//!   with death and emigration as exits and censoring at a coverage end;
//!   [`YearsOfLife`] does so for every row of a table.
//! - [`pedigree`] finds siblings, cousins, multiple births, family clusters and
//!   relatedness from the mother and father of each person.
//! - [`perinatal`] bands gestational age, birth weight, parity, maternal age
//!   and the Apgar score, and tells whether a birth is multiple.
//! - [`residence`] turns dated emigrations and immigrations into residence
//!   spells and gives the end of observation; [`ResidentAt`] answers for the
//!   rows of a table by column name.
//! - [`costs`] prices register cost records by the first of an ordered list of
//!   price rules that is present.
//! - `education`, behind the cargo feature `denmark`, holds the ladder of
//!   education states and the route of a programme code.
//! - `income`, behind the cargo feature `denmark`, holds facts of the
//!   Danish income registers that a study corrects for.
//! - `lpr`, behind the cargo feature `denmark`, holds the rules of the Danish
//!   National Patient Register for diagnosis positions, contact classes,
//!   admission modes and broad diagnosis classes, as data and as one function
//!   per rule.
//! - `municipality`, behind the cargo feature `denmark`, translates Danish
//!   municipality codes across the reforms of 2003, 2006 and 2007 and gives
//!   their provinces and regions.
//! - `participation`, behind the cargo feature `denmark`, reads a year's or a
//!   week's participation in education and work, and NEET, from `SOCIO13` and
//!   DREAM.
//! - `school`, behind the cargo feature `denmark`, reads the school years,
//!   months and grades of the school absence register as the deliveries
//!   spell them, and gives the grade a pupil is counted in.
//! - `sep`, behind the cargo feature `denmark`, classifies Danish register
//!   codes for education, labour market, cohabitation and ethnic background
//!   by the SEPLINE guideline and named variants of it, and combines two
//!   parents' values.
//! - [`stays`] joins hospital contacts into stays under a transfer gap and
//!   returns the contacts of each stay.
//! - [`asof`] finds, per key, the dated record in force at a date by a named
//!   policy: the last before, the last on or before, the nearest, with a
//!   maximum gap, a rule for ties and a reading of undated records.
//! - [`snapshots`] picks the yearly snapshot that describes a person on an
//!   index date, keeps a repeated value only when the repeats agree, and picks
//!   the spell of a register delivered as spells that was in force in a year.
//! - [`wtd`] fits the parametric waiting time distribution and gives the
//!   duration of a prescription as a percentile of the time between
//!   redemptions.
//! - [`pre2dup`] estimates drug use periods from each person's own pattern of
//!   purchases, by the PRE2DUP method.
//! - [`cpi`] deflates nominal values to the prices of a reference year with an
//!   annual price index the caller supplies, checked by
//!   [`CpiTable::try_new`]. The Statistics Denmark index is available behind
//!   the cargo feature `denmark` as `CpiTable::denmark`.
//!
//! # Conventions
//!
//! A date column is a [`DateCol`], made with its epoch named:
//! `DateCol::unix` for days since 1970-01-01, `DateCol::sas` for SAS days
//! since 1960-01-01, `DateCol::unix_i32` for Arrow's `Date32`. A null marks
//! a missing date where the function's documentation gives it a meaning, and
//! is refused elsewhere. A single date is a [`Day`], which is made with its
//! epoch named too, so SAS and Unix days cannot be mixed. Dates a function
//! returns are [`Day`]s. Row numbers and
//! component numbers are `u32`, and a function that takes more rows than that
//! refuses them. Every function returns results that depend only on its
//! inputs, never on a thread count or hash order.
//!
//! # Paths
//!
//! Some names are reachable at the root and in the module that defines them. The module path is the canonical one, the path the documentation of
//! the item and the other modules use. The root path is a shorthand for the
//! names most callers need and is kept.
//!
//! | at the root | canonical path |
//! |---|---|
//! | [`Error`], [`CodeItemProblem`], [`CrosswalkProblem`], [`PedigreeProblem`] | `error` (private module, named at the root only) |
//! | [`CpiTable`], `DENMARK_ANNUAL_CPI` | [`cpi`] |
//! | [`AgeRule`], [`LeapBirthday`], [`Age`], [`Ages`], [`age_at`], [`birthday_on_age`] | [`age`] |
//! | [`Icd10Chapter`], [`NormalisedDiagnosis`], [`UnknownChapter`], [`icd10_chapter_label`], [`normalise_diagnosis_code`] | [`icd10`] |
//! | [`EmptyYears`], [`SAS_EPOCH_OFFSET_DAYS`], [`SAS_EPOCH_OFFSET_SECONDS`], [`YearOverlap`], [`YearOverlaps`], [`Years`], [`add_months`], [`add_years`], [`civil_from_days`], [`day_from_sas_seconds`], [`days_from_civil`], [`sas_seconds_to_unix`], [`unix_seconds_to_sas`], [`year_from_days`] | [`person_time`] |
//! | [`connected_components`] | [`relations`] |
//! | [`MergeSpans`], [`Spans`] | [`spans`] |
//!
//! The date arithmetic in [`person_time`] is defined in [`epistat_core::day`],
//! which names the conversions `from_civil`, `to_civil` and `year_of`.
//!
//! ## From R
//!
//! | R | epistat |
//! |---|---|
//! | `Epi::splitLexis`, `popEpi::splitMulti` | [`lexis::Lexis`] with [`lexis::Cut`] |
//! | `Epi::timeBand(x, scale, "left")` after the split | [`lexis::labels`] |
//! | `2 * kinship2::kinship(ped)` | [`pedigree::Pedigree::relatedness`] |
//! | `AdhereR::compute.treatment.episodes` | [`exposure::ExposurePeriods`] |
//! | `comorbidity::comorbidity(map = "charlson_icd10_quan")` | [`comorbidity::ComorbidityMap::charlson_quan_icd10`] |
//! | `comorbidity::comorbidity(map = "elixhauser_icd10_quan")` | [`comorbidity::ComorbidityMap::elixhauser_quan_icd10`] |
//! | `heaven::charlsonIndex` | [`comorbidity::ComorbidityMap::charlson_denmark`] |
#![warn(missing_docs)]

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

pub mod age;
pub mod asof;
pub mod codes;
pub mod comorbidity;
pub mod costs;
pub mod cpi;
mod dates;
mod door;
#[cfg(feature = "denmark")]
pub mod education;
pub mod engine;
mod error;
pub mod events;
pub mod exposure;
pub mod icd10;
#[cfg(feature = "denmark")]
pub mod income;
pub mod intervals;
#[cfg(feature = "denmark")]
mod labels;
pub mod lexis;
pub mod lookback;
#[cfg(feature = "denmark")]
pub mod lpr;
#[cfg(feature = "denmark")]
pub mod municipality;
#[cfg(feature = "denmark")]
pub mod participation;
pub mod pedigree;
pub mod perinatal;
pub mod person_time;
pub mod phenotype;
pub mod pre2dup;
pub mod relations;
pub mod residence;
#[cfg(feature = "denmark")]
pub mod school;
#[cfg(feature = "denmark")]
pub mod sep;
pub mod snapshots;
pub mod spans;
pub mod stays;
mod texts;
pub mod wtd;
pub mod years_of_life;

/// Day counts since 1970-01-01 as the date types the functions take, for
/// the unit tests.
#[cfg(test)]
mod test_days {
    use epistat_core::{DateCol, Day};

    pub(crate) fn uday(days: i64) -> Day {
        Day::from_unix_days(days).expect("a day")
    }

    pub(crate) fn udays(days: &[i64]) -> Vec<Day> {
        days.iter().copied().map(uday).collect()
    }

    pub(crate) fn uodays(days: &[Option<i64>]) -> Vec<Option<Day>> {
        days.iter().map(|d| d.map(uday)).collect()
    }

    pub(crate) fn ucol(days: impl AsRef<[i64]>) -> DateCol<'static> {
        DateCol::unix(days.as_ref().to_vec()).expect("days")
    }

    pub(crate) fn uocol(days: impl AsRef<[Option<i64>]>) -> DateCol<'static> {
        DateCol::of_optional_days(&uodays(days.as_ref()))
    }
}

pub use age::{Age, AgeRule, Ages, LeapBirthday, age_at, birthday_on_age};
pub use asof::AsOf;
pub use comorbidity::Comorbidity;
pub use cpi::CpiTable;
#[cfg(feature = "denmark")]
pub use cpi::DENMARK_ANNUAL_CPI;
pub use error::{CodeItemProblem, CrosswalkProblem, Error, PedigreeProblem};
pub use events::Cases;
pub use exposure::{CumulativeDose, ExposedOn, ExposurePeriods};
pub use lexis::Lexis;
pub use pre2dup::Pre2dup;
pub use residence::ResidentAt;
pub use wtd::Wtd;
pub use years_of_life::YearsOfLife;

pub use epistat_core::Day;
pub use icd10::{
    Icd10Chapter, NormalisedDiagnosis, UnknownChapter, icd10_chapter_label,
    normalise_diagnosis_code, strip_register_prefix,
};
pub use person_time::{
    EmptyYears, SAS_EPOCH_OFFSET_DAYS, SAS_EPOCH_OFFSET_SECONDS, YearOverlap, YearOverlaps, Years,
    add_months, add_years, civil_from_days, day_from_sas_seconds, days_from_civil,
    sas_seconds_to_unix, unix_seconds_to_sas, year_from_days,
};
pub use relations::connected_components;
pub use spans::{MergeSpans, Spans};

// Types of other crates that the public signatures name, so that a caller
// needs no second dependency, and no second version of one, to use them.
pub use epistat_core::spec::{List, Setter};
pub use epistat_core::{
    Classify, Coefficients, Concept, DateCol, Epoch, ErrorKind, FitError, FitPolicy, Glance,
    InputError, Level, Table, VarianceKind,
};
pub use epistat_optim::Error as OptimError;

/// The names a program that reads tables uses: core's prelude, the
/// specifications of the table doors, their outputs and the values their
/// setters take. The slice forms are in [`engine`].
///
/// ```
/// use epistat_register::prelude::*;
///
/// let people = Table::builder()
///     .col("born", [Day::civil(2000, 2, 29)?])
///     .col("on", [Day::civil(2019, 2, 28)?])
///     .build()?;
/// let rule = AgeRule::CivilYears(LeapBirthday::March1);
/// let ages = Age::new("born", "on", rule).apply(&people)?;
/// assert_eq!(ages.ages(), [Some(18)]);
///
/// let stays = Table::builder()
///     .col("from", [Day::civil(2019, 7, 1)?])
///     .col("to", [Day::civil(2021, 3, 31)?])
///     .build()?;
/// let years = YearOverlaps::new("from", "to").apply(&stays)?;
/// assert_eq!(years.len(), 3);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub mod prelude {
    pub use epistat_core::DateCol;
    pub use epistat_core::prelude::*;

    pub use crate::age::{Age, AgeRule, Ages, LeapBirthday};
    pub use crate::asof::{AsOf, AsOfRows, AsofTies, Granularity, Roll, Undated};
    pub use crate::comorbidity::{
        Comorbidity, ComorbidityScores, IncompleteHistory, Index, IndexDay,
    };
    pub use crate::cpi::CpiTable;
    pub use crate::events::{CaseDate, CaseOutcomes, Cases, ConfirmBy, Definition, Lookback, Rule};
    pub use crate::exposure::{
        Assumption, CumulativeDose, DoseCount, DoseRule, Episodes, ExposedOn, ExposurePeriods,
        Stock,
    };
    pub use crate::lexis::{Cut, Lexis, Pieces};
    pub use crate::person_time::{EmptyYears, YearOverlap, YearOverlaps, Years};
    pub use crate::pre2dup::{DrugUsePeriods, GroupParameters, Pre2dup};
    pub use crate::residence::{ResidenceRows, ResidentAt, SpellEnd};
    pub use crate::spans::{MergeSpans, Spans};
    pub use crate::wtd::{WaitingTime, Wtd, WtdFamily, WtdFit};
    pub use crate::years_of_life::{LifeYears, YearsOfLife};
}
