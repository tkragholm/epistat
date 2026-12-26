//! Severe chronic disease in childhood: the Danish paediatric code list of
//! Kristensen et al. \[1\] as extended by Jensen et al. \[2, 3\], and the rule
//! that turns a person's diagnoses into one case.
//!
//! The list is data: [`CONDITIONS`] holds its 48 conditions with their codes,
//! and [`condition_of`] and [`category_of`] classify from it. A code is
//! upper-cased, the leading Danish register `D` is removed (see
//! [`normalise_diagnosis_code`]) and its first four characters are looked up.
//! Every code on the list falls in one condition and one [`DiseaseCategory`],
//! aligned to the ICD-10 chapters. The rule reads nothing but the code: which
//! contacts and diagnosis positions count is the caller's.
//!
//! ```
//! use epistat_register::phenotype::severe_chronic_disease::{DiseaseCategory, category_of};
//!
//! assert_eq!(category_of("DC910"), Some(DiseaseCategory::Neoplasms)); // leukaemia
//! assert_eq!(category_of("DE10"), Some(DiseaseCategory::Metabolic)); // type 1 diabetes
//! assert_eq!(category_of("DJ45"), None); // asthma
//! ```
//!
//! [`first_diagnoses`] gives each person with a qualifying code the earliest
//! qualifying date, the ICD-10 chapter of the code on that date, and the
//! categories of all their qualifying codes.
//!
//! # Differences from the published list
//!
//! Jensen et al. 2019 \[2\], S1 File, Table B, is the list as published. Of
//! its 48 conditions, 42 are reproduced as they stand and six differ at a code
//! boundary, each pinned by a test ([`Condition::beyond_published`] and
//! [`Condition::left_out`] give the codes):
//!
//! | condition | published | here |
//! | --- | --- | --- |
//! | malignant neoplasms | `C00.0`–`C96.9` | `C00`–`C99`, so also `C97` |
//! | pulmonary heart disease | `I27.1`–`I27.9` | all of `I27`, so also `I27.0` |
//! | other heart disease | `I30.0`–`I52.8` | `I30`–`I52`, so also `I52.9` |
//! | diseases of liver | `K70.0`–`K77.8` | `K70`–`K77`, so also `K77.9` |
//! | muscle tone of the newborn | `P94.0`–`P94.9` | `P94.1`–`P94.9`, without `P94.0` |
//! | trachea, bronchus and lung | `Q30.0`–`Q32.4` | `Q30`–`Q33`, so also `Q32.5`–`Q33.9` |
//!
//! No condition is added. `P07`, short gestation and low birth weight, is on
//! neither published list and is left out: it would count most preterm
//! infants as cases. Congenital viral infections, `P35`, are excluded as in
//! \[2\].
//!
//! # References
//!
//! 1. Kristensen K, et al. Chronic diseases, chromosomal abnormalities, and
//!    congenital malformations as risk factors for respiratory syncytial
//!    virus hospitalization: a population-based cohort study. Clin Infect Dis
//!    2012;54(6):810-817. doi:10.1093/cid/cir928
//! 2. Jensen A, et al. Risk factors of post-discharge under-five mortality
//!    among Danish children 1997-2016: a register-based study. PLoS One
//!    2019;14(12):e0226045. doi:10.1371/journal.pone.0226045
//! 3. Jensen A, et al. Socioeconomic background affects mortality in Danish
//!    children with severe chronic disease. Acta Paediatr
//!    2022;111(12):2393-2399. doi:10.1111/apa.16540
//!
//! [`normalise_diagnosis_code`]: crate::icd10::normalise_diagnosis_code

mod conditions;

use std::collections::{BTreeMap, HashMap};

use epistat_core::{DateCol, Day, InputError, Role, Table};

use crate::Error;
use crate::icd10::Icd10Chapter;
use crate::texts::Texts;

pub use conditions::{CONDITIONS, Condition, ListedBy, MALFORMED_CODES, condition_of};

/// The clinical disease categories of the SCD definition, following the
/// groupings of the published code list.
///
/// Each category is aligned to an ICD-10 chapter. Two conditions sit in a
/// chapter that differs from their clinical description and are grouped by
/// chapter: hypertensive renal disease (`I12`) is grouped under [`Cardiac`] and
/// perinatal chronic respiratory disease (`P27`) under [`Perinatal`].
///
/// [`Cardiac`]: DiseaseCategory::Cardiac
/// [`Perinatal`]: DiseaseCategory::Perinatal
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DiseaseCategory {
    /// Malignant neoplasms — `C00`–`C99`.
    Neoplasms,
    /// Aplastic anaemias and haemophagocytic syndrome — `D610/3/8/9`, `D762`.
    Blood,
    /// Immunodeficiencies — `D80`–`D82`.
    Immunodeficiency,
    /// Endocrine and metabolic disorders, incl. cystic fibrosis — selected `E`.
    Metabolic,
    /// Chronic neurological disorders — selected `G`.
    Neurological,
    /// Chronic heart disease — `I12`, `I27`, `I30`–`I52`.
    Cardiac,
    /// Chronic respiratory disease — `J448`, `J84`.
    Respiratory,
    /// Chronic gastrointestinal and liver disease — `K21`, `K50`/`K51`, `K70`–`K77`, `K90`.
    Gastrointestinal,
    /// Systemic connective-tissue disease — `M30`–`M35`.
    ConnectiveTissue,
    /// Chronic kidney disease and related nephropathy — selected `N`.
    Renal,
    /// Chronic conditions originating in the perinatal period — selected `P`.
    Perinatal,
    /// Congenital malformations and chromosomal abnormalities — selected `Q`.
    Congenital,
}

impl DiseaseCategory {
    /// Every category, in canonical order, the order of [`Categories`].
    pub const ALL: [Self; 12] = [
        Self::Neoplasms,
        Self::Blood,
        Self::Immunodeficiency,
        Self::Metabolic,
        Self::Neurological,
        Self::Cardiac,
        Self::Respiratory,
        Self::Gastrointestinal,
        Self::ConnectiveTissue,
        Self::Renal,
        Self::Perinatal,
        Self::Congenital,
    ];

    /// The stable string key of the category.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Neoplasms => "neoplasms",
            Self::Blood => "blood_disorders",
            Self::Immunodeficiency => "immunodeficiency",
            Self::Metabolic => "endocrine_metabolic",
            Self::Neurological => "neurological",
            Self::Cardiac => "cardiac",
            Self::Respiratory => "respiratory",
            Self::Gastrointestinal => "gastrointestinal",
            Self::ConnectiveTissue => "connective_tissue",
            Self::Renal => "renal",
            Self::Perinatal => "perinatal",
            Self::Congenital => "congenital",
        }
    }
}

/// The category of `code` on the list, or `None` when it is not on it.
#[must_use]
pub fn category_of(code: &str) -> Option<DiseaseCategory> {
    condition_of(code).map(|condition| condition.category)
}

/// Whether `code` is on the list.
#[must_use]
pub fn is_case_code(code: &str) -> bool {
    category_of(code).is_some()
}

/// A set of [`DiseaseCategory`], one bit per category in the order of
/// [`DiseaseCategory::ALL`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Categories(u16);

impl Categories {
    const fn bit(category: DiseaseCategory) -> u16 {
        1 << category as u16
    }

    /// The set with `category` added.
    #[must_use]
    pub const fn with(self, category: DiseaseCategory) -> Self {
        Self(self.0 | Self::bit(category))
    }

    /// Whether `category` is in the set.
    #[must_use]
    pub const fn contains(self, category: DiseaseCategory) -> bool {
        self.0 & Self::bit(category) != 0
    }

    /// The categories in the set, in canonical order.
    pub fn iter(self) -> impl Iterator<Item = DiseaseCategory> {
        DiseaseCategory::ALL
            .into_iter()
            .filter(move |&category| self.contains(category))
    }
}

/// A person's case: the earliest qualifying diagnosis and every category met.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FirstDiagnosis {
    /// The earliest date of a qualifying diagnosis, `None` when no
    /// qualifying diagnosis is dated.
    pub date: Option<Day>,
    /// The ICD-10 chapter of the first qualifying code seen on that date, or
    /// of the first undated one while no dated one is seen.
    pub chapter: Option<Icd10Chapter>,
    /// The categories of all the person's qualifying codes.
    pub categories: Categories,
}

impl FirstDiagnosis {
    fn add(&mut self, date: Option<Day>, category: DiseaseCategory, chapter: Option<Icd10Chapter>) {
        match (date, self.date) {
            (Some(date), Some(first)) if date < first => {
                self.date = Some(date);
                self.chapter = chapter;
            }
            (Some(date), Some(first)) if date == first && self.chapter.is_none() => {
                self.chapter = chapter;
            }
            (Some(date), None) => {
                self.date = Some(date);
                self.chapter = chapter;
            }
            (None, _) if self.chapter.is_none() => self.chapter = chapter,
            _ => {}
        }
        self.categories = self.categories.with(category);
    }
}

/// What [`first_diagnoses`] passed over: quality signals about the input, not
/// errors.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    /// Rows with a blank code.
    pub blank_codes: usize,
    /// Qualifying rows without a date.
    pub undated: usize,
    /// Rows whose code is not on the list.
    pub not_on_list: usize,
}

/// The case of each person with a qualifying code, sorted by person, from
/// rows of `people`, `codes` and `dates`.
///
/// # Errors
///
/// [`InputError::Length`] when the three columns differ in length.
pub fn first_diagnoses<K, C>(
    people: &[K],
    codes: &[C],
    dates: &DateCol<'_>,
) -> Result<(Vec<(K, FirstDiagnosis)>, Counts), InputError>
where
    K: Ord + Clone,
    C: AsRef<str>,
{
    for (what, found) in [("codes", codes.len()), ("dates", dates.len())] {
        if found != people.len() {
            return Err(InputError::Length {
                what,
                expected: people.len(),
                found,
            });
        }
    }
    let mut counts = Counts::default();
    let mut cases: BTreeMap<K, FirstDiagnosis> = BTreeMap::new();
    // A register repeats each code many times, so each distinct code is
    // classified once.
    let mut classified: HashMap<&str, Option<(DiseaseCategory, Option<Icd10Chapter>)>> =
        HashMap::new();
    for (row, (person, code)) in people.iter().zip(codes).enumerate() {
        let date = dates.day(row);
        let code = code.as_ref();
        if code.trim().is_empty() {
            counts.blank_codes += 1;
            continue;
        }
        let found = *classified.entry(code).or_insert_with(|| {
            category_of(code).map(|category| (category, Icd10Chapter::from_diagnosis_code(code)))
        });
        let Some((category, chapter)) = found else {
            counts.not_on_list += 1;
            continue;
        };
        if date.is_none() {
            counts.undated += 1;
        }
        cases
            .entry(person.clone())
            .or_default()
            .add(date, category, chapter);
    }
    Ok((cases.into_iter().collect(), counts))
}

epistat_core::spec! {
    /// The diagnoses on the list, one row per person, code and day, from a
    /// table of diagnoses with one row per record.
    ///
    /// A register repeats a diagnosis for every contact it was given at, and
    /// at one contact it can stand in more than one position. Which records
    /// count, by the position of the diagnosis or the kind of contact, is the
    /// definition of a study, so it is a column of the caller's
    /// ([`include`](Self::include)).
    ///
    /// Rows without a person or a code are not read. A diagnosis without a
    /// day is kept as a row of its own, since it shows that the person has
    /// the disease but not since when.
    ///
    /// ```
    /// use epistat_core::Table;
    /// use epistat_register::phenotype::severe_chronic_disease::ListedDiagnoses;
    ///
    /// // Asthma (J45) is not on the list.
    /// let records = Table::builder()
    ///     .col("person", &["bo", "anna", "anna", "anna"])
    ///     .col("code", &["DC910", "DE10", "DE10", "DJ45"])
    ///     .unix_days("day", vec![9_i64, 5, 5, 3])
    ///     .build()?;
    /// let found = ListedDiagnoses::new("person", "code", "day").apply(&records)?;
    /// assert_eq!(found.rows(), [1, 0]);
    /// assert_eq!(found.category()[1].as_str(), "neoplasms");
    /// # Ok::<(), epistat_register::Error>(())
    /// ```
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct ListedDiagnoses {
        required {
            /// The column of the person, text or a factor.
            id / get_id: String as into, r _;
            /// The column of the diagnosis code, text or a factor, with or
            /// without the leading `D` of the Danish registers.
            code / get_code: String as into, r _;
            /// The column of the day of the diagnosis.
            day / get_day: String as into, r _;
        }
        maybe {
            /// The column of whether a record counts, true or false. Every
            /// record counts without it.
            include / get_include: String as into, r _;
        }
    }
}

impl ListedDiagnoses {
    /// The diagnoses of `records` on the list, in order of person, day and
    /// code, a missing day first. Persons and codes are in the order of their
    /// text.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a missing column or one of a kind its role does
    /// not read, and for a null in the `include` column.
    pub fn apply(&self, records: &Table<'_>) -> Result<DiagnosisRows, Error> {
        let person = Texts::read("id", self.get_id(), records)?;
        let code = Texts::read("code", self.get_code(), records)?;
        let day = Role::new("day", self.get_day())
            .keep_nulls()
            .date(records)?;
        let include = self
            .get_include()
            .map(|name| Role::new("include", name).binary(records))
            .transpose()?;
        // A register repeats each code many times, so each distinct code is
        // classified once.
        let mut classified: HashMap<&str, Option<DiseaseCategory>> = HashMap::new();
        let mut first: HashMap<(&str, Option<i64>, &str), (usize, DiseaseCategory)> =
            HashMap::new();
        for row in 0..records.n_rows() {
            if include
                .as_ref()
                .is_some_and(|include| include.get(row) != Some(true))
            {
                continue;
            }
            let (Some(person), Some(code)) = (person.get(row), code.get(row)) else {
                continue;
            };
            let category = *classified.entry(code).or_insert_with(|| category_of(code));
            if let Some(category) = category {
                first
                    .entry((person, day.get(row), code))
                    .or_insert((row, category));
            }
        }
        let mut kept: Vec<_> = first.into_iter().collect();
        kept.sort_unstable_by_key(|(key, _)| *key);
        let mut found = DiagnosisRows {
            names: [
                self.get_id().clone(),
                self.get_code().clone(),
                self.get_day().clone(),
            ],
            ..DiagnosisRows::default()
        };
        for ((person, day, code), (row, category)) in kept {
            found.rows.push(row);
            found.person.push(person.to_owned());
            found.code.push(code.to_owned());
            found.day.push(day.and_then(Day::from_unix_days));
            found.category.push(category);
            found.chapter.push(Icd10Chapter::from_diagnosis_code(code));
        }
        Ok(found)
    }
}

/// The diagnoses a [`ListedDiagnoses`] finds, one row per person, code and
/// day.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DiagnosisRows {
    /// The names of the person, the code and the day.
    names: [String; 3],
    rows: Vec<usize>,
    person: Vec<String>,
    code: Vec<String>,
    day: Vec<Option<Day>>,
    category: Vec<DiseaseCategory>,
    chapter: Vec<Option<Icd10Chapter>>,
}

impl DiagnosisRows {
    /// The first record of each diagnosis, as its row in the table.
    #[must_use]
    pub fn rows(&self) -> &[usize] {
        &self.rows
    }

    /// The category of each diagnosis.
    #[must_use]
    pub fn category(&self) -> &[DiseaseCategory] {
        &self.category
    }

    /// The ICD-10 chapter of each diagnosis.
    #[must_use]
    pub fn chapter(&self) -> &[Option<Icd10Chapter>] {
        &self.chapter
    }

    /// One row per diagnosis: the person, the code and the day under their
    /// own names, `chapter` with the label of the ICD-10 chapter and
    /// `category` with the key of the category.
    ///
    /// # Errors
    ///
    /// [`InputError`] when a column of the records is itself named `chapter`
    /// or `category`.
    pub fn to_table(&self) -> Result<Table<'static>, InputError> {
        let [person, code, day] = self.names.clone();
        let chapter: Vec<Option<&str>> = self
            .chapter
            .iter()
            .map(|chapter| chapter.map(Icd10Chapter::as_label))
            .collect();
        let category: Vec<&str> = self.category.iter().map(|c| c.as_str()).collect();
        Table::builder()
            .col(person, self.person.clone())
            .col(code, self.code.clone())
            .col(day, self.day.clone())
            .col("chapter", chapter)
            .col("category", category)
            .build()
    }
}

/// The codes not on the list with how often each occurs, most frequent first
/// and then by code, leaving out blank codes. A check for codes the list may
/// be expected to hold, and for malformed codes.
pub fn codes_not_on_list<C: AsRef<str>>(codes: &[C]) -> Vec<(String, usize)> {
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for code in codes {
        let code = code.as_ref().trim();
        if !code.is_empty() && !is_case_code(code) {
            *counts.entry(code).or_default() += 1;
        }
    }
    let mut entries: Vec<(String, usize)> = counts
        .into_iter()
        .map(|(code, n)| (code.to_owned(), n))
        .collect();
    entries.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    entries
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_days::*;

    #[test]
    fn a_diagnosis_is_listed_once_per_person_and_day_and_undated_ones_first() {
        let records = Table::builder()
            .col(
                "person",
                [
                    Some("b"),
                    Some("a"),
                    Some("a"),
                    Some("a"),
                    None,
                    Some("a"),
                    Some("b"),
                ]
                .map(|id| id.map(str::to_owned))
                .to_vec(),
            )
            .col(
                "code",
                ["DE10", "DE10", "DE10", "DC910", "DE10", "DJ45", "DE10"],
            )
            .col(
                "day",
                uodays(&[Some(4), Some(9), None, Some(9), Some(1), Some(1), Some(4)]),
            )
            .col("keep", [false, true, true, true, true, true, true])
            .build()
            .unwrap();
        let spec = ListedDiagnoses::new("person", "code", "day");
        let found = spec.apply(&records).unwrap();
        assert_eq!(found.rows(), [2, 3, 1, 0]);
        let found = spec.include("keep").apply(&records).unwrap();
        assert_eq!(found.rows(), [2, 3, 1, 6]);
        assert_eq!(found.chapter()[1], Some(Icd10Chapter::Neoplasms));
        let table = found.to_table().unwrap();
        assert_eq!(
            table.names().collect::<Vec<_>>(),
            ["person", "code", "day", "chapter", "category"]
        );
        assert_eq!(
            table.text("category").unwrap().get(0),
            Some("endocrine_metabolic")
        );
        assert_eq!(table.date("day").unwrap().day(0), None);
    }

    #[test]
    fn p07_is_excluded_from_scd() {
        // P07 (short gestation and low birth weight) is not on the published
        // list. With it most preterm infants would count as cases.
        assert_eq!(category_of("DP07"), None);
        assert_eq!(category_of("DP070"), None);
        assert_eq!(category_of("DP073"), None);
        // P08 (long gestation / high birth weight) is likewise not included.
        assert_eq!(category_of("DP08"), None);
        // The genuine perinatal codes still qualify.
        assert_eq!(category_of("DP27"), Some(DiseaseCategory::Perinatal));
        assert_eq!(category_of("DP57"), Some(DiseaseCategory::Perinatal));
    }

    fn day(y: i64, m: i64, d: i64) -> i64 {
        crate::person_time::days_from_civil(y, m, d)
    }

    #[test]
    fn the_case_is_dated_by_its_earliest_qualifying_diagnosis() {
        let (cases, counts) = first_diagnoses(
            &["child"; 4],
            &["DE10", "DC910", "DJ06", "DJ45"],
            &uocol([
                Some(day(2017, 6, 1)),
                Some(day(2015, 9, 9)),
                Some(day(2014, 1, 1)),
                Some(day(2013, 1, 1)),
            ]),
        )
        .unwrap();
        let [(person, case)] = cases.as_slice() else {
            panic!("one case")
        };
        assert_eq!(*person, "child");
        assert_eq!(case.date, Some(uday(day(2015, 9, 9))));
        assert_eq!(case.chapter, Some(Icd10Chapter::Neoplasms));
        assert_eq!(
            case.categories.iter().collect::<Vec<_>>(),
            [DiseaseCategory::Neoplasms, DiseaseCategory::Metabolic]
        );
        assert_eq!(counts.not_on_list, 2);
    }

    #[test]
    fn the_counts_name_blank_undated_and_unlisted_rows() {
        let (cases, counts) = first_diagnoses(
            &["p1", "p1", "p1", "p2"],
            &["   ", "DE10", "DJ45", "DZ000"],
            &uocol([
                Some(day(2015, 1, 1)),
                None,
                Some(day(2015, 1, 1)),
                Some(day(2015, 1, 1)),
            ]),
        )
        .unwrap();
        assert_eq!(
            counts,
            Counts {
                blank_codes: 1,
                undated: 1,
                not_on_list: 2
            }
        );
        assert_eq!(cases.len(), 1);
        assert_eq!(cases[0].1.date, None);
        assert_eq!(cases[0].1.chapter, Some(Icd10Chapter::Endocrine));
    }

    #[test]
    fn cases_come_sorted_by_person() {
        let (cases, _) = first_diagnoses(
            &["p3", "p1", "p2"],
            &["DE10"; 3],
            &uocol([Some(day(2015, 1, 1)); 3]),
        )
        .unwrap();
        let people: Vec<&str> = cases.iter().map(|(p, _)| *p).collect();
        assert_eq!(people, ["p1", "p2", "p3"]);
        let (none, counts) = first_diagnoses::<&str, &str>(&[], &[], &ucol([])).unwrap();
        assert_eq!(none.len(), 0);
        assert_eq!(counts, Counts::default());
    }

    #[test]
    fn columns_of_different_lengths_are_refused() {
        assert!(first_diagnoses(&["p1"], &["DE10", "DE10"], &uocol([None])).is_err());
    }

    #[test]
    fn codes_not_on_the_list_are_tallied_by_frequency() {
        let tally = codes_not_on_list(&["DJ45", "DJ45", "DE10", " ", "DZ000"]);
        assert_eq!(tally, [("DJ45".to_owned(), 2), ("DZ000".to_owned(), 1)]);
    }
}
