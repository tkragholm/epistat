//! Severe chronic disease in childhood: the Danish paediatric code list of
//! Kristensen et al. \[1\] as extended by Jensen et al. \[2, 3\], and the rule
//! that turns a person's diagnoses into one case.
//!
//! A diagnosis code is upper-cased, the leading Danish register `D` is removed
//! (see [`normalise_diagnosis_code`]), and its 3-character category and
//! 4-character subcategory are tested against the list. Every code on the
//! list falls in one [`DiseaseCategory`], aligned to the ICD-10 chapters.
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
//! boundary, each pinned by a test:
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

use std::collections::{BTreeMap, HashMap};

use epistat_core::{Column, DateCol, Day, FactorCol, InputError, Role, Table, TextCol};

use crate::Error;
use crate::icd10::{Icd10Chapter, NormalisedDiagnosis, normalise_diagnosis_code};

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
    normalise_diagnosis_code(code).and_then(|normalised| category_of_normalised(&normalised))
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

/// A column of text or of a factor's labels.
enum Texts<'t, 'a> {
    Text(&'t TextCol<'a>),
    Factor(&'t FactorCol<'a>),
}

impl<'t, 'a> Texts<'t, 'a> {
    fn read(role: &'static str, name: &str, table: &'t Table<'a>) -> Result<Self, Error> {
        match Role::new(role, name).keep_nulls().column(table)? {
            Column::Text(column) => Ok(Self::Text(column)),
            Column::Factor(column) => Ok(Self::Factor(column)),
            other => Err(InputError::ColumnKind {
                role,
                name: name.to_owned(),
                found: other.kind(),
                expected: "text or a factor",
            }
            .into()),
        }
    }

    fn get(&self, row: usize) -> Option<&'t str> {
        match self {
            Self::Text(column) => column.get(row),
            Self::Factor(column) => column.label(row),
        }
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

/// The SCD inclusion predicate.
///
/// The SCD criteria partition by ICD-10 chapter: the leading code letter selects
/// at most one [`DiseaseCategory`] group, each implemented by a small helper
/// below that returns `Some` when the code meets that group's criteria. `d3` is
/// the 3-character ICD-10 category code and `d4` the 4-character subcategory (see
/// [`NormalisedDiagnosis`]); every group is annotated with the clinical
/// conditions and ICD-10 ranges it captures.
fn category_of_normalised(normalised: &NormalisedDiagnosis) -> Option<DiseaseCategory> {
    let d3 = normalised.category3();
    let d4 = normalised.subcategory4();

    // Dispatch on the ICD-10 chapter letter. `D` covers both the blood and the
    // immune-disorder criteria, which share that chapter.
    match d3.bytes().next()? {
        b'C' => neoplasm(d3),
        b'D' => blood(d4).or_else(|| immunodeficiency(d3)),
        b'E' => metabolic(d3, d4),
        b'G' => neurological(d3, d4),
        b'I' => cardiac(d3),
        b'J' => respiratory(d3, d4),
        b'K' => gastrointestinal(d3),
        b'M' => connective_tissue(d3),
        b'N' => renal(d3),
        b'P' => perinatal(d3, d4),
        b'Q' => congenital(d3, d4),
        _ => None,
    }
}

/// Malignant neoplasms — `C00`–`C99`.
fn neoplasm(d3: &str) -> Option<DiseaseCategory> {
    ("C00"..="C99")
        .contains(&d3)
        .then_some(DiseaseCategory::Neoplasms)
}

/// Aplastic anaemias (`D610/3/8/9`) and infection-associated haemophagocytic
/// syndrome (`D762`).
fn blood(d4: &str) -> Option<DiseaseCategory> {
    let hit = matches!(d4, "D610" | "D613" | "D618" | "D619") || d4 == "D762";
    hit.then_some(DiseaseCategory::Blood)
}

/// Immunodeficiencies — `D80`–`D82`.
fn immunodeficiency(d3: &str) -> Option<DiseaseCategory> {
    matches!(d3, "D80" | "D81" | "D82").then_some(DiseaseCategory::Immunodeficiency)
}

/// Endocrine and metabolic disorders, including cystic fibrosis.
fn metabolic(d3: &str, d4: &str) -> Option<DiseaseCategory> {
    let hit = d3 == "E10" // insulin-dependent diabetes mellitus
        || d3 == "E25" // adrenogenital disorders
        || matches!(d3, "E70" | "E71" | "E72") || d4 == "E730" // amino-acid metabolism
        || ("E74"..="E84").contains(&d3); // metabolism disorders incl. cystic fibrosis
    hit.then_some(DiseaseCategory::Metabolic)
}

/// Chronic neurological disorders (selected chapter VI codes).
fn neurological(d3: &str, d4: &str) -> Option<DiseaseCategory> {
    let hit = d3 == "G12" // spinal muscular atrophy
        || matches!(d4, "G310" | "G318" | "G319") || d3 == "G37" // degenerative/demyelinating
        || d3 == "G40" // epilepsy
        || d3 == "G60" // hereditary/idiopathic neuropathy
        || d4 == "G702" // congenital/developmental myasthenia
        || matches!(d4, "G710" | "G711" | "G712" | "G713") // mitochondrial myopathy
        || d4 == "G736" // myopathy in metabolic diseases
        || d3 == "G80" // cerebral palsy
        || matches!(d4, "G811" | "G821" | "G824") // spastic conditions
        || d3 == "G91" // hydrocephalus
        || d4 == "G941"; // hydrocephalus in neoplastic disease
    hit.then_some(DiseaseCategory::Neurological)
}

/// Chronic heart disease — `I12`, `I27`, `I30`–`I52`.
fn cardiac(d3: &str) -> Option<DiseaseCategory> {
    let hit = d3 == "I12" // hypertensive renal disease
        || d3 == "I27" // pulmonary heart disease
        || ("I30"..="I52").contains(&d3); // other forms of heart disease
    hit.then_some(DiseaseCategory::Cardiac)
}

/// Chronic respiratory disease — `J448`, `J84`.
fn respiratory(d3: &str, d4: &str) -> Option<DiseaseCategory> {
    let hit = d4 == "J448" // other specified COPD
        || d3 == "J84"; // other interstitial pulmonary disease
    hit.then_some(DiseaseCategory::Respiratory)
}

/// Chronic gastrointestinal and liver disease.
fn gastrointestinal(d3: &str) -> Option<DiseaseCategory> {
    let hit = d3 == "K21" // gastro-oesophageal reflux disease
        || matches!(d3, "K50" | "K51") // Crohn disease and ulcerative colitis
        || matches!(d3, "K70" | "K71" | "K72" | "K73" | "K74" | "K75" | "K76" | "K77") // diseases of liver
        || d3 == "K90"; // intestinal malabsorption
    hit.then_some(DiseaseCategory::Gastrointestinal)
}

/// Systemic connective-tissue disease — `M30`–`M35`.
fn connective_tissue(d3: &str) -> Option<DiseaseCategory> {
    matches!(d3, "M30" | "M31" | "M32" | "M33" | "M34" | "M35")
        .then_some(DiseaseCategory::ConnectiveTissue)
}

/// Chronic kidney disease and related nephropathy (selected chapter XIV codes).
fn renal(d3: &str) -> Option<DiseaseCategory> {
    let hit = matches!(d3, "N03" | "N04" | "N05") // nephritic syndrome
        || d3 == "N07" // hereditary nephropathy, not elsewhere classified
        || d3 == "N13" // obstructive and reflux uropathy
        || matches!(d3, "N18" | "N19" | "N25" | "N26" | "N27"); // chronic kidney disease
    hit.then_some(DiseaseCategory::Renal)
}

/// Chronic conditions originating in the perinatal period (selected chapter XVI
/// codes). Matches the published list exactly — `P07` (short gestation / low
/// birth weight) is deliberately excluded; see the module documentation.
fn perinatal(d3: &str, d4: &str) -> Option<DiseaseCategory> {
    let hit = d3 == "P27" // chronic respiratory disease originating perinatally
        || d3 == "P57" // kernicterus
        || matches!(d4, "P910" | "P911" | "P912") // disturbances of cerebral status of newborn
        || ("P941"..="P949").contains(&d4); // disorders of muscle tone of newborns
    hit.then_some(DiseaseCategory::Perinatal)
}

/// Congenital malformations and chromosomal abnormalities (selected chapter XVII
/// codes).
fn congenital(d3: &str, d4: &str) -> Option<DiseaseCategory> {
    let hit = matches!(d3, "Q01" | "Q02" | "Q03" | "Q04" | "Q05" | "Q06" | "Q07") // nervous system
        || matches!(d3, "Q20" | "Q21" | "Q22" | "Q23" | "Q24" | "Q25" | "Q26") // circulatory system
        || matches!(d3, "Q30" | "Q31" | "Q32" | "Q33") // nose, larynx, trachea, bronchus and lung
        || matches!(d3, "Q34" | "Q35" | "Q36" | "Q37") // other respiratory, cleft lip and palate
        || d3 == "Q39"
        || matches!(d3, "Q40" | "Q41" | "Q42" | "Q43" | "Q44")
        || matches!(d4, "Q450" | "Q451" | "Q452" | "Q453") // upper alimentary tract, intestine, pancreas
        || matches!(d3, "Q60" | "Q61" | "Q62" | "Q63" | "Q64") // urinary system
        || d4 == "Q790" // congenital diaphragmatic hernia
        || matches!(d4, "Q792" | "Q793") // exomphalos and gastroschisis
        || d4 == "Q860" // fetal alcohol syndrome (dysmorphic)
        || d3 == "Q87" // malformation syndromes (multiple systems)
        || matches!(d3, "Q90" | "Q91" | "Q92" | "Q93" | "Q94" | "Q95" | "Q96" | "Q97" | "Q98" | "Q99"); // chromosomal abnormalities
    hit.then_some(DiseaseCategory::Congenital)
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

    /// A representative positive code for each included condition, with the
    /// category it must classify into. Codes are in raw register form (`D` + ICD).
    const SCD_POSITIVES: &[(&str, DiseaseCategory)] = &[
        ("DC00", DiseaseCategory::Neoplasms),
        ("DC509", DiseaseCategory::Neoplasms),
        ("DC910", DiseaseCategory::Neoplasms),
        ("DD610", DiseaseCategory::Blood),
        ("DD619", DiseaseCategory::Blood),
        ("DD762", DiseaseCategory::Blood),
        ("DD80", DiseaseCategory::Immunodeficiency),
        ("DD82", DiseaseCategory::Immunodeficiency),
        ("DE10", DiseaseCategory::Metabolic),
        ("DE25", DiseaseCategory::Metabolic),
        ("DE70", DiseaseCategory::Metabolic),
        ("DE730", DiseaseCategory::Metabolic),
        ("DE74", DiseaseCategory::Metabolic),
        ("DE84", DiseaseCategory::Metabolic),
        ("DG12", DiseaseCategory::Neurological),
        ("DG310", DiseaseCategory::Neurological),
        ("DG37", DiseaseCategory::Neurological),
        ("DG40", DiseaseCategory::Neurological),
        ("DG60", DiseaseCategory::Neurological),
        ("DG702", DiseaseCategory::Neurological),
        ("DG711", DiseaseCategory::Neurological),
        ("DG736", DiseaseCategory::Neurological),
        ("DG80", DiseaseCategory::Neurological),
        ("DG811", DiseaseCategory::Neurological),
        ("DG91", DiseaseCategory::Neurological),
        ("DG941", DiseaseCategory::Neurological),
        ("DI12", DiseaseCategory::Cardiac),
        ("DI27", DiseaseCategory::Cardiac),
        ("DI30", DiseaseCategory::Cardiac),
        ("DI52", DiseaseCategory::Cardiac),
        ("DJ448", DiseaseCategory::Respiratory),
        ("DJ84", DiseaseCategory::Respiratory),
        ("DK21", DiseaseCategory::Gastrointestinal),
        ("DK50", DiseaseCategory::Gastrointestinal),
        ("DK70", DiseaseCategory::Gastrointestinal),
        ("DK77", DiseaseCategory::Gastrointestinal),
        ("DK90", DiseaseCategory::Gastrointestinal),
        ("DM30", DiseaseCategory::ConnectiveTissue),
        ("DM35", DiseaseCategory::ConnectiveTissue),
        ("DN03", DiseaseCategory::Renal),
        ("DN07", DiseaseCategory::Renal),
        ("DN13", DiseaseCategory::Renal),
        ("DN18", DiseaseCategory::Renal),
        ("DN27", DiseaseCategory::Renal),
        ("DP27", DiseaseCategory::Perinatal),
        ("DP57", DiseaseCategory::Perinatal),
        ("DP910", DiseaseCategory::Perinatal),
        ("DP945", DiseaseCategory::Perinatal),
        ("DQ01", DiseaseCategory::Congenital),
        ("DQ20", DiseaseCategory::Congenital),
        ("DQ30", DiseaseCategory::Congenital),
        ("DQ35", DiseaseCategory::Congenital),
        ("DQ39", DiseaseCategory::Congenital),
        ("DQ452", DiseaseCategory::Congenital),
        ("DQ60", DiseaseCategory::Congenital),
        ("DQ790", DiseaseCategory::Congenital),
        ("DQ792", DiseaseCategory::Congenital),
        ("DQ860", DiseaseCategory::Congenital),
        ("DQ87", DiseaseCategory::Congenital),
        ("DQ90", DiseaseCategory::Congenital),
        ("DQ99", DiseaseCategory::Congenital),
    ];

    /// Codes that must NOT be SCD, including near-miss codes just outside the
    /// included ICD-10 ranges.
    const NON_SCD_CODES: &[&str] = &[
        "DJ45",  // asthma
        "DJ44",  // COPD (only the specific J448 qualifies)
        "DD55",  // sickle-cell / thalassaemia block (not in R)
        "DD66",  // haemophilia (not in R)
        "DM05",  // rheumatoid arthritis (not in R)
        "DE11",  // type 2 diabetes
        "DI83",  // varicose veins
        "DK86",  // pancreas (not in R)
        "DN20",  // calculus of kidney (not in R)
        "DQ89",  // other congenital (just below the Q90 chromosomal block)
        "DZ000", // general examination
        "DR51",  // headache
        "",      // empty
    ];

    #[test]
    fn matches_known_positive_codes() {
        for (code, expected) in SCD_POSITIVES {
            assert_eq!(
                category_of(code),
                Some(*expected),
                "{code} should classify as {expected:?}"
            );
        }
    }

    #[test]
    fn rejects_non_scd_codes() {
        for code in NON_SCD_CODES {
            assert!(!is_case_code(code), "{code} should not be SCD");
        }
    }

    #[test]
    fn every_category_is_reachable() {
        for category in DiseaseCategory::ALL {
            assert!(
                SCD_POSITIVES
                    .iter()
                    .any(|(code, expected)| *expected == category
                        && category_of(code) == Some(category)),
                "no positive test code reaches {category:?}"
            );
        }
    }

    #[test]
    fn p07_is_excluded_from_scd() {
        // P07 (short gestation / low birth weight, NEC) is NOT part of the
        // published Jensen 2019 code list and is deliberately excluded; including
        // it would over-capture preterm/low-birth-weight infants. See REFERENCES.md.
        assert_eq!(category_of("DP07"), None);
        assert_eq!(category_of("DP070"), None);
        assert_eq!(category_of("DP073"), None);
        // P08 (long gestation / high birth weight) is likewise not included.
        assert_eq!(category_of("DP08"), None);
        // The genuine perinatal codes still qualify.
        assert_eq!(category_of("DP27"), Some(DiseaseCategory::Perinatal));
        assert_eq!(category_of("DP57"), Some(DiseaseCategory::Perinatal));
    }

    #[test]
    fn category_boundaries_are_respected() {
        // I30–I52 range edges.
        assert_eq!(category_of("DI29"), None);
        assert_eq!(category_of("DI53"), None);
        // Endocrine: only E730 qualifies in the E73 block, and the E74–E84
        // range stops before E85.
        assert_eq!(category_of("DE730"), Some(DiseaseCategory::Metabolic));
        assert_eq!(category_of("DE739"), None);
        assert_eq!(category_of("DE85"), None);
        // Q90–Q99 vs Q89.
        assert_eq!(category_of("DQ89"), None);
        assert_eq!(category_of("DQ90"), Some(DiseaseCategory::Congenital));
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

    #[test]
    fn asthma_is_not_on_the_list_but_j448_is() {
        assert!(!is_case_code("DJ45"));
        assert!(!is_case_code("DJ44"));
        assert!(is_case_code("DJ448"));
    }

    /// The six boundaries where the list differs from the published table.
    #[test]
    fn boundaries_differ_from_the_published_table_as_documented() {
        for code in ["DC97", "DI270", "DI529", "DK779", "DQ330", "DQ325", "DP941"] {
            assert!(is_case_code(code), "{code}");
        }
        assert!(!is_case_code("DP940"));
    }
}
