//! The list as data: its conditions, and the classifier made from them.

use std::sync::LazyLock;

use super::{DiseaseCategory, DiseaseCategory as In};
use crate::codes::{CodeSet, icd10_text};
use crate::icd10::normalise_diagnosis_code;

/// The publication that put a condition on the list.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ListedBy {
    /// Kristensen et al. 2012, reference 1 of the [module](super).
    Kristensen2012,
    /// Jensen et al. 2019, reference 2, who added it to that list.
    Jensen2019,
}

/// One condition of the list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Condition {
    /// The stable key of the condition.
    pub key: &'static str,
    /// The category that holds it.
    pub category: DiseaseCategory,
    /// Its name in Table B of Jensen et al. 2019.
    pub name: &'static str,
    /// The codes that count, as [`CodeSet::parse`] reads them. A code stands
    /// for every subdivision of it. The classifier is made from this text.
    pub codes: &'static str,
    /// The codes of Table B as printed, but with a hyphen in a range.
    pub published: &'static str,
    /// The publication that put it on the list.
    pub listed_by: ListedBy,
}

impl Condition {
    /// The four-character codes that count here and are not in the published
    /// range, empty where there are none.
    #[must_use]
    pub fn beyond_published(&self) -> String {
        only_in(self.codes, self.published)
    }

    /// The four-character codes of the published range that do not count here,
    /// empty where there are none.
    #[must_use]
    pub fn left_out(&self) -> String {
        only_in(self.published, self.codes)
    }
}

/// The four-character codes in `codes` and not in `other`, as text. A category
/// stands for its ten subcodes, since the published ranges name the subcodes:
/// `C00.0-C96.9`.
fn only_in(codes: &str, other: &str) -> String {
    let (codes, other) = (set(codes), set(other));
    let only = |code: &str| codes.contains(code) && !other.contains(code);
    icd10_text(|code| match code.len() {
        3 => (0..10).all(|digit| only(&format!("{code}{digit}"))),
        _ => only(code),
    })
}

/// The set of codes of a condition.
fn set(codes: &str) -> CodeSet {
    CodeSet::parse(codes).expect("the codes of a condition are a specification")
}

const fn listed(
    category: DiseaseCategory,
    key: &'static str,
    name: &'static str,
    codes: &'static str,
    published: &'static str,
) -> Condition {
    Condition {
        key,
        category,
        name,
        codes,
        published,
        listed_by: ListedBy::Kristensen2012,
    }
}

const fn added(
    category: DiseaseCategory,
    key: &'static str,
    name: &'static str,
    codes: &'static str,
    published: &'static str,
) -> Condition {
    Condition {
        listed_by: ListedBy::Jensen2019,
        ..listed(category, key, name, codes, published)
    }
}

/// The 48 conditions of the list, by category and then by code. No code is in
/// two of them.
#[rustfmt::skip]
pub const CONDITIONS: [Condition; 48] = [
    listed(In::Neoplasms, "malignant_neoplasms", "Malignant neoplasms", "C00-C99", "C00.0-C96.9"),
    added(In::Blood, "aplastic_anaemias", "Aplastic anaemias", "D61.0, D61.3, D61.8-D61.9", "D61.0, D61.3, D61.8-D61.9"),
    added(In::Blood, "haemophagocytic_syndrome", "Haemophagocytic syndrome, infection-associated", "D76.2", "D76.2"),
    listed(In::Immunodeficiency, "immunodeficiencies", "Immunodeficiencies", "D80-D82", "D80.0-D82.9"),
    added(In::Metabolic, "type_1_diabetes", "Insulin-dependent diabetes mellitus", "E10", "E10"),
    added(In::Metabolic, "adrenogenital_disorders", "Adrenogenital disorders", "E25", "E25"),
    listed(In::Metabolic, "amino_acid_metabolism", "Disorders of amino-acid metabolism", "E70-E72, E73.0", "E70.0-E73.0"),
    listed(In::Metabolic, "metabolism_and_cystic_fibrosis", "Disorders of metabolism and cystic fibrosis", "E74-E84", "E74.0-E84.9"),
    listed(In::Neurological, "spinal_muscular_atrophy", "Spinal muscular atrophy and related syndromes", "G12", "G12"),
    added(In::Neurological, "degenerative_and_demyelinating", "Degenerative and demyelinating diseases of nervous system", "G31.0, G31.8-G31.9, G37", "G31.0, G31.8-G31.9, G37.0-G37.9"),
    listed(In::Neurological, "epilepsy", "Epilepsy", "G40", "G40"),
    listed(In::Neurological, "hereditary_neuropathy", "Hereditary and idiopathic neuropathy", "G60", "G60"),
    listed(In::Neurological, "congenital_myasthenia", "Congenital and developmental myasthenia", "G70.2", "G70.2"),
    listed(In::Neurological, "mitochondrial_myopathy", "Mitochondrial myopathy", "G71.0-G71.3", "G71.0-G71.3"),
    added(In::Neurological, "myopathy_in_metabolic_diseases", "Myopathy in metabolic diseases", "G73.6", "G73.6"),
    listed(In::Neurological, "cerebral_palsy", "Cerebral palsy", "G80", "G80"),
    added(In::Neurological, "spastic_conditions", "Spastic conditions", "G81.1, G82.1, G82.4", "G81.1, G82.1, G82.4"),
    listed(In::Neurological, "hydrocephalus", "Hydrocephalus", "G91", "G91"),
    added(In::Neurological, "hydrocephalus_in_neoplastic_disease", "Hydrocephalus in neoplastic disease", "G94.1", "G94.1"),
    added(In::Cardiac, "hypertensive_renal_disease", "Hypertensive renal disease without renal failure", "I12", "I12"),
    listed(In::Cardiac, "pulmonary_heart_disease", "Pulmonary heart disease", "I27", "I27.1-I27.9"),
    listed(In::Cardiac, "other_heart_disease", "Other forms of heart disease", "I30-I52", "I30.0-I52.8"),
    added(In::Respiratory, "other_obstructive_pulmonary_disease", "Other specified chronic obstructive pulmonary disease", "J44.8", "J44.8"),
    listed(In::Respiratory, "interstitial_pulmonary_diseases", "Other interstitial pulmonary diseases", "J84", "J84"),
    listed(In::Gastrointestinal, "gastro_oesophageal_reflux", "Gastro-oesophageal reflux disease", "K21", "K21"),
    added(In::Gastrointestinal, "crohn_and_ulcerative_colitis", "Crohn disease and ulcerative colitis", "K50-K51", "K50.0-K51.9"),
    listed(In::Gastrointestinal, "liver_diseases", "Diseases of liver", "K70-K77", "K70.0-K77.8"),
    listed(In::Gastrointestinal, "intestinal_malabsorption", "Intestinal malabsorption", "K90", "K90"),
    listed(In::ConnectiveTissue, "systemic_connective_tissue", "Systemic involvement of connective tissue", "M30-M35", "M30.0-M35.9"),
    added(In::Renal, "nephritic_syndrome", "Nephritic syndrome", "N03-N05", "N03-N05"),
    listed(In::Renal, "hereditary_nephropathy", "Hereditary nephropathy, not elsewhere classified", "N07", "N07"),
    listed(In::Renal, "obstructive_and_reflux_uropathy", "Obstructive and reflux uropathy", "N13", "N13"),
    listed(In::Renal, "chronic_kidney_disease", "Chronic kidney disease", "N18-N19, N25-N27", "N18.0-N19.9, N25.0-N27.9"),
    listed(In::Perinatal, "perinatal_chronic_respiratory_disease", "Chronic respiratory disease originating in the perinatal period", "P27", "P27"),
    added(In::Perinatal, "kernicterus", "Kernicterus", "P57", "P57.0-P57.9"),
    added(In::Perinatal, "cerebral_status_of_newborn", "Disturbances of cerebral status of newborn", "P91.0-P91.2", "P91.0-P91.2"),
    listed(In::Perinatal, "muscle_tone_of_newborn", "Disorders of muscle tone of newborn", "P94.1-P94.9", "P94.0-P94.9"),
    listed(In::Congenital, "nervous_system_malformations", "Congenital malformations of the nervous system", "Q01-Q07", "Q01-Q07"),
    listed(In::Congenital, "circulatory_malformations", "Congenital malformations of the circulatory system", "Q20-Q26", "Q20.0-Q26.9"),
    listed(In::Congenital, "airway_malformations", "Congenital malformations of nose, larynx, trachea and bronchus", "Q30-Q33", "Q30.0-Q32.4"),
    listed(In::Congenital, "respiratory_malformations_and_clefts", "Other congenital malformations of respiratory system, cleft lip and cleft palate", "Q34-Q37", "Q34.0-Q37.9"),
    listed(In::Congenital, "alimentary_malformations", "Congenital malformations of upper alimentary tract, intestine and pancreas", "Q39-Q44, Q45.0-Q45.3", "Q39.0-Q45.3"),
    listed(In::Congenital, "urinary_malformations", "Congenital malformations of the urinary system", "Q60-Q64", "Q60.0-Q64.9"),
    listed(In::Congenital, "diaphragmatic_hernia", "Congenital diaphragmatic hernia", "Q79.0", "Q79.0"),
    listed(In::Congenital, "exomphalos_and_gastroschisis", "Exomphalos and gastroschisis", "Q79.2-Q79.3", "Q79.2-Q79.3"),
    listed(In::Congenital, "fetal_alcohol_syndrome", "Fetal alcohol syndrome (dysmorphic)", "Q86.0", "Q86.0"),
    added(In::Congenital, "malformation_syndromes", "Other specified congenital malformation syndromes affecting multiple systems", "Q87", "Q87"),
    listed(In::Congenital, "chromosomal_abnormalities", "Chromosomal abnormalities, not elsewhere classified", "Q90-Q99", "Q90.0-Q99.9"),
];

/// Codes that count although ICD-10 has none like them, since they do not
/// begin with a letter and two digits: codes cut to two characters and codes
/// with a letter for the second digit, each with the key of the condition they
/// count as. They follow from no rule of the publications: `C1` and `C1A`
/// count, `C0` and `Q3A` do not. A range takes in the well-formed codes between
/// its ends as well, which [`CONDITIONS`] decides.
pub const MALFORMED_CODES: [(&str, &str); 3] = [
    ("C1-C9, C0A-C8Z", "malignant_neoplasms"),
    ("E8, E7A-E7Z", "metabolism_and_cystic_fibrosis"),
    ("I4-I5, I3A-I4Z", "other_heart_disease"),
];

/// A code's first four characters as one number, in byte order. A shorter code
/// is filled with zero bytes and so comes before every longer one that starts
/// with it.
fn key(code: &[u8]) -> u32 {
    code.iter()
        .chain(&[0; 4])
        .take(4)
        .fold(0, |key, &byte| (key << 8) | u32::from(byte))
}

/// The ranges of the list by their first code: first and last key, and the
/// position in [`CONDITIONS`]. They do not overlap.
static RANGES: LazyLock<Vec<(u32, u32, u8)>> = LazyLock::new(|| {
    let mut ranges = Vec::new();
    for (at, condition) in (0_u8..).zip(&CONDITIONS) {
        for (first, last) in set(condition.codes).items() {
            // The last code takes in every subdivision of it.
            let subdivisions = if last.len() < 4 { 0xFF } else { 0 };
            ranges.push((key(first), key(last) | subdivisions, at));
        }
    }
    ranges.sort_unstable();
    ranges
});

/// The condition of `code` on the list, or `None` when it is not on it.
///
/// The code is normalised ([`normalise_diagnosis_code`]) and read by its first
/// four characters, in byte order against the ends of each range. A code that
/// does not begin with a letter and two digits is on the list only by
/// [`MALFORMED_CODES`].
#[must_use]
pub fn condition_of(code: &str) -> Option<&'static Condition> {
    let code = normalise_diagnosis_code(code)?.full_code;
    let formed = code
        .as_bytes()
        .get(1..3)
        .is_some_and(|digits| digits.iter().all(u8::is_ascii_digit));
    if !formed {
        return malformed(&code);
    }
    let key = key(code.as_bytes());
    let ranges = &*RANGES;
    let after = ranges.partition_point(|&(first, _, _)| first <= key);
    let &(_, last, at) = ranges.get(after.checked_sub(1)?)?;
    (key <= last).then(|| &CONDITIONS[usize::from(at)])
}

/// The condition a malformed code counts as.
fn malformed(code: &str) -> Option<&'static Condition> {
    let (_, name) = MALFORMED_CODES.iter().find(|(codes, _)| {
        // An item of two characters is the code itself, not a prefix.
        set(codes)
            .items()
            .any(|(first, last)| match (first.len(), code.len()) {
                (2, 2) => (first..=last).contains(&code.as_bytes()),
                (3, 3..) => (first..=last).contains(&&code.as_bytes()[..3]),
                _ => false,
            })
    })?;
    CONDITIONS.iter().find(|condition| condition.key == *name)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    /// The rule and the printed text are one: asked about every code, the
    /// classifier gives back the codes each condition is written with, and so
    /// each code has one condition.
    #[test]
    fn each_condition_is_the_codes_it_is_written_with() {
        for condition in &CONDITIONS {
            let found = icd10_text(|code| condition_of(code) == Some(condition));
            assert_eq!(found, condition.codes, "{}", condition.key);
        }
    }

    #[test]
    fn keys_are_unique_and_conditions_stand_by_category() {
        let keys: BTreeSet<&str> = CONDITIONS.iter().map(|c| c.key).collect();
        assert_eq!(keys.len(), CONDITIONS.len());
        assert!(CONDITIONS.is_sorted_by_key(|condition| condition.category));
    }

    /// The six boundaries where the list differs from the published table.
    #[test]
    fn six_conditions_differ_from_the_published_table() {
        let differ: Vec<(&str, String, String)> = CONDITIONS
            .iter()
            .map(|c| (c.key, c.beyond_published(), c.left_out()))
            .filter(|(_, beyond, left_out)| !beyond.is_empty() || !left_out.is_empty())
            .collect();
        let row = |key, beyond: &str, left_out: &str| (key, beyond.to_owned(), left_out.to_owned());
        assert_eq!(
            differ,
            [
                row("malignant_neoplasms", "C97-C99", ""),
                row("pulmonary_heart_disease", "I27.0", ""),
                row("other_heart_disease", "I52.9", ""),
                row("liver_diseases", "K77.9", ""),
                row("muscle_tone_of_newborn", "", "P94.0"),
                row("airway_malformations", "Q32.5-Q32.9, Q33", ""),
            ]
        );
    }
}
