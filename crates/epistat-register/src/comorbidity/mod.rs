//! Comorbidity indices: the Charlson index and the Elixhauser measure.
//!
//! A comorbidity index summarises the conditions recorded for a person before
//! an index date as a set of flags and a weighted sum of them. The Charlson
//! index \[1\] weights 17 conditions, and its ICD-10 coding is the algorithm of
//! Quan et al. \[2\] with the weights of Charlson \[1\] or the updated weights of
//! Quan et al. \[3\]. The Elixhauser measure \[4\] flags 31 conditions in the ICD-10
//! coding of Quan et al. \[2\] (Tables 1 and 2 for the Charlson and the Elixhauser
//! conditions), and van Walraven et al. \[5\] give it a point
//! score.
//!
//! # What is built in
//!
//! The Quan code lists are transcribed from Quan et al. \[2\], ICD-10
//! column of Table 1 (Charlson) and Table 2 (Elixhauser), with the tables'
//! names of the conditions as labels and the codes written as the tables
//! print them, read by [`CodeSet::parse`]:
//!
//! - `I43.x` is the category `I43` with every subdivision, the prefix `I43`.
//! - `I42.5–I42.9`, with the en dash of the tables, is the range of
//!   four-character codes `I425` to `I429`: `I42.6` is in it and `I42` is not.
//! - `C37.x–C41.x` is the range of categories `C37` to `C41` with every
//!   subdivision, and `D65–D68.x`, printed with the wildcard on one end only,
//!   is the same kind of range.
//! - A three-character code printed without a decimal, such as `R64`, `F10`
//!   or `E52`, is the category as a prefix, as `R64.x` would be.
//!
//! The weights are those of the three weight tables above. The tests check
//! every code of an ICD-10 alphabet and the scores of sampled persons against
//! the R package `comorbidity` 1.1.0 \[6\], run as a black box, and list each
//! code where the package and the tables disagree; the tables are followed.
//!
//! - [`ComorbidityMap::charlson_quan_icd10`] with [`charlson_original`]
//!   (Charlson 1987) or [`charlson_quan2011`] (Quan 2011, Table 4).
//! - [`ComorbidityMap::elixhauser_quan_icd10`] with
//!   [`elixhauser_van_walraven`] (van Walraven 2009).
//!
//! - [`ComorbidityMap::charlson_denmark`] with [`charlson_denmark_weights`]:
//!   the 19 conditions of the Danish coding, with the ICD-10 codes of
//!   Thygesen et al. \[7\] (Table 1), whose positive predictive values in the
//!   Danish National Patient Register they report, and the ICD-8 codes for
//!   the years before 1994 and the Charlson 1987 weights of Christensen et al.
//!   \[8\] (Table A). The tables are written out by hand, with their ranges,
//!   and the tests check the flags and scores against `heaven::charlsonIndex`
//!   given the same list.
//!
//! Other lists are supplied by the caller: [`ComorbidityMap::set_icd10`] and
//! [`ComorbidityMap::set_icd8`] replace the codes of a condition, and
//! [`ComorbidityMap::new`] builds a map from nothing. Which revision a code is
//! in is read from the code, and the ICD-8 codes of a map count only for
//! diagnoses coded in ICD-8, so a study that reads history from 1977 needs a
//! map with both, as the Danish one has.
//!
//! # Method
//!
//! Each condition has one [`EraCodeSet`], a set of ICD-8
//! codes and a set of ICD-10 codes, and a code is tested against the set of its
//! own revision ([`revision_of`]). The distinct codes
//! of a column are classified once by [`ComorbidityMap::classify`] into a mask
//! with bit $k$ set when the code is in condition $k$. The flags of an index are
//! the OR of the masks of the diagnoses in its look-back window
//! ([`flags_at_index`]). The hierarchy removes the milder form of a condition
//! when the more severe form is present,
//!
//! $$
//! f^{\prime} = f \wedge \neg \bigvee_{k \in f} C_k,
//! $$
//!
//! with $f$ the flags as a bit mask, $k \in f$ the set bits of $f$, $\wedge$,
//! $\vee$ and $\neg$ bitwise and, or and not, and $C_k$ the mask of the
//! conditions that condition $k$ supersedes.
//! In the Charlson index moderate or severe liver disease supersedes mild liver
//! disease, diabetes with chronic complications supersedes diabetes without,
//! and metastatic solid tumour supersedes any malignancy. In the Elixhauser
//! measure complicated hypertension supersedes uncomplicated, complicated
//! diabetes supersedes uncomplicated, and metastatic cancer supersedes solid
//! tumour without metastasis. These are the pairs of `assign0 = TRUE` in the
//! package. The hierarchy is on the flag, not on the code, so a person with
//! codes of both forms has the severe flag only. In the Quan coding leukaemia
//! and lymphoma are part of the Charlson malignancy condition and the
//! metastatic flag cancels them with it, where the 1987 index and the R package
//! `heaven` keep them as conditions of their own.
//!
//! The score is the sum of the weights of the conditions whose flag is set, added
//! in condition order as `f64`. All built-in weights are integers, so the sum is
//! exact.
//!
//! # History too short
//!
//! A score of 0 says that no listed condition was recorded in the window, and
//! says nothing when the window starts before the register began.
//! [`IndexFlags::history_complete`] says whether the window lies inside the
//! recorded history, and [`IndexFlags::score`] returns [`None`] instead of a
//! number for an incomplete window under [`IncompleteHistory::Undefined`].
//!
//! # Traps
//!
//! A code shorter than the longest item of a list cannot match every item:
//! `E10` is not in diabetes without complications, which lists `E10.0` and
//! four others. [`ClassifiedCodes::short_codes`] counts them. An ICD-8 code
//! matches no condition of a map with no ICD-8 codes, and
//! [`ClassifiedCodes::icd8_codes`] counts those too. Nothing is repaired.
//!
//! # References
//!
//! 1. Charlson ME, Pompei P, Ales KL, MacKenzie CR. A new method of
//!    classifying prognostic comorbidity in longitudinal studies: development
//!    and validation. J Chronic Dis. 1987;40(5):373-83.
//! 2. Quan H, Sundararajan V, Halfon P, et al. Coding algorithms for defining
//!    comorbidities in ICD-9-CM and ICD-10 administrative data. Med Care.
//!    2005;43(11):1130-9.
//! 3. Quan H, Li B, Couris CM, et al. Updating and validating the Charlson
//!    comorbidity index and score for risk adjustment in hospital discharge
//!    abstracts using data from 6 countries. Am J Epidemiol.
//!    2011;173(6):676-82.
//! 4. Elixhauser A, Steiner C, Harris DR, Coffey RM. Comorbidity measures for
//!    use with administrative data. Med Care. 1998;36(1):8-27.
//! 5. van Walraven C, Austin PC, Jennings A, Quan H, Forster AJ. A
//!    modification of the Elixhauser comorbidity measures into a point system
//!    for hospital death using administrative data. Med Care.
//!    2009;47(6):626-33.
//! 6. Gasparini A. comorbidity: An R package for computing comorbidity scores.
//!    J Open Source Softw. 2018;3(23):648.
//! 7. Thygesen SK, Christiansen CF, Christensen S, Lash TL, Sorensen HT. The
//!    predictive value of ICD-10 diagnostic coding used to assess Charlson
//!    comorbidity index conditions in the population-based Danish National
//!    Registry of Patients. BMC Med Res Methodol. 2011;11:83.
//! 8. Christensen S, Johansen MB, Christiansen CF, Jensen R, Lemeshow S.
//!    Comparison of Charlson comorbidity index with SAPS and APACHE scores for
//!    prediction of mortality following intensive care. Clin Epidemiol.
//!    2011;3:203-11.

mod denmark;
mod quan;

use epistat_core::{DateCol, InputError};

use crate::Error;
use crate::codes::{CodeSet, EraCodeSet, Revision, revision_of};
use crate::dates;
pub use crate::door::{Comorbidity, ComorbidityScores, Index};
use crate::error::{csr, length};
use crate::events::{EventRows, Lookback};

/// One condition of a comorbidity map.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Condition {
    /// A short identifier, unique in the map.
    pub key: String,
    /// The readable name.
    pub label: String,
    /// The codes of the condition, by revision.
    pub codes: EraCodeSet,
    /// The keys of the milder conditions this one cancels when both are
    /// flagged.
    pub supersedes: Vec<String>,
}

/// A weight for each condition of a map, in the map's order.
#[derive(Clone, Debug, PartialEq)]
pub struct ScoreWeights {
    /// The name of the weighting.
    pub name: String,
    /// One weight per condition.
    pub value: Vec<f64>,
}

impl ScoreWeights {
    /// ScoreWeights with a name.
    #[must_use]
    pub fn new(name: impl Into<String>, value: Vec<f64>) -> Self {
        Self {
            name: name.into(),
            value,
        }
    }
}

/// The weights of Charlson et al. 1987 for the 17 conditions of the Quan coding
/// ([`ComorbidityMap::charlson_quan_icd10`]).
#[must_use]
pub fn charlson_original() -> ScoreWeights {
    ScoreWeights::new("Charlson 1987", quan::CHARLSON_1987.to_vec())
}

/// The updated weights of Quan et al. 2011 for the 17 conditions of the Quan
/// coding ([`ComorbidityMap::charlson_quan_icd10`]).
#[must_use]
pub fn charlson_quan2011() -> ScoreWeights {
    ScoreWeights::new("Quan 2011", quan::CHARLSON_QUAN_2011.to_vec())
}

/// The Charlson 1987 weights of the 19 conditions of
/// [`ComorbidityMap::charlson_denmark`], as Christensen et al. 2011 (Table A)
/// list them: 1 for the first ten conditions, 2 for hemiplegia, renal
/// disease, diabetes with end organ damage, any tumour, leukaemia and
/// lymphoma, 3 for moderate to severe liver disease and 6 for metastatic solid
/// tumour and AIDS.
#[must_use]
pub fn charlson_denmark_weights() -> ScoreWeights {
    ScoreWeights::new("Charlson 1987, Danish coding", denmark::weights())
}

/// The point weights of van Walraven et al. 2009 for the 31 conditions of
/// [`ComorbidityMap::elixhauser_quan_icd10`], some of them negative.
#[must_use]
pub fn elixhauser_van_walraven() -> ScoreWeights {
    ScoreWeights::new(
        "van Walraven 2009",
        quan::ELIXHAUSER_VAN_WALRAVEN_2009.to_vec(),
    )
}

/// The conditions of an index, at most 64, with the hierarchy between them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComorbidityMap {
    conditions: Vec<Condition>,
    /// For each condition, the mask of the conditions it cancels.
    cancels: Vec<u64>,
}

impl ComorbidityMap {
    /// A map from conditions in the order of their bits.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for more than 64 conditions,
    /// [`Error::DuplicateName`] for a key used twice, and
    /// [`Error::Supersedes`] for a `supersedes` key that names no condition or
    /// the condition itself.
    pub fn new(conditions: Vec<Condition>) -> Result<Self, Error> {
        if conditions.len() > 64 {
            return Err(InputError::TooLarge {
                what: "conditions",
                limit: 64,
                found: conditions.len() as u64,
            }
            .into());
        }
        let mut cancels = Vec::with_capacity(conditions.len());
        for (k, c) in conditions.iter().enumerate() {
            if conditions[..k].iter().any(|o| o.key == c.key) {
                return Err(Error::DuplicateName {
                    what: "condition",
                    name: c.key.clone(),
                });
            }
            let mut mask = 0_u64;
            for key in &c.supersedes {
                let target = conditions.iter().position(|o| &o.key == key);
                let Some(j) = target.filter(|&j| j != k) else {
                    return Err(Error::Supersedes {
                        key: c.key.clone(),
                        target: key.clone(),
                    });
                };
                mask |= 1 << j;
            }
            cancels.push(mask);
        }
        Ok(Self {
            conditions,
            cancels,
        })
    }

    /// The 17 conditions of the Charlson index in the ICD-10 coding of Quan et
    /// al. 2005 (Table 1), with no ICD-8 codes.
    #[must_use]
    pub fn charlson_quan_icd10() -> Self {
        Self::built_in(quan::charlson())
    }

    /// The 19 conditions of the Charlson index in the Danish coding: ICD-10
    /// codes of Thygesen et al. 2011 (Table 1) and ICD-8 codes of Christensen
    /// et al. 2011 (Table A). Moderate or severe liver disease cancels mild
    /// liver disease, diabetes with end organ damage cancels diabetes, and a
    /// metastatic solid tumour cancels any tumour; leukaemia and lymphoma are
    /// conditions of their own. ScoreWeights: [`charlson_denmark_weights`].
    #[must_use]
    pub fn charlson_denmark() -> Self {
        Self::built_in(denmark::conditions())
    }

    /// The 31 conditions of the Elixhauser measure in the ICD-10 coding of Quan
    /// et al. 2005 (Table 2), with no ICD-8 codes.
    #[must_use]
    pub fn elixhauser_quan_icd10() -> Self {
        Self::built_in(quan::elixhauser())
    }

    /// The map of one of the tables in this crate, whose keys are unique and
    /// whose `supersedes` keys name other conditions; the tests build
    /// every one.
    fn built_in(conditions: Vec<Condition>) -> Self {
        Self::new(conditions).expect("a built-in table is a valid map")
    }

    /// The conditions in the order of their bits.
    #[must_use]
    pub fn conditions(&self) -> &[Condition] {
        &self.conditions
    }

    fn position(&self, key: &str) -> Result<usize, Error> {
        self.conditions
            .iter()
            .position(|c| c.key == key)
            .ok_or_else(|| Error::UnknownName {
                what: "condition",
                name: key.to_owned(),
            })
    }

    /// Replace the ICD-10 codes of a condition, for a Danish or study list.
    ///
    /// # Errors
    ///
    /// [`Error::UnknownName`] when no condition has the key.
    pub fn set_icd10(&mut self, key: &str, codes: CodeSet) -> Result<(), Error> {
        let k = self.position(key)?;
        self.conditions[k].codes.icd10 = codes;
        Ok(())
    }

    /// Replace the ICD-8 codes of a condition, for the years before ICD-10.
    ///
    /// # Errors
    ///
    /// [`Error::UnknownName`] when no condition has the key.
    pub fn set_icd8(&mut self, key: &str, codes: CodeSet) -> Result<(), Error> {
        let k = self.position(key)?;
        self.conditions[k].codes.icd8 = codes;
        Ok(())
    }

    /// The mask of one normalised code.
    #[must_use]
    pub fn mask(&self, normalised: &str) -> u64 {
        self.conditions
            .iter()
            .enumerate()
            .filter(|(_, c)| c.codes.contains(normalised))
            .fold(0, |mask, (k, _)| mask | (1 << k))
    }

    /// One mask per distinct normalised code, in the order given, with bit `k`
    /// set when the code is in condition `k`, and counts of what cannot be
    /// classified in full.
    #[must_use]
    pub fn classify(&self, distinct_codes: &[&str]) -> ClassifiedCodes {
        let longest = |era: Revision| {
            self.conditions
                .iter()
                .map(|c| match era {
                    Revision::Icd8 => c.codes.icd8.longest_item(),
                    Revision::Icd10 => c.codes.icd10.longest_item(),
                })
                .max()
                .unwrap_or(0)
        };
        let (longest8, longest10) = (longest(Revision::Icd8), longest(Revision::Icd10));
        let mut out = ClassifiedCodes {
            masks: Vec::with_capacity(distinct_codes.len()),
            short_codes: 0,
            icd8_codes: 0,
            unroutable_codes: 0,
        };
        for code in distinct_codes {
            out.masks.push(self.mask(code));
            match revision_of(code) {
                Some(Revision::Icd8) => {
                    out.icd8_codes += 1;
                    out.short_codes += usize::from(code.len() < longest8);
                }
                Some(Revision::Icd10) => out.short_codes += usize::from(code.len() < longest10),
                None => out.unroutable_codes += 1,
            }
        }
        out
    }

    /// The flags with the milder form of a condition removed where the more
    /// severe form is flagged.
    #[must_use]
    pub fn apply_hierarchy(&self, flags: u64) -> u64 {
        let mut cancelled = 0_u64;
        let mut rest = flags;
        while rest != 0 {
            let k = rest.trailing_zeros() as usize;
            rest &= rest - 1;
            cancelled |= self.cancels.get(k).copied().unwrap_or(0);
        }
        flags & !cancelled
    }

    /// The sum of the weights of the flagged conditions, in condition order.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] when the weights are not one per condition or one is
    /// NaN or infinite, and [`Error::OutOfRange`] when a flag is set beyond
    /// the conditions.
    pub fn score(&self, flags: u64, weights: &ScoreWeights) -> Result<f64, Error> {
        length("weights", self.conditions.len(), weights.value.len())?;
        epistat_core::check::finite("weights", &weights.value)?;
        if self.conditions.len() < 64 && flags >> self.conditions.len() != 0 {
            return Err(Error::OutOfRange {
                what: "flag bit",
                row: None,
                value: u64::from(flags.ilog2()),
                limit: self.conditions.len() as u64,
            });
        }
        let mut sum = 0.0;
        for (k, w) in weights.value.iter().enumerate() {
            if flags >> k & 1 == 1 {
                sum += w;
            }
        }
        Ok(sum)
    }
}

/// The classification of a dictionary of codes by a [`ComorbidityMap`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ClassifiedCodes {
    /// For each code, the mask of its conditions.
    pub masks: Vec<u64>,
    /// Codes shorter than the longest item of the lists of their revision,
    /// which cannot match every item. The caller reports the count.
    pub short_codes: usize,
    /// Codes that are ICD-8. They match only the ICD-8 sets of the map, and
    /// none of a map without ICD-8 codes.
    pub icd8_codes: usize,
    /// Codes that are of neither revision, and match nothing.
    pub unroutable_codes: usize,
}

/// The index dates of persons, in rows sorted by person.
#[derive(Clone, Debug)]
pub struct IndexTable<'a> {
    /// The person of each index, a position among the persons of
    /// [`EventRows::person_offsets`].
    pub person: &'a [u32],
    /// The index day of each index, with no null.
    pub day: DateCol<'a>,
    /// The first day the register could have recorded the person at each
    /// index, with no null.
    pub history_start: DateCol<'a>,
}

/// Whether a diagnosis on the index day is in the look-back window.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum IndexDay {
    /// The window ends on the index day, which is in it.
    Included,
    /// The window ends the day before the index day.
    Excluded,
}

/// The score of an index whose look-back window starts before the recorded
/// history.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum IncompleteHistory {
    /// The score of what was recorded. A 0 there may mean that nothing could
    /// be recorded.
    Score,
    /// [`None`]: no score where the window is not wholly recorded.
    Undefined,
}

/// The flags found for one index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct IndexFlags {
    /// The OR of the masks of the diagnoses in the window, before the hierarchy.
    pub flags: u64,
    /// Whether the window lies inside the recorded history.
    pub history_complete: bool,
}

impl IndexFlags {
    /// The score after the hierarchy. Under
    /// [`IncompleteHistory::Undefined`] the score of an index whose window
    /// starts before the recorded history is [`None`], because a score of 0
    /// there would mean that nothing was recorded rather than that nothing
    /// could be.
    ///
    /// # Errors
    ///
    /// As [`ComorbidityMap::score`].
    pub fn score(
        &self,
        map: &ComorbidityMap,
        weights: &ScoreWeights,
        incomplete: IncompleteHistory,
    ) -> Result<Option<f64>, Error> {
        let value = map.score(map.apply_hierarchy(self.flags), weights)?;
        let defined = match incomplete {
            IncompleteHistory::Score => true,
            IncompleteHistory::Undefined => self.history_complete,
        };
        Ok(defined.then_some(value))
    }
}

/// The flags of each index: the OR of the masks of the person's diagnoses in
/// the window from the look-back start up to the index day.
///
/// Diagnoses before `history_start` are not used. With
/// [`IndexDay::Included`] a diagnosis on the index day is in the window.
///
/// # Errors
///
/// [`Error::Input`] when the columns differ in length or hold a null, the
/// rows of a person are not sorted by day, or the rows are not a CSR layout,
/// [`Error::OutOfRange`] when a person is out of range, and
/// [`Error::Required`] for [`Lookback::None`].
pub fn flags_at_index(
    rows: &EventRows<'_>,
    indices: &IndexTable<'_>,
    lookback: Lookback,
    index_day: IndexDay,
) -> Result<Vec<IndexFlags>, Error> {
    let window_end = match index_day {
        IndexDay::Included => 1,
        IndexDay::Excluded => 0,
    };
    let row_day = dates::required("day", &rows.day)?;
    let index_days = dates::required("index day", &indices.day)?;
    let history_start = dates::required("history_start", &indices.history_start)?;
    let (row_day, index_days, history_start) = (
        row_day.values(),
        index_days.values(),
        history_start.values(),
    );
    let n = indices.person.len();
    length("day", n, index_days.len())?;
    length("history_start", n, history_start.len())?;
    if lookback == Lookback::None {
        return Err(Error::Required {
            what: "a look-back window",
            by: "flags_at_index",
        });
    }
    let offsets = rows.person_offsets;
    csr("person_offsets", offsets, row_day.len())?;
    length("mask", row_day.len(), rows.mask.len())?;
    let persons = offsets.len() - 1;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let p = indices.person[i] as usize;
        if p >= persons {
            return Err(Error::OutOfRange {
                what: "person",
                row: Some(i),
                value: u64::from(indices.person[i]),
                limit: persons as u64,
            });
        }
        let (a, b) = (offsets[p], offsets[p + 1]);
        let days = &row_day[a..b];
        if let Some(at) = days.windows(2).position(|w| w[0] > w[1]) {
            return Err(InputError::Unsorted {
                what: "day",
                row: a + at + 1,
            }
            .into());
        }
        let (index, history) = (index_days[i], history_start[i]);
        let start = lookback.start(index, history).unwrap_or(history);
        let end = index + window_end;
        let lo = days.partition_point(|&d| d < start.max(history));
        let hi = days.partition_point(|&d| d < end);
        let flags = rows.mask[a..b][lo..hi.max(lo)]
            .iter()
            .fold(0_u64, |acc, m| acc | m);
        out.push(IndexFlags {
            flags,
            history_complete: start >= history,
        });
    }
    Ok(out)
}
